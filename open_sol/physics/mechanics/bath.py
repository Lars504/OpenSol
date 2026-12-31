"""Mode weights and damped-pencil quality factors of the solid vibration modes for the mechanical_bath feature
(solver_hooks.MechanicalBathSolver of the 2D tensor, triangle and tetrahedron solids): per mode the quadrature points
[m] of its solid cells / elements with the integrated energy density weights the bath temperature averages over, and Q
of the solved pencil."""
# Weights (one per quadrature point, >= 0, summing over the solid of the eigen-solve's window; PML cells / elements take
# no part): 'strain' 1/2 eps : C eps (relaxed C; plane stress condensed, axisymmetric with the hoop row), 'kinetic' 1/2
# rho omega^2 |u|^2, 'dissipation' eta x the strain density (mechanical_loss_factor eta per cell / element; the strain
# density itself where no solid cell sets eta: thermoelastic, anchor or gas loss then follow the strain). A complex mode
# (Bloch, damped) sums its real and imaginary parts. Points and weights are model coordinates: planar per m of depth,
# axisymmetric whole rings (x ring_angle r). Quadrature: tensor 2 x 2 Gauss on Q1 cells, triangles / tetrahedra degree
# 2 x order (exact for the P1 / P2 densities on straight elements).
import math
from types import SimpleNamespace

import numpy as np

from ...core.backend import to_host
from .materials import LOSS_ARRAYS
from .mode_energy import material_inverse_q
from .stiffness import operator_coefficients
from .thermoelastic import gas_inverses, q1_tables

_RING = 2.0 * math.pi
_NEGATIVE_TOLERANCE = 1e-12   # relative: rounding negatives of a density (clipped to 0); below this x max raises


def _host(values):
    return np.asarray(to_host(values), dtype=np.float64)


def check_weighting(weighting, label):
    """ValueError naming the valid weightings for an unknown one (model.definition_quantum.BATH_WEIGHTINGS; imported
    here: the solver modules import no model package at module level)."""
    from ...model.definition_quantum import BATH_WEIGHTINGS
    if weighting not in BATH_WEIGHTINGS:
        raise ValueError(f"{label}: mode weighting {weighting!r} is not one of {', '.join(BATH_WEIGHTINGS)}")


def _resonance(solver, number, label):
    """Resonance `number` (1-based) of the solver's last eigen-solve; ValueError before a solve or out of range."""
    solve = getattr(solver, 'eigen_solve', None)
    if solve is None:
        raise ValueError(f'{label}: not solved yet: the mechanical bath needs an eigenfrequency (or optomechanics / '
                         'quantum_noise) solve of this solid first')
    count = len(solve.resonances)
    if not (isinstance(number, (int, np.integer)) and 1 <= number <= count):
        raise ValueError(f'{label}: vibration mode {number!r} is not among the {count} resonance(s) of the last '
                         'eigen-solve (numbers start at 1)')
    return solve.resonances[number - 1]


def _parts(displacement):
    """The real displacement, or the real and imaginary parts of a complex one (Bloch / damped modes)."""
    displacement = np.asarray(displacement)
    if np.iscomplexobj(displacement):
        return (np.ascontiguousarray(displacement.real), np.ascontiguousarray(displacement.imag))
    return (displacement.astype(np.float64, copy=False),)


def _checked(points, weights, label, weighting):
    """(points (n, d), weights (n,)) float64 flattened; rounding negatives clipped, ValueError for non-finite values,
    real negatives or a zero total (a mode without that energy on the solid)."""
    dimension = points.shape[-1]
    points = np.ascontiguousarray(points.reshape(-1, dimension), dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if points.shape[0] != weights.shape[0]:
        raise ValueError(f'{label}: {points.shape[0]} points but {weights.shape[0]} weights')
    if not (np.all(np.isfinite(points)) and np.all(np.isfinite(weights))):
        raise ValueError(f'{label}: non-finite {weighting} mode weights or points')
    largest = float(weights.max()) if weights.size else 0.0
    if weights.size and float(weights.min()) < -_NEGATIVE_TOLERANCE * max(largest, 0.0):
        raise ValueError(f'{label}: negative {weighting} energy density {float(weights.min()):.3g} (an indefinite '
                         'stiffness or density): the mode weights need a positive density')
    weights = np.maximum(weights, 0.0)
    if not float(weights.sum()) > 0.0:
        raise ValueError(f'{label}: the mode carries no {weighting} energy on the solid (all weights 0)')
    return points, weights


def _dissipation_factor(eta, label):
    """eta per point / cell for the dissipation weighting: eta itself, or ones where no solid cell sets it."""
    if not np.all(np.isfinite(eta)) or np.any(eta < 0.0):
        raise ValueError(f'{label}: mechanical_loss_factor must be finite >= 0 on the solid for the dissipation '
                         'weighting')
    return eta if np.any(eta > 0.0) else np.ones_like(eta)


def _inverse(q_factor) -> float:
    """1 / Q of a pencil's Q (0 when undamped); ValueError for Q <= 0 (a growing mode)."""
    if not math.isfinite(q_factor):
        return 0.0
    if q_factor <= 0.0:
        raise ValueError(f'the damped pencil gives Q = {q_factor:.4g} <= 0 (a growing mode): no bath for it')
    return 1.0 / q_factor


def _quality(inverse) -> float:
    return math.inf if inverse <= 0.0 else 1.0 / inverse


# ---- 2D tensor mesh (Q1 on the cell corners, 2 x 2 Gauss) ----
def _tensor_refusals(solver, label):
    if getattr(solver, 'guided', False):
        raise ValueError(f'{label}: the mechanical bath is not available for guided (2.5D) modes')
    if getattr(solver, 'piezoelectric', False):
        raise ValueError(f'{label}: the mechanical bath is not available for piezoelectric modes (the potential is a '
                         'third dof per node)')


def _tensor_eta(solver):
    """Host window eta of the solid cells (0 elsewhere and without a material setting it)."""
    system = solver.system
    solid = np.array(to_host(solver._solid), dtype=bool)
    materials = solver.domain.materials
    if LOSS_ARRAYS[0] not in set(materials.property_names()):
        return np.zeros(solid.shape)
    return np.where(solid, _host(getattr(materials, LOSS_ARRAYS[0])[system.window]), 0.0)


def tensor_cells(solver, kept):
    """Geometry of the window cells `kept` (host bool) at their 2 x 2 Gauss points: SimpleNamespace(i, j (m,) window
    cells, nodes (m, 4) flat node numbers, shape (q, 4), grad_x / grad_y (m, q, 4) [1/m], points (m, q, 2), weights
    (m, q), radius (m, q) [m] or None (planar))."""
    system = solver.system
    shape, d_xi, d_eta, gauss = q1_tables()
    i_index, j_index = np.nonzero(kept)
    ny_nodes = system.node_shape[1]
    nodes = np.stack([i_index * ny_nodes + j_index, (i_index + 1) * ny_nodes + j_index,
                      i_index * ny_nodes + j_index + 1, (i_index + 1) * ny_nodes + j_index + 1], axis=1)   # (m, 4)
    dx = np.asarray(system.dx_window, dtype=np.float64)[i_index][:, None]
    dy = np.asarray(system.dy_window, dtype=np.float64)[j_index][:, None]
    window_x, window_y = system.window
    x_edges, y_edges = solver.domain.cell_edges()
    x_nodes = np.asarray(x_edges[window_x.start:window_x.stop + 1], dtype=np.float64)
    y_nodes = np.asarray(y_edges[window_y.start:window_y.stop + 1], dtype=np.float64)
    points = np.stack(np.broadcast_arrays(x_nodes[i_index][:, None] + gauss[None, :, 0] * dx,
                                          y_nodes[j_index][:, None] + gauss[None, :, 1] * dy), axis=-1)   # (m, q, 2)
    weights = np.broadcast_to(dx * dy / 4.0, (len(i_index), len(gauss))).copy()
    radius = None
    if solver.axisymmetric:
        radius = np.asarray(system.r_nodes, dtype=np.float64)[i_index][:, None] + gauss[None, :, 0] * dx
        weights *= _RING * radius
    return SimpleNamespace(i=i_index, j=j_index, nodes=nodes, shape=shape, grad_x=d_xi[None] / dx[:, :, None],
                           grad_y=d_eta[None] / dy[:, :, None], points=points, weights=weights, radius=radius)


def tensor_kinetic_density(solver, cells, parts, omega):
    """1/2 rho omega^2 |u|^2 (m, q) at the points of tensor_cells; parts: real nodal displacements (n_nodes, c)."""
    squared = np.zeros(cells.weights.shape)
    for nodal in parts:
        for component in range(nodal.shape[1]):
            squared += np.einsum('qa,ma->mq', cells.shape, nodal[cells.nodes, component]) ** 2
    density = _host(solver.domain.materials.rho[solver.system.window])[cells.i, cells.j][:, None]
    return (0.5 * float(omega) ** 2) * density * squared


def tensor_strain_density(solver, cells, parts, plane_stress, wavenumber=None):
    """1/2 eps : C eps (m, q) at the points of tensor_cells; parts: real nodal displacements (n_nodes, 2), or (u_x, u_y,
    w) of guided modes at k_z = wavenumber (guided_modes header, isotropic)."""
    stiffness = solver._stiffness
    c11, c12, c22, c66, c16, c26 = (_host(values)[cells.i, cells.j][:, None]
                                    for values in operator_coefficients(stiffness, plane_stress))
    if cells.radius is not None or wavenumber is not None:
        c13, c23, c33, c36 = (_host(stiffness.entry(row, column))[cells.i, cells.j][:, None]
                              for row, column in (('1', '3'), ('2', '3'), ('3', '3'), ('3', '6')))
    energy = np.zeros(cells.weights.shape)
    for nodal in parts:
        u_x, u_y = nodal[cells.nodes, 0], nodal[cells.nodes, 1]   # (m, 4)
        strain_xx = np.einsum('mqa,ma->mq', cells.grad_x, u_x)
        strain_yy = np.einsum('mqa,ma->mq', cells.grad_y, u_y)
        shear = np.einsum('mqa,ma->mq', cells.grad_y, u_x) + np.einsum('mqa,ma->mq', cells.grad_x, u_y)
        energy += 0.5 * (c11 * strain_xx ** 2 + 2.0 * c12 * strain_xx * strain_yy + c22 * strain_yy ** 2
                         + c66 * shear ** 2 + 2.0 * c16 * strain_xx * shear + 2.0 * c26 * strain_yy * shear)
        if cells.radius is not None:
            normal = np.einsum('qa,ma->mq', cells.shape, u_x) / cells.radius   # hoop
        elif wavenumber is not None:
            axial = nodal[cells.nodes, 2]
            normal = wavenumber * np.einsum('qa,ma->mq', cells.shape, axial)
            for gradient, in_plane in ((cells.grad_x, u_x), (cells.grad_y, u_y)):
                energy += 0.5 * c66 * (np.einsum('mqa,ma->mq', gradient, axial)
                                       - wavenumber * np.einsum('qa,ma->mq', cells.shape, in_plane)) ** 2
        else:
            continue
        energy += 0.5 * (2.0 * c13 * strain_xx * normal + 2.0 * c23 * strain_yy * normal + c33 * normal ** 2
                         + 2.0 * c36 * shear * normal)
    return energy


def tensor_mode_weights(solver, number, weighting, plane_stress):
    """MechanicalBathSolver.mode_weights of a 2D SolidMechanicsPhysics (planar plane strain / stress or axisymmetric):
    2 x 2 Gauss points of the solid cells (module header)."""
    label = solver.system.label()
    check_weighting(weighting, label)
    _tensor_refusals(solver, label)
    resonance = _resonance(solver, number, label)
    if solver._stiffness is None or solver._solid is None:
        raise ValueError(f'{label}: no assembled stiffness of the eigen-solve')
    cells = tensor_cells(solver, np.array(to_host(solver._solid), dtype=bool))
    parts = [part.reshape(-1, 2) for part in _parts(resonance.displacement)]
    if weighting == 'kinetic':
        density = tensor_kinetic_density(solver, cells, parts, resonance.omega)
        return _checked(cells.points, cells.weights * density, label, weighting)
    energy = tensor_strain_density(solver, cells, parts, plane_stress)
    if weighting == 'dissipation':
        energy = energy * _dissipation_factor(_tensor_eta(solver)[cells.i, cells.j], label)[:, None]
    return _checked(cells.points, cells.weights * energy, label, weighting)


def tensor_resonance_quality(solver, number):
    """MechanicalBathSolver.resonance_quality of a 2D SolidMechanicsPhysics: the pencil's Q (undamped: inf) with the
    mechanical_loss_factor perturbatively, 1 / Q += u^H (eta K) u / (omega^2 u^H M u) (thermoelastic.mode_damping's
    q_other without the gas part; guided modes: K at their k_z); piezoelectric: mode_energy.material_inverse_q."""
    system = solver.system
    label = system.label()
    resonance = _resonance(solver, number, label)
    inverse = _inverse(resonance.q_factor)
    if getattr(solver, 'piezoelectric', False):
        return _quality(inverse + material_inverse_q(solver, resonance))
    eta = _tensor_eta(solver)
    if not np.any(eta > 0.0) or resonance.frequency_imag:
        return _quality(inverse)
    operators = (None, solver.guided_loss(eta)) if solver.guided else solver._harmonic_operators
    if operators is None or operators[1] is None or solver.modal_mass is None:
        raise ValueError(f'{label}: the loss operator eta K of the eigen-solve was dropped since (a material or '
                         'assembly change): re-run the study for the damped Q')
    displacement = np.asarray(resonance.displacement)
    omega = float(resonance.omega)
    stiffness_energy = omega * omega * float(np.real(np.vdot(displacement, solver.modal_mass @ displacement)))
    if not stiffness_energy > 0.0:
        raise ValueError(f'{label}: vibration mode {number} has no modal mass energy (omega^2 u^H M u = '
                         f'{stiffness_energy:.3g})')
    inverse += float(np.real(np.vdot(displacement, operators[1] @ displacement))) / stiffness_energy
    return _quality(inverse)


# ---- triangle meshes (the solid map's P1 / P2) ----
def _triangle_points(solver, label):
    """(dofs, kept map positions, reference rule, points (m, q, 2), weights (m, q)) of the solid window elements."""
    from ...fem.elements import element_geometry
    from ...fem.quadrature import triangle_rule
    dofs = solver.system.dofs
    solid = np.asarray(solver._solid, dtype=bool) & np.asarray(solver._window_elements, dtype=bool)
    keep = np.flatnonzero(solid[dofs.elements])
    if keep.size == 0:
        raise ValueError(f'{label}: no solid element in the window')
    rule = triangle_rule(min(2 * dofs.order + (1 if solver.axisymmetric else 0), 6))
    geometry = element_geometry(dofs.mesh, dofs.elements[keep], rule.points, dofs.geometry_order)
    weights = rule.weights[None, :] * np.abs(geometry.determinant)
    if solver.axisymmetric:
        weights = weights * solver.ring_angle * geometry.points[..., 0]
    return dofs, keep, rule, geometry.points, weights


def _triangle_parts(solver, dofs, displacement, reference_points):
    """[(values (m, q, c), Voigt strains (m, q, k))] per real part of a mode over every map element (small strain:
    fem.elasticity element_strains, azimuthal_element_strains for an order m >= 1, guided_element_strains for a
    guided (2.5D) solve at its k_z)."""
    from ...fem.elasticity import (GUIDED_COMPONENTS, azimuthal_element_strains, element_strains,
                                   guided_element_strains)
    wavenumber = solver.eigen_solve.info.get('axial_wavenumber')
    components = solver.system.components if wavenumber is None else GUIDED_COMPONENTS
    parts = []
    for part in _parts(displacement):
        nodal = part.reshape(-1, components)
        if wavenumber is not None:
            values, strains = guided_element_strains(dofs, nodal, reference_points, wavenumber)
        elif solver.azimuthal_order:
            values, strains = azimuthal_element_strains(dofs, nodal, reference_points, solver.azimuthal_order)[:2]
        else:
            values, strains = element_strains(dofs, nodal, reference_points, axisymmetric=solver.axisymmetric)
        parts.append((values, strains))
    return parts


def triangle_mode_weights(solver, number, weighting):
    """MechanicalBathSolver.mode_weights of a 2D SolidMechanicsFEMPhysics: quadrature points of degree 2 x order (+ 1
    axisymmetric) on the solid window elements (module header)."""
    label = solver._label()
    check_weighting(weighting, label)
    resonance = _resonance(solver, number, label)
    if solver._stiffness is None:
        raise ValueError(f'{label}: no assembled stiffness of the eigen-solve')
    dofs, keep, rule, points, weights = _triangle_points(solver, label)
    elements = dofs.elements[keep]
    parts = _triangle_parts(solver, dofs, resonance.displacement, rule.points)
    if weighting == 'kinetic':
        squared = sum(np.sum(values[keep] ** 2, axis=-1) for values, _ in parts)
        density = np.asarray(solver._density_values(), dtype=np.float64)[elements][:, None]
        return _checked(points, weights * (0.5 * float(resonance.omega) ** 2) * density * squared, label, weighting)
    energy = sum(solver._point_outputs(elements, strains[keep], False)['strain_energy_density']
                 for _, strains in parts)
    if weighting == 'dissipation':
        energy = energy * _dissipation_factor(np.asarray(solver._loss_factors(), dtype=np.float64)[elements],
                                              label)[:, None]
    return _checked(points, weights * energy, label, weighting)


def triangle_resonance_quality(solver, number):
    """MechanicalBathSolver.resonance_quality of a 2D SolidMechanicsFEMPhysics: Q of the damped pencil
    (mechanical_loss_factor K (1 + j eta), elastic PML radiation; inf undamped); piezoelectric: + the material losses,
    which its pencil does not carry (mode_energy.material_inverse_q)."""
    resonance = _resonance(solver, number, solver._label())
    lost = material_inverse_q(solver, resonance) if solver.piezoelectric else 0.0
    return _quality(_inverse(resonance.q_factor) + lost)


# ---- tetrahedron meshes (solid_mechanics_3d) ----
def _tetrahedra_refusals(solver, label):
    if solver.piezoelectric:
        raise ValueError(f'{label}: the mechanical bath is not available for a piezoelectric solid (its modes carry '
                         'the potential as a fourth dof per node)')


def tetrahedra_mode_weights(solver, number, weighting):
    """MechanicalBathSolver.mode_weights of a SolidMechanicsFEM3DPhysics: quadrature points of degree 2 x order on the
    solid window elements (module header; Voigt strains with engineering shear, 1/2 eps^T C eps)."""
    from ...fem.elasticity3d import element_strains_3d
    from ...fem.elements3d import tetrahedron_geometry
    from ...fem.quadrature3d import tetrahedron_rule
    label = solver._label()
    check_weighting(weighting, label)
    _tetrahedra_refusals(solver, label)
    resonance = _resonance(solver, number, label)
    if solver._stiffness is None or solver._solid is None:
        raise ValueError(f'{label}: no assembled stiffness of the eigen-solve')
    system = solver.system
    mesh = solver.domain.mesh
    solid = np.asarray(to_host(solver._solid), dtype=bool) & np.asarray(mesh.window_elements(), dtype=bool)
    elements = np.flatnonzero(solid)
    if elements.size == 0:
        raise ValueError(f'{label}: no solid element in the window')
    rule = tetrahedron_rule(2 * int(solver.order))
    geometry = tetrahedron_geometry(mesh, elements)
    points = geometry.points(rule.points)                                   # (m, q, 3)
    weights = rule.weights[None, :] * np.abs(geometry.determinant)[:, None]
    if system.full.isoparametric:   # the curved elements of the solid: their P2 map at the same rule points
        from ...fem.curved3d import curved_geometry
        rows = np.flatnonzero(mesh.curved_elements()[elements])
        bent = curved_geometry(mesh, elements[rows], rule.points)
        points[rows], weights[rows] = bent.positions, rule.weights[None, :] * np.abs(bent.determinant)
    n_vector = 3 * system.n_dofs
    parts = []
    for part in _parts(resonance.displacement):
        if part.size < n_vector:
            raise ValueError(f'{label}: mode {number} has {part.size} entries, fewer than the {n_vector} displacement '
                             'dofs')
        parts.append(element_strains_3d(system.full, part[:n_vector].reshape(-1, 3), rule.points, elements=elements))
    if weighting == 'kinetic':
        squared = sum(np.sum(np.asarray(to_host(values), dtype=np.float64) ** 2, axis=-1) for values, _ in parts)
        density = _host(solver.domain.materials.rho)[elements][:, None]
        return _checked(points, weights * (0.5 * float(resonance.omega) ** 2) * density * squared, label, weighting)
    stiffness = np.asarray(to_host(solver._stiffness), dtype=np.float64)[elements]   # (m, 6, 6)
    energy = sum(0.5 * np.einsum('mqi,mij,mqj->mq', strains, stiffness, strains)
                 for strains in (np.asarray(to_host(strains), dtype=np.float64) for _, strains in parts))
    if weighting == 'dissipation':
        energy = energy * _dissipation_factor(np.asarray(solver._loss_factors(), dtype=np.float64)[elements],
                                              label)[:, None]
    return _checked(points, weights * energy, label, weighting)


def tetrahedra_resonance_quality(solver, number):
    """MechanicalBathSolver.resonance_quality of a SolidMechanicsFEM3DPhysics: Q of the damped pencil
    (mechanical_loss_factor, elastic PML, resistive electrode loads) with the squeeze-film gas damping, 1 / Q += 1 /
    Q_gas (inf undamped); piezoelectric: + the material losses (mode_energy.material_inverse_q)."""
    label = solver._label()
    resonance = _resonance(solver, number, label)
    gas = gas_inverses(solver, len(solver.eigen_solve.resonances))[number - 1]
    lost = material_inverse_q(solver, resonance) if solver.piezoelectric else 0.0
    return _quality(_inverse(resonance.q_factor) + gas + lost)
