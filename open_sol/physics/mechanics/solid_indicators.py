"""Error indicators of the solids beyond the linear triangles, by solver: tetrahedron_indicator (solid_mechanics_3d on
tetrahedra), brick_indicator (its tensor bricks, per axis) and nonlinear_solid_indicator (nonlinear_solid and
nonlinear_solid_3d: nominal tractions of the committed state). The jumps themselves: traction_jumps.py. Host numpy."""
# Nonlinear solids: the element traction on a facet is P N, P the first Piola-Kirchhoff stress: P = J sigma F^-T at the
# integration points of finite-strain laws, P = sigma for the small-strain ones (their weak form integrates sigma over
# the undeformed body). The laws keep their history at the integration points only, so P is carried to the facets by the
# least-squares polynomial of degree order - 1 per element (P1: the mean; axisymmetric P1: linear, the hoop stress
# varies inside), the degree the stress of a P1 / P2 displacement can resolve: with the linear_elastic law and straight
# elements this is the element's own stress exactly.
# Compliance 1 / c_K: the law's longitudinal stiffness at the reference state x the secant ratio r = q / (3 G eps_eq)
# (q von Mises stress, eps_eq = sqrt(2/3 e : e) of the total strain deviator, element means), within [SECANT_FLOOR, 1]:
# in a yielded, crept or relaxed element the same traction jump costs a larger strain error than in an elastic one.
# linear_elastic: r = 1. A scale, not a bound: a hydrostatic jump is weighted with it too.
import numpy as np

from ...core.backend import to_host
from ...core.error_indicators import axis_face_jumps, compliance
from ...core.model_check import model_check_of
from ...fem.elasticity3d import VOIGT_PAIRS, _voigt_of_gradient
from ...fem.indicators3d import lagrange_on_faces
from . import constitutive
from .interface_terms import SurfaceTerm
from .pressure_load import PressureLoad
from .traction_jumps import KnownTractions, traction_indicator

SECANT_FLOOR = 1e-3


# ---- linear, tetrahedra ----
def tetrahedron_indicator(solver) -> np.ndarray:
    """eta^2 (n_elements,) of a SolidMechanicsFEMPhysics3D after a static solve (nominal tractions F S n after a
    geometrically nonlinear one)."""
    system, label = solver.system, solver._label()
    if solver._shows_mode or solver._shows_harmonic or system.n_solves == 0:
        raise ValueError(f'{label}: the error indicator needs a static solve (not a vibration mode or a frequency '
                         'response)')
    refused = [text for text, flag in (
        ('process steps', solver.process_steps is not None), ('piezoelectric', solver.piezoelectric),
        ('periodic axes (Bloch cells)', system.bloch is not None),
        ('an effective cell', solver.effective_cell is not None),
        ('an electrostatic_transducer', solver.electrostatic_bias is not None)) if flag]
    if refused:
        raise ValueError(f"{label}: the error indicator does not know {', '.join(refused)}: refine by mesh sizes")
    solver._refuse_connectors('the error indicator')
    full, solid, finite = system.full, solver._solid, solver._output_green_lagrange
    known = KnownTractions(full, system.unknown)
    for faces, traction in solver._tractions:
        known.add_traction(faces, traction)
    if solver._coupled_traction is not None:
        faces, values = solver._coupled_traction
        known.add_traction(faces, np.stack([np.asarray(value, dtype=np.float64) for value in values], axis=1))
    for faces, pressure in solver._pressures:
        known.add_pressure(solver._exposed_faces(faces)[0], pressure)
    for term in system.surface_terms:
        known.add_surface_term(term, solver._temperature_change())

    def traction(sides, side, rows):
        gradient = lagrange_on_faces(full, system.unknown, sides, side, rows)[1]
        outputs = solver._point_outputs(sides.elements[rows, side], _voigt_of_gradient(gradient, green_lagrange=finite),
                                        solver._output_thermal, prestress=solver._output_prestress)
        normal = sides.normals[rows]
        result = np.zeros(normal.shape)
        for row, column in VOIGT_PAIRS:
            stress = outputs[f'stress_{"xyz"[min(row, column)]}{"xyz"[max(row, column)]}']
            result[..., row] += stress * normal[..., column]
            if row != column:
                result[..., column] += stress * normal[..., row]
        if finite:   # P n = (I + H) S n
            result = result + np.einsum('kqcd,kqd->kqc', gradient, result)
        return result

    stiffness = (solver._stiffness[:, 0, 0] + solver._stiffness[:, 1, 1] + solver._stiffness[:, 2, 2]) / 3.0
    return traction_indicator(full, solid, np.where(solid, compliance(stiffness), 0.0), traction, known, system.held,
                              split=system.interface_split)


# ---- linear, tensor bricks ----
def brick_indicator(solver) -> np.ndarray:
    """eta^2 parts (3, nx, ny, nz) of the window cells of a SolidMechanics3DPhysics: the jumps of the cell-centre
    tractions across the faces between two solid cells (the outline is not counted, as on 2D tensor meshes), weighted
    1 / (lambda + 2 mu)."""
    shown = solver._shown
    if shown is None or solver._shows_mode:
        raise ValueError(f'{solver.system.label()}: the traction-jump error indicator needs a static solve')
    system = solver.system
    window = system.window
    stress = {name: np.asarray(to_host(solver.output(f'stress_{name}')[window]), dtype=np.float64)
              for name in ('xx', 'yy', 'zz', 'xy', 'xz', 'yz')}
    solid = np.asarray(to_host(solver._solid), dtype=bool)
    grid = system.widths_host
    widths = [grid[axis].reshape([-1 if other == axis else 1 for other in range(3)]) for axis in range(3)]
    lower = [tuple(slice(None, -1) if other == axis else slice(None) for other in range(3)) for axis in range(3)]
    upper = [tuple(slice(1, None) if other == axis else slice(None) for other in range(3)) for axis in range(3)]
    cell = compliance(to_host(shown.lame_lambda) + 2.0 * np.asarray(to_host(shown.mu), dtype=np.float64))
    return axis_face_jumps(
        ((stress['xx'], stress['xy'], stress['xz']), (stress['xy'], stress['yy'], stress['yz']),
         (stress['xz'], stress['yz'], stress['zz'])),
        [solid[lower[axis]] & solid[upper[axis]] for axis in range(3)], widths,
        [widths[1] * widths[2], widths[0] * widths[2], widths[0] * widths[1]], [cell] * 3)


# ---- nonlinear ----
def _nominal_stress(solver) -> np.ndarray:
    """(n_points, d, d) in-plane (3D: full) first Piola-Kirchhoff stress of the committed state."""
    cauchy, deformation = solver._cauchy, solver._deformation
    volumetric = deformation.shape[1] == constitutive.FULL
    size = 3 if volumetric else 2
    nominal = np.array(cauchy[:, :size, :size])
    for group in solver._points.groups:
        if not group.law.finite:
            continue
        rows = slice(None) if group.rows is None else group.rows
        stress, gradient = cauchy[rows], deformation[rows]
        if volumetric:   # sigma cof F, the rows of the cofactor by cross products
            first, second, third = (gradient[:, 3 * axis:3 * axis + 3] for axis in range(3))
            cofactor = np.stack([np.cross(second, third), np.cross(third, first), np.cross(first, second)], axis=1)
        else:
            xx, xy, yx, yy, zz = (gradient[:, column] for column in range(5))
            cofactor = np.stack([np.stack([yy, -yx], axis=1), np.stack([-xy, xx], axis=1)],
                                axis=1) * zz[:, None, None]
        nominal[rows] = np.einsum('nij,njk->nik', stress[:, :size, :size], cofactor)
    return nominal


def _element_polynomials(solver, values, linear) -> np.ndarray:
    """(n_elements of the mesh, 1 + d, d, d) coefficients on (1, xi, ...) of the least-squares polynomials per element
    through point values (n_points, d, d); linear False: the means (constants)."""
    assembler, size = solver._assembler, values.shape[-1]
    result = np.zeros((solver.domain.n_elements, 1 + size, size, size))

    def fit(elements, points, rows):
        basis = np.ones((len(points), 1)) if not linear else np.column_stack([np.ones(len(points)), points])
        local = values[rows].reshape(len(elements), len(points), size, size)
        result[elements, :basis.shape[1]] = np.einsum('bq,mqij->mbij', np.linalg.pinv(basis), local, optimize=True)

    if size == 3:
        fit(assembler.elements, assembler.rule.points, slice(None))
        return result
    dofs = solver.system.dofs
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    nodes = np.concatenate([corners] + ([0.5 * (np.roll(corners, -1, axis=0) + np.roll(corners, -2, axis=0))]
                                        if dofs.order == 2 else []))
    for positions, basis, gradients, _, _, _, offset in assembler.groups:
        count = gradients.shape[0] * gradients.shape[1]
        fit(dofs.elements[positions], basis @ nodes, slice(offset, offset + count))   # the rule's reference points
    return result


def _nonlinear_compliance(solver) -> np.ndarray:
    """(n_elements,) 1 / c_K of the committed state (module header), 0 off the solid."""
    assembler, moduli = solver._assembler, solver._reference_moduli()
    rows = (0, 4, 8) if moduli.shape[1] == constitutive.FULL else (0, 3)   # xx, yy[, zz] of the F layout
    stiffness = assembler.element_means(np.mean([moduli[:, row, row] for row in rows], axis=0))
    if solver._points.linear_elastic:
        return compliance(stiffness)
    deviator = constitutive._deviator(solver._points.strains(solver._deformation))
    strain = assembler.element_means(np.sqrt(2.0 / 3.0) * constitutive._norm(deviator))
    stress = assembler.element_means(constitutive.von_mises(solver._cauchy))
    elastic = 3.0 * assembler.element_means(moduli[:, 1, 1]) * strain   # row 1: xy
    secant = np.where(elastic > 0.0, stress / np.where(elastic > 0.0, elastic, 1.0), 1.0)
    return compliance(stiffness) / np.clip(secant, SECANT_FLOOR, 1.0)


def nonlinear_solid_indicator(solver) -> np.ndarray:
    """eta^2 (n_elements,) of the last converged state of a NonlinearSolidPhysics / NonlinearSolid3DPhysics (module
    header); the facets of contact pairs count nothing (reported once)."""
    label, system = solver._label(), solver.system
    if not solver._solved:
        raise ValueError(f'{label}: the error indicator needs a solve first')
    volumetric = solver._deformation.shape[1] == constitutive.FULL
    dofs = system.full if volumetric else system.dofs
    t = solver.time if solver.stepping else solver._load_time
    known = KnownTractions(dofs, solver._u, solver._v if solver.dynamic else None)
    for facets, *functions in solver._tractions:
        functions = functions[0] if volumetric else functions
        known.add_traction(facets, [float(function(t)) for function in functions])
    for contact in solver.contacts:
        if isinstance(contact, PressureLoad):
            known.add_pressure_load(contact)
        elif isinstance(contact, SurfaceTerm):
            known.add_surface_term(contact, solver._rise)
        else:
            known.add_contact(contact, t)
    coefficients = _element_polynomials(solver, _nominal_stress(solver), dofs.order == 2 or solver.axisymmetric)

    def traction(sides, side, rows):
        local, reference = coefficients[sides.elements[rows, side]], sides.reference_points(side, rows)
        stress = local[:, None, 0] + np.einsum('kqa,kaij->kqij', reference, local[:, 1:], optimize=True)
        return np.einsum('kqij,kqj->kqi', stress, sides.normals[rows])

    held = system.held if volumetric else system.held[dofs.global_ids]
    result = traction_indicator(dofs, solver._solid, _nonlinear_compliance(solver), traction, known, held,
                                split=system.interface_split, axisymmetric=solver.axisymmetric)
    if known.left_out:
        model_check_of(solver.domain).warn(
            f"{label}: the error indicator leaves out the surfaces of {', '.join(known.left_out)}",
            'the traction there is not known on the mesh facets: the elements beside them are judged by their other '
            'edges or faces; give the contact surface its own mesh size', key=(solver.name, 'error indicator'))
    return result
