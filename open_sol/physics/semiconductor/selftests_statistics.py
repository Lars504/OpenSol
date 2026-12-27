"""Carrier-model self-tests of drift_diffusion (no model run: the host float64 modules directly): F_1/2 and its inverse
against quadrature and the exact F(0) values, degenerate and incompletely ionised neutrality against closed forms, and
the assembled Newton Jacobian against central differences of the residual and, with a gpu, against the device kernels
(device_newton): Fermi-Dirac, incomplete ionisation and a heterojunction at once. Registered by
definition._selftest_cases."""
import math

import numpy as np

from ...core.constants import K_B, ELEMENTARY_CHARGE
from ...model.schema import SelfTestCase

_VT = K_B * 300.0 / ELEMENTARY_CHARGE
# exact values at eta = 0 of the normalised integrals: (1 - 2^-j) zeta(j + 1), j = 1/2 and -1/2
_F_HALF_ZERO = 0.7651470246254079
_F_MINUS_HALF_ZERO = 0.6048986434216305
_SILICON = {'n_intrinsic': 1.0e16, 'dos_conduction': 2.86e25, 'dos_valence': 3.10e25, 'electron_affinity': 4.05,
            'band_gap': 1.124, 'donor_ionization_energy': 0.045, 'acceptor_ionization_energy': 0.045}


def _label():
    return 'drift_diffusion selftest'


def _quadrature_half(eta):
    """F_1/2(eta) by scipy quad (normalised), split at the Fermi edge."""
    from scipy.integrate import quad
    edge = max(eta, 0.0)

    def integrand(x):
        return math.sqrt(x) * math.exp(-np.logaddexp(0.0, x - eta))

    total = 0.0
    for lower, upper in ((0.0, edge), (edge, edge + 80.0)):
        if upper > lower:
            total += quad(integrand, lower, upper, epsabs=0.0, epsrel=1e-13, limit=400)[0]
    return 2.0 / math.sqrt(math.pi) * total


def _check_fermi_half(results_by_name):
    """Largest relative error of F_1/2 against quadrature on -12..80, of F(0) / F_-1/2(0) against the exact values,
    of F_-1/2 against a central difference of F_1/2, and of the inverse round trip in eta."""
    from .fermi_dirac import fermi_half, fermi_minus_half, inverse_fermi_half
    eta = np.concatenate([np.linspace(-12.0, 80.0, 185), [-2.0, 36.0, 1e-9 - 2.0, 36.0 - 1e-9]])
    numeric = fermi_half(eta)
    reference = np.array([_quadrature_half(float(value)) for value in eta])
    errors = {'quadrature': float(np.max(np.abs(numeric / reference - 1.0))),
              'F_half_0': abs(float(fermi_half(np.array([0.0]))[0]) / _F_HALF_ZERO - 1.0),
              'F_minus_half_0': abs(float(fermi_minus_half(np.array([0.0]))[0]) / _F_MINUS_HALF_ZERO - 1.0)}
    step = 1e-5
    difference = (fermi_half(eta + step) - fermi_half(eta - step)) / (2.0 * step)
    errors['derivative'] = float(np.max(np.abs(difference / fermi_minus_half(eta) - 1.0)))
    round_trip = inverse_fermi_half(np.log(numeric))
    errors['inverse'] = float(np.max(np.abs(round_trip - eta) / np.maximum(1.0, np.abs(eta))))
    tolerances = {'quadrature': 2e-9, 'F_half_0': 2e-9, 'F_minus_half_0': 2e-8, 'derivative': 1e-7, 'inverse': 1e-11}
    return _scaled(errors, tolerances)


def _scaled(errors, tolerances, tolerance=1e-9):
    """Check dict of the largest error / own tolerance, mapped onto `tolerance`."""
    ratios = {name: errors[name] / tolerances[name] for name in errors}
    finite = all(math.isfinite(value) for value in ratios.values())
    error = max(ratios.values()) * tolerance if finite else float('nan')
    return {'measured': error, 'expected': 0.0, 'error': error, 'tolerance': tolerance,
            'details': {'errors': errors, 'tolerances': tolerances}}


def _statistics(models, donors, acceptors, material=None):
    """CarrierStatistics of one site per entry of donors / acceptors [1/m^3] in silicon (or `material` values)."""
    from .carrier_models import CarrierStatistics, band_parameters
    values = {name: np.full(len(donors), value) for name, value in (material or _SILICON).items()}
    semiconductor = np.ones(len(donors), dtype=bool)
    bands = band_parameters(values, semiconductor, models, _VT, _label)
    scale = float(max(np.max(donors), np.max(acceptors), np.max(bands['n_intrinsic'])))
    return CarrierStatistics(models, bands, np.asarray(donors, dtype=float), np.asarray(acceptors, dtype=float),
                             semiconductor, scale, _label), scale


def _check_neutrality(results_by_name):
    """Charge-neutral equilibrium (CarrierStatistics.neutral) against closed forms in silicon at 300 K: degenerate n-type
    (N_D 1e26, Fermi-Dirac: n = N_D, eta_n = F_1/2^-1(N_D / N_c) by quadrature and bisection), incompletely ionised
    n-type (N_D 1e23 / 1e24, Boltzmann: n (1 + g e^(dE / kT) n / N_c) = N_D) and p-type (N_A 1e24, g 4), and the
    Boltzmann full-ionisation closed form n = N_D / 2 + sqrt(N_D^2 / 4 + n_i^2)."""
    from scipy.optimize import brentq

    from .carrier_models import BOLTZMANN, FERMI_DIRAC, CarrierModels
    errors = {}
    # degenerate, full ionisation
    statistics, scale = _statistics(CarrierModels(FERMI_DIRAC), [1e26], [0.0])
    u, n, p = statistics.neutral()
    terms = statistics.terms(n, p)
    target = 1e26 / _SILICON['dos_conduction']
    eta_reference = brentq(lambda eta: _quadrature_half(eta) - target, 0.0, 20.0, xtol=1e-14, rtol=1e-14)
    errors['degenerate_density'] = abs(float(n[0] - p[0]) * scale / 1e26 - 1.0)
    errors['degenerate_eta'] = abs(float(terms.eta_n[0]) - eta_reference)
    # incomplete ionisation, Boltzmann
    for donors in (1e23, 1e24):
        statistics, scale = _statistics(CarrierModels(BOLTZMANN, incomplete_ionization=True), [donors], [0.0])
        u, n, p = statistics.neutral()
        a = 2.0 * math.exp(_SILICON['donor_ionization_energy'] / _VT) / _SILICON['dos_conduction']
        expected = 2.0 * donors / (1.0 + math.sqrt(1.0 + 4.0 * a * donors))
        errors[f'ionised_donors_{donors:g}'] = abs(float(n[0]) * scale / expected - 1.0)
    statistics, scale = _statistics(CarrierModels(BOLTZMANN, incomplete_ionization=True), [0.0], [1e24])
    u, n, p = statistics.neutral()
    a = 4.0 * math.exp(_SILICON['acceptor_ionization_energy'] / _VT) / _SILICON['dos_valence']
    expected = 2.0e24 / (1.0 + math.sqrt(1.0 + 4.0 * a * 1e24))
    errors['ionised_acceptors_1e24'] = abs(float(p[0]) * scale / expected - 1.0)
    terms = statistics.terms(n, p)
    errors['ionised_fraction_1e24'] = abs(float(terms.ionized_acceptors[0]) * scale / 1e24 - expected / 1e24)
    # Boltzmann, full ionisation (the classic closed form)
    statistics, scale = _statistics(CarrierModels(), [1e22], [0.0])
    u, n, p = statistics.neutral()
    errors['boltzmann'] = abs(float(n[0]) * scale / (0.5e22 + math.sqrt(0.25e44 + 1e32)) - 1.0)
    tolerances = {name: 1e-10 for name in errors}
    tolerances['degenerate_eta'] = 1e-8
    return _scaled(errors, tolerances)


def _triangle_mesh(columns, rows, spacing, jitter=0.0):
    """fem TriangleMesh of columns x rows squares of `spacing`, each split along alternating diagonals; interior nodes
    shifted by up to jitter x spacing per axis (deterministic) so the elements are general triangles."""
    from ...fem.mesh import build_triangle_mesh
    i, j = np.meshgrid(np.arange(columns + 1), np.arange(rows + 1), indexing='ij')
    node = i * (rows + 1) + j
    points = np.stack([i.ravel(), j.ravel()], axis=1).astype(np.float64) * spacing
    interior = np.flatnonzero(((i > 0) & (i < columns) & (j > 0) & (j < rows)).ravel())
    points[interior, 0] += jitter * spacing * np.sin(1.7 * interior)
    points[interior, 1] += jitter * spacing * np.cos(2.3 * interior)
    triangles = []
    for a in range(columns):
        for b in range(rows):
            corner = (node[a, b], node[a + 1, b], node[a + 1, b + 1], node[a, b + 1])
            if (a + b) % 2 == 0:
                triangles += [(corner[0], corner[1], corner[2]), (corner[0], corner[2], corner[3])]
            else:
                triangles += [(corner[0], corner[1], corner[3]), (corner[1], corner[2], corner[3])]
    return build_triangle_mesh(points, np.array(triangles), window=(0.0, 0.0, columns * spacing, rows * spacing))


def _tetrahedron_mesh(spacing, jitter):
    """fem TetrahedronMesh: Kuhn split of a 3 x 2 x 1 plate of cubes of `spacing` (24 nodes, 36 tetrahedra), every
    node shifted by up to jitter x spacing per axis (deterministic; the window stays the box, which holds every
    centroid) so the elements are general tetrahedra."""
    from ...fem.mesh3d import build_tetrahedron_mesh, structured_box_mesh
    base = structured_box_mesh(np.arange(4) * spacing, np.arange(3) * spacing, np.arange(2) * spacing)
    index = np.arange(base.n_points)
    shift = jitter * spacing * np.stack([np.sin(1.7 * index), np.cos(2.3 * index), np.sin(0.9 * index + 0.4)], axis=1)
    return build_tetrahedron_mesh(base.points + shift, base.tets, window=base.window)


def _triangle_test_system(models, mobility=False, tetrahedra=False, field_generation=True):
    """The heterojunction of _test_system on a jittered 3 x 2 triangle plate (12 nodes, 2 nm squares): n+ silicon
    elements left of x = 3 nm, the wider-gap p material right of it, a contact on element 0, Auger; impact ionisation
    (Chynoweth) and band-to-band tunnelling on every element (element-based; not without field_generation), with the
    coefficients of _test_system;
    mobility: Caughey-Thomas saturation on every element too. tetrahedra: the same on the jittered 3 x 2 x 1 Kuhn plate
    of 2 nm cubes (TetDriftDiffusionSystem). Inputs set (no solve)."""
    from .carrier_models import CHYNOWETH
    from .drift_diffusion_fem import FEMDriftDiffusionSystem
    from .drift_diffusion_tet import TetDriftDiffusionSystem
    from ...solvers.sparse_direct import SparseDirectSolver
    if tetrahedra:
        mesh, system_class = _tetrahedron_mesh(2e-9, 0.05), TetDriftDiffusionSystem
    else:
        mesh, system_class = _triangle_mesh(3, 2, 2e-9, jitter=0.12), FEMDriftDiffusionSystem
    elements = mesh.n_elements
    system = system_class(mesh, _label, linear_solver=SparseDirectSolver(back_end='scipy_splu', backend='cpu'))
    system.set_carrier_models(models)
    everywhere = np.ones(elements, dtype=bool)
    if mobility:
        system.set_field_mobility(everywhere, 1.07e5, 8.37e4, 1.109, 1.213)
    if field_generation:
        system.set_impact_ionization(everywhere, CHYNOWETH, (1e9, 1e7, 5e8, 2e7))
        system.set_band_to_band_tunneling(everywhere, 1e15, 1e7, 2.5)
    left = mesh.centroids()[:, 0] < 3e-9
    system.add_doping(np.where(left, 3e25, 0.0), np.where(left, 0.0, 2e24))
    system.set_auger(everywhere, 2.8e-43, 9.9e-44)
    contact = np.zeros(elements, dtype=bool)
    contact[0] = True
    system.add_contact('corner', contact, 0.0)
    materials = {'eps_dc_xx': np.full(elements, 11.7), 'eps_dc_yy': np.full(elements, 11.7),
                 'eps_dc_zz': np.full(elements, 11.7),
                 'mobility_n': np.where(left, 0.135, 0.08), 'mobility_p': np.where(left, 0.048, 0.03),
                 'lifetime_n': np.full(elements, 1e-8), 'lifetime_p': np.full(elements, 2e-8),
                 'radiative_recombination': np.full(elements, 1.1e-20)}
    for name, value in _SILICON.items():
        materials[name] = np.full(elements, value)
    materials['electron_affinity'] = np.where(left, 4.05, 3.90)
    materials['band_gap'] = np.where(left, 1.124, 1.30)
    materials['dos_conduction'] = np.where(left, 2.86e25, 1.5e25)
    system.set_inputs(materials, np.full(elements, 1e26), _VT)
    return system


def _test_system(models, mobility=False, field_generation=False, thermionic=False, trap_tunneling=False, rows=1,
                 schottky=False):
    """An 8-cell 1D tensor system (2 nm cells): heterojunction of silicon (cells 0-3) and a wider-gap, lower-affinity
    material (4-7), n+ | p doping, an ohmic contact on cell 0, Auger, generation; inputs set (no solve). field_generation:
    impact ionisation and band-to-band tunnelling on every face, with coefficients that make them comparable to the
    SG and SRH terms at the ~2e7 V/m of _test_state (silicon values would be invisible next to them). thermionic:
    thermionic_emission on every cell (the heterojunction face 3-4 switches to the Richardson flux). trap_tunneling:
    trap_assisted_tunneling (m* 0.25 / 0.4) on every cell. rows 2: the same 8 cells as 4 x 2 cells of 2 nm (flat
    order, so the state varies along both axes and the site field has two components). schottky: the contact is a
    schottky_contact (Phi_B 0.6 eV; its face 0-1 switches to the Richardson flux; band_edges only)."""
    from ...solvers.sparse_direct import SparseDirectSolver
    from .carrier_models import CHYNOWETH
    from .drift_diffusion import DriftDiffusionSystem
    cells = 8
    height = np.full(1, 1e-6) if rows == 1 else np.full(rows, 2e-9)
    system = DriftDiffusionSystem(np.full(cells // rows, 2e-9), height, label=_label,
                                  linear_solver=SparseDirectSolver(back_end='scipy_splu', backend='cpu'))
    system.set_carrier_models(models)
    if mobility:   # Arora doping mobility (no Jacobian term) and Caughey-Thomas saturation on every face
        system.set_doping_mobility(np.ones(cells, dtype=bool), "arora")
        system.set_field_mobility(np.ones(cells, dtype=bool), 1.07e5, 8.37e4, 1.109, 1.213)
    if field_generation:
        system.set_impact_ionization(np.ones(cells, dtype=bool), CHYNOWETH, (1e9, 1e7, 5e8, 2e7))
        system.set_band_to_band_tunneling(np.ones(cells, dtype=bool), 1e15, 1e7, 2.5)
    if thermionic:
        system.set_thermionic_emission(np.ones(cells, dtype=bool), 1.12e6, 3.2e5)
    if trap_tunneling:
        system.set_trap_assisted_tunneling(np.ones(cells, dtype=bool), 0.25, 0.4)
    left = np.arange(cells) < cells // 2
    system.add_doping(np.where(left, 3e25, 0.0), np.where(left, 0.0, 2e24))
    system.set_auger(np.ones(cells, dtype=bool), 2.8e-43, 9.9e-44)
    contact = np.zeros(cells, dtype=bool)
    contact[0] = True
    system.add_contact('left', contact, 0.0)
    if schottky:
        system.set_schottky(0, 0.6, 1.12e6, 3.2e5)
    materials = {'eps_dc_xx': np.full(cells, 11.7), 'eps_dc_yy': np.full(cells, 11.7),
                 'mobility_n': np.where(left, 0.135, 0.08), 'mobility_p': np.where(left, 0.048, 0.03),
                 'lifetime_n': np.full(cells, 1e-8), 'lifetime_p': np.full(cells, 2e-8),
                 'radiative_recombination': np.full(cells, 1.1e-20)}
    for name, value in _SILICON.items():
        materials[name] = np.full(cells, value)
    materials['electron_affinity'] = np.where(left, 4.05, 3.90)
    materials['band_gap'] = np.where(left, 1.124, 1.30)
    materials['dos_conduction'] = np.where(left, 2.86e25, 1.5e25)
    system.set_inputs(materials, np.full(cells, 1e26), _VT)
    return system


def _test_state(system):
    """A scaled state far from equilibrium: degenerate electrons on the left, potential and holes varying."""
    from .drift_diffusion import COMPONENTS
    from .fermi_dirac import fermi_half
    cells = system.n_cells
    position = np.linspace(0.0, 1.0, cells)
    state = np.empty((cells, COMPONENTS))
    state[:, 0] = 3.0 - 9.0 * position + 0.7 * np.sin(7.0 * position)
    state[:, 1] = 2.86e25 * fermi_half(4.3 - 14.0 * position) / system.scale   # eta clear of the -2 join
    state[:, 2] = 3.10e25 * fermi_half(-18.0 + 20.0 * position) / system.scale
    return state


def _dense(system, values, layout, components, pinned_rows):
    """Dense Jacobian of COO values in `layout` order (free rows; pinned rows left 0)."""
    pattern = system._pattern(layout, components, pinned_rows)
    data = np.bincount(pattern.slots, values, pattern.nnz + 1)[:pattern.nnz]
    dense = np.zeros((pattern.size, pattern.size))
    dense[pattern.slot_rows, pattern.indices] = data
    dense[pinned_rows] = 0.0
    return dense


def _difference_error(analytic, residual, state, pinned_rows, relative_columns):
    """max over free rows of |(J - J_fd) s| / max |J_fd s| of the row (central differences: relative steps 1e-6 on the
    carrier columns, absolute 1e-6 on the potential columns). s is the column scale: the carrier value on carrier
    columns (Newton updates carriers relatively), 1 on potential columns. Unscaled, a minority carrier column (p ~1e-7)
    in an O(1) row is resolved only to eps / (1e-6 p) ~ 1e-3 by round-off; scaled, every column to ~eps / 1e-6.
    Returns (error, (row, column) of the worst entry in unknown numbering)."""
    flat = state.ravel()
    column_scale = np.where(relative_columns, np.abs(flat), 1.0)
    numeric = np.zeros_like(analytic)
    for column in range(flat.size):
        step = 1e-6 * column_scale[column]
        plus, minus = flat.copy(), flat.copy()
        plus[column] += step
        minus[column] -= step
        numeric[:, column] = (residual(plus) - residual(minus)) / (2.0 * step)
    free = ~pinned_rows
    scaled_numeric = numeric[free] * column_scale
    scaled_error = np.abs(analytic[free] - numeric[free]) * column_scale
    scale = np.max(np.abs(scaled_numeric), axis=1)
    relative = scaled_error / np.where(scale > 0.0, scale, 1.0)[:, None]
    row, column = np.unravel_index(int(np.argmax(relative)), relative.shape)
    return float(relative[row, column]), (int(np.flatnonzero(free)[row]), int(column))


def _jacobian_cases():
    """(name, carrier models, _test_system options) of the Jacobian check."""
    from .carrier_models import BAND_EDGES, BOLTZMANN, FERMI_DIRAC, INTRINSIC_DENSITY, CarrierModels
    return (
        ('fermi_dirac_ionization_band_edges', CarrierModels(FERMI_DIRAC, True, BAND_EDGES), {}),
        ('boltzmann_intrinsic_density', CarrierModels(BOLTZMANN, False, INTRINSIC_DENSITY), {}),
        ('boltzmann_field_mobility', CarrierModels(), {'mobility': True}),
        ('fermi_dirac_impact_tunneling', CarrierModels(FERMI_DIRAC, True, BAND_EDGES),
         {'mobility': True, 'field_generation': True}),
        ('boltzmann_impact_tunneling', CarrierModels(), {'field_generation': True}),
        ('fermi_dirac_thermionic', CarrierModels(FERMI_DIRAC, True, BAND_EDGES), {'thermionic': True}),
        ('boltzmann_band_edges_thermionic', CarrierModels(BOLTZMANN, False, BAND_EDGES), {'thermionic': True}),
        ('boltzmann_trap_tunneling', CarrierModels(), {'trap_tunneling': True}),
        ('fermi_dirac_schottky', CarrierModels(FERMI_DIRAC, True, BAND_EDGES), {'schottky': True}),
        ('boltzmann_band_edges_schottky', CarrierModels(BOLTZMANN, False, BAND_EDGES), {'schottky': True}),
        ('fermi_dirac_trap_tunneling_2d', CarrierModels(FERMI_DIRAC, True, BAND_EDGES),
         {'trap_tunneling': True, 'rows': 2, 'field_generation': True}),
        ('boltzmann_triangle_field_generation', CarrierModels(), {'triangles': True}),
        ('boltzmann_tetrahedra_field_generation', CarrierModels(),
         {'triangles': True, 'tetrahedra': True, 'mobility': True}),
        # transient step term c dS / dx (S with ionised dopants): c ~ the SG / SRH diagonal of the 2 nm cells
        ('fermi_dirac_ionization_transient', CarrierModels(FERMI_DIRAC, True, BAND_EDGES), {'time_term': 1e12}),
        ('boltzmann_transient', CarrierModels(), {'time_term': 1e12}),
        ('fermi_dirac_triangle_transient', CarrierModels(FERMI_DIRAC, True, BAND_EDGES),
         {'triangles': True, 'mobility': True, 'time_term': 1e12}),
        ('fermi_dirac_tetrahedra_transient', CarrierModels(FERMI_DIRAC, True, BAND_EDGES),
         {'triangles': True, 'tetrahedra': True, 'mobility': True, 'time_term': 1e12}),
        # covered by the device kernels: ionisation without degeneracy, face lists of varying degree
        ('boltzmann_ionization_band_edges', CarrierModels(BOLTZMANN, True, BAND_EDGES), {}),
        ('boltzmann_triangle', CarrierModels(), {'triangles': True, 'field_generation': False}),
        ('fermi_dirac_tetrahedra_mobility_transient', CarrierModels(FERMI_DIRAC, True, BAND_EDGES),
         {'triangles': True, 'tetrahedra': True, 'mobility': True, 'field_generation': False, 'time_term': 1e12}),
    )


# device kernels against the host assembly: relative to the row's sum of |J_ij| s_j (round-off of both, the 1e-13 update
# limit of the inverse F_1/2 times the ~10 V_T face arguments); per entry (cancelling recombination derivatives: up to
# ~1e5 x that); the damped update (one exp / log1p per entry)
_DEVICE_SYSTEM_TOLERANCE, _DEVICE_ENTRY_TOLERANCE, _DEVICE_UPDATE_TOLERANCE = 1e-11, 1e-7, 1e-12
_DEVICE_GENERATION = 1e12   # [1/s] scaled generation added there: the 3 / s of _test_system is below round-off


def _device_errors(system, state, generation):
    """{quantity: error} of the device kernels (device_newton) against the host route in `state`: residual and CSR
    values of the full variant, the residual of the residual-only one, and one damped update of a made-up solution
    (its reported error and the new state)."""
    from .device_newton import DeviceNewtonWork
    from .drift_diffusion import _HostNewtonWork, COMPONENTS
    generation = generation + _DEVICE_GENERATION
    host = _HostNewtonWork(system, state, state, generation)
    device = DeviceNewtonWork(system, state, state, generation)
    residual, coo_values = system._coupled_system(state, generation)
    residual[system.pinned] = 0.0
    pattern = system._pattern(system.newton_layout, COMPONENTS, system.pinned.ravel())
    values = pattern.csr_values(coo_values)
    unit = np.where(np.tile([False, True, True], system.n_cells), np.abs(state).ravel(), 1.0)[pattern.indices]
    row_scale = np.add.reduceat(np.abs(values) * unit, pattern.indptr[:-1])

    device_residual, device_values = device._assembly.host_system()
    residual_only, _ = device._assembly.host_system(jacobian=False)
    change = np.abs(device_values - values)
    errors = {'residual': np.max(np.abs(device_residual - residual).ravel() / row_scale),
              'residual_only': np.max(np.abs(residual_only - residual).ravel() / row_scale),
              'values': np.max(change * unit / row_scale[pattern.slot_rows]),
              'entries': np.max(change / np.where(values != 0.0, np.abs(values), 1.0))}

    solution = np.stack([np.linspace(-3.0, 2.0, system.n_cells), np.linspace(-2.0, 0.5, system.n_cells) * state[:, 1],
                         np.linspace(0.7, -1.5, system.n_cells) * state[:, 2]], axis=1).ravel()
    import cupy as cp
    on_device = cp.asarray(solution)   # before the host update, which zeroes the held entries in place
    expected, found = host.update(solution), device.update(on_device)
    if found is None or not (expected.delta_finite and expected.carriers_finite and found.delta_finite
                             and found.carriers_finite):
        raise RuntimeError(f'device update: {found}, host {expected}')
    host.accept()
    device.accept()
    new_state = host.result()
    scale = np.abs(new_state)
    scale[:, 0] = np.max(scale[:, 0])
    errors['update_error'] = abs(found.error / expected.error - 1.0)
    errors['update_state'] = np.max(np.abs(device.result() - new_state) / np.where(scale > 0.0, scale, 1.0))
    return {name: float(value) for name, value in errors.items()}


def _check_jacobian(results_by_name):
    """Assembled coupled and equilibrium-Poisson Jacobians against central differences of their residuals on the
    8-cell heterojunction (_test_system) per _jacobian_cases entry (time_term c: a transient step's c S(x) + h on the
    carrier rows, transient.TransientIntegrator); with a gpu the device kernels against the host system (_device_errors)
    in every case they cover."""
    from ...core.backend import gpu_available
    from .device_newton import unsupported_terms
    from .drift_diffusion import _POISSON_LAYOUT, COMPONENTS
    errors, worst, tolerances = {}, {}, {}
    device_tolerances = {'residual': _DEVICE_SYSTEM_TOLERANCE, 'residual_only': _DEVICE_SYSTEM_TOLERANCE,
                         'values': _DEVICE_SYSTEM_TOLERANCE, 'entries': _DEVICE_ENTRY_TOLERANCE,
                         'update_error': _DEVICE_UPDATE_TOLERANCE, 'update_state': _DEVICE_UPDATE_TOLERANCE}
    compared = []
    for name, models, options in _jacobian_cases():
        options = dict(options)
        time_coefficient = options.pop('time_term', None)
        if options.pop('triangles', False):
            system = _triangle_test_system(models, **options)
        else:
            system = _test_system(models, **options)
        state = _test_state(system)
        if time_coefficient is not None:   # h of the size a step passes (-c S_n): a constant h above c S (tetrahedra:
            # control volumes ~1e-27 m^3) would leave the carrier rows to the differences' round-off of h
            terms = system._carrier_terms(state[:, 1], state[:, 2])
            stored, _ = system.carrier_storage(state[:, 1], state[:, 2], terms)
            system.time_term = (time_coefficient, -1.01 * time_coefficient * stored)
        generation = system.generation / system.scale
        pinned = system.pinned.ravel()
        _, values = system._coupled_system(state, generation)
        analytic = _dense(system, values, system.newton_layout, COMPONENTS, pinned)

        def coupled(flat):
            return system._coupled_system(flat.reshape(-1, COMPONENTS), generation, jacobian=False)[0].ravel()

        carriers = np.tile([False, True, True], system.n_cells)
        errors[f'coupled_{name}'], (row, column) = _difference_error(analytic, coupled, state, pinned, carriers)
        worst[f'coupled_{name}'] = (f'row site {row // COMPONENTS} {"unp"[row % COMPONENTS]}, column site '
                                    f'{column // COMPONENTS} {"unp"[column % COMPONENTS]}')
        u = state[:, 0]
        pinned_u = system.pinned[:, 0]
        _, values = system._poisson_system(u)
        analytic = _dense(system, values, _POISSON_LAYOUT, 1, pinned_u)

        def poisson(flat):
            return system._poisson_system(flat, jacobian=False)[0]

        errors[f'poisson_{name}'], (row, column) = _difference_error(analytic, poisson, u, pinned_u,
                                                                     np.zeros(u.size, dtype=bool))
        worst[f'poisson_{name}'] = f'row site {row}, column site {column}'
        if gpu_available() and not unsupported_terms(system):
            compared.append(name)
            for quantity, error in _device_errors(system, state, generation).items():
                errors[f'device_{quantity}_{name}'] = error
                tolerances[f'device_{quantity}_{name}'] = device_tolerances[quantity]
    outcome = _scaled(errors, {name: tolerances.get(name, 1e-5) for name in errors})
    outcome['details']['worst_entry'] = worst
    outcome['details']['device_cases'] = compared if gpu_available() else 'skipped: no gpu'
    return outcome


STATISTICS_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_fermi_dirac_integral',
        label='Drift-diffusion: Fermi-Dirac integral F_1/2',
        description=('fermi_dirac.fermi_half (series below eta -2, cubic Hermite table of ln F - eta to 36, Sommerfeld '
                     'series above) against scipy quad of (2 / sqrt(pi)) int sqrt(x) / (1 + e^(x - eta)) dx on eta = '
                     '-12..80 and at the piece joins (2e-9 relative), F(0) = (1 - 2^-1/2) zeta(3/2) = 0.76514702 and '
                     'F_-1/2(0) = (1 - 2^1/2) zeta(1/2) = 0.60489864 (2e-9 / 2e-8), F_-1/2 against a central '
                     'difference of F_1/2 (1e-7) and the inverse round trip eta -> ln F -> eta (1e-11); the largest '
                     'error over its own tolerance, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_fermi_half),
    SelfTestCase(
        name='semiconductor_neutrality_statistics',
        label='Drift-diffusion: degenerate and incompletely ionised neutrality',
        description=('carrier_models.CarrierStatistics.neutral in silicon at 300 K (N_c 2.86e25, N_v 3.10e25, dE 45 '
                     'meV, g_D 2, g_A 4) against closed forms: Fermi-Dirac N_D 1e26 (n - p = N_D, eta_n = F_1/2^-1(N_D '
                     '/ N_c) by quadrature and root bracketing: 1e-8), Boltzmann incomplete ionisation N_D 1e23 / 1e24 '
                     'and N_A 1e24 (n (1 + g e^(dE / kT) n / N_c) = N_D: n = 2 N_D / (1 + sqrt(1 + 4 a N_D)), and the '
                     'ionised acceptor fraction; 1e-10) and Boltzmann full ionisation (n = N_D / 2 + sqrt(N_D^2 / 4 + '
                     'n_i^2); 1e-10); the largest error over its own tolerance, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check_neutrality),
    SelfTestCase(
        name='semiconductor_jacobian_statistics',
        label='Drift-diffusion: Newton Jacobian with Fermi-Dirac statistics',
        description=('The assembled coupled Jacobian (DriftDiffusionCore._coupled_system values on the kept CSR '
                     'pattern) and the equilibrium Poisson one against central differences of their residuals '
                     '(relative steps 1e-6), on an 8-cell 1D heterojunction (chi 4.05 | 3.90 eV, E_g 1.124 | 1.30 eV, '
                     'N_c 2.86e25 | 1.5e25, n+ 3e25 | p 2e24, an ohmic contact, Auger, generation) in a state far from '
                     'equilibrium (degenerate electrons): Fermi-Dirac statistics with incomplete ionisation and band '
                     'edges, and Boltzmann homojunction statistics, Boltzmann also with Arora doping and Caughey-Thomas '
                     'field-dependent mobility on every face, and both with impact ionisation (Chynoweth) and Hurkx '
                     'band-to-band tunnelling on every free face (Fermi-Dirac with that mobility too), thermionic emission across the heterojunction face '
                     '(Fermi-Dirac and Boltzmann band edges), a Schottky contact (Phi_B 0.6 eV: the Richardson flux on '
                     'its face, Fermi-Dirac and Boltzmann band edges) and Hurkx trap-assisted tunnelling (Boltzmann 1D, '
                     'and '
                     'Fermi-Dirac on the cells as a 4 x 2 grid with impact ionisation and band-to-band tunnelling: a '
                     'two-component site field), and the heterojunction on a jittered 3 x 2 triangle plate (12 nodes, '
                     'FEMDriftDiffusionSystem) with element-based impact ionisation and band-to-band tunnelling '
                     '(Boltzmann), and the same on a 3 x 2 x 1 Kuhn cube plate with every node jittered by up to 0.05 '
                     'h (24 nodes, TetDriftDiffusionSystem, Boltzmann with field-dependent mobility), and the transient '
                     'step term c S(x) + h (c 1e12 1/s, h = -1.01 c S(x) as a step passes it; Fermi-Dirac with '
                     'incomplete ionisation on cells, and on triangles and tetrahedra together with field generation '
                     'and field-dependent mobility, Boltzmann on cells). Error: max over free rows of the row '
                     'max |(J - J_fd) s| / row max |J_fd s|, s = the carrier value on carrier columns (Newton updates '
                     'carriers relatively; unscaled, round-off resolves a minority carrier column only to ~1e-3) and 1 '
                     'on potential columns, tolerance 1e-5 (difference truncation), mapped onto 1e-9. With a gpu, every '
                     'case without field generation, tunnelling or thermionic faces (also on a triangle and a '
                     'tetrahedron mesh) compares the device kernels (device_newton) with the host system: residual of '
                     'the full and the residual-only variant and the CSR values relative to the row sum of |J_ij| s_j '
                     f'({_DEVICE_SYSTEM_TOLERANCE:g}), each CSR value on its own ({_DEVICE_ENTRY_TOLERANCE:g}) and one '
                     f'damped state update with its error norm ({_DEVICE_UPDATE_TOLERANCE:g}).'),
        specs=lambda: {}, check=_check_jacobian),
)
