"""Self-tests of the driven tetrahedral Nedelec solve (fem_driven3d): reciprocity of the multi-column S-matrix path
with a probe boundary term (lossy anisotropic medium; Bloch k against -k; the sources column against the same load
as an excitation), the reduced frequency sweep against direct solves, and em_fdfd_3d in a frequency_domain study
(one-cell current box in a PML-bounded vacuum box against the analytic dipole field and radiated
power; adaptive refinement of a waveguide post with the delta S stop)."""
import math

import numpy as np

from ...core.constants import C0, EPS0, ETA0, MU0, TETRAHEDRON_MESH
from ...model.schema import FREQUENCY_DOMAIN_STUDY, SelfTestCase
from ...model.selftest_helpers import failed_count_result
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)

_WAVELENGTH = 1e-6
_OMEGA = 2.0 * math.pi * C0 / _WAVELENGTH

# ---- em3d_fem_driven_reciprocity (script level, CPU) ----
_RECIPROCITY_SIDE = 0.6e-6        # box side [m]
_RECIPROCITY_CELLS = 3            # Kuhn cells per side (degree 2), + _SHELL_CELLS PML cells on the cpml faces
_SHELL_CELLS = 2
_BLOCH_CELLS = 4                  # periodic x / y cells of the Bloch box
_BLOCH_K_FRACTION = 0.3           # bloch_kx in units of 2 pi / L
_RECIPROCITY_RTOL = 1e-9          # |S - S^T| / max |S| (direct solves of a complex symmetric / Bloch-paired system)
_COLUMN_RTOL = 1e-12              # sources column vs the same load as an excitation (one factor, one rhs)
# probe dipoles (position in box units, direction): three, so S has off-diagonal pairs in every combination
_PROBES = (((0.31, 0.42, 0.37), (1.0, 0.0, 0.0)), ((0.68, 0.55, 0.61), (0.3, -0.5, 0.8)),
           ((0.45, 0.71, 0.29), (0.0, 1.0, 0.2)))


def _probe_term(label, probes):
    """A DrivenBoundaryTerm3D whose excitations are unit point dipoles (moment 1 A m) and whose 'outgoing amplitude'
    of probe i is g_i . e (minus the incident 1 on the driven one): S_ij = g_i^T A^-1 j omega mu0 g_j - delta_ij,
    complex symmetric exactly when A is (no matrix term)."""
    from .fem_driven3d import PointDipole3D
    from .fem_driven_terms3d import DrivenBoundaryTerm3D

    class ProbeTerm(DrivenBoundaryTerm3D):
        def __init__(self):
            self.label = label
            self.dipoles = [PointDipole3D(position, direction, 1.0, label=f'{label}{index}')
                            for index, (position, direction) in enumerate(probes)]
            self.moments = None

        def prepare(self, fem, omega):
            self.moments = np.stack([dipole.moments(fem) for dipole in self.dipoles])

        def matrix(self, omega):
            return None

        @property
        def n_excitations(self):
            return len(self.dipoles)

        def load(self, omega, excitation):
            return 1j * omega * MU0 * self.moments[excitation]

        def wave_amplitudes(self, omega, e, excitation):
            values = self.moments @ e
            if excitation is not None:
                values[excitation] -= 1.0
            return values

    return ProbeTerm()


def _box_physics(cells, faces, bloch_k=(0.0, 0.0, 0.0), lossy=True):
    """FEMPhysics3D (degree 2, private host SuperLU) of a Kuhn box of side _RECIPROCITY_SIDE per axis cell count, a PML
    shell of _SHELL_CELLS on its cpml faces; lossy: an anisotropic lossy dielectric half (x < L / 2) and a magnetic
    lossy corner block, else vacuum."""
    from ...fem.mesh3d import structured_box_mesh
    from .boundaries3d import BoundaryConfig3D
    from .fem3d import FEMPhysics3D

    side = _RECIPROCITY_SIDE
    axes = []
    for axis, count in enumerate(cells):
        name = 'xyz'[axis]
        step = side / count
        edges = list(np.linspace(0.0, side, count + 1))
        if faces[f'{name}_lo'] == 'cpml':
            edges = list(np.linspace(-_SHELL_CELLS * step, 0.0, _SHELL_CELLS + 1)[:-1]) + edges
        if faces[f'{name}_hi'] == 'cpml':
            edges += list(np.linspace(side, side + _SHELL_CELLS * step, _SHELL_CELLS + 1)[1:])
        axes.append(np.array(edges))
    mesh = structured_box_mesh(*axes, window=(0.0, 0.0, 0.0, side, side, side))
    centroids = mesh.centroids()

    def materials(omega):
        count = mesh.n_elements
        eps = np.ones((count, 3), dtype=np.complex128)
        inverse_mu = np.ones(count, dtype=np.complex128)
        if lossy:
            half = centroids[:, 0] < 0.5 * side
            eps[half] = np.array([2.1 - 0.15j, 3.0 - 0.05j, 2.6 - 0.3j])
            corner = np.all(centroids > 0.6 * side, axis=1)
            inverse_mu[corner] = 1.0 / (1.3 - 0.1j)
        return eps, inverse_mu, np.zeros(count, dtype=bool)

    config = BoundaryConfig3D(faces, npml=_SHELL_CELLS, bloch_k=bloch_k)
    return FEMPhysics3D(mesh, config, materials=materials, element_order=2, wavelength=_WAVELENGTH)


def _probes_at(scale):
    return [(tuple(scale * coordinate for coordinate in position), direction) for position, direction in _PROBES]


def _asymmetry(matrix, other_transposed):
    return float(np.max(np.abs(matrix - other_transposed)) / np.max(np.abs(matrix)))


def _check_reciprocity(_):
    """Lossy anisotropic box (pec lo faces, cpml hi faces): S = S^T of the probe term, the sources column (one dipole =
    probe 0) equal to excitation column 0 and its delivered power 1/2 Re(e . conj(g)); Bloch box (x / y periodic, pec
    z_lo, cpml z_hi): S(k) = S(-k)^T."""
    from .fem_driven3d import PointDipole3D

    faces = {'x_lo': 'pec', 'y_lo': 'pec', 'z_lo': 'pec', 'x_hi': 'cpml', 'y_hi': 'cpml', 'z_hi': 'cpml'}
    physics = _box_physics((_RECIPROCITY_CELLS,) * 3, faces)
    probes = _probes_at(_RECIPROCITY_SIDE)
    physics.add_boundary_term(_probe_term('probe', probes))
    physics.add_source(PointDipole3D(*probes[0], 1.0, label='dipole'))
    solve = physics.solve_driven(_OMEGA)
    s = solve.scattering.s
    column_difference = float(np.max(np.abs(solve.solutions[:, 0] - solve.solutions[:, 1]))
                              / np.max(np.abs(solve.solutions[:, 1])))
    moments = physics.sources[0].moments(physics)
    power = 0.5 * float(np.real(solve.solutions[:, 0] @ np.conj(moments)))
    power_error = abs(solve.source_powers['dipole'] - power) / abs(power)

    bloch_faces = {'x_lo': 'periodic', 'x_hi': 'periodic', 'y_lo': 'periodic', 'y_hi': 'periodic', 'z_lo': 'pec',
                   'z_hi': 'cpml'}
    bloch_k = _BLOCH_K_FRACTION * 2.0 * math.pi / _RECIPROCITY_SIDE
    paired = []
    for sign in (1.0, -1.0):
        bloch = _box_physics((_BLOCH_CELLS, _BLOCH_CELLS, _RECIPROCITY_CELLS), bloch_faces,
                             bloch_k=(sign * bloch_k, 0.0, 0.0))
        bloch.add_boundary_term(_probe_term('probe', probes))
        paired.append(bloch.solve_driven(_OMEGA).scattering.s)
    return failed_count_result(
        {'reciprocity': (_asymmetry(s, s.T), _RECIPROCITY_RTOL),
         'bloch_reciprocity': (_asymmetry(paired[0], paired[1].T), _RECIPROCITY_RTOL),
         'bloch_nonsymmetric': (1.0 if _asymmetry(paired[0], paired[0].T) < 1e-6 else 0.0, 0.5),
         'sources_column': (column_difference, _COLUMN_RTOL),
         'source_power': (power_error, _COLUMN_RTOL)},
        {'s': [[str(value) for value in row] for row in s], 'unknowns': solve.info['unknowns'],
         'factor_seconds': solve.info['factor_seconds']})


# ---- em3d_fem_driven_reduced_sweep (script level, CPU) ----
# A sequential sweep extrapolates each point from the earlier ones, so the reduced residual falls geometrically with the
# basis at a rate set by the step: measured on this box, 9 points over 0.95-1.05 um (12.5 nm steps) went 3.7e-2 ->
# 2.8e-6 in 8 snapshots (never below a 1e-10 tolerance), 25 points (4.2 nm) ~10x per snapshot: 11 of 25 points reduced
# at 1e-8, S within 7.1e-10 of the direct sweep.
_SWEEP_WAVELENGTHS = tuple(0.95e-6 + 0.1e-6 / 24 * np.arange(18))   # the steps of that 25-point sweep
_SWEEP_TOLERANCE = 1e-8           # rom_tolerance of the reduced sweep
_SWEEP_MAX_BASIS = 64             # up to 16 exact points of 4 columns (sources + 3 probes; one deflates: same rhs)
_SWEEP_S_RTOL = 1e-8              # max |S_reduced - S_direct| / max |S_direct| (box measured 7.1e-10)
# delivered dipole power 1/2 Re(g^H e): linear in e, but the real (radiated) part of a self-reaction whose reactive
# near-field part is much larger at a point source, so its relative error is the field error x |g^H e| / Re(g^H e):
# measured 1.37e-8 at the same residual tolerance; bound one decade above S's
_SWEEP_POWER_RTOL = 1e-7
# k0 a / pi: a narrow single-mode band in steps like the box's (9 points over 1.3-1.8 stalled near 1e-3: steps of 4.5 %
# past the slab's trapped higher-order resonances); measured: the first 9 points exact, the later ones reduced
_GUIDE_SWEEP = tuple(1.45 + 0.1 / 24 * np.arange(14))


def _reduced_against_direct(build, omegas):
    """(max |S_reduced - S_direct| / max |S_direct|, the same relative to each value of the source powers, reduced
    record) of build() -> FEMPhysics3D over the points of a reduced sweep the basis served (exact points are direct
    solves already); inf errors when it served none."""
    physics = build()
    physics.start_reduced(_SWEEP_TOLERANCE, _SWEEP_MAX_BASIS)
    solves = [physics.solve_driven(omega) for omega in omegas]
    record = physics.finish_reduced()
    served = [(omega, solve) for omega, solve in zip(omegas, solves) if solve.info['reduced']]
    if not served:
        return math.inf, math.inf, record
    reference = build()
    direct = [reference.solve_driven(omega) for omega, _ in served]
    s_direct = np.stack([np.asarray(solve.scattering.s) for solve in direct])
    s_reduced = np.stack([np.asarray(solve.scattering.s) for _, solve in served])
    power_errors = [abs(solve.source_powers[name] / exact.source_powers[name] - 1.0)
                    for (_, solve), exact in zip(served, direct) for name in exact.source_powers]
    return (float(np.max(np.abs(s_reduced - s_direct)) / np.max(np.abs(s_direct))),
            float(max(power_errors, default=0.0)), record)


def _check_reduced_sweep(_):
    """Lossy box with the probe term and a dipole source, and the loaded waveguide, by the reduced sweep (residual-checked
    basis, sweep order): S and source powers of the reduced points equal direct solves, and some points are reduced."""
    from .fem_driven3d import PointDipole3D

    faces = {'x_lo': 'pec', 'y_lo': 'pec', 'z_lo': 'pec', 'x_hi': 'cpml', 'y_hi': 'cpml', 'z_hi': 'cpml'}
    probes = _probes_at(_RECIPROCITY_SIDE)

    def build_box():
        physics = _box_physics((_RECIPROCITY_CELLS,) * 3, faces)
        physics.add_boundary_term(_probe_term('probe', probes))
        physics.add_source(PointDipole3D(*probes[1], 1.0, label='dipole'))
        return physics

    s_error, power_error, record = _reduced_against_direct(
        build_box, [2.0 * math.pi * C0 / wavelength for wavelength in _SWEEP_WAVELENGTHS])
    guide_error, guide_record = _reduced_waveguide_error()
    return failed_count_result(
        {'s_parameters': (s_error, _SWEEP_S_RTOL), 'source_power': (power_error, _SWEEP_POWER_RTOL),
         'no_reduced_point': (0.0 if record.get('reduced_solves', 0) > 0 else 1.0, 0.5),
         'waveguide_s_parameters': (guide_error, _SWEEP_S_RTOL),
         'waveguide_no_reduced_point': (0.0 if guide_record.get('reduced_solves', 0) > 0 else 1.0, 0.5)},
        {'record': record, 'waveguide_record': guide_record})


def _reduced_waveguide_error():
    """(max |S_reduced - S_direct| / max |S_direct|, reduced record) of the dielectric-loaded PEC guide of the wave-port
    self-tests (two TE10 wave ports, fem_ports3d) over the _GUIDE_SWEEP wavenumbers (single-mode band): the ports
    re-solve their modes and matrices per frequency inside the reduced sweep."""
    from .selftests_fem_ports3d import _A, _LENGTH, _SLAB, _SLAB_CELLS_X, _fem, _guide_mesh, _port

    x0, x1, eps = _SLAB
    mesh = _guide_mesh(x_edges=np.linspace(0.0, _LENGTH, _SLAB_CELLS_X + 1))

    def eps_of(centroids):
        return np.where((centroids[:, 0] > x0) & (centroids[:, 0] < x1), eps, 1.0)

    def build_guide():
        fem = _fem(mesh, {'x_lo': 'pmc', 'x_hi': 'pmc'}, eps_of)
        fem.add_boundary_term(_port('port1', 'x_lo'))
        fem.add_boundary_term(_port('port2', 'x_hi'))
        return fem

    s_error, _, record = _reduced_against_direct(build_guide, [C0 * factor * math.pi / _A for factor in _GUIDE_SWEEP])
    return s_error, record


# ---- em3d_fem_driven_dipole (model layer, gpu); the point dipole in the same box: em3d_fem_far_field_model ----
_DIPOLE_SIDE = 1.2e-6             # window side [m] (vacuum), all faces cpml
_DIPOLE_CELLS = 7                 # Kuhn cells per side: dx = lambda / 5.8, the centre is a cell centre
_DIPOLE_PML_CELLS = 3
_MOMENT = 1e-12                   # current moment I l [A m]
# the dipole sits off the cube diagonal (all six Kuhn tetrahedra of a cell share it) by these fractions of dx
_DIPOLE_OFFSET = (0.13, 0.07, 0.03)
# field points relative to the window centre [m]: broadside along x and y, 45 deg, an oblique one; |r| 0.33-0.45 um
_FIELD_POINTS = ((0.45e-6, 0.0, 0.0), (0.0, -0.42e-6, 0.0), (0.3e-6, 0.0, 0.3e-6), (-0.25e-6, 0.2e-6, -0.2e-6))
_FIELD_RTOL = 0.2                 # |E_h - E| / |E| per point (degree 2 at ~6 cells per wavelength, ~2-3 cells from the
#                                   source; measured max 0.157 dipole (the 45 deg point), 0.106 current box)
_POWER_RTOL = 0.1                 # delivered power vs eta0 k^2 (I l)^2 / (12 pi) (measured 0.018 dipole, 0.054 box)


def _centre():
    return np.full(3, 0.5 * _DIPOLE_SIDE)


def dipole_position():
    """(3,) position of the point dipole of em3d_fem_far_field_model's free-space box."""
    return _centre() + np.array(_DIPOLE_OFFSET) * _DIPOLE_SIDE / _DIPOLE_CELLS


def field_point_specs():
    """(point GeometrySpecs at _FIELD_POINTS, DerivedValueSpecs 'at' them of every E component's re / im)."""
    geometry = [GeometrySpec(f'p{index}', 'point', dict(zip('xyz', (_centre() + np.array(point)).tolist())))
                for index, point in enumerate(_FIELD_POINTS)]
    derived = [DerivedValueSpec(f'p{index}_{component}_{part}', f'{component}_{part}', [], 'at', point=f'p{index}')
               for index in range(len(_FIELD_POINTS)) for component in ('ex', 'ey', 'ez') for part in ('re', 'im')]
    return geometry, derived


def field_point_errors(run, source):
    """|E_h - E| / |E| at _FIELD_POINTS of a field_point_specs run driven by a z current element _MOMENT at source (3,)
    (dipole_field); NaN where a derived value is."""
    derived = {key: float(value) for key, value in run.summary()['derived'].items()}
    measured = np.array([[derived[f'p{index}_{component}_re'] + 1j * derived[f'p{index}_{component}_im']
                          for component in ('ex', 'ey', 'ez')] for index in range(len(_FIELD_POINTS))])
    expected = dipole_field(_centre() + np.array(_FIELD_POINTS), source, (0.0, 0.0, _MOMENT), _OMEGA)
    return np.linalg.norm(measured - expected, axis=1) / np.linalg.norm(expected, axis=1)


def _current_spec():
    """em_fdfd_3d vacuum box on a builtin tetrahedra mesh (quadratic, all faces cpml, a 3-cell PML shell), driven at
    _WAVELENGTH by a one-cell volume_current box (J dx^3 = I l), derived values of every E component at _FIELD_POINTS;
    gpu backend (Automatic linear: cudss_mixed with nvmath)."""
    centre = _centre()
    dx = _DIPOLE_SIDE / _DIPOLE_CELLS
    geometry, derived = field_point_specs()
    low, high = centre - 0.5 * dx, centre + 0.5 * dx
    geometry.append(GeometrySpec('jbox', 'box', {'x0': low[0], 'y0': low[1], 'z0': low[2], 'x1': high[0],
                                                 'y1': high[1], 'z1': high[2]}))
    feature = FeatureSpec('src', 'volume_current', selection=['jbox'],
                          params={'current_density_x': 0.0, 'current_density_y': 0.0,
                                  'current_density_z': _MOMENT / dx ** 3})
    settings = {f'bc_{axis}_{side}': 'cpml' for axis in 'xyz' for side in ('lo', 'hi')}
    settings.update(pml_cells=_DIPOLE_PML_CELLS, wavelength=_WAVELENGTH, discretization='quadratic')
    return ModelSpec(
        title='Self-test: em_fdfd_3d driven current box in a PML-bounded vacuum box on tetrahedra',
        domain=DomainSpec(size_x=_DIPOLE_SIDE, size_y=_DIPOLE_SIDE, size_z=_DIPOLE_SIDE),
        geometry=geometry,
        materials=[MaterialSpec('vacuum', properties={'eps_r': 1.0}, selection=['all'])],
        physics=[PhysicsSpec('em', 'em_fdfd_3d', settings=settings, features=[feature])],
        mesh=MeshSpec(kind=TETRAHEDRON_MESH, mode='uniform', dx=dx, mesher='builtin'),
        solver_defaults=SolverDefaultsSpec(backend='gpu'),
        study=StudySpec(type=FREQUENCY_DOMAIN_STUDY, settings={'wavelengths': [_WAVELENGTH]}),
        derived_values=derived)


def dipole_field(points, source, moment_vector, omega):
    """(p, 3) complex E [V/m] of a current element I l (moment_vector [A m]) at source, FDTD sign (minus the textbook
    impressed current, fem_driven3d header): E = -1 / (4 pi eps0) e^{-jkr} [k^2 (n x p) x n / r + (3 n (n . p) - p)
    (1 / r^3 + j k / r^2)], p = I l / (j omega)."""
    k = omega / C0
    p = np.asarray(moment_vector, dtype=np.complex128) / (1j * omega)
    offsets = np.asarray(points, dtype=np.float64) - np.asarray(source, dtype=np.float64)
    r = np.linalg.norm(offsets, axis=1)[:, None]
    n = offsets / r
    n_dot_p = n @ p
    field = (k ** 2 * (p - n * n_dot_p[:, None]) / r
             + (3.0 * n * n_dot_p[:, None] - p) * (1.0 / r ** 3 + 1j * k / r ** 2))
    return -np.exp(-1j * k * r) * field / (4.0 * math.pi * EPS0)


def _check_current(results_by_name):
    """E at _FIELD_POINTS vs the dipole field of the box's moment at its centre (_FIELD_RTOL per point) and the source's
    delivered power vs eta0 k^2 (I l)^2 / (12 pi) (_POWER_RTOL)."""
    run = results_by_name['current']
    expected_power = ETA0 * (_OMEGA / C0) ** 2 * _MOMENT ** 2 / (12.0 * math.pi)
    errors = field_point_errors(run, _centre())
    power = float(np.asarray(run.result('em', 'src')['series']['power'])[0])
    return failed_count_result(
        {'current_field': (float(np.max(errors)) if np.all(np.isfinite(errors)) else math.inf, _FIELD_RTOL),
         'current_power': (abs(power / expected_power - 1.0) if math.isfinite(power) else math.inf, _POWER_RTOL)},
        {'field_errors': errors.tolist(), 'power': power, 'expected_power': expected_power})


# ---- em3d_fem_adaptive_ports (model layer, gpu, gmsh) ----
_GUIDE_A, _GUIDE_B, _GUIDE_LENGTH = 0.02, 0.01, 0.04   # PEC guide [m]: broad side y, narrow z, length x
_GUIDE_FREQUENCY = 10e9                                 # TE10 only (cutoffs 7.5 / 15 GHz)
_GUIDE_POST = (0.018, 0.006, 0.0, 0.022, 0.010, 0.01, 6.0)   # off-centre full-height dielectric post, eps
# max |delta S| 1.5e-3, 6.6e-4, 2.1e-4 (levels 1 to 3): met at level 2, after two indicators and two delta S; 1.29 at
# level 2 when the sign of a port mode depended on the mesh (fem_ports3d header "Phase")
_ADAPTIVE_DELTA_S = 1e-3
_ADAPTIVE_FINAL_DELTA_S = 5e-3    # the last level's max |delta S|


def _adaptive_specs():
    """em_fdfd_3d frequency_domain on gmsh tetrahedra: a PEC guide with an off-centre dielectric post between two TE10
    wave ports, adaptation 'adaptive' with delta_s alone (3 levels, growth 1.8); {} without gmsh."""
    from ...fem.gmsh_io import find_gmsh
    if find_gmsh() is None:
        return {}
    from ...model.spec import AdaptationSpec
    x0, y0, z0, x1, y1, z1, eps = _GUIDE_POST
    settings = {'bc_x_lo': 'pmc', 'bc_x_hi': 'pmc', 'bc_y_lo': 'pec', 'bc_y_hi': 'pec', 'bc_z_lo': 'pec',
                'bc_z_hi': 'pec', 'wavelength': C0 / _GUIDE_FREQUENCY, 'discretization': 'quadratic'}
    features = [FeatureSpec(name, 'wave_port', params={'face': face, 'extent': 'whole_face', 'n_modes': 1})
                for name, face in (('port1', 'x_lo'), ('port2', 'x_hi'))] + [FeatureSpec('s_table', 's_parameters')]
    return {'run': ModelSpec(
        title='Self-test: adaptive tetrahedral refinement of a waveguide post (delta S stop)',
        domain=DomainSpec(size_x=_GUIDE_LENGTH, size_y=_GUIDE_A, size_z=_GUIDE_B),
        geometry=[GeometrySpec('post', 'box', {'x0': x0, 'y0': y0, 'z0': z0, 'x1': x1, 'y1': y1, 'z1': z1})],
        materials=[MaterialSpec('air', properties={'eps_r': 1.0}, selection=['all']),
                   MaterialSpec('ceramic', properties={'eps_r': eps}, selection=['post'])],
        physics=[PhysicsSpec('em', 'em_fdfd_3d', settings=settings, features=features)],
        mesh=MeshSpec(kind=TETRAHEDRON_MESH, mode='nonuniform', dx=0.004, mesher='gmsh'),
        solver_defaults=SolverDefaultsSpec(backend='gpu'),
        study=StudySpec(type=FREQUENCY_DOMAIN_STUDY, settings={'wavelengths': [C0 / _GUIDE_FREQUENCY]},
                        adaptation=AdaptationSpec(target='', method='adaptive', delta_s=_ADAPTIVE_DELTA_S,
                                                  max_levels=3, growth=1.8)))}


def _check_adaptive(results_by_name):
    """Convergence report: the element count grows, the raw indicator total falls from level 0 to the last level that
    has one, max |delta S| falls between the first and last level that report it and ends <= 5e-3."""
    from ...model.selftest_helpers import skip_result
    if not results_by_name:
        return skip_result('gmsh not found (set OPEN_SOL_GMSH or put gmsh on PATH)')
    report = results_by_name['run'].summary()['convergence']
    levels = report['levels']
    cells = [record['n_cells'] for record in levels]
    deltas = [record['delta_s'] for record in levels if record.get('delta_s') is not None]
    indicators = [record['indicator_total'] for record in levels if record.get('indicator_total') is not None]
    grows = all(later > earlier for earlier, later in zip(cells, cells[1:])) and len(cells) >= 2
    return failed_count_result(
        {'levels_grow': (0.0 if grows else 1.0, 0.5),
         'indicator_falls': (0.0 if len(indicators) >= 2 and indicators[-1] < indicators[0] else 1.0, 0.5),
         'delta_s_falls': (0.0 if len(deltas) >= 2 and deltas[-1] < deltas[0] else 1.0, 0.5),
         'final_delta_s': (deltas[-1] if deltas else math.inf, _ADAPTIVE_FINAL_DELTA_S)},
        {'cells': cells, 'delta_s': deltas, 'indicator_total': indicators, 'stop_reason': report['stop_reason']})


FEM_DRIVEN_3D_CASES = (
    SelfTestCase(
        name='em3d_fem_driven_reciprocity',
        label='em3d FEM: driven solve reciprocity and S-matrix columns',
        description='CPU (script level, FEMPhysics3D.solve_driven, degree 2, host SuperLU): a probe boundary term with '
                    'three unit point dipoles as excitations (S_ij = g_i . e_j - delta_ij) on a 0.6 um Kuhn box with an '
                    'anisotropic lossy half and a lossy magnetic corner (pec lo faces, PML shell on the hi faces): S = '
                    'S^T (1e-9: one factor, three columns of a complex symmetric system); a point dipole source equal '
                    'to probe 0 gives a sources column equal to excitation column 0 and its delivered power 1/2 Re(e . '
                    'conj(g)) (1e-12); x / y periodic box with Bloch k_x = 0.3 x 2 pi / L: S(k) = S(-k)^T (1e-9; P^H A '
                    'P restriction and P^H f loads), S(k) itself not symmetric. '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_reciprocity,
        max_wall_time=300.0),
    SelfTestCase(
        name='em3d_fem_driven_reduced_sweep',
        label='em3d FEM: reduced frequency sweep vs direct',
        description='CPU (script level, FEMPhysics3D.start_reduced, degree 2, host SuperLU): the lossy box of '
                    'em3d_fem_driven_reciprocity with the three-probe term and a dipole source (4 right-hand sides) '
                    f'swept over {len(_SWEEP_WAVELENGTHS)} wavelengths 0.95-1.02 um by the residual-checked reduced '
                    'basis (rom_tolerance 1e-8, 64 columns, in sweep order); every wavelength the basis served is '
                    'solved again directly: S within 1e-8 (box measured 7.1e-10) and the delivered power within 1e-7 '
                    '(measured 1.37e-8: the real part of a reactive self-reaction), and at least one wavelength was '
                    'served by the basis; likewise the dielectric-loaded PEC guide of the wave-port self-tests (two '
                    f'TE10 wave ports re-solved per frequency) over {len(_GUIDE_SWEEP)} wavenumbers k0 a / pi = '
                    '1.45-1.50. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_reduced_sweep,
        max_wall_time=1200.0),
    SelfTestCase(
        name='em3d_fem_driven_dipole',
        label='em3d FEM: driven current box in a PML box vs the analytic dipole field',
        description='GPU (model layer: em_fdfd_3d frequency_domain on a builtin tetrahedra mesh, quadratic Nedelec, '
                    'Automatic linear solver cudss_mixed with nvmath, else host SuperLU): a 1.2 um vacuum box (7 '
                    'cells per side, 3-cell PML shell on every face) at lambda = 1 um driven by a one-cell volume_current '
                    'box of moment 1e-12 A m along z: E at four points 0.33-0.45 um from the source (derived at values '
                    'of ex / ey / ez re / im) against the full analytic dipole field (near and far terms, FDTD sign) '
                    'within 0.2 per point (measured max 0.106: the coarse mesh), the delivered power within 0.1 of '
                    'eta0 k^2 (I l)^2 / (12 pi) (measured 0.054). The point dipole_source in the same box is graded '
                    'alike in em3d_fem_far_field_model. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {'current': _current_spec()},
        check=_check_current,
        max_wall_time=900.0),
    SelfTestCase(
        name='em3d_fem_adaptive_ports',
        label='em3d FEM: adaptive mesh refinement with the delta S stop',
        description='GPU (model layer, gmsh; skipped without gmsh): em_fdfd_3d frequency_domain at 10 GHz on a PEC '
                    'guide (20 x 10 x 40 mm) with an off-centre full-height eps 6 post between two TE10 wave ports, '
                    "adaptation 'adaptive' (fem_indicator3d residual indicator, gmsh size points / background view) "
                    'with delta_s 1e-3 alone, up to 3 levels at growth 1.8: the element count grows, the raw '
                    'indicator total falls, max |delta S| falls and ends <= 5e-3. error = number of '
                    'failed sub-checks, tolerance 0.',
        specs=_adaptive_specs,
        check=_check_adaptive,
        backends=('gpu',),
        max_wall_time=1200.0),
)
