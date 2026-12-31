"""Self-tests of the open-cavity form of the optomechanical overlaps (optomechanics_open): a dielectric slab radiating
into open space on every optical grid, a cavity filled with an absorbing medium, a lossless cavity where both forms
agree, and the refusals; cpu, seconds."""
# Slab (index n, thickness d) in vacuum at normal incidence, exp(+j omega t), outgoing waves on both sides: r^2 exp(-2 j
# n k d) = 1 with r = (n - 1) / (n + 1), so omega = C0 (pi m + j ln((n + 1) / (n - 1))) / (n d) (Im > 0: decay, Q = pi m
# / (2 ln((n + 1) / (n - 1)))) and d omega / dd = -omega / d: d Re omega / dd = -Re omega / d, d kappa / dd = -kappa / d
# with kappa = 2 Im omega. n = 2, m = 2: Q = 2.86, where the closed-cavity form is off by tens of percent.
import dataclasses
import math
from types import SimpleNamespace

import numpy as np

from ...core.constants import C0, EPS0, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import OPTOMECHANICS_STUDY, SelfTestCase
from ...model.selftest_helpers import float_list, no_runs, raises
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)
from .selftests_optomechanics_fem import _report

_INDEX = 2.0
_THICKNESS = 0.5e-6                        # m, whole slab
_ORDER = 2                                 # m: E even about the mid-plane
_WAVELENGTH = 2.0 * _INDEX * _THICKNESS / _ORDER   # m, vacuum wavelength of Re omega (the solver targets)
_CELLS = 80                                # 2D cells across the slab (80 per wavelength in it)
_GAP_CELLS = 20                            # vacuum between slab and absorbing layer
_PML_CELLS = 40
_LATERAL_CELLS = 4
_CLOSED_ERROR = 0.1                        # the closed form must be off by more than this (else no test of the open)
# relative tolerances, uncalibrated: cell dispersion (2 pi / 80)^2 / 24 = 3e-4 and the interface value of E^2 ~2e-3; the
# linewidth is ~1 / Q of the frequency, so the same absolute error is ~3 x larger relative to it
_SLAB_TOLERANCES = {'omega': 5e-3, 'g_om': 1e-2, 'dkappa': 3e-2}
_EPS_STEP = 1.0 / 128.0                    # permittivity step of the solver's own difference (exact in float32)
_DIFFERENCE_TOLERANCE = 1e-4               # relative, complex: step^2 / eps^2 ~ 4e-6 and vectors to ~1e-6
_BLOCH_PHASE = 0.3                         # rad across the lateral period (refusal)

# ---- 2D box with pec walls filled with one medium: omega = omega_vacuum / sqrt(eps) on the grid too, so d omega / d
# eps = -omega / (2 eps) exactly, with eps = eps_r - j sigma / (omega_target eps0)
_BOX_CELLS = (31, 21)
_BOX_CELL = 40e-9                          # m
_BOX_EPS = 4.0
_BOX_LOSS = 0.4                            # -Im eps: Q = 10
_BOX_TARGET = 1.02                         # target wavelength / the lossless one
_BOX_OMEGA_TOLERANCE = 1e-7
_BOX_RATE_TOLERANCE = 1e-5                 # vectors to ~1e-6
_LOSSLESS_TOLERANCE = 1e-7                 # open against closed form

# ---- model runs ----
_OPTICAL = 'em'
_SOLID = 'solid'
_COUPLING = 'g0'
_GLASS = {'eps_r': _INDEX ** 2, 'youngs_modulus': 70e9, 'poisson_ratio': 0.17, 'rho': 2200.0}
_LENGTH = 1.0e-6                           # m, out of plane
_FREQUENCY_TOLERANCE = 1e-3                # relative breathing frequency (40 bilinear cells over a quarter wave)
_IDENTITY_TOLERANCE = 1e-9
# 3D: E along y between pec y walls and pmc x walls, propagation along z
_CELLS_3D = {'yee': 40, 'tetrahedra': 10}  # per thickness (tetrahedra: quadratic elements)
_LATERAL_3D = {'yee': 6, 'tetrahedra': 2}
_PML_3D = {'yee': 30, 'tetrahedra': 10}
_SOLID_CELLS_3D = 10
_TOLERANCES_3D = {'omega': 1e-2, 'g_om': 2e-2, 'dkappa': 5e-2}   # uncalibrated: 40 Yee cells per wavelength
# body of revolution: sphere (n = 2, radius 1 um) in vacuum, m = 4 near 1.75 um (Q of tens): one length, so d omega / dR
# = -omega / R for the complex frequency of any resonance
_SPHERE_RADIUS = 1.0e-6
_SPHERE_WINDOW = 1.6e-6
_SPHERE_H = 80e-9
_SPHERE_ORDER = 4
_SPHERE_WAVELENGTH = 1.75e-6
_SPHERE_TOLERANCES = {'g_om': 1e-2, 'dkappa': 1e-1}   # uncalibrated: the complex error x Q for the linewidth


def _slab_omega():
    """Complex omega [rad/s] of the open slab (module header)."""
    return C0 * complex(math.pi * _ORDER, math.log((_INDEX + 1.0) / (_INDEX - 1.0))) / (_INDEX * _THICKNESS)


def _rate_errors(prefix, frequency_change, omega, length, tolerances):
    """{item: (relative error, tolerance)} of a complex d omega / d length against -omega / length, both parts."""
    expected = -omega / length
    return {f'{prefix} g_om': (abs(frequency_change.real / expected.real - 1.0), tolerances['g_om']),
            f'{prefix} dkappa': (abs(frequency_change.imag / expected.imag - 1.0), tolerances['dkappa'])}


# ---- 2D slab, scripted ----
def _physics_2d(polarization, config, cells, cell, wavelength, eps, sigma=0.0):
    """Finalized cpu FDFDPhysics on `cells` window cells of `cell` [m]; eps(window slices, array shape) -> eps_r."""
    from ...core.domain import Domain
    from ..em.solvers.fdfd_2d import FDFDPhysics
    domain = Domain.uniform(cells[0] * cell, cells[1] * cell, cell, boundary_config=config, verbose=False,
                            backend='cpu')
    physics = FDFDPhysics(domain, polarization, boundary_config=config, wavelength=wavelength)
    _paint(physics, eps(domain.physical_window(), domain.materials.sigma_e.shape))
    domain.materials.sigma_e[...] = sigma
    physics.materials_changed(('sigma_e',))
    physics.finalize()
    return physics


def _paint(physics, eps):
    for name in physics.permittivity_arrays:
        getattr(physics.domain.materials, name)[...] = eps
    physics.materials_changed(physics.permittivity_arrays)


def _slab_eps(value):
    """eps(window, shape) of the slab in vacuum."""
    def eps(window, shape):
        values = np.ones(shape)
        first = window[0].start + _GAP_CELLS
        values[first:first + _CELLS, :] = value
        return values
    return eps


def _slab_physics(polarization, bloch_phase=0.0):
    from ..em.boundaries import BoundaryConfig
    cell = _THICKNESS / _CELLS
    lateral = 'bloch' if bloch_phase else 'periodic'   # a periodic face ignores bloch_ky
    config = BoundaryConfig('cpml', 'cpml', lateral, lateral)
    config.cpml_npml = _PML_CELLS
    config.cpml_kappa_max = 1.0
    config.bloch_ky = bloch_phase / (_LATERAL_CELLS * cell)
    return _physics_2d(polarization, config, (_CELLS + 2 * _GAP_CELLS, _LATERAL_CELLS), cell, _WAVELENGTH,
                       _slab_eps(_INDEX ** 2))


def _nearest(physics, omega, count=3):
    """(1-based number, complex omega) of the solved resonance nearest omega."""
    resonances = physics.solve_eigenfrequencies(count).resonances
    if not resonances:
        raise ValueError('no resonance found')
    number = min(range(len(resonances)), key=lambda index: abs(complex(resonances[index].omega) - omega))
    return number + 1, complex(resonances[number].omega)


def _thickness_rate(form):
    """Complex d omega / d thickness of an overlap form: each slab face moves out by half."""
    moved = np.zeros(form.face_x.shape)
    moved[_GAP_CELLS - 1, :] = -0.5
    moved[_GAP_CELLS + _CELLS - 1, :] = 0.5
    return complex(form.scale * np.sum(moved * form.face_x))


def _uniform_change(form, inside):
    """Complex d omega / d eps_r of an overlap form for a permittivity change on the window cells `inside`."""
    change = np.asarray(inside, dtype=np.float64)
    return complex(form.scale * form.photoelastic(change, change, change, np.zeros(change.shape)))


def _check_slab(_results):
    """Both parts of d omega / d thickness and d omega / d eps of the open slab, ez and hz."""
    from .optomechanics import optical_overlap
    exact = _slab_omega()
    errors, details = {}, {'omega_expected': [exact.real, exact.imag], 'q_expected': exact.real / (2.0 * exact.imag)}
    for polarization in ('ez', 'hz'):
        physics = _slab_physics(polarization)
        window = physics.domain.physical_window()
        number, omega = _nearest(physics, exact)
        overlap = optical_overlap(physics, number, window)
        if overlap.open is None:
            raise ValueError(f'{polarization}: the automatic choice kept the closed form ({overlap.open_reason!r})')
        rate, closed = _thickness_rate(overlap.open), _thickness_rate(overlap).real
        errors[f'{polarization} omega'] = (abs(omega / exact - 1.0), _SLAB_TOLERANCES['omega'])
        errors.update(_rate_errors(polarization, rate, exact, _THICKNESS, _SLAB_TOLERANCES))
        closed_error = abs(closed / (-exact.real / _THICKNESS) - 1.0)
        errors[f'{polarization} closed form off'] = (0.0 if closed_error > _CLOSED_ERROR else math.inf, 1.0)
        inside = _slab_eps(0.0)(window, physics.domain.materials.sigma_e.shape)[window] == 0.0
        change = _uniform_change(overlap.open, inside)
        shifted = []
        for step in (_EPS_STEP, -_EPS_STEP):
            _paint(physics, _slab_eps(_INDEX ** 2 + step)(window, physics.domain.materials.sigma_e.shape))
            shifted.append(_nearest(physics, omega)[1])
        difference = (shifted[0] - shifted[1]) / (2.0 * _EPS_STEP)
        errors[f'{polarization} d omega / d eps'] = (abs(change / difference - 1.0), _DIFFERENCE_TOLERANCE)
        details[polarization] = {
            'omega': [omega.real, omega.imag], 'd_omega_d_thickness': [rate.real, rate.imag],
            'closed_g_om': closed, 'closed_relative_error': closed_error,
            'd_omega_d_eps': [change.real, change.imag], 'solver_difference': [difference.real, difference.imag]}
    physics = _slab_physics('ez', _BLOCH_PHASE)
    window = physics.domain.physical_window()
    physics.solve_eigenfrequencies(1)
    errors['Bloch phase refused'] = (
        0.0 if raises(lambda: optical_overlap(physics, 1, window, optical_normalisation='open')) else math.inf, 1.0)
    return _report(errors, details)


# ---- absorbing and lossless box ----
def _box_physics(polarization, loss):
    """(physics, vacuum omega [rad/s], complex eps at the target) of the pec box filled with one medium."""
    from ..em.boundaries import BoundaryConfig
    lost = 1 if polarization == 'ez' else 2        # Dirichlet planes at cell centres / Neumann planes at inner faces
    k_x, k_y = (2.0 / _BOX_CELL * math.sin(0.5 * math.pi / (count - lost)) for count in _BOX_CELLS)
    omega_vacuum = C0 * (math.hypot(k_x, k_y) if polarization == 'ez' else k_x)
    wavelength = _BOX_TARGET * 2.0 * math.pi * C0 * math.sqrt(_BOX_EPS) / omega_vacuum
    omega_target = 2.0 * math.pi * C0 / wavelength
    sigma = float(np.float32(loss * omega_target * EPS0))
    physics = _physics_2d(polarization, BoundaryConfig('pec', 'pec', 'pec', 'pec'), _BOX_CELLS, _BOX_CELL, wavelength,
                          lambda _window, shape: np.full(shape, _BOX_EPS), sigma)
    return physics, omega_vacuum, complex(_BOX_EPS, -sigma / (omega_target * EPS0))


def _check_box(_results):
    """d omega / d eps of an absorbing box, open = closed form without loss, degenerate resonances refused."""
    from .optomechanics import optical_overlap
    errors, details = {}, {}
    for polarization in ('ez', 'hz'):
        physics, omega_vacuum, eps = _box_physics(polarization, _BOX_LOSS)
        window = physics.domain.physical_window()
        inside = np.ones(_BOX_CELLS)
        exact = omega_vacuum / np.sqrt(eps)
        number, omega = _nearest(physics, exact, 1)
        overlap = optical_overlap(physics, number, window)
        if overlap.open is None:
            raise ValueError(f'{polarization}: the automatic choice kept the closed form ({overlap.open_reason!r})')
        rate, expected = _uniform_change(overlap.open, inside), complex(-exact / (2.0 * eps))
        errors[f'{polarization} omega'] = (abs(omega / exact - 1.0), _BOX_OMEGA_TOLERANCE)
        errors[f'{polarization} dkappa / d eps'] = (abs(rate.imag / expected.imag - 1.0), _BOX_RATE_TOLERANCE)
        errors[f'{polarization} d Re omega / d eps'] = (abs(rate.real / expected.real - 1.0), _BOX_RATE_TOLERANCE)
        details[polarization] = {'omega': [omega.real, omega.imag], 'rate': [rate.real, rate.imag],
                                 'expected': [expected.real, expected.imag]}
        if polarization == 'ez':   # two resonances of one frequency: an arbitrary mixture
            solve = physics.eigen_solve
            resonance = solve.resonances[number - 1]
            physics.eigen_solve = dataclasses.replace(solve, resonances=[resonance, resonance])
            errors['degenerate refused'] = (0.0 if raises(lambda: optical_overlap(
                physics, 1, window, optical_normalisation='open')) else math.inf, 1.0)
            fallback = optical_overlap(physics, 1, window)
            errors['degenerate falls back'] = (0.0 if fallback.open is None and fallback.open_reason else math.inf, 1.0)

        physics, omega_vacuum, eps = _box_physics(polarization, 0.0)
        number, _ = _nearest(physics, omega_vacuum / math.sqrt(_BOX_EPS), 1)
        closed, automatic, opened = (
            optical_overlap(physics, number, window, optical_normalisation=choice)
            for choice in ('closed', 'automatic', 'open'))
        reference = _uniform_change(closed, inside)
        errors[f'{polarization} lossless: automatic is closed'] = (
            0.0 if automatic.open is None and _uniform_change(automatic, inside) == reference else math.inf, 1.0)
        if polarization == 'ez':   # hz: the closed form counts the copied image cells of the walls, the open one not
            errors['ez lossless: open equals closed'] = (
                abs(_uniform_change(opened.open, inside) / reference - 1.0), _LOSSLESS_TOLERANCE)
    errors['wrong resonance named'] = (0.0 if _names_stronger_light() else math.inf, 1.0)
    return _report(errors, details)


def _names_stronger_light() -> bool:
    """Whether made-up couplings warn of the resonance they should: rates [Hz] and Qs of three resonances, the first one
    chosen; ten times the rate, or a somewhat larger rate with a much larger Q that the solve resolves."""
    from .other_resonances import compare_resonances

    def warned(rates, qualities, chosen=1, **more):
        solve = SimpleNamespace(resonances=[
            SimpleNamespace(wavelength=1.55e-6, q_factor=quality, q_limit=1e13, pml_fraction=0.0,
                            text=lambda: 'made up', **more) for quality in qualities])
        optical = SimpleNamespace(name=_OPTICAL, eigen_solve=solve)

        def coupling(number):
            table = {'columns': ['mechanical_mode', 'zero_point_motion', 'g0'], 'scattering': 'forward', 'notes': [],
                     'rows': [[1, 1e-15, rates[number - 1]]], 'optical_frequency': C0 / 1.55e-6,
                     'optical_wavelength': 1.55e-6}
            return SimpleNamespace(optical_mode=number, typed_light=None, table=table, messages=[],
                                   evaluate=lambda _optical, _solid: table)
        asked = coupling(chosen)
        found = compare_resonances(asked, optical, None, coupling)
        return next((number for number in (1, 2, 3) if f'If you mean resonance {number}:' in asked.messages[0][1]),
                    0) if found else 0
    leaky = (2.8e5, 1.2e5, 8.8e5)
    return ([warned((1e3, 5e3, 9e5), (1e5, 1e5, 1e5)), warned((1e3, 5e3, 9e5), (1e5, 1e5, 1e5), chosen=3),
             warned(leaky, (1.2e4, 300.0, 7.8e4)), warned(leaky, (1.2e4, 300.0, 1.2e4))] == [3, 0, 3, 0]
            and not any(warned(leaky, (1.2e4, 300.0, quality)) for quality in (None, math.inf, math.nan, 1e13, -1e5))
            and not warned(leaky, (1.2e4, -2e4, 7.8e4))                        # its error is as large as that loss
            and not warned(leaky, (1.2e4, 300.0, 7.8e4), azimuthal_order=20)
            and not warned((2.8e5, 1.2e5, 4e5), (1.2e4, 300.0, 1.2e7)))


# ---- model runs ----
def _half_slab_spec():
    """The upper half of the slab on a symmetry plane (one open end), its breathing vibration, em_fdfd_ez."""
    half, cell = 0.5 * _THICKNESS, _THICKNESS / _CELLS
    width, height = half + _GAP_CELLS * cell, _LATERAL_CELLS * cell
    settings = {'wavelength': _WAVELENGTH, 'bc_x_lo': 'symmetric', 'bc_x_hi': 'cpml', 'bc_y_lo': 'pmc',
                'bc_y_hi': 'pmc', 'pml_cells': _PML_CELLS, 'pml_kappa_max': 1.0}
    coupling = FeatureSpec(_COUPLING, 'optomechanical_coupling', params={
        'optical_physics': _OPTICAL, 'optical_mode': 1, 'photoelastic': False, 'length': _LENGTH})
    spec = ModelSpec(
        title='Optomechanics self-test: breathing slab radiating into open space',
        domain=DomainSpec(size_x=width, size_y=height),
        geometry=[GeometrySpec('slab', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': half, 'y1': height})],
        materials=[MaterialSpec('glass', properties=dict(_GLASS), selection=['slab'])],
        physics=[PhysicsSpec(_OPTICAL, 'em_fdfd_ez', settings=settings),
                 PhysicsSpec(_SOLID, 'solid_mechanics',
                             features=[FeatureSpec('mirrors', 'roller', ['x_lo', 'y_lo', 'y_hi']), coupling])],
        mesh=MeshSpec(mode='uniform', dx=cell),
        study=StudySpec(type=OPTOMECHANICS_STUDY, settings={'n_mechanical_modes': 1, 'n_optical_resonances': 1}))
    spec.solver_defaults.backend = 'cpu'
    return spec


def _model_specs():
    return {'breathing': _half_slab_spec()}


def _check_model(results_by_name):
    """Table row of the breathing slab: g_om = -Re omega / t, dkappa_dx = -kappa / t at half thickness t (tip at 1)."""
    half, exact = 0.5 * _THICKNESS, _slab_omega()
    table = results_by_name['breathing'].result(_SOLID, _COUPLING)
    row = dict(zip(table['columns'], table['rows'][0]))
    young, poisson, density = (_GLASS[name] for name in ('youngs_modulus', 'poisson_ratio', 'rho'))
    speed = math.sqrt(young * (1.0 - poisson) / (density * (1.0 + poisson) * (1.0 - 2.0 * poisson)))
    motion = row['zero_point_motion'] / (2.0 * math.pi)
    errors = {'vibration frequency': (abs(row['frequency'] / (speed / (4.0 * half)) - 1.0), _FREQUENCY_TOLERANCE),
              'g0 = g_om x_zpf': (abs(row['g0'] / (row['g_om'] * motion) - 1.0), _IDENTITY_TOLERANCE),
              'g_kappa = dkappa_dx x_zpf': (abs(row['g_kappa'] / (row['dkappa_dx'] * motion) - 1.0),
                                            _IDENTITY_TOLERANCE),
              'open form used': (0.0 if table['optical_normalisation'] == 'open' else math.inf, 1.0),
              # beside notes on the light alone (Q = 3 radiates strongly) and on the vibrations that were searched
              'notes tell of both': (0.0 if all(any(text in note for note in table['notes']) for text in (
                  'the closed-cavity formula would give', 'also changes the linewidth')) else math.inf, 1.0)}
    errors.update(_rate_errors('slab', complex(row['g_om'], 0.5 * row['dkappa_dx']), exact, half, _SLAB_TOLERANCES))
    return _report(errors, {'row': row, 'optical_q_factor': table['optical_q_factor'], 'notes': table['notes']})


def _slab_3d_spec(kind):
    """The whole slab in 3D between two absorbing layers, q . n = 1 on both faces; kind 'yee' or 'tetrahedra'."""
    cell = _THICKNESS / _CELLS_3D[kind]
    side, gap = _LATERAL_3D[kind] * cell, 0.3 * _THICKNESS   # whole cells of both grids and of the solid's mesh
    faces = {'bc_x_lo': 'pmc', 'bc_x_hi': 'pmc', 'bc_y_lo': 'pec', 'bc_y_hi': 'pec', 'bc_z_lo': 'cpml',
             'bc_z_hi': 'cpml'}
    settings = {**faces, 'wavelength': _WAVELENGTH, 'pml_cells': _PML_3D[kind], 'pml_kappa_max': 1.0}
    coupling = FeatureSpec(_COUPLING, 'optomechanical_coupling', params={
        'optical_physics': _OPTICAL, 'optical_mode': 1, 'photoelastic': False, 'prescribed_normal_displacement': 1.0})
    tetrahedra = MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_THICKNESS / _SOLID_CELLS_3D,
                          mesher='builtin')
    if kind == 'yee':
        meshes, optical_mesh = [MeshSpec(name='grid', kind=TENSOR_MESH, mode='uniform', dx=cell), tetrahedra], 'grid'
    else:
        meshes, optical_mesh = [tetrahedra], 'tetrahedra'
        settings['discretization'] = 'quadratic'
    spec = ModelSpec(
        title=f'Optomechanics self-test: slab radiating into open space, 3D ({kind})',
        domain=DomainSpec(size_x=side, size_y=side, size_z=_THICKNESS + 2.0 * gap),
        geometry=[GeometrySpec('slab', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': gap, 'x1': side, 'y1': side,
                                               'z1': gap + _THICKNESS})],
        materials=[MaterialSpec('glass', properties=dict(_GLASS), selection=['slab'])],
        physics=[PhysicsSpec(_OPTICAL, 'em_fdfd_3d', settings=settings, mesh=optical_mesh),
                 PhysicsSpec(_SOLID, 'solid_mechanics_3d', settings={'discretization': 'quadratic'},
                             features=[FeatureSpec('clamp_lo', 'fixed', ['x_lo']),
                                       FeatureSpec('clamp_hi', 'fixed', ['x_hi']), coupling], mesh='tetrahedra')],
        meshes=meshes,
        study=StudySpec(type=OPTOMECHANICS_STUDY, settings={'n_mechanical_modes': 1, 'n_optical_resonances': 1}))
    spec.solver_defaults.backend = 'cpu'
    return spec


def _specs_3d():
    return {kind: _slab_3d_spec(kind) for kind in _CELLS_3D}


def _prescribed_change(table):
    """Complex d omega [rad/s] of the prescribed outward motion (1 m)."""
    return complex(table['prescribed_g_om'], 0.5 * table['prescribed_dkappa_dx'])


def _table_omega(table):
    """Complex omega [rad/s] of the table's resonance."""
    omega = 2.0 * math.pi * table['optical_frequency']
    return complex(omega, omega / (2.0 * table['optical_q_factor']))


def _check_3d(results_by_name):
    """prescribed_g_om and prescribed_dkappa_dx of both 3D solvers: twice the thickness derivative."""
    exact = _slab_omega()
    errors, details = {}, {'omega_expected': [exact.real, exact.imag]}
    for kind in _CELLS_3D:
        table = results_by_name[kind].result(_SOLID, _COUPLING)
        omega, change = _table_omega(table), _prescribed_change(table)
        errors[f'{kind} omega'] = (abs(omega / exact - 1.0), _TOLERANCES_3D['omega'])
        errors.update(_rate_errors(kind, 0.5 * change, exact, _THICKNESS, _TOLERANCES_3D))
        details[kind] = {'omega': [omega.real, omega.imag], 'prescribed_g_om': change.real,
                         'prescribed_dkappa_dx': 2.0 * change.imag, 'row': float_list(table['rows'][0])}
    return _report(errors, details)


def _sphere_specs():
    """{'sphere': quarter (r, z) sphere in open space, em_fdfd_bor m = 4, q . n = 1 on its surface}."""
    settings = {'azimuthal_order': _SPHERE_ORDER, 'wavelength': _SPHERE_WAVELENGTH, 'discretization': 'quadratic',
                'bc_x_hi': 'cpml', 'bc_y_lo': 'pmc', 'bc_y_hi': 'cpml', 'pml_cells': 10, 'pml_kappa_max': 1.0}
    coupling = FeatureSpec(_COUPLING, 'optomechanical_coupling', params={
        'optical_physics': _OPTICAL, 'optical_mode': 1, 'photoelastic': False, 'prescribed_normal_displacement': 1.0})
    spec = ModelSpec(
        title='Optomechanics self-test: expanding sphere radiating into open space',
        domain=DomainSpec(size_x=_SPHERE_WINDOW, size_y=_SPHERE_WINDOW),
        geometry=[GeometrySpec('sphere', 'circle', {'cx': 0.0, 'cy': 0.0, 'r': _SPHERE_RADIUS})],
        materials=[MaterialSpec('glass', properties=dict(_GLASS), selection=['sphere'])],
        physics=[PhysicsSpec(_OPTICAL, 'em_fdfd_bor', settings=settings),
                 PhysicsSpec(_SOLID, 'solid_mechanics', settings={'geometry': 'axisymmetric',
                                                                  'discretization': 'quadratic'},
                             features=[FeatureSpec('mirror', 'roller', ['y_lo']), coupling])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_SPHERE_H)],
        study=StudySpec(type=OPTOMECHANICS_STUDY, settings={'n_mechanical_modes': 1, 'n_optical_resonances': 2}))
    spec.solver_defaults.backend = 'cpu'
    return {'sphere': spec}


def _check_sphere(results_by_name):
    """prescribed_g_om = -Re omega / R and prescribed_dkappa_dx = -kappa / R of the computed resonance."""
    table = results_by_name['sphere'].result(_SOLID, _COUPLING)
    omega, change = _table_omega(table), _prescribed_change(table)
    errors = {'open form used': (0.0 if table['optical_normalisation'] == 'open' else math.inf, 1.0)}
    errors.update(_rate_errors('sphere', change, omega, _SPHERE_RADIUS, _SPHERE_TOLERANCES))
    return _report(errors, {'omega': [omega.real, omega.imag], 'q_factor': table['optical_q_factor'],
                            'prescribed_g_om': change.real, 'prescribed_dkappa_dx': 2.0 * change.imag})


OPTOMECHANICS_OPEN_CASES = (
    SelfTestCase(
        name='om_open_slab',
        label='Optomechanics: slab radiating into open space, frequency and linewidth change (E_z and H_z)',
        description=(
            f'CPU, scripted em_fdfd_ez / em_fdfd_hz: a slab (n = {_INDEX:g}, {_THICKNESS * 1e6:g} um) in vacuum '
            'between absorbing layers at normal incidence, resonance omega = C0 (pi m + j ln((n + 1) / (n - 1))) / '
            f'(n d) with m = {_ORDER} (Q = 2.9). The open-form overlap of outward moving faces must give d Re omega / '
            f'dd = -Re omega / d (relative {_SLAB_TOLERANCES["g_om"]:g}) and d kappa / dd = -kappa / d '
            f'({_SLAB_TOLERANCES["dkappa"]:g}), where the closed-cavity form is off by more than {_CLOSED_ERROR:g}; '
            'its photoelastic overlap of a uniform permittivity change must equal the central difference of the '
            f'complex eigenfrequency of the solver ({_DIFFERENCE_TOLERANCE:g}). A Bloch phase is refused.'),
        specs=no_runs, check=_check_slab),
    SelfTestCase(
        name='om_open_absorbing_box',
        label='Optomechanics: absorbing cavity, lossless cavity unchanged, degenerate resonances',
        description=(
            f'CPU, scripted em_fdfd_ez / em_fdfd_hz: a box with pec walls filled with eps = {_BOX_EPS:g} - '
            f'{_BOX_LOSS:g} j (Q = 10): the open-form overlap of a uniform permittivity change must equal -omega / (2 '
            f'eps), real and imaginary part (relative {_BOX_RATE_TOLERANCE:g}). Without loss the automatic choice must '
            'be the closed form itself and the open form must equal it. Two resonances of one frequency are refused by '
            'the open choice and fall back to the closed form with a reason in the automatic one. A made-up coupling '
            'must warn when another resonance couples 900 times as much, or 3 times as much with 6 times the Q, and '
            'not for a Q that the solve does not resolve or in a body of revolution.'),
        specs=no_runs, check=_check_box),
    SelfTestCase(
        name='om_open_breathing_slab',
        label='Optomechanics: breathing slab with one open end, coupling table',
        description=(
            'Model run (cpu backend): half of the om_open_slab slab on a symmetry plane, em_fdfd_ez with one absorbing '
            'layer, and its breathing vibration u = sin(pi x / (2 t)). The table must hold f = c_L / (4 t) (relative '
            f'{_FREQUENCY_TOLERANCE:g}), g_om = -Re omega / t, dkappa_dx = -kappa / t, g0 and g_kappa = these x '
            'x_zpf / 2 pi, the open normalisation and its two notes.'),
        specs=_model_specs, check=_check_model),
)

OPTOMECHANICS_OPEN_BOR_CASES = (
    SelfTestCase(
        name='om_open_sphere_bor',
        label='Optomechanics: sphere radiating into open space, expansion (body of revolution)',
        description=(
            f'Model run (cpu backend): a sphere (n = {_INDEX:g}, radius {_SPHERE_RADIUS * 1e6:g} um) in vacuum, '
            f'em_fdfd_bor m = {_SPHERE_ORDER} near {_SPHERE_WAVELENGTH * 1e6:g} um on quadratic triangles of '
            f'{_SPHERE_H * 1e9:g} nm (Q of tens). With one length scale a uniform expansion changes the complex '
            'frequency by -omega / R: prescribed_g_om = -Re omega / R (relative '
            f'{_SPHERE_TOLERANCES["g_om"]:g}), prescribed_dkappa_dx = -kappa / R ({_SPHERE_TOLERANCES["dkappa"]:g}).'),
        specs=_sphere_specs, check=_check_sphere),
)

OPTOMECHANICS_OPEN_3D_CASES = (
    SelfTestCase(
        name='om_open_slab_3d',
        label='Optomechanics: slab radiating into open space in 3D (Yee grid and tetrahedra)',
        description=(
            'Model runs (cpu backend): the om_open_slab slab as a thin 3D column (E along y between pec y walls, pmc x '
            f'walls, absorbing layers along z), em_fdfd_3d on a Yee grid of {_CELLS_3D["yee"]} cells and on quadratic '
            f'tetrahedra of {_CELLS_3D["tetrahedra"]} per thickness. Both faces moved out by 1 m must give '
            f'prescribed_g_om = -2 Re omega / d (relative {_TOLERANCES_3D["g_om"]:g}) and prescribed_dkappa_dx = -2 '
            f'kappa / d ({_TOLERANCES_3D["dkappa"]:g}) of the closed form.'),
        specs=_specs_3d, check=_check_3d, max_wall_time=300.0),
)
