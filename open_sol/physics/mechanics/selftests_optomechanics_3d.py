"""Self-tests of the optomechanics study with em_fdfd_3d optics (optomechanics_3d wiring): the moving-boundary rate of a
dielectric slab in a closed box against the layered-cavity closed form, on tetrahedra (whole and quarter model, the
mirrored effective mass) and on the Yee grid with the solid on its own tetrahedra mesh; cpu-backend model runs."""
import functools
import math

from ...core.constants import C0, TENSOR_MESH, TETRAHEDRON_MESH
from ...model.schema import OPTOMECHANICS_STUDY, SelfTestCase
from ...model.selftest_helpers import float_list
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)
from .selftests_optomechanics_fem import _report

_OPTICAL = 'em'
_OPTICAL_TYPE = 'em_fdfd_3d'
_SOLID = 'solid'
_SOLID_TYPE = 'solid_mechanics_3d'
_COUPLING = 'g0'
_STUDY = OPTOMECHANICS_STUDY

# A slab (eps 4, thickness T along z, centred) spanning a closed box a x b x H; the resonance is uniform along y and
# has one half wave along x (k_t = pi / a_eff), its profile in z even about the centre. TM (tetrahedra: pec x / z
# faces, pmc y faces): H_y = cos(k_t x) g(z), E = (E_x, 0, E_z), both the E_par and the D_n terms at the slab faces;
# root of kappa tan(kappa T / 2) / eps = G_TM with kappa^2 = eps k0^2 - k_t^2, gamma^2 = k0^2 - k_t^2, cladding d =
# (H_eff - T) / 2, G_TM = -gamma tan(gamma d) (gamma^2 > 0), gamma' tanh(gamma' d) (gamma^2 = -gamma'^2). TE (Yee: pec
# everywhere): E_y = sin(k_t x) f(z), E_par only; kappa tan(kappa T / 2) = G_TE = gamma cot(gamma d), gamma'
# coth(gamma' d), 1 / d at gamma = 0. A prescribed q . n = 1 moves both slab faces out: prescribed_g_om = 2 d omega /
# dT, central differences in T with one Richardson step.
_EPS = 4.0
# H = 0.6 um keeps the box small (whole: 10 x 4 x 6 cubes of 0.1 um); the nearest other resonance of the tetrahedra
# box (uniform in x, odd in z) lies ~13 % above the TM one in k0, so one optical resonance at a target 1 % above the
# closed-form wavelength is the TM one
_BOX = (1.0e-6, 0.4e-6, 0.6e-6)            # a, b, H [m]
_SLAB = (0.2e-6, 0.4e-6)                   # z extent [m]: T = 0.2 um (thinner than b: the lowest vibration bends in z)
_TARGET_FACTOR = 1.01                      # target wavelength / the closed-form one (the solve's nearest resonance)
_ROOT_SAMPLES = 4000                       # k0 scan points of the closed-form root search
_ROOT_SPAN = 3.0                           # scan k0 from k_t / sqrt(eps) to this x k_t
_DERIVATIVE_STEP = 1e-3                    # relative thickness step of the d omega / dT differences
_SILICA = {'eps_r': _EPS, 'youngs_modulus': 70e9, 'poisson_ratio': 0.17, 'rho': 2200.0}

# tetrahedra: builtin uniform 0.1 um (slab faces on mesh planes), quadratic Nedelec and Lagrange; the full model clamps
# both slab ends (x_lo, x_hi), the quarter model x_lo with Symmetry on x_hi / y_hi and the optics mirroring them
# (x_hi symmetric: E_z even, y_hi symmetric: E_x, E_z even)
_TETRA_DX = 0.1e-6
_TETRA_G_TOLERANCE = 1e-2                  # relative prescribed_g_om vs the closed form (TM)
_TETRA_WAVELENGTH_TOLERANCE = 2e-3         # relative
_MIRROR_TOLERANCE = 3e-2                   # quarter vs whole: lowest vibration frequency, m_eff (Kuhn meshes differ)
_PRESCRIBED_MIRROR_TOLERANCE = 5e-3        # quarter vs whole prescribed_g_om (the optical meshes differ likewise)

# Yee: 0.05 um cells; a pec face's outermost cell layer is the wall (its centre the PEC plane), so a_eff = a - dx,
# H_eff = H - dz; the slab's staircase is exact (faces on cell faces); the solid on a separate builtin tetrahedra mesh
_YEE_DX = 0.05e-6
_YEE_G_TOLERANCE = 2e-2                    # relative: second order in the cell size (staircase-free here)
_YEE_WAVELENGTH_TOLERANCE = 5e-3           # relative


# ---- closed form ----
def _characteristic(k0, k_t, thickness, cladding, polarization):
    """Layered-cavity characteristic function (module comment) at vacuum wavenumber k0 [1/m]: 0 at a resonance."""
    kappa = math.sqrt(max(_EPS * k0 ** 2 - k_t ** 2, 0.0))
    gamma_squared = k0 ** 2 - k_t ** 2
    slab = kappa * math.tan(0.5 * kappa * thickness)
    if polarization == 'tm':
        slab /= _EPS
        if gamma_squared > 0.0:
            gamma = math.sqrt(gamma_squared)
            return slab + gamma * math.tan(gamma * cladding)
        gamma = math.sqrt(-gamma_squared)
        return slab - gamma * math.tanh(gamma * cladding)
    if gamma_squared > 0.0:
        gamma = math.sqrt(gamma_squared)
        return slab - gamma / math.tan(gamma * cladding)
    if gamma_squared < 0.0:
        gamma = math.sqrt(-gamma_squared)
        return slab - gamma / math.tanh(gamma * cladding)
    return slab - 1.0 / cladding


@functools.lru_cache(maxsize=None)   # the specs and the checks ask the same thicknesses
def _fundamental(width, height, thickness, polarization):
    """Lowest even resonance k0 [1/m] of the slab box (effective width / height [m]): first sign change of the
    characteristic function on a k0 scan that brentq confirms as a root (a pole of tan / cot is rejected)."""
    from scipy.optimize import brentq
    k_t = math.pi / width
    cladding = 0.5 * (height - thickness)
    low = k_t / math.sqrt(_EPS) * (1.0 + 1e-9)
    step = (_ROOT_SPAN * k_t - low) / _ROOT_SAMPLES

    def function(k0):
        return _characteristic(k0, k_t, thickness, cladding, polarization)

    previous_k, previous = low, function(low)
    for index in range(1, _ROOT_SAMPLES + 1):
        k0 = low + index * step
        value = function(k0)
        if math.isfinite(value) and math.isfinite(previous) and previous * value < 0.0:
            root = brentq(function, previous_k, k0, xtol=1e-14 * k0, rtol=1e-14, maxiter=200)
            if abs(function(root)) < 1e-6 * k_t:
                return root
        previous_k, previous = k0, value
    raise ValueError(f'no {polarization} slab resonance found below {_ROOT_SPAN:g} k_t')


def _reference(width, height, polarization):
    """(vacuum wavelength [m], 2 d omega / dT [rad/s/m]) of the fundamental resonance at the slab thickness."""
    thickness = _SLAB[1] - _SLAB[0]
    k0 = _fundamental(width, height, thickness, polarization)

    def slope(step):
        upper = _fundamental(width, height, thickness + step, polarization)
        lower = _fundamental(width, height, thickness - step, polarization)
        return (upper - lower) / (2.0 * step)

    step = _DERIVATIVE_STEP * thickness
    derivative = (4.0 * slope(0.5 * step) - slope(step)) / 3.0
    return 2.0 * math.pi / k0, 2.0 * C0 * derivative


# ---- specs ----
def _slab_geometry(size_x, size_y):
    return [GeometrySpec('slab', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': _SLAB[0], 'x1': size_x, 'y1': size_y,
                                         'z1': _SLAB[1]})]


def _coupling():
    return FeatureSpec(_COUPLING, 'optomechanical_coupling', params={
        'optical_physics': _OPTICAL, 'optical_mode': 1, 'photoelastic': False, 'prescribed_normal_displacement': 1.0})


def _tetra_spec(quarter):
    """TM slab on builtin tetrahedra: the whole box, or its quarter x < a / 2, y < b / 2 mirrored on x_hi / y_hi."""
    a, b, height = _BOX
    wavelength, _ = _reference(a, height, 'tm')
    faces = {f'bc_{axis}_{side}': ('pmc' if axis == 'y' else 'pec') for axis in 'xyz' for side in ('lo', 'hi')}
    supports = [FeatureSpec('clamp_lo', 'fixed', ['x_lo'])]
    size_x, size_y = a, b
    if quarter:
        faces.update(bc_x_hi='symmetric', bc_y_hi='symmetric')
        supports += [FeatureSpec('mirror_x', 'symmetry', ['x_hi']), FeatureSpec('mirror_y', 'symmetry', ['y_hi'])]
        size_x, size_y = 0.5 * a, 0.5 * b
    else:
        supports.append(FeatureSpec('clamp_hi', 'fixed', ['x_hi']))
    spec = ModelSpec(
        title=f"Optomechanics self-test: slab in a box, em_fdfd_3d on tetrahedra ({'quarter' if quarter else 'whole'})",
        domain=DomainSpec(size_x=size_x, size_y=size_y, size_z=height), geometry=_slab_geometry(size_x, size_y),
        materials=[MaterialSpec('silica', properties=dict(_SILICA), selection=['slab'])],
        physics=[PhysicsSpec(_OPTICAL, _OPTICAL_TYPE, settings={
                     **faces, 'wavelength': _TARGET_FACTOR * wavelength, 'discretization': 'quadratic'}),
                 PhysicsSpec(_SOLID, _SOLID_TYPE, settings={'discretization': 'quadratic'},
                             features=[*supports, _coupling()])],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_TETRA_DX, mesher='builtin')],
        study=StudySpec(type=_STUDY, settings={'n_mechanical_modes': 1, 'n_optical_resonances': 1}))
    spec.solver_defaults.backend = 'cpu'
    return spec


def _tetra_specs():
    return {'whole': _tetra_spec(False), 'quarter': _tetra_spec(True)}


def _yee_specs():
    """TE slab: em_fdfd_3d on a tensor grid (pec faces), the solid on its own builtin tetrahedra mesh."""
    a, b, height = _BOX
    wavelength, _ = _reference(a - _YEE_DX, height - _YEE_DX, 'te')
    faces = {f'bc_{axis}_{side}': 'pec' for axis in 'xyz' for side in ('lo', 'hi')}
    spec = ModelSpec(
        title='Optomechanics self-test: slab in a box, em_fdfd_3d on the Yee grid, solid on tetrahedra',
        domain=DomainSpec(size_x=a, size_y=b, size_z=height), geometry=_slab_geometry(a, b),
        materials=[MaterialSpec('silica', properties=dict(_SILICA), selection=['slab'])],
        physics=[PhysicsSpec(_OPTICAL, _OPTICAL_TYPE, settings={**faces, 'wavelength': _TARGET_FACTOR * wavelength},
                             mesh='grid'),
                 PhysicsSpec(_SOLID, _SOLID_TYPE, settings={'discretization': 'quadratic'},
                             features=[FeatureSpec('clamp_lo', 'fixed', ['x_lo']),
                                       FeatureSpec('clamp_hi', 'fixed', ['x_hi']), _coupling()],
                             mesh='tetrahedra')],
        meshes=[MeshSpec(name='grid', kind=TENSOR_MESH, mode='uniform', dx=_YEE_DX),
                MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_TETRA_DX, mesher='builtin')],
        study=StudySpec(type=_STUDY, settings={'n_mechanical_modes': 1, 'n_optical_resonances': 1}))
    spec.solver_defaults.backend = 'cpu'
    return {'yee': spec}


# ---- checks ----
def _relative(measured, expected):
    return abs(measured / expected - 1.0) if expected else math.inf


def _check_tetra(results_by_name):
    """prescribed_g_om and the wavelength of both runs vs the TM closed form; quarter vs whole: prescribed_g_om, the
    lowest vibration frequency and m_eff (mirror_factor 4 unfolds the quarter)."""
    a, _, height = _BOX
    wavelength, rate = _reference(a, height, 'tm')
    tables = {name: results_by_name[name].result(_SOLID, _COUPLING) for name in ('whole', 'quarter')}
    errors, details = {}, {'reference_wavelength_nm': wavelength * 1e9, 'reference_g_om_over_2pi_GHz_per_nm':
                           rate / (2.0 * math.pi) * 1e-18}
    for name, table in tables.items():
        errors[f'{name} g_om'] = (_relative(table['prescribed_g_om'], rate), _TETRA_G_TOLERANCE)
        errors[f'{name} wavelength'] = (_relative(table['optical_wavelength'], wavelength),
                                        _TETRA_WAVELENGTH_TOLERANCE)
        details[f'{name}_g_om_over_2pi_GHz_per_nm'] = table['prescribed_g_om'] / (2.0 * math.pi) * 1e-18
        details[f'{name}_wavelength_nm'] = table['optical_wavelength'] * 1e9
        details[f'{name}_mirror_factor'] = table['mirror_factor']
        details[f'{name}_row'] = float_list(table['rows'][0][:7])
    whole, quarter = tables['whole'], tables['quarter']
    columns = list(whole['columns'])
    frequency, mass = columns.index('frequency'), columns.index('effective_mass')
    errors['quarter vs whole g_om'] = (_relative(quarter['prescribed_g_om'], whole['prescribed_g_om']),
                                       _PRESCRIBED_MIRROR_TOLERANCE)
    errors['quarter vs whole frequency'] = (_relative(quarter['rows'][0][frequency], whole['rows'][0][frequency]),
                                            _MIRROR_TOLERANCE)
    errors['quarter vs whole m_eff'] = (_relative(quarter['rows'][0][mass], whole['rows'][0][mass]), _MIRROR_TOLERANCE)
    errors['quarter mirror_factor'] = (0.0 if quarter['mirror_factor'] == 4.0 else math.inf, 1.0)
    return _report(errors, details)


def _check_yee(results_by_name):
    """prescribed_g_om and the wavelength vs the TE closed form on the effective (wall-centre) box."""
    a, _, height = _BOX
    wavelength, rate = _reference(a - _YEE_DX, height - _YEE_DX, 'te')
    table = results_by_name['yee'].result(_SOLID, _COUPLING)
    errors = {'g_om': (_relative(table['prescribed_g_om'], rate), _YEE_G_TOLERANCE),
              'wavelength': (_relative(table['optical_wavelength'], wavelength), _YEE_WAVELENGTH_TOLERANCE),
              'optical mesh': (0.0 if table['optical_mesh'] == TENSOR_MESH else math.inf, 1.0)}
    details = {'g_om_over_2pi_GHz_per_nm': table['prescribed_g_om'] / (2.0 * math.pi) * 1e-18,
               'reference_g_om_over_2pi_GHz_per_nm': rate / (2.0 * math.pi) * 1e-18,
               'wavelength_nm': table['optical_wavelength'] * 1e9, 'reference_wavelength_nm': wavelength * 1e9,
               'mechanical_row': float_list(table['rows'][0][:7])}
    return _report(errors, details)


_SLAB_TEXT = (f'a dielectric slab (eps {_EPS:g}, z {_SLAB[0] * 1e6:g} .. {_SLAB[1] * 1e6:g} um, E 70 GPa) across a '
              f'closed {_BOX[0] * 1e6:g} x {_BOX[1] * 1e6:g} x {_BOX[2] * 1e6:g} um box, the fundamental resonance '
              'uniform along y with one half wave along x; a solid_mechanics_3d on the slab whose '
              'optomechanical_coupling prescribes q . n = 1 m (photoelastic off), so prescribed_g_om = 2 d omega / dT '
              '(the layered-cavity closed form differentiated by central differences with a Richardson step)')

OPTOMECHANICS_3D_CASES = (
    SelfTestCase(
        name='om_3d_slab_tetrahedra',
        label='Optomechanics with 3D optics on tetrahedra: slab cavity, whole and quarter model',
        description=(
            f'Two model runs (cpu backend): {_SLAB_TEXT}. em_fdfd_3d (quadratic) and the solid share a builtin '
            f'tetrahedra mesh of {_TETRA_DX * 1e6:g} um; pec x / z faces, pmc y faces: the TM resonance (E_x and '
            'E_z, so the E_par and D_n terms of the slab faces). whole: the full box, the slab clamped at both ends; '
            'quarter: x < a / 2, y < b / 2 with optics mirrors (symmetric) and solid Symmetry features on x_hi / y_hi. '
            f'Expected: prescribed_g_om of each run within {_TETRA_G_TOLERANCE:g} relative of the closed form, the '
            f'wavelength within {_TETRA_WAVELENGTH_TOLERANCE:g}; quarter vs whole: prescribed_g_om within '
            f'{_PRESCRIBED_MIRROR_TOLERANCE:g}, the lowest vibration (bending in z) frequency and m_eff within '
            f'{_MIRROR_TOLERANCE:g} (the quarter m_eff x mirror_factor 4; the two Kuhn meshes differ), mirror_factor '
            '4.'),
        specs=_tetra_specs, check=_check_tetra, max_wall_time=900.0),
    SelfTestCase(
        name='om_3d_slab_yee',
        label='Optomechanics with 3D optics on the Yee grid: slab cavity, solid on its own mesh',
        description=(
            f'Model run (cpu backend): {_SLAB_TEXT}. em_fdfd_3d on a tensor grid of {_YEE_DX * 1e6:g} um cells with '
            'pec faces (the outermost cell layers are the walls: the closed form uses the box between their centres, '
            f'a - dx by H - dz), the TE resonance E_y; the solid on its own builtin tetrahedra mesh of '
            f'{_TETRA_DX * 1e6:g} um, located at the staircase faces. Expected: prescribed_g_om within '
            f'{_YEE_G_TOLERANCE:g} relative of the closed form, the wavelength within {_YEE_WAVELENGTH_TOLERANCE:g}, '
            'the optical mesh reported as tensor.'),
        specs=_yee_specs, check=_check_yee, max_wall_time=900.0),
)
