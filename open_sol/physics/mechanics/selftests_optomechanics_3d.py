"""Self-test of the optomechanics study with em_fdfd_3d optics beside PEC walls (optomechanics_3d.yee_overlap): the
moving-boundary rate of a dielectric slab in a closed box on the Yee grid, the solid on its own tetrahedra mesh, against
the layered-cavity closed form; a cpu-backend model run."""
# Mirror planes, the D_n and photoelastic terms and m_eff are graded by the examples
# examples/multiphysics/analytic_optomechanics_slab_cavity_3d.json (tetrahedra optics) and .._yee_3d.json (Yee), whose
# slab touches no PEC cell.
import functools
import math

from ...core.constants import C0, TENSOR_MESH, TETRAHEDRON_MESH
from ...model.schema import OPTOMECHANICS_STUDY, SelfTestCase
from ...model.selftest_helpers import float_list
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)
from .selftests_optomechanics_fem import _report

_OPTICAL = 'em'
_SOLID = 'solid'
_COUPLING = 'g0'

# A slab (eps 4, thickness T along z, centred) spanning a closed pec box a x b x H; the TE resonance E_y = sin(k_t x) f(z)
# is uniform along y with one half wave along x (k_t = pi / a_eff), f even about the centre: the E_par term only. Root of
# kappa tan(kappa T / 2) = G_TE with kappa^2 = eps k0^2 - k_t^2, gamma^2 = k0^2 - k_t^2, cladding d = (H_eff - T) / 2,
# G_TE = gamma cot(gamma d), gamma' coth(gamma' d) (gamma^2 = -gamma'^2), 1 / d at gamma = 0. A prescribed q . n = 1 moves
# both slab faces out: prescribed_g_om = 2 d omega / dT, central differences in T with one Richardson step.
_EPS = 4.0
_BOX = (1.0e-6, 0.4e-6, 0.6e-6)            # a, b, H [m]
_SLAB = (0.2e-6, 0.4e-6)                   # z extent [m]: T = 0.2 um
_TARGET_FACTOR = 1.01                      # target wavelength / the closed-form one (the solve's nearest resonance)
_ROOT_SAMPLES = 4000                       # k0 scan points of the closed-form root search
_ROOT_SPAN = 3.0                           # scan k0 from k_t / sqrt(eps) to this x k_t
_DERIVATIVE_STEP = 1e-3                    # relative thickness step of the d omega / dT differences
_SILICA = {'eps_r': _EPS, 'youngs_modulus': 70e9, 'poisson_ratio': 0.17, 'rho': 2200.0}
_SOLID_DX = 0.1e-6                         # builtin uniform tetrahedra of the solid

# 0.05 um Yee cells; a pec face's outermost cell layer is the wall (its centre the PEC plane), so a_eff = a - dx,
# H_eff = H - dz; the slab's staircase is exact (faces on cell faces)
_YEE_DX = 0.05e-6
# the discrete slab mode (4 sin^2(q dz / 2) / dz^2 = eps k0^2 - k_x^2, x likewise) is 6.6e-3 long in wavelength and 1.7e-2
# low in g_om at this cell size: second order, the tolerances sit just above
_YEE_G_TOLERANCE = 2e-2                    # relative
_YEE_WAVELENGTH_TOLERANCE = 1e-2           # relative


# ---- closed form ----
def _characteristic(k0, k_t, thickness, cladding):
    """Layered-cavity TE characteristic function (module comment) at vacuum wavenumber k0 [1/m]: 0 at a resonance."""
    kappa = math.sqrt(max(_EPS * k0 ** 2 - k_t ** 2, 0.0))
    gamma_squared = k0 ** 2 - k_t ** 2
    slab = kappa * math.tan(0.5 * kappa * thickness)
    if gamma_squared > 0.0:
        gamma = math.sqrt(gamma_squared)
        return slab - gamma / math.tan(gamma * cladding)
    if gamma_squared < 0.0:
        gamma = math.sqrt(-gamma_squared)
        return slab - gamma / math.tanh(gamma * cladding)
    return slab - 1.0 / cladding


@functools.lru_cache(maxsize=None)   # the spec and the check ask the same thicknesses
def _fundamental(width, height, thickness):
    """Lowest even resonance k0 [1/m] of the slab box (effective width / height [m]): first sign change of the
    characteristic function on a k0 scan that brentq confirms as a root (a pole of tan / cot is rejected)."""
    from scipy.optimize import brentq
    k_t = math.pi / width
    cladding = 0.5 * (height - thickness)
    low = k_t / math.sqrt(_EPS) * (1.0 + 1e-9)
    step = (_ROOT_SPAN * k_t - low) / _ROOT_SAMPLES

    def function(k0):
        return _characteristic(k0, k_t, thickness, cladding)

    previous_k, previous = low, function(low)
    for index in range(1, _ROOT_SAMPLES + 1):
        k0 = low + index * step
        value = function(k0)
        if math.isfinite(value) and math.isfinite(previous) and previous * value < 0.0:
            root = brentq(function, previous_k, k0, xtol=1e-14 * k0, rtol=1e-14, maxiter=200)
            if abs(function(root)) < 1e-6 * k_t:
                return root
        previous_k, previous = k0, value
    raise ValueError(f'no TE slab resonance found below {_ROOT_SPAN:g} k_t')


def _reference(width, height):
    """(vacuum wavelength [m], 2 d omega / dT [rad/s/m]) of the fundamental resonance at the slab thickness."""
    thickness = _SLAB[1] - _SLAB[0]
    k0 = _fundamental(width, height, thickness)

    def slope(step):
        return (_fundamental(width, height, thickness + step)
                - _fundamental(width, height, thickness - step)) / (2.0 * step)

    step = _DERIVATIVE_STEP * thickness
    derivative = (4.0 * slope(0.5 * step) - slope(step)) / 3.0
    return 2.0 * math.pi / k0, 2.0 * C0 * derivative


# ---- spec ----
def _yee_specs():
    """TE slab: em_fdfd_3d on a tensor grid (pec faces), the solid on its own builtin tetrahedra mesh."""
    a, b, height = _BOX
    wavelength, _ = _reference(a - _YEE_DX, height - _YEE_DX)
    faces = {f'bc_{axis}_{side}': 'pec' for axis in 'xyz' for side in ('lo', 'hi')}
    coupling = FeatureSpec(_COUPLING, 'optomechanical_coupling', params={
        'optical_physics': _OPTICAL, 'optical_mode': 1, 'photoelastic': False, 'prescribed_normal_displacement': 1.0})
    spec = ModelSpec(
        title='Optomechanics self-test: slab in a box, em_fdfd_3d on the Yee grid, solid on tetrahedra',
        domain=DomainSpec(size_x=a, size_y=b, size_z=height),
        geometry=[GeometrySpec('slab', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': _SLAB[0], 'x1': a, 'y1': b,
                                               'z1': _SLAB[1]})],
        materials=[MaterialSpec('silica', properties=dict(_SILICA), selection=['slab'])],
        physics=[PhysicsSpec(_OPTICAL, 'em_fdfd_3d', settings={**faces, 'wavelength': _TARGET_FACTOR * wavelength},
                             mesh='grid'),
                 PhysicsSpec(_SOLID, 'solid_mechanics_3d', settings={'discretization': 'quadratic'},
                             features=[FeatureSpec('clamp_lo', 'fixed', ['x_lo']),
                                       FeatureSpec('clamp_hi', 'fixed', ['x_hi']), coupling],
                             mesh='tetrahedra')],
        meshes=[MeshSpec(name='grid', kind=TENSOR_MESH, mode='uniform', dx=_YEE_DX),
                MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_SOLID_DX, mesher='builtin')],
        study=StudySpec(type=OPTOMECHANICS_STUDY, settings={'n_mechanical_modes': 1, 'n_optical_resonances': 1}))
    spec.solver_defaults.backend = 'cpu'
    return {'yee': spec}


# ---- check ----
def _relative(measured, expected):
    return abs(measured / expected - 1.0) if expected else math.inf


def _check_yee(results_by_name):
    """prescribed_g_om and the wavelength vs the TE closed form on the effective (wall-centre) box."""
    a, _, height = _BOX
    wavelength, rate = _reference(a - _YEE_DX, height - _YEE_DX)
    table = results_by_name['yee'].result(_SOLID, _COUPLING)
    errors = {'g_om': (_relative(table['prescribed_g_om'], rate), _YEE_G_TOLERANCE),
              'wavelength': (_relative(table['optical_wavelength'], wavelength), _YEE_WAVELENGTH_TOLERANCE),
              'optical mesh': (0.0 if table['optical_mesh'] == TENSOR_MESH else math.inf, 1.0)}
    details = {'g_om_over_2pi_GHz_per_nm': table['prescribed_g_om'] / (2.0 * math.pi) * 1e-18,
               'reference_g_om_over_2pi_GHz_per_nm': rate / (2.0 * math.pi) * 1e-18,
               'wavelength_nm': table['optical_wavelength'] * 1e9, 'reference_wavelength_nm': wavelength * 1e9,
               'mechanical_row': float_list(table['rows'][0][:7])}
    return _report(errors, details)


OPTOMECHANICS_3D_CASES = (
    SelfTestCase(
        name='om_3d_slab_yee',
        label='Optomechanics with 3D optics on the Yee grid: slab touching PEC walls, solid on its own mesh',
        description=(
            f'Model run (cpu backend): a dielectric slab (eps {_EPS:g}, z {_SLAB[0] * 1e6:g} .. {_SLAB[1] * 1e6:g} um, E '
            f'70 GPa) across a closed {_BOX[0] * 1e6:g} x {_BOX[1] * 1e6:g} x {_BOX[2] * 1e6:g} um box, the fundamental TE '
            'resonance E_y uniform along y with one half wave along x; a solid_mechanics_3d on the slab whose '
            'optomechanical_coupling prescribes q . n = 1 m (photoelastic off), so prescribed_g_om = 2 d omega / dT (the '
            'layered-cavity closed form differentiated by central differences with a Richardson step). em_fdfd_3d on a '
            f'tensor grid of {_YEE_DX * 1e6:g} um cells with pec faces (the outermost cell layers are the walls: the '
            'closed form uses the box between their centres, a - dx by H - dz): the slab faces end at PEC cells, whose '
            f'links the overlap splits by the PEC rule; the solid on its own builtin tetrahedra mesh of '
            f'{_SOLID_DX * 1e6:g} um, located at the staircase faces. Expected: prescribed_g_om within '
            f'{_YEE_G_TOLERANCE:g} relative of the closed form, the wavelength within {_YEE_WAVELENGTH_TOLERANCE:g}, '
            'the optical mesh reported as tensor.'),
        specs=_yee_specs, check=_check_yee, max_wall_time=900.0),
)
