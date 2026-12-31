"""Self-tests of the 3D optomechanical overlap: beside PEC walls (optomechanics_3d.yee_overlap) the moving-boundary rate
of a dielectric slab in a closed box on the Yee grid, the solid on its own tetrahedra mesh, against the layered-cavity
closed form (a cpu-backend model run); light and solid on two meshes of one curved surface (mesh_gap); light of half the
slab from a file, unfolded onto the whole one (saved_light, light_placement)."""
# Mirror planes, the D_n and photoelastic terms and m_eff are graded by the examples
# examples/multiphysics/analytic_optomechanics_slab_cavity_3d.json (tetrahedra optics) and .._yee_3d.json (Yee), whose
# slab touches no PEC cell.
import functools
import math
import tempfile
from pathlib import Path

import numpy as np

from ...core.constants import C0, TENSOR_MESH, TETRAHEDRON_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, OPTOMECHANICS_STUDY, SelfTestCase
from ...model.selftest_helpers import float_list, no_runs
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

# Two meshes of one box whose body ends at the curved surface x = 1/2 + bump (1 - cos(2 pi y)) / 2 (unit lengths, the
# box moved with it linearly down to 0 at its faces), under a coat the solid leaves out, thinner than the gap between
# the facets. A linear displacement is exact on every mesh, so q . n on the light's facets, the side of every sample
# and the photoelastic sum (a uniform strain x the light's volume of the body) have closed forms. Only q_n sees the
# gap, by the distance of the nearest point of the solid.
_BUMP = 0.12
_COAT = 0.004
_LIGHT_CELLS, _SOLID_CELLS = (8, 6, 2), (2, 5, 3)            # along x (each side of the surface), y, z
_GRADIENT = ((1.0, 0.3, -0.2), (0.1, -0.7, 0.4), (0.5, 0.2, 0.9))   # d u_c / d x_d
_GAP_TOLERANCE = 0.01                      # mean |error of q_n| / mean |q_n| (0.0025; without the gap 0.46)
_EXACT_TOLERANCE = 1e-12
_DEGREE = 4                                # quadrature rules of the samples

# The same slab with em_fdfd_3d on builtin tetrahedra, its upper half drawn above the mirror plane at the bottom of the
# box: the light goes through a file onto a solid drawn in full, H / 2 higher. The linear motion u_z = +-1 at the two
# faces is that of the prescribed rate, 2 d omega / dT.
_HALF_DX = 0.1e-6                          # cells end at the faces of the slab
_SAVED_G_TOLERANCE = 3e-3                  # relative (8.6e-4)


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


# ---- light and solid on two meshes ----
def _bumped_mesh(cells, bump):
    """TetrahedronMesh of the unit box with the regions body, coat and air (module comment)."""
    from ...fem.mesh3d import build_tetrahedron_mesh, structured_box_mesh
    x = np.concatenate([np.linspace(0.0, 0.5, cells[0] + 1), 0.5 + np.linspace(_COAT, 0.5, cells[0] + 1)])
    box = structured_box_mesh(x, np.linspace(0.0, 1.0, cells[1] + 1), np.linspace(0.0, 1.0, cells[2] + 1))
    centres = box.points[box.tets].mean(axis=1)[:, 0]
    points = np.array(box.points)
    share = np.interp(points[:, 0], (0.0, 0.5, 0.5 + _COAT, 1.0), (0.0, 1.0, 1.0, 0.0))
    points[:, 0] += share * 0.5 * bump * (1.0 - np.cos(2.0 * np.pi * points[:, 1]))
    return build_tetrahedron_mesh(points, box.tets, region=np.digitize(centres, (0.5, 0.5 + _COAT)),
                                  region_names=('body', 'coat', 'air'))


def _light_samples(mesh):
    """Overlap3D of unit light on the faces between the regions (normals out of side 0) and in all elements."""
    from ...fem.nedelec_faces3d import face_set
    from ...fem.quadrature3d import tetrahedron_rule
    from .optomechanics_3d import SIDE_SHIFT, Overlap3D, _element_samples
    pairs = mesh.face_elements.astype(np.int64)
    faces = np.flatnonzero((pairs[:, 1] >= 0) & (mesh.region[pairs[:, 0]] != mesh.region[pairs[:, 1]]))
    facets = face_set(mesh, faces, pairs[faces, 0])
    points, weights = facets.rule_points(_DEGREE)
    normals = facets.point_normals(_DEGREE).reshape(-1, 3)
    shift = np.repeat(SIDE_SHIFT * np.sqrt(2.0 * facets.areas), points.shape[1])[:, None] * normals
    points = points.reshape(-1, 3)
    elements = np.arange(mesh.n_elements)
    places, volumes = _element_samples(mesh, elements, tetrahedron_rule(_DEGREE))
    kernels = np.zeros((volumes.size, 6))
    kernels[:, :3] = volumes.reshape(-1, 1)
    return Overlap3D(omega=1.0, energy=1.0, points=points, normals=normals,
                     side_points=np.stack([points - shift, points + shift]), boundary_weights=weights.reshape(-1) + 0j,
                     volume_points=places.reshape(-1, 3), volume_eps=np.ones((volumes.size, 3)), volume_kernels=kernels,
                     wavelength=1.0, q_factor=math.inf, mesh_kind=TETRAHEDRON_MESH, mesh=mesh, interface_faces=faces,
                     volume_elements=elements)


def _check_two_meshes(_results):
    """The solid sampled across the gap against the linear field, and the refusal where a gap has no such cause."""
    from ...core.model_check import STRICT
    from ...fem.dofs3d import lagrange_dofs_3d
    from .optomechanics_3d import _SolidSampler3D
    light = _bumped_mesh(_LIGHT_CELLS, _BUMP)
    overlap = _light_samples(light)
    sides = np.repeat(light.region[light.face_elements[overlap.interface_faces]].T == 0,
                      len(overlap.points) // len(overlap.interface_faces), axis=1)
    gradient = np.array(_GRADIENT)
    exact = np.where(sides.any(axis=0), np.einsum('kc,kc->k', overlap.points @ gradient.T, overlap.normals), 0.0)

    def sampler(mesh):
        return _SolidSampler3D({'dofs': lagrange_dofs_3d(mesh, 1), 'solid': mesh.region == 0,
                                'p11': np.full(mesh.n_elements, 0.1), 'p12': np.full(mesh.n_elements, 0.3),
                                'p44': None}, overlap)

    solid = sampler(_bumped_mesh(_SOLID_CELLS, _BUMP))
    mode = solid.dofs.dof_points() @ gradient.T
    shares = solid.gap_shares(overlap)
    fractions = np.stack(solid.solid_fractions())
    # eps 1: Delta eps_ii = -(p11 S_ii + p12 (S_jj + S_kk)), summed over i
    expected = -(0.1 + 2.0 * 0.3) * np.trace(gradient) * float(light.volumes()[light.region == 0].sum())
    strained = solid.photoelastic(mode, [overlap])[0].real
    try:
        sampler(_bumped_mesh(_SOLID_CELLS, 0.0)).gap_shares(overlap).messages('coupling', STRICT)
        refused = math.inf                                    # a flat body under the light of the curved one
    except ValueError:
        refused = 0.0
    motion = solid.normal_displacements(mode)
    errors = {'q_n': (np.abs(motion - exact).sum() / np.abs(exact).sum(), _GAP_TOLERANCE),
              'coat moves': (np.abs(motion[~sides.any(axis=0)]).max(), _EXACT_TOLERANCE),
              'sides': (np.abs(fractions - sides).max(), _EXACT_TOLERANCE),
              'photoelastic': (_relative(strained, expected), _EXACT_TOLERANCE),
              'lost': (max(shares.surface_lost, shares.volume_lost), _EXACT_TOLERANCE),
              'nothing in the gap': (0.0 if min(10.0 * shares.surface_found, 1e3 * shares.volume_found) > 1.0
                                     else math.inf, 1.0),
              'one mesh searched': (float(len(sampler(light).near[0])), _EXACT_TOLERANCE),
              'flat body not refused': (refused, 1.0)}
    return _report(errors, {'surface_share_in_gap': shares.surface_found, 'volume_share_in_gap': shares.volume_found,
                            'widest_gap': shares.widest})


# ---- light from a file ----
def _half_specs():
    """The resonance of the upper half of the slab in its box (pec faces, the mirror plane at z = 0)."""
    a, b, height = _BOX
    faces = {f'bc_{axis}_{side}': 'pec' for axis in 'xyz' for side in ('lo', 'hi')}
    spec = ModelSpec(
        title='Optomechanics self-test: half a slab in a box, em_fdfd_3d on tetrahedra, for a file',
        domain=DomainSpec(size_x=a, size_y=b, size_z=0.5 * height),
        geometry=[GeometrySpec('slab', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.0, 'x1': a, 'y1': b,
                                               'z1': 0.5 * (_SLAB[1] - _SLAB[0])})],
        materials=[MaterialSpec('silica', properties={'eps_r': _EPS}, selection=['slab'])],
        physics=[PhysicsSpec(_OPTICAL, 'em_fdfd_3d', mesh='tetrahedra', settings={
            **faces, 'bc_z_lo': 'symmetric', 'wavelength': _TARGET_FACTOR * _reference(a, height)[0]})],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_HALF_DX, mesher='builtin')],
        study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1}))
    spec.solver_defaults.backend = 'cpu'
    return {'half': spec}


def _whole_slab():
    """(solid data as modal_overlap_data, its box) of the whole slab on a coarse mesh of the whole box."""
    from ...fem.dofs3d import lagrange_dofs_3d
    from ...fem.mesh3d import build_tetrahedron_mesh, structured_box_mesh
    a, b, height = _BOX
    box = structured_box_mesh(np.linspace(0.0, a, 4), np.linspace(0.0, b, 3),
                              np.array([0.0, _SLAB[0], 0.45 * height, _SLAB[1], height]))
    centres = box.points[box.tets].mean(axis=1)[:, 2]
    solid = (centres > _SLAB[0]) & (centres < _SLAB[1])
    mesh = build_tetrahedron_mesh(box.points, box.tets, region=np.where(solid, 0, -1), region_names=('slab',))
    constant = np.full(mesh.n_elements, 0.1)
    return ({'dofs': lagrange_dofs_3d(mesh, 1), 'solid': solid, 'p11': constant, 'p12': constant, 'p44': None},
            (np.array([0.0, 0.0, _SLAB[0]]), np.array([a, b, _SLAB[1]])))


def _check_saved_light(results_by_name):
    """The rate of the unfolded light on the whole slab; a wrong parity and changed bytes are noticed."""
    from ..em3d.saved_light import SavedLight, mirror_plane_problem, write_light
    from .light_placement import light_placements
    from .optomechanics_3d import _ImagedSolid, _with_energy, nedelec_overlap
    a, b, height = _BOX
    wavelength, rate = _reference(a, height)
    data, _ = write_light(results_by_name['half'].session.physics[_OPTICAL])
    solid_data, bounds = _whole_slab()
    with tempfile.TemporaryDirectory(prefix='open_sol_saved_light_') as folder:
        path = Path(folder) / 'half.light.npz'
        path.write_bytes(data)
        light = SavedLight(path)
        placements, factor = light_placements(light.mirror_planes, (0.0, 0.0, 0.5 * height),
                                              (0.0, 0.0, 0.0, a, b, height), ())
        overlap = _with_energy(nedelec_overlap(light, 1, bounds, placements=placements), factor)
        plane = light.mirror_planes[0]
        wrong = {**plane, 'parity': 'antisymmetric'}
        parity = 0.0 if mirror_plane_problem(light.light(1), wrong) and len(light.mirror_planes) == 1 else math.inf
        middle = data.index(b'mode_1.npy') + len(data) // 8                    # inside the coefficients of the field
        path.write_bytes(data[:middle] + bytes(255 - value for value in data[middle:middle + 8]) + data[middle + 8:])
        try:
            SavedLight(path).light(1)
            noticed = math.inf
        except ValueError:
            noticed = 0.0
    solid = _ImagedSolid(solid_data, overlap, placements, ())
    motion = np.zeros((solid_data['dofs'].n_dofs, 3))
    motion[:, 2] = (solid_data['dofs'].dof_points()[:, 2] - 0.5 * height) / (0.5 * (_SLAB[1] - _SLAB[0]))
    unfolded = overlap.rate(overlap.moving_boundary(solid.normal_displacements(motion)))
    errors = {'g_om': (_relative(unfolded, rate), _SAVED_G_TOLERANCE),
              'images': (abs(len(placements) - 2), _EXACT_TOLERANCE), 'wrong parity': (parity, 1.0),
              'changed bytes': (noticed, 1.0)}
    return _report(errors, {'g_om_over_2pi_GHz_per_nm': unfolded / (2.0 * math.pi) * 1e-18, 'file_bytes': len(data),
                            'wavelength_nm': overlap.wavelength * 1e9, 'reference_wavelength_nm': wavelength * 1e9})


OPTOMECHANICS_3D_CASES = (
    SelfTestCase(
        name='om_3d_saved_light',
        label='Optomechanics with light from a file: half a slab unfolded onto the whole one',
        description=(
            'Model run (cpu backend, 720 tetrahedra): the fundamental TE resonance of the upper half of a dielectric '
            f'slab across a closed box (eps {_EPS:g}, pec faces, the mirror plane at the bottom), written into a file '
            'and read back. On the whole slab, drawn half a box higher on another mesh, the light and its mirror image '
            f'give the rate 2 d omega / dT of the layered-cavity closed form within {_SAVED_G_TOLERANCE:g}; the field on the '
            'mirror plane contradicts the other parity, and changed bytes of the file are refused.'),
        specs=_half_specs, check=_check_saved_light, max_wall_time=120.0),
    SelfTestCase(
        name='om_3d_two_meshes',
        label='Optomechanics with 3D optics: light and solid on two meshes of one curved surface',
        description=(
            'No model run: samples of light on the facets and in the elements of one tetrahedra mesh of a box, whose '
            'body ends at a curved surface under a coat the solid leaves out, against the body on another mesh. A '
            f'linear displacement: q . n on the facets of the light within {_GAP_TOLERANCE:g} (mean) although a large '
            'share of the samples lies outside the solid mesh, no motion of the coat, the solid side of every sample '
            f'and the photoelastic sum of the uniform strain within {_EXACT_TOLERANCE:g}, no light lost; on one mesh '
            'nothing is searched, and a flat body under the light of the curved one is refused.'),
        specs=no_runs, check=_check_two_meshes, max_wall_time=60.0),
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
