"""Off-diagonal permittivity eps_xy / eps_xz / eps_yz in the 3D EM physics types: the material parameters shared by
em_fdfd_3d on tetrahedra (fem_tensor3d) and em_fdtd_3d (tensor_update3d), and the validation and memory estimate of
em_fdtd_3d with a crystal turned against the axes."""
import numpy as np

from ...core.constants import FACES_3D
from ...core.design_density import DESIGN_FEATURE_TYPES
from ...model.definition_helpers import (evaluates_to, plain_number, resolved_stepper_precision,
                                         selected_material_data)
from ...model.schema import Issue, Param, refusal_issue
from ..em.materials import loss_is_stepped
from .fem_tensor3d import SHEAR_ARRAYS, mirror_refusal
from .tensor_update3d import tensor_box_cells, tensor_values

_SHEAR_HELP = (
    '{name} = eps_{swapped} (real, relative) of a crystal whose axes are turned against x, y, z: the symmetric tensor '
    'eps = R diag(n^2) R^T, e.g. a uniaxial crystal with optic axis unit vector c: eps_ij = n_o^2 delta_ij + (n_e^2 - '
    'n_o^2) c_i c_j. A "crystal" dispersion entry with plane "full" and refractive_index sets all six entries from the '
    'Euler angles. Read by em_fdfd_3d on a tetrahedra mesh and by em_fdtd_3d (em_fdfd_3d on a tensor mesh: refused). '
    'No dispersion. heat_em_thermo_optic and electrostatics_em_pockels change the diagonal only. '
    'em_fdfd_3d on tetrahedra: full 3 x 3 tensor per element in the mass matrix and, stretched, in the PML shell; the '
    'matrix stays complex symmetric (S = S^T). solid_em_strain_optic_3d also adds the shear changes of a strained '
    'solid to these entries (kept apart: no material has to set them, mirror faces stay allowed, port and far_field '
    'faces in a strained medium warn of the part they leave out). wave_port faces take the entry between their two '
    'in-plane axes (a crystal with one principal axis along the port normal and any angle in the port plane). Refused: '
    'wave_port faces normal to '
    '{first} or {second}, periodic_port and '
    'far_field faces lying in the material, design_region objects made of it, symmetric / antisymmetric faces normal '
    'to {first} or {second}, optomechanical_coupling. '
    'em_fdtd_3d: symmetric positive definite averaging between the Yee faces (second order; the faces touching the '
    'crystal average 1 / eps instead of eps and ignore subpixel_smoothing); the time step stays that of the grid while '
    'every principal value is >= 1. Adds 26 B and about one more Yee step of work (a guess) per cell of the bounding '
    'box of these materials, nothing elsewhere. Refused: loss or poles in the material or in a cell touching it, '
    'half_storage, design regions, conformal_boundaries with a pec_domain, symmetric / antisymmetric faces normal to '
    '{first} or {second}; plane_wave_source boxes, beam sources and far_field surfaces touching the material; '
    'mode_source, mode_monitor and sparameters ports normal to {first} or {second} in it (ports normal to the third '
    'axis solve their modes with this entry, also in inhomogeneous guides). Dipoles, flux planes / boxes, field maps, '
    'probes, cpml, periodic and '
    'Bloch faces and staircased conductors work inside it. '
    'Allocated only when a material sets it.')
_SHEAR_TIP = (
    'Cross term of the permittivity of a crystal whose axes are turned: an electric field along {first} then also '
    'polarises the material along {second}. Usually empty; in the frequency domain it needs a tetrahedron mesh.\n\n'
    'Together the six values must describe a real crystal, so keep each cross term below the values along the axes.')
SHEAR_PARAMS = tuple(
    Param(name, 'float', 0.0, label=f'Relative permittivity, {name[-2:]} (off-diagonal)', unit='1',
          field_dependent=True, expands_to=(name,),
          help=_SHEAR_HELP.format(name=name, swapped=name[-1] + name[-2], first=name[-2], second=name[-1]),
          tip=_SHEAR_TIP.format(first=name[-2], second=name[-1]))
    for name in SHEAR_ARRAYS)
SHEAR_SCHEMA = {name: (0.0, (name,)) for name in SHEAR_ARRAYS}   # optional_material_schema entries
TENSOR_ITEM_LABEL = 'off-diagonal permittivity (row index uint16, D increments and corrections 6 x float32)'
COUPLED_SHEAR_ITEM_LABEL = 'strain-optic shear changes (3 x float32)'
_STRAIN_OPTIC_COUPLING = 'solid_em_strain_optic_3d'   # = coupling.definitions_strain_optic3d (not imported)
_PHOTOELASTIC_ARRAYS = ('photoelastic_p11', 'photoelastic_p12', 'photoelastic_p44')
_FACE_FEATURES = {'plane_wave_source': 'plane wave', 'gaussian_beam_source': 'Gaussian beam',
                  'focused_beam_source': 'focused beam', 'far_field': 'far field'}   # waves of diagonal media
_MODE_FEATURES = ('mode_source', 'mode_monitor')   # their mode solve takes the entry between the two in-plane axes


def port_normal_issue(names, where, normals, path):
    """Info Issue of ports whose modes cannot take some of the off-diagonal entries `names` (SHEAR_ARRAYS set by the
    materials `where`): normals = (feature name, normal axis 'x' / 'y' / 'z') pairs; None when every entry lies in the
    plane of every port."""
    refused = {}
    for feature_name, normal in normals:
        tilted = [name for name in names if normal in name[-2:]]
        if tilted:
            refused[feature_name] = f"{feature_name} (normal {normal}: {', '.join(tilted)})"
    if not refused:
        return None
    return Issue('info', path, f"{where}: {'; '.join(refused.values())} must not touch the material. A port solves the "
                               'modes of a crystal that is turned in the port plane, with one principal axis along the '
                               'port normal; a crystal tilted against the normal has forward and backward modes that '
                               'differ, which it cannot solve, and is refused. End the crystal in front of the port or '
                               'turn it about the port normal')


def fdtd_tensor_issues(vctx, physics_spec, settings_values, path, half_storage, design) -> list:
    """Issues of em_fdtd_3d with materials that set a non-zero eps_xy / eps_xz / eps_yz (the build backstops:
    tensor_update3d, physics3d); half_storage: the stepper stores fp16 fields, design: the physics has a design
    region."""
    found = []
    for material, properties, dispersion in selected_material_data(vctx.spec):
        names = tuple(name for name in SHEAR_ARRAYS
                      if evaluates_to(properties.get(name), vctx.parameters, lambda value: value != 0.0))
        if names:
            found.append((material.name, properties, dispersion, names))
    if not found:
        return []
    names = [name for name in SHEAR_ARRAYS if any(name in entry[3] for entry in found)]
    where = f"{', '.join(names)} of {', '.join(repr(entry[0]) for entry in found)}"
    enabled = {feature.type for feature in physics_spec.features if feature.enabled}
    issues = []
    if half_storage:
        issues.append(Issue('error', path, f'{where}: half_storage (fp16 fields) does not step off-diagonal '
                                           'permittivity: use a single-precision stepper solver'))
    if design:
        issues.append(Issue('error', path, f'{where}: a design region of em_fdtd_3d cannot be combined with a crystal '
                                           'turned against the axes; use em_fdfd_3d on a tetrahedra mesh'))
    if vctx.spec.solver_defaults.conformal_boundaries is True and 'pec_domain' in enabled:
        issues.append(Issue('error', path, f'{where}: conformal_boundaries with a pec_domain knows diagonal media '
                                           'only; switch the option off (staircased conductors may touch the crystal)'))
    refusal = mirror_refusal(names, {face: settings_values[f'bc_{face}'] for face in FACES_3D})
    if refusal is not None:
        issues.append(refusal_issue(vctx.spec, path, *refusal))
    dt = getattr(vctx.mesh, 'dt', None)
    for material_name, properties, dispersion, _ in found:
        material_path = ('material', material_name)
        isotropic = properties.get('eps_r', 1.0)
        diagonal = [plain_number(isotropic if properties.get(name) is None else properties[name], vctx.parameters)
                    for name in ('eps_xx', 'eps_yy', 'eps_zz')]
        smallest = min((value for value in diagonal if value), default=1.0)
        if dispersion or evaluates_to(properties.get('sigma_e'), vctx.parameters,
                                      lambda value: value != 0.0 and (not dt or loss_is_stepped(value, smallest, dt))):
            issues.append(Issue('error', material_path,
                                'em_fdtd_3d steps a material with off-diagonal permittivity without loss only: remove '
                                'sigma_e and the dispersion poles (also from materials touching it), or use em_fdfd_3d '
                                'on a tetrahedra mesh'))
        shear = [0.0 if properties.get(name) is None else plain_number(properties[name], vctx.parameters)
                 for name in SHEAR_ARRAYS]
        if any(value is None for value in diagonal + shear):   # field-dependent: judged by the build
            continue
        smallest = float(np.linalg.eigvalsh(tensor_values([diagonal], [shear]))[0, 0])
        if not smallest > 0.0:
            issues.append(Issue('error', material_path,
                                f'the permittivity tensor has a principal value {smallest:.4g} <= 0: the time domain '
                                'needs a positive definite tensor; check eps_xy, eps_xz, eps_yz against the products '
                                'of the diagonal values'))
    faces = [label for feature_type, label in _FACE_FEATURES.items() if feature_type in enabled]
    if faces:
        issues.append(Issue('info', path, f"{where}: the planes of {', '.join(faces)} must not touch the material "
                                          '(their waves are those of a diagonal permittivity; the build refuses it): '
                                          'keep a section of the same diagonal permittivity without off-diagonal '
                                          'entries around them'))
    issue = port_normal_issue(names, where, [(feature.name, feature.params.get('normal', 'z'))
                                             for feature in physics_spec.features
                                             if feature.enabled and feature.type in _MODE_FEATURES], path)
    if issue is not None:
        issues.append(issue)
    return issues


def _is_set(value) -> bool:
    return value is not None and not (isinstance(value, (int, float)) and value == 0)


def coupled_shear_obstacles(spec, physics_spec, solvers) -> list:
    """What of a spec keeps em_fdtd_3d from stepping the shear part of a strain-optic coupling (the model side of
    EMPhysics3D.coupled_shear_obstacle); solvers: resolved_solvers of the physics."""
    enabled = {feature.type for feature in physics_spec.features if feature.enabled}
    obstacles = []
    if resolved_stepper_precision(solvers) == 'half_storage':
        obstacles.append('half_storage fields')
    if not enabled.isdisjoint(DESIGN_FEATURE_TYPES):
        obstacles.append('a design region')
    if spec.solver_defaults.conformal_boundaries is True and 'pec_domain' in enabled:
        obstacles.append('conformal conductors (conformal_boundaries)')
    return obstacles


def takes_coupled_shear(context) -> bool:
    """Whether an enabled strain-optic coupling hands the shear part to this em_fdtd_3d (MemoryContext)."""
    name = context.physics_spec.name
    return (any(coupling.enabled and coupling.type == _STRAIN_OPTIC_COUPLING and coupling.target == name
                and coupling.params.get('keep_shear', True) for coupling in context.spec.couplings)
            and not coupled_shear_obstacles(context.spec, context.physics_spec, context.solvers))


def tensor_update_cells(context, shape, periodic) -> int:
    """Cells of the TensorUpdate3D box of a model (MemoryContext): the bounding box of the materials that set an
    off-diagonal entry (and of the photoelastic ones under takes_coupled_shear, a crystal entry counting as one: an
    upper bound) and one cell below it; 0 without any."""
    from ...materials import effective_material_data   # lazy: materials imports physics.em
    strained = takes_coupled_shear(context)
    regions = {region.name: region for region in context.material_regions}
    bounds = []
    for material in context.spec.materials:
        region = regions.get(material.name)
        if region is None:
            continue
        try:
            properties, _ = effective_material_data(material.library, material.properties, material.dispersion)
        except (ValueError, TypeError):   # reported by validate
            continue
        photoelastic = strained and (any(_is_set(properties.get(name)) for name in _PHOTOELASTIC_ARRAYS)
                                     or any(isinstance(entry, dict) and entry.get('model') == 'crystal'
                                            for entry in material.dispersion or ()))
        if photoelastic or any(_is_set(properties.get(name)) for name in SHEAR_ARRAYS):
            bounds.append(region.box_bounds)
    return tensor_box_cells(bounds, shape, periodic) if bounds else 0
