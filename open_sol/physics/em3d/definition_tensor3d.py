"""Off-diagonal permittivity eps_xy / eps_xz / eps_yz in the 3D EM physics types: the material parameters shared by
em_fdfd_3d on tetrahedra (fem_tensor3d) and em_fdtd_3d (tensor_update3d), and the validation and memory estimate of
em_fdtd_3d with a crystal turned against the axes."""
import numpy as np

from ...core.constants import FACES_3D
from ...model.definition_helpers import evaluates_to, plain_number, selected_material_data
from ...model.schema import Issue, Param, refusal_issue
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
    'faces in a strained medium warn). Refused where a feature knows diagonal media only: wave_port, periodic_port and '
    'far_field faces lying in the material, design_region objects made of it, symmetric / antisymmetric faces normal '
    'to {first} or {second}, optomechanical_coupling. '
    'em_fdtd_3d: symmetric positive definite averaging between the Yee faces (second order; the faces touching the '
    'crystal average 1 / eps instead of eps and ignore subpixel_smoothing); the time step stays that of the grid while '
    'every principal value is >= 1. Adds 26 B and about one more Yee step of work (a guess) per cell of the bounding '
    'box of these materials, nothing elsewhere. Refused: loss or poles in the material or in a cell touching it, '
    'half_storage, design regions, conformal_boundaries with a pec_domain, symmetric / antisymmetric faces normal to '
    '{first} or {second}; plane_wave_source boxes, mode and beam sources, mode_monitor, sparameters ports and '
    'far_field surfaces touching the material. Dipoles, flux planes / boxes, field maps, probes, cpml, periodic and '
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
_FACE_FEATURES = {'plane_wave_source': 'plane wave', 'mode_source': 'mode source', 'mode_monitor': 'mode monitor',
                  'sparameters': 'S-parameter ports', 'gaussian_beam_source': 'Gaussian beam',
                  'focused_beam_source': 'focused beam', 'far_field': 'far field'}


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
    for material_name, properties, dispersion, _ in found:
        material_path = ('material', material_name)
        if dispersion or evaluates_to(properties.get('sigma_e'), vctx.parameters, lambda value: value != 0.0):
            issues.append(Issue('error', material_path,
                                'em_fdtd_3d steps a material with off-diagonal permittivity without loss only: remove '
                                'sigma_e and the dispersion poles (also from materials touching it), or use em_fdfd_3d '
                                'on a tetrahedra mesh'))
        isotropic = properties.get('eps_r', 1.0)
        diagonal = [plain_number(isotropic if properties.get(name) is None else properties[name], vctx.parameters)
                    for name in ('eps_xx', 'eps_yy', 'eps_zz')]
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
    return issues


def _is_set(value) -> bool:
    return value is not None and not (isinstance(value, (int, float)) and value == 0)


def tensor_update_cells(context, shape, periodic) -> int:
    """Cells of the TensorUpdate3D box of a model (MemoryContext): the bounding box of the materials that set an
    off-diagonal entry and one cell below it; 0 without any."""
    from ...materials import effective_material_data   # lazy: materials imports physics.em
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
        if any(_is_set(properties.get(name)) for name in SHEAR_ARRAYS):
            bounds.append(region.box_bounds)
    return tensor_box_cells(bounds, shape, periodic) if bounds else 0
