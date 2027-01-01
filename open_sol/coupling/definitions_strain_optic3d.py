"""Coupling type solid_em_strain_optic_3d (solid_mechanics_3d -> the 3D optical types): the stress-induced change of
the refractive index (law, strain and signs: physics/mechanics/strain_optic3d.py); discovered and registered by
definitions.register.

One-way: the shown static strain of the solid changes the permittivity, light loads nothing back (em_solid_optical_force
is 2D). The optics solve on the undeformed mesh: the change of shape is not mapped (the 2D coupling's stretch image is
exact for an isotropic in-plane strain only, which a 3D strain never is). em_modes is 2D, so a 3D model feeds the mode
sets of em_eme_3d and of the em_fdfd_3d ports instead."""
import numpy as np

from ..core.backend import to_host
from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH
from ..core.domain import mesh_domain
from ..core.mirror import mirror_faces
from ..core.model_check import model_check_of
from ..model.definition_helpers import evaluates_to, mesh_kind_of, selected_material_data
from ..model.schema import CouplingType, Issue, Param
from ..physics.em.index_reference import INDEX_SLOTS
from ..physics.em3d.definition_tensor3d import coupled_shear_obstacles
from ..physics.em3d.fem_tensor3d import SHEAR_ARRAYS, SHEAR_SHIFT_SLOTS
from ..physics.mechanics.definition import SOLID_3D_TYPE_NAME
from ..physics.mechanics.definition_optomechanics import crystal_photoelastic_tensor
from ..physics.mechanics.strain_optic3d import (AXIS_SLOTS, DROPPED_SHEAR_LIMIT, DROPPED_SHEAR_WARNING,
                                                OWN_SHEAR_WARNING, PHOTOELASTIC_ARRAYS, StrainOpticChange3D,
                                                index_shift_transform, map_cells, own_shear_ratio,
                                                shear_shift_transform)
from ..physics.potential.piezoresistive import axis_aligned, crystal_rotation
from .coupling_term import CouplingGroup, CouplingTerm
from .definitions import INDEX_SUM_TEXT, dispersive_background_issues
from .index_terms import after_source_step, index_slots, physics_and_type

STRAIN_OPTIC_3D_COUPLING = 'solid_em_strain_optic_3d'
_EM_FDTD_TYPE = 'em_fdtd_3d'       # = the em3d / eme type names (not imported)
_EM_FDFD_TYPE = 'em_fdfd_3d'
_EM_EME_TYPE = 'em_eme_3d'
_THERMO_OPTIC = 'heat_em_thermo_optic'   # = definitions coupling name
_EULER_PARAMS = ('euler_phi', 'euler_theta', 'euler_psi')
_STIFF_NAMES = ('youngs_modulus', 'c11', 'shear_modulus', 'bulk_modulus')
_SLOT_AXES = {slot: axis for axis, slot in AXIS_SLOTS.items()}
_MIRROR_RELATIVE = 1e-9            # an odd entry of p below this share of its largest is round-off


def _rotation(values):
    return crystal_rotation(*(values[name] for name in _EULER_PARAMS))


# ---- create (worker thread, run backend) ----
def _material_labels(ctx) -> np.ndarray:
    """Host int16 1 + number of the spec material of every cell / element of the context's mesh, flat (0: none)."""
    if ctx.domain.grid_kind == TENSOR_MESH:
        return np.asarray(to_host(ctx.material_index)).ravel()
    labels = np.zeros(ctx.domain.n_elements, dtype=np.int16)
    for index, region in enumerate(ctx.material_regions):
        labels[np.asarray(to_host(region.mask), dtype=bool)] = index + 1
    return labels


def _photoelastic_labels(ctx) -> tuple:
    """(labels of the materials that set a photoelastic coefficient, {label: (6, 6) p of a crystal entry})."""
    materials = {material.name: material for material in ctx.spec.materials}
    labels, crystals = [], {}
    for index, region in enumerate(ctx.material_regions):
        tensor = crystal_photoelastic_tensor(materials[region.name])
        if tensor is not None:
            crystals[index + 1] = tensor
        # a literal 0 stays 0; any other value may be swept or follow a state during the run
        if tensor is not None or any(region.properties.get(name) not in (None, 0)
                                     for name in PHOTOELASTIC_ARRAYS):
            labels.append(index + 1)
    return labels, crystals


def _photoelastic_cells(ctx, coupling_spec, check) -> tuple:
    """(flat target cells, their solid cells, [(positions, crystal p)]) of the photoelastic materials; refuses a
    material the solid's mesh does not hold (overridden: its cells are left out)."""
    source_ctx = ctx.for_physics(coupling_spec.source)
    target_labels = _material_labels(ctx)
    source_labels = target_labels if source_ctx.mesh_name == ctx.mesh_name else _material_labels(source_ctx)
    labels, crystals = _photoelastic_labels(ctx)
    cells = np.flatnonzero(np.isin(target_labels, labels))
    source = map_cells(mesh_domain(source_ctx.domain), source_labels, mesh_domain(ctx.domain), target_labels, cells)
    missing = source < 0
    if missing.any():
        names = [ctx.material_regions[label - 1].name for label in np.unique(target_labels[cells[missing]])]
        check.refuse(f"coupling '{coupling_spec.name}': the mesh '{source_ctx.mesh_name}' of '{coupling_spec.source}' "
                     f"has no cell of the photoelastic material(s) {', '.join(names)} (thinner than its cells?): "
                     'refine it there', 'their index stays that of the unstressed material',
                     key=('strain optic cells', coupling_spec.name))
        cells, source = cells[~missing], source[~missing]
    held = target_labels[cells]
    return cells, source, [(np.flatnonzero(held == label), tensor) for label, tensor in crystals.items()]


def _shear_target(ctx, coupling_spec, target_type, values) -> tuple:
    """(whether the target takes the off-diagonal changes, why not, the function naming its cells that take none or
    None) of a build."""
    if not values['keep_shear']:
        return False, 'keep_shear is off', None
    if ctx.domain.grid_kind == TETRAHEDRON_MESH:
        return True, '', None
    if target_type.name != _EM_FDTD_TYPE:
        return False, 'this wave physics holds a diagonal permittivity only', None
    solver = ctx.sim.physics[coupling_spec.target]
    obstacle = solver.coupled_shear_obstacle()
    if obstacle:
        return False, f'em_fdtd_3d cannot step it together with {obstacle}', None
    return True, '', solver.uncoupled_shear_cells


def _create(ctx, coupling_spec, values, every):
    """CouplingGroup of the three 'index' terms and, for em_fdfd_3d on tetrahedra and em_fdtd_3d, the three 'sum' terms
    of the off-diagonal entries (after them: they read the n0 the index slots record), all reading one
    StrainOpticChange3D."""
    target_type = ctx.registry.physics_type(ctx.spec.physics_by_name(coupling_spec.target).type)
    check = model_check_of(ctx.domain)
    keeps_shear, reason, uncoupled = _shear_target(ctx, coupling_spec, target_type, values)
    cells, source, crystals = _photoelastic_cells(ctx, coupling_spec, check)
    materials = ctx.domain.materials
    change = StrainOpticChange3D(coupling_spec.name, ctx.sim.physics[coupling_spec.source], materials, ctx.xp, cells,
                                 source, _rotation(values), crystals, keeps_shear, check, reason, uncoupled)
    entries = [(slot, index_shift_transform(change, slot, _SLOT_AXES[slot]), 'index')
               for slot in index_slots(target_type)]
    if keeps_shear:
        entries += [(slot, shear_shift_transform(change, array[-2:]), 'sum')
                    for slot, array in SHEAR_SHIFT_SLOTS.items()]
        ratio = own_shear_ratio(materials, SHEAR_ARRAYS, change.cells)
        if ratio > OWN_SHEAR_WARNING:
            check.warn(f"coupling '{coupling_spec.name}': a photoelastic crystal has off-diagonal permittivity up to "
                       f'{ratio:.2g} of its diagonal',
                       'the strain-optic change uses the diagonal n0 only, so it is off by about that share',
                       key=('strain optic own shear', coupling_spec.name))
    transfers_after_source = after_source_step(ctx, coupling_spec, every)
    return CouplingGroup([CouplingTerm(coupling_spec.source, 'strain_xx', coupling_spec.target, slot, transform,
                                       every=1, name=f'{coupling_spec.name}.{slot}',
                                       after_source_step=transfers_after_source, contribution=contribution)
                          for slot, transform, contribution in entries], every=every, name=coupling_spec.name,
                         after_source_step=transfers_after_source)


def _writes(vctx, coupling_spec):
    """{index slot: 'index'}, plus {shear slot: 'sum'} into a tetrahedral em_fdfd_3d and into em_fdtd_3d."""
    physics_spec, physics_type = physics_and_type(vctx, coupling_spec.target)
    if physics_type is None:
        return {}
    writes = dict.fromkeys(index_slots(physics_type), 'index')
    if coupling_spec.params.get('keep_shear', True) and (mesh_kind_of(vctx, physics_spec) == TETRAHEDRON_MESH
                                                         or physics_type.name == _EM_FDTD_TYPE):
        writes.update(dict.fromkeys(SHEAR_SHIFT_SLOTS, 'sum'))
    return writes


# ---- validation (CPU) ----
def _odd_under_mirror(tensor, axis) -> bool:
    """Whether a (6, 6) Voigt p has an entry that changes sign under the reflection of model axis 'x' | 'y' | 'z'."""
    pairs = ('xx', 'yy', 'zz', 'yz', 'xz', 'xy')
    counts = np.array([pair.count(axis) for pair in pairs])
    odd = (counts[:, None] + counts[None, :]) % 2 == 1
    sizes = np.abs(np.asarray(tensor, dtype=np.float64))
    return bool(sizes[odd].max(initial=0.0) > _MIRROR_RELATIVE * sizes.max(initial=0.0))


def _material_issues(vctx, path, rotation):
    """Warnings: nothing photoelastic, a photoelastic material that is no solid, angles without a p44; errors: a crystal
    or cube axes that the model's mirror planes do not keep."""
    issues, photoelastic, cubic, isotropic_law = [], False, False, False
    parameters = vctx.parameters
    planes = sorted(mirror_faces(vctx.spec))
    for material, properties, _ in selected_material_data(vctx.spec, unresolved=True):
        if properties is None:   # reported at the material: may be photoelastic
            photoelastic = cubic = True
            continue
        try:
            tensor = crystal_photoelastic_tensor(material)
        except (ValueError, TypeError, KeyError):   # reported at the material
            continue
        sets = [name for name in PHOTOELASTIC_ARRAYS
                if evaluates_to(properties.get(name), parameters, lambda value: value != 0.0)]
        if tensor is None and not sets:
            continue
        photoelastic = True
        if not any(evaluates_to(properties.get(name), parameters, lambda value: value > 0.0)
                   for name in _STIFF_NAMES):
            issues.append(Issue('warning', path, f"material '{material.name}' has photoelastic data but no stiffness "
                                                 '(youngs_modulus or c11): it is empty space for the solid, so it has '
                                                 'no strain and its index does not change'))
        if tensor is None:
            isotropic_law = True
            cubic = cubic or properties.get('photoelastic_p44') is not None
            continue
        broken = [face for face in planes if _odd_under_mirror(tensor, face[0])]
        if broken:
            issues.append(Issue('error', path, f"material '{material.name}': its crystal photoelastic tensor is not "
                                               f"its own mirror image at {', '.join(broken)}; model the whole "
                                               'structure across that plane'))
    if not photoelastic:
        issues.append(Issue('warning', path, 'no selected material sets photoelastic_p11 / _p12 / _p44 or a crystal '
                                             'entry with photoelastic data: the coupling changes no index'))
    if rotation is not None and not axis_aligned(rotation):
        if planes and cubic:
            issues.append(Issue('error', path, 'the crystal angles do not keep the cube axes on the model axes, so the '
                                               f"index change is not its own mirror image at {', '.join(planes)}: "
                                               'model the whole structure or use angles in steps of 90 degrees'))
        elif isotropic_law and not cubic:
            issues.append(Issue('info', path, 'the crystal angles change nothing: no material sets photoelastic_p44, '
                                              'and without it the material is isotropic (p44 = (p11 - p12) / 2)'))
    return issues


def _target_issues(vctx, coupling_spec, physics_spec, physics_type, path):
    """Infos on what the wave physics does with the change: the dropped shear part, the material index of the time
    domain, the mode sets of the eigenmode expansion, the growth factor of a thermo-optic coupling beside it."""
    issues = []
    dropped = ('the changes caused by shear strain (eps_yz, eps_xz, eps_xy) are left out; the run warns when they '
               f'exceed {DROPPED_SHEAR_WARNING:g} of the kept ones and stops above {DROPPED_SHEAR_LIMIT:g} '
               '(model_check)')
    if not coupling_spec.params.get('keep_shear', True):
        issues.append(Issue('info', path, f'keep_shear is off: {dropped}'))
    elif physics_type.name == _EM_FDTD_TYPE:
        obstacles = coupled_shear_obstacles(vctx.spec, physics_spec, vctx.solvers(physics_spec))
        if obstacles:
            issues.append(Issue('info', path, f"'{physics_spec.name}' steps a diagonal permittivity together with "
                                              f"{' and '.join(obstacles)}: {dropped}"))
        else:
            issues.append(Issue('info', path, 'the changes caused by shear strain (eps_yz, eps_xz, eps_xy) add about '
                                              'one more field update per cell of the box around the photoelastic '
                                              'materials to every time step (a guess); switch keep_shear off to leave '
                                              'them out. They stay out in absorbing, dispersive, nonlinear and gain '
                                              'materials and in the cells beside them'))
    elif mesh_kind_of(vctx, physics_spec) != TETRAHEDRON_MESH:
        issues.append(Issue('info', path, f"'{physics_spec.name}' holds a diagonal permittivity: {dropped}. em_fdtd_3d "
                                          'and em_fdfd_3d on a tetrahedra mesh keep them'))
    if physics_type.name == _EM_FDTD_TYPE:
        issues.append(Issue('info', path, 'em_fdtd_3d stores at most 65534 material combinations: a strain that varies '
                                          'from cell to cell is rounded to steps of a few percent of its range (a '
                                          'guess; the log gives the largest deviation in eps after each material '
                                          'change: compare it with 2 n0 dn)'))
    elif physics_type.name == _EM_EME_TYPE:
        issues.append(Issue('info', path, 'em_eme_3d solves one set of modes per z stretch of constant cross-section: '
                                          'a strain that varies along z makes every z layer its own section (time and '
                                          'memory grow with their number; raise section_tolerance to merge layers that '
                                          'are nearly equal)'))
    if any(other.enabled and other.type == _THERMO_OPTIC and other.target == coupling_spec.target
           for other in vctx.spec.couplings):
        issues.append(Issue('info', path, f'beside {_THERMO_OPTIC}: dn/dT holds the free expansion, this coupling adds '
                                          'only the elastic strain, so no index change counts twice; the thermo-optic '
                                          "coupling keeps its growth factors (1 + alpha dT) (the material's alpha), as "
                                          'the 3D coupling maps no deformation'))
    return issues


def _validate(vctx, coupling_spec, values):
    """Error for a target without permittivity slots; material, mirror-plane and dispersion issues; infos on the
    target's own limits."""
    path = ('coupling', coupling_spec.name)
    physics_spec, physics_type = physics_and_type(vctx, coupling_spec.target)
    if physics_type is None:
        return []
    if set(index_slots(physics_type)) != set(AXIS_SLOTS.values()):
        return [Issue('error', path, f"target physics '{coupling_spec.target}' ({physics_type.name}) does not take all "
                                     f"three permittivity slots ({', '.join(INDEX_SLOTS)})")]
    try:
        rotation = _rotation(values)
    except (TypeError, ValueError):   # reported at the params
        rotation = None
    return [*_material_issues(vctx, path, rotation),
            *_target_issues(vctx, coupling_spec, physics_spec, physics_type, path),
            *dispersive_background_issues(
                vctx, path, 'the strain-optic transfer changes',
                'an index change too small by about (n(omega) / n0)^4: scale the photoelastic coefficients by that '
                'ratio at the wavelength of interest', PHOTOELASTIC_ARRAYS, target_type=physics_type)]


# ---- type ----
_ANGLE_HELP = ('Euler angle {name} [deg] of the cube axes of the photoelastic_p11 / _p12 / _p44 law, the crystal-entry '
               'convention: rows of a = Rz(psi) Rx(theta) Rz(phi) (passive) are the model x, y, z in crystal axes. (0, '
               '0, 0): cube axes along x, y, z; (45, 0, 0): x along [110], y along [-110] (the usual waveguide '
               "direction on a (001) silicon wafer). One orientation for every material of the coupling; turns nothing "
               'without photoelastic_p44 (isotropic). A crystal entry keeps its own euler_deg. The stiffness is not '
               'turned: give a cubic solid its c_IJ in model axes for the same orientation.')
_PARAMS = tuple(
    Param(name, 'float', 0.0, label=label, unit='deg', help=_ANGLE_HELP.format(name=name.split('_')[1]), tip=tip)
    for name, label, tip in (
        ('euler_phi', 'Crystal angle phi',
         'First turn of the crystal about z. 45 degrees puts the x axis along the [110] direction of a (001) wafer.'),
        ('euler_theta', 'Crystal angle theta',
         'Tilt of the crystal about the turned x axis; 0 for the usual (001) wafer.'),
        ('euler_psi', 'Crystal angle psi', 'Last turn of the crystal about its new z axis; usually 0.'))) + (
    Param('keep_shear', 'bool', True, label='Keep the shear part',
          help='Hand the off-diagonal permittivity changes of the shear strain (d eps_xy, d eps_xz, d eps_yz) to '
               'em_fdtd_3d and to em_fdfd_3d on a tetrahedra mesh. Off, or on a target that holds a diagonal '
               f'permittivity: they are dropped, with a warning above {DROPPED_SHEAR_WARNING:g} of the kept part (rms '
               f'over the photoelastic cells) and a refusal above {DROPPED_SHEAR_LIMIT:g} (model_check). em_fdtd_3d: '
               'changes up to 1e-5 of the diagonal count as zero (no extra step at all when every cell is below); '
               'above, 26 B and about one more Yee step of work per cell of the bounding box of the photoelastic '
               'materials (a guess) and 12 B per grid cell.',
          tip='Shear stress turns the optical axes of a material a little, which mixes the two polarisations of a '
              'waveguide.\n\nLeave this on to include that. Switching it off makes a time-domain run faster and keeps '
              'only the index changes along x, y and z.'),)


def _coupling_type(target_types):
    """solid_em_strain_optic_3d from solid_mechanics_3d to the registered 3D EM types (sorted names target_types)."""
    return CouplingType(
        STRAIN_OPTIC_3D_COUPLING, 'Strain-optic effect in 3D (solid mechanics -> electromagnetic waves)',
        SOLID_3D_TYPE_NAME, target_types,
        params=_PARAMS,
        summary='Changes the refractive index of a 3D wave physics where the solid is under stress: package stress, '
                'film stress, or the thermal stress around a heater on a photonic chip.',
        description='Stress-optic (photoelastic) effect of the last static solid solve: Delta(1 / eps)_I = p_IJ S_J in '
                    'model axes (Voigt, engineering shear), with p of an isotropic or cubic material (photoelastic_p11 '
                    '/ _p12 / _p44, cube axes turned by the Euler angles; p44 unset = isotropic) or the full tensor of '
                    "a {'model': 'crystal'} entry. Written: dn_ii = -1/2 n0_ii^3 Delta(1 / eps)_ii into the three "
                    'index slots, and with keep_shear on em_fdtd_3d and on em_fdfd_3d with a tetrahedra mesh also d '
                    'eps_ij = -n0_ii^2 n0_jj^2 Delta(1 / eps)_ij, n0 of the first wavelength solved (eps_xy, eps_xz, '
                    'eps_yz: shear turns the principal axes and couples TE and TM). em_fdtd_3d steps them '
                    'on the bounding box of the photoelastic cells, for changes above 1e-5 of the diagonal (below, two '
                    'degenerate polarisations exchange under about 1 % of their amplitude over 100 um); they stay out '
                    'in conducting, dispersive, nonlinear and gain cells and the cells beside them, and '
                    'altogether with half_storage fields, a design region or conformal conductors. em_eme_3d and '
                    'em_fdfd_3d on a tensor mesh hold the diagonal only. The part left out is measured at every '
                    f'transfer (rms over the photoelastic cells), a warning above {DROPPED_SHEAR_WARNING:g} of the '
                    f'kept part, refused above {DROPPED_SHEAR_LIMIT:g} (model_check). '
                    'Strain: S is the elastic strain, strain - alpha dT + C^-1 sigma_initial (tetrahedra: '
                    'initial_stress_*). A free thermal expansion changes nothing here, since a measured dn/dT already '
                    'holds it, so heat_em_thermo_optic beside this coupling counts nothing twice; n0 is the index of '
                    'the unstressed material (an index measured on the stressed film already holds the change of the '
                    'film stress: then enter the index of the relaxed film). '
                    'Stress-optic coefficients: with n_i = n0 - C1 s_i - C2 (s_j + s_k) (s > 0 tension; some authors '
                    'use the opposite sign), l = E nu / ((1 + nu)(1 - 2 nu)) and m = E / (2 (1 + nu)): p11 = 2 / n0^3 '
                    '(C1 (l + 2 m) + 2 C2 l), p12 = 2 / n0^3 (C1 l + 2 C2 (l + m)); back: C1 = n0^3 / (2 E) (p11 - 2 '
                    'nu p12), C2 = n0^3 / (2 E) (p12 - nu (p11 + p12)). Uniaxial stress s along x: n_x - n_y = -n0^3 / '
                    '2 (p11 - p12)(1 + nu) s / E. The coefficients have no dispersion: enter those of the wavelength '
                    'solved (glasses are often measured at 633 nm; near a band edge they change with the wavelength). '
                    + INDEX_SUM_TEXT + ' '
                    'Meshes: the same or two 3D meshes (bricks or tetrahedra on either side). Every optical cell takes '
                    'the strain of the solid cell holding its centre, never an average; where that cell is of another '
                    'material (staircase edges, two meshes), the nearest solid cell of its own material. A '
                    'photoelastic material without any cell on the solid mesh is refused. Memory not in the estimate: '
                    'two integers per photoelastic cell kept, about fifteen float32 during a transfer. '
                    'A solid that shows a vibration mode or a frequency response changes nothing (warning). Left out: '
                    'the deformation of the shape (the optics keep the drawn geometry), the back-action of light on '
                    'the solid, objects of a design_region on tetrahedra (refused there), and the terms from the '
                    'off-diagonal permittivity of a turned crystal (warning above '
                    f'{OWN_SHEAR_WARNING:g} of its diagonal). Mirror planes: the solid needs its symmetry (or roller) '
                    'on the same face; port and far-field faces in a strained medium warn (their waves know the '
                    'diagonal only; a wave_port also the shear in its own plane). Stationary: after the solid solve; '
                    'frequency_domain, eigenfrequency, port_sweep: '
                    'once after the background solve.',
        create=_create,
        validate=_validate,
        writes=_writes,
        mesh_transfer='field', partner_materials=True, tetrahedron_transfer=True,
        # em_fdtd_3d / em_fdfd_3d allocate these only on demand: the three indices shift differently
        target_material_arrays=('eps_xx', 'eps_yy'))


def _selftest_cases():
    """The 3D strain-optic SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_strain_optic3d import STRAIN_OPTIC_3D_CASES
    from .selftests_strain_optic_fdtd3d import STRAIN_OPTIC_FDTD_3D_CASES
    return STRAIN_OPTIC_3D_CASES + STRAIN_OPTIC_FDTD_3D_CASES


def register(registry, physics):
    """solid_em_strain_optic_3d when solid_mechanics_3d and a 3D EM type are registered (physics:
    definitions.RegisteredPhysics); its selftests use em_fdfd_3d, em_eme_3d and em_fdtd_3d."""
    needed = set(AXIS_SLOTS.values())
    targets = tuple(sorted(physics_type.name for physics_type in physics.em_physics_types
                           if 3 in physics_type.dimensions and needed <= set(index_slots(physics_type))))
    if SOLID_3D_TYPE_NAME not in physics.names or not targets:
        return
    registry.register_coupling(_coupling_type(targets))
    if {_EM_FDFD_TYPE, _EM_EME_TYPE, _EM_FDTD_TYPE} <= set(targets):
        registry.register_selftests(_selftest_cases)
