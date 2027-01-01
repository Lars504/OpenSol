"""Coupling type electrostatics_em_pockels (applied static field -> EM index, an E13 'index' contributor), its
self-test and the 'ln_phase_modulator' template; discovered and registered by definitions.register.

The source is any physics of a static field (SOURCE_TYPES: electrostatics, or the electric currents, whose field
charges up in time). It may have a mesh of its own (_pockels_field_view): each optical cell takes the mean field of the
electrostatics cells of its own material under it (fem.material_transfer: rule and errors), since the applied field
jumps at every material interface."""
import numpy as np

from ..core.backend import to_host
from ..core.constants import TENSOR_MESH
from ..core.mirror import mirror_faces
from ..core.model_check import model_check_of
from ..model.definition_helpers import evaluates_to, selected_material_data
from ..model.geometry import bounding_box, expand_entities, z_extent
from ..model.schema import CouplingType, Issue, Param, refusal_issue
from ..physics.em.index_reference import in_plane_reference_indices
from ..physics.potential.pockels import (APPLIED_FIELDS, POCKELS_ARRAYS, POCKELS_SHEAR_ROW, POCKELS_TENSOR_ROWS,
                                         POCKELS_Z_ROWS, make_pockels_transform, pockels_shear_shift)
from .definitions import INDEX_SUM_TEXT, uncounted_poles, uncounted_poles_text
from .definitions_acoustics import crystal_off_diagonal_issues
from .index_terms import (has_off_diagonal_slot, index_contributor, index_slots, target_type,
                          writes_index_and_off_diagonal_slots)
from .material_field import MaterialFieldTerm, MaterialFieldView
from .selftests_pockels import (LN_PHASE_MODULATOR_DESCRIPTION, LN_PHASE_MODULATOR_LABEL, LN_PHASE_MODULATOR_SUMMARY,
                                ln_phase_modulator_spec)

POCKELS_TYPE_NAME = 'electrostatics_em_pockels'   # = selftests_pockels.POCKELS_TYPE_NAME (not imported)
ELECTROSTATICS_TYPE_NAME = 'electrostatics'   # = physics.potential.definition.ELECTROSTATICS_TYPE_NAME
# = physics.potential definition(_transient) CURRENTS_TYPE_NAME, CURRENTS_TRANSIENT_TYPE_NAME
SOURCE_TYPES = (ELECTROSTATICS_TYPE_NAME, 'electric_currents', 'electric_currents_transient')
_POCKELS_PROPERTIES = {array: ('r', array) for array in POCKELS_ARRAYS.values()}   # array -> (isotropic, component)
_POCKELS_NAMES = {'r', *POCKELS_ARRAYS.values()}
_TENSOR_PREFIX = 'pockels_r'               # the tensor entries of a crystal
_MISSING_CONSEQUENCE = 'its index stays that without a voltage there'
_Z_FIELD_ERROR = "field_component 'z' needs a 3D model (a 2D electrostatics has no field along z); use 'x' or 'y'"


# ---- create callback (worker thread, GPU) ----
def _create_pockels(ctx, coupling_spec, values, every):
    """One 'index' contributor per index slot of the target type (dn from the chosen E component; + the 'sum'
    eps_xy_update term of em_fdfd_hz from the tensor xy row), a CouplingGroup when several; validation guarantees
    index slots. Electrostatics on another mesh: the same transforms on a MaterialFieldView."""
    if values['field_component'] == 'z' and not ctx.spec.is_3d:
        raise ValueError(f"coupling '{coupling_spec.name}': {_Z_FIELD_ERROR}")
    source_field = APPLIED_FIELDS[values['field_component']]
    source_ctx = ctx.for_physics(coupling_spec.source)
    if source_ctx.mesh_name == ctx.mesh_name:
        return index_contributor(ctx, coupling_spec, every, source_field, make_pockels_transform,
                                 off_diagonal_transform=pockels_shear_shift)
    view = _pockels_field_view(ctx, source_ctx, coupling_spec)
    return index_contributor(
        ctx, coupling_spec, every, source_field,
        lambda slot: view.on_cells(make_pockels_transform(slot), source_field),
        off_diagonal_transform=view.on_cells(pockels_shear_shift, source_field, prepare=_record_in_plane_indices),
        term_class=MaterialFieldTerm)


def _record_in_plane_indices(materials):
    """Record the n0 pockels_shear_shift reads on the whole MaterialGrid (it sees some cells only)."""
    if all(name in materials.property_names() for name in POCKELS_SHEAR_ROW):
        in_plane_reference_indices(materials)


def material_labels(ctx) -> np.ndarray:
    """Host int16 1 + number of the spec material of every cell / element of the context's mesh, flat (0: none)."""
    if ctx.material_index is not None:   # 3D box grids
        return np.asarray(to_host(ctx.material_index)).ravel()
    labels = np.zeros(int(np.prod(ctx.domain.materials.shape)), dtype=np.int16)
    for index, region in enumerate(ctx.material_regions):
        labels[np.asarray(to_host(region.mask), dtype=bool).ravel()] = index + 1
    return labels


def _pockels_field_view(ctx, source_ctx, coupling_spec) -> MaterialFieldView:
    """The electrostatics of another mesh on the Pockels cells of the optical one; refuses a Pockels material the
    electrostatics mesh does not hold there (overridden: those cells keep their index)."""
    from ..fem.material_transfer import material_transfer

    # a literal 0 stays 0; any other value may be swept or follow a state during the run
    labels = [index + 1 for index, region in enumerate(ctx.material_regions)
              if any(value not in (None, 0) and (name in _POCKELS_NAMES or name.startswith(_TENSOR_PREFIX))
                     for name, value in region.properties.items())]
    target_labels = material_labels(ctx)
    cells = np.flatnonzero(np.isin(target_labels, labels))
    transfer = material_transfer(source_ctx.domain, material_labels(source_ctx), ctx.domain, target_labels, cells)
    if transfer.missing.size:
        names = [ctx.material_regions[label - 1].name for label in np.unique(target_labels[transfer.missing])]
        model_check_of(ctx.domain).refuse(
            f"coupling '{coupling_spec.name}': the mesh '{source_ctx.domain.mesh_name}' of '{coupling_spec.source}' "
            f"has no cell of the electro-optic material(s) {', '.join(names)} at {transfer.missing.size} of "
            f"{cells.size} cells of the mesh '{ctx.domain.mesh_name}' (thinner than its cells?): refine it there",
            _MISSING_CONSEQUENCE, key=('pockels cells', coupling_spec.name))
    if transfer.n_nearest:
        ctx.log('info', f"coupling '{coupling_spec.name}': {transfer.n_nearest} of {cells.size} electro-optic cells "
                        'have no electrostatics cell of their material under them and take the field of the nearest')
    return MaterialFieldView(transfer, ctx.domain.materials, ctx.xp)


# ---- validation (CPU only) ----
def _pockels_material_issues(vctx, slots, path, physics_type, field_component, source):
    """Warning when no selected material has a non-zero r or tensor entry of a written slot (the coupling changes
    nothing); warnings per selected material that is dispersive (definitions.uncounted_poles: only its background index
    shifts) or sets both r / r_ii and tensor entries (added twice); warning for an index change by the field normal to
    a mirror plane of the source (no electrode of `source` on it);
    the eps_xy row counts too when the target physics_type has that slot; 3D models: the third column too."""
    off_diagonal = has_off_diagonal_slot(physics_type)
    arrays = sorted(POCKELS_ARRAYS[slot] for slot in slots)
    tensor_names = ([name for slot in slots for name in POCKELS_TENSOR_ROWS[slot]]
                    + (list(POCKELS_SHEAR_ROW) if off_diagonal else [])
                    + ([POCKELS_Z_ROWS[slot] for slot in slots] if vctx.spec.is_3d else []))
    issues, active, driving = [], False, set()   # driving: axes of the field components that change an index

    def non_zero(value):   # field-dependent counts
        return evaluates_to(value, vctx.parameters, lambda number: number != 0.0)
    for material, properties, poles in selected_material_data(vctx.spec, unresolved=True):
        if properties is None:   # reported at the material
            active = True
            continue
        names = []
        for array in arrays:
            isotropic, component = _POCKELS_PROPERTIES[array]
            if non_zero(properties.get(component, properties.get(isotropic))):
                names.append(component)
        tensor = [name for name in tensor_names if non_zero(properties.get(name))]
        active = active or bool(names) or bool(tensor)
        driving |= ({field_component} if names else set()) | {'xyz'[int(name[-1]) - 1] for name in tensor}
        if (names or tensor) and uncounted_poles(vctx, physics_type, poles):
            issues.append(Issue('warning', path,
                                f"material '{material.name}' is dispersive and sets {', '.join(names + tensor)}: the "
                                'Pockels transfer shifts only its background index (n0 = sqrt of eps_r / eps_inf), '
                                f'never {uncounted_poles_text(physics_type)}'))
        if names and tensor:
            issues.append(Issue('warning', path,
                                f"material '{material.name}' sets both {', '.join(names)} and the tensor entries "
                                f"{', '.join(tensor)}: both index changes are added (r_ii E_k + r_i1 E_x + r_i2 E_y"
                                f"{' + r_i3 E_z' if vctx.spec.is_3d else ''}); "
                                'keep one description of the crystal'))
    # V is even across a mirror plane, so the field normal to it and its index change are odd; with an electrode on the
    # plane V is odd about its voltage, and that field even
    held = {face for physics in vctx.spec.physics if physics.name == source for feature in physics.features
            if feature.enabled and feature.type != 'symmetry' for face in feature.selection or ()}
    normal = sorted(face for face in mirror_faces(vctx.spec) if face[0] in driving and face not in held)
    if normal:
        issues.append(Issue('warning', path,
                            f"the applied field along {' / '.join(sorted({face[0] for face in normal}))} changes sign "
                            f"across the mirror plane {', '.join(normal)}, and so does the index change it causes: the "
                            'two halves of the device differ, but the wave physics solves them as equal; model the '
                            'whole device'))
    if not active:
        issues.append(Issue('warning', path,
                            f"no selected material sets a non-zero {' / '.join(arrays)} (or r, or the tensor entries "
                            "pockels_r*): the coupling changes no index (library lithium_niobate_x_cut carries r, a "
                            "{'model': 'crystal'} entry the tensor; other materials need r set)"))
    return issues


def _holds_centre(estimate, box) -> bool:
    """Whether the box ((lo, hi) per axis) spans a window cell centre of a box-grid estimate along every axis (True on
    element meshes, which resolve their objects, on polar grids and without an estimate)."""
    if estimate is None or estimate.kind != TENSOR_MESH or estimate.domain_map is not None:
        return True
    for axis, (lower, upper) in zip('xyz', box):
        edges = estimate.window_edges(axis)
        centres = 0.5 * (edges[:-1] + edges[1:])
        if not np.any((centres >= lower) & (centres <= upper)):
            return False
    return True


def _mesh_issues(vctx, coupling_spec, path):
    """Electrostatics on another mesh: an info with the transfer rule, and a refusal for an electro-optic material
    whose objects all lie between the cell centres of the electrostatics grid (vctx.mesh) but not of the optical one
    (the build judges every cell)."""
    source, target = (vctx.spec.find_mesh(name) for name in (coupling_spec.source, coupling_spec.target))
    if source is None or target is None or source.name == target.name:
        return []
    issues = [Issue('info', path, 'the applied field of a cell is the mean over the electrostatics cells of the same '
                                  'material under it: no value crosses a material interface')]
    for material, properties, _ in selected_material_data(vctx.spec):
        if not any(evaluates_to(value, vctx.parameters, lambda number: number != 0.0)
                   for name, value in properties.items() if name in _POCKELS_NAMES or name.startswith(_TENSOR_PREFIX)):
            continue
        try:
            entities = expand_entities(vctx.spec, material.selection)
        except (ValueError, KeyError, TypeError):   # reported at the material
            continue
        if any(name not in vctx.shapes for name in entities):   # 'all', or an object that failed
            continue
        boxes = []
        for name in entities:
            x0, y0, x1, y1 = bounding_box(name, vctx.shapes)
            boxes.append(((x0, x1), (y0, y1)) + ((z_extent(name, vctx.shapes),) if vctx.spec.is_3d else ()))
        seen = [box for box in boxes if _holds_centre(vctx.meshes.get(target.name), box)]
        if seen and not any(_holds_centre(vctx.mesh, box) for box in seen):
            issues.append(refusal_issue(
                vctx.spec, path, f"the mesh '{source.name}' of '{coupling_spec.source}' has no cell of the "
                                 f"electro-optic material '{material.name}' (thinner than its cells): refine it there",
                _MISSING_CONSEQUENCE))
    return issues


def _validate_pockels(vctx, coupling_spec, values):
    """Error for field_component 'z' in a 2D model or when the target type has no index slot; material warnings (no r
    anywhere, r on a dispersive material); two meshes: _mesh_issues.
    The writer rule (E13) is checked by model.validate through `writes`."""
    path = ('coupling', coupling_spec.name)
    physics_type = target_type(vctx, coupling_spec)
    if physics_type is None:
        return []
    if values['field_component'] == 'z' and not vctx.spec.is_3d:
        return [Issue('error', path, _Z_FIELD_ERROR)]
    slots = index_slots(physics_type)
    if not slots:
        return [Issue('error', path,
                      f"target physics '{coupling_spec.target}' ({physics_type.name}) has no permittivity slot "
                      f"({', '.join(POCKELS_ARRAYS)}); its source slots: "
                      f"{', '.join(physics_type.source_slots) or 'none'}")]
    return (_pockels_material_issues(vctx, slots, path, physics_type,
                                    values['field_component'], coupling_spec.source)
            + crystal_off_diagonal_issues(vctx, path, 'pockels', 'Pockels response', physics_type)
            + _mesh_issues(vctx, coupling_spec, path))


# ---- type ----
def pockels_coupling_type(em_types, source_types=(ELECTROSTATICS_TYPE_NAME,)):
    """electrostatics_em_pockels from source_types (registered SOURCE_TYPES) to every registered family-'em' type
    (sorted names em_types)."""
    return CouplingType(
        POCKELS_TYPE_NAME, 'Pockels effect (static electric field -> electromagnetic waves)', tuple(source_types),
        em_types,
        params=(
            Param('field_component', 'choice', 'x', label='Applied field direction', choices=tuple(APPLIED_FIELDS),
                  choice_labels=(('x', 'Along x'), ('y', 'Along y'), ('z', 'Along z')),
                  help='E_k (E_x, E_y or, 3D models only, E_z of the source) driving every dn_ii = -1/2 n0_ii^3 r_ii '
                       "E_k; the other components are ignored, so align the material's r_ii with it (x-cut lithium "
                       'niobate in top view: x, its optic axis). It selects the field of r / r_xx / r_yy / r_zz only: '
                       'tensor entries (pockels_r11 .. _r62; 3D models also pockels_r13 / _r23 / _r33) always use '
                       'every component, whatever this setting (library lithium_niobate_z_cut has tensor entries '
                       "only). 'z' in a 2D model is a validation error.",
                  tip='Direction of the applied static field that changes the refractive index; the field '
                      'components across it are ignored. Along z works in 3D models only.\n\n'
                      'For lithium niobate this is the direction of its optic axis. It matters only for materials '
                      "with the plain 'Electro-optic coefficient' values; a crystal entry and the z-cut lithium "
                      'niobate of the library always use the whole field.'),),
        summary='Changes the refractive index of a wave physics in proportion to the static electric field of an '
                'electrostatics or electric currents physics, as in an electro-optic modulator or a crystal that '
                'charges up in light. It uses the electro-optic coefficients of the materials.',
        description='Each transfer writes, per permittivity component ii of the EM type (E_z: zz via eps_r_update; '
                    'H_z: xx and yy via eps_xx_update / eps_yy_update; em_modes: all three), dn_ii = -1/2 n0_ii^3 '
                    'r_ii E_k (E = -grad V; r_xx / r_yy / r_zz the material Pockels coefficients of the '
                    'electric types, isotropic r sets all three, 0 where unset). The source is electrostatics, or the '
                    'field of electric_currents / electric_currents_transient: the photorefractive field of a '
                    'crystal that light charges up (2D cells without sigma_dc have E = 0 in electric_currents). '
                    + INDEX_SUM_TEXT + ' This is the '
                    'Pockels diagonal for one applied direction: x-cut lithium niobate in top view (crystal z along '
                    'model x, electrodes either side of a waveguide along y, field_component x) has r_xx = r33 = '
                    '30.8e-12 (E_x of the H_z types sees n_e) and r_yy = r_zz = r13 = 8.6e-12 (clamped r^S, library '
                    'lithium_niobate_x_cut); a positive E_k with r > 0 lowers n. A crystal (a {"model": "crystal"} '
                    'entry: clamped r^S in model axes, pockels_r11 .. _r62) adds -1/2 n0_ii^3 (r_i1 E_x + r_i2 E_y) '
                    "from both components, so a rotated cut's opposite-sign r22 terms are included; clamped because a "
                    'piezoelectric elastic_waves run adds its strain index change via acoustics_em_acousto_optic (a '
                    'slow drive of a free crystal sees the larger r^T). em_fdfd_hz also gets Delta eps_xy = -n0_xx^2 '
                    'n0_yy^2 (r_61 E_x + r_62 E_y) in eps_xy_update (r51 of YZ lithium niobate); other in-plane types '
                    'drop it, every type drops the anti-plane change (validation warns for crystals). 3D models '
                    '(electrostatics to em_fdtd_3d, em_fdfd_3d or em_eme_3d): xx, yy and '
                    'zz are written, and the third column adds -1/2 n0_ii^3 r_i3 E_z (pockels_r13 / _r23 / _r33: '
                    'library lithium_niobate_z_cut, or a crystal entry with "plane": "full"); the yz / xz / xy changes '
                    'are dropped (warning for crystals). em_eme_3d with an index change uniform along z keeps one mode '
                    'set per section. The field is '
                    'that of the last electrostatics solve: stationary per fixed-point iteration (one behind, as '
                    'thermo-optic); frequency_domain / mode_analysis / port_sweep once after the background solve. '
                    'eps_dc matters: a high-eps_dc core (lithium niobate eps_c 28) between low-eps_dc cladding (silica '
                    '3.9) takes only a small share of the voltage. '
                    'Meshes: the same or two (box cells, triangles; 3D: box cells, tetrahedra), so the electrodes and '
                    'the waveguide can each have a suitable grid. The applied field jumps at every material '
                    'interface, so it is never interpolated: an optical cell takes the mean over the electrostatics '
                    'cells of its own material under it (box grids: exact overlaps; else samples), or, with none '
                    'under it (staircase edges), the nearest of its material, no further than about the two source '
                    'cells. A field uniform in each material is exact. With electrostatics cells h, the field of a '
                    'finer optical cell is off by up to h / 2 times its gradient but keeps the mean of each source '
                    'cell, so a mode phase or V_pi is off by O(h^2), like the electrostatic solution itself; a '
                    'coarser optical cell H gives its centre value to O(H^2). An electro-optic material without a '
                    'cell on the electrostatics mesh is refused (model_check). The mapping is made once per build and '
                    'reused for every voltage; it costs, outside the memory estimate, about 20 bytes per overlap on '
                    'the host, 8 on the device, and 4 per electro-optic cell and field component. One model has one '
                    'dimension: a 2D cross-section cannot drive a 3D guide.',
        create=_create_pockels,
        validate=_validate_pockels,
        writes=writes_index_and_off_diagonal_slots,
        mesh_transfer='field', partner_materials=True, tetrahedron_transfer=True,   # n0 and r of the optical mesh
        # em_fdtd_3d / em_fdfd_3d allocate these only on demand (the other types list no such optional arrays): an
        # isotropic guide needs them, its three indices shift differently
        target_material_arrays=('eps_xx', 'eps_yy'))


def _selftest_cases():
    """The Pockels SelfTestCases (imported on the first registry.selftests(), not by get_registry): pockels_cpu_gpu
    (its wrapped pockels_phase_index_sum is not registered alone: examples check both of its parts), the 3D cases and
    those with two meshes."""
    from .selftests_backend import POCKELS_BACKEND_CASES
    from .selftests_pockels3d import POCKELS_3D_CASES
    from .selftests_pockels_meshes import POCKELS_MESHES_CASES
    return (*POCKELS_BACKEND_CASES, *POCKELS_3D_CASES, *POCKELS_MESHES_CASES)


def register(registry, physics):
    """The coupling type, its selftest loader (+ the thermo-optic index sum) and the 'ln_phase_modulator' template,
    when an EM type and electrostatics are registered (physics: definitions.RegisteredPhysics)."""
    if not physics.em_types or ELECTROSTATICS_TYPE_NAME not in physics.names:
        return
    registry.register_coupling(pockels_coupling_type(
        physics.em_types, [name for name in SOURCE_TYPES if name in physics.names]))
    registry.register_template('ln_phase_modulator', LN_PHASE_MODULATOR_LABEL, LN_PHASE_MODULATOR_DESCRIPTION,
                               ln_phase_modulator_spec, summary=LN_PHASE_MODULATOR_SUMMARY)
    registry.register_selftests(_selftest_cases)
