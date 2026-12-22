"""Coupling type electrostatics_em_pockels (applied static field -> EM index, an E13 'index' contributor), its
self-test and the 'ln_phase_modulator' template; discovered and registered by definitions.register."""
from ..core.mirror import mirror_faces
from ..model.definition_helpers import evaluates_to, selected_material_data
from ..model.schema import CouplingType, Issue, Param
from ..physics.potential.pockels import (APPLIED_FIELDS, POCKELS_ARRAYS, POCKELS_SHEAR_ROW, POCKELS_TENSOR_ROWS,
                                         POCKELS_Z_ROWS, make_pockels_transform, pockels_shear_shift)
from .definitions import INDEX_SUM_TEXT, uncounted_poles, uncounted_poles_text
from .definitions_acoustics import crystal_off_diagonal_issues
from .index_terms import (has_off_diagonal_slot, index_contributor, index_slots, target_type,
                          writes_index_and_off_diagonal_slots)
from .selftests_pockels import (LN_PHASE_MODULATOR_DESCRIPTION, LN_PHASE_MODULATOR_LABEL, LN_PHASE_MODULATOR_SUMMARY,
                                ln_phase_modulator_spec)

POCKELS_TYPE_NAME = 'electrostatics_em_pockels'   # = selftests_pockels.POCKELS_TYPE_NAME (not imported)
ELECTROSTATICS_TYPE_NAME = 'electrostatics'   # = physics.potential.definition.ELECTROSTATICS_TYPE_NAME
_POCKELS_PROPERTIES = {array: ('r', array) for array in POCKELS_ARRAYS.values()}   # array -> (isotropic, component)
_Z_FIELD_ERROR = "field_component 'z' needs a 3D model (a 2D electrostatics has no field along z); use 'x' or 'y'"


# ---- create callback (worker thread, GPU) ----
def _create_pockels(ctx, coupling_spec, values, every):
    """One 'index' contributor per index slot of the target type (dn from the chosen E component; + the 'sum'
    eps_xy_update term of em_fdfd_hz from the tensor xy row), a CouplingGroup when several; validation guarantees
    index slots."""
    if values['field_component'] == 'z' and not ctx.spec.is_3d:
        raise ValueError(f"coupling '{coupling_spec.name}': {_Z_FIELD_ERROR}")
    return index_contributor(ctx, coupling_spec, every, APPLIED_FIELDS[values['field_component']],
                             make_pockels_transform, off_diagonal_transform=pockels_shear_shift)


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


def _validate_pockels(vctx, coupling_spec, values):
    """Error for field_component 'z' in a 2D model or when the target type has no index slot; material warnings (no r
    anywhere, r on a dispersive material).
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
            + crystal_off_diagonal_issues(vctx, path, 'pockels', 'Pockels response', physics_type))


# ---- type ----
def pockels_coupling_type(em_types):
    """electrostatics_em_pockels from electrostatics to every registered family-'em' type (sorted names em_types)."""
    return CouplingType(
        POCKELS_TYPE_NAME, 'Pockels effect (electrostatics -> electromagnetic waves)', ELECTROSTATICS_TYPE_NAME,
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
                'electrostatics physics, as in an electro-optic modulator. It uses the electro-optic coefficients of '
                'the materials.',
        description='Each transfer writes, per permittivity component ii of the EM type (E_z: zz via eps_r_update; '
                    'H_z: xx and yy via eps_xx_update / eps_yy_update; em_modes: all three), dn_ii = -1/2 n0_ii^3 '
                    'r_ii E_k (E = -grad V; r_xx / r_yy / r_zz the material Pockels coefficients of the '
                    'electrostatics vocabulary, isotropic r sets all three, 0 where unset). '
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
                    '(electrostatics on box cells to em_fdtd_3d, em_fdfd_3d or em_eme_3d on the same mesh): xx, yy and '
                    'zz are written, and the third column adds -1/2 n0_ii^3 r_i3 E_z (pockels_r13 / _r23 / _r33: '
                    'library lithium_niobate_z_cut, or a crystal entry with "plane": "full"); the yz / xz / xy changes '
                    'are dropped (warning for crystals). em_eme_3d with an index change uniform along z keeps one mode '
                    'set per section. The field is '
                    'that of the last electrostatics solve: stationary per fixed-point iteration (one behind, as '
                    'thermo-optic); frequency_domain / mode_analysis / port_sweep once after the background solve. '
                    'eps_dc matters: a high-eps_dc core (lithium niobate eps_c 28) between low-eps_dc cladding (silica '
                    '3.9) takes only a small share of the voltage.',
        create=_create_pockels,
        validate=_validate_pockels,
        writes=writes_index_and_off_diagonal_slots,
        # em_fdtd_3d / em_fdfd_3d allocate these only on demand (the other types list no such optional arrays): an
        # isotropic guide needs them, its three indices shift differently
        target_material_arrays=('eps_xx', 'eps_yy'))


def _selftest_cases():
    """The Pockels SelfTestCases (imported on the first registry.selftests(), not by get_registry): pockels_cpu_gpu
    (its wrapped pockels_phase_index_sum is not registered alone: examples check both of its parts) and the 3D cases."""
    from .selftests_backend import POCKELS_BACKEND_CASES
    from .selftests_pockels3d import POCKELS_3D_CASES
    return (*POCKELS_BACKEND_CASES, *POCKELS_3D_CASES)


def register(registry, physics):
    """The coupling type, its selftest loader (+ the thermo-optic index sum) and the 'ln_phase_modulator' template,
    when an EM type and electrostatics are registered (physics: definitions.RegisteredPhysics)."""
    if not physics.em_types or ELECTROSTATICS_TYPE_NAME not in physics.names:
        return
    registry.register_coupling(pockels_coupling_type(physics.em_types))
    registry.register_template('ln_phase_modulator', LN_PHASE_MODULATOR_LABEL, LN_PHASE_MODULATOR_DESCRIPTION,
                               ln_phase_modulator_spec, summary=LN_PHASE_MODULATOR_SUMMARY)
    registry.register_selftests(_selftest_cases)
