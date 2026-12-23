"""Features hall_effect and anisotropic_magnetoresistance of electric_currents (law, signs and spaces: hall.py): Params,
application, validation, slot text and estimates."""
from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT32_BYTES, FLOAT64_BYTES, INT64_BYTES, MemoryEstimate
from ...core.mirror import mirror_faces
from ...model.definition_helpers import enabled_feature_entities, evaluates_to, mesh_kind_of, is_axisymmetric
from ...model.geometry import expand_entities
from ...model.schema import OPTIMIZATION_STUDY, FeatureType, Issue, Param, feature_path
from .hall import AMR_FEATURE, CARRIER_SIGNS, FLUX_DENSITY_SLOT, HALL_COUPLING, HALL_FEATURE
from .mhd import EMF_COUPLING

_GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
_MOBILITY, _COEFFICIENT = 'mobility', 'hall_coefficient'
_B_NAMES = ('B_x', 'B_y', 'B_z')
HALL_SLOT_DOC = {FLUX_DENSITY_SLOT: (
    'T', 'Flux density per element, one (3, n_elements) array in model axes (x, y, z; axisymmetric r, z, phi; '
         'triangles / tetrahedra only), added to B_x / B_y / B_z of the hall_effect features; the conductivity tensor '
         f'is re-assembled and re-factorised. Written by {HALL_COUPLING}; each transfer replaces it.')}


def _flux_param(name, axis, out_of_plane=''):
    return Param(name, 'float', 0.0, label=f'Flux density {axis}', unit='T', field_dependent=True,
                 follows_parameters=True,
                 help=f'{name} of the applied flux density [T], a number or an expression of the coordinates (one '
                      f'value per element); a coupled magnetic physics adds its field. {out_of_plane} Follows '
                      'reuse_build.',
                 tip=f'Magnetic flux density along {axis} in tesla. A flat 2D model takes only the part out of the '
                     'plane (z).')


_HALL_PARAMS = (
    Param('law', 'choice', _MOBILITY, label='Given by', choices=(_MOBILITY, _COEFFICIENT),
          choice_labels=((_MOBILITY, 'Hall mobility'), (_COEFFICIENT, 'Hall coefficient')),
          help='mobility: carriers and hall_mobility, b = mu_s B. hall_coefficient: the signed R_H, mu_s = R_H '
               'sigma_dc.',
          tip='Which material value is known: the mobility of the carriers, or the Hall coefficient of a data sheet.'),
    Param('carriers', 'choice', 'electrons', label='Carriers', choices=tuple(CARRIER_SIGNS),
          choice_labels=(('electrons', 'Electrons (n-type)'), ('holes', 'Holes (p-type)')),
          visible_if=(('law', (_MOBILITY,)),),
          help='Sign of mu_s: electrons -hall_mobility, holes +hall_mobility.',
          tip='Which charge carries the current. It sets the sign of the Hall voltage.'),
    Param('hall_mobility', 'float', None, label='Hall mobility', unit='m^2/(V s)', min=0.0, optional=True,
          field_dependent=True, follows_parameters=True, visible_if=(('law', (_MOBILITY,)),),
          help='mu_H >= 0 (required for law mobility): the drift mobility times the Hall factor; R_H = -+ mu_H / '
               'sigma_dc. 1 m^2/(V s) = 1e4 cm^2/(V s). Follows reuse_build.',
          tip='How easily the carriers are deflected, in square metres per volt second; 1 is 10000 square centimetres '
              'per volt second. Semiconductors reach 0.1 to several, metals about 0.001 to 0.01.'),
    Param('hall_coefficient', 'float', None, label='Hall coefficient', unit='m^3/C', optional=True,
          field_dependent=True, follows_parameters=True, visible_if=(('law', (_COEFFICIENT,)),),
          help='R_H (required for law hall_coefficient), signed: +1 / (p e) for holes, -1 / (n e) for electrons. '
               'Follows reuse_build.',
          tip='Hall coefficient of the material in cubic metres per coulomb, negative when electrons carry the '
              'current.'),
    _flux_param('B_x', 'x', 'Axisymmetric: B_r. Planar 2D: must be 0 (error).'),
    _flux_param('B_y', 'y', 'Axisymmetric: B_z, along the axis. Planar 2D: must be 0 (error).'),
    _flux_param('B_z', 'z', 'Planar 2D: out of the plane. Axisymmetric: B_phi, around the axis.'))
_HALL_FOLLOWED = ('hall_mobility', 'hall_coefficient', *_B_NAMES)

_AMR_PARAMS = (
    Param('ratio', 'float', None, label='Resistivity ratio change', unit='1', min=-1.0, min_exclusive=True,
          optional=True, field_dependent=True, follows_parameters=True,
          help='rho_par / rho_perp - 1 (required): the resistivity with the current along the magnetisation against '
               'the one across it, 1 / sigma_dc. Permalloy films: about 0.02 to 0.03. Follows reuse_build.',
          tip='How much larger the resistance is when the current runs along the magnetisation than across it; 0.02 '
              'means 2 percent.'),
    Param('angle', 'float', 0.0, label='Magnetisation angle', unit='deg', field_dependent=True, follows_parameters=True,
          help='Direction of the magnetisation in the x-y plane, counter-clockwise from +x (axisymmetric: in the r-z '
               'plane from r); an expression of the coordinates is taken per element. Follows reuse_build.',
          tip='Direction of the magnetisation, counted from the x axis.'),
    Param('tilt', 'float', 0.0, label='Magnetisation tilt', unit='deg', min=-90.0, max=90.0, field_dependent=True,
          follows_parameters=True,
          help='Angle of the magnetisation out of the x-y plane towards +z (axisymmetric: towards phi); 90: along z. '
               'Planar 2D: only 0 or +-90 (error otherwise). Follows reuse_build.',
          tip='How far the magnetisation points out of the drawing plane. Flat 2D models take 0 (in the plane) or 90 '
              '(straight out of it).'))
_AMR_FOLLOWED = ('ratio', 'angle', 'tilt')


# ---- application (worker thread) ----
def _solver_materials(ctx, solver, feature_spec):
    make = getattr(solver, 'galvanomagnetic', None)
    if make is None or ctx.domain.grid_kind not in _GRIDS:
        raise ValueError(f"{feature_spec.type} '{feature_spec.name}' needs a triangle or tetrahedron mesh")
    return make()


def _apply(ctx, solver, feature_spec, values, selection, names, add, reset):
    """add(fields) -> handle now and reset(handle, fields) per value of a reused sweep build; fields: {name: number or
    per-element array, None when unset}."""
    mask = ctx.domain_mask(selection.entities)
    first = {name: None if values[name] is None else ctx.eval_field(values[name], mask=mask) for name in names}
    handle = add(mask, first)
    solver.galvanomagnetic_changed()

    def follow(*new_values):
        reset(handle, {name: first[name] if value is values[name] else value
                       for name, value in zip(names, new_values)})
        solver.galvanomagnetic_changed()

    ctx.follow_parameters(feature_spec.params, values, names, follow, solver, f"feature '{feature_spec.name}'")
    return None


def _apply_hall(ctx, solver, feature_spec, values, selection):
    materials = _solver_materials(ctx, solver, feature_spec)
    mobility = values['law'] == _MOBILITY
    given = 'hall_mobility' if mobility else 'hall_coefficient'
    if values[given] is None:
        raise ValueError(f"hall_effect '{feature_spec.name}' needs {given}")

    def material(fields):
        return (CARRIER_SIGNS[values['carriers']] * fields[given] if mobility else fields[given],
                [fields[name] for name in _B_NAMES])

    return _apply(ctx, solver, feature_spec, values, selection, _HALL_FOLLOWED,
                  lambda mask, fields: materials.add_hall(
                      feature_spec.name, mask, 'mobility' if mobility else 'coefficient', *material(fields)),
                  lambda handle, fields: materials.set_hall(handle, *material(fields)))


def _apply_amr(ctx, solver, feature_spec, values, selection):
    materials = _solver_materials(ctx, solver, feature_spec)
    if values['ratio'] is None:
        raise ValueError(f"{AMR_FEATURE} '{feature_spec.name}' needs ratio")
    return _apply(ctx, solver, feature_spec, values, selection, _AMR_FOLLOWED,
                  lambda mask, fields: materials.add_anisotropy(
                      feature_spec.name, mask, *(fields[name] for name in _AMR_FOLLOWED)),
                  lambda handle, fields: materials.set_anisotropy(
                      handle, *(fields[name] for name in _AMR_FOLLOWED)))


# ---- validation ----
def hall_coupled(spec, physics_spec) -> bool:
    """Whether an enabled magnetic_currents_hall coupling writes the flux_density slot of the physics."""
    return any(coupling.enabled and coupling.type == HALL_COUPLING and coupling.target == physics_spec.name
               for coupling in spec.couplings)


def enabled_hall(physics_spec) -> bool:
    """Whether an enabled hall_effect feature may make the operator of the physics unsymmetric."""
    return any(feature.enabled and feature.type == HALL_FEATURE for feature in physics_spec.features)


def _entities(spec, selection) -> set:
    try:
        return set(expand_entities(spec, selection))
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return set()


def _shared_issues(vctx, physics_spec, feature_spec) -> list:
    """Errors of both features: a second one of the type on the same domains, an MHD drive, an optimization study."""
    path, issues = feature_path(physics_spec, feature_spec), []
    own = _entities(vctx.spec, feature_spec.selection)
    for feature, entities in enabled_feature_entities(vctx, physics_spec, {feature_spec.type}):
        shared = own & set(entities)
        if feature.name != feature_spec.name and shared:
            issues.append(Issue('error', path, f"{', '.join(sorted(shared))} also belongs to '{feature.name}': one "
                                               f'{feature_spec.type} per domain'))
    drives = [coupling.name for coupling in vctx.spec.couplings if coupling.enabled
              and coupling.type == EMF_COUPLING and coupling.target == physics_spec.name]
    if drives:
        issues.append(Issue('error', path, f"the motional EMF of {', '.join(drives)} takes one isotropic conductivity: "
                                           f'not beside {feature_spec.type}'))
    if vctx.spec.study.type == OPTIMIZATION_STUDY:
        issues.append(Issue('error', path, f'{feature_spec.type} has no adjoint: not in an optimization study'))
    return issues


def _validate_hall(vctx, physics_spec, feature_spec, values):
    """validate hook of hall_effect. Backstops: hall.GalvanomagneticMaterials, hall.check_boundaries,
    FEMDiffusionSystemCommon.set_unsymmetric."""
    path, issues = feature_path(physics_spec, feature_spec), _shared_issues(vctx, physics_spec, feature_spec)
    resolved = (vctx.solvers(physics_spec) or {}).get('linear')
    if resolved is not None and resolved.solver_type.name != 'sparse_direct':
        issues.append(Issue('error', path, 'the Hall effect makes the equations unsymmetric, which the linear solver '
                                           f"'{resolved.solver_type.name}' cannot solve: use sparse_direct (Automatic "
                                           'on triangles and tetrahedra)'))
    if not values:
        return issues
    given = 'hall_mobility' if values['law'] == _MOBILITY else 'hall_coefficient'
    if values[given] is None:
        issues.append(Issue('error', path, f'give {given} (it depends on the material and its doping: no default)'))
    applied = [name for name in _B_NAMES if evaluates_to(values[name], vctx.parameters, lambda value: value != 0.0)]
    raw = feature_spec.params if isinstance(feature_spec.params, dict) else {}
    # a field that names a parameter may pass through 0 in a sweep: no warning
    unset = all(isinstance(raw.get(name, 0.0), (int, float)) and not raw.get(name, 0.0) for name in _B_NAMES)
    if unset and not hall_coupled(vctx.spec, physics_spec):
        issues.append(Issue('warning', path, 'no flux density: give B_x / B_y / B_z or couple a magnetic physics '
                                             f'({HALL_COUPLING}); the feature has no effect'))
    settings = vctx.values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings)
    axisymmetric = is_axisymmetric(settings)
    planar = mesh_kind_of(vctx, physics_spec) == TRIANGLE_MESH and settings is not None and not axisymmetric
    in_plane = [name for name in applied if name != 'B_z']
    if planar and in_plane:
        issues.append(Issue('error', path, f"{', '.join(in_plane)} in a planar 2D model: only the flux density out of "
                                           'the plane (B_z) gives a Hall field in it; use a 3D model for others'))
    if not axisymmetric:   # (r, z): the run checks the assembled tensor
        planes = [face for face in mirror_faces(vctx.spec) if any(name[-1] != face[0] for name in applied)]
        if planes:
            issues.append(Issue('error', path, f"the mirror planes {', '.join(sorted(planes))} do not fit this flux "
                                               'density: the mirrored half would have the opposite Hall field; model '
                                               'the whole structure (a flux density along the normal of a plane is '
                                               'fine)'))
    return issues


def _validate_amr(vctx, physics_spec, feature_spec, values):
    issues = _shared_issues(vctx, physics_spec, feature_spec)
    if values and values['ratio'] is None:
        issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                            'give ratio = rho_par / rho_perp - 1 of the material (no default)'))
    return issues


# ---- estimates ----
# float64 per selected element beside one assembly: b, the resistivity tensor, its inverse and block, eigenvalue input
_ASSEMBLY_VALUES = 36


def _memory_estimate(kept_values):
    def estimate(values, n_selected_cells, mesh):
        cells = int(n_selected_cells)
        return MemoryEstimate.from_items(host_items=(
            ('Hall / magnetoresistance regions (element ids, float64 values)',
             (INT64_BYTES + kept_values * FLOAT64_BYTES) * cells),
            ('Hall / magnetoresistance conductivity tensors (host float64, per assembly)',
             (_ASSEMBLY_VALUES * cells + 9 * int(mesh.n_elements)) * FLOAT64_BYTES)))
    return estimate


def hall_slot_memory(mesh) -> MemoryEstimate:
    """The flux_density slot (host float64) and the coupling's buffer (float32, run backend)."""
    elements = int(mesh.n_elements)
    return MemoryEstimate.from_items(
        (), run_items=(('flux_density coupling buffer (3 x float32)', 3 * FLOAT32_BYTES * elements),),
        host_items=(('flux_density slot (3 x float64)', 3 * FLOAT64_BYTES * elements),))


# ---- features ----
def hall_features() -> tuple:
    """(hall_effect, anisotropic_magnetoresistance) FeatureTypes of electric_currents."""
    return (
        FeatureType(
            HALL_FEATURE, 'Hall effect', 'domain_condition', 'domain', params=_HALL_PARAMS,
            summary='A magnetic field pushes the current in the selected domains sideways, so a voltage builds up '
                    'across it: Hall sensors and magnetoresistors.',
            description='One carrier type in a flux density B (applied values plus the field of a coupled '
                        f'magnetostatics physics, {HALL_COUPLING}): J = sigma_dc / (1 + b^2) (E + E x b + (b . E) b) '
                        'with b = mu_s B, mu_s = +hall_mobility for holes, -hall_mobility for electrons, or R_H '
                        'sigma_dc; equivalently E = J / sigma_dc - R_H J x B. J along +x and B along +z give E_y = '
                        'R_H J_x B_z: a long bar of thickness t has V(lower edge) - V(upper edge) = I B R_H / t '
                        '(planar 2D is per metre of depth: I / t is the terminal current in A/m); a Corbino disc has '
                        'R = R0 (1 + (mu B)^2). sigma_dc is the conductivity without field (isotropic here). The Hall '
                        'voltage: potential_probe points or a voltage / terminal feature with drive floating. Planar '
                        '2D: B_z only (others are refused); axisymmetric: any B with components r, z, phi (the ring '
                        'current it drives is not an output); tetrahedra: any B. Triangle and tetrahedron meshes only: '
                        'the two-point fluxes of rectangular cells do not carry the cross terms. The system is '
                        'unsymmetric: sparse_direct linear solver (LU, about twice the factor memory). '
                        'conductance_matrix is then not symmetric (reversing B transposes it) and has no SPICE '
                        'network. Refused: mirror planes and rotation sectors that B does not repeat across, the '
                        'inside of infinite elements, an MHD drive, optimization studies. Not in electric_currents_ac '
                        '/ _transient.',
            apply=_apply_hall, validate=_validate_hall, memory_estimate=_memory_estimate(4), grids=_GRIDS),
        FeatureType(
            AMR_FEATURE, 'Anisotropic magnetoresistance', 'domain_condition', 'domain', params=_AMR_PARAMS,
            summary='The resistance of the selected magnetic domains depends on the angle between the current and '
                    'their magnetisation, as in magnetic angle sensors.',
            description='rho = rho_perp I + (rho_par - rho_perp) m m^T with rho_perp = 1 / sigma_dc (isotropic here), '
                        'ratio = rho_par / rho_perp - 1 and m the unit magnetisation at angle and tilt: a bar with the '
                        'current at the angle theta to m has R = R_perp (1 + ratio cos^2 theta) while the transverse '
                        'field (planar Hall effect, ratio / 2 sin 2 theta) is open. The magnetisation is given, not '
                        'solved. Adds to a piezoresistive change; combines with hall_effect. Triangle and tetrahedron '
                        'meshes (3D: the only way to a full tensor); rectangular cells take a uniform angle through '
                        'the material components sigma_dc_xx / _yy / _xy instead. Refused: mirror planes and rotation '
                        'sectors the tensor does not repeat across, the inside of infinite elements, an MHD drive, '
                        'optimization studies.',
            apply=_apply_amr, validate=_validate_amr, memory_estimate=_memory_estimate(6), grids=_GRIDS))
