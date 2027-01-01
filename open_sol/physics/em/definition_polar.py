"""Model rules of the em_fdfd_ez / em_fdfd_hz types on a polar (r, phi) domain: the faces, the azimuthal order, and the
features, materials, couplings and studies that are right on (r, phi) cells (every other one is refused by name)."""
import math

from ...core.domain import containing_cell
from ...model.definition_helpers import evaluates_to, selected_material_sets
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_DOMAIN_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY,
                             Issue, feature_path, refusal_issue)
from .boundaries import WALL_SIGNS
from .index_reference import OFF_DIAGONAL_ARRAY
from .materials import GYRATION_Z

POLAR_STUDIES = (STATIONARY_STUDY, FREQUENCY_DOMAIN_STUDY, EIGENFREQUENCY_STUDY, TIME_DEPENDENT_STUDY)
# proven on (r, phi) cells: the metric cell areas and face lengths are in the operator, the sources and the results
POLAR_FEATURES = ('point_source', 'field_probe', 'pec_domain', 'resonance_table')
POLAR_COUPLINGS = ('em_heat_joule', 'heat_em_thermo_optic', 'field_transfer')

_CARTESIAN_LINE = ('works on a straight line or box of x / y cells, which a polar grid does not have: drive with a '
                   'point_source and read field_probe or field integrals')
_DESIGN = 'takes its gradient on x / y cell areas: sweep parameters of the drawn objects'
# feature type -> why it is refused and what to use instead ('or a cartesian domain' follows every text)
_REFUSED_FEATURES = {
    **{name: _CARTESIAN_LINE for name in ('line_source', 'gaussian_beam', 'plane_wave_tfsf', 'mode_source',
                                          'focused_beam', 'flux_monitor', 'mode_monitor', 'sparameters', 'far_field')},
    **{name: _DESIGN for name in ('adjoint_objective', 'intensity_objective', 'design_region', 'shape_region')},
    'conducting_sheet': 'lies along x or y faces: draw a ring or sector with a sigma_e material',
    'effective_index': 'is not checked there: give the material eps_r = the index squared',
    'phase_change_medium': 'is not checked there: give the material the mixed eps_r and sigma_e',
    'bloch_bands': 'follows a wave vector [rad/m]: sweep bloch_ky (the azimuthal order m) over whole numbers',
    'bloch_band_curves': 'follows a wave vector [rad/m]: sweep bloch_ky (the azimuthal order m) over whole numbers',
    'loss_budget': 'sums over x / y cell areas: take the loss from Q (resonance_table) or a domain integral',
    'stored_photons': 'sums over x / y cell areas: take the energy from a domain integral',
}
_REFUSED_DEFAULT = 'is not checked there (it may sum over x / y cell areas): remove it'
_INSTEAD = ', or use a cartesian domain'
_WALLS = frozenset(bc.value for bc in WALL_SIGNS['ez'])   # faces whose outermost cell takes the wall value

_MAX_ORDER_ERROR = 0.01   # (m d_phi)^2 / 24, the relative error of the order the angle cells carry


def on_polar_domain(vctx) -> bool:
    """Whether the model's domain is mapped (polar; a spherical or 1D window is refused by polar_domain_issues)."""
    window_map = vctx.domain_map
    return window_map is not None and window_map.mapped and window_map.kind != 'cartesian'


def polar_domain_issues(vctx, physics_spec, settings_values, path) -> list:
    """Every rule of an em_fdfd type on a polar domain ([] on a cartesian one)."""
    if not on_polar_domain(vctx):
        return []
    window_map = vctx.domain_map
    if window_map.line:
        return [Issue('error', path, f"'{physics_spec.type}' has no 1D polar form: give the domain an angle (size_y in "
                                     'rad, e.g. a sector 2 pi / N with angle_wrap periodic)')]
    if window_map.kind != 'polar':
        return [Issue('error', path, f"'{physics_spec.type}' has no spherical form (its fields do not turn about an "
                                     "axis): set coordinates 'polar' for (r, phi) in the drawing plane, or use "
                                     'em_fdfd_bor on a cartesian (r, z) domain for a body of revolution')]
    issues = _face_issues(settings_values, window_map, path)
    if vctx.study_type not in POLAR_STUDIES:
        issues.append(Issue('error', path, f"'{physics_spec.type}' on a polar domain runs {', '.join(POLAR_STUDIES)} "
                                           f'studies; the {vctx.study_type} study needs a cartesian domain'))
    issues += _order_issues(vctx, settings_values, window_map, path)
    issues += _feature_issues(vctx, physics_spec)
    issues += _material_issues(vctx, path)
    for coupling in vctx.spec.couplings:
        if (coupling.enabled and physics_spec.name in (coupling.source, coupling.target)
                and coupling.type not in POLAR_COUPLINGS):
            issues.append(Issue('error', ('coupling', coupling.name),
                                f"coupling type '{coupling.type}' is not checked for '{physics_spec.name}' on a polar "
                                f"domain; {', '.join(POLAR_COUPLINGS)} are: remove it{_INSTEAD}"))
    return issues


def _face_issues(settings_values, window_map, path) -> list:
    """The faces FDFDPhysics takes on a polar grid, each error with the setting to change."""
    faces = {face: settings_values[f'bc_{face}'] for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')}
    issues = []
    if window_map.radius_min == 0.0:
        if faces['x_lo'] != 'pmc':
            issues.append(Issue('error', path, f"bc_x_lo '{faces['x_lo']}': the domain starts at the origin "
                                               "(radius_min 0), where no edge lies; set bc_x_lo to 'pmc', "
                                               'its placeholder there'))
    elif faces['x_lo'] not in ('pec', 'pmc'):
        issues.append(Issue('error', path, f"bc_x_lo '{faces['x_lo']}': the inner circle of a polar domain takes 'pec' "
                                           "or 'pmc' (no absorbing layer inwards; start the domain at radius_min 0 for "
                                           'an open centre)'))
    if faces['x_hi'] not in ('cpml', 'pec', 'pmc'):
        issues.append(Issue('error', path, f"bc_x_hi '{faces['x_hi']}': the outer circle of a polar domain takes "
                                           "'cpml' (absorbing), 'pec' or 'pmc'"))
    rays = [faces['y_lo'], faces['y_hi']]
    if window_map.angle_wrap == 'antiperiodic':
        issues.append(Issue('error', path, "domain angle_wrap 'antiperiodic': EM sets the phase step per sector by "
                                           "bloch_ky, the azimuthal order m; set angle_wrap to 'periodic' and bloch_ky "
                                           'to an odd multiple of N / 2 for a sign change over the sector'))
    elif window_map.angle_wrap == 'periodic' and set(rays) != {'periodic'}:
        issues.append(Issue('error', path, f"bc_y_lo / bc_y_hi '{rays[0]}' / '{rays[1]}': the domain joins its edge "
                                           "rays (angle_wrap 'periodic'), so set both to 'periodic'; for walls or "
                                           "mirrors on the rays set angle_wrap to 'none'"))
    elif window_map.angle_wrap == 'none' and not set(rays) <= {'pec', 'pmc', 'symmetric', 'antisymmetric'}:
        issues.append(Issue('error', path, f"bc_y_lo / bc_y_hi '{rays[0]}' / '{rays[1]}': the edge rays of a polar "
                                           "domain take 'pec', 'pmc', 'symmetric' or 'antisymmetric', or both "
                                           "'periodic' with the domain's angle_wrap 'periodic' (a full ring, or one "
                                           'sector of a ring with a phase step)'))
    if window_map.angle_wrap == 'none':
        walls = [f'bc_{face}' for face in ('y_lo', 'y_hi') if faces[face] in ('pec', 'pmc')]
        if walls:
            issues.append(Issue('warning', path, f"{' and '.join(walls)}: a pec / pmc wall lies up to one angle cell "
                                                 'inside the drawn ray, so the sector the waves see is narrower; '
                                                 "'antisymmetric' (= pec) and 'symmetric' (= pmc) put the same "
                                                 'condition on the ray itself'))
        mirrors = [f'bc_{face}' for face in ('y_lo', 'y_hi') if faces[face] in ('symmetric', 'antisymmetric')]
        if mirrors:
            issues.append(Issue('info', path, f"{' and '.join(mirrors)}: a mirror on a ray sets the boundary condition "
                                              'only; plots and every total are those of the drawn sector'))
    return issues


def _order_issues(vctx, settings_values, window_map, path) -> list:
    """bloch_ky as the azimuthal order m of joined rays: a whole number, resolved by the angle cells."""
    order = settings_values.get('bloch_ky')
    if window_map.angle_wrap != 'periodic' or not isinstance(order, (int, float)) or not math.isfinite(order):
        return []
    issues = []
    sectors = 2.0 * math.pi / window_map.size_y
    full_ring = abs(sectors - 1.0) < 1e-6
    if abs(order - round(order)) > 1e-9 * max(1.0, abs(order)):
        issues.append(refusal_issue(
            vctx.spec, path, f'bloch_ky = {order:.6g} is the azimuthal order m on a polar domain and must be a whole '
                             'number: the field must close on itself after a full turn',
            'the wave belongs to a cone, not to a flat ring'))
    elif full_ring:
        if order != 0.0:
            issues.append(Issue('info', path, f'bloch_ky = {order:.6g} changes nothing on a full ring (every order is '
                                              'in the model); 0 is cheaper'))
    elif abs(sectors - round(sectors)) <= 1e-6 * sectors:   # else: the wrap check's warning (no full circle)
        count = round(sectors)
        issues.append(Issue('info', path, f'azimuthal order m = {order:.6g} (bloch_ky): the field turns by exp(-j m a) '
                                          f'over the sector a = {window_map.size_y:.6g} rad, so the results are the '
                                          f'waves of the orders m + {count} k (k any whole number); powers, '
                                          'integrals and mode areas are those of the drawn sector (the whole ring: '
                                          f'x {count})'))
    mesh = vctx.mesh
    if not full_ring and mesh is not None and mesh.domain_map is not None:
        cell_angle = float(max(mesh.window_edges('y')[1:] - mesh.window_edges('y')[:-1]))
        error = (order * cell_angle) ** 2 / 24.0
        if error > _MAX_ORDER_ERROR:
            wanted = math.ceil(abs(order) * window_map.size_y / math.sqrt(24.0 * _MAX_ORDER_ERROR))
            issues.append(Issue('warning', path, f'the angle cells are {cell_angle:.3g} rad, '
                                                 f'{abs(order) * cell_angle:.2g} rad of phase of the order m = '
                                                 f'{order:.6g} each: the order they carry is about '
                                                 f'{100.0 * error:.2g} % off; take at least {wanted} cells across the '
                                                 'sector (smaller dx, or a mesh axis y with segments)'))
    return issues


def _feature_issues(vctx, physics_spec) -> list:
    """An error per enabled feature outside POLAR_FEATURES (and for the in-plane dipole of a point source); warnings of
    _wall_source_issues."""
    issues = []
    for feature in physics_spec.features:
        if not feature.enabled:
            continue
        if feature.type not in POLAR_FEATURES:
            reason = _REFUSED_FEATURES.get(feature.type, _REFUSED_DEFAULT)
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"'{feature.type}' on a polar domain {reason}{_INSTEAD}"))
        elif feature.type == 'point_source' and isinstance(feature.params, dict) \
                and feature.params.get('excitation') == 'electric_dipole':
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                "excitation 'electric_dipole' on a polar domain is placed on x / y faces: use "
                                f"'magnetic_current'{_INSTEAD}"))
        elif feature.type == 'point_source':
            issues += _wall_source_issues(vctx, physics_spec, feature)
    return issues


def _wall_source_issues(vctx, physics_spec, feature) -> list:
    """Warning per selected point in an outermost cell whose field a wall overwrites (the origin's cells: no wall)."""
    window_map, mesh, settings = vctx.domain_map, vctx.mesh, physics_spec.settings
    if mesh is None or mesh.domain_map is None or not isinstance(settings, dict):
        return []
    issues = []
    for name in vctx.objects(feature.selection):
        shape = vctx.shapes.get(name)
        if shape is None or shape.kind != 'point' or not window_map.contains(shape.values['x'], shape.values['y']):
            continue
        logical = window_map.to_logical(shape.values['x'], shape.values['y'])
        for axis, coordinate, edges in zip('xy', logical, (mesh.x_edges, mesh.y_edges)):
            cell = containing_cell(float(coordinate), edges, 0, len(edges) - 2)
            for face, outer in ((f'{axis}_lo', 0), (f'{axis}_hi', len(edges) - 2)):
                if (cell == outer and settings.get(f'bc_{face}') in _WALLS
                        and not (face == 'x_lo' and window_map.radius_min == 0.0)):
                    issues.append(Issue('warning', feature_path(physics_spec, feature),
                                        f"point '{name}' lies in the outermost cell at bc_{face} = "
                                        f"{settings[f'bc_{face}']}, whose field the wall sets, so the source radiates "
                                        'nothing; move it one cell inwards'))
    return issues


def _material_issues(vctx, path) -> list:
    """Errors for the off-diagonal tensors, infos for outlines without smoothing and for eps_xx / eps_yy (radial /
    angular on this grid)."""
    issues = []
    for name, text in ((OFF_DIAGONAL_ARRAY, 'an off-diagonal permittivity'), (GYRATION_Z, 'a magneto-optic medium')):
        if selected_material_sets(vctx, (name,)):
            issues.append(Issue('error', path, f'a material sets {name} ({text}), which is not available on a polar '
                                               f'domain: set it to 0{_INSTEAD}'))
    materials = [material for material in vctx.spec.materials
                 if material.selection and isinstance(material.properties, dict)]
    if any('all' not in material.selection for material in materials) \
            and vctx.spec.solver_defaults.subpixel_smoothing is False:
        issues.append(Issue('info', path, 'an outline between the cell edges is drawn as steps of whole cells (first '
                                          'order in the cell size); solver_defaults.subpixel_smoothing averages the '
                                          'permittivity of the cells it crosses, which is far more accurate'))
    anisotropic = any(evaluates_to(material.properties.get(name), vctx.parameters, lambda value: True)
                      for material in materials for name in ('eps_xx', 'eps_yy'))
    if anisotropic:
        issues.append(Issue('info', path, 'eps_xx / eps_yy are the radial / angular permittivity on a polar domain '
                                          '(the crystal axes turn with the angle); a fixed crystal needs a cartesian '
                                          'domain'))
    return issues
