"""Model layer of the heat contact_layer feature beyond the element meshes: its conductance (a number or a law of the
interface temperature, every mesh), the layer on the cell faces of a tensor mesh with the check of a stepped outline,
and the validation. Used by definition.py; imports no definition module."""
import numpy as np

from ...core.backend import to_host
from ...core.constants import TENSOR_MESH
from ...core.model_check import model_check_of
from ...model.definition_helpers import (build_refusal_issues, cross_term_materials, mesh_kind_of, plain_number,
                                         preview_selection_mask)
from ...model.expressions import Expression, ExpressionError
from ...model.geometry import drawn_object, expand_entities, perimeter_weights
from ...model.schema import Issue, conformal_boundaries_physics, feature_path
from ...model.spec import RESERVED_ENTITY_NAMES
from .contact_layers import ContactLaw, PhononRadiationLaw

# A curved or slanted outline on a box grid is a staircase: its area exceeds the drawn surface by a factor f (circle and
# cylinder 4 / pi = 1.27, sphere 1.5, a 45 degree edge 1.41), and the layer conducts f times too much.
STAIRCASE_LIMIT = 1.05      # f above it is refused (core.model_check)
STAIRCASE_WARNING = 1.01    # ... reported; the smoothed area of straight outlines is exact, of curved ones good to ~2 %
_ALIGNED_KINDS = frozenset({'rectangle', 'box'})   # outlines along the grid axes of a Cartesian 2D model
_CURVED_KINDS = frozenset({'circle', 'ellipse', 'rounded_rectangle', 'cylinder_z', 'sphere'})


PHONON_RADIATION = 'phonon_radiation'   # contact_layer.specify: a flux A_K (T_in^4 - T_out^4)


def law_param(specify) -> str:
    """The contact_layer parameter that sets the conductance (R_c and k_film may follow the interface temperature)."""
    return {'film': 'k_film', PHONON_RADIATION: 'A_K'}.get(specify, 'R_c')


def own_temperature_names(physics_name) -> tuple:
    """The names of the interface temperature in R_c / k_film (the physics' own T state names)."""
    return ('T', f'{physics_name}_T')


def follows_temperature(params, parameters) -> bool:
    """Whether contact_layer params, raw or resolved, make the resistance follow the temperature (phonon radiation, or
    an expression of T); estimates and the refusal of a thermal network."""
    params = params if isinstance(params, dict) else {}
    if params.get('specify') == PHONON_RADIATION:
        return True
    raw = params.get(law_param(params.get('specify')))
    return isinstance(raw, Expression) or isinstance(raw, str) and plain_number(raw, parameters) is None


def _foreign_names(expression, parameters, physics_name) -> list:
    """Free names of a resolved R_c / k_film expression that are neither parameters nor the interface temperature."""
    return sorted(set(expression.names) - set(parameters) - set(own_temperature_names(physics_name)))


def _law_namespace(parameters, physics_name, temperature) -> dict:
    """Names of a law at an interface temperature; a parameter of the same name wins, as when the value resolved."""
    return {**dict.fromkeys(own_temperature_names(physics_name), temperature), **parameters}


def _law_function(specify, value, thickness, parameters, physics_name):
    """h(T) of numpy temperatures: 1 / R_c(T) or k_film(T) / thickness."""
    def conductance(temperature):
        evaluated = value.evaluate(_law_namespace(parameters, physics_name, temperature))
        return evaluated / thickness if specify == 'film' else 1.0 / np.asarray(evaluated)
    return conductance


def contact_conductance(values, parameters, physics_name, feature_name):
    """h [W/(m^2 K)] of a contact_layer's resolved values: a float (k_film / thickness or 1 / R_c), or a ContactLaw
    where the resistance or film conductivity is an expression of the interface temperature T or phonons radiate."""
    specify = values['specify']
    if specify == PHONON_RADIATION:
        return PhononRadiationLaw(values['A_K'], f"heat '{physics_name}', contact_layer '{feature_name}'")
    value, thickness = values[law_param(specify)], values['thickness']
    if not isinstance(value, Expression):
        return value / thickness if specify == 'film' else 1.0 / value
    foreign = _foreign_names(value, parameters, physics_name)
    if foreign:   # validation refuses it: a script that skipped it
        raise ValueError(f"contact_layer '{feature_name}': {law_param(specify)} may use parameters and the interface "
                         f"temperature T of '{physics_name}' only, not {', '.join(foreign)}")
    return ContactLaw(_law_function(specify, value, thickness, parameters, physics_name),
                      f"heat '{physics_name}', contact_layer '{feature_name}'")


# ---- layers on the cell faces of a tensor mesh ----
def _axis_shaped(values, axis, ndim, xp):
    """1D host values as a backend array broadcasting along `axis`."""
    return xp.asarray(np.reshape(values, [-1 if other == axis else 1 for other in range(ndim)]))


def _occupied_box(member) -> tuple:
    """Index slices of a bool mask's occupied box widened by the 2 cells the outline's stencils reach; None when
    empty."""
    box = []
    for axis in range(member.ndim):
        occupied = np.flatnonzero(to_host(member.any(axis=tuple(other for other in range(member.ndim)
                                                                if other != axis))))
        if not occupied.size:
            return None
        box.append(slice(max(int(occupied[0]) - 2, 0), min(int(occupied[-1]) + 3, member.shape[axis])))
    return tuple(box)


def _stepped_area(member, widths, volume, xp) -> float:
    """Area of the cell faces between mask cells and the others, each as cell volume / cell width: the measure of
    geometry.perimeter_weights without its normals (the array edge exposes nothing)."""
    ndim, total = member.ndim, 0.0
    for axis in range(ndim):
        lower = tuple(slice(0, -1) if other == axis else slice(None) for other in range(ndim))
        upper = tuple(slice(1, None) if other == axis else slice(None) for other in range(ndim))
        areas = member * volume * _axis_shaped(1.0 / widths[axis], axis, ndim, xp)
        change = member[lower] != member[upper]
        total += float(xp.sum(change * areas[lower]) + xp.sum(change * areas[upper]))
    return total


def staircase_factor(member, widths, xp, volume=None, y_scale=None) -> float:
    """2D: area of the stepped outline of a bool cell mask over the area of the smooth surface it stands for (>= 1; 1
    for outlines along the grid axes, on any widths): its exposed cell faces against the same faces weighted by the
    smoothed surface normal (geometry.perimeter_weights). widths: per-axis host cell widths [m]; volume: cell volumes
    weighing the areas (polar, axisymmetric; None: Cartesian); y_scale (nx,): physical over logical widths along the
    second axis (r on a polar grid), taken at its mean over the mask's rows."""
    box = _occupied_box(member)
    if box is None:
        return 1.0
    member = member[box]
    widths = [np.asarray(axis_widths, dtype=np.float64)[part] for axis_widths, part in zip(widths, box)]
    if y_scale is not None:
        widths[1] = widths[1] * float(np.mean(np.asarray(y_scale)[box[0]]))
    volume = xp.asarray(np.outer(*widths)) if volume is None else volume[box]
    smooth = float(xp.sum(perimeter_weights(member, widths[0], widths[1], xp) * volume))
    return _stepped_area(member, widths, volume, xp) / smooth if smooth > 0.0 else 1.0


def _voxel_staircase_factor(ctx, system, name, member) -> float:
    """staircase_factor of an object on a Cartesian 3D window, its smooth area from BuildContext.perimeter_weights."""
    box = _occupied_box(member)
    if box is None:
        return 1.0
    volume = system.geometric_cell_area
    target, weights = ctx.perimeter_weights([name]).window_part(system.window)
    smooth = float(system.xp.sum(weights * volume[target]))
    widths = [axis_widths[part] for axis_widths, part in zip((system.dx_window, system.dy_window, system.dz_window),
                                                             box)]
    return _stepped_area(member[box], widths, volume[box], system.xp) / smooth if smooth > 0.0 else 1.0


def _sector_staircase_factor(system, member) -> float:
    """The largest staircase_factor over the three families of grid planes of a cylindrical (r, phi, z) window, each
    family's outline lengths summed (the voxel weights of the Cartesian 3D grid have no metric): 1 for outlines along
    the grid, a lower bound of the area ratio of a surface curved both ways."""
    xp = system.xp
    box = _occupied_box(member)
    if box is None:
        return 1.0
    member = member[box]
    widths = [axis_widths[part] for axis_widths, part in zip((system.dx_window, system.dy_window, system.dz_window),
                                                             box)]
    widths[1] = widths[1] * float(np.mean(system.metric_3d.length[1].along_x[box[0]]))
    largest = 1.0
    for axis in range(3):
        plane_widths = [axis_widths for other, axis_widths in enumerate(widths) if other != axis]
        volume = xp.asarray(np.outer(*plane_widths))
        planes = xp.moveaxis(member, axis, 0)
        moved = to_host(xp.any(planes[1:] != planes[:-1], axis=(1, 2)))
        starts = np.concatenate(([0], np.flatnonzero(moved) + 1))   # runs of equal cross-sections
        counts = np.diff(np.concatenate((starts, [planes.shape[0]])))
        stepped = smooth = 0.0
        for start, count in zip(starts, counts):
            plane = planes[int(start)]
            stepped += float(count) * _stepped_area(plane, plane_widths, volume, xp)
            smooth += float(count) * float(xp.sum(perimeter_weights(plane, *plane_widths, xp) * volume))
        if smooth > 0.0:
            largest = max(largest, stepped / smooth)
    return largest


def _staircase_texts(objects, factor) -> tuple:
    """(message, consequence) of a layer on a stepped outline."""
    return (f'the outline of {objects} is a staircase on this box grid, {factor:.3g} times the area of the drawn '
            f'surface, so the layer would conduct {factor:.3g} times too much heat per kelvin: use a triangle / '
            'tetrahedron mesh, a grid that follows the surface (polar or cylindrical coordinates), or enter the '
            f'resistance times {factor:.3g} (thickness of a film alike) and override this check',
            f'the layer acts on the staircase area: its conductance is {factor:.3g} times that of the drawn surface '
            'and its temperature jump smaller by the same factor where the layer limits the heat flow')


def _check_staircase(ctx, solver, feature_name, objects, masks) -> None:
    """Refuse (core.model_check) or report a layer whose stepped outline has more area than the drawn surface."""
    system = solver.system
    worst, largest = [], 1.0
    for name, mask in zip(objects, masks):
        member = mask[system.window]
        if system.dimensions == 3:
            factor = (_sector_staircase_factor(system, member) if system.metric_3d.coordinates.polar
                      else _voxel_staircase_factor(ctx, system, name, member))
        else:
            metric = system.metric
            factor = staircase_factor(member, (system.dx_window, system.dy_window), system.xp,
                                      volume=system.geometric_cell_area,
                                      y_scale=metric.length[1].along_x if metric.coordinates.polar else None)
        if factor > STAIRCASE_WARNING:
            worst.append(f"'{name}'")
            largest = max(largest, factor)
    if not worst:
        return
    message, consequence = _staircase_texts(', '.join(worst), largest)
    check = model_check_of(ctx.domain)
    if largest > STAIRCASE_LIMIT:
        check.refuse(f"contact_layer '{feature_name}': {message}", consequence)
    else:
        check.warn(f"contact_layer '{feature_name}': the outline of {', '.join(worst)} is a staircase on this box grid "
                   f'({largest:.3g} times the area of the drawn surface)', consequence)


def apply_tensor_contact_layer(ctx, solver, feature_name, objects, conductance) -> int:
    """HeatPhysics.add_contact_layer on the cell faces of the selected objects' outlines, after the staircase check;
    returns the layer's handle."""
    masks = [ctx.domain_mask([name]) for name in objects]
    _check_staircase(ctx, solver, feature_name, objects, masks)
    return solver.add_contact_layer(masks, conductance)


# ---- validation ----
def contact_layer_issues(vctx, physics_spec, feature_spec, values, start_temperature, azimuthal_order) -> list:
    """Errors: a resistance / film conductivity of anything but the parameters and this physics' own temperature, one
    that is not finite and > 0 at T0, or a T-dependent one at an azimuthal order m != 0; on a tensor mesh also a k_xy
    material, conformal_boundaries and (overridable) a curved or slanted outline."""
    path = feature_path(physics_spec, feature_spec)
    issues = _law_issues(vctx, physics_spec, path, values, start_temperature, azimuthal_order)
    if mesh_kind_of(vctx, physics_spec) == TENSOR_MESH:
        issues += _tensor_issues(vctx, physics_spec, feature_spec, path)
    return issues


def _law_issues(vctx, physics_spec, path, values, start_temperature, azimuthal_order) -> list:
    specify = values['specify']
    name = law_param(specify)
    value = values[name]
    if specify == PHONON_RADIATION:
        return [Issue('error', path, 'phonon radiation needs azimuthal_order 0: at an order m != 0 the solve gives the '
                                     'amplitude of cos(m phi), not a temperature')] if azimuthal_order else []
    if not isinstance(value, Expression):
        return []
    foreign = _foreign_names(value, vctx.parameters, physics_spec.name)
    if foreign:
        return [Issue('error', path, f'{name} may use parameters and the interface temperature T of '
                                     f"'{physics_spec.name}' only, not {', '.join(foreign)} (no time, "
                                     'position or field of another physics)')]
    if azimuthal_order:
        return [Issue('error', path, f'{name} depends on T, which needs azimuthal_order 0: at an order m != 0 the '
                                     'solve gives the amplitude of cos(m phi), not a temperature')]
    if start_temperature is None:
        return []
    try:
        at_start = np.asarray(value.evaluate(_law_namespace(vctx.parameters, physics_spec.name,
                                                            np.array([float(start_temperature)]))))
        valid = not np.iscomplexobj(at_start) and bool(np.all(np.isfinite(at_start) & (at_start > 0.0)))
    except (ExpressionError, ArithmeticError, TypeError, ValueError) as exc:
        return [Issue('error', path, f'{name} does not evaluate at T0: {exc}')]
    if valid:
        return []
    return [Issue('error', path, f'{name} must be finite and > 0 at every interface temperature, but at T0 = '
                                 f'{float(start_temperature):g} K it is {np.ravel(at_start)[0]:.4g}: a perfect contact '
                                 'is no contact_layer at all (disable the feature)')]


def _tensor_issues(vctx, physics_spec, feature_spec, path) -> list:
    issues = []
    spec = vctx.spec
    if not spec.is_3d:
        crossed = cross_term_materials(vctx, 'k')
        if crossed:
            issues.append(Issue('error', path, 'on a tensor mesh a contact layer needs k_xy = 0 (the cross flux of the '
                                               f"cells around a face would bypass it), but {', '.join(crossed)} may "
                                               'set it: use a triangle mesh'))
    if physics_spec.name in conformal_boundaries_physics(spec, vctx.registry)[0]:
        issues.append(Issue('error', path, 'on a tensor mesh a contact layer cannot be combined with '
                                           'solver_defaults.conformal_boundaries (cut cells): switch it off, or use a '
                                           'triangle mesh'))
    try:
        objects = [name for name in expand_entities(spec, feature_spec.selection) if name not in RESERVED_ENTITY_NAMES]
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return issues
    kinds = {geometry.name: geometry.kind for geometry in spec.geometry}
    if spec.domain.coordinates != 'cartesian' or spec.dimensions == 1:
        return issues   # the build judges an outline drawn over a polar grid (1D: always a grid face)
    if spec.is_3d:
        drawn = {name: kinds.get(drawn_object(name)) for name in objects}
        curved = [f"'{name}' ({kind})" for name, kind in drawn.items() if kind in _CURVED_KINDS]
        if curved:   # the factor needs the voxels: the build computes it, refuses above STAIRCASE_LIMIT
            issues.append(Issue('warning', path, f"the curved outline of {', '.join(curved)} is a staircase on a box "
                                                 'grid: a contact layer there acts on too large an area. The build '
                                                 f'refuses it when the area is more than {STAIRCASE_LIMIT:g} times '
                                                 'that of the drawn surface; tetrahedra follow the surface'))
        return issues
    preview = vctx.material_map()
    if preview is None or not preview[0].size:
        return issues
    x_min, x_max, y_min, y_max = preview[2]
    worst, largest = [], 1.0
    for name in objects:
        if kinds.get(name) in _ALIGNED_KINDS:
            continue
        mask = preview_selection_mask(vctx, [name])
        if mask is None:
            continue
        widths = [np.full(count, span / count) for count, span in zip(mask.shape, (x_max - x_min, y_max - y_min))]
        factor = staircase_factor(mask, widths, np)
        if factor > STAIRCASE_LIMIT:
            worst.append(f"'{name}'")
            largest = max(largest, factor)
    if worst:
        issues += build_refusal_issues(spec, path, _staircase_texts(', '.join(worst), largest)[0])
    return issues
