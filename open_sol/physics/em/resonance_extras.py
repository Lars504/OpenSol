"""Optional columns of the EM resonance_table results, computed once per eigen solve from the fields of each
resonance in turn (no solve; one resonance shown at a time, the shown one restored):
- mode_volume (3D, axisymmetric: m^3) / mode_area (2D: m^2): int eps |E|^2 / max(eps |E|^2) over the window without the
  absorbing layer, mirror images included: Session.evaluate's operation 'mode_volume', the same number as a derived
  value;
- mode numbers of a round device (2D): Fourier content of E_z / H_z on circles about a centre (azimuthal_content, which
  takes samples from any grid).
Q limits (eigenfrequency.with_q_limits) are added last."""
import math

import numpy as np

from ...core.mirror import image_sign, mirror_faces
from ...model.schema import resolve_values
from .eigenfrequency import with_q_limits
from .resonance_shape import count_maxima

MODE_NUMBER_COLUMNS = (('azimuthal_number', '1'), ('azimuthal_share', '1'), ('radial_number', '1'))
MIN_RADIAL_SHARE = 0.5       # of the leading azimuthal number: below it the mode is a mixture without a radial number
LOW_SHARE = 0.9              # below it the table says so
CENTRE_TOLERANCE = 1e-6      # of the window size: centres that agree, a centre on a mirror plane
_SAMPLES_PER_WAVE = 4        # per shortest wave along a circle (its band limit is 2) and per half of it in radius
_LEAST_RADII, _MOST_RADII = 48, 512
_MOST_ANGLES = 16384
_POINT_BLOCK = 2 ** 19       # points per read of a field


# ---- mode numbers ----
def azimuthal_content(samples, radii):
    """(m, share, radial number) of complex samples (n_radii, n_angles) of a scalar field on circles of equidistant
    radii [any unit] at n_angles equal steps of the full turn. m >= 0: the number of waves around the circle with the
    largest part of int |f|^2 r dr dphi, +m and -m together (a standing cos / sin pair and the two travelling waves are
    all m); share: that part; radial number: maxima along r of the content of m (NaN below MIN_RADIAL_SHARE)."""
    samples, radii = np.asarray(samples, dtype=np.complex128), np.asarray(radii, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[0] != radii.size or samples.shape[1] < 4:
        raise ValueError(f'azimuthal_content needs samples (n_radii, n_angles >= 4) on {radii.size} radii, got '
                         f'{samples.shape}')
    powers = np.abs(np.fft.fft(samples, axis=1)) ** 2
    n_angles = samples.shape[1]
    folded = powers[:, :n_angles // 2 + 1].copy()
    mirrored = np.arange(1, (n_angles + 1) // 2)   # not 0, nor the Nyquist wave of an even count
    folded[:, mirrored] += powers[:, n_angles - mirrored]
    weights = radii @ folded
    total = float(weights.sum())
    if not total > 0.0:
        return 0, math.nan, math.nan
    order = int(np.argmax(weights))
    share = float(weights[order]) / total
    return order, share, float(count_maxima(folded[:, order])) if share >= MIN_RADIAL_SHARE else math.nan


def mode_centre(shapes, name, window):
    """(x, y) [m] of the centre of the mode numbers: point or centred object `name` of the resolved `shapes`, '' = the
    centre that every circle, ellipse and r(phi) curve of the model shares; window (x0, y0, x1, y1). ValueError with
    the remedy."""
    remedy = "set mode_centre to a circle, ellipse or r(phi) curve, or to a point object placed at the centre"
    if name:
        values = shapes[name].values if name in shapes else {}
        for keys in (('cx', 'cy'), ('x', 'y')):
            if all(key in values for key in keys):
                return tuple(float(values[key]) for key in keys)
        raise ValueError(f"mode_centre '{name}' is no object with a centre: {remedy}")
    centres = np.array([[float(shape.values['cx']), float(shape.values['cy'])] for shape in shapes.values()
                        if 'cx' in shape.values and 'cy' in shape.values])
    if not len(centres):
        raise ValueError(f'mode_numbers needs a centre, and the model has no circle, ellipse or r(phi) curve: {remedy}')
    if np.max(np.abs(centres - centres[0])) > CENTRE_TOLERANCE * max(window[2] - window[0], window[3] - window[1]):
        raise ValueError(f'mode_numbers needs one centre, and the round objects of the model have several: {remedy}')
    return tuple(centres[0])


def largest_circle(centre, window, faces) -> float:
    """Radius [m] of the largest circle about `centre` in the window (x0, y0, x1, y1) unfolded over the mirror `faces`;
    ValueError for a centre outside it or off a mirror plane."""
    size = max(window[2] - window[0], window[3] - window[1])
    distances = []
    for index, face in enumerate(('x_lo', 'y_lo', 'x_hi', 'y_hi')):
        distance = (centre[index % 2] - window[index]) * (1.0 if index < 2 else -1.0)
        if face not in faces:
            distances.append(distance)
        elif abs(distance) > CENTRE_TOLERANCE * size:
            opposite = f"{face[0]}_{'hi' if face.endswith('lo') else 'lo'}"
            text = 'lies off' if opposite not in faces else 'cannot lie on both of'
            raise ValueError(f'mode_numbers: the centre ({centre[0]:g}, {centre[1]:g}) m {text} the mirror plane '
                             f'{face}, so the whole device is not round about it: put the plane through the centre')
    radius = min(distances)
    if not radius > CENTRE_TOLERANCE * size:
        raise ValueError(f'mode_numbers: the centre ({centre[0]:g}, {centre[1]:g}) m does not lie inside the window')
    return radius


def circle_grid(radius, index, wavelength):
    """(radii (n_r,) at the middles of equal steps up to `radius` [m], angles (n_phi,)) that resolve waves of refractive
    index `index` at vacuum `wavelength` [m]."""
    waves = 2.0 * math.pi * index * radius / wavelength   # around the outer circle at most
    n_angles = 2 ** math.ceil(math.log2(max(2.0 * _SAMPLES_PER_WAVE * waves, 64.0)))
    if n_angles > _MOST_ANGLES:
        raise ValueError(f'mode_numbers: about {waves:.4g} waves fit around the largest circle, which needs {n_angles} '
                         f'samples (limit {_MOST_ANGLES}): make the window smaller')
    n_radii = min(max(math.ceil(4.0 * _SAMPLES_PER_WAVE * index * radius / wavelength), _LEAST_RADII), _MOST_RADII)
    return (np.arange(n_radii) + 0.5) * radius / n_radii, 2.0 * math.pi * np.arange(n_angles) / n_angles


def _circle_samples(session, name, component, points, window, signs):
    """complex128 (n,) values of the phasor `component` of physics `name` at points (n, 2) [m], those beyond a mirror
    face of `signs` {face: E parity} taken from their images."""
    points, factor = points.copy(), np.ones(len(points))
    parity = session.renderer(name).field_infos[f'{component}_re'].parity
    for face, sign in signs.items():
        axis, high = 'xy'.index(face[0]), face.endswith('hi')
        plane = window[axis + 2 * high]
        beyond = points[:, axis] > plane if high else points[:, axis] < plane
        points[beyond, axis] = 2.0 * plane - points[beyond, axis]
        factor[beyond] *= image_sign(parity, face[0], sign)
    values = np.empty(len(points), dtype=np.complex128)
    for start in range(0, len(points), _POINT_BLOCK):
        block = slice(start, start + _POINT_BLOCK)
        values[block] = (session.values_at(name, f'{component}_re', points[block])
                         + 1j * session.values_at(name, f'{component}_im', points[block]))
    return factor * np.where(np.isfinite(values), values, 0.0)   # NaN: rounding just outside the mesh


def _mode_numbers(session, solver, name, centre_name):
    """fetch(resonance) -> the MODE_NUMBER_COLUMNS of the shown resonance, and the extras of the result."""
    x0, x1, y0, y1 = (float(value) for value in session.domain.physical_extent()[:4])
    window = (x0, y0, x1, y1)
    signs = mirror_faces(session.spec, name)
    centre = mode_centre(session.context.resolved_geometry, centre_name, window)
    radius = largest_circle(centre, window, signs)
    index = math.sqrt(max(session.evaluate(expression, operation='max')
                          for expression in _permittivity_names(session, name)))
    component = solver.polarization

    def fetch(resonance):
        radii, angles = circle_grid(radius, index, resonance.wavelength)
        points = np.stack((centre[0] + np.outer(radii, np.cos(angles)).ravel(),
                           centre[1] + np.outer(radii, np.sin(angles)).ravel()), axis=1)
        samples = _circle_samples(session, name, component, points, window, signs)
        return azimuthal_content(samples.reshape(radii.size, angles.size), radii)
    return fetch, {'mode_centre': list(centre), 'mode_circle_radius': radius}


# ---- mode volume ----
def _permittivity_names(session, name) -> list:
    """Expression names of the permittivities of physics `name`: its eps_r field, else (H_z) the in-plane
    ones."""
    fields = session.renderer(name).field_infos
    return [f'{name}_{field}' for field in (('eps_r',) if 'eps_r' in fields else ('eps_xx', 'eps_yy'))]


def _energy_expression(session, name) -> str:
    """eps |E|^2 of physics `name` in its output fields."""
    names = _permittivity_names(session, name)
    if len(names) == 1:
        return f'{names[0]}*{name}_e_intensity'
    terms = [f'{eps}*({name}_{field}_re**2 + {name}_{field}_im**2)' for eps, field in zip(names, ('ex', 'ey'))]
    if 'eps_xy' in session.renderer(name).field_infos:   # a crystal turned in the plane
        terms.append(f'2*{name}_eps_xy*({name}_ex_re*{name}_ey_re + {name}_ex_im*{name}_ey_im)')
    return ' + '.join(terms)


def _mode_volume(session, name, problems) -> float:
    """int eps |E|^2 / max(eps |E|^2) of the shown resonance; what is wrong with it, or None, joins `problems`."""
    expression = _energy_expression(session, name)
    volume = session.evaluate(expression, operation='mode_volume')
    problems.append(session.mode_volume_problem(expression))
    return volume


def _joined_sectors(session) -> int:
    """How many turned copies of a polar window with joined rays make the full ring (1: any other model, or a sector
    that does not divide the turn)."""
    window_map = session.context.domain_map
    if window_map is None or window_map.kind != 'polar' or window_map.angle_wrap == 'none':
        return 1
    sectors = 2.0 * math.pi / window_map.size_y
    return round(sectors) if abs(sectors - round(sectors)) <= 1e-6 * sectors else 1


# ---- the table ----
def _with_extras(result, session, solver, name, values) -> dict:
    """The resonance table `result` with the asked columns of `values` (mode_volume, mode_numbers, mode_centre)."""
    columns, fetches, extras, problems = [], [], {}, []
    if values.get('mode_volume'):
        volume = session.spec.domain.size_z is not None or getattr(solver, 'axisymmetric', False)
        columns.append(('mode_volume', 'm^3') if volume else ('mode_area', 'm^2'))
        fetches.append(lambda resonance: (_mode_volume(session, name, problems),))
    if values.get('mode_numbers'):
        fetch, extras = _mode_numbers(session, solver, name, values.get('mode_centre') or '')
        columns.extend(MODE_NUMBER_COLUMNS)
        fetches.append(fetch)
    if not columns:
        return result
    shown, rows = solver.selected_resonance, []
    state = solver.solution_state() if shown is None else None
    try:
        for number, (row, resonance) in enumerate(zip(result['rows'], solver.eigen_solve.resonances), start=1):
            solver.select_resonance(number)
            rows.append([*row, *(value for fetch in fetches for value in fetch(resonance))])
    finally:
        if state is None:
            solver.select_resonance(shown)
        else:
            solver.restore_solution(state)
    notes, warnings = list(result.get('notes', ())), list(result.get('warnings', ()))
    wrong = [(row[0], problem) for row, problem in zip(rows, problems) if problem]
    if wrong:
        warnings.append(f"{columns[0][0]} of resonance {', '.join(str(number) for number, _ in wrong)}: {wrong[0][1]}")
    sectors = _joined_sectors(session)
    if values.get('mode_volume') and sectors > 1:
        notes.append(f'mode_area is that of the drawn sector, one of {sectors} alike: x {sectors} for the whole ring, '
                     'with the wave travelling around it (the standing waves a full-ring model may return peak up to '
                     'twice as high, so their area is down to half of that)')
    if values.get('mode_numbers'):
        first = len(result['columns']) + len(columns) - len(MODE_NUMBER_COLUMNS) + 1
        low = [str(row[0]) for row in rows if row[first] < LOW_SHARE]
        if low:
            notes.append(f"resonance {', '.join(low)}: the azimuthal number has less than {LOW_SHARE:.0%} of the field "
                         '(azimuthal_share): the mode is a mixture of several numbers, of which the largest is given')
    return {**result, 'columns': [*result['columns'], *(column for column, _ in columns)],
            'units': [*result['units'], *(unit for _, unit in columns)], 'rows': rows, **extras,
            **({'notes': notes} if notes else {}), **({'warnings': warnings} if warnings else {})}


def resonance_table_callback(table_result, params=()):
    """FeatureType.result of a resonance_table: table_result(marker, solver), the columns that its `params` ask for
    (kept on the marker per eigen solve: results are read more than once), then the Q limits."""
    def result_callback(session, solver, table, feature_spec, options):
        solve = solver.eigen_solve
        result = table_result(table, solver)
        if params:
            kept = getattr(table, 'extended', None)
            if kept is None or kept[0] is not solve:
                values = resolve_values(params, feature_spec.params, session.parameters)
                name = next(name for name, candidate in session.physics.items() if candidate is solver)
                kept = table.extended = solve, _with_extras(result, session, solver, name, values)
            result = {**kept[1], 'selected_resonance': result['selected_resonance']}
        return with_q_limits(result, solve.resonances)
    return result_callback
