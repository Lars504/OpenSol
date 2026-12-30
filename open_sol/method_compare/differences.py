"""Are the results of two runs of one model the same? The derived values, the eigenvalues (matched by nearest value) and
the final fields (relative L2 on the same mesh) of a run against those of the reference run."""
# Judged: the worst of the three against SAME_LIMIT. Not judged but reported: the fields of a physics that solved an
# eigenvalue problem (a mode has no scale or phase of its own, and the modes of one eigenvalue mix freely): its
# eigenvalues say whether the modes are the same.
import math
from pathlib import Path

import numpy as np

SAME_LIMIT = 1e-3
EIGENVALUE_COLUMNS = (('frequency', 'frequency_imag'), ('n_eff', 'n_eff_imag'), ('lambda_real', 'lambda_imag'))
_QUIET_FIELD = 1e-6     # a field this much smaller than the largest of its unit is the rounding of a zero
ARRAYS_FILE = 'results.npz'


def compare_runs(run_dir, summary, reference_dir, reference_summary, same_mesh) -> dict:
    """{'largest' (None: nothing to compare), 'same' (None likewise), 'where', 'derived', 'eigenvalues', 'fields': each
    None or {'largest', 'where', 'count', 'text'}, 'notes': [text], 'modes': text about the mode shapes}."""
    notes, modes = [], []
    parts = {'derived': derived_difference(summary, reference_summary, notes),
             'eigenvalues': eigenvalue_difference(summary, reference_summary, notes), 'fields': None}
    if not same_mesh:
        notes.append('fields not compared: the meshes differ')
    elif not all((Path(folder) / ARRAYS_FILE).is_file() for folder in (run_dir, reference_dir)):
        notes.append('fields not compared: a run saved none')
    else:
        parts['fields'] = fields_difference(run_dir, reference_dir, eigen_physics(reference_summary), notes, modes)
    judged = [part for part in parts.values() if part is not None and part['largest'] is not None]
    worst = max(judged, key=lambda part: part['largest'], default=None)
    return {'largest': None if worst is None else worst['largest'], 'where': '' if worst is None else worst['where'],
            'same': None if worst is None else bool(worst['largest'] <= SAME_LIMIT), **parts, 'notes': notes,
            'modes': ''.join(modes)}


def _relative(value, target) -> float:
    if value == target or (isinstance(value, float) and isinstance(target, float)
                           and math.isnan(value) and math.isnan(target)):
        return 0.0
    difference = abs(value - target)
    size = abs(target) or abs(value)
    ratio = difference / size if size else 0.0
    return ratio if math.isfinite(ratio) else math.inf


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _worst(items, noun) -> dict | None:
    """{'largest', 'where', 'count', 'text'} of [(relative difference, where, value, target)]."""
    if not items:
        return None
    largest, where, value, target = max(items, key=lambda item: item[0])
    text = '' if value is None else f'{where}: {_text(value)} instead of {_text(target)}'
    return {'largest': largest, 'where': where, 'count': len(items), 'noun': noun, 'text': text}


def _text(value) -> str:
    return f'{value:.6g}' if not isinstance(value, complex) else f'{value.real:.6g}{value.imag:+.3g}j'


def derived_difference(summary, reference, notes) -> dict | None:
    """Of the derived values of the run and of every sweep value."""
    items = []
    wanted, found = summary_values(reference), summary_values(summary)
    missing = [name for name in wanted if name not in found]
    if missing:
        notes.append(f"the run lacks {', '.join(missing[:4])}")
        items += [(math.inf, name, None, None) for name in missing[:1]]
    items += [(_relative(found[name], target), name, found[name], target) for name, target in wanted.items()
              if name in found]
    return _worst(items, 'derived values')


def summary_values(summary) -> dict:
    """{name: number} of the derived values, those of a sweep with their place."""
    values = {name: value for name, value in (summary.get('derived') or {}).items() if _is_number(value)}
    for name, column in ((summary.get('sweep') or {}).get('derived') or {}).items():
        values.update({f'{name} [{index + 1}]': value for index, value in enumerate(column) if _is_number(value)})
    return values


def eigenvalue_tables(summary) -> dict:
    """{result name: [complex eigenvalues]} of the tables that hold some, those of a sweep with their place."""
    tables = {}
    sweep = (summary.get('sweep') or {}).get('results') or ()
    for suffix, results in (('', summary.get('results')), *((f' [{i + 1}]', item) for i, item in enumerate(sweep))):
        for name, digest in (results or {}).items():
            if not isinstance(digest, dict) or digest.get('kind') != 'table':
                continue
            columns = list(digest['columns'])
            pair = next((pair for pair in EIGENVALUE_COLUMNS if pair[0] in columns), None)
            if pair is None:
                continue
            at = [columns.index(column) if column in columns else None for column in pair]
            tables[name + suffix] = [complex(*(row[place] if place is not None and _is_number(row[place]) else 0.0
                                               for place in at)) for row in digest['rows'] if _is_number(row[at[0]])]
    return tables


def eigenvalue_difference(summary, reference, notes) -> dict | None:
    """Every eigenvalue of the reference against the nearest one found."""
    wanted, found, items = eigenvalue_tables(reference), eigenvalue_tables(summary), []
    for name, targets in wanted.items():
        values = found.get(name) or []
        if targets and not values:
            notes.append(f'{name}: no eigenvalue found, {len(targets)} in the reference')
            items.append((math.inf, name, None, None))
            continue
        if len(values) != len(targets):
            notes.append(f'{name}: {len(values)} eigenvalues, {len(targets)} in the reference')
        for number, target in enumerate(targets):
            nearest = min(values, key=lambda value: abs(value - target))
            items.append((_relative(nearest, target), f'{name}, eigenvalue {number + 1}', nearest, target))
    return _worst(items, 'eigenvalues')


def eigen_physics(summary) -> set:
    """The physics whose fields are modes: their eigenvalue solver worked."""
    names = set()
    for name, record in (summary.get('solvers') or {}).items():
        counters = ((record.get('roles') or {}).get('eigen') or {}).get('counters') or {}
        if any(counters.get(key) for key in ('eigen_solves', 'iterations', 'eigen_factorizations', 'eigen_seconds')):
            names.add(name)
    return names


def fields_difference(run_dir, reference_dir, modes_of, notes, modes) -> dict | None:
    """Relative L2 difference of the final fields, real and imaginary part of a phasor taken together."""
    from ..io.results_io import ResultsArchive
    run, reference = (ResultsArchive(Path(folder) / ARRAYS_FILE) for folder in (run_dir, reference_dir))
    keys = set(run.field_keys)
    entries, mode_items = [], []
    for key in reference.field_keys:
        if key not in keys:
            notes.append(f'the run lacks the field {key}')
            continue
        if key.endswith('_im') and key[:-3] + '_re' in keys:
            continue
        pair = [key] + ([key[:-3] + '_im'] if key.endswith('_re') and key[:-3] + '_im' in keys else [])
        wanted, found = [reference.field(name) for name in pair], [run.field(name) for name in pair]
        if wanted[0].info.unit == 'rad':   # a phase jumps by a turn, and means nothing where the field vanishes
            continue
        measured = _field_l2(found, wanted)
        if measured is None:
            notes.append(f'{key} not compared: the cells differ')
            continue
        entries.append((wanted[0].physics, wanted[0].info.unit, key if len(pair) == 1 else key[:-3], *measured))
    largest = {}
    for physics, unit, _, difference, size, _ in entries:
        largest[physics, unit] = max(largest.get((physics, unit), 0.0), size, difference)
    items = []
    for physics, unit, name, difference, size, aligned in entries:
        if max(size, difference) <= _QUIET_FIELD * largest[physics, unit]:   # 0 <= 0: a field of zeros
            continue
        if physics in modes_of:
            mode_items.append((aligned / size if size else math.inf, name, None, None))
        else:
            items.append((difference / size if size else math.inf, name, None, None))
    if mode_items:
        worst = _worst(mode_items, 'fields')
        modes.append(f"mode shapes differ by at most {worst['largest']:.1e} ({worst['where']}) up to a factor; not "
                     'judged: modes of the same eigenvalue mix freely')
    return _worst(items, 'fields')


def _weights(record):
    """The area of each value of a field record: triangle-mesh nodes, or cells."""
    if record.triangulation is not None:
        nodes, triangles, _ = record.triangulation
        corners = np.asarray(nodes, dtype=np.float64)[np.asarray(triangles)]
        if record.active_triangles is not None:
            corners, triangles = corners[record.active_triangles], np.asarray(triangles)[record.active_triangles]
        first, second = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        area = 0.5 * np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
        return np.bincount(np.asarray(triangles).ravel(), np.repeat(area / 3.0, 3), minlength=len(nodes))
    return np.outer(np.diff(np.asarray(record.x_edges, dtype=np.float64)),
                    np.diff(np.asarray(record.y_edges, dtype=np.float64)))


def _values(records):
    parts = [np.asarray(record.values if record.triangulation is None else record.triangulation[2], dtype=np.float64)
             for record in records]
    return parts[0] if len(parts) == 1 else parts[0] + 1j * parts[1]


def _field_l2(found, wanted):
    """(L2 of the difference, L2 of the reference, L2 of the difference after the best factor), None on other cells."""
    first, second = found[0], wanted[0]
    if (first.triangulation is None) != (second.triangulation is None):
        return None
    places = ((first.x_edges, second.x_edges), (first.y_edges, second.y_edges)) if second.triangulation is None else (
        (first.triangulation[0], second.triangulation[0]), (first.triangulation[1], second.triangulation[1]))
    if any(np.shape(mine) != np.shape(other) or not np.allclose(mine, other, rtol=1e-9, atol=0.0)
           for mine, other in places):
        return None
    values, targets, weights = _values(found), _values(wanted), np.abs(_weights(second))
    finite = np.isfinite(targets)
    if not np.array_equal(finite, np.isfinite(values)):
        return math.inf, float(np.sqrt(np.sum(weights[finite] * np.abs(targets[finite]) ** 2))), math.inf
    values, targets, weights = values[finite], targets[finite], weights[finite]
    size = float(np.sum(weights * np.abs(targets) ** 2))
    own = float(np.sum(weights * np.abs(values) ** 2))
    factor = np.sum(weights * np.conj(values) * targets) / own if own else 0.0
    return (float(np.sqrt(np.sum(weights * np.abs(values - targets) ** 2))), math.sqrt(size),
            float(np.sqrt(np.sum(weights * np.abs(factor * values - targets) ** 2))))
