"""check_layout: the design-rule check of a layout file or a layout cell in memory (model.layout_rules, CPU only)."""
import json
import os
from pathlib import Path

from ..io.fab_import import read_layout
from ..io.layout_tools import read_shapes
from ..model.fab_layout import Layout
from ..model.layout_rules import check_rules, layout_rules


def check_layout(layout, rules, unit=None, cell=None, tolerance=None, slack=None) -> dict:
    """CPU-only design-rule check of a layout on its exact outlines. layout: a fab file or a list of them (.gds, .dxf,
    .svg, .gbr / .ger; layers named as by import_layout, 'layer/datatype' for GDS; cell references flattened, touching
    and overlapping shapes of a layer united), a gdsfactory / kfactory / klayout.db cell, or a model.fab_layout Layout.
    rules: a list of dicts {rule, layer, minimum, other}, or a JSON file with such a list, SI units. rule: 'width',
    'gap' (between shapes, and notches and holes), 'separation' (of layer from other), 'enclosure' (of layer by other),
    'area' [m^2], 'angle' [deg]; exact meaning: model.layout_rules.RULES. unit, cell, tolerance: how files are read, as
    in import_layout. slack [m]: a length passes down to minimum - slack (default 1e-12: equal to minimum passes; about
    1.5 grid steps also let slanted and curved outlines pass whose points were rounded to the grid).
    Returns {passed, n_violations, slack, rules: [{rule, layer, other, minimum, unit, passed, n_violations, smallest}],
    violations: [{index, rule, layer, other, minimum, measured, unit, kind, points, box}] (one per place, by rule,
    smallest first), unchecked_layers, notes (what the reader left out)}. ValueError for a wrong rule, a layer without
    shapes or a file that cannot be read. It does not replace the check with the foundry's own rule deck."""
    rules = read_rules(rules) if isinstance(rules, (str, os.PathLike)) else layout_rules(rules)
    if isinstance(layout, (str, os.PathLike, list, tuple)):
        layout, _ = read_layout(layout, unit=unit, cell=cell, tolerance=tolerance)
    elif unit is not None or tolerance is not None or (cell is not None and isinstance(layout, Layout)):
        raise ValueError('check_layout: unit, cell and tolerance say how files are read (cell also picks the top cell '
                         'of a klayout Layout): leave them out')
    else:
        layout = read_shapes(layout, cell)
    result = check_rules(layout, rules, slack=slack)
    return {**result, 'notes': list(layout.notes)}


def read_rules(path) -> list:
    """LayoutRules of a JSON file; ValueError naming the file for a wrong one."""
    try:
        return layout_rules(json.loads(Path(path).read_text(encoding='utf-8')))
    except ValueError as exc:   # a JSON error is one
        raise ValueError(f'{Path(path).name}: {exc}') from exc
