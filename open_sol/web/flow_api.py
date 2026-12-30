"""Solve flow routes of the browser GUI (gui.solve_flow_view's window): the chart of app_state.flow_view as SVG (box
texts elided here by a character-count estimate, the full texts in each box's <title>) and the details HTML of the
clicked step or of the totals. Measured values only while the last build / run is of the current model
(flow_view.measured_inputs).

  GET  /api/flow[?key=<step key>]  {svg, details, selected, keys, intro, css, story}: the chart, the details of `key`
                                   (the totals when absent or no longer a step) and the reading path
                                   (app_state.flow_story.story: numbered cards with MathML equations and SVG
                                   diagrams, cached with the chart)
  GET  /api/flow/running           {keys, cards, text}: the boxes at work in the running job and their cards
                                   (flow_story.running_boxes / running_view of app.run_status's flow_stage; nothing
                                   while the worker is idle). The page maps the known stages itself (story.running)
                                   and asks here only for a stage made at run time ('Mesh level 2')
  GET  /api/flow/details?key=      {details, selected}: the details of a step of the current chart ('' : the totals)
  GET  /api/flow/picture.svg      the chart as saved (no selection, PICTURE_MARGIN around the items)
  POST /api/flow/picture {path, png?}  writes the chart: a .svg path gets picture.svg, a .png path the PNG bytes the
                                   page rendered from picture.svg (png: base64, 'data:image/png;base64,' allowed)
                                   -> {path}
  POST /api/flow/times {path}      writes the measured times of the last run of this model (model.flow_times.times_file)
                                   to a .json (every detail) or .csv (one row per box and phase) file -> {path}
  POST /api/flow/measure           measures this computer once for the time estimates (model.time_estimate.
                                   measure_computer on the worker, about 10 s; refused while a job runs) -> {}
The reply of /api/flow also holds `offer` {text, button} (flow_times_view.measure_offer) or null, and `times`: whether
there are measured times to save. Buttons in the details HTML carry data-flow-action (flow.js wires them).
"""
import base64
import html
import os
import re
import threading

from ..app_state.flow_times_view import measure_offer
from ..app_state.flow_story import DETAILS_HINT, running_boxes, running_view, story
from ..app_state.flow_view import (BAR_TRACK_RGBA, BORDER_COLOR, BOX_RADIUS, CHART_BACKGROUND, CHART_VARIABLES,
                                   DETAILS_CSS, INTRO, LOOP_COLOR, PADDING, PICTURE_MARGIN,
                                   SCENE_MARGIN, SELECTED_COLOR, SUBTEXT_COLOR, TAG_COLOR, TAG_POINTS, TEXT_COLOR,
                                   TEXT_POINTS, TITLE_POINTS, box_bars, chart_palette_css, document_flow, flow_layout,
                                   measured_inputs, step_html)
from ..model.flow_times import times_file
from ..model.schema import solver_backend
from ..model.time_estimate import measure_computer, profile_state

PX_PER_POINT = 96.0 / 72.0
# average glyph width / font size of the box fonts (eliding by character count: the server has no font metrics)
_TAG_EM, _TITLE_EM, _TEXT_EM = 0.72, 0.6, 0.56
_ASCENT_EM = 0.92              # title ascent / font size (first baseline, as QFontMetricsF.ascent)
_LINE_EM = 1.17                # text line spacing / font size (QFontMetricsF.lineSpacing)
_FONT_FAMILY = 'system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif'
_PNG_MAGIC = b'\x89PNG\r\n\x1a\n'
_MAX_PNG_BYTES = 48 * 1024 ** 2


def register(app):
    app.flow_cache = {}                  # the last chart: {inputs, flow, layout, svg, note}
    app.flow_lock = threading.Lock()     # one chart computation at a time (taken before doc_lock)
    app.route('GET', '/api/flow', lambda app_, req: _get_flow(app_, req), exact=True)
    app.route('GET', '/api/flow/details', lambda app_, req: _get_details(app_, req), exact=True)
    app.route('GET', '/api/flow/running', lambda app_, req: _get_running(app_), exact=True)
    app.route('GET', '/api/flow/picture.svg',
              lambda app_, req: ('image/svg+xml', _picture_svg(app_), {'Cache-Control': 'no-store'}), exact=True)
    app.route('POST', '/api/flow/picture', lambda app_, req: _post_picture(app_, req), exact=True)
    app.route('POST', '/api/flow/times', lambda app_, req: _post_times(app_, req), exact=True)
    app.route('POST', '/api/flow/measure', lambda app_, req: _post_measure(app_), exact=True)
    if 'flow.js' not in app.static_scripts:
        app.static_scripts.append('flow.js')


def _chart(app) -> dict:
    """The cached chart of the current document and results, recomputed when either changed (under doc_lock)."""
    with app.flow_lock, app.doc_lock:
        document, bridge = app.document, app.results_bridge()   # a replaced model's run measures nothing here
        results = (bridge.results_spec, bridge.last_build_summary, bridge.last_study_summary, app.pump.failed_run)
        inputs = (app.document_generation, document.revision, document.estimate_inputs_version,
                  tuple(id(item) for item in results))
        cache = app.flow_cache
        if cache.get('inputs') != inputs:
            build_record, study_summary, note = measured_inputs(document, *results[:3], failed_run=results[3])
            flow = document_flow(document, build_record, study_summary)
            layout = flow_layout(flow, document.spec)
            cache.clear()
            cache.update(inputs=inputs, flow=flow, layout=layout, svg=flow_svg(layout, SCENE_MARGIN, themed=True),
                         note=note, story=story(flow, note),
                         offer=measure_offer(flow, profile_state(solver_backend(document.spec))),
                         choices={step.key for step in flow.steps if step.kind == 'solver'
                                  and _has_choice(document.registry, step.key.rsplit(':', 1)[1])})
        return dict(cache)


def _details(chart, key) -> tuple:
    """(details HTML, selected key or None) of key in chart; without a box the hint (the page shows the run list
    as cards and the totals as the reading path's last section, not here: flow_view.overview_html is Qt's)."""
    flow = chart['flow']
    if key and any(box.key == key for box in chart['layout'].boxes):
        button = _compare_button(key) if key in chart['choices'] else ''
        return button + step_html(flow, flow.step(key)), key
    return DETAILS_HINT, None


def _has_choice(registry, role) -> bool:
    """Whether a solver job can be done in more than one way: several solver types of its role, or one with a choice
    (which of them fit this model is judged by the comparison itself)."""
    types = [solver_type for solver_type in registry.solver_types() if role in solver_type.roles]
    return len(types) > 1 or any(param.kind == 'choice' for solver_type in types for param in solver_type.params)


def _compare_button(key) -> str:
    """Hidden until the page finds window.openMethodCompare (static/method_compare.js)."""
    return (f'<div class="flow-actions"><button data-flow-action="compare" data-key="{html.escape(key)}" hidden '
            'title="Run this job with each method that fits this model and list their times and memory.">Compare '
            'methods…</button></div>')


def _get_flow(app, req):
    chart = _chart(app)
    details, selected = _details(chart, (req.query or {}).get('key'))
    return {'svg': chart['svg'], 'details': details, 'selected': selected,
            'keys': [box.key for box in chart['layout'].boxes], 'intro': INTRO,
            'css': scoped_css(DETAILS_CSS) + '\n' + scoped_css(DETAILS_CSS, '.flow-story .totals') + '\n'
                   + scoped_css(DETAILS_CSS, '.flow-story .where') + '\n'
                   + chart_palette_css('.flow-chart'),
            'story': chart['story'], 'offer': chart['offer'], 'times': chart['flow'].run is not None}


def _get_running(app):
    """The boxes of the cached chart at work now (none while the worker is idle)."""
    if not app.pump.busy:
        return {'keys': [], 'cards': [], 'text': ''}
    with app.doc_lock:
        stage = dict(app.run_status.snapshot()['flow_stage'])
    chart = _chart(app)
    return running_view(chart['story'], *running_boxes(chart['flow'], stage['phase'], stage['stage']))


def _get_details(app, req):
    details, selected = _details(_chart(app), (req.query or {}).get('key'))
    return {'details': details, 'selected': selected}


def _picture_svg(app) -> bytes:
    return flow_svg(_chart(app)['layout'], PICTURE_MARGIN).encode('utf-8')


def _post_picture(app, req):
    body = req.json if isinstance(req.json, dict) else {}
    path = body.get('path')
    if not isinstance(path, str) or not path:
        raise ValueError("expected {'path': picture file (.svg or .png), 'png': base64 PNG for a .png file}")
    path = os.path.abspath(os.path.expanduser(path))
    suffix = os.path.splitext(path)[1].lower()
    if suffix == '.svg':
        data = _picture_svg(app)
    elif suffix == '.png':
        encoded = body.get('png')
        if not isinstance(encoded, str) or not encoded:
            raise ValueError('a .png picture needs the PNG the page rendered (png: base64)')
        data = base64.b64decode(encoded.split(',', 1)[1] if encoded.startswith('data:') else encoded, validate=True)
        if not data.startswith(_PNG_MAGIC) or len(data) > _MAX_PNG_BYTES:
            raise ValueError('png is not a PNG image (or larger than 48 MiB)')
    else:
        raise ValueError(f'save the solve flow picture as .png or .svg, not {suffix or "a file without suffix"}')
    with open(path, 'wb') as handle:
        handle.write(data)
    return {'path': path}


def _post_times(app, req):
    path = (req.json if isinstance(req.json, dict) else {}).get('path')
    if not isinstance(path, str) or not path:
        raise ValueError("expected {'path': file for the times (.json or .csv)}")
    path = os.path.abspath(os.path.expanduser(path))
    text = times_file(_chart(app)['flow'], os.path.splitext(path)[1].lower())
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        handle.write(text)
    return {'path': path}


def _post_measure(app):
    with app.doc_lock:
        if app.pump.busy:
            raise ValueError('a model is being built or computed: measure this computer when it is done, the run would '
                             'be slowed down and the measurement would be wrong')
        backend = solver_backend(app.document.spec)
    app.worker_call(measure_computer, backend, timeout=300.0, needs_session=False)
    with app.doc_lock:
        app.document.time_profile_changed()
    return {}


# ---- SVG ----
def scoped_css(css, scope='.flow-details') -> str:
    """css with every selector inside scope (the details pane of the page)."""
    def scoped(match):
        selectors = ', '.join(f'{scope} {selector.strip()}' for selector in match.group(1).split(','))
        return f'{selectors} {{'
    return re.sub(r'([^{}]+)\{', scoped, css)


def elide(text, width, font_px, em) -> str:
    """text cut with '…' to about width px at font_px (em: average glyph width / font size)."""
    if not text:
        return ''
    fits = int(width / (em * font_px)) if width > 0 else 0
    if len(text) <= fits:
        return text
    return text[:max(fits - 1, 0)].rstrip() + '…'


def _number(value) -> str:
    return f'{value:.2f}'.rstrip('0').rstrip('.')


def _points(points) -> str:
    return ' '.join(f'{_number(x)},{_number(y)}' for x, y in points)


def _plain(color) -> str:
    return color


def _themed(color) -> str:
    """A chart colour as the page's theme variable (flow_view.CHART_VARIABLES; other colours, e.g. mesh colours,
    unchanged)."""
    name = CHART_VARIABLES.get(color)
    return f'var({name})' if name else color


def _text(x, y, text, size_points, color, weight='normal', extra=''):
    return (f'<text x="{_number(x)}" y="{_number(y)}" font-size="{_number(size_points * PX_PER_POINT)}" '
            f'font-weight="{weight}" fill="{color}"{extra}>{html.escape(text)}</text>')


def flow_svg(layout, margin, themed=False) -> str:
    """The chart as a standalone SVG, margin px around the items (themed False: white background, light boxes, as
    the saved picture and the Qt window; True: every chart colour a CSS variable of the page, chart_palette_css, so it
    follows the theme); each box is <g class="flow-box" data-key> with a <title> (its full texts); class 'sel' on it
    draws the selected border."""
    paint = _themed if themed else _plain
    bounds = layout.bounds.adjusted(margin)
    track = ('var(--fc-track)' if themed else
             'rgba({},{},{},{:.3f})'.format(*BAR_TRACK_RGBA[:3], BAR_TRACK_RGBA[3] / 255.0))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{_number(bounds.x)} {_number(bounds.y)} '
             f'{_number(bounds.width)} {_number(bounds.height)}" width="{_number(bounds.width)}" '
             f'height="{_number(bounds.height)}" font-family="{_FONT_FAMILY}">',
             f'<style>.flow-box {{ cursor: pointer; }} .flow-box.sel > .frame {{ stroke: {paint(SELECTED_COLOR)}; '
             'stroke-width: 3; }</style>',
             f'<rect x="{_number(bounds.x)}" y="{_number(bounds.y)}" width="{_number(bounds.width)}" '
             f'height="{_number(bounds.height)}" fill="{paint(CHART_BACKGROUND)}"/>']
    for curve in layout.arrows:
        parts.append(_curve_svg(curve, paint))
    for bracket in layout.brackets:
        parts.append(_bracket_svg(bracket, paint))
    for index, box in enumerate(layout.boxes):
        parts.append(_box_svg(box, track, f'flow-clip-{index}', paint))
    for curve in layout.links:   # over the boxes (Qt z order)
        parts.append(_curve_svg(curve, paint))
    parts.append('</svg>')
    return ''.join(parts)


def _curve_svg(curve, paint) -> str:
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = curve.points
    color = paint(curve.color)
    dash = ' stroke-dasharray="5 3"' if curve.dashed else ''
    out = (f'<path d="M{_number(x0)} {_number(y0)} C{_number(x1)} {_number(y1)} {_number(x2)} {_number(y2)} '
           f'{_number(x3)} {_number(y3)}" fill="none" stroke="{color}" stroke-width="{curve.width}"{dash}/>'
           f'<polygon points="{_points(curve.head)}" fill="{color}"/>')
    if curve.label:
        x, y = curve.label_anchor
        out += _text(x, y, curve.label, TEXT_POINTS, color,   # outlined in the background: arrows pass behind it
                     extra=f' text-anchor="middle" dominant-baseline="hanging" stroke="{paint(CHART_BACKGROUND)}" '
                           'stroke-width="3" stroke-linejoin="round" paint-order="stroke"')
    return out


def _bracket_svg(bracket, paint) -> str:
    tip = html.escape(f'{bracket.title}: {bracket.text}')
    x, y = bracket.title_anchor
    loop = paint(LOOP_COLOR)
    return (f'<g><title>{tip}</title><polyline points="{_points(bracket.points)}" fill="none" stroke="{loop}" '
            f'stroke-width="1.6"/><polygon points="{_points(bracket.head)}" fill="{loop}"/>'
            + _text(x, y, bracket.title, TEXT_POINTS, loop,
                    extra=f' transform="rotate(90 {_number(x)} {_number(y)})"') + '</g>')


def _box_svg(box, track, clip, paint) -> str:
    rect = box.rect
    left, width = rect.x + PADDING, rect.width - 2.0 * PADDING
    tag_px, title_px, text_px = (points * PX_PER_POINT for points in (TAG_POINTS, TITLE_POINTS, TEXT_POINTS))
    tag_width = len(box.tag) * _TAG_EM * tag_px
    baseline = rect.y + PADDING - 2.0 + _ASCENT_EM * title_px
    tooltip = '\n\n'.join(part for part in box.tooltip if part)
    parts = [f'<g class="flow-box" data-key="{html.escape(box.key)}"><title>{html.escape(tooltip)}</title>',
             f'<clipPath id="{clip}"><rect x="{_number(rect.x + 1)}" y="{_number(rect.y + 1)}" '
             f'width="{_number(rect.width - 2)}" height="{_number(rect.height - 2)}"/></clipPath>',
             f'<rect class="frame" x="{_number(rect.x)}" y="{_number(rect.y)}" width="{_number(rect.width)}" '
             f'height="{_number(rect.height)}" rx="{BOX_RADIUS}" fill="{paint(box.fill)}" '
             f'stroke="{paint(box.border or BORDER_COLOR)}" stroke-width="1.3"/>',
             f'<g clip-path="url(#{clip})">',
             _text(rect.right - PADDING, baseline, box.tag, TAG_POINTS, paint(TAG_COLOR), '600',
                   ' text-anchor="end" letter-spacing="0.08em"'),
             _text(left, baseline, elide(box.title, width - tag_width - 8.0, title_px, _TITLE_EM), TITLE_POINTS,
                   paint(TEXT_COLOR), '600')]
    for text, color in ((box.subtitle, SUBTEXT_COLOR), (box.estimate, SUBTEXT_COLOR),
                        (box.measured, box.measured_color)):
        baseline += _LINE_EM * text_px + 1.0
        if text:
            parts.append(_text(left, baseline, elide(text, width, text_px, _TEXT_EM), TEXT_POINTS, paint(color)))
    for track_rect, bar, color in box_bars(box):
        for shape, fill in ((track_rect, track), (bar, paint(color))):
            parts.append(f'<rect x="{_number(shape.x)}" y="{_number(shape.y)}" width="{_number(shape.width)}" '
                         f'height="{_number(shape.height)}" fill="{fill}"/>')
    parts.append('</g></g>')
    return ''.join(parts)
