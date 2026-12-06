"""Writing the self-contained web pages (mode_player.html, field_viewer.html): `render_page` splices page_common.js (the
JavaScript both pages share) and the page data into a page template; `write_page` writes the page in one step;
`common_script` is page_common.js's text for other users (the web GUI serves its video recorder as /static/video.js)."""
import json
from pathlib import Path

COMMON_FILE = 'page_common.js'
COMMON_MARKER = '/*__PAGE_COMMON__*/'
_HERE = Path(__file__).resolve().parent


def render_page(template_file, data_marker, data):
    """The text of the page viz/<template_file> with page_common.js at COMMON_MARKER and data at data_marker (JSON,
    '<' escaped so it cannot close or comment out its script element); each marker must stand in the template exactly
    once."""
    template = (_HERE / template_file).read_text(encoding='utf-8')
    common = common_script()
    for marker in (COMMON_MARKER, data_marker):
        if template.count(marker) != 1:
            raise RuntimeError(f'{template_file} holds {marker} {template.count(marker)} times, not once')
    if '</script' in common.lower() or data_marker in common:
        raise RuntimeError(f'{COMMON_FILE} holds a closing script tag or {data_marker}')
    # every '<' as < (only JSON strings hold one): no '</script' and no '<!--' (script-data escape states)
    text = json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    # the shared code first: the data (titles, labels) may hold any text, the marker too
    return template.replace(COMMON_MARKER, common, 1).replace(data_marker, text, 1)


def common_script() -> str:
    """The text of page_common.js (read per call: an edited file shows without a restart)."""
    return (_HERE / COMMON_FILE).read_text(encoding='utf-8')


def write_page(path, text) -> str:
    """Write a page's text to path (.html added unless it ends in .html / .htm) through a .partial file, so no reader
    sees half a page; returns the path."""
    path = Path(path)
    if path.suffix.lower() not in ('.html', '.htm'):
        path = path.with_suffix('.html')
    partial = path.with_name(path.name + '.partial')
    partial.write_text(text, encoding='utf-8')
    partial.replace(path)
    return str(path)
