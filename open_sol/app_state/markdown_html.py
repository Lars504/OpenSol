"""Markdown -> safe HTML for the browser GUI's model texts (the model description), as gui.forms.set_markdown reads them:
the source is HTML-escaped before any tag is added (model text cannot inject HTML), single newlines are line breaks, a
lone '~' stays a tilde ('~0.3 %' = about; only '~~text~~' strikes through), links only for http(s) / mailto. Covers
headings, paragraphs, bullet / numbered lists, fenced code, pipe tables, code spans, bold, italic and links."""
import html
import re

_CODE_SPAN = re.compile(r'(`+)(.*?)\1')
_LINK = re.compile(r'\[([^\]]+)\]\(([^)\s]+)\)')
_BOLD = (re.compile(r'\*\*([^*]+?)\*\*'), re.compile(r'__([^_]+?)__'))
_ITALIC = (re.compile(r'(^|[^*\w])\*([^*\s][^*]*?)\*(?!\w)'), re.compile(r'(^|[^_\w])_([^_\s][^_]*?)_(?!\w)'))
_STRIKE = re.compile(r'~~([^~]+?)~~')
_HEADING = re.compile(r'^(#{1,6})\s+(.*)$')
_TABLE_RULE = re.compile(r'^\s*\|?\s*:?-{2,}')
_BULLET = re.compile(r'^\s*[-*+]\s+(.*)$')
_NUMBERED = re.compile(r'^\s*\d+[.)]\s+(.*)$')
_SAFE_URL = re.compile(r'^(https?:|mailto:)', re.IGNORECASE)


def _inline(escaped) -> str:
    """Inline Markdown over escaped text: code spans first (kept verbatim), then links, bold, italic, ~~strike~~."""
    codes = []

    def keep_code(match):
        codes.append(match.group(2))
        return f'\x00{len(codes) - 1}\x00'
    text = _CODE_SPAN.sub(keep_code, escaped)

    def link(match):
        label, url = match.group(1), match.group(2)
        if not _SAFE_URL.match(html.unescape(url)):
            return match.group(0)
        return f'<a href="{url}" target="_blank" rel="noopener noreferrer">{label}</a>'
    text = _LINK.sub(link, text)
    for pattern in _BOLD:
        text = pattern.sub(r'<strong>\1</strong>', text)
    for pattern in _ITALIC:
        text = pattern.sub(r'\1<em>\2</em>', text)
    text = _STRIKE.sub(r'<del>\1</del>', text)
    return re.sub('\x00(\\d+)\x00', lambda match: f'<code>{codes[int(match.group(1))]}</code>', text)


def _cells(line):
    return [cell.strip() for cell in line.strip().removeprefix('|').removesuffix('|').split('|')]


def markdown_html(text) -> str:
    """Safe HTML of Markdown text ('' for empty text)."""
    lines = html.escape(str(text or ''), quote=True).split('\n')
    out, paragraph = [], []

    def flush():
        if paragraph:
            out.append('<p>' + '<br>'.join(_inline(line) for line in paragraph) + '</p>')
            paragraph.clear()
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            flush()
        elif stripped.startswith('```'):
            flush()
            code = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith('```'):
                code.append(lines[index])
                index += 1
            out.append('<pre><code>' + '\n'.join(code) + '</code></pre>')
        elif _HEADING.match(stripped):
            flush()
            hashes, title = _HEADING.match(stripped).groups()
            level = min(len(hashes) + 1, 4)
            out.append(f'<h{level}>{_inline(title)}</h{level}>')
        elif stripped.startswith('|') and index + 1 < len(lines) and _TABLE_RULE.match(lines[index + 1]):
            flush()
            head = _cells(stripped)
            rows = []
            index += 2
            while index < len(lines) and lines[index].strip().startswith('|'):
                rows.append(_cells(lines[index]))
                index += 1
            index -= 1
            out.append('<table><thead><tr>' + ''.join(f'<th>{_inline(cell)}</th>' for cell in head)
                       + '</tr></thead><tbody>'
                       + ''.join('<tr>' + ''.join(f'<td>{_inline(cell)}</td>' for cell in row) + '</tr>'
                                 for row in rows) + '</tbody></table>')
        elif _BULLET.match(line) or _NUMBERED.match(line):
            flush()
            pattern, tag = (_BULLET, 'ul') if _BULLET.match(line) else (_NUMBERED, 'ol')
            items = []
            while index < len(lines):
                match = pattern.match(lines[index])
                if match:
                    items.append(match.group(1))
                elif lines[index].strip() and items and re.match(r'^\s{2,}', lines[index]):
                    items[-1] += ' ' + lines[index].strip()
                else:
                    break
                index += 1
            index -= 1
            out.append(f'<{tag}>' + ''.join(f'<li>{_inline(item)}</li>' for item in items) + f'</{tag}>')
        else:
            paragraph.append(stripped)
        index += 1
    flush()
    return ''.join(out)
