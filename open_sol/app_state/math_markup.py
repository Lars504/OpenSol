r"""Equations of the solve flow (core.solve_method teaching fields) from the TeX subset its module docstring defines
to MathML Core (`tex_to_mathml`: the browser renders it natively, no script library) and to one readable Unicode
text (`tex_to_plain`: the Qt solve flow and tooltips, 'ρc ∂T/∂t = ∇·(k∇T) + Q'). Exactly that subset: any other
command or character raises ValueError naming the token, its position and the equation (fail loudly; the
solve_flow_teaching selftest parses every equation the solve flows name). Every text is escaped. Both are cached by
the equation string (a chart renders the same few dozen equations again on every redraw). Pure Python, Qt-free.

Layout rules of the subset: lines are separated by `\\`; `&` marks the alignment points of a line, the cells
alternating right / left aligned (TeX's aligned); without `&` the lines are centred. `\\` and `&` belong to the top
level only (not inside braces or \left .. \right)."""
import html
import re
from functools import lru_cache

# ---- the subset -----------------------------------------------------------------------------------------------------
_GREEK_LOWER = {
    'alpha': 'α', 'beta': 'β', 'gamma': 'γ', 'delta': 'δ', 'epsilon': 'ϵ', 'varepsilon': 'ε', 'zeta': 'ζ',
    'eta': 'η', 'theta': 'θ', 'vartheta': 'ϑ', 'iota': 'ι', 'kappa': 'κ', 'lambda': 'λ', 'mu': 'μ', 'nu': 'ν',
    'xi': 'ξ', 'pi': 'π',
    'rho': 'ρ', 'sigma': 'σ', 'tau': 'τ', 'upsilon': 'υ', 'phi': 'ϕ', 'varphi': 'φ', 'chi': 'χ', 'psi': 'ψ',
    'omega': 'ω'}
_GREEK_UPPER = {'Gamma': 'Γ', 'Delta': 'Δ', 'Theta': 'Θ', 'Lambda': 'Λ', 'Xi': 'Ξ', 'Pi': 'Π', 'Sigma': 'Σ',
                'Phi': 'Φ', 'Psi': 'Ψ', 'Omega': 'Ω'}
# command -> (character, kind): kind 'ord' (an ordinary symbol, <mi>), 'bin' / 'rel' / 'punct' (<mo>), 'large'
# (a big operator taking limits)
_SYMBOLS = {
    'partial': ('∂', 'ord'), 'nabla': ('∇', 'ord'), 'infty': ('∞', 'ord'),
    'cdot': ('⋅', 'bin'), 'times': ('×', 'bin'), 'pm': ('±', 'bin'), 'mp': ('∓', 'bin'),
    'approx': ('≈', 'rel'), 'neq': ('≠', 'rel'), 'le': ('≤', 'rel'), 'ge': ('≥', 'rel'), 'll': ('≪', 'rel'),
    'gg': ('≫', 'rel'), 'to': ('→', 'rel'), 'leftarrow': ('←', 'rel'), 'Rightarrow': ('⇒', 'rel'),
    'in': ('∈', 'rel'), 'propto': ('∝', 'rel'),
    'cdots': ('⋯', 'punct'), 'ldots': ('…', 'punct'),
    'sum': ('∑', 'large'), 'prod': ('∏', 'large'), 'int': ('∫', 'large'), 'oint': ('∮', 'large')}
_SPACES = {'quad': 1.0, 'qquad': 2.0, ',': 0.1667, ';': 0.2778}
_ACCENTS = {   # command -> (MathML accent character, combining character of the plain text)
    'hat': ('^', '̂'), 'tilde': ('~', '̃'), 'bar': ('¯', '̄'), 'dot': ('˙', '̇'),
    'ddot': ('¨', '̈'), 'vec': ('→', '⃗')}
_STYLES = {'mathbf': 'bold', 'mathrm': 'normal', 'mathcal': 'cal'}
_CHAR_OPS = {'+': 'bin', '-': 'bin', '=': 'rel', '<': 'rel', '>': 'rel', '(': 'open', '[': 'open', ')': 'close',
             ']': 'close', '|': 'ord_op', ',': 'punct', '.': 'punct', '/': 'ord_op', '!': 'close'}
_FENCES = ('(', ')', '[', ']', '|', '.')
_MINUS = '−'
_RIGHT = re.compile(r'\\right(?![A-Za-z])')
# \mathcal letters (Unicode mathematical script; the gaps of that block are in Letterlike Symbols)
_CAL_GAPS = {'B': 'ℬ', 'E': 'ℰ', 'F': 'ℱ', 'H': 'ℋ', 'I': 'ℐ', 'L': 'ℒ', 'M': 'ℳ', 'R': 'ℛ'}


def _cal(letter) -> str:
    if letter in _CAL_GAPS:
        return _CAL_GAPS[letter]
    if 'A' <= letter <= 'Z':
        return chr(0x1D49C + ord(letter) - ord('A'))
    raise ValueError(f"\\mathcal takes capital letters only, got '{letter}'")


# ---- parser: equation -> lines of cells of nodes -------------------------------------------------------------------
# nodes: ('ident', text, style) ('num', text, style) ('op', char, kind) ('text', text) ('frac', row, row)
# ('sqrt', row) ('accent', command, row) ('scripts', node, sub row | None, sup row | None) ('group', row)
# ('fence', open, row, close) ('space', em); style '' (italic letters), 'normal', 'bold', 'cal'

class _Parser:
    def __init__(self, tex):
        self.tex = tex
        self.pos = 0

    def fail(self, what, at=None):
        at = self.pos if at is None else at
        raise ValueError(f'equation {self.tex!r}: {what} at position {at} (app_state.math_markup renders only the '
                         'TeX subset of the core.solve_method docstring)')

    def skip_space(self):
        while self.pos < len(self.tex) and self.tex[self.pos].isspace():
            self.pos += 1

    def peek(self):
        self.skip_space()
        return self.tex[self.pos] if self.pos < len(self.tex) else ''

    def command(self) -> str:
        """The command name after a backslash at pos (pos moves past it)."""
        start = self.pos
        self.pos += 1
        if self.pos >= len(self.tex):
            self.fail("a lone '\\'", start)
        if self.tex[self.pos].isalpha():
            end = self.pos
            while end < len(self.tex) and self.tex[end].isalpha():
                end += 1
            name, self.pos = self.tex[self.pos:end], end
        else:
            name = self.tex[self.pos]
            self.pos += 1
        return name

    def document(self) -> tuple:
        lines, cells, row = [], [], []
        while True:
            row += self.row(top=True)
            char = self.peek()
            if char == '':
                cells.append(row)
                lines.append(cells)
                return tuple(tuple(tuple(cell) for cell in line) for line in lines)
            if char == '&':
                self.pos += 1
                cells.append(row)
                row = []
            elif char == '\\' and self.tex.startswith('\\\\', self.pos):
                self.pos += 2
                cells.append(row)
                lines.append(cells)
                cells, row = [], []
            else:
                self.fail(f"unexpected '{char}'")

    def row(self, style='', top=False, until=None) -> list:
        """Nodes up to the end, a closing brace, `\\right` (until='right') or, at the top level, `&` / `\\\\`."""
        nodes = []
        while True:
            char = self.peek()
            if char == '':
                if until is not None:
                    self.fail("missing '}'" if until == '}' else "\\left without \\right")
                return nodes
            if char == '}':
                if until != '}':
                    self.fail("unbalanced '}'")
                return nodes
            if char == '&' or (char == '\\' and self.tex.startswith('\\\\', self.pos)):
                if not top:
                    self.fail(f"'{'&' if char == '&' else chr(92) * 2}' inside a group (only at the top level)")
                return nodes
            if char == '\\' and _RIGHT.match(self.tex, self.pos):
                if until != 'right':
                    self.fail('\\right without \\left')
                return nodes
            if char in '^_':
                self.pos += 1
                self.attach(nodes, char, self.argument(style, script=True))
            elif char == "'":
                self.pos += 1
                self.attach(nodes, '^', [('op', '′', 'prime')])
            else:
                nodes += self.atom(style)

    def attach(self, nodes, which, arg):
        if not nodes:
            base = ('group', ())
        else:
            base = nodes.pop()
        if base[0] == 'scripts':
            _, inner, sub, sup = base
            if which == '_' and sub is None:
                nodes.append(('scripts', inner, tuple(arg), sup))
                return
            if which == '^' and (sup is None or all(node == ('op', '′', 'prime') for node in sup)):
                nodes.append(('scripts', inner, sub, tuple(sup or ()) + tuple(arg)))
                return
            self.fail(f"double {'subscript' if which == '_' else 'superscript'}")
        nodes.append(('scripts', base, tuple(arg) if which == '_' else None, tuple(arg) if which == '^' else None))

    def argument(self, style, script=False) -> list:
        """A braced group, else one character or one symbol command (a script or a one-token argument)."""
        char = self.peek()
        if char == '{':
            self.pos += 1
            nodes = self.row(style, until='}')
            self.pos += 1
            return nodes
        if char == '':
            self.fail('missing argument')
        if char == '\\':
            start = self.pos
            name = self.command()
            if name in _GREEK_LOWER or name in _GREEK_UPPER or name in _SYMBOLS:
                self.pos = start
                return self.atom(style)
            self.fail(f"'\\{name}' as an argument needs braces", start)
        if char in '}^_&':
            self.fail(f"missing argument before '{char}'")
        return self.atom(style, single=True)

    def text_argument(self) -> str:
        if self.peek() != '{':
            self.fail('\\text needs a braced argument')
        start = self.pos + 1
        end = start
        while end < len(self.tex) and self.tex[end] not in '{}\\':
            end += 1
        if end >= len(self.tex) or self.tex[end] != '}':
            self.fail("\\text may hold plain text only (no '{', '\\', or a missing '}')", end)
        if any(ord(char) < 32 for char in self.tex[start:end]):
            self.fail('control character in \\text', start)
        self.pos = end + 1
        return self.tex[start:end]

    def fence(self) -> str:
        char = self.peek()
        if char not in _FENCES or char == '':
            self.fail(f"\\left / \\right takes one of {' '.join(_FENCES)}, got '{char}'")
        self.pos += 1
        return '' if char == '.' else char

    def atom(self, style, single=False) -> list:
        char = self.peek()
        start = self.pos
        if char == '{':
            self.pos += 1
            nodes = self.row(style, until='}')
            self.pos += 1
            return [('group', tuple(nodes))]
        if char == '\\':
            name = self.command()
            if name in _GREEK_LOWER:
                return [('ident', _GREEK_LOWER[name], 'bold' if style == 'bold' else '')]
            if name in _GREEK_UPPER:
                return [('ident', _GREEK_UPPER[name], 'bold' if style == 'bold' else 'normal')]
            if name in _SYMBOLS:
                symbol, kind = _SYMBOLS[name]
                return [('ident', symbol, 'normal') if kind == 'ord' else ('op', symbol, kind)]
            if name in _SPACES:
                return [('space', _SPACES[name])]
            if name == 'frac':
                return [('frac', tuple(self.argument(style)), tuple(self.argument(style)))]
            if name == 'sqrt':
                return [('sqrt', tuple(self.argument(style)))]
            if name in _ACCENTS:
                return [('accent', name, tuple(self.argument(style)))]
            if name in _STYLES:
                if self.peek() != '{':
                    self.fail(f'\\{name} needs a braced argument')
                self.pos += 1
                nodes = self.row(_STYLES[name], until='}')
                self.pos += 1
                return [('group', tuple(nodes))]
            if name == 'text':
                return [('text', self.text_argument())]
            if name == 'left':
                opening = self.fence()
                nodes = self.row(style, until='right')
                self.command()   # \right
                return [('fence', opening, tuple(nodes), self.fence())]
            if name == 'right':
                self.fail('\\right without \\left', start)
            self.fail(f"unknown command '\\{name}'", start)
        if char.isascii() and char.isalpha():
            if style in ('normal', 'bold') and not single:   # an upright word: one identifier
                end = self.pos
                while end < len(self.tex) and self.tex[end].isascii() and self.tex[end].isalpha():
                    end += 1
                word, self.pos = self.tex[self.pos:end], end
                return [('ident', word, style)]
            self.pos += 1
            if style == 'cal':
                return [('ident', _cal(char), 'normal')]
            return [('ident', char, style)]
        if char.isascii() and char.isdigit():
            end = self.pos + 1
            if not single:
                while end < len(self.tex) and (self.tex[end].isdigit() or (
                        self.tex[end] == '.' and end + 1 < len(self.tex) and self.tex[end + 1].isdigit())):
                    end += 1
            number, self.pos = self.tex[self.pos:end], end
            return [('num', number, 'bold' if style == 'bold' else '')]
        if char in _CHAR_OPS:
            self.pos += 1
            return [('op', _MINUS if char == '-' else char, _CHAR_OPS[char])]
        self.fail(f"unsupported character '{char}'")


@lru_cache(maxsize=8192)
def _parse(tex) -> tuple:
    if not isinstance(tex, str):
        raise ValueError(f'equation must be a text, got {tex!r}')
    if not tex.strip():
        raise ValueError('empty equation')
    return _Parser(tex).document()


def check(tex) -> None:
    """ValueError when tex is not in the subset (the message names the token, its position and the equation)."""
    _parse(tex)


# ---- MathML ---------------------------------------------------------------------------------------------------------
_E = html.escape


def _mo(char, attrs=''):
    return f'<mo{attrs}>{_E(char)}</mo>'


def _mathml_row(nodes, display, cell_start=False) -> str:
    out = []
    previous = None   # kind of the previous node: a + or − after nothing, an operator or an opening is a sign
    for index, node in enumerate(nodes):
        out.append(_mathml_node(node, display, previous, cell_start and index == 0))
        previous = node[2] if node[0] == 'op' else 'atom'
    return ''.join(out)


def _wrap(nodes, display) -> str:
    """One MathML element of a row (an <mrow> unless it is one node)."""
    if len(nodes) == 1 and nodes[0][0] not in ('space',):
        return _mathml_node(nodes[0], display, None, False)
    return f'<mrow>{_mathml_row(nodes, display)}</mrow>'


def _style_attrs(style) -> str:
    if style == 'bold':
        return ' mathvariant="normal" style="font-weight:bold"'
    if style == 'normal':
        return ' mathvariant="normal"'
    return ''


def _mathml_node(node, display, previous, cell_start) -> str:
    kind = node[0]
    if kind == 'ident':
        text, style = node[1], node[2]
        if style == 'bold' and len(text) == 1 and not text.isascii():   # a bold Greek letter stays italic
            return f'<mi style="font-weight:bold">{_E(text)}</mi>'
        return f'<mi{_style_attrs(style)}>{_E(text)}</mi>'
    if kind == 'num':
        bold = ' style="font-weight:bold"' if node[2] == 'bold' else ''
        return f'<mn{bold}>{_E(node[1])}</mn>'
    if kind == 'op':
        char, op_kind = node[1], node[2]
        if op_kind in ('open', 'close', 'ord_op'):
            return _mo(char, ' stretchy="false"' + (' lspace="0" rspace="0"' if char in '/|' else ''))
        if op_kind == 'bin' and char in ('+', _MINUS, '±', '∓') and previous in (None, 'bin', 'rel', 'open',
                                                                                 'punct', 'large'):
            return _mo(char, ' form="infix"' if cell_start else ' form="prefix"')
        if cell_start and op_kind in ('bin', 'rel'):   # '&=': spaced as after a left-hand side
            return _mo(char, ' form="infix"')
        if op_kind == 'large':
            return _mo(char, ' largeop="true"' if display else '')
        if op_kind == 'prime':
            return _mo(char, ' lspace="0" rspace="0"')
        return _mo(char)
    if kind == 'text':   # edge spaces kept (an <mtext> trims them): no-break spaces
        text = node[1]
        stripped = text.strip(' ')
        if stripped != text:
            start = text.index(stripped[0]) if stripped else len(text)
            text = '\u00a0' * start + stripped + '\u00a0' * (len(text) - start - len(stripped))
        return f'<mtext>{_E(text)}</mtext>'
    if kind == 'frac':
        return f'<mfrac>{_wrap(node[1], display)}{_wrap(node[2], display)}</mfrac>'
    if kind == 'sqrt':
        return f'<msqrt>{_mathml_row(node[1], display)}</msqrt>'
    if kind == 'accent':
        accent = _ACCENTS[node[1]][0]
        return (f'<mover accent="true">{_wrap(node[2], display)}'
                f'<mo stretchy="false">{_E(accent)}</mo></mover>')
    if kind == 'group':
        if len(node[1]) == 1:
            return _mathml_node(node[1][0], display, previous, cell_start)
        return f'<mrow>{_mathml_row(node[1], display)}</mrow>'
    if kind == 'fence':
        opening = _mo(node[1], ' fence="true" stretchy="true" symmetric="true"') if node[1] else ''
        closing = _mo(node[3], ' fence="true" stretchy="true" symmetric="true"') if node[3] else ''
        return f'<mrow>{opening}{_mathml_row(node[2], display)}{closing}</mrow>'
    if kind == 'space':
        return f'<mspace width="{node[1]:g}em"/>'
    if kind == 'scripts':
        base, sub, sup = node[1], node[2], node[3]
        limits = display and base[0] == 'op' and base[2] == 'large' and base[1] in '∑∏'
        base_ml = _mathml_node(base, display, previous, cell_start)
        sub_ml = _wrap(sub, display) if sub is not None else ''
        sup_ml = _wrap(sup, display) if sup is not None else ''
        if sub is not None and sup is not None:
            tag = 'munderover' if limits else 'msubsup'
            return f'<{tag}>{base_ml}{sub_ml}{sup_ml}</{tag}>'
        if sub is not None:
            tag = 'munder' if limits else 'msub'
            return f'<{tag}>{base_ml}{sub_ml}</{tag}>'
        tag = 'mover' if limits else 'msup'
        return f'<{tag}>{base_ml}{sup_ml}</{tag}>'
    raise AssertionError(f'math_markup: unknown node {node!r}')


@lru_cache(maxsize=4096)
def tex_to_mathml(tex, display=True) -> str:
    """The equation as MathML Core (display: display style, a block); ValueError naming the offending token. One
    <math> element, but for lines aligned at '&': a grid <span class="math-aligned"> of one <math> per cell, the cells
    alternating right / left aligned (Chromium lays out <mtd> content from the left whatever its text-align)."""
    lines = _parse(tex)
    style = ' displaystyle="true"' if display else ''
    if not any(len(line) > 1 for line in lines):
        if len(lines) == 1:
            # no <mrow>: an mrow of text and one operator is an 'embellished operator' in MathML Core, laid
            # out without the operator's spaces ('needs≤free')
            body = _mathml_row(lines[0][0], display)
        else:   # centred lines
            body = ('<mtable style="border-spacing:0 0.35em">'
                    + ''.join(f'<mtr><mtd style="padding:0">{_mathml_row(line[0], display)}</mtd></mtr>'
                              for line in lines) + '</mtable>')
        return f'<math display="{"block" if display else "inline"}"{style}>{body}</math>'
    width = max(len(line) for line in lines)
    cells = []
    for line in lines:
        for column in range(width):
            nodes = line[column] if column < len(line) else ()
            align = 'right' if column % 2 == 0 else 'left'
            pad = ';padding-left:1.5em' if column % 2 == 0 and column else ''
            cells.append(f'<span style="text-align:{align}{pad}"><math{style}>'
                         f'{_mathml_row(nodes, display, cell_start=column > 0)}</math></span>')
    grid = 'grid' if display else 'inline-grid'
    return (f'<span class="math-aligned" style="display:{grid};grid-template-columns:repeat({width},auto);'
            f'justify-content:center;align-items:baseline;row-gap:0.4em">{"".join(cells)}</span>')


# ---- plain Unicode text ---------------------------------------------------------------------------------------------
_SUPERSCRIPTS = dict(zip('0123456789+-−=()niTHabcdefghjklmoprstuvwxyz′*',
                         '⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾ⁿⁱᵀᴴᵃᵇᶜᵈᵉᶠᵍʰʲᵏˡᵐᵒᵖʳˢᵗᵘᵛʷˣʸᶻ′*'))
_SUBSCRIPTS = dict(zip('0123456789+-−=()aeoxhklmnpstijruvβγρφχ',
                       '₀₁₂₃₄₅₆₇₈₉₊₋₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜᵢⱼᵣᵤᵥᵦᵧᵨᵩᵪ'))
_SPACED = ('bin', 'rel')


def _plain_row(nodes, tight=False) -> str:
    """Nodes as text: spaced relations and binary operators (none for a sign or a product dot; tight: none at all,
    a script), a space after a big operator with its limits."""
    out = []
    previous = None
    for node in nodes:
        text = _plain_node(node)
        large = node[0] == 'scripts' and node[1][0] == 'op' and node[1][2] == 'large'
        if node[0] == 'op' and node[2] in _SPACED:
            sign = node[2] == 'bin' and previous in (None, 'bin', 'rel', 'open', 'punct', 'large')
            out.append(text if tight or sign or text == '·' else f' {text} ')
        elif node[0] == 'op' and node[2] == 'punct' and node[1] == ',':
            out.append(',' if tight else ', ')
        else:
            out.append(text + (' ' if large and not tight else ''))
        previous = 'large' if large else node[2] if node[0] == 'op' else 'atom'
    return ''.join(out).replace('  ', ' ')


def _simple(nodes) -> bool:
    """A row that reads as one symbol (no brackets needed around it in a fraction or script)."""
    if len(nodes) != 1:
        return len(nodes) == 0
    node = nodes[0]
    if node[0] in ('ident', 'num', 'sqrt', 'fence', 'accent'):
        return True
    if node[0] == 'scripts':
        return _simple((node[1],))
    if node[0] == 'group':
        return _simple(node[1])
    return False


def _juxtaposed(nodes) -> bool:
    """A row of symbols written side by side ('∂T', 'Δt'): reads as one factor without brackets."""
    return all(node[0] in ('ident', 'num', 'sqrt', 'accent', 'fence')
               or (node[0] == 'scripts' and _juxtaposed((node[1],)))
               or (node[0] == 'group' and _juxtaposed(node[1])) for node in nodes)


def _bracketed(nodes) -> str:
    text = _plain_row(nodes).strip()
    return text if _simple(nodes) or _juxtaposed(nodes) else f'({text})'


def _script(nodes, table, mark) -> str:
    text = _plain_row(nodes, tight=True).strip()
    if text and all(char in table for char in text):
        return ''.join(table[char] for char in text)
    if text.replace('_', '').isalnum() and (len(text) == 1 or _simple(nodes) or text.isalpha()):
        return mark + text
    return f'{mark}({text})'


def _plain_node(node) -> str:
    kind = node[0]
    if kind in ('ident', 'num', 'text'):
        return node[1]
    if kind == 'op':
        return '·' if node[1] == '⋅' else node[1]
    if kind == 'frac':
        return f'{_bracketed(node[1])}/{_bracketed(node[2])}'
    if kind == 'sqrt':
        return f'√{_bracketed(node[1])}'
    if kind == 'accent':
        text = _plain_row(node[2]).strip()
        return text + _ACCENTS[node[1]][1] if text else ''
    if kind == 'group':
        return _plain_row(node[1])
    if kind == 'fence':
        return f'{node[1]}{_plain_row(node[2]).strip()}{node[3]}'
    if kind == 'space':
        return '  ' if node[1] >= 1.0 else ' '
    if kind == 'scripts':
        base = _plain_node(node[1])
        if node[1][0] in ('frac', 'group') and not _simple((node[1],)):
            base = f'({base.strip()})'
        sub = _script(node[2], _SUBSCRIPTS, '_') if node[2] is not None else ''
        sup = _script(node[3], _SUPERSCRIPTS, '^') if node[3] is not None else ''
        return base + sub + sup
    raise AssertionError(f'math_markup: unknown node {node!r}')


@lru_cache(maxsize=4096)
def tex_to_plain(tex) -> str:
    """The equation as readable Unicode text, one line per equation line ('\\n' between them; alignment dropped)."""
    lines = _parse(tex)
    return '\n'.join(' '.join(_plain_row(cell).strip() for cell in line if cell).replace('  ', ' ').strip()
                     for line in lines)
