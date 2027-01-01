"""Examples menu catalog both GUIs share: one entry per <repo>/examples subfolder (a physics area, 2D / 3D / axisymmetric
together); model files read only for title, description, domain and physics types (no load, no validation); thread
safe (the web server's request threads share one catalog). Each entry carries its space (EXAMPLE_SPACES) and its
physics type group, the menu's two levels below the folder. Menu path and title convention: examples/README.md
"Naming" (change both together). examples_menu_tree is the menu as JSON (the browser GUI; the Qt GUI builds the same
tree in MainWindow._populate_examples_menu); above the folders stands the group of first models (START_EXAMPLES)."""
import html
import json
import os
import re
import textwrap
import threading
from dataclasses import dataclass
from pathlib import Path

from ..model.describe_goals import EXAMPLES_DIR, START_EXAMPLES
from ..model.expressions import error_message
from ..model.schema import instance_spaces, type_spaces


def is_example_file(path) -> bool:
    """True for a file inside EXAMPLES_DIR: a recent entry of it reopens as an untitled copy (as the Examples menu
    opens it), so Save never overwrites an example."""
    return Path(path).resolve().is_relative_to(EXAMPLES_DIR.resolve())


def open_start_example(document) -> str:
    """Show the model of a first start and of New window: an untitled copy of the first START_EXAMPLES. The document
    stays as it is (empty) where the package came without the examples folder, and when the file cannot be read: then
    the message for the user is returned, else ''."""
    path = EXAMPLES_DIR / f'{START_EXAMPLES[0]}.json'
    if not path.is_file():
        return ''
    try:
        document.new_from_file(path)
    except (OSError, ValueError, KeyError) as exc:
        return f'Could not open the example {path}: {error_message(exc)}'
    return ''


_RUN_DIR_SUFFIX = '_out'          # CLI default run directory '<model stem>_out' (holds a model.json copy)
MULTIPHYSICS_FOLDER = 'multiphysics'   # listed last, after a separator
MULTIPHYSICS_LABEL = 'Multiphysics'   # an area folder's submenu of its models with several physics types
START_LABEL = 'Start here'         # the submenu above the folders
START_TOOLTIP = 'Typical first models of each area, short and solved in seconds.'
AXISYMMETRIC_LABEL = 'Axisymmetric'
SPHERICAL_LABEL = 'Spherical'
# ExampleModel.space values, in menu order -> submenu tooltip
EXAMPLE_SPACES = {'1D': 'One-dimensional models (a line along x).',
                  '2D': 'Planar and cross-section models (the drawing is a plane of the 3D object).',
                  '3D': 'Three-dimensional models.',
                  AXISYMMETRIC_LABEL: 'Cylinder symmetry: the drawing is the (r, z) half-plane, rotated about its '
                                      'left edge.',
                  SPHERICAL_LABEL: "Spherical grid: the drawing is the (r, theta) half disc (Grid: Spherical in the domain "
                                   "settings), rotated about the polar axis."}
_FOLDER_LABELS = {'acoustics': 'Acoustics', 'em': 'Electromagnetics',
                  'fluid': 'Fluid flow', 'heat': 'Heat transfer', 'magnetic': 'Magnetic fields',
                  'mechanics': 'Solid mechanics', 'multiphysics': 'Multiphysics', 'potential': 'Electric potential',
                  'semiconductor': 'Semiconductor'}
# physics label prefix a folder's single-physics groups drop (the folder label already says it): 'Frequency domain (...)'
_FOLDER_GROUP_PREFIXES = {'em': 'Electromagnetic Waves, '}
# Markdown lines that start a block other than a paragraph: they end the summary (examples/README.md "Descriptions")
_BLOCK_START = re.compile(r'\s*(#|[-*+] |\d+[.)] |\||>|```|~~~)')
# inline Markdown markers markdown_plain_text drops
_MARKDOWN_LINK = re.compile(r'!?\[([^\]]*)\]\([^)]*\)')
_MARKDOWN_EMPHASIS = re.compile(r'(\*\*|__|\*|`)(?=\S)(.+?)(?<=\S)\1')


def markdown_plain_text(text):
    """Plain text of inline Markdown (links -> their text; emphasis and code markers dropped): a regex approximation
    for summaries. The Qt GUI's tooltips pass gui.forms.markdown_plain_text (Qt's renderer) instead."""
    text = _MARKDOWN_LINK.sub(r'\1', text)
    return _MARKDOWN_EMPHASIS.sub(r'\2', text)


def model_files(directory=EXAMPLES_DIR) -> list:
    """Sorted *.json files below `directory`, skipping CLI run directories and hidden folders."""
    directory, model_paths = Path(directory), []
    if not directory.is_dir():
        return []
    for folder, subfolder_names, file_names in os.walk(directory):
        subfolder_names[:] = [name for name in subfolder_names if _listed_folder(name)]   # pruned in place
        model_paths.extend(Path(folder) / name for name in file_names if name.endswith('.json'))
    return sorted(model_paths)


def _listed_folder(name):
    """False for CLI run directories and hidden folders."""
    return not (name.endswith(_RUN_DIR_SUFFIX) or name.startswith('.'))


def _model_dimension(domain):
    """ModelSpec.dimensions of a raw JSON domain (absent: the DomainSpec default, 2D), None when it is no object."""
    if domain is None:
        return 2
    if not isinstance(domain, dict):
        return None
    if 'size_y' in domain and domain['size_y'] is None:
        return 1
    return 3 if domain.get('size_z') is not None else 2


def _summary_paragraph(description):
    """The first paragraph of a Markdown description that is plain text (leading headings, lists, tables and code
    skipped): its lines up to a blank line or the start of another block; '' when there is none."""
    for paragraph in re.split(r'\n\s*\n', description):
        lines = []
        for line in paragraph.splitlines():
            if _BLOCK_START.match(line):
                if lines:
                    break
                continue
            lines.append(line)
        if lines:
            return '\n'.join(lines)
    return ''


@dataclass(frozen=True)
class ExampleModel:
    """One listed example; group = its distinct physics type labels joined by ' + ' (one type: less the folder's
    _FOLDER_GROUP_PREFIXES); space = an EXAMPLE_SPACES key."""
    path: Path
    relative_path: str        # POSIX path below the examples directory
    title: str
    group: str
    n_physics_types: int
    space: str
    description: str = ''     # the file's description (stripped)

    def summary_lines(self, plain_text=markdown_plain_text, width=80, max_lines=2) -> list:
        """The description's summary (_summary_paragraph, through `plain_text`) as at most max_lines lines of `width`
        characters, the last cut at a word with ' …' when more text follows."""
        lines = textwrap.wrap(' '.join(plain_text(_summary_paragraph(self.description)).split()), width)
        if len(lines) > max_lines:
            last = lines[max_lines - 1]
            if len(last) + 2 > width:
                cut = last.rfind(' ', 0, width - 1)
                last = last[:cut if cut > 0 else width - 2]
            lines = lines[:max_lines - 1] + [last + ' …']
        return lines

    def summary(self, width=80, max_lines=2) -> str:
        """summary_lines joined by '\\n' (plain text, path not included): the browser menu's tooltip."""
        return '\n'.join(self.summary_lines(width=width, max_lines=max_lines))

    def tooltip(self, plain_text=str, width=80, max_lines=2):
        """Rich-text tooltip (Qt menu): summary_lines, then the relative path in small grey type. The lines are broken
        here, not by Qt (its rich-text tooltips wrap at a width of their own)."""
        lines = self.summary_lines(plain_text, width, max_lines)
        blocks = []
        if lines:
            blocks.append('<p style="white-space: pre;">' + '<br>'.join(html.escape(line) for line in lines) + '</p>')
        blocks.append(f'<p style="color: gray; font-size: small;">{html.escape(self.relative_path)}</p>')
        return ''.join(blocks)


class ExampleCatalog:
    """Model files under `directory`, each header read once per file version (mtime, size); never validated here.
    A lock makes scan safe from several threads."""

    def __init__(self, registry, directory=EXAMPLES_DIR):
        self.registry = registry
        self.directory = Path(directory)
        self._read = {}           # path -> ((mtime_ns, size), ExampleModel or None)
        self._lock = threading.Lock()

    def folders(self):
        """[(folder name, menu label)] of the subfolders holding a model file (run directories left behind do not
        count), by label, the multiphysics folder last; no file is read."""
        if not self.directory.is_dir():
            return []
        names = [entry.name for entry in os.scandir(self.directory)
                 if entry.is_dir() and _listed_folder(entry.name) and model_files(entry.path)]
        labelled = [(name, _FOLDER_LABELS.get(name, name.replace('_', ' ').capitalize())) for name in names]
        return sorted(labelled, key=lambda item: (item[0] == MULTIPHYSICS_FOLDER, item[1].casefold()))

    def scan(self, folder_name):
        """(ExampleModels below one subfolder: single-physics groups first, then by space (EXAMPLE_SPACES order), group
        and title; [(relative path, reason)] of its files found unreadable in this scan, i.e. new or changed since the
        previous one). Raw JSON only, never load_model / validate: on a CPU-only machine validation probes cuDSS /
        gmsh per file and would stall the menu; a model is checked when opened."""
        listed, newly_unreadable = [], []
        with self._lock:
            for path in model_files(self.directory / folder_name):
                example, reason = self._read_cached(path)
                if reason:
                    newly_unreadable.append((self._relative(path), reason))
                if example is not None:
                    listed.append(example)
        space_rank = {space: rank for rank, space in enumerate(EXAMPLE_SPACES)}
        listed.sort(key=lambda example: (example.n_physics_types > 1, space_rank[example.space],
                                         example.n_physics_types, example.group.casefold(), example.title.casefold(),
                                         example.relative_path))
        return listed, newly_unreadable

    def start_examples(self) -> list:
        """ExampleModels of START_EXAMPLES, in its order (the readable files that are there: examples_validate checks
        the names, the scan of its folder names an unreadable file)."""
        with self._lock:
            read = [self._read_cached(self.directory / f'{name}.json', keep_failure=False)[0]
                    for name in START_EXAMPLES]
        return [example for example in read if example is not None]

    def _read_cached(self, path, keep_failure=True):
        """(ExampleModel or None, why the file is unreadable when that is new since the last call that kept it, else
        ''); (None, '') for a file that is gone. Call with the lock held."""
        try:
            file_stat = path.stat()
        except OSError:
            return None, ''
        version = (file_stat.st_mtime_ns, file_stat.st_size)
        previous = self._read.get(path)
        if previous is not None and previous[0] == version:
            return previous[1], ''
        example, reason = self._read_header(path)
        if example is not None or keep_failure:
            self._read[path] = (version, example)
        return example, reason

    def _relative(self, path):
        return path.relative_to(self.directory).as_posix()

    def _physics_label(self, type_name):
        """Registered label of a physics type, else the raw name (the model check on open reports unknown types)."""
        try:
            return self.registry.physics_type(type_name).label
        except (KeyError, ValueError):
            return type_name

    def _model_space(self, domain, physics_list):
        """EXAMPLE_SPACES key of a raw model, None when its domain is no object: 3D / 1D from the domain sizes, else
        Spherical for a spherical (r, theta) grid, else Axisymmetric when every registered physics instance runs only
        axisymmetric (settings over the type defaults, model.schema.instance_spaces: heat 'geometry', the BOR types),
        else 2D."""
        dimension = _model_dimension(domain)
        if dimension is None:
            return None
        if dimension != 2:
            return f'{dimension}D'
        if isinstance(domain, dict) and domain.get('coordinates') == 'spherical':   # schema.COORDINATE_SPACES
            return SPHERICAL_LABEL
        shared = None
        for physics in physics_list:
            if not isinstance(physics, dict):
                continue
            try:
                physics_type = self.registry.physics_type(str(physics.get('type', '')))
            except (KeyError, ValueError):
                continue                  # unknown type: the model check on open reports it
            settings = physics.get('settings')
            values = ({param.name: param.default for param in physics_type.settings}
                      | (settings if isinstance(settings, dict) else {}))
            spaces = set(instance_spaces(physics_type, values) or type_spaces(physics_type)) - {'3d'}
            shared = spaces if shared is None else shared & spaces
        return AXISYMMETRIC_LABEL if shared == {'axisymmetric'} else '2D'

    def _read_header(self, path):
        """(ExampleModel, '') from the raw JSON's title / description / domain / physics types, else (None, reason)."""
        try:
            model_dict = json.loads(path.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError) as exc:     # JSONDecodeError and UnicodeDecodeError are ValueErrors
            return None, error_message(exc)
        if not isinstance(model_dict, dict):
            return None, 'not a model file (the JSON top level is not an object)'
        physics_list = model_dict.get('physics') or []
        type_names = sorted({str(physics.get('type', '')) for physics in physics_list
                             if isinstance(physics, dict) and physics.get('type')})
        group = ' + '.join(self._physics_label(name) for name in type_names)
        prefix = _FOLDER_GROUP_PREFIXES.get(Path(self._relative(path)).parts[0], '')
        if len(type_names) == 1 and prefix and group.startswith(prefix):
            group = group[len(prefix)].upper() + group[len(prefix) + 1:]
        space = self._model_space(model_dict.get('domain'), physics_list)
        if space is None:
            return None, "not a model file ('domain' is not an object)"
        title = str(model_dict.get('title') or '').strip() or path.stem
        description = str(model_dict.get('description') or '').strip()
        return ExampleModel(path, self._relative(path), title, group, len(type_names), space, description), ''


# ---- the menu as JSON (browser GUI): the tree MainWindow._populate_examples_menu builds in Qt ----

def _menu(label, children, tooltip=''):
    return {'kind': 'menu', 'label': label, 'tooltip': tooltip, 'children': children}


def _example_node(example):
    return {'kind': 'example', 'title': example.title, 'file': example.relative_path, 'path': str(example.path),
            'summary': example.summary(),
            'status_tip': f'Open the example {example.relative_path} as an untitled model'}


def _example_spaces(examples):
    """A submenu per space present (EXAMPLE_SPACES order, even a single one), inside it the examples, folded into a
    submenu per physics type group when there are several (MainWindow._add_example_spaces / _add_example_groups)."""
    nodes = []
    for space, tooltip in EXAMPLE_SPACES.items():
        in_space = [example for example in examples if example.space == space]
        if not in_space:
            continue
        several_groups = len({example.group for example in in_space}) > 1
        children, group = [], None
        for example in in_space:
            if several_groups and example.group != group:
                group = example.group
                children.append(_menu(group, []))
            (children[-1]['children'] if several_groups else children).append(_example_node(example))
        nodes.append(_menu(space, children, tooltip))
    return nodes


def example_folder_nodes(catalog, folder_name) -> tuple:
    """(menu nodes of one example folder, [{file, reason}] newly unreadable) as
    MainWindow._populate_example_folder_menu: single-physics spaces, then a separator and a Multiphysics submenu (the
    multiphysics folder: its spaces directly)."""
    examples, newly_unreadable = catalog.scan(folder_name)
    if folder_name == MULTIPHYSICS_FOLDER:
        nodes = _example_spaces(examples)
    else:
        single = [example for example in examples if example.n_physics_types <= 1]
        coupled = [example for example in examples if example.n_physics_types > 1]
        nodes = _example_spaces(single)
        if coupled:
            if single:
                nodes.append({'kind': 'separator'})
            nodes.append(_menu(MULTIPHYSICS_LABEL, _example_spaces(coupled), 'Models coupling several physics types'))
    if not examples:
        nodes.append({'kind': 'placeholder', 'label': '(no examples)',
                      'tooltip': f'Model files (*.json) in {catalog.directory / folder_name} are listed here; they '
                                 'are checked when opened.'})
    return nodes, [{'file': relative, 'reason': reason} for relative, reason in newly_unreadable]


def examples_menu_tree(catalog, folder_name=None) -> dict:
    """{'directory', 'children': menu nodes, 'unreadable': [{file, reason}] newly unreadable since the last scan}.
    Nodes: {'kind': 'menu', label, tooltip, children} / {'kind': 'example', title, file (POSIX path below examples/,
    as web.model_view.example_path takes), path, summary, status_tip} / {'kind': 'separator'} / {'kind':
    'placeholder', label, tooltip}. folder_name: only that folder's nodes (a menu opened lazily), else every folder,
    after the 'Start here' menu ('start': True; its examples stand in their folders too) and a separator."""
    if folder_name is not None:
        if folder_name not in dict(catalog.folders()):
            raise ValueError(f'{folder_name!r} is no example folder of {catalog.directory}')
        children, unreadable = example_folder_nodes(catalog, folder_name)
        return {'directory': str(catalog.directory), 'children': children, 'unreadable': unreadable}
    children, unreadable = [], []
    first = catalog.start_examples()
    if first:
        children += [_menu(START_LABEL, [_example_node(example) for example in first], START_TOOLTIP) | {'start': True},
                     {'kind': 'separator'}]
    folders = catalog.folders()
    for name, label in folders:
        if name == MULTIPHYSICS_FOLDER and children:
            children.append({'kind': 'separator'})
        folder_children, folder_unreadable = example_folder_nodes(catalog, name)
        children.append(_menu(label, folder_children) | {'folder': name})
        unreadable.extend(folder_unreadable)
    if not folders:
        children.append({'kind': 'placeholder', 'label': '(no example folders)',
                         'tooltip': f'Subfolders of {catalog.directory} with model files (*.json) are listed here.'})
    return {'directory': str(catalog.directory), 'children': children, 'unreadable': unreadable}
