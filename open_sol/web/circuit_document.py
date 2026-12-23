"""The one photonic circuit open in this server process (as server.WebApp has one model document): file state, undo /
redo, the edits of the drawing, and its checked state.

The circuit lives on the server, as the model does: a page reload, a second tab and the self-tests see the same circuit,
and undo, file names and checks are Python. `circuit` is never changed in place: an edit works on a copy that replaces
it, so a thread that took it under `lock` (the check, a run, a form) keeps a consistent one without a copy of its own.
Undo steps are the file's JSON objects, small beside anything a run makes.

File names inside a circuit (S-parameter files) start at the circuit file's folder. A circuit without a file has no such
folder: names are stored whole until it is saved, and Save writes the ones below the new folder relative to it (in the
undo steps too)."""
import copy
import json
import math
import os
import re
import threading
from pathlib import Path

from ..app_state.document import MAX_UNDO_STEPS
from . import circuit_drawing as drawing

SUFFIX = '.json'
EXAMPLES = tuple(sorted(Path(__file__).resolve().parent.glob('static/circuit_example_*.json')))
_ARRANGED = 'The file holds no positions, so the components were arranged automatically.'


def stored_file_name(name, old_folder, new_folder) -> str:
    """A file name of a circuit in old_folder ('' without a file) as a circuit in new_folder stores it: relative when
    the file lies below new_folder, else whole. A relative name without a folder stays."""
    if not os.path.isabs(name) and not old_folder:
        return name
    if not os.path.isabs(name) and old_folder == new_folder:            # as the user wrote it, '../data/x.s2p' too
        return name
    full = Path(os.path.normpath(os.path.join(old_folder, name)))
    return full.relative_to(new_folder).as_posix() if new_folder and full.is_relative_to(new_folder) else str(full)


def _with_files_from(data, old_folder, new_folder) -> dict:
    """A circuit's JSON object with its file names stored for new_folder."""
    data = copy.deepcopy(data)
    for item in data['instances']:
        for name in file_parameters(item['type']):
            value = item['parameters'].get(name)
            if isinstance(value, str) and value.strip():
                item['parameters'][name] = stored_file_name(value, old_folder, new_folder)
    return data


def file_parameters(component_type) -> list:
    """Names of the parameters of a component type that hold a file name."""
    entry = drawing.component_types().get(component_type)
    return [] if entry is None else [param['name'] for param in entry['params'] if param['is_file']]


def content_of(data, folder) -> str:
    """What decides checks and results: everything but the places on the drawing, title and description."""
    plain = {key: value for key, value in data.items() if key not in ('title', 'description')}
    for key in ('instances', 'external_ports'):
        plain[key] = [{name: value for name, value in item.items() if name not in ('x', 'y')} for item in data[key]]
    return json.dumps([folder, plain], sort_keys=True)


class CircuitDocument:
    """Take `lock` to read several attributes that must belong together. Methods take it themselves."""

    def __init__(self):
        from ..api.photonic_circuits import CircuitSpec
        self.lock = threading.RLock()
        self.revision = 0                # +1 with every change of the circuit or its file state
        self._undo, self._redo = [], []  # (label, JSON object before / after the step)
        self._checked = None             # (content, report)
        self._replace(CircuitSpec(), None)

    # ---- state ----
    def _replace(self, circuit, path):
        """Another circuit: new, opened."""
        with self.lock:
            self.path = path
            self.folder = os.path.dirname(path) if path else ''
            self._undo.clear()
            self._redo.clear()
            self._show(circuit.to_dict())
            self._saved = self._data

    def _show(self, data):
        """Make a JSON object the current circuit; ValueError when a file could not hold it."""
        from ..api.photonic_circuits import CircuitSpec
        circuit = CircuitSpec.from_dict(data)
        circuit.source_folder = self.folder
        self.content = content_of(data, self.folder)                    # refuses what JSON cannot hold
        self.circuit, self._data = circuit, data
        self.revision += 1

    @property
    def dirty(self) -> bool:
        return self._data != self._saved

    def state(self) -> dict:
        """File and undo state for the page."""
        with self.lock:
            return {'revision': self.revision, 'path': self.path or '', 'dirty': self.dirty,
                    'file_name': os.path.basename(self.path) if self.path else 'Untitled',
                    'title': self.circuit.title,
                    'can_undo': bool(self._undo), 'can_redo': bool(self._redo),
                    'undo_text': self._undo[-1][0] if self._undo else '',
                    'redo_text': self._redo[-1][0] if self._redo else ''}

    def checked(self) -> tuple:
        """(circuit, report): the circuit now and api's check_circuit of it. The report is kept until something but the
        drawing changes; with S-parameter files it is made anew, since they can change on disk (reading them again is
        cheap: photonic_circuit keeps them until they do). Runs outside the lock."""
        from ..api.photonic_circuits import check_circuit
        with self.lock:
            circuit, content, known = self.circuit, self.content, self._checked
        if known is not None and known[0] == content:
            return circuit, known[1]
        report = check_circuit(circuit)
        if not any(file_parameters(item.type) for item in circuit.instances):
            with self.lock:
                self._checked = content, report
        return circuit, report

    # ---- files ----
    def new(self):
        from ..api.photonic_circuits import CircuitSpec
        self._replace(CircuitSpec(), None)

    def open(self, path, untitled=False) -> str:
        """Open a circuit file (untitled: as a copy without a file); returns a note for the user or ''."""
        from ..api.photonic_circuits import check_circuit, load_circuit
        path = os.path.abspath(path)
        circuit, note = load_circuit(path), ''
        if drawing.needs_arranging(circuit):
            drawing.arrange(circuit, check_circuit(circuit)['ports'])
            note = _ARRANGED
        elif any(port.x == port.y == 0.0 for port in circuit.external_ports):
            drawing.place_tags(circuit, drawing.boxes(circuit, check_circuit(circuit)['ports']), only_unplaced=True)
        self._replace(circuit, None if untitled else path)
        return note

    def open_example(self, file):
        """Open a copy of a packaged example by its file name."""
        example = next((path for path in EXAMPLES if path.name == file), None)
        if example is None:
            raise ValueError(f'there is no example circuit {file!r}')
        self.open(example, untitled=True)

    def save(self, path=None) -> str:
        """Write the circuit to its file or to `path` ('.json' added to a name without suffix); returns the path."""
        from ..api.photonic_circuits import save_circuit
        with self.lock:
            target = self.path
            if path is not None:
                target = os.path.abspath(path)
                target += '' if os.path.splitext(target)[1] else SUFFIX
            if target is None:
                raise ValueError('The circuit has no file yet: choose a name for it.')
            folder = os.path.dirname(target)
            data = _with_files_from(self._data, self.folder, folder)
            save_circuit(data, target)
            for steps in (self._undo, self._redo):
                steps[:] = [(label, _with_files_from(step, self.folder, folder)) for label, step in steps]
            self.path, self.folder = target, folder
            self._show(data)
            self._saved = self._data
            return target

    # ---- edits ----
    def edit(self, label, change):
        """change(circuit) on a copy, as one undo step named `label`. Returns False when the circuit stayed the same
        (no step), else what change returned, True for None. An exception leaves everything as it was."""
        with self.lock:
            trial = self.circuit.copy()
            result, before = change(trial), self._data
            data = trial.to_dict()
            if data == before:
                return False
            self._show(data)
            self._undo.append((label, before))
            del self._undo[:-MAX_UNDO_STEPS]
            self._redo.clear()
            return True if result is None else result

    def undo(self) -> str:
        return self._step(self._undo, self._redo, 'undo')

    def redo(self) -> str:
        return self._step(self._redo, self._undo, 'redo')

    def _step(self, steps, others, what) -> str:
        with self.lock:
            if not steps:
                raise ValueError(f'There is nothing to {what}.')
            label, data = steps.pop()
            others.append((label, self._data))
            self._show(data)
            return label

    # ---- edits of the drawing ----
    def add(self, component_type, x, y) -> str:
        """Place a new component near (x, y), clear of the others; returns its name."""
        from ..api.photonic_circuits import InstanceSpec
        entry = drawing.component_types().get(component_type)
        if entry is None:
            raise ValueError(f'there is no component {component_type!r}')
        x, y = _place(x, y)

        def change(circuit):
            sized = drawing.boxes(circuit, self._known_ports())
            place = drawing.free_place(circuit, sized, x, y, drawing.box_of(entry['ports'])['h'])
            circuit.instances.append(InstanceSpec(_free_name(circuit, component_type), component_type, {}, *place))
            return circuit.instances[-1].name
        return self.edit(f'Add {entry["label"]}', change)

    def _known_ports(self) -> dict:
        """The ports of the last check, enough for the size of a box."""
        return self._checked[1]['ports'] if self._checked is not None else {}

    def duplicate(self, names) -> list:
        """Copy components with the connections between them; returns the new names."""
        from ..api.photonic_circuits import ConnectionSpec

        def change(circuit):
            new = {}
            for name in names:
                item = copy.deepcopy(circuit.instance(name))
                item.name = new[name] = _free_name(circuit, re.sub(r'_\d+$', '', name))
                item.x, item.y = item.x + 4 * drawing.GRID, item.y + 4 * drawing.GRID
                circuit.instances.append(item)
            for name in new.values():                                   # a receiver keeps the pattern copied with it
                item = circuit.instance(name)
                for param in _instance_parameters(item.type):
                    item.parameters.update({param: new[item.parameters[param]]}
                                           if item.parameters.get(param) in new else {})
            for connection in list(circuit.connections):
                ends = [drawing.split_reference(end) for end in (connection.first, connection.second)]
                if all(instance in new for instance, _ in ends):
                    circuit.connections.append(ConnectionSpec(*(f'{new[instance]}.{port}' for instance, port in ends)))
            return list(new.values())
        return self.edit('Duplicate', change)

    def move(self, instances, external_ports):
        """New corners {name: [x, y]} of components and external port tags."""
        places = [{name: _place(*place) for name, place in group.items()} for group in (instances, external_ports)]

        def change(circuit):
            for items, moved in zip((circuit.instances, circuit.external_ports), places):
                unknown = set(moved).difference(item.name for item in items)
                if unknown:
                    raise ValueError(f'{", ".join(sorted(unknown))}: no longer in the circuit')
                for item in items:
                    if item.name in moved:
                        item.x, item.y = moved[item.name]
        return self.edit('Move', change)

    def connect(self, first, second):
        """Join two ports; one that was an external port no longer is. ValueError with the reason if they do not fit."""
        from ..api.photonic_circuits import ConnectionSpec

        def change(circuit):
            circuit.external_ports = [port for port in circuit.external_ports if port.port not in (first, second)]
            circuit.connections.append(ConnectionSpec(first, second))
            _refuse_error_at(circuit, ('connections', len(circuit.connections) - 1))
        return self.edit('Connect', change)

    def expose(self, reference) -> str:
        """Make a free port an external port of the circuit; returns its name."""
        from ..api.photonic_circuits import ExternalPortSpec

        def change(circuit):
            taken = {item.name for item in (*circuit.instances, *circuit.external_ports)}
            name = next(name for number in range(1, len(taken) + 2) if (name := f'port_{number}') not in taken)
            place = drawing.tag_place(circuit, drawing.boxes(circuit, self._known_ports()), reference)
            circuit.external_ports.append(ExternalPortSpec(name, reference, *place))
            _refuse_error_at(circuit, ('external_ports', name))
            return name
        return self.edit('Add external port', change)

    def remove(self, instances, connections, external_ports):
        """Delete components (with what hangs on them), connections [[first, second]] and external ports [name]."""
        pairs = {frozenset(pair) for pair in connections}

        def change(circuit):
            for name in instances:
                circuit.remove_instance(name)
            circuit.connections = [item for item in circuit.connections
                                   if frozenset((item.first, item.second)) not in pairs]
            circuit.external_ports = [port for port in circuit.external_ports if port.name not in external_ports]
        return self.edit('Delete', change)

    def arrange(self):
        """Place everything automatically."""
        known = self.checked()[1]['ports']
        return self.edit('Arrange', lambda circuit: drawing.arrange(circuit, known))


def _place(x, y) -> tuple:
    """Two finite numbers from a request, on the grid."""
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
           for value in (x, y)):
        raise ValueError(f'a place is two numbers, got {x!r}, {y!r}')
    return drawing.snapped(x), drawing.snapped(y)


def _free_name(circuit, stem) -> str:
    """circuit.free_name that is no name of an external port either."""
    name, taken = circuit.free_name(stem), {port.name for port in circuit.external_ports}
    return name if name not in taken else _free_name(circuit, f'{stem}_part')


def _instance_parameters(component_type) -> list:
    """Names of the parameters of a component type that name another component."""
    entry = drawing.component_types().get(component_type)
    return [] if entry is None else [param['name'] for param in entry['params'] if param['instance_type']]


def _refuse_error_at(circuit, path):
    """ValueError with the first error check_circuit reports at this path."""
    from ..api.photonic_circuits import check_circuit
    for issue in check_circuit(circuit)['issues']:
        if issue['level'] == 'error' and tuple(issue['path']) == path:
            raise ValueError(issue['message'])
