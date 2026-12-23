"""Drawing of a photonic circuit for the browser: the boxes of the components with their ports, automatic placement, and
the plain data static/circuit.js draws. One unit of the drawing is one CSS pixel at 100 %; y points down.

A component's x, y is the upper left corner of its box. The ports lie on the sides the catalogue names, a port's dx, dy
from that corner. An external port is a tag with its own x, y, the end of the line that joins it to its port. No size or
position rule is repeated in the browser. The catalogue is read once per process."""
import functools
import math

GRID = 10                           # positions are multiples of it
BOX_WIDTH, LEAST_HEIGHT = 120, 60
PORT_PITCH = 20
TAG_DISTANCE = 50                   # external port tag from its port
COLUMN_GAP, ROW_GAP = 90, 50        # automatic placement; the row gap holds the component's name
SIDES = {'left': (-1, 0), 'right': (1, 0), 'top': (0, -1), 'bottom': (0, 1)}      # outward directions


@functools.lru_cache(maxsize=1)
def component_catalogue() -> dict:
    """api.photonic_circuits.photonic_component_catalogue, read once; treat it as read only."""
    from ..api.photonic_circuits import photonic_component_catalogue
    return photonic_component_catalogue()


@functools.lru_cache(maxsize=1)
def component_types() -> dict:
    """{type name: catalogue entry}."""
    return {entry['name']: entry for entry in component_catalogue()['components']}


def snapped(value) -> float:
    return GRID * float(round(value / GRID))


def split_reference(reference) -> tuple:
    """(instance, port) of '<instance>.<port>'."""
    instance, _, port = str(reference).partition('.')
    return instance, port


# ---- boxes ----
def box_of(ports) -> dict:
    """{'w', 'h', 'ports'}: the box of a port list [{'side', ...}], each port with its dx, dy added."""
    sides = {side: [port for port in ports if port['side'] == side] for side in SIDES}
    rows = max(len(sides['left']), len(sides['right']))
    width = max(BOX_WIDTH, PORT_PITCH * (max(len(sides['top']), len(sides['bottom'])) + 1))
    height = max(LEAST_HEIGHT, PORT_PITCH * (rows + 1))
    placed = []
    for port in ports:
        row = sides[port['side']]
        along = PORT_PITCH * (row.index(port) - 0.5 * (len(row) - 1))
        dx = {'left': 0.0, 'right': width}.get(port['side'], 0.5 * width + along)
        dy = {'top': 0.0, 'bottom': height}.get(port['side'], 0.5 * height + along)
        placed.append({**port, 'dx': dx, 'dy': dy})
    return {'w': width, 'h': height, 'ports': placed}


def port_lists(circuit, known) -> dict:
    """{instance: [port]} of a circuit; known: the 'ports' of check_circuit. A port that only a connection or an
    external port names (an unknown component type, a file that cannot be read) is added with 'missing': True, so that
    every line of the circuit can be drawn, selected and deleted."""
    lists = {}
    for item in circuit.instances:
        ports = known.get(item.name)
        if ports is None:
            ports = component_types().get(item.type, {'ports': ()})['ports']
        lists[item.name] = [dict(port) for port in ports]
    named = [end for connection in circuit.connections for end in (connection.first, connection.second)]
    for reference in named + [port.port for port in circuit.external_ports]:
        instance, name = split_reference(reference)
        ports = lists.get(instance)
        if ports is None or any(port['name'] == name for port in ports):
            continue
        ports.append({'name': name, 'label': name or '?', 'side': 'left' if len(ports) % 2 == 0 else 'right',
                      'kind': 'optical', 'direction': 'both', 'tip': 'This component has no such port.',
                      'missing': True})
    return lists


def boxes(circuit, known) -> dict:
    """{instance: box_of its ports}."""
    return {name: box_of(ports) for name, ports in port_lists(circuit, known).items()}


def drawing(circuit, known) -> dict:
    """{'instances', 'connections', 'external_ports'}: what the browser draws."""
    sized, places = boxes(circuit, known), {}
    joined = {end for connection in circuit.connections for end in (connection.first, connection.second)}
    marked = {port.port for port in circuit.external_ports}
    instances = []
    for item in circuit.instances:
        box, entry = sized[item.name], component_types().get(item.type)
        ports = []
        for port in box['ports']:
            reference = f"{item.name}.{port['name']}"
            places[reference] = port
            ports.append({**port, 'reference': reference, 'used': reference in joined or reference in marked})
        instances.append({'name': item.name, 'type': item.type, 'label': entry['label'] if entry else item.type,
                          'known': entry is not None, 'x': item.x, 'y': item.y, 'w': box['w'], 'h': box['h'],
                          'ports': ports})
    connections = []
    for connection in circuit.connections:
        ends = [places.get(end) for end in (connection.first, connection.second)]
        connections.append({'first': connection.first, 'second': connection.second, 'drawable': None not in ends,
                            'kind': 'electrical' if any(end and end['kind'] == 'electrical' for end in ends)
                            else 'optical'})
    return {'instances': instances, 'connections': connections,
            'external_ports': [{'name': port.name, 'port': port.port, 'x': port.x, 'y': port.y,
                                'side': places[port.port]['side'] if port.port in places else 'left'}
                               for port in circuit.external_ports]}


# ---- placement ----
def tag_place(circuit, sized, reference) -> tuple:
    """(x, y) of the tag of an external port beside its port, (0, 0) for a port that does not exist."""
    instance, name = split_reference(reference)
    item = next((item for item in circuit.instances if item.name == instance), None)
    port = None if item is None else next((port for port in sized[instance]['ports'] if port['name'] == name), None)
    if port is None:
        return 0.0, 0.0
    right, down = SIDES[port['side']]
    return snapped(item.x + port['dx'] + TAG_DISTANCE * right), snapped(item.y + port['dy'] + TAG_DISTANCE * down)


def free_place(circuit, sized, x, y, height) -> tuple:
    """(x, y) near a wanted corner where a box of this height covers no other: downwards from there."""
    x, y = snapped(x), snapped(y)
    while any(abs(item.x - x) < BOX_WIDTH + GRID and y < item.y + sized[item.name]['h'] + GRID
              and item.y < y + height + GRID for item in circuit.instances):
        y += 2 * GRID
    return x, y


def needs_arranging(circuit) -> bool:
    """True for a file without positions: several components, all at one place."""
    return len(circuit.instances) > 1 and len({(item.x, item.y) for item in circuit.instances}) == 1


def arrange(circuit, known):
    """Place every component and external port: columns from left to right along the light, each component beside what
    feeds it. Loops are cut at the component reached first."""
    sized = boxes(circuit, known)
    sides = {f"{name}.{port['name']}": port['side'] for name, box in sized.items() for port in box['ports']}
    feeds = {item.name: [] for item in circuit.instances}               # component -> the ones left of it
    for connection in circuit.connections:
        first, second = split_reference(connection.first)[0], split_reference(connection.second)[0]
        if first == second or first not in feeds or second not in feeds:
            continue
        if sides[connection.first] == 'right' or sides[connection.second] == 'left':
            feeds[second].append(first)
        else:
            feeds[first].append(second)
    order, column = {name: index for index, name in enumerate(feeds)}, {}
    while len(column) < len(feeds):
        waiting = [name for name in feeds if name not in column]
        name = min(waiting, key=lambda name: (sum(source not in column for source in feeds[name]), order[name]))
        column[name] = max((column[source] + 1 for source in feeds[name] if source in column), default=0)
    for name in feeds:                                                  # a source stands next to what it feeds first
        fed = [column[other] for other in feeds if name in feeds[other]]
        if not feeds[name] and fed:
            column[name] = max(0, min(fed) - 1)
    items = {item.name: item for item in circuit.instances}
    for number in range(max(column.values(), default=-1) + 1):
        members = [name for name in feeds if column[name] == number]

        def height_of_sources(name):
            placed = [items[source].y + 0.5 * sized[source]['h'] for source in feeds[name] if column[source] < number]
            return sum(placed) / len(placed) if placed else math.inf

        members.sort(key=lambda name: (height_of_sources(name), order[name]))
        lowest = 0.0
        for name in members:
            wanted = height_of_sources(name) - 0.5 * sized[name]['h']
            items[name].x = float(number * (BOX_WIDTH + COLUMN_GAP))
            items[name].y = snapped(max(lowest, wanted)) if math.isfinite(wanted) else snapped(lowest)
            lowest = items[name].y + sized[name]['h'] + ROW_GAP
    place_tags(circuit, sized)


def place_tags(circuit, sized, only_unplaced=False):
    """Put the external port tags beside their ports; only_unplaced: those at (0, 0), as in a file without places."""
    for port in circuit.external_ports:
        if not only_unplaced or port.x == port.y == 0.0:
            port.x, port.y = tag_place(circuit, sized, port.port)
