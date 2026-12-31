"""Winding capacitance of 3D coils (features winding_capacitance and winding_capacitance_matrix of
magnetic_fields_ac_3d): the capacitance C = 2 W / V^2 a winding shows at its terminals, W the electric energy at the
terminal voltage V, as a lumped capacitor across them, and the capacitance matrix between the terminals of several
windings. Quasi-static: the voltage falls uniformly along the wire from the start (0) to the end (V) of the winding,
which holds below about the first self-resonance. Host numpy / scipy; the solver places C (solver_ac_fem3d).

Winding: a ring around the coil axis with flat ends, N turns in M layers of equal height, N / M turns each, spread
evenly over the drawn build b and height h (winding_geometry: b = V / mean of the inner and outer lateral areas, exact
for concentric and offset outlines; a layer's area linear in its depth). With rho = 0 .. 1 from the inner to the outer
surface and zeta = 0 .. 1 from the low to the high end along the axis, layer m = 0 .. M - 1 at rho = (m + 1/2) / M
carries (m + zeta) / M of V, every odd layer (m + 1 - zeta) / M when wound back and forth (winding_potential: linear in
rho between the layer centres, constant beyond the first and last).

Inside (inside_capacitance, V = 1): W = the sum over the pairs of neighbouring turns of (1/2) c l dV^2. Same layer: dV =
1 / N, N / M - 1 pairs per layer. Next layer: dV^2 averaged over the height = 4 / (3 M^2) back and forth (dV rises from
0 at the turn-round to 2 / M), 1 / M^2 with every layer started on the same side. c per length of two parallel
insulated round wires in a square arrangement (facing_wire_capacitance): straight flux tubes d theta over +-45 deg
through both enamels ln(D / d) / eps_i, the medium between the wires and an insulation film in series, dC = (eps0
eps_m / 2) d theta / (A - cos theta), integrated in closed form.

Outside (outside_capacitance): div(eps_dc grad u) = 0 in the insulators on the same tetrahedra (Lagrange elements of
the physics' order), u = the turn potential on the drawn winding surface, each connected conducting piece (sigma_dc >
0, impedance conductors, the other windings) one equipotential without net charge (floating) or at 0 (grounded),
natural outer faces.

Mirror planes: the drawn winding must reach every one. A plane through the axis (odd, n x A = 0) maps every turn onto
itself: u even (natural), twice the energy. The plane normal to the axis (even, n x H = 0) is the middle of a winding of
twice the drawn height and turns: the turn potential splits into an even and an odd part (natural / u = 0 on the
plane), whose energies add.

Matrix (outside_matrix, matrix feature): winding k carries u = v_start + (v_end - v_start) w, w its turn potential
above, so the 2 n terminal potentials v fix the field and W = 1/2 v . C v; q = C v are the charges the terminals
deliver. C_ij = int_boundary (shape i) D_n(shape j), shapes 1 - w (start) and w (end) on their own winding, 0 on the
others: one factorisation, two right-hand sides per winding (with a middle plane one more factorisation for the odd
part, which sees v_end - v_start only). The other conductors float (every row sum of C is 0) or are held at 0 (the row
sum is the capacitance to ground). The inside part acts on v_end - v_start: [[1, -1], [-1, 1]] C_inside. The self
capacitance above follows from C: another winding there is one equipotential, start and end joined (charge-free, or at
0 V). Network (place_network): a capacitor -C_ij between every two terminals, the row sum to ground: the matrix
exactly. Branches may be negative (two facing windings of capacitance C0 and linear potentials: C0 / 3 between
corresponding ends, C0 / 6 crosswise, - C0 / 6 across each winding); the whole network stores W >= 0."""
import math
from dataclasses import dataclass, replace

import numpy as np

from ...core.constants import EPS0
from ...fem.dissection import expect_order
from .coils_general3d import patch_labels

# scalars <feature>_<key> and table columns of a winding_capacitance feature
CAPACITANCE_RESULT_KEYS = ('capacitance', 'self_resonance', 'terminal_current_re', 'terminal_current_im',
                           'terminal_resistance', 'terminal_inductance', 'terminal_impedance_abs')
LAYER_ORDERS = ('alternating', 'same_side')
SURROUNDINGS = ('floating', 'grounded')
GROUNDED_TERMINALS = ('start', 'end', 'none')
POSITIVE_TERMINALS = ('start', 'end')
MATRIX_TOLERANCE = 1e-8     # asymmetry, row sum (floating) and negative eigenvalue of a matrix, of its largest entry
_DIFFERENCE = np.array([[1.0, -1.0], [-1.0, 1.0]])   # (v_end - v_start)^2 as a form of (v_start, v_end)
FIT_TOLERANCE = 0.05        # wire pitch below the insulated diameter accepted (then: touching wires)
MAX_LATERAL_TILT = 0.5      # |n . axis| of a facet of the winding's side surface above this: no straight side
EQUIPOTENTIAL_RATIO = 100.0   # |sigma + j omega eps| / (omega eps0) of a conductor below this: hardly an equipotential
_HALF_ANGLE = 0.25 * math.pi   # half opening of the flux tubes between neighbouring wires (square arrangement)
_AXES = 'xyz'


@dataclass(frozen=True)
class WindingLayout:
    """Data-sheet values of a layered winding: layers, layer_order 'alternating' (wound back and forth) / 'same_side'
    (every layer starts at the same end), wire_diameter [m] (bare), insulation_thickness [m] (enamel, one side) and its
    permittivity, layer_insulation [m] (film between layers) and its permittivity; surroundings 'floating' / 'grounded'
    (conductors, cores, other windings) and, grounded, the winding terminal held at their potential ('none': a source
    without a connection to ground, the winding carries no net charge). positive_terminal 'start' / 'end': the end of
    the wire a positive coil current enters, n+ of its X element (read by the matrix network only)."""
    layers: int
    layer_order: str
    wire_diameter: float
    insulation_thickness: float
    insulation_permittivity: float
    layer_insulation: float = 0.0
    layer_insulation_permittivity: float = 1.0
    surroundings: str = 'floating'
    grounded_terminal: str = 'start'
    positive_terminal: str = 'start'

    def check(self, label) -> None:
        """ValueError for an unknown choice or a value out of range."""
        for name, value, choices in (('layer_order', self.layer_order, LAYER_ORDERS),
                                     ('surroundings', self.surroundings, SURROUNDINGS),
                                     ('grounded_terminal', self.grounded_terminal, GROUNDED_TERMINALS),
                                     ('positive_terminal', self.positive_terminal, POSITIVE_TERMINALS)):
            if value not in choices:
                raise ValueError(f'{label}: {name} must be one of {choices}, got {value!r}')
        if int(self.layers) != self.layers or self.layers < 1:
            raise ValueError(f'{label}: layers must be a whole number >= 1, got {self.layers}')
        for name in ('wire_diameter', 'insulation_thickness', 'insulation_permittivity',
                     'layer_insulation_permittivity'):
            if not (math.isfinite(getattr(self, name)) and getattr(self, name) > 0.0):
                raise ValueError(f'{label}: {name} must be finite and > 0, got {getattr(self, name)}')
        if not (math.isfinite(self.layer_insulation) and self.layer_insulation >= 0.0):
            raise ValueError(f'{label}: layer_insulation must be finite and >= 0, got {self.layer_insulation}')

    @property
    def outer_diameter(self) -> float:
        """Diameter of the insulated wire [m]."""
        return self.wire_diameter + 2.0 * self.insulation_thickness


@dataclass(frozen=True, eq=False)
class WindingGeometry:
    """The unfolded winding read from its mesh elements: axis_index, turns (all of them), copies (2 per mirror plane),
    length [m] along the axis, build [m] (mean), inner_area / outer_area [m^2] of its side surfaces; the drawn part:
    low / high [m] along the axis, middle ('' or the window side of the mirror plane normal to the axis) and
    inner_points / outer_points (k, 2), samples of the side surfaces across the axis."""
    axis_index: int
    turns: int
    copies: int
    length: float
    build: float
    inner_area: float
    outer_area: float
    low: float
    high: float
    middle: str
    inner_points: np.ndarray
    outer_points: np.ndarray

    def layer_area(self, depth):
        """Area [m^2] of the cylinder-like surface at the depth rho = 0 (inner) .. 1 (outer)."""
        return self.inner_area + (self.outer_area - self.inner_area) * np.asarray(depth, dtype=np.float64)

    def heights(self, points) -> np.ndarray:
        """zeta = 0 .. 1 along the unfolded winding of drawn points (n, 3)."""
        drawn = np.clip((points[:, self.axis_index] - self.low) / (self.high - self.low), 0.0, 1.0)
        if not self.middle:
            return drawn
        return 0.5 * drawn if self.middle.endswith('hi') else 0.5 * (1.0 + drawn)

    def depths(self, points) -> np.ndarray:
        """rho = d_in / (d_in + d_out) of points (n, 3) of the winding by their distances to its side surfaces."""
        from scipy.spatial import cKDTree   # scipy only inside functions
        across = np.delete(points, self.axis_index, axis=1)
        inner, outer = (cKDTree(samples).query(across)[0] for samples in (self.inner_points, self.outer_points))
        return inner / (inner + outer)


@dataclass(eq=False)
class WindingCapacitance:
    """Runtime object of a winding_capacitance feature: the coil it names and its layout; bound at the build (coil,
    geometry) with capacitance = inside + outside [F] of the unfolded winding; element: the capacitor it put into the
    external circuit (a circuit-driven coil)."""
    name: str
    coil_name: str
    layout: WindingLayout
    coil: object = None
    geometry: WindingGeometry | None = None
    inside: float = math.nan
    outside: float = math.nan
    element: object = None
    warned: bool = False   # the above-resonance warning was given

    @property
    def capacitance(self) -> float:
        return self.inside + self.outside


@dataclass(eq=False)
class WindingCapacitanceMatrix:
    """Runtime object of a winding_capacitance_matrix feature: the coils it names (() = every one with a
    WindingCapacitance), surroundings 'floating' / 'grounded' of the other conductors, in_circuit (the network joins
    the external circuit of circuit-driven coils). Bound at the build: windings, networked, matrix (2 n, 2 n) [F] in
    the order of terminals, its relative asymmetry; elements: the capacitors in the circuit."""
    name: str
    coil_names: tuple
    surroundings: str = 'floating'
    in_circuit: bool = True
    windings: tuple = ()
    networked: bool = False
    matrix: np.ndarray | None = None
    asymmetry: float = math.nan
    elements: tuple = ()

    def check(self, label) -> None:
        """ValueError for unknown surroundings or a coil named twice."""
        if self.surroundings not in SURROUNDINGS:
            raise ValueError(f'{label}: surroundings must be one of {SURROUNDINGS}, got {self.surroundings!r}')
        if len(set(self.coil_names)) != len(self.coil_names):
            raise ValueError(f"{label}: a coil is named twice in {', '.join(self.coil_names)}")

    @property
    def grounded(self) -> bool:
        return self.surroundings == 'grounded'

    @property
    def terminals(self) -> tuple:
        """Row / column names <coil>_start, <coil>_end per winding."""
        return matrix_terminals([winding.coil_name for winding in self.windings])

    def values(self) -> dict:
        """The matrix_value_names numbers [F]."""
        names = matrix_value_names([winding.coil_name for winding in self.windings], self.grounded)
        joined = self.matrix.reshape(len(self.windings), 2, len(self.windings), 2).sum(axis=(1, 3))
        pairs = np.triu_indices(self.matrix.shape[0])
        between = np.triu_indices(len(self.windings), 1)
        numbers = [*self.matrix[pairs], *-joined[between], *(joined.sum(axis=1) if self.grounded else ())]
        return {name: float(number) for name, number in zip(names, numbers, strict=True)}


def matrix_terminals(coil_names) -> tuple:
    """<coil>_start, <coil>_end per coil."""
    return tuple(f'{coil}_{end}' for coil in coil_names for end in ('start', 'end'))


def matrix_value_names(coil_names, grounded) -> tuple:
    """Scalar names of a capacitance matrix: <terminal>_<terminal> of its upper triangle (row by row, diagonal
    included), <coil>_<coil> per pair of windings (the capacitance between them, the ends of each joined), grounded:
    <coil>_ground (from the whole winding to ground, every winding at one voltage)."""
    terminals = matrix_terminals(coil_names)
    return (*(f'{first}_{second}' for i, first in enumerate(terminals) for second in terminals[i:]),
            *(f'{first}_{second}' for i, first in enumerate(coil_names) for second in coil_names[i + 1:]),
            *(f'{coil}_ground' for coil in coil_names if grounded))


def winding_geometry(mesh, winding, axis_index, turns, mirror_faces, label) -> WindingGeometry:
    """WindingGeometry of a ring winding (host bool elements) of drawn `turns` around the axis, mirror_faces {window
    side: sign of A}. ValueError unless its surface off the mirror planes is two flat ends and one inner and one outer
    side surface along the axis, and every mirror plane cuts it: normal to the axis an even one, along it odd ones."""
    from ...fem.assembly3d import face_areas_3d
    from ...fem.mesh3d import interface_faces, plane_slack, window_faces
    axis = _AXES[axis_index]
    faces = interface_faces(mesh, winding)
    corners = mesh.faces[faces].astype(np.int64)                    # ascending nodes
    heights = mesh.points[:, axis_index][corners]
    low, high = float(heights.min()), float(heights.max())
    slack = plane_slack(mesh.window)
    if not high - low > slack:
        raise ValueError(f'{label}: the winding has no height along {axis}')
    ends = (heights <= low + slack).all(axis=1) | (heights >= high - slack).all(axis=1)
    cut = np.zeros(faces.size, dtype=bool)
    middle = ''
    for side in (f'{name}_{end}' for name in _AXES for end in ('lo', 'hi')):
        on_side = np.isin(faces, window_faces(mesh, side))
        sign = mirror_faces.get(side)
        normal = side[0] == axis
        if sign is None:
            if on_side.any() and not normal:
                raise ValueError(f'{label}: the winding lies on the window side {side}, which is no mirror plane: the '
                                 'winding must be a closed ring inside the model, or its halves must be cut by '
                                 'antisymmetry planes')
            continue
        if not on_side.any():
            raise ValueError(f'{label}: the winding does not reach the mirror plane {side}: its mirror image is a '
                             'second winding whose voltage is not known. Draw the full model across that plane')
        if sign != (1 if normal else -1):
            raise ValueError(f'{label}: the mirror plane {side} '
                             + (f'is normal to the coil axis {axis} with A odd (antisymmetry / insulation): its image '
                                'is wound the other way round, two windings rather than one'
                                if normal else f'cuts the turns along the coil axis {axis} with A even (symmetry / '
                                               'perfect magnetic conductor): the current of a turn would reverse '
                                               'there')
                             + '; the winding capacitance needs symmetry on the plane normal to the axis and '
                               'antisymmetry on planes along it')
        if normal:
            if middle:
                raise ValueError(f'{label}: the winding reaches mirror planes at both ends of its axis: its images '
                                 'form an endless winding')
            middle = side
        else:
            cut |= on_side
    lateral = np.flatnonzero(~ends & ~cut)
    nodes = corners[lateral]
    points = mesh.points[nodes]
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    tilt = np.abs(normals[:, axis_index]) > MAX_LATERAL_TILT * np.linalg.norm(normals, axis=1)
    n = np.int64(mesh.n_points)
    labels, count = patch_labels(nodes[:, [0, 0, 1]] * n + nodes[:, [1, 2, 2]])
    if tilt.any() or count != 2:
        found = 'a stepped or slanted end' if tilt.any() else f'{count} separate side surface(s)'
        raise ValueError(f'{label}: the winding is no ring around its axis {axis} with two flat ends, an inner and an '
                         f'outer side ({found}): the layers cannot be placed in it. Set the axis of the coil to the '
                         'one the winding circles (also with a computed current path) and draw one winding of '
                         'constant height')
    areas = np.bincount(labels, weights=face_areas_3d(mesh, faces[lateral]), minlength=2)
    inner = int(np.argmin(areas))
    if not areas[inner] < areas[1 - inner]:
        raise ValueError(f'{label}: the inner and outer side surfaces of the winding have equal areas: it is no ring '
                         f'around the axis {axis}')
    across = np.delete(np.arange(3), axis_index)

    def samples(patch):   # nodes and edge midpoints of the patch, across the axis
        own = points[labels == patch][:, :, across]
        return np.unique(np.concatenate([own.reshape(-1, 2),
                                         0.5 * (own + np.roll(own, -1, axis=1)).reshape(-1, 2)]), axis=0)

    copies = 2 ** len(mirror_faces)
    doubled = 2 if middle else 1
    volume = float(mesh.volumes(np.flatnonzero(winding)).sum())
    return WindingGeometry(axis_index, int(turns) * doubled, copies, (high - low) * doubled,
                           volume / (0.5 * float(areas.sum())), copies * float(areas[inner]),
                           copies * float(areas[1 - inner]), low, high, middle, samples(inner), samples(1 - inner))


def winding_potential(depth, height, layers, layer_order) -> np.ndarray:
    """Share of the terminal voltage at rho = depth and zeta = height (n,) of the winding (module header)."""
    position = np.clip(np.asarray(depth) * layers - 0.5, 0.0, layers - 1.0)
    lower = np.minimum(np.floor(position), max(layers - 2, 0))

    def level(layer):
        along = np.where((layer % 2 == 1) & (layer_order == 'alternating'), 1.0 - height, height)
        return (layer + along) / layers

    weight = position - lower
    return (1.0 - weight) * level(lower) + weight * level(lower + 1.0)


def facing_wire_capacitance(layout, medium, gap, film=0.0) -> float:
    """Capacitance per length [F/m] of two neighbouring parallel turns `gap` [m] apart (between the enamels), `film` of
    it layer insulation and the rest `medium` (relative permittivity): (eps0 medium / 2) int d theta / (A - cos theta)
    over +-45 deg, A = 1 + medium (ln(D / d) / eps_i + (film / eps_film + (gap - film) / medium) / D)."""
    outer = layout.outer_diameter
    series = math.log(outer / layout.wire_diameter) / layout.insulation_permittivity
    series += (film / layout.layer_insulation_permittivity + (gap - film) / medium) / outer
    excess = medium * series   # A - 1 > 0
    root = math.sqrt(excess * (excess + 2.0))
    return 2.0 * EPS0 * medium / root * math.atan(math.sqrt((excess + 2.0) / excess) * math.tan(0.5 * _HALF_ANGLE))


def inside_capacitance(layout, geometry, medium, label, model_check) -> float:
    """C [F] of the energy between the turns of the unfolded winding (module header); medium: the relative permittivity
    between the insulated wires. Wires that do not fit the drawn winding are refused (model_check; then: touching)."""
    layers, turns = int(layout.layers), geometry.turns
    if layers > turns:
        raise ValueError(f'{label}: {layers} layers for {turns} turns: a layer needs at least one turn')
    outer = layout.outer_diameter
    per_layer = turns / layers
    axial, radial = geometry.length / per_layer, geometry.build / layers
    # layers may nest down to the hexagonal arrangement
    least = outer if layers == 1 else 0.5 * math.sqrt(3.0) * outer + layout.layer_insulation
    if axial < (1.0 - FIT_TOLERANCE) * outer or radial < (1.0 - FIT_TOLERANCE) * least:
        model_check.refuse(
            f'{label}: {turns} turns of {outer * 1e3:.4g} mm insulated wire in {layers} layer(s) do not fit the drawn '
            f'winding ({geometry.length * 1e3:.4g} mm high, {geometry.build * 1e3:.4g} mm thick): that leaves '
            f'{axial * 1e3:.4g} mm per turn along the axis and {radial * 1e3:.4g} mm per layer; check the wire '
            'diameter, the insulation and the number of layers',
            'neighbouring turns are taken as touching, their number and the winding as drawn')
    depths = (np.arange(layers) + 0.5) / layers
    turn_lengths = geometry.layer_area(depths) / geometry.length
    total = (facing_wire_capacitance(layout, medium, max(axial - outer, 0.0)) * float(turn_lengths.sum())
             * max(per_layer - 1.0, 0.0) / turns ** 2)
    if layers > 1:
        film = layout.layer_insulation
        mean_square = (4.0 / 3.0 if layout.layer_order == 'alternating' else 1.0) / layers ** 2
        facing_length = float(geometry.layer_area(np.arange(1, layers) / layers).sum()) / axial
        total += (facing_wire_capacitance(layout, medium, max(radial - outer, film), film) * facing_length
                  * mean_square)
    return total


def medium_permittivity(permittivity, winding, label) -> float:
    """Relative permittivity between the wires: the eps_dc (n, 3) of the winding's own material (None: air, 1), one
    isotropic value."""
    if permittivity is None:
        return 1.0
    values = permittivity[winding]
    if np.ptp(values) > 1e-6 * values.max():
        raise ValueError(f'{label}: eps_dc of the winding is not one isotropic value (from {values.min():.4g} to '
                         f'{values.max():.4g}); it stands for the filling between the insulated wires (unset: air)')
    return float(values.mean())


def _connected_pieces(element_dofs) -> tuple:
    """(sorted dofs, piece index per dof, pieces) of elements (m, n_local) joined where they share a dof."""
    import scipy.sparse
    from scipy.sparse.csgraph import connected_components
    if not element_dofs.size:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), 0
    dofs, index = np.unique(element_dofs.ravel(), return_inverse=True)
    index = index.reshape(element_dofs.shape)
    first = np.repeat(index[:, 0], index.shape[1] - 1)
    graph = scipy.sparse.csr_matrix((np.ones(first.size), (first, index[:, 1:].ravel())), shape=(dofs.size, dofs.size))
    count, pieces = connected_components(graph, directed=False)
    return dofs, pieces, count


@dataclass(frozen=True, eq=False)
class _Exterior:
    """The insulators around windings as an electrostatic problem: the Lagrange dof map, the stiffness of the relative
    permittivity (CSR), the dofs without a condition (free, bool), per winding the dofs of its surface in the
    insulators, the conductors' dofs (metal_dofs) with the connected piece of each, their number and the pieces the
    insulators touch, and the dofs on the mirror plane normal to the axis (empty without one)."""
    dofs: object
    stiffness: object
    free: np.ndarray
    winding_dofs: tuple
    metal_dofs: np.ndarray
    pieces: np.ndarray
    n_pieces: int
    used_pieces: np.ndarray
    plane: np.ndarray

    def unknowns(self, floating, odd) -> tuple:
        """(reduced unknown per dof, -1 held; their number): the free dofs, then one per conductor piece when they
        float; odd: u = 0 on the middle plane and on the pieces it cuts."""
        free = self.free
        loose = np.zeros(self.n_pieces, dtype=bool)
        if floating:
            loose[self.used_pieces] = True
        if odd:
            free = free.copy()
            free[self.plane] = False
            loose[self.pieces[np.isin(self.metal_dofs, self.plane)]] = False
        free = np.flatnonzero(free)
        unknown = np.full(self.dofs.n_dofs, -1, dtype=np.int64)
        unknown[free] = np.arange(free.size)
        size = free.size
        if loose.any():
            number = np.full(self.n_pieces, -1, dtype=np.int64)
            number[loose] = size + np.arange(int(loose.sum()))
            unknown[self.metal_dofs] = number[self.pieces]
            size += int(loose.sum())
        return unknown, size


def _exterior(mesh, order, region, windings, conductors, permittivity, middle, label):
    """_Exterior of the elements `region` without the windings (host bool elements each) and the conductors, None
    without an insulator. ValueError where a winding touches a conductor or another winding."""
    from ...fem.assembly3d import assemble_lagrange_stiffness_3d
    from ...fem.dofs3d import lagrange_dofs_3d
    from ...fem.mesh3d import window_faces
    dofs = lagrange_dofs_3d(mesh, order)
    insulators = region & ~conductors
    for winding in windings:
        insulators &= ~winding
    if not insulators.any():
        return None
    touched = np.zeros(dofs.n_dofs, dtype=bool)
    touched[dofs.element_dofs[insulators].ravel()] = True
    metal_dofs, pieces, n_pieces = _connected_pieces(dofs.element_dofs[conductors])
    taken = metal_dofs
    free = touched.copy()
    free[metal_dofs] = False
    surfaces = []
    for winding in windings:
        winding_dofs = np.unique(dofs.element_dofs[winding])
        shared = np.intersect1d(winding_dofs, taken)
        if shared.size:
            raise ValueError(f'{label}: the winding touches a conductor, a conducting core (sigma_dc > 0) or another '
                             f'winding ({shared.size} shared mesh points): its turns would be shorted. Draw the '
                             'insulation between them (the bobbin, an air gap)')
        taken = np.concatenate([taken, winding_dofs])
        free[winding_dofs] = False
        surfaces.append(winding_dofs[touched[winding_dofs]])
    stiffness = assemble_lagrange_stiffness_3d(dofs, 1.0 if permittivity is None else permittivity, insulators)
    plane = dofs.face_dofs(window_faces(mesh, middle)) if middle else np.zeros(0, dtype=np.int64)
    return _Exterior(dofs, stiffness, free, tuple(surfaces), metal_dofs, pieces, n_pieces,
                     np.unique(pieces[touched[metal_dofs]]), plane)


def _turn_shares(points, layout, geometry) -> tuple:
    """(winding_potential at points (n, 3) of the drawn winding, that at their images in the mirror plane normal to the
    axis or None without one)."""
    heights = geometry.heights(points)
    depths = np.zeros(points.shape[0]) if layout.layers == 1 else geometry.depths(points)
    drive = winding_potential(depths, heights, layout.layers, layout.layer_order)
    if not geometry.middle:
        return drive, None
    return drive, winding_potential(depths, 1.0 - heights, layout.layers, layout.layer_order)


def outside_capacitance(mesh, order, region, winding, conductors, permittivity, layout, geometry, host_solver,
                        label) -> float:
    """C [F] of the energy outside the unfolded winding (module header) on the elements `region`; winding, conductors:
    host bool elements, permittivity: eps_dc (n, 3) or None (vacuum); one real factorisation (host_solver, released),
    two with a mirror plane normal to the axis (one per parity). ValueError where the winding touches a conductor."""
    exterior = _exterior(mesh, order, region, (winding,), conductors, permittivity, geometry.middle, label)
    if exterior is None:
        return 0.0
    winding_dofs = exterior.winding_dofs[0]
    drive, image = _turn_shares(exterior.dofs.dof_points()[winding_dofs], layout, geometry)
    held_metal = layout.surroundings == 'grounded'
    reference = 1.0 if held_metal and layout.grounded_terminal == 'end' else 0.0
    if image is None:
        parities = ((drive - reference, False),)
    else:
        parities = ((0.5 * (drive + image) - reference, False), (0.5 * (drive - image), True))
    energy = 0.0
    for values, odd in parities:
        unknown, size = exterior.unknowns(not held_metal, odd)
        if held_metal and layout.grounded_terminal == 'none' and exterior.used_pieces.size and not odd:
            unknown[winding_dofs] = size   # the winding's common potential: no net charge on it
            size += 1
        held = np.zeros(unknown.size)
        held[winding_dofs] = values
        potential = _potentials(exterior.stiffness, held, unknown, size, host_solver)
        energy += float(potential @ (exterior.stiffness @ potential))
    return EPS0 * geometry.copies * energy


def outside_matrix(mesh, order, region, windings, conductors, permittivity, grounded, host_solver, label):
    """The outside part [F] (2 n, 2 n) of the capacitance matrix of the bound WindingCapacitances (module header; start,
    end per winding, unfolded) on the elements `region`; the conductors (host bool elements, no winding of these)
    floating or grounded. Its entries are terminal charges int D_n shape_i: symmetric only as far as the solve is
    exact (checked_matrix). One real factorisation (released), two with a mirror plane normal to the axes."""
    planes = {(item.geometry.middle, item.geometry.copies) for item in windings}
    if len(planes) != 1:   # winding_geometry holds every plane to one parity, so the axes agree where a middle exists
        raise NotImplementedError(f'{label}: the windings do not share the mirror plane normal to their axes; draw the '
                                  'full model')
    (middle, copies), = planes
    exterior = _exterior(mesh, order, region, [item.coil.winding for item in windings], conductors, permittivity,
                         middle, label)
    count = len(windings)
    if exterior is None:
        return np.zeros((2 * count, 2 * count))
    points = exterior.dofs.dof_points()
    shares = [_turn_shares(points[own], item.layout, item.geometry)
              for own, item in zip(exterior.winding_dofs, windings)]
    even = np.zeros((exterior.dofs.n_dofs, 2 * count))
    for k, (own, (drive, image)) in enumerate(zip(exterior.winding_dofs, shares)):
        end = drive if image is None else 0.5 * (drive + image)
        even[own, 2 * k], even[own, 2 * k + 1] = 1.0 - end, end
    matrix = _charges(exterior, even, not grounded, False, host_solver)
    if middle:   # the odd part of u is (v_end - v_start) (w - image) / 2: one column per winding
        odd = np.zeros((exterior.dofs.n_dofs, count))
        for k, (own, (drive, image)) in enumerate(zip(exterior.winding_dofs, shares)):
            odd[own, k] = 0.5 * (drive - image)
        matrix = matrix + np.kron(_charges(exterior, odd, not grounded, True, host_solver), _DIFFERENCE)
    return EPS0 * copies * matrix


def _charges(exterior, held, floating, odd, host_solver) -> np.ndarray:
    """held^T K u (k, k), u the solutions with the columns of held (n_dofs, k) on the windings."""
    unknown, size = exterior.unknowns(floating, odd)
    expect_order(host_solver, exterior.dofs, unknown, n_rows=size)
    potentials = _potentials(exterior.stiffness, held, unknown, size, host_solver)
    return held.T @ (exterior.stiffness @ potentials)


def _potentials(stiffness, held, unknown, size, host_solver) -> np.ndarray:
    """Solutions u of K u = 0 at the unknowns, u = held (n,) or (n, k) (0 off the windings) plus one value per unknown
    (size of them; dofs may share one, a held dof may add one)."""
    import scipy.sparse
    if not size:
        return held
    rows = np.flatnonzero(unknown >= 0)
    prolong = scipy.sparse.csr_matrix((np.ones(rows.size), (rows, unknown[rows])), shape=(unknown.size, size))
    reduced = (prolong.T @ (stiffness @ prolong)).tocsr()
    reduced.sort_indices()
    load = -(prolong.T @ (stiffness @ held))
    factor = host_solver.factorize_host(reduced, real=True, symmetric=True, positive_definite=True)
    try:
        solution = np.real(factor.solve_host(load) if load.ndim == 1 else factor.solve_host_block(load))
    finally:
        release = getattr(factor, 'release', None)
        if release is not None:
            release()
    return held + prolong @ solution


def checked_matrix(outside, windings, grounded, label) -> tuple:
    """(outside + the inside parts of the windings [F] (2 n, 2 n), its asymmetry relative to the largest diagonal
    entry). Nothing is symmetrised: ValueError when the asymmetry, a row sum with nothing grounded or a negative
    eigenvalue exceeds MATRIX_TOLERANCE (the electrostatic solve is not accurate) or no capacitance is found."""
    matrix = outside + np.kron(np.diag([item.inside for item in windings]), _DIFFERENCE)
    scale = float(np.diag(matrix).max())
    if not (np.isfinite(matrix).all() and scale > 0.0):
        raise ValueError(f'{label}: the electrostatic energy gives no positive capacitance (largest diagonal entry '
                         f'{scale:.6g} F)')
    asymmetry = float(np.abs(matrix - matrix.T).max()) / scale
    faults = {'asymmetry': asymmetry,
              'negative energy': -float(np.linalg.eigvalsh(0.5 * (matrix + matrix.T))[0]) / scale}
    if not grounded:
        faults['net charge at equal potentials'] = float(np.abs(matrix.sum(axis=1)).max()) / scale
    wrong = [f'{what} {size:.3g}' for what, size in faults.items() if size > MATRIX_TOLERANCE]
    if wrong:
        raise ValueError(f"{label}: the capacitance matrix is not that of an electrostatic field ({', '.join(wrong)} "
                         f'of its largest entry, at most {MATRIX_TOLERANCE:g}): the electrostatic solve is inaccurate; '
                         'check the mesh quality and the eps_dc contrast, or choose another back end of the linear '
                         'solver')
    return matrix, asymmetry


def _put_elements(circuit, old, new, needed_for) -> None:
    """Replace the elements `old` (by identity) of an external circuit (core.circuit.FieldCircuit) by `new`; ValueError
    when a new name is taken (needed_for: the message's purpose)."""
    from ...core.circuit_mna import CircuitSystem
    elements = tuple(element for element in circuit.netlist.elements if all(element is not own for own in old))
    taken = {element.name.upper() for element in elements}
    for element in new:
        if element.name.upper() in taken:
            raise ValueError(f'{circuit.label}: the element name {element.name} is needed for {needed_for}: rename the '
                             "netlist's")
        taken.add(element.name.upper())
    circuit.netlist = replace(circuit.netlist, elements=(*elements, *new))
    circuit.system = CircuitSystem(circuit.netlist, circuit.label)
    circuit.reset()


def place_capacitor(circuit, item) -> None:
    """Put the capacitance of a WindingCapacitance across its circuit-driven coil in the external circuit (a
    core.circuit.FieldCircuit): an element C_<coil> on the nodes of the coil's X element, a row of the circuit's table;
    called again it replaces the value. The coil's own port keeps the winding current. ValueError when the netlist
    already has an element of that name."""
    from ...core.circuit_netlist import Element
    device = next(element for element in circuit.netlist.devices if element.device == item.coil_name)
    element = Element(f'C_{item.coil_name}', 'C', device.nodes, value=item.capacitance)
    _put_elements(circuit, () if item.element is None else (item.element,), (element,),
                  f"the winding capacitance of coil '{item.coil_name}' (winding_capacitance '{item.name}')")
    item.element = element


def place_network(circuit, item) -> None:
    """Put a WindingCapacitanceMatrix into the external circuit of its circuit-driven coils: the capacitor C_<coil>
    across each, C_<coil>_<end>_<coil>_<end> = -C_ij between the ends of two windings and, grounded, C_<coil>_<end>_0 =
    the row sum to the ground node (module header: together the matrix, whatever the sign of a branch; the elements are
    built here, as the netlist grammar refuses a negative capacitor). Left out: branches between one node and itself,
    row sums within the solve's error (a shielded winding). Called again it replaces them. ValueError as
    place_capacitor."""
    from ...core.circuit_netlist import Element
    devices = {element.device: element.nodes for element in circuit.netlist.devices}
    terminals = item.terminals
    nodes = []
    for winding in item.windings:
        plus, minus = devices[winding.coil_name]
        nodes += [plus, minus] if winding.layout.positive_terminal == 'start' else [minus, plus]
    branches = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if i // 2 == j // 2:
                coil = item.windings[i // 2].coil_name
                branches.append((f'C_{coil}', devices[coil], -item.matrix[i, j]))
            else:
                branches.append((f'C_{terminals[i]}_{terminals[j]}', (nodes[i], nodes[j]), -item.matrix[i, j]))
    if item.grounded:
        least = MATRIX_TOLERANCE * float(np.diag(item.matrix).max())
        branches += [(f'C_{terminal}_0', (node, -1), total)
                     for terminal, node, total in zip(terminals, nodes, item.matrix.sum(axis=1)) if abs(total) > least]
    elements = tuple(Element(name, 'C', pair, value=float(value)) for name, pair, value in branches
                     if pair[0] != pair[1] and value != 0.0)
    alone = tuple(winding.element for winding in item.windings if winding.element is not None)
    _put_elements(circuit, (*item.elements, *alone), elements, f"the winding_capacitance_matrix '{item.name}'")
    item.elements = elements
    for winding in item.windings:   # never both: a capacitor placed before the matrix was added
        winding.element = None


def terminal_values(capacitance, winding_current, voltage, inductance, omega) -> dict:
    """CAPACITANCE_RESULT_KEYS of the winding (current [A], terminal voltage [V], series inductance [H]) with its
    capacitance across the terminals: terminal current I + j omega C V, Z = V / that -> terminal resistance Re Z,
    inductance Im Z / omega and |Z|; self_resonance 1 / (2 pi sqrt(L C)) [Hz], nan unless L > 0."""
    current = winding_current + 1j * omega * capacitance * voltage
    impedance = voltage / current if current != 0 else complex(math.nan, math.nan)
    resonance = (1.0 / (2.0 * math.pi * math.sqrt(inductance * capacitance))
                 if inductance > 0.0 and capacitance > 0.0 else math.nan)
    return {'capacitance': capacitance, 'self_resonance': resonance, 'terminal_current_re': current.real,
            'terminal_current_im': current.imag, 'terminal_resistance': impedance.real,
            'terminal_inductance': impedance.imag / omega, 'terminal_impedance_abs': abs(impedance)}
