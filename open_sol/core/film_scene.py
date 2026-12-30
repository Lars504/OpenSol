"""What a picture of a helium film shows: FilmScene (the film, its waves, snapshots, flow, vortices, their traps,
corners and the solid under it) as plain arrays in SI units, filled by the film physics,
stored with the results, drawn by the print figures and the film page (viz.film_scene holds the looks). numpy only."""
# Frames. Every point is (3,) [m]:
#   'strip'    1D film: positions (x, 0, 0), helium towards +z, cells (t, 2) segments; the solid lies below z = 0.
#   'planar'   film in the drawing plane: positions (x, y, 0), helium towards +z, cells (t, 3) triangles.
#   'outline'  axisymmetric film: the half plane phi = 0, positions (r, 0, z), cells (t, 2) segments. The body is the
#              outline turned around z: x = r cos phi, y = r sin phi (turned). Vectors are (radial, azimuthal, axial).
#   'surface'  faces of a 3D solid, cells (t, 3) triangles, counter-clockwise seen from the helium.
# Heights are measured along `normals`: lift directions, unit vectors but at an edge of the solid, where they are longer
# (a mitre, up to 2), so that both sides rise by their full height: normalise them for lighting. On cells marked
# free_surface (mouth of a hole full of helium, a flat face) the thickness is the height of the liquid over the faces
# around, of either sign: it belongs to no colour scale of thickness.
# Waves: height(t) = thickness + A Re[eta exp(j 2 pi f t)], |eta| <= 1, A [m] chosen by the picture. On an outline of
# azimuthal order m a 'travelling' wave takes exp(-j m phi) (it runs towards +phi), a 'standing' one cos(m phi).
# Mirrors: the drawn film is one part of the whole; an image keeps heights (even waves), vectors reflect as arrows do
# and a vortex turns the other way.
# Storage. Every film physics gives the automatic result '<physics>.film_view' (PhysicsType.automatic_results, no
# feature in the model): {'kind': 'film_view', 'scene': to_arrays()}, on live and loaded runs alike:
# FilmScene.from_arrays(result['scene']). A sweep keeps the scene of its last value only.
import json
import math
from dataclasses import dataclass, field

import numpy as np

from .constants import K_B

# What holds a vortex: nothing, the rough surface, it is not there; >= 0: the pin of that index in FilmScene.pins.
# On a round body ROUGH is a rim or valley of the film itself, on a 3D solid a sharp edge, ROUGH_ROUND their rough surface.
FREE, ROUGH, ABSENT, ROUGH_ROUND = -1, -2, -3, -4
NOT_DRAWN, NOT_JOINED = 'the turns are not drawn', 'no line joins them'    # in the notes on drawn paths of vortices
KINDS = ('strip', 'planar', 'outline', 'surface')
PATTERNS = ('travelling', 'standing')
MASS_NOTE = ("m_eff: for the largest height of the film; far above the helium's own mass because it flows sideways.")
STANDS = 0.1                   # |running share| of a wave below which it stands (wave_direction)
FORMAT_VERSION = 1


@dataclass
class FilmWave:
    """One resonance or driven response. eta (n,) complex, largest |eta| = 1; velocity (n, 3) complex or None:
    superfluid velocity per metre of amplitude [1/s], with the phase of eta (v(t) = A Re[velocity exp(j 2 pi f
    t)])."""
    number: int                                  # 1, 2, .. as in the result tables
    frequency: float                             # [Hz]
    eta: np.ndarray
    label: str = ''
    velocity: np.ndarray | None = None
    q_factor: float | None = None                # None: no loss
    effective_mass: float | None = None          # [kg] of the whole film, for the largest height; a strip: [kg/m]
    g0: float | None = None                      # [Hz], g0 / 2 pi: vacuum coupling rate to the light
    pattern: str = 'travelling'                  # outlines of order m >= 1 only
    amplitude: float | None = None               # [m] largest height of the solved wave, where the solver knows it
    amplitude_text: str = ''                     # what that amplitude is: 'driven', 'zero-point motion'
    direction: int = 0                           # +1 runs counter-clockwise seen from +z, -1 clockwise, 0 neither
    direction_text: str = ''                     # wave_direction; '': no statement
    solid_amplitudes: np.ndarray | None = None   # (k,) complex: of FilmScene.solid_shapes, per metre of amplitude


@dataclass
class FilmSnapshots:
    """Stored states of a run in time: thickness (k, n) [m], velocity (k, n, 3) [m/s] or None, temperature (k, n) [K]:
    its change from rest, or None; solid_amplitudes (k, s) of FilmScene.solid_shapes, or None."""
    times: np.ndarray
    thickness: np.ndarray
    velocity: np.ndarray | None = None
    temperature: np.ndarray | None = None
    solid_amplitudes: np.ndarray | None = None


@dataclass
class FilmVortex:
    """A quantised vortex. quanta > 0 turns counter-clockwise seen from the helium. path (k, 3) at path_times (k,):
    where it was; NaN before it appeared and after it left. position is its place in the picture at rest (NaN:
    gone)."""
    position: np.ndarray
    quanta: int
    normal: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    pinned: bool = False
    hole: str = ''                               # name of the hole or site that holds it
    label: str = ''
    path: np.ndarray | None = None
    path_times: np.ndarray | None = None
    path_held: np.ndarray | None = None          # (k,) what held it then: FREE, ROUGH, ABSENT or a pin
    path_gap: np.ndarray | None = None           # (k,) 1: it turned too far since the place before for a line between


@dataclass
class FilmMovingFlow:
    """The steady flow of the film while its vortices move, at a few of the times of their paths (each a member of
    every path_times), closer together where they go far. Vortices and currents alone, without waves."""
    times: np.ndarray                            # (f,) [s]
    velocity: np.ndarray                         # (f, n, 3) [m/s]
    positions: np.ndarray                        # (f, v, 3) [m] of FilmScene.vortices, NaN: not there
    held: np.ndarray                             # (f, v) as FilmVortex.path_held
    current_quanta: np.ndarray                   # (f, c) quanta of FilmScene.currents then


@dataclass
class FilmPin:
    """A place that holds vortices (occupied or not): a disk of `radius` [m] in the film. normal: outwards there (None:
    up)."""
    position: np.ndarray
    radius: float
    label: str = ''
    normal: np.ndarray | None = None


@dataclass
class FilmTrap:
    """A place where the film holds a vortex (a minimum of its energy) and the lowest pass out of it."""
    position: np.ndarray
    pass_position: np.ndarray
    depth: float                                 # [J] energy at the pass less that in the trap
    temperature: float                           # [K] of the film there
    sense: int = 0                               # holds +1 counter-clockwise, -1 clockwise, 0 both alike
    way_out: str = ''                            # behind the pass: 'outer_edge', 'hole 1', 'trap 2', 'other_trap'
    number: int = 0                              # row of the trap_table (of its sense); 0: read off the energy map, so
                                                 # depth (some 10 % off) and places are estimates
    time_held: float | None = None               # [s] mean time until heat drives the vortex out, None: not known
    held_at_least: float | None = None           # [s] a safe lower limit of it
    escape: str = ''                             # the trap_table's word for how it gets out, or why no time is given
    friction: float | None = None                # mutual friction the times rest on, None: not given

    @property
    def depth_kelvin(self) -> float:
        return self.depth / K_B

    @property
    def depth_over_heat(self) -> float:
        """depth / (k_B T), inf at 0 K."""
        return self.depth / (K_B * self.temperature) if self.temperature > 0.0 else math.inf

    @property
    def time_text(self) -> str:
        """'holds a vortex for about 4.1 hours'; '' for a trap only read off the map. For pictures:
        FilmScene.holding_text, which says what the time rests on."""
        if self.escape == 'practically_for_ever':
            return 'holds a vortex practically for ever'
        if self.time_held is not None:
            return f'holds a vortex for about {_long_time(self.time_held)}'
        if self.held_at_least is not None:
            return f'holds a vortex for at least {_long_time(self.held_at_least)}'
        return {'too_shallow': 'too shallow to hold a vortex against heat',
                'no_friction': 'time held not known without friction',
                'no_friction_given': 'time held not known: no friction is given'}.get(
                    self.escape, 'time held not known' if self.number else '')


@dataclass
class FilmVortexEnergy:
    """Energy of the flow of one vortex over the place where it sits, of the film at rest without other vortices: it is
    lowest in a trap, and a vortex moves along its lines. energy (n,) [J], nan where it is not known; it drops to 0 at
    the outer edge, where the vortex leaves the film. bottom [J]: at the deepest trap, nan without one."""
    sense: int                                   # of the vortex; 0: the same for both senses
    energy: np.ndarray
    bottom: float = math.nan
    notes: list = field(default_factory=list)    # of the trap_table, for the pictures of the traps


@dataclass
class FilmVortexSignal:
    """Splitting of a pair of waves by one counter-clockwise vortex over the place where it sits (the field
    vortex_signal): splitting (n,) [Hz], > 0 where the counter-clockwise wave is the faster one."""
    waves: list                                  # FilmWave.number of the pair (one where the other is not in the scene)
    frequency: float                             # [Hz] of the pair
    splitting: np.ndarray


@dataclass
class FilmCurrent:
    """A persistent current around a hole or an axis: quanta > 0 counter-clockwise seen from the helium (+z)."""
    text: str
    quanta: float
    circulation: float                           # [m^2/s]
    center: np.ndarray
    radius: float                                # [m] of the hole; where an arrow round it starts


@dataclass
class FilmCorner:
    """Helium in an inner corner. line (k, 3): the corner itself (one point on an outline: a ring). Per point: radius
    of the surface, foot = distance from the corner to where the fillet meets each wall, sides (k, 2, 3): unit vectors
    along the two walls away from the corner. rise (w, k) complex: mean rise of the round surface along its normal in
    each of FilmScene.waves, phase and unit those of eta (the solver's change of the cross-section / length of the
    arc); None without waves."""
    line: np.ndarray
    radius: np.ndarray                           # (k,) [m]
    foot: np.ndarray                             # (k,) [m]
    sides: np.ndarray
    closed: bool = False                         # the line ends where it begins
    rise: np.ndarray | None = None

    @property
    def depth(self) -> np.ndarray:
        """(k,) [m] of helium from the corner along the line that halves it."""
        half = 0.5 * np.linalg.norm(np.asarray(self.sides, dtype=np.float64).sum(axis=1), axis=1)     # cos(opening / 2)
        return self.foot / half - self.radius


@dataclass
class FilmBody:
    """A body to draw: of the solid, or the helium that fills a hole. cells: (t, 3) triangles of its surface ('surface')
    or of its cross-section ('planar', 'outline'), (t, 2) intervals along x ('strip'). edges (e, 2): boundary segments
    of the cross-section, turned by the page on an outline; sharp edges in 3D."""
    name: str
    positions: np.ndarray
    cells: np.ndarray
    edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.int32))
    material: str = ''
    color: str = '#b9b4ab'
    kind: str = 'solid'                          # 'solid' | 'helium'
    coated: bool = True
    whole: bool = False                          # of a planar film: its true surface in 3D, no cross-section


@dataclass
class FilmMirror:
    """A mirror plane of the model: the picture may add the image on its other side (heights and waves even)."""
    axis: int                                    # 0, 1, 2: the normal of the plane
    position: float                              # [m] along that axis


@dataclass
class FilmScene:
    kind: str
    positions: np.ndarray                        # (n, 3) [m]
    cells: np.ndarray                            # (t, 2 | 3) int32
    normals: np.ndarray                          # (n, 3) lift directions towards the helium (header)
    thickness: np.ndarray                        # (n,) [m] at rest
    free_surface: np.ndarray = None              # (t,) bool: mouth of a filled hole (default none)
    azimuthal_order: int = 0
    bodies: list = field(default_factory=list)
    waves: list = field(default_factory=list)
    snapshots: FilmSnapshots | None = None
    moving_flow: FilmMovingFlow | None = None
    flow: np.ndarray | None = None               # (n, 3) [m/s] steady flow of vortices and persistent currents
    critical_speed: float | None = None          # [m/s] smallest third-sound speed: a natural cap for colours of speed
    vortices: list = field(default_factory=list)
    pins: list = field(default_factory=list)
    currents: list = field(default_factory=list)
    traps: list = field(default_factory=list)    # with a trap_table: its own, deepest first, then those of the map
    vortex_energies: list = field(default_factory=list)     # one, or one per sense where a current tells them apart
    vortex_signals: list = field(default_factory=list)      # one per pair of waves that vortices split
    light: np.ndarray | None = None              # (n,) light_pattern: |E|^2 over its largest value
    light_heating_left_out: bool = False         # light, but no heat physics coupled: absorbed light warms the film,
                                                 # which can undo the traps, and nothing here contains that
    corners: list = field(default_factory=list)
    mirrors: list = field(default_factory=list)
    solid_shapes: np.ndarray | None = None       # (s, n + b, 3) displacement per unit amplitude of the
                                                 # vibrations of the solid: film nodes, then those of the `whole` bodies
    title: str = ''
    notes: list = field(default_factory=list)    # sentences a picture must not hide: what is left out or idealised

    def __post_init__(self):
        self.positions = np.asarray(self.positions, dtype=np.float64)
        self.cells = np.asarray(self.cells, dtype=np.int32)
        self.normals = np.asarray(self.normals, dtype=np.float64)
        self.thickness = np.asarray(self.thickness, dtype=np.float64)
        if self.free_surface is None:
            self.free_surface = np.zeros(len(self.cells), dtype=bool)
        self.check()

    def check(self) -> None:
        """ValueError where shapes or values cannot be drawn."""
        if self.kind not in KINDS:
            raise ValueError(f'film scene: unknown kind {self.kind!r}, known: {", ".join(KINDS)}')
        n, corners = len(self.positions), 2 if self.kind in ('strip', 'outline') else 3

        def expect(name, array, shape):
            if array is not None and np.shape(array) != shape:
                raise ValueError(f'film scene: {name} has the shape {np.shape(array)}, not {shape}')
        expect('positions', self.positions, (n, 3))
        expect('normals', self.normals, (n, 3))
        expect('thickness', self.thickness, (n,))
        expect('cells', self.cells, (len(self.cells), corners))
        expect('free_surface', self.free_surface, (len(self.cells),))
        expect('flow', self.flow, (n, 3))
        expect('light', self.light, (n,))
        if self.solid_shapes is not None:
            modes, whole = len(self.solid_shapes), sum(len(own.positions) for own in self.bodies if own.whole)
            expect('solid_shapes', self.solid_shapes, (modes, n + whole, 3))
            for wave in self.waves:
                expect(f'solid_amplitudes of wave {wave.number}', wave.solid_amplitudes, (modes,))
            if self.snapshots is not None:
                expect('snapshot solid_amplitudes', self.snapshots.solid_amplitudes, (len(self.snapshots.times), modes))
        for energy in self.vortex_energies:
            expect('vortex energy', energy.energy, (n,))
        for signal in self.vortex_signals:
            expect('vortex signal', signal.splitting, (n,))
        if not len(self.cells) or self.cells.min() < 0 or self.cells.max() >= n:
            raise ValueError('film scene: cells are empty or name nodes that do not exist')
        if not (np.isfinite(self.positions).all() and np.isfinite(self.thickness).all()):
            raise ValueError('film scene: positions or thickness are not finite')
        for wave in self.waves:
            expect(f'eta of wave {wave.number}', wave.eta, (n,))
            expect(f'velocity of wave {wave.number}', wave.velocity, (n, 3))
            if wave.pattern not in PATTERNS:
                raise ValueError(f'film scene: unknown wave pattern {wave.pattern!r}')
            largest = float(np.abs(wave.eta).max())
            if not abs(largest - 1.0) < 1e-6:
                raise ValueError(f'film scene: wave {wave.number} has the largest height {largest:g}, not 1')
        for corner in self.corners:
            points = len(corner.line)
            if self.waves and corner.rise is None:
                raise ValueError('film scene: the rise of the helium in a corner is missing; run the model again')
            expect('rise of a corner', corner.rise, (len(self.waves), points))
        if self.snapshots is not None:
            count = len(self.snapshots.times)
            expect('snapshot thickness', self.snapshots.thickness, (count, n))
            expect('snapshot velocity', self.snapshots.velocity, (count, n, 3))
            expect('snapshot temperature', self.snapshots.temperature, (count, n))
        if self.moving_flow is not None:
            count, vortices = len(self.moving_flow.times), len(self.vortices)
            for name, shape in (('velocity', (n, 3)), ('positions', (vortices, 3)), ('held', (vortices,)),
                                ('current_quanta', (len(self.currents),))):
                expect(f'moving flow {name}', getattr(self.moving_flow, name), (count, *shape))

    # ---- what pictures ask ----
    def film_nodes(self) -> np.ndarray:
        """(n,) bool: nodes of the film proper (mouths of filled holes alone do not count)."""
        mask = np.zeros(len(self.positions), dtype=bool)
        mask[self.cells[~self.free_surface].ravel()] = True
        return mask

    def thickness_range(self) -> tuple:
        """(smallest, largest) thickness at rest of the film proper [m]."""
        values = self.thickness[self.film_nodes()]
        return float(values.min()), float(values.max())

    @property
    def corner_depth(self) -> float:
        """Largest depth of the helium in inner corners [m], 0 without one."""
        return max((float(corner.depth.max()) for corner in self.corners), default=0.0)

    @property
    def middle(self):
        """(3,) the point the film lies around: the axis of an outline (at the height of its middle), the middle of a
        planar film that reaches about as far in every direction; None for any other shape."""
        if self.kind == 'outline':
            low, high = self.positions[:, 2].min(), self.positions[:, 2].max()
            return np.array([0.0, 0.0, 0.5 * (low + high)])
        if self.kind != 'planar':
            return None
        corners, area = self._triangles()
        for mirror in self.mirrors:
            image = corners.copy()
            image[..., mirror.axis] = 2.0 * mirror.position - image[..., mirror.axis]
            corners, area = np.concatenate([corners, image]), np.concatenate([area, area])
        places = corners.mean(axis=1)
        middle = np.average(places, axis=0, weights=area)
        spread = np.linalg.eigvalsh(np.cov((places - middle)[:, :2].T, aweights=area))
        return middle if spread[0] > 0.8 * spread[1] else None

    def _triangles(self) -> tuple:
        """Corners (t, 3, 3) and areas (t,) of a planar film."""
        corners = self.positions[self.cells]
        sides = corners[:, 1:] - corners[:, :1]
        return corners, 0.5 * np.abs(sides[:, 0, 0] * sides[:, 1, 1] - sides[:, 0, 1] * sides[:, 1, 0])

    def energy_of(self, trap) -> FilmVortexEnergy:
        """The vortex energy the trap is a minimum of."""
        return next(energy for energy in self.vortex_energies if energy.sense == trap.sense)

    def holding_text(self, trap) -> str:
        """trap.time_text with what it rests on: 'holds a vortex for about 7.8 hours at friction 2e-6, without heating
        by the light'; '' for a trap only read off the map."""
        text = trap.time_text
        if trap.friction and text.startswith('holds'):
            text += f' at friction {trap.friction:.3g}'.replace('e-0', 'e-')
        return text + ', without heating by the light' * bool(text and self.light_heating_left_out)

    def pass_energy(self, trap) -> float:
        """[J] of the vortex energy at the pass of the trap, on the map (a table depth differs by some 10 %)."""
        return float(self.energy_of(trap).energy[np.linalg.norm(self.positions - trap.pass_position, axis=1).argmin()])

    def trap_holding(self, place, quanta) -> FilmTrap | None:
        """The trap a vortex at place (2 | 3,) sits in, the nearest of several (traps can lie on the bottom of a ring trap): on
        the map its energy is below that of the pass, in one hollow with the trap. Of the film at rest, without the pull
        of other vortices."""
        place = np.asarray(place, dtype=np.float64)[:2]
        near = [trap for trap in self.traps if trap.sense in (0, np.sign(quanta))]
        if not near or not np.isfinite(place).all():
            return None
        near.sort(key=lambda own: np.linalg.norm(own.position[:2] - place))
        return next((trap for trap in near if self._holds(trap, place)), None)

    def _holds(self, trap, place) -> bool:
        points, energy, top = self.positions[:, :2], self.energy_of(trap).energy, self.pass_energy(trap)
        start = np.linalg.norm(points - trap.position[:2], axis=1).argmin()
        depth = top - energy[start]
        while True:
            low = np.nan_to_num(energy, nan=np.inf) < top
            cells, inside = self.cells[low[self.cells].any(axis=1)], np.zeros(len(points), dtype=bool)
            inside[start] = True
            while True:                                                      # grow over the neighbours below the pass
                grown = inside.copy()
                grown[cells[inside[cells].any(axis=1)]] = True
                grown &= low | inside
                if (grown == inside).all():
                    break
                inside = grown
            # far below the trap: the point nearest to the pass lies above the lowest way out of the map
            if energy[inside].min() > energy[start] - 0.5 * depth or top <= energy[start] + 0.5 * depth:
                break
            top -= 0.05 * depth
        cells = cells[inside[cells].any(axis=1)]
        first, second, third = points[cells].transpose(1, 0, 2)
        share = np.linalg.solve(np.stack([second - first, third - first], axis=2), (place - first)[..., None])[..., 0]
        share = np.column_stack([1.0 - share.sum(axis=1), share])            # of the corners of each cell
        cell = share.min(axis=1).argmax()
        return bool(share[cell].min() > -1e-6 and share[cell] @ energy[cells[cell]] < top)

    def size(self) -> float:
        """Largest extent of the film [m], of the whole turned body for an outline."""
        span = np.ptp(self.positions, axis=0)
        if self.kind == 'outline':
            span[0] = 2.0 * self.positions[:, 0].max()
        return float(span.max())

    # ---- storage ----
    def to_arrays(self) -> dict:
        """{name: ndarray, header: str} that rebuilds the scene (from_arrays); names and numbers sit in the json text
        'header'. Heights and velocities as float32 / complex64, places as float64."""
        arrays = {'positions': self.positions, 'cells': self.cells, 'normals': self.normals.astype(np.float32),
                  'thickness': self.thickness.astype(np.float32), 'free_surface': np.asarray(self.free_surface, bool)}
        header = {'version': FORMAT_VERSION, **{name: getattr(self, name) for name in _PLAIN}}
        if self.flow is not None:
            arrays['flow'] = np.asarray(self.flow, dtype=np.float32)
        if self.light is not None:
            arrays['light'] = np.asarray(self.light, dtype=np.float32)
        if self.solid_shapes is not None:
            arrays['solid_shapes'] = np.asarray(self.solid_shapes, dtype=np.float32)
        for group, names in _LISTS.items():
            header[group] = [_pack(item, f'{group}_{i}_', names, arrays) for i, item in enumerate(getattr(self, group))]
        if self.snapshots is not None:                # the change alone: a wave of 1 fm is lost in a float32 thickness
            _pack(self.snapshots, 'snapshots_', _SNAPSHOT_ARRAYS, arrays)
            arrays['snapshots_thickness'] = (np.asarray(self.snapshots.thickness, dtype=np.float64)
                                             - self.thickness).astype(np.float32)
        if self.moving_flow is not None:
            _pack(self.moving_flow, 'moving_', _MOVING_ARRAYS, arrays)
        arrays['header'] = json.dumps(header)
        return arrays

    @classmethod
    def from_arrays(cls, arrays) -> 'FilmScene':
        header = json.loads(str(arrays['header']))
        if header.pop('version') != FORMAT_VERSION:
            raise ValueError('film scene: stored by another version of the program; run the model again')
        entries = {name: arrays[name] for name in ('positions', 'cells', 'normals', 'thickness', 'free_surface')}
        entries.update({name: arrays[name] if name in arrays else None for name in ('flow', 'light', 'solid_shapes')})
        for group, names in _LISTS.items():
            entries[group] = [_TYPES[group](**item, **_unpack(f'{group}_{i}_', names, arrays))
                              for i, item in enumerate(header.pop(group, []))]
        if 'snapshots_times' in arrays:
            entries['snapshots'] = states = FilmSnapshots(**_unpack('snapshots_', _SNAPSHOT_ARRAYS, arrays))
            states.thickness = states.thickness + np.asarray(entries['thickness'], dtype=np.float64)
        if 'moving_times' in arrays:
            entries['moving_flow'] = FilmMovingFlow(**_unpack('moving_', _MOVING_ARRAYS, arrays))
        return cls(**header, **entries)


_PLAIN = ('kind', 'azimuthal_order', 'critical_speed', 'light_heating_left_out', 'title', 'notes')
_TYPES = {'bodies': FilmBody, 'waves': FilmWave, 'vortices': FilmVortex, 'pins': FilmPin, 'currents': FilmCurrent,
          'corners': FilmCorner, 'mirrors': FilmMirror, 'traps': FilmTrap, 'vortex_energies': FilmVortexEnergy,
          'vortex_signals': FilmVortexSignal}
_LISTS = {'bodies': {'positions': np.float64, 'cells': np.int32, 'edges': np.int32},     # array fields: stored type
          'waves': {'eta': np.complex64, 'velocity': np.complex64, 'solid_amplitudes': np.complex64},
          'vortices': {'position': np.float64, 'normal': np.float64, 'path': np.float64, 'path_times': np.float64,
                       'path_held': np.int32, 'path_gap': np.int32},
          'pins': {'position': np.float64, 'normal': np.float64}, 'currents': {'center': np.float64},
          'corners': {'line': np.float64, 'radius': np.float64, 'foot': np.float64, 'sides': np.float32,
                      'rise': np.complex64}, 'mirrors': {},
          'traps': {'position': np.float64, 'pass_position': np.float64}, 'vortex_energies': {'energy': np.float32},
          'vortex_signals': {'splitting': np.float32}}
_SNAPSHOT_ARRAYS = {'times': np.float64, 'thickness': np.float32, 'velocity': np.float32,
                    'temperature': np.float32, 'solid_amplitudes': np.float64}
_MOVING_ARRAYS = {'times': np.float64, 'velocity': np.float32, 'positions': np.float64, 'held': np.int32,
                  'current_quanta': np.int32}


def _long_time(seconds) -> str:
    """'20 ms', '4.1 hours', '300 years'."""
    for unit, name in ((3.156e7, 'years'), (86400.0, 'days'), (3600.0, 'hours'), (60.0, 'minutes'), (1.0, 's'),
                       (1e-3, 'ms'), (1e-6, 'us')):
        if seconds >= 1.5 * unit or name == 'us':
            value = float(f'{seconds / unit:.2g}')
            return f'{value:,.0f} {name}' if 10.0 <= value < 1e6 else f'{value:.2g} {name}'


def _pack(item, prefix, names, arrays) -> dict:
    """Plain entries of a dataclass; its arrays go into `arrays`."""
    for name, dtype in names.items():
        value = getattr(item, name)
        if value is not None:
            arrays[prefix + name] = np.asarray(value, dtype=dtype)
    return {name: value for name, value in vars(item).items() if name not in names}


def _unpack(prefix, names, arrays) -> dict:
    return {name: arrays[prefix + name] for name in names if prefix + name in arrays}


# ---- which way a wave runs ----
def _flow_sense(scene, middle) -> int:
    """+1 / -1: the steady flow goes counter-clockwise / clockwise round the middle on the whole, 0: neither."""
    if scene.flow is None:
        return 0
    around, reach = scene.flow[:, 1] * scene.positions[:, 0], scene.positions[:, 0] ** 2
    if scene.kind == 'planar':
        away = scene.positions - middle
        around, reach = away[:, 0] * scene.flow[:, 1] - away[:, 1] * scene.flow[:, 0], (away ** 2).sum(axis=1)
        corners, area = scene._triangles()
        weight = np.bincount(scene.cells.ravel(), np.repeat(area / 3.0, 3), minlength=len(reach))
    else:
        weight = np.ones(len(reach))
    whole = (weight * np.linalg.norm(scene.flow, axis=1) * np.sqrt(reach)).sum()
    share = (weight * around).sum() / whole if whole > 0.0 else 0.0
    return int(np.sign(share)) if abs(share) > 0.02 else 0


def wave_direction(scene, wave) -> tuple:
    """(FilmWave.direction, direction_text). With the time factor exp(+j omega t) a wave runs where its phase falls:
    exp(-j m phi) counter-clockwise. In a plane the share -Im int eta* d eta/d phi / int |eta| |d eta/d phi| is 1 for a
    wave that runs, 0 for one that stands. Shapes without a middle: 'standing' where eta has one phase, else no
    statement."""
    middle, eta = scene.middle, np.asarray(wave.eta)
    one_phase = abs((eta ** 2).sum()) > 0.98 * (np.abs(eta) ** 2).sum()
    if middle is None:
        return 0, 'standing' if one_phase else ''
    if scene.kind == 'outline':
        share = float(np.sign(scene.azimuthal_order)) if wave.pattern == 'travelling' else 0.0
        if not scene.azimuthal_order and not one_phase:
            return 0, ''
    else:
        corners, area = scene._triangles()
        a, b, c = (corners[:, k, :2] for k in range(3))
        double = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
        values, at = eta[scene.cells], corners.mean(axis=1) - middle
        slope = [sum(values[:, k] * side for k, side in enumerate(sides)) / double
                 for sides in ((b[:, 1] - c[:, 1], c[:, 1] - a[:, 1], a[:, 1] - b[:, 1]),
                               (c[:, 0] - b[:, 0], a[:, 0] - c[:, 0], b[:, 0] - a[:, 0]))]
        around, mean = at[:, 0] * slope[1] - at[:, 1] * slope[0], values.mean(axis=1)
        whole = float((area * np.abs(mean) * np.linalg.norm(at, axis=1)
                       * np.hypot(np.abs(slope[0]), np.abs(slope[1]))).sum())
        share = -float((area * (mean.conj() * around).imag).sum()) / whole if whole > 0.0 else 0.0
    if abs(share) < STANDS:
        return 0, 'standing' if one_phase or scene.kind == 'outline' else ''
    sense = 1 if share > 0.0 else -1
    text, flow = 'runs counter-clockwise' if sense > 0 else 'runs clockwise', _flow_sense(scene, middle)
    if flow and (scene.vortices or scene.currents):
        name = 'current' if not scene.vortices else 'vortex' if len(scene.vortices) == 1 else 'vortices'
        name = 'flow' if scene.vortices and any(current.quanta for current in scene.currents) else name
        text += f", {'with' if flow == sense else 'against'} the {name}"
    return sense, text


# ---- the picture at one moment ----
def wave_values(scene, wave, values, phase=0.0, phi=0.0):
    """Real value at time t = phase / (2 pi f) and azimuth phi of a wave quantity `values` (eta, or velocity with its
    three parts along (radial, azimuthal, axial)): (n,) or (n, 3) as `values`; phi may be an array (k,): then (k,)
    leads."""
    values, phi = np.asarray(values), np.asarray(phi, dtype=np.float64)
    order, turn = scene.azimuthal_order, np.exp(1j * phase)
    if not order:
        factor = np.full(phi.shape, turn)
    elif wave.pattern == 'travelling':
        factor = turn * np.exp(-1j * order * phi)
    else:
        factor = turn * np.cos(order * phi)
    if wave.pattern == 'standing' and order and values.ndim == 2:     # v_phi ~ d/dphi: -j m exp(-j m phi) -> -m sin
        around = -1j * turn * np.sin(order * phi)
        parts = [np.multiply.outer(factor if axis != 1 else around, values[:, axis]) for axis in range(3)]
        return np.stack(parts, axis=-1).real
    return np.multiply.outer(factor, values).real
