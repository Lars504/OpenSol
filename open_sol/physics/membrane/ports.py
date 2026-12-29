"""Membrane ports and mode projections: the port edge scan of an outer face (a whole face or a section of it), the
film port on the numeric strip modes of its cut (guide_modes: per-element tension / density / loss, exact
Dirichlet-to-Neumann map with every strip mode, incident load, outgoing amplitudes / powers), mirror-wall mode
numbering, and the projection a_n of a field onto the analytic strip profiles (clamped walls sin(n pi s / W), one free
mirror wall sin / cos((n - 1/2) pi s / W)) along a guide, or with bending onto the numeric plate strip modes (a face
with bending_stiffness takes plate_ports.PlatePort). Host numpy."""
# exp(+j omega t); d = outward distance beyond the port face, s = the coordinate along it from the guide's first wall,
# W = the guide width (extent of the port's active edges). Film port numerics: guide_modes header (strip modes of the
# cut, numbered by cut-off, normalised to int |phi|^2 ds = W / 2 so a uniform guide reproduces the analytic sin(n pi s /
# W) amplitudes; all strip modes are absorbed, mode_count only limits the reported / incident modes). The guide outside
# the domain continues the port cut unchanged in d; its walls: a window face with the symmetry feature (and no hold) is
# free, every other wall held (w = 0), in particular a section end inside the membrane edge (a port on a section of a
# face): the outside guide of each section has clamped walls at its ends, so several ports on one face are separate
# guides outside the domain (meeting at a shared node inside it).
# Sections: a port takes the window edges of its face with an active element; with section_start / section_end only
# those inside [start, end] (coordinates along the face). A section end strictly inside an active edge is an error (the
# mesher puts a node at a point object or a shape corner on the face); the kept edges must form one piece.
# Analytic profiles (mode projections): phi_n = sin(k_n (s - start)), k_n = n pi / W, a free wall (an even mirror plane,
# `free_walls`) at s = W gives sin(k_n s), at s = 0 cos(k_n s), both with k_n = (n - 1/2) pi / W: the odd-numbered modes
# 2n - 1 of the unfolded guide of width 2 W, same a_n; two free walls (a constant mode) are refused.
# Plate projections (bending_stiffness): the plate strip modes are not orthogonal in L2 and there are 2 n of them for n
# displacement dofs, so a_n(p) is the least-squares fit of w(p, s) across the guide (the projection's Gauss points) by
# the displacement shapes of the first mode_count plate strip modes by cut-off at the solution's frequency (Re omega
# for a resonance), each scaled to peak |w| = 1 (the film profiles' scale). The strip: Hermite cubic on the projection's
# quadrature segments, the medium of the element at each segment midpoint at that position (one strip eigenproblem per
# distinct cut and frequency), walls by the window face they lie on, else clamped. The fit depends on mode_count unless
# only those modes are present (far from sources and discontinuities); numbered on the drawn guide (no sector
# combination).
# Mirror walls (a guide wall on a model mirror face: +1 a free symmetry face, -1 a held antisymmetry face): the half
# guide's mode k is mode unfolded_modes(...) of the unfolded guide (2k - 1 / 2k, signed (-1)^(k-1) / (-1)^k when the
# mirror is the wall at s = 0, whose image lies before it); incident modes are given in that unfolded numbering
# (folded_mode) and the powers carry the touch factor 2 per mirror wall (power_factor: the unfolded guide's power). On a
# non-uniform guide the half-guide modes keep this unfolded numbering (exact when the even and odd modes of the
# unfolded guide alternate by cut-off, as on a uniform one).
import math

import numpy as np

from ...core.harmonic_probe import FREQUENCY_MATCH_RTOL, harmonic_probe_result
from ...fem.diffusion import window_face_edges
from ...fem.elements import lagrange_values
from ...fem.mesher import window_inset
from ...fem.quadrature import gauss_line
from ...fem.sampling import locator
from .guide_modes import StripPortTerms, edge_trace_projection, film_guide, film_modes, film_strip

# shear tension |T_xy| / |T_nn| at a port cut accepted without a warning (the strip modes assume principal axes along
# the face); the default of the port's tension_tolerance, the largest accepted shear (above it: a build error)
PORT_UNIFORM_RTOL = 1e-6
PROJECTION_SEGMENTS_PER_MODE = 4  # mode_projection: composite Gauss segments across the guide per projected mode
PROJECTION_MIN_SEGMENTS = 16
PROJECTION_DEGREE = 5            # Gauss degree per segment (3 points)
CLAMPED_WALLS = (False, False)
HELD_PORT_ADVICE = ('A port needs a film that can move across the whole guide: hold only the side walls of the guide '
                    '(the ends of the port), not the port')
HELD_PORT_CONSEQUENCE = ('nothing moves where the port is held, so it neither drives nor absorbs there: waves come '
                         'back in full, quality factors come out too high and the port powers mean nothing')
# guide wall / span matches allow this many window_insets (1e-6 of the longest side): a typed cross_start / cross_end
# and a sum of many edge lengths still meet the window edge / the span (guide_tolerance)
GUIDE_TOLERANCE_INSETS = 1e3


def guide_tolerance(window) -> float:
    """[m] slack of a guide wall on a window face and of a port span's covered length: GUIDE_TOLERANCE_INSETS
    window_insets."""
    return GUIDE_TOLERANCE_INSETS * window_inset(window)


def transverse_wavenumbers(numbers, width, free_walls=CLAMPED_WALLS) -> np.ndarray:
    """k_n [rad/m] of profile numbers n (1-based) across a guide of width W [m] with free_walls (at start, at end)."""
    numbers = np.asarray(numbers, dtype=np.float64)
    if all(free_walls):
        raise ValueError('a guide with two free walls (symmetry on both sides) has a constant mode: not supported, '
                         'clamp or hold one wall')
    return (numbers - (0.5 if any(free_walls) else 0.0)) * math.pi / float(width)


def strip_profiles(coordinates, start, width, numbers, free_walls=CLAMPED_WALLS) -> np.ndarray:
    """phi_n(s) (len(numbers), *coordinates.shape) at s [m]: sin(k_n (s - start)), cos for a free wall at start."""
    numbers = np.asarray(numbers, dtype=np.float64)
    wavenumbers = transverse_wavenumbers(numbers, width, free_walls)
    phase = wavenumbers.reshape(-1, *([1] * np.ndim(coordinates))) * (np.asarray(coordinates) - float(start))
    return np.cos(phase) if free_walls[0] else np.sin(phase)


def unfolded_modes(mirror_walls, mode_count) -> tuple:
    """(unfolded mode numbers, signs) (mode_count,) of the half-guide modes k = 1.. for mirror_walls (sign or None at
    start, at end): one mirror wall +1 -> 2k - 1, -1 -> 2k (signed when the mirror is the start wall); else k, +1."""
    numbers = np.arange(1, int(mode_count) + 1)
    signs = np.ones(int(mode_count), dtype=np.int64)
    start, end = mirror_walls
    if (start is None) == (end is None):   # no mirror wall, or two (no single unfolding): the drawn numbering
        return numbers, signs
    even = (start if start is not None else end) > 0
    unfolded = 2 * numbers - 1 if even else 2 * numbers
    if start is not None:   # the image lies before s = 0: sin(m pi (s + W) / (2 W)) = sign x the half profile
        signs = np.where((numbers - (1 if even else 0)) % 2 == 0, 1, -1).astype(np.int64)
    return unfolded, signs


def folded_mode(mirror_walls, number):
    """(half-guide mode k, sign) of unfolded mode `number` for mirror_walls, None when that mode has the other parity
    about the mirror wall (it cannot enter the half guide)."""
    numbers, signs = unfolded_modes(mirror_walls, int(number))
    hits = np.nonzero(numbers == int(number))[0]
    if not hits.size:
        return None
    return int(hits[0]) + 1, int(signs[hits[0]])


class PortBase:
    """The guide fields MembranePort and PlatePort share (_init_guide): name, face, edges, start / width along the face,
    mode_count, merged incident modes, tension tolerance, mirror walls and their power factor, the medium record; the
    strip nodes of the edges (_edge_nodes, which also orders the edges along s: _edge_order)."""

    def _edge_nodes(self, mesh) -> np.ndarray:
        """Ascending node coordinates s [m] of the port edges along the face (the strip nodes); sets _edge_order (strip
        element k = edges[_edge_order[k]], the order of the per-edge media); ValueError unless the edges tile one
        interval once."""
        ends = mesh.points[mesh.edges[self.edges]][:, :, self.tangent_axis]
        lows, highs = ends.min(axis=1), ends.max(axis=1)
        order = np.argsort(0.5 * (lows + highs), kind='stable')
        if not np.array_equal(lows[order][1:], highs[order][:-1]):
            raise ValueError(f"port '{self.name}': its edges do not form one chain along {self.face} (overlap or gap)")
        self._edge_order = order
        return np.concatenate([lows[order][:1], highs[order]])

    def _init_guide(self, name, face, edges, start, width, mode_count, incidents, tension_tolerance, mirror_walls):
        """Check and keep the shared guide fields (ValueError naming the port)."""
        if not 1 <= int(mode_count):
            raise ValueError(f"port '{name}': mode_count must be >= 1, got {mode_count!r}")
        merged = {}
        for number, value in incidents:
            if not 1 <= int(number) <= int(mode_count):
                raise ValueError(f"port '{name}': an incident mode must lie in [1, mode_count = {mode_count}], got "
                                 f'{number!r}')
            merged[int(number)] = merged.get(int(number), 0.0) + complex(value)
        if not (math.isfinite(float(tension_tolerance)) and float(tension_tolerance) > 0.0):
            raise ValueError(f"port '{name}': tension_tolerance must be a finite value > 0, got {tension_tolerance!r}")
        self.name = str(name)
        self.face = face
        self.edges = np.asarray(edges, dtype=np.int64)
        self.start = float(start)
        self.width = float(width)
        self.tangent_axis = 1 if face[0] == 'x' else 0
        self.mode_count = int(mode_count)
        self.incidents = sorted(merged.items())   # [(mode, complex amplitude [m])]
        self.tension_tolerance = float(tension_tolerance)
        self.mirror_walls = tuple(None if wall is None else int(wall) for wall in mirror_walls)
        self.power_factor = 2.0 ** sum(wall is not None for wall in self.mirror_walls)   # touch factor
        self.tension_spread = math.nan   # largest relative tension spread over the port's elements (set with the medium)
        self.medium_warning = ''         # text when a shear above PORT_UNIFORM_RTOL is accepted
        self.positions = None            # int64 system dofs of the port (set at assembly)
        self._edge_order = None          # edges in s order (_edge_nodes)
        self._medium = None              # per-edge medium arrays (set_medium), in edges order
        self.twin = None                 # an earlier port with the same guide matrices (guide_modes.link_twin_guides)
        self._twin_guides = None         # (twin's guide, own guide) when linked

    def set_medium(self, *medium) -> None:
        """Per port edge (in `edges` order) medium arrays (MembranePort / PlatePort.set_medium); the guide is built now
        when the strip exists, else at the next assembly."""
        self._medium = tuple(np.asarray(values) for values in medium)
        self._guide, self._cached = None, None
        if self.strip is not None:
            self._build_guide()

    def _build_guide(self) -> None:
        """The guide of the strip and the medium (in strip element order: _edge_order); ValueError naming the port."""
        if self._medium is None:
            raise RuntimeError(f"port '{self.name}': medium not set before the assembly")
        try:
            self._guide = self._new_guide(*(values[self._edge_order] for values in self._medium))
        except ValueError as exc:
            raise ValueError(f"port '{self.name}': {exc}") from None
        self._cached = None


class MembranePort(StripPortTerms, PortBase):
    """Runtime of one film port: its face edges, guide start / width along the face [m], modes, incident modes
    [(half-guide mode, complex amplitude [m])], tension tolerance (largest shear |T_xy| / T_nn), free walls (at start,
    at end: even mirror faces), mirror walls (sign or None; power_factor 2 per mirror wall) and the sector drive scale
    (result extras); positions / the strip and its trace map are set at assembly, the medium (guide_modes.FilmGuide)
    by the physics per coefficient update."""

    def __init__(self, name, face, edges, start, width, mode_count, incident_mode=0, amplitude=0.0,
                 tension_tolerance=PORT_UNIFORM_RTOL, free_walls=CLAMPED_WALLS, incidents=None,
                 mirror_walls=(None, None), drive_scale=1.0):
        if incidents is None:
            incidents = [(int(incident_mode), amplitude)] if int(incident_mode) else []
        self._init_guide(name, face, edges, start, width, mode_count, incidents, tension_tolerance, mirror_walls)
        self.free_walls = tuple(bool(free) for free in free_walls)
        if all(self.free_walls):
            raise ValueError(f"port '{self.name}': a guide with two free walls (symmetry on both sides) has a constant "
                             'mode: not supported, clamp or hold one wall')
        self.drive_scale = float(drive_scale)
        self.strip = None           # guide_modes.FilmStrip (built at the first assembly: the edges are fixed)
        self._trace_map = None      # (n_free, len(positions)): L2 projection of the FE trace onto the free strip space
        self._guide = None          # guide_modes.FilmGuide (the medium of the cut)
        self._cached = None         # GuideModes of the last omega

    def assemble(self, dofs) -> None:
        """Positions (the system numbering = the active DofMap's edge dofs of the port), the trace map (the L2
        projection of the Lagrange trace onto the free film strip of the FE order on the port's edge nodes) and the
        guide of the medium set (set_medium: T_nn (1 + j eta), T_ss (1 + j eta) [N/m], rho_s [kg/m^2] per edge)."""
        if self.strip is None:
            self.strip = film_strip(self._edge_nodes(dofs.mesh), dofs.order,
                                    tuple(not free for free in self.free_walls))
        self.positions = np.unique(dofs.edge_dofs(self.edges)).astype(np.int64)
        projected = edge_trace_projection(dofs, self.edges, self.positions, self.strip.basis_at, self.tangent_axis)
        self._trace_map = np.linalg.solve(self.strip.mass, projected)
        self._build_guide()

    def _new_guide(self, tension_normal, tension_transverse, density):
        return film_guide(self.strip, tension_normal, tension_transverse, density)

    def _strip_modes(self, omega):
        return film_modes(self._guide, omega)


def port_result(amplitude_record, power_record) -> dict:
    """'xy' result vs frequency [Hz] of a port: harmonic_probe_result series mode_<n>_re / _im / _abs / _phase of the
    outgoing amplitudes [m], plus power_<n> [W], power_fraction_<n> = power_<n> / incident_power (NaN without an
    incident mode anywhere), incident_power [W] (every port's incident modes) and port_incident_power [W] (this
    port's, when recorded)."""
    result = harmonic_probe_result(amplitude_record)
    frequencies, powers = power_record.recorded()
    if not np.array_equal(frequencies, result['x']):
        raise RuntimeError('port result: the amplitude and power records hold different frequencies')
    incident = powers['incident_power'].real
    with np.errstate(divide='ignore', invalid='ignore'):
        for component in power_record.components:
            if component in ('incident_power', 'port_incident_power'):
                continue
            number = component.removeprefix('power_')
            values = powers[component].real
            result['series'][component] = values
            result['series_units'][component] = 'W'
            result['series'][f'power_fraction_{number}'] = np.where(incident > 0.0, values / incident, np.nan)
            result['series_units'][f'power_fraction_{number}'] = '1'
    result['series']['incident_power'] = incident
    result['series_units']['incident_power'] = 'W'
    if 'port_incident_power' in powers:
        result['series']['port_incident_power'] = powers['port_incident_power'].real
        result['series_units']['port_incident_power'] = 'W'
    result['y_label'] = amplitude_record.label
    return result


def port_edges(mesh, face, active, section=None) -> tuple:
    """(window edges of face with an active element inside the section, start [m], width [m], inner walls (at start, at
    end): an active face edge outside the section touches that end, i.e. the membrane edge continues beyond it) of a
    port; section (low, high) [m] along the face, None = the whole face. ValueError when no edge is kept, a section end
    lies strictly inside an active edge, or the kept edges do not form one contiguous cross-section."""
    edges = window_face_edges(mesh, face)
    pairs = mesh.edge_elements[edges]
    window = mesh.pml_faces == 0
    element = np.where(window[pairs[:, 0]], pairs[:, 0], pairs[:, 1])
    keep = (element >= 0) & np.asarray(active, dtype=bool)[np.maximum(element, 0)]
    edges = edges[keep]
    if not len(edges):
        raise ValueError(f'port on {face}: no membrane element (tension / areal density) touches that face')
    tangent = 1 if face[0] == 'x' else 0
    tolerance = guide_tolerance(mesh.window)
    ends = mesh.points[mesh.edges[edges]][:, :, tangent]
    lows, highs = ends.min(axis=1), ends.max(axis=1)
    inside = np.ones(len(edges), dtype=bool)
    if section is not None:
        low, high = (float(value) for value in section)
        if not high > low:
            raise ValueError(f'port on {face}: section end {high!r} must exceed its start {low!r}')
        for value, what in ((low, 'section_start'), (high, 'section_end')):
            straddling = (lows < value - tolerance) & (highs > value + tolerance)
            if straddling.any():
                raise ValueError(f'port on {face}: {what} = {value:.6g} m lies inside a mesh edge of the membrane on '
                                 'that face; put a mesh node there (a point object, or a shape corner on the face)')
        inside = (lows >= low - tolerance) & (highs <= high + tolerance)
        if not inside.any():
            raise ValueError(f'port on {face}: no membrane edge lies in its section [{low:.6g}, {high:.6g}] m')
    kept = edges[inside]
    start, end = float(lows[inside].min()), float(highs[inside].max())
    covered = float(np.sum(highs[inside] - lows[inside]))
    if abs(covered - (end - start)) > tolerance:
        raise ValueError(f'port on {face}: the membrane meets {"its section" if section is not None else "that face"} '
                         f'in more than one piece (covered {covered:.6g} m of the span {end - start:.6g} m); a port is '
                         'one guide cross-section: split it into one port per piece (section_start / section_end)')
    outside = ends[~inside]
    inner = tuple(bool(np.any(np.abs(outside - value) <= tolerance)) for value in (start, end))
    return kept, start, end - start, inner


class ModeProjector:
    """Located sample points of one mode projection (built once): samples(values) gives the field (len(positions),
    cross) at the sample points of full-numbering Lagrange values (linear, frequency-independent), project(samples)
    the complex (mode_count, len(positions)) a_n(p), apply(values) both. Film: the analytic profiles, set_free_walls
    switches them (solver, before the solve: the symmetry features may be applied after the projection). Plate
    (set_plate, module header): per position a least-squares fit by the numeric plate strip modes at the frequency of
    set_frequency."""

    def __init__(self, positions, basis, dofs, cross_axis, cross, cross_weights, cross_start, width, mode_count,
                 segment_edges, segment_elements):
        self.positions = positions                    # [m] along the guide axis
        self.cross_axis = int(cross_axis)             # 0 x / 1 y: the axis across the guide
        self._basis = basis                           # (points x cross, element basis) at the sample points
        self._dofs = dofs                             # full-numbering dofs of each sample point's element
        self._cross, self._cross_weights = cross, cross_weights   # [m] quadrature points / weights across the guide
        self.cross_start, self.width, self.mode_count = float(cross_start), float(width), int(mode_count)
        self.segment_edges = segment_edges            # [m] (segments + 1,) quadrature segment ends across the guide
        self.segment_elements = segment_elements      # int64 (len(positions), segments) mesh element at each midpoint
        self.mirror_walls = (None, None)              # sign or None at cross_start / cross_end (set by the solver)
        self.free_walls = None
        self._weighted_profiles = None                # film (mode_count, cross): (2 / W) phi_n(s) x quadrature weight
        self.plate = False                            # plate strip modes (set_plate)
        self.plate_walls = None                       # strip wall kinds of a plate projection (set by the solver)
        self._plate = None                            # (guides, guide index per position, profiles_of)
        self._plate_omega = None                      # omega [rad/s] of the plate profiles (len(positions), n, cross)
        self.set_free_walls(CLAMPED_WALLS)

    def set_plate(self, guides, guide_of_position, profiles_of) -> None:
        """Project onto plate strip modes: guides (distinct cuts), the guide index of each position, profiles_of(guide,
        omega, count, cross, cross_weights) -> (count, cross) least-squares weights (plate_ports.
        plate_projection_profiles); the profiles follow at the next set_frequency."""
        self.plate = True
        self._plate = (list(guides), np.asarray(guide_of_position, dtype=np.int64), profiles_of)
        self._plate_omega = None
        self._weighted_profiles = None

    def set_free_walls(self, free_walls) -> None:
        """Profiles of a guide with free_walls (at cross_start, at cross_end): ports.strip_profiles (film only)."""
        free_walls = tuple(bool(free) for free in free_walls)
        if free_walls == self.free_walls or self.plate:
            self.free_walls = free_walls
            return
        profiles = strip_profiles(self._cross, self.cross_start, self.width, np.arange(1, self.mode_count + 1),
                                  free_walls)   # (n, c)
        self._weighted_profiles = (2.0 / self.width) * profiles * self._cross_weights[None, :]
        self.free_walls = free_walls

    def set_frequency(self, omega) -> None:
        """Plate profiles at omega [rad/s] (one strip eigenproblem per distinct guide; kept while omega is unchanged);
        nothing for a film projection."""
        if not self.plate or self._plate_omega == float(omega):
            return
        guides, guide_of_position, profiles_of = self._plate
        profiles = np.stack([profiles_of(guide, float(omega), self.mode_count, self._cross, self._cross_weights)
                             for guide in guides])                           # (guides, n, cross)
        self._weighted_profiles = profiles[guide_of_position]               # (positions, n, cross)
        self._plate_omega = float(omega)

    def samples(self, values) -> np.ndarray:
        """Complex field (len(positions), cross) at the sample points of full-numbering values."""
        field = np.einsum('kn,kn->k', self._basis, np.asarray(values)[self._dofs])
        return field.reshape(self.positions.size, -1)

    def project(self, samples) -> np.ndarray:
        """Complex (mode_count, len(positions)) a_n(p) of samples (a plate projection: after set_frequency)."""
        if self._weighted_profiles is None:
            raise RuntimeError('mode projection: plate strip profiles not set (set_frequency before projecting)')
        if self.plate:
            return np.einsum('pnc,pc->np', self._weighted_profiles, samples)
        return np.einsum('nc,pc->np', self._weighted_profiles, samples)

    def apply(self, values) -> np.ndarray:
        return self.project(self.samples(values))


class ProjectionRecord:
    """Complex (mode_count, points) projections per solved frequency [Hz] (a repeated frequency replaces its row, as
    core.harmonic_probe)."""

    def __init__(self):
        self._frequencies = []
        self._rows = []

    def __len__(self):
        return len(self._frequencies)

    def clear(self):
        self._frequencies.clear()
        self._rows.clear()

    def record(self, frequency, projection):
        frequency = float(frequency)
        for index, recorded in enumerate(self._frequencies):
            if abs(recorded - frequency) <= FREQUENCY_MATCH_RTOL * max(abs(recorded), abs(frequency)):
                self._rows[index] = np.array(projection, dtype=np.complex128)
                return
        self._frequencies.append(frequency)
        self._rows.append(np.array(projection, dtype=np.complex128))

    def recorded(self) -> tuple:
        """(frequencies float64 ascending [Hz], complex128 (n_frequencies, mode_count, points))."""
        order = np.argsort(np.asarray(self._frequencies, dtype=np.float64), kind='stable')
        return (np.asarray(self._frequencies, dtype=np.float64)[order],
                np.stack([self._rows[index] for index in order]))


def mode_projector(mesh, full_dofs, guide_axis, cross_start, cross_end, positions, mode_count) -> ModeProjector:
    """ModeProjector of a_n(p) = (2 / W) int_cross w(p, s) phi_n(s) ds at positions p [m] along guide_axis (0 x / 1 y),
    W = cross_end - cross_start, clamped-wall profiles until set_free_walls; composite Gauss across (exact for the P2
    trace up to the profile's smoothness). ValueError when a sample point lies outside the mesh."""
    width = float(cross_end) - float(cross_start)
    if not width > 0.0:
        raise ValueError(f'mode projection: cross-section end {cross_end!r} must exceed its start {cross_start!r}')
    segments = max(PROJECTION_MIN_SEGMENTS, PROJECTION_SEGMENTS_PER_MODE * int(mode_count))
    t, weights = gauss_line(PROJECTION_DEGREE)
    edges = np.linspace(float(cross_start), float(cross_end), segments + 1)
    cross = (edges[:-1, None] + np.diff(edges)[:, None] * t[None, :]).ravel()
    cross_weights = (np.diff(edges)[:, None] * weights[None, :]).ravel()
    positions = np.asarray(positions, dtype=np.float64).ravel()
    points = np.empty((positions.size, cross.size, 2))
    points[:, :, guide_axis] = positions[:, None]
    points[:, :, 1 - guide_axis] = cross[None, :]
    location = locator(mesh, full_dofs.geometry_order).locate(points.reshape(-1, 2))
    elements = np.asarray(location.element, dtype=np.int64)
    if (elements < 0).any():
        raise ValueError(f'mode projection: {int((elements < 0).sum())} sample points lie outside the mesh')
    basis = lagrange_values(full_dofs.order, location.reference)
    positions_of = full_dofs.element_position[elements]
    middles = np.empty((positions.size, segments, 2))   # the cut's element per segment (plate strip media)
    middles[:, :, guide_axis] = positions[:, None]
    middles[:, :, 1 - guide_axis] = 0.5 * (edges[:-1] + edges[1:])[None, :]
    segment_elements = np.asarray(locator(mesh, full_dofs.geometry_order).locate(middles.reshape(-1, 2)).element,
                                  dtype=np.int64).reshape(positions.size, segments)
    return ModeProjector(positions, basis, full_dofs.element_dofs[positions_of], 1 - guide_axis, cross, cross_weights,
                         cross_start, width, mode_count, edges, segment_elements)
