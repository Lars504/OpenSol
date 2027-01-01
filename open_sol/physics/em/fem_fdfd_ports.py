"""Slab-mode ports of em_fdfd_ez / em_fdfd_hz on triangles: the port line cut from the mesh, FEMModeSource and
FEMModeMonitor (the feature classes of fdfd_ports with finite-element loads and readings). Host numpy."""
# A port is a line inside the window (not a modal boundary condition: the field passes through, a source launches one
# way only). Its mode u_+- = phi(y) e^{-+j k s} (s along the normal, from the line) solves slab_modes on fine cells that
# follow the elements the line cuts. chi(s) = the C2 step 0 -> 1 over a strip of width w centred on the line, T the
# stiffness tensor of fem_fdfd, a(u, v) = int T grad u . grad v - k0^2 m u v (0 for u = u_+- in the straight guide):
#   a(chi u_+-, v) = int chi'(s) T_nn (u_+- dv/dn - v du_+-/dn) dA =: W_+-(v)
# Load of a source: W_+ (field chi u_+: nothing upstream) toward +normal, -W_- (field (1 - chi) u_-) toward -normal. The
# discrete solution is then the Galerkin projection of that field: the backward wave falls as h^(2 p). A field a_+ u_+ +
# a_- u_- on the strip has W_-(u) = -2 j k N a_+ and W_+(u) = 2 j k N a_-, N = int T_nn phi^2 dy: a monitor reads the
# vector its source would load, so S_ij = S_ji to round-off (complex symmetric operator).
# w = half a wavelength in the densest medium of the line. A strip that leaves the window, touches eps_xy, or whose
# media differ much from the line's is refused; a small difference (a coupled temperature) warns.
import math
import weakref

import numpy as np

from ...core.constants import C0
from ...fem.elements import element_geometry, lagrange_basis, physical_gradients
from ...fem.fixed_pattern import scatter_add
from ...fem.quadrature import subdivided_rule
from .fdfd_ports import HarmonicModeMonitor, ModeSourcePhasor
from .fem_fdfd import _ESSENTIAL_FACES, _coefficients
from .mode_ports import _DIRECTIONS, PortLine, _check_mode_number
from .slab_modes import SlabLine, _bilinear_weight

STRIP_WAVELENGTHS = 0.5       # strip width over lambda / (largest index on the line)
_CELLS_PER_WAVELENGTH = 400   # slab cells per wavelength in the densest medium of the line
_MERGED_CUT = 1e-3            # pieces of the line shorter than this x the longest one merge (slivers)
_STRIP_RULE = (6, 2)          # (degree, subdivisions) of quadrature.subdivided_rule on the strip elements
_MEDIUM_WARNING = 1e-3        # mode-weighted relative difference of the strip's media from the line's: warning ...
_MEDIUM_LIMIT = 0.1           # ... and refusal
_METAL_LIMIT = 1e-2            # share of the mode's peak field allowed where the strip holds PEC
_NOT_STRAIGHT = 'the guide must run straight and unchanged across that strip'


def _line_cuts(mesh, along, position):
    """(cut coordinates (n + 1,) along the axis `along` (0 / 1) [m], element of each piece (n,)) of the mesh line at
    `position` across it; a line on mesh edges takes the elements on its upper side."""
    corners = mesh.points[mesh.triangles]
    across = corners[..., 1 - along] - position
    span = float(np.ptp(mesh.points[:, 1 - along]))
    across = np.where(np.abs(across) < 1e-9 * span, -1e-9 * span, across)   # nodes on the line count as below it
    cut = np.flatnonzero((across.min(axis=1) < 0.0) & (across.max(axis=1) > 0.0))
    coordinates = np.empty((cut.size, 2))
    signs, coordinate, height = across[cut] > 0.0, corners[cut][..., along], across[cut]
    count = signs.sum(axis=1)
    apex = np.argmax(signs == (count == 1)[:, None], axis=1)   # the corner alone on its side
    rows = np.arange(cut.size)
    for column, step in enumerate((1, 2)):
        other = (apex + step) % 3
        share = height[rows, apex] / (height[rows, apex] - height[rows, other])
        coordinates[:, column] = coordinate[rows, apex] + share * (coordinate[rows, other] - coordinate[rows, apex])
    coordinates.sort(axis=1)
    order = np.argsort(coordinates.sum(axis=1))
    coordinates, cut = coordinates[order], cut[order]
    widths = np.diff(coordinates, axis=1)[:, 0]   # an element that only touches the line with a corner: ~ 0
    keep = widths > _MERGED_CUT * widths.max()
    coordinates, cut = coordinates[keep], cut[keep]
    return np.concatenate((coordinates[:1, 0], 0.5 * (coordinates[1:, 0] + coordinates[:-1, 1]),
                           coordinates[-1:, 1])), cut


class TrianglePortLine(PortLine):
    """PortLine of a line on a triangle mesh: fine slab cells inside the elements it cuts (materials per element at
    omega), through the PML ring at a cpml window edge, wall conditions at the others; strip(...) = the quadrature of
    the ports' smooth step about it. `along` = the index 0 / 1 of the axis along the line."""

    def __init__(self, physics, axis, position, span, label):
        if axis not in ('x', 'y'):
            raise ValueError(f"{label} axis must be 'x' or 'y', got {axis!r}")
        if span is None or len(span) != 2:
            raise ValueError(f'{label} needs span = (start, end) along the line [m], got {span!r}')
        mesh, config = physics.mesh, physics.boundary_config
        self._physics = weakref.proxy(physics)
        self.polarization = physics.polarization
        self.axis, self.normal = axis, 'y' if axis == 'x' else 'x'
        self.along = along = 'xy'.index(axis)
        self.position = float(position)
        self.span = tuple(sorted(float(value) for value in span))
        self.label = (f"{label.lower()} on the {'horizontal' if axis == 'x' else 'vertical'} line at {self.normal} = "
                      f'{self.position:.4g} m')
        window = np.asarray(mesh.window, dtype=np.float64).reshape(2, 2)
        low, high = window[:, along]
        self._normal_window = window[:, 1 - along]
        tolerance = 1e-9 * (high - low)
        if not (low - tolerance <= self.span[0] < self.span[1] <= high + tolerance
                and self._normal_window[0] < self.position < self._normal_window[1]):
            raise ValueError(f'{self.label}: the line {self.span[0]:.4g} .. {self.span[1]:.4g} m along {axis} must lie '
                             'inside the window')
        ends = (self.span[0] <= low + tolerance, self.span[1] >= high - tolerance)
        self.lo_end = self.hi_end = 'neumann'
        self.lo_kind = self.hi_kind = 'truncated'
        cuts, elements = _line_cuts(mesh, along, self.position)
        if getattr(config, f'periodic_{axis}'):
            if all(ends):
                self.lo_end = self.hi_end = self.lo_kind = self.hi_kind = 'periodic'
                if getattr(config, f'bloch_{axis}') and getattr(config, f'bloch_k{axis}') != 0.0:
                    raise ValueError(f'{self.label}: the line spans the whole {axis} period with Bloch k{axis} != 0, '
                                     'whose port mode is not available; shorten the line to the guide (truncated ends) '
                                     f'or set bloch_k{axis} = 0')
        else:
            kinds = []
            for side, at_window in zip(('lo', 'hi'), ends):
                face = getattr(config, f'{axis}_{side}')
                end = 'odd' if face in _ESSENTIAL_FACES[self.polarization] else 'neumann'   # wall on the end face
                kinds.append((end, 'pml' if face.value == 'cpml' else 'wall') if at_window
                             else ('neumann', 'truncated'))
            (self.lo_end, self.lo_kind), (self.hi_end, self.hi_kind) = kinds
        first = cuts[0] if self.lo_kind == 'pml' else self.span[0]
        last = cuts[-1] if self.hi_kind == 'pml' else self.span[1]
        inside = (cuts[1:] > first + tolerance) & (cuts[:-1] < last - tolerance)
        elements = elements[inside]
        self._cuts = np.concatenate(([first], cuts[1:-1][inside[1:] & inside[:-1]], [last]))
        self._cut_elements = elements
        self.cell_faces = None     # (m + 1,) [m] of the slab cells, fixed at the first solve (mode tracking)
        self._last_solve = None
        self._strip = None         # (dof map, width, quadrature) of the last strip()

    # --- PortLine interface ---

    def _rows(self, omega):
        """(cell_weight, index_term, eps of the E across the line (hz), PEC) of SlabLine per cut element at omega."""
        materials = self._physics.port_materials(omega)
        elements = self._cut_elements
        mu, pec = np.asarray(materials.mu)[elements], np.asarray(materials.pec)[elements]
        if self.polarization == 'ez':
            eps = np.asarray(materials.eps)[elements]
            return np.stack((mu, eps * mu, mu, pec))
        tensor = np.asarray(materials.eps)[elements]
        if np.any(tensor[~pec, 0, 1] != 0.0):
            raise ValueError(f'{self.label}: the line crosses a medium with eps_xy, whose slab mode is not available; '
                             'put the line in an unrotated medium')
        transverse, longitudinal = tensor[:, self.along, self.along], tensor[:, 1 - self.along, 1 - self.along]
        # E along the line is the transverse partner of H_z; the E across it weighs the faces of the line
        return np.stack((transverse, transverse * mu, longitudinal, pec))

    def read_materials(self, physics, omega=None):
        self._rows_omega = float(omega)
        self._cached_rows = (self._rows(omega), [])

    def _build_cells(self, index):
        """Slab cells no wider than lambda / (index _CELLS_PER_WAVELENGTH) inside every piece of the line."""
        widest = 2.0 * math.pi * C0 / self._rows_omega / (index * _CELLS_PER_WAVELENGTH)
        counts = np.maximum(np.ceil(np.diff(self._cuts) / widest).astype(np.int64), 1)
        pieces = np.repeat(np.arange(counts.size), counts)
        within = np.arange(pieces.size) - np.repeat(np.cumsum(counts) - counts, counts)
        faces = self._cuts[pieces] + np.diff(self._cuts)[pieces] * within / counts[pieces]
        self.cell_faces, self._pieces = np.append(faces, self._cuts[-1]), pieces
        self.cell_centres = centres = 0.5 * (self.cell_faces[1:] + self.cell_faces[:-1])
        self.cell_widths = np.diff(self.cell_faces)
        self.solve_range = (0, pieces.size)
        self.span_cells = (int(np.searchsorted(centres, self.span[0])), int(np.searchsorted(centres, self.span[1])))

    def forget_solves(self):
        """Forget the last solve and the cells it chose: the next one starts as the first (a rerun of the build)."""
        self.cell_faces = self._last_solve = self._strip = None

    @property
    def last_line(self):
        """SlabLine of the last solve_modes."""
        return self._last_solve[3]

    def slab_line(self, omega):
        """SlabLine at omega [rad/s] (rows of the last read_materials, or read afresh at another omega)."""
        rows = self._cached_rows[0] if float(omega) == self._rows_omega else self._rows(omega)
        if self.cell_faces is None:
            self._build_cells(self.largest_index)
        faces, pieces = self.cell_faces, self._pieces
        weight, index_term, across, pec = rows[:, pieces]
        active = pec == 0.0
        if not active.any():
            raise ValueError(f'{self.label}: the whole line lies in PEC')
        safe = np.where(active, weight, 1.0)
        half = 0.5 * self.cell_widths
        periodic = self.lo_end == 'periodic'
        lower = np.concatenate(([pieces.size - 1 if periodic else 0], np.arange(pieces.size)))   # cells beside a face
        upper = np.concatenate((np.arange(pieces.size), [0 if periodic else pieces.size - 1]))
        spacing = half[lower] + half[upper]
        if self.polarization == 'ez':   # conductance of two half cells in series: nu = 1 / mu
            resistance = half[lower] * safe[lower] + half[upper] * safe[upper]
            wall = active[lower] != active[upper]          # E_z = 0 on a PEC face: the half cell beside it only
            own = np.where(active[lower], lower, upper)
            resistance = np.where(wall, half[own] * safe[own], resistance)
            face_weight = spacing / resistance
        else:                           # 1 / eps of the E across the line's faces, in series; PEC faces carry no flux
            eps = np.where(active, across, 1.0)
            face_weight = np.where(active[lower] & active[upper],
                                   spacing / (half[lower] * eps[lower] + half[upper] * eps[upper]), 0.0)
        return SlabLine(polarization=self.polarization, cell_widths=self.cell_widths,
                        cell_stretch=self._stretch(self.cell_centres, omega), cell_weight=weight,
                        index_term=index_term, active=active, face_inverse_spacing=1.0 / spacing,
                        face_stretch=self._stretch(faces, omega), face_weight=face_weight,
                        lo_end=self.lo_end, hi_end=self.hi_end)

    @property
    def largest_index(self) -> float:
        """Largest Re sqrt(eps mu) of the line's media at the omega last read."""
        _, index_term, _, pec = self._cached_rows[0]
        return max(float(np.sqrt(index_term[pec == 0.0]).real.max(initial=0.0)), 1e-3)

    def _stretch(self, coordinates, omega):
        points = np.empty((coordinates.size, 2))
        points[:, self.along], points[:, 1 - self.along] = coordinates, self.position
        return self._physics.port_layout(omega).ring.stretch(points, omega)[self.along]

    def placement_warnings(self, face, role):
        return []   # the strip is judged with the mode on it (_medium_warnings)

    # --- the strip of the smooth step ---

    def strip_width(self) -> float:
        """Width w [m] of the smooth step at the omega last read; ValueError when it leaves the window."""
        width = STRIP_WAVELENGTHS * 2.0 * math.pi * C0 / (self._rows_omega * self.largest_index)
        room = 2.0 * min(self.position - self._normal_window[0], self._normal_window[1] - self.position)
        if width > room * (1.0 + 1e-9):
            raise ValueError(f'{self.label}: a port on triangles acts over a strip of half a wavelength in the densest '
                             f'medium of the line, {width:.4g} m wide and centred on it, and only {room:.4g} m fit '
                             f'inside the window; move the line at least {0.5 * width:.4g} m from the window edge')
        return width

    def box(self) -> tuple:
        """((lo, hi) along the line, (lo, hi) across it) [m] of the strip at the omega last read."""
        half = 0.5 * self.strip_width()
        return self.span, (self.position - half, self.position + half)

    def strip(self, layout) -> dict:
        """Quadrature of the strip elements of the layout: elements, their dofs, points (m, q, 2), weights chi' w dA,
        basis values (q, n) and normal derivatives (m, q, n), centroids along the line of its PEC elements."""
        width = self.strip_width()
        if self._strip is not None and self._strip[0] is layout.dofs and self._strip[1] == width:
            return self._strip[2]
        mesh, dofs = layout.mesh, layout.dofs
        corners = mesh.points[mesh.triangles]
        across, along = corners[..., 1 - self.along] - self.position, corners[..., self.along]
        touched = ((across.min(axis=1) < 0.5 * width) & (across.max(axis=1) > -0.5 * width)
                   & (along.min(axis=1) < self._cuts[-1]) & (along.max(axis=1) > self._cuts[0]))
        pec = np.flatnonzero(touched & (dofs.element_position < 0))
        elements = np.flatnonzero(touched & (dofs.element_position >= 0))
        rule = subdivided_rule(*_STRIP_RULE)
        reference = np.broadcast_to(rule.points, (elements.size,) + rule.points.shape)
        geometry = element_geometry(mesh, elements, reference, dofs.geometry_order)
        values, gradients = lagrange_basis(layout.order, rule.points)
        gradients = physical_gradients(gradients, geometry.inverse)
        t = np.clip((geometry.points[..., 1 - self.along] - self.position) / width + 0.5, 0.0, 1.0)
        weights = 30.0 * (t * (1.0 - t)) ** 2 / width * rule.weights * np.abs(geometry.determinant)
        strip = {'elements': elements, 'dofs': dofs.element_dofs[dofs.element_position[elements]],
                 'points': geometry.points, 'weights': weights, 'values': np.asarray(values),
                 'derivatives': gradients[..., 1 - self.along], 'pec_coordinates': along[pec].mean(axis=1)}
        self._strip = (layout.dofs, width, strip)
        return strip


class PortVectors:
    """W_+ and W_- (module header; complex full-dof vectors, `vectors` by the sign of the direction) of one mode of a
    TrianglePortLine at omega, `norm` = 2 j k N and the `warnings` on the strip's media; ValueError when the guide is
    not straight there."""

    def __init__(self, port, line, mode, layout, materials, omega):
        strip = port.strip(layout)
        elements, points, across = strip['elements'], strip['points'], 1 - port.along
        coordinate = points[..., port.along]
        cells = np.clip(np.searchsorted(port.cell_faces, coordinate, side='right') - 1, 0, port.solve_range[1] - 1)
        stiffness, mass = _coefficients(layout, materials, omega)
        tensor = stiffness(points, elements)
        if np.any(tensor[..., 0, 1] != 0.0):
            raise ValueError(f'{port.label}: the strip of the port crosses a medium with eps_xy, which it cannot '
                             'handle; put the line in an unrotated medium')
        normal = tensor[..., across, across]
        profile = _profile_at(port, line, mode, coordinate)
        self.warnings = _medium_warnings(port, line, mode, strip, cells, strip['weights'] * np.abs(profile) ** 2,
                                         normal, mass(points, elements))
        k = complex(mode.k)
        phase = np.exp(-1j * k * (points[..., across] - port.position))
        self.vectors = {}
        for sign, travelling in ((1.0, phase), (-1.0, 1.0 / phase)):
            field = strip['weights'] * normal * profile * travelling
            local = np.einsum('mq,mqn->mn', field, strip['derivatives']) + 1j * sign * k * (field @ strip['values'])
            vector = np.zeros(layout.dofs.n_dofs, dtype=np.complex128)
            scatter_add(vector, strip['dofs'], local)
            self.vectors[sign] = vector
        self.norm = 2j * k * complex(np.sum(np.asarray(mode.profile) ** 2 * _bilinear_weight(line)))


def _profile_at(port, line, mode, coordinate):
    """The mode profile at coordinates [m] along the port line, linear between the cell centres, 0 beyond its ends."""
    active = np.asarray(line.active)
    centres, values = port.cell_centres[active], np.asarray(mode.profile)[active]
    faces = port.cell_faces
    if port.lo_end == 'periodic':
        return np.interp(coordinate, centres, values, period=faces[-1] - faces[0])
    inside = (coordinate >= faces[0]) & (coordinate <= faces[-1])
    return np.where(inside, np.interp(coordinate, centres, values), 0.0)


def _medium_warnings(port, line, mode, strip, cells, intensity, normal, mass):
    """Warning above _MEDIUM_WARNING for the difference of the strip's media (T_nn, mass at its points) from those of
    the line's `cells`, weighted with the mode `intensity`; ValueError above _MEDIUM_LIMIT or for PEC in the mode."""
    stretch, active = np.asarray(line.cell_stretch), np.asarray(line.active)
    weight = np.where(active, line.cell_weight, 1.0)
    difference = 0.0
    for own, reference in ((normal, stretch / weight), (mass, stretch * line.index_term / weight)):
        reference = reference[cells]
        difference = max(difference, float(np.sum(intensity * np.abs(own - reference))
                                           / np.sum(intensity * np.abs(reference))))
    magnitude = np.where(active, np.abs(np.asarray(mode.profile)), 0.0)
    metal = np.clip(np.searchsorted(port.cell_faces, strip['pec_coordinates'], side='right') - 1, 0, active.size - 1)
    reach = f'within {0.5 * port.strip_width():.4g} m of the line'
    if difference > _MEDIUM_LIMIT or np.any(magnitude[metal] > _METAL_LIMIT * magnitude.max()):
        raise ValueError(f'{port.label}: other media or metal lie in the mode {reach} (relative difference '
                         f'{difference:.2g}); {_NOT_STRAIGHT}: move the line')
    if difference > _MEDIUM_WARNING:
        return [f'{port.label}: the media {reach} differ from those on it by {difference:.2g} (relative, weighted with '
                f'the mode), so about that share of the amplitude is launched or read wrongly; {_NOT_STRAIGHT}']
    return []


class FEMModeSource(ModeSourcePhasor):
    """ModeSourcePhasor on triangles: load(physics, system) of its mode (module header) at the launch amplitude."""

    def __init__(self, physics, axis, position, span, power, mode_number, direction, phase):
        if direction not in _DIRECTIONS:
            raise ValueError(f'mode source direction must be one of {_DIRECTIONS}, got {direction!r}')
        self.port = TrianglePortLine(physics, axis, position, span, 'Mode source')
        self.axis, self.position, self.span = axis, self.port.position, self.port.span
        self.mode_number = _check_mode_number(mode_number)
        self.direction = direction
        self.warnings = []
        self.modes = self.mode = self.solved_omega = None
        self.interface_face = self._normal_spacing = self._table = None
        self.set_amplitude(power, phase)

    def clear(self):
        """For a rerun of the kept build: the next solve chooses the cells of the line again."""
        self.port.forget_solves()
        self.modes = self.mode = self.solved_omega = self._table = None

    def _store_incident(self):
        return   # load() scales the unit vector

    def load(self, physics, system):
        """Complex (n_unknowns,) load; the mode is solved at system.omega first (the last one again when nothing on the
        line changed)."""
        line = self._solved_line(physics, system.omega)
        vectors = PortVectors(self.port, line, self.mode, system.layout, system.materials, system.omega)
        sign = 1.0 if self.direction == 'positive' else -1.0
        return system.layout.reduced_load(sign * self.incident_amplitude * vectors.vectors[sign])

    def _solved_line(self, physics, omega):
        self.solve(physics, omega)
        return self.port.last_line

    def check(self, physics, omega):
        """Solve the mode at omega and judge the strip (finalize): the port's warnings; ValueError as PortVectors."""
        line = self._solved_line(physics, omega)
        self.warnings = self.warnings + PortVectors(self.port, line, self.mode, physics.port_layout(omega),
                                                    physics.port_materials(omega), omega).warnings


class FEMModeMonitor(HarmonicModeMonitor):
    """HarmonicModeMonitor on triangles: amplitudes of its mode read from the coefficients of a solution."""

    def __init__(self, physics, axis, position, span, mode_number):
        self.port = TrianglePortLine(physics, axis, position, span, 'Mode monitor')
        self.axis, self.position, self.span = axis, self.port.position, self.port.span
        self.mode_number = _check_mode_number(mode_number)
        self.warnings = []
        self.measuring_face = self._normal_spacing = None
        self.line = self.mode = self.solved_omega = None
        self._records = {}

    def clear(self):
        super().clear()
        self.port.forget_solves()

    def record(self, physics, system):
        a_positive, a_negative = self.read(physics, system, physics.solution)
        port_overlap(self, physics.sources)   # at this omega: a longer wave widens the strips
        self._records[float(system.omega)] = (a_positive, a_negative, complex(self.mode.n_eff))

    def read(self, physics, system, coefficients) -> tuple:
        """(a_positive, a_negative) of the mode at system.omega in full dof coefficients; nothing is recorded."""
        self.solve(physics, system.omega)
        vectors = PortVectors(self.port, self.line, self.mode, system.layout, system.materials, system.omega)
        return (complex(vectors.vectors[-1.0] @ coefficients / -vectors.norm),
                complex(vectors.vectors[1.0] @ coefficients / vectors.norm))

    def check(self, physics, omega):
        """FEMModeSource.check of the monitor."""
        self.solve(physics, omega)
        self.warnings = self.warnings + PortVectors(self.port, self.line, self.mode, physics.port_layout(omega),
                                                    physics.port_materials(omega), omega).warnings


def port_overlap(monitor, sources):
    """ValueError when a mode monitor's strip meets that of another source line or holds a point source (x, y)."""
    (along_lo, along_hi), (across_lo, across_hi) = monitor.port.box()
    for source in sources:
        if isinstance(source, FEMModeSource):
            other, across = source.port.box()
            if source.axis != monitor.axis:
                other, across = across, other
        else:
            point = (source.x, source.y)
            other, across = ((point[monitor.port.along],) * 2, (point[1 - monitor.port.along],) * 2)
        if along_lo <= other[1] and other[0] <= along_hi and across_lo < across[1] and across[0] < across_hi:
            raise ValueError(f'{monitor.port.label}: a source lies in the strip it reads the mode from, '
                             f'{across_hi - across_lo:.4g} m wide and centred on the line; move them further apart (a '
                             'mode source has such a strip too)')
