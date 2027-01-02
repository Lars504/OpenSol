"""Sound ports of pressure_acoustics (feature sound_port, frequency_response study): one outer face sends in a plane
wave and lets every wave of the guide or the periodic cell leave without reflection, with the power and the complex
amplitude of each. Host numpy, scipy inside functions; joined_solve puts the ports into the frequency's matrix."""
# Waves on a flat face with unit normal n out of a uniform lossless fluid (rho, c), exp(+j omega t): p = sum_h [a_h
# e^{+j kn_h d} + b_h e^{-j kn_h d}] psi_h(x_t), d the distance outward of the face, kn = sqrt(k^2 - k_t^2) (Re >= 0,
# Im <= 0: an evanescent wave decays outward); a_h arrives, b_h leaves. The psi_h are orthogonal on the face, N_h = int
# |psi_h|^2 ds, c_h = int p psi_h* ds / N_h = a_h + b_h, so
#   n . grad p / rho = sum_h (j kn_h / rho) (2 a_h - c_h) psi_h.
# In the weak form (fem.harmonic, a = 1 / rho) this adds sum_h D_h u_h u_h^H to the matrix and 2 j kn a / rho u_0 to the
# load, u_h,i = int phi_i psi_h ds, D_h = j kn_h / (rho N_h). Waves that are not listed see a hard wall: the last listed
# decaying ones must be weak (EDGE_SHARE). At a grazing order |kn| is kept above GRAZING k: D -> 0, a hard wall for
# that order, which carries no power there.
# psi_h: on a whole rectangular face products over the transverse axes, e^{-j k_t x} with k_t = k_bloch + 2 pi m / L
# along a periodic axis (x from the model's origin), cos(pi m (x - x_lo) / L) between rigid walls (PlaneWaves); on
# any other section of a rigid duct (part of the face behind an obstacle, a rotationally symmetric pipe) the modes of
# K_t psi = k_t^2 M_t psi on the face's own elements (SectionModes). Each has the largest value 1, so an amplitude is
# the peak pressure of its wave.
# The integrals u of plane waves have to be exact (wave_degree): with a few points per element a uniform pressure is not
# orthogonal to a wave that is short against the element, and a decaying one reflects it with its large |kn|. Exact ones
# make the decaying waves harmless however coarse the face is; a wave that carries power and that the face's elements
# cannot follow (CARRIED_MISFIT) is refused.
# Power of an amplitude: |a|^2 Re(kn) N / (2 omega rho) (x 2 pi axisymmetric, x 2 per
# even mirror plane beside the face); these add up to the driven power balance exactly.
import math

import numpy as np

from .joined_solve import PortBlock

ROLES = ('incident', 'incident_fixed_k', 'receiving')
INCIDENT_ROLES = ('incident', 'incident_fixed_k')
GRAZING = 1e-9                 # |kn| / k below which an order counts as grazing
UNIFORM_RTOL = 1e-6            # relative spread of rho and c on the face that still counts as one fluid (float32)
INTEGRAL_RTOL = 1e-12          # of the integrals of plane waves over an element of the face
CARRIED_MISFIT = 0.05          # power share of a wave the face's elements miss: 1.4 quadratic ones per wavelength
CHUNK_VALUES = 2 ** 22         # wave values at quadrature points evaluated at once (64 MB)
EDGE_SHARE = 0.02              # amplitude of the last listed decaying orders over the largest one: above it a warning
MAX_SECTION_DOFS = 5000        # pressure unknowns on the face of a dense section mode solve (about a minute)
MAX_WAVES = 400                # waves of one port: more means a cell of many wavelengths, a dense border


def order_tag(numbers, axes) -> str:
    """'x0', 'xn1', 'x1_y0': the order numbers along the transverse axes ('n' for a minus sign)."""
    return '_'.join(f"{axis}{'n' if number < 0 else ''}{abs(number)}" for axis, number in zip(axes, numbers))


def wave_degree(phase) -> int:
    """Degree of the polynomial that follows e^{j s}, |s| <= phase, to INTEGRAL_RTOL."""
    degree, error = 0, phase
    while error > INTEGRAL_RTOL:   # 2 (phase / 2)^(d + 1) / (d + 1)!
        degree += 1
        error *= 0.5 * phase / (degree + 1)
    return degree


class PlaneWaves:
    """Products of Bloch waves and duct cosines over a whole rectangular face (module header). trace_of(degree): (q,
    axes) face quadrature points and CSR (face dofs x q), exact to that degree; reach [m]: the largest distance of a
    point of an element of the face from its centre; mass: the face's mass matrix; label: of the port."""

    def __init__(self, axes, low, lengths, periodic, trace_of, reach, mass, label):
        self.axes, self.low, self.lengths = tuple(axes), tuple(low), tuple(lengths)
        self.periodic = tuple(periodic)
        self.trace_of, self.reach, self.mass, self.label = trace_of, float(reach), mass, label
        self.numbers = None
        self._ranges = self._trace = self._checked = None

    def check(self, k, bloch) -> None:
        """ValueError when a wave that carries power at wavenumber k [rad/m] does not fit the elements of the face."""
        if self._checked == (k, tuple(bloch)):
            return
        from scipy.sparse.linalg import splu
        wavenumbers, vectors, norms = self.at(bloch)
        carrying = np.sum(wavenumbers ** 2, axis=1) < k * k
        vectors = vectors[:, carrying].astype(np.complex128)
        kept = np.sum(vectors.conj() * splu(self.mass.tocsc().astype(np.complex128)).solve(vectors), axis=0).real
        missed = 1.0 - kept / norms[carrying]
        if missed.size and missed.max() > CARRIED_MISFIT:
            tag = np.array(self.tags)[carrying][int(np.argmax(missed))]
            raise ValueError(f'{self.label}: the elements of the face cannot follow the wave {tag}, which carries '
                             f'sound at the highest frequency (they miss {100.0 * missed.max():.0f} % of its power): '
                             'refine the mesh at the port')
        self._checked = (k, tuple(bloch))

    def select(self, k, bloch, extra) -> None:
        """Widen the order numbers to every propagating one at wavenumber k [rad/m] and `extra` more on each side."""
        ranges = []
        for axis, (length, wraps) in enumerate(zip(self.lengths, self.periodic)):
            if wraps:
                step = 2.0 * math.pi / length
                low = min(math.ceil((-k - bloch[axis]) / step), 0) - extra
                high = max(math.floor((k - bloch[axis]) / step), 0) + extra
            else:
                low, high = 0, int(k * length / math.pi) + extra
            if self._ranges is not None:
                low, high = min(low, self._ranges[axis][0]), max(high, self._ranges[axis][1])
            ranges.append((low, high))
        if ranges != self._ranges:
            self._ranges = ranges
            grids = np.meshgrid(*[np.arange(low, high + 1) for low, high in ranges], indexing='ij')
            self.numbers = np.stack([grid.ravel() for grid in grids], axis=1)

    @property
    def tags(self) -> list:
        return [order_tag(row, self.axes) for row in self.numbers.tolist()]

    @property
    def zero(self) -> int:
        """Row of the order (0, 0)."""
        return int(np.flatnonzero((self.numbers == 0).all(axis=1))[0])

    @property
    def outermost(self) -> np.ndarray:
        """Bool per order at the end of a range (the lowest cosine is no end)."""
        marked = np.zeros(len(self.numbers), dtype=bool)
        for axis, (low, high) in enumerate(self._ranges):
            marked |= (self.numbers[:, axis] == high) | (self.periodic[axis] & (self.numbers[:, axis] == low))
        return marked

    def at(self, bloch) -> tuple:
        """(k_t (h, axes) [rad/m], vectors u (face dofs, h), norms N (h,)) at the Bloch wavenumbers of the axes."""
        wavenumbers = np.empty(self.numbers.shape)
        norms = np.ones(len(self.numbers))
        factors = []
        for axis, (low, length, wraps) in enumerate(zip(self.low, self.lengths, self.periodic)):
            numbers, place = np.unique(self.numbers[:, axis], return_inverse=True)   # the factors of one axis once
            if wraps:
                k = bloch[axis] + 2.0 * math.pi * numbers / length
                norms *= length
            else:
                k = math.pi * numbers / length
                norms *= np.where(self.numbers[:, axis] == 0, length, 0.5 * length)
            wavenumbers[:, axis] = k[place]
            factors.append((low, wraps, k, place))
        return wavenumbers, self._integrals(wavenumbers, factors), norms

    def _integrals(self, wavenumbers, factors) -> np.ndarray:
        """int phi_i psi_h ds (face dofs, h): psi_h the product over the axes of e^{-j k x} or cos(k (x - low))."""
        degree = wave_degree(self.reach * float(np.sqrt(np.sum(wavenumbers ** 2, axis=1).max())))
        if self._trace is None or degree > self._trace[0]:
            points, trace = self.trace_of(degree)
            self._trace = (degree, points, trace.tocsc())
        _, points, trace = self._trace
        size = max(1, CHUNK_VALUES // len(wavenumbers))
        total = 0.0
        for start in range(0, len(points), size):
            part, values = points[start:start + size], 1.0
            for axis, (low, wraps, k, place) in enumerate(factors):
                angles = np.outer(part[:, axis] - (0.0 if wraps else low), k)
                values = values * (np.exp(-1j * angles) if wraps else np.cos(angles))[:, place]
            total = total + trace[:, start:start + size] @ values
        return total


class SectionModes:
    """Modes of a rigid duct on the face's own elements (module header): stiffness / mass CSR over the face dofs."""
    axes, periodic = (), ()
    numbers = None

    def __init__(self, stiffness, mass, label):
        self.stiffness, self.mass, self.label = stiffness, mass, label
        self._squares = self._shapes = None

    def _count(self, wanted) -> int:
        """wanted, at most the lower half of the discrete modes: the upper half is no mode of the section."""
        return min(wanted, (self.mass.shape[0] + 1) // 2)

    def check(self, k, bloch) -> None:
        """select refuses what the face cannot carry."""

    def select(self, k, bloch, extra) -> None:
        """Every propagating mode at wavenumber k [rad/m] and `extra` decaying ones; one dense solve, kept while it
        holds enough."""
        if self._squares is not None:
            if self._count(int(np.count_nonzero(self._squares < k * k)) + extra) <= self._squares.size:
                return
        from scipy.linalg import eigh
        size = self.mass.shape[0]
        if size > MAX_SECTION_DOFS:
            raise ValueError(f'{self.label}: the fluid on the port face has {size:,} pressure unknowns, and the modes '
                             f'of a section that is no whole rectangle are solved densely (limit {MAX_SECTION_DOFS:,}).'
                             ' Mesh the port end coarser')
        squares, shapes = eigh(self.stiffness.toarray(), self.mass.toarray())
        scale = float(squares[-1])
        if size > 1 and squares[1] <= 1e-9 * scale:
            raise ValueError(f'{self.label}: the fluid meets the port face in several separate pieces, each a duct of '
                             'its own: put the ports of separate ducts on separate faces')
        carrying = int(np.count_nonzero(squares < k * k))
        if carrying > (size + 1) // 2:
            raise ValueError(f'{self.label}: {carrying} waves carry sound through a face of {size} pressure unknowns, '
                             'which cannot follow them: refine the mesh there')
        count = self._count(carrying + extra)
        shapes = shapes[:, :count]
        peaks = shapes[np.argmax(np.abs(shapes), axis=0), np.arange(count)]
        self._squares, self._shapes = np.maximum(squares[:count], 0.0), shapes / peaks
        self._squares[0] = 0.0   # the plane wave

    @property
    def tags(self) -> list:
        return [f'm{index + 1}' for index in range(self._squares.size)]

    zero = 0

    @property
    def outermost(self) -> np.ndarray:
        return np.arange(self._squares.size) == self._squares.size - 1

    def at(self, bloch) -> tuple:
        """(k_t (h, 1), vectors u = M_t psi, norms); the discrete modes are exactly orthogonal."""
        vectors = self.mass @ self._shapes
        return np.sqrt(self._squares)[:, None], vectors, np.sum(self._shapes * vectors, axis=0)


class SoundPort:
    """Runtime of one sound_port feature (module header) on an outer face of an AcousticHarmonicBase: bound at each
    system build, prepared per frequency (joined_solve.CellTerms), one record per solved frequency."""

    def __init__(self, name, face, role='receiving', *, amplitude=1.0, intensity=None, theta=0.0, phi=0.0,
                 evanescent_orders=3):
        if role not in ROLES:
            raise ValueError(f"sound port '{name}': role must be one of {', '.join(ROLES)}, got {role!r}")
        self.name, self.face, self.role = str(name), str(face), role
        self.amplitude = complex(amplitude)     # [Pa]; with intensity: its phase only
        self.intensity = None if intensity is None else float(intensity)   # [W/m^2] along the wave's direction
        self.theta, self.phi = math.radians(float(theta)), math.radians(float(phi))
        self.evanescent_orders = int(evanescent_orders)
        self.records = []
        self.waves = None
        self._state = None

    @property
    def incident(self) -> bool:
        return self.role in INCIDENT_ROLES

    def text(self) -> str:
        return f"sound port '{self.name}' on {self.face}"

    def clear(self) -> None:
        """Forget the records of an earlier run."""
        self.records = []

    # --- set-up on a built system ---------------------------------------------
    def bind(self, physics, system) -> None:
        """Face geometry, fluid and wave functions on the physics' built acoustic system; ValueError for a face this
        port cannot carry."""
        label = f'{physics._label()}: {self.text()}'
        entities = physics._window_face_entities(self.face)
        owner = physics._wall_elements(entities)
        entities, owner = entities[owner >= 0], owner[owner >= 0]
        if not entities.size:
            raise ValueError(f'{label}: no fluid lies on the face')
        stiffness, mass = physics._a[owner], physics._m[owner]
        if any(np.ptp(values) > UNIFORM_RTOL * abs(float(values[0])) for values in (stiffness, mass)):
            raise ValueError(f'{label}: the fluid on the face is not uniform (rho, sound_speed): its waves are no '
                             'plane waves. Draw a layer of one fluid along the face')
        for region in (*physics.narrow_regions, *physics.fluid_attenuations):
            if region.elements[owner].any():
                raise ValueError(f'{label}: the fluid on the face has losses (narrow_region, fluid_attenuation): the '
                                 'power a wave carries is not defined there. Leave a layer without losses along the '
                                 'face')
        self.density = 1.0 / float(stiffness[0])
        self.speed = math.sqrt(float(stiffness[0]) / float(mass[0]))
        dimensions = physics.dimensions
        normal = 'xyz'.index(self.face[0])
        transverse = [axis for axis in range(dimensions) if axis != normal]
        self.transverse = transverse
        self.axes = tuple('xyz'[axis] for axis in transverse)
        bounds = np.asarray(physics.mesh.window, dtype=np.float64).reshape(2, -1)
        low, lengths = bounds[0, transverse], (bounds[1] - bounds[0])[transverse]
        periodic = tuple(bool(physics.periodic_axes[axis]) for axis in transverse)
        trace = physics._entity_trace(entities)[1]
        positions = np.flatnonzero(np.diff(trace.indptr))            # full-numbering dofs of the face
        rows = np.searchsorted(system.global_ids, positions)
        if not np.array_equal(system.global_ids[np.minimum(rows, system.global_ids.size - 1)], positions):
            raise RuntimeError(f'{label}: a dof of the face is not in the acoustic system')
        if np.isin(rows, system.pencil.fixed).any():
            raise ValueError(f'{label}: the pressure is held at an edge of the face (sound_soft, prescribed_pressure, '
                             'antisymmetry on a side next to it): the port knows rigid and periodic sides only')
        self.rows = rows
        self.n_system = int(system.global_ids.size)
        area = float(trace.sum())                                     # the Lagrange functions sum to 1
        whole = not physics.axisymmetric and abs(area - float(np.prod(lengths))) <= 1e-6 * float(np.prod(lengths))
        if whole:
            def trace_of(degree):
                points, integrals = physics._entity_trace(entities, degree)
                return points[:, transverse], integrals[positions]
            corners = physics._entity_corners(entities)
            reach = float(np.linalg.norm(corners - corners.mean(axis=1, keepdims=True), axis=2).max())
            self.waves = PlaneWaves(self.axes, low, lengths, periodic, trace_of, reach,
                                    physics._wall_mass(entities)[positions][:, positions], label)
        elif any(periodic):
            raise ValueError(f'{label}: in a periodic cell the port needs fluid over the whole face (an obstacle or a '
                             'solid touches it): leave a layer of fluid along the face')
        else:
            self.waves = SectionModes(physics._wall_stiffness(entities)[positions][:, positions],
                                      physics._wall_mass(entities)[positions][:, positions], label)
        if self.role == 'incident' and (self.theta or self.phi):
            direction = self._direction()
            for axis, name, wraps in zip(range(len(direction)), self.axes, periodic):
                if not wraps and abs(direction[axis]) > 1e-12:
                    raise ValueError(f'{label}: a wave at theta {math.degrees(self.theta):g} deg travels along {name}, '
                                     f'so the {name} faces must be periodic (periodic_{name}); between rigid walls '
                                     'use theta 0')
        beside = [face for face in physics.mirror_planes if 'xyz'.index(face[0]) in transverse]
        self.power_scale = physics._ring() * 2.0 ** len(beside)
        self.label = label
        self._state = None

    def _direction(self) -> tuple:
        """Transverse part of the unit direction of the arriving wave, per transverse axis."""
        sine = math.sin(self.theta)
        if len(self.axes) == 1:
            return (sine,)
        return sine * math.cos(self.phi), sine * math.sin(self.phi)

    def incident_wave_vector(self, omega):
        """(k_x, k_y, k_z) [rad/m] along the face of the wave sent in at angles, None for the other roles."""
        if self.role != 'incident':
            return None
        vector = [0.0, 0.0, 0.0]
        for axis, part in zip(self.transverse, self._direction()):
            vector[axis] = omega / self.speed * part
        return tuple(vector)

    # --- per frequency --------------------------------------------------------
    def select(self, omega, wave_vector, top) -> None:
        """List the orders of omega [rad/s] and of top = (omega, wave vector) at the highest frequency, those from the
        start (one matrix pattern over a sweep)."""
        for one, vector in (top, (omega, wave_vector)):
            self.waves.select(one / self.speed, [vector[axis] for axis in self.transverse], self.evanescent_orders)
        self.waves.check(top[0] / self.speed, [top[1][axis] for axis in self.transverse])

    def prepare(self, omega, wave_vector) -> PortBlock:
        """The listed waves at omega [rad/s] and the cell's Bloch wave vector as border block."""
        k = omega / self.speed
        bloch = [wave_vector[axis] for axis in self.transverse]
        wavenumbers, vectors, norms = self.waves.at(bloch)
        count = norms.size
        if count > MAX_WAVES:
            raise ValueError(f'{self.label}: {count} waves at {omega / (2.0 * math.pi):.6g} Hz (limit {MAX_WAVES}): '
                             'the face spans very many wavelengths; lower evanescent_orders or the frequency')
        normal = np.sqrt((k * k - np.sum(wavenumbers ** 2, axis=1)).astype(np.complex128))
        normal = np.where(normal.imag > 0.0, -normal, normal)
        normal = np.where(np.abs(normal) < GRAZING * k, GRAZING * k, normal)
        propagating = normal.real > 10.0 * GRAZING * k
        compliance = self.density * norms / (1j * normal)
        arriving = np.zeros(count, dtype=np.complex128)
        if self.incident:
            arriving[self.waves.zero] = self._arriving_amplitude()
        self._state = {'omega': omega, 'k': k, 'wavenumbers': wavenumbers, 'normal': normal, 'vectors': vectors,
                       'norms': norms, 'propagating': propagating, 'arriving': arriving}
        return PortBlock(self.rows, vectors, compliance)

    def _arriving_amplitude(self) -> complex:
        """Peak pressure [Pa] of the wave sent in."""
        if self.intensity is None:
            return self.amplitude
        phase = self.amplitude / abs(self.amplitude) if self.amplitude else 1.0
        return phase * math.sqrt(2.0 * self.density * self.speed * self.intensity)

    def observed(self) -> tuple:
        """(weights, arriving) at the prepared frequency: weights x int p psi* ds - arriving are the waves that leave,
        as root powers [W^0.5]; the decaying ones are 0."""
        state = self._state
        root = np.sqrt(self._flow(state))
        return root / state['norms'], root * state['arriving']

    def _flow(self, state) -> np.ndarray:
        """Power [W; planar 2D W per metre of depth] of each wave per Pa^2."""
        return (self.power_scale * np.where(state['propagating'], state['normal'].real, 0.0) * state['norms']
                / (2.0 * state['omega'] * self.density))

    def load(self):
        """Complex system-numbering load of the arriving wave (None for a receiving port)."""
        if not self.incident:
            return None
        state, zero = self._state, self.waves.zero
        load = np.zeros(self.n_system, dtype=np.complex128)
        load[self.rows] = (2j * state['normal'][zero] * state['arriving'][zero] / self.density
                           * state['vectors'][:, zero])
        return load

    def record(self, frequency, solution) -> dict:
        """Amplitudes and powers of the waves of a system-numbering solution at the prepared frequency [Hz]."""
        state = self._state
        total = (state['vectors'].conj().T @ solution[self.rows]) / state['norms']
        leaving = total - state['arriving']
        flow = self._flow(state)
        tags = self.waves.tags
        largest = max(float(np.abs(total).max()), float(np.abs(state['arriving']).max()))
        edge = self.waves.outermost & ~state['propagating']
        share = float(np.abs(leaving[edge]).max()) / largest if edge.any() and largest > 0.0 else 0.0
        entry = {'frequency': float(frequency), 'tags': tags, 'zero': tags[self.waves.zero], 'leaving': leaving,
                 'arriving': state['arriving'], 'flow': flow, 'propagating': state['propagating'],
                 'wavenumbers': state['wavenumbers'], 'k': state['k'], 'edge_share': share}
        self.records.append(entry)
        return entry

    @staticmethod
    def powers(entry) -> tuple:
        """(power sent in, power leaving) [W; planar 2D W per metre of depth] of a record."""
        return (float(np.sum(entry['flow'] * np.abs(entry['arriving']) ** 2)),
                float(np.sum(entry['flow'] * np.abs(entry['leaving']) ** 2)))


# ---- results ----
def _decibel(ratio) -> np.ndarray:
    with np.errstate(divide='ignore', invalid='ignore'):
        return -10.0 * np.log10(ratio)


def port_result(port, ports, power_unit) -> dict:
    """'xy' result of one port versus frequency (feature description); ValueError before a solve."""
    entries = sorted(port.records, key=lambda entry: entry['frequency'])
    if not entries:
        raise ValueError(f'{port.text()}: no solved frequency yet (run the frequency_response study)')
    frequencies = np.array([entry['frequency'] for entry in entries])
    count = len(entries)
    source = next((other for other in ports if other.incident), None)
    powers = {id(other): {entry['frequency']: port.powers(entry) for entry in other.records} for other in ports}
    series, units = {}, {}

    def add(name, values, unit):
        series[name], units[name] = np.asarray(values, dtype=np.float64), unit
    own = np.array([powers[id(port)][frequency][1] for frequency in frequencies])
    shares = np.array([entry['edge_share'] for entry in entries])
    warnings, reaching = [], int(np.count_nonzero(shares > EDGE_SHARE))
    if reaching:
        warnings.append(f'the last decaying orders listed still reach {shares.max():.2g} of the largest at '
                        f'{frequencies[int(np.argmax(shares))]:.6g} Hz, and more than {EDGE_SHARE:g} at {reaching} of '
                        f'{count} frequencies: raise evanescent_orders or move the port away from the structure')
    sent = None
    if source is not None:
        sent = np.array([powers[id(source)][frequency][0] for frequency in frequencies])
        sent = np.where(sent > 0.0, sent, np.nan)
        if np.isnan(sent).any():
            warnings.append('the wave sent in decays at some frequencies (its wave vector along the face is longer '
                            'than the wavenumber): it carries no power, so the ratios are NaN there')
    others = [other for other in ports if other is not source]
    if source is port:
        through = sum((np.array([powers[id(other)][frequency][1] for frequency in frequencies]) for other in others),
                      np.zeros(count))
        add('reflection', own / sent, '1')
        if others:
            add('transmission', through / sent, '1')
            add('transmission_loss', _decibel(through / sent), 'dB')
        add('absorption', 1.0 - (own + through) / sent, '1')
        add('incident_power', sent, power_unit)
    elif source is not None:
        add('transmission', own / sent, '1')
        add('transmission_loss', _decibel(own / sent), 'dB')
    add('power', own, power_unit)
    listed = max((entry['tags'] for entry in entries), key=len)   # the lists only grow
    travelling = {tag for entry in entries for tag, alive in zip(entry['tags'], entry['propagating']) if alive}
    tags = [tag for tag in listed if tag in travelling]
    bloch = any(port.waves.periodic)
    for tag in tags:
        pressure = np.full(count, np.nan + 1j * np.nan)
        wave = np.full(count, np.nan + 1j * np.nan)        # [W^0.5]
        angles = np.full((count, 2), np.nan)
        for index, entry in enumerate(entries):
            if tag not in entry['tags']:
                continue
            row = entry['tags'].index(tag)
            if not entry['propagating'][row]:
                continue
            pressure[index] = entry['leaving'][row]
            wave[index] = entry['leaving'][row] * math.sqrt(entry['flow'][row])
            along = entry['wavenumbers'][row]
            angles[index, 0] = math.degrees(math.asin(min(float(np.linalg.norm(along)) / entry['k'], 1.0)))
            if along.size == 1 and bloch:
                angles[index, 0] = math.copysign(angles[index, 0], float(along[0]))
            elif along.size == 2:
                angles[index, 1] = math.degrees(math.atan2(float(along[1]), float(along[0])))
        if source is not None:
            arriving = np.array([next(entry for entry in source.records if entry['frequency'] == frequency)['arriving']
                                 .sum() for frequency in frequencies])
            unit_wave = np.sqrt(sent) * arriving / np.abs(arriving)
            add(f'eff_{tag}', np.abs(wave) ** 2 / sent, '1')
            add(f'amp_{tag}_re', (wave / unit_wave).real, '1')
            add(f'amp_{tag}_im', (wave / unit_wave).imag, '1')
        add(f'p_{tag}_re', pressure.real, 'Pa')
        add(f'p_{tag}_im', pressure.imag, 'Pa')
        add(f'theta_{tag}', angles[:, 0], 'deg')
        if len(port.axes) == 2 and bloch:
            add(f'phi_{tag}', angles[:, 1], 'deg')
    return {'kind': 'xy', 'x': frequencies, 'x_label': 'Frequency', 'x_unit': 'Hz', 'y_label': 'Share of incident power'
            if source is not None else 'Sound power', 'series': series, 'series_units': units, 'orders': tags,
            'listed_orders': list(listed), 'incident_port': None if source is None else source.name,
            'decaying_share': shares, 'warnings': warnings}
