"""Rotating-machine outputs of the turning magnetic transient types (MachineOutputs; plain numpy, no model imports):
coils grouped into phases, phase flux linkage / back-EMF / current / voltage, the Park (dq) transform at the electrical
angle p theta_m + offset, torque statistics and spectrum, the power balance and efficiency, k_e and k_t over the
analysis window. Data: per accepted step of a time-dependent run (the solver calls record(solver)) of
magnetic_fields_transient with a moving band (moving_band.MovingBand: torque, angle, work of the whole machine) or
magnetic_fields_transient_3d with a sliding interface (sliding3d.SlidingInterface3D: drawn-window torque and work x
the window factor); after a periodic steady-state solve of the 2D type the harmonic solution itself
(periodic_fem.PeriodicSteadyState: coil harmonics, the band's torque samples). Whole-machine values: a coil's DRAWN
values x window_mirror_factor (its terminal values joined with mirror images / sector copies, the remaining copies in
series in the same phase) / parallel_paths.

Conventions: motor convention at the terminals (v = R i + dlambda/dt, power v i into the machine > 0); back-EMF e =
-dlambda/dt (Faraday's induced EMF, so v = R i - e); torque on the rotor about +z / +axis, mechanical power = the field's
work on the rotor (> 0 motoring). Phase k (0-based, in the order given) has its axis at alpha_k = 2 pi k / m electrical
(phase b lags a by 2 pi / m for positive rotation); space vector x_s = (2 / m) sum_k x_k exp(j alpha_k), x_d + j x_q =
x_s exp(-j theta_e) (amplitude invariant, q leading d), torque_dq = (m / 2) p (psi_d i_q - psi_q i_d)."""
import math

import numpy as np

from ...core.model_check import model_check_of
from .harmonic_balance import mean_product

ALIGNMENTS = ('flux', 'offset')
CONNECTIONS = ('star', 'delta')
CURRENT_ZERO = 1e-9          # A: phase currents below this over the window count as zero (cogging torque)
SPREAD_TOLERANCE = 1e-6      # relative spread of the signed coil currents of one phase before it warns
PERIOD_RTOL = 1e-6           # relative tolerance of window edges and of whole multiples of a period
ORDER_TOLERANCE = 1e-6       # |f_e T - round(f_e T)| below which the electrical fundamental is a whole order
ALIGN_FLOOR = 1e-9           # |mean flux space vector| / max |lambda| below which 'flux' alignment has nothing to align
MIN_SAMPLES = 4              # uniform samples per window below which the window statistics are NaN
DQ_MIN_PHASES = 3            # the dq transform and line quantities need a symmetric m-phase winding, m >= 3
# canonical cumulative energies -> the solver _energies keys (2D first, 3D second where they differ); a missing key
# counts 0 (3D: no homogenized windings)
_ENERGY_KEYS = (('eddy', ('eddy_energy',)), ('hysteresis', ('hysteresis_energy',)),
                ('surface', ('surface_loss_energy',)), ('homogenized', ('homogenized_loss_energy',)),
                ('numerical', ('numerical_dissipation',)), ('stored', ('magnetic_energy', 'energy')))
_ENERGY_NAMES = tuple(name for name, _ in _ENERGY_KEYS)
# record columns before the per-phase ones (lambda, v, i, e per phase follow)
_COLUMNS = ('t', 'theta', 'omega', 'torque', 'work', 'p_phases', 'p_other', 'copper') + _ENERGY_NAMES
_COLUMN = {name: index for index, name in enumerate(_COLUMNS)}
# scalar suffixes (the definition declares <feature>_<suffix>; phase ones as <feature>_<phase>_<suffix>) and units
GLOBAL_OUTPUTS = (('period', 's'), ('electrical_frequency', 'Hz'), ('electrical_offset', 'deg'), ('speed', 'rpm'),
                  ('torque_mean', 'N m'), ('torque_ripple', 'N m'), ('torque_ripple_percent', '%'),
                  ('cogging_torque', 'N m'), ('mechanical_power', 'W'), ('electrical_power', 'W'),
                  ('other_electrical_power', 'W'), ('copper_loss', 'W'), ('eddy_loss', 'W'), ('hysteresis_loss', 'W'),
                  ('surface_loss', 'W'), ('homogenized_loss', 'W'), ('core_loss', 'W'), ('numerical_loss', 'W'),
                  ('stored_power', 'W'), ('power_balance_error', 'W'), ('efficiency', '1'), ('k_e', 'V s/rad'),
                  ('k_t', 'N m/A'))
DQ_OUTPUTS = (('psi_d', 'Wb'), ('psi_q', 'Wb'), ('i_d', 'A'), ('i_q', 'A'), ('torque_dq', 'N m'),
              ('torque_mismatch', '1'), ('line_voltage_rms', 'V'), ('line_current_rms', 'A'))
PHASE_OUTPUTS = (('flux_linkage', 'Wb'), ('back_emf', 'V'), ('current_rms', 'A'), ('voltage_rms', 'V'))
# series of the machine_series feature: name -> unit (phase series '<phase>_<suffix>')
SERIES = {'torque': 'N m', 'angle': 'deg', 'speed': 'rpm', 'electrical_angle': 'deg', 'electrical_power': 'W',
          'mechanical_power': 'W'}
DQ_SERIES = {'psi_d': 'Wb', 'psi_q': 'Wb', 'i_d': 'A', 'i_q': 'A', 'torque_dq': 'N m'}
PHASE_SERIES = {'flux_linkage': 'Wb', 'back_emf': 'V', 'current': 'A', 'voltage': 'V'}


def parse_phases(text) -> tuple:
    """((phase name, ((coil name, sign +-1.0), ...)), ...) of 'A: coil_a1 -coil_a2; B: +coil_b; C: -coil_c' (phases
    separated by ';' or new lines, name ':' coils separated by spaces or ','; a leading '-' reverses the coil); phase
    names unique identifiers, every coil once. ValueError naming the problem."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("phases is empty: give 'A: coil_a; B: coil_b; C: coil_c' (phase: coils, a leading - "
                         'reverses a coil)')
    phases, seen = [], {}
    for part in text.replace('\n', ';').split(';'):
        if not part.strip():
            continue
        name, colon, rest = part.partition(':')
        name = name.strip()
        if not colon or not name.isidentifier():
            raise ValueError(f"phase entry {part.strip()!r} must read 'name: coil1 -coil2' with an identifier name")
        if any(name == other for other, _ in phases):
            raise ValueError(f"phase '{name}' is given twice")
        coils = []
        for token in rest.replace(',', ' ').split():
            sign = -1.0 if token.startswith('-') else 1.0
            coil = token.lstrip('+-')
            if not coil or token[1:2] in ('+', '-'):
                raise ValueError(f"phase '{name}': bad coil entry {token!r} (a coil name with an optional + / -)")
            if coil in seen:
                raise ValueError(f"coil '{coil}' is in phase '{seen[coil]}' and '{name}': each coil joins one phase")
            seen[coil] = name
            coils.append((coil, sign))
        if not coils:
            raise ValueError(f"phase '{name}' names no coil")
        phases.append((name, tuple(coils)))
    if not phases:
        raise ValueError('phases names no phase')
    return tuple(phases)


def output_names(phase_names) -> tuple:
    """((suffix, unit), ...) of every output of a machine with these phases (dq ones only for >= DQ_MIN_PHASES)."""
    names = list(GLOBAL_OUTPUTS)
    if len(phase_names) >= DQ_MIN_PHASES:
        names += DQ_OUTPUTS
    for phase in phase_names:
        names += [(f'{phase}_{suffix}', unit) for suffix, unit in PHASE_OUTPUTS]
    return tuple(names)


def record_columns(n_phases) -> int:
    """float64 values per recorded step of a machine with n_phases phases (the memory estimate's row)."""
    return len(_COLUMNS) + 4 * int(n_phases)


def series_names(phase_names) -> dict:
    """{series name: unit} of a machine with these phases (dq ones only for >= DQ_MIN_PHASES)."""
    names = dict(SERIES)
    if len(phase_names) >= DQ_MIN_PHASES:
        names.update(DQ_SERIES)
    for phase in phase_names:
        names.update({f'{phase}_{suffix}': unit for suffix, unit in PHASE_SERIES.items()})
    return names


def allowed_pole_pairs(pole_pairs, copies, sign) -> bool:
    """True when order p exists in a band sector of `copies` sectors with tie `sign` (periodic: p = k copies;
    antiperiodic: p = (2k - 1) copies / 2): else the machine's fundamental has no place in the sector."""
    p, copies = int(pole_pairs), int(copies)
    if copies <= 1:
        return True
    if sign > 0.0:
        return p % copies == 0
    return (2 * p) % copies == 0 and ((2 * p) // copies) % 2 == 1


def no_fundamental_text(pole_pairs, copies, sign) -> str:
    """Warning (validation, MachineOutputs) of a pole pair number outside allowed_pole_pairs."""
    kind = 'periodic' if sign > 0 else 'antiperiodic'
    return (f"pole_pairs {pole_pairs} is no harmonic order of the {copies}-copy {kind} sector: the machine's "
            'fundamental cannot exist in this sector model. The dq values, the electrical angle and offset, the phase '
            'fundamentals, k_e and k_t are NaN; the electrical frequency and the window of period 0 are those of this '
            'p, '
            'not of the field (set the period); torque, powers and losses do not depend on p beyond that window')


# ---- motion adapters (the rotor of each type) ----
class _BandMotion:
    """moving_band.MovingBand (2D): angle [rad], speed [rad/s], torque [N m] and work [J] of the whole machine."""

    def __init__(self, band):
        self.band = band
        self.name = band.name

    def nominal_speed(self):
        """Prescribed speed [rad/s]; None for a dynamic rotor (no period of its own)."""
        return None if self.band.dynamic else float(self.band.omega)

    def sample(self, solver) -> tuple:
        band = self.band
        return float(band.theta), float(band.speed), float(band.torque), float(band.mechanical_work)


class _SlidingMotion:
    """sliding3d.SlidingInterface3D (3D): its drawn-window torque and work x the window factor; the angle is the field's
    mesh position (a dynamic rotor's integrated angle differs by up to half a pitch: the flux linkages follow the
    field's), the speed that of the latest step."""

    def __init__(self, sliding):
        self.sliding = sliding
        self.name = sliding.name

    def nominal_speed(self):
        """Prescribed speed [rad/s]; None for a dynamic rotor (no period of its own)."""
        return None if self.sliding.dynamic else 2.0 * math.pi * float(self.sliding.speed) / 60.0

    def sample(self, solver) -> tuple:
        sliding, factor = self.sliding, solver.window_mirror_factor
        return (float(sliding.field_angle), float(sliding.omega), factor * float(sliding.torque),
                factor * float(sliding.work))


def _motion_of(solver, label):
    band = getattr(solver, 'band', None)
    if band is not None:
        if band.linear:
            raise ValueError(f"{label}: '{band.name}' is a linear_moving_band: the machine outputs are those of a "
                             "turning rotor (electrical angle from a rotor angle, N m, rpm); read the band's force "
                             "and the coils' own values")
        return _BandMotion(band)
    sliding = getattr(solver, '_sliding', None)
    if sliding is not None:
        if sliding.linear:
            raise ValueError(f"{label}: '{sliding.name}' is a linear_sliding_interface: the machine outputs are those "
                             "of a turning rotor; read the interface's force and the coils' own values")
        return _SlidingMotion(sliding)
    raise ValueError(f'{label}: needs a rotor: a moving_band (magnetic_fields_transient) or a sliding_interface '
                     '(magnetic_fields_transient_3d)')


def _coil_power(coil, factor) -> tuple:
    """(v i, copper loss) [W] of one coil at the latest step, whole machine: factor x drawn values (a litz winding's
    copper loss is its strand ladder's, transient_homogenization.SkinLadder)."""
    current = float(coil.current)
    skin = getattr(coil, 'skin', None)
    copper = (float(skin.loss) if getattr(coil, 'winding_model', 'uniform') == 'litz' and skin is not None
              else float(coil.resistance) * current * current)
    return factor * float(coil.voltage) * current, factor * copper


def _fourier(values, times, omega0, orders) -> np.ndarray:
    """c_k = mean_j x_j exp(-i k omega0 t_j) (..., K) of uniform samples (..., N) at absolute times: x(t) = c_0 + sum_k
    2 |c_k| cos(k omega0 t + arg c_k) for k < N / 2."""
    turn = np.exp(-1j * omega0 * np.outer(times, np.asarray(orders, dtype=np.float64)))
    return (np.asarray(values, dtype=np.float64) @ turn) / times.size


def _rms(values) -> np.ndarray:
    return np.sqrt(np.mean(np.square(values), axis=-1))


def _ratio(numerator, denominator) -> float:
    return float(numerator) / float(denominator) if denominator != 0.0 and math.isfinite(denominator) else math.nan


class MachineOutputs:
    """One machine_outputs feature: name, phases (parse_phases), pole pairs p, alignment 'flux' (the d-axis on the
    window-mean flux-linkage space vector: the magnet axis in an open-circuit run) or 'offset' (theta_e = p theta_m +
    electrical_offset [deg]), connection 'star' / 'delta' (line quantities only), parallel_paths a (phase current = a x
    coil current, phase voltage / flux linkage / 1 a), period [s] of the analysis window (0: one electrical period
    2 pi / (p |omega_m|) at the prescribed speed), n_harmonics of the torque spectrum, torque_tolerance of the dq
    cross-check. The solver calls record(solver) per accepted step and clear() on reset; evaluate(solver) analyses
    the latest window (cached until the next record)."""

    def __init__(self, name, phases, pole_pairs, alignment='flux', electrical_offset=0.0, connection='star',
                 parallel_paths=1, period=0.0, n_harmonics=20, torque_tolerance=0.05):
        label = f"machine_outputs '{name}'"
        self.name = name
        self.phases = parse_phases(phases) if isinstance(phases, str) else tuple(
            (str(phase), tuple((str(coil), float(sign)) for coil, sign in coils)) for phase, coils in phases)
        if not self.phases or any(abs(sign) != 1.0 for _, coils in self.phases for _, sign in coils):
            raise ValueError(f'{label}: needs at least one phase of coils with signs +-1')
        if int(pole_pairs) < 1:
            raise ValueError(f'{label}: pole_pairs must be >= 1, got {pole_pairs}')
        if alignment not in ALIGNMENTS or connection not in CONNECTIONS:
            raise ValueError(f"{label}: alignment must be one of {', '.join(ALIGNMENTS)} and connection one of "
                             f"{', '.join(CONNECTIONS)}, got {alignment!r}, {connection!r}")
        if int(parallel_paths) < 1 or int(n_harmonics) < 1:
            raise ValueError(f'{label}: parallel_paths and n_harmonics must be >= 1')
        if not (math.isfinite(period) and period >= 0.0 and math.isfinite(electrical_offset)
                and math.isfinite(torque_tolerance) and torque_tolerance > 0.0):
            raise ValueError(f'{label}: needs a finite period >= 0 s, a finite electrical_offset and '
                             'torque_tolerance > 0')
        self.label = label
        self.pole_pairs = int(pole_pairs)
        self.alignment = alignment
        self.electrical_offset = math.radians(float(electrical_offset))
        self.connection = connection
        self.parallel_paths = int(parallel_paths)
        self.period = float(period)
        self.n_harmonics = int(n_harmonics)
        self.torque_tolerance = float(torque_tolerance)
        self.phase_names = tuple(phase for phase, _ in self.phases)
        self.m = len(self.phases)
        self.dq = self.m >= DQ_MIN_PHASES
        self._columns = record_columns(self.m)
        self._bound = None     # (solver id, motion, phase coils [[(coil, sign)]], other coils, conductors)
        self._no_fundamental = ''   # no_fundamental_text of a p the band sector has no order for (_bind): no dq values
        self.clear()

    # ---- solver hook ----------------------------------------------------------------------------------------------
    def clear(self) -> None:
        """No records (back to rest at t = 0)."""
        self._rows = np.empty((64, self._columns))
        self._count = 0
        self._spread = np.zeros(self.m)    # largest spread of the signed coil currents of each phase [A]
        self._peak = np.zeros(self.m)      # largest |coil current| of each phase [A]
        self._cache = None

    def _bind(self, solver):
        if self._bound is not None and self._bound[0] == id(solver):
            return self._bound
        motion = _motion_of(solver, self.label)
        band = getattr(solver, 'band', None)
        self._no_fundamental = ('' if band is None or allowed_pole_pairs(self.pole_pairs, band.copies, band.sign)
                                else no_fundamental_text(self.pole_pairs, band.copies, band.sign))
        coils = {coil.name: coil for coil in solver.coils}
        missing = [coil for _, members in self.phases for coil, _ in members if coil not in coils]
        if missing:
            raise ValueError(f"{self.label}: phases name {', '.join(missing)}, which are no coils of the physics "
                             f"(coils: {', '.join(coils) or 'none'})")
        phase_coils = [[(coils[coil], sign) for coil, sign in members] for _, members in self.phases]
        used = {coil for _, members in self.phases for coil, _ in members}
        others = [coil for name, coil in coils.items() if name not in used]
        self._bound = (id(solver), motion, phase_coils, others, list(solver.conductors))
        return self._bound

    def record(self, solver) -> None:
        """One row at the solver's latest accepted step (rows at or after its time are dropped first: a run continued
        from a restored earlier state)."""
        _, motion, phase_coils, others, conductors = self._bind(solver)
        time = float(solver.time)
        count = self._count
        while count and self._rows[count - 1, 0] >= time - 1e-12 * abs(time):
            count -= 1
        if count == self._rows.shape[0]:
            grown = np.empty((2 * count, self._columns))
            grown[:count] = self._rows[:count]
            self._rows = grown
        factor = float(solver.window_mirror_factor)
        scale = factor / self.parallel_paths
        row = self._rows[count]
        theta, omega, torque, work = motion.sample(solver)
        row[:5] = time, theta, omega, torque, work
        m, base = self.m, len(_COLUMNS)
        linkage, voltage, current = row[base:base + m], row[base + m:base + 2 * m], row[base + 2 * m:base + 3 * m]
        copper = 0.0
        for index, members in enumerate(phase_coils):
            linkage[index] = scale * sum(sign * float(coil.flux_linkage) for coil, sign in members)
            voltage[index] = scale * sum(sign * float(coil.voltage) for coil, sign in members)
            signed = [sign * float(coil.current) for coil, sign in members]
            current[index] = self.parallel_paths * signed[0]
            self._spread[index] = max(self._spread[index], max(signed) - min(signed))
            self._peak[index] = max(self._peak[index], max(abs(value) for value in signed))
            copper += sum(_coil_power(coil, factor)[1] for coil, _ in members)
        other = 0.0
        for coil in others:
            power, loss = _coil_power(coil, factor)
            other, copper = other + power, copper + loss
        for conductor in conductors:   # drawn V x drawn I x the window factor (its images: parallel or series)
            other += factor * float(conductor.voltage) * float(conductor.current)
        row[_COLUMN['p_phases']] = float(np.dot(voltage, current))
        row[_COLUMN['p_other']] = other
        row[_COLUMN['copper']] = copper
        energies = solver._energies
        for name, keys in _ENERGY_KEYS:
            row[_COLUMN[name]] = factor * float(next((energies[key] for key in keys if key in energies), 0.0))
        previous_time = self._rows[count - 1, 0] if count else 0.0
        previous = self._rows[count - 1, base:base + m] if count else np.zeros(m)   # rest: lambda = 0 at t = 0
        row[base + 3 * m:] = -(linkage - previous) / (time - previous_time)   # backward difference
        self._count = count + 1
        self._cache = None

    # ---- windows ---------------------------------------------------------------------------------------------------
    def _periodic(self, solver):
        periodic = getattr(solver, '_periodic', None)
        return periodic if periodic is not None and periodic.results is not None else None

    def _window_period(self, motion) -> float:
        if self.period > 0.0:
            return self.period
        speed = motion.nominal_speed()
        if speed is None:
            raise ValueError(f'{self.label}: period 0 (one electrical period) needs a prescribed rotor speed; the '
                             'dynamic rotor has none: set the period (the last period seconds are analysed)')
        if speed == 0.0:
            raise ValueError(f'{self.label}: period 0 (one electrical period) at standstill: set the period')
        return 2.0 * math.pi / (self.pole_pairs * abs(speed))

    def _recorded_window(self, solver):
        """Uniform samples of the latest window of the records (None while they do not span it)."""
        _, motion, *_ = self._bind(solver)
        period = self._window_period(motion)
        if self._count == 0:
            return None
        rows = self._rows[:self._count]
        times = rows[:, 0]
        end = times[-1]
        start = end - period
        count = int(np.count_nonzero(times > start + PERIOD_RTOL * period))
        if count < MIN_SAMPLES:
            return None
        grid = start + period * np.arange(1, count + 1) / count
        if grid[0] < times[0] - PERIOD_RTOL * period:
            return None
        m, base = self.m, len(_COLUMNS)

        def at(column):
            return np.interp(grid, times, rows[:, column])

        def cumulative(column, time):   # cumulative quantities start at 0 at rest (t = 0)
            if time <= times[0]:
                return rows[0, column] * max(time, 0.0) / times[0] if times[0] > 0.0 else rows[0, column]
            return float(np.interp(time, times, rows[:, column]))

        def mean_rate(name):
            column = _COLUMN[name]
            return (cumulative(column, end) - cumulative(column, start)) / period
        phase_columns = [np.array([at(base + block * m + index) for index in range(m)]) for block in range(4)]
        losses = {name: mean_rate(name) for name in _ENERGY_NAMES}
        resampled = not np.allclose(grid, times[-count:], rtol=0.0, atol=PERIOD_RTOL * period)
        return {'mode': 'time_domain', 'period': period, 'times': grid, 'theta': at(_COLUMN['theta']),
                'omega': float(np.mean(at(_COLUMN['omega']))), 'torque': at(_COLUMN['torque']),
                'linkage': phase_columns[0], 'voltage': phase_columns[1], 'current': phase_columns[2],
                'p_phases': float(np.mean(at(_COLUMN['p_phases']))), 'p_other': float(np.mean(at(_COLUMN['p_other']))),
                'copper': float(np.mean(at(_COLUMN['copper']))), 'p_mech': mean_rate('work'), 'losses': losses,
                'resampled': resampled}

    def _phase_harmonics(self, solver, periodic) -> tuple:
        """(linkage, voltage, current) (m, n_orders) complex phase harmonics of a periodic steady state."""
        _, _, phase_coils, _, _ = self._bind(solver)
        scale = float(solver.window_mirror_factor) / self.parallel_paths
        orders = periodic.orders.size
        linkage = np.zeros((self.m, orders), dtype=np.complex128)
        voltage = np.zeros_like(linkage)
        current = np.zeros_like(linkage)
        for index, members in enumerate(phase_coils):
            for position, (coil, sign) in enumerate(members):
                coil_current, coil_voltage, coil_linkage = periodic.coil_values[id(coil)]
                linkage[index] += scale * sign * coil_linkage
                voltage[index] += scale * sign * coil_voltage
                if position == 0:
                    current[index] = self.parallel_paths * sign * coil_current
        return linkage, voltage, current

    def _periodic_window(self, solver, periodic):
        """Uniform samples of the solved period (the band's samples) from the exact harmonics."""
        _, _, phase_coils, others, conductors = self._bind(solver)
        period = float(periodic.period)
        warnings = []
        if self.period > 0.0:
            multiple = self.period / period
            if round(multiple) < 1 or abs(multiple - round(multiple)) > PERIOD_RTOL * multiple:
                message = (f'period {self.period:g} s is no whole multiple of the periodic steady state period '
                           f'{period:g} s')
                consequence = 'the solved period is analysed instead (set 0)'
                warnings.append(f'{message}: {consequence}')
                model_check_of(solver.domain).warn(f'{self.label}: {message}', consequence)
        band = solver.band
        count = len(band.times) - 1   # the band series: one closed period (the last sample at T repeats the first)
        times = np.asarray(band.times[:count], dtype=np.float64)
        orders, omega = periodic.orders, float(periodic.omega)
        turn = np.exp(1j * omega * np.outer(orders.astype(np.float64), times))   # (n_orders, N)
        linkage, voltage, current = self._phase_harmonics(solver, periodic)
        factor = float(solver.window_mirror_factor)
        copper, other = 0.0, 0.0   # copper: Re(R_k) |I_k|^2 / 2 per order (a litz coil's exact strand skin factor)
        for coil, is_other in (*((coil, False) for members in phase_coils for coil, _ in members),
                               *((coil, True) for coil in others)):
            coil_current, coil_voltage, _ = periodic.coil_values[id(coil)]
            copper += factor * float(periodic.coil_ohmic[id(coil)])
            if is_other:
                other += factor * mean_product(coil_voltage, coil_current, orders)
        for conductor in conductors:
            other += factor * solver.depth * mean_product(periodic.conductor_drive[id(conductor)],
                                                          periodic.conductor_current[id(conductor)], orders)
        losses = dict.fromkeys(_ENERGY_NAMES, 0.0)
        losses.update(eddy=factor * float(periodic.loss), hysteresis=factor * float(periodic.hysteresis_loss),
                      surface=factor * float(periodic.surface_loss),
                      homogenized=factor * float(periodic.homogenized_loss))
        p_phases = sum(mean_product(voltage[index], current[index], orders) for index in range(self.m))
        return {'mode': 'periodic_steady_state', 'period': period, 'times': times,
                'theta': np.radians(np.asarray(band.angles[:count], dtype=np.float64)),
                'omega': float(periodic.band.omega), 'torque': np.asarray(band.torques[:count], dtype=np.float64),
                'linkage': np.real(linkage @ turn), 'voltage': np.real(voltage @ turn),
                'current': np.real(current @ turn), 'back_emf': np.real((-periodic.slopes * linkage) @ turn),
                'p_phases': p_phases, 'p_other': other, 'copper': copper,
                'p_mech': float(periodic.mechanical_power), 'losses': losses, 'resampled': False,
                'warnings': warnings}

    def window(self, solver):
        """The analysed window's samples (dict; None before the records span it)."""
        periodic = self._periodic(solver)
        if periodic is not None:
            return self._periodic_window(solver, periodic)
        return self._recorded_window(solver)

    # ---- analysis -------------------------------------------------------------------------------------------------
    def _space_vector(self, values, theta, offset) -> np.ndarray:
        """x_d + j x_q (N,) of phase samples (m, N) at rotor angles theta (N,) [rad]."""
        alphas = 2.0 * math.pi * np.arange(self.m) / self.m
        spatial = (2.0 / self.m) * (np.exp(1j * alphas) @ values)
        return spatial * np.exp(-1j * (self.pole_pairs * theta + offset))

    def _offset(self, linkage, theta, warnings) -> float:
        """theta_e offset [rad]: the parameter, or 'flux': the angle of the window-mean flux space vector at offset 0
        (then psi_q mean = 0, psi_d mean > 0)."""
        if self.alignment == 'offset':
            return self.electrical_offset
        if not self.dq:
            return math.nan
        mean = complex(np.mean(self._space_vector(linkage, theta, 0.0)))
        peak = float(np.abs(linkage).max()) if linkage.size else 0.0
        if peak == 0.0 or abs(mean) <= ALIGN_FLOOR * peak:
            warnings.append("alignment 'flux': the window-mean flux linkage space vector is ~0 (no rotor flux, or a "
                            'frame not synchronous with p x the rotor angle): offset 0 used')
            return 0.0
        return math.atan2(mean.imag, mean.real)

    def evaluate(self, solver) -> dict:
        """{'values': {suffix: value} (output_names; NaN before a full window), 'torque_harmonics', 'window',
        'samples', 'resampled', 'mode', 'warnings'} of the latest window (cached until the next record / solve)."""
        periodic = self._periodic(solver)
        key = (id(solver), self._count, float(solver.time), id(periodic))
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        window = self.window(solver)
        outputs = self._analyse(solver, window) if window is not None else self._empty()
        self._cache = (key, outputs)
        return outputs

    def _empty(self) -> dict:
        return {'values': {name: math.nan for name, _ in output_names(self.phase_names)}, 'mode': '',
                'torque_harmonics': {'order': [], 'frequency': [], 'amplitude': [], 'phase': []},
                'window': [math.nan, math.nan], 'samples': 0, 'resampled': False,
                'warnings': ['the records do not span one analysis window yet (run at least one period after the '
                             'first step; two or more to pass the start-up)']}

    def _analyse(self, solver, window) -> dict:
        warnings = list(window.get('warnings', ()))
        if self._no_fundamental:
            warnings.append(self._no_fundamental)
        period, times, theta = window['period'], window['times'], window['theta']
        torque, linkage, voltage, current = window['torque'], window['linkage'], window['voltage'], window['current']
        samples = times.size
        omega0 = 2.0 * math.pi / period
        omega_m = window['omega']
        values = {}
        # torque statistics and spectrum (orders of 1 / period, below N / 2)
        mean_torque = float(np.mean(torque))
        ripple = float(torque.max() - torque.min())
        orders = np.arange(min(self.n_harmonics, (samples - 1) // 2) + 1)
        torque_c = _fourier(torque, times, omega0, orders)
        amplitudes = np.where(orders == 0, np.abs(torque_c), 2.0 * np.abs(torque_c))
        phases = np.degrees(np.angle(torque_c) + 0.5 * math.pi)
        phases = (phases + 180.0) % 360.0 - 180.0
        electrical = self.pole_pairs * abs(omega_m) / (2.0 * math.pi)
        fundamental = electrical * period
        whole = int(round(fundamental))
        if self._no_fundamental:
            whole = 0
        elif whole < 1 or abs(fundamental - whole) > ORDER_TOLERANCE * max(fundamental, 1.0):
            warnings.append(f'the electrical frequency p |f_m| = {electrical:.6g} Hz is no whole order of the window '
                            f'(f_e T = {fundamental:.6g}): no fundamental amplitudes, k_e, k_t')
            whole = 0
        peak_current = float(np.abs(current).max())
        currents_zero = peak_current <= CURRENT_ZERO
        values.update(period=period, electrical_frequency=electrical, speed=omega_m * 60.0 / (2.0 * math.pi),
                      torque_mean=mean_torque, torque_ripple=ripple,
                      torque_ripple_percent=100.0 * _ratio(ripple, abs(mean_torque)),
                      cogging_torque=ripple if currents_zero else math.nan)
        # phases: fundamentals (peak) and rms
        if whole:
            linkage_c = _fourier(linkage, times, omega0, [whole])[:, 0]
            current_c = _fourier(current, times, omega0, [whole])[:, 0]
            linkage_peak = 2.0 * np.abs(linkage_c)
            emf_peak = whole * omega0 * linkage_peak     # -dlambda/dt of the fundamental, exact
            current_peak = 2.0 * np.abs(current_c)
        else:
            linkage_peak = emf_peak = current_peak = np.full(self.m, math.nan)
        current_rms, voltage_rms = _rms(current), _rms(voltage)
        for index, phase in enumerate(self.phase_names):
            values.update({f'{phase}_flux_linkage': float(linkage_peak[index]),
                           f'{phase}_back_emf': float(emf_peak[index]),
                           f'{phase}_current_rms': float(current_rms[index]),
                           f'{phase}_voltage_rms': float(voltage_rms[index])})
            if self._peak[index] > 0.0 and self._spread[index] > SPREAD_TOLERANCE * self._peak[index]:
                warnings.append(f"the coils of phase '{phase}' carry different signed currents (spread "
                                f'{self._spread[index]:.3g} A): its current is that of its first coil')
        values['k_e'] = _ratio(float(np.mean(emf_peak)), abs(omega_m))
        values['k_t'] = _ratio(mean_torque, float(np.mean(current_peak))) if not currents_zero else math.nan
        # dq
        offset = math.nan if self._no_fundamental else self._offset(linkage, theta, warnings)
        values['electrical_offset'] = math.degrees(offset) if math.isfinite(offset) else math.nan
        if self.dq and not self._no_fundamental:
            psi = self._space_vector(linkage, theta, offset)
            amps = self._space_vector(current, theta, offset)
            torque_dq = 0.5 * self.m * self.pole_pairs * np.imag(np.conj(psi) * amps)
            mean_dq = float(np.mean(torque_dq))
            scale = max(abs(mean_torque), abs(mean_dq), ripple)
            # no currents: torque_dq = 0 and the Maxwell mean is cogging noise, nothing to compare (NaN)
            mismatch = (math.nan if currents_zero else
                        abs(mean_dq - mean_torque) / scale if scale > 0.0 else 0.0)
            if mismatch > self.torque_tolerance:
                warnings.append(f'the dq torque {mean_dq:.6g} N m and the Maxwell-stress torque {mean_torque:.6g} N m '
                                f'differ by {mismatch:.3g} (> torque_tolerance {self.torque_tolerance:g}) over the '
                                'window: not settled, a non-sinusoidal or unbalanced winding, wrong phases / p, or '
                                'saliency torque the dq model of these phases misses')
            if self.alignment == 'flux' and not currents_zero:
                warnings.append("alignment 'flux' with phase currents: d lies on the total flux linkage (a "
                                'flux-oriented frame), not on the rotor axis; for rotor axes use alignment offset '
                                "with the open-circuit run's electrical_offset")
            values.update(psi_d=float(np.mean(psi.real)), psi_q=float(np.mean(psi.imag)),
                          i_d=float(np.mean(amps.real)), i_q=float(np.mean(amps.imag)), torque_dq=mean_dq,
                          torque_mismatch=mismatch)
        elif self.dq:
            values.update(dict.fromkeys(('psi_d', 'psi_q', 'i_d', 'i_q', 'torque_dq', 'torque_mismatch'), math.nan))
        if self.dq:
            if self.connection == 'star':
                line_voltage = float(np.mean(_rms(voltage - np.roll(voltage, -1, axis=0))))
                line_current = float(np.mean(current_rms))
            else:
                line_voltage = float(np.mean(voltage_rms))
                line_current = float(np.mean(_rms(current - np.roll(current, 1, axis=0))))
            values.update(line_voltage_rms=line_voltage, line_current_rms=line_current)
        # power balance
        losses = window['losses']
        # the core_loss features' latest closed windows: both transient solvers keep a CoreLossSet (empty, 0 W,
        # without core_loss features), so a solver without core_losses fails here instead of a silent 0
        core = float(sum(region.loss for region in solver.core_losses.regions))
        p_mech, p_phases, p_other = window['p_mech'], window['p_phases'], window['p_other']
        p_in = p_phases + p_other
        values.update(mechanical_power=p_mech, electrical_power=p_phases, other_electrical_power=p_other,
                      copper_loss=window['copper'], eddy_loss=losses['eddy'], hysteresis_loss=losses['hysteresis'],
                      surface_loss=losses['surface'], homogenized_loss=losses['homogenized'], core_loss=core,
                      numerical_loss=losses['numerical'], stored_power=losses['stored'])
        values['power_balance_error'] = (p_in - p_mech - window['copper'] - losses['eddy'] - losses['hysteresis']
                                         - losses['surface'] - losses['homogenized'] - losses['numerical']
                                         - losses['stored'])
        if p_mech > 0.0:
            efficiency = (p_mech - core) / p_in if p_in > 0.0 else math.nan
        elif p_mech < 0.0:
            efficiency = -p_in / (-p_mech + core) if p_in < 0.0 else math.nan
        else:
            efficiency = math.nan
        values['efficiency'] = efficiency
        return {'values': values, 'mode': window['mode'],
                'torque_harmonics': {'order': orders.tolist(), 'frequency': (orders / period).tolist(),
                                     'amplitude': amplitudes.tolist(), 'phase': phases.tolist()},
                'window': [float(times[0] - period / samples), float(times[-1])] if window['mode'] == 'time_domain'
                else [0.0, period], 'samples': int(samples), 'resampled': bool(window['resampled']),
                'warnings': warnings, 'offset': offset}

    # ---- views -----------------------------------------------------------------------------------------------------
    def feature_scalars(self, solver) -> dict:
        """{<name>_<suffix>: value} (solver_hooks.ScalarFeature); {} before the first step / solve."""
        if self._periodic(solver) is None and self._count == 0:
            return {}
        values = self.evaluate(solver)['values']
        return {f'{self.name}_{suffix}': float(values.get(suffix, math.nan))
                for suffix, _ in output_names(self.phase_names)}

    def result(self, solver) -> dict:
        """'table': rows [quantity, value, unit] of every output, plus values {quantity: value}, torque_harmonics
        (order of 1 / period, frequency [Hz], amplitude [N m] (order 0: the mean), phase [deg] in the sine convention of
        absolute time), window [t_start, t_end] [s], samples, resampled, mode, warnings, time."""
        outputs = self.evaluate(solver) if (self._periodic(solver) is not None or self._count) else self._empty()
        values = outputs['values']
        rows = [[name, float(values.get(name, math.nan)), unit] for name, unit in output_names(self.phase_names)]
        return {'kind': 'table', 'columns': ['quantity', 'value', 'unit'], 'units': ['', '', ''], 'rows': rows,
                'values': {name: value for name, value, _ in rows},
                **{key: outputs[key] for key in ('torque_harmonics', 'window', 'samples', 'resampled', 'mode',
                                                  'warnings')}, 'time': float(solver.time)}

    def series(self, solver, quantity) -> tuple:
        """(t [s], values, unit) of one series_names quantity: every recorded step (time-dependent), or one period
        synthesised at the band samples, t = 0 .. T with both ends (periodic steady state); dq series at the analysis
        offset (NaN while 'flux' alignment has no window, or when the sector has no order p)."""
        units = series_names(self.phase_names)
        if quantity not in units:
            raise ValueError(f"{self.label}: unknown series {quantity!r}; valid: {', '.join(units)}")
        periodic = self._periodic(solver)
        if periodic is not None:
            data = self._periodic_window(solver, periodic)
            closing = np.append(np.arange(data['times'].size), 0)   # the period closed at T: the first sample again
            times = np.append(data['times'], float(data['period']))
            theta = np.append(data['theta'], data['theta'][0] + data['omega'] * data['period'])
            torque = data['torque'][closing]
            speed = np.full(times.size, data['omega'])
            linkage, voltage, current, emf = (data[key][:, closing] for key in ('linkage', 'voltage', 'current',
                                                                                 'back_emf'))
        else:
            if self._count == 0:
                return np.zeros(0), np.zeros(0), units[quantity]
            rows = self._rows[:self._count]
            m, base = self.m, len(_COLUMNS)
            times, theta, speed, torque = (rows[:, _COLUMN[name]] for name in ('t', 'theta', 'omega', 'torque'))
            linkage, voltage, current, emf = (rows[:, base + block * m:base + (block + 1) * m].T for block in range(4))
        phase_series = {f'{phase}_{suffix}': array[index] for index, phase in enumerate(self.phase_names)
                        for suffix, array in (('flux_linkage', linkage), ('voltage', voltage), ('current', current),
                                              ('back_emf', emf))}
        if quantity in phase_series:
            values = phase_series[quantity]
        elif quantity == 'torque':
            values = torque
        elif quantity == 'angle':
            values = np.degrees(theta)
        elif quantity == 'speed':
            values = speed * 60.0 / (2.0 * math.pi)
        elif quantity == 'electrical_power':
            values = np.sum(voltage * current, axis=0)
        elif quantity == 'mechanical_power':
            values = torque * speed
        else:   # the electrical angle and the dq series need the offset
            offset = self._series_offset(solver)
            if quantity == 'electrical_angle':
                values = np.degrees(self.pole_pairs * theta + offset)
            else:
                psi = self._space_vector(linkage, theta, offset)
                amps = self._space_vector(current, theta, offset)
                values = {'psi_d': psi.real, 'psi_q': psi.imag, 'i_d': amps.real, 'i_q': amps.imag,
                          'torque_dq': 0.5 * self.m * self.pole_pairs * np.imag(np.conj(psi) * amps)}[quantity]
        return np.array(times, dtype=np.float64), np.array(values, dtype=np.float64), units[quantity]

    def _series_offset(self, solver) -> float:
        if self._no_fundamental:
            return math.nan
        if self.alignment == 'offset':
            return self.electrical_offset
        outputs = self.evaluate(solver) if (self._periodic(solver) is not None or self._count) else None
        return math.nan if outputs is None or 'offset' not in outputs else outputs['offset']
