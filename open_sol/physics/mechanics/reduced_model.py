"""Reduced model of a FEM solid from its vibration modes: a few oscillators, driven by an acceleration of the base, by
the solid's own loads and by the voltage of one electrode (piezoelectric, or the electrostatic_transducer about its
bias), with the displacement at chosen points and the electrode's charge as outputs, plus the static contribution of
every mode left out. ReducedModel holds the numbers (Python arrays, frequency response, state space),
ReducedModelFeature is the runtime of the feature reduced_model; reduced_model_export.py writes the circuit files. Host
numpy."""
# Modes phi_i real, peak node 1 m, m_i = phi_i . M phi_i, k_i = w_i^2 m_i, every electrode at 0 V (piezoelectric) or the
# bias held (transducer). u is relative to the supports. Inputs s_a with nodal loads b_a per unit: base acceleration
# b = -M r, the solid's loads b = f, the voltage b = eta (transducer) or the piezoelectric force of 1 V.
#     q_i'' + 2 zeta_i w_i q_i' + w_i^2 q_i = sum_a F_ia s_a / m_i,   F_ia = phi_i . b_a
#     u = sum_i phi_i q_i + sum_a D_a s_a,         D_a = K^-1 b_a - sum_i phi_i F_ia / k_i
#     Q = sum_i theta_i q_i + C_r v + sum_a E_a s_a,   i = dQ/dt into the electrode
# theta_i = F_i,voltage: the charge that mode i puts on the electrode at 0 V is also the modal force per volt
# (reciprocity), so the electrical port is passive. With x_v = K^-1 b_v: C_r = C_static - sum_i theta_i^2 / k_i,
# E_a = x_v . b_a - sum_i theta_i F_ia / k_i. K is the free block of the pencil the modes were solved with (the coupled
# operator of a piezoelectric solid), factorised once more for the static columns. The model is exact at rest and at the
# kept resonances; between them the left-out modes answer as at rest.
# Size of that error: r = D_a over every node is what the left-out modes add, w^2 y with y = K^-1 M r its first
# correction, so w_l^2 = r . M r / r . M y (a mean of the left-out w_j^2 weighted with their share in r) is reported per
# input and the relative error of the static part is about (w / w_l)^2.
import math
import weakref
from dataclasses import dataclass, field

import numpy as np

from ...core.solver_base import ResultNotSolved
from .modal_superposition import AXES, ModalBasis, SolidLayout, superposition_refusal

ACCELERATION, LOADS, VOLTAGE = 'acceleration', 'loads', 'voltage'
SPICE, VERILOG_A = 'spice', 'verilog_a'
_NO_SHARE = 1e-12        # squared relative size below which a residual vector is round-off
_FLEXIBILITY = 1e-6      # relative: a residual flexibility below minus this means modes of another operator
TABLE_COLUMNS = ('resonance_number', 'frequency', 'damping_ratio', 'modal_mass', 'modal_stiffness',
                 'participation_factor', 'modal_load', 'electrode_charge', 'motional_capacitance',
                 'motional_inductance', 'motional_resistance')


def reduction_refusal(physics) -> str:
    """Why the modes of the solid give no reduced model ('' when they do); a piezoelectric solid is taken."""
    refused = superposition_refusal(_Unpiezo(physics)) if physics.piezoelectric else superposition_refusal(physics)
    if refused:
        return refused
    return 'the mixed formulation' if getattr(physics, 'formulation', '') == 'mixed' else ''


class _Unpiezo:
    """The solid as superposition_refusal sees it without its piezoelectric flag."""
    piezoelectric = False

    def __init__(self, physics):
        self._physics = physics

    def __getattr__(self, name):
        return getattr(self._physics, name)


# ---- the numbers ----
@dataclass(eq=False)
class ReducedModel:
    """m modes, a mechanical inputs, o outputs (module header). Whole device, or per metre of depth (per_depth). forces
    (m, a) [N per m/s^2, N]; shapes (o, m) [m per m]; residual (o, a) [m per unit input]; electrode columns None without
    an electrode: charges theta (m,) [C/m], residual_voltage (o,) [m/V], residual_charge (a,) [C per unit input],
    static_capacitance and capacitance C_r [F]. outputs: [(name, axis, node position)]; left_out {input: Hz}."""
    numbers: np.ndarray
    omega: np.ndarray
    damping: np.ndarray
    masses: np.ndarray
    inputs: tuple
    forces: np.ndarray
    outputs: list
    shapes: np.ndarray
    residual: np.ndarray
    left_out: dict
    direction: tuple = None
    per_depth: bool = False
    charges: np.ndarray = None
    residual_voltage: np.ndarray = None
    residual_charge: np.ndarray = None
    static_capacitance: float = None
    capacitance: float = None
    notes: list = field(default_factory=list)      # what the header of an exported file adds (bias, ...)
    warnings: list = field(default_factory=list)

    @property
    def frequencies(self) -> np.ndarray:
        return self.omega / (2.0 * math.pi)

    @property
    def stiffnesses(self) -> np.ndarray:
        return self.omega ** 2 * self.masses

    @property
    def has_port(self) -> bool:
        return self.charges is not None

    def _drives(self) -> tuple:
        """((m, n) modal forces, (o, n) output residuals, (n,) charge residuals) per input, the voltage last."""
        if not self.has_port:
            return self.forces, self.residual, np.zeros(len(self.inputs))
        return (np.column_stack([self.forces, self.charges]), np.column_stack([self.residual, self.residual_voltage]),
                np.append(self.residual_charge, self.capacitance))

    def response(self, frequencies, **amplitudes) -> dict:
        """Complex amplitudes over `frequencies` [Hz] (exp(+j w t)) for the input amplitudes acceleration= [m/s^2],
        loads= [1], voltage= [V]: 'displacement' (nf, o) [m], and with an electrode 'charge' and 'current' (nf,)."""
        names = (*self.inputs, VOLTAGE) if self.has_port else self.inputs
        unknown = sorted(set(amplitudes) - set(names))
        if unknown:
            raise ValueError(f"reduced model: no input {', '.join(unknown)}; it has {', '.join(names)}")
        drive = np.array([amplitudes.get(name, 0.0) for name in names], dtype=np.complex128)
        forces, residual, charge = self._drives()
        w = 2.0 * math.pi * np.atleast_1d(np.asarray(frequencies, dtype=np.float64))[:, None]
        modal = (forces @ drive) / (self.masses * (self.omega ** 2 - w ** 2 + 2j * self.damping * self.omega * w))
        result = {'displacement': modal @ self.shapes.T + residual @ drive}
        if self.has_port:
            result['charge'] = modal @ self.charges + charge @ drive
            result['current'] = 1j * w[:, 0] * result['charge']
        return result

    def state_space(self) -> tuple:
        """(A, B, C, D) of x' = A x + B s, y = C x + D s: x = (q_1 .. q_m, q_1' .. q_m'), s the inputs in order (the
        voltage last), y the displacements and, with an electrode, its charge."""
        forces, residual, charge = self._drives()
        count = len(self.omega)
        a = np.block([[np.zeros((count, count)), np.eye(count)],
                      [-np.diag(self.omega ** 2), -np.diag(2.0 * self.damping * self.omega)]])
        b = np.vstack([np.zeros_like(forces), forces / self.masses[:, None]])
        shapes, direct = self.shapes, residual
        if self.has_port:
            shapes, direct = np.vstack([shapes, self.charges]), np.vstack([direct, charge])
        return a, b, np.hstack([shapes, np.zeros_like(shapes)]), direct

    def table(self) -> dict:
        """The result 'table': one row per mode; NaN where an input or the electrode is missing."""
        count = len(self.omega)
        missing = np.full(count, math.nan)

        def force(name):
            return self.forces[:, self.inputs.index(name)] if name in self.inputs else missing
        columns = [self.numbers, self.frequencies, self.damping, self.masses, self.stiffnesses,
                   -force(ACCELERATION) / self.masses, force(LOADS)]
        if self.has_port:
            coupled = np.where(self.charges != 0.0, self.charges, math.nan) ** 2
            columns += [self.charges, self.charges ** 2 / self.stiffnesses, self.masses / coupled,
                        2.0 * self.damping * self.omega * self.masses / coupled]
        else:
            columns += [missing] * 4
        rows = [[int(row[0]), *(float(value) for value in row[1:])] for row in zip(*columns)]
        whole = not self.per_depth
        units = (['1', 'Hz', '1', 'kg', 'N/m', '1', 'N', 'C/m', 'F', 'H', 'Ohm'] if whole else
                 ['1', 'Hz', '1', 'kg/m', 'N/m^2', '1', 'N/m', 'C/m^2', 'F/m', 'H m', 'Ohm m'])
        table = {'kind': 'table', 'columns': list(TABLE_COLUMNS), 'units': units, 'rows': rows,
                 'left_out_frequency': min(self.left_out.values(), default=math.inf),
                 'warnings': list(self.warnings)}
        if self.has_port:
            table.update(static_capacitance=self.static_capacitance, residual_capacitance=self.capacitance)
        return table


# ---- the solid's side ----
class _ReductionBasis(ModalBasis):
    """ModalBasis that also takes a piezoelectric solid: `modes` and `_mass` are those of the displacement, `full_modes`
    of every coupled dof. depth [m]: the length of a planar solid given per metre."""

    def __init__(self, physics, label, depth=None):
        solve = physics.eigen_solve
        if solve is None or physics.modal_mass is None or not solve.resonances:
            raise ResultNotSolved(f'{label}: needs the vibration modes of an eigenfrequency study')
        refused = reduction_refusal(physics)
        if refused:
            raise ValueError(f'{label}: not available with {refused}')
        if any(np.iscomplexobj(mode.displacement) for mode in solve.resonances):
            raise ValueError(f'{label}: the modes are damped (complex: a mechanical_loss_factor or a resistive_load '
                             'electrode); remove the loss and set the damping ratio of this feature instead')
        if physics.system.n_rigid_motions:
            raise ValueError(f'{label}: the solid has {physics.system.n_rigid_motions} free rigid motion(s), which are '
                             'not among the modes: add supports (they are what moves with the base)')
        self.layout = SolidLayout(physics)
        self.dimensions = self.layout.dimensions
        self.depth, self.per_depth = physics._duffing_depth()
        if depth is not None:
            if not self.per_depth:
                raise ValueError(f'{label}: depth is for a planar solid without a thickness; this one is a whole body')
            self.depth, self.per_depth = float(depth), False
        self.full_modes = [np.asarray(mode.displacement, dtype=np.float64).reshape(-1) for mode in solve.resonances]
        self._mass, self.modes = physics.modal_mass, self.full_modes
        if physics.piezoelectric:
            piezo = physics._piezo_system
            self._mass = piezo.displacement_block(physics.modal_mass)['mass']
            self.modes = [mode[piezo.displacement_dofs] for mode in self.full_modes]
        self.omega = np.array([mode.omega for mode in solve.resonances], dtype=np.float64)
        if not np.all(self.omega > 0.0):
            raise ValueError(f'{label}: a mode has frequency 0')
        self.masses = self.depth * np.array([mode @ (self._mass @ mode) for mode in self.modes])

    def inertia(self, vector) -> np.ndarray:
        return self._mass @ vector


class _StaticSolver:
    """K^-1 of the operator the modes were solved with, supports held and electrodes at given voltages; one
    factorisation, freed by release()."""

    def __init__(self, physics):
        from ...fem.assembly import congruence
        from ...fem.fixed_pattern import free_restriction
        self.piezo = physics._piezo_system if physics.piezoelectric else None
        if self.piezo is None:
            self.operator, free = physics._pencil_stiffness(with_loads=True), np.asarray(physics.system.free, bool)
            reduced = self.operator
        else:
            piezo = self.piezo
            self.operator, self._map, free = piezo.pencil_operator, piezo.column_map, piezo.free
            reduced = piezo.reduced if self.operator is piezo.operator else congruence(self._map, self.operator)
        self._free = np.flatnonzero(free)
        self._factor = physics.system.runtime.factorize_host(free_restriction(reduced.tocsr(), free), real=True,
                                                             symmetric=True)

    def release(self) -> None:
        from ...solvers.sparse_direct import release_factor
        release_factor(self._factor)

    def displaced(self, load) -> np.ndarray:
        """Displacement (n d,) under the nodal load (n d,), electrodes at 0 V (floating ones uncharged)."""
        solution = np.zeros(self.operator.shape[0])
        if self.piezo is None:
            solution[self._free] = self._factor.solve_host(load[self._free])
            return solution
        solution[self.piezo.displacement_dofs] = load
        return self._solve(solution)[self.piezo.displacement_dofs]

    def _solve(self, load, fixed=None) -> np.ndarray:
        if fixed is not None:
            load = load - self.operator @ fixed
        reduced = np.zeros(load.size)
        reduced[self._free] = self._factor.solve_host((self._map.T @ load)[self._free])
        solution = self._map @ reduced
        return solution if fixed is None else solution + fixed

    def charge(self, solution, electrode) -> float:
        """Of the electrode's drawn part."""
        return self.piezo.electrode_values(solution, self.operator @ solution, drawn=True)[electrode][1]

    def unit_voltage(self, electrode) -> tuple:
        """(displacement (n d,), charge) at 1 V on a piezoelectric electrode, the others as in `displaced`."""
        dofs = next(np.asarray(item.dofs, dtype=np.int64) for item in self.piezo.electrodes if item.name == electrode)
        fixed = np.zeros(self.operator.shape[0])
        fixed[dofs] = 1.0
        solution = self._solve(np.zeros(fixed.size), fixed)
        return solution[self.piezo.displacement_dofs], self.charge(solution, electrode)


def _checked_electrode(physics, electrode, label):
    """The solid's ElectrostaticBias when `electrode` is its biased electrode, None for a piezoelectric one."""
    if physics.piezoelectric:
        piezo = physics._piezo_system
        names = {item.name: item.connection for item in piezo.electrodes}
        if names.get(electrode) != 'voltage':
            state = f'has connection {names[electrode]}' if electrode in names else 'is no electrode of the solid'
            raise ValueError(f"{label}: '{electrode}' {state}; it must be one with connection voltage (electrodes: "
                             f"{', '.join(names) or 'none'})")
        if list(names.values()).count('voltage') < 2 and not piezo.planes.odd_dofs.size:
            raise ValueError(f"{label}: '{electrode}' is the only voltage electrode: a second one (the ground) must "
                             'take the opposite charge')
        return None
    bias = physics.electrostatic_bias
    if bias is None:
        raise ValueError(f"{label}: electrode '{electrode}' needs piezoelectric on or an electrostatic_transducer on "
                         'the solid')
    if bias.electrode != electrode:
        raise ValueError(f"{label}: the solid's transducer '{bias.name}' drives the electrode '{bias.electrode}', not "
                         f"'{electrode}'")
    if bias.small_signal != 'constant_voltage':
        raise ValueError(f"{label}: set small_signal constant_voltage on '{bias.name}': the modes must be those at a "
                         'held voltage, the circuit then sets the voltage')
    if bias.state is None:
        raise ResultNotSolved(f'{label}: needs the modes solved about the bias')
    return bias


def _left_out(basis, solver, residual, static) -> float:
    """w_l / (2 pi) of a residual vector (module header); inf when nothing is left out."""
    inertia = basis.inertia(residual)
    size = float(residual @ inertia)
    if not size > _NO_SHARE * float(static @ basis.inertia(static)):
        return math.inf
    return math.sqrt(size / float(solver.displaced(inertia) @ inertia)) / (2.0 * math.pi)


def reduce_solid(physics, label, *, mode_numbers=None, damping_ratio=0.01, damping_table=(), direction=None,
                 loads=False, electrode='', points=(), depth=None) -> ReducedModel:
    """ReducedModel of the solid's last modes. mode_numbers: 1-based resonance numbers (None: all); damping_table: rows
    (resonance number, damping ratio) that replace damping_ratio; direction: of the base acceleration (None: no such
    input); loads: the solid's loads x one factor as an input; electrode: '' none; depth [m] of a planar solid."""
    basis = _ReductionBasis(physics, label, depth)
    count = len(basis.modes)
    numbers = list(range(1, count + 1)) if mode_numbers is None else [int(number) for number in mode_numbers]
    if not numbers or len(set(numbers)) != len(numbers) or min(numbers) < 1 or max(numbers) > count:
        raise ValueError(f'{label}: mode_numbers must be distinct numbers from 1 to {count} (the modes solved), got '
                         f'{numbers}')
    kept = np.array(numbers) - 1
    kept = kept[np.argsort(basis.omega[kept], kind='stable')]
    omega, damping = basis.omega[kept], np.full(len(kept), float(damping_ratio))
    for number, ratio in damping_table:
        place = np.flatnonzero(kept + 1 == number)
        if not place.size:
            raise ValueError(f'{label}: damping_table names mode {number:g}, which is not in the reduced model')
        damping[place] = ratio
    if not np.all((damping > 0.0) & (damping < 1.0)):
        raise ValueError(f'{label}: damping ratios must lie between 0 and 1')

    bias = _checked_electrode(physics, electrode, label) if electrode else None
    inputs = {}
    if direction is not None:
        direction = np.asarray(direction, dtype=np.float64)
        length = float(np.linalg.norm(direction))
        if not (math.isfinite(length) and length > 0.0):
            raise ValueError(f'{label}: the direction of the base acceleration is zero')
        direction = direction / length
        if getattr(physics, '_axisymmetric', False) and direction[0]:
            raise ValueError(f'{label}: the base of an axisymmetric solid moves along its axis only')
        inputs[ACCELERATION] = -basis.inertia(np.tile(direction, len(basis.layout.points)))
    if loads:
        if physics.prestressed:
            raise ValueError(f'{label}: the loads make the static state of the modes (stress_stiffening, '
                             'geometric_nonlinearity or a transducer) and cannot be an input at the same time')
        if getattr(physics, 'process_steps', None) is not None:
            raise ValueError(f'{label}: the loads belong to the process steps of the solid and cannot be an input')
        inputs[LOADS] = physics._external_load()
        if not np.any(inputs[LOADS]):
            raise ValueError(f'{label}: the solid has no load (traction, pressure, body force or frame load) for the '
                             'input loads')
    if not inputs and not electrode:
        raise ValueError(f'{label}: no input: set base_acceleration, loads or an electrode')

    # factors of the whole device: the drawn part x mirror images x depth
    whole, volts, images = basis.depth * (1.0 if bias is None else bias.field.scale), 1.0, ''
    if electrode and bias is None:   # port volts per volt of the drawn electrode (piezo_mirror header)
        copies, _, volts, images = physics._piezo_system.planes.circuit(electrode)
        whole *= copies
    modes = [basis.modes[index] for index in kept]
    masses = basis.masses[kept] * (whole / basis.depth)
    stiffnesses = omega ** 2 * masses
    d = basis.dimensions
    nodes = [basis.layout.nearest(point) for point in points]
    outputs = [(f'u{number}_{axis}', axis, tuple(float(value) for value in basis.layout.points[node]))
               for number, node in enumerate(nodes, start=1) for axis in AXES[:d]]
    rows = np.array([d * node + axis for node in nodes for axis in range(d)], dtype=np.int64)
    shapes = np.array([mode[rows] for mode in modes]).T.reshape(len(rows), len(modes))

    def left(static, forces):
        """What the kept modes miss of a static displacement."""
        rest = static.copy()
        for mode, share in zip(modes, forces / stiffnesses):
            rest -= share * mode
        return rest

    solver = _StaticSolver(physics)
    try:
        columns, left_out, port = [], {}, {}
        statics = {name: solver.displaced(load) for name, load in inputs.items()}
        forces = {name: whole * np.array([mode @ load for mode in modes]) for name, load in inputs.items()}
        for name, load in inputs.items():
            rest = left(statics[name], forces[name])
            flexibility = whole * float(load @ statics[name])
            if flexibility - float(np.sum(forces[name] ** 2 / stiffnesses)) < -_FLEXIBILITY * flexibility:
                raise ValueError(f'{label}: the modes store more energy under {name} than the solid itself: they do '
                                 'not belong to its present state (solve the eigenfrequency study again)')
            columns.append(rest[rows])
            left_out[name] = _left_out(basis, solver, rest, statics[name])
        if electrode:
            if bias is None:
                static, charge = solver.unit_voltage(electrode)
                static = static / volts
                charges = whole / volts * np.array([solver.charge(basis.full_modes[index], electrode)
                                                    for index in kept])
                total = whole / volts ** 2 * charge
            else:
                point = bias.state[1]
                static = solver.displaced(point.transduction)
                charges = whole * np.array([mode @ point.transduction for mode in modes])
                total = whole * (bias._checked_capacitance(point) + float(point.transduction @ static))
            rest = left(static, charges)
            capacitance = total - float(np.sum(charges ** 2 / stiffnesses))
            if not capacitance > 0.0:
                raise ValueError(f"{label}: the modes leave the electrode '{electrode}' a capacitance of "
                                 f'{capacitance:.3g} (static {total:.3g}): they do not belong to the present state of '
                                 'the solid (solve the eigenfrequency study again)')
            left_out[VOLTAGE] = _left_out(basis, solver, rest, static)
            port = {'charges': charges, 'residual_voltage': rest[rows], 'static_capacitance': total,
                    'capacitance': capacitance,
                    'residual_charge': np.array([whole * float(static @ load) - float(np.sum(
                        charges * forces[name] / stiffnesses)) for name, load in inputs.items()])}
    finally:
        solver.release()
    model = ReducedModel(
        numbers=kept + 1, omega=omega, damping=damping, masses=masses, inputs=tuple(inputs),
        forces=np.array([forces[name] for name in inputs]).T.reshape(len(modes), len(inputs)), outputs=outputs,
        shapes=shapes, residual=np.array(columns).T.reshape(len(rows), len(inputs)), left_out=left_out,
        direction=None if direction is None else tuple(float(value) for value in direction),
        per_depth=basis.per_depth, **port)
    _add_notes(model, physics, bias, electrode)
    if images:
        model.notes.append(f'Mirror planes: {images}.')
    return model


def _add_notes(model, physics, bias, electrode) -> None:
    if bias is not None:
        point = bias.state[1]
        model.notes.append(f'Linearised about the bias {point.voltage:g} V of electrode {electrode} (deflection '
                           f'{point.deflection:.6g} m): the voltage at the port is the small change v on top of the '
                           'bias, not the total voltage.')
    elif electrode:
        model.notes.append(f'Port: piezoelectric electrode {electrode}; the other voltage electrodes are the terminal '
                           'n, floating ones carry no charge.')
    if physics.prestressed and bias is None:
        model.notes.append('Linearised about the static state of the solid (its loads).')
    highest = float(model.frequencies[-1])
    low = {name: value for name, value in model.left_out.items() if value <= highest}
    if low:
        model.warnings.append('modes left out of the model lie at about '
                              f"{', '.join(f'{value:.4g} Hz for {name}' for name, value in low.items())}, below the "
                              f'highest kept one ({highest:.4g} Hz): they answer as at rest there; solve and keep '
                              'every mode from the lowest one on')
    if getattr(physics, 'squeeze_films', None):
        model.warnings.append('the damping of the gas films is not in the damping ratios: enter 1 / (2 q_gas) of the '
                              'resonance table per mode in damping_table')


# ---- the feature ----
class ReducedModelFeature:
    """Runtime of the feature reduced_model: the ReducedModel of the solid's last modes (kept until it solves them
    again), its table and its circuit file. options: the keywords of reduce_solid; displacement_scale [m per V] and
    acceleration_scale [m/s^2 per V] of the file; file_format 'spice' or 'verilog_a'."""

    def __init__(self, name, *, file_format=SPICE, displacement_scale=1e-9, acceleration_scale=1.0, **options):
        self.name, self.file_format = name, file_format
        self.displacement_scale, self.acceleration_scale = float(displacement_scale), float(acceleration_scale)
        self.options = options
        self._solve = self._model = None

    @property
    def label(self) -> str:
        return f"reduced_model '{self.name}'"

    def model(self, physics) -> ReducedModel:
        solve = physics.eigen_solve
        if solve is None or self._solve is None or self._solve() is not solve:
            self._solve = self._model = None
            model = reduce_solid(physics, self.label, **self.options)
            self._solve, self._model = weakref.ref(solve), model
        return self._model

    def result(self, physics) -> dict:
        from .reduced_model_export import circuit_file
        model = self.model(physics)
        return {**model.table(), **circuit_file(model, self.name, self.file_format, self.displacement_scale,
                                                self.acceleration_scale)}
