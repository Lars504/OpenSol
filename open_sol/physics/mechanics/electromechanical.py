"""Coupling of the vibration modes of a piezoelectric solid to the circuit on one electrode: electrode charge, modal
mass, motional and clamped capacitance per mode, the coupling rate to a microwave resonator and the decay into a line
(ElectromechanicalCoupling, the runtime of the electromechanical_coupling feature); host numpy."""
# The modes are those of the eigen-solve with every voltage electrode at 0 V. One mode shape x (any scale) carries the
# charge theta x on the electrode (PiezoSystem.electrode_values) and the mass x^T M x of the displacement dofs (the
# potential rows of M are empty); only theta^2 / m enters, so the scale drops out except in the two columns that name it
# (peak |u| = 1 m). A 2D solid is per metre of depth: charge, mass and capacitance x length. Mirror planes: the numbers
# of the full structure, one circuit on the electrode and its images (piezo_mirror header). The circuit formulas are
# quantum.transducer's
# (through model.quantum_seam, imported when evaluated).
import math
from dataclasses import dataclass, replace

import numpy as np

COUPLING_COLUMNS = ('mechanical_mode', 'frequency', 'electrode_charge', 'effective_mass', 'motional_capacitance',
                    'clamped_capacitance', 'k_eff_squared', 'total_capacitance', 'loaded_frequency', 'coupling_rate',
                    'line_linewidth', 'line_shift')
COUPLING_UNITS = ('1', 'Hz', 'C/m', 'kg', 'F', 'F', '1', 'F', 'Hz', 'Hz', 'Hz', 'Hz')
_TWO_PI = 2.0 * math.pi
_RIGID_RATIO = 1e-5     # frequency / the highest solved one below which a mode is a rigid motion (round-off frequency)
_IMAGINARY = 1e-9       # |Im| / |Re| of a mode shape above which it is no real standing vibration


@dataclass(frozen=True, eq=False)
class ElectrodeModes:
    """What the last eigen-solve gives at one electrode: modes {number: quantum_seam.ElectromechanicalModeData} (rigid
    motions left out), circuit (quantum_seam.ElectrodeCircuitData), table (the feature result)."""
    modes: dict
    circuit: object
    table: dict


class ElectromechanicalCoupling:
    """Runtime of one electromechanical_coupling feature. electrode: name of an electrode feature with connection
    voltage; length [m]: the depth of a 2D solid (None: a 3D one); microwave_frequency [Hz] (None: in tune with each
    mode); total_capacitance [F] or impedance [Ohm] of the microwave resonator (both None: no coupling rate);
    line_impedance [Ohm]."""

    def __init__(self, name, electrode, length=None, microwave_frequency=None, total_capacitance=None, impedance=None,
                 line_impedance=50.0):
        if total_capacitance is not None and impedance is not None:
            raise ValueError(f"electromechanical_coupling '{name}': give total_capacitance or impedance, not both")
        self.name, self.electrode = name, electrode
        self.length = None if length is None else float(length)
        self.microwave_frequency, self.total_capacitance = microwave_frequency, total_capacitance
        self.impedance, self.line_impedance = impedance, float(line_impedance)
        self._kept = None   # (eigen_solve, ElectrodeModes)

    def _label(self) -> str:
        return f"electromechanical_coupling '{self.name}'"

    def evaluate(self, solver) -> ElectrodeModes:
        """ElectrodeModes of the solver's last eigen-solve (kept while it is the solver's); ValueError before one."""
        solve = getattr(solver, 'eigen_solve', None)
        if solve is None:
            raise ValueError(f'not solved yet: {self._label()} needs the vibration modes of an eigen-solve')
        if self._kept is None or self._kept[0] is not solve:
            self._kept = (solve, self._evaluate(solver, solve))
        return self._kept[1]

    def _electrode_system(self, solver):
        """The PiezoSystem of the solver with this electrode checked."""
        if not solver.piezoelectric:
            raise ValueError(f'{self._label()}: piezoelectric is off on the solid')
        system = solver._piezo_system
        electrode = next((item for item in system.electrodes if item.name == self.electrode), None)
        if electrode is None:
            raise ValueError(f"{self._label()}: '{self.electrode}' is no electrode of the solid (electrodes: "
                             f"{', '.join(item.name for item in system.electrodes) or 'none'})")
        if electrode.connection != 'voltage':
            raise ValueError(f"{self._label()}: electrode '{self.electrode}' has connection {electrode.connection}; "
                             'its circuit is described here, so solve the modes with it at a fixed voltage '
                             '(short circuit)')
        if system.loads:
            raise ValueError(f"{self._label()}: electrode '{system.loads[0][0]}' has a resistive_load, which damps the "
                             'modes; the coupling is defined for undamped ones (line_impedance gives the decay into a '
                             'line)')
        return system

    def _mode_values(self, system, mass, number, displacement):
        """(charge [C/m], mass [kg]) of the drawn part of a mode at peak |u| = 1 m."""
        mode = np.asarray(displacement)
        if np.iscomplexobj(mode):
            if np.max(np.abs(mode.imag)) > _IMAGINARY * np.max(np.abs(mode.real)):
                raise ValueError(f'{self._label()}: vibration mode {number} is complex (a Bloch phase or damping): the '
                                 'charge on one electrode is defined for a real standing vibration')
            mode = mode.real
        mode = np.asarray(mode, dtype=np.float64)
        nodal = mode[system.displacement_dofs].reshape(-1, system.components)
        peak = math.sqrt(float(np.max(np.sum(nodal ** 2, axis=1))))
        if not peak > 0.0:
            raise ValueError(f'{self._label()}: vibration mode {number} has no displacement')
        charge = system.electrode_values(mode, system.operator @ mode, drawn=True)[self.electrode][1]
        depth = self._depth()
        return depth * charge / peak, depth * float(mode @ (mass @ mode)) / peak ** 2

    def _depth(self) -> float:
        """length [m] of a 2D solid (its numbers are per metre), 1 for a 3D one."""
        return 1.0 if self.length is None else self.length

    def _evaluate(self, solver, solve) -> ElectrodeModes:
        from ...model.quantum_seam import ElectrodeCircuitData, ElectromechanicalModeData, electromechanical_numbers
        system = self._electrode_system(solver)
        omega = None if self.microwave_frequency is None else _TWO_PI * float(self.microwave_frequency)
        copies, terminal, voltage, images = system.planes.circuit(self.electrode)
        circuit = ElectrodeCircuitData(self._depth() * terminal / voltage * system.clamped_capacitance(self.electrode),
                                       self.total_capacitance, self.impedance, omega, self.line_impedance)
        highest = max((float(resonance.omega) for resonance in solve.resonances), default=0.0)
        modes, rows, notes, matched = {}, [], [images] if images else [], 0
        for number, resonance in enumerate(solve.resonances, start=1):
            if not float(resonance.omega) > _RIGID_RATIO * highest:
                rows.append([number, float(resonance.frequency)] + [math.nan] * (len(COUPLING_COLUMNS) - 2))
                notes.append(f'mode {number}: a rigid motion, no coupling')
                continue
            charge, mass = self._mode_values(system, solver.modal_mass, number, resonance.displacement)
            charge, mass = terminal * charge, copies * mass
            mode = ElectromechanicalModeData(getattr(solver, 'name', 'solid'), number, float(resonance.omega), charge,
                                             mass)
            modes[number] = mode
            used = circuit
            if circuit.impedance is not None and omega is None:   # its capacitance falls with the mode's frequency
                try:
                    circuit.resonator(mode)
                    matched += 1
                except ValueError as error:
                    used = replace(circuit, impedance=None)
                    notes.append(f'mode {number}: {error}')
            numbers = electromechanical_numbers(mode, used)
            rows.append([number, float(resonance.frequency), charge, mass, numbers['motional_capacitance'],
                         circuit.clamped_capacitance, numbers['k_eff_squared'], numbers['total_capacitance'],
                         numbers['omega_loaded'] / _TWO_PI, numbers['coupling'] / _TWO_PI,
                         numbers['line_rate'] / _TWO_PI, numbers['line_shift'] / _TWO_PI])
        if not modes:
            raise ValueError(f'{self._label()}: the eigen-solve found no vibration mode (rigid motions only)')
        if circuit.impedance is not None and omega is None and not matched:
            raise ValueError(f'{self._label()}: ' + '; '.join(notes))
        if not circuit.has_resonator:
            notes.append('no microwave resonator given (total_capacitance or impedance): its columns are NaN')
        table = {'kind': 'table', 'columns': list(COUPLING_COLUMNS), 'units': list(COUPLING_UNITS), 'rows': rows,
                 'electrode': self.electrode, 'length': self.length,
                 'microwave_frequency': self.microwave_frequency, 'line_impedance': self.line_impedance,
                 'notes': notes}
        return ElectrodeModes(modes, circuit, table)
