"""Contract members shared by the 2D FDFD physics on Yee grids (FDFDPhysics) and on triangles (FEMFDFDPhysics):
HarmonicEMShell holds omega, the float32 state arrays, the permittivity slots (with hz eps_xy_update), the loss
protocol, the stationary / frequency_domain hooks, the loss budget requests and the worst power balance."""
import copy
import math

import numpy as np

from ....core.backend import host_copy, write_host_into
from ....core.constants import C0, DTYPE
from ..index_reference import OFF_DIAGONAL_ARRAY, OFF_DIAGONAL_SLOT
from ..placement import PERMITTIVITY_ARRAYS, PERMITTIVITY_SLOTS
from ..resonance_budget import mark_bound
from ..wavelength_rerun import WavelengthRerun

COMPONENT_UNITS = {'ez': 'V/m', 'hx': 'A/m', 'hy': 'A/m', 'hz': 'A/m', 'ex': 'V/m', 'ey': 'V/m'}
# MaterialGrid arrays the assembled system and the sheet-source currents read (a change reassembles)
SYSTEM_MATERIALS = {'ez': frozenset({'eps_r', 'sigma_e', 'mu_r', 'sigma_m'}),
                    'hz': frozenset({'eps_xx', 'eps_yy', OFF_DIAGONAL_ARRAY, 'sigma_e', 'mu_r', 'sigma_m'})}


def harmonic_state_names(polarization) -> tuple:
    """Float32 state arrays of a 2D FDFD physics: <out-of-plane>_re, _im and q_abs."""
    return f'{polarization}_re', f'{polarization}_im', 'q_abs'


class HarmonicEMShell(WavelengthRerun):
    """Mixin of the 2D FDFD contract: omega (a new value marks the system dirty), state(), inject_source (hz eps_xy
    change kept apart), materials_changed, take_absorbed_power, step / solve_harmonic, eps_xy(); the class gives
    _solve() and _mark_system_dirty(ports=True, omega_only=False)."""

    counts_undamped_poles = True   # index couplings: n0 with chi(omega) of the undamped poles (em.index_reference)

    def _init_harmonic_shell(self, wavelength, shape=None, fields=None):
        """omega of the wavelength setting, no eps_xy change yet, and the float32 state arrays (fields: an existing
        {name: array} of harmonic_state_names, else zeros of `shape`)."""
        wavelength = float(wavelength)
        if not (math.isfinite(wavelength) and wavelength > 0.0):
            raise ValueError(f'{type(self).__name__} wavelength must be finite and > 0 [m], got {wavelength!r}')
        self._omega = 2.0 * math.pi * C0 / wavelength
        self._coupled_eps_xy = None   # hz float32 eps_xy_update change (allocated by the first transfer)
        names = harmonic_state_names(self.polarization)
        if fields is None:
            fields = {name: self.xp.zeros(shape, dtype=DTYPE) for name in names}
        self._field_re, self._field_im, self._q_abs = (fields[name] for name in names)
        self.loss_budget_request = None   # dict (ports {name: mode_monitor index}, mode_monitor_count, region labels)
        self.loss_budgets = None          # resonance_budget dict per resonance of the last eigen solve, or None
        self._power_balance = None        # worst em_power_balance record of the driven solves (fdfd_power_balance)
        self.n_power_balances = 0         # driven solves whose balance was computed

    @property
    def permittivity_arrays(self) -> tuple:
        """MaterialGrid permittivity arrays the system reads: ('eps_r',) for ez, ('eps_xx', 'eps_yy') for hz."""
        return PERMITTIVITY_ARRAYS[self.polarization]

    @property
    def permittivity_slots(self) -> dict:
        """Source slot -> permittivity array (hz eps_xy_update is kept apart: eps_xy())."""
        return PERMITTIVITY_SLOTS[self.polarization]

    @property
    def omega(self) -> float:
        """Angular frequency [rad/s] of the next solve (the wavelength setting, or the study)."""
        return self._omega

    @omega.setter
    def omega(self, omega):
        omega = float(omega)
        if not (math.isfinite(omega) and omega > 0.0):
            raise ValueError(f'{type(self).__name__} omega must be finite and > 0 [rad/s], got {omega!r}')
        if omega != self._omega:
            self._omega = omega
            self._mark_system_dirty(omega_only=True)

    # --- PhysicsSolver contract ---

    def prepare(self, domain):
        return

    def step(self, t: float = None, dt: float = None):
        """Solve at omega when the system or the sources changed since the last solve (stationary study, flush)."""
        if self._solution_dirty:
            self._solve()

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        """Float32 <field>_re / _im and q_abs [W/m^3] of the last solve (zeros before), the permittivity arrays, sigma_e
        and 'q_accum': None (loss-protocol key, never a field)."""
        materials = self.domain.materials
        re_name, im_name, _ = harmonic_state_names(self.polarization)
        state = {re_name: self._field_re, im_name: self._field_im, 'q_abs': self._q_abs}
        for name in self.permittivity_arrays:
            state[name] = getattr(materials, name)
        state['sigma_e'] = materials.sigma_e
        state['q_accum'] = None
        return state

    def _slot_names(self) -> tuple:
        slots = tuple(self.permittivity_slots)
        return (*slots, OFF_DIAGONAL_SLOT) if self.polarization == 'hz' else slots

    def inject_source(self, name: str, array):
        """Copy a coupling's array into the permittivity array of slot `name` (ez 'eps_r_update'; hz 'eps_xx_update',
        'eps_yy_update'; hz 'eps_xy_update' = a change added to the material eps_xy) and reassemble at the next solve
        (no per-step soft-source slot: it has no harmonic meaning)."""
        xp = self.xp
        if self.polarization == 'hz' and name == OFF_DIAGONAL_SLOT:
            if self._coupled_eps_xy is None:
                self._coupled_eps_xy = xp.zeros(self._field_re.shape, dtype=DTYPE)
            xp.copyto(self._coupled_eps_xy, xp.asarray(array, dtype=DTYPE))
            self._mark_system_dirty(ports=False)   # port modes never see eps_xy
            return
        slots = self.permittivity_slots
        if name not in slots:
            raise ValueError(f"{type(self).__name__} ({self.polarization}) accepts sources "
                             f"{', '.join(self._slot_names())}; got '{name}'")
        xp.copyto(getattr(self.domain.materials, slots[name]), xp.asarray(array, dtype=DTYPE))
        self._mark_system_dirty()

    def materials_changed(self, names) -> None:
        if not SYSTEM_MATERIALS[self.polarization].isdisjoint(names):
            self._mark_system_dirty()

    def take_absorbed_power(self, merge_previous: bool = False):
        """EM loss protocol: q_abs [W/m^3] of the last solve (float32 run backend, overwritten by the next), None before
        the first solve; merge_previous is ignored (no accumulation window)."""
        return None if self.solved_omega is None else self._q_abs

    def solve_harmonic(self, omega):
        """Solve now at `omega` [rad/s] (frequency_domain study hook; reassembles only when omega or materials
        changed) and record the monitors."""
        self.omega = omega
        self._solve()

    def _coupled_eps_xy_state(self):
        """Snapshot solutions (materials): host copy of the hz eps_xy_update change, None before the first transfer."""
        return None if self._coupled_eps_xy is None else host_copy(self._coupled_eps_xy)

    def _restore_coupled_eps_xy(self, values):
        """Write a _coupled_eps_xy_state back in place (None: zeros when a change array exists)."""
        if values is None:
            if self._coupled_eps_xy is not None:
                self._coupled_eps_xy.fill(DTYPE(0.0))
            return
        if self._coupled_eps_xy is None:
            self._coupled_eps_xy = self.xp.zeros(values.shape, dtype=DTYPE)
        write_host_into(self._coupled_eps_xy, values)

    def eps_xy(self):
        """hz float32 off-diagonal permittivity as given: material eps_xy + the eps_xy_update change (fresh array, zeros
        without either)."""
        materials = self.domain.materials
        total = self.xp.zeros(self._field_re.shape, dtype=DTYPE)
        if OFF_DIAGONAL_ARRAY in materials.property_names():
            total += getattr(materials, OFF_DIAGONAL_ARRAY)
        if self._coupled_eps_xy is not None:
            total += self._coupled_eps_xy
        return total

    def _forget_solves(self):
        """WavelengthRerun: the budgets and the power balance of the earlier run; the next solve is due."""
        self.loss_budgets = self._power_balance = None
        self.n_power_balances = 0
        self._solution_dirty = True

    # --- loss budget and power balance (resonance_budget, fdfd_power_balance) ---

    def request_loss_budget(self, ports=None, mode_monitor_count=0, region_labels=None, region_names=()):
        """Compute the loss budget (resonance_budget) of every resonance of the next eigen solves (loss_budget,
        cavity_drive applies; several requests merge): ports {name: index among the mode monitors of
        `monitors` in order} of the mode_monitor features (mode_monitor_count of them in the model, checked at the
        solve), region_labels host int per cell / element in [0, len(region_names)) for the absorption per region (the
        first request with labels keeps them). ValueError for conflicting requests."""
        request = self.loss_budget_request or {'ports': {}, 'mode_monitor_count': None, 'labels': None,
                                               'region_names': ()}
        for name, index in (ports or {}).items():
            if request['ports'].get(name, index) != index:
                raise ValueError(f"loss budget: port '{name}' requested as mode monitor {index} and "
                                 f"{request['ports'][name]}")
            request['ports'][name] = int(index)
        if ports:
            if request['mode_monitor_count'] not in (None, int(mode_monitor_count)):
                raise ValueError(f"loss budget: {mode_monitor_count} mode monitors requested against "
                                 f"{request['mode_monitor_count']} of an earlier request")
            request['mode_monitor_count'] = int(mode_monitor_count)
        if region_labels is not None and request['labels'] is None:
            labels, shape = np.asarray(region_labels), self._field_re.shape
            if labels.shape != shape:
                raise ValueError(f'loss budget: region labels {labels.shape} do not match the grid '
                                 f'{shape}')
            request['labels'], request['region_names'] = labels, tuple(region_names)
        self.loss_budget_request = request

    def _budget_monitors(self, monitor_class):
        """{port name: its mode monitor} of the requested budget among the `monitors` of exactly monitor_class."""
        request = self.loss_budget_request
        monitors = [monitor for monitor in self.monitors if type(monitor) is monitor_class]
        if request['ports'] and len(monitors) != request['mode_monitor_count']:
            raise RuntimeError(f"loss budget: {len(monitors)} mode monitors on the solver against "
                               f"{request['mode_monitor_count']} mode_monitor features: the ports cannot be matched to "
                               'their features')
        return {name: monitors[index] for name, index in request['ports'].items()}

    def _keep_loss_budgets(self, budgets):
        """loss_budgets = the finished budgets of the last eigen solve, their notes as run warnings."""
        for budget, resonance in zip(budgets, self.eigen_solve.resonances):
            mark_bound(budget, resonance)
            self.runtime_warnings.extend(budget['notes'])
        self.loss_budgets = budgets

    def loss_budget(self, number):
        """solver_hooks.LossBudgetSolver: the resonance_budget dict of resonance `number` (1-based) of the last eigen
        solve (a copy); ValueError before an eigen solve, without a requested budget or for a number not found."""
        if self.eigen_solve is None:
            raise ValueError(f"not solved yet: em_fdfd_{self.polarization} '{self.name}' loss budget needs an eigen "
                             'solve (eigenfrequency or quantum_noise study)')
        if self.loss_budgets is None:
            raise ValueError(f"em_fdfd_{self.polarization} '{self.name}': no loss budget was requested before the "
                             'eigen solve (add a loss_budget feature)')
        if not 1 <= int(number) <= len(self.loss_budgets):
            raise ValueError(f'loss budget: resonance {number} not found ({len(self.loss_budgets)} resonance(s) '
                             'solved)')
        return copy.deepcopy(self.loss_budgets[int(number) - 1])

    def _keep_power_balance(self, record):
        """Count a judged em_power_balance record and keep the worst (a skipped one only before any other)."""
        self.n_power_balances += 1
        previous = self._power_balance
        if 'skipped' in record:
            if previous is None:
                self._power_balance = record
        elif previous is None or 'skipped' in previous or record['residual'] > previous['residual']:
            self._power_balance = record

    def conservation_records(self):
        """ConservationSolver: the worst em_power_balance over the driven solves since the build (or why none was
        judged); [] before any driven solve."""
        record = self._power_balance
        if record is None:
            return []
        record = dict(record)
        if 'skipped' not in record:
            record['terms'] = {**record['terms'], 'solves_checked': self.n_power_balances}
        return [record]
