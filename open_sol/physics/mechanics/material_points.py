"""Quadrature points of a nonlinear solid with several materials (nonlinear_solid.py, nonlinear_solid3d.py):
MaterialGroup (the points of one material law with its constants and temperature factors), MaterialPoints (all groups of
a mesh: the dispatch of deformation rows to the laws of constitutive.LAWS, thermal strain, history arrays, outputs) and
TemperatureInput (the temperature rise per element: coupled values and features of t). Host numpy."""
# Kinematics. Every law has its stress as the work conjugate P of grad u on the undeformed body: P = dW / dF of the
# hyperelastic laws, P = sigma(sym grad u) of the small-strain ones, so one weak form int P : grad du dV holds for a
# body of both kinds, with continuous tractions P N across their interface and a symmetric tangent. A small-strain law
# is not objective: a rotation theta gives it a spurious strain (theta^2 / 2 of a rigid rotation), so a mixture is sound
# where the small-strain bodies turn little; MaterialPoints.small_strain_rotation measures it.
# Thermal strain e_i = alpha_i dT (axes x, y, z of the drawing; axisymmetric: z = hoop; dT above the stress-free
# temperature, secant alpha), dT per mesh element. Small-strain laws see sym(F - I) - diag(e), as solid_mechanics.
# With expansion_above_transition (any law): the material's alpha up to the glass transition T_g and the second slope
# above it, e_i = alpha_i dT + (alpha_2 - alpha_i)(<T - T_g> - <T_ref - T_g>) (viscoelastic_laws.transition_strain).
# Hyperelastic laws: F = F_e F_th, F_th = diag(theta_i), theta_i = 1 + e_i, energy per volume of the freely expanded
# body: P = J_th P_e F_th^-T, A_iJkL = J_th A_e,iJkL / (theta_J theta_L), sigma = P_e F_e^T / J_e. A free body then
# takes F = F_th with no stress at any dT.
# Temperature factors: constant(T) = constant x factor(T), T = reference temperature + dT of the point at the END of the
# step (backward Euler, as the laws' own updates). Evaluated once per increment, not per Newton iteration. E and nu
# take them too (constitutive.ELASTIC_FACTORS): the solid then has no constant stiffness (MaterialPoints.linear_elastic
# False), its reference moduli (Rayleigh K0) are those at the reference temperature.
# Anisotropic elasticity (c_ij elements, anisotropic_elasticity.PointStiffness): groups of linear_elastic only, apart
# from the isotropic points of the same law; youngs_modulus_factor scales all of C, poisson_ratio_factor has no meaning
# there.
# Annealing (constant annealing_temperature T_a of a law with an inelastic strain). Decided once per increment from the
# temperature at its end, before Newton: the response stays smooth in the displacement, and a halved increment decides
# for its own half. Points with T >= T_a are perfectly plastic (Law.hardening = 0), so the result above T_a does not
# depend on the number of increments. Two history arrays are added: the reference strain e_ref and the stress s_ref it
# carries; the law sees eps - e_ref.
#   - heated past T_a: e_ref += eps_in, every variable of the law = 0. The elastic strain eps - e_ref is unchanged, so
#     the clearing itself moves no stress and no energy; what exceeds the fresh yield stress flows off within Newton.
#   - end of an increment at T >= T_a: e_ref = the present strain (thermal part removed: later expansion counts from
#     here), s_ref = the present stress, all else 0.
#   - start of the next one: e_ref -= C(T_end)^-1 : s_ref, s_ref = 0. Hot metal thus keeps its STRESS, not its elastic
#     strain: with the strain kept, metal that solidifies would multiply the elastic strain of the soft melt by the
#     modulus of the solid. Without factors of E and nu both are the same.
# inelastic_work is never cleared (the heat coupling takes its differences).
import math

import numpy as np

from . import constitutive
from .constitutive import ANNEALING, ELASTIC_FACTORS, LAWS, LawStep, Parameters
from .viscoelastic_laws import has_transition, transition_strain

ROTATION_LIMIT = 0.05   # [rad] of a small-strain body beside a hyperelastic one; spurious strain theta^2 / 2 ~ 1.3e-3
REFERENCE_STRAIN, REFERENCE_STRESS = 'annealed_strain', 'annealed_stress'   # history of annealing (header)
POSITIVE_FACTORS = ('yield_stress_factor', 'youngs_modulus_factor')   # > 0 at every temperature met
ANISOTROPIC_REFUSAL = ('only linear_elastic takes an anisotropic stiffness. Give these domains a material_model '
                       'feature with linear_elastic, or a material with youngs_modulus and poisson_ratio alone')
SIGNED_FACTORS = ('poisson_ratio_factor',)   # any sign: the product must lie in (-1, 0.5); the other factors >= 0


def elastic_factor_refusal(model) -> str:
    """Why a law without constitutive.ELASTIC_FACTORS cannot take them."""
    if not LAWS[model].elastic_constants:
        return 'its stress does not come from youngs_modulus and poisson_ratio'
    return ('its branch stresses are kept as increments of constant moduli, so a stiffness of the temperature would '
            'leave a stress behind after a closed temperature cycle; its temperature dependence is the shift_model')


class MaterialGroup:
    """The points of one law: rows (index array into the mesh's points, None = all of them), elements (mesh element per
    point), youngs_modulus / poisson_ratio per point, constants {name: number} and factors {factor name: callable of T
    [K] (array -> array or number)}; stiffness: a PointStiffness in place of E and nu (linear_elastic only)."""

    def __init__(self, model, rows, elements, youngs_modulus, poisson_ratio, constants, factors, label, stiffness=None):
        self.model, self.law = model, LAWS[model]
        self.rows, self.elements = rows, elements
        self.count = len(elements)
        self.constants = dict(constants)
        self.label = label
        refused = [name for name in ELASTIC_FACTORS.values()
                   if (factors or {}).get(name) is not None and name not in self.law.factors.values()]
        if refused:
            raise ValueError(f"{label}: {model} takes no {', '.join(refused)} ({elastic_factor_refusal(model)})")
        self.factors = {name: function for name, function in (factors or {}).items()
                        if function is not None and name in self.law.factors.values()}
        self._moduli = {'youngs_modulus': youngs_modulus, 'poisson_ratio': poisson_ratio}
        if stiffness is not None:
            if model != 'linear_elastic':
                raise ValueError(f'{label}: {model} covers elements with c_ij entries (a crystal): '
                                 f'{ANISOTROPIC_REFUSAL}')
            if 'poisson_ratio_factor' in self.factors:
                raise ValueError(f'{label}: poisson_ratio_factor has no meaning on elements with c_ij entries; '
                                 'youngs_modulus_factor scales the whole stiffness')
            self._moduli = {'stiffness': stiffness}
        self.parameters = Parameters(**self._moduli, **self.constants)   # without factors
        self.annealing_temperature = self.constants.get(ANNEALING)       # [K], None: never

    @property
    def constant_stiffness(self) -> bool:
        """Linear elastic with moduli that do not follow the temperature."""
        return self.model == 'linear_elastic' and not self.factors

    def annealed(self, temperature):
        """(N,) bool of the points at or above the annealing temperature at `temperature` [K] ((N,) array or number),
        None when there is none."""
        if self.annealing_temperature is None:
            return None
        hot = np.broadcast_to(np.asarray(temperature) >= self.annealing_temperature, self.count)
        return hot if hot.any() else None

    def initial_history(self) -> dict:
        """constitutive.initial_history of the points, with the two arrays of annealing (header)."""
        history = constitutive.initial_history(self.model, self.count, self.constants)
        if self.annealing_temperature is not None:
            history.update({name: np.zeros((self.count, 3, 3)) for name in (REFERENCE_STRAIN, REFERENCE_STRESS)})
        return history

    def _cleared(self, history, rows) -> dict:
        """The history with every variable of the law 0 at the points `rows`, but the inelastic work (new arrays)."""
        cleared = dict(history)
        for name, _ in self.law.history:
            if name != 'inelastic_work':
                cleared[name] = history[name].copy()
                cleared[name][rows] = 0.0
        return cleared

    def _annealing_start(self, history, parameters, step) -> dict:
        """The committed history as the law sees it in this increment (header), once per increment."""
        kept = step.cache.get(REFERENCE_STRAIN)
        if kept is not None and kept[0] is history:
            return kept[1]
        start = history
        held = np.flatnonzero(history[REFERENCE_STRESS].any(axis=(1, 2)))   # annealed at the end of the last increment
        if held.size or step.annealed is not None:
            reference = history[REFERENCE_STRAIN].copy()
            if held.size:
                bulk, shear = (np.broadcast_to(value, self.count)[held]
                               for value in constitutive.lame(parameters.youngs_modulus, parameters.poisson_ratio))
                stress = history[REFERENCE_STRESS][held]
                reference[held] -= (constitutive._deviator(stress) / (2.0 * shear)[:, None, None]
                                    + (np.trace(stress, axis1=1, axis2=2) / (9.0 * bulk))[:, None, None] * np.eye(3))
            if step.annealed is not None:
                reference[step.annealed] += history[self.law.inelastic_strain][step.annealed]
                start = self._cleared(history, step.annealed)
            start = {**start, REFERENCE_STRAIN: reference, REFERENCE_STRESS: np.zeros_like(reference)}
        step.cache[REFERENCE_STRAIN] = history, start
        return start

    def _annealing_end(self, deformation, strain, trial, start, step, cauchy) -> dict:
        """The law's trial history with the arrays of annealing, started anew at the annealed points (header)."""
        trial = {**trial, REFERENCE_STRAIN: start[REFERENCE_STRAIN], REFERENCE_STRESS: start[REFERENCE_STRESS]}
        rows = step.annealed
        if rows is None:
            return trial
        trial = self._cleared(trial, rows)
        present = constitutive.small_strain(deformation[rows])
        if strain is not None:
            axes = np.arange(3)
            present[:, axes, axes] -= strain[rows]
        for name, values in ((REFERENCE_STRAIN, present), (REFERENCE_STRESS, cauchy[rows])):
            trial[name] = trial[name].copy()
            trial[name][rows] = values
        return trial

    def parameters_at(self, temperature) -> Parameters:
        """The constants at the points' temperature [K] ((N,) array or number), without hardening at the annealed
        points; ValueError for a factor out of range."""
        parameters, annealed = self._factored(temperature), self.annealed(temperature)
        if annealed is None or not self.law.hardening:
            return parameters
        constants = {name: np.where(annealed, 0.0, getattr(parameters, name)) for name in self.law.hardening}
        return Parameters(**{**vars(parameters), **constants})

    def _factored(self, temperature) -> Parameters:
        if not self.factors:
            return self.parameters
        values, scaled = {**self._moduli, **self.constants}, set()
        for constant, factor_name in self.law.factors.items():
            function = self.factors.get(factor_name)
            if function is None:
                continue
            factor = np.asarray(function(temperature), dtype=np.float64)
            low = float(factor.min()) if factor.size else 1.0   # a NaN passes min, and fails both tests below
            signed = factor_name in SIGNED_FACTORS
            if (not np.all(np.isfinite(factor)) or (low < 0.0 and not signed)
                    or (low == 0.0 and factor_name in POSITIVE_FACTORS)):
                bound = 'real' if signed else '> 0' if factor_name in POSITIVE_FACTORS else '>= 0'
                raise ValueError(f'{self.label}: {factor_name} of {self.model} must be finite and {bound}, got '
                                 f'{low:.6g} for temperatures {float(np.min(temperature)):.6g} to '
                                 f'{float(np.max(temperature)):.6g} K')
            if constant == 'youngs_modulus' and 'stiffness' in values:
                values['stiffness'] = values['stiffness'].scaled(factor)
                continue
            values[constant] = values[constant] * factor
            if constant == 'poisson_ratio' and np.any((values[constant] <= -1.0) | (values[constant] >= 0.5)):
                raise ValueError(f'{self.label}: poisson_ratio x {factor_name} must lie in (-1, 0.5), got '
                                 f'{float(np.min(values[constant])):.6g} to {float(np.max(values[constant])):.6g} for '
                                 f'temperatures {float(np.min(temperature)):.6g} to {float(np.max(temperature)):.6g} K')
            scaled.add(constant)
        parameters = Parameters(**values, varying=frozenset(scaled))
        self.check_softening(parameters)
        return parameters

    def check_softening(self, parameters=None) -> None:
        """ValueError when the hardening moduli sum to -3 G or less at a point: the plastic return has no solution."""
        if self.model != 'j2_plasticity' or not self.count:
            return
        parameters = self.parameters if parameters is None else parameters
        total = np.asarray(parameters.isotropic_hardening + parameters.kinematic_hardening)
        if float(total.min()) >= 0.0:
            return
        _, shear = constitutive.lame(parameters.youngs_modulus, parameters.poisson_ratio)
        if not float((3.0 * shear + total).min()) > 0.0:
            raise ValueError(f'{self.label}: isotropic_hardening + kinematic_hardening = {float(total.min()):g} Pa '
                             f'must lie above -3 G = {-3.0 * float(np.min(shear)):g} Pa')

    def respond(self, deformation, history, prepared) -> tuple:
        """(P, A, trial history, Cauchy) at the group's own deformation rows (module header); prepared: its entry of a
        MaterialStep."""
        if self.annealing_temperature is None:
            return self._respond(deformation, history, prepared)
        parameters, step, strain = prepared
        start = self._annealing_start(history, parameters, step)
        layout = constitutive._layout(deformation)
        first, tangent, trial, cauchy = self._respond(
            deformation - constitutive._pairs(start[REFERENCE_STRAIN], layout), start, prepared)
        return first, tangent, self._annealing_end(deformation, strain, trial, start, step, cauchy), cauchy

    def _respond(self, deformation, history, prepared) -> tuple:
        parameters, step, strain = prepared
        if strain is None:
            return self.law.respond(deformation, parameters, history, step)
        layout = constitutive._layout(deformation)
        if not self.law.finite:
            mechanical = deformation.copy()
            mechanical[:, layout.diagonal] -= strain
            return self.law.respond(mechanical, parameters, history, step)
        stretch = 1.0 + strain
        if not np.all(stretch > 0.0):
            raise ValueError(f'{self.label}: a free strain (alpha dT + swelling) <= -1 leaves no material')
        columns = stretch[:, layout.columns]                 # theta_J of the pair (i, J)
        volume = stretch[:, 0] * stretch[:, 1] * stretch[:, 2]
        first, tangent, trial, cauchy = self.law.respond(deformation / columns, parameters, history, step)
        pulled = volume[:, None] / columns
        return first * pulled, tangent * pulled[:, :, None] / columns[:, None, :], trial, cauchy


class MaterialStep:
    """One increment for every group: entries (Parameters at the end temperature, LawStep, free strain (N, 3)
    alpha dT + swelling or None) in group order; rise_end: the temperature rise [K] per mesh element at its end (None:
    no temperature input), swelling: likewise [1]; expands: a free strain acts; thermal_force: int G^T C e dV over the
    elastic-constant groups [N], set by the owner when it expands, thermal_first the stresses C e behind it where the
    owner keeps them."""

    def __init__(self, entries, rise_end, expands, swelling=None):
        self.entries, self.rise_end, self.expands, self.swelling = entries, rise_end, expands, swelling
        self.thermal_force = self.thermal_first = None


class MaterialPoints:
    """Every quadrature point of a solid by material group. History = a tuple of one dict per group (Law.history arrays
    over the group's points)."""

    def __init__(self, groups, n_points, reference_temperature):
        self.groups = tuple(groups)
        self.n_points = int(n_points)
        self.reference_temperature = float(reference_temperature)
        self.linear_elastic = all(group.constant_stiffness for group in self.groups)   # K is kept
        kinds = {group.law.finite for group in self.groups}
        self.mixed_kinematics = len(kinds) > 1

    # ---- one increment ----
    def step(self, time_step, rise_start=None, rise_end=None, expansion=None, relaxed=False,
             swelling=None) -> MaterialStep:
        """The increment's data: rise_* the temperature rise [K] per mesh element at its start / end (None: no
        temperature input), expansion (n_elements, 3) the coefficients alpha_x, _y, _z [1/K] (None: no expansion),
        relaxed: a stationary increment (LawStep.relaxed), swelling the isotropic free swelling strain per mesh element
        at its end (None: none), added to the thermal strain."""
        strain = None if rise_end is None or expansion is None else expansion * rise_end[:, None]
        if strain is not None and not strain.any():
            strain = None
        if swelling is not None and not swelling.any():
            swelling = None
        entries, expands = [], strain is not None or swelling is not None
        for group in self.groups:
            start, end = (self.reference_temperature if rise is None else self.reference_temperature
                          + rise[group.elements] for rise in (rise_start, rise_end))
            local = None if strain is None else strain[group.elements]
            if has_transition(group.constants) and rise_end is not None and expansion is not None:
                local = transition_strain(group.constants, expansion[group.elements], rise_end[group.elements],
                                          self.reference_temperature)
                expands = True
            if swelling is not None:
                swollen = swelling[group.elements][:, None]
                local = np.repeat(swollen, 3, axis=1) if local is None else local + swollen
            entries.append((group.parameters_at(end), LawStep(time_step, start, end, relaxed, group.annealed(end)),
                            local))
        return MaterialStep(entries, rise_end, expands, swelling)

    def free_strain_rate(self, deformation, first, tangent, step, strain_rate, heated) -> np.ndarray:
        """(N, k) exact rate of P at fixed F rows when the free strain grows at strain_rate (n_elements, 3): first,
        tangent of evaluate(deformation, ., step) (solid_load_path.py, header). heated: the temperature moves,
        ValueError where a group's constants follow it."""
        rate = np.empty_like(first)
        for group, (_, _, strain) in zip(self.groups, step.entries):
            if heated and (group.factors or has_transition(group.constants)):
                names = ', '.join(group.factors) or 'the thermal expansion'
                raise ValueError(f'{group.label}: {names} follows the temperature: no exact rate')
            rows = slice(None) if group.rows is None else group.rows
            layout, change = constitutive._layout(deformation), strain_rate[group.elements]
            if not group.law.finite:
                rate[rows] = -np.einsum('nab,nb->na', tangent[rows][:, :, layout.diagonal], change)
                continue
            relative = change if strain is None else change / (1.0 + strain)
            columns = relative[:, layout.columns]
            rate[rows] = (first[rows] * (relative.sum(axis=1)[:, None] - columns)
                          - np.einsum('nab,nb->na', tangent[rows], deformation[rows] * columns))
        return rate

    def initial_history(self) -> tuple:
        return tuple(group.initial_history() for group in self.groups)

    def anneals(self, rise_start, rise_end) -> bool:
        """Points pass their annealing temperature upwards between two temperature rises per mesh element (None: 0)."""
        for group in self.groups:
            before, after = (group.annealed(self.reference_temperature if rise is None else self.reference_temperature
                                            + rise[group.elements]) for rise in (rise_start, rise_end))
            if after is not None and (before is None or bool(np.any(after & ~before))):
                return True
        return False

    def evaluate(self, deformation, history, step) -> tuple:
        """(P (N, k), A (N, k, k), trial history, Cauchy (N, 3, 3)) of every point at F rows (N, k)."""
        if len(self.groups) == 1:
            first, tangent, trial, cauchy = self.groups[0].respond(deformation, history[0], step.entries[0])
            return first, tangent, (trial,), cauchy
        size = deformation.shape[1]
        first = np.empty((self.n_points, size))
        tangent = np.empty((self.n_points, size, size))
        cauchy = np.empty((self.n_points, 3, 3))
        trials = []
        for group, committed, entry in zip(self.groups, history, step.entries):
            rows = group.rows
            first[rows], tangent[rows], trial, cauchy[rows] = group.respond(deformation[rows], committed, entry)
            trials.append(trial)
        return first, tangent, tuple(trials), cauchy

    def elastic_stress(self, deformation, step) -> np.ndarray:
        """(N, 3, 3) stress of a solid that is linear_elastic everywhere, without its tangent."""
        stress = np.empty((self.n_points, 3, 3))
        for group, (parameters, _, strain) in zip(self.groups, step.entries):
            rows = slice(None) if group.rows is None else group.rows
            local = deformation[rows]
            if strain is not None:
                local = local.copy()
                local[:, constitutive._layout(local).diagonal] -= strain
            stress[rows] = constitutive.linear_elastic_stress(local, parameters)
        return stress

    def thermal_stress(self, size, step) -> np.ndarray:
        """(N, size) entries C e of the thermal strain at the pairs of the F layout: the stress that would hold it
        back elastically (0 at the points of a law without E and nu). The load int G^T C e dV of a linear_elastic
        solid and the force scale of Newton for every other."""
        first = np.zeros((self.n_points, size))
        for group, (parameters, _, strain) in zip(self.groups, step.entries):
            if strain is None or not group.law.elastic_constants:
                continue
            rows = slice(None) if group.rows is None else group.rows
            deformation = constitutive.identity(size, group.count)
            layout = constitutive._layout(deformation)
            deformation[:, layout.diagonal] += strain
            first[rows] = constitutive._pairs(constitutive.linear_elastic_stress(deformation, parameters), layout)
        return first

    # ---- outputs ----
    def strains(self, deformation) -> np.ndarray:
        """(N, 3, 3) total strains (thermal part included): Green-Lagrange at the points of the hyperelastic laws, else
        sym(F - I) (tensor shear)."""
        strain = np.empty((self.n_points, 3, 3))
        for group in self.groups:
            rows = slice(None) if group.rows is None else group.rows
            local = deformation[rows]
            if not group.law.finite:
                strain[rows] = constitutive.small_strain(local)
            elif local.shape[1] == constitutive.FULL:
                strain[rows] = constitutive.green_lagrange_3d(local)
            else:
                planar = local[:, :4].reshape(-1, 2, 2)
                values = np.zeros((group.count, 3, 3))
                values[:, :2, :2] = 0.5 * (np.swapaxes(planar, 1, 2) @ planar - np.eye(2))
                values[:, 2, 2] = 0.5 * (local[:, 4] ** 2 - 1.0)
                strain[rows] = values
        return strain

    def history_values(self, history, name):
        """(N,) scalar history array `name` over all points (0 where a law does not keep it), None when no law keeps
        it; 'equivalent_inelastic_strain': each law's own accumulated inelastic strain (Law.equivalent)."""
        result = None
        for group, arrays in zip(self.groups, history):
            values = arrays.get(group.law.equivalent if name == 'equivalent_inelastic_strain' else name)
            if values is None:
                continue
            if group.rows is None:
                return values
            if result is None:
                result = np.zeros(self.n_points)
            result[group.rows] = values
        return result

    def small_strain_rotation(self, deformation) -> float:
        """Largest infinitesimal rotation [rad] of the points of small-strain laws."""
        largest = 0.0
        for group in self.groups:
            if group.law.finite or not group.count:
                continue
            local = deformation if group.rows is None else deformation[group.rows]
            if local.shape[1] == constitutive.FULL:
                squares = sum((0.5 * (local[:, 3 * i + j] - local[:, 3 * j + i])) ** 2
                              for i, j in ((0, 1), (0, 2), (1, 2)))
                largest = max(largest, math.sqrt(float(squares.max())))
            else:
                largest = max(largest, 0.5 * float(np.abs(local[:, 2] - local[:, 1]).max()))
        return largest


class TemperatureInput:
    """Temperature rise dT [K] above the stress-free temperature per mesh element (or, of the slot swelling_strain, a
    free strain [1] without features): features (each a value per element x a function of t, summed) plus the coupled
    slot. The slot's values arrive between steps: within a step the coupled part goes linearly from the value the last
    step ended at to the slot's, so a halved step sees its share."""

    def __init__(self, n_elements, slot='temperature_rise'):
        self.n_elements, self.slot = int(n_elements), slot
        self._features = []       # (values per element, function of t or None)
        self._coupled = None      # the slot (n_elements,), None before the first transfer
        self._committed = None    # the coupled part the last accepted step ended at (None = 0)
        self._window = None       # (start, end) of the running step
        self._target = None       # the coupled part it ends at

    @property
    def active(self) -> bool:
        return bool(self._features) or self._coupled is not None

    def add(self, values, function=None) -> None:
        self._features.append((np.asarray(values, dtype=np.float64), function))

    def set_coupled(self, values) -> bool:
        """Replace the slot by per-element values; True when they changed. ValueError for another size or a non-finite
        value."""
        values = np.array(values, dtype=np.float64).reshape(-1)
        if values.size != self.n_elements:
            raise ValueError(f'{self.slot} has {values.size} values, expected one per element ({self.n_elements})')
        if not np.all(np.isfinite(values)):
            raise ValueError(f'{self.slot} holds non-finite values')
        if self._coupled is None:
            changed = bool(values.any())
        else:
            changed = not np.array_equal(values, self._coupled)
        self._coupled = values
        return changed

    @property
    def coupled(self) -> bool:
        """The slot has a value."""
        return self._coupled is not None

    @property
    def committed(self):
        """The coupled part the last accepted step ended at (None = 0; never written in place)."""
        return self._committed

    @property
    def behind(self) -> bool:
        """The slot moved on since the last accepted step."""
        if self._coupled is None:
            return False
        if self._committed is None:
            return bool(self._coupled.any())
        return not np.array_equal(self._coupled, self._committed)

    def start_from(self, values) -> None:
        """The next step starts from the coupled part `values` (None = 0)."""
        self._committed = values

    def start_at_slot(self) -> None:
        """The next step starts from the slot's present value (an initial state that holds it)."""
        self._committed = self._coupled

    def open_step(self, start, end) -> None:
        """A step to the slot's present value."""
        self._window, self._target = (float(start), float(end)), self._coupled

    def open_step_to(self, start, end, values) -> None:
        """A step to the coupled part `values` (None = 0)."""
        self._window, self._target = (float(start), float(end)), values

    def close_step(self) -> None:
        """The running step was accepted: later steps start from the value it ended at."""
        self._committed, self._window, self._target = self._target, None, None

    def reset(self) -> None:
        self._committed = self._window = self._target = None

    def rise(self, t):
        """(n_elements,) dT at t inside the running step (no step: the slot's value), None without any input."""
        if not self.active:
            return None
        total = np.zeros(self.n_elements)
        for values, function in self._features:
            total += values if function is None else values * float(function(t))
        share, target = 1.0, self._coupled
        if self._window is not None:
            start, end = self._window
            share, target = min(max((t - start) / (end - start), 0.0), 1.0), self._target
        if self._coupled is not None:
            if target is not None:
                total += share * target
            if share < 1.0 and self._committed is not None:
                total += (1.0 - share) * self._committed
        return total
