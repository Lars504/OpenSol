"""Temperature-dependent magnetic materials up to the Curie temperature (coupling heat_magnetic_curie,
coupling/definitions_curie.py): the scaling law of the magnetisation and of permanent-magnet remanence / coercivity
(host numpy) and the same-mesh material writer applying it per element / cell at the heat physics' temperature T.

Law per item (parameters: the curie_* material arrays; reference values: the item's painted material, valid at T_ref):
- magnetisation ratio m(T) = M_s(T) / M_s(T_ref) = ((T_c - T) / (T_c - T_ref))^beta below T_c, 0 at and above.
- magnetisation scale s(T) = m(T) below T_c; above, the paramagnetic susceptibility chi = C / (T - T_c)
  (Curie-Weiss constant C, default 0: s = 0, mu_r = 1) as s = min(1, chi / (mu_dc_xx,ref - 1)) (0 where mu_dc_ref <=
  1). With C > 0 the susceptibility jumps at T_c (the Curie-Weiss tail is a law well above T_c).
- soft magnetic parts: mu_dc_ii -> 1 + s (mu_dc_ii,ref - 1); saturation_polarization J_s -> max(s, SCALE_FLOOR) J_s,ref
  (so the Frohlich-Kennelly curve's a = mu0 (mu_dc - 1) / J_s stays put: its magnetisation J scales by s exactly);
  mu_dc_loss -> s mu_dc_loss,ref (the loss tangent stays); a B-H table's magnetisation B - mu0 H -> s (B - mu0 H) at
  fixed H (magnetization_scale = s, read by every bh_curve consumer: saturation.tabulated_*,
  ac_nonlinear.EffectiveCurves). Items with J_s,ref > 0 and mu_dc_ref > 1 keep mu_dc above 1 by one float32 ulp, so
  the saturating set of the solvers never changes with T.
- permanent magnets: remanence_* and magnet_saturation -> max(r, SCALE_FLOOR) x ref, r = 1 + alpha_Br (T - T_ref)
  (alpha_Br = 0: r = m(T)) below T_c, 0 at and above; magnet_coercivity and magnet_knee_width -> max(h, SCALE_FLOOR) x
  ref, h likewise with alpha_Hc. The floor keeps the easy axis and the magnet element set (a changed set is refused
  during a run); above T_c the magnet is demagnetised to 1e-6 of its reference. The linear coefficients hold over a
  datasheet range; r and h step to the floor at T_c. Irreversible losses past the knee persist (magnet_law caps).
- Jiles-Atherton hysteresis (ja_ms > 0) under the law: refused (its parameters may not change during a run).

The writer reads the reference values once, at its first write (the built material), like the magneto-elastic writers;
in a time-dependent run that is the runner's initial transfer (initial_transfer), so the first magnetic step already
runs at the heat's start temperature. Its transfer value is one host float64 (n_properties, n_items) array, so the
stationary loop's relaxation / Anderson mixing act on it; temperatures that are non-finite, <= 0 or above
CURIE_MAX_TEMPERATURE raise."""
import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE
from .hysteresis import JA_PARAMETERS
from .magnet_law import MAGNET_COERCIVITY, MAGNET_KNEE_WIDTH, MAGNET_SATURATION
from .materials import (CURIE_ARRAYS, CURIE_EXPONENT, CURIE_REFERENCE_TEMPERATURE, CURIE_TEMPERATURE,
                        CURIE_WEISS_CONSTANT, MAGNETIZATION_SCALE_ARRAY, REMANENCE_3D_ARRAYS, SATURATION_ARRAY)

SCALE_FLOOR = 1e-6                  # J_s, remanence and coercivity factors never drop below this (sets stay fixed)
CURIE_MAX_TEMPERATURE = 1.0e4       # [K]: a heat temperature above this is a diverged solve, not a material state
TEMPERATURE_FIELD = 'T'             # heat state field read per item
_ONE_ULP_ABOVE = float(np.nextafter(np.float32(1.0), np.float32(2.0)))
# scaled MaterialGrid arrays -> kind of factor (written when allocated on the mesh)
PERMEABILITY, MAGNETIZATION, SCALE, REMANENCE, COERCIVITY = 'permeability', 'magnetization', 'scale', 'remanence', \
    'coercivity'
SCALED_ARRAYS = {'mu_dc_xx': PERMEABILITY, 'mu_dc_yy': PERMEABILITY, 'mu_dc_zz': PERMEABILITY,
                 SATURATION_ARRAY: MAGNETIZATION, 'mu_dc_loss': MAGNETIZATION, MAGNETIZATION_SCALE_ARRAY: SCALE,
                 **{name: REMANENCE for name in REMANENCE_3D_ARRAYS}, MAGNET_SATURATION: REMANENCE,
                 MAGNET_COERCIVITY: COERCIVITY, MAGNET_KNEE_WIDTH: COERCIVITY}


def magnetization_ratio(temperature, curie, exponent, reference) -> np.ndarray:
    """m(T) = ((T_c - T) / (T_c - T_ref))^beta below T_c, 0 at and above (float64 arrays, broadcast)."""
    temperature, curie = np.asarray(temperature, dtype=np.float64), np.asarray(curie, dtype=np.float64)
    below = temperature < curie
    reduced = np.where(below, (curie - temperature) / (curie - np.asarray(reference, dtype=np.float64)), 1.0)
    return np.where(below, reduced ** np.asarray(exponent, dtype=np.float64), 0.0)


def linear_ratio(temperature, curie, reference, coefficient, ratio) -> np.ndarray:
    """1 + alpha (T - T_ref) (>= 0) below T_c where alpha != 0, else the magnetisation ratio; 0 at and above T_c."""
    linear = np.maximum(1.0 + coefficient * (temperature - reference), 0.0)
    return np.where(temperature < curie, np.where(coefficient != 0.0, linear, ratio), 0.0)


class CurieParameters:
    """The law parameters of the items (host float64 (n,) each), checked: T_c > 0, 0 < T_ref < T_c, beta > 0, C >= 0,
    all finite (ValueError naming the first broken rule)."""

    def __init__(self, curie, exponent, reference, weiss, remanence_coefficient, coercivity_coefficient, label):
        self.curie, self.exponent, self.reference, self.weiss, self.remanence_coefficient, \
            self.coercivity_coefficient = (np.asarray(value, dtype=np.float64).reshape(-1) for value in (
                curie, exponent, reference, weiss, remanence_coefficient, coercivity_coefficient))
        values = np.concatenate((self.curie, self.exponent, self.reference, self.weiss, self.remanence_coefficient,
                                 self.coercivity_coefficient))
        if not np.isfinite(values).all():
            raise ValueError(f'{label}: the Curie-law parameters must be finite in every item')
        rules = ((self.curie > 0.0, f'{CURIE_TEMPERATURE} > 0'),
                 (self.reference > 0.0, f'{CURIE_REFERENCE_TEMPERATURE} > 0'),
                 (self.reference < self.curie, f'{CURIE_REFERENCE_TEMPERATURE} below {CURIE_TEMPERATURE}'),
                 (self.exponent > 0.0, f'{CURIE_EXPONENT} > 0'),
                 (self.weiss >= 0.0, f'{CURIE_WEISS_CONSTANT} >= 0'))
        for valid, rule in rules:
            if not valid.all():
                index = int(np.flatnonzero(~valid)[0])
                raise ValueError(f'{label}: needs {rule} in every item with a Curie temperature (first offending '
                                 f'item: T_c {self.curie[index]:g} K, T_ref {self.reference[index]:g} K, beta '
                                 f'{self.exponent[index]:g}, C {self.weiss[index]:g} K)')

    @property
    def size(self) -> int:
        return self.curie.size

    def factors(self, temperature, reference_susceptibility) -> tuple:
        """(s, r, h) per item at T (n,) [K]: the magnetisation scale (paramagnetic above T_c through the reference
        susceptibility mu_dc_xx,ref - 1), the remanence and the coercivity ratios (module docstring; unfloored)."""
        temperature = np.asarray(temperature, dtype=np.float64)
        ratio = magnetization_ratio(temperature, self.curie, self.exponent, self.reference)
        above = temperature >= self.curie
        susceptibility = np.asarray(reference_susceptibility, dtype=np.float64)
        excess = np.where(above, temperature - self.curie, 1.0)
        paramagnetic = np.where((susceptibility > 0.0) & (excess > 0.0),
                                self.weiss / np.where(excess > 0.0, excess, 1.0)
                                / np.where(susceptibility > 0.0, susceptibility, 1.0), 0.0)
        scale = np.where(above, np.minimum(paramagnetic, 1.0), ratio)
        remanence = linear_ratio(temperature, self.curie, self.reference, self.remanence_coefficient, ratio)
        coercivity = linear_ratio(temperature, self.curie, self.reference, self.coercivity_coefficient, ratio)
        return scale, remanence, coercivity


def check_temperatures(temperature, label) -> None:
    """ValueError for a non-finite, non-positive or implausibly high (> CURIE_MAX_TEMPERATURE) item temperature."""
    temperature = np.asarray(temperature)
    if not temperature.size:
        return
    if not np.isfinite(temperature).all():
        raise ValueError(f'{label}: the heat temperature is not finite in an item under the Curie law (a diverged '
                         'heat solve)')
    lowest, highest = float(temperature.min()), float(temperature.max())
    if lowest <= 0.0 or highest > CURIE_MAX_TEMPERATURE:
        raise ValueError(f'{label}: the heat temperature spans {lowest:.6g} .. {highest:.6g} K under the Curie law; '
                         f'it must lie in (0, {CURIE_MAX_TEMPERATURE:g}] K (temperatures are kelvin; a larger value is '
                         'a diverged coupled solve)')


def scaled_values(kind, reference, factors, polarization=None) -> np.ndarray:
    """New values (float64, (n,)) of one array kind (SCALED_ARRAYS) from its reference values and (s, r, h);
    polarization: J_s,ref of the items (PERMEABILITY: items with J_s > 0 and mu_dc > 1 stay one float32 ulp above 1)."""
    scale, remanence, coercivity = factors
    if kind == PERMEABILITY:
        values = 1.0 + scale * (reference - 1.0)
        if polarization is not None:
            values = np.where((polarization > 0.0) & (reference > 1.0), np.maximum(values, _ONE_ULP_ABOVE), values)
        return values
    if kind == MAGNETIZATION:
        return reference * np.maximum(scale, SCALE_FLOOR)
    if kind == SCALE:
        return scale.copy()
    if kind == REMANENCE:
        return reference * np.maximum(remanence, SCALE_FLOOR)
    if kind == COERCIVITY:
        return reference * np.maximum(coercivity, SCALE_FLOOR)
    raise ValueError(f'scaled_values: unknown kind {kind!r}')


class CurieTemperatureWriter:
    """Heat -> magnetic same-mesh material writer (coupling protocol): per item of the mask with curie_temperature > 0
    the SCALED_ARRAYS allocated on the mesh, from the heat T (state 'T', per element / cell, the same shape as the
    MaterialGrid). Reference values and parameters are read at the first transfer; writes scatter the items (no
    full-grid copies) and tell every solver on this MaterialGrid materials_changed."""

    def __init__(self, name, materials, mask, source, target, every, after_source_step):
        missing = [array for array in (*CURIE_ARRAYS, MAGNETIZATION_SCALE_ARRAY)
                   if array not in materials.property_names()]
        if missing:
            raise ValueError(f"coupling '{name}': the mesh holds no material arrays {missing} (allocated for the "
                             'coupling target type only)')
        self.name = name
        self.materials = materials
        self.source = source
        self.target = target
        self.every = int(every)
        self.after_source_step = bool(after_source_step)
        self.initial_transfer = True   # runner._initial_transfers: the built values hold at T_ref, not at the start T
        self.source_fields = frozenset({(source, TEMPERATURE_FIELD)})
        host_mask = np.asarray(to_host(mask), dtype=bool).reshape(-1) if mask is not None else None
        curie = np.asarray(to_host(materials.device_array(CURIE_TEMPERATURE)), dtype=np.float64).reshape(-1)
        selected = curie > 0.0 if host_mask is None else host_mask & (curie > 0.0)
        self.items = np.flatnonzero(selected)
        self._device_items = materials.backend.xp.asarray(self.items)
        self.properties = tuple(array for array in SCALED_ARRAYS if array in materials.property_names())
        self._base = None
        self._parameters = None
        self._applied_revision = None

    def label(self) -> str:
        return f"coupling '{self.name}'"

    def _gather(self, array) -> np.ndarray:
        """Host float64 values of an array (MaterialGrid / state shape; device or host) at the items."""
        items = self.items if isinstance(array, np.ndarray) else self._device_items
        return np.asarray(to_host(array.reshape(-1)[items]), dtype=np.float64)

    def _reference(self):
        """{array: reference values}, the CurieParameters and the reference susceptibility, read once."""
        if self._base is None:
            materials = self.materials
            parked = sorted(set(self.properties) & materials.parked)
            if parked:
                raise RuntimeError(f'{self.label()}: material arrays {parked} are parked on the host; the Curie law '
                                   'rewrites them during the run')
            if 'ja_ms' in materials.property_names() and (self._gather(materials.device_array('ja_ms')) > 0.0).any():
                raise ValueError(f'{self.label()}: a Jiles-Atherton material (ja_ms > 0) lies under the Curie law; '
                                 f'its parameters ({", ".join(JA_PARAMETERS)}) cannot follow the temperature during a '
                                 'run: give that material no curie_temperature')
            self._base = {name: self._gather(materials.device_array(name)) for name in self.properties}
            self._parameters = CurieParameters(*(self._gather(materials.device_array(name)) for name in CURIE_ARRAYS),
                                               label=self.label())
        return self._base

    def transfer_value(self, physics_by_name):
        """Host float64 (n_properties, n_items) of the scaled arrays at the source's latest T; None without items."""
        if not self.items.size or not self.properties:
            return None
        base = self._reference()
        state = physics_by_name[self.source].state()
        temperature = state.get(TEMPERATURE_FIELD)
        if temperature is None:
            raise TypeError(f"{self.label()}: physics '{self.source}' has no state field '{TEMPERATURE_FIELD}'")
        if int(np.prod(temperature.shape)) != int(np.prod(self.materials.shape)):
            raise ValueError(f"{self.label()}: the temperature of '{self.source}' has shape {temperature.shape}, the "
                             f'magnetic materials {self.materials.shape}: both physics must share one mesh')
        temperature = self._gather(temperature)
        check_temperatures(temperature, self.label())
        susceptibility = base['mu_dc_xx'] - 1.0 if 'mu_dc_xx' in base else np.zeros(self.items.size)
        factors = self._parameters.factors(temperature, susceptibility)
        polarization = base.get(SATURATION_ARRAY)
        return np.stack([scaled_values(SCALED_ARRAYS[name], base[name], factors, polarization)
                         for name in self.properties])

    def write(self, physics_by_name, value) -> None:
        """Scatter the rows of value (n_properties, n_items) into their arrays at the items, then tell every solver
        on this MaterialGrid materials_changed (the arrays are shared by the physics of the mesh)."""
        rows = np.asarray(to_host(value), dtype=np.float64).reshape(len(self.properties), self.items.size)
        if not np.isfinite(rows).all():
            raise ValueError(f'{self.label()}: the scaled material values are not finite')
        xp = self.materials.backend.xp
        for name, row in zip(self.properties, rows):
            array = self.materials.device_array(name)
            array.reshape(-1)[self._device_items] = xp.asarray(row.astype(DTYPE))
        changed = frozenset(self.properties)
        for solver in physics_by_name.values():
            domain = getattr(solver, 'domain', None)
            hook = getattr(solver, 'materials_changed', None)
            if hook is not None and getattr(domain, 'materials', None) is self.materials:
                hook(changed)

    def apply(self, physics_by_name) -> None:
        """Cadenced transfer, skipped while the heat physics produced no new state since the last one."""
        from ...coupling.coupling_term import state_revisions
        revision = state_revisions(physics_by_name, (self.source,))
        if revision is None or revision != self._applied_revision:
            self.apply_now(physics_by_name)

    def apply_now(self, physics_by_name) -> None:
        from ...coupling.coupling_term import state_revisions
        self._applied_revision = state_revisions(physics_by_name, (self.source,))
        value = self.transfer_value(physics_by_name)
        if value is not None:
            self.write(physics_by_name, value)

    def flush(self, physics_by_name) -> None:
        self.apply_now(physics_by_name)

