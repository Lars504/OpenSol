"""Material (library dataclass: EM poles, optical, thermal, mechanical, electrical, magnetic, fluid, film property
dicts, tables, nonlinear optical data, strengths), variant (an entry that differs from its parent in a few values),
absorption_conductivity, quality_factor_absorption, NkTable (n + j k per wavelength for nk_fit), MaterialTable (a y(x)
curve, its axes, units and rules), TABLE_KINDS, NonlinearData (SecondOrderData, ThirdOrderData, RamanData) and
StrengthData.

NkTable: tabulated complex index for the nk_fit dispersion fit. MaterialTable: a tabulated curve with its source;
TABLE_KINDS: the curves a Material may carry and the model property each feeds."""
import math
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from ..core.constants import C0, EPS0


def absorption_conductivity(alpha, permittivity):
    """sigma_e [S/m] of a weakly absorbing medium: sigma_e = eps0 c0 n alpha (alpha [1/m] of the power, n^2 =
    permittivity), to 6 digits. The alpha of a constant sigma_e is the same at every wavelength."""
    return float(f'{EPS0 * C0 * math.sqrt(permittivity) * alpha:.6g}')


def decibel_per_metre(value):
    """Power absorption coefficient [1/m] of a loss in dB/m."""
    return value * math.log(10.0) / 10.0


def extinction_absorption(k, wavelength):
    """Power absorption coefficient 4 pi k / wavelength [1/m] of an extinction coefficient k at a wavelength [m]."""
    return 4.0 * math.pi * k / wavelength


def quality_factor_absorption(quality_factor, permittivity, wavelength):
    """Power absorption coefficient 2 pi n / (wavelength Q) [1/m] that alone gives a resonator filled with the medium
    (n^2 = permittivity) this quality factor. Of a measured intrinsic Q (scattering in it) it is an upper limit."""
    return 2.0 * math.pi * math.sqrt(permittivity) / (wavelength * quality_factor)


@dataclass(frozen=True)
class NkTable:
    """Tabulated complex index n + j k (k >= 0 extinction) per vacuum wavelength [m] (ascending) and its source; the
    'nk_fit' dispersion model fits poles to it (physics/em/material_fit)."""

    wavelengths: tuple
    n: tuple
    k: tuple
    reference: str

    def __post_init__(self):
        if not (len(self.wavelengths) == len(self.n) == len(self.k) >= 2):
            raise ValueError(f'NkTable needs >= 2 rows of equal length, got {len(self.wavelengths)}, {len(self.n)}, '
                             f'{len(self.k)}')
        if any(later <= earlier for earlier, later in zip(self.wavelengths, self.wavelengths[1:])):
            raise ValueError('NkTable wavelengths must increase')
        if min(self.wavelengths) <= 0.0 or min(self.n) <= 0.0 or min(self.k) < 0.0:
            raise ValueError('NkTable needs wavelengths > 0, n > 0 and k >= 0')

    @classmethod
    def from_micrometre_rows(cls, rows, reference):
        """NkTable from (wavelength [um], n, k) rows in any order."""
        rows = sorted(rows)
        return cls(tuple(row[0] * 1e-6 for row in rows), tuple(float(row[1]) for row in rows),
                   tuple(float(row[2]) for row in rows), reference)

    def index(self, wavelength):
        """(n, k) at the vacuum wavelength [m]: linear between the rows (as thin_film / rcwa read a table); ValueError
        outside the table."""
        wavelength = float(wavelength)
        if not self.wavelengths[0] <= wavelength <= self.wavelengths[-1]:
            raise ValueError(f'wavelength {wavelength * 1e6:.6g} um is outside the {self.wavelengths[0] * 1e6:.6g}-'
                             f'{self.wavelengths[-1] * 1e6:.6g} um table of {self.reference}')
        return (float(np.interp(wavelength, self.wavelengths, self.n)),
                float(np.interp(wavelength, self.wavelengths, self.k)))

    def optical(self, wavelength):
        """Optical dict of an absorbing library entry at the vacuum wavelength [m]: eps_r = n^2 - k^2 and sigma_e =
        2 n k omega eps0 [S/m] (the loss of FDFD / FDTD, exact at this wavelength), rounded to 4 and 1 decimals."""
        n, k = self.index(wavelength)
        omega = 2.0 * math.pi * C0 / float(wavelength)
        return dict(eps_r=round(n * n - k * k, 4), sigma_e=round(2.0 * n * k * omega * EPS0, 1))


@dataclass(frozen=True)
class TableKind:
    """What a Material.tables entry of one kind must be: its axes (name, unit), the interpolation / extrapolation the
    consuming solver applies (a library table cannot declare another), the value rules, and the model property its
    rows [[x, y], ...] feed through Material.model_properties (the library merge)."""

    model_property: str
    x: tuple                  # (name, unit)
    y: tuple                  # (name, unit)
    interpolation: str
    extrapolation: str
    origin_first: bool        # True: an optional first row (0, 0), every other x and y > 0
    y_increasing: bool        # True: y strictly increasing too
    opt_out_property: str     # bool model property: False drops the library table in the merge (a merge directive)


# Table interpolations / extrapolations a TableKind may name (each is what its consumer implements; a new kind whose
# consumer does something else adds its rule here): 'linear': piecewise linear between the rows; 'mu0_slope': beyond
# the last row y = y_n + mu0 (x - x_n) (a B-H curve's full saturation, physics/magnetic/saturation.py).
TABLE_INTERPOLATIONS = ('linear',)
TABLE_EXTRAPOLATIONS = ('mu0_slope',)
BH_TABLE = 'B-H'
TABLE_KINDS = {
    # anhysteretic B-H curve of a soft magnetic material: the model property bh_curve
    # (= physics.magnetic.materials.BH_CURVE_PROPERTY; not imported: materials stays free of physics.magnetic, whose
    # saturation.bh_curve applies the same rules again when a model uses the rows)
    # use_library_curve (= physics.magnetic.materials.USE_LIBRARY_CURVE_PROPERTY, also a literal there) = False:
    # the model drops the library curve (the material is linear at mu_dc, or takes another law)
    BH_TABLE: TableKind('bh_curve', ('H', 'A/m'), ('B', 'T'), 'linear', 'mu0_slope', origin_first=True,
                        y_increasing=True, opt_out_property='use_library_curve'),
}


@dataclass(frozen=True)
class MaterialTable:
    """Tabulated curve y(x) of a library material (builtin float tuples, x strictly increasing, >= 2 rows, finite)
    with its axis names and units, the interpolation / extrapolation rule its consumer applies and its source.
    Construct a library entry's table with `of_kind`, which takes the axes and rules from TABLE_KINDS."""

    x: tuple
    y: tuple
    x_name: str
    y_name: str
    x_unit: str
    y_unit: str
    interpolation: str
    extrapolation: str
    reference: str

    def __post_init__(self):
        if not (isinstance(self.x, tuple) and isinstance(self.y, tuple)):
            raise ValueError(f'MaterialTable {self.y_name}({self.x_name}): x and y must be tuples (use of_kind)')
        if not (len(self.x) == len(self.y) >= 2):
            raise ValueError(f'MaterialTable {self.y_name}({self.x_name}) needs >= 2 rows of equal length, got '
                             f'{len(self.x)} x and {len(self.y)} y values')
        if not all(isinstance(value, float) and math.isfinite(value) for value in (*self.x, *self.y)):
            raise ValueError(f'MaterialTable {self.y_name}({self.x_name}): every value must be a finite builtin float '
                             '(use of_kind)')
        if any(later <= earlier for earlier, later in zip(self.x, self.x[1:])):
            raise ValueError(f'MaterialTable {self.y_name}({self.x_name}): {self.x_name} must increase strictly')
        if self.interpolation not in TABLE_INTERPOLATIONS:
            raise ValueError(f'MaterialTable interpolation must be one of {TABLE_INTERPOLATIONS}, got '
                             f'{self.interpolation!r}')
        if self.extrapolation not in TABLE_EXTRAPOLATIONS:
            raise ValueError(f'MaterialTable extrapolation must be one of {TABLE_EXTRAPOLATIONS}, got '
                             f'{self.extrapolation!r}')
        if not self.reference:
            raise ValueError(f'MaterialTable {self.y_name}({self.x_name}) needs its source (reference)')

    @classmethod
    def of_kind(cls, kind, rows, reference):
        """MaterialTable of TABLE_KINDS[kind] (its axes, units and rules) from (x, y) rows in table order."""
        if kind not in TABLE_KINDS:
            raise ValueError(f'unknown material table kind {kind!r}; known: {sorted(TABLE_KINDS)}')
        spec = TABLE_KINDS[kind]
        rows = [(float(row[0]), float(row[1])) for row in rows]
        return cls(tuple(row[0] for row in rows), tuple(row[1] for row in rows), spec.x[0], spec.y[0], spec.x[1],
                   spec.y[1], spec.interpolation, spec.extrapolation, reference)

    def rows(self) -> list:
        """[[x, y], ...] of builtin floats: the raw value of a 'table' model property."""
        return [[float(x), float(y)] for x, y in zip(self.x, self.y)]

    def check_kind(self, kind, owner) -> None:
        """ValueError unless this table fits TABLE_KINDS[kind] (axes, units, rules, value rules); owner names the
        material in the message."""
        if kind not in TABLE_KINDS:
            raise ValueError(f'{owner}: unknown table kind {kind!r}; known: {sorted(TABLE_KINDS)}')
        spec = TABLE_KINDS[kind]
        declared = ((self.x_name, self.x_unit), (self.y_name, self.y_unit), self.interpolation, self.extrapolation)
        expected = (spec.x, spec.y, spec.interpolation, spec.extrapolation)
        if declared != expected:
            raise ValueError(f'{owner}: table {kind!r} declares axes / rules {declared}, the kind needs {expected} '
                             '(build it with MaterialTable.of_kind)')
        if spec.y_increasing and any(later <= earlier for earlier, later in zip(self.y, self.y[1:])):
            raise ValueError(f'{owner}: table {kind!r}: {self.y_name} must increase strictly')
        if spec.origin_first:
            first = 1 if (self.x[0], self.y[0]) == (0.0, 0.0) else 0
            if min(self.x[first:]) <= 0.0 or min(self.y[first:]) <= 0.0:
                raise ValueError(f'{owner}: table {kind!r}: {self.x_name} and {self.y_name} must be > 0 except an '
                                 'optional first row (0, 0)')


def _check_nonlinear(name, numbers, uncertainty, reference):
    """ValueError unless the {name: value} numbers are finite and the uncertainty and source are stated."""
    bad = [key for key, value in numbers.items() if not math.isfinite(float(value))]
    if bad:
        raise ValueError(f'{name}: {bad} must be finite')
    if not (uncertainty and reference):
        raise ValueError(f'{name} needs its uncertainty and its source (reference)')


@dataclass(frozen=True)
class SecondOrderData:
    """Second-order data of one source: d_il = chi2 / 2 [m/V] in crystal axes ({'d33': ..}, a class of
    physics.nlfd.tensors.CRYSTAL_CLASSES), measured by second-harmonic generation of the vacuum wavelength `wavelength`
    [m] (d disperses). optic_axis: model axis ('x', 'y', 'z') the entry's index data puts the crystal c axis on, ''
    when they are isotropic."""

    crystal_class: str
    coefficients: dict
    wavelength: float
    uncertainty: str
    reference: str
    optic_axis: str = ''

    def __post_init__(self):
        _check_nonlinear('SecondOrderData', {**self.coefficients, 'wavelength': self.wavelength}, self.uncertainty,
                         self.reference)
        if not self.wavelength > 0.0 or not any(self.coefficients.values()):
            raise ValueError('SecondOrderData needs a wavelength > 0 and a non-zero coefficient')
        if self.optic_axis not in ('', 'x', 'y', 'z'):
            raise ValueError(f"SecondOrderData optic_axis must be '', 'x', 'y' or 'z', got {self.optic_axis!r}")


@dataclass(frozen=True)
class ThirdOrderData:
    """Third-order data at the vacuum wavelength `wavelength` [m]: Kerr index n2 [m^2/W] and two-photon absorption
    tpa_beta [m/W] of linearly polarised light (0: assumed for photons below half the band gap, not measured), and the
    linear index they convert to chi3 with. half_gap_wavelength
    [m]: a direct-gap semiconductor absorbs two photons below it (None: not stated)."""

    n2: float
    tpa_beta: float
    wavelength: float
    index: float
    uncertainty: str
    reference: str
    half_gap_wavelength: Optional[float] = None

    def __post_init__(self):
        _check_nonlinear('ThirdOrderData', {name: getattr(self, name) for name in ('n2', 'tpa_beta', 'wavelength',
                                                                                   'index')},
                         self.uncertainty, self.reference)
        if not (self.wavelength > 0.0 and self.index > 0.0 and self.tpa_beta >= 0.0):
            raise ValueError('ThirdOrderData needs wavelength > 0, index > 0 and tpa_beta >= 0')


@dataclass(frozen=True)
class RamanData:
    """Raman response of one source, in one of two forms. A glass: the delayed fraction of the total Kerr index and the
    oscillation and decay times (tau1, tau2) [s] of its response (core.raman). A crystal of the diamond structure: gain
    g_R [m/W] at line centre of a Stokes wave at the vacuum wavelength `wavelength` [m] (light polarised for the full
    gain), shift `frequency` and full width `linewidth` [Hz]."""

    uncertainty: str
    reference: str
    fraction: Optional[float] = None
    times: Optional[tuple] = None
    gain: Optional[float] = None
    wavelength: Optional[float] = None
    frequency: Optional[float] = None
    linewidth: Optional[float] = None

    def __post_init__(self):
        glass = {'fraction': self.fraction, 'times': self.times}
        crystal = {name: getattr(self, name) for name in ('gain', 'wavelength', 'frequency', 'linewidth')}
        used = crystal if self.fraction is None else glass
        if None in used.values() or any(value is not None for form in (glass, crystal) if form is not used
                                        for value in form.values()):
            raise ValueError('RamanData needs fraction and times (glass), or gain, wavelength, frequency and linewidth '
                             '(crystal)')
        numbers = crystal if used is crystal else {'fraction': self.fraction, 'tau1': self.times[0],
                                                   'tau2': self.times[1]}
        _check_nonlinear('RamanData', numbers, self.uncertainty, self.reference)
        if not all(value > 0.0 for value in numbers.values()) or (used is glass and self.fraction > 1.0):
            raise ValueError('RamanData: every value must be > 0 and the fraction at most 1')


@dataclass(frozen=True)
class NonlinearData:
    """Nonlinear optical data of a library material. Read only on request, by the nonlinear media whose class,
    strength or Raman response is 'material' (physics.em.library_nonlinear); never part of model_properties()."""

    chi2: Optional[SecondOrderData] = None
    chi3: Optional[ThirdOrderData] = None
    raman: Optional[RamanData] = None


@dataclass(frozen=True)
class StrengthData:
    """Strengths [Pa] of one source for one stated condition (process, specimen, rate, direction) at `temperature` [K]:
    yield_strength (uniaxial, a ductile material), tensile_strength (ultimate stress of a ductile material, mean
    fracture stress of a brittle one) and compressive_strength; None = no value in the source. Films, solders and
    brittle parts scatter by process and size, so `condition` and `uncertainty` are part of the value. Read only on
    request, by a safety_factor feature whose strength is 'material' (physics.mechanics.definition_safety); never
    part of model_properties()."""

    condition: str
    uncertainty: str
    reference: str
    yield_strength: Optional[float] = None
    tensile_strength: Optional[float] = None
    compressive_strength: Optional[float] = None
    temperature: float = 298.0

    def __post_init__(self):
        given = {name: getattr(self, name) for name in ('yield_strength', 'tensile_strength', 'compressive_strength')
                 if getattr(self, name) is not None}
        if not (given and self.condition):
            raise ValueError('StrengthData needs at least one strength and its condition (process, specimen)')
        _check_nonlinear('StrengthData', {**given, 'temperature': self.temperature}, self.uncertainty, self.reference)
        if not all(value > 0.0 for value in (*given.values(), self.temperature)):
            raise ValueError(f'StrengthData: strengths and temperature must be > 0, got {given}')
        if self.yield_strength is not None and self.tensile_strength is not None and (
                self.yield_strength > self.tensile_strength):
            raise ValueError('StrengthData: yield_strength lies above tensile_strength')


@dataclass(frozen=True)
class Material:
    """Library material: EM dispersion pole(s), static optical (EM) dict, thermal dict (`cp_` = specific heat),
    mechanical dict (isotropic youngs_modulus / poisson_ratio), electrical dict (DC sigma_dc / eps_dc), magnetic dict
    (mu_dc: the initial relative permeability; beside a 'B-H' table its first-row secant), fluid dict (viscosity), film
    dict (thin liquid films: surface_tension of a liquid, alpha_vdw of a solid under helium-4),
    tables ({TABLE_KINDS key: MaterialTable}, e.g. the 'B-H' curve), nonlinear optical data, strengths and the ASCII
    description describe('materials') shows."""

    name: str
    em: Optional[object] = None
    thermal: Optional[dict] = None
    mechanical: Optional[dict] = None
    optical: Optional[dict] = None
    electrical: Optional[dict] = None
    description: str = ''
    summary: str = ''         # GUI tooltip of the library entry (Add material menu, Library combo); '' -> none
    nk_table: Optional[NkTable] = None   # tabulated n, k for the 'nk_fit' dispersion model; None -> not offered
    fluid: Optional[dict] = None         # laminar_flow data (dynamic viscosity); density stays in thermal
    tables: Optional[dict] = None        # {TABLE_KINDS key: MaterialTable}; each feeds its kind's model property
    # thin liquid films: surface_tension [N/m] (a liquid); alpha_vdw [m^5/s^2] (a solid): the attraction of a helium-4
    # film, chemical potential per mass mu = -alpha_vdw / h^3 at thickness h (convention and sources: silica.py)
    film: Optional[dict] = None
    magnetic: Optional[dict] = None      # static magnetic data (mu_dc) of the magnetic physics types
    nonlinear: Optional[NonlinearData] = None   # d / n2 / tpa_beta, read only on request (never a model property)
    strength: Optional[StrengthData] = None     # yield / tensile / compressive, read only on request (likewise)
    # sub-material: the entry it is listed under (its name + '_' starts this name) and the few words that tell the two
    # apart; no physics reads them. The data are the entry's own, or the parent's with changes (the function variant)
    variant_of: str = ''
    variant: str = ''
    # vacuum wavelength [m] at which the sigma_e of the optical dict holds: validation warns where a model uses it more
    # than ABSORPTION_WAVELENGTH_TOLERANCE away (sigma_e is one number, a real absorption is not)
    absorption_wavelength: float = 1.55e-6

    def __post_init__(self):
        if (self.variant_of or self.variant) and not (self.variant and self.name.startswith(f'{self.variant_of}_')):
            raise ValueError(f"material '{self.name}': a variant is named '<variant_of>_...' and says in variant what "
                             f'differs, got variant_of {self.variant_of!r}, variant {self.variant!r}')
        if self.tables is None:
            return
        if not isinstance(self.tables, dict) or not self.tables:
            raise ValueError(f"material '{self.name}': tables must be a non-empty dict {{kind: MaterialTable}} or None")
        for kind, table in self.tables.items():
            if not isinstance(table, MaterialTable):
                raise ValueError(f"material '{self.name}': table {kind!r} must be a MaterialTable, got "
                                 f'{type(table).__name__}')
            table.check_kind(kind, f"material '{self.name}'")
        scalar_names = self._scalar_properties()
        clashes = sorted(TABLE_KINDS[kind].model_property for kind in self.tables
                         if TABLE_KINDS[kind].model_property in scalar_names)
        if clashes:
            raise ValueError(f"material '{self.name}': {clashes} set both by a table and a property dict")

    def _scalar_properties(self) -> dict:
        """Model-vocabulary floats of the property dicts (`cp_` renamed `cp`)."""
        properties = {key: float(value) for key, value in (self.optical or {}).items()}
        for key, value in (self.thermal or {}).items():
            properties['cp' if key == 'cp_' else key] = float(value)
        properties.update({key: float(value) for key, value in (self.mechanical or {}).items()})
        properties.update({key: float(value) for key, value in (self.electrical or {}).items()})
        properties.update({key: float(value) for key, value in (self.magnetic or {}).items()})
        properties.update({key: float(value) for key, value in (self.fluid or {}).items()})
        properties.update({key: float(value) for key, value in (self.film or {}).items()})
        return properties

    def model_properties(self) -> dict:
        """Model-vocabulary property dict: optical + thermal + mechanical + electrical + magnetic + fluid + film items
        as builtin floats (`cp_` renamed `cp`), then each table as its kind's 'table' property (rows [[x, y], ...] of
        builtin floats, fresh lists per call)."""
        properties = self._scalar_properties()
        for kind, table in (self.tables or {}).items():
            properties[TABLE_KINDS[kind].model_property] = table.rows()
        return properties

    def dispersion_models(self) -> list:
        """EM poles as model dicts ({'model': 'drude'|'lorentz', ...} of builtin floats, 'axis' for an AxisPole); []
        when em is None."""
        if self.em is None:
            return []
        from ..physics.em.materials import AxisPole, DrudePole, LorentzPole
        poles = self.em if isinstance(self.em, (list, tuple)) else (self.em,)
        models = []
        for entry in poles:
            pole = entry.pole if isinstance(entry, AxisPole) else entry
            if isinstance(pole, DrudePole):
                models.append({'model': 'drude', 'omega_p': _float32_value(pole.omega_p),
                               'gamma': _float32_value(pole.gamma),
                               'eps_inf': _float32_value(pole.eps_inf)})
            elif isinstance(pole, LorentzPole):
                models.append({'model': 'lorentz', 'delta_eps': _float32_value(pole.delta_eps),
                               'omega_0': _float32_value(pole.omega_0),
                               'gamma': _float32_value(pole.gamma)})
            else:
                raise TypeError(f"material '{self.name}': unsupported EM pole type "
                                f"{type(pole).__name__}")
            if isinstance(entry, AxisPole):
                models[-1]['axis'] = entry.axis
        return models


# relative distance from Material.absorption_wavelength up to which a library sigma_e is used without a warning (as for
# the nonlinear data, physics.em.library_nonlinear)
ABSORPTION_WAVELENGTH_TOLERANCE = 0.1


def absorption_range_text(material, wavelengths) -> str:
    """'measured at .. um, used at .. um' when the sigma_e of a library Material serves a vacuum wavelength [m] of
    `wavelengths` more than ABSORPTION_WAVELENGTH_TOLERANCE from the one it holds at; '' otherwise, also without one."""
    held = material.absorption_wavelength
    if not (material.optical or {}).get('sigma_e') or not len(wavelengths):
        return ''
    low, high = min(wavelengths) * 1e6, max(wavelengths) * 1e6
    if max(abs(low * 1e-6 - held), abs(high * 1e-6 - held)) <= ABSORPTION_WAVELENGTH_TOLERANCE * held:
        return ''
    used = f'{low:.4g} um' if high - low < 1e-3 * high else f'{low:.4g} to {high:.4g} um'
    return f'measured at {held * 1e6:.4g} um, used at {used}'


_PROPERTY_DICTS = ('optical', 'thermal', 'mechanical', 'electrical', 'magnetic', 'fluid', 'film')


def variant(parent, name, difference, description, summary, **data) -> Material:
    """A sub-material of `parent`: its data at import with those of `data` in their place (a correction of the parent
    reaches it). A property dict holds only the keys that differ; any other Material field replaces the parent's.
    difference: the few words lists show. ValueError for a parent that is a variant itself (one level), a value equal
    to the parent's, and other optical data without nk_table: an nk_fit puts the table in the place of the optical dict,
    so the parent's table would drop the variant's absorption without a word (None: nk_fit is refused)."""
    if parent.variant_of:
        raise ValueError(f"material '{name}': '{parent.name}' is a variant of '{parent.variant_of}' itself")
    if 'optical' in data and parent.nk_table is not None and 'nk_table' not in data:
        raise ValueError(f"material '{name}': its optical data differ from the n, k table of '{parent.name}': give "
                         'nk_table (None: no nk_fit)')
    fields = {}
    for field, value in data.items():
        held = getattr(parent, field)
        same = [field] if value == held else []
        if field in _PROPERTY_DICTS:
            held = held or {}
            same = [key for key in value if key in held and held[key] == value[key]]
            value = {**held, **value}
        if same:
            raise ValueError(f"material '{name}': {', '.join(same)} equal to that of '{parent.name}': a variant holds "
                             'only what differs')
        fields[field] = value
    return replace(parent, name=name, variant_of=parent.name, variant=difference, summary=summary,
                   description=f'{description} All other data are those of {parent.name}.', **fields)


def _float32_value(value) -> float:
    """Builtin float of a float32-stored pole parameter, rounded to float32 precision (1.37e16, not 1.3700000272e16)."""
    return float(f"{float(value):.7g}")
