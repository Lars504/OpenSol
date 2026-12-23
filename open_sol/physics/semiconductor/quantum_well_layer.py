"""Quantum wells as layers of a drift-diffusion device: one description of the wells (WellRecipe, solved by
open_sol.quantum_well) gives the band data of their cells and the gain and spontaneous-emission laws of a light_emission
there (QuantumWellLayer, held as DriftDiffusionCore.well). The one module that hands open_sol.quantum_well to a model;
it is imported inside functions. Host numpy float64."""
# Homogenisation. The selected cells hold `wells` equal, uncoupled wells of thickness t; along the growth axis they are
# D thick (whole device, mirror images included), so the wells fill the share f = wells t / D of them. A drift-diffusion
# density n is a mean over a cell, all of it in the wells: N = n / f per volume of the wells. With E_c, E_v at the
# lowest subbands and N_c, N_v of quantum_well.well_material (per volume of the wells), a cell has the quasi-Fermi
# levels of the well when
#     n = f N_c F_1/2(eta_n),   p = f N_v F_1/2(eta_p),
# and per volume of the cells the laws of the density read
#     g(n) = f g_well(n / f),   R_sp(n) = f R_well(n / f).
# So sum(phi g A) is (confinement of the wells) x g_well for any drawn thickness, sheet densities and currents are those
# of the wells, and f = 1 is a region drawn as thick as its wells. Rates linear in the density (Shockley-Read-Hall)
# need no change; one ~ n^m has the coefficient C / f^(m - 1) (Auger C / f^2, the material's B n p B / f): warned.
# Band edges: chi = chi_barrier + depth of the lowest electron level below the barrier edge, E_g = lowest transition +
# gap shift, chi_barrier the affinity of the cells beside the region along the growth axis.
# Doping: the wells hold the net acceptors of their cells, (N_A - N_D) / f, and neutrality p = n + that. The tables are
# rows over the injected (minority) density M, read at sqrt(n p) = sqrt(M (M + |N_A - N_D| / f)).
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ...core.constants import C0, ELEMENTARY_CHARGE, HBAR, PLANCK
from ...core.model_check import WARNING, ModelCheck
from .carrier_models import BAND_EDGES, FERMI_DIRAC
from .light_emission import TabulatedEmission, TabulatedGain

INGAASP_INP, ALGAAS_GAAS, CUSTOM = 'ingaasp_inp', 'algaas_gaas', 'custom'
MATERIAL_SYSTEMS = (INGAASP_INP, ALGAAS_GAAS, CUSTOM)
# columns of the custom material table: the fields of quantum_well.Semiconductor, in its order and units
CUSTOM_COLUMNS = (('band_gap', 'eV'), ('valence_edge', 'eV'), ('electron_mass', '1'), ('gamma1', '1'), ('gamma2', '1'),
                  ('gamma3', '1'), ('kane_energy', 'eV'), ('lattice_constant', 'm'), ('a_c', 'eV'), ('a_v', 'eV'),
                  ('b', 'eV'), ('c11', 'Pa'), ('c12', 'Pa'))
_TABLE_ROWS, _TABLE_DECADES = 61, 4      # injected densities of the laws, log-spaced up to density_max
_K_POINTS, _EDGE_K_POINTS = 81, 4        # in-plane wavenumbers of solve_bands; the least (band edges only)
_TAIL_WIDTHS = 3.0                       # line widths below the lowest transition a photon may lie (as well_material)
_LARGEST_SHARE = 1.25                    # wells / drawn thickness above which the drawing is refused
_THIN_SHARE = 0.8                        # ... below which a spread-out well is pointed out
_FLAT = 1e-3                             # relative spread of the layer thickness over the columns
_AFFINITY_SPREAD = 5e-3                  # [eV] among the barrier cells
_GAP_MISMATCH = 0.05                     # [eV] between the barrier of the wells and the cells beside them
_DOPING_SPREAD = 0.05                    # relative spread of the net doping in the wells


# ---- description of the wells ----
@dataclass(frozen=True)
class WellRecipe:
    """What fixes the subbands and spectra of one well (hashable: the key of the caches): quantum_well.Semiconductor of
    well and barrier at the lattice temperature, substrate lattice constant, well thickness and barrier thickness on
    each side of the subband box [m], refractive index, intraband time [s], gap shift [eV], polarisation of the light
    and the largest injected density of the tables [1/m^3]."""
    well: object
    barrier: object
    substrate_lattice: float
    thickness: float
    barrier_thickness: float = 12e-9
    refractive_index: float = 3.5
    intraband_time: float = 1e-13
    gap_shift: float = 0.0
    polarisation: str = 'te'
    density_max: float = 1e25

    def stack(self):
        from ... import quantum_well as qw
        return qw.quantum_wells(self.well, self.thickness, self.barrier, outer_thickness=self.barrier_thickness,
                                substrate_lattice=self.substrate_lattice)

    @property
    def line_width(self) -> float:
        """hbar / intraband_time [eV]."""
        return HBAR / self.intraband_time / ELEMENTARY_CHARGE

    @property
    def barrier_gap(self) -> float:
        """Gap of the strained barrier [eV]."""
        conduction, heavy, light = self.barrier.edges(self.substrate_lattice)
        return float(conduction - max(heavy, light))


def layer_materials(system, temperature, values):
    """(well, barrier) quantum_well.Semiconductor and the substrate lattice constant [m] of a material system at
    `temperature` [K], from the feature values {name: value} it reads; ValueError for unusable ones."""
    from ... import quantum_well as qw
    if system == INGAASP_INP:
        gap_wavelength = values['barrier_gap_wavelength']
        barrier = (qw.indium_phosphide(temperature) if gap_wavelength is None
                   else qw.matched_ingaasp(gap_wavelength, temperature))
        return qw.ingaasp(values['well_gallium'], values['well_arsenic'], temperature), barrier, qw.INP_LATTICE_CONSTANT
    if system == ALGAAS_GAAS:
        return (qw.ingaasp(1.0 - values['well_indium'], 1.0, temperature, offsets='vurgaftman'),
                qw.algaas(values['barrier_aluminium'], temperature), qw.GAAS_LATTICE_CONSTANT)
    if system != CUSTOM:
        raise ValueError(f'material_system must be one of {MATERIAL_SYSTEMS}, got {system!r}')
    rows = values['layer_data']
    if not rows or len(rows) != 2 or values['substrate_lattice'] is None:
        raise ValueError(f"material_system '{CUSTOM}' needs layer_data with two rows, the well and the barrier, and "
                         'the substrate_lattice')
    names = [name for name, _ in CUSTOM_COLUMNS]
    well, barrier = (qw.Semiconductor(name=name, temperature=float(temperature), **dict(zip(names, map(float, row))))
                     for name, row in zip(('well', 'barrier'), rows))
    return well, barrier, float(values['substrate_lattice'])


def well_recipe(values, temperature) -> WellRecipe:
    """WellRecipe of the resolved values of a quantum_well feature at the lattice temperature [K]."""
    well, barrier, lattice = layer_materials(values['material_system'], float(temperature), values)
    return WellRecipe(well, barrier, lattice, float(values['thickness']), float(values['barrier_thickness']),
                      float(values['refractive_index']), float(values['intraband_time']), float(values['gap_shift']),
                      values['polarisation'], float(values['density_max']))


# ---- subbands, tables and spectra, once per recipe ----
class _Recorder(ModelCheck):
    """Keeps what quantum_well refuses or warns of: its results are cached for every later build, the checks belong to
    the build that asks (replay)."""

    def __init__(self):
        super().__init__(WARNING)
        self.entries = []

    def refuse(self, message, consequence, key=None) -> None:
        self.entries.append(('refuse', message, consequence))

    def warn(self, message, consequence='', key=None) -> None:
        self.entries.append(('warn', message, consequence))


def replay(entries, model_check, label, warnings=True) -> None:
    """The recorded refusals (and warnings) through the ModelCheck of a build."""
    for kind, message, consequence in entries:
        if kind == 'refuse' or warnings:
            getattr(model_check, kind)(f'{label}: {message}', consequence)


@lru_cache(maxsize=32)
def _bands(stack, k_points):
    from ... import quantum_well as qw
    return qw.solve_bands(stack, n_k=k_points)


def lowest_transition(recipe) -> float:
    """Energy of the lowest transition of the wells [eV], gap shift included (a small eigenproblem at k = 0); ValueError
    when they bind no electron or hole."""
    return float(np.min(_bands(recipe.stack(), _EDGE_K_POINTS).transition_energies)) + recipe.gap_shift


def absorption_issue(recipe, wavelength):
    """Text of a guided wavelength [m] at which the wells do nothing (below their lowest transition), or None."""
    photon, edge = PLANCK * C0 / (wavelength * ELEMENTARY_CHARGE), lowest_transition(recipe)
    if photon >= edge - _TAIL_WIDTHS * recipe.line_width:
        return None
    return (f'the light of {wavelength * 1e9:.5g} nm ({photon:.4g} eV) lies below the lowest transition of the wells '
            f'({edge:.4g} eV, {PLANCK * C0 / (edge * ELEMENTARY_CHARGE) * 1e9:.5g} nm): they neither absorb nor '
            'amplify it; use a shorter wavelength, a thicker well or another composition')


def subbands(recipe) -> dict:
    """Subbands at k = 0 [eV]: electron and hole energies above the strained band edges of the well, the share of the
    heavy-hole envelope of each hole level, and the edges those are counted from (energies of the well material)."""
    bands = _bands(recipe.stack(), _EDGE_K_POINTS)
    conduction, heavy, light = recipe.well.edges(recipe.substrate_lattice)
    return {'electron': bands.electron[:, 0] - conduction, 'hole': bands.hole[0, :, 0] + max(heavy, light),
            'heavy_share': bands.heavy_fraction[0, :, 0]}


def _gain_model(recipe, doping):
    """(quantum_well.GainModel, its _Recorder); doping = net acceptors per volume of the wells [1/m^3]."""
    from ... import quantum_well as qw
    recorder = _Recorder()
    model = qw.GainModel(_bands(recipe.stack(), _K_POINTS), recipe.refractive_index, recipe.intraband_time,
                         recipe.gap_shift, doping, model_check=recorder)
    return model, recorder


@dataclass(frozen=True, eq=False)
class WellTables:
    """Band data and laws of a recipe per volume of the wells: `wavelength` [m] of the gain rows (the light's, or that
    of the lowest transition), material = quantum_well.WellMaterial matched at its transparency density, injected =
    minority densities M of the rows, density = sqrt(n p) there, gain [1/m], rate = spontaneous rate [1/(m^3 s)], and
    what quantum_well refused or warned of."""
    wavelength: float
    material: object
    injected: np.ndarray
    density: np.ndarray
    gain: np.ndarray
    rate: np.ndarray
    transparency: float              # injected density [1/m^3]
    entries: tuple


@lru_cache(maxsize=64)
def well_tables(recipe, doping=0.0, wavelength=None) -> WellTables:
    """WellTables of a recipe with net acceptors `doping` [1/m^3] (negative: donors) at the light's vacuum wavelength
    [m], None: at the lowest transition."""
    from ... import quantum_well as qw
    if wavelength is None:
        wavelength = PLANCK * C0 / (ELEMENTARY_CHARGE * lowest_transition(recipe))
    else:
        text = absorption_issue(recipe, wavelength)
        if text is not None:
            raise ValueError(text)
    model, recorder = _gain_model(recipe, doping)
    material = qw.well_material(model, wavelength=wavelength)
    donors = max(-doping, 0.0)
    transparency = material.density - donors
    injected = np.geomspace(recipe.density_max * 10.0 ** -_TABLE_DECADES, recipe.density_max, _TABLE_ROWS)
    if transparency > recipe.density_max:
        recorder.refuse(
            f'the wells amplify {wavelength * 1e9:.5g} nm only from an injected density of {transparency:.3g} 1/m^3 '
            f'on, beyond density_max = {recipe.density_max:.3g} 1/m^3: use a longer wavelength or a larger density_max',
            'the wells absorb this light at every density of their table')
    elif transparency > injected[0]:   # a row at transparency: the zero of the table is that of the wells
        distance = np.abs(np.log(injected / transparency))
        distance[[0, -1]] = np.inf
        injected[np.argmin(distance)] = transparency
        injected = np.unique(injected)
    gains = model.gain_map(np.array([wavelength]), donors + injected)
    rows, rates = qw.gain_table(gains, wavelength, recipe.polarisation, doping)
    return WellTables(wavelength, material, injected, np.array([density for density, _ in rows]),
                      np.array([gain for _, gain in rows]), np.array([rate for _, rate in rates]), float(transparency),
                      tuple(recorder.entries))


@lru_cache(maxsize=16)
def spectra(recipe, doping, injected, wavelengths=None, points=201):
    """(quantum_well.GainMap, recorded entries) over vacuum wavelengths [m] at a tuple of injected densities [1/m^3];
    wavelengths (shortest, longest), either None: where the spectra are (GainModel.spectrum_range)."""
    model, recorder = _gain_model(recipe, doping)
    densities = max(-doping, 0.0) + np.array(injected, dtype=np.float64)
    limits = (None, None) if wavelengths is None else wavelengths
    if None in limits:
        limits = tuple(given if given is not None else own
                       for given, own in zip(limits, model.spectrum_range(densities)))
    if not 0.0 < limits[0] < limits[1]:
        raise ValueError(f'the gain spectrum needs wavelengths from short to long, got {limits[0]:.4g} to '
                         f'{limits[1]:.4g} m')
    return model.gain_map(np.linspace(*limits, points), densities), tuple(recorder.entries)


# ---- the wells in the device ----
class WellLaw:
    """Gain or spontaneous-emission law of a light_emission taken from the wells of its cells: the table
    QuantumWellLayer.prepare binds for the current inputs."""

    remedy = 'raise density_max of the quantum_well'

    def __init__(self, what='gain'):
        self.what, self.table = what, None

    def _bound(self):
        if self.table is None:
            raise RuntimeError(f"the {self.what} comes from the feature quantum_well, but no wells are prepared")
        return self.table

    def evaluate(self, density):
        return self._bound().evaluate(density)

    @property
    def last_density(self):
        return self._bound().last_density

    @property
    def transparency_density(self):
        return self._bound().transparency_density


class QuantumWellLayer:
    """`wells` equal wells of a WellRecipe in the flat window cells `mask`, growth along grid axis `axis` (module
    header). barrier_affinity [eV]: electron affinity of their barrier (None: that of the cells beside them). `mirrors`
    (lo, hi): whether the window ends in a mirror plane along the growth axis; set before prepare."""

    def __init__(self, label, mask, axis, wells, recipe, barrier_affinity=None):
        if int(wells) != wells or wells < 1:
            raise ValueError(f'{label}: needs a whole number of wells >= 1, got {wells!r}')
        self.label, self.axis, self.wells, self.recipe = label, int(axis), int(wells), recipe
        self.mask = np.asarray(mask, dtype=bool).ravel().copy()
        if not self.mask.any():
            raise ValueError(f'{label}: the selection holds no cell')
        self.barrier_affinity = None if barrier_affinity is None else float(barrier_affinity)
        self.mirrors = (False, False)
        self._covered = False            # whether a light_emission lies in the wells
        self.share = None                # f of the module header
        self.doping = 0.0                # net acceptors per volume of the wells [1/m^3]
        self.tables = None
        self.affinity = None             # of the cells [eV]

    # --- set-up (every set_inputs) ---
    def site_values(self, core, values, semiconductor) -> dict:
        """The core's site values {material array} with the band data of the wells in their cells; binds the laws of
        core.light."""
        self.prepare(core, values, semiconductor)
        material, cells = self.tables.material, self.mask
        numbers = {'dos_conduction': self.share * material.dos_conduction,
                   'dos_valence': self.share * material.dos_valence, 'band_gap': material.band_gap,
                   'electron_affinity': self.affinity}
        changed = dict(values)
        for name, number in numbers.items():
            if values.get(name) is not None:   # None: band_parameters reports the missing material property
                changed[name] = np.where(cells, number, values[name])
        return changed

    def prepare(self, core, values, semiconductor) -> None:
        """Layer share, doping, tables and affinity of the wells for the core's current inputs; ValueError for what the
        model cannot hold."""
        models = core.models
        if models.statistics != FERMI_DIRAC or models.band_model != BAND_EDGES:
            raise ValueError(f"{self.label}: needs statistics '{FERMI_DIRAC}' and band_model '{BAND_EDGES}' (the wells "
                             'are degenerate and lie below their barriers)')
        if core.quantum_model is not None:
            raise ValueError(f'{self.label}: no density-gradient correction beside it: the subbands already hold the '
                             'confinement')
        if not np.all(semiconductor[self.mask]):
            raise ValueError(f'{self.label}: every selected cell needs a semiconductor material (n_intrinsic > 0)')
        self.share = self._layer_share(core)
        self.doping = self._net_acceptors(core) / self.share
        guided = self._light_in_wells(core.light, semiconductor)
        try:
            self.tables = well_tables(self.recipe, self.doping, core.light.wavelength if guided else None)
        except ValueError as error:
            raise ValueError(f'{self.label}: {error}') from error
        # carriers in the barriers are cells of their own in the device, unless the region holds the barriers too
        replay(self.tables.entries, core.model_check, self.label, warnings=self.share < _THIN_SHARE)
        self.affinity = self._barrier_affinity(core, values, semiconductor) + self.tables.material.conduction_step
        self._bind(core.light)
        self._check_nonlinear_rates(core, values)

    def _layer_share(self, core) -> float:
        """f: thickness of the wells / drawn thickness along the growth axis, mirror images included."""
        widths = [np.asarray(getattr(core, f'd{name}'), dtype=np.float64) for name in 'xyz'[:len(core.shape)]]
        cells = np.moveaxis(self.mask.reshape(core.shape), self.axis, 0)
        cells = cells.reshape(cells.shape[0], -1)          # (along the growth axis, columns)
        width = widths[self.axis]
        cells = cells[:, cells.any(axis=0)]
        for mirrored, order in zip(self.mirrors, (-1, 1)):   # the unfolded device
            if mirrored:
                cells = np.concatenate([cells[::-1], cells][::-order])
                width = np.concatenate([width[::-1], width][::-order])
        drawn = width @ cells
        axis = 'xyz'[self.axis]
        if np.ptp(drawn) > _FLAT * np.max(drawn):
            raise ValueError(f'{self.label}: the selected cells are {np.min(drawn) * 1e9:.4g} to '
                             f'{np.max(drawn) * 1e9:.4g} nm thick along {axis}: wells are flat layers of one thickness '
                             'normal to the growth_axis')
        layers = int(np.max(cells[0] + np.sum(cells[1:] & ~cells[:-1], axis=0)))
        if layers > self.wells:
            raise ValueError(f'{self.label}: the selection holds {layers} separate layers along {axis} (mirror images '
                             f'included), but wells = {self.wells}: count every well of the selection')
        drawn = float(np.mean(drawn))
        share = self.wells * self.recipe.thickness / drawn
        sizes = (f'{self.wells} well(s) of {self.recipe.thickness * 1e9:.4g} nm in a selection {drawn * 1e9:.4g} nm '
                 f'thick along {axis} (mirror images included)')
        if share > _LARGEST_SHARE:
            core.model_check.refuse(
                f'{self.label}: {sizes}: the wells do not fit into it; check thickness, wells, growth_axis and '
                'the mesh',
                f'the carriers of the wells are squeezed into {1.0 / share:.2g} of their volume: sheet densities and '
                'gain stay right, the distance they drift and the electric field in the layer do not',
                key=(self.label, 'share'))
        elif share < _THIN_SHARE and self.wells == layers:
            core.model_check.warn(
                f'{self.label}: {sizes}', f'the carriers of the wells are spread over the drawn layer (the densities '
                f'of the cells are {share:.3g} x those in the wells); give the number of wells if it holds more of '
                'them',
                key=(self.label, 'share'))
        return share

    def _net_acceptors(self, core) -> float:
        """N_A - N_D [1/m^3] of the cells (their mean; a spread is reported)."""
        net = (core.doping_parts[1] - core.doping_parts[0])[self.mask]
        low, high = float(np.min(net)), float(np.max(net))
        if high == low:
            return low
        mean = float(np.average(net, weights=core.cell_area[self.mask]))
        if high - low > _DOPING_SPREAD * max(abs(low), abs(high)):
            core.model_check.warn(
                f'{self.label}: the net doping of the wells varies from {low:.3g} to {high:.3g} 1/m^3 (acceptors - '
                'donors)', f'gain and emission are those of their mean {mean:.3g} 1/m^3 everywhere',
                key=(self.label, 'doping'))
        return mean

    def _light_in_wells(self, light, semiconductor) -> bool:
        """Whether a guided mode sees the wells; ValueError for a light_emission that covers other cells too."""
        self._covered = False
        if light is None:
            return False
        active = light.mask & semiconductor
        inside = active & self.mask
        if not inside.any() and not isinstance(light.gain, WellLaw):
            return False   # light of another layer
        if not np.array_equal(inside, active):
            raise ValueError(f'{light.label}: its active region must lie inside the selection of {self.label} (one '
                             'gain and one emission law per light_emission): select the same domains in both')
        self._covered = True
        return light.guided

    def _barrier_affinity(self, core, values, semiconductor) -> float:
        """Electron affinity [eV] of the barrier: barrier_affinity, or that of the semiconductor cells beside the wells
        along the growth axis."""
        if self.barrier_affinity is not None:
            return self.barrier_affinity
        along = core.face_axis == self.axis
        lower, upper = core.face_lo[along], core.face_hi[along]
        beside = np.concatenate([upper[self.mask[lower] & ~self.mask[upper]],
                                 lower[self.mask[upper] & ~self.mask[lower]]])
        beside = beside[semiconductor[beside]]
        affinity, gap = values.get('electron_affinity'), values.get('band_gap')
        if beside.size == 0 or affinity is None or gap is None:
            raise ValueError(f"{self.label}: no semiconductor cell with an electron affinity and a band gap lies "
                             f"beside the wells along {'xyz'[self.axis]}: check growth_axis, or give barrier_affinity")
        affinities, gaps = affinity[beside], gap[beside]
        if np.ptp(affinities) > _AFFINITY_SPREAD:
            raise ValueError(f'{self.label}: the cells beside the wells have electron affinities from '
                             f'{np.min(affinities):.4g} to {np.max(affinities):.4g} eV; put the same barrier on both '
                             'sides, or give the barrier_affinity that the wells are counted from')
        mismatch = float(np.mean(gaps)) - self.recipe.barrier_gap
        if abs(mismatch) > _GAP_MISMATCH:
            core.model_check.refuse(
                f'{self.label}: the material beside the wells has a band gap of {float(np.mean(gaps)):.4g} eV, the '
                f'barrier of the wells {self.recipe.barrier_gap:.4g} eV: describe the barrier that is drawn, or give '
                'barrier_affinity', 'the subbands are those of the described barrier, their depth is counted from the '
                'drawn one: the band offsets are wrong by a part of this difference', key=(self.label, 'barrier'))
        return float(np.mean(affinities))

    def _bind(self, light) -> None:
        """Hand the tables, per volume of the cells, to a light_emission in the wells."""
        if not self._covered:
            return
        tables, share = self.tables, self.share
        density = share * tables.density
        if isinstance(light.gain, WellLaw):
            light.gain.table = TabulatedGain(density, share * tables.gain)
        if light.emission is None:   # no spontaneous_table of its own
            light.emission = WellLaw('spontaneous emission')
        if isinstance(light.emission, WellLaw):
            light.emission.table = TabulatedEmission(density, share * tables.rate)

    def _check_nonlinear_rates(self, core, values) -> None:
        """Rates of n^3 and of the material's n p in a layer that is not as thick as its wells (module header)."""
        if abs(self.share - 1.0) <= _DOPING_SPREAD:
            return
        names = []
        if np.any(core.auger[:, self.mask] > 0.0):
            names.append(f'the coefficients of auger_recombination there by {self.share ** -2:.4g}')
        radiative = values.get('radiative_recombination')
        if not self._covered and radiative is not None and np.any(radiative[self.mask] > 0.0):
            names.append(f'radiative_recombination of their material by {1.0 / self.share:.4g}')
        if names:
            core.model_check.warn(
                f'{self.label}: the wells fill {self.share:.4g} of the drawn layer and the carriers are its mean: '
                f"multiply {' and '.join(names)}", 'these rates are taken at the mean density as given',
                key=(self.label, 'rates'))

    # --- results ---
    def report(self) -> dict:
        """The wells as the device holds them (energies [eV], densities of states per volume of the cells, densities
        and gain per volume of the wells)."""
        tables, material = self.tables, self.tables.material
        energy = lowest_transition(self.recipe)
        bands = subbands(self.recipe)
        return {'transition_energy': energy, 'transition_wavelength': PLANCK * C0 / (energy * ELEMENTARY_CHARGE),
                'electron_subbands': float(bands['electron'].size), 'hole_subbands': float(bands['hole'].size),
                'wavelength': tables.wavelength, 'transparency_density': tables.transparency,
                'layer_share': self.share, 'net_acceptors': self.doping, 'band_gap': material.band_gap,
                'electron_affinity': self.affinity, 'conduction_step': material.conduction_step,
                'valence_step': material.valence_step, 'dos_conduction': self.share * material.dos_conduction,
                'dos_valence': self.share * material.dos_valence}

    def solution(self, core, state) -> dict:
        """Mean sqrt(n p) in the wells [1/m^3 of the wells] and the gain [1/m] there at the wavelength of the tables."""
        sites = np.flatnonzero(self.mask)
        mean = np.sqrt(state[sites, 1] * state[sites, 2]) * core.scale
        density = float(np.average(mean, weights=core.cell_area[sites])) / self.share
        law = TabulatedGain(self.tables.density, self.tables.gain)
        return {'well_density': density, 'well_gain': float(law.evaluate(np.array([density]))[0][0])}
