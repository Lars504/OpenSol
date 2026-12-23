"""Surfaces of a drift-diffusion problem (host numpy float64): fixed interface charge, surface recombination and
interface traps with their own occupation, on the sites next to an insulator or the outer boundary. SurfaceStates is
rebuilt by every DriftDiffusionCore set_inputs from the features (SurfaceFeature) and the facets of the mesh."""
# Facets: (site, other, area, share) per piece of surface (DriftDiffusionCore._surface_facets): `site` holds the
# carriers of the surface; tensor meshes: the interface lies on the face between the semiconductor cell `site` and the
# insulator cell `other`, and a sheet charge sigma there gives share x sigma A to `site` and the rest to `other`, share =
# C_site / (C_site + C_other) of the two half-cell capacitances (the interface potential eliminated: exact); outer
# faces and triangles / tetrahedra (nodes on the interface): share 1. Held sites carry no surface: what a contact or
# gate holds stays exact face sums.
# Surface recombination per area: U = (n p - n_i^2 gamma) / ((n + n_1) / S_p + (p + p_1) / S_n), n_1 = n_i e^(E_t / kT),
# p_1 = n_i e^(-E_t / kT), E_t from the intrinsic level.
# Traps of density N per area and energy level: electron capture U_n = N c_n (n (1 - f) - n_1 g_n f), hole capture U_p =
# N c_p (p f - p_1 g_p (1 - f)) (g: Fermi-Dirac degeneracy factors: detailed balance), N df/dt = U_n - U_p. With df/dt =
# c f + h (a time step's stage; c = h = 0: steady state; c = j omega, h = -j omega f_0: the small signal about f_0)
#   f = (c_n n + c_p p_1 - h) / (c + s),   s = c_n (n + n_1) + c_p (p + p_1),
#   U_n = N c_n (c_p X + n (c + h) + n_1 h) / (c + s),   U_p = N c_p (c_n X - p h - p_1 (c + h)) / (c + s),
# X = n p - n_1 p_1: no difference of large captures near equilibrium, U_n = U_p exactly in steady state. The occupation
# is eliminated: n and p of the own site are the only unknowns it adds terms for. Charge: donor +q N (1 - f), acceptor
# -q N f.
# Traps in the depth of the insulator (values depth D, attenuation_length lambda): the density spread evenly over 0 ..
# D, the captures of both carriers x exp(-z / lambda) (tunnelling through the insulator), as more entries at the
# midpoints of equal slices: the rates of neighbours differ by a factor e^(D / (slices lambda)) <= e^1.2, for which the
# sum of their Lorentzians follows 1 / f to 0.1 %. Their charge counts at the interface (D << insulator thickness).
import math
from dataclasses import dataclass

import numpy as np

FIXED_CHARGE, SURFACE_RECOMBINATION, INTERFACE_TRAPS = 'interface_charge', 'surface_recombination', 'interface_traps'
SURFACE_KINDS = (FIXED_CHARGE, SURFACE_RECOMBINATION, INTERFACE_TRAPS)
ACCEPTOR, DONOR, AMPHOTERIC = 'acceptor', 'donor', 'amphoteric'
TRAP_TYPES = (ACCEPTOR, DONOR, AMPHOTERIC)
SINGLE_LEVEL, UNIFORM = 'single_level', 'uniform'
TRAP_DISTRIBUTIONS = (SINGLE_LEVEL, UNIFORM)
_DEPTH_SPACING = 1.2   # largest step of z / lambda between the depth slices of insulator traps
_LEVEL_SPACING = 1.5   # largest energy step [kT] of a trap band: the midpoint sum over f(E) is then exact to ~1e-4


@dataclass
class SurfaceFeature:
    """One surface feature: kind (SURFACE_KINDS), feature name, flat bool mask (cells / mesh elements), whether the
    outer boundary of the model belongs to its surface, and its values: density [1/m^2] (signed for a fixed charge);
    velocity_n / _p [m/s] and level [eV]; the traps' distribution, density or density_per_energy [1/(eV m^2)], level or
    lower / upper / neutral_level [eV from the intrinsic level], trap_type, capture_n / _p [m^3/s] and, for traps in the
    insulator, depth and attenuation_length [m]."""
    kind: str
    name: str
    mask: np.ndarray
    outer: bool
    values: dict


def trap_levels(values, thermal) -> tuple:
    """(level [eV], density [1/m^2], donor (bool)) arrays of an interface_traps feature; a uniform band is split at
    the neutral level (amphoteric: donors below it, acceptors above) and summed at midpoints at most 1.5 `thermal` [eV]
    apart."""
    kind = values['trap_type']
    if values['distribution'] == SINGLE_LEVEL:
        level = float(values['level'])
        donor = kind == DONOR or (kind == AMPHOTERIC and level < values['neutral_level'])
        return np.array([level]), np.array([float(values['density'])]), np.array([donor])
    lower, upper = float(values['lower']), float(values['upper'])
    if not lower < upper:
        raise ValueError(f'interface traps need lower < upper [eV], got {lower}, {upper}')
    cut = min(max(float(values['neutral_level']), lower), upper) if kind == AMPHOTERIC else lower
    levels, densities, donors = [], [], []
    for start, stop, donor in ((lower, cut, True), (cut, upper, kind == DONOR)):
        if stop <= start:
            continue
        count = max(1, math.ceil((stop - start) / (_LEVEL_SPACING * thermal)))
        step = (stop - start) / count
        levels.append(start + step * (np.arange(count) + 0.5))
        densities.append(np.full(count, float(values['density_per_energy']) * step))
        donors.append(np.full(count, donor))
    return np.concatenate(levels), np.concatenate(densities), np.concatenate(donors)


def depth_factors(values) -> np.ndarray:
    """Capture factors exp(-z / lambda) of the depth slices of an interface_traps feature ([1]: at the interface)."""
    depth, attenuation = float(values.get('depth') or 0.0), values.get('attenuation_length')
    if depth == 0.0:
        return np.ones(1)
    if not (depth > 0.0 and attenuation is not None and attenuation > 0.0):
        raise ValueError(f'interface traps with a depth need depth > 0 and attenuation_length > 0 [m], got {depth}, '
                         f'{attenuation}')
    count = math.ceil(depth / (_DEPTH_SPACING * attenuation))
    return np.exp(-(np.arange(count) + 0.5) * depth / (count * attenuation))


class _Entries:
    """Flat list of (site, weight = area / control volume [1/m], n_1, p_1) entries, sorted by site."""

    def __init__(self, core, sites, areas, levels, order=None):
        order = np.argsort(sites, kind='stable') if order is None else order
        self.sites, area, level = sites[order], areas[order], levels[order]
        self.order = order
        thermal = core.vt if core.statistics.tau is None else core.vt * core.statistics.tau[self.sites]
        self.exponent = level / thermal
        n_i = core.n_intrinsic[self.sites]
        self.n_1, self.p_1 = n_i * np.exp(self.exponent), n_i * np.exp(-self.exponent)
        self.weight = area / core.cell_area[self.sites]
        self.cells, self._starts = np.unique(self.sites, return_index=True)

    def sum(self, values):
        """Sums of entry values per cell of `cells`."""
        return np.add.reduceat(values, self._starts)

    def carriers(self, core, n, p, terms):
        """(n, p, n_1 g_n, p_1 g_p [1/m^3], d(n_1 g_n) / dn, d(p_1 g_p) / dp) at the entries of scaled n, p."""
        sites, scale = self.sites, core.scale
        electrons, holes = n[sites] * scale, p[sites] * scale
        if terms is None or terms.g_n is None:
            return electrons, holes, self.n_1, self.p_1, 0.0, 0.0
        n_1, p_1 = self.n_1 * np.exp(terms.g_n[sites]), self.p_1 * np.exp(terms.g_p[sites])
        return electrons, holes, n_1, p_1, n_1 * terms.lam_n[sites] / scale, p_1 * terms.lam_p[sites] / scale


class _Recombination(_Entries):
    """The surface_recombination entries: velocities S_n, S_p [m/s] per entry."""

    def __init__(self, core, sites, areas, levels, velocity_n, velocity_p, owner):
        super().__init__(core, sites, areas, levels)
        self.velocity_n, self.velocity_p = velocity_n[self.order], velocity_p[self.order]
        self.owner = owner[self.order]

    def rates(self, core, n, p, terms):
        """(U, dU/dn, dU/dp) per entry [1/(m^2 s)], derivatives for physical densities."""
        electrons, holes, n_1, p_1, dn_1, dp_1 = self.carriers(core, n, p, terms)
        product = self.velocity_n * self.velocity_p
        denominator = self.velocity_n * (electrons + n_1) + self.velocity_p * (holes + p_1)
        rate = product * (electrons * holes - n_1 * p_1) / denominator
        slope_n = (product * (holes - dn_1 * p_1) - rate * self.velocity_n * (1.0 + dn_1)) / denominator
        slope_p = (product * (electrons - n_1 * dp_1) - rate * self.velocity_p * (1.0 + dp_1)) / denominator
        return rate, slope_n, slope_p


class InterfaceTraps(_Entries):
    """The interface_traps entries, one per (site, level): density N [1/m^2], capture coefficients c_n, c_p [m^3/s] and
    donor flag; evaluate() gives the terms of the coupled system."""

    def __init__(self, core, sites, areas, levels, density, capture_n, capture_p, donor, owner):
        super().__init__(core, sites, areas, levels)
        self.density, self.donor, self.owner = density[self.order], donor[self.order], owner[self.order]
        self.capture_n, self.capture_p = capture_n[self.order], capture_p[self.order]
        # x = (E_F - E_t) / kT at Fermi level 0 and potential u: u / tau + this (carrier_models header)
        statistics, sites = core.statistics, self.sites
        self._level_offset = (statistics.band_n[sites] + statistics.log_dos_n[sites]
                              - np.log(core.n_intrinsic[sites] / core.scale) - self.exponent)
        self._tau = 1.0 if statistics.tau is None else statistics.tau[sites]

    def _charge(self, core, occupation):
        """Scaled charge density per entry of the occupations."""
        return self.weight * self.density / core.scale * np.where(self.donor, 1.0 - occupation, -occupation)

    def equilibrium_charge(self, core, u):
        """(cells, charge, d charge / du) of the traps at Fermi level 0 (scaled, per control volume)."""
        argument = np.clip(u[self.sites] / self._tau + self._level_offset, -700.0, 700.0)
        occupation = 1.0 / (1.0 + np.exp(-argument))
        slope = -self.weight * self.density / core.scale * occupation / (1.0 + np.exp(argument)) / self._tau
        return self.cells, self.sum(self._charge(core, occupation)), self.sum(slope)

    def occupation(self, core, n, p, terms, time=None):
        """f per entry: steady, or of the stage `time` = (c, h)."""
        c, h = (0.0, 0.0) if time is None else time
        electrons, holes, n_1, p_1, _, _ = self.carriers(core, n, p, terms)
        return ((self.capture_n * electrons + self.capture_p * p_1 - h)
                / (c + self.capture_n * (electrons + n_1) + self.capture_p * (holes + p_1)))

    def captures(self, core, n, p, terms, time=None, slopes=True):
        """(f, U_n, U_p, df (dn, dp), dU_n (dn, dp), dU_p (dn, dp)) per entry (header; [1/(m^2 s)], derivatives for
        physical densities; None without slopes)."""
        c, h = (0.0, 0.0) if time is None else time
        electrons, holes, n_1, p_1, dn_1, dp_1 = self.carriers(core, n, p, terms)
        capture_n, capture_p, density = self.capture_n, self.capture_p, self.density
        total = c + capture_n * (electrons + n_1) + capture_p * (holes + p_1)
        occupation = (capture_n * electrons + capture_p * p_1 - h) / total
        excess = electrons * holes - n_1 * p_1
        rate_n = density * capture_n * (capture_p * excess + electrons * (c + h) + n_1 * h) / total
        rate_p = density * capture_p * (capture_n * excess - holes * h - p_1 * (c + h)) / total
        if not slopes:
            return occupation, rate_n, rate_p, None, None, None
        empty = (c + h + capture_n * n_1 + capture_p * holes) / total   # 1 - f without the cancellation
        fill_n = capture_n * (empty - occupation * dn_1) / total
        fill_p = -capture_p * (occupation - empty * dp_1) / total
        slope_n = (density * capture_n * (empty - occupation * dn_1 - (electrons + n_1) * fill_n),
                   -density * capture_n * (electrons + n_1) * fill_p)
        slope_p = (density * capture_p * (holes + p_1) * fill_n,
                   density * capture_p * (occupation - empty * dp_1 + (holes + p_1) * fill_p))
        return occupation, rate_n, rate_p, (fill_n, fill_p), slope_n, slope_p

    def evaluate(self, core, n, p, terms, time=None, slopes=True):
        """(charge, U_n, U_p, charge slopes, U_n slopes, U_p slopes) per cell of `cells`: the scaled charge and capture
        densities per control volume and their (d / dn, d / dp) for scaled densities; complex c, h: the small signal."""
        occupation, rate_n, rate_p, fill, slope_n, slope_p = self.captures(core, n, p, terms, time, slopes)
        weight, scale = self.weight, core.scale
        values = (self.sum(self._charge(core, occupation)), self.sum(weight * rate_n) / scale,
                  self.sum(weight * rate_p) / scale)
        if not slopes:
            return (*values, None, None, None)
        filled = weight * self.density
        return (*values, tuple(-self.sum(filled * part) for part in fill),
                tuple(self.sum(weight * part) for part in slope_n), tuple(self.sum(weight * part) for part in slope_p))


class SurfaceStates:
    """The surface features of `core` at its current inputs: fixed_charge (scaled charge density per control volume or
    None), recombination and traps (their entries or None)."""

    def __init__(self, core, features):
        self.features = features
        fixed = np.zeros(core.n_cells)
        recombination, traps = [], []
        for index, feature in enumerate(features):
            site, other, area, share = core._surface_facets(feature.mask, feature.outer)
            held = core.contact_cells | core.gate_cells
            keep = ~held[site] & (area > 0.0)
            keep[other >= 0] &= ~core.gate_cells[other[other >= 0]]
            site, other, area, share = (values[keep] for values in (site, other, area, share))
            if not site.size:
                raise ValueError(
                    f"{core.label()}: {feature.kind} '{feature.name}' finds no surface: select semiconductor cells next "
                    'to an insulator (n_intrinsic 0), or switch on outer_faces for the outer boundary of the model '
                    '(faces of contacts, gates and mirror planes do not count)')
            values = feature.values
            if feature.kind == FIXED_CHARGE:
                charge = float(values['density']) * area
                fixed += np.bincount(site, charge * share, core.n_cells)
                inside = other >= 0
                fixed += np.bincount(other[inside], (charge * (1.0 - share))[inside], core.n_cells)
                continue
            total = np.bincount(site, area, core.n_cells)
            sites = np.flatnonzero(total)
            areas = total[sites]
            if feature.kind == SURFACE_RECOMBINATION:
                recombination.append([sites, areas] + [np.full(sites.size, float(values[name])) for name in
                                                       ('level', 'velocity_n', 'velocity_p')]
                                     + [np.full(sites.size, index)])
            else:
                levels, density, donor = trap_levels(values, core.vt)
                factors = depth_factors(values)
                capture = np.repeat(factors, levels.size)
                levels, density, donor = (np.tile(array, factors.size)
                                          for array in (levels, density / factors.size, donor))
                count = levels.size
                traps.append([np.repeat(sites, count), np.repeat(areas, count), np.tile(levels, sites.size),
                              np.tile(density, sites.size), np.tile(capture * float(values['capture_n']), sites.size),
                              np.tile(capture * float(values['capture_p']), sites.size), np.tile(donor, sites.size),
                              np.full(count * sites.size, index)])
        self.fixed_charge = fixed / (core.scale * core.cell_area) if np.any(fixed) else None
        self.recombination = _Recombination(core, *map(np.concatenate, zip(*recombination))) if recombination else None
        self.traps = InterfaceTraps(core, *map(np.concatenate, zip(*traps))) if traps else None

    def add_recombination(self, core, n, p, terms, rate, slope_n, slope_p) -> None:
        """Add the surface recombination per control volume to _recombination's (R / C_s, dR/dn, dR/dp) in place."""
        entries = self.recombination
        if entries is None:
            return
        cells, weight = entries.cells, entries.weight
        surface, surface_n, surface_p = entries.rates(core, n, p, terms)
        rate[cells] += entries.sum(weight * surface) / core.scale
        slope_n[cells] += entries.sum(weight * surface_n)
        slope_p[cells] += entries.sum(weight * surface_p)

    def totals(self, core, n, p, terms) -> dict:
        """{feature name: values} of the state (drawn part): (recombining pairs per second,) of a surface_recombination,
        (trapped charge in elementary charges, electrons captured per second) of an interface_traps [per m of depth in
        2D]."""
        totals = {}
        count = len(self.features)
        entries = self.recombination
        if entries is not None:
            pairs = np.bincount(entries.owner, entries.rates(core, n, p, terms)[0] * entries.weight
                                * core.cell_area[entries.sites], count)
        traps = self.traps
        if traps is not None:
            occupation, captured, _, _, _, _ = traps.captures(core, n, p, terms, core.state_trap_time, slopes=False)
            volume = core.cell_area[traps.sites]
            charge = np.bincount(traps.owner, traps._charge(core, occupation) * volume * core.scale, count)
            captures = np.bincount(traps.owner, captured * traps.weight * volume, count)
        for index, feature in enumerate(self.features):
            if feature.kind == SURFACE_RECOMBINATION:
                totals[feature.name] = (float(pairs[index]),)
            elif feature.kind == INTERFACE_TRAPS:
                totals[feature.name] = (float(charge[index]), float(captures[index]))
        return totals
