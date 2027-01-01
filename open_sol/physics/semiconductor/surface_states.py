"""Surfaces and traps of a drift-diffusion problem (host numpy float64): fixed interface charge, surface recombination
and interface traps with their own occupation, on the sites next to an insulator or the outer boundary, and bulk traps in
the control volumes of selected semiconductors (bulk_traps). SurfaceStates is rebuilt by every DriftDiffusionCore
set_inputs from the features (SurfaceFeature) and the facets / volumes of the mesh."""
# Facets: (site, other, area, share) per piece of surface (DriftDiffusionCore._surface_facets): `site` holds the
# carriers of the surface; tensor meshes: the interface lies on the face between the semiconductor cell `site` and the
# insulator cell `other`, and a sheet charge sigma there gives share x sigma A to `site` and the rest to `other`, share =
# C_site / (C_site + C_other) of the two half-cell capacitances (the interface potential eliminated: exact); outer
# faces and triangles / tetrahedra (nodes on the interface): share 1. Held sites carry no surface: what a contact or
# gate holds stays exact face sums.
# Surface recombination per area: U = (n p - n_i^2 gamma) / ((n + n_1) / S_p + (p + p_1) / S_n), n_1 = n_i e^(E_t / kT),
# p_1 = n_i e^(-E_t / kT), E_t from the intrinsic level.
# Traps of density N (per area at an interface, per volume in the bulk) and energy level, one filled state f: electron
# capture U_n = N (a (1 - f) - b f), hole capture U_p = N (e f - d (1 - f)), with the rates per trap [1/s]
#   a = c_n n,   b = c_n n_1 g_n E_n + o_n,   e = c_p p,   d = c_p p_1 g_p E_p + o_p
# (g: Fermi-Dirac degeneracy factors: detailed balance; bulk traps only: E the field-assisted emission of bulk_traps, o
# photo-ionisation rate), N df/dt = U_n - U_p. With df/dt = c f + h (a time step's stage; c = h = 0: steady state; c =
# j omega, h = -j omega f_0: the small signal about f_0) and T = c + a + b + e + d
#   f = (a + d - h) / T,   U_n = N (X + a (c + h) + b h) / T,   U_p = N (X - e h - d (c + h)) / T,   X = a e - b d
# (X from n p - n_1 p_1): no difference of large captures near equilibrium, U_n = U_p exactly in steady state. The
# occupation is eliminated: n and p of the own site are the only unknowns it adds terms for (with field-assisted emission
# also the potentials that make the field of the site). Charge: donor +q N (1 - f), acceptor -q N f.
# Traps in the depth of the insulator (values depth D, attenuation_length lambda): the density spread evenly over 0 ..
# D, the captures of both carriers x exp(-z / lambda) (tunnelling through the insulator), as more entries at the
# midpoints of equal slices: the rates of neighbours differ by a factor e^(D / (slices lambda)) <= e^1.2, for which the
# sum of their Lorentzians follows 1 / f to 0.1 %. Their charge counts at the interface (D << insulator thickness).
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE
from .bulk_traps import (BULK_TRAPS, CONDUCTION_BAND, INTRINSIC_LEVEL, SHOWN_FEATURES, SINGLE_LEVEL, UNIFORM,
                         distribution_levels, lowering_exponent, release_slope)

FIXED_CHARGE, SURFACE_RECOMBINATION, INTERFACE_TRAPS = 'interface_charge', 'surface_recombination', 'interface_traps'
SURFACE_KINDS = (FIXED_CHARGE, SURFACE_RECOMBINATION, INTERFACE_TRAPS, BULK_TRAPS)
ACCEPTOR, DONOR, AMPHOTERIC = 'acceptor', 'donor', 'amphoteric'
TRAP_KINDS = (INTERFACE_TRAPS, BULK_TRAPS)
TRAP_TYPES = (ACCEPTOR, DONOR, AMPHOTERIC)
TRAP_DISTRIBUTIONS = (SINGLE_LEVEL, UNIFORM)
_DEPTH_SPACING = 1.2   # largest step of z / lambda between the depth slices of insulator traps
_LEVEL_SPACING = 1.5   # largest energy step [kT] of a trap band: the midpoint sum over f(E) is then exact to ~1e-4


@dataclass
class SurfaceFeature:
    """One surface or trap feature: kind (SURFACE_KINDS), feature name, flat bool mask (cells / mesh elements), whether the
    outer boundary of the model belongs to its surface, and its values: density [1/m^2] (signed for a fixed charge);
    velocity_n / _p [m/s] and level [eV]; the traps' distribution, density or density_per_energy [1/(eV m^2)], level or
    lower / upper / neutral_level [eV from the intrinsic level], trap_type, capture_n / _p [m^3/s] and, for traps in the
    insulator, depth and attenuation_length [m]. bulk_traps: density [1/m^3], distribution with level, width, lower,
    upper [eV from level_reference], trap_type, capture_n / _p, filling (initial share of filled traps, None:
    equilibrium), photon_rate_n / _p (None: dark; emission [1/s] per trap in full light: sigma x photon flux, per cell /
    element of the mask's array), release_permittivity (None: no field-assisted emission). light: the present factor of
    the photon rates (the next solve ramps to it)."""
    kind: str
    name: str
    mask: np.ndarray
    outer: bool
    values: dict
    light: float = 1.0

    @property
    def illuminated(self) -> bool:
        return self.values.get('photon_rate_n') is not None or self.values.get('photon_rate_p') is not None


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


def bulk_exponents(core, feature, sites) -> tuple:
    """((sites, levels) (E_t - E_i) / kT, share per level) of a bulk_traps feature on `sites`: n_1 = n_i exp(that). A
    level below the conduction band (above the valence band) is measured from N_c (N_v) of each site; a distribution is
    cut at the band edges, a mean level outside the gap is refused."""
    values, statistics = feature.values, core.statistics
    levels, shares = distribution_levels(values, core.vt)
    thermal = (core.vt if statistics.tau is None else core.vt * statistics.tau[sites])
    reference = values['level_reference']
    n_i = core.n_intrinsic[sites]
    with np.errstate(divide='ignore'):
        upper = np.log(core.bands['dos_n'][sites]) - np.log(n_i)   # of the band edges; 0 where the models have no N_c, N_v
        lower = np.log(n_i) - np.log(core.bands['dos_p'][sites])
    known = core.absolute_bands or core.models.needs_densities_of_states
    scaled = np.divide.outer(levels, np.broadcast_to(thermal, sites.shape)).T
    if reference == INTRINSIC_LEVEL:
        exponents = scaled
    elif not known:
        raise RuntimeError(f"{core.label()}: bulk_traps '{feature.name}' measures its level from a band edge: the core "
                           'needs absolute_bands before set_inputs')
    else:
        exponents = (upper[:, None] - scaled if reference == CONDUCTION_BAND else lower[:, None] + scaled)
    if known:
        middle = exponents @ shares
        if np.any((middle > upper) | (middle < lower)):
            raise ValueError(f"{core.label()}: bulk_traps '{feature.name}': the trap level lies outside the band gap "
                             'of its material (gap from N_c, N_v and n_i: '
                             f'{float(np.min((upper - lower) * thermal)):.4g} eV)')
        exponents = np.clip(exponents, lower[:, None], upper[:, None])
    return exponents, shares


class _Entries:
    """Flat list of (site, weight = area (volume) / control volume [1/m; 1], n_1, p_1) entries, sorted by site; exponent
    = (E_t - E_i) / kT."""

    def __init__(self, core, sites, areas, exponents):
        self.order = order = np.argsort(sites, kind='stable')
        self.sites, area, self.exponent = sites[order], areas[order], exponents[order]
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

    def __init__(self, core, sites, areas, exponents, velocity_n, velocity_p, owner):
        super().__init__(core, sites, areas, exponents)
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


@dataclass
class _Exchange:
    """Rates per trap [1/s] of every entry (header): capture a (electrons), e (holes), emission b, d; X = a e - b d; their
    own-carrier slopes (physical densities; a' = c_n, e' = c_p) and with field-assisted emission d / d field."""
    capture_n: np.ndarray    # a
    emission_n: np.ndarray   # b
    capture_p: np.ndarray    # e
    emission_p: np.ndarray   # d
    excess: np.ndarray       # X
    emission_n_dn: object    # db / dn
    emission_p_dp: object    # dd / dp
    emission_n_field: object = None
    emission_p_field: object = None

    def sum(self):
        return self.capture_n + self.emission_n + self.capture_p + self.emission_p

    def occupation(self, c, h):
        """f of df/dt = c f + h."""
        return (self.capture_n + self.emission_p - h) / (c + self.sum())


class Traps(_Entries):
    """The trap entries, one per (site, level): density N [1/m^2; 1/m^3 in the bulk], capture coefficients c_n, c_p
    [m^3/s], donor flag, and for bulk traps the photo-ionisation rates [1/s] in full light, the given initial filling
    (nan: none) and the slope of the field-assisted release [(V/m)^-1/2] (0: none). evaluate() gives the terms of the
    coupled system."""

    def __init__(self, core, sites, areas, exponents, density, capture_n, capture_p, donor, owner, photon_rate_n,
                 photon_rate_p, filling, release):
        super().__init__(core, sites, areas, exponents)
        order = self.order
        self.density, self.donor, self.owner = density[order], donor[order], owner[order]
        self.capture_n, self.capture_p = capture_n[order], capture_p[order]
        # x = (E_F - E_t) / kT at Fermi level 0 and potential u: u / tau + this (carrier_models header)
        statistics, sites = core.statistics, self.sites
        self._level_offset = (statistics.band_n[sites] + statistics.log_dos_n[sites]
                              - np.log(core.n_intrinsic[sites] / core.scale) - self.exponent)
        self._tau = 1.0 if statistics.tau is None else statistics.tau[sites]
        light = (photon_rate_n[order], photon_rate_p[order])
        self.photon_rates = light if np.any(light[0] > 0.0) or np.any(light[1] > 0.0) else None
        self.filling = filling[order]
        self._given = np.isfinite(self.filling)
        self.release = self._field = None
        if np.any(release > 0.0):   # the lowering ends where the emitted density reaches N_c / N_v: the band edge
            edge = np.where(self.donor, np.log(core.bands['dos_n'][sites]) - np.log(self.n_1),
                            np.log(core.bands['dos_p'][sites]) - np.log(self.p_1))
            self.release = release[order], np.maximum(edge, 0.0)
            self._field = core.site_field_faces(np.unique(sites[release[order] > 0.0]))

    def _charge(self, core, occupation):
        """Scaled charge density per entry of the occupations."""
        return self.weight * self.density / core.scale * np.where(self.donor, 1.0 - occupation, -occupation)

    def equilibrium_charge(self, core, u):
        """(cells, charge, d charge / du) of the traps at Fermi level 0 (scaled, per control volume)."""
        argument = np.clip(u[self.sites] / self._tau + self._level_offset, -700.0, 700.0)
        occupation = 1.0 / (1.0 + np.exp(-argument))
        slope = -self.weight * self.density / core.scale * occupation / (1.0 + np.exp(argument)) / self._tau
        if core.hold_trap_filling:
            occupation, slope = np.where(self._given, self.filling, occupation), np.where(self._given, 0.0, slope)
        return self.cells, self.sum(self._charge(core, occupation)), self.sum(slope)

    def exchange(self, core, u, n, p, terms, slopes=False) -> _Exchange:
        """The rates per trap of scaled u, n, p (slopes: with the field derivatives)."""
        electrons, holes, n_1, p_1, dn_1, dp_1 = self.carriers(core, n, p, terms)
        c_n, c_p = self.capture_n, self.capture_p
        emission_n, emission_p = c_n * n_1, c_p * p_1
        if self.photon_rates is None and self.release is None:
            return _Exchange(c_n * electrons, emission_n, c_p * holes, emission_p,
                             c_n * c_p * (electrons * holes - n_1 * p_1), c_n * dn_1, c_p * dp_1)
        added_n = added_p = 0.0
        slope_n, slope_p, field_n, field_p = c_n * dn_1, c_p * dp_1, None, None
        if self.release is not None:
            strength, edge = self.release
            _, magnitude = core.site_field(self._field, u)
            field = np.zeros(core.n_cells)
            field[self._field[0]] = magnitude
            exponent, per_field = lowering_exponent(field[self.sites], strength)
            per_field = np.where(exponent < edge, per_field, 0.0)
            exponent = np.minimum(exponent, edge)
            gain, factor = np.expm1(exponent), np.exp(exponent)
            added_n, added_p = np.where(self.donor, emission_n * gain, 0.0), np.where(self.donor, 0.0, emission_p * gain)
            slope_n = slope_n * np.where(self.donor, factor, 1.0)
            slope_p = slope_p * np.where(self.donor, 1.0, factor)
            if slopes:
                field_n = np.where(self.donor, emission_n * factor * per_field, 0.0)
                field_p = np.where(self.donor, 0.0, emission_p * factor * per_field)
        if self.photon_rates is not None and core.trap_light is not None:
            light = core.trap_light[self.owner]
            added_n, added_p = added_n + self.photon_rates[0] * light, added_p + self.photon_rates[1] * light
        # X = c_n c_p (n p - n_1 p_1) - (b d - c_n n_1 c_p p_1): the added emission apart
        excess = (c_n * c_p * (electrons * holes - n_1 * p_1)
                  - (added_n * (emission_p + added_p) + emission_n * added_p))
        return _Exchange(c_n * electrons, emission_n + added_n, c_p * holes, emission_p + added_p, excess, slope_n,
                         slope_p, field_n, field_p)

    def rate(self, core, u, n, p, terms, occupation):
        """df/dt [1/s] per entry of the occupations f (no stage: free to follow the carriers)."""
        rates = self.exchange(core, u, n, p, terms)
        return rates.capture_n + rates.emission_p - occupation * rates.sum()

    def occupation(self, core, u, n, p, terms, time=None):
        """f per entry: steady, or of the stage `time` = (c, h); the given filling while core.hold_trap_filling."""
        occupation = self.exchange(core, u, n, p, terms).occupation(*((0.0, 0.0) if time is None else time))
        return np.where(self._given, self.filling, occupation) if core.hold_trap_filling else occupation

    def captures(self, core, u, n, p, terms, time=None, slopes=True):
        """(f, U_n, U_p, df, dU_n, dU_p) per entry (header; [1/(m^2 s)], [1/(m^3 s)] in the bulk), the last three each
        (d / dn, d / dp, d / d field or None) for physical densities and the field of the site; None without slopes."""
        c, h = (0.0, 0.0) if time is None else time
        rates, density = self.exchange(core, u, n, p, terms, slopes), self.density
        a, b, e, d = rates.capture_n, rates.emission_n, rates.capture_p, rates.emission_p
        total = c + rates.sum()
        occupation = rates.occupation(c, h)
        rate_n = density * (rates.excess + a * (c + h) + b * h) / total
        rate_p = density * (rates.excess - e * h - d * (c + h)) / total
        held = self._given if core.hold_trap_filling else None
        if held is not None:
            occupation = np.where(held, self.filling, occupation)
            rate_n, rate_p, density = (np.where(held, 0.0, values) for values in (rate_n, rate_p, density))
        if not slopes:
            return occupation, rate_n, rate_p, None, None, None
        empty = (c + h + b + e) / total   # 1 - f without the cancellation
        drift_n = self.capture_n * empty - rates.emission_n_dn * occupation    # d(a (1 - f) - b f) / dn at fixed f
        drift_p = self.capture_p * occupation - rates.emission_p_dp * empty    # d(e f - d (1 - f)) / dp at fixed f
        fill = [drift_n / total, -drift_p / total, None]
        slope_n = [density * (drift_n - (a + b) * fill[0]), -density * (a + b) * fill[1], None]
        slope_p = [density * (e + d) * fill[0], density * (drift_p + (e + d) * fill[1]), None]
        if rates.emission_n_field is not None:
            loss, gain = rates.emission_n_field * occupation, rates.emission_p_field * empty
            fill[2] = (gain - loss) / total
            slope_n[2] = -density * (loss + (a + b) * fill[2])
            slope_p[2] = -density * (gain - (e + d) * fill[2])
        if held is not None:
            fill = [None if part is None else np.where(held, 0.0, part) for part in fill]
        return occupation, rate_n, rate_p, fill, slope_n, slope_p

    def evaluate(self, core, u, n, p, terms, time=None, slopes=True):
        """(charge, U_n, U_p, charge slopes, U_n slopes, U_p slopes) per cell of `cells`: the scaled charge and capture
        densities per control volume and their (d / dn, d / dp) for scaled densities, d / d field [V/m] (None without
        field-assisted emission); complex c, h: the small signal."""
        occupation, rate_n, rate_p, fill, slope_n, slope_p = self.captures(core, u, n, p, terms, time, slopes)
        weight, scale = self.weight, core.scale
        values = (self.sum(self._charge(core, occupation)), self.sum(weight * rate_n) / scale,
                  self.sum(weight * rate_p) / scale)
        if not slopes:
            return (*values, None, None, None)
        filled = weight * self.density
        sums = [[None if part is None else self.sum(factor * part) for part in parts]
                for factor, parts in ((-filled, fill), (weight, slope_n), (weight, slope_p))]
        for parts in sums:
            if parts[2] is not None:
                parts[2] /= scale
        return (*values, *sums)

    def face_slopes(self, core, u, per_field):
        """Per face (c_lo, c_hi) arrays of d value_site / du_hi for its lower / upper site, of each of the values whose
        d / d field per cell of `cells` are given."""
        full = np.zeros((len(per_field), core.n_cells))
        full[:, self.cells] = per_field
        return core.site_field_slopes(self._field, u, full[:, self._field[0]])


class SurfaceStates:
    """The surface and trap features of `core` at its current inputs: fixed_charge (scaled charge density per control
    volume or None), recombination and traps (their entries or None; interface and bulk traps together)."""

    def __init__(self, core, features):
        self.features = features
        fixed = np.zeros(core.n_cells)
        recombination, traps = [], []
        for index, feature in enumerate(features):
            if feature.kind == BULK_TRAPS:
                traps.append(self._bulk_entries(core, feature, index))
                continue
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
            thermal = core.vt if core.statistics.tau is None else core.vt * core.statistics.tau[sites]
            if feature.kind == SURFACE_RECOMBINATION:
                recombination.append([sites, areas, np.full(sites.size, float(values['level'])) / thermal]
                                     + [np.full(sites.size, float(values[name]))
                                        for name in ('velocity_n', 'velocity_p')] + [np.full(sites.size, index)])
            else:
                levels, density, donor = trap_levels(values, core.vt)
                factors = depth_factors(values)
                capture = np.repeat(factors, levels.size)
                levels, density, donor = (np.tile(array, factors.size)
                                          for array in (levels, density / factors.size, donor))
                exponents = np.multiply.outer(np.broadcast_to(1.0 / thermal, sites.shape), levels)
                traps.append(_trap_entries(sites, areas, exponents, density, capture * float(values['capture_n']),
                                           capture * float(values['capture_p']), donor, index))
        self.fixed_charge = fixed / (core.scale * core.cell_area) if np.any(fixed) else None
        self.recombination = _Recombination(core, *map(np.concatenate, zip(*recombination))) if recombination else None
        self.traps = Traps(core, *map(np.concatenate, zip(*traps))) if traps else None

    @staticmethod
    def _bulk_entries(core, feature, index):
        """_trap_entries of a bulk_traps feature: every free site of its semiconductor, weight = the share of the control
        volume that it fills."""
        values = feature.values
        volumes = core._feature_volumes(feature.mask)
        sites = np.flatnonzero((volumes > 0.0) & core.semiconductor & ~core.contact_cells & ~core.gate_cells)
        if not sites.size:
            raise ValueError(f"{core.label()}: bulk_traps '{feature.name}' selects no free semiconductor cell (n_intrinsic "
                             '> 0, no contact): an insulating material needs a small n_intrinsic to hold traps')
        exponents, shares = bulk_exponents(core, feature, sites)
        count = shares.size
        photons = [np.zeros(sites.size) if rate is None else core._feature_volumes(feature.mask, rate)[sites]
                   / volumes[sites] for rate in (values.get('photon_rate_n'), values.get('photon_rate_p'))]
        release = np.zeros(sites.size)
        if values.get('release_permittivity') is not None:
            if not core.supports_field_generation:
                raise ValueError(f"{core.label()}: bulk_traps '{feature.name}': field-assisted release runs on tensor "
                                 'meshes only (the field of a site is the mean of its faces)')
            if not (core.absolute_bands or core.models.needs_densities_of_states):
                raise RuntimeError(f"{core.label()}: field-assisted release needs absolute_bands before set_inputs")
            release = release_slope(values['release_permittivity']) / (
                core.vt if core.statistics.tau is None else core.vt * core.statistics.tau[sites]) + release
        filling = values.get('filling')
        return _trap_entries(sites, volumes[sites], exponents, shares * float(values['density']),
                             np.full(count, float(values['capture_n'])), np.full(count, float(values['capture_p'])),
                             np.full(count, values['trap_type'] == DONOR), index, *photons,
                             math.nan if filling is None else float(filling), release)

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

    def totals(self, core, u, n, p, terms) -> dict:
        """{feature name: values} of the state (drawn part): (recombining pairs per second,) of a surface_recombination,
        (trapped charge in elementary charges, electrons captured per second) of interface_traps and bulk_traps [per m of
        depth in 2D]."""
        totals = {}
        count = len(self.features)
        entries = self.recombination
        if entries is not None:
            pairs = np.bincount(entries.owner, entries.rates(core, n, p, terms)[0] * entries.weight
                                * core.cell_area[entries.sites], count)
        traps = self.traps
        if traps is not None:
            occupation, captured, _, _, _, _ = traps.captures(core, u, n, p, terms, core.state_trap_time, slopes=False)
            volume = core.cell_area[traps.sites]
            charge = np.bincount(traps.owner, traps._charge(core, occupation) * volume * core.scale, count)
            captures = np.bincount(traps.owner, captured * traps.weight * volume, count)
        for index, feature in enumerate(self.features):
            if feature.kind == SURFACE_RECOMBINATION:
                totals[feature.name] = (float(pairs[index]),)
            elif feature.kind in TRAP_KINDS:
                totals[feature.name] = (float(charge[index]), float(captures[index]))
        return totals

    def bulk_charges(self, core, occupation) -> list:
        """[(feature, its entries, charge [C/m^3] per site)] of every bulk_traps feature, per volume of its selected
        semiconductor (element meshes: a node on the edge of the selection holds the share of Traps.weight)."""
        traps, charges = self.traps, []
        for index, feature in enumerate(self.features):
            if feature.kind == BULK_TRAPS:
                own = np.flatnonzero(traps.owner == index)
                filled = occupation[own]
                charge = ELEMENTARY_CHARGE * traps.density[own] * np.where(traps.donor[own], 1.0 - filled, -filled)
                charges.append((feature, own, np.bincount(traps.sites[own], charge, core.n_cells)))
        return charges

    def bulk_fields(self, core, occupation) -> dict:
        """{field: per site} of the bulk traps for the occupation per entry (bulk_traps.trap_field_names): the trapped
        charge [C/m^3] in the selected semiconductor and, of each of the first bulk_traps features, its own charge and
        the filled share of its traps (0 elsewhere)."""
        fields, parts = {}, []
        traps = self.traps
        for _, own, charge in self.bulk_charges(core, occupation):
            sites, density = traps.sites[own], traps.density[own]
            total = np.bincount(sites, density, core.n_cells)
            parts.append((charge, np.bincount(sites, density * occupation[own], core.n_cells)
                          / np.where(total > 0.0, total, 1.0)))
        fields['trapped_charge'] = sum(charge for charge, _ in parts)
        for number, (charge, filled) in enumerate(parts[:SHOWN_FEATURES], start=1):
            fields[f'trapped_charge_{number}'], fields[f'trap_filling_{number}'] = charge, filled
        return fields


def _trap_entries(sites, areas, exponents, density, capture_n, capture_p, donor, owner, photon_rate_n=None,
                  photon_rate_p=None, filling=math.nan, release=None) -> list:
    """The arrays of Traps for (sites, levels) exponents: densities, capture coefficients and donor flags per level,
    photon rates and release slopes per site (None: 0)."""
    count, zeros = exponents.shape[1], np.zeros(sites.size)
    per_site = [np.repeat(zeros if values is None else values, count)
                for values in (photon_rate_n, photon_rate_p, release)]
    return [np.repeat(sites, count), np.repeat(areas, count), exponents.ravel(),
            *(np.tile(values, sites.size) for values in (density, capture_n, capture_p, donor)),
            np.full(exponents.size, owner), per_site[0], per_site[1], np.full(exponents.size, float(filling)),
            per_site[2]]
