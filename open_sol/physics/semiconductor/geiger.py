"""Geiger mode of a single-photon avalanche diode on a converged drift-diffusion state (host numpy float64): the
probability that one electron, one hole or one pair starts a lasting avalanche, the dark counts and the detected light,
the ionisation integral and the breakdown voltage. The state holds no avalanche: this module alone reads the ionisation
coefficients (GeigerMode; attribute `geiger` of DriftDiffusionCore, evaluated at the end of its solve)."""
# Local model (McIntyre): a carrier ionises alpha_n(|E|) (electrons) or alpha_p(|E|) (holes) times per metre along the
# field, whatever its history (no dead space). P_n, P_p = probability that one electron / hole starts an avalanche that
# never dies out; a pair: S = P_n + P_p - P_n P_p. In a junction with the electrons drifting towards +x
#     dP_n / dx = - (1 - P_n) alpha_n S,   dP_p / dx = (1 - P_p) alpha_p S,   P_n = 0 and P_p = 0 where each one leaves.
# Here the same balance with diffusion and recombination: the backward equation of the Scharfetter-Gummel fluxes. One
# electron at site i hops to the neighbour j with the rate the flux scheme gives it (h_ij = coefficient x Bernoulli
# function, per unit density), is lost with the rate per electron r_n of every recombination term, and ionises:
#     sum_j h_ij (P_j - P_i) - r_n,i P_i + gain = 0,   gain of a face = 1/2 a_f |h_ij - h_ji| (Q_i + Q_j),
# in the row of the upstream site, Q = (1 - P_n) S for electrons, (1 - P_p) S for holes, a_f = alpha(|E|) d |E_f| / |E|
# the ionisations along the face step d (E_f the field along the face: summed over the faces of a site this is alpha x
# the drift path in any direction). The trapezoidal Q makes the drift part second order in alpha d. A carrier that
# reaches a contact is gone: P = 0 there, and its last step counts the Q of the upstream end alone. Carriers of the
# neutral layers count with their chance to diffuse to the junction.
# P = 0 always solves this; above breakdown the physical solution is the largest one <= 1. The extinction probabilities
# 1 - P are those of a branching process: Newton from P = 1 falls to that solution monotonically.
#
# Ionisation integral K: the pairs made directly by the electron and the hole of one pair, as the largest eigenvalue of
# the linearised balance (Q -> P_n + P_p): both coefficients divided by K give a diode exactly at breakdown. K = 1 is
# the condition int alpha_n exp(-int (alpha_n - alpha_p)) dx = 1; for alpha_n = alpha_p K is int alpha dx. Below, K is
# no multiplication factor (1 - 1 / M only for alpha_n = alpha_p). Breakdown voltage: K along the voltage ramp of the
# solve, ln K interpolated to 0.
#
# Rates: dark counts = sum over the sites of the pair generation [1/s] x S. The generation is the generation half of
# each recombination term K (n p - n_1 p_1), the loss rates its other half (K p per electron, K n per hole): in a
# depleted layer n_i / (tau_n + tau_p), in a neutral one n_i^2 / (N tau), whose minority carriers reach the junction as
# the diffusion current. Detected light = sum of the given generation x S; over the absorbed pairs: detection
# probability.
# Not included: afterpulsing and crosstalk, dead time, the quenching circuit and the space charge of the avalanche, dead
# space, and the time of the count: timing jitter is mostly the build-up and spread of the avalanche current up to the
# threshold of the electronics, which the transit times of single carriers do not give. Refused: impact_ionization (it
# has no steady state above breakdown), light_emission, non-local tunnelling (its pairs start at two places),
# hall_effect (fluxes between more than two sites), schottky_contact (overridable). Dark counts are pairs generated in
# the semiconductor: carriers that a contact supplies are not in them. For an ohmic contact that is the minority
# diffusion current of a neutral layer thinner than its diffusion length, q D n_i^2 / (N w), small beside the
# generation of a wide-gap depleted layer; for a Schottky contact the emission over its barrier, often the largest part.
import math

import numpy as np

from .carrier_models import impact_coefficients, ionization_rate
from .drift_diffusion import _HI, _LO, _SITE, TRIGGER_FIELDS, sg_bernoulli

_LAYOUT = tuple((side, row, other, column) for row in (0, 1) for side, other in ((_LO, _HI), (_HI, _LO))
                for column in (0, 1)) + tuple((_SITE, row, _SITE, column) for row in (0, 1) for column in (0, 1))
ORIGINS = ('thermal', 'surface', 'tunneling')
_NEWTON_LIMIT, _NEWTON_TOLERANCE = 100, 1e-10
_ARNOLDI_LIMIT, _ARNOLDI_TOLERANCE = 80, 1e-9
SCHOTTKY_CONSEQUENCE = ('the dark count rate leaves out the avalanches of the carriers that the metal emits over its '
                        'barrier, often most of them; the probabilities, the detected light and the breakdown voltage '
                        'stay right')


class GeigerReport:
    """Of one state (drawn part): ionization_integral K; probability (2, sites) P_n, P_p; pair (sites,) S; dark {origin:
    counts per second}, light and absorbed [1/s] (planar 2D: per metre of depth)."""

    def __init__(self, ionization_integral, probability, dark, light):
        self.ionization_integral, self.probability = ionization_integral, probability
        self.pair = _pair(*probability)
        self.dark = {origin: float(np.sum(rate * self.pair)) for origin, rate in dark.items()}
        self.light, self.absorbed = float(np.sum(light * self.pair)), float(np.sum(light))

    def fields(self) -> dict:
        """{TRIGGER_FIELDS name: per site}."""
        return dict(zip(TRIGGER_FIELDS, (*self.probability, self.pair)))


class GeigerMode:
    """The geiger_mode feature on `core`: mask (flat, cells or mesh elements) where carriers ionise, impact_ionization
    model and coefficients, terminal (name of a contact or gate) whose voltage names the breakdown, None: not sought
    (else every solve ramps from zero voltage)."""

    def __init__(self, mask, model, coefficients, terminal=None):
        self.mask, self.model, self.coefficients = np.array(mask, dtype=bool), model, coefficients
        self.terminal, self._index = terminal, None
        self.records = []   # (terminal voltage, K) along the ramp of the last solve
        self.report = None

    def start(self, core) -> None:
        """Before a solve."""
        if core.impact_features:
            raise ValueError(f'{core.label()}: geiger_mode needs a state without avalanche current: remove '
                             'impact_ionization (geiger_mode has its own coefficients)')
        if core.light is not None or core._nonlocal is not None or core._hall is not None:
            raise ValueError(f'{core.label()}: geiger_mode does not work with light_emission, '
                             'nonlocal_band_to_band_tunneling or hall_effect')
        if any(feature.illuminated or feature.values.get('release_permittivity') is not None
               for feature in core.bulk_trap_features):
            raise ValueError(f'{core.label()}: geiger_mode counts the thermal emission of bulk_traps only: switch off '
                             'their photo-ionisation and field-assisted release')
        if core.schottky_contacts:
            core.model_check.refuse(f'{core.label()}: geiger_mode does not count the emission of a schottky_contact',
                                    SCHOTTKY_CONSEQUENCE, key='geiger schottky')
        if self.terminal is not None and core.circuit_drive is not None:
            raise ValueError(f'{core.label()}: geiger_mode finds no breakdown voltage with an external circuit (the '
                             'voltage ramp follows its sources): leave its terminal empty')
        self.report, self.records = None, []
        if self.terminal is not None:
            names = core.contact_names + core.gate_names
            if self.terminal not in names:
                raise ValueError(f"{core.label()}: geiger_mode needs a contact or gate as terminal, got "
                                 f"'{self.terminal}' (there are: {', '.join(names)})")
            self._index = names.index(self.terminal)
            core.forget_converged_state()

    def watch(self, core, state, voltages) -> None:
        """A converged state of the voltage ramp."""
        if self.terminal is not None:
            factor_bytes = core.host_factor_bytes
            self.records.append((float(voltages[self._index]), _Balance(core, state, self).ionization_integral()))
            core.host_factor_bytes = factor_bytes   # reported: the Newton factor

    def finish(self, core) -> None:
        """The report of the solved state."""
        balance, factor_bytes = _Balance(core, core._state, self), core.host_factor_bytes
        try:
            integral = balance.ionization_integral()
            probability = balance.trigger_probabilities() if integral > 1.0 else np.zeros((2, core.n_cells))
        finally:
            core.release_kept_factors(2 * core.n_cells)
            core.host_factor_bytes = factor_bytes
        if self.terminal is not None and integral >= 1.0 and math.isnan(crossing_voltage(self.records)):
            raise ValueError(f'{core.label()}: the breakdown voltage of geiger_mode lies within the first voltage step '
                             f'({len(self.records)} step(s)): set a smaller max_bias_step')
        self.report = GeigerReport(integral, probability, balance.dark, balance.light)

    def breakdown_voltage(self) -> float:
        """Terminal voltage where K = 1 on the ramp of the last solve (nan: not reached or not sought)."""
        return crossing_voltage(self.records)


def crossing_voltage(records) -> float:
    """Voltage of K = 1 between the first two records around it: V as a function of ln K through them and the record
    before (quadratic; two records: linear)."""
    points = [(voltage, math.log(value)) for voltage, value in records if value > 0.0]
    for index in range(1, len(points)):
        if points[index - 1][1] < 0.0 <= points[index][1]:
            break
    else:
        return math.nan
    chosen = points[max(index - 2, 0):index + 1]
    if any(high[1] <= low[1] for low, high in zip(chosen, chosen[1:])):
        chosen = points[index - 1:index + 1]
    total = 0.0
    for own, (voltage, level) in enumerate(chosen):
        others = [other for position, (_, other) in enumerate(chosen) if position != own]
        total += voltage * math.prod(-other / (level - other) for other in others)
    return total


def _pair(electron, hole):
    return electron + hole - electron * hole


class _Balance:
    """The balance of the header at the converged scaled `state`: hop rates [m^3/s] per carrier, gains per face, losses
    and generation per site."""

    def __init__(self, core, state, mode):
        self.core = core
        u, n, p = state[:, 0], state[:, 1], state[:, 2]
        terms = core._carrier_terms(n, p)
        self.free = ~core.pinned[:, 1:3]
        self.hops = _hop_rates(core, u, terms)
        self.gains = [path * np.abs(forward - backward)
                      for path, (forward, backward) in zip(_ionizations_per_step(core, u, mode), self.hops)]
        self.upstream_lo = [forward > backward for forward, backward in self.hops]
        self._rates(state, terms)

    def _rates(self, state, terms) -> None:
        """losses [m^3/s] per electron / hole density, dark {origin: pairs per second and site}, light likewise."""
        core = self.core
        electrons, holes, n_i = state[:, 1] * core.scale, state[:, 2] * core.scale, core.n_intrinsic
        semiconductor = core.semiconductor
        equilibrium = n_i * n_i
        if terms is not None:
            equilibrium = equilibrium * terms.degeneracy_product()
        volume = core.cell_area * core.charge_fraction
        rate, denominator = core._pair_rate(electrons, holes)
        if core._trap_tunneling is not None:   # the field shortens both lifetimes at its sites
            sites, factor_n, factor_p = core.trap_tunneling_enhancement(state[:, 0])
            shortened = (core.lifetime_p[sites] / (1.0 + factor_p) * (electrons[sites] + n_i[sites])
                         + core.lifetime_n[sites] / (1.0 + factor_n) * (holes[sites] + n_i[sites]))
            enhanced = np.zeros(core.n_cells)
            enhanced[sites] = 1.0 / shortened - 1.0 / denominator[sites]
        else:
            enhanced = 0.0
        thermal = np.where(semiconductor, volume * rate, 0.0)
        tunnelling = np.where(semiconductor, volume * enhanced, 0.0)
        exchange = core.tunneling_exchange(state[:, 0])
        if exchange is not None:
            tunnelling = tunnelling + exchange / np.where(semiconductor, (electrons + n_i) * (holes + n_i), 1.0)
        both = thermal + tunnelling
        self.losses = [both * holes, both * electrons]
        self.dark = {'thermal': thermal * equilibrium, 'tunneling': tunnelling * equilibrium,
                     'surface': np.zeros(core.n_cells)}
        surfaces = core.surfaces
        for entries in () if surfaces is None else (surfaces.recombination, surfaces.traps):
            if entries is None:
                continue
            n, p, n_1, p_1, _, _ = entries.carriers(core, state[:, 1], state[:, 2], terms)
            if entries is surfaces.traps:   # their steady rate: N c_n c_p (n p - n_1 p_1) / total
                fill_n, fill_p = entries.capture_n, entries.capture_p
                factor = entries.density * fill_n * fill_p / (fill_n * (n + n_1) + fill_p * (p + p_1))
            else:
                fill_n, fill_p = entries.velocity_n, entries.velocity_p
                factor = fill_n * fill_p / (fill_n * (n + n_1) + fill_p * (p + p_1))
            area = core.cell_area[entries.cells]
            for target, values in ((self.losses[0], p), (self.losses[1], n)):
                target[entries.cells] += area * entries.sum(entries.weight * factor * values)
            bulk = core.bulk_owners[entries.owner]   # bulk traps are no surface: their dark pairs are thermal
            for origin, chosen in (('surface', ~bulk), ('thermal', bulk)):
                self.dark[origin][entries.cells] += area * entries.sum(entries.weight * factor * n_1 * p_1 * chosen)
        contacts = core.contact_cells
        for rates in self.dark.values():
            rates[contacts] = 0.0
        self.light = np.where(contacts, 0.0, core.generation * core.cell_area)

    # --- the equations ---------------------------------------------------------------------------

    def _transport(self):
        """COO blocks (faces, then sites) of the hops and losses: M with M P = gain."""
        core, zero = self.core, 0.0
        lo, hi, cells = core.face_lo, core.face_hi, core.n_cells
        faces, sites = [], []
        for row, ((forward, backward), loss) in enumerate(zip(self.hops, self.losses)):
            pair = [-forward, zero, -backward, zero]
            faces += pair if row == 0 else [zero, -forward, zero, -backward]
            diagonal = np.bincount(lo, forward, cells) + np.bincount(hi, backward, cells) + loss
            sites += [diagonal, zero] if row == 0 else [zero, diagonal]
        return faces, sites

    def _gain(self, carrier, values):
        """Per site the gain of `carrier` for the site quantity `values` (its Q)."""
        core = self.core
        lo, hi, up_lo = core.face_lo, core.face_hi, self.upstream_lo[carrier]
        upstream, downstream = np.where(up_lo, lo, hi), np.where(up_lo, hi, lo)
        ends = np.where(self.free[downstream, carrier], downstream, upstream)
        mean = 0.5 * (values[upstream] + values[ends])
        return np.bincount(upstream, self.gains[carrier] * mean, core.n_cells)

    def _solve(self, blocks, residual):
        core = self.core
        return core._linear_solve(core._layout_values(_LAYOUT, blocks), _LAYOUT, ~self.free.ravel(),
                                  residual.ravel(), 2)

    def ionization_integral(self) -> float:
        """K: the largest eigenvalue of A: s -> P_n + P_p of the linearised balance with Q = s. Arnoldi on one
        factorisation: a power iteration stalls where one carrier hardly ionises (many eigenvalues of nearly the same
        size)."""
        if not float(sum(np.sum(gain) for gain in self.gains)) > 0.0:
            return 0.0
        faces, sites = self._transport()
        blocks = faces + sites
        start = np.any(self.free, axis=1).astype(np.float64)
        basis = [start / np.linalg.norm(start)]
        projected = np.zeros((_ARNOLDI_LIMIT + 1, _ARNOLDI_LIMIT))
        chord, latest = None, math.inf
        for count in range(1, _ARNOLDI_LIMIT + 1):
            source = basis[-1]
            residual = np.where(self.free, np.stack([self._gain(0, source), self._gain(1, source)], axis=1), 0.0)
            solution = None if chord is None else self.core._chord_solve(chord, residual.ravel())
            if solution is None:
                solution, chord = self._solve(blocks, residual)
            image = np.sum(solution.reshape(-1, 2), axis=1)
            for _ in range(2):   # orthogonal to round-off
                for row, vector in enumerate(basis):
                    share = float(vector @ image)
                    projected[row, count - 1] += share
                    image -= share * vector
            rest = float(np.linalg.norm(image))
            if not math.isfinite(rest):
                break
            value = float(np.max(np.linalg.eigvals(projected[:count, :count]).real))
            if abs(value - latest) <= _ARNOLDI_TOLERANCE * max(value, 1e-3) or rest <= 1e-14:
                return max(value, 0.0)
            projected[count, count - 1], latest = rest, value
            basis.append(image / rest)
        raise RuntimeError(f'{self.core.label()}: the ionisation integral of geiger_mode did not converge within '
                           f'{_ARNOLDI_LIMIT} iterations (last {latest:.6g}): refine the mesh in the high-field layer')

    def trigger_probabilities(self):
        """(2, sites) P_n, P_p: Newton from P = 1 on the free sites."""
        core, free = self.core, self.free
        lo, hi = core.face_lo, core.face_hi
        faces, sites = self._transport()
        chance = np.where(free, 1.0, 0.0)
        for _ in range(_NEWTON_LIMIT):
            electron, hole = chance[:, 0], chance[:, 1]
            pair = _pair(electron, hole)
            escape = (1.0 - electron, 1.0 - hole)
            face_blocks, site_blocks = list(faces), list(sites)
            residual = np.empty_like(chance)
            for row in (0, 1):
                forward, backward = self.hops[row]
                own = chance[:, row]
                flow = np.bincount(lo, forward * (own[lo] - own[hi]), core.n_cells)
                flow += np.bincount(hi, backward * (own[hi] - own[lo]), core.n_cells)
                residual[:, row] = flow + self.losses[row] * own - self._gain(row, escape[row] * pair)
                # dQ / d(own carrier), dQ / d(other): Q = (1 - P_own) (P_own + P_other - P_own P_other)
                own_slope = escape[row] * escape[1 - row] - pair
                slopes = {row: own_slope, 1 - row: escape[row] ** 2}
                up_lo = self.upstream_lo[row]
                half = 0.5 * self.gains[row]
                for column, slope in slopes.items():
                    at_lo, at_hi = np.where(up_lo, half * slope[hi], 0.0), np.where(up_lo, 0.0, half * slope[lo])
                    # a step into a contact counts the upstream end twice
                    end_lo, end_hi = free[hi, row], free[lo, row]
                    own_lo = np.where(up_lo, half * slope[lo] * np.where(end_lo, 1.0, 2.0), 0.0)
                    own_hi = np.where(up_lo, 0.0, half * slope[hi] * np.where(end_hi, 1.0, 2.0))
                    face_blocks[4 * row + column] = face_blocks[4 * row + column] - np.where(end_lo, at_lo, 0.0)
                    face_blocks[4 * row + 2 + column] = face_blocks[4 * row + 2 + column] - np.where(end_hi, at_hi, 0.0)
                    site_blocks[2 * row + column] = (site_blocks[2 * row + column]
                                                     - np.bincount(lo, own_lo, core.n_cells)
                                                     - np.bincount(hi, own_hi, core.n_cells))
            step, _ = self._solve(face_blocks + site_blocks, np.where(free, -residual, 0.0))
            step = step.reshape(-1, 2)
            chance = chance + step
            change = float(np.max(np.abs(step)))
            if not math.isfinite(change):
                break
            if change <= _NEWTON_TOLERANCE:
                if np.min(chance) < -1e-6 or np.max(chance) > 1.0 + 1e-6:
                    raise RuntimeError(f'{core.label()}: geiger_mode found trigger probabilities outside 0 to 1 '
                                       f'({np.min(chance):.3g} to {np.max(chance):.3g}): refine the mesh')
                return np.clip(chance, 0.0, 1.0).T
        raise RuntimeError(f'{core.label()}: the trigger probabilities of geiger_mode did not converge within '
                           f'{_NEWTON_LIMIT} Newton steps')


def _hop_rates(core, u, terms):
    """[(lower -> upper, upper -> lower)] per carrier: the rates per unit density [m^3/s] of the carrier fluxes."""
    d_n, d_p = core._sg_arguments(u, terms)
    (bn_plus, bn_minus), (bp_plus, bp_minus) = sg_bernoulli(d_n, d_p)
    c_n, c_p, _, _ = core._face_coefficients(u)
    ones = np.ones(core.n_cells)
    n_lo, n_hi, p_lo, p_hi = core._face_carriers(ones, ones)   # 1, or T / T_ref with a local temperature
    hops = [[c_n * n_lo * bn_minus, c_n * n_hi * bn_plus], [c_p * p_lo * bp_plus, c_p * p_hi * bp_minus]]
    if core._thermionic is not None:
        for carrier, argument in enumerate((d_n, d_p)):
            faces, lower, upper, *_ = core._thermionic_sides(carrier, u, argument)
            hops[carrier][0][faces], hops[carrier][1][faces] = lower, upper
    return hops


def _ionizations_per_step(core, u, mode):
    """(2, faces) ionisations alpha(|E|) d |E_f| / |E| of one electron / hole drifting along each face step, in the
    selection."""
    elements = getattr(core, 'elements', None)
    given = (None,) * 4 if mode.coefficients is None else mode.coefficients
    size = core.n_cells if elements is None else elements.size
    chosen = mode.mask if elements is None else mode.mask[elements]
    local = core.site_temperature if elements is None else core.element_temperature
    temperature = core.reference_temperature if local is None else local[chosen]
    table = np.zeros((2, 2, size))
    for row, carrier in enumerate(('electron', 'hole')):
        a, b, power, exponent = impact_coefficients(mode.model, temperature, carrier, *given[2 * row:2 * row + 2])
        table[row, 0, chosen], table[row, 1, chosen] = a, b
    if elements is None:
        return _tensor_steps(core, u, chosen & core.semiconductor, table, power, exponent)
    return _element_steps(core, u, chosen & core.semiconductor_elements, table, power, exponent)


def _tensor_steps(core, u, selected, table, power, exponent):
    """Faces between two selected cells: |E|^2 = E_f^2 + the other components of the cell-centre gradient, mean of both
    cells."""
    lo, hi, axis, cells = core.face_lo, core.face_hi, core.face_axis, core.n_cells
    axes = len(core.shape)
    along = core.vt * (u[hi] - u[lo]) / core.face_field_length
    keys = np.concatenate([axis * cells + lo, axis * cells + hi])
    counts = np.maximum(np.bincount(keys, minlength=axes * cells), 1)
    squared = (np.bincount(keys, np.concatenate([along, along]), axes * cells) / counts).reshape(axes, cells) ** 2
    across = np.sum(squared, axis=0)
    faces = np.flatnonzero(selected[lo] & selected[hi])
    lower, upper, own = lo[faces], hi[faces], axis[faces]
    along = np.abs(along[faces])
    field = np.sqrt(along ** 2 + 0.5 * (across[lower] - squared[own, lower] + across[upper] - squared[own, upper]))
    steps = np.zeros((2, lo.size))
    share = core.face_field_length[faces] * along / np.where(field > 0.0, field, 1.0)
    for row in range(2):
        a, b = 0.5 * (table[row][:, lower] + table[row][:, upper])
        steps[row, faces] = share * ionization_rate(field, a, b, power, exponent)[0]
    return steps


def _element_steps(core, u, selected, table, power, exponent):
    """Edges of the mesh elements: the mean over the elements of an edge, weighted by their part of its drift (mobility
    x edge weight), with the exact field of each element."""
    chosen = np.flatnonzero(selected)
    faces = core.element_faces[chosen]
    vector = core.vt * np.einsum('mk,mkc->mc', u[core.element_sites[chosen]], core.gradients[chosen])
    field = np.sqrt(np.einsum('mc,mc->m', vector, vector))
    step = np.abs(core.vt * (u[core.face_hi] - u[core.face_lo]))[faces]   # d |E_f|
    share = step / np.where(field > 0.0, field, 1.0)[:, None]
    steps = np.zeros((2, core.n_faces))
    # bulk coefficients: the hops hold the factor of surface_mobility already
    for row, (mobility, total) in enumerate(((core.mobility_n, core.bulk_carrier_n),
                                             (core.mobility_p, core.bulk_carrier_p))):
        rate, _ = ionization_rate(field, *table[row][:, chosen], power, exponent)
        weights = core._carrier_weights(mobility, row)[chosen]
        part = np.bincount(faces.ravel(), (weights * share * rate[:, None]).ravel(), core.n_faces)
        scale = total / core.vt
        present = np.abs(scale) > 1e-12 * np.max(np.abs(scale))
        steps[row] = np.where(present, part / np.where(present, scale, 1.0), 0.0)
    return steps
