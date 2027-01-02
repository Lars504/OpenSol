"""Terminal currents of drift_diffusion as sums over every face of the device (Ramo-Shockley weights), which the
round-off of the drift and diffusion parts at a contact does not reach: the weight functions of a state (ContactWeights),
the currents of a steady state (steady_currents), of a transient step (step_currents) and of a small-signal solution
(LinearCurrents), each with an estimate of its error. Host numpy float64."""
# Why: the current next to a contact is the small difference of drift and diffusion terms of the contact's majority
# carriers, about q D N / h per area; 1e-16 of that hides a current below ~1e-6 to 1e-2 A/cm^2.
#
# Weights. The continuity rows of a state read F_n = div S_n + U, F_p = div S_p + U, both 0 in the free sites and the
# terminal's reaction in the held ones (+ dS/dt and the field's D(..) in time). For every g with g = 1 on contact c and 0
# on the other contacts
#     I_c = q sum_i g_i (F_p - F_n)_i = q sum_faces (S_p - S_n) (g_lo - g_hi):
# the pair sources U cancel exactly. So any g gives the same current, but not the same round-off. g solves the Laplace
# equation div(G grad g) = 0 with G = the gross flux of each face (the magnitudes of its drift and diffusion parts, both
# carriers): it changes where few carriers are, in junctions and barriers, and is 1 or 0 where many are. It needs no
# sharing rule between contacts.
#   Trimming: g within _TRIM of 0 or 1 is set to it (by a linear map, no jump), so the many carriers of a neutral region
#   do not enter at all. _GROUNDING ties every site weakly to 0: a region without a contact, or one behind an
#   insulator, would else have a singular matrix. Without conducting path between the contacts g is 1 in its own region
#   and 0 elsewhere, and the current is 0.
# With time the total current S_p - S_n + D(D flux) is the one without sources: the stored charge of the carrier rows
# cancels that of the Poisson rows (ionised dopants and traps alike). What is left besides the faces:
#   - a gate's Poisson reaction where g is not 0 on the gate (only element meshes: interface nodes of a gate that carry
#     carriers): - sum g_i D(reaction)_i,
#   - a polarisation that moves (pyroelectric): - sum g_i D(bound charge)_i,
#   - lagged non-local tunnelling, whose electrons and holes appear at different sites: - sum g_i (L_p - L_n)_i.
# Gates have no conduction current: theirs is their own Poisson reaction as before, a well resolved D flux.
#
# Electrons and holes: the face sum at the contact resolves the minority carrier; the carrier with the larger gross
# flux there gets the rest of the total.
#
# Error estimate. All terminal currents of one state add up to 0 for these sums, converged or not (the weights add up to
# 1), so their sum checks nothing. The check is a second test function, g^2: it has the same values at the contacts, so
# the difference sum g (1 - g) F_i is the current that the state loses or gains on its way, and it is as free from the
# contact's round-off as the current. The error is this difference + _ROUND_OFF x the root of the summed squares of the
# faces' gross parts (independent roundings; measured below 1e-16 of it).
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE

_LO, _HI, _SITE = 0, 1, 2     # block sides of drift_diffusion's Newton layouts
# site block first: another key than _POISSON_LAYOUT, whose pattern pins the gates too
_WEIGHT_LAYOUT = ((_SITE, 0, _SITE, 0), (_LO, 0, _LO, 0), (_LO, 0, _HI, 0), (_HI, 0, _HI, 0), (_HI, 0, _LO, 0))
_GROUNDING = 1e-14
_TRIM = 1e-8
_ROUND_OFF = 1e-15            # of a face's gross flux: eps x the size of the potentials behind it
_REUSED_ROUND_OFF = 1e-8      # of the current, above which a time step gets weights of its own
UNRESOLVED = 1e-2             # error / largest current above which the run warns
LOST_CURRENT = 'the current through the contacts is below the numerical error of the solution'
SMALL_SIGNAL_LOST = 'the small-signal currents are below the numerical error of the solution'


class ContactWeights:
    """values (contacts, sites): g of every contact for the gross fluxes `gross` (faces,) of a state of `core`. One
    factorisation of the 'linear' role, one solve per contact."""

    def __init__(self, core, gross):
        self.core = core
        contacts, cells = len(core.contact_names), core.n_cells
        held = core.contact_cells
        self.values = np.zeros((contacts, cells))
        if not contacts:
            return
        self.values[core.contact_index[held], np.flatnonzero(held)] = 1.0
        lo, hi = core.face_lo, core.face_hi
        diagonal = (np.bincount(lo, gross, cells) + np.bincount(hi, gross, cells)) * _GROUNDING
        diagonal[diagonal == 0.0] = 1.0   # no carriers: g = 0, no flux there
        blocks = core._layout_values(_WEIGHT_LAYOUT, (diagonal, gross, -gross, gross, -gross))
        reported = core.host_factor_bytes   # of the Newton factor
        chord = None
        for index in range(contacts):
            right = self.values[index].copy()
            solution = None if chord is None else core._chord_solve(chord, right)
            if solution is None:
                solution, chord = core._linear_solve(blocks, _WEIGHT_LAYOUT, held, right, 1)
            if not np.all(np.isfinite(solution)):
                raise ValueError(f'{core.label()}: the weight function of the current of contact '
                                 f"'{core.contact_names[index]}' is not finite")
            free = np.clip((np.ravel(solution) - _TRIM) / (1.0 - 2.0 * _TRIM), 0.0, 1.0)
            self.values[index] = np.where(held, right, free)
        core.host_factor_bytes = reported

    def integrate(self, index, face_values, gross, site_values=None):
        """(sum over the faces of face_values x (g_lo - g_hi) - sum of g x site_values, its error, the gross that the
        sum is taken from) for contact `index`; real or complex values."""
        core, weight = self.core, self.values[index]
        lower, upper = weight[core.face_lo], weight[core.face_hi]
        step = lower - upper
        parts = face_values * step
        total, other = np.sum(parts), np.sum(parts * (lower + upper))
        magnitudes = gross * np.abs(step)
        scale, noise = float(np.sum(magnitudes)), _ROUND_OFF * math.sqrt(float(np.dot(magnitudes, magnitudes)))
        if site_values is not None:
            total = total - np.sum(weight * site_values)
            other = other - np.sum(weight * weight * site_values)
            scale += float(np.sum(weight * np.abs(site_values)))
        return total, abs(other - total) + noise, scale


class TerminalCurrents:
    """Currents of one scaled `state` out of the contacts into the device [A/m; A in (r, z) and 3D; the drawn part]:
    electron, hole, displacement, error and gross (contacts,), `weights` the ContactWeights."""

    def __init__(self, state, weights, electron, hole, displacement, error, gross):
        self.state, self.weights = state, weights
        self.electron, self.hole, self.displacement = electron, hole, displacement
        self.error, self.gross = error, gross


def contact_sums(core, face_values, site_values=None, absolute=False):
    """(contacts,) outward sum of face_values (lo -> hi) over the faces between a contact's held sites and the others +
    the sum of site_values over its held sites; absolute: of the magnitudes."""
    contacts = len(core.contact_names)
    owner = np.where(core.contact_cells, core.contact_index, contacts)
    lower, upper = owner[core.face_lo], owner[core.face_hi]
    boundary = lower != upper
    lower, upper, values = lower[boundary], upper[boundary], face_values[boundary]
    if absolute:
        values = np.abs(values)
    sums = (np.bincount(lower, values, contacts + 1)
            + (1.0 if absolute else -1.0) * np.bincount(upper, values, contacts + 1))[:contacts]
    if site_values is not None:
        held = core.contact_cells
        sums = sums + np.bincount(core.contact_index[held], site_values[held], contacts)
    return sums


def _state_fluxes(core, state):
    """(terms, (S_n, S_p), (gross_n, gross_p)) per face of a scaled state."""
    terms = core._carrier_terms(state[:, 1], state[:, 2])
    return (terms, core._carrier_fluxes(state[:, 0], state[:, 1], state[:, 2], terms),
            core._gross_fluxes(state[:, 0], state[:, 1], state[:, 2], terms))


def _split(electron, hole, total, gross):
    """(electron, hole) currents per contact: the one with the larger gross flux (gross: (electrons, holes)) is what the
    other leaves of `total`."""
    majority = gross[0] >= gross[1]
    return np.where(majority, total - hole, electron), np.where(majority, hole, total - electron)


def _weighted(core, conduction, flux, gross, sites, previous=None):
    """(ContactWeights, [total, error, gross] per contact [A/m; A]) of the scaled face fluxes `flux` and site terms (None:
    0); conduction: the gross flux the weights follow. Any weights are exact: `previous` ones (None: none) serve while
    their round-off is small."""
    def integrated(weights):
        sums = [weights.integrate(index, flux, gross, sites) for index in range(len(core.contact_names))]
        return [ELEMENTARY_CHARGE * core.scale * np.array(values, dtype=np.float64)
                for values in (zip(*sums) if sums else ((),) * 3)]

    if previous is not None:
        sums = integrated(previous)
        if _ROUND_OFF * np.max(sums[2], initial=0.0) <= _REUSED_ROUND_OFF * np.max(np.abs(sums[0]), initial=0.0):
            return previous, sums
    weights = ContactWeights(core, conduction)
    return weights, integrated(weights)


def steady_totals(core, state, previous=None):
    """(ContactWeights, (contacts,) total currents [A/m; A]) of a steady `state`."""
    _, (flux_n, flux_p), (gross_n, gross_p) = _state_fluxes(core, state)
    gross = gross_n + gross_p
    sites = None if core._lagged_sources is None else core._lagged_sources[:, 1] - core._lagged_sources[:, 0]
    weights, (total, _, _) = _weighted(core, gross, flux_p - flux_n, gross, sites, previous)
    return weights, total


def steady_currents(core, state) -> TerminalCurrents:
    """TerminalCurrents of a converged steady `state` (no displacement)."""
    terms, (flux_n, flux_p), (gross_n, gross_p) = _state_fluxes(core, state)
    gross = gross_n + gross_p
    charge = ELEMENTARY_CHARGE * core.scale
    recombination, _, _ = core._recombination(state[:, 1], state[:, 2], terms=terms)
    source = core.cell_area * (recombination - core.generation / core.scale)   # net pairs lost, held sites included
    source_n = source_p = source
    sites = None
    if core._lagged_sources is not None:
        lagged_n, lagged_p = core._lagged_sources.T
        source_n, source_p, sites = source - lagged_n, source - lagged_p, lagged_p - lagged_n
    electron = -charge * contact_sums(core, flux_n, source_n)
    hole = charge * contact_sums(core, flux_p, source_p)
    weights, (total, error, scale) = _weighted(core, gross, flux_p - flux_n, gross, sites)
    electron, hole = _split(electron, hole, total, [contact_sums(core, part, absolute=True)
                                                    for part in (gross_n, gross_p)])
    currents = TerminalCurrents(state, weights, electron, hole, np.zeros(total.size), error, scale)
    _warn_steady(core, currents)
    return currents


def _warn_steady(core, currents) -> None:
    """Run warning when the contacts of a biased or illuminated device carry less than UNRESOLVED allows."""
    voltages = core._converged['voltages'][:len(core.contact_names)]
    if len(set(voltages)) < 2 and not (voltages.size > 1 and np.any(core.generation)):
        return
    largest = float(max(np.max(np.abs(part)) for part in (currents.electron, currents.hole)))
    worst = int(np.argmax(currents.error))
    error = float(currents.error[worst])
    if error > UNRESOLVED * largest and not any(LOST_CURRENT in text for text in core.runtime_warnings):
        core.runtime_warnings.append(
            f"{core.label()}: {LOST_CURRENT} (contact {core.contact_names[worst]}: {largest:.3g} with an error of up to "
            f'{error:.3g} A/m, A in 3D): read it as zero, at most of this size. The potential, the fields and the '
            'carrier densities hold. A smaller tolerance helps when Newton stopped too early; a larger voltage raises '
            'the current')


def step_currents(core, point, electron, hole, displacement, previous=None) -> TerminalCurrents:
    """TerminalCurrents of an accepted transient `point` (transient._Point): electron, hole and displacement [A/m; A] per
    contact from the reactions of its held sites; the total current of the weights replaces the larger one. previous:
    ContactWeights of an earlier step (_weighted)."""
    state = point.state
    _, (flux_n, flux_p), (gross_n, gross_p) = _state_fluxes(core, state)
    gross = conduction = gross_n + gross_p
    flux = flux_p - flux_n
    sites = None
    if point.potential_rate is not None:
        field = core._poisson_coefficient() * (point.potential_rate[core.face_lo] - point.potential_rate[core.face_hi])
        flux, gross = flux + field, gross + np.abs(field)
        if point.bound_rate is not None:
            sites = point.bound_rate
        if point.gate_rate is not None:
            sites = np.zeros(core.n_cells) if sites is None else sites.copy()
            sites[core.gate_carrier_sites()] += point.gate_rate
    weights, (total, error, scale) = _weighted(core, conduction, flux, gross, sites, previous)
    electron, hole = _split(electron, hole, total - displacement, [contact_sums(core, part, absolute=True)
                                                                   for part in (gross_n, gross_p)])
    return TerminalCurrents(state, weights, electron, hole, displacement, error, scale)


class LinearCurrents:
    """Contact currents of a small-signal solution x about the steady `state`: the linearised face fluxes (`values`, the
    Jacobian in `layout` order, its first `flux_blocks` blocks the coupled ones) under the weights of the state. The
    weights' own change drops out: the steady current has no divergence."""

    def __init__(self, core, state, values, layout, flux_blocks, weights):
        self.core, self.weights = core, weights
        self.unit_fluxes = None
        self.terms = []               # (sign in S_p - S_n, side of the column, component, derivative per face)
        if core._hall is not None:    # per element: the COO blocks hold sums over the edges of an element
            self.unit_fluxes = core._unit_fluxes(state[:, 0], state[:, 1], state[:, 2],
                                                 core._carrier_terms(state[:, 1], state[:, 2]))
        sizes, start = (core.face_lo.size, core.face_lo.size, core.n_cells), 0
        for position, (side, row, column_side, component) in enumerate(layout):
            stop = start + sizes[side]
            # dS / dx of the lower site's row; u: the two blocks are the same value with the other sign. Sources of pairs
            # (other blocks) cancel
            if (side == _LO and row in (1, 2) and (position < flux_blocks or component > 2)
                    and (component != 0 or column_side == _HI) and core._hall is None):
                self.terms.append((1.0 if row == 2 else -1.0, column_side, component, values[start:stop].copy()))
            start = stop

    def _fluxes(self, solution):
        """(S_p - S_n, magnitudes of its parts) per face of x = solution (N, components)."""
        core = self.core
        lo, hi = core.face_lo, core.face_hi
        step = solution[hi, 0] - solution[lo, 0]
        if self.unit_fluxes is not None:
            shapes, gross = [], np.zeros(lo.size)
            for carrier, (_, d_lo, d_hi, d_du) in enumerate(self.unit_fluxes, start=1):
                parts = (d_lo * solution[lo, carrier], d_hi * solution[hi, carrier], d_du * step)
                shapes.append(sum(parts))
                gross += sum(np.abs(part) for part in parts) * np.abs(core.bulk_carrier_n if carrier == 1
                                                                      else core.bulk_carrier_p)
            magnetic = [real + 1j * imaginary for real, imaginary in zip(
                core._hall.face_fluxes([shape.real for shape in shapes]),
                core._hall.face_fluxes([shape.imag for shape in shapes]))]
            fluxes = [coefficient * shape + part for coefficient, shape, part in
                      zip((core.bulk_carrier_n, core.bulk_carrier_p), shapes, magnetic)]
            return fluxes[1] - fluxes[0], gross + sum(np.abs(part) for part in magnetic)
        flux, gross = np.zeros(lo.size, dtype=np.complex128), np.zeros(lo.size)
        for sign, side, component, derivative in self.terms:
            part = derivative * (step if component == 0 else solution[lo if side == _LO else hi, component])
            flux += sign * part
            gross += np.abs(part)
        return flux, gross

    def gradient(self, index, omega):
        """(N, components) derivative of the current of contact `index` to the unknowns, without the gate reactions of
        currents(); not with the Hall effect."""
        core = self.core
        if self.unit_fluxes is not None:
            raise RuntimeError(f'{core.label()}: LinearCurrents.gradient has no Hall effect')
        lo, hi, cells = core.face_lo, core.face_hi, core.n_cells
        weight = self.weights.values[index]
        step = weight[lo] - weight[hi]
        field = 1j * omega * core._poisson_coefficient() * step
        result = np.zeros((cells, core.components), dtype=np.complex128)

        def add(sites, component, values):
            result[:, component] += (np.bincount(sites, values.real, cells) + 1j * np.bincount(sites, values.imag, cells))

        for sign, side, component, derivative in self.terms:
            part = sign * derivative * step
            if component == 0:
                field = field - part
            else:
                add(lo if side == _LO else hi, component, part)
        add(lo, 0, field)
        add(hi, 0, -field)
        return ELEMENTARY_CHARGE * core.scale * result

    def currents(self, rate, solution, poisson_reaction):
        """(complex currents, errors) [A/m; A] into the device per contact; rate: j omega, or c of a time stage D(y) = c y
        + h; poisson_reaction (N,): the Poisson rows of J x times the cell areas (read at core.gate_carrier_sites())."""
        core = self.core
        flux, gross = self._fluxes(solution)
        displacement = rate * core._poisson_coefficient() * (solution[core.face_lo, 0] - solution[core.face_hi, 0])
        gates = core.gate_carrier_sites()
        sites = None
        if gates.size:
            sites = np.zeros(core.n_cells, dtype=np.complex128)
            sites[gates] = rate * poisson_reaction[gates]
        charge = ELEMENTARY_CHARGE * core.scale
        sums = [self.weights.integrate(index, flux + displacement, gross + np.abs(displacement), sites)
                for index in range(len(core.contact_names))]
        return (np.array([charge * total for total, _, _ in sums], dtype=np.complex128),
                np.array([charge * error for _, error, _ in sums], dtype=np.float64))


def warn_small_signal(core, currents, errors, frequency) -> None:
    """Run warning when the largest error of the contact currents exceeds UNRESOLVED of the largest terminal current."""
    largest = float(np.max(np.abs(currents), initial=0.0))
    error = float(np.max(errors, initial=0.0))
    if not math.isfinite(error) or error > UNRESOLVED * largest:
        text = f'{core.label()}: {SMALL_SIGNAL_LOST}'
        if not any(SMALL_SIGNAL_LOST in known for known in core.runtime_warnings):
            core.runtime_warnings.append(f'{text} ({largest:.3g} with an error of up to {error:.3g} at {frequency:.3g} '
                                         'Hz): conductance and capacitance are noise there')
