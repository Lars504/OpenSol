"""Device noise of a converged drift-diffusion state by the impedance-field method (host numpy): Langevin sources of
carrier motion, pair generation and recombination, light, interface traps and mobility fluctuation, carried to the
terminal currents by one transposed small-signal solve per terminal (TerminalNoise, called by SmallSignalAnalysis per
frequency), and the spread of the terminal voltages from random dopants with the same sensitivities."""
# Sensitivities. The linearised system A(w) x + xi = 0 (A = J + j w M, xi the random part of the residual rows; held
# rows x = 0) gives the short-circuit current into terminal t as I_t = w_t^T (J_un x + xi): J_un the rows of J before
# the held ones are replaced, w_t per event on the held rows of t: -q on n rows, +q on p rows, j w q per charge on psi
# rows (gates: those alone). So I_t = g_t^T xi with g_t = w_t on held and g_t = -y_t, y_t = A^-T J_un^T w_t, on free rows.
# For a contact w_t runs on into the device with the weights g of terminal_currents (-q g, +q g, j w q g): then J_un^T w_t
# holds no drift and diffusion parts at the contact, whose round-off would hide a small current, and g_t = w_t - y_t on the
# free rows. y_t also holds the transadmittances, Y_tt' = sum over the held psi rows of t' of y_t / V_T: noise needs no AC
# drive.
#   G_n, G_p [C]: current of t per electron (hole) per second leaving a site; G_c [A]: per elementary charge (+) removed
#   from it.
# Spectra are one-sided, S = 2 x the total rate of the events of a Poisson process, independent sources add |G|^2 S:
#   motion   every Scharfetter-Gummel and thermionic face as two opposite streams, F = F+ - F-: 2 (F+ + F-) |G(lo) -
#            G(hi)|^2. Equal streams in equilibrium: thermal noise 4 k T Re Y exactly on any mesh; -> 4 q^2 D n for
#            cells thinner than V_T / E; shot noise across a barrier. On an impact ionisation face the random part of F
#            also changes the pair rate P = length alpha |F|: -1/2 length alpha sign(F) on the n and p rows of both
#            sites.
#   pairs    radiative, Auger, band-to-band: gross rates (n p + n_i^2 gamma) x coefficient, 2 (R+ + R-) |G_n + G_p|^2.
#            SRH, trap-assisted tunnelling, surface recombination: two steps through a trap in steady state. a = c_n n,
#            b = c_n n_1, c = c_p p, d = c_p p_1, s = a + b + c + d, f = (a + d) / s: 2 N [(a (1 - f) + b f)(c + d)^2 +
#            (c f + d (1 - f))(a + b)^2] / s^2, half the shot noise 2 G where both emissions are equal in a depleted
#            region. Impact ionisation: 2 P per pair; with the motion term this is the excess noise of an avalanche.
#   light    2 q-pairs per second of the given generation: photons arriving at random, no intensity noise of the source.
#   traps    interface and bulk traps: electron and hole capture / emission are independent events (rates N (a (1 - f) +
#            b f), N (e f + d (1 - f)) of the surface_states header, photo-ionisation included), M = N f electrons held: dM =
#            (xi_n - xi_p) / (j w + s), which acts back on both captures and on the charge. A Lorentzian per level; levels at growing
#            depth in the insulator (surface_states: capture falls as exp(-z / lambda)) add up to 1 / f.
#   flicker  mobility fluctuation (Hooge) S_mu / mu^2 = alpha_H / (f N) with N the carriers of a control volume,
#            independent per volume and carrier: |1/2 sum over its faces of F (G(lo) - G(hi))|^2 alpha_H / (f N).
#            Linear in alpha_H: stored for alpha_H = 1, scaled when it is read.
# Random dopants: N_total x volume independent dopants per control volume (Poisson), each one ionised charge at fixed
# mobility: sigma_I^2 = sum |G_c|^2 (N_D ionised + N_A ionised, squared fractions) volume; the terminal voltage that
# restores the current moves by sigma_I / |Y_out,in|. Planar 2D: a device of width W has W times the dopants and 1 / W
# of the effect.
# Not included: the noise of an external circuit (the terminals are held at their DC voltages), intensity noise of
# light, velocity fluctuation beyond D = mu V_T (hot carriers), dopants in the contacts and gates.
# Refused:
#   light_emission: the photons and the noise they bring back to the carriers are not in it.
#   impact ionisation on triangles / tetrahedra: its rate follows the current vector of an element, not a face.
#   geiger_mode: its state is solved without the avalanche.
#   hall_effect: the current source of a carrier in a field is 4 q^2 D n sym(T) = 4 q^2 D n (1 + b b^T) / (1 + b^2),
#   the face events here carry only the 1 / (1 + b^2) of their edge weights. That is all of it where b is normal to
#   every current (planar 2D, B along z), up to the mesh error of the cross fluxes; along b the source is too low by
#   1 / (1 + b^2).
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, K_B
from ...solvers.cudss_factor import release_factor
from ...solvers.sparse_direct import CUDSS_BACK_ENDS
from .drift_diffusion import sg_bernoulli
from .magnetic_transport import HALL_FEATURE

MOTION, PAIRS, LIGHT, TRAPS, FLICKER_N, FLICKER_P = range(6)
# float64 values per site of the sources (2 to 3 faces per site) and one terminal's face steps, counted
SITE_ARRAYS = 36
IMPACT_CONSEQUENCE = 'the current fluctuation is not multiplied: the noise of the avalanche is wrong'
HALL_CONSEQUENCE = ('the thermal and shot noise of currents along the magnetic field is too low by up to (Hall '
                    'mobility x flux density)^2; in a planar 2D model it is right up to the mesh error')
GEIGER_CONSEQUENCE = ('the noise is that of the current without avalanches, which geiger_mode takes out of the state: '
                      'far too low near and above the breakdown voltage')
PARTS = ('motion', 'pairs', 'light', 'traps')   # results; the two flicker parts are scaled by their alpha_H first


class NoisePoint:
    """One frequency: per requested terminal (columns) the spectra (6 parts, terminals) [A^2/Hz; (A/m)^2 m/Hz in planar
    2D] of the drawn part, FLICKER_N / _P per unit alpha_H, admittance (terminals, all terminals) [S; S/m] and
    dopant_variance (terminals,) [A^2; A^2/m] of the current."""

    def __init__(self, spectra, admittance, dopant_variance):
        self.spectra, self.admittance, self.dopant_variance = spectra, admittance, dopant_variance


class TerminalNoise:
    """Noise sources of `core` at its converged scaled `state` (terms: its carrier terms) for the current of
    `terminals` (indices, contacts then gates); solve(...) per frequency -> NoisePoint."""

    def __init__(self, core, state, terms, terminals):
        if core.light is not None:
            raise ValueError(f'{core.label()}: device noise does not include the photons of a light_emission feature: '
                             'disable it, or the device_noise and dopant_spread features')
        if core.impact_features and core._element_field is not None:
            core.model_check.refuse(
                f'{core.label()}: device noise with impact_ionization needs a tensor mesh (rectangular cells)',
                IMPACT_CONSEQUENCE, key='noise impact')
        if core._hall is not None and core._hall.active:
            core.model_check.refuse(
                f'{core.label()}: device noise does not include the direction-dependent diffusion of {HALL_FEATURE}',
                HALL_CONSEQUENCE, key='noise hall')
        if core.geiger is not None:
            core.model_check.refuse(
                f'{core.label()}: device noise beside geiger_mode does not know its avalanches', GEIGER_CONSEQUENCE,
                key='noise geiger')
        self.core, self.terminals = core, tuple(terminals)
        held = [core.contact_cells & (core.contact_index == index) for index in range(len(core.contact_names))]
        self._contacts = len(held)
        held += [core.gate_cells & (core.gate_index == index) for index in range(len(core.gate_names))]
        self._held_cells = [np.flatnonzero(member) for member in held]
        self._factor = self._transposed = None
        self.factorizations = 0
        self._prepare_motion(state, terms)
        self._prepare_pairs(state, terms)
        self._light = np.abs(core.converged_state()['generation']) * core.cell_area   # pairs per second and site
        if not np.any(self._light):
            self._light = None
        self._prepare_traps(state, terms)
        ionised = np.stack([core.donors, core.acceptors])
        if terms is not None and terms.ionized_donors is not None:   # dN+ = (N+ / N) dN at fixed carriers
            scaled = np.stack([terms.ionized_donors, terms.ionized_acceptors]) * core.scale
            ionised = np.divide(scaled ** 2, ionised, out=np.zeros_like(scaled), where=ionised > 0.0)
        # doping and doping_profile features alike: the core holds the sum of every add_doping
        self._dopants = np.where(core.pinned[:, 0], 0.0,
                                 np.sum(ionised, axis=0) * core.cell_area * core.charge_fraction)

    # --- sources ---------------------------------------------------------------------------------

    def _prepare_motion(self, state, terms) -> None:
        """Per carrier the faces with a flux: (faces, F+ + F-, F without its thermionic faces) [1/s], and the impact
        ionisation faces: (faces, P, length alpha sign(F) of electrons, of holes)."""
        core, scale = self.core, self.core.scale
        u, n, p = state[:, 0], state[:, 1], state[:, 2]
        d_n, d_p = core._sg_arguments(u, terms)
        (bn_plus, bn_minus), (bp_plus, bp_minus) = sg_bernoulli(d_n, d_p)
        n_lo, n_hi, p_lo, p_hi = core._face_carriers(n, p)
        c_n, c_p, _, _ = core._face_coefficients(u)
        streams = [[c_n * n_lo * bn_minus, c_n * n_hi * bn_plus], [c_p * p_lo * bp_plus, c_p * p_hi * bp_minus]]
        self._motion, fluxes = [], []
        for carrier, (forward, backward) in enumerate(streams):
            drift = forward - backward
            if core._thermionic is not None:
                faces, lower, upper, *_ = core._thermionic_sides(carrier, u, (d_n, d_p)[carrier])
                carriers = state[:, 1 + carrier]
                forward[faces] = lower * carriers[core.face_lo[faces]]
                backward[faces] = upper * carriers[core.face_hi[faces]]
                drift[faces] = 0.0   # not limited by the mobility
            fluxes.append(forward - backward)
            # an edge of negative weight (obtuse triangles) subtracts, as it does in the admittance
            total = (forward + backward) * scale
            faces = np.flatnonzero(total)
            self._motion.append((faces, total[faces], drift[faces] * scale))
        self._impact = None
        if core._impact is not None:
            faces, pairs, (alpha_n, alpha_p, _) = core._impact_terms(u, *fluxes)
            length = core._impact[1]
            self._impact = (faces, pairs * scale, length * alpha_n * np.sign(fluxes[0][faces]),
                            length * alpha_p * np.sign(fluxes[1][faces]))
        volume = core.cell_area * core.charge_fraction
        self._carriers = [state[:, 1 + carrier] * scale * volume for carrier in range(2)]

    def _prepare_pairs(self, state, terms) -> None:
        """Total rate [1/s] per site of the events that take (or give) one electron and one hole, a two-step process
        counted by its spectrum over 2."""
        core, scale = self.core, self.core.scale
        electrons, holes, n_i = state[:, 1] * scale, state[:, 2] * scale, core.n_intrinsic
        n_1 = n_i if terms is None or terms.g_n is None else n_i * np.exp(terms.g_n)
        p_1 = n_i if terms is None or terms.g_p is None else n_i * np.exp(terms.g_p)
        gross = electrons * holes + n_1 * p_1
        volume = core.cell_area * core.charge_fraction
        _, denominator = core._pair_rate(electrons, holes)
        rates = volume * gross * (core.radiative + core.auger_n * electrons + core.auger_p * holes)
        fill_n, fill_p = 1.0 / core.lifetime_n, 1.0 / core.lifetime_p
        if core._trap_tunneling is not None:   # the field shortens both lifetimes at its sites
            sites, factor_n, factor_p = core.trap_tunneling_enhancement(state[:, 0])
            fill_n, fill_p = np.array(fill_n), np.array(fill_p)
            fill_n[sites] *= 1.0 + factor_n
            fill_p[sites] *= 1.0 + factor_p
            denominator = np.where(core.semiconductor, (electrons + n_i) / fill_p + (holes + n_i) / fill_n, 1.0)
        # the net rate of the code has n_i for n_1, p_1 in its denominator: the same factor here keeps detailed balance
        consistent = (electrons + n_1) / fill_p + (holes + p_1) / fill_n
        rates += np.where(core.semiconductor,
                          volume * _two_step(fill_n, fill_p, electrons, holes, n_1, p_1) * consistent / denominator,
                          0.0)
        exchange = core.tunneling_exchange(state[:, 0])
        if exchange is not None:
            shifted = np.where(core.semiconductor, (electrons + n_i) * (holes + n_i), 1.0)
            rates += exchange * gross / shifted
        surface = None if core.surfaces is None else core.surfaces.recombination
        if surface is not None:
            n, p, first, second, _, _ = surface.carriers(core, state[:, 1], state[:, 2], terms)
            events = _two_step(surface.velocity_n, surface.velocity_p, n, p, first, second)
            rates[surface.cells] += surface.sum(surface.weight * events) * core.cell_area[surface.cells]
        self._pairs = rates

    def _prepare_traps(self, state, terms) -> None:
        """Per trap entry: site, relaxation parts a + b, e + d (surface_states header) and event rates [1/s]."""
        core = self.core
        traps = None if core.surfaces is None else core.surfaces.traps
        self._traps = None
        if traps is None:
            return
        rates = traps.exchange(core, state[:, 0], state[:, 1], state[:, 2], terms)
        filled = rates.occupation(0.0, 0.0)
        relax_n, relax_p = rates.capture_n + rates.emission_n, rates.capture_p + rates.emission_p
        empty = (rates.emission_n + rates.capture_p) / (relax_n + relax_p)   # 1 - f without the cancellation
        count = traps.density * traps.weight * core.cell_area[traps.sites]
        self._traps = (traps.sites, relax_n, relax_p, count * (rates.capture_n * empty + rates.emission_n * filled),
                       count * (rates.capture_p * filled + rates.emission_p * empty))

    # --- per frequency ---------------------------------------------------------------------------

    @property
    def transposes(self) -> bool:
        """Whether the factor of A also solves A^T (cuDSS: not for an unsymmetric matrix; A^T then has its own)."""
        solver = self.core.linear_solver
        return not (solver.back_end in CUDSS_BACK_ENDS and solver.backend == 'gpu')

    def solve(self, analysis, omega, data, row_norm, factor) -> NoisePoint:
        """The spectra at `omega` [1/s]: data the row-equilibrated CSR values of A on analysis.pattern, row_norm their
        rows' scale, factor their factorisation (not used when transposes is False)."""
        core = self.core
        size, components = analysis.pattern.size, core.components
        weights = np.zeros((len(self.terminals), core.n_cells, components), dtype=np.complex128)   # per scaled residual
        charge = ELEMENTARY_CHARGE * core.scale
        for row, terminal in enumerate(self.terminals):
            cells = self._held_cells[terminal]
            weights[row, cells, 0] = 1j * omega * charge * core.cell_area[cells]
            if terminal < self._contacts:
                weights[row, cells, 1], weights[row, cells, 2] = -charge, charge
        extended = np.zeros_like(weights)   # w_t on the free rows
        loads = np.zeros((size, len(self.terminals)), dtype=np.complex128)
        gates = core.gate_carrier_sites()
        for row, terminal in enumerate(self.terminals):
            reactions = weights[row]
            if terminal < self._contacts:
                test = charge * analysis.contact_response.weights.values[terminal]
                extended[row, :, 0], extended[row, :, 1], extended[row, :, 2] = (1j * omega * core.cell_area * test, -test,
                                                                                 test)
                loads[:, row] = analysis.contact_response.gradient(terminal, omega).ravel()
                reactions = np.zeros((core.n_cells, components), dtype=np.complex128)
                reactions[gates, 0] = -extended[row, gates, 0]
            if terminal >= self._contacts or gates.size:
                loads[:, row] += _gather(analysis.reaction_columns, analysis.reaction_values
                                         * reactions.ravel()[analysis.reaction_rows], size)
        if analysis.unknown_scale is not None:   # data: the columns of A times it
            loads = loads * analysis.unknown_scale[:, None]
        adjoint = self._transposed_solve(analysis.pattern, data, row_norm, loads, factor)
        if not np.all(np.isfinite(adjoint)):
            raise ValueError(f'{core.label()}: the transposed small-signal solve of the noise is not finite at '
                             f'{omega / (2.0 * math.pi):.6g} Hz')
        response = adjoint.T.reshape(len(self.terminals), core.n_cells, components)
        admittance = np.stack([np.sum(response[:, cells, 0], axis=1) for cells in self._held_cells], axis=1) / core.vt
        pinned = np.concatenate([core.pinned, np.zeros((core.n_cells, components - core.pinned.shape[1]), dtype=bool)],
                                axis=1)
        gradient = np.where(pinned, weights, extended - response) / core.scale
        spectra = np.stack([self._spectra(omega, *row) for row in
                            zip(gradient[..., 1], gradient[..., 2], gradient[..., 0] / core.cell_area)], axis=1)
        variance = np.sum(np.abs(gradient[..., 0] / core.cell_area) ** 2 * self._dopants, axis=1)
        return NoisePoint(spectra, admittance, variance)

    def _spectra(self, omega, g_n, g_p, g_charge):
        """(6 parts,) of one terminal's sensitivities per site."""
        core = self.core
        lo, hi = core.face_lo, core.face_hi
        spectra = np.zeros(6)
        steps = [g[lo] - g[hi] for g in (g_n, g_p)]
        frequency = omega / (2.0 * math.pi)
        for carrier, (faces, _, drift) in enumerate(self._motion):   # before the avalanche term joins the steps
            power = 0.5 * drift * steps[carrier][faces]
            site = _gather(lo[faces], power, core.n_cells) + _gather(hi[faces], power, core.n_cells)
            carriers = self._carriers[carrier]
            present = carriers > 0.0
            spectra[FLICKER_N + carrier] = np.sum(np.abs(site[present]) ** 2 / carriers[present]) / frequency
        pair = g_n + g_p
        if self._impact is not None:
            faces, pairs, slope_n, slope_p = self._impact
            both = -0.5 * (pair[lo[faces]] + pair[hi[faces]])
            steps[0][faces] += slope_n * both
            steps[1][faces] += slope_p * both
            spectra[PAIRS] += 2.0 * np.sum(pairs * np.abs(both) ** 2)
        for carrier, (faces, total, _) in enumerate(self._motion):
            spectra[MOTION] += 2.0 * np.sum(total * np.abs(steps[carrier][faces]) ** 2)
        spectra[PAIRS] += 2.0 * np.sum(self._pairs * np.abs(pair) ** 2)
        if self._light is not None:
            spectra[LIGHT] = 2.0 * np.sum(self._light * np.abs(pair) ** 2)
        if self._traps is not None:
            sites, relax_n, relax_p, events_n, events_p = self._traps
            back = ((g_charge[sites] - relax_n * g_n[sites] + relax_p * g_p[sites])
                    / (1j * omega + relax_n + relax_p))   # one more electron held
            spectra[TRAPS] = 2.0 * np.sum(events_n * np.abs(g_n[sites] + back) ** 2
                                          + events_p * np.abs(g_p[sites] - back) ** 2)
        return spectra

    def _transposed_solve(self, pattern, data, row_norm, loads, factor):
        """(size, k) solutions Y of A^T Y = loads. A = D A_s (D = row_norm, A_s = data): A_s^T (D Y) = loads."""
        if self.transposes and factor is not None:
            solved = factor.solve_host_block(loads, transpose=True)
            if self.core.quantum is not None:   # as the direct solve: one refinement
                residual = np.stack([column - _gather(pattern.indices, data * image[pattern.slot_rows], pattern.size)
                                     for column, image in zip(loads.T, solved.T)], axis=1)
                solved = solved + factor.solve_host_block(residual, transpose=True)
            return solved / row_norm[:, None]
        if self._transposed is None:   # CSR of A^T: the entries of A by column, rows ascending
            order = np.argsort(pattern.indices, kind='stable')
            counts = np.bincount(pattern.indices, minlength=pattern.size)
            self._transposed = (order, np.concatenate([[0], np.cumsum(counts)]).astype(pattern.indptr.dtype),
                                pattern.slot_rows[order].astype(pattern.indices.dtype), np.repeat(
                                    np.arange(pattern.size, dtype=pattern.indices.dtype), counts))
        order, indptr, indices, slot_rows = self._transposed
        values = data[order]
        scale = np.add.reduceat(np.abs(values), indptr[:-1])
        scale = np.where(scale > 0.0, scale, 1.0)
        values /= scale[slot_rows]
        previous, self._factor = self._factor, None
        self._factor = self.core.linear_solver.factorize_values(values, indptr, indices, real=False, previous=previous,
                                                                defer_check=False)
        self.factorizations += 1
        scaled = loads / scale[:, None]
        solved = np.asarray(self._factor.solve_host_block(scaled), dtype=np.complex128)
        if self.core.quantum is not None:
            residual = np.stack([column - _gather(slot_rows, values * image[indices], pattern.size)
                                 for column, image in zip(scaled.T, solved.T)], axis=1)
            solved = solved + self._factor.solve_host_block(residual)
        return solved / row_norm[:, None]

    def release(self) -> None:
        """Free the factor of A^T."""
        release_factor(self._factor)
        self._factor = None


def _gather(slots, values, size):
    """Complex bincount."""
    return np.bincount(slots, values.real, size) + 1j * np.bincount(slots, values.imag, size)


def _two_step(fill_n, fill_p, n, p, n_1, p_1):
    """Spectrum / 2 [per second and per trap x capture coefficient] of the pairs through a trap in steady state
    (header); fill_n, fill_p = N c_n, N c_p."""
    relax_n, relax_p = fill_n * (n + n_1), fill_p * (p + p_1)
    total = relax_n + relax_p
    total = np.where(total > 0.0, total, 1.0)
    filled, empty = (fill_n * n + fill_p * p_1) / total, (fill_n * n_1 + fill_p * p) / total
    return ((fill_n * (n * empty + n_1 * filled)) * (relax_p / total) ** 2
            + (fill_p * (p * filled + p_1 * empty)) * (relax_n / total) ** 2)


# ---- results of the monitors ----
def _points(physics, name):
    """(frequencies [Hz], NoisePoints, column of the terminal, its mirror factor) of the solved sweep."""
    points = [point for point in sorted(physics.small_signal_points, key=lambda point: point.frequency)
              if point.noise is not None]
    if not points:
        raise ValueError(f"drift_diffusion '{physics.name}': no noise was solved (a frequency_response study fills it)")
    return (np.array([point.frequency for point in points]), [point.noise for point in points],
            physics.noise_terminals.index(name), physics.mirror_factor(physics.terminal_member(name)))


def noise_spectra(physics, terminal, hooge=(0.0, 0.0), input_terminal='') -> dict:
    """Short-circuit current noise of the contact or gate `terminal` over the solved frequencies: frequency, {part:
    one-sided spectrum} (PARTS + flicker for the Hooge parameters of electrons, holes, total), thermal (4 k T Re Y),
    current (DC, 0 for a gate) and input_referred = total / |Y_terminal,input|^2 with an `input_terminal`; the
    unfolded device (independent halves: spectra x mirror factor, as Y)."""
    frequencies, points, column, factor = _points(physics, terminal)
    core = physics.system
    spectra = np.stack([point.spectra[:, column] for point in points], axis=1) * factor
    parts = dict(zip(PARTS, spectra))
    parts['flicker'] = hooge[0] * spectra[FLICKER_N] + hooge[1] * spectra[FLICKER_P]
    parts['total'] = sum(parts.values())
    admittance = np.stack([point.admittance[column] for point in points]) * factor   # (frequencies, terminals)
    names = core.contact_names + core.gate_names
    kind, region, _ = physics.small_signal_terminal(terminal)
    result = {'frequency': frequencies, 'parts': parts, 'current': sum(physics.contact_currents(region))
              if kind == 'contact' else 0.0,
              'thermal': 4.0 * K_B * core.reference_temperature * admittance[:, names.index(terminal)].real}
    if input_terminal:
        with np.errstate(divide='ignore'):
            result['input_referred'] = parts['total'] / np.abs(admittance[:, names.index(input_terminal)]) ** 2
    return result


def dopant_spread(physics, terminal, input_terminal) -> dict:
    """Spread from random dopants over the solved frequencies: sigma_I of the current of `terminal`, transconductance
    |Y_terminal,input| and sigma_V = sigma_I / it, the spread of the input voltage at fixed current; planar 2D: of a
    device of the physics' thickness."""
    frequencies, points, column, factor = _points(physics, terminal)
    core = physics.system
    planar = physics.current_unit != 'A'
    if planar and physics.thickness is None:
        raise ValueError(f"drift_diffusion '{physics.name}': dopant_spread needs the setting thickness (the width of "
                         'planar 2D device along z): a wider device averages over more dopants')
    width = physics.thickness if planar else 1.0
    names = core.contact_names + core.gate_names
    gain = np.abs([point.admittance[column, names.index(input_terminal)] for point in points]) * factor * width
    sigma = np.sqrt(np.array([point.dopant_variance[column] for point in points]) * factor * width)
    with np.errstate(divide='ignore', invalid='ignore'):
        return {'frequency': frequencies, 'sigma_I': sigma, 'transconductance': gain, 'sigma_V': sigma / gain}
