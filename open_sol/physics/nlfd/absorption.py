"""Absorbed power density of NonlinearHarmonicPhysics for the EM loss protocol (em_heat_joule): the channels' linear
q_abs without their lagged Kerr / carrier permittivity part, plus the exact nonlinear (TPA) and free-carrier absorption
of the applied bulk and sheet terms on the stored fields (arrays of the run backend); and the rate of the electron-hole
pairs that two-photon absorption makes (em_semiconductor_two_photon_generation)."""
# Picard puts the bulk Kerr / carrier diagonal into each channel operator lagged (FDFDPhysics.extra_permittivity), so
# a channel q_abs holds -Im(delta eps) |E|^2 of the face-collocated fields; newton keeps those terms in the rhs and
# q_abs holds none. Both are replaced by q_nl = -sum_k (omega_k / 2) Im(conj(E_k) . P_k) per cell of every applied term
# (pump_depleted: the whole table, so Im chi3 of FWM / THG and their back-action count as well as SPM / XPM; the
# Kleinman-real part cancels per cell) and the carrier polarisation (centre fields of the store); sheet terms (rhs only
# in both methods) add their site work per tap in the tap's cell (sheets.sheet_site_absorption). The sum over the
# drawn cells (no mirror ghosts) times the cell areas is exactly -sum_k W_k = nonlinear_absorption +
# free_carrier_absorption (the scalars), whatever the iteration method; a tensor without full permutation symmetry
# (power_exchange_imbalance > 0) adds its non-conserved exchange to it. Undepleted: 0 (no back-action, so -sum W
# would count the generated power).
#
# Pair rate: a two-photon transition takes two photons, whichever channels they come from, so
#   G = sum_k q_k / (2 hbar omega_k),   q_k = -(omega_k / 2) Im(conj(E_k) . P_k) over the photon-pair terms only:
# degenerate q / (2 hbar omega); a pair of one photon of channel a and one of b: q_a = G hbar omega_a, q_b = G hbar
# omega_b, so G = (q_a + q_b) / (hbar omega_a + hbar omega_b). Photon-pair terms = chi(3) terms with exactly one
# conjugated source (two photons in, two out: SPM, XPM, FWM). Their real parts keep the photon number and cancel in the
# sum over channels. THG / TFG (three in, one out) keep no such count, and linear, free-carrier and chi(2) loss make no
# pairs: none of them enters. The Raman part of a term (MixingTerm.parts) has a complex value, but only moves photons
# from one channel to a lower one: it is taken out of the photon-pair terms (its pair rate would cancel in the sum up to
# round-off) and stays in the heat, where the photons' energy difference is the phonons' share.
from ...core.backend import array_module_of
from ...core.constants import DTYPE, HBAR
from ..em.harmonic import absorbed_power_ez, absorbed_power_hz
from .mixing import POLARIZATION_COMPONENTS, instantaneous_terms, raman_terms
from .sheets import sheet_site_absorption
from .sources import delivered_power, polarization_density

RAMAN_FLOOR = 1e-9   # raman_exchange: smallest exchange, relative to the reactive one, its imbalance is relative to


def extra_permittivity_loss(physics):
    """float32 full-grid [W/m^3] share of a channel's q_abs from its extra_permittivity (the q_abs formula with that
    change only), None without one."""
    extra = physics.extra_permittivity
    if extra is None or physics.system is None or physics.solution is None:
        return None
    box, values = extra
    shape = physics.solution.shape
    xp = physics.xp
    full = []   # Im of the change (the q_abs formula reads nothing else)
    for part in values:
        array = xp.zeros(shape, dtype=xp.float64)
        if part is not None:
            array[(...,) if box is None else box] = xp.asarray(part).imag
        full.append(array)
    system = physics.system
    if system.polarization == 'ez':
        return absorbed_power_ez(system.omega, full[0], physics.solution)
    ex_faces, ey_faces = physics.face_fields()
    return absorbed_power_hz(system.omega, full[0], full[1], ex_faces, ey_faces, system.periodic_x, system.periodic_y)


def _add_work_density(total, omega, field, density):
    """total -= (omega / 2) Im(conj(E) . P) per cell (float64 full grid)."""
    xp = array_module_of(total)
    for component, values in density.items():
        total -= (0.5 * float(omega)) * (xp.conj(field[component]) * values).imag


def carrier_density(nl, target):
    """Free-carrier polarisation density {component: complex128 full grid} of channel `target` on the stored fields,
    None without carriers."""
    if nl.free_carriers is None:
        return None
    store = nl.store
    indices = set(nl.free_carriers.source_indices) | {target}
    fields = {index: store.centre_vector(index) for index in indices}
    density = {component: store.xp.zeros(store.shape, dtype=store.xp.complex128)
               for component in POLARIZATION_COMPONENTS[nl.channels[target].polarization]}
    nl.free_carriers.add_density(target, fields, density)
    return density


def nonlinear_absorption_density(nonlinear_physics):
    """float64 full-grid [W/m^3] -sum_k work density of every applied bulk / sheet term and the free-carrier
    polarisation on the stored fields (the phasors' cached densities); 0 undepleted."""
    nl = nonlinear_physics
    store = nl.store
    xp = store.xp
    total = xp.zeros(store.shape, dtype=xp.float64)
    if nl.coupling_mode != 'pump_depleted':
        return total
    sheets = {sheet.name: sheet for sheet in nl.sheets}
    for target, source in nl._sources.items():
        channel = nl.channels[target]
        field = store.centre_vector(target)
        if field is None:
            continue
        _add_work_density(total, channel.omega, field, source.density())   # bulk terms + carriers
        sites = source.sheet_sites()
        if sites:
            total += sheet_site_absorption(sites, sheets, store.grid_fields(target), channel.omega, nl.cell_area, xp,
                                           store.wrap_factors[target])
    return total


def absorbed_power_density(nonlinear_physics, out):
    """Fill float32 full-grid `out` [W/m^3] with sum over channels (q_abs - extra_permittivity_loss) +
    nonlinear_absorption_density (the take_absorbed_power value)."""
    out.fill(0)
    for physics in nonlinear_physics.channel_physics:
        q_abs = physics.take_absorbed_power()
        if q_abs is None:
            continue
        out += q_abs
        lagged = extra_permittivity_loss(physics)
        if lagged is not None:
            out -= lagged
    out += nonlinear_absorption_density(nonlinear_physics).astype(DTYPE)
    return out


def photon_pair_terms(terms):
    """The chi(3) terms among MixingTerms that take two photons and give two (exactly one conjugated source), without
    their Raman part (header)."""
    return instantaneous_terms(term for term in terms
                               if term.order == 3 and sum(1 for _, conjugate in term.sources if conjugate) == 1)


def raman_exchange(nonlinear_physics):
    """(heat, imbalance) of the Raman part of every table term of the bulk media on the stored fields: heat = -sum_k W_k
    [W/m] left to the lattice; imbalance = |sum_k W_k / omega_k| / sum_k |W_k / omega_k| (0: photon number kept; the
    denominator at least RAMAN_FLOOR of the reactive exchange: no ratio of two round-offs; host syncs)."""
    nl = nonlinear_physics
    store = nl.store
    media = {medium.name: medium for medium in nl.media}
    powers, photons, reactive = [], [], 0.0
    for target, source in nl._diagnostic_sources.items():
        terms = raman_terms(source.bulk_terms)
        field = store.centre_vector(target)
        if not terms or field is None:
            continue
        omega = nl.channels[target].omega
        fields = {index: store.centre_vector(index) for index in {index for term in terms for index, _ in term.sources}}
        density = polarization_density(terms, fields, media, source.components, store.shape, store.xp)
        powers.append(delivered_power(omega, field, density, nl.cell_area))
        photons.append(powers[-1] / omega)
        reactive += 0.5 * sum(nl.cell_area.integral(store.xp.abs(field[component] * values))
                              for component, values in density.items())
    moved = max(sum(abs(rate) for rate in photons), RAMAN_FLOOR * reactive)
    return 0.0 - sum(powers), abs(sum(photons)) / moved if moved > 0.0 else 0.0


def makes_pairs(nonlinear_physics):
    """True when an applied photon-pair term of a bulk medium has a complex chi(3) (two-photon absorption)."""
    return nonlinear_physics.coupling_mode == 'pump_depleted' and any(
        complex(value).imag != 0.0 for source in nonlinear_physics._sources.values()
        for term in photon_pair_terms(source.bulk_terms) for _, _, value in term.components)


def pair_rate(terms_by_target, channels, fields, media, shape, xp):
    """float64 full-grid [1/(m^3 s)] sum_k q_k / (2 hbar omega_k) of {target channel index: photon_pair_terms} from the
    centre vectors fields[channel index] and media {name: BulkMedium} (header comment; not clipped)."""
    total = xp.zeros(shape, dtype=xp.float64)
    for target, terms in terms_by_target.items():
        field = fields.get(target)
        if field is None or not terms:
            continue
        density = polarization_density(terms, fields, media, POLARIZATION_COMPONENTS[channels[target].polarization],
                                       shape, xp)
        _add_work_density(total, 0.5 / HBAR, field, density)   # (omega / 2) / (2 hbar omega) = 1 / (4 hbar)
    return total


def pair_generation_density(nonlinear_physics, out):
    """Fill float32 full-grid `out` with the electron-hole pair rate [1/(m^3 s)] of the bulk media's two-photon
    absorption on the stored fields; 0 where the sum is negative (round-off; a process factor != 1 can also make the
    interference of FWM exceed the direct terms)."""
    nl = nonlinear_physics
    store = nl.store
    terms = {target: photon_pair_terms(source.bulk_terms) for target, source in nl._sources.items()}
    indices = {index for group in terms.values() for term in group for index, _ in term.sources} | set(terms)
    fields = {index: store.centre_vector(index) for index in indices}
    rate = pair_rate(terms, nl.channels, fields, {medium.name: medium for medium in nl.media}, store.shape, store.xp)
    out[...] = store.xp.maximum(rate, 0.0)
    return out
