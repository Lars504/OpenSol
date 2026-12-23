"""Absorbed power density of NonlinearHarmonicPhysics for the EM loss protocol (em_heat_joule): the channels' linear
q_abs without their lagged Kerr / carrier permittivity part, plus the exact nonlinear (TPA) and free-carrier absorption
of the applied bulk and sheet terms on the stored fields (arrays of the run backend)."""
# Picard puts the bulk Kerr / carrier diagonal into each channel operator lagged (FDFDPhysics.extra_permittivity), so
# a channel q_abs holds -Im(delta eps) |E|^2 of the face-collocated fields; newton keeps those terms in the rhs and
# q_abs holds none. Both are replaced by q_nl = -sum_k (omega_k / 2) Im(conj(E_k) . P_k) per cell of every applied term
# (pump_depleted: the whole table, so Im chi3 of FWM / THG and their back-action count as well as SPM / XPM; the
# Kleinman-real part cancels per cell) and the carrier polarisation (centre fields of the store); sheet terms (rhs only
# in both methods) add their site work per tap in the tap's cell (sheets.sheet_site_absorption). The sum over the
# cells times the cell areas is exactly -sum_k W_k = nonlinear_absorption + free_carrier_absorption (the scalars),
# whatever the iteration method; a tensor without full permutation symmetry (power_exchange_imbalance > 0) adds its
# non-conserved exchange to it. Undepleted: 0 (no back-action, so -sum W would count the generated power).
from ...core.backend import array_module_of
from ...core.constants import DTYPE
from ..em.harmonic import absorbed_power_ez, absorbed_power_hz
from .mixing import POLARIZATION_COMPONENTS
from .sheets import sheet_site_absorption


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
