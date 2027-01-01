"""What the undepleted solve leaves out: the power that the conversion takes from each channel, as a share of the power
that the sources of the channel send in, and the warning that says so (shared with the undepleted harmonics of em3d)."""
# An undepleted solution puts out W_k = (omega_k / 2) sum A Im(conj(E_k) . P_k) in a generated channel, exactly the
# outgoing + absorbed power of that channel, while the channel that feeds it gives nothing: the table terms it leaves
# out would take W_j < 0 there (sum_k W_k = 0 for real tensors with full permutation symmetry). Nothing bounds W_k, so a
# strong pump or a sharp resonance gives more light than comes in. share = |W_j left out| / P_j is the size of the
# error, by first order in it: with the back-action the second harmonic is lower by
#   2/3 share  in one phase-matched pass (tanh^2(x) / x^2 = 1 - 2/3 x^2, share = x^2);
#   share kappa / kappa_1  at a resonance of energy rate kappa that the pump enters at rate kappa_1 (stored energy U = 4
#              kappa_1 P / kappa^2, the conversion adds share P / U = share kappa^2 / (4 kappa_1) to kappa, P_2w ~ U^2 ~
#              1 / kappa^4): share for one opening, 2 share for two equal ones.
# P_j, per modelled part (a mirror plane halves W and P alike): mode source: its power; line source and Gaussian beam:
# the power sent to each side, times 2 when nonlinear media lie on both sides (not the work of their current, which the
# reflected wave raises or lowers: a tenth of the pump at a resonance that reflects); TFSF plane wave: what crosses the
# cross-section of its box; other sources (points, dipoles) and lines through several media: the work of their current.
# Not judged: a generated channel that feeds a further one (a cascade), and the phase shift of the pump.
import math

from ...core.constants import C0, ETA0
from ..em.fdfd_ports import ModeSourcePhasor
from ..em.fdfd_power_balance import harmonic_source_power, power_balance_skip_reason
from ..em.fdfd_sources import PlaneWavePhasor, SheetCurrentPhasor
from ..em.launched_power import launched_power_result
from ..em.placement import line_mirror_factor

DEPLETION_WARN_SHARE = 0.05   # a few percent: the generated power is then wrong by about 3 to 10 % (header)


def depletion_text(share, moved, incident, unit, channel, *, takes=True, setting, cure):
    """Warning text for a share of the power of `channel` that an undepleted solve leaves out, '' up to
    DEPLETION_WARN_SHARE (also for NaN): moved, incident [unit]; takes: the channel would lose it (else gain); setting =
    what makes the solve undepleted, cure = what includes the depletion."""
    if not share > DEPLETION_WARN_SHARE:
        return ''
    weak = 'What is quoted per pump power, such as P_2w / P_w^2, stays right as the value for a weak pump'
    if takes and share > 1.0:
        return (f'NOT A PHYSICAL RESULT, more light comes out than goes in: the generated light would take {moved:.3g} '
                f'{unit} from {channel}, which brings {incident:.3g} {unit}. {setting} keeps the pump at full strength '
                'whatever it gives away, so a strong pump or a sharp resonance has no limit. Use '
                f'{cure}, or a much weaker pump. {weak}')
    return (f'the pump is too strong for {setting}, which keeps it at full strength: the conversion would '
            f"{'take' if takes else 'add'} {100.0 * share:.3g} % of the power of {channel} ({moved:.3g} of "
            f'{incident:.3g} {unit}), and the generated power is wrong by about that share (2/3 of it '
            f'in a single pass, twice it at a resonance open to two sides). Use {cure}, or a weaker pump. {weak}')


def _nonlinear_sides(source, nonlinear):
    """1, or 2 when nonlinear media or sheets lie on both sides of the line of a SheetCurrentPhasor."""
    axis = 1 if source.axis == 'x' else 0
    line = source.position
    edges = nonlinear.domain.cell_edges()[axis]
    below = any(medium.box[axis].start < line for medium in nonlinear.media)
    above = any(medium.box[axis].stop > line + 1 for medium in nonlinear.media)
    for sheet in nonlinear.sheets:
        places = sheet.positions[:, axis] + float(edges[0])
        below |= bool((places < edges[line]).any())
        above |= bool((places > edges[line + 1]).any())
    return 2 if below and above else 1


def _plane_wave_power(source, physics):
    """Power [W/m] of the incident wave of a PlaneWavePhasor through the height of its box: |E|^2 n cos(theta) / (2
    eta0), n of the cell before the box."""
    system, cell = physics.system, (source.x0 - 1, source.y0)
    eps = system.cell_eps if source.polarization == 'ez' else system.cell_eps_yy
    admittance = complex(eps[cell]) / complex(system.cell_mu[cell])
    index = (complex(eps[cell]) * complex(system.cell_mu[cell])) ** 0.5
    sine = source.bloch_ky * C0 / (float(system.omega) * index.real)
    edges = physics.domain.cell_edges()[1]
    window = physics.domain.physical_window()[1]
    height = float(edges[min(source.y1, window.stop)] - edges[max(source.y0, window.start)])
    return source.amplitude ** 2 * (admittance ** 0.5).real * math.sqrt(max(0.0, 1.0 - sine ** 2)) * height / (
        2.0 * float(ETA0))


def _source_work(source, physics):
    """Power [W/m] that the current of one linear source delivers to the solved field, NaN where the discrete balance
    does not hold (fdfd_power_balance)."""
    system, xp = physics.system, physics.xp
    if power_balance_skip_reason(physics, system) is not None:
        return math.nan
    rhs = xp.zeros(physics.solution.shape, dtype=xp.complex128)
    source.add_to_rhs(rhs, physics, system)
    physics._zero_fixed_rows(rhs, system)
    return float(harmonic_source_power(physics, system, rhs)[0])


def incident_power(nonlinear, index, nonlinear_sources):
    """Power [W/m] that the linear sources of channel `index` send in (module header), 0.0 without one;
    nonlinear_sources = the types of the mixing sources, which do not count."""
    physics = nonlinear.channel_physics[index]
    total = 0.0
    for source in physics.sources:
        if isinstance(source, nonlinear_sources):
            continue
        power = math.nan
        if isinstance(source, ModeSourcePhasor):
            power = source.power
        elif isinstance(source, PlaneWavePhasor):
            power = _plane_wave_power(source, physics)
        elif isinstance(source, SheetCurrentPhasor):
            unfolded = line_mirror_factor(physics.domain, physics.boundary_config, 'y' if source.axis == 'x' else 'x',
                                          source.cells)
            power = launched_power_result(source, physics)['launched_power'] / unfolded * _nonlinear_sides(source,
                                                                                                         nonlinear)
        total += power if math.isfinite(power) else _source_work(source, physics)
    return total


def largest_depletion(nonlinear, left_out, nonlinear_sources):
    """(share, channel name, power it would gain (> 0) or lose [W/m], its incident power [W/m]) of the channel with
    sources that an undepleted solve judges worst; left_out = {channel index: W [W/m] of the terms it leaves out}.
    None without a driven channel; a channel whose incident power is not known or not > 0 is passed over."""
    worst = None
    for index, power in left_out.items():
        incident = incident_power(nonlinear, index, nonlinear_sources)
        if incident > 0.0 and (worst is None or abs(power) / incident > worst[0]):
            worst = abs(power) / incident, nonlinear.channels[index].name, power, incident
    return worst
