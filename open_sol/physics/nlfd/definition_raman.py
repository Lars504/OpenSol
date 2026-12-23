"""Raman response of the chi3_medium feature of em_fdfd_nonlinear: its params, the split of the given chi(3) into an
instantaneous and a delayed part, and its validation (imported by definition.py; the physics is in raman.py)."""
import math

from ...core.constants import C0
from ...core.raman import SILICA_RAMAN_FRACTION, SILICA_RAMAN_TIMES
from ...model.schema import Issue, Param, refusal_issue
from ..em.library_nonlinear import MATERIAL_CHOICE, raman_library_data
from .mixing import build_mixing_table
from .raman import MILLER_RAMAN_CONSEQUENCE, MILLER_RAMAN_MESSAGE, crystal_raman, glass_raman, pair_gains

OFF, GLASS, CRYSTAL = 'off', 'glass', 'crystal'
_GLASS = (('raman', (GLASS,)),)
_CRYSTAL = (('raman', (CRYSTAL,)),)
RAMAN_NEEDS_INDEX = (('raman', (CRYSTAL, MATERIAL_CHOICE)),)   # visible_if of background_index
_LISTED_PAIRS = 6          # channel pairs named in the info line, largest gain first
_LINE_REACH = 3.0          # detuning [linewidths] beyond which a pair misses a crystal's line (3 % of the gain left)

RAMAN_PARAMS = (
    Param('raman', 'choice', OFF, label='Raman response', choices=(OFF, GLASS, CRYSTAL, MATERIAL_CHOICE),
          choice_labels=((OFF, 'None (instantaneous response)'), (GLASS, 'Glass (share of the Kerr index)'),
                         (CRYSTAL, 'Crystal line (silicon, germanium, diamond)'),
                         (MATERIAL_CHOICE, 'From the material (library data)')),
          help='Delayed response of the lattice: H(w_a - w_b), H(0) = 1, on the frequency differences of the waves in '
               'SPM / XPM / FWM terms (none in THG / TFG). Im H moves photons from the higher to the lower of two '
               'channels: stimulated Raman scattering, photon number kept, the energy difference is heat. The gain is '
               'an XPM term: both waves as driven channels and coupling_mode pump_depleted; undepleted has only the '
               'FWM (CARS / CSRS) part. No spontaneous scattering: the Stokes wave needs a source. glass: '
               'raman_fraction of the given Re chi3 (n2 stays the total SPM value), isotropic tensor. crystal: one '
               'threefold phonon line of the diamond structure (tensors |eps_ijk|, turned by orientation), tensor '
               'cubic or general, in addition to the given chi3; it leaves n2 along a cube axis unchanged and adds a '
               "little along <110> (validation info). material: the library's data (silica, silicon). Overridable "
               'refusal with miller_scaling. The FWM part also takes fwm_scale.',
          tip='Lets the vibrations of the material respond to the beating of two waves: the wave of lower frequency is '
              'amplified by the other one. Needs two driven channels and the pump-depleted coupling mode.\n\n- Glass: '
              'a broad response, a share of the Kerr index.\n- Crystal line: one narrow line, given by its gain '
              'coefficient; the two wavelengths must differ by exactly this shift.'),
    Param('raman_fraction', 'float', SILICA_RAMAN_FRACTION, label='Raman fraction', unit='1', min=0.0, max=1.0,
          visible_if=_GLASS,
          help='f_R: delayed share of the total Kerr response of linearly polarised light (silica 0.18); instantaneous '
               'processes such as THG keep 1 - f_R. Gain: g_R = 2 w_s n2 f_R |Im H| / c. 0: as raman off.',
          tip='Share of the Kerr index that comes from the vibrations of the glass: 0.18 for silica.'),
    Param('raman_oscillation_time', 'float', SILICA_RAMAN_TIMES[0], label='Oscillation time', unit='s', min=0.0,
          min_exclusive=True, visible_if=_GLASS,
          help='tau1 of h(t) ~ exp(-t / tau2) sin(t / tau1) (silica 12.2e-15): shift ~1 / (2 pi tau1).',
          tip='Sets the frequency difference with the largest gain: 12.2 femtoseconds for silica (about 13 THz).'),
    Param('raman_decay_time', 'float', SILICA_RAMAN_TIMES[1], label='Decay time', unit='s', min=0.0,
          min_exclusive=True, visible_if=_GLASS,
          help='tau2 of h(t) (silica 32e-15): full width of the gain 1 / (pi tau2).',
          tip='How long the vibration lasts: 32 femtoseconds for silica. A shorter time gives a broader gain.'),
    Param('raman_depolarized', 'float', 0.0, label='Depolarised share', unit='1', min=0.0, max=1.0, visible_if=_GLASS,
          help='d of R_ijkl ~ (1 - d) delta_ij delta_kl + (d / 2)(delta_ik delta_jl + delta_il delta_jk): crossed '
               'fields gain d / 2 of parallel ones, both with the one H (approximation: in silica the depolarised '
               'spectrum peaks at a lower shift). 0: P ~ E (h * E.E), no gain between crossed polarisations.',
          tip='Lets waves of crossed polarisation amplify each other a little: they get half of this share of the gain '
              'of parallel ones. In glass this is small; 0 leaves it out.'),
    Param('raman_gain', 'float', None, label='Raman gain coefficient', unit='m/W', min=0.0, min_exclusive=True,
          optional=True, visible_if=_CRYSTAL,
          help='g_R (required): dI_s / dz = g_R I_p I_s at line centre for light with the full Raman efficiency '
               '(silicon: fields crossed along two cube axes, or parallel along <110>); g ~ w_s. Silicon at 1.55 um '
               '~1e-10 to 2e-10 (published 4e-11 to 8e-10).',
          tip='How strongly the pump amplifies the wave at the exact shift, in metres per watt: about 1e-10 (10 '
              'centimetres per gigawatt) for silicon at 1550 nm, known only to a factor of a few.'),
    Param('raman_wavelength', 'float', None, label='Wavelength of the gain', unit='m', min=0.0, min_exclusive=True,
          optional=True, visible_if=_CRYSTAL,
          help='Vacuum wavelength of the amplified (Stokes) wave raman_gain holds for; empty = reference_wavelength, '
               'else the first input channel.',
          tip='Wavelength of the amplified wave at which the gain coefficient was measured; empty means the first '
              'input channel.'),
    Param('raman_frequency', 'float', 15.6e12, label='Raman shift', unit='Hz', min=0.0, min_exclusive=True,
          visible_if=_CRYSTAL,
          help='Shift Omega_R / 2 pi of the line (silicon 15.6e12, 521 1/cm). The channels must differ by it to a '
               'fraction of raman_linewidth: give their wavelengths with 6 digits.',
          tip='Frequency of the crystal vibration: 15.6 THz for silicon. The two wavelengths have to differ by exactly '
              'this frequency.'),
    Param('raman_linewidth', 'float', 105e9, label='Raman linewidth', unit='Hz', min=0.0, min_exclusive=True,
          visible_if=_CRYSTAL,
          help='Full width at half height of the gain (silicon ~105e9 at 300 K).',
          tip='Width of the Raman line: about 105 GHz for silicon at room temperature.'),
)


def raman_type(values):
    """'off' | 'glass' | 'crystal' of resolved chi3_medium values with library data filled in (off: f_R = 0 too)."""
    kind = values.get('raman', OFF)
    return OFF if kind == GLASS and values['raman_fraction'] == 0.0 else kind


def instantaneous_chi3(values, chi_xxxx):
    """The part of the given chi_xxxx that stays instantaneous: a glass gives the share f_R of its real part away."""
    if raman_type(values) != GLASS:
        return chi_xxxx
    return complex((1.0 - values['raman_fraction']) * chi_xxxx.real, chi_xxxx.imag)


def raman_response(values, chi_xxxx, reference_omega, rotation):
    """raman.RamanResponse of resolved values (chi_xxxx as given; n0 = 1 for strength n2_beta: scaled per cell like the
    tensor), None without one; ValueError for values that make none."""
    kind = raman_type(values)
    if kind == OFF:
        return None
    if kind == GLASS:
        if values['tensor'] != 'isotropic':
            raise ValueError("raman 'glass' is an isotropic response: set tensor 'isotropic' (a crystal: raman "
                             "'crystal')")
        if not chi_xxxx.real > 0.0:
            raise ValueError("raman 'glass' needs n2 > 0 (Re chi3 > 0): it is a share of the Kerr response, and a "
                             'negative one would amplify the higher frequency')
        return glass_raman(chi_xxxx.real, values['raman_fraction'],
                           (values['raman_oscillation_time'], values['raman_decay_time']), values['raman_depolarized'])
    if values['tensor'] == 'isotropic':
        raise ValueError("raman 'crystal' depends on the crystal axes: set tensor 'cubic' and its orientation")
    if values['raman_gain'] is None:
        raise ValueError("raman 'crystal' needs raman_gain (g_R in m/W)")
    index = 1.0
    if values['strength'] == 'chi3':
        if values['background_index'] is None:
            raise ValueError("raman 'crystal' with strength 'chi3' needs background_index (it turns raman_gain into a "
                             'susceptibility)')
        index = values['background_index']
    stokes_omega = (reference_omega if values['raman_wavelength'] is None
                    else 2.0 * math.pi * C0 / values['raman_wavelength'])
    return crystal_raman(values['raman_gain'], stokes_omega, values['raman_frequency'], values['raman_linewidth'],
                         rotation, index)


def raman_issues(spec, path, selection, asked, values, channels, medium, chi_real, pump_depleted):
    """Issues of a medium with a Raman part (medium: its MediumTensor as given to the build, asked: the raman choice as
    set, chi_real: Re chi_xxxx at the medium's scale): library source, gain per channel pair, line missed by the
    channels, static part of a crystal, undepleted mode, Miller's rule."""
    issues = []
    if asked == MATERIAL_CHOICE:
        name, data = raman_library_data(spec, selection)
        issues.append(Issue('info', path, f"library Raman data of '{name}'. Uncertainty: {data.uncertainty}. Source: "
                                          f'{data.reference}'))
    if values['miller_scaling']:
        issues.append(refusal_issue(spec, path, MILLER_RAMAN_MESSAGE, MILLER_RAMAN_CONSEQUENCE))
    if not pump_depleted:
        issues.append(Issue('warning', path, "the undepleted mode has no Raman gain or loss (an XPM term; only the "
                                             "Raman part of FWM products acts): use coupling_mode 'pump_depleted'"))
    known_index = values['strength'] != 'chi3' or values['background_index'] is not None
    index = values['background_index'] if values['strength'] == 'chi3' and known_index else 1.0
    gains = sorted(pair_gains(build_mixing_table(channels, [medium]), index), key=lambda pair: -abs(pair[3]))
    if gains:
        listed = '; '.join(f'{channels[lower].name} from {channels[higher].name} ({difference * 1e-12:.5g} THz apart) '
                           f'{gain:.3g}' for lower, higher, difference, gain in gains[:_LISTED_PAIRS])
        more = f'; {len(gains) - _LISTED_PAIRS} more pairs' if len(gains) > _LISTED_PAIRS else ''
        issues.append(Issue('info', path, 'Raman gain [m/W] for fields along the axes'
                                          + ('' if known_index else ' (x 1 / n^2, no background_index)')
                                          + f': {listed}{more}. The higher frequency loses the same number of photons'))
    else:
        issues.append(Issue('info', path, 'no two channels of different frequency exchange photons through the Raman '
                                          'response: only its static part (self-phase modulation) and FWM act'))
    if raman_type(values) != CRYSTAL:
        return issues
    static = float(max(medium.raman.tensor[axis, axis, axis, axis] for axis in range(3))) * 2.0 / 3.0
    if static > 0.0 and chi_real > 0.0:
        issues.append(Issue('info', path, f'the static part of the Raman line adds up to {static / chi_real:.2g} of '
                                          'the given Re chi_xxxx to the SPM along the model axes'))
    issues.extend(_line_issues(path, values, channels, gains))
    return issues


def _line_issues(path, values, channels, gains):
    """Whether the frequency differences of the channels meet a crystal's narrow line, with polarisations it couples."""
    line, width = values['raman_frequency'], values['raman_linewidth']
    if not gains:
        return []
    lower, higher, difference, gain = min(gains, key=lambda pair: abs(pair[2] - line))
    detuning = (difference - line) / width
    pair = f'{channels[higher].name} - {channels[lower].name} = {difference * 1e-12:.6g} THz'
    if abs(detuning) <= _LINE_REACH and gain == 0.0:
        return [Issue('warning', path, f'{pair} meets the Raman line, but these polarisations do not excite the phonon '
                                       'for this orientation (no gain between them): turn the crystal or change a '
                                       'polarisation')]
    if abs(detuning) <= _LINE_REACH:
        return [Issue('info', path, f'{pair} lies {detuning:+.2g} linewidths from the Raman line: '
                                    f'{100.0 / (1.0 + 4.0 * detuning ** 2):.3g} % of the peak gain')]
    pump = max(channel.omega for channel in channels if channel.rank == 0) / (2.0 * math.pi)
    stokes = f' (Stokes wavelength of the highest input: {C0 / (pump - line) * 1e9:.7g} nm)' if pump > line else ''
    return [Issue('warning', path, f'no two channels meet the Raman line at {line * 1e-12:.6g} THz, {width * 1e-9:.4g} '
                                   f'GHz wide: the nearest pair {pair} is {abs(detuning):.3g} linewidths away, so '
                                   f'there is practically no Raman gain{stokes}')]
