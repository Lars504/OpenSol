"""Catalogue of the photonic circuit: every component type and every analysis setting as data (model.schema.Param), so
that a palette, the drawing of a component and its form need nothing else. `catalogue()` is all of it as plain dicts.

One mode and one polarisation per port (parts header). A new component is an entry here and a builder in parts."""
from dataclasses import dataclass

from ..core.model_check import ERROR, MODEL_CHECKS, WARNING
from ..model.schema import Param, _check_params
from ..photonic_link.eye import EITHER, INVERTED, NORMAL, POLARITIES
from . import parts
from .document import LINK, SPECTRUM

OPTICAL, ELECTRICAL = 'optical', 'electrical'
SIDES = ('left', 'right', 'top', 'bottom')
CHIP_TEMPERATURE = 'chip_temperature'    # the one setting a variation may vary
NO_CROSSTALK, SUBSTRATE = 'given', 'substrate'               # choices of thermal_crosstalk
COLD, HOT = 'cold', 'hot'                # choices of thermal_start
GROUPS = ('Light and signals', 'Modulators', 'Guides and couplers', 'Filters', 'Ends and receivers', 'Data')


@dataclass(frozen=True)
class PortInfo:
    """A port: light passes an optical one in both directions; an electrical one is an 'output' or an 'input' of a
    voltage, and one output may drive several inputs."""
    name: str
    label: str
    side: str                            # SIDES: where it is drawn
    kind: str = OPTICAL
    direction: str = 'both'
    tip: str = ''


@dataclass(frozen=True, eq=False)
class ComponentType:
    """An entry of the palette. ports: () with ports_from_file, whose ports are those of the chosen file
    (validation.CheckedCircuit.ports has them for each instance). build(values, parts.BuildContext) -> parts.Part."""
    name: str
    label: str
    group: str
    summary: str
    ports: tuple
    params: tuple
    build: object
    ports_from_file: bool = False
    file_params: tuple = ()              # names of params that hold a file name
    instance_params: tuple = ()          # ((param, component type), ...): params that hold the name of an instance
    temperature: object = None           # parts.TemperatureResponse; None: it does not follow the temperature

    def __post_init__(self):
        if self.group not in GROUPS or any(port.side not in SIDES for port in self.ports):
            raise ValueError(f'component type {self.name!r}: unknown group or side')
        if self.temperature is not None and set(self.temperature.slopes).difference(item.name for item in self.params):
            raise ValueError(f'component type {self.name!r}: a slope of its temperature response is no param')
        _check_params(self.params, f'component type {self.name!r}')


# ---- shared descriptors ----
_IN, _OUT = PortInfo('in', 'In', 'left'), PortInfo('out', 'Out', 'right')
_DRIVE = PortInfo('drive', 'Drive voltage', 'top', ELECTRICAL, 'input',
                  'Connect a bit pattern here. Without one the modulator stays at its bias.')
_LOSS = Param('loss_db', 'float', 0.0, 'Loss', 'dB', min=0.0, tip='Power lost in one pass.')
_GUIDE_LOSS = Param('loss_db_per_m', 'float', 200.0, 'Propagation loss', 'dB/m', min=0.0,
                    tip='Power loss per length. 200 dB/m is 2 dB/cm, usual for a silicon wire.')
_GROUP_INDEX = Param('group_index', 'float', 4.2, 'Group index', min=0.0, min_exclusive=True,
                     tip='Sets the delay and the spacing of resonances. A mode analysis gives it.')
_BIAS = Param('bias', 'float', 0.0, 'Bias voltage', 'V', tip='Constant voltage added to the drive.')
_BANDWIDTH = Param('bandwidth', 'float', None, 'Electrical bandwidth', 'Hz', min=0.0, min_exclusive=True, optional=True,
                   tip='Frequency where the modulation falls by 3 dB (one pole). Empty: no limit.')
_REFLECTANCE = Param('reflectance', 'float', 0.0, 'Reflectance', min=0.0, max=1.0,
                     tip='Fraction of the arriving power that is sent back. 0.001 is -30 dB.')
_INDEX_SLOPE = Param('index_per_kelvin', 'float', 0.0, 'Index change per kelvin', '1/K',
                     tip='Change of the effective index with temperature. A mode analysis at two temperatures gives '
                         'it. Silicon itself has 1.8e-4 1/K at 1550 nm.\n\nWith 0 the temperature changes nothing '
                         'here.')
_PHASE_SLOPE = Param('phase_per_kelvin', 'float', 0.0, 'Phase change per kelvin', 'rad/K',
                     tip='Phase delay added per kelvin: 2*pi*length*(index change per kelvin)/wavelength.\n\nWith 0 '
                         'the temperature changes nothing here.')


def _heat_params(label, power_tip):
    return (Param('heat_power', 'float', 0.0, label, 'W', min=0.0, tip=power_tip),
            Param('thermal_resistance', 'float', None, 'Thermal resistance', 'K/W', min=0.0, min_exclusive=True,
                  optional=True, tip='How much this part warms up per watt of its own heat, above the temperature of '
                                     'the chip. Needed as soon as it has a heat of its own.'))


_HEATER = _heat_params('Heater power', 'Steady electrical power of a heater on this part. For a voltage on a '
                                       'resistance write V**2/R.\n\nThe whole part takes one temperature: split a '
                                       'guide that is heated in one place only.')
_ABSORBED = Param('absorbed_share', 'float', 0.0, 'Absorbed share of the loss', min=0.0, max=1.0,
                  tip='How much of the light lost in the ring turns into heat there. The rest is scattered away. The '
                      'heat warms the ring by the thermal resistance, as its heater does, and moves the resonance. '
                      '0: light does not warm it.\n\nTwo temperatures can be possible in the same light: see Rings '
                      'warmed by light in the settings of the analysis.\n\nThe ring follows the mean light over the '
                      'whole pattern: heat needs microseconds, a bit far less. Heaters are tuned and random chips run '
                      'with 0 only.')


_WHERE_IT_ACTS = (('returning_light', (parts.ACTS,)),)
_LASER_DYNAMICS = (
    Param('returning_light', 'choice', parts.REPORTED, 'Light that comes back', choices=(parts.REPORTED, parts.ACTS),
          choice_labels=((parts.REPORTED, 'Is only reported'), (parts.ACTS, 'Acts on the laser')),
          tip='- Only reported: the laser stays steady.\n'
              '- Acts on the laser: it shifts in wavelength and power, and can become unstable. The data link then '
              'follows the laser in time. The spectrum estimates where this starts. With a linewidth the laser has '
              'noise of its own, also in its power: then leave the intensity noise empty.'
              '\n\nThe values below are those of the laser at the power above. The preset ones are typical for a small '
              'laser near 1550 nm, not those of a certain product.'),
    Param('relaxation_frequency', 'float', 5e9, 'Relaxation frequency', 'Hz', min=0.0, min_exclusive=True,
          visible_if=_WHERE_IT_ACTS,
          tip='The laser rings at this frequency after a disturbance: the peak of its noise or of its modulation '
              'response. It grows as the square root of the power.'),
    Param('damping_factor', 'float', 0.3e-9, 'Damping factor K', 's', min=0.0, min_exclusive=True, optional=True,
          visible_if=_WHERE_IT_ACTS,
          tip='How fast this ringing dies out: damping rate = 1/(carrier lifetime) + K f^2, f the relaxation '
              'frequency. Often 2e-10 to 4e-10 s. A larger one makes the laser more robust. Empty: the smallest one '
              'possible, about 40 times the photon lifetime.'),
    Param('linewidth_enhancement', 'float', 3.0, 'Linewidth enhancement factor', min=-20.0, max=20.0,
          visible_if=_WHERE_IT_ACTS,
          tip='How strongly the gain pulls the wavelength (alpha factor). Mostly 2 to 6. A larger one makes the laser '
              'more sensitive.'),
    Param('photon_lifetime', 'float', 2e-12, 'Photon lifetime', 's', min=0.0, min_exclusive=True,
          visible_if=_WHERE_IT_ACTS,
          tip='How long light stays in the laser: 1/(group velocity * (internal loss + mirror loss)). 1 to 3 ps for '
              'lasers of a few 100 um.'),
    Param('carrier_lifetime', 'float', 0.5e-9, 'Carrier lifetime', 's', min=0.0, min_exclusive=True,
          visible_if=_WHERE_IT_ACTS, tip='Of a small change of the carriers while the laser runs. Mostly 0.2 to 1 ns.'),
    Param('output_share', 'float', 0.4, 'Share of the output', min=0.0, max=1.0, min_exclusive=True,
          visible_if=_WHERE_IT_ACTS,
          tip='How much of the light the laser loses leaves through this output. The way in for returning light is as '
              'wide.\n\nWith two bare facets: half of (mirror loss)/(mirror loss + internal loss). For light lost '
              'between laser and chip add an attenuator.'))


def _section_params(v_pi_tip, table_tip):
    return (
        Param('law', 'choice', 'v_pi', 'Phase from', choices=('v_pi', 'table'),
              choice_labels=(('v_pi', 'Half-wave voltage'), ('table', 'Table over voltage')),
              tip='How the phase follows the voltage.\n\n- Half-wave voltage: proportional, as in lithium niobate.\n'
                  '- Table: index change and loss at given voltages, as in a silicon junction.'),
        Param('v_pi', 'float', 4.0, 'Half-wave voltage', 'V', min=0.0, min_exclusive=True,
              visible_if=(('law', ('v_pi',)),), tip=v_pi_tip),
        Param('length', 'float', 3e-3, 'Phase section length', 'm', min=0.0, min_exclusive=True,
              visible_if=(('law', ('table',)),), tip='Length over which the index change acts.'),
        Param('table', 'table', None, 'Index change and loss',
              columns=(('voltage', 'V'), ('index change', ''), ('loss', 'dB/m')), visible_if=(('law', ('table',)),),
              tip=table_tip))


def _ring_params(length, coupling, drop):
    return (
        Param('resonance_wavelength', 'float', 1.55e-6, 'Resonance wavelength', 'm', min=0.0, min_exclusive=True,
              tip='One of the resonances. The others follow from the length and the group index.'),
        Param('length', 'float', length, 'Round-trip length', 'm', min=0.0, min_exclusive=True,
              tip='Length of the guide once round the ring.'),
        _GROUP_INDEX,
        Param('coupling', 'float', coupling, 'Coupling', min=0.0, max=0.999, min_exclusive=True,
              tip='Power fraction that crosses between bus and ring in one pass.'),
        *((Param('drop_coupling', 'float', coupling, 'Drop coupling', min=0.0, max=0.999, min_exclusive=True,
                 tip='Power fraction that crosses between ring and drop guide in one pass.'),) if drop else ()))


def _ring_modulator_params(drop):
    return (
        *_ring_params(3.14e-5, 0.05 if drop else 0.02, drop),
        Param('law', 'choice', 'shift', 'Tuning from', choices=('shift', 'table'),
              choice_labels=(('shift', 'Frequency shift per volt'), ('table', 'Table over voltage')),
              tip='How the resonance follows the voltage.\n\n- Shift per volt: proportional.\n- Table: index change '
                  'and loss at given voltages, as in a silicon junction.'),
        Param('shift_per_volt', 'float', 5e9, 'Frequency shift per volt', 'Hz/V', visible_if=(('law', ('shift',)),),
              tip='Positive: a higher voltage raises the resonance frequency.'),
        Param('loss_db_per_m', 'float', 3000.0, 'Propagation loss', 'dB/m', min=0.0, visible_if=(('law', ('shift',)),),
              tip='Loss of the guide in the ring. Doped junctions have a few 1000 dB/m.'),
        Param('table', 'table', None, 'Index change and loss',
              columns=(('voltage', 'V'), ('index change', ''), ('loss', 'dB/m')), visible_if=(('law', ('table',)),),
              tip='Rows with rising voltage. The index change is averaged over the whole round trip. The voltages must '
                  'cover the drive and the bias.'),
        _BIAS, _BANDWIDTH, _INDEX_SLOPE, *_HEATER, _ABSORBED)


_FOUR_PORTS = (PortInfo('in', 'In', 'left'), PortInfo('through', 'Through', 'right'),
               PortInfo('add', 'Add', 'right'), PortInfo('drop', 'Drop', 'left'))

# ---- the components ----
_TYPES = (
    # light and signals
    ComponentType(
        'laser', 'Laser', GROUPS[0],
        'Steady light of one wavelength. Light that comes back is reported and may be reflected. It changes the laser '
        'only if you ask for it.',
        (PortInfo('out', 'Out', 'right'),),
        (Param('power', 'float', 1e-3, 'Power', 'W', min=0.0, min_exclusive=True, tip='Power that leaves the laser.'),
         Param('linewidth', 'float', 0.0, 'Linewidth', 'Hz', min=0.0,
               tip='Width of the line from phase noise. It matters where light meets a delayed copy of itself. Then '
                   'also set the symbols to skip.'),
         Param('intensity_noise', 'float', None, 'Intensity noise', 'dB/Hz', max=0.0, optional=True,
               tip='Relative intensity noise, for example -150. Empty: none. It is added at the receivers.'),
         Param('frequency_offset', 'float', 0.0, 'Frequency offset', 'Hz',
               tip='Distance from the frequency of the analysis, for several lasers in one circuit. It is rounded to '
                   'the repetition rate of the pattern; the result states the value used.'),
         _REFLECTANCE,
         Param('feedback_limit', 'float', -40.0, 'Report feedback above', 'dB', max=0.0,
               tip='A warning appears when more light than this comes back, relative to the power sent out. Lasers '
                   'without isolator often become noisy above about -40 dB.'),
         Param('wavelength_per_kelvin', 'float', 0.0, 'Wavelength change per kelvin', 'm/K',
               tip='How the line moves with the temperature of the laser. Around 1e-10 m/K (0.1 nm/K) for distributed '
                   'feedback lasers near 1550 nm. The data link uses it.'),
         Param('power_per_kelvin', 'float', 0.0, 'Power change per kelvin', '1/K',
               tip='As a fraction of the power given above, usually negative. The data link uses it.'),
         *_LASER_DYNAMICS,
         *_heat_params('Waste heat', 'Steady electrical power that does not leave as light. It warms the laser and the '
                                     'parts around it.')),
        parts.light_source, temperature=parts.LASER_TEMPERATURE),
    ComponentType(
        'pattern', 'Bit pattern', GROUPS[0],
        'Pseudo-random bits as a drive voltage with two or four levels. One output can drive several modulators.',
        (PortInfo('out', 'Drive voltage', 'right', ELECTRICAL, 'output'),),
        (Param('levels', 'choice', 2, 'Levels', choices=(2, 4), choice_labels=((2, '2 (on-off)'), (4, '4 (PAM4)')),
               tip='Two levels carry 1 bit per symbol, four levels carry 2.'),
         Param('low', 'float', -1.0, 'Lowest voltage', 'V', tip='Voltage of the lowest level.'),
         Param('high', 'float', 1.0, 'Highest voltage', 'V', tip='Voltage of the highest level.'),
         Param('rise', 'float', 0.3, 'Edge duration', 'symbols', min=0.0, max=1.0,
               tip='Duration of a full edge, as a fraction of the symbol.'),
         Param('shift', 'int', 0, 'Delay', 'symbols',
               tip='Starts the sequence this many symbols later. Give several patterns different values, or they send '
                   'the same bits.')),
        parts.bit_pattern),
    # modulators
    ComponentType(
        'phase_modulator', 'Phase modulator', GROUPS[1],
        'A guide whose phase follows the voltage. With a table it also changes its loss.',
        (_IN, _OUT, _DRIVE),
        (*_section_params('Voltage that shifts the phase by half a wave.',
                          'Rows with rising voltage. The voltages must cover the drive and the bias.'),
         Param('phase', 'float', 0.0, 'Fixed phase', 'rad', tip='Phase delay without voltage.'),
         _LOSS, _BIAS, _BANDWIDTH, _PHASE_SLOPE, *_HEATER),
        parts.phase_modulator, temperature=parts.PHASE_TEMPERATURE),
    ComponentType(
        'mach_zehnder_modulator', 'Mach-Zehnder modulator', GROUPS[1],
        'Two arms that interfere: the voltage turns the light up and down.',
        (_IN, _OUT, _DRIVE),
        (Param('drive', 'choice', 'push_pull', 'Drive', choices=('push_pull', 'single'),
               choice_labels=(('push_pull', 'Push-pull'), ('single', 'One arm')),
               tip='- Push-pull: half the voltage on one arm, minus half on the other. No chirp.\n'
                   '- One arm: the whole voltage on one arm.'),
         *_section_params('Voltage that takes the output from bright to dark, in either drive.',
                          'Of one arm. Rows with rising voltage, covering the bias plus and minus half the drive in '
                          'push-pull, the bias plus the drive otherwise.'),
         Param('bias_phase', 'float', '-pi/2', 'Bias phase', 'rad',
               tip='Phase between the arms without voltage. 0 is bright, pi dark, -pi/2 the middle with rising slope.'),
         Param('extinction_ratio', 'float', None, 'Extinction limit', 'dB', min=0.0, min_exclusive=True, optional=True,
               tip='Largest ratio of bright to dark, limited by uneven splitting. Empty: no limit.'),
         _LOSS, _BIAS, _BANDWIDTH),
        parts.mach_zehnder),
    ComponentType(
        'ring_modulator', 'Ring modulator', GROUPS[1],
        'A ring beside a guide. The voltage moves its resonance across the wavelength of the light.',
        (_IN, _OUT, _DRIVE), _ring_modulator_params(False), parts.ring_modulator_part,
        temperature=parts.RING_TEMPERATURE),
    ComponentType(
        'ring_modulator_add_drop', 'Ring modulator with drop port', GROUPS[1],
        'A ring modulator with a second guide that takes out the light on resonance.',
        (*_FOUR_PORTS, _DRIVE), _ring_modulator_params(True), parts.ring_modulator_part,
        temperature=parts.RING_TEMPERATURE),
    # guides and couplers
    ComponentType(
        'waveguide', 'Waveguide', GROUPS[2], 'A straight guide: delay, phase and loss.',
        (_IN, _OUT),
        (Param('length', 'float', 1e-3, 'Length', 'm', min=0.0),
         Param('effective_index', 'float', 2.35, 'Effective index', min=0.0, min_exclusive=True,
               tip='Of the mode, at the wavelength below. A mode analysis gives it.'),
         _GROUP_INDEX,
         Param('wavelength', 'float', 1.55e-6, 'Wavelength of the indices', 'm', min=0.0, min_exclusive=True),
         _GUIDE_LOSS,
         Param('beta2', 'float', 0.0, 'Dispersion beta2', 's^2/m',
               tip='Change of the group delay with frequency. It rarely matters over a few millimetres.'),
         _INDEX_SLOPE, *_HEATER),
        parts.guide, temperature=parts.GUIDE_TEMPERATURE),
    ComponentType(
        'fibre', 'Fibre', GROUPS[2],
        'Optical fibre with loss, delay and dispersion. Nonlinear effects at high power are not included.',
        (_IN, _OUT),
        (Param('length', 'float', 1e3, 'Length', 'm', min=0.0, min_exclusive=True),
         Param('loss_db_per_m', 'float', 2e-4, 'Loss', 'dB/m', min=0.0, tip='2e-4 dB/m is 0.2 dB/km.'),
         Param('dispersion', 'float', 17e-6, 'Dispersion', 's/m^2',
               tip='17e-6 s/m^2 is 17 ps/(nm km), standard fibre at 1550 nm.'),
         Param('dispersion_slope', 'float', 60.0, 'Dispersion slope', 's/m^3',
               tip='60 s/m^3 is 0.06 ps/(nm^2 km).'),
         Param('group_index', 'float', 1.468, 'Group index', min=0.0, min_exclusive=True, tip='Sets the delay.'),
         Param('wavelength', 'float', 1.55e-6, 'Reference wavelength', 'm', min=0.0, min_exclusive=True,
               tip='Where loss and dispersion are given. The phase of the fibre is zero there: its real optical length '
                   'is not known to a fraction of a wave.')),
        parts.fibre_part),
    ComponentType(
        'directional_coupler', 'Coupler 2 x 2', GROUPS[2], 'Two guides that exchange a fixed part of their light.',
        (PortInfo('in1', 'In 1', 'left'), PortInfo('in2', 'In 2', 'left'), PortInfo('out1', 'Out 1', 'right'),
         PortInfo('out2', 'Out 2', 'right')),
        (Param('coupling', 'float', 0.5, 'Coupling', min=0.0, max=1.0, tip='Power fraction that crosses over.'),
         Param('loss', 'float', 0.0, 'Loss', min=0.0, max=0.999, tip='Power fraction lost.')),
        parts.coupler),
    ComponentType(
        'splitter', 'Splitter 1 x 2', GROUPS[2],
        'Splits light evenly, or joins two inputs. Joined light that is out of step is lost.',
        (_IN, PortInfo('out1', 'Out 1', 'right'), PortInfo('out2', 'Out 2', 'right')),
        (Param('loss', 'float', 0.0, 'Loss', min=0.0, max=0.999, tip='Power fraction lost besides the splitting.'),),
        parts.splitter),
    ComponentType(
        'phase_shifter', 'Phase shifter', GROUPS[2],
        'A fixed phase, for example a heater. With a change per kelvin and a heater power it follows the temperature.',
        (_IN, _OUT), (Param('phase', 'float', 0.0, 'Phase', 'rad', tip='At the reference temperature.'), _LOSS,
                      _PHASE_SLOPE, *_HEATER),
        parts.fixed_phase, temperature=parts.PHASE_TEMPERATURE),
    ComponentType(
        'attenuator', 'Attenuator', GROUPS[2], 'Weakens the light in both directions.',
        (_IN, _OUT), (Param('attenuation', 'float', 3.0, 'Attenuation', 'dB', min=0.0),), parts.attenuator),
    ComponentType(
        'isolator', 'Isolator', GROUPS[2], 'Lets light pass from in to out and blocks the way back.',
        (_IN, _OUT),
        (Param('loss_db', 'float', 0.5, 'Loss', 'dB', min=0.0, tip='Power lost in the forward direction.'),
         Param('isolation', 'float', 30.0, 'Isolation', 'dB', min=0.0, tip='Power lost in the backward direction.')),
        parts.isolator),
    # filters
    ComponentType(
        'reflector', 'Partial reflector', GROUPS[3],
        'A facet or weak mirror that reflects the same at all wavelengths.',
        (_IN, _OUT),
        (Param('reflectance', 'float', 0.3, 'Reflectance', min=0.0, max=1.0,
               tip='Power fraction that is reflected. A cleaved silicon facet has about 0.3.'),
         Param('loss', 'float', 0.0, 'Loss', min=0.0, max=0.999, tip='Power fraction lost.')),
        parts.reflector),
    ComponentType(
        'ring_filter', 'Ring filter', GROUPS[3], 'A ring beside a guide that removes or delays light on resonance.',
        (_IN, _OUT), (*_ring_params(1e-4, 0.05, False), _GUIDE_LOSS, _INDEX_SLOPE, *_HEATER, _ABSORBED),
        parts.ring_filter, temperature=parts.RING_TEMPERATURE),
    ComponentType(
        'ring_filter_add_drop', 'Ring filter with drop port', GROUPS[3],
        'A ring between two guides that moves light on resonance from one to the other.',
        _FOUR_PORTS, (*_ring_params(1e-4, 0.05, True), _GUIDE_LOSS, _INDEX_SLOPE, *_HEATER, _ABSORBED),
        parts.ring_filter, temperature=parts.RING_TEMPERATURE),
    # ends and receivers
    ComponentType(
        'receiver', 'Receiver', GROUPS[4],
        'Photodiode with amplifier: turns light into a current with noise, and gives eye diagram and bit errors.',
        (_IN,),
        (Param('pattern', 'str', None, 'Compare with pattern', optional=True,
               tip='The bit pattern this receiver should see. Empty: the only one in the circuit.'),
         Param('responsivity', 'float', 0.8, 'Responsivity', 'A/W', min=0.0, min_exclusive=True,
               tip='Current per optical power.'),
         Param('bandwidth', 'float', None, 'Bandwidth', 'Hz', min=0.0, min_exclusive=True, optional=True,
               tip='Of the receiver filter. Empty: 0.75 times the symbol rate, as in the test standards.'),
         Param('noise_current', 'float', 15e-12, 'Amplifier noise', 'A/sqrt(Hz)', min=0.0,
               tip='Noise current at the amplifier input. Shot noise is added by itself.'),
         Param('dark_current', 'float', 0.0, 'Dark current', 'A', min=0.0),
         _REFLECTANCE,
         Param('responsivity_per_kelvin', 'float', 0.0, 'Responsivity change per kelvin', '1/K',
               tip='As a fraction of the responsivity given above.'),
         Param('polarity', 'choice', EITHER, 'Sign of the eye', choices=POLARITIES,
               choice_labels=((EITHER, 'Either, found by itself'), (NORMAL, 'Higher symbol, more light'),
                              (INVERTED, 'Higher symbol, less light')),
               tip='A modulator with a falling slope sends more light for a lower symbol: a ring does so on one side '
                   'of its resonance.\n\n- Either: both count as good, as if the receiver or the data could turn the '
                   'sign.\n- The others: the receiver expects this sign. An eye of the other sign is read with every '
                   'symbol turned round, so nearly all bits are wrong with two levels and half of them with four.')),
        parts.detector, instance_params=(('pattern', 'pattern'),), temperature=parts.RECEIVER_TEMPERATURE),
    ComponentType(
        'termination', 'End', GROUPS[4], 'Ends a guide. It absorbs the light, or reflects part of it.',
        (_IN,), (_REFLECTANCE,), parts.end),
    # data
    ComponentType(
        's_parameter_file', 'S-parameter file', GROUPS[5],
        'A part described by a Touchstone file (.s2p, .s4p, ...), measured or written by a simulation run.',
        (),
        (Param('file', 'str', '', 'File',
               tip='Path of the file, starting at the folder of the circuit file. Runs with an S-parameter feature '
                   'write one into their results folder. The data must cover the wavelengths of the analysis.'),
         Param('opposite_sign', 'bool', False, 'Opposite time sign',
               tip='Switch on for data from tools that count phase the other way (exp(-i omega t)). In such data the '
                   'phase of a delay rises with frequency.')),
        parts.s_parameter_file, ports_from_file=True, file_params=('file',)),
)
COMPONENT_TYPES = {entry.name: entry for entry in _TYPES}

# ---- analysis settings ----
ANALYSIS_LABELS = {
    SPECTRUM: ('Spectrum', 'How much light goes from each port to each other one, over wavelength. Ports are the '
                           'external ports, the lasers and the receivers. Modulators stay at their bias.'),
    LINK: ('Data link', 'Sends the bit patterns through the circuit, with light in both directions and all '
                        'reflections. Gives waveforms, eye diagrams and bit errors.')}
COMMON_SETTINGS = (
    Param('wavelength', 'float', 1.55e-6, 'Wavelength', 'm', min=0.0, min_exclusive=True,
          tip='Wavelength of the lasers. Tables of modulators over voltage are used at it.'),
    Param('model_check', 'choice', ERROR, 'Doubtful settings', choices=MODEL_CHECKS,
          choice_labels=((ERROR, 'Stop with an error'), (WARNING, 'Run with a warning')),
          tip='What happens when a part is used outside the range its model holds for.'),
    Param(CHIP_TEMPERATURE, 'float', 300.0, 'Chip temperature', 'K', min=0.0, min_exclusive=True,
          tip='Temperature under the parts, for example of the cooler the chip sits on. Every part has it, plus what '
              'heaters and light absorbed in rings add. It acts on parts with a change per kelvin.'),
    Param('reference_temperature', 'float', 300.0, 'Reference temperature', 'K', min=0.0, min_exclusive=True,
          tip='Temperature at which the values of the parts are given.'),
    Param('thermal_crosstalk', 'choice', NO_CROSSTALK, 'Heat between parts', choices=(NO_CROSSTALK, SUBSTRATE),
          choice_labels=((NO_CROSSTALK, 'Only where given'), (SUBSTRATE, 'Through the substrate')),
          tip='How a heater warms the other parts.\n\n'
              '- Only where given: by the thermal resistances or the thermal network in the circuit file, else not at '
              'all.\n'
              '- Through the substrate: by the distance between the places on the chip (chip_position in the circuit '
              'file). Each heater counts as a point, so parts must be further apart than the heaters are long. '
              'Listed resistances still go first.'),
    Param('substrate_conductivity', 'float', 130.0, 'Substrate conductivity', 'W/(m K)', min=0.0, min_exclusive=True,
          visible_if=(('thermal_crosstalk', (SUBSTRATE,)),),
          tip='Heat conductivity of the wafer under the parts. Silicon: 130 to 150 at room temperature, less when hot '
              'or heavily doped.'),
    Param('substrate_thickness', 'float', 725e-6, 'Substrate thickness', 'm', min=0.0, min_exclusive=True,
          optional=True, visible_if=(('thermal_crosstalk', (SUBSTRATE,)),),
          tip='From the parts down to the cooler, which holds the chip temperature. Heat hardly spreads further than '
              'this. A 200 mm silicon wafer has 725e-6 m. Empty: very thick.'),
    Param('thermal_start', 'choice', COLD, 'Rings warmed by light', choices=(COLD, HOT),
          choice_labels=((COLD, 'Start cold'), (HOT, 'Start hot')),
          tip='Matters for rings with an absorbed share of the loss. With the laser on one side of the resonance such '
              'a ring can have two stable temperatures in the same light, and a warning says so.\n\n'
              '- Cold: the light is switched on at this wavelength.\n'
              '- Hot: the ring was hotter before and cools down to its state, for example because the laser came from '
              'the short-wavelength side (index rising with temperature) or the heater was turned down.'),
)
SPECTRUM_SETTINGS = (
    Param('start', 'float', 1.54e-6, 'From wavelength', 'm', min=0.0, min_exclusive=True),
    Param('stop', 'float', 1.56e-6, 'To wavelength', 'm', min=0.0, min_exclusive=True),
    Param('points', 'int', 1001, 'Points', min=1, max=1_000_000,
          tip='Evenly spaced in wavelength. Narrow resonances need several points each.'),
)
LINK_SETTINGS = (
    Param('symbol_rate', 'float', 25e9, 'Symbol rate', 'Hz', min=0.0, min_exclusive=True,
          tip='Symbols per second. With two levels this is the bit rate.'),
    Param('samples_per_symbol', 'int', 16, 'Samples per symbol', min=4, max=1024,
          tip='Time resolution. Rings with short photon lifetime and sharp edges need more.'),
    Param('pattern_order', 'choice', 7, 'Pattern length', choices=(7, 9, 11, 13, 15),
          choice_labels=tuple((order, f'2^{order} - 1 = {2 ** order - 1} symbols') for order in (7, 9, 11, 13, 15)),
          tip='The pattern repeats for ever. Longer ones hold more bit sequences, which matters when delays and echoes '
              'reach over several symbols.'),
    Param('skip', 'int', 0, 'Symbols to skip', min=0,
          tip='Left out at both ends of the pattern in eye and bit errors. Needed with laser linewidth, whose noise '
              'does not repeat: a few symbols more than the longest delay.'),
    Param('laser_run_in', 'float', 20e-9, 'Laser run-in', 's', min=0.0, min_exclusive=True,
          tip='Only for lasers that returning light acts on: how long they run with the pattern before the part that '
              'counts. Longer than the longest echo and some 10 periods of the slowest change; a warning tells when '
              'the laser has not settled.'),
    Param('noise_repeats', 'int', 20, 'Noisy repeats', min=0, max=100_000,
          tip='Repeats of the pattern with new receiver noise, for the eye diagram and the counted errors. 0: only '
              'the calculated error rate.'),
    Param('seed', 'int', 0, 'Random seed', min=0, tip='Another value gives other noise.'),
)
SETTINGS = {'common': COMMON_SETTINGS, SPECTRUM: SPECTRUM_SETTINGS, LINK: LINK_SETTINGS}
for _name, _params in SETTINGS.items():
    _check_params(_params, f'photonic circuit {_name} settings')


# ---- plain form ----
def _param_dict(param, file=False, instance_type=None) -> dict:
    labels = dict(param.choice_labels)
    return {'name': param.name, 'kind': param.kind, 'default': param.default, 'label': param.label or param.name,
            'unit': param.unit, 'min': param.min, 'max': param.max, 'min_exclusive': param.min_exclusive,
            'optional': param.optional, 'tip': param.tip,
            'choices': [{'value': value, 'label': labels.get(value, str(value))} for value in param.choices],
            'columns': [{'name': name, 'unit': unit} for name, unit in param.columns],
            'visible_if': [{'param': name, 'values': list(values)} for name, values in param.visible_if],
            'is_file': file, 'instance_type': instance_type}


def port_dict(port) -> dict:
    return {'name': port.name, 'label': port.label, 'side': port.side, 'kind': port.kind, 'direction': port.direction,
            'tip': port.tip}


def catalogue() -> dict:
    """{'groups': [label], 'components': [{name, label, group, summary, ports, ports_from_file, params}], 'analyses':
    [{name, label, summary, params}], 'common_settings': [param]}, JSON values only. A param shows when visible_if is
    empty or any of its entries holds; is_file: a file name; instance_type: the name of an instance of that type."""
    return {
        'groups': list(GROUPS),
        'components': [{
            'name': entry.name, 'label': entry.label, 'group': entry.group, 'summary': entry.summary,
            'ports': [port_dict(port) for port in entry.ports], 'ports_from_file': entry.ports_from_file,
            'params': [_param_dict(param, param.name in entry.file_params, dict(entry.instance_params).get(param.name))
                       for param in entry.params]} for entry in _TYPES],
        'analyses': [{'name': name, 'label': label, 'summary': summary,
                      'params': [_param_dict(param) for param in SETTINGS[name]]}
                     for name, (label, summary) in ANALYSIS_LABELS.items()],
        'common_settings': [_param_dict(param) for param in COMMON_SETTINGS]}
