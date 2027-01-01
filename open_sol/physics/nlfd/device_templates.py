"""Template of an etched second-harmonic metasurface: one period of ridges in a nonlinear film under a plane wave, every
dimension a model parameter."""
from ...model.schema import NONLINEAR_STUDY
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           ParameterSpec, PhysicsSpec, RefinementSpec, StudySpec, SweepSpec)

_PHYSICS = 'light'

METASURFACE_DESCRIPTION = (
    'em_fdfd_nonlinear, nonlinear_frequency_domain with a wavelength sweep: second harmonic of an etched metasurface '
    '(grating) under a plane wave, one period of ridges with sloped walls in a partly etched z-cut thin lithium niobate '
    'film on silica, no optimisation. The pump is set by its intensity, launched by a mode_source across the periodic cell '
    '(a plane wave); derived values: transmission and reflection of the pump, harmonic power up and down, the share in '
    'the straight order, conversion efficiency and efficiency per GW/cm^2. A guided-mode resonance raises it about a '
    'hundredfold. Parameters: wavelength, pump_intensity, period, ridge_width, film_thickness, etch_depth, '
    'sidewall_angle.')


def _line(name, height):
    return GeometrySpec(name, 'line', {'x0': 0.0, 'y0': height, 'x1': 'period', 'y1': height})


def _monitor_value(name, feature, expression):
    """Derived value of the one wavelength of a monitor's curve."""
    return DerivedValueSpec(name, expression, operation='max', source=f'{_PHYSICS}.{feature}')


def _formula(name, expression):
    return DerivedValueSpec(name, expression, operation='expression')


def second_harmonic_metasurface_spec():
    """Template 'second_harmonic_metasurface': conversion of a plane wave by ridges etched into a nonlinear film."""
    foot = ('x_mid - foot_width/2', 'x_mid + foot_width/2')
    parameters = [
        ('wavelength', '1550*nm', 'vacuum wavelength of the pump [m]; swept'),
        ('pump_intensity', 1e13, 'intensity of the pump wave [W/m^2]; 1e13 = 1 GW/cm^2'),
        ('period', '860*nm', 'distance from ridge to ridge [m]'),
        ('ridge_width', '450*nm', 'width of a ridge at its top [m]'),
        ('film_thickness', '600*nm', 'thickness of the film before etching [m]'),
        ('etch_depth', '300*nm', 'etch depth [m]; below film_thickness'),
        ('sidewall_angle', 70.0, 'angle between side wall and film plane [deg]; 90 = vertical'),
        ('spacing', '1.2*um', 'silica below and air above the film, up to the absorbing layers [m]'),
        ('foot_width', 'ridge_width + 2*etch_depth/tan(sidewall_angle*pi/180)',
         'width of a ridge at its foot [m]; derived, at most the period'),
        ('x_mid', 'period/2', 'middle of the ridge [m]; derived'),
        ('y_slab', 'spacing + film_thickness - etch_depth', 'height of the etched surface [m]; derived'),
        ('y_film', 'spacing + film_thickness', 'height of the top of the ridges [m]; derived'),
        ('pump_power', 'pump_intensity*period', 'power of the pump on one period, per metre of ridge [W/m]; derived')]
    height = 'y_film + spacing'
    return ModelSpec(
        title='Second-harmonic metasurface', description=(
            'Ridges etched into a thin lithium niobate film double the frequency of a wave that falls on them. At the right '
            'wavelength the film holds the light for a while and the conversion rises about a hundredfold.\n\n'
            '### Model\n'
            '- One period, repeated without end to the left and right; y up, air above, silica below. The ridges are long '
            'along z, and the light is polarised along them.\n'
            '- The crystal axis lies along the ridges too, so the largest coefficient d33 acts.\n'
            '- A `mode_source` on a line across the whole period launches a plane wave straight down, with the power '
            '`pump_power`.\n'
            '- The pump is taken as unchanged by the conversion, which holds while `efficiency` stays far below 1.\n\n'
            '### Derived values and Sweep tabs\n'
            '- `pump_transmission`, `pump_reflection`: they add up to 1 without absorption.\n'
            '- `harmonic_up`, `harmonic_down` [W/m]: harmonic power leaving into the air and into the silica.\n'
            '- `straight_up`, `straight_down` [W/m]: the part of it that leaves at a right angle to the film. The rest goes '
            'into oblique beams, which exist while the period exceeds the harmonic wavelength in air or silica.\n'
            '- `efficiency`: harmonic over pump power. `efficiency_per_gw_cm2`: the same divided by the pump intensity; it '
            'does not depend on the intensity.\n'
            '- At the default dimensions the resonance lies at 1552 nm: efficiency 4.7e-4 at 1 GW/cm^2, a hundred times that '
            'at 1600 nm. Cells of half the size move it by 1 nm and change its peak by 1 %.\n\n'
            '### Notes\n'
            '- Checked without ridges (`ridge_width` = period, walls 90 degrees): the efficiency of the plain film is '
            'within 0.2 % of the closed formula for a layer between air and silica.\n'
            '- Another film: change the library name of the material `film`. Light polarised across the ridges: '
            '`polarization` hz in the feature `pump`, hz also in `harmonic`, and a film whose crystal axis lies across them '
            '(`lithium_niobate_x_cut_dispersive` with `orientation` x_cut in `crystal`); the harmonic is then within 2 % on the '
            'default mesh.\n'
            '- The absorption of the film is set to 0: near a narrow resonance it matters, and a film absorbs more than '
            'the bulk crystal of the library. Enter a measured `sigma_e`.\n'
            '- The nonlinear coefficients were measured with light of 1.064 um and are used unchanged; at 1.55 um they are '
            'smaller, and the efficiency goes with their square.\n'
            '- A real beam is narrow and comes at several angles, a real sample is not perfectly even: both flatten a narrow '
            'resonance. The ridges are endless in z; pillars need a 3D model.\n'
            '- About 10 s.'),
        parameters=[ParameterSpec(*row) for row in parameters],
        domain=DomainSpec(size_x='period', size_y=height),
        geometry=[
            GeometrySpec('air', 'rectangle', {'x0': 0.0, 'y0': 'spacing', 'x1': 'period', 'y1': height}),
            GeometrySpec('film', 'rectangle', {'x0': 0.0, 'y0': 'spacing', 'x1': 'period', 'y1': 'y_slab'}),
            GeometrySpec('ridge', 'polygon', {'points': [
                [foot[0], 'y_slab'], [foot[1], 'y_slab'], ['x_mid + ridge_width/2', 'y_film'],
                ['x_mid - ridge_width/2', 'y_film']]}),
            GeometrySpec('ridge_box', 'rectangle', {'x0': foot[0], 'y0': 'y_slab', 'x1': foot[1], 'y1': 'y_film'}),
            _line('source_line', f'{height} - 0.2*um'), _line('line_above', f'{height} - 0.4*um'),
            _line('line_below', '0.3*um')],
        materials=[MaterialSpec('substrate', 'silica_dispersive', {'sigma_e': 0.0}, selection=['all']),
                   MaterialSpec('above', 'air', selection=['air']),
                   MaterialSpec('film', 'lithium_niobate_z_cut_dispersive', {'sigma_e': 0.0},
                                selection=['film', 'ridge'])],
        physics=[PhysicsSpec(_PHYSICS, 'em_fdfd_nonlinear', settings={'bc_x_lo': 'periodic', 'bc_x_hi': 'periodic'},
                             features=[
            FeatureSpec('pump', 'harmonic_channel', params={'wavelength': 'wavelength'}),
            FeatureSpec('harmonic', 'harmonic_channel', params={'definition': 'combination', 'combination': '2 pump'}),
            FeatureSpec('crystal', 'chi2_medium', ['film', 'ridge'],
                        {'crystal_class': 'material', 'orientation': 'z_cut'}),
            FeatureSpec('plane_wave', 'mode_source', ['source_line'],
                        {'channel': 'pump', 'direction': 'negative', 'power': 'pump_power'}),
            FeatureSpec('pump_above', 'mode_monitor', ['line_above'], {'channel': 'pump'}),
            FeatureSpec('pump_below', 'mode_monitor', ['line_below'], {'channel': 'pump'}),
            FeatureSpec('harmonic_above', 'flux_monitor', ['line_above'], {'channel': 'harmonic'}),
            FeatureSpec('harmonic_below', 'flux_monitor', ['line_below'], {'channel': 'harmonic'}),
            FeatureSpec('straight_above', 'mode_monitor', ['line_above'], {'channel': 'harmonic'}),
            FeatureSpec('straight_below', 'mode_monitor', ['line_below'], {'channel': 'harmonic'})])],
        meshes=[MeshSpec(mode='auto', dx=None, refinements=[RefinementSpec('ridge_box', '15*nm')])],
        study=StudySpec(type=NONLINEAR_STUDY, sweep=SweepSpec(
            'wavelength', spacing='linear', lower='1500*nm', upper='1600*nm', count=41)),
        derived_values=[
            _monitor_value('pump_transmission', 'pump_below', 'fraction_negative'),
            _monitor_value('pump_reflection', 'pump_above', 'fraction_positive'),
            _monitor_value('harmonic_up', 'harmonic_above', 'power'),
            _monitor_value('harmonic_down', 'harmonic_below', '-power'),
            _monitor_value('straight_up', 'straight_above', 'power_positive'),
            _monitor_value('straight_down', 'straight_below', 'power_negative'),
            _formula('efficiency', '(harmonic_up + harmonic_down)/pump_power'),
            _formula('efficiency_per_gw_cm2', 'efficiency/(pump_intensity/1e13)')])


DEVICE_TEMPLATES = (   # (key, label, description, factory, summary) for registry.register_template
    ('second_harmonic_metasurface', 'Second-harmonic metasurface', METASURFACE_DESCRIPTION,
     second_harmonic_metasurface_spec,
     'Ridges etched into a thin lithium niobate film double the frequency of light that falls on them: harmonic power up '
     'and down and the conversion efficiency, for pump wavelengths from 1500 to 1600 nm.'),)
