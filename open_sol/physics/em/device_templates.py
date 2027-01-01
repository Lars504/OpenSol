"""Templates of photonic devices drawn as a cross-section (em_modes): a ridge waveguide, its second harmonic, a ring
resonator and the heating of a ring by the light it absorbs; every dimension is a model parameter."""
# The film is one material entry, drawn with its etched part in one outline: another library name there is the whole
# change to another platform, and the automatic mesh follows its index. Straight guides use triangles: they follow the
# sloped walls, so the default mesh is within 2e-5 of a finer one in n_eff in 1 s. The grid needs cells of 10 nm for 1e-4
# (4 times the time), 20 nm give 2e-4. A bend is solved on the grid only, hence the ring.
from ...core.constants import TENSOR_MESH, TRIANGLE_MESH
from ...model.schema import MODE_ANALYSIS_STUDY
from ...model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec,
                           ModelSpec, ParameterSpec, PhysicsSpec, SolverDefaultsSpec, StudySpec, SweepSpec)

_TYPE, _PHYSICS = 'em_modes', 'modes'
_CLADDING = 'silica_dispersive'


def _parameters(rows):
    return [ParameterSpec(name, expression, description) for name, expression, description in rows]


def _rectangle(name, x0, y0, x1, y1):
    return GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1})


def _ridge_rows(top_width, etch_depth):
    """Parameter rows of the film and the ridge etched into it."""
    return [('wavelength', '1550*nm', 'vacuum wavelength of the light [m]'),
            ('film_thickness', '600*nm', 'thickness of the film before etching [m]'),
            ('etch_depth', etch_depth, 'etch depth [m]; film_thickness = etched through, no film beside the ridge'),
            ('top_width', top_width, 'width of the ridge at its top [m]'),
            ('sidewall_angle', 70.0, 'angle between side wall and chip plane [deg]; 90 = vertical')]


def _foot_row():
    return ('foot_width', 'top_width + 2*etch_depth/tan(sidewall_angle*pi/180)',
            'width of the ridge at its foot [m]; derived')


def _height_rows(below):
    return [('y_slab', f'{below} + film_thickness - etch_depth', 'height of the etched surface [m]; derived'),
            ('y_film', f'{below} + film_thickness', 'height of the top of the ridge [m]; derived')]


def _claddings(below, width, height):
    """The regions beside and above the ridge; the film is drawn after them and covers its part."""
    return [_rectangle('side_cladding', 0.0, below, width, 'y_film'),
            _rectangle('top_cladding', 0.0, 'y_film', width, height)]


def _materials(film, film_objects=('film',)):
    return [MaterialSpec('substrate', library=_CLADDING, selection=['all']),
            MaterialSpec('beside_ridge', library=_CLADDING, selection=['side_cladding']),
            MaterialSpec('above_ridge', library=_CLADDING, selection=['top_cladding']),
            MaterialSpec('film', library=film, selection=list(film_objects))]


def _table_values(*rows, table='mode_table', at=0):
    """Derived values (name, expression) of one mode: a row of its mode_table."""
    return [DerivedValueSpec(name, expression, operation='at', source=f'{_PHYSICS}.{table}', at=at)
            for name, expression in rows]


def _point_values(feature, *rows):
    """Derived values (name, expression) of the one point of a curve over the wavelength."""
    return [DerivedValueSpec(name, expression, operation='max', source=f'{_PHYSICS}.{feature}')
            for name, expression in rows]


def _formulas(*rows):
    """Derived values (name, expression) of parameters and the derived values listed before them."""
    return [DerivedValueSpec(name, expression, operation='expression') for name, expression in rows]


_MODE_VALUES = (('n_eff', 'n_eff'), ('group_index', 'n_group'), ('te_fraction', 'te_fraction'),
                ('effective_area_um2', 'effective_area*1e12'), ('loss_db_per_cm', 'loss_db_per_cm'))

# ---- notes that several templates share ----
_PLATFORM_NOTE = (
    '- Another platform: change the library name of the material `film` alone (`silicon_dispersive`, '
    '`silicon_nitride_dispersive`, ...), then its dimensions. The claddings are `beside_ridge`, `above_ridge` (`air` for '
    'an open chip) and `substrate`.\n')
_HARMONIC_FILM_NOTE = (
    '- A film without nonlinear coefficients in the library (silicon, silicon nitride) gives an efficiency of 0; the '
    'check says so.\n')
_LOSS_NOTE = (
    '- Limits: the library absorbs as little as good bulk crystal. A film absorbs more, and a real guide also loses '
    'light at its rough walls: take the loss from a measurement.\n')
_D_NOTE = (
    '- The nonlinear coefficients of the library were measured with light of 1.064 um and are used unchanged; at 1.55 um '
    'they are smaller (the same source measured 19.5 instead of 25.2 pm/V for the largest one at 1.313 um), and the '
    'efficiency goes with their square.\n')


# ---- ridge waveguide ----
def _ridge_spec(title, description, settings, features, derived_values):
    """Half of a ridge in an etched film, cut at the mirror plane x = 0, on triangles."""
    width, height = 'foot_width/2 + margin', 'y_film + margin'
    outline = [[0.0, 'margin'], [width, 'margin'], [width, 'y_slab'], ['foot_width/2', 'y_slab'],
               ['top_width/2', 'y_film'], [0.0, 'y_film']]
    return ModelSpec(
        title=title, description=description,
        parameters=_parameters([
            *_ridge_rows('1.2*um', '300*nm'),
            ('margin', 'wavelength', 'cladding between the film or ridge and the absorbing layers [m]'),
            _foot_row(), *_height_rows('margin')]),
        domain=DomainSpec(size_x=width, size_y=height),
        geometry=[*_claddings('margin', width, height), GeometrySpec('film', 'polygon', {'points': outline})],
        materials=_materials('lithium_niobate_x_cut_dispersive'),
        physics=[PhysicsSpec(_PHYSICS, _TYPE, features=[FeatureSpec('mode_table', 'mode_table'), *features], settings={
            'wavelength': 'wavelength', 'n_modes': 1, 'group_index': True, 'bc_x_lo': 'antisymmetric', **settings})],
        meshes=[MeshSpec(kind=TRIANGLE_MESH, mode='auto', dx=None)],
        study=StudySpec(type=MODE_ANALYSIS_STUDY),
        derived_values=[*_table_values(*_MODE_VALUES), *derived_values])


_RIDGE_MODEL = (
    '### Model\n'
    '- Half of the cross-section: x across the guide, y up, the light runs along z. The left edge is a mirror plane '
    'through the middle of the ridge.\n'
    '- `antisymmetric` there keeps the modes with their electric field mainly along the chip (quasi-TE); `symmetric` '
    'keeps those with the field pointing up (quasi-TM).\n'
    '- The film is x-cut lithium niobate with the optic axis across the guide, the usual layout for quasi-TE light. Other '
    'cut: `lithium_niobate_z_cut_cross_section_dispersive` has the optic axis pointing up.\n'
    '- The mesh of triangles follows the sloped wall, the index of each material and the wavelength by itself.\n\n')

RIDGE_MODES_DESCRIPTION = (
    'em_modes, mode_analysis on triangles: the fundamental quasi-TE mode of a ridge waveguide etched into an x-cut thin '
    'lithium niobate film (600 nm film, 300 nm etch, 1.2 um top width, 70 degree walls, silica all around) at 1.55 um, '
    'half drawn with a mirror plane. Parameters: wavelength, film_thickness, etch_depth, top_width, sidewall_angle; '
    'materials with their dispersion, so n_eff, group index and mode area are those of the real film. Another platform '
    '(silicon, silicon nitride) or crystal cut is one library name.')


def ridge_waveguide_modes_spec():
    """Template 'ridge_waveguide_modes': the guided mode of a ridge in an etched thin film."""
    return _ridge_spec('Ridge waveguide modes', (
        'The light guided by a ridge etched into a thin film: effective index, group index, mode area and loss. A '
        'starting point, set for thin-film lithium niobate.\n\n' + _RIDGE_MODEL +
        '### Derived values tab\n'
        'At the default dimensions `n_eff` 1.9199 and `group_index` 2.2630; a finer mesh changes them by less than '
        '2e-5. A ridge 20 um wide and etched through comes within 1e-5 of the formula for a plain film. Without an etch '
        'nothing holds the light sideways, and no mode is found.\n\n'
        '### Notes\n' + _PLATFORM_NOTE +
        '- More modes: raise `n_modes`. The run log says when the guide has no more; a mode with `guided` 0 in the mode '
        'table leaks into the film beside the ridge.\n'
        '- Spectra: study `frequency_domain` with a `mode_dispersion` feature. Pulses: `dispersion` of the physics.\n'
        + _LOSS_NOTE + '- About 2 s.'), {}, [], [])


RIDGE_SHG_DESCRIPTION = (
    'em_modes, mode_analysis on triangles: frequency doubling (1550 to 775 nm) in the ridge of ridge_waveguide_modes, x-cut '
    'thin-film lithium niobate. shg_overlap compares the pump mode with every mode at the second harmonic and takes the '
    'one of the largest overlap, d from the library. Derived values: poling period, normalised efficiency with first-order '
    'poling, phase mismatch and group velocity mismatch. Its notes say how to sweep the width.')


def ridge_waveguide_second_harmonic_spec():
    """Template 'ridge_waveguide_second_harmonic': poling period and efficiency of the ridge."""
    return _ridge_spec('Ridge waveguide second harmonic', (
        'Frequency doubling in a ridge waveguide of thin-film lithium niobate: which mode receives the light at 775 nm, the '
        'poling period that matches the phases and the efficiency.\n\n' + _RIDGE_MODEL +
        '### Derived values tab\n'
        '- `poling_period_um`: period of the inverted crystal domains that keeps both waves in step; `phase_mismatch` is 2 '
        'pi over it.\n'
        '- `efficiency_poled` [%/(W cm^2)]: for a guide of length L, harmonic power = efficiency x (pump power)^2 x L^2, '
        'with first-order poling and equal domains, a weak conversion and no loss.\n'
        '- `velocity_mismatch_fs_per_mm`: how far pulses at the two wavelengths separate per mm.\n'
        '- At the default dimensions: 4.23 um and 4130 %/(W cm^2), changed by less than 1e-4 on a finer mesh.\n\n'
        '### Curves & tables tab\n'
        '`modes.second_harmonic` lists every mode at the harmonic with its overlap; `chosen` marks the one used, that of '
        'the largest overlap. A number in `harmonic_mode` fixes another one.\n\n'
        '### Notes\n'
        '- Sweep the width: study settings, parameter sweep, parameter `top_width`, for example linear from `1*um` to '
        '`2*um` with 6 values. The Sweep tab then draws each derived value over the width, and the log says where the '
        'chosen mode changes.\n' + _PLATFORM_NOTE +
        '- Phase matching without poling: look for a width where `poling_period_um` grows without bound for a mode that '
        'still overlaps.\n' + _HARMONIC_FILM_NOTE + _D_NOTE + _LOSS_NOTE + '- About 15 s per width.'),
        {}, [FeatureSpec('second_harmonic', 'shg_overlap', ['film'])],
        _point_values('second_harmonic', ('n_eff_harmonic', 'n_eff_harmonic'), ('phase_mismatch', 'delta_beta'),
                      ('poling_period_um', 'poling_period*1e6'), ('efficiency_poled', 'efficiency_qpm'),
                      ('velocity_mismatch_fs_per_mm', 'group_velocity_mismatch*1e12')))


# ---- ring resonator ----
RING_MODES_DESCRIPTION = (
    'em_modes, mode_analysis on a grid: the bent cross-section of a ring resonator (radius 60 um, z-cut thin-film lithium '
    'niobate, 600 nm film, 400 nm etch, 1.5 um top width) at 1.55 um: n_eff, group index, free spectral range and '
    'integrated dispersion D2 (ring_dispersion), and the nonlinear coupling rate g of its second harmonic (ring_coupling of '
    'shg_overlap). Parameters: wavelength, radius, film_thickness, etch_depth, top_width, sidewall_angle, ring_mode. Thermal '
    'shift and heating of the same ring resonator: ring_resonator_heating.')


def ring_resonator_modes_spec():
    """Template 'ring_resonator_modes': free spectral range, D2 and second-harmonic g of a bent ridge."""
    width, height = '2*x_ring', 'y_film + margin'
    left, right = 'x_ring - foot_width/2', 'x_ring + foot_width/2'
    outline = [[0.0, 'margin'], [width, 'margin'], [width, 'y_slab'], [right, 'y_slab'],
               ['x_ring + top_width/2', 'y_film'], ['x_ring - top_width/2', 'y_film'], [left, 'y_slab'],
               [0.0, 'y_slab']]
    return ModelSpec(
        title='Ring resonator modes', description=(
            'The bent ridge of a ring resonator: free spectral range, dispersion `D2` and the rate `g` at which two photons '
            'become one of twice the frequency. Set for thin-film lithium niobate.\n\n'
            '### Model\n'
            '- Cross-section of the ring: x away from its centre, y up, the light runs along the circle. Index and order '
            'refer to `radius`, the middle of the ridge.\n'
            '- The film is z-cut lithium niobate, its optic axis pointing up, so the ring sees the same index all the way '
            'round. An x-cut ring (`lithium_niobate_x_cut_dispersive`) does not: this model then holds for one point of '
            'it, where the guide runs along the crystal y axis, and `ring_crystal` has to be `fixed`.\n'
            '- A bend is solved on the grid, not on triangles. The mesh follows the materials and the wavelength of the '
            'harmonic; averaging at the interfaces (`subpixel_smoothing`) accounts for the sloped walls.\n\n'
            '### Derived values tab\n'
            '- `azimuthal_order`: wavelengths around the ring (not rounded: the nearest whole numbers resonate).\n'
            '- `free_spectral_range_ghz` and `d2_mhz` (D2 / 2 pi, the change of the spacing from line to line; above 0 = '
            'anomalous dispersion, which frequency combs need).\n'
            '- `coupling_g_mhz` = g / 2 pi with the harmonic mode of the largest overlap, for a ring whose orders match '
            '(`poled_periods` 0). Otherwise pole `poled_periods` periods around the ring, rounded: g is then 2 / pi of '
            'it.\n'
            '- At the default dimensions 337.3 GHz, -4.02 MHz, 0.48 MHz. With cells 1.25 times as large these change by 3e-5, '
            '0.5 % and 0.2 %. A large radius gives the index of the straight guide on triangles within 3e-4.\n\n'
            '### Notes\n' + _PLATFORM_NOTE +
            '- `ring_mode` picks the mode by its rank in the mode table; `te_fraction` near 0 there is a mode with the field '
            'pointing up, which uses the largest nonlinear coefficient of this cut.\n'
            '- Loss by the bend appears as `loss_db_per_cm` for radii below about 20 um. `loss_budget` turns losses into '
            'linewidths.\n'
            '- The coupler to the bus guide and the change of the index with the crystal direction are not in a '
            'cross-section.\n'
            '- The warning about the turning crystal: d22 of the film changes sign around the ring, the larger d31 and d33 '
            'do not.\n'
            + _HARMONIC_FILM_NOTE + _D_NOTE + _LOSS_NOTE + '- About 15 s.'),
        parameters=_parameters([
            *_ridge_rows('1.5*um', '400*nm')[:1],
            ('radius', '60*um', 'radius of the ring, to the middle of the ridge [m]'),
            *_ridge_rows('1.5*um', '400*nm')[1:],
            ('ring_mode', 1, 'rank of the mode in the mode table; 1 = largest effective index'),
            ('margin', '1.2*um', 'cladding between the film or ridge and the absorbing layers [m]'),
            _foot_row(), ('x_ring', 'margin + foot_width/2', 'middle of the ridge in the window [m]; derived'),
            *_height_rows('margin')]),
        domain=DomainSpec(size_x=width, size_y=height),
        geometry=[*_claddings('margin', width, height), GeometrySpec('film', 'polygon', {'points': outline}),
                  _rectangle('ridge_box', left, 'y_slab', right, 'y_film')],
        materials=_materials('lithium_niobate_z_cut_cross_section_dispersive'),
        physics=[PhysicsSpec(_PHYSICS, _TYPE, settings={
            'wavelength': 'wavelength', 'n_modes': 'ring_mode', 'mode_number': 'ring_mode', 'dispersion': True,
            'bend_radius': 'radius', 'pml_kappa_max': 1.0}, features=[
                FeatureSpec('mode_table', 'mode_table'),
                FeatureSpec('ring_dispersion', 'ring_dispersion', params={'mode_number': 'ring_mode'}),
                FeatureSpec('second_harmonic', 'shg_overlap', ['film'], {'pump_mode': 'ring_mode'})])],
        meshes=[MeshSpec(kind=TENSOR_MESH, mode='auto', dx=None)],
        study=StudySpec(type=MODE_ANALYSIS_STUDY),
        derived_values=[
            *_table_values(*_MODE_VALUES, ('beta2', 'beta2'), at='ring_mode - 1'),
            *_formulas(('azimuthal_order', '2*pi*radius*n_eff/wavelength'),
                       ('free_spectral_range_ghz', 'c_const/(2*pi*radius*group_index)*1e-9'),
                       ('d2_mhz', '-beta2*c_const**3/(2*pi*radius**2*group_index**3)*1e-6')),
            *_point_values('second_harmonic', ('poled_periods', 'abs(delta_beta)*radius'),
                           ('coupling_g_mhz', 'ring_coupling/(2*pi)*1e-6'))],
        solver_defaults=SolverDefaultsSpec(subpixel_smoothing=True))


RING_HEATING_DESCRIPTION = (
    'heat + em_modes, mode_analysis on triangles with a sweep over the absorbed power: a ring resonator heated by the light '
    'it absorbs (z-cut thin-film lithium niobate, radius 60 um, 2 um buried oxide on a silicon substrate held at T0). '
    'thermal_impedance gives the thermal resistance and how fast the ring warms up, heat_em_thermo_optic the thermo-optic '
    'shift of the resonance per milliwatt and per kelvin. Parameters: wavelength, radius, absorbed_power, film_thickness, '
    'etch_depth, top_width, sidewall_angle, oxide_thickness, cladding_thickness, T0. Nonlinear thermal effects (thermal '
    'triangle, bistability) follow from these numbers; the ring itself: ring_resonator_modes.')


def ring_resonator_heating_spec():
    """Template 'ring_resonator_heating': thermal resistance and thermo-optic shift of a ring."""
    below = 'oxide_thickness'
    return ModelSpec(
        title='Ring resonator heated by its light', description=(
            'How much a ring resonator warms up by the light it absorbs, how fast, and how far its resonance moves. Set for '
            'the ring of the template Ring resonator modes.\n\n'
            '### Model\n'
            '- Half of the cross-section, treated as straight (right for a radius far above the oxide thickness); `radius` '
            'gives the length over which the heat spreads. The left edge is a mirror plane, which keeps quasi-TE modes.\n'
            '- `absorbed_power` is the power that stays in the whole ring as heat, spread evenly over the etched ridge. Light '
            'lost by scattering does not count.\n'
            '- The heat leaves through the buried oxide into the silicon substrate, held at `T0` (the lower edge). The other '
            'edges let no heat through.\n'
            '- The temperature changes the index of film and silica (`dndT` of the library), then the mode is solved.\n\n'
            '### Derived values and Sweep tabs\n'
            '- `temperature_rise`: mean of the ridge. `thermal_resistance` [K/W]: rise per watt once steady.\n'
            '- `resonance_wavelength_nm`: the resonance closest to `wavelength`. Its difference between two powers is the '
            'thermo-optic shift, and divided by that of `temperature_rise` the shift per kelvin.\n'
            '- At the default dimensions 667 K/W; 10 mW warm the ridge by 6.7 K and move the resonance by 0.0196 nm, 2.9 pm '
            'per kelvin. A ridge as wide as the drawing gives the resistance of a flat layer stack within '
            '1e-4.\n\n'
            '### Curves & tables tab\n'
            '`heat.impedance`: the rise per watt against the time after the light is switched on.\n\n'
            '### Notes\n'
            '- From the shift to the thermal triangle: the resonance is dragged along once its shift exceeds the linewidth. '
            'The power in the ring and the fraction it absorbs come from the coupling to the bus guide and `loss_budget` of '
            'ring_resonator_modes. The same with the light seen from above: example `tfln_ring_thermo_optic`.\n'
            + _PLATFORM_NOTE +
            '- Left out: a metal or air bridge above, heat along the ring from a hot spot, and the longer way around an '
            'expanding chip. Conductivities of thin films can be lower than those of the library.\n'
            '- About 15 s.'),
        parameters=_parameters([
            *_ridge_rows('1.5*um', '400*nm')[:1],
            ('radius', '60*um', 'radius of the ring, to the middle of the ridge [m]'),
            ('absorbed_power', '10e-3', 'light power absorbed in the whole ring [W]; swept'),
            *_ridge_rows('1.5*um', '400*nm')[1:],
            ('oxide_thickness', '2*um', 'buried oxide between film and silicon substrate [m]'),
            ('cladding_thickness', '2*um', 'cladding above the ridge [m]'),
            ('T0', 293.15, 'temperature of the substrate [K]'),
            ('half_window', '12*um', 'from the middle of the ridge to the edge of the drawing [m]'),
            _foot_row(), *_height_rows(below),
            ('heat_density', 'absorbed_power/(2*pi*radius*etch_depth*(top_width + foot_width)/2)',
             'heat per volume of the ridge [W/m^3]; derived')]),
        domain=DomainSpec(size_x='half_window', size_y='y_film + cladding_thickness'),
        geometry=[*_claddings(below, 'half_window', 'y_film + cladding_thickness'),
                  _rectangle('film', 0.0, below, 'half_window', 'y_slab'),
                  GeometrySpec('ridge', 'polygon', {'points': [[0.0, 'y_slab'], ['foot_width/2', 'y_slab'],
                                                               ['top_width/2', 'y_film'], [0.0, 'y_film']]})],
        materials=_materials('lithium_niobate_z_cut_cross_section_dispersive', ('film', 'ridge')),
        physics=[
            PhysicsSpec('heat', 'heat', settings={'T0': 'T0'}, features=[
                FeatureSpec('absorbed_light', 'heat_source', ['ridge'], {'Q': 'heat_density'}),
                FeatureSpec('substrate_face', 'temperature', ['y_lo'], {'temperature': 'T0'}),
                FeatureSpec('mirror_plane', 'symmetry', ['x_lo']),
                FeatureSpec('impedance', 'thermal_impedance', params={'depth': '2*pi*radius'})]),
            PhysicsSpec(_PHYSICS, _TYPE, features=[FeatureSpec('mode_table', 'mode_table')], settings={
                'wavelength': 'wavelength', 'n_modes': 1, 'group_index': True, 'bc_x_lo': 'antisymmetric'})],
        couplings=[CouplingSpec('thermo_optic', 'heat_em_thermo_optic', 'heat', _PHYSICS)],
        meshes=[MeshSpec(kind=TRIANGLE_MESH, mode='auto', dx=None)],
        study=StudySpec(type=MODE_ANALYSIS_STUDY, sweep=SweepSpec('absorbed_power', [0.0, '10e-3'])),
        derived_values=[
            DerivedValueSpec('temperature_rise', 'T - T0', ['ridge']),
            DerivedValueSpec('thermal_resistance', 'Z_absorbed_light', operation='max', source='heat.impedance'),
            *_table_values(('n_eff', 'n_eff'), ('group_index', 'n_group')),
            *_formulas(('azimuthal_order', 'floor(2*pi*radius*n_eff/wavelength + 0.5)'),
                       ('resonance_wavelength_nm', 'wavelength*1e9*(1 + (n_eff - azimuthal_order*wavelength/(2*pi*radius))'
                                                   '/group_index)'))])


DEVICE_TEMPLATES = (   # (key, label, description, factory, summary) for registry.register_template
    ('ridge_waveguide_modes', 'Ridge waveguide modes', RIDGE_MODES_DESCRIPTION, ridge_waveguide_modes_spec,
     'The light mode of a ridge etched into a thin film, here lithium niobate at 1550 nm: effective index, group index '
     'and mode area. Change the dimensions or the film material to get your own guide.'),
    ('ridge_waveguide_second_harmonic', 'Ridge waveguide second harmonic', RIDGE_SHG_DESCRIPTION,
     ridge_waveguide_second_harmonic_spec,
     'Frequency doubling from 1550 to 775 nm in a lithium niobate ridge waveguide: the poling period that keeps both '
     'waves in step, and the efficiency.'),
    ('ring_resonator_modes', 'Ring resonator modes', RING_MODES_DESCRIPTION, ring_resonator_modes_spec,
     'The bent waveguide of a ring resonator, here lithium niobate at 1550 nm: spacing of its resonances, dispersion, and '
     'how strongly it doubles the frequency of light.'),
    ('ring_resonator_heating', 'Ring resonator heated by its light', RING_HEATING_DESCRIPTION,
     ring_resonator_heating_spec,
     'A ring resonator warmed by the light it absorbs: thermal resistance, how fast it warms up, and how far its '
     'resonance moves.'),
)
