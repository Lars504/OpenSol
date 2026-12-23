"""Model-run self-tests of the gas films in the driven response (squeeze_film_damping / slide_film_damping of
solid_mechanics_3d and solid_mechanics): film forces of a rigid piston against closed forms with the power balance of
the drive, the Q of a driven peak against the perturbative one, and line films on triangles with a reduced sweep.
definition3d and definition register them."""
import cmath
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, float32_value, scaled_worst_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)
from .selftests import _elastic
from .selftests_fem3d import _solid_spec

UM = 1e-6
_SOLID = 'solid'
_SQUEEZE, _SLIDE = 'squeeze_film_damping', 'slide_film_damping'
_GAS_CONSTANT = 8.314462618            # J/(mol K)
_MATERIAL = (100e9, 0.25, 2000.0)      # E [Pa], nu, rho [kg/m^3]
_VISCOSITY = 1.81e-5
_PRESSURE = 101325.0
_TEMPERATURE = 293.15
_MOLAR_MASS = 0.02897
_ANY_GAP = 0.2 * UM

# ---- solid_fem3d_gas_film_driven: the column of selftests_squeeze_film_model on coarse 0.25 um cubes (1 x 0.5 x 1.25
# um, z_lo fixed, rollers on the sides), top face driven by a prescribed u_z = d: a rigid piston, so every film on it
# has its closed form whatever the solid does. Far below the first mode u_z = d sin(k z) / sin(k Lz), which the slide
# films on the side walls see.
_COLUMN = (1.0 * UM, 0.5 * UM, 1.25 * UM)
_CELL = 0.25 * UM
_STROKE = 1e-12                        # m
_DRIVEN_HZ = (1e7, 3e7)                # squeeze numbers ~3 and ~10 of the 0.2 um film over 1 um
_HOLES = {'hole_radius': 0.1 * UM, 'hole_pitch': 0.4 * UM, 'plate_thickness': 0.5 * UM}
_LOW_PRESSURE = 100.0                  # Pa, the free-molecular films
_FILMS = {
    'air': (_SQUEEZE, 'z_hi', {'gap': _ANY_GAP, 'ambient_pressure': _PRESSURE, 'slip': 'veijola',
                               'mean_free_path_source': 'pressure', 'vents': 'y_sealed'}),
    'holes': (_SQUEEZE, 'z_hi', {'gap': _ANY_GAP, 'ambient_pressure': 0.0, 'slip': 'none', 'vents': 'none',
                                 'perforation': 'square', **_HOLES}),
    'near_wall': (_SQUEEZE, 'z_hi', {'gap': 1.0 * UM, 'ambient_pressure': _LOW_PRESSURE,
                                     'film_model': 'energy_transfer'}),
    'no_wall': (_SQUEEZE, 'z_hi', {'gap': 1.0 * UM, 'ambient_pressure': _LOW_PRESSURE, 'film_model': 'free_face'}),
    'comb': (_SLIDE, 'y_lo', {'gap': 2.0 * UM, 'slide_model': 'couette', 'mean_free_path': 0.0, 'area_factor': 3.0}),
    'inertia': (_SLIDE, 'x_lo', {'gap': 2.0 * UM, 'slide_model': 'stokes', 'mean_free_path': 0.0,
                                 'ambient_pressure': _PRESSURE}),
}
_FORCE_TOLERANCE = 2e-3                # film forces (4 P2 cells over the vent distance)
_IMPEDANCE_TOLERANCE = 1e-9            # impedances and uniform-pressure films: exact up to round-off
_POWER_TOLERANCE = 2e-3                # slide power (P2 profile) and the power balance of the drive
_HOLE_TOLERANCE = 1e-6                 # leak resistance against its quadrature

# ---- solid_fem3d_gas_film_peak: the same column, force-driven around its thickness mode over a 0.08 um incompressible
# strip film (Q ~ 350, the film ~1e-3 of the elastic stiffness): Q of the Lorentzian through three points of the peak
# against q_gas of the eigenfrequency study.
_PEAK_GAP = 0.08 * UM
_PEAK_LOAD = 1.0                       # Pa
_PEAK_FILM = {'gap': _PEAK_GAP, 'viscosity': _VISCOSITY, 'ambient_pressure': 0.0, 'slip': 'none', 'vents': 'y_sealed'}
_PEAK_TOLERANCE = 1e-2                 # second order in the film: not rigid under its pressure, other modes

# ---- solid_fem_gas_film_driven: a 1 x 0.5 um block on triangles (plane strain and axisymmetric), the top driven like
# the column: a line film in air, a slide film on a side wall, and the disc over an incompressible film.
_BLOCK = (1.0 * UM, 0.5 * UM)
_BLOCK_H = 0.125 * UM
_SWEEP_2D = (1e7, 1e8, 9)
_ROM_TOLERANCE = 1e-10


def _specs_of(films) -> list:
    return [FeatureSpec(name, kind, [face], params={'viscosity': _VISCOSITY, **values})
            for name, (kind, face, values) in films.items()]


def _column(title, features, study, geometry=()):
    youngs_modulus, poisson_ratio, density = _MATERIAL
    return _solid_spec(title, _COLUMN,
                       [MaterialSpec('column', properties=_elastic(youngs_modulus, poisson_ratio, rho=density),
                                     selection=['all'])],
                       [FeatureSpec('rollers', 'roller', ['x_lo', 'x_hi', 'y_lo', 'y_hi']),
                        FeatureSpec('clamp', 'fixed', ['z_lo']), *features], geometry=geometry, cell=_CELL, study=study)


def _sweep_study(frequencies):
    return StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': list(frequencies), 'snapshots': 'none'})


def _driven_spec():
    return _column('Self-test: gas films on a driven piston (tetrahedra)',
                   [FeatureSpec('drive', 'displacement', ['z_hi'], {'u_z': _STROKE}), *_specs_of(_FILMS)],
                   _sweep_study(_DRIVEN_HZ))


# ---- closed forms ----
def _thickness_frequency(height) -> float:
    """sqrt((lambda + 2 mu) / rho) / (4 height) [Hz] of the stored (float32) material."""
    youngs_modulus, poisson_ratio, density = (float32_value(value) for value in _MATERIAL)
    modulus = youngs_modulus * (1.0 - poisson_ratio) / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio))
    return math.sqrt(modulus / density) / (4.0 * height)


def _strip_impedance(omega, length, gap) -> complex:
    """Force per width and opening velocity [Pa s] of a strip of air vented at both ends, Veijola slip, mean free path
    of the kinetic theory: (length - (2 / kappa) tanh(kappa length / 2)) / (j omega C), kappa^2 = j omega C / a."""
    free_path = _VISCOSITY / _PRESSURE * math.sqrt(math.pi * _GAS_CONSTANT * _TEMPERATURE / (2.0 * _MOLAR_MASS))
    effective = _VISCOSITY / (1.0 + 9.638 * (free_path / gap) ** 1.159)
    storage = 1j * omega * gap / _PRESSURE
    kappa = cmath.sqrt(storage * 12.0 * effective / gap ** 3)
    return (length - 2.0 / kappa * cmath.tanh(kappa * length / 2.0)) / storage


def _hole_resistance() -> float:
    """Pressure per opening velocity [Pa s/m] of the perforated film without slip: the radial film flow to one hole by
    quadrature over its annular cell, and Poiseuille flow through the hole with the end correction 3 pi r_0 / 8."""
    radius, pitch, thickness = (_HOLES[name] for name in ('hole_radius', 'hole_pitch', 'plate_thickness'))
    cell = pitch ** 2
    outer = math.sqrt(cell / math.pi)
    r = np.linspace(radius, outer, 4001)
    slope = 12.0 * _VISCOSITY / _ANY_GAP ** 3 * (outer ** 2 - r ** 2) / (2.0 * r)
    pressure = np.concatenate([[0.0], np.cumsum(0.5 * (slope[1:] + slope[:-1]) * np.diff(r))])
    load = 2.0 * math.pi * r * pressure
    film = float(np.sum(0.5 * (load[1:] + load[:-1]) * np.diff(r))) / cell
    hole = 8.0 * _VISCOSITY * (thickness + 3.0 * math.pi * radius / 8.0) / (math.pi * radius ** 4) * cell
    return film + hole


def _stokes_impedance(omega, gap) -> complex:
    """mu q coth(q gap), q = sqrt(j omega rho / mu), of the oscillating shear flow to a wall (no slip)."""
    density = _PRESSURE * _MOLAR_MASS / (_GAS_CONSTANT * _TEMPERATURE)
    wave = cmath.sqrt(1j * omega * density / _VISCOSITY)
    return _VISCOSITY * wave / cmath.tanh(wave * gap)


def _rod_square(omega, height) -> float:
    """int_0^height (sin(k z) / sin(k height))^2 dz [m] of the longitudinal rod driven at its end."""
    k = math.pi / 2.0 * (omega / (2.0 * math.pi)) / _thickness_frequency(height) / height
    return (height / 2.0 - math.sin(2.0 * k * height) / (4.0 * k)) / math.sin(k * height) ** 2


def _rows(results, name) -> dict:
    """Columns of a film or support table as float arrays."""
    table = results.result(_SOLID, name)
    return {column: np.array([row[index] for row in table['rows']], dtype=np.float64)
            for index, column in enumerate(table['columns'])}


def _worst(values, references) -> float:
    values, references = np.asarray(values), np.asarray(references)
    if values.shape != references.shape:
        return math.inf
    return float(np.max(np.abs(values / references - 1.0)))


# ---- checks ----
def _check_driven(results_by_name):
    results = results_by_name['driven']
    omegas = 2.0 * math.pi * np.array(_DRIVEN_HZ)
    length_x, length_y, length_z = _COLUMN
    area = length_x * length_y
    thermal = math.sqrt(_MOLAR_MASS / (_GAS_CONSTANT * _TEMPERATURE))
    perimeter, gap = 2.0 * (length_x + length_y), _FILMS['near_wall'][2]['gap']
    pistons = {   # force per opening velocity [N s/m]
        'air': np.array([length_y * _strip_impedance(omega, length_x, _ANY_GAP) for omega in omegas]),
        'holes': np.full(2, area * _hole_resistance(), dtype=complex),
        'near_wall': np.full(2, area * perimeter / gap * _LOW_PRESSURE * thermal / (2.0 * math.pi) ** 1.5,
                             dtype=complex),
        'no_wall': np.full(2, area * 2.0 * math.sqrt(2.0 / math.pi) * _LOW_PRESSURE * thermal, dtype=complex)}
    tables = {name: _rows(results, name) for name in _FILMS}
    errors, tolerances = {}, {}
    for name, impedance in pistons.items():
        table = tables[name]
        # opening w = -d (the piston moves up into the gap), force along the opening = -Z j omega w
        force = table['force_re'] + 1j * table['force_im']
        errors[f'{name} force'] = _worst(force, impedance * 1j * omegas * _STROKE)
        errors[f'{name} power'] = _worst(table['power'], 0.5 * impedance.real * (omegas * _STROKE) ** 2)
        tolerance = {'air': _FORCE_TOLERANCE, 'holes': _HOLE_TOLERANCE}.get(name, _IMPEDANCE_TOLERANCE)
        tolerances[f'{name} force'] = tolerances[f'{name} power'] = tolerance
    comb = _FILMS['comb'][2]
    slides = {'comb': (np.full(2, comb['area_factor'] * _VISCOSITY / comb['gap'], dtype=complex), length_x),
              'inertia': (np.array([_stokes_impedance(omega, _FILMS['inertia'][2]['gap']) for omega in omegas]),
                          length_y)}
    square = np.array([_rod_square(omega, length_z) for omega in omegas]) * _STROKE ** 2
    for name, (impedance, width) in slides.items():
        table = tables[name]
        errors[f'{name} impedance'] = _worst(table['impedance_re'] + 1j * table['impedance_im'], impedance)
        errors[f'{name} power'] = _worst(table['power'], 0.5 * impedance.real * omegas ** 2 * width * square)
        tolerances[f'{name} impedance'], tolerances[f'{name} power'] = _IMPEDANCE_TOLERANCE, _POWER_TOLERANCE
    # the drive feeds what the films take: Re(F conj(j omega d)) / 2 = omega d Im F / 2 (lossless solid)
    drive = 0.5 * omegas * _STROKE * _rows(results, 'drive')['F_z_im']
    taken = sum(table['power'] for table in tables.values())
    errors['power balance'], tolerances['power balance'] = _worst(drive, taken), _POWER_TOLERANCE
    return scaled_worst_result(errors, tolerances, drive_power_W=drive.tolist(), film_power_W=taken.tolist(),
                               films={name: {column: values.tolist() for column, values in table.items()}
                                      for name, table in tables.items()})


def _peak_q() -> float:
    """omega m_eff / c of the strip film: c = mu Ly Lx^3 / H^3, m_eff = rho V / 2."""
    length_x, length_y, length_z = _COLUMN
    damping = _VISCOSITY * length_y * length_x ** 3 / _PEAK_GAP ** 3
    mass = float32_value(_MATERIAL[2]) * length_x * length_y * length_z / 2.0
    return 2.0 * math.pi * _thickness_frequency(length_z) * mass / damping


def _peak_specs():
    film = FeatureSpec('film', _SQUEEZE, ['z_hi'], params=dict(_PEAK_FILM))
    centre, half_width = _thickness_frequency(_COLUMN[2]), 0.5 / _peak_q()
    point = GeometrySpec('p', 'point', {'x': 0.5 * UM, 'y': 0.25 * UM, 'z': 1.0 * UM})
    return {
        'modal': _column('Self-test: squeeze-film Q of a mode (tetrahedra)', [film],
                         StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1})),
        'driven': _column('Self-test: squeeze-film Q of a driven peak (tetrahedra)',
                          [film, FeatureSpec('load', 'boundary_load', ['z_hi'], {'t_z': _PEAK_LOAD}),
                           FeatureSpec('probe', 'frequency_probe', ['p'])],
                          _sweep_study([centre * (1.0 + shift) for shift in (-half_width, 0.0, half_width)]), [point])}


def _lorentzian(frequencies, amplitudes) -> tuple:
    """(f_0, Q) of 1 / |u|^2 = a ((x_0 - x)^2 + x_0 x / Q^2), x = f^2, through three points."""
    centre = frequencies[1]
    s = (frequencies / centre) ** 2 - 1.0
    inverse = (amplitudes[1] / amplitudes) ** 2
    curvature, slope, value = np.linalg.solve(np.stack([s ** 2, s, np.ones(3)], axis=1), inverse)
    slope, value = slope / curvature, value / curvature
    shift = 0.0
    for _ in range(50):
        width = (value - shift ** 2) / (1.0 + shift)
        shift = 0.5 * ((1.0 + shift) * width - slope)
    return centre * math.sqrt(1.0 + shift), (1.0 / math.sqrt(width) if width > 0.0 else math.nan)


def _check_peak(results_by_name):
    modal, driven = results_by_name['modal'], results_by_name['driven']
    row = _rows(modal, 'film')
    probe = driven.result(_SOLID, 'probe')
    frequency, quality = _lorentzian(np.asarray(probe['x'], dtype=np.float64),
                                     np.asarray(probe['series']['u_z_abs'], dtype=np.float64))
    q_gas = float(row['q_gas'][0])
    return scaled_worst_result({'driven Q': abs(quality / q_gas - 1.0), 'closed form': abs(q_gas / _peak_q() - 1.0)},
                               {'driven Q': _PEAK_TOLERANCE, 'closed form': _PEAK_TOLERANCE},
                               driven_q=quality, modal_q=q_gas, closed_form_q=_peak_q(), peak_Hz=frequency,
                               mode_Hz=float(row['frequency'][0]))


def _block_spec(method, geometry):
    youngs_modulus, poisson_ratio, density = _MATERIAL
    disc = geometry == 'axisymmetric'
    films = ({'disc': (_SQUEEZE, 'y_hi', {'gap': _ANY_GAP, 'ambient_pressure': 0.0, 'slip': 'none'})} if disc else
             {'air': (_SQUEEZE, 'y_hi', dict(_FILMS['air'][2], vents='all')),
              'comb': (_SLIDE, 'x_lo', dict(_FILMS['comb'][2]))})
    settings = {'frequency_start': _SWEEP_2D[0], 'frequency_stop': _SWEEP_2D[1], 'n_frequencies': _SWEEP_2D[2],
                'snapshots': 'none', 'sweep_method': method}
    if method == 'adaptive':
        settings['rom_tolerance'] = _ROM_TOLERANCE
    features = [FeatureSpec('sides', 'roller', ['x_hi'] if disc else ['x_lo', 'x_hi']),
                FeatureSpec('clamp', 'fixed', ['y_lo']),
                FeatureSpec('drive', 'displacement', ['y_hi'], {'u_y': _STROKE}), *_specs_of(films)]
    return ModelSpec(
        title=f'Self-test: gas films on triangles ({geometry}, {method} sweep)',
        domain=DomainSpec(size_x=_BLOCK[0], size_y=_BLOCK[1]),
        materials=[MaterialSpec('block', properties=_elastic(youngs_modulus, poisson_ratio, rho=density),
                                selection=['all'])],
        physics=[PhysicsSpec(_SOLID, 'solid_mechanics', settings={'geometry': geometry}, features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_BLOCK_H)],
        solver_defaults=cpu_defaults(), study=StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings=settings))


def _block_specs():
    return {'direct': _block_spec('direct', 'planar'), 'adaptive': _block_spec('adaptive', 'planar'),
            'disc': _block_spec('direct', 'axisymmetric')}


def _check_block(results_by_name):
    errors, tolerances = {}, {}
    omegas = 2.0 * math.pi * np.linspace(*_SWEEP_2D)
    width, height = _BLOCK
    comb = _FILMS['comb'][2]
    drag = comb['area_factor'] * _VISCOSITY / comb['gap']
    for name in ('direct', 'adaptive'):
        air, slide = _rows(results_by_name[name], 'air'), _rows(results_by_name[name], 'comb')
        impedance = np.array([_strip_impedance(omega, width, _ANY_GAP) for omega in omegas])
        errors[f'{name} force'] = _worst(air['force_re'] + 1j * air['force_im'], impedance * 1j * omegas * _STROKE)
        errors[f'{name} slide power'] = _worst(
            slide['power'], 0.5 * drag * (omegas * _STROKE) ** 2
            * np.array([_rod_square(omega, height) for omega in omegas]))
        tolerances[f'{name} force'], tolerances[f'{name} slide power'] = _FORCE_TOLERANCE, _POWER_TOLERANCE
    # disc of radius R vented at its rim, incompressible: c = 3 pi mu R^4 / (2 H^3)
    disc = _rows(results_by_name['disc'], 'disc')
    damping = 1.5 * math.pi * _VISCOSITY * width ** 4 / _ANY_GAP ** 3
    errors['disc force'] = _worst(disc['force_re'] + 1j * disc['force_im'], 1j * omegas * damping * _STROKE)
    tolerances['disc force'] = _FORCE_TOLERANCE
    return scaled_worst_result(errors, tolerances)


GAS_FILM_3D_CASES = (
    SelfTestCase(
        name='solid_fem3d_gas_film_driven',
        label='Solid mechanics 3D on tetrahedra: gas films in the driven response',
        description=('frequency_response of solid_mechanics_3d (cpu, builtin tetrahedra, P2, host SuperLU) on a 1 x '
                     '0.5 x 1.25 um column fixed on z_lo with rollers on the sides, its top face driven by a '
                     f'prescribed u_z (a rigid piston) at {_DRIVEN_HZ[0]:g} and {_DRIVEN_HZ[1]:g} Hz. Film force per '
                     'displacement and dissipated power of four squeeze_film_damping features on it: air at 1 atm with '
                     'slip and the mean free path from the pressure, vented at two sides, against the compressible '
                     f'strip (tolerance {_FORCE_TOLERANCE:g}); a sealed film with etch holes against the radial cell '
                     f'flow (by quadrature) plus the hole resistance ({_HOLE_TOLERANCE:g}); the two free-molecular '
                     f'models at 100 Pa against their formulas ({_IMPEDANCE_TOLERANCE:g}). Two slide_film_damping '
                     'features on the side walls: mu / d times area_factor 3 and mu q coth(q d) with gas inertia, '
                     f'their power over the rod profile ({_POWER_TOLERANCE:g}). The power fed by the drive (its '
                     f'reaction) equals the sum taken by the films ({_POWER_TOLERANCE:g}). measured = error = the '
                     'worst deviation in tolerance units, tolerance 1.'),
        specs=lambda: {'driven': _driven_spec()}, check=_check_driven),
    SelfTestCase(
        name='solid_fem3d_gas_film_peak',
        label='Solid mechanics 3D on tetrahedra: squeeze-film Q of a driven peak',
        description=('The column of solid_fem3d_gas_film_driven over a 0.08 um incompressible film vented at two sides '
                     '(Q about 350): an eigenfrequency study gives the perturbative q_gas of the thickness mode, a '
                     'frequency_response with a pressure load gives the amplitude at three frequencies within the '
                     'resonance width, and the Lorentzian through them the driven Q. Driven Q against q_gas, and q_gas '
                     f'against omega (rho V / 2) H^3 / (mu Ly Lx^3), within {_PEAK_TOLERANCE:g}. measured = error = '
                     'the worst deviation in tolerance units, tolerance 1.'),
        specs=_peak_specs, check=_check_peak),
)
GAS_FILM_2D_CASES = (
    SelfTestCase(
        name='solid_fem_gas_film_driven',
        label='Solid mechanics on triangles: gas films in the driven response',
        description=('frequency_response of solid_mechanics on triangles (cpu, P2) for a 1 x 0.5 um block fixed at the '
                     'bottom with rollers on the sides, its top driven by a prescribed u_y, '
                     f'{_SWEEP_2D[2]} frequencies {_SWEEP_2D[0]:g} to {_SWEEP_2D[1]:g} Hz. Plane strain, sweep_method '
                     'direct and adaptive: the force of a line film in air vented at both ends against the '
                     f'compressible strip ({_FORCE_TOLERANCE:g}) and the power of a Couette slide film on a side wall '
                     f'({_POWER_TOLERANCE:g}). Axisymmetric: the disc over an incompressible film, c = 3 pi mu R^4 / '
                     f'(2 H^3) ({_FORCE_TOLERANCE:g}). measured = error = the worst deviation in tolerance units, '
                     'tolerance 1.'),
        specs=_block_specs, check=_check_block),
)
