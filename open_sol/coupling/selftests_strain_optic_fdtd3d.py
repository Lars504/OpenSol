"""Shear part of the 3D strain-optic change in em_fdtd_3d (solid_em_strain_optic_3d into physics.em3d.tensor_update3d),
CPU: a sheared block against the closed form, the turn of the polarisation behind a sheared plate, the diagonal run
below the threshold, the cells that take no shear, a mirrored half against the whole."""
import math

import numpy as np

from ..core.constants import C0, FACES_3D
from ..model.schema import FREQUENCY_DOMAIN_STUDY, SelfTestCase
from ..model.selftest_helpers import SubChecks, cpu_defaults, max_relative_error, no_runs
from ..model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                          PhysicsSpec, StudySpec)

_COUPLING = 'solid_em_strain_optic_3d'    # = definitions_strain_optic3d (it imports this module lazily)
_SOLID, _EM = 'solid', 'em'
_SHEAR = ('eps_xy', 'eps_xz', 'eps_yz')
_SEED = 11

# ---- sheared block: 6 x 6 x 6 cells of 0.1 um, u = (0, g x, 0), closed PEC box ----
_BLOCK, _BLOCK_CELLS = 0.6e-6, 6
_GLASS = {'youngs_modulus': 70e9, 'poisson_ratio': 0.17, 'photoelastic_p11': 0.121, 'photoelastic_p12': 0.27}
_INDEX = 1.45
_ANGLE = 0.03                             # g: engineering shear strain, so that float32 values resolve the change
_WAVELENGTH = 1e-6
_BLOCK_DURATION = 5e-15                   # s: ~30 steps (the change is read, not the wave)
_CHANGE_TOLERANCE = 5e-4                  # of the largest change: float32 strain and permittivity

# ---- sheared plate: a periodic column of 10 nm cells along z ----
_CELL, _PLATE_CELLS, _PML, _GAP = 10e-9, 100, 15, 20   # _GAP: cells between layer, sheet, plate and probe
_PLATE_EPS, _PLATE_SHEAR = 2.25, 0.18     # r = 0.08: the two 45 degree axes differ by 0.75 rad over the plate
_PLATE_WAVELENGTHS = (0.9e-6, 1.0e-6, 1.1e-6)
_PLATE_DURATION = 100e-15                 # s: pulse 32 fs + round trips in the plate (10 fs, 1/25 left per trip)
_PLATE_TOLERANCE = 0.02                   # phase error of 10 nm cells as in em3d_tensor_wave_plate

# ---- engine checks ----
_WALL_CELL = 50e-9
_STEPS = 60
_MIRROR_TOLERANCE = 2e-5                  # float32 round-off over the steps


# ---- strain_optic_fdtd_3d_block ----
def _block_spec(keep_shear=True):
    """solid_mechanics_3d sheared by u_y = g x and em_fdtd_3d (closed box, a short dipole pulse) on one box mesh."""
    cell = _BLOCK / _BLOCK_CELLS
    shear_stress = _ANGLE * _GLASS['youngs_modulus'] / (2.0 * (1.0 + _GLASS['poisson_ratio']))

    def held(face, height):
        return FeatureSpec(f'hold_{face}', 'displacement', [face], {'u_x': 0.0, 'u_y': height})

    def pulled(face, traction):
        return FeatureSpec(f'pull_{face}', 'boundary_load', [face], {'t_x': traction, 't_y': 0.0, 't_z': 0.0})
    supports = [held('x_lo', 0.0), held('x_hi', _ANGLE * _BLOCK), pulled('y_lo', -shear_stress),
                pulled('y_hi', shear_stress), FeatureSpec('hold_z_lo', 'roller', ['z_lo']),
                FeatureSpec('hold_z_hi', 'roller', ['z_hi'])]
    return ModelSpec(
        title='Self-test: shear part of the strain-optic change in em_fdtd_3d',
        domain=DomainSpec(size_x=_BLOCK, size_y=_BLOCK, size_z=_BLOCK),
        geometry=[GeometrySpec('source_point', 'point', dict.fromkeys('xyz', 2.5 * cell))],
        materials=[MaterialSpec('block', properties={'eps_r': _INDEX ** 2, **_GLASS}, selection=['all'])],
        physics=[PhysicsSpec(_SOLID, 'solid_mechanics_3d', features=supports),
                 PhysicsSpec(_EM, 'em_fdtd_3d', settings={f'bc_{face}': 'pec' for face in FACES_3D}, features=[
                     FeatureSpec('dipole', 'dipole_source', ['source_point'],
                                 {'dipole_axis': 'z', 'waveform': 'gaussian', 'wavelength': _WAVELENGTH,
                                  'bandwidth': 1.0, 'current_moment': 1e-12})])],
        couplings=[CouplingSpec('stress', _COUPLING, _SOLID, _EM, params={'keep_shear': keep_shear})],
        mesh=MeshSpec(mode='uniform', dx=cell),
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=FREQUENCY_DOMAIN_STUDY, settings={'wavelengths': [_WAVELENGTH],
                                                               'max_duration': _BLOCK_DURATION}))


def _stepped_tensors(engine):
    """(host (cells, 3, 3) tensors, how many cells) the engine steps with an off-diagonal entry."""
    rows = np.asarray(engine.tensor_update.row)
    rows = rows[rows != 0]
    return np.asarray(engine.tensor_update.tensors)[rows], rows.size


def _check_block(_results_by_name):
    from ..model.meshing import estimate_memory
    from ..model.schema import get_registry
    from ..model.validate import validate
    from .selftests_strain_optic3d import _run
    checks = SubChecks()
    # S_6 = g, isotropic p44 = (p11 - p12) / 2: d eps_xy = -n0^4 p44 g, nothing else changes
    expected = -0.5 * _INDEX ** 4 * (_GLASS['photoelastic_p11'] - _GLASS['photoelastic_p12']) * _ANGLE
    tensor = _INDEX ** 2 * np.eye(3)
    tensor[0, 1] = tensor[1, 0] = expected
    tensors, count = _run(_block_spec(), lambda solid, optics: _stepped_tensors(optics.engine))
    checks.add('all_cells_but_the_walls', count == (_BLOCK_CELLS - 2) ** 3, count)
    checks.add_error('closed_form', np.abs(tensors - tensor).max() / abs(expected), _CHANGE_TOLERANCE,
                     expected=expected)
    checks.add_raises('dropped_shear_refused', lambda: _run(_block_spec(keep_shear=False), lambda *_: None),
                      RuntimeError)

    # validation and estimate
    registry = get_registry()

    def messages(level):
        return [issue.message for issue in validate(_block_spec(), registry) if issue.level == level]
    found = messages('error')
    checks.add('model_accepted', not found, found)
    found = messages('info')
    checks.add('cost_told', any('keep_shear' in text for text in found), found)
    kept, dropped = (estimate_memory(_block_spec(keep), {}, registry).gpu_steady for keep in (True, False))
    checks.add_bound('estimate_counts_the_shear', kept - dropped, (12 + 26) * _BLOCK_CELLS ** 3, at_least=True)
    return checks.result()


# ---- strain_optic_fdtd_3d_plate ----
def _column(eps, shear=0.0):
    """Engine of a periodic column along z: a plate of permittivity eps with the coupled change eps_xy = shear in
    vacuum; (engine, sheet row, probe row)."""
    from ..physics.em3d.selftests_tensor3d import _all_faces, _domain, _filled
    from ..physics.em3d.engine3d import FDTDEngine3D
    n = 2 * _PML + 3 * _GAP + _PLATE_CELLS
    sheet = _PML + _GAP
    plate = slice(sheet + _GAP, sheet + _GAP + _PLATE_CELLS)
    tensors = _filled((1, 1, n), np.eye(3))
    tensors[:, :, plate] = eps * np.eye(3)
    faces = {**_all_faces('periodic'), 'z_lo': 'cpml', 'z_hi': 'cpml'}
    domain = _domain((np.full(1, 1e-6), np.full(1, 1e-6), np.full(n, _CELL)), faces, tensors, npml=_PML, shear=False)
    engine = FDTDEngine3D(domain, domain.boundary_config, 'single')
    if shear:
        engine.coupled_shear['eps_xy'] = np.zeros((1, 1, n), dtype=np.float32)
        engine.coupled_shear['eps_xy'][:, :, plate] = shear
    engine.rebuild_materials()
    return engine, sheet, plate.stop + _GAP // 2


def _spectra(eps, shear=0.0):
    """(2, wavelengths) spectra of E_x and E_y behind the plate for an E_x sheet pulse."""
    engine, sheet, probe = _column(eps, shear)
    omegas = 2.0 * math.pi * C0 / np.array(_PLATE_WAVELENGTHS)
    width, delay = 4e-15, 16e-15
    samples = np.empty((2, int(_PLATE_DURATION / engine.dt)))
    for step in range(samples.shape[1]):
        engine.advance((), ())
        time = (step + 0.5) * engine.dt - delay
        engine.fields.ex[0, 0, sheet] += np.float32(math.cos(omegas[1] * time) * math.exp(-(time / width) ** 2))
        samples[:, step] = engine.fields.ex[0, 0, probe], engine.fields.ey[0, 0, probe]
    times = engine.dt * (np.arange(samples.shape[1]) + 1.0)
    return samples @ np.exp(-1j * times[:, None] * omegas)


def _check_plate(_results_by_name):
    """eps_xy = d turns the principal axes by 45 degrees, with eps +- d along (1, +-1)."""
    checks = SubChecks()
    along, across = _spectra(_PLATE_EPS, _PLATE_SHEAR) / _spectra(1.0)[0]
    phase = 2.0 * math.pi * _PLATE_CELLS * _CELL / np.array(_PLATE_WAVELENGTHS)

    def transmission(eps):   # over the same length of vacuum, both faces of the plate included
        index = math.sqrt(eps)
        return np.exp(1j * phase) / (np.cos(index * phase) + 0.5j * (index + 1.0 / index) * np.sin(index * phase))
    plus, minus = transmission(_PLATE_EPS + _PLATE_SHEAR), transmission(_PLATE_EPS - _PLATE_SHEAR)
    for name, values, expected in (('along', along, 0.5 * (plus + minus)), ('across', across, 0.5 * (plus - minus))):
        checks.add_error(f'transmission_{name}', np.abs(values - expected).max(), _PLATE_TOLERANCE,
                         magnitudes=np.abs(values).tolist(), expected=np.abs(expected).tolist())
    checks.add_bound('polarisation_turns', np.abs(across).min(), 10.0 * _PLATE_TOLERANCE, at_least=True)
    return checks.result()


# ---- strain_optic_fdtd_3d_rules ----
def _coupled_engine(shape, faces, diagonal, shear, sigma=None, pec=None):
    """FDTDEngine3D of _WALL_CELL cells with the (nx, ny, nz, 3) diagonal and the coupled {name: array} changes."""
    from ..physics.em3d.engine3d import FDTDEngine3D
    from ..physics.em3d.selftests_tensor3d import _cubic, _domain
    tensors = np.zeros((*shape, 3, 3))
    tensors[..., range(3), range(3)] = diagonal
    domain = _domain(_cubic(shape, _WALL_CELL), faces, tensors, sigma=sigma, shear=False)
    engine = FDTDEngine3D(domain, domain.boundary_config, 'single')
    if pec is not None:
        engine.add_pec(tuple(slice(0, count) for count in shape), pec)
    engine.coupled_shear.update({name: np.asarray(values, dtype=np.float32) for name, values in shear.items()})
    engine.rebuild_materials()
    return engine


def _check_threshold(checks, rng):
    from ..physics.em3d.selftests_tensor3d import _all_faces, _random_fields, _stepped
    from ..physics.em3d.tensor_update3d import COUPLED_ROUND_OFF, COUPLED_SHEAR_LIMIT
    shape, eps = (6, 5, 4), 4.0
    walls = _all_faces('pmc')
    diagonal = np.full((*shape, 3), eps)
    diagonal[:2] = 1.0

    def engine(share, **options):
        return _coupled_engine(shape, walls, diagonal, {} if share is None else
                               {name: np.where(diagonal[..., 0] > 1.0, share * eps, 0.0) for name in _SHEAR},
                               **options)
    plain, below, above = engine(None), engine(0.9 * COUPLED_ROUND_OFF), engine(1.1 * COUPLED_ROUND_OFF)
    checks.add('no_update_below_the_threshold', below.tensor_update is None and plain.tensor_update is None)
    checks.add('update_above_the_threshold', above.tensor_update is not None)
    start = _random_fields(rng, plain)
    runs = [_stepped(item, start, _STEPS) for item in (plain, below, above)]
    checks.add('equal_below_the_threshold', all(np.array_equal(*pair) for pair in zip(*runs[:2])))
    checks.add_error('continuous_above_it', max(map(max_relative_error, runs[2], runs[0])), 5e-3)
    checks.add_raises('large_change_refused', lambda: engine(1.1 * COUPLED_SHEAR_LIMIT))

    # a conducting cell and its six neighbours keep the diagonal, a conductor cell only itself
    sigma, pec = np.zeros(shape), np.zeros(shape, dtype=bool)
    sigma[4, 2, 2] = 10.0
    pec[4, 2, 2] = True
    whole = (diagonal[..., 0] > 1.0).sum()
    for name, options, missing in (('conducting', {'sigma': sigma}, 7), ('conductor', {'pec': pec}, 1)):
        counted = int(np.count_nonzero(engine(0.01, **options).tensor_update.row))
        checks.add(f'{name}_cell', counted == whole - missing, [counted, int(whole - missing)])


def _check_mirror(checks, rng):
    """The half model behind a mirror plane against the whole one: eps_xy, eps_xz are odd across x, eps_yz is even."""
    from ..physics.em3d.selftests_tensor3d import _E, _H, _all_faces, _stepped
    half_cells, across = 4, (5, 4)
    walls = _all_faces('pmc')
    diagonal = rng.uniform(2.0, 4.0, (half_cells, *across, 3))
    shear = {name: 0.05 * rng.uniform(-1.0, 1.0, (half_cells, *across)) for name in _SHEAR}
    odd = {'eps_xy': -1.0, 'eps_xz': -1.0, 'eps_yz': 1.0}
    start = [rng.standard_normal((half_cells, *across)).astype(np.float32) for _ in range(3)]
    start[0][-1], start[1][:, -1], start[2][:, :, -1] = 0.0, 0.0, 0.0   # faces of the grid edges
    plane = rng.standard_normal((1, *across)).astype(np.float32)        # E_x on the mirror plane
    for kind, sign in (('symmetric', 1.0), ('antisymmetric', -1.0)):    # parity of the tangential E
        whole = _coupled_engine((2 * half_cells, *across), walls, np.concatenate((diagonal[::-1], diagonal)),
                                {name: np.concatenate((odd[name] * values[::-1], values))
                                 for name, values in shear.items()})
        half = _coupled_engine((half_cells + 1, *across), {**walls, 'x_lo': kind},
                               np.concatenate((diagonal[:1], diagonal)),
                               {name: np.concatenate((odd[name] * values[:1], values))
                                for name, values in shear.items()})
        on_plane = plane if kind == 'antisymmetric' else np.zeros_like(plane)
        held = [np.concatenate((on_plane, start[0]))]
        held += [np.concatenate((np.float32(sign) * field[:1], field)) for field in start[1:]]
        full = [np.concatenate((np.float32(-sign) * start[0][:-1][::-1], on_plane, start[0]))]
        full += [np.concatenate((np.float32(sign) * field[::-1], field)) for field in start[1:]]
        checks.add_error(f'time_step_{kind}', abs(half.dt / whole.dt - 1.0), 1e-6)
        runs = [_stepped(engine, fields, _STEPS) for engine, fields in ((half, held), (whole, full))]
        errors = {}
        for name, values, reference in zip((*_E, *_H), *runs):
            errors[name] = max_relative_error(values[1:], reference[half_cells:],
                                              scale=np.abs(reference).max())
        checks.add_error(f'mirror_{kind}', max(errors.values()), _MIRROR_TOLERANCE, errors=errors)


def _check_left_out(checks):
    """The coupling judges the shear of cells that take none like a dropped one."""
    from ..core.model_check import STRICT
    from ..physics.mechanics.strain_optic3d import StrainOpticChange3D
    from .selftests_strain_optic3d import _materials_stand_in, _solid_stand_in, _strain

    def change(held):
        solid = _solid_stand_in(np.repeat(_strain(1e-3, 5e-3), 2, axis=0))
        cells = np.arange(2)
        return StrainOpticChange3D('stress', solid, _materials_stand_in(2, 1.0, 0.0), np, cells, cells, np.eye(3), (),
                                   True, STRICT, uncoupled=lambda: held)
    checks.add_raises('left_out_shear_refused', lambda: change(np.array([True, True])).row(0))
    checks.add_error('kept_shear', abs(float(change(None).row(5)[0]) / 5e-3 - 1.0), 1e-6)


def _check_rules(_results_by_name):
    checks, rng = SubChecks(), np.random.default_rng(_SEED)
    _check_threshold(checks, rng)
    _check_mirror(checks, rng)
    _check_left_out(checks)
    return checks.result()


STRAIN_OPTIC_FDTD_3D_CASES = (
    SelfTestCase(
        name='strain_optic_fdtd_3d_block', label='Shear part of the strain-optic change in em_fdtd_3d',
        description=(
            f'A {_BLOCK * 1e6:g} um glass cube of {_BLOCK_CELLS}^3 cells sheared by u_y = g x, g = {_ANGLE:g} (pure '
            'shear stress), solid_mechanics_3d coupled to em_fdtd_3d in a closed box, frequency_domain study: every '
            'cell but the wall layer steps eps_xy = -n0^4 (p11 - p12) / 2 g beside n0^2 on the diagonal (to '
            f'{_CHANGE_TOLERANCE:g} of the change); with keep_shear off the run is refused; validation accepts the '
            'model and tells the cost, and the memory estimate counts it.'),
        specs=no_runs, check=_check_block, max_wall_time=60.0),
    SelfTestCase(
        name='strain_optic_fdtd_3d_plate', label='Polarisation behind a sheared plate (em_fdtd_3d)',
        description=(
            f'An E_x pulse through a {_PLATE_CELLS * _CELL * 1e6:g} um plate of permittivity {_PLATE_EPS:g} with a '
            f'coupled eps_xy = {_PLATE_SHEAR:g}: E_x and E_y behind it against the transmission of the two principal '
            'axes at 45 degrees, eps +- eps_xy, both faces included (complex amplitudes at three wavelengths to '
            f'{_PLATE_TOLERANCE:g}, the phase error of the cells).'),
        specs=no_runs, check=_check_plate, max_wall_time=60.0),
    SelfTestCase(
        name='strain_optic_fdtd_3d_rules', label='Coupled shear in em_fdtd_3d: threshold, left-out cells, mirrors',
        description=(
            'Small grids stepped directly: below 1e-5 of the diagonal no update exists and the fields equal the '
            'diagonal run bit for bit, just above they stay near it, above a tenth the change is refused; a conducting '
            'cell and its neighbours and a conductor cell take no shear; a half model behind a symmetric or '
            f'antisymmetric plane gives the fields of the whole one over {_STEPS} steps (to {_MIRROR_TOLERANCE:g}, '
            'uncalibrated); the coupling refuses a large shear part in cells that take none.'),
        specs=no_runs, check=_check_rules, max_wall_time=60.0),
)
