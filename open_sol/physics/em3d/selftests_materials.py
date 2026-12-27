"""Material self-tests of em_fdtd_3d (B2 materials): dipole power in a uniaxial crystal (eps_xx / eps_yy / eps_zz), the
3D EM + heat chain (em_heat_joule absorbed power of a weak absorber against the exact dipole near field,
heat_em_thermo_optic through a uniformly heated medium), the uint16 index re-quantisation of a continuous eps_r and
the dispersive pole kernels (velocity form, stored weights, fused region launches)."""
import math

import numpy as np

from ...core.constants import C0, EPS0, ETA0
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec,
                           ModelSpec, PhysicsSpec, StudySpec)
from .selftests import DEFAULT_COURANT, cubic_time_step, dipole_flux_errors

_EM = 'em'
_HEAT = 'heat'
_EM_TYPE = 'em_fdtd_3d'               # literals (selftests never import the definitions)
_FLUX_FEATURE = 'radiated_power'
_CELL = 40e-9                         # m, cubic cells
_PML_CELLS = 10
_DT = cubic_time_step(_CELL)         # the 3D Courant step of the uniform grid (default courant_factor)
_MOMENT = 1e-12                       # A m (= selftests._MOMENT, which dipole_flux_errors assumes)
_TOLERANCE = 0.05

# ---- uniaxial crystal: eps_xx = eps_yy = eps_t, eps_zz = eps_z everywhere (CPML included) ----
_EPS_T, _EPS_Z = 2.25, 4.0
_UNIAXIAL_SIZE = 1.2e-6               # m cube (30 cells), dipole at the centre, flux box 0.2 - 1.0 um
_UNIAXIAL_BOX = (0.2e-6, 1.0e-6)
_UNIAXIAL_WAVELENGTH = 2.0e-6         # m vacuum: >= 22 cells per wavelength in the crystal (n <= 2)
_UNIAXIAL_BAND = (1.8e-6, 2.2e-6, 3)
# s: pulse 2 t0 = 38 fs at 2 um plus the box transit at n = 2 (2.7 fs); validation bound 2 t0 + diagonal x 2 / c = 52 fs
_UNIAXIAL_DURATION = 60e-15


def _uniaxial_power_ratio(axis):
    """Radiated power of a dipole along axis in the uniaxial crystal over the vacuum value eta0 k0^2 (I l)^2 /
    (12 pi): z (optic axis) sqrt(eps_t); x or y 3/4 sqrt(eps_t) + 1/4 eps_z / sqrt(eps_t) (ordinary + extraordinary)."""
    if axis == 'z':
        return math.sqrt(_EPS_T)
    return 0.75 * math.sqrt(_EPS_T) + 0.25 * _EPS_Z / math.sqrt(_EPS_T)


def _flux_box_spec(title, size, materials, wavelength, band, duration, axis='z', box=None, extra_physics=(),
                   couplings=()):
    """em_fdtd_3d cube of `size` with a gaussian dipole along axis at the centre and a closed flux box."""
    centre = 0.5 * size
    lo, hi = box if box is not None else (size / 6.0, size * 5.0 / 6.0)
    return ModelSpec(
        title=title,
        domain=DomainSpec(size_x=size, size_y=size, size_z=size),
        geometry=[GeometrySpec('dipole_point', 'point', {'x': centre, 'y': centre, 'z': centre}),
                  GeometrySpec('flux_surface', 'box', {'x0': lo, 'y0': lo, 'z0': lo, 'x1': hi, 'y1': hi, 'z1': hi})],
        materials=materials,
        physics=[*extra_physics, PhysicsSpec(_EM, _EM_TYPE, settings={'pml_cells': _PML_CELLS}, features=[
            FeatureSpec('dipole', 'dipole_source', ['dipole_point'],
                        {'dipole_axis': axis, 'waveform': 'gaussian', 'wavelength': wavelength, 'bandwidth': 0.5,
                         'current_moment': _MOMENT}),
            FeatureSpec(_FLUX_FEATURE, 'flux_box', ['flux_surface'],
                        {'wavelength_start': band[0], 'wavelength_stop': band[1], 'n_wavelengths': band[2]})])],
        couplings=list(couplings),
        mesh=MeshSpec(mode='uniform', dx=_CELL),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration}))


def _uniaxial_specs():
    crystal = [MaterialSpec('crystal', properties={'eps_xx': _EPS_T, 'eps_yy': _EPS_T, 'eps_zz': _EPS_Z},
                            selection=['all'])]
    return {f'dipole_{axis}': _flux_box_spec(f'Self-test: {axis} dipole in a uniaxial crystal (3D)', _UNIAXIAL_SIZE,
                                             crystal, _UNIAXIAL_WAVELENGTH, _UNIAXIAL_BAND, _UNIAXIAL_DURATION, axis,
                                             _UNIAXIAL_BOX)
            for axis in ('z', 'x')}


def _check_uniaxial(results_by_name):
    errors, details = {}, {}
    for axis in ('z', 'x'):
        errors[axis], details[axis] = dipole_flux_errors(results_by_name[f'dipole_{axis}'],
                                                         _uniaxial_power_ratio(axis))
        details[axis]['power_ratio'] = _uniaxial_power_ratio(axis)
    error = max(errors.values())
    return {'measured': error, 'expected': 0.0, 'error': error, 'tolerance': _TOLERANCE,
            'details': {'relative_errors': errors, **details}}


# ---- 3D EM + heat chain ----
_T0 = 300.0                           # K
_CONDUCTIVITY = 1.0                   # W/(m*K) everywhere (heat only needs an anchored conductor)
# joule run: cw z dipole in vacuum, weak absorber cube in its equatorial near field, stationary heat every _HEAT_EVERY
_JOULE_SIZE = 1.6e-6                  # m cube (40 cells): the absorber stays 8 cells from the CPML
_JOULE_WAVELENGTH = 1.0e-6            # m
_DIPOLE_POSITION = (0.82e-6, 0.82e-6, 0.80e-6)   # cell centre in x, y (containing cell of the mid point), z face
_ABSORBER = ((1.12e-6, 1.28e-6), (0.72e-6, 0.92e-6), (0.68e-6, 0.92e-6))   # m, cell edges: 4 x 5 x 6 cells
_SIGMA_OVER_OMEGA_EPS0 = 0.05         # weak loss: the field inside differs by ~|3 / (eps_c + 2)|^2 - 1 ~ 3e-4
# heat every = 24 half periods of the cw source in EM steps (rounded): the window mean of cos^2 is off by ~4e-4
_HEAT_HALF_PERIODS = 24
_HEAT_EVERY = int(round(_HEAT_HALF_PERIODS * _JOULE_WAVELENGTH / (2.0 * C0 * _DT)))
# the last window starts after 24 periods: cw ramp 1 - exp(-t / 3T) leaves exp(-8) ~3e-4 in amplitude, ~7e-4 in power
_JOULE_WINDOWS = 3
# thermo-optic run: glass n0 = 1.2 heated uniformly by dT through heat walls: n = n0 + dndT dT = 1.5
_GLASS_INDEX = 1.2
_DNDT = 1e-3                          # 1/K
_RISE = 300.0                         # K
_THERMO_WAVELENGTH = 1.5e-6           # m vacuum: 25 cells per wavelength at n = 1.5
_THERMO_BAND = (1.35e-6, 1.65e-6, 3)
_THERMO_DURATION = 45e-15             # s: pulse 2 t0 = 29 fs at 1.5 um; validation bound 2 t0 + diagonal x 1.5 / c = 39 fs


def _sigma():
    return _SIGMA_OVER_OMEGA_EPS0 * 2.0 * math.pi * C0 / _JOULE_WAVELENGTH * float(EPS0)


def _heat_physics(wall_temperature, every):
    return PhysicsSpec(_HEAT, 'heat', settings={'T0': _T0, 'time_mode': 'stationary'}, every=every, features=[
        FeatureSpec('walls', 'temperature', ['x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi'],
                    {'temperature': wall_temperature})])


def _joule_spec():
    """cw z dipole + absorber cube, em_heat_joule into stationary heat; derived absorbed power of EM and heat Q."""
    size = _JOULE_SIZE
    (x0, x1), (y0, y1), (z0, z1) = _ABSORBER
    x, y, z = _DIPOLE_POSITION
    return ModelSpec(
        title='Self-test: 3D dipole near field heating a weak absorber (em_heat_joule)',
        domain=DomainSpec(size_x=size, size_y=size, size_z=size),
        geometry=[GeometrySpec('dipole_point', 'point', {'x': x, 'y': y, 'z': z}),
                  GeometrySpec('absorber', 'box', {'x0': x0, 'y0': y0, 'z0': z0, 'x1': x1, 'y1': y1, 'z1': z1})],
        materials=[MaterialSpec('vacuum', properties={'k': _CONDUCTIVITY}, selection=['all']),
                   MaterialSpec('absorber', properties={'k': _CONDUCTIVITY, 'sigma_e': _sigma()},
                                selection=['absorber'])],
        physics=[PhysicsSpec(_EM, _EM_TYPE, settings={'pml_cells': _PML_CELLS}, features=[
                     FeatureSpec('dipole', 'dipole_source', ['dipole_point'],
                                 {'dipole_axis': 'z', 'waveform': 'cw', 'wavelength': _JOULE_WAVELENGTH,
                                  'current_moment': _MOMENT})]),
                 _heat_physics(_T0, _HEAT_EVERY)],
        couplings=[CouplingSpec('joule', 'em_heat_joule', _EM, _HEAT)],
        mesh=MeshSpec(mode='uniform', dx=_CELL),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _JOULE_WINDOWS * _HEAT_EVERY * _DT}),
        derived_values=[DerivedValueSpec('P_heat', 'Q', ['absorber'], 'integral'),
                        DerivedValueSpec('P_em', 'absorbed_power', ['absorber'], 'integral')])


def _thermo_optic_spec():
    glass = [MaterialSpec('glass', properties={'eps_r': _GLASS_INDEX ** 2, 'k': _CONDUCTIVITY, 'dndT': _DNDT},
                          selection=['all'])]
    return _flux_box_spec('Self-test: 3D dipole in uniformly heated glass (heat_em_thermo_optic)', 1.2e-6, glass,
                          _THERMO_WAVELENGTH, _THERMO_BAND, _THERMO_DURATION,
                          extra_physics=(_heat_physics(_T0 + _RISE, 1000),),
                          couplings=(CouplingSpec('thermo_optic', 'heat_em_thermo_optic', _HEAT, _EM),))


def _chain_specs():
    return {'joule': _joule_spec(), 'thermo_optic': _thermo_optic_spec()}


def _dipole_field(x, y, z, wavenumber):
    """Phasor E_x, E_y, E_z [V/m] of a z Hertzian dipole _MOMENT at the origin in vacuum (exact, e^{j omega t})."""
    r = np.sqrt(x * x + y * y + z * z)
    rho = np.sqrt(x * x + y * y)
    kr = wavenumber * r
    phase = np.exp(-1j * kr)
    cos_t, sin_t = z / r, rho / r
    e_r = float(ETA0) * _MOMENT * cos_t / (2.0 * math.pi * r ** 2) * (1.0 + 1.0 / (1j * kr)) * phase
    e_t = (1j * float(ETA0) * wavenumber * _MOMENT * sin_t / (4.0 * math.pi * r)
           * (1.0 + 1.0 / (1j * kr) - 1.0 / kr ** 2) * phase)
    e_rho = e_r * sin_t + e_t * cos_t
    return e_rho * x / rho, e_rho * y / rho, e_r * cos_t - e_t * sin_t


def _expected_absorbed_power():
    """sum over the absorber cells of V 0.5 sigma sum_c (<E_c^2> on the hi face + on the lo face), <E^2> = |E|^2 / 2:
    the cell split of the FDTD ohmic loss with the exact vacuum dipole field at the face positions."""
    wavenumber = 2.0 * math.pi / _JOULE_WAVELENGTH
    centres = []
    for lo, hi in _ABSORBER:
        first, last = int(round(lo / _CELL)), int(round(hi / _CELL))
        centres.append((np.arange(first, last) + 0.5) * _CELL)
    grids = np.meshgrid(*centres, indexing='ij')
    relative = [grid - origin for grid, origin in zip(grids, _DIPOLE_POSITION)]
    mean_square = 0.0
    for axis in range(3):
        for offset in (-0.5 * _CELL, 0.5 * _CELL):
            shifted = list(relative)
            shifted[axis] = relative[axis] + offset
            mean_square = mean_square + 0.5 * np.abs(_dipole_field(*shifted, wavenumber)[axis]) ** 2
    return float(np.sum(0.5 * _sigma() * mean_square) * _CELL ** 3)


def _check_chain(results_by_name):
    """Absorbed power of the joule run (heat Q and EM absorbed_power integrals over the absorber) against the exact
    near-field value, and the thermo-optic run's radiated power against n eta0 k0^2 (I l)^2 / (12 pi)."""
    derived = results_by_name['joule'].summary()['derived']
    power_heat, power_em = float(derived['P_heat']), float(derived['P_em'])   # float() also reads 'nan'
    expected = _expected_absorbed_power()
    errors = {'joule_absorbed': abs(power_heat / expected - 1.0), 'joule_transfer': abs(power_em / power_heat - 1.0)}
    index = _GLASS_INDEX + _DNDT * _RISE
    errors['thermo_optic'], thermo_details = dipole_flux_errors(results_by_name['thermo_optic'], index)
    errors = {name: (value if math.isfinite(value) else math.inf) for name, value in errors.items()}
    error = max(errors.values())
    return {'measured': error, 'expected': 0.0, 'error': error, 'tolerance': _TOLERANCE,
            'details': {'relative_errors': errors, 'P_heat_W': power_heat, 'P_em_W': power_em,
                        'P_expected_W': expected, 'heat_every': _HEAT_EVERY, 'heated_index': index,
                        'thermo_optic': thermo_details}}


# ---- re-quantisation of a continuous eps_r (engine only, no model) ----
_QUANTISATION_CELLS = 48              # cube of 48^3 = 110592 cells, more distinct values than the uint16 index holds
_QUANTISATION_SPREAD = (2.0, 2.5)     # random eps_r range; the first x layer stays exactly 1.0 (air)
_INDEX_LIMIT = 65534                  # distinct combinations of the index (engine3d.MAX_MATERIAL_IDS - 1)


def _check_requantisation(_results):
    """Random eps_r in [2, 2.5] on 48^3 cells (pmc box) plus one layer of exactly 1.0, on the cpu backend and (with a
    usable GPU) the gpu: the rebuilt index must fit, keep 1.0 exact and deviate by at most the bin width ~ spread /
    limit (10 % bisection slack + 25 %); the worst backend counts."""
    from ...core.backend import gpu_available, to_host
    from ...core.constants import FACES_3D
    from ...core.domain3d import Domain3D
    from .boundaries3d import BoundaryConfig3D
    from .engine3d import FDTDEngine3D

    config = BoundaryConfig3D({face: 'pmc' for face in FACES_3D})
    size = _QUANTISATION_CELLS * _CELL
    low, high = _QUANTISATION_SPREAD
    tolerance = 1.25 * 1.1 * (high - low) / (_INDEX_LIMIT - 1)
    measured, error, details = 0.0, 0.0, {}
    for backend in ('cpu', 'gpu') if gpu_available() else ('cpu',):
        domain = Domain3D.uniform(size, size, size, _CELL, npml_sides={}, courant=DEFAULT_COURANT,
                                  boundary_config=config)
        domain.use_backend(backend)
        domain.materials.add_properties({'eps_r': 1.0, 'sigma_e': 0.0, 'mu_r': 1.0})
        values = np.random.default_rng(7).uniform(low, high, domain.materials.shape).astype(np.float32)
        values[0] = 1.0
        domain.materials.eps_r[...] = domain.xp.asarray(values)
        engine = FDTDEngine3D(domain, config)
        engine.rebuild_materials()
        table_values = to_host(engine.table_eps_z[engine.material_id])
        deviation = float(np.abs(table_values - values).max())
        air_exact = bool((table_values[0] == 1.0).all())
        n_ids = int(engine.table_eps_z.size) - 1
        reported = engine.quantisation_errors.get('eps_r', math.nan)
        consistent = air_exact and n_ids <= _INDEX_LIMIT and abs(reported - deviation) <= 1e-6
        measured = max(measured, deviation)
        error = max(error, deviation if consistent else math.inf)
        details[backend] = {'deviation': deviation, 'n_material_ids': n_ids, 'reported_error': reported,
                            'air_layer_exact': air_exact}
    details['distinct_input_values'] = int(np.unique(values).size)
    return {'measured': measured, 'expected': 0.0, 'error': error, 'tolerance': tolerance, 'details': details}


# ---- Drude velocity form of the em3d pole kernel (the 2D case's scenarios, em.selftests_operators) ----
def _drude_3d_steppers(xp):
    """{kernel: (shape, step)} of kernels3d.pole_drive_3d (Drude) on a box covering the grid: every cell a member and
    face shares (1, 0), i.e. face weight 1 read from the uint8 membership box."""
    from .kernels3d import launch, pole_drive_3d
    shape = (3, 3, 3)
    membership = xp.ones(tuple(count + 1 for count in shape), dtype=np.uint8)
    shares = (xp.ones(shape[0], dtype=np.float32), xp.zeros(shape[0], dtype=np.float32)) * 3
    others = [xp.zeros(shape, dtype=np.float32) for _ in range(2)]   # J of the other two components (driven, unread)
    grid, block = launch(shape)
    geometry = (membership, *shares, *(np.int32(value) for value in (0, 0, 0, *shape)), np.int32(shape[1]),
                np.int32(shape[2]))

    def step(damping, drive, e, j):
        currents = (j, *others)
        pole_drive_3d(grid, block, (*currents, *currents, e, e, e, *geometry, np.float32(damping), np.float32(0.0),
                                    np.float32(drive), np.int32(0)))
    return {'em3d_pole_drive': (shape, step)}


def _check_drude_velocity_form(_results):
    """em3d Drude J kernel holds sigma_dc E at gamma dt 2e-6 and follows a damped transient (relative 1e-5)."""
    from ..em.selftests_operators import drude_velocity_form_errors
    errors = drude_velocity_form_errors(_drude_3d_steppers)
    measured = max(errors.values())
    return {'measured': measured, 'expected': 0.0, 'error': measured, 'tolerance': 1e-5, 'details': errors}


# ---- pole kernels against the per-cell storage they replaced (stored weights and cb arrays) ----
_POLE_GRID = (7, 6, 5)
_POLE_BOX = ((3, 0, 1), (4, 6, 3))   # origin, shape: reaches the hi x end and spans y
_POLE_IDS = 5
_POLE_STEPS = 4
_POLE_TOLERANCE = 1e-5               # relative to the peak: float32 round-off of a different operation order


def _pole_inputs(rng, periodic):
    """Random host inputs of one pole region: face shares, a uint8 membership box (one row longer per axis), E fields,
    the int32 box origin / shape and the material arguments of pole_correct_3d before its scale (tables with a PEC id
    last, no subpixel overrides)."""
    shape = _POLE_GRID
    origin, box = _POLE_BOX
    mat = rng.integers(0, _POLE_IDS, shape).astype(np.uint16)
    tables = [rng.uniform(1.0, 12.0, _POLE_IDS).astype(np.float32) for _ in range(3)]
    for table in tables:
        table[-1] = -1.0   # PEC id
    sigma = rng.uniform(0.0, 1e5, _POLE_IDS).astype(np.float32)
    lower = [rng.uniform(0.3, 0.7, count).astype(np.float32) for count in shape]
    shares = [(share, (1.0 - share).astype(np.float32)) for share in lower]
    membership = (rng.random(tuple(count + 1 for count in box)) < 0.7).astype(np.uint8)
    fields = [rng.standard_normal(shape).astype(np.float32) for _ in range(3)]
    face = (np.zeros((1, 1, 1), dtype=np.uint16), np.zeros(3, dtype=np.float32), np.int32(0))
    box_ints = tuple(np.int32(value) for value in (*origin, *box))
    material_args = (mat, *tables, sigma, *face, *(row for pair in shares for row in pair), *box_ints,
                     *(np.int32(count) for count in shape), *(np.int32(flag) for flag in periodic),
                     np.float32(2e-17))
    return membership, shares, fields, box_ints, material_args


def _pole_reference(membership, shares, fields, box_ints, cb, drive_args):
    """The former engine path on the host: stored float32 weights wl m(cell) + wu m(hi partner), the elementwise
    Lorentz drive and the stored-cb correction E -= cb inv_dt dP, _POLE_STEPS times; returns (P, dP, E) lists."""
    box = tuple(int(count) for count in box_ints[3:])
    window = tuple(slice(int(start), int(start) + count) for start, count in zip(box_ints[:3], box))
    damping, restoring, drive, inverse_dt = drive_args
    own = membership[:box[0], :box[1], :box[2]].astype(np.float32)
    weights = []
    for axis in range(3):
        lower_share, upper_share = (share[window[axis]] for share in shares[axis])
        broadcast = [1, 1, 1]
        broadcast[axis] = -1
        shifted = [slice(0, count) for count in box]
        shifted[axis] = slice(1, box[axis] + 1)
        weights.append(lower_share.reshape(broadcast) * own
                       + upper_share.reshape(broadcast) * membership[tuple(shifted)].astype(np.float32))
    fields = [field.copy() for field in fields]
    polarisations = [np.zeros(box, dtype=np.float32) for _ in range(3)]
    steps = [np.zeros(box, dtype=np.float32) for _ in range(3)]
    for _ in range(_POLE_STEPS):
        for weight, field, polarisation, step in zip(weights, fields, polarisations, steps):
            step += damping * step - restoring * polarisation + drive * weight * field[window]
            polarisation += step
        for component, (field, step) in enumerate(zip(fields, steps)):
            field[window] -= cb[component] * inverse_dt * step
    return polarisations, steps, fields


def _check_pole_kernels(_results):
    """pole_drive_3d (Lorentz) + pole_correct_3d against _pole_reference (cb from box_face_cb_3d, the stored path) on
    the cpu twins and, with a usable GPU, the CUDA kernels; worst error relative to each array's peak."""
    from ...core.backend import cp, gpu_available, to_host
    from .kernels3d import box_face_cb_3d, launch, pole_correct_3d, pole_drive_3d
    drive_args = (np.float32(-0.02), np.float32(0.05), np.float32(3e-12), np.float32(5e16))
    errors = {}
    backends = (('cpu', np), ('gpu', cp)) if gpu_available() else (('cpu', np),)
    for periodic in ((0, 0, 0), (1, 1, 0)):
        rng = np.random.default_rng(20261120 + sum(periodic))
        membership, shares, fields, box_ints, material_args = _pole_inputs(rng, periodic)
        box = tuple(int(count) for count in box_ints[3:])
        for backend, xp in backends:
            args = tuple(xp.asarray(value) if isinstance(value, np.ndarray) else value for value in material_args)
            grid, block = launch(box)
            cb = []
            for component in range(3):   # box_face_cb_3d: (out, comp, origin, box, tables..., shares, grid ints, dt)
                out = xp.empty(box, dtype=np.float32)
                box_face_cb_3d(grid, block, (out, np.int32(component), *args[14:20], *args[:14], *args[20:]))
                cb.append(to_host(out))
            expected = _pole_reference(membership, shares, fields, box_ints, cb, drive_args)
            e_fields = [xp.asarray(field) for field in fields]
            states = [xp.zeros(box, dtype=np.float32) for _ in range(6)]   # P, dP per component
            geometry = (xp.asarray(membership), *args[8:14], *box_ints, args[21], args[22])
            for _ in range(_POLE_STEPS):
                pole_drive_3d(grid, block, (*states, *e_fields, *geometry, *drive_args[:3], np.int32(1)))
                pole_correct_3d(grid, block, (*e_fields, *states[3:], *args, drive_args[3]))
            measured = ([to_host(state) for state in states[:3]], [to_host(state) for state in states[3:]],
                        [to_host(field) for field in e_fields])
            tag = backend + ' periodic ' + ''.join(str(flag) for flag in periodic)
            for name, values, references in zip(('P', 'dP', 'E'), measured, expected):
                peak = max(float(np.max(np.abs(reference))) for reference in references)
                errors[tag + ' ' + name] = max(float(np.max(np.abs(value - reference)))
                                               for value, reference in zip(values, references)) / max(peak, 1e-30)
    measured = max(errors.values())
    return {'measured': measured, 'expected': 0.0, 'error': measured, 'tolerance': _POLE_TOLERANCE,
            'details': errors}


# ---- fused pole launches of a region against the separate ones (two engines on identical inputs) ----
_FUSED_CELLS = (14, 10, 9)            # physical cells (+ the CPML cells at x_hi); 10 nm cubes
_FUSED_CELL = 10e-9                   # m
_FUSED_CPML = 4
_FUSED_STEPS = 30
_FUSED_TAKE_STEPS = (9, 10, _FUSED_STEPS)   # windows closed after these steps (one of a single step)
_FUSED_REBUILD_STEP = 15              # eps_r of a block changes and the index is rebuilt after this step
# relative to each quantity's peak: ~30 steps of a few float32 round-offs, growing at most linearly with the step count
# at courant 0.99 (30 x 2e-7 = 6e-6); a lost or doubled work half, a drive from the corrected E or a wrong ca is O(1e-2)
_FUSED_TOLERANCE = 5e-5
# region -> (lo, hi) cells per axis: 'left' and 'right' touch along x, 'wrap' lies apart, starts at the periodic y face
# and reaches into the CPML cells
_FUSED_REGIONS = {'left': ((2, 5), (2, 7), (2, 8)), 'right': ((5, 8), (3, 9), (1, 6)),
                  'wrap': ((11, 16), (0, 6), (3, 9))}
# scenario -> (regions, expected modes, sigma_e of a block that meets 'right' [S/m], bloch_ky [rad/m] or 0)
_FUSED_SCENARIOS = {'work': (('left', 'right', 'wrap'), ('split', 'split', 'step'), 2e4, 0.0),
                    'conductor': (('right',), ('split',), 2e7, 0.0),   # sigma dt / (2 eps) > 1: ca < 0
                    'bloch': (('wrap',), ('step',), 2e4, 1e7)}


def _fused_engine(backend, scenario, fused):
    """Engine of a _FUSED_SCENARIOS entry with its poles on the fused or the separate route: x_lo pec, x_hi cpml, y
    periodic, z_lo pmc, z_hi pec, a PEC block and random masks and initial E of a fixed seed."""
    from ...core.domain3d import Domain3D
    from ..em.materials import DrudePole, LorentzPole
    from .boundaries3d import BoundaryConfig3D
    from .engine3d import FDTDEngine3D
    regions, _, sigma, bloch_ky = _FUSED_SCENARIOS[scenario]
    config = BoundaryConfig3D({'x_lo': 'pec', 'x_hi': 'cpml', 'y_lo': 'periodic', 'y_hi': 'periodic', 'z_lo': 'pmc',
                               'z_hi': 'pec'}, npml=_FUSED_CPML, bloch_k=(0.0, bloch_ky, 0.0))
    domain = Domain3D.uniform(*(count * _FUSED_CELL for count in _FUSED_CELLS), _FUSED_CELL,
                              courant=DEFAULT_COURANT, boundary_config=config)
    domain.use_backend(backend)
    domain.materials.add_properties({'eps_r': 1.5, 'sigma_e': 0.0, 'mu_r': 1.0})
    domain.materials.sigma_e[6:10, 4:8, 2:7] = sigma
    xp = domain.xp
    engine = FDTDEngine3D(domain, config)
    engine.fused_poles = fused
    rng = np.random.default_rng(20261227)
    engine.add_pec((slice(3, 5), slice(3, 5), slice(3, 6)), xp.ones((2, 2, 3), dtype=bool))
    poles = (DrudePole(1.37e16, 1e14), LorentzPole(1.5, 5e15, 5e14), LorentzPole(0.5, 8e15, 2e14))
    for name in regions:
        window = tuple(slice(first, last) for first, last in _FUSED_REGIONS[name])
        mask = xp.asarray(rng.random(tuple(cells.stop - cells.start for cells in window)) < 0.8)
        for pole in poles[:3 if name == 'wrap' and not bloch_ky else 2]:
            engine.add_pole(pole, window, mask)
    engine.enable_q_accum = not bloch_ky
    engine.rebuild_materials()
    for field_set in (engine.fields, engine.fields.imag):
        for name in ('ex', 'ey', 'ez') if field_set is not None else ():
            getattr(field_set, name)[...] = xp.asarray(rng.standard_normal(engine.shape).astype(np.float32))
    return domain, engine


def _fused_run(backend, scenario, fused):
    """({quantity: list of host arrays}, modes of the fused regions) after _FUSED_STEPS steps: E, H and pole states of
    every field set, the absorbed power of each window (accumulating scenarios)."""
    from ...core.backend import to_host
    domain, engine = _fused_engine(backend, scenario, fused)
    power = []
    for step in range(1, _FUSED_STEPS + 1):
        engine.advance((), ())
        if engine.enable_q_accum and step in _FUSED_TAKE_STEPS:
            power.append(to_host(engine.take_absorbed_power()))
        if step == _FUSED_REBUILD_STEP:
            domain.materials.eps_r[4:13, 1:6, 2:6] = 2.5
            engine.rebuild_materials()
    sets = [fields for fields in (engine.fields, engine.fields.imag) if fields is not None]
    results = {'E': [getattr(fields, name) for fields in sets for name in ('ex', 'ey', 'ez')],
               'H': [getattr(fields, name) for fields in sets for name in ('hx', 'hy', 'hz')],
               'J': [], 'P': [], 'dP': []}
    for region in engine.pole_regions:
        for _, drude, lorentz in engine._pole_sets(region):
            results['J'] += [current for _, _, currents in drude for current in currents]
            results['P'] += [state for *_, polarisations, _ in lorentz for state in polarisations]
            results['dP'] += [state for *_, steps in lorentz for state in steps]
    results = {name: [to_host(array) for array in arrays] for name, arrays in results.items()}
    if power:
        results['absorbed power'] = power
    return results, tuple(mode for _, mode in engine._poles().fused)


def _check_fused_poles(_results):
    """Fused against separate pole launches per backend and scenario: worst difference relative to each quantity's
    peak, inf when the regions did not take the expected route."""
    from ...core.backend import gpu_available
    errors, routes = {}, {}
    for backend in ('cpu', 'gpu') if gpu_available() else ('cpu',):
        for scenario, (_, expected_modes, _, _) in _FUSED_SCENARIOS.items():
            fused, modes = _fused_run(backend, scenario, True)
            separate, separate_modes = _fused_run(backend, scenario, False)
            tag = f'{backend} {scenario}'
            routes[tag] = modes
            if modes != expected_modes or separate_modes:
                errors[tag + ' route'] = math.inf
            for name, references in separate.items():
                peak = max(float(np.abs(reference).max()) for reference in references)
                worst = max(float(np.abs(value - reference).max()) for value, reference in zip(fused[name], references))
                errors[f'{tag} {name}'] = worst / peak if peak > 0.0 and math.isfinite(peak) else math.inf
    measured = max(errors.values())
    return {'measured': measured, 'expected': 0.0, 'error': measured, 'tolerance': _FUSED_TOLERANCE,
            'details': {**errors, 'routes': routes}}


MATERIAL_CASES = (
    SelfTestCase(
        name='em3d_uniaxial_dipole_power',
        label='EM 3D: dipole power in a uniaxial crystal (eps_xx, eps_yy, eps_zz)',
        description=(f'em_fdtd_3d cube 1.2 um (40 nm cells, 10 CPML cells per face) filled with a uniaxial crystal '
                     f'eps_xx = eps_yy = {_EPS_T:g}, eps_zz = {_EPS_Z:g} (CPML included), a gaussian dipole (I l = '
                     f'1e-12 A m, 2 um, bandwidth 0.5) at the centre along z (run dipole_z) or x (dipole_x), flux box '
                     f'0.2-1.0 um, {_UNIAXIAL_DURATION * 1e15:g} fs. power_per_cw at 1.8, 2.0, 2.2 um vs the '
                     'spectral-integral closed forms over '
                     'the vacuum eta0 k0^2 (I l)^2 / (12 pi): z (optic axis) sqrt(eps_t) = 1.5, x 3/4 sqrt(eps_t) + '
                     '1/4 eps_z / sqrt(eps_t) = 1.79 (ordinary + extraordinary waves). Error = worst relative error, '
                     'tolerance 5e-2 (lattice dispersion at >= 22 cells per wavelength ~1-2 %). Isotropic eps 2.25 or '
                     '4 everywhere, or swapped components, miss the x run by >= 16 % or the z run by 33 %.'),
        specs=_uniaxial_specs, check=_check_uniaxial),
    SelfTestCase(
        name='em3d_heat_chain',
        label='EM 3D + heat: absorbed near-field power and thermo-optic index',
        description=('Run joule: em_fdtd_3d vacuum cube 1.6 um (40 nm cells, 10 CPML), cw z dipole (1e-12 A m, 1 um) '
                     'at (0.82, 0.82, 0.80) um, a 4 x 5 x 6 cell absorber (sigma_e = 0.05 omega eps0) 7.5-11.5 cells '
                     'away in the equatorial plane, em_heat_joule into stationary 3D heat (every = '
                     f'{_HEAT_HALF_PERIODS} half periods, {_JOULE_WINDOWS} windows, walls at T0; the last window\'s cw '
                     'ramp residual ~7e-4 in power). The heat Q integral over the absorber vs the exact Hertzian-dipole '
                     'field (all near- and far-field terms) at the E face positions, split per cell as the FDTD '
                     'ohmic loss: sum V sigma/2 sum_c (<E^2>_hi + <E^2>_lo); also the EM absorbed_power integral vs '
                     'the heat Q (transfer). Run thermo_optic: glass n0 = 1.2, dndT = 1e-3 /K everywhere, heat walls '
                     'at T0 + 300 K (uniform T), heat_em_thermo_optic: the flux-box power of a gaussian dipole (1.5 '
                     'um) vs n eta0 k0^2 (I l)^2 / (12 pi) with n = 1.5. Error = worst relative error, tolerance '
                     '5e-2 (FDTD near field at >= 7.5 cells ~1 %, CPML reflection, lattice dispersion); a missing '
                     'or doubled cell share, a wrong window mean or an unheated index (n = 1.2: 20 %) fails.'),
        specs=_chain_specs, check=_check_chain),
    SelfTestCase(
        name='em3d_material_requantisation',
        label='EM 3D: uint16 material index re-quantisation of a continuous eps_r',
        description=('Engine only (no model run): a 48^3 pmc box with eps_r uniformly random in [2, 2.5] (~110k '
                     'distinct float32 values, more than the 65534 index entries) and one x layer of exactly 1.0. '
                     'rebuild_materials must re-quantise eps_r (occupied bins of the smallest width that fits, '
                     'member mean as value): measured = max |table eps - eps_r|, tolerance 1.375 x 0.5 / 65533 '
                     '(bin width with the 10 % bisection slack); error infinite unless the 1.0 layer stays exact, '
                     'the id count fits and quantisation_errors reports the measured deviation. Runs on the cpu '
                     'backend (numpy) and, with a usable GPU, on the gpu; the worst counts.'),
        specs=lambda: {}, check=_check_requantisation, backends=('cpu', 'gpu')),
    SelfTestCase(
        name='em3d_drude_velocity_form',
        label='EM 3D: Drude velocity form of the pole kernel',
        description=('Kernel only (no model run): the em3d pole_drive_3d Drude update (face weight 1 from a uint8 '
                     'membership box, float32, cpu twin '
                     'and, with a usable GPU, the CUDA kernel) in the scenarios of em_drude_velocity_form: constant E '
                     '= 1 V/m, omega_p 1.37e16 rad/s, dt 1e-17 s; gamma dt 2e-6 held at sigma_dc E for 10000 steps, '
                     'and gamma dt 1e-2 charging from J = 0 for 300 steps against the float64 leap-frog recursion. '
                     'error = the worst relative J error, tolerance 1e-5 (a float32 c1 J + c2 E drifts ~3e-4).'),
        specs=lambda: {}, check=_check_drude_velocity_form, backends=('cpu', 'gpu')),
    SelfTestCase(
        name='em3d_pole_kernels',
        label='EM 3D: pole kernels against stored weights and cb',
        description=('Kernel only (no model run): pole_drive_3d (Lorentz) and pole_correct_3d, which read the face '
                     'weights from a uint8 membership box and cb from the material index, against the former per-cell '
                     f'path (stored float32 weights wl m + wu m_hi, stored cb of box_face_cb_3d) for {_POLE_STEPS} '
                     f'steps on a random {_POLE_GRID[0]} x {_POLE_GRID[1]} x {_POLE_GRID[2]} grid with PEC ids and a '
                     'box reaching the hi x end and spanning y, periodic sets none and x, y; cpu twins and, with a '
                     'usable GPU, the CUDA kernels. error = the worst max |kernel - reference| of P, dP, E relative to '
                     f'its peak, tolerance {_POLE_TOLERANCE:g}.'),
        specs=lambda: {}, check=_check_pole_kernels, backends=('cpu', 'gpu')),
    SelfTestCase(
        name='em3d_pole_fused_route',
        label='EM 3D: fused pole launches of a region against separate ones',
        description=('Engine only (no model run): the same random initial E stepped by two engines, one with a fused '
                     'launch per pole region, one with the separate drive, work and correction launches per pole, on '
                     f'{_FUSED_CELLS[0]} x {_FUSED_CELLS[1]} x {_FUSED_CELLS[2]} cells of 10 nm (+ {_FUSED_CPML} CPML '
                     f'cells at x_hi; pec, pmc and periodic faces, a PEC block, random region masks), {_FUSED_STEPS} '
                     'steps with an index rebuild in between. Scenarios: work (three regions of Drude + Lorentz '
                     'poles with absorption tracking, two of them touching: drive + correction launches, the third '
                     'across the periodic face: one launch; absorbed power of three windows), conductor (ca < 0 in '
                     'a pole region: drive + correction) and bloch (real + imaginary field set). Runs on the cpu '
                     'twins and, with a usable GPU, the CUDA kernels. error = the worst max |fused - separate| of E, '
                     f'H, J, P, dP and absorbed power relative to its peak, tolerance {_FUSED_TOLERANCE:g} '
                     '(accumulated float32 round-off); infinite when a region takes another route than intended.'),
        specs=lambda: {}, check=_check_fused_poles, backends=('cpu', 'gpu')),
)
