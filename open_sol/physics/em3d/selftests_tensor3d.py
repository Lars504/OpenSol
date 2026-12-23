"""Self-tests of off-diagonal permittivity in em_fdtd_3d (tensor_update3d, CPU): the assembled operator (symmetry,
definiteness, time-step bound, Bloch wrap, point-source weights, reciprocity), the energy of a closed box and the decay
in absorbing layers, plane waves in a tilted uniaxial crystal against the closed form, axis permutations and turns by 90
degrees, a wave plate against Jones calculus, the crystal entry through the model path and the refusals."""
import copy
import itertools
import math

import numpy as np

from ...core.constants import C0, EPS0, FACES_3D, MU0
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, lithium_niobate_entry, max_relative_error
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

_SEED = 7
_CELL = 50e-9
_PLACES = ((0, 1), (0, 2), (1, 2))   # eps_xy, eps_xz, eps_yz
_E, _H = ('ex', 'ey', 'ez'), ('hx', 'hy', 'hz')

# ---- operator ----
_WIDTHS = ([50e-9, 60e-9, 45e-9, 55e-9], [40e-9, 50e-9, 60e-9, 50e-9], [55e-9, 45e-9, 50e-9])   # graded cells [m]
_OPERATOR_FACES = {'x_lo': 'periodic', 'x_hi': 'periodic'}   # the other faces pmc
_PEC_CELLS = ((1, 1, 1), (2, 3, 0), (3, 0, 1))
_PRINCIPAL = (1.5, 5.0)           # range of the random principal permittivities
_MATRIX_RTOL = 2e-6               # float32 entries of two sums that are equal in exact arithmetic
_EIGEN_RTOL = 1e-4                # eigenvalue bounds: float32 entries, 144 x 144
_BLOCH_ANGLE = 0.7                # k L along x [rad]
_RECIPROCITY_RTOL = 1e-4          # two float32 runs of 400 steps

# ---- closed box, absorbing layers ----
_BOX_CELLS = 7
_BOX_STEPS = 4000
_ENERGY_DRIFT = 1e-3              # float32 round-off over the steps (random walk ~1e-5, a drift at most ~1e-7 per step)
_LAYER_CELLS, _LAYER_NPML, _LAYER_STEPS = 28, 8, 2500
_LAYER_DECAY = 3e-3               # field left / its peak after ~10 transits (reflections of an 8-cell layer)

# ---- plane wave ----
_WAVE_CELLS = (12, 8, 10)
_WAVE_LENGTHS = (600e-9, 600e-9, 600e-9)   # one period per axis: k = 2 pi / 0.6 um along (1, 1, 1), d = 50 / 75 / 60 nm
_UNIAXIAL = (1.5, 2.0)            # n_o, n_e: illustrative, not a material's
_OPTIC_AXIS = (0.8, 0.36, 0.48)   # unit vector
_WAVE_STEPS = 200
_WAVE_RTOL = 1e-4                 # frequency vs the discrete dispersion relation (float32 fields)
_PHASOR_RTOL = 1e-3               # field and flux directions of the run vs the discrete wave
_ORDER_RANGE = (3.8, 4.2)         # error ratio of halving a cell of 1/24 wavelength (second order: 4)

# ---- wave plate ----
_PLATE_CELL, _PLATE_CELLS, _PLATE_PML = 10e-9, 100, 15
_PLATE_GAP = 20                   # cells between layer, sheet, plate and probe
_PLATE_INDICES, _PLATE_ANGLE = (1.6, 2.0), math.radians(30.0)
_PLATE_WAVELENGTHS = (0.9e-6, 1.0e-6, 1.1e-6)
_PLATE_DURATION = 120e-15         # s: pulse 32 fs + the round trips in the plate (13 fs each, a tenth left per trip)
_PLATE_TOLERANCE = 0.02           # phase error of 10 nm cells ~ (pi n d / wavelength)^2 / 6 x 2 pi n L / wavelength

# ---- model ----
_MODEL_SIZE = 0.6e-6
_TURN = (20.0, 35.0, 50.0)        # Euler angles [deg]
_INDICES = (2.2, 1.8)
_ENTRY_RTOL = 1e-5                # float32 material values that may differ in their last digit
_COUPLING_SHARE = 1e-2


def _rotated(values, matrix):
    """R diag(values) R^T."""
    return matrix @ np.diag(values) @ matrix.T


def _random_tensors(rng, shape):
    """Random symmetric positive definite (*shape, 3, 3) with principal values in _PRINCIPAL."""
    count = math.prod(shape)
    tensors = [_rotated(rng.uniform(*_PRINCIPAL, 3), np.linalg.qr(rng.standard_normal((3, 3)))[0])
               for _ in range(count)]
    return np.reshape(tensors, (*shape, 3, 3))


def _uniaxial(n_o, n_e, axis):
    return n_o ** 2 * np.eye(3) + (n_e ** 2 - n_o ** 2) * np.outer(axis, axis)


def _filled(shape, tensor):
    return np.broadcast_to(np.asarray(tensor, dtype=np.float64), (*shape, 3, 3)).copy()


def _all_faces(kind):
    return dict.fromkeys(FACES_3D, kind)


def _domain(widths, faces, tensors, sigma=None, npml=8, bloch_k=(0.0, 0.0, 0.0), shear=True):
    """CPU Domain3D of the full-grid cell widths with (nx, ny, nz, 3, 3) tensors (shear False: no off-diagonal
    arrays)."""
    from ...core.domain3d import Domain3D
    from .boundaries3d import BoundaryConfig3D
    config = BoundaryConfig3D(faces, npml=npml, bloch_k=bloch_k)
    sides = config.npml_sides
    sizes = {f'size_{axis}': float(np.sum(cells[sides[f'{axis}_lo']:len(cells) - sides[f'{axis}_hi']]))
             for axis, cells in zip('xyz', widths)}
    domain = Domain3D.from_widths(*(np.asarray(cells) for cells in widths), sides, **sizes, boundary_config=config,
                                  backend='cpu')
    materials = domain.materials
    materials.add_properties({'eps_r': 1.0, 'sigma_e': 0.0, 'mu_r': 1.0, 'eps_xx': 1.0, 'eps_yy': 1.0})
    for name, axis in (('eps_xx', 0), ('eps_yy', 1), ('eps_r', 2)):
        getattr(materials, name)[...] = tensors[..., axis, axis]
    if shear:
        materials.add_properties(dict.fromkeys(('eps_xy', 'eps_xz', 'eps_yz'), 0.0))
        for name, (i, j) in zip(('eps_xy', 'eps_xz', 'eps_yz'), _PLACES):
            getattr(materials, name)[...] = tensors[..., i, j]
    if sigma is not None:
        materials.sigma_e[...] = sigma
    return domain


def _engine(widths, faces, tensors, pec=None, precision='single', **options):
    """FDTDEngine3D of _domain with its materials built; pec: bool mask of conductor cells."""
    from .engine3d import FDTDEngine3D
    domain = _domain(widths, faces, tensors, **options)
    engine = FDTDEngine3D(domain, domain.boundary_config, precision)
    if pec is not None:
        engine.add_pec(tuple(slice(0, count) for count in pec.shape), pec)
    engine.rebuild_materials()
    return engine


def _cubic(shape, cell=_CELL):
    return tuple(np.full(count, cell) for count in shape)


def _operator(engine):
    """(Xi, diagonal cb / (dt / eps0), active) of the engine's E update as a dense matrix over all E faces (component,
    cell): unit increments through the kernels; complex under a Bloch phase; active: faces the update changes."""
    update, shape = engine.tensor_update, engine.shape
    cells, scale = math.prod(shape), engine.dt / EPS0
    face_args = engine._face_args()
    signs = (1,) if engine.fields.imag is None else (1, -1)
    wraps = [engine._wrap_args[sign] for sign in signs]
    targets = [tuple(np.zeros(shape, dtype=np.float32) for _ in range(3)) for _ in signs]
    diagonal = np.zeros((3, *shape), dtype=np.float32)
    for axis in range(3):
        engine.face_cb_into(diagonal[axis], axis, (0, 0, 0), shape)
        if not engine.periodic[axis]:
            np.moveaxis(diagonal[axis], axis, 0)[-1] = 0.0
    diagonal = diagonal.ravel().astype(np.float64) / scale
    matrix = np.zeros((3 * cells, 3 * cells), dtype=np.float64 if len(signs) == 1 else np.complex128)
    for column, (axis, *cell) in enumerate(itertools.product(range(3), *(range(count) for count in shape))):
        if diagonal[column] == 0.0:
            continue
        matrix[column, column] = diagonal[column]
        local = tuple(index - start for index, start in zip(cell, update.origin))
        if any(not 0 <= index < count for index, count in zip(local, update.shape)):
            continue   # outside the box: no tensor cell touches the face
        for field in itertools.chain(*(curls for curls, _ in update.scratch), *targets):
            field[...] = 0.0
        update.scratch[0][0][axis][local] = 1.0
        update.spread(engine, targets, wraps, face_args)
        matrix[:, column] += np.concatenate([field.ravel() for field in targets[0]])
        if len(signs) == 2:
            matrix[:, column] += 1j * np.concatenate([field.ravel() for field in targets[1]])
    return matrix, diagonal, diagonal > 0.0


def _dual_volumes(engine):
    return np.array([engine.face_dual_volume(axis, cell) for axis in range(3) for cell in np.ndindex(*engine.shape)])


# ---- em3d_tensor_operator ----
def _check_operator(results_by_name):
    checks, rng = SubChecks(), np.random.default_rng(_SEED)
    shape = tuple(len(cells) for cells in _WIDTHS)
    faces = {**_all_faces('pmc'), **_OPERATOR_FACES}
    tensors = _random_tensors(rng, shape)
    plain = rng.random(shape) < 0.35   # cells with a diagonal permittivity
    plain[0, 0, 0] = plain[-1, -1, -1] = False
    tensors[plain] *= np.eye(3)
    pec = np.zeros(shape, dtype=bool)
    pec[tuple(np.transpose(_PEC_CELLS))] = True
    engine = _engine(_WIDTHS, faces, tensors, pec=pec)
    checks.add('box_is_the_grid', engine.tensor_update.shape == shape, list(engine.tensor_update.shape))
    matrix, _, active = _operator(engine)
    root = np.sqrt(_dual_volumes(engine)[active])
    inside = np.ix_(active, active)
    checks.add_error('changes_active_faces_only', np.abs(matrix[~active]).max(), 0.0)
    balanced = root[:, None] * matrix[inside] / root
    checks.add_error('symmetric', max_relative_error(balanced, balanced.T), _MATRIX_RTOL)
    principal = np.linalg.eigvalsh(tensors[~pec])
    smallest, largest = float(principal.min()), float(principal.max())
    values = np.linalg.eigvalsh(0.5 * (balanced + balanced.T))
    checks.add_bound('largest_eigenvalue', values[-1] * smallest, 1.0 + _EIGEN_RTOL)
    checks.add_bound('smallest_eigenvalue', values[0] * largest, 1.0 - _EIGEN_RTOL, at_least=True)
    # one step from E = one face, H = 0: E^0 - E^1 = (C0 dt)^2 Xi curl curl E^0
    fields = engine.fields
    names = np.flatnonzero(active)
    steps = np.zeros((names.size, names.size))
    for column, index in enumerate(names):
        for name in (*_E, *_H):
            getattr(fields, name)[...] = 0.0
        axis, cell = divmod(int(index), math.prod(shape))
        getattr(fields, _E[axis]).ravel()[cell] = 1.0
        engine.advance((), ())
        steps[:, column] = -np.concatenate([getattr(fields, name).ravel() for name in _E])[active]
        steps[column, column] += 1.0
    values = np.linalg.eigvals(steps)
    requirement = (C0 * engine.dt) ** 2 * sum(1.0 / min(cells) ** 2 for cells in _WIDTHS)
    bound = 4.0 * requirement / smallest
    checks.add_error('step_eigenvalues_real', np.abs(values.imag).max() / values.real.max(), 1e-3)
    checks.add_bound('step_eigenvalues_not_negative', values.real.min() / values.real.max(), -1e-3, at_least=True)
    checks.add_bound('step_below_the_bound', values.real.max() / bound, 1.0 + _EIGEN_RTOL)
    checks.add('stable', engine.stability_issue([]) is None, float(values.real.max()))
    # Bloch phase: Hermitian, and the point-source weights are the columns
    bloch = _engine(_WIDTHS, faces, tensors, pec=pec, bloch_k=(_BLOCH_ANGLE / sum(_WIDTHS[0]), 0.0, 0.0))
    matrix, diagonal, active = _operator(bloch)
    balanced = root[:, None] * matrix[inside] / root
    checks.add_bound('bloch_phase_present', np.abs(balanced.imag).max() / np.abs(balanced).max(), 1e-3, at_least=True)
    checks.add_error('bloch_hermitian', max_relative_error(balanced, balanced.conj().T), _MATRIX_RTOL)
    worst = 0.0
    for index in np.flatnonzero(active)[::5]:
        axis, cell = divmod(int(index), math.prod(shape))
        expected = np.zeros(matrix.shape[0], dtype=np.complex128)
        expected[index] = diagonal[index]
        for (component, at), weight in bloch.tensor_update.column(bloch, axis, np.unravel_index(cell, shape)).items():
            expected[component * math.prod(shape) + int(np.ravel_multi_index(at, shape))] += weight
        worst = max(worst, max_relative_error(matrix[:, index], expected))
    checks.add_error('source_weights', worst, 5e-6)
    _check_reciprocity(checks)
    return checks.result(tensor_cells=int(np.count_nonzero(engine.tensor_update.row)))


def _check_reciprocity(checks):
    """E_y at B from an x dipole at A = E_x at A from a y dipole at B, both faces at the rim of a tilted crystal."""
    from .physics3d import EMPhysics3D
    shape = (9, 8, 10)
    tensors = _filled(shape, np.eye(3))
    tensors[2:7, 2:6, 3:8] = _uniaxial(1.5, 2.2, np.array(_OPTIC_AXIS))
    places = {'x': (2.0, 3.5, 4.5), 'y': (5.5, 6.0, 6.5)}   # m / cell: on a face of the block normal to the dipole
    traces, faces = {}, {}
    for orientation, place in places.items():
        physics = EMPhysics3D(_domain(_cubic(shape), _all_faces('pmc'), tensors))
        source = physics.add_dipole(*(coordinate * _CELL for coordinate in place), orientation=orientation,
                                    wavelength=1e-6, bandwidth=1.0)
        faces[orientation] = (source.component, source.cell)
        physics.finalize()
        traces[orientation] = physics
    values = {}
    for driven, read in (('x', 'y'), ('y', 'x')):
        physics, (component, cell) = traces[driven], faces[read]
        samples = []
        for _ in range(400):
            physics.step()
            samples.append(float(getattr(physics.fields, component)[tuple(cell)]))
        values[driven] = np.array(samples)
    checks.add('dipole_spread_used', all(physics.sources[0]._spread for physics in traces.values()))
    checks.add_error('reciprocal_dipoles', max_relative_error(values['x'], values['y']), _RECIPROCITY_RTOL,
                     peak=float(np.abs(values['y']).max()))


# ---- em3d_tensor_energy ----
def _check_energy(results_by_name):
    checks, rng = SubChecks(), np.random.default_rng(_SEED)
    shape = (_BOX_CELLS,) * 3
    tensors = _filled(shape, np.eye(3))
    tensors[2:5, 2:5, 2:5] = _uniaxial(2.2, 1.6, np.array(_OPTIC_AXIS))
    engine = _engine(_cubic(shape), _all_faces('pmc'), tensors)
    matrix, _, active = _operator(engine)
    inverse = np.linalg.inv(matrix[np.ix_(active, active)])
    fields = engine.fields
    start = rng.standard_normal(active.size) * active
    for name, part in zip(_E, np.split(start, 3)):
        getattr(fields, name)[...] = part.reshape(shape)

    def stacked(names):
        return np.concatenate([getattr(fields, name).ravel() for name in names]).astype(np.float64)

    def energy():
        """eps0 <E^n, Xi^-1 E^n> + mu0 <H^{n-1/2}, H^{n+1/2}> (equal cells), advancing one step."""
        electric, before = stacked(_E)[active], stacked(_H)
        engine.advance((), ())
        return EPS0 * electric @ inverse @ electric + MU0 * before @ stacked(_H)
    energies = [energy()]
    for _ in range(4):
        for _ in range(_BOX_STEPS // 4):
            engine.advance((), ())
        energies.append(energy())
    checks.add_error('closed_box_energy', max(abs(value / energies[0] - 1.0) for value in energies), _ENERGY_DRIFT,
                     ratios=[value / energies[0] for value in energies])
    _check_layers(checks)
    return checks.result(steps=_BOX_STEPS)


def _check_layers(checks):
    """A crystal at 45 degrees filling an x-z plane and its absorbing layers, corners included."""
    from .physics3d import EMPhysics3D
    total = _LAYER_CELLS + 2 * _LAYER_NPML
    shape, axis = (total, 1, total), np.array([1.0, 0.0, 1.0]) / math.sqrt(2.0)
    faces = {**_all_faces('cpml'), 'y_lo': 'periodic', 'y_hi': 'periodic'}
    physics = EMPhysics3D(_domain(_cubic(shape), faces, _filled(shape, _uniaxial(2.21, 2.14, axis)),
                                  npml=_LAYER_NPML))
    middle = 0.5 * _LAYER_CELLS * _CELL
    physics.add_dipole(middle, 0.5 * _CELL, 0.7 * middle, orientation='x', wavelength=1e-6)
    physics.finalize()

    def largest():
        return max(float(np.abs(getattr(physics.fields, name)).max()) for name in _E)
    peak = 0.0
    for step in range(_LAYER_STEPS):
        physics.step()
        if step % 25 == 0:
            peak = max(peak, largest())
    checks.add_bound('absorbing_layers_decay', largest() / peak, _LAYER_DECAY, peak=peak)


# ---- em3d_tensor_plane_wave ----
def _plane_wave(tensor, wave_vector, widths=None, dt=None):
    """(omega, E, H) of the extraordinary wave exp(j (omega t - k r)): the exact medium, or (widths, dt) the discrete
    one, whose curl has 2 sin(k d / 2) / d for k and whose face averages have cos(k d / 2)."""
    diagonal = np.diag(1.0 / np.diag(tensor))
    waves, average = wave_vector, np.ones(3)
    if widths is not None:
        waves, average = 2.0 / widths * np.sin(0.5 * wave_vector * widths), np.cos(0.5 * wave_vector * widths)
    response = (np.linalg.inv(tensor) - diagonal) * np.outer(average, average) + diagonal   # E of D / eps0
    values, vectors = np.linalg.eig((waves @ waves * np.eye(3) - np.outer(waves, waves)) @ response)
    index = np.argsort(values.real)[1]   # 0 (longitudinal), extraordinary (the larger index), ordinary
    rate = C0 * math.sqrt(float(values.real[index]))
    electric = response @ vectors[:, index].real
    electric = electric / np.abs(electric).max()
    omega = rate if dt is None else 2.0 / dt * math.asin(0.5 * rate * dt)
    return omega, electric, np.cross(waves, electric) / (MU0 * rate)


def _direction(electric, magnetic):
    flux = np.cross(electric, np.conj(magnetic)).real
    return flux / np.linalg.norm(flux)


def _check_plane_wave(results_by_name):
    checks = SubChecks()
    n_o, n_e = _UNIAXIAL
    axis = np.array(_OPTIC_AXIS)
    tensor = _uniaxial(n_o, n_e, axis)
    wave_vector = 2.0 * math.pi / np.array(_WAVE_LENGTHS)
    size = float(np.linalg.norm(wave_vector))
    widths = np.array(_WAVE_LENGTHS) / np.array(_WAVE_CELLS)
    # the closed form: 1 / n^2 = cos^2 / n_o^2 + sin^2 / n_e^2 and the walk-off angle between flux and k
    cosine = float(axis @ wave_vector) / size
    index = 1.0 / math.sqrt(cosine ** 2 / n_o ** 2 + (1.0 - cosine ** 2) / n_e ** 2)
    walk_off = math.atan(index ** 2 * abs(cosine) * math.sqrt(1.0 - cosine ** 2) * abs(1.0 / n_o ** 2 - 1.0 / n_e ** 2))
    omega, electric, magnetic = _plane_wave(tensor, wave_vector)
    exact = _direction(electric, magnetic)
    checks.add_relative('exact_index', size * C0 / omega, index, 1e-10)
    checks.add_relative('exact_walk_off', math.acos(float(exact @ wave_vector) / size), walk_off, 1e-7)

    engine = _engine(tuple(np.full(count, width) for count, width in zip(_WAVE_CELLS, widths)),
                     _all_faces('periodic'), _filled(_WAVE_CELLS, tensor))
    dt, fields = engine.dt, engine.fields
    discrete, electric, magnetic = _plane_wave(tensor, wave_vector, widths, dt)
    phases = {}
    for name in (*_E, *_H):
        component = 'xyz'.index(name[1])
        upper = [other == component if name[0] == 'e' else other != component for other in range(3)]
        rows = [np.exp(-1j * k * width * (np.arange(count) + (1.0 if high else 0.5)))
                for k, width, count, high in zip(wave_vector, widths, _WAVE_CELLS, upper)]
        phases[name] = rows[0][:, None, None] * rows[1][None, :, None] * rows[2][None, None, :]
    for name, amplitude in zip(_E, electric):
        getattr(fields, name)[...] = (amplitude * phases[name]).real
    for name, amplitude in zip(_H, magnetic):
        getattr(fields, name)[...] = (amplitude * phases[name] * np.exp(-0.5j * discrete * dt)).real
    samples = np.empty((_WAVE_STEPS, 6), dtype=np.complex128)
    for step in range(_WAVE_STEPS):
        engine.advance((), ())
        samples[step] = [2.0 * np.mean(getattr(fields, name) * np.conj(phases[name])) for name in (*_E, *_H)]
    times = dt * (np.arange(_WAVE_STEPS) + 1.0)
    angle = np.unwrap(np.angle(samples[:, :3] @ electric))
    measured = float(np.polyfit(times, angle, 1)[0])
    checks.add_relative('run_frequency', measured, discrete, _WAVE_RTOL)
    waves = np.column_stack([samples[:, :3] * np.exp(-1j * discrete * times)[:, None],
                             samples[:, 3:] * np.exp(-1j * discrete * (times - 0.5 * dt))[:, None]])
    checks.add_error('run_electric_field', np.abs(waves[:, :3] - electric).max(), _PHASOR_RTOL)
    mean = waves.mean(axis=0)
    checks.add_error('run_flux_direction', np.linalg.norm(_direction(mean[:3], mean[3:])
                                                          - _direction(electric, magnetic)), _PHASOR_RTOL)
    # the discrete wave against the exact one at cells of 1/2 and 1/4 of the run's
    errors = {}
    for refinement in (2, 4):
        omega_fine, electric, magnetic = _plane_wave(tensor, wave_vector, widths / refinement, dt / refinement)
        errors[refinement] = (abs(size * C0 / omega_fine / index - 1.0),
                              float(np.linalg.norm(_direction(electric, magnetic) - exact)))
    for name, coarse, fine in zip(('index', 'flux_direction'), *(errors[key] for key in (2, 4))):
        ratio = coarse / fine
        checks.add(f'second_order_{name}', _ORDER_RANGE[0] <= ratio <= _ORDER_RANGE[1], ratio, coarse=coarse, fine=fine)
    return checks.result(index=index, run_index=size * C0 / measured, walk_off_deg=math.degrees(walk_off))


# ---- em3d_tensor_rotation ----
def _random_fields(rng, engine):
    """Random E of the engine's shape, zero on the faces of the non-periodic grid edges."""
    values = []
    for axis in range(3):
        field = rng.standard_normal(engine.shape).astype(np.float32)
        if not engine.periodic[axis]:
            np.moveaxis(field, axis, 0)[-1] = 0.0
        values.append(field)
    return values


def _stepped(engine, start, steps):
    for name, values in zip(_E, start):
        getattr(engine.fields, name)[...] = values
    for _ in range(steps):
        engine.advance((), ())
    return [getattr(engine.fields, name).copy() for name in (*_E, *_H)]


def _check_rotation(results_by_name):
    checks, rng = SubChecks(), np.random.default_rng(_SEED)
    shape = (5, 6, 4)
    faces = {**_all_faces('pmc'), 'z_lo': 'periodic', 'z_hi': 'periodic'}
    # a quarter turn about z leaves round-off in eps_xy only: the diagonal path, bit for bit
    cosine, sine = math.cos(math.pi / 2.0), math.sin(math.pi / 2.0)
    quarter = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    turned = _filled(shape, np.eye(3))
    turned[1:4, 2:5, 1:3] = _rotated((2.0, 3.0, 4.0), quarter)
    swapped = _filled(shape, np.eye(3))
    swapped[1:4, 2:5, 1:3] = np.diag((3.0, 2.0, 4.0))
    engine, plain = (_engine(_cubic(shape), faces, tensors, shear=shear)
                     for tensors, shear in ((turned, True), (swapped, False)))
    checks.add('quarter_turn_has_no_tensor_update', engine.tensor_update is None)
    start = _random_fields(rng, engine)
    runs = [_stepped(item, start, 60) for item in (engine, plain)]
    checks.add('quarter_turn_equals_the_diagonal_run', all(np.array_equal(*pair) for pair in zip(*runs)))
    # vanishing off-diagonal entries: the tensor path goes over into the diagonal one
    small = np.diag((2.0, 3.0, 4.0)) + 2e-6 * (np.ones((3, 3)) - np.eye(3))
    engine, plain = (_engine(_cubic(shape), faces, _filled(shape, small), shear=shear) for shear in (True, False))
    checks.add('small_tensor_steps', engine.tensor_update is not None)
    runs = [_stepped(item, start, 60) for item in (engine, plain)]
    checks.add_error('small_tensor_near_the_diagonal_run', max(map(max_relative_error, *runs)), 2e-4)
    # x -> y -> z -> x: the same random crystal grid with its axes renamed
    widths = [rng.uniform(40e-9, 60e-9, count) for count in shape]
    tensors = _random_tensors(rng, shape)
    order = (2, 0, 1)   # new axis -> old axis
    renamed = np.transpose(tensors, (*order, 3, 4))[..., order, :][..., :, order]
    engine = _engine(widths, faces, tensors)
    other = _engine([widths[axis] for axis in order],
                    {**_all_faces('pmc'), 'x_lo': 'periodic', 'x_hi': 'periodic'}, renamed)
    first = _stepped(engine, start, 60)
    second = _stepped(other, [np.transpose(start[axis], order) for axis in order], 60)
    expected = [np.transpose(first[3 * kind + axis], order) for kind in range(2) for axis in order]
    checks.add_error('axes_are_equivalent', max(map(max_relative_error, second, expected)), 2e-5)
    return checks.result()


# ---- em3d_tensor_wave_plate ----
def _plate_spectra(tensor):
    """(2, wavelengths) spectra of E_x and E_y behind the plate (tensor None: without it) for an E_x sheet pulse."""
    n = 2 * _PLATE_PML + 3 * _PLATE_GAP + _PLATE_CELLS
    shape = (1, 1, n)
    tensors = _filled(shape, np.eye(3))
    sheet = _PLATE_PML + _PLATE_GAP
    front = sheet + _PLATE_GAP
    if tensor is not None:
        tensors[:, :, front:front + _PLATE_CELLS] = tensor
    probe = front + _PLATE_CELLS + _PLATE_GAP // 2
    faces = {**_all_faces('periodic'), 'z_lo': 'cpml', 'z_hi': 'cpml'}
    engine = _engine((np.full(1, 1e-6), np.full(1, 1e-6), np.full(n, _PLATE_CELL)), faces, tensors, npml=_PLATE_PML)
    omegas = 2.0 * math.pi * C0 / np.array(_PLATE_WAVELENGTHS)
    width, delay = 4e-15, 16e-15
    steps = int(_PLATE_DURATION / engine.dt)
    samples = np.empty((2, steps))
    for step in range(steps):
        engine.advance((), ())
        time = (step + 0.5) * engine.dt - delay
        engine.fields.ex[0, 0, sheet] += np.float32(math.cos(omegas[1] * time) * math.exp(-(time / width) ** 2))
        samples[:, step] = engine.fields.ex[0, 0, probe], engine.fields.ey[0, 0, probe]
    times = engine.dt * (np.arange(steps) + 1.0)
    return samples @ np.exp(-1j * times[:, None] * omegas)


def _check_wave_plate(results_by_name):
    checks = SubChecks()
    n_o, n_e = _PLATE_INDICES
    cosine, sine = math.cos(_PLATE_ANGLE), math.sin(_PLATE_ANGLE)
    incident = _plate_spectra(None)[0]
    along, across = _plate_spectra(_uniaxial(n_o, n_e, np.array([cosine, sine, 0.0]))) / incident
    phase = 2.0 * math.pi * _PLATE_CELLS * _PLATE_CELL / np.array(_PLATE_WAVELENGTHS)

    def transmission(index):   # over the same length of vacuum, both faces of the plate included
        return np.exp(1j * phase) / (np.cos(index * phase) + 0.5j * (index + 1.0 / index) * np.sin(index * phase))
    ordinary, extraordinary = transmission(n_o), transmission(n_e)
    for name, values, expected in (
            ('along', along, extraordinary * cosine ** 2 + ordinary * sine ** 2),
            ('across', across, (extraordinary - ordinary) * sine * cosine)):
        checks.add_error(f'transmission_{name}', np.abs(values - expected).max(), _PLATE_TOLERANCE,
                         magnitudes=np.abs(values).tolist(), expected=np.abs(expected).tolist())
    return checks.result()


# ---- em3d_tensor_model ----
def _model_spec(material):
    """em_fdtd_3d in a closed PEC box filled with `material`: an E_x dipole pulse and an E_y probe."""
    return ModelSpec(
        title='Self-test: em_fdtd_3d closed box with a turned crystal',
        domain=DomainSpec(size_x=_MODEL_SIZE, size_y=_MODEL_SIZE, size_z=_MODEL_SIZE),
        geometry=[GeometrySpec('source_point', 'point', {'x': 0.2e-6, 'y': 0.225e-6, 'z': 0.225e-6}),
                  GeometrySpec('probe_point', 'point', {'x': 0.375e-6, 'y': 0.325e-6, 'z': 0.425e-6})],
        materials=[material],
        physics=[PhysicsSpec('em', 'em_fdtd_3d', settings={f'bc_{face}': 'pec' for face in FACES_3D}, features=[
            FeatureSpec('dipole', 'dipole_source', ['source_point'],
                        {'dipole_axis': 'x', 'waveform': 'gaussian', 'wavelength': 1e-6, 'bandwidth': 1.0,
                         'current_moment': 1e-12}),
            FeatureSpec('probe', 'field_probe', ['probe_point'], {'component': 'ey'})])],
        mesh=MeshSpec(mode='uniform', dx=_CELL),
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': 2e-14}))


def _crystal_values():
    """{eps_*: value} of n_o^2 I + (n_e^2 - n_o^2) c c^T, c = (sin psi sin theta, cos psi sin theta, cos theta) for the
    Euler angles (phi, theta, psi)."""
    _, theta, psi = np.radians(_TURN)
    axis = np.array([math.sin(psi) * math.sin(theta), math.cos(psi) * math.sin(theta), math.cos(theta)])
    tensor = _uniaxial(*_INDICES, axis)
    return {f"eps_{'xyz'[i]}{'xyz'[j]}": float(tensor[i, j]) for i in range(3) for j in range(i, 3)}


def _crystal_material():
    return MaterialSpec('crystal', selection=['all'],
                        dispersion=[{**lithium_niobate_entry(_TURN), 'refractive_index': list(_INDICES)}])


def _model_specs():
    values = _crystal_values()
    diagonal = {name: value for name, value in values.items() if name[-1] == name[-2]}
    return {'entry': _model_spec(_crystal_material()),
            'values': _model_spec(MaterialSpec('crystal', properties=values, selection=['all'])),
            'diagonal': _model_spec(MaterialSpec('crystal', properties=diagonal, selection=['all']))}


def _check_model(results_by_name):
    checks = SubChecks()
    traces = {name: np.asarray(run.result('em', 'probe')['values'], dtype=np.float64)
              for name, run in results_by_name.items()}
    checks.add_error('entry_equals_values', max_relative_error(traces['entry'], traces['values']), _ENTRY_RTOL)
    checks.add_bound('off_diagonal_entries_count', max_relative_error(traces['diagonal'], traces['values']),
                     _COUPLING_SHARE, at_least=True)
    _check_validation(checks)
    _check_backstops(checks)
    return checks.result()


def _check_validation(checks):
    from ...model.validate import validate

    def errors(change=None, material=None):
        spec = copy.deepcopy(_model_spec(material or _crystal_material()))
        if change is not None:
            change(spec)
        return [issue.message for issue in validate(spec) if issue.level == 'error']

    def expect(name, text, **arguments):
        messages = errors(**arguments)
        checks.add(f'refused_{name}', any(text in message for message in messages), messages)

    def conformal(spec):
        spec.solver_defaults.conformal_boundaries = True
        spec.geometry.append(GeometrySpec('block', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.0, 'x1': 0.1e-6,
                                                           'y1': 0.1e-6, 'z1': 0.1e-6}))
        spec.physics[0].features.append(FeatureSpec('metal', 'pec_domain', ['block']))
    values = _crystal_values()
    messages = errors()
    checks.add('model_valid', not messages, messages)
    expect('mirror_face', 'mirror face', change=lambda spec: spec.physics[0].settings.update(bc_x_lo='symmetric'))
    expect('conformal_conductor', 'conformal_boundaries', change=conformal)
    expect('loss', 'without loss', material=MaterialSpec('crystal', properties={**values, 'sigma_e': 10.0},
                                                         selection=['all']))
    expect('indefinite', 'positive definite', material=MaterialSpec('crystal', properties={**values, 'eps_xy': 9.0},
                                                                    selection=['all']))
    expect('gyration', 'gyration_z', material=MaterialSpec('crystal', properties={'eps_r': 4.0, 'gyration_z': 0.1},
                                                           selection=['all']))


def _check_backstops(checks):
    """The refusals of the build (scripts, and what validation cannot see)."""
    from .physics3d import EMPhysics3D

    def refused(name, text, call):
        try:
            call()
        except ValueError as exc:
            checks.add(f'build_{name}', text in str(exc), str(exc))
        else:
            checks.add(f'build_{name}', False, 'nothing raised')
    shape = (8, 6, 7)
    walls = _all_faces('pmc')
    crystal = _uniaxial(1.5, 1.7, np.array(_OPTIC_AXIS))
    block = _filled(shape, np.eye(3))
    block[4:6, 2:4, 2:4] = crystal
    refused('half_storage', 'single precision', lambda: _engine(_cubic(shape), walls, block, precision='half_storage'))
    broken = block.copy()
    broken[4, 2, 2, 0, 1] = broken[4, 2, 2, 1, 0] = 5.0
    refused('indefinite', 'positive definite', lambda: _engine(_cubic(shape), walls, broken))
    touching, apart = np.zeros(shape), np.zeros(shape)
    touching[6, 3, 3] = apart[7, 3, 3] = 100.0
    refused('touching_loss', 'conducting material', lambda: _engine(_cubic(shape), walls, block, sigma=touching))
    checks.add('build_loss_one_cell_away', _engine(_cubic(shape), walls, block, sigma=apart).tensor_update is not None)
    soft = np.eye(3) * 1.2 + 1.1 * (np.eye(3)[[1, 0, 2]] - np.diag([0.0, 0.0, 1.0]))   # principal values 0.1, 1.2, 2.3
    issue = _engine(_cubic(shape), walls, _filled(shape, soft)).stability_issue([])
    checks.add('time_step_bound', issue is not None and 'principal' in issue, issue)
    steep = np.diag([4.0, 4.0, 4.0])
    steep[0, 2] = steep[2, 0] = 1.0
    open_faces = {**walls, 'x_lo': 'cpml', 'x_hi': 'cpml'}
    long = (12, 4, 4)
    refused('steep_crystal_in_layer', 'absorbing layer',
            lambda: _engine(_cubic(long), open_faces, _filled(long, steep), npml=4))
    checks.add('build_mild_crystal_in_layer',
               _engine(_cubic(long), open_faces, _filled(long, crystal), npml=4).tensor_update is not None)
    mirror = {**walls, 'x_lo': 'symmetric'}
    refused('mirror', 'mirror face', lambda: _engine(_cubic(shape), mirror, block))

    def far_field():
        size = (16, 16, 16)
        tensors = _filled(size, np.eye(3))
        tensors[6:11, 7:9, 7:9] = crystal
        physics = EMPhysics3D(_domain(_cubic(size), _all_faces('cpml'), tensors, npml=4))
        physics.add_near_to_far((2 * _CELL,) * 3, (6 * _CELL,) * 3, wavelengths=[1e-6])
        physics.finalize()
    refused('far_field_surface', 'far field', far_field)


FDTD_TENSOR_3D_CASES = (
    SelfTestCase(
        name='em3d_tensor_operator',
        label='EM 3D turned crystals in time: operator and time step',
        description='em_fdtd_3d with random symmetric tensors, diagonal cells and conductor cells on a graded 4 x 4 x '
                    '3 grid (x periodic): the matrix of the E update weighted by the dual volumes is symmetric, its '
                    'eigenvalues lie between 1 / largest and 1 / smallest principal permittivity, the eigenvalues of '
                    'one step are real, not negative and below 4 (C0 dt)^2 sum(1/d^2) / smallest principal value; '
                    'Hermitian with a Bloch phase; the weights of a point source are its columns; two dipoles at the '
                    'rim of a crystal are reciprocal. Tolerances: float32 round-off, uncalibrated.',
        specs=lambda: {}, check=_check_operator, max_wall_time=60.0),
    SelfTestCase(
        name='em3d_tensor_energy',
        label='EM 3D turned crystals in time: energy, absorbing layers',
        description=f'A closed {_BOX_CELLS}^3-cell box with a tilted crystal block, random start field, {_BOX_STEPS} '
                    'steps: eps0 <E, Xi^-1 E> + mu0 <H(-1/2), H(+1/2)> stays constant (float32 round-off). A crystal '
                    'with the indices of lithium niobate at 45 degrees filling an x-z plane and its absorbing layers: '
                    f'the pulse decays below {_LAYER_DECAY:g} of its peak in {_LAYER_STEPS} steps. Uncalibrated.',
        specs=lambda: {}, check=_check_energy, max_wall_time=90.0),
    SelfTestCase(
        name='em3d_tensor_plane_wave',
        label='EM 3D turned crystals in time: plane wave in a uniaxial crystal',
        description='An extraordinary wave (n_o 1.5, n_e 2, generic optic axis and direction) in a periodic cell: the '
                    'run follows the discrete dispersion relation in frequency, field and flux direction, and that '
                    'relation goes to 1/n^2 = cos^2/n_o^2 + sin^2/n_e^2 and the walk-off angle of the flux with an '
                    'error that falls four times per halved cell. Tolerances uncalibrated.',
        specs=lambda: {}, check=_check_plane_wave, max_wall_time=60.0),
    SelfTestCase(
        name='em3d_tensor_rotation',
        label='EM 3D turned crystals in time: quarter turns and axis order',
        description='A crystal turned by 90 degrees runs the diagonal path and gives the same numbers as swapped '
                    'diagonal values; vanishing off-diagonal entries give the diagonal run; renaming x, y, z gives the '
                    'renamed fields. Tolerances: float32 round-off over 60 steps, uncalibrated.',
        specs=lambda: {}, check=_check_rotation, max_wall_time=60.0),
    SelfTestCase(
        name='em3d_tensor_wave_plate',
        label='EM 3D turned crystals in time: wave plate',
        description='A 1 um plate (n_o 1.6, n_e 2.0) with its optic axis 30 degrees off the incident polarisation: '
                    'transmission along and across that polarisation at 0.9, 1.0 and 1.1 um against Jones calculus '
                    f'with the reflections at both faces, within {_PLATE_TOLERANCE:g} (grid phase error of 10 nm '
                    'cells, uncalibrated).',
        specs=lambda: {}, check=_check_wave_plate, max_wall_time=60.0),
    SelfTestCase(
        name='em3d_tensor_model',
        label='EM 3D turned crystals in time: crystal entry and refusals',
        description='A lithium niobate crystal entry with refractive_index and the same six permittivity values give '
                    'one probe trace, the diagonal values alone another; validation and the build refuse what a turned '
                    'crystal cannot be combined with.',
        specs=_model_specs, check=_check_model, max_wall_time=60.0),
)
