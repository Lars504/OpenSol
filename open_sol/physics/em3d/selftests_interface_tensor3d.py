"""Self-tests of the averaged permittivity tensor of interface cells in em_fdtd_3d (interface_tensor3d, CPU): the
assembled operator against the formulas of the module header (periodic wrap, Bloch phase, face overrides), uniform
fields across an interface at 45 degrees, the energy of a closed box, mirror planes against the unfolded model,
interfaces along the grid against the plain run, which cells are left out, and the model setting interface_tensor."""
import copy
import math
from types import SimpleNamespace

import numpy as np

from ...core.constants import EPS0, MU0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, max_relative_error
from ...model.spec import GeometrySpec, MaterialSpec
from .selftests_tensor3d import _all_faces, _cubic, _domain, _dual_volumes, _model_spec

_SEED = 11
_CELL = 50e-9
_E, _H = ('ex', 'ey', 'ez'), ('hx', 'hy', 'hz')
_WIDTHS = ([50e-9, 60e-9, 45e-9, 55e-9], [40e-9, 50e-9, 60e-9, 50e-9], [55e-9, 45e-9, 50e-9])   # graded cells [m]
_LOW, _HIGH = (1.0, 2.0), (4.0, 9.0)   # permittivities of the two kinds of cells, alternating through the grid
_BLOCH_ANGLE = 0.7                # k L along x [rad]
_FACE_VALUES = 3                  # stand-in subpixel overrides: ids with a value of their own, all above _LOW
_MATRIX_RTOL = 2e-6               # sums of a few float32 terms against float64
_UNIFORM_RTOL = 5e-6              # the same relative to 1 / <eps> = 1 / 9 of the largest entry
_STEP_RTOL = 1e-5                 # float32 differences of random fields, summed over a few cells
_EIGEN_RTOL = 1e-4                # eigenvalues of float32 entries, 144 x 144

_BOX_CELLS, _BOX_STEPS = 6, 400
_ENERGY_DRIFT = 3e-4              # float32 round-off: at most ~1e-7 per step in one direction, plus the start
_MIRROR_CELLS, _MIRROR_STEPS = 3, 60
_MIRROR_RTOL = 2e-5               # float32 round-off over the steps
_MODEL_STEPS = 12                 # the front of the dipole field (3 cells off the sphere) has passed some of its cells


# ---- builders ----
def _materials(rng, shape):
    """(nx, ny, nz) permittivities of random low and high cells, alternating like a chess board."""
    odd = np.indices(shape).sum(axis=0) % 2 == 1
    return np.where(odd, rng.uniform(*_LOW, shape), rng.uniform(*_HIGH, shape))


def _random_cells(rng, eps, share=0.5, aligned=0.0):
    """InterfaceCells3D of a random share of the cells: a low and a high cell of the grid as the two materials, random
    fill, random normal, along a random axis in the share `aligned` of them."""
    flat = eps.ravel()
    location = np.flatnonzero(rng.random(flat.size) < share)
    low, high = np.flatnonzero(flat <= _LOW[1]), np.flatnonzero(flat >= _HIGH[0])
    axes = np.eye(3)[rng.integers(0, 3, location.size)]
    normals = np.where(rng.random((location.size, 1)) < aligned, axes, rng.standard_normal((location.size, 3)))
    return _cells(location, rng.choice(low, location.size), rng.choice(high, location.size),
                  rng.uniform(0.2, 0.8, location.size), normals)


def _cells(location, cell_a, cell_b, fill, normal):
    from ...core.interface_geometry import InterfaceCells3D
    count = len(location)
    normal = np.array(np.broadcast_to(np.asarray(normal, dtype=np.float64), (count, 3)))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    return InterfaceCells3D(
        location=np.asarray(location, dtype=np.int64),
        cell_a=np.array(np.broadcast_to(np.asarray(cell_a, dtype=np.int64), count)),
        cell_b=np.array(np.broadcast_to(np.asarray(cell_b, dtype=np.int64), count)),
        fill=np.array(np.broadcast_to(np.asarray(fill, dtype=np.float32), count)), normal=normal.astype(np.float32))


def _engine(widths, faces, eps, cells=None, boxes=(), overrides=None, pec=None, precision='single', **options):
    """FDTDEngine3D of a scalar permittivity with its materials built; cells: interface cells to average, boxes: those
    to leave out; overrides: (face ids, table) in place of a SubpixelSmoothing3D."""
    from .engine3d import FDTDEngine3D
    domain = _domain(widths, faces, eps[..., None, None] * np.eye(3), shear=False, **options)
    engine = FDTDEngine3D(domain, domain.boundary_config, precision)
    if pec is not None:
        engine.add_pec(tuple(slice(0, count) for count in pec.shape), pec)
    if overrides is not None:
        engine.subpixel_smoothing = SimpleNamespace(face_id=overrides[0], table=overrides[1], quantisation_error=None,
                                                    refresh=lambda engine: None)
    if cells is not None:
        engine.set_interface_cells(cells, lambda: boxes)
    engine.rebuild_materials()
    return engine


def _inverse_tensors(eps, cells):
    """(n, 3, 3) eps_c^-1 of the listed cells (header formula, float64 from the stored values)."""
    flat = eps.ravel().astype(np.float32).astype(np.float64)
    eps_a, eps_b = flat[cells.cell_a], flat[cells.cell_b]
    fill = cells.fill.astype(np.float64)
    across = fill / eps_a + (1.0 - fill) / eps_b
    along_interface = 1.0 / (fill * eps_a + (1.0 - fill) * eps_b)
    normal = cells.normal.astype(np.float64)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    outer = normal[:, :, None] * normal[:, None, :]
    return outer * across[:, None, None] + (np.eye(3) - outer) * along_interface[:, None, None]


# ---- operator ----
def _operator(engine):
    """(Xi, live diagonal 1 / eps_f) of the engine's E update over all E faces (component, cell): unit increments
    through the kernels; complex under a Bloch phase; faces on the edge of a non-periodic axis carry nothing."""
    update, shape = engine.interface_update, engine.shape
    count = math.prod(shape)
    signs = (1,) if engine.fields.imag is None else (1, -1)
    wraps = [engine._wrap_args[sign] for sign in signs]
    targets = [tuple(np.zeros(shape, dtype=np.float32) for _ in range(3)) for _ in signs]
    diagonal = np.zeros((3, *shape), dtype=np.float32)
    for axis in range(3):
        engine.face_cb_into(diagonal[axis], axis, (0, 0, 0), shape)
        if not engine.periodic[axis]:
            np.moveaxis(diagonal[axis], axis, 0)[-1] = 0.0
    diagonal = diagonal.ravel().astype(np.float64) * (EPS0 / float(engine.dt))
    matrix = np.diag(diagonal).astype(np.float64 if len(signs) == 1 else np.complex128)
    for component, (start, stop) in enumerate(zip(update.bounds[:-1], update.bounds[1:])):
        for position in range(start, stop):
            for field in (*(array for arrays in update.scratch for array in arrays),
                          *(array for arrays in targets for array in arrays)):
                field[...] = 0.0
            update.scratch[0][0][position] = 1.0
            update.spread(targets, wraps)
            column = component * count + int(update.face[position])
            matrix[:, column] += np.concatenate([field.ravel() for field in targets[0]])
            if len(signs) == 2:
                matrix[:, column] += 1j * np.concatenate([field.ravel() for field in targets[1]])
    return matrix, diagonal


def _expected_operator(engine, eps, cells, diagonal, angle=0.0):
    """(the header's Xi as a dense matrix, faces it changes): V Xi = sum_c V_c M_c^H T'_c M_c + the delta halves on the
    faces of the cells with an oblique normal, the live diagonal elsewhere; M_c: face values -> cell means; angle = k L
    along x."""
    shape, count = engine.shape, math.prod(engine.shape)
    inverse = np.eye(3) / eps.ravel().astype(np.float32).astype(np.float64)[:, None, None]
    inverse[cells.location] = _inverse_tensors(eps, cells)
    delta = np.einsum('cii->ci', inverse)
    coupling = inverse - delta[:, :, None] * np.eye(3)
    grid = np.arange(count).reshape(shape)
    means = np.zeros((3, count, 3 * count), dtype=np.complex128)
    for axis in range(3):
        hi, lo = np.full(shape, 0.5), np.full(shape, 0.5, dtype=np.complex128)
        first, last = np.moveaxis(lo, axis, 0)[:1], np.moveaxis(hi, axis, 0)[-1:]
        if engine.periodic[axis]:
            first *= np.exp(1j * angle) if axis == 0 else 1.0   # F(x - L) = F(x) exp(+j k L)
        else:
            first[...] = 0.0
            last[...] = 0.0
        means[axis, grid.ravel(), axis * count + grid.ravel()] += hi.ravel()
        means[axis, grid.ravel(), axis * count + np.roll(grid, 1, axis=axis).ravel()] += lo.ravel()
    volumes = np.einsum('i,j,k->ijk', *(np.asarray(widths, dtype=np.float64) for widths in engine.widths)).ravel()
    faces, own = _dual_volumes(engine), cells.location[np.count_nonzero(cells.normal, axis=1) > 1]
    result = np.einsum('c,cij,icf,jcg->fg', volumes[own], coupling[own], means[:, own].conj(), means[:, own],
                       optimize=True) / faces[:, None]
    halves = 2.0 * np.einsum('c,ci,icf->f', volumes, delta, np.abs(means) ** 2) / faces
    touched = np.any(means[:, own] != 0.0, axis=(0, 1))
    return result + np.diag(np.where(touched, halves, diagonal)), touched


# ---- em3d_interface_operator ----
def _check_operator(results_by_name):
    checks, rng = SubChecks(), np.random.default_rng(_SEED)
    shape = tuple(len(cells) for cells in _WIDTHS)
    faces = {**_all_faces('pmc'), 'x_lo': 'periodic', 'x_hi': 'periodic'}
    eps = _materials(rng, shape)
    cells = _random_cells(rng, eps, share=0.7, aligned=0.5)   # aligned ones: no T', but their delta counts
    oblique = np.count_nonzero(np.count_nonzero(cells.normal, axis=1) > 1)
    overrides = (np.where(rng.random(shape) < 0.5, rng.integers(1, _FACE_VALUES + 1, shape), 0).astype(np.uint16),
                 rng.uniform(2.5, 6.0, 3 * (_FACE_VALUES + 1)).astype(np.float32))
    runs = {'periodic': ({}, 0.0),
            'bloch': ({'bloch_k': (_BLOCH_ANGLE / sum(_WIDTHS[0]), 0.0, 0.0)}, _BLOCH_ANGLE)}
    for name, (options, angle) in runs.items():
        engine = _engine(_WIDTHS, faces, eps, cells, overrides=overrides, **options)
        checks.add(f'{name}_oblique_cells_active', 0 < engine.interface_averaging.n_active == oblique < cells.size,
                   engine.interface_averaging.summary())
        matrix, diagonal = _operator(engine)
        expected, touched = _expected_operator(engine, eps, cells, diagonal, angle)
        checks.add_error(f'{name}_operator', max_relative_error(matrix, expected), _MATRIX_RTOL)
        listed = np.count_nonzero(touched)
        checks.add(f'{name}_faces', engine.interface_update.n_faces == listed, int(listed))
        live = diagonal > 0.0
        root = np.sqrt(_dual_volumes(engine)[live])
        balanced = root[:, None] * matrix[np.ix_(live, live)] / root
        checks.add_error(f'{name}_symmetric', max_relative_error(balanced, balanced.conj().T), _MATRIX_RTOL)
        values = np.linalg.eigvalsh(0.5 * (balanced + balanced.conj().T))
        checks.add_bound(f'{name}_smallest_eigenvalue', values[0] * eps.max(), 1.0 - _EIGEN_RTOL, at_least=True)
        checks.add_bound(f'{name}_largest_eigenvalue', values[-1] * eps.min(), 1.0 + _EIGEN_RTOL)
        checks.add(f'{name}_stable', engine.stability_issue([]) is None, engine.interface_update.margin)
        checks.add_error(f'{name}_step', _step_error(rng, engine, faces, matrix, options), _STEP_RTOL)
    checks.add_bound('bloch_phase_present', np.abs(matrix.imag).max() / np.abs(matrix).max(), 1e-3, at_least=True)
    _check_uniform(checks)
    return checks.result(cells=cells.size)


def _step_error(rng, engine, faces, matrix, options):
    """One step from random H and E = 0 against Xi applied to the same step in vacuum (whose E is F itself)."""
    vacuum = _engine(_WIDTHS, faces, np.ones(engine.shape), **options)
    if vacuum.dt != engine.dt:
        return math.inf
    pairs = [(engine.fields, vacuum.fields)]
    if engine.fields.imag is not None:
        pairs.append((engine.fields.imag, vacuum.fields.imag))
    for targets in pairs:
        for component, name in enumerate(_H):
            values = rng.standard_normal(engine.shape).astype(np.float32)
            for axis in range(3):
                if axis != component and not engine.periodic[axis]:   # H tangential to a pmc edge is 0
                    np.moveaxis(values, axis, 0)[-1] = 0.0
            for fields in targets:
                getattr(fields, name)[...] = values
    electric = []
    for stepped in (engine, vacuum):
        stepped.advance((), ())
        parts = [np.concatenate([getattr(fields, name).ravel() for name in _E]).astype(np.float64)
                 for fields in (stepped.fields, stepped.fields.imag) if fields is not None]
        electric.append(parts[0] if len(parts) == 1 else parts[0] + 1j * parts[1])
    return max_relative_error(electric[0], matrix @ electric[1])


def _check_uniform(checks):
    """A periodic grid of equal interface cells at 45 degrees in the x-z plane: a uniform D goes to eps_c^-1 D, that is
    <1/eps> D along the normal and D / <eps> along the interface."""
    shape, eps_a, eps_b, fill = (3, 2, 4), 2.0, 12.0, 0.3
    eps = np.full(shape, eps_b)
    eps[0, 0, 0] = eps_a
    engine = _engine(_cubic(shape), _all_faces('periodic'), eps,
                     _cells(np.arange(eps.size), 0, 1, fill, (1.0, 0.0, 1.0)))
    update, diagonal = engine.interface_update, np.zeros((3, *shape), dtype=np.float32)
    for axis in range(3):
        engine.face_cb_into(diagonal[axis], axis, (0, 0, 0), shape)
    across, along_interface = fill / eps_a + (1.0 - fill) / eps_b, 1.0 / (fill * eps_a + (1.0 - fill) * eps_b)
    worst = 0.0
    for direction, response in (((1.0, 0.0, 1.0), across), ((1.0, 0.0, -1.0), along_interface),
                                ((0.0, 1.0, 0.0), along_interface)):
        for start, stop, value in zip(update.bounds[:-1], update.bounds[1:], direction):
            update.scratch[0][0][start:stop] = value
        fields = tuple((diagonal[axis] * (EPS0 / float(engine.dt)) * value).astype(np.float32)
                       for axis, value in enumerate(direction))   # what the diagonal update adds
        update.spread([fields], [engine._wrap_args[1]])
        worst = max(worst, *(float(np.abs(field / response - value).max()) for field, value in zip(fields, direction)))
    checks.add_error('uniform_field_at_45_degrees', worst, _UNIFORM_RTOL)


# ---- em3d_interface_energy ----
def _check_energy(results_by_name):
    checks, rng = SubChecks(), np.random.default_rng(_SEED)
    shape = (_BOX_CELLS,) * 3
    eps = _materials(rng, shape)
    engine = _engine(_cubic(shape), _all_faces('pmc'), eps, _random_cells(rng, eps))
    matrix, diagonal = _operator(engine)
    active, fields = diagonal > 0.0, engine.fields
    inverse = np.linalg.inv(matrix[np.ix_(active, active)])
    for name, part in zip(_E, np.split(rng.standard_normal(active.size) * active, 3)):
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
    for kind in ('symmetric', 'antisymmetric'):
        checks.add_error(f'{kind}_plane_is_unfolded', _mirror_error(rng, kind, checks), _MIRROR_RTOL)
    return checks.result(steps=_BOX_STEPS)


def _mirror_error(rng, kind, checks):
    """Largest difference of E between a model with a mirror plane at x_lo and its unfolded box after _MIRROR_STEPS
    steps. Half model: ghost cell 0, inner cells i = 1 .. m; unfolded: cell i at m + i - 1, its image at m - i."""
    m, cross = _MIRROR_CELLS, (4, 4)
    shape, full_shape = (m + 1, *cross), (2 * m, *cross)
    inner = np.array([50e-9, 60e-9, 45e-9])
    sides = [np.full(count, _CELL) for count in cross]
    faces = {**_all_faces('pmc'), 'y_lo': 'periodic', 'y_hi': 'periodic'}
    eps = _materials(rng, shape)
    chosen = _random_cells(rng, eps[1:], share=0.6)   # numbered from the first inner layer
    plane = math.prod(cross)
    eps[0] = eps[1]
    ghosts = np.arange(plane)   # a ghost cell's own geometry must not be read
    half = _joined(_cells(ghosts, plane, plane + 1, 0.5, (1.0, 1.0, 1.0)),
                   _cells(chosen.location + plane, chosen.cell_a + plane, chosen.cell_b + plane, chosen.fill,
                          chosen.normal))
    layer, rest = np.divmod(chosen.location, plane)
    upper = [cell + m * plane for cell in (chosen.location, chosen.cell_a, chosen.cell_b)]
    image = _cells((m - 1 - layer) * plane + rest, upper[1], upper[2], chosen.fill, chosen.normal * (-1.0, 1.0, 1.0))
    full = _joined(image, _cells(*upper, chosen.fill, chosen.normal))
    folded = _engine((np.concatenate([inner[:1], inner]), *sides), {**faces, 'x_lo': kind}, eps, half)
    unfolded = _engine((np.concatenate([inner[::-1], inner]), *sides), faces,
                       np.concatenate([eps[1:][::-1], eps[1:]]), full)
    checks.add(f'{kind}_ghost_cells_dropped', folded.interface_averaging.n_active == chosen.size
               and unfolded.interface_averaging.n_active == 2 * chosen.size, folded.interface_averaging.summary())
    tangential = 1.0 if kind == 'symmetric' else -1.0   # parity of E_y, E_z; E_x has the other one
    for axis, name in enumerate(_E):
        values = rng.standard_normal(shape).astype(np.float32)
        if axis == 2:
            values[:, :, -1] = 0.0
        if axis == 0:   # hi faces: row 0 on the plane, row m on the pmc edge
            values[m] = 0.0
            if kind == 'symmetric':
                values[0] = 0.0
            whole = np.concatenate([-tangential * values[1:m][::-1], values])
        else:
            values[0] = 0.0 if kind == 'symmetric' else -values[1]
            whole = np.concatenate([tangential * values[1:][::-1], values[1:]])
        getattr(folded.fields, name)[...] = values
        getattr(unfolded.fields, name)[...] = whole.reshape(full_shape)
    for _ in range(_MIRROR_STEPS):
        folded.advance((), ())
        unfolded.advance((), ())
    parts = [(getattr(folded.fields, name)[first:first + m], getattr(unfolded.fields, name)[start:start + m])
             for name, first, start in (('ex', 0, m - 1), ('ey', 1, m), ('ez', 1, m))]
    return max_relative_error(*(np.stack(values) for values in zip(*parts)))


def _joined(first, second):
    """One InterfaceCells3D of two, by location."""
    from ...core.interface_geometry import InterfaceCells3D
    order = np.argsort(np.concatenate([first.location, second.location]))
    return InterfaceCells3D(**{name: np.concatenate([getattr(first, name), getattr(second, name)])[order]
                               for name in ('location', 'cell_a', 'cell_b', 'fill', 'normal')})


# ---- em3d_interface_selection ----
def _check_selection(results_by_name):
    from ...core.interface_geometry import InterfaceCells3D
    checks, rng = SubChecks(), np.random.default_rng(_SEED)
    # interfaces along the grid (normals with the round-off of a sampled geometry): not one bit of the run changes
    shape, faces = (5, 6, 4), {**_all_faces('pmc'), 'z_lo': 'periodic', 'z_hi': 'periodic'}
    eps = _materials(rng, shape)
    cells = _random_cells(rng, eps)
    aligned = _cells(cells.location, cells.cell_a, cells.cell_b, cells.fill,
                     np.eye(3)[rng.integers(0, 3, cells.size)] + rng.uniform(-1e-5, 1e-5, (cells.size, 3)))
    plain, listed = _engine(_cubic(shape), faces, eps), _engine(_cubic(shape), faces, eps, aligned)
    checks.add('aligned_has_no_update', listed.interface_update is None
               and sum(listed.interface_averaging.counts.values()) == cells.size, listed.interface_averaging.summary())
    start = [rng.standard_normal(shape).astype(np.float32) for _ in _E]
    for engine in (plain, listed):
        for name, values in zip(_E, start):
            getattr(engine.fields, name)[...] = values
        for _ in range(20):
            engine.advance((), ())
    checks.add('aligned_is_the_plain_run', all(np.array_equal(getattr(plain.fields, name), getattr(listed.fields, name))
                                               for name in (*_E, *_H)))
    _check_exclusions(checks)
    _check_dipole(checks)

    checks.add_raises('refuses_half_storage', lambda: _engine(_cubic(shape), faces, eps, cells,
                                                              precision='half_storage'))
    checks.add_raises('refuses_late_cells', lambda: plain.set_interface_cells(cells, tuple), RuntimeError)
    checks.add_raises('refuses_unsorted_cells', lambda: _engine(_cubic(shape), faces, eps, InterfaceCells3D(
        **{name: getattr(cells, name)[::-1] for name in ('location', 'cell_a', 'cell_b', 'fill', 'normal')})))
    return checks.result()


def _check_exclusions(checks):
    """Every cell a 45-degree interface: active are those off the absorbing layers, the conductor, the conducting cell
    and the box, each with one cell around it (the box as given, around the periodic wrap)."""
    shape, npml = (18, 6, 6), 4
    faces = {**_all_faces('pmc'), 'x_lo': 'cpml', 'x_hi': 'cpml', 'y_lo': 'periodic', 'y_hi': 'periodic'}
    eps = np.where(np.indices(shape).sum(axis=0) % 2 == 1, 1.0, 4.0)
    conductor, conducting = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    conductor[7, 0, 2], conducting[10, 3, 3] = True, True
    box = [(8, 10), (5, 7), None]   # y rows 5 and 0
    cell_a, cell_b = (int(np.ravel_multi_index(cell, shape)) for cell in ((8, 2, 5), (8, 3, 5)))
    engine = _engine(_cubic(shape), faces, eps, _cells(np.arange(eps.size), cell_a, cell_b, 0.5, (0.0, 1.0, 1.0)),
                     boxes=[('in the box', box)], pec=conductor, sigma=np.where(conducting, 10.0, 0.0), npml=npml)
    layer = np.zeros(shape, dtype=bool)
    layer[:npml + 2] = layer[-npml - 2:] = True   # psi rows 0 .. npml and n - npml - 1 .. n - 1, and one row on
    boxed = np.zeros(shape, dtype=bool)
    boxed[8:10, [5, 0]] = True
    expected, left = {}, np.ones(shape, dtype=bool)
    for reason, flags in (('in or beside an absorbing layer', layer),
                          ('in or beside a conductor', _with_neighbours(conductor)),
                          ('in or beside a conducting material', _with_neighbours(conducting)), ('in the box', boxed)):
        expected[reason] = int(np.count_nonzero(left & flags))
        left &= ~flags
    update, averaging = engine.interface_update, engine.interface_averaging
    active = np.sort(update.face[update.cell_faces.reshape(6, -1)[2]])   # the hi y face of a cell, always listed
    checks.add('active_cells', np.array_equal(active, np.flatnonzero(left)), int(active.size))
    checks.add('counts', averaging.counts == expected and averaging.n_active == np.count_nonzero(left),
               averaging.summary(), expected=expected)


def _with_neighbours(flags):
    """flags and their six neighbours, y periodic."""
    padded = np.pad(np.pad(flags, ((1, 1), (0, 0), (1, 1))), ((0, 0), (1, 1), (0, 0)), mode='wrap')
    near = padded.copy()
    for axis in range(3):
        near |= np.roll(padded, 1, axis=axis) | np.roll(padded, -1, axis=axis)
    return near[1:-1, 1:-1, 1:-1]


def _check_dipole(checks):
    """calibrated_boxes of an EMPhysics3D: the two cells of a dipole's face stay on the diagonal update; a source it
    does not know is an error."""
    from .interface_tensor3d import calibrated_boxes
    from .physics3d import EMPhysics3D
    shape = (6, 6, 6)
    eps = np.where(np.indices(shape).sum(axis=0) % 2 == 1, 1.0, 4.0)
    physics = EMPhysics3D(_domain(_cubic(shape), _all_faces('pmc'), eps[..., None, None] * np.eye(3), shear=False))
    physics.add_dipole(3.0 * _CELL, 2.5 * _CELL, 2.5 * _CELL, orientation='x', wavelength=1e-6)
    physics.engine.set_interface_cells(_cells(np.arange(eps.size), 0, 1, 0.5, (0.0, 1.0, 1.0)),
                                       lambda: calibrated_boxes(physics))
    physics.finalize()
    checks.add('dipole_cells_left_out', physics.engine.interface_averaging.counts == {'beside a dipole source': 2},
               physics.engine.interface_averaging.summary())
    physics.step()
    checks.add_raises('refuses_unknown_source', lambda: calibrated_boxes(SimpleNamespace(
        sources=[SimpleNamespace()], monitors=[], port_sweep=None, _conformal_regions=[])), TypeError)


# ---- em3d_interface_model ----
def _option_spec(kind, params, interface_tensor):
    """The closed PEC box with dipole and probe of selftests_tensor3d (12^3 cells, cpu) around one dielectric object."""
    spec = copy.deepcopy(_model_spec(MaterialSpec('glass', properties={'eps_r': 6.0}, selection=['body'])))
    spec.geometry.append(GeometrySpec('body', kind, dict(params)))
    spec.solver_defaults.subpixel_smoothing = True
    spec.physics[0].settings['interface_tensor'] = interface_tensor
    return spec


def _check_model(results_by_name):
    from ...model.builder import build
    from ...model.validate import validate
    checks, fields = SubChecks(), {}
    ball = 'sphere', {'cx': 0.4e-6, 'cy': 0.4e-6, 'cz': 0.3e-6, 'r': 0.13e-6}
    slab = 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.313e-6, 'x1': 0.6e-6, 'y1': 0.6e-6, 'z1': 0.487e-6}
    for name, body, option in (('on', ball, True), ('off', ball, False), ('along_the_grid', slab, True)):
        session = build(_option_spec(*body, option), log=lambda level, message: None)
        try:
            physics = session.sim.physics['em']
            averaging = physics.engine.interface_averaging
            warned = any('interface_tensor is on but changes nothing' in message for message in session.warnings)
            if name == 'off':
                checks.add('off_has_no_averaging', averaging is None and physics.engine.interface_update is None)
            else:
                checks.add(f'{name}_active_cells', averaging is not None and averaging.n_cells > 0
                           and (averaging.n_active > 0) == (name == 'on'), averaging and averaging.summary())
            checks.add(f'{name}_warning', warned == (name == 'along_the_grid'), session.warnings)
            if body is ball:
                for _ in range(_MODEL_STEPS):
                    physics.step()
                fields[name] = np.stack([getattr(physics.engine.fields, component) for component in _E])
        finally:
            session.close()
    checks.add('on_changes_the_field', bool(np.isfinite(fields['on']).all())
               and not np.array_equal(fields['on'], fields['off']))
    spec = _option_spec(*ball, True)
    spec.solver_defaults.subpixel_smoothing = False
    messages = [issue.message for issue in validate(spec) if issue.level == 'error']
    checks.add('needs_subpixel_smoothing', any('interface_tensor needs subpixel_smoothing' in message
                                               for message in messages), messages)
    return checks.result()


INTERFACE_TENSOR_3D_CASES = (
    SelfTestCase(
        name='em3d_interface_operator',
        label='EM 3D averaged interface cells in time: operator',
        description='em_fdtd_3d with random interface cells (two materials, fill, normal; half of them along the '
                    'grid) and random face overrides on a graded 4 x 4 x 3 grid, x periodic or with a Bloch phase: '
                    'the matrix of the E update equals the formulas, is symmetric (Hermitian) in the dual volumes, '
                    'its eigenvalues lie between 1 / largest and 1 / smallest permittivity, one step follows it; a '
                    'uniform field across an interface at 45 degrees gives <1/eps> D along the normal and D / <eps> '
                    'along the interface. Tolerances: float32 round-off, uncalibrated.',
        specs=lambda: {}, check=_check_operator, max_wall_time=30.0),
    SelfTestCase(
        name='em3d_interface_energy',
        label='EM 3D averaged interface cells in time: energy, mirror planes',
        description=f'A closed {_BOX_CELLS}^3-cell box of random interface cells, random start field, {_BOX_STEPS} '
                    'steps at the default time step: eps0 <E, Xi^-1 E> + mu0 <H(-1/2), H(+1/2)> stays constant. A '
                    'model with a symmetric or antisymmetric plane steps as its unfolded box. Tolerances: float32 '
                    'round-off, uncalibrated.',
        specs=lambda: {}, check=_check_energy, max_wall_time=30.0),
    SelfTestCase(
        name='em3d_interface_selection',
        label='EM 3D averaged interface cells in time: which cells take part',
        description='Interfaces along the grid leave the run bit for bit as it was; cells at absorbing layers, '
                    'conductors, conducting cells, named boxes and dipoles are left out and counted; half_storage, '
                    'late or unsorted cells and unknown sources are refused.',
        specs=lambda: {}, check=_check_selection, max_wall_time=30.0),
    SelfTestCase(
        name='em3d_interface_model',
        label='EM 3D averaged interface cells in time: model setting',
        description='The setting interface_tensor of an em_fdtd_3d model with subpixel smoothing (12^3 cells, cpu): '
                    'on, the cells of a sphere are averaged and change the field; off, the engine holds no averaging; '
                    'a slab along the grid warns that nothing changes; without subpixel smoothing it is an error.',
        specs=lambda: {}, check=_check_model, max_wall_time=30.0),
)
