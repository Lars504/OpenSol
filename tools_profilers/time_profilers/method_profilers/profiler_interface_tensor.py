"""Full permittivity tensor of interface cells in the 3D FDTD (em_fdtd_3d, interface_tensor3d): staircase, face smoothing
(present) and face smoothing + interface tensors (new) on the same grids, on the level of the engine.

Problems with known frequencies, without absorbers, periodic on every side:
layers      eps 12 / 1, the normal at 1:2 in the x-y plane or 1:3 in the y-z plane, so that the tilted layers fit the
            period; the wave runs obliquely to them. Reference: the closed-form band condition, both polarisations.
sphere      a simple cubic lattice of spheres (eps 12 in air, radius 0.35 a) at a Bloch vector without symmetry.
            Reference: open_sol.plane_wave on two finer grids, extrapolated.
uniform     a plane wave in one medium: only the dispersion of the Yee grid, which every row contains.

Tables: interface_tensor_convergence (error of the resonance frequency and seconds against the grid),
interface_tensor_order (fitted orders and the gain at the finest grid), interface_tensor_step_cost (seconds per step,
active cells, faces, launches, device bytes against the estimate), interface_tensor_build_cost (geometry and material
rebuild with and without the interface cells, error of their volume and normals), interface_tensor_stability (energy
over many steps at the default time step)."""
# Frequency of a grid. The start field is E = 0 and H = the exact mode at the Yee positions of H. With E(0) = 0 the
# leapfrog gives H(n) = sum_m c_m h_m cos(omega_m (n + 1/2) dt) over the modes h_m of the grid. On equal cells with
# mu = 1 the operator of H (curl Xi curl, V Xi symmetric) is symmetric, so the h_m are orthogonal in the plain sum over
# the cells and the recorded projection is
#     s(n) = <H(0), H(n)> = sum_m |<h_m, H(0)>|^2 cos(omega_m n dt + phase):
# one strong cosine, the others weaker by the SQUARE of what the exact mode lacks to be a mode of the grid. The harmonic
# inversion of the package reads its frequency from N_PERIODS periods. Static H (the exact H is not divergence-free on
# the grid) stays at frequency 0. What the evaluation adds is measured: on the uniform problem the frequency of the grid
# is known in closed form, sin(omega dt / 2) = (c dt / sqrt(eps)) sin(k h / 2) / h for k along an axis.
#
# Tilted layers. phase = (p_a a + p_b b) / L + const with integers p is periodic on the cell L x L; layer period L / |p|.
# The Bloch phase of the cell is 0, so one real field set does; the wave vector k = 2 pi / L along a is not along the
# normal. A shift by (p_b, -p_a) cells leaves the layers and the grid as they are, so waves of other tangential wave
# numbers do not mix in. The phase of the cell corners is (p_a i + p_b j) / N: all cuts of the interfaces through the
# cells repeat when the layers move by a phase 1 / N. The error is the rms over positions that divide this shift evenly:
# one position alone can hit a zero of the staircase error.
#
# Band condition. Along the normal u: psi'' = -(eps omega^2 / c^2 - k_t^2) psi, psi and psi' / w continuous, with
# psi = E along the common axis, w = 1, or psi = H along it, w = eps; trace(M_2 M_1) / 2 = cos(k_n period).
#
# Energy in the stability table. For the symmetric operator A of H, h(n+1) - 2 h(n) + h(n-1) = -A h(n), and
#     I = <h(n), h(n)> - <h(n+1), h(n-1)> = sum_m c_m^2 sin^2(omega_m dt)
# is constant in exact arithmetic (cos^2 x - cos(x + y) cos(x - y) = sin^2 y). It needs no inverse of Xi, weighs the
# fast modes most, which would grow first (omega dt < pi for all of them at a stable time step).
import math
from collections import defaultdict
from dataclasses import dataclass
from unittest import mock

import numpy as np

from _common import Report, argument_parser, peak_device_bytes, timed_repeats
from tools_profilers.time_profilers import runners

PERIOD = 1e-6                              # L and a [m]; everything scales with it
EPS = 12.0                                 # layers and spheres, in air
STAIRCASE, PRESENT, NEW = 'staircase', 'face smoothing (present)', 'interface tensors (new)'
METHODS = (STAIRCASE, PRESENT, NEW)

LAYER_FILL, LAYER_PHASE = 0.4, 0.1234      # share of the period with EPS; phase of its first face
THIN_CELLS = 4                             # cells along the axis on which the layers do not depend
FIELDS = ('E', 'H')                        # the field along that axis: the two polarisations

SPHERE_RADIUS = 0.35                       # of a
SPHERE_K = (0.35, 0.2, 0.1)                # Bloch vector [2 pi / a]: no symmetry, so no degenerate bands
SPHERE_SOLVED, SPHERE_CANDIDATES = 8, 6    # bands solved; those with the largest distance to their neighbours are run
REFERENCE_TOLERANCE = 1e-6                 # plane waves: at most 5e-7 of omega
REFERENCE_EPS_POINTS = 4                   # points per cell and axis of the averaged permittivity

N_PERIODS = 24                             # recorded, of the exact frequency
SAMPLES_PER_PERIOD = 16
BAND = 0.4                                 # searched: exact frequency x (1 -+ BAND)
WARM_UP_STEPS = 3                          # of zero fields: kernels compiled, step graphs captured

STEPS_PER_CALL = {'gpu': 200, 'cpu': 10}   # of one timed call
STABILITY_PARTS = 20                       # the energy is read after each
DRIFT_LIMIT = 0.05                         # an energy off by more counts as unstable (float32 drift: 1e-7 per step)
STABILITY_FACES = (('periodic', (0.0, 0.0, 0.0)), ('Bloch phase', SPHERE_K))
SEED = 5

# cells per axis. layers / sphere: grids of the convergence; positions: of the layers per grid; bands: of the sphere;
# reference: the two plane-wave grids; stability: (cells, steps)
SIZES = {
    ('gpu', False): {'layers': (16, 24, 32, 48, 64, 96), 'positions': 4, 'sphere': (16, 24, 32, 48, 64), 'bands': 3,
                     'reference': (64, 128), 'cost': (64, 128, 256), 'stability': (32, 100_000)},
    ('gpu', True): {'layers': (16, 24, 32), 'positions': 2, 'sphere': (12, 16, 24), 'bands': 2, 'reference': (32, 64),
                    'cost': (48, 96), 'stability': (24, 10_000)},
    ('cpu', False): {'layers': (16, 24, 32, 48), 'positions': 4, 'sphere': (12, 16, 24, 32), 'bands': 2,
                     'reference': (32, 64), 'cost': (24, 48, 96), 'stability': (16, 100_000)},
    ('cpu', True): {'layers': (12, 16, 24), 'positions': 2, 'sphere': (12, 16, 20), 'bands': 1, 'reference': (16, 32),
                    'cost': (16, 32), 'stability': (12, 5_000)}}

CONVERGENCE_COLUMNS = (
    ('problem', ''), ('field', ''), ('method', ''), ('cells_per_axis', ''), ('cells_per_wavelength', '', '.1f'),
    ('error', 'rms relative'), ('worst_error', 'relative'), ('order', '', '.2f'), ('yee_error', 'relative'),
    ('fit_error', 'relative'), ('reference_error', 'relative'), ('runs', ''), ('active_cells', ''), ('steps', ''),
    ('seconds', 's'))
ORDER_COLUMNS = (('problem', ''), ('field', ''), ('method', ''), ('fitted_order', '', '.2f'), ('cells_per_axis', ''),
                 ('error', 'rms relative'), ('staircase_by_error', 'x', '.3g'), ('present_by_error', 'x', '.3g'),
                 ('seconds', 's'))
STEP_COLUMNS = (
    ('cells_per_axis', ''), ('field_sets', ''), ('method', ''), ('per_step', 's', '.3e'), ('by_present', 'x', '.3f'),
    ('active_cells', ''), ('share_of_grid', '', '.2e'), ('faces_per_cell', '', '.3f'), ('estimated_faces', ''),
    ('launches', ''), ('update_bytes', 'bytes'), ('estimate', 'bytes'), ('bytes_error', 'estimate / used - 1', '+.3f'))
BUILD_COLUMNS = (
    ('cells_per_axis', ''), ('geometry_of', ''), ('interface_cells', ''), ('volume_error', 'relative'),
    ('normal_error', 'mean of n n^T'), ('geometry', 's'), ('geometry_peak', 'bytes'), ('rebuild', 's'),
    ('rebuild_peak', 'bytes'), ('added_peak', 'bytes'), ('added_estimate', 'bytes'))
STABILITY_COLUMNS = (
    ('faces', ''), ('method', ''), ('cells_per_axis', ''), ('steps', ''), ('energy_error', 'max relative'),
    ('energy_change', 'at the end', '+.2e'), ('peak_by_start', 'x', '.3g'), ('stable', ''), ('seconds', 's'),
    ('per_step', 's', '.3e'))


# ---- grids, structures, engines ----
def periodic_domain(shape, cell, bloch, backend):
    """Domain3D of cubic cells, periodic on every side; bloch = Bloch vector [2 pi / PERIOD]."""
    from open_sol.core.constants import FACES_3D
    from open_sol.core.domain3d import Domain3D
    from open_sol.physics.em3d.boundaries3d import BoundaryConfig3D
    config = BoundaryConfig3D(dict.fromkeys(FACES_3D, 'periodic'),
                              bloch_k=[2.0 * math.pi / PERIOD * value for value in bloch])
    domain = Domain3D.uniform(*(count * cell for count in shape), cell, boundary_config=config, backend=backend)
    if tuple(domain.grid.shape) != tuple(shape):
        raise RuntimeError(f'asked for {shape} cells, got {domain.grid.shape}')
    domain.materials.add_properties({'eps_r': 1.0, 'sigma_e': 0.0, 'mu_r': 1.0})
    return domain


def paint(domain, objects, eps):
    """Write eps into the cells whose centres lie in the GeometrySpecs, as a model build does; returns the resolved
    shapes."""
    from open_sol.model.geometry import rasterize_box, resolve_geometry
    from open_sol.model.spec import DomainSpec, ModelSpec
    xp, sizes = domain.xp, (domain.size_x, domain.size_y, domain.size_z)
    spec = ModelSpec(title='profiler: interface tensors', geometry=list(objects),
                     domain=DomainSpec(**{f'size_{axis}': size for axis, size in zip('xyz', sizes)}))
    shapes = resolve_geometry(spec, {})
    for name in shapes:
        window, mask = rasterize_box(name, shapes, *domain.host_centres(), xp)
        if mask.size:
            xp.copyto(domain.materials.eps_r[window], np.float32(eps), where=mask)
    return shapes


def interface_geometry(domain, shapes, cells=True):
    """InterfaceGeometry3D of the painted shapes; cells: with the interface cells."""
    from open_sol.model.subpixel_geometry import build_interface_geometry_3d
    return build_interface_geometry_3d(domain, shapes, [list(shapes)], cells=cells)


def make_engine(domain, geometry, method):
    """FDTDEngine3D of one of METHODS with its materials built, at the default time step."""
    from open_sol.physics.em3d.engine3d import FDTDEngine3D
    from open_sol.physics.em3d.subpixel_smoothing3d import SubpixelSmoothing3D
    engine = FDTDEngine3D(domain, domain.boundary_config)
    if method != STAIRCASE:
        engine.subpixel_smoothing = SubpixelSmoothing3D(geometry, engine.shape)
    if method == NEW:
        engine.set_interface_cells(geometry.kind('cells'), lambda: [])   # no source: no cell to leave out
    engine.rebuild_materials()
    if method == NEW and engine.interface_update is None:
        raise RuntimeError(f'no interface cell takes part: {engine.interface_averaging.summary()}')
    issue = engine.stability_issue([])
    if issue is not None:
        raise RuntimeError(issue)
    return engine


def field_sets(engine):
    """The real field set and, under a Bloch phase, the imaginary one."""
    return [engine.fields] if engine.fields.imag is None else [engine.fields, engine.fields.imag]


def advance(engine, steps):
    for _ in range(steps):
        engine.advance((), ())


# ---- frequency of a grid (header) ----
@dataclass(frozen=True)
class Run:
    """One frequency run: signed relative error of the frequency, consistency error of its fit, stepping seconds."""
    error: float
    fit_error: float
    frequency: float
    seconds: float
    steps: int


def frequency_run(engine, start, omega, backend) -> Run:
    """Run from E = 0, H = start (complex host (3, nx, ny, nz); a single field set takes its real part)."""
    from open_sol.core.backend import to_host
    from open_sol.core.resonance import harmonic_inversion
    xp = engine.xp
    sets = field_sets(engine)
    for fields in sets:
        for name in ('ex', 'ey', 'ez', 'hx', 'hy', 'hz'):
            getattr(fields, name).fill(0)
    advance(engine, WARM_UP_STEPS)
    pairs = []   # (live H array, start values)
    for fields, values in zip(sets, (start.real, start.imag)):
        for name, component in zip(('hx', 'hy', 'hz'), values):
            if component.any():
                weight = xp.asarray(component, dtype=np.float32)
                getattr(fields, name)[...] = weight
                pairs.append((getattr(fields, name), weight))
    frequency = omega / (2.0 * math.pi)
    period = 1.0 / (frequency * engine.dt)   # steps
    interval = max(1, int(period / SAMPLES_PER_PERIOD))
    n_samples = math.ceil(N_PERIODS * period / interval)
    signal = xp.empty(n_samples, dtype=np.float64)
    started = runners._clock(backend)
    for sample in range(n_samples):
        advance(engine, interval)
        signal[sample] = sum(xp.vdot(field, weight) for field, weight in pairs)
    seconds = runners._clock(backend) - started
    signal = to_host(signal)
    if not np.isfinite(signal).all():
        raise RuntimeError('the fields are not finite: the run is unstable')
    found = harmonic_inversion(signal, interval * engine.dt, (1.0 - BAND) * frequency, (1.0 + BAND) * frequency)
    if not found['frequency'].size:
        raise RuntimeError(f"no resonance near {frequency:.4g} Hz: {found['note']}")
    strongest = float(found['frequency'][0])   # ordered by amplitude
    return Run(strongest / frequency - 1.0, float(found['error'][0]), strongest, seconds, n_samples * interval)


def yee_omega(k, eps, cell, dt):
    """Angular frequency of a plane wave along a grid axis in a uniform medium on the Yee grid."""
    from open_sol.core.constants import C0
    return 2.0 / dt * math.asin(C0 * dt / math.sqrt(eps) * math.sin(0.5 * k * cell) / cell)


# ---- tilted layers ----
@dataclass(frozen=True)
class TiltedLayers:
    """Layers whose normal lies along (steps[0], steps[1]) in the plane normal to `axis` ('x' | 'y' | 'z'); plane axes
    in the order of a prism extruded along `axis`."""
    axis: str
    steps: tuple

    @property
    def name(self):
        first, second = ('xyz'[index] for index in self.plane)
        return f'layers {self.steps[0]}:{self.steps[1]} in {first}-{second}'

    @property
    def plane(self):
        return tuple(index for index in range(3) if 'xyz'[index] != self.axis)

    @property
    def length(self):
        return math.hypot(*self.steps)

    @property
    def layer_period(self):
        return PERIOD / self.length

    @property
    def wave(self):
        """(k_n, k_t): the wave vector 2 pi / PERIOD along the first plane axis, along n = steps / |steps| and along
        t = (-n_b, n_a)."""
        k = 2.0 * math.pi / PERIOD
        return k * self.steps[0] / self.length, -k * self.steps[1] / self.length

    def objects(self, phase):
        """GeometrySpecs of the layers of EPS: phase in [m + phase, m + phase + LAYER_FILL]."""
        from open_sol.model.spec import GeometrySpec
        normal = np.array(self.steps) / self.length
        tangent = np.array((-normal[1], normal[0]))
        reach = 2.0 * PERIOD        # along the layer: beyond the cell on both sides
        ends = {} if self.axis == 'z' else {'z0': -PERIOD, 'z1': 2.0 * PERIOD}   # x and y need them
        objects = []
        for number, first in enumerate(range(-1, sum(self.steps))):
            low, high = ((first + phase + shift) * self.layer_period for shift in (0.0, LAYER_FILL))
            corners = [tuple((u * normal + t * tangent).tolist())
                       for u, t in ((low, -reach), (high, -reach), (high, reach), (low, reach))]
            objects.append(GeometrySpec(f'layer{number}', 'polygon', {'points': corners, 'axis': self.axis, **ends}))
        return objects

    def shape(self, cells):
        return tuple(THIN_CELLS if 'xyz'[index] == self.axis else cells for index in range(3))

    def _layers(self, field):
        """((eps, weight, thickness) of both layers), weight = that of the continuous slope (header)."""
        return tuple((eps, eps if field == 'H' else 1.0, share * self.layer_period)
                     for eps, share in ((EPS, LAYER_FILL), (1.0, 1.0 - LAYER_FILL)))

    def omega(self, field):
        """Lowest angular frequency of the wave [rad/s]."""
        from scipy.optimize import brentq
        from open_sol.core.constants import C0
        k_n, k_t = self.wave
        layers = self._layers(field)

        def mismatch(omega):
            first, second = (layer_matrix(omega, k_t, eps, weight, thickness) for eps, weight, thickness in layers)
            return 0.5 * float(np.trace(second @ first)) - math.cos(k_n * self.layer_period)
        # below c k_t / sqrt(largest eps) both layers are evanescent: mismatch > 0, no band
        low, step = C0 * abs(k_t) / math.sqrt(EPS), 1e-3 * C0 / self.layer_period
        while mismatch(low + step) > 0.0:
            low += step
            if low > 10.0 * C0 / self.layer_period:
                raise RuntimeError(f'{self.name}: no band found')
        return brentq(mismatch, low, low + step, xtol=1.0, rtol=1e-14)   # [rad/s], of about 1e15

    def start(self, field, omega, phase, cells):
        """complex (3, nx, ny, nz) H of the mode at the Yee positions, largest value 1."""
        k_n, k_t = self.wave
        period, (first, second) = self.layer_period, self._layers(field)
        normal = np.array(self.steps) / self.length
        tangent = (-normal[1], normal[0])
        across_first = layer_matrix(omega, k_t, *first)
        total = layer_matrix(omega, k_t, *second) @ across_first
        bloch = np.exp(-1j * k_n * period)
        entry = np.array((total[0, 1], bloch - total[0, 0]))       # (psi, psi' / w) at the start of the first layer
        behind = across_first @ entry
        centre, upper = (np.arange(cells) + 0.5) * (PERIOD / cells), (np.arange(cells) + 1.0) * (PERIOD / cells)

        def wave(a, b):
            """(psi, d psi / da, d psi / db) on the grid a x b."""
            a, b = a[:, None], b[None, :]
            depth = (normal[0] * a + normal[1] * b) / period - phase
            number = np.floor(depth)
            depth = (depth - number) * period
            inside = depth < first[2]
            psi, slope = np.empty(depth.shape, dtype=np.complex128), np.empty(depth.shape, dtype=np.complex128)
            for rows, layer, vector, origin in ((inside, first, entry, 0.0), (~inside, second, behind, first[2])):
                matrix = layer_matrix(omega, k_t, layer[0], layer[1], depth[rows] - origin)
                psi[rows] = matrix[0, 0] * vector[0] + matrix[0, 1] * vector[1]
                slope[rows] = layer[1] * (matrix[1, 0] * vector[0] + matrix[1, 1] * vector[1])
            factor = bloch ** number * np.exp(-1j * k_t * (tangent[0] * a + tangent[1] * b))
            return (psi * factor, *((normal[axis] * slope - 1j * k_t * tangent[axis] * psi) * factor
                                    for axis in (0, 1)))
        first_axis, second_axis = self.plane
        along = 3 - first_axis - second_axis
        # H_i sits at the centre of its cell along i and at the hi faces along the other two axes
        if field == 'H':
            parts = {along: wave(upper, upper)[0]}
        else:   # curl (E along the axis), up to a common factor: (d E / db, -d E / da)
            parts = {first_axis: wave(centre, upper)[2], second_axis: -wave(upper, centre)[1]}
        values = np.zeros((3, *self.shape(cells)), dtype=np.complex128)
        for component, plane_values in parts.items():
            values[component] = np.expand_dims(plane_values, along)
        return values / np.abs(values).max()


def layer_matrix(omega, k_t, eps, weight, thickness):
    """(2, 2, ...) real matrix that carries (psi, psi' / weight) over `thickness` [m] (a number or an array) of eps."""
    from open_sol.core.constants import C0
    square = eps * (omega / C0) ** 2 - k_t ** 2
    q = np.sqrt(complex(square))
    cosine = np.cos(q * thickness).real
    sine = (thickness * np.sinc(q * thickness / math.pi)).real   # sin(q d) / q, also at q = 0
    return np.array([[cosine, weight * sine], [-square * sine / weight, cosine]])


LAYERS = (TiltedLayers('z', (1, 2)), TiltedLayers('x', (1, 3)))


# ---- lattice of spheres ----
def sphere_domain(cells, bloch, backend):
    """(Domain3D of one period with its sphere painted, resolved shapes)."""
    from open_sol.model.spec import GeometrySpec
    domain = periodic_domain((cells,) * 3, PERIOD / cells, bloch, backend)
    centre = {f'c{axis}': 0.5 * PERIOD for axis in 'xyz'}
    return domain, paint(domain, [GeometrySpec('sphere', 'sphere', {**centre, 'r': SPHERE_RADIUS * PERIOD})], EPS)


@dataclass(frozen=True, eq=False)
class SphereModes:
    """Chosen bands (numbers from 1) of the lattice: extrapolated omega, its distance to the finer grid, and curl H of
    the modes at the cell centres of the coarser grid, (bands, 3, n, n, n) without the factor exp(-j k . r)."""
    bands: tuple
    omega: np.ndarray
    uncertainty: float
    curl: np.ndarray

    def start(self, index, cells):
        """complex (3, nx, ny, nz) H of a mode at the Yee positions, largest value 1. curl H = sum_G F_G exp(-j q . r)
        with F_G = -j q x h_G and q . h_G = 0 gives h_G = q x F_G / (j q^2); the common 1 / j is left out."""
        curl = self.curl[index]
        n = curl.shape[-1]
        orders = np.rint(np.fft.fftfreq(n) * n)
        waves = [2.0 * math.pi / PERIOD * (k + orders) for k in SPHERE_K]
        qx, qy, qz = np.meshgrid(*waves, indexing='ij')
        fx, fy, fz = np.fft.ifftn(curl, axes=(1, 2, 3))   # values = forward FFT of the coefficients
        square = qx ** 2 + qy ** 2 + qz ** 2              # > 0: k is no reciprocal vector
        centre, upper = (np.arange(cells) + 0.5) / cells, (np.arange(cells) + 1.0) / cells
        values = []
        for component, amplitudes in enumerate((qy * fz - qz * fy, qz * fx - qx * fz, qx * fy - qy * fx)):
            part = amplitudes / square
            for axis, wave in enumerate(waves):
                points = PERIOD * ((centre if axis == component else upper) - 0.5 / n)   # from the centre of cell 0
                part = np.moveaxis(np.tensordot(np.exp(-1j * points[:, None] * wave), part, axes=(1, axis)), 0, axis)
            values.append(part)
        values = np.stack(values)
        return values / np.abs(values).max()


def sphere_modes(sizes, n_modes, backend) -> SphereModes:
    """The n_modes best separated bands from plane waves on two grids, extrapolated at second order."""
    from open_sol.core.backend import to_host
    from open_sol.plane_wave import PhotonicCrystal, averaged_inverse_eps
    lattice = PERIOD * np.eye(3)

    def eps(x, y, z):
        square = sum(np.square(values / PERIOD - 0.5) for values in (x, y, z))
        return np.where(square < SPHERE_RADIUS ** 2, EPS, 1.0)
    crystals, results = [], []
    for index, cells in enumerate(sizes):
        print(f'reference of the sphere: plane waves on {cells} cells per axis', flush=True)
        crystal = PhotonicCrystal(lattice, averaged_inverse_eps(lattice, (cells,) * 3, eps, REFERENCE_EPS_POINTS))
        result = crystal.bands([SPHERE_K], SPHERE_SOLVED, backend=backend, tolerance=REFERENCE_TOLERANCE,
                               keep_vectors=index == 0)
        if not result.converged.all():
            raise RuntimeError(f'the plane-wave reference did not converge: {result.warnings}')
        crystals.append(crystal)
        results.append(result)
    coarse, fine = (result.omega[0] for result in results)
    exact = fine + (fine - coarse) / ((sizes[1] / sizes[0]) ** 2 - 1.0)
    distance = np.minimum(np.diff(exact, prepend=0.0)[:SPHERE_CANDIDATES], np.diff(exact)[:SPHERE_CANDIDATES])
    chosen = np.sort(np.argsort(-distance / exact[:SPHERE_CANDIDATES])[:n_modes])
    curl = to_host(crystals[0].curl_fields(SPHERE_K, results[0].vectors[0][chosen], backend=backend))
    uncertainty = float(np.max(np.abs(fine[chosen] / exact[chosen] - 1.0)))
    return SphereModes(tuple(int(band) + 1 for band in chosen), exact[chosen], uncertainty, curl)


# ---- table 1: convergence ----
class Convergence:
    """Open convergence report; points[problem, field, method] = [(cells per axis, rms error, seconds)] of its rows."""

    def __init__(self, options):
        self.report = Report('interface_tensor_convergence', CONVERGENCE_COLUMNS, options)
        self.points = defaultdict(list)

    def add(self, problem, field, method, cells, runs, omega, eps, dt, active_cells=None, fit_error=None,
            reference_error=None):
        """Row of the Runs of one method on one grid; omega = mean exact frequency, eps = the largest permittivity."""
        from open_sol.core.constants import C0
        cell, wave_number = PERIOD / cells, math.sqrt(eps) * omega / C0
        errors = np.array([run.error for run in runs])
        error, seconds = float(np.sqrt(np.mean(errors ** 2))), float(np.mean([run.seconds for run in runs]))
        points = self.points[problem, field, method]
        order = None
        if points and error > 0.0:
            order = math.log(points[-1][1] / error) / math.log(cells / points[-1][0])
        points.append((cells, error, seconds))
        self.report.add({
            'problem': problem, 'field': field, 'method': method, 'cells_per_axis': cells,
            'cells_per_wavelength': 2.0 * math.pi / (wave_number * cell), 'error': error,
            'worst_error': float(np.abs(errors).max()), 'order': order,
            'yee_error': abs(yee_omega(wave_number, eps, cell, dt) / omega - 1.0),
            'fit_error': max(run.fit_error for run in runs) if fit_error is None else fit_error,
            'reference_error': reference_error, 'runs': len(runs), 'active_cells': active_cells,
            'steps': round(float(np.mean([run.steps for run in runs]))), 'seconds': seconds})


def uniform_rows(table, sizes, backend):
    """A plane wave along x in the mean permittivity of the layers, its H along z."""
    from open_sol.core.constants import C0
    eps, k = LAYER_FILL * EPS + (1.0 - LAYER_FILL), 2.0 * math.pi / PERIOD
    omega = C0 * k / math.sqrt(eps)
    for cells in sizes:
        domain = periodic_domain((cells, THIN_CELLS, THIN_CELLS), PERIOD / cells, (0.0, 0.0, 0.0), backend)
        domain.materials.eps_r[...] = np.float32(eps)
        start = np.zeros((3, *domain.grid.shape), dtype=np.complex128)
        start[2] = np.exp(-2j * math.pi * (np.arange(cells) + 1.0) / cells)[:, None, None]
        engine = make_engine(domain, None, STAIRCASE)
        run = frequency_run(engine, start, omega, backend)
        on_grid = yee_omega(k, eps, PERIOD / cells, engine.dt) / (2.0 * math.pi)
        table.add('uniform', 'either', 'no interface', cells, [run], omega, eps, engine.dt,
                  fit_error=abs(run.frequency / on_grid - 1.0))


def layer_rows(table, layers, sizes, n_positions, backend):
    omega = {field: layers.omega(field) for field in FIELDS}
    for cells in sizes:
        runs, active = defaultdict(list), []
        for position in range(n_positions):
            phase = LAYER_PHASE + position / (n_positions * cells)   # header: an even part of the shift 1 / N
            domain = periodic_domain(layers.shape(cells), PERIOD / cells, (0.0, 0.0, 0.0), backend)
            geometry = interface_geometry(domain, paint(domain, layers.objects(phase), EPS))
            starts = {field: layers.start(field, omega[field], phase, cells) for field in FIELDS}
            for method in METHODS:
                engine = make_engine(domain, geometry, method)
                for field in FIELDS:
                    runs[field, method].append(frequency_run(engine, starts[field], omega[field], backend))
            active.append(engine.interface_averaging.n_active)   # of NEW, the last method
        for field in FIELDS:
            for method in METHODS:
                table.add(layers.name, f'{field} along {layers.axis}', method, cells, runs[field, method],
                          omega[field], EPS, engine.dt, round(np.mean(active)) if method == NEW else None)


def sphere_rows(table, sizes, modes, backend):
    field = f"band{'s' if len(modes.bands) > 1 else ''} {', '.join(map(str, modes.bands))}"
    for cells in sizes:
        domain, shapes = sphere_domain(cells, SPHERE_K, backend)
        geometry = interface_geometry(domain, shapes)
        starts = [modes.start(index, cells) for index in range(len(modes.bands))]
        for method in METHODS:
            engine = make_engine(domain, geometry, method)
            runs = [frequency_run(engine, start, omega, backend) for start, omega in zip(starts, modes.omega)]
            table.add('sphere', field, method, cells, runs, float(np.mean(modes.omega)), EPS, engine.dt,
                      engine.interface_averaging.n_active if method == NEW else None,
                      reference_error=modes.uncertainty)


def convergence_table(sizes, options):
    """The convergence report; returns its points."""
    table = Convergence(options)
    modes = sphere_modes(sizes['reference'], sizes['bands'], options.backend)
    uniform_rows(table, sizes['layers'], options.backend)
    for layers in LAYERS:
        layer_rows(table, layers, sizes['layers'], sizes['positions'], options.backend)
    sphere_rows(table, sizes['sphere'], modes, options.backend)
    report = table.report
    report.note('error: resonance frequency against the reference, rms over the runs (positions of the layers relative '
                'to the grid, bands of the sphere). order: p of error ~ cells^-p from this row and the grid before.')
    report.note('yee_error: dispersion error of a plane wave of this frequency along a grid axis in the densest medium '
                'alone, a scale for what the Yee grid adds in every method; not subtracted. The uniform rows hold '
                'nothing else. cells_per_wavelength is also that of the densest medium.')
    report.note('fit_error: relative frequency difference of the two pencil sizes of the harmonic inversion; in the '
                'uniform rows the frequency of the run against the closed-form dispersion of the grid, that is all '
                'that the evaluation and float32 add. An error near it says nothing.')
    report.note('H along the axis of the layers: E crosses the interfaces obliquely, the case of the tensors. E along '
                'the axis: E stays parallel to them. For layers in x-y the face average is then complete already, and '
                'the tensors must give the same error up to the sampling of the fills. In y-z the present rule for '
                'faces knows only interfaces upright or level within a layer of cells, so there both fields can gain.')
    report.note(f"Reference of the sphere: plane waves on {sizes['reference'][0]} and {sizes['reference'][1]} cells per "
                'axis, extrapolated at second order; reference_error: distance of the extrapolation to the finer grid, '
                'an upper figure of its own error.')
    report.note(f'seconds: stepping of one run ({N_PERIODS} periods, with the projection every few steps), measured '
                'once after a warm-up; the build of geometry and engine is in the build table.')
    report.finish()
    return table.points


def fitted_order(points):
    """p of error ~ cells^-p, least squares over all grids; None with fewer than two."""
    cells, errors = np.array([(cells, error) for cells, error, _ in points]).T
    if len(cells) < 2 or not np.all(errors > 0.0):
        return None
    return -float(np.polyfit(np.log(cells), np.log(errors), 1)[0])


def order_table(points, options):
    report = Report('interface_tensor_order', ORDER_COLUMNS, options)
    for (problem, field, method), rows in points.items():
        cells, error, seconds = rows[-1]

        def gain(other):
            others = points.get((problem, field, other))
            return None if others is None or not error > 0.0 else others[-1][1] / error
        report.add({'problem': problem, 'field': field, 'method': method, 'fitted_order': fitted_order(rows),
                    'cells_per_axis': cells, 'error': error, 'staircase_by_error': gain(STAIRCASE),
                    'present_by_error': gain(PRESENT), 'seconds': seconds})
    report.note('fitted_order: over all grids of the convergence table; the other columns at the finest one. '
                'staircase_by_error, present_by_error: error of that method / error of this row (above 1: this row is '
                'better).')
    report.finish()


# ---- table 2: cost ----
def random_start(engine):
    """Random H, E = 0: every mode of the grid takes part."""
    rng = np.random.default_rng(SEED)
    for fields in field_sets(engine):
        for name in ('hx', 'hy', 'hz'):
            getattr(fields, name)[...] = engine.xp.asarray(rng.standard_normal(engine.shape, dtype=np.float32))


def counted_launches(engine):
    """Kernel launches of the interface update in one step. The rebuild makes a new update, so that the step after it
    launches one by one (the step graphs replay without a Python call)."""
    from open_sol.physics.em3d import interface_tensor3d as module
    engine.rebuild_materials()
    names = ('interface_curl_3d', 'interface_increment_3d', 'interface_spread_3d')
    patches = [mock.patch.object(module, name, wraps=getattr(module, name)) for name in names]
    counters = [patch.start() for patch in patches]
    try:
        engine.advance((), ())
        return sum(counter.call_count for counter in counters)
    finally:
        for patch in patches:
            patch.stop()


def update_bytes(update):
    """Bytes of the arrays an InterfaceTensorUpdate3D keeps."""
    return sum(array.nbytes for array in (update.face, update.face_cells, update.weights, update.cell_faces,
                                          update.shear, *(array for pair in update.scratch for array in pair)))


def step_table(sizes, options):
    from open_sol.physics.em3d.interface_tensor3d import (FACES_PER_CELL, INTERFACE_LAUNCHES, interface_tensor_bytes)
    report = Report('interface_tensor_step_cost', STEP_COLUMNS, options)
    steps = STEPS_PER_CALL[options.backend]
    for cells, bloch in (*((cells, (0.0, 0.0, 0.0)) for cells in sizes), (sizes[0], SPHERE_K)):
        domain, shapes = sphere_domain(cells, bloch, options.backend)
        geometry = interface_geometry(domain, shapes)
        present_seconds = None
        for method in (PRESENT, NEW, STAIRCASE):   # the present one first: the others are set against it
            engine = make_engine(domain, geometry, method)
            random_start(engine)
            n_sets = len(field_sets(engine))
            row = dict.fromkeys(('active_cells', 'share_of_grid', 'faces_per_cell', 'estimated_faces', 'launches',
                                 'update_bytes', 'estimate', 'bytes_error'))
            if method == NEW:
                launches, update = counted_launches(engine), engine.interface_update
                used, estimate = update_bytes(update), interface_tensor_bytes(update.n_cells, n_sets)
                row.update(active_cells=update.n_cells, share_of_grid=update.n_cells / cells ** 3,
                           faces_per_cell=update.n_faces / update.n_cells, estimated_faces=FACES_PER_CELL,
                           launches=launches, update_bytes=used, estimate=estimate, bytes_error=estimate / used - 1.0)
            timing = timed_repeats(lambda: advance(engine, steps), options.repeat, options.backend)
            per_step = timing.seconds / steps
            if present_seconds is None:
                present_seconds = per_step
            report.add({'cells_per_axis': cells, 'field_sets': n_sets, 'method': method, 'per_step': per_step,
                        'by_present': per_step / present_seconds, **row})
    report.note(f'per_step: a timed call makes {steps} steps without sources and monitors. Two field sets: a Bloch '
                'phase.')
    report.note(f'launches: counted in one step; {INTERFACE_LAUNCHES} per field set are expected. update_bytes: the '
                'lists and scratch arrays of the update; estimate: interface_tensor_bytes at the counted active cells, '
                f'so bytes_error shows only what {FACES_PER_CELL} faces per cell miss.')
    report.finish()


def geometry_errors(domain, cells):
    """(relative error of the volume of the sphere, mean over the cells of the largest entry of |n n^T - r r^T|, r = the
    direction from the centre) of InterfaceCells3D; None: (error of the painted cells, None)."""
    from open_sol.core.backend import to_host
    inside = to_host(domain.materials.eps_r).ravel() > 1.0
    share, normal_error = inside.astype(np.float64), None
    if cells is not None:
        location, cell_a, fill, normal = (to_host(getattr(cells, name))
                                          for name in ('location', 'cell_a', 'fill', 'normal'))
        share[location] = np.where(inside[cell_a], fill, 1.0 - fill)
        rows = np.unravel_index(location, domain.grid.shape)
        radial = np.stack([centres[row] for centres, row in zip(domain.cell_centers(), rows)], axis=1) - 0.5 * PERIOD
        radial /= np.linalg.norm(radial, axis=1)[:, None]
        normal = normal.astype(np.float64)
        difference = normal[:, :, None] * normal[:, None, :] - radial[:, :, None] * radial[:, None, :]
        normal_error = float(np.abs(difference).max(axis=(1, 2)).mean())
    exact = 4.0 / 3.0 * math.pi * SPHERE_RADIUS ** 3 * inside.size     # in cells
    return abs(float(share.sum()) / exact - 1.0), normal_error


def build_table(sizes, options):
    from open_sol.physics.em3d.interface_tensor3d import interface_tensor_build_bytes
    report = Report('interface_tensor_build_cost', BUILD_COLUMNS, options)
    backend = options.backend
    for cells in sizes:
        domain, shapes = sphere_domain(cells, (0.0, 0.0, 0.0), backend)
        present_peak = None
        for label, with_cells, method in (('faces (present)', False, PRESENT), ('faces and cells (new)', True, NEW)):
            def build():
                return interface_geometry(domain, shapes, with_cells)
            timing = timed_repeats(build, 1, backend)   # seconds on a fine grid: one warm call
            geometry = timing.result                    # the peaks below count from the arrays alive before the call
            interface_cells = geometry.kind('cells') if with_cells else None
            volume_error, normal_error = geometry_errors(domain, interface_cells)
            n_cells = interface_cells.size if with_cells else None
            engine = make_engine(domain, geometry, method)
            geometry_peak = peak_device_bytes(build, backend)
            rebuild = timed_repeats(engine.rebuild_materials, options.repeat, backend)
            peak = peak_device_bytes(engine.rebuild_materials, backend)
            if not with_cells:
                present_peak = peak
            report.add({
                'cells_per_axis': cells, 'geometry_of': label, 'interface_cells': n_cells,
                'volume_error': volume_error, 'normal_error': normal_error, 'geometry': timing.seconds,
                'geometry_peak': geometry_peak, 'rebuild': rebuild.seconds, 'rebuild_peak': peak,
                'added_peak': peak - present_peak if with_cells and peak is not None else None,
                'added_estimate': interface_tensor_build_bytes(n_cells, cells ** 2) if with_cells else None})
    report.note('volume_error: volume of the sphere; without cells that of the painted cells (staircase), with them '
                'from their fills. normal_error: the normals of the cells against the radial direction.')
    report.note('geometry: build_interface_geometry_3d, one warm call. rebuild: rebuild_materials of the engine, '
                'repeated on a built one: index, face average and, in the second row, the choice of the active cells '
                'and their lists.')
    report.note('added_peak: rebuild peak above that of the first row, whose own temporaries can hide part of it. '
                'added_estimate: interface_tensor_build_bytes.')
    report.finish()


# ---- table 3: stability ----
def leapfrog_invariant(engine):
    """(I of the header, largest |H|), advancing two steps."""
    xp = engine.xp
    arrays = [getattr(fields, name) for fields in field_sets(engine) for name in ('hx', 'hy', 'hz')]
    before = [array.astype(np.float64) for array in arrays]
    engine.advance((), ())
    middle = [array.astype(np.float64) for array in arrays]
    engine.advance((), ())
    value = sum(float(xp.sum(now * now) - xp.sum(old * array)) for old, now, array in zip(before, middle, arrays))
    return value, max(float(xp.abs(array).max()) for array in arrays)


def stability_table(cells, steps, options):
    report = Report('interface_tensor_stability', STABILITY_COLUMNS, options)
    per_part = steps // STABILITY_PARTS
    for faces, bloch in STABILITY_FACES:
        domain, shapes = sphere_domain(cells, bloch, options.backend)
        geometry = interface_geometry(domain, shapes)
        for method in METHODS:
            engine = make_engine(domain, geometry, method)
            advance(engine, WARM_UP_STEPS)
            random_start(engine)
            first, first_peak = leapfrog_invariant(engine)
            seconds, changes, peaks = 0.0, [], []
            for _ in range(STABILITY_PARTS):
                started = runners._clock(options.backend)
                advance(engine, per_part)
                seconds += runners._clock(options.backend) - started
                value, peak = leapfrog_invariant(engine)
                changes.append(value / first - 1.0)
                peaks.append(peak / first_peak)
                if not (math.isfinite(value) and math.isfinite(peak)):
                    changes[-1] = peaks[-1] = math.inf
                    break
            done = len(changes) * per_part
            worst = max(abs(change) for change in changes)
            report.add({'faces': faces, 'method': method, 'cells_per_axis': cells, 'steps': done,
                        'energy_error': worst, 'energy_change': changes[-1], 'peak_by_start': max(peaks),
                        'stable': 'yes' if worst <= DRIFT_LIMIT else 'NO', 'seconds': seconds,
                        'per_step': seconds / done})
    report.note(f'Sphere of eps {EPS:g} in air, random start field, default time step. energy: the leapfrog invariant '
                '<H(n), H(n)> - <H(n+1), H(n-1)>, constant without rounding when the update is symmetric and the time '
                f'step stable; read {STABILITY_PARTS} times.')
    report.note('Rounding in float32 may move it by up to about 1e-7 per step; growth beyond the staircase row at the '
                'same step count points at the method. A run that leaves the finite numbers stops there (inf).')
    report.finish()


def main(argv=None):
    options = argument_parser(__doc__).parse_args(argv)
    sizes = SIZES[options.backend, options.quick]
    points = convergence_table(sizes, options)
    order_table(points, options)
    step_table(sizes['cost'], options)
    build_table(sizes['cost'], options)
    stability_table(*sizes['stability'], options)


if __name__ == '__main__':
    main()
