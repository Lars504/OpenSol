"""Stack: the layered periodic structure of the RCWA (superstrate, uniform / patterned layers, substrate) with its
solve over wavelengths x incidence angles (-> RCWAResult) and the field reconstruction at points (-> dict of E, H).

Geometry: layers stack along +z from z = 0 (top of the first layer) to z = total thickness; light comes from the
superstrate (z < 0, lossless) and travels towards +z; the substrate fills z > total thickness. The lattice is
rectangular: period Px (1D grating, pattern along x, uniform along y) or (Px, Py). Incidence direction k = k0 n_sup
(sin theta cos phi, sin theta sin phi, cos theta); s = (-sin phi, cos phi, 0), p = (cos theta cos phi, cos theta sin
phi, -sin theta). Package convention exp(+j omega t) at the API (permittivities lossy Im < 0, returned amplitudes and
fields); the solver works in the complex-conjugate exp(-i omega t) convention (`media.internal_permittivity`).

Speed: wavelengths run on worker threads (`Stack.solve(workers=)`, `workers`); each one solves its angles in batches
(stacked numpy eig / solve, batch size from `BATCH_BYTES`). Every medium is evaluated once per wavelength, in the
calling thread, before the loop. A patterned layer's convolution matrices are built once per wavelength and reused
over every angle, and only once when none of its media depends on the wavelength; a Layer object appended several
times (`Stack.append`) is eigensolved once per batch; uniform layers and the half spaces need no eigensolve."""
import math
from dataclasses import dataclass

import numpy as np

from ..core.constants import ETA0
from . import fourier, smatrix
from .media import Medium, as_medium, internal_permittivity
from .results import RCWAResult, jones_vector
from .shapes import Bar, bar_fraction, shape_fraction
from .workers import run_in_order, worker_count

BATCH_BYTES = 2 ** 29             # dense complex matrices of one angle batch (about 24 of 2 nh x 2 nh alive at once)
_MATRICES_PER_ANGLE = 24
DEFAULT_RESOLUTION_1D = 1024      # raster cells of a shape-built 1D layer
DEFAULT_RESOLUTION_2D = (256, 256)
DEFAULT_SUPERSAMPLE = 8           # sub-points per cell and axis for circles, polygons and rotated rectangles
_LOSSLESS_TOLERANCE = 1e-12       # |Im eps| / |eps| of the superstrate
_NORMAL_ORDER = 1e-12             # |k_par| / k0 below which an order's s vector is the incident one
# False: constant layers are transformed again at every wavelength (the profiler's reference; same bits either way)
_REUSE_CONSTANT_LAYERS = True


@dataclass(frozen=True, eq=False)
class Layer:
    """One layer: thickness [m], background Medium, paints ((cell fraction array, Medium), ...) applied in order over
    the background (eps <- eps + f (eps_shape - eps)), or a constant complex raster `values`; neither = uniform."""
    thickness: float
    background: object
    paints: tuple = ()
    values: object = None

    @property
    def uniform(self) -> bool:
        return self.values is None and not self.paints

    @property
    def media(self) -> tuple:
        """The Media `raster` (or a uniform layer) reads, in reading order; none with a raster of `values`."""
        return () if self.values is not None else (self.background, *(medium for _, medium in self.paints))

    def raster(self, wavelength, permittivity=Medium.permittivity):
        """Package-convention permittivity raster at `wavelength` [m], None for a uniform layer. permittivity(medium,
        wavelength): where the values come from."""
        if self.values is not None:
            return self.values
        if not self.paints:
            return None
        eps = np.full(self.paints[0][0].shape, permittivity(self.background, wavelength), dtype=np.complex128)
        for fraction, medium in self.paints:
            eps += fraction * (permittivity(medium, wavelength) - eps)
        return eps


class Stack:
    """Layered periodic structure: `period` Px [m] (1D grating along x) or (Px, Py) [m] (2D, rectangular lattice);
    superstrate (lossless) and substrate media are specs of `media.as_medium` (number, library name, Medium,
    callable of the wavelength)."""

    def __init__(self, period, superstrate=1.0, substrate=1.0):
        periods = tuple(float(value) for value in np.atleast_1d(np.asarray(period, dtype=np.float64)))
        if len(periods) not in (1, 2) or not all(math.isfinite(value) and value > 0.0 for value in periods):
            raise ValueError(f'period must be Px or (Px, Py) > 0 [m], got {period!r}')
        self.periods = periods
        self.dimensions = len(periods)
        self.superstrate = as_medium(superstrate)
        self.substrate = as_medium(substrate)
        self.layers = []

    @property
    def thickness(self) -> float:
        """Total thickness [m] of the layers."""
        return float(sum(layer.thickness for layer in self.layers))

    # ---- building ----
    def add_layer(self, thickness, material) -> Layer:
        """Append a uniform layer of `material`."""
        return self.append(Layer(_thickness(thickness), as_medium(material)))

    def add_pattern(self, thickness, background, shapes=(), resolution=None, supersample=DEFAULT_SUPERSAMPLE) -> Layer:
        """Append a patterned layer: `background` medium with `shapes` painted in order (Bar for a 1D stack;
        Rectangle, Circle, Polygon for 2D), rasterised on `resolution` cells (nx or (nx, ny)) with sub-cell area
        averaging. Without shapes the layer is uniform."""
        if self.dimensions == 1:
            if resolution is not None and np.size(resolution) != 1:
                raise ValueError(f'a 1D stack takes one resolution, got {resolution!r}')
            cells = int(DEFAULT_RESOLUTION_1D if resolution is None else np.ravel(resolution)[0])
            smallest = cells
        else:
            cells = tuple(int(value) for value in (DEFAULT_RESOLUTION_2D if resolution is None else resolution))
            if len(cells) != 2:
                raise ValueError(f'a 2D stack takes resolution (nx, ny), got {resolution!r}')
            smallest = min(cells)
        if smallest < 1:
            raise ValueError(f'resolution must be >= 1 cell, got {resolution!r}')
        paints = []
        for shape in shapes:
            if self.dimensions == 1:
                if not isinstance(shape, Bar):
                    raise TypeError(f'1D stacks take Bar shapes, got {type(shape).__name__}')
                fraction = bar_fraction(shape, self.periods[0], cells)
            else:
                if isinstance(shape, Bar):
                    raise TypeError('Bar is a 1D shape: use Rectangle in a 2D stack')
                fraction = shape_fraction(shape, self.periods, cells, supersample)
            fraction.setflags(write=False)
            paints.append((fraction, as_medium(shape.material)))
        return self.append(Layer(_thickness(thickness), as_medium(background), tuple(paints)))

    def add_raster(self, thickness, values, materials=None) -> Layer:
        """Append a layer given as a raster ((nx,) for 1D, (nx, ny) for 2D): complex permittivities (package
        convention, the same at every wavelength) or, with `materials`, integer indices into that list of medium
        specs (index 0 = the background)."""
        values = np.asarray(values)
        if values.ndim != self.dimensions or min(values.shape) < 1:
            raise ValueError(f'a {self.dimensions}D stack takes a {self.dimensions}D raster, got shape {values.shape}')
        if materials is None:
            raster = np.array(values, dtype=np.complex128)
            if not np.all(np.isfinite(raster)):
                raise ValueError('raster permittivities must be finite')
            raster.setflags(write=False)
            return self.append(Layer(_thickness(thickness), None, values=raster))
        media = [as_medium(spec) for spec in materials]
        if not media:
            raise ValueError('materials must list at least one medium')
        if not np.issubdtype(values.dtype, np.integer) or values.min() < 0 or values.max() >= len(media):
            raise ValueError(f'raster indices must be integers in 0..{len(media) - 1}')
        paints = []
        for index in range(1, len(media)):
            fraction = (values == index).astype(np.float64)
            if fraction.any():
                fraction.setflags(write=False)
                paints.append((fraction, media[index]))
        return self.append(Layer(_thickness(thickness), media[0], tuple(paints)))

    def append(self, layer) -> Layer:
        """Append a Layer (an existing one again repeats it; its modes are then solved once per angle batch)."""
        if not isinstance(layer, Layer):
            raise TypeError(f'append takes a Layer, got {type(layer).__name__}')
        if layer.values is not None and np.ndim(layer.values) != self.dimensions:
            raise ValueError(f'a {np.ndim(layer.values)}D raster layer does not fit a {self.dimensions}D stack')
        if layer.paints and layer.paints[0][0].ndim != self.dimensions:
            raise ValueError(f'a {layer.paints[0][0].ndim}D patterned layer does not fit a {self.dimensions}D stack')
        self.layers.append(layer)
        return layer

    # ---- solving ----
    def solve(self, wavelengths, theta_deg=0.0, phi_deg=0.0, harmonics=21, truncation='circular',
              factorization='li', workers=None) -> RCWAResult:
        """Diffraction of a plane wave from the superstrate for every wavelength [m] x angle pair (theta_deg, phi_deg
        broadcast together; theta in [0, 90) from the normal, phi from x); both s and p inputs. harmonics: a count
        (`fourier.make_harmonics`: circular or rectangular truncation) or the maximum orders (M,) / (Mx, My);
        factorization 'li' (default) or 'laurent'.

        workers: threads that solve wavelengths side by side, with one BLAS thread each: None = automatic (the cores,
        one per wavelength at most; 1 where threads would not pay), an int = at most that many, 1 = one wavelength
        after the other on the BLAS threads as they are (e.g. inside a pool of your own). Their matrices together stay
        below `workers.PARALLEL_BYTES`. The results are equal to round-off, and bit for bit where the BLAS returns the
        same bits at one thread; an error is the one of the first failing wavelength either way."""
        wavelengths = _wavelengths(wavelengths)
        theta, phi = _angles(theta_deg, phi_deg)
        harm = fourier.make_harmonics(self.dimensions, self.periods, harmonics, truncation)
        if factorization not in fourier.FACTORIZATIONS:
            raise ValueError(f'factorization must be one of {fourier.FACTORIZATIONS}, got {factorization!r}')
        nw, na, nh = wavelengths.size, theta.size, harm.count
        batch = max(1, int(BATCH_BYTES // (_MATRICES_PER_ANGLE * 16 * (2 * nh) ** 2)))
        threads = worker_count(workers, nw, *self._wavelength_cost(nh, theta, phi, batch), matrix_size=2 * nh)
        shape = (nw, na, 2, 2, nh)
        e_r, h_r, e_t, h_t, amplitudes_r, amplitudes_t = (np.empty(shape, dtype=np.complex128) for _ in range(6))
        kx_all, ky_all = np.empty((nw, na, nh)), np.empty((nw, na, nh))
        kz_r_all, kz_t_all = np.empty((nw, na, nh), dtype=np.complex128), np.empty((nw, na, nh), dtype=np.complex128)
        incident_flux = np.empty((nw, na, 2))
        eps_superstrate, eps_substrate = np.empty(nw), np.empty(nw, dtype=np.complex128)
        table = _MediaTable(self, wavelengths)
        constant = self._constant_layers(table, harm, factorization) if nw > 1 and _REUSE_CONSTANT_LAYERS else {}

        def solve_wavelength(iw, abandoned):
            """Fill row iw of the output arrays (no other state is written: rows may be solved in any order)."""
            wavelength = wavelengths[iw]
            media = self._media(wavelength, harm, factorization, table.reader(iw), constant)
            eps_superstrate[iw] = media.eps_superstrate
            eps_substrate[iw] = np.conj(media.eps_substrate)
            k0 = 2.0 * math.pi / wavelength
            for start in range(0, na, batch):
                if abandoned():   # an earlier wavelength failed: these rows are never returned
                    return
                chunk = slice(start, min(na, start + batch))
                point = _solve_batch(self, media, harm, wavelength, theta[chunk], phi[chunk], keep_regions=False)
                e_r[iw, chunk], h_r[iw, chunk] = _per_order(point.e_r, nh), _per_order(-(point.sup.v @ point.e_r), nh)
                e_t[iw, chunk], h_t[iw, chunk] = _per_order(point.e_t, nh), _per_order(point.sub.v @ point.e_t, nh)
                incident_flux[iw, chunk] = _incident_flux(point.a, point.sup.v @ point.a, harm)
                kz_r, kz_t = point.sup.q[:, :nh], point.sub.q[:, :nh]
                amplitudes_r[iw, chunk] = _sp_amplitudes(e_r[iw, chunk], point.kx, point.ky, kz_r,
                                                         media.eps_superstrate, -1.0, phi[chunk])
                amplitudes_t[iw, chunk] = _sp_amplitudes(e_t[iw, chunk], point.kx, point.ky, kz_t,
                                                         media.eps_substrate, 1.0, phi[chunk])
                kx_all[iw, chunk], ky_all[iw, chunk] = point.kx * k0, point.ky * k0
                kz_r_all[iw, chunk], kz_t_all[iw, chunk] = np.conj(kz_r) * k0, np.conj(kz_t) * k0
        # a medium that raised ends the table, and solving its last wavelength raises that error (or an earlier one)
        run_in_order(solve_wavelength, len(table.rows), threads, automatic=workers is None)
        if len(table.rows) != nw:
            raise RuntimeError(f'only {len(table.rows)} of {nw} wavelengths have media values')
        # package convention: complex conjugates of the solver's amplitudes (efficiencies are unchanged)
        return RCWAResult(
            wavelengths=wavelengths, theta_deg=np.degrees(theta), phi_deg=np.degrees(phi),
            orders=np.stack((harm.m, harm.n), axis=1), kx=kx_all, ky=ky_all, kz_r=kz_r_all, kz_t=kz_t_all,
            eps_superstrate=eps_superstrate, eps_substrate=eps_substrate, e_r=np.conj(e_r), h_r=np.conj(h_r),
            e_t=np.conj(e_t), h_t=np.conj(h_t), amplitudes_r=np.conj(amplitudes_r),
            amplitudes_t=np.conj(amplitudes_t), incident_flux=incident_flux, factorization=factorization,
            thickness=self.thickness)

    def fields(self, wavelength, x, y, z, polarization='p', theta_deg=0.0, phi_deg=0.0, harmonics=21,
               truncation='circular', factorization='li') -> dict:
        """E [V/m] and H [A/m] of a unit incident field (Jones `polarization`: 's', 'p' or (a_s, a_p)) at points x, y,
        z [m] (broadcast together): {'Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz'} complex arrays of the broadcast shape
        (package convention). The superstrate holds incident + reflected waves; a point on an interface belongs to
        the medium below it. Cost: one Fourier sum per point and harmonic (x-z cuts group points by z)."""
        solution = self.point_solution(wavelength, theta_deg, phi_deg, harmonics, truncation, factorization)
        x, y, z = np.broadcast_arrays(*(np.asarray(value, dtype=np.float64) for value in (x, y, z)))
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(np.isfinite(z))):
            raise ValueError('field points must be finite')
        weights = np.conj(jones_vector(polarization))   # solver convention
        flat_x, flat_y, flat_z = x.ravel(), y.ravel(), z.ravel()
        values = np.empty((6, flat_z.size), dtype=np.complex128)
        heights, group = np.unique(flat_z, return_inverse=True)
        group = np.asarray(group).ravel()
        bounds = np.concatenate(([0.0], np.cumsum([layer.thickness for layer in self.layers])))
        k0 = solution.k0
        for index, height in enumerate(heights):
            members = np.flatnonzero(group == index)
            region = int(np.searchsorted(bounds, height, side='right'))
            local = height - (bounds[region - 1] if region >= 1 else 0.0)
            amplitudes = solution.harmonic_fields(region, local) @ weights            # (6, nh)
            phase = np.exp(1j * k0 * (np.outer(flat_x[members], solution.kx)
                                      + np.outer(flat_y[members], solution.ky)))
            values[:, members] = amplitudes @ phase.T
        values = np.conj(values)
        values[3:] /= ETA0
        return {name: values[i].reshape(x.shape) for i, name in enumerate(('Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz'))}

    def point_solution(self, wavelength, theta_deg=0.0, phi_deg=0.0, harmonics=21, truncation='circular',
                       factorization='li'):
        """PointSolution of one wavelength [m] and angle with every region's modes and amplitudes (for fields)."""
        if np.ndim(wavelength) != 0 or np.ndim(theta_deg) != 0 or np.ndim(phi_deg) != 0:
            raise ValueError('point_solution / fields take one wavelength and one incidence angle')
        wavelength = float(_wavelengths(wavelength)[0])
        theta, phi = _angles(theta_deg, phi_deg)
        harm = fourier.make_harmonics(self.dimensions, self.periods, harmonics, truncation)
        if factorization not in fourier.FACTORIZATIONS:
            raise ValueError(f'factorization must be one of {fourier.FACTORIZATIONS}, got {factorization!r}')
        media = self._media(wavelength, harm, factorization)
        return _solve_batch(self, media, harm, wavelength, theta, phi, keep_regions=True)

    def _wavelength_cost(self, nh, theta, phi, batch):
        """(bytes of the matrices alive at once, flops) of one wavelength. Counts of dense complex (2 nh)^2 matrices
        and n^3 flops (n = 2 nh, from the LAPACK operation counts; an estimate): per layer its interface and star
        products ~125 n^3, per distinct patterned layer P Q, V and two inverses ~32 n^3 and zgeev ~100 n^3 (planar:
        two eigenproblems of half the size, ~25 n^3)."""
        n = 2 * nh
        layers = len(self.layers)
        distinct = {id(layer): layer for layer in self.layers}.values()
        patterned = sum(not layer.uniform for layer in distinct)
        planar = self.dimensions == 1 and not np.any(np.sin(theta) * np.sin(phi))
        # outer regions 4, modes 4 per distinct layer, interfaces and partial products 4 each, temporaries ~15
        matrices = 19 + 4 * len(distinct) + 8 * layers
        flops = theta.size * float(n) ** 3 * (40 + 125 * layers + patterned * (32 + (25 if planar else 100)))
        return min(batch, theta.size) * matrices * 16 * n ** 2, flops

    def _constant_layers(self, table, harm, factorization):
        """{id(layer): _Attempt of its `_layer_medium`} of the patterned layers whose media have the same values at
        every wavelength: the convolution matrices depend on the raster and the orders only, never on k0."""
        constant = {}
        for number, layer in enumerate(self.layers, start=1):
            if layer.uniform or id(layer) in constant or not all(table.constant(medium) for medium in layer.media):
                continue
            constant[id(layer)] = _Attempt(_layer_medium, layer, f'layer {number}', None, harm, factorization,
                                           table.reader(0))
        return constant

    def _media(self, wavelength, harm, factorization, permittivity=Medium.permittivity, constant=None):
        """Per-wavelength media: superstrate eps (real), substrate eps and per distinct layer ('uniform', eps) or
        ('patterned', Convolution), all in the solver convention. permittivity(medium, wavelength): where the values
        come from; constant: the layers of `_constant_layers`."""
        eps_sup = permittivity(self.superstrate, wavelength)
        if not (eps_sup.real > 0.0 and abs(eps_sup.imag) <= _LOSSLESS_TOLERANCE * abs(eps_sup)):
            raise ValueError(f"superstrate '{self.superstrate.name}' must be lossless with eps > 0 (the incident "
                             f'wave is defined there), got {eps_sup:g} at {wavelength:g} m')
        eps_sub = complex(internal_permittivity(permittivity(self.substrate, wavelength),
                                                f"substrate '{self.substrate.name}'"))
        layers = {}
        for number, layer in enumerate(self.layers, start=1):
            if id(layer) in layers:
                continue
            if constant and id(layer) in constant:
                layers[id(layer)] = constant[id(layer)].result()
            else:
                layers[id(layer)] = _layer_medium(layer, f'layer {number}', wavelength, harm, factorization,
                                                  permittivity)
        return _Media(eps_superstrate=float(eps_sup.real), eps_substrate=eps_sub, layers=layers)


def _layer_medium(layer, what, wavelength, harm, factorization, permittivity):
    """('uniform', eps) or ('patterned', Convolution) of one layer at one wavelength (solver convention)."""
    raster = layer.raster(wavelength, permittivity)
    if raster is None:
        return 'uniform', complex(internal_permittivity(permittivity(layer.background, wavelength), what))
    raster = internal_permittivity(raster, what)
    if np.all(raster == raster.flat[0]):
        return 'uniform', complex(raster.flat[0])
    return 'patterned', fourier.convolution(raster, harm, factorization)


class _Attempt:
    """function(*args) run now, its exception kept: `result` returns the value or raises where the value is read, so
    work done ahead of the wavelength loop fails at the wavelength and in the order it would fail inside it."""

    def __init__(self, function, *args):
        self.value, self.error = None, None
        try:
            self.value = function(*args)
        except Exception as error:   # raised by result()
            self.error = error

    def result(self):
        if self.error is not None:
            raise self.error
        return self.value


class _MediaTable:
    """Permittivity of every medium of a stack per wavelength (`rows`: {Medium: _Attempt}), evaluated once each before
    the loop in the calling thread: a user's callable never runs on a worker thread nor in two at a time. The table
    ends with the first wavelength at which a medium raises; reading the media in the order of `Stack._media` raises
    that exception there."""

    def __init__(self, stack, wavelengths):
        media = list(dict.fromkeys((stack.superstrate, stack.substrate,
                                    *(medium for layer in stack.layers for medium in layer.media))))
        self.rows = []
        for wavelength in wavelengths:
            row = {}
            self.rows.append(row)
            for medium in media:
                row[medium] = _Attempt(medium.permittivity, wavelength)
                if row[medium].error is not None:
                    return

    def reader(self, index):
        """permittivity(medium, wavelength) of the stored row `index` (the wavelength argument is not read)."""
        row = self.rows[index]
        return lambda medium, wavelength: row[medium].result()

    def constant(self, medium) -> bool:
        """True when the medium has bitwise the same value in every row (and raised in none)."""
        if any(medium not in row or row[medium].error is not None for row in self.rows):
            return False
        values = np.array([row[medium].value for row in self.rows], dtype=np.complex128)
        bits = values.view(np.int64).reshape(-1, 2)
        return bool(np.all(bits == bits[0]))


@dataclass(frozen=True, eq=False)
class _Media:
    eps_superstrate: float
    eps_substrate: complex
    layers: dict


class PointSolution:
    """Modes, S matrices and amplitudes of a batch of incidences (solver convention): kx / ky normalised in-plane wave
    vectors, a (b, 2 nh, 2) incident tangential E of the s / p inputs, e_r / e_t reflected / transmitted tangential E;
    with keep_regions (one angle) also every region's modes and the layer amplitudes c+ / c- for `harmonic_fields`
    (kx / ky then without the batch axis)."""

    def __init__(self, k0, kx, ky, a, sup, sub, e_r, e_t, regions=None, thicknesses=None, amplitudes=None):
        self.k0, self.kx, self.ky, self.a = k0, kx, ky, a
        self.sup, self.sub, self.e_r, self.e_t = sup, sub, e_r, e_t
        self.regions, self.thicknesses, self.amplitudes = regions, thicknesses, amplitudes
        if regions is not None:
            self.kx, self.ky = kx[0], ky[0]

    def harmonic_fields(self, region, local_z):
        """(6, nh, 2) Fourier amplitudes of (E_x, E_y, E_z, H~_x, H~_y, H~_z) (solver convention, H~ = Z0 H) for the
        s / p inputs in region 0 (superstrate, local_z = z <= 0), 1..L (layer, local_z [m] from its top) or L + 1
        (substrate, local_z from the stack bottom)."""
        if self.regions is None:
            raise ValueError('harmonic_fields needs a point_solution')
        modes = self.regions[region]
        k0, nh = self.k0, self.kx.size
        q = modes.q[0]
        if region == 0:
            incident = np.zeros_like(self.a[0])
            rows = np.flatnonzero(np.any(self.a[0] != 0.0, axis=1))   # only the zero order is incident
            incident[rows] = np.exp(1j * q[rows] * k0 * local_z)[:, None] * self.a[0][rows]
            backward = np.exp(-1j * q * k0 * local_z)[:, None] * self.e_r[0]
            e, h = incident + backward, modes.v[0] @ (incident - backward)
        elif region == len(self.regions) - 1:
            forward = np.exp(1j * q * k0 * local_z)[:, None] * self.e_t[0]
            e, h = forward, modes.v[0] @ forward
        else:
            c_plus, c_minus = self.amplitudes[region - 1]
            forward = np.exp(1j * q * k0 * local_z)[:, None] * c_plus
            backward = np.exp(1j * q * k0 * (self.thicknesses[region - 1] - local_z))[:, None] * c_minus
            e = forward + backward if modes.w is None else modes.w[0] @ (forward + backward)
            h = modes.v[0] @ (forward - backward)
        ex, ey, hx, hy = e[:nh], e[nh:], h[:nh], h[nh:]
        kx, ky = self.kx[:, None], self.ky[:, None]
        dz = -(kx * hy - ky * hx)
        ez = dz / modes.eps if modes.eps_zz_inverse is None else modes.eps_zz_inverse @ dz
        hz = kx * ey - ky * ex
        return np.stack((ex, ey, ez, hx, hy, hz))


def _solve_batch(stack, media, harm, wavelength, theta, phi, keep_regions):
    """PointSolution of the angles theta, phi [rad] (arrays) at one wavelength."""
    k0 = 2.0 * math.pi / wavelength
    n_sup = math.sqrt(media.eps_superstrate)
    nh = harm.count
    kx0 = n_sup * np.sin(theta) * np.cos(phi)
    ky0 = n_sup * np.sin(theta) * np.sin(phi)
    kx = kx0[:, None] + harm.m[None, :] * (wavelength / stack.periods[0])
    ky = (ky0[:, None] + harm.n[None, :] * (wavelength / stack.periods[1]) if stack.dimensions == 2
          else np.repeat(ky0[:, None], nh, axis=1))
    sup = smatrix.uniform_modes(kx, ky, media.eps_superstrate, 'superstrate')
    sub = smatrix.uniform_modes(kx, ky, media.eps_substrate, 'substrate')
    planar = stack.dimensions == 1 and not np.any(ky)
    cache, layer_modes = {}, []
    for number, layer in enumerate(stack.layers, start=1):
        if id(layer) not in cache:
            kind, data = media.layers[id(layer)]
            cache[id(layer)] = (smatrix.uniform_modes(kx, ky, data, f'layer {number}') if kind == 'uniform'
                                else smatrix.patterned_modes(data, kx, ky, planar, f'layer {number}'))
        layer_modes.append(cache[id(layer)])
    thicknesses = [layer.thickness for layer in stack.layers]
    phases = [np.exp(1j * modes.q * (k0 * d)) for modes, d in zip(layer_modes, thicknesses)]
    regions = [sup, *layer_modes, sub]
    interfaces = [smatrix.interface(upper, lower) for upper, lower in zip(regions[:-1], regions[1:])]
    a = _incidence(theta, phi, harm)
    count = len(layer_modes)
    # tops[l]: superstrate -> just inside the top of layer l (l = 1..L); tops[L + 1] = the whole stack
    tops = [None, interfaces[0]]
    for number in range(1, count + 1):
        tops.append(smatrix.star(tops[number], smatrix.propagate_then(phases[number - 1], interfaces[number])))
    total = tops[count + 1]
    e_r, e_t = total[0] @ a, total[2] @ a
    if not keep_regions:
        return PointSolution(k0, kx, ky, a, sup, sub, e_r, e_t)
    # bottoms[l]: just inside the bottom of layer l -> substrate
    bottoms = [None] * (count + 1)
    if count:
        bottoms[count] = interfaces[count]
    for number in range(count - 1, 0, -1):
        bottoms[number] = smatrix.star(smatrix.then_propagate(interfaces[number], phases[number]),
                                       bottoms[number + 1])
    amplitudes = []
    eye = np.eye(2 * nh)
    for number in range(1, count + 1):
        top, bottom, phase = tops[number], bottoms[number], phases[number - 1][0]
        # c+ = S_top21 a + S_top22 X c-, c- = S_bottom11 X c+ (c+ at the layer top, c- at its bottom)
        reflected = phase[:, None] * bottom[0][0] * phase[None, :]
        c_plus = np.linalg.solve(eye - top[3][0] @ reflected, top[2][0] @ a[0])
        c_minus = bottom[0][0] @ (phase[:, None] * c_plus)
        amplitudes.append((c_plus, c_minus))
    return PointSolution(k0, kx, ky, a, sup, sub, e_r, e_t, regions=regions, thicknesses=thicknesses,
                         amplitudes=amplitudes)


def _incidence(theta, phi, harm):
    """(b, 2 nh, 2) incident tangential E of the unit s (column 0) and p (column 1) waves at the zero order."""
    nh, zero = harm.count, harm.zero
    a = np.zeros((theta.size, 2 * nh, 2), dtype=np.complex128)
    a[:, zero, 0], a[:, nh + zero, 0] = -np.sin(phi), np.cos(phi)
    a[:, zero, 1], a[:, nh + zero, 1] = np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi)
    return a


def _incident_flux(a, h, harm):
    """(b, 2) 1/2 Re(E x H~*)_z of the incident s / p waves."""
    nh, zero = harm.count, harm.zero
    return 0.5 * np.real(a[:, zero] * np.conj(h[:, nh + zero]) - a[:, nh + zero] * np.conj(h[:, zero]))


def _per_order(tangential, nh):
    """(b, 2 nh, 2 in) -> (b, 2 in, 2 (x, y), nh)."""
    return np.swapaxes(tangential, 1, 2).reshape(tangential.shape[0], 2, 2, nh)


def _sp_amplitudes(e, kx, ky, kz, eps, direction, phi):
    """(b, 2 in, 2 out, nh) s / p amplitudes (solver convention) of orders with tangential E e (b, 2 in, 2, nh),
    normalised kx, ky, |k_z| kz (b, nh) in a medium of eps; direction -1 = reflected (k_z < 0), +1 = transmitted."""
    kx, ky, kz_signed = kx[:, None, :], ky[:, None, :], direction * kz[:, None, :]
    ex, ey = e[:, :, 0], e[:, :, 1]
    ez = -(kx * ex + ky * ey) / kz_signed
    n = np.sqrt(complex(eps))
    k_par = np.hypot(kx, ky)
    normal = k_par < _NORMAL_ORDER
    safe = np.where(normal, 1.0, k_par)
    s_x = np.where(normal, -np.sin(phi)[:, None, None], -ky / safe)
    s_y = np.where(normal, np.cos(phi)[:, None, None], kx / safe)
    unit_x, unit_y, unit_z = kx / n, ky / n, kz_signed / n
    p_x, p_y, p_z = s_y * unit_z, -s_x * unit_z, s_x * unit_y - s_y * unit_x
    return np.stack((ex * s_x + ey * s_y, ex * p_x + ey * p_y + ez * p_z), axis=2)


def _thickness(value):
    value = float(value)
    if not (math.isfinite(value) and value >= 0.0):
        raise ValueError(f'layer thickness must be finite and >= 0 [m], got {value!r}')
    return value


def _wavelengths(values):
    values = np.atleast_1d(np.asarray(values, dtype=np.float64))
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values) & (values > 0.0)):
        raise ValueError(f'wavelengths must be finite values > 0 [m], got {values!r}')
    return values


def _angles(theta_deg, phi_deg):
    """(theta, phi) [rad] broadcast to 1D arrays; theta in [0, 90) deg."""
    theta, phi = np.broadcast_arrays(np.atleast_1d(np.asarray(theta_deg, dtype=np.float64)),
                                     np.atleast_1d(np.asarray(phi_deg, dtype=np.float64)))
    if theta.ndim != 1 or not (np.all(np.isfinite(theta)) and np.all(np.isfinite(phi))):
        raise ValueError(f'theta_deg / phi_deg must be finite scalars or 1D arrays, got {theta_deg!r}, {phi_deg!r}')
    if np.any((theta < 0.0) | (theta >= 90.0)):
        raise ValueError(f'theta_deg must be in [0, 90), got {theta_deg!r}')
    return np.radians(theta), np.radians(phi)
