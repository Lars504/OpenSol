"""SpaceChargeEmitter: the emitting boundary of a ChargedParticlePhysics whose current follows from the solved field,
the Child-Langmuir law of a thin virtual diode in front of every ray's start point (a gun code's emission model)."""
# Virtual diode: rays start at rest on the surface x_s and are traced from the virtual surface x_s + d n (n into the
# free region). U = -sign(q) (V(x_s + d n) - V(x_s)) > 0 pulls the particles out; no emission where U <= 0.
#   J = (4 eps0 / 9) sqrt(2 |q| / m) U^(3/2) / d^2, at most max_current_density: J = j J_CL, j <= 1.
# Inside the gap the exact planar solution at that j (residence.gap_transit: transit time theta d / v_d and the time
# law) gives the charge of every element crossed, so rho ~ x^(-2/3) at the surface is integrated, not stepped. The rays
# leave with the kinetic energy |q| U of the solved field: their energy at the collector is that of the solved V.
# Mesh correction: the field solve spreads an element's charge evenly, which moves it to the element's centre. A sheet
# sigma at x < d lowers U by sigma x / eps0 (anode far beyond d), so the solved U is short by the share
#   bias = (4 / 3) g / d at j = 1 (x j theta / 3 below), g = sum over the elements of the charge share
# (min(x_c, d) - s), x_c the element centre's distance from the surface and s the mean distance of the gap charge in it;
# the law reads U / (1 - bias). First order in the element size over d, exact for d << the diode length.
# Planar law: d must be small against the curvature radius of the surface and the diode length, and the mesh must
# resolve d (automatic: AUTOMATIC_LAYERS elements). A magnetic field and an initial velocity are left out in the gap.
import math

import numpy as np

from ...core.constants import C0, EPS0
from .residence import child_langmuir_perveance, gap_time_fraction, gap_transit
from .solver import ParticleRelease, edge_points, face_points
from .tracer import AXISYMMETRIC, PLANAR, momentum_per_mass, plane_to_space

AUTOMATIC_LAYERS = 3.0       # virtual distance 0: x the median depth of the elements on the emitting faces
LARGEST_BIAS = 0.5           # mesh correction above which the virtual diode is not resolved: refused
RELATIVISTIC_WARNING = 0.1   # |q| U / (m c^2) of the gap: the Child-Langmuir law is nonrelativistic


class Emission:
    """The emission of one trace: per ray momentum (n, 3) [m/s], current (n,) [A] (sign of the charge, 0: held back),
    gap voltage U (n,) [V]; per element the dwell time [s] and charge [C] in the gap; limited: the share of the current
    at max_current_density."""

    def __init__(self, momentum, current, voltage, gap_time, gap_charge, limited):
        self.momentum, self.current, self.voltage = momentum, current, voltage
        self.gap_time, self.gap_charge, self.limited = gap_time, gap_charge, limited


class SpaceChargeEmitter(ParticleRelease):
    """A space_charge_limited_emitter on mesh edges / faces: rays per face (tetrahedra: rounded up to a square), the
    virtual distance d [m] (0: automatic) and the largest current density [A/m^2] (0: no limit but space charge). The
    solver calls place() at finalize and emit() before each trace (module header)."""

    def __init__(self, name, faces, rays_per_face, distance=0.0, max_current_density=0.0):
        super().__init__(name, 'boundary', faces, rays_per_face, 0.0, 'normal', (0.0, 0.0, 0.0), 0.0, 0.0)
        if not (distance >= 0.0 and max_current_density >= 0.0):
            raise ValueError(f"emitter '{name}': the virtual distance and the largest current density must be >= 0, "
                             f'got {distance!r}, {max_current_density!r}')
        self.kind = 'emitter'
        self.distance = float(distance)
        self.max_current_density = float(max_current_density)
        self.emission = None

    # -- geometry (once) --
    def place(self, solver) -> tuple:
        """(space start points (n, 3) on the virtual surface, a note for the log); keeps the ray areas (planar: per
        metre of depth; axisymmetric: rings), the gap's element pieces and the mesh correction."""
        mesh = solver.mesh
        faces, element, size = solver.release_faces(self)
        if solver.dimensions == 2:
            rays = self.count
            along = np.tile((np.arange(rays) + 0.5) / rays, len(faces))
            face, ray_element = np.repeat(faces, rays), np.repeat(element, rays)
            point, normal = edge_points(mesh, face, along)
            ends = mesh.points[mesh.edges[faces]]
            length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
            depth = 2.0 * np.abs(solver.domain.element_areas()[element]) / length
            area = np.repeat(length / rays, rays)
            if solver.frame == AXISYMMETRIC:
                area = area * solver.ring_angle * np.abs(point[:, 0])
        else:
            weights = _face_partition(math.ceil(math.sqrt(self.count)))
            rays = len(weights)
            face, ray_element = np.repeat(faces, rays), np.repeat(element, rays)
            point, normal = face_points(mesh, face, ray_element, np.tile(weights, (len(faces), 1)))
            depth = 3.0 * mesh.volumes()[element] / size
            area = np.repeat(size / rays, rays)
        distance = self.distance if self.distance > 0.0 else AUTOMATIC_LAYERS * float(np.median(depth))
        normal = solver.into_element(point, normal, ray_element)
        surface = point + solver.start_offset() * normal
        plane = point + distance * normal
        solver._check_free(self, plane)
        row, cell, low, high, cut = solver.element_walk().pieces(ray_element, surface, plane)
        if cut.any():
            raise ValueError(f"{solver._label()}: emitter '{self.name}': {np.count_nonzero(cut)} ray(s) meet a wall "
                             f'within the virtual distance {distance:.4g} m; shorten it')
        self.used_distance, self.area, self.normal = distance, area, solver.space_normal(normal)
        self._surface, self._plane = surface, plane
        self._row, self._cell, self._low, self._high = row, cell, low, high
        self.bias = self._mesh_bias(solver, point, normal, rays)
        worst = float(self.bias.max())
        if worst >= LARGEST_BIAS:
            raise ValueError(f"{solver._label()}: emitter '{self.name}': the mesh does not resolve the virtual "
                             f'distance {distance:.4g} m (correction {worst:.2f} of the gap voltage, at most '
                             f'{LARGEST_BIAS}): refine the mesh at the emitter or lengthen the distance')
        return plane_to_space(solver.frame, plane), (
            f"emitter '{self.name}': {len(area):,} rays from {len(faces):,} faces, virtual distance {distance:.4g} m, "
            f'mesh correction of its voltage up to {100.0 * worst:.2g} %')

    def _mesh_bias(self, solver, point, normal, rays) -> np.ndarray:
        """bias (n,) of the module header at j = 1, averaged over the rays of a face."""
        mesh, row, distance = solver.mesh, self._row, self.used_distance
        nodes = mesh.points[(mesh.triangles if solver.dimensions == 2 else mesh.tets)[self._cell]]
        centre = nodes.mean(axis=1)
        if solver.frame == AXISYMMETRIC:   # the load weighs an element's charge with r
            radius = nodes[:, :, 0]
            total = radius.sum(axis=1, keepdims=True)
            centre = (nodes.sum(axis=1) * total + np.einsum('kid,ki->kd', nodes, radius)) / (4.0 * total)
        reach = np.minimum(np.einsum('kd,kd->k', centre - point[row], normal[row]), distance)
        first, last = np.cbrt(self._low), np.cbrt(self._high)
        share = last - first
        # share x mean distance of the charge between the time fractions: integral of d u^3 du
        moment = np.bincount(row, weights=share * reach - 0.25 * distance * (last ** 4 - first ** 4),
                             minlength=len(point))
        return np.repeat(4.0 / 3.0 / distance * moment.reshape(-1, rays).mean(axis=1), rays)

    # -- emission (per trace) --
    def emit(self, solver, fields) -> Emission:
        """The Emission in the field of `fields` (MeshParticleFields); kept as self.emission."""
        surface = fields.locate(self._surface)
        if not surface.free.all():
            raise ValueError(f"{solver._label()}: emitter '{self.name}': {np.count_nonzero(~surface.free)} point(s) of "
                             'its curved surface lie outside the straight elements of the electric source: use '
                             'second-order elements there or straight emitting boundaries')
        charge, mass, distance = solver.charge, solver.mass, self.used_distance
        sign = math.copysign(1.0, charge)
        solved = -sign * (fields.sample(fields.locate(self._plane), self._plane)[2]
                          - fields.sample(surface, self._surface)[2])
        solved = np.where(solved > 0.0, solved, 0.0)
        limit = (child_langmuir_perveance(charge, mass, EPS0) * (solved / (1.0 - self.bias)) ** 1.5
                 / distance ** 2)
        density = limit if self.max_current_density == 0.0 else np.minimum(limit, self.max_current_density)
        emitting = limit > 0.0
        fraction = np.where(emitting, density / np.where(emitting, limit, 1.0), 1.0)
        theta = gap_transit(fraction)
        speed = np.sqrt(2.0 * abs(charge) / mass * solved / (1.0 - self.bias * fraction * theta / 3.0))
        transit = np.where(emitting, theta * distance / np.where(emitting, speed, 1.0), 0.0)
        current = sign * density * self.area
        cubic = theta[self._row] - 2.0
        spent = transit[self._row] * (gap_time_fraction(self._high, cubic) - gap_time_fraction(self._low, cubic))
        elements = solver.mesh.n_elements
        momentum = momentum_per_mass(abs(charge) * solved, mass)[:, None] * self.normal
        total = float(np.abs(current).sum())
        limited = float(np.abs(current[fraction < 1.0]).sum()) / total if total > 0.0 else 0.0
        self.emission = Emission(momentum, current, solved,
                                 np.bincount(self._cell, weights=spent, minlength=elements),
                                 np.bincount(self._cell, weights=spent * current[self._row], minlength=elements),
                                 limited)
        return self.emission

    def warnings(self, solver) -> list:
        """What the converged emission leaves out (solver._feedback_warnings)."""
        messages = []
        if not self.emission.current.any():
            messages.append(f"emitter '{self.name}' emits nothing: the electric field at its virtual surface pushes "
                            'the particles back (the sign of the voltage?)')
        ratio = abs(solver.charge) * float(self.emission.voltage.max()) / (solver.mass * C0 * C0)
        if ratio > RELATIVISTIC_WARNING:
            messages.append(f"emitter '{self.name}': the particles gain {ratio:.2g} of their rest energy within the "
                            'virtual distance; the Child-Langmuir law used there is nonrelativistic and gives too much '
                            'current: shorten the distance')
        return messages

    # -- outputs --
    def feature_scalars(self, solver) -> dict:
        """{<feature>_current [A] (planar A/m), <feature>_current_density [A/m^2] (mean over the emitting faces)}, sign
        of the charge; {} before a trace."""
        if solver.traced(required=False) is None:
            return {}
        current = float(self.emission.current.sum())
        return {f'{self.name}_current': current, f'{self.name}_current_density': current / float(self.area.sum())}

    def result(self, solver) -> dict:
        """ParticleRelease.result (times and energies from the virtual surface on) with the columns current and
        gap_voltage, plus current, current_density, virtual_distance, mesh_correction and limited_fraction."""
        table = super().result(solver)
        table['columns'] = [*table['columns'], 'current', 'gap_voltage']
        table['units'] = [*table['units'], 'A/m' if solver.frame == PLANAR else 'A', 'V']
        table['rows'] = [[*row, float(current), float(voltage)] for row, current, voltage
                         in zip(table['rows'], self.emission.current, self.emission.voltage)]
        scalars = self.feature_scalars(solver)
        table.update(current=scalars[f'{self.name}_current'],
                     current_density=scalars[f'{self.name}_current_density'], virtual_distance=self.used_distance,
                     mesh_correction=float(self.bias.max()), limited_fraction=self.emission.limited)
        return table


def _face_partition(k) -> np.ndarray:
    """(k^2, 3) barycentric centres of the k^2 equal triangles of a face."""
    first, second = (index.ravel() for index in np.meshgrid(np.arange(k), np.arange(k), indexing='ij'))
    upright, turned = first + second < k, first + second < k - 1
    pair = np.concatenate([np.column_stack([first, second])[upright] + 1.0 / 3.0,
                           np.column_stack([first, second])[turned] + 2.0 / 3.0]) / k
    return np.column_stack([1.0 - pair.sum(axis=1), pair])
