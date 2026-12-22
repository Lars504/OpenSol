"""Force and torque on a body of electrostatics_bem (the shared 'force_calculation' feature of model.definition_force:
its Params, scalar names, units, mirror and reference-point rules) from the solved panel charges: the interaction of the
body's charges with all charges outside it (fem.bem_forces), no stress surface and no volume field. BodySurface (which
panels are the body, the planes it is cut by, the medium around it; made at finalize), BodyForce (the runtime object),
the FeatureType and its memory / time items."""
# The solver's `density` is the equivalent charge sigma of all panels (conductors and dielectric interfaces) in the
# homogeneous background eps_b = eps0 eps_r: E = (1 / 4 pi eps_b) sum of its Coulomb fields everywhere, so away from the
# panels the stress T_b = eps_b (E E - E^2 I / 2) is free of divergence. A body wholly surrounded by one medium eps_m
# has just outside it the Maxwell stress T = (eps_m / eps_b) T_b (the convention of the finite-element
# force_calculation: the force on a body in a dielectric fluid), and the closed integral of T_b over the body is int
# sigma E dS of the charges inside it, whose mutual part is zero:
#   F = (eps_m / eps_b) int_body sigma E_outside dS,   M = (eps_m / eps_b) int_body r x sigma E_outside dS.
# For a conductor in the background sigma is its free charge. What the body holds (a conductor with its coating, a
# conductor inside a hollow one) counts with all its panels. A body touching another conductor or two media has no
# closed surface in one medium: refused. The total bound + free charge in vacuum (eps0) would instead give the force
# without the pressure of the polarised fluid: not computed here.
# Mirror planes: the drawn part feels the images of the others and its own ones in planes it does not reach; the part
# reaching a plane is one body with its image there (left out of the outside: internal), and core.body_totals.
# unfold_totals adds the image's share. The ground plane is no mirror plane: its images pull, never add.
import math
from dataclasses import dataclass, replace

import numpy as np

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.body_totals import moment_about, pad_totals_2d, totals_scalars, unfold_totals
from ...core.constants import DTYPE, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES
from ...fem.bem_forces import closest_panels, interaction, outside_panels, select_panels
from ...fem.bem_laplace import FOUR_PI
from ...model.definition_force import FORCE_FEATURE, declared_force_suffixes, force_feature_type
from ...model.definition_helpers import numpy_calls
from ...model.schema import Issue
from ...solvers.sparse_direct import scipy_available

NARROW_GAP = 1.0   # closest panel centres / panel size below which the facing charges are under-resolved (a warning)
_POINT_ARRAYS = 10   # float64 arrays the field sums stream per (body, outside) panel pair (definition_bem's recipe)


@dataclass(frozen=True, eq=False)
class BodySurface:
    """The panels of one body in a finalized panel set: own (bool per panel), every image plane ((axis, position, sign),
    ...) with `joined` the indices of those the body is cut by, medium eps_m / eps_b of the dielectric around it."""
    own: np.ndarray
    planes: tuple
    joined: tuple
    medium: float

    def outside(self, panels, density) -> tuple:
        """fem.bem_forces.outside_panels of the body."""
        return outside_panels(panels, density, self.own, self.planes, self.joined)

    def totals(self, panels, density, permittivity, fast_tolerance) -> tuple:
        """(F, M) (3,) about the origin of the whole body (2D padded by core.body_totals), unfolded over the planes it
        is cut by; density: the equivalent charge per panel in the background `permittivity` [F/m];
        fast_tolerance(points, panels) -> the relative tolerance of H-matrix field sums, or None (direct)."""
        rows = np.flatnonzero(self.own)
        outside, outside_density = self.outside(panels, density)
        force, moment = interaction(select_panels(panels, rows), density[rows], outside, outside_density,
                                    tolerance=fast_tolerance(rows.size, outside.count))
        three_d = panels.dimensions == 3
        scale = self.medium / ((FOUR_PI if three_d or panels.axisymmetric else 2.0 * math.pi) * permittivity)
        force, moment = scale * force, scale * moment
        if not three_d:   # ring panels carry whole rings: ring angle 1
            force, moment = pad_totals_2d(force, moment[2], panels.axisymmetric, 1.0)
        return unfold_totals(force, moment, [(2 if panels.axisymmetric else self.planes[index][0],
                                              self.planes[index][1]) for index in self.joined])


class BodyForce:
    """Runtime object of a force_calculation feature (solver_hooks.ScalarFeature): mask (host bool per mesh element),
    the reference point (3,), the reported suffixes. The totals of a solution are evaluated once, on the first read."""

    def __init__(self, name, mask, point, suffixes):
        self.name = name
        self.mask = np.asarray(mask, dtype=bool).reshape(-1)
        self.point = np.asarray(point, dtype=np.float64)
        self.suffixes = tuple(suffixes)
        self._latest = None   # (the density array it was evaluated for, F, M)

    @property
    def label(self) -> str:
        return f"{FORCE_FEATURE} '{self.name}'"

    def totals(self, solver) -> tuple:
        """(F, M) (3,) host float64 of the solver's present solution: the whole body, M about the reference point."""
        if self._latest is None or self._latest[0] is not solver.density:
            force, moment = solver.body_force_totals(self)
            self._latest = (solver.density, force, moment_about(force, moment, self.point))
        return self._latest[1], self._latest[2]

    def feature_scalars(self, solver) -> dict:
        """{<feature>_<suffix>: value}; {} before the first solve."""
        if solver.density is None:
            return {}
        return totals_scalars(self.name, *self.totals(solver), suffixes=self.suffixes)


def body_surface(solver, force, planes, entity) -> BodySurface:
    """BodySurface of a BodyForce on the solver's just made panels, `entity` the mesh face (3D) / edge (2D) each lies
    on; planes: every image plane. ValueError for an empty body, one reaching the ground plane, one touching a conductor
    outside it or two media, or one without charged surfaces."""
    label, body = force.label, force.mask
    mesh = solver.mesh
    if body.size != mesh.n_elements:
        raise ValueError(f'{label}: body mask of {body.size} values, expected {mesh.n_elements}')
    if not body.any():
        raise ValueError(f'{label}: the selection holds no element')
    points = mesh.points[np.unique(solver._element_nodes()[body])]
    mirror_planes, tolerance = solver._window_planes()
    if solver.ground_plane:
        lowest = float(points[:, solver.dimensions - 1].min())
        if lowest <= solver.ground_position + tolerance:
            raise ValueError(f'{label}: the body reaches {solver.height_axis} = {lowest:.6g} m, on or below the ground '
                             f'plane at {solver.ground_position:.6g} m: it has no closed surface in the dielectric '
                             'there (contact forces are not computed); lift it off the plane')
    # by nodes, as the conductors' mirror factors: the charges and the force count the same images
    cut = {(axis, position) for _, axis, position in mirror_planes
           if np.any(np.abs(points[:, axis] - position) <= tolerance)}
    grounded = len(planes) - 1 if solver.ground_plane else -1   # _image_planes appends the ground plane
    joined = tuple(index for index, (axis, position, _) in enumerate(planes)
                   if index != grounded and (axis, position) in cut)
    _, pairs, _ = solver._entity_nodes()
    medium = _medium_around(solver, label, body, pairs)
    beside = pairs[entity]
    own = body[beside[:, 0]] | ((beside[:, 1] >= 0) & body[beside[:, 1]])
    if not own.any():
        raise ValueError(f'{label}: the selected body has no charged surface: ' + (
            'its permittivity is that of its surroundings' if solver.with_bodies else
            "it holds no conductor, and dielectrics 'homogeneous' reads no other material (set dielectrics to "
            "'materials' for the force on a dielectric body)"))
    return BodySurface(own, tuple(planes), joined, medium)


def _medium_around(solver, label, body, pairs) -> float:
    """eps_m / eps_b of the one dielectric all outer faces of the body lie in (beyond the mesh: the background)."""
    first, second = pairs[:, 0], pairs[:, 1]
    interior = second >= 0
    in_first = body[first]
    in_second = interior & body[np.where(interior, second, 0)]
    faces = np.flatnonzero(in_first != in_second)
    closed = solver._closed_entities()
    if closed is not None:
        faces = faces[~closed[faces]]   # on the axis or a mirror plane the body continues
    neighbour = np.where(in_first[faces], second[faces], first[faces])
    inside = np.where(in_first[faces], first[faces], second[faces])
    beyond = neighbour < 0
    neighbour_owner = np.where(beyond, -1, solver.owner[np.maximum(neighbour, 0)])
    touching = neighbour_owner >= 0
    if touching.any():
        names = ', '.join(repr(solver.conductors[index].name) for index in np.unique(neighbour_owner[touching]))
        partial = bool(np.any(solver.owner[inside[touching]] == neighbour_owner[touching]))
        raise ValueError(f'{label}: the body touches conductor {names}, which is '
                         + ('only partly in the selection: select all of its connected objects' if partial else
                            'not in the selection: a body has a force of its own only when one dielectric surrounds '
                            'it (select the conductor with its coating)'))
    if not faces.size:
        raise ValueError(f'{label}: the body has no surface in the dielectric')
    media = {float(DTYPE(solver.eps_r))} if beyond.any() or not solver.with_bodies else set()
    if solver.with_bodies and not beyond.all():
        read = np.zeros(body.size, dtype=bool)
        read[neighbour[~beyond]] = True
        media |= {float(value) for value in np.unique(solver._element_permittivity(read)[read])}
    if len(media) > 1:
        present = ', '.join(f'{value:.4g}' for value in sorted(media))
        raise ValueError(f'{label}: the body touches dielectrics of eps_dc {present}: it has no closed surface in one '
                         'medium, so the interaction of the charges is not its force. Select the touching dielectric '
                         'with it, or use the electrostatics type (its force_calculation takes the stress of each '
                         'neighbour)')
    return media.pop() / float(DTYPE(solver.eps_r))


def narrow_gap_warnings(panels, surfaces) -> list:
    """One text per body of surfaces {force feature name: BodySurface} whose charges come closer to outside ones than
    NARROW_GAP panel sizes."""
    uncharged = np.zeros(panels.count)
    warnings = []
    for name, surface in surfaces.items():
        outside, _ = surface.outside(panels, uncharged)
        distance, size = closest_panels(select_panels(panels, surface.own), outside)
        if distance < NARROW_GAP * size:
            warnings.append(f"{FORCE_FEATURE} '{name}': the gap between the body and the next charged surface (or "
                            f'image) is narrower than a panel (panel centres {distance:.3g} m apart, panel size '
                            f'{size:.3g} m): the charge is constant per panel, so its peak in the gap, and with it '
                            'the force, is under-resolved; refine the mesh on the facing surfaces or raise '
                            'panel_refinement')
    return warnings


# ---- feature ----
def _apply(ctx, solver, feature_spec, values, selection):
    point = (values['reference_x'], values['reference_y'], values.get('reference_z', 0.0))
    suffixes = declared_force_suffixes(ctx.spec.dimensions, solver.axisymmetric)
    return solver.add_force_body(BodyForce(feature_spec.name, to_host(ctx.domain_mask(selection.entities)), point,
                                           suffixes))


def _validate_scipy(vctx, physics_spec, feature_spec, values, path) -> list:
    if scipy_available():
        return []
    return [Issue('error', path, 'the force between boundary-element panels lists its near pairs with scipy, which is '
                                 'not installed: pip install scipy', missing_package='scipy')]


BEM_FORCE_FEATURE = replace(
    force_feature_type(
        None, grids=(TRIANGLE_MESH, TETRAHEDRON_MESH), stress_fields=None,
        summary='Computes the electric force and torque on the selected objects, for example the pull between two '
                'charged conductors or of an electrode on a piece of insulator.',
        description=(
            'Force and torque on the selected body (its objects) from the solved surface charges: F = int sigma E dS '
            'over the body, E the field of all charges outside it (images in the planes included); the body on itself '
            'gives exactly 0 and is left out, so sharp edges, where the squared charge density of a surface-stress sum '
            'converges badly, do no harm. The error is about that of the capacitances (~ panel size^2). It is the '
            'Maxwell-stress force in the surrounding dielectric (a body in a dielectric fluid), as the electrostatics '
            "type computes it, for conductors, dielectric bodies (dielectrics 'materials') and conductors with their "
            'coating selected together. Refused at the build: a body touching a conductor outside '
            'the selection, touching two different dielectrics, reaching the ground plane, or without a conductor or '
            'dielectric contrast. A gap to other bodies narrower than a panel is warned about. Inside a dielectric of '
            'permittivity ratio q to eps_r the field, so the force on a body embedded there, has ~q x the relative '
            'error. Under model mirror planes the body joins its images in the planes it reaches; the pull of the '
            'ground plane is included. Moments about the reference point. Scalars <feature>_force_* / _torque_* '
            '(scalar outputs), evaluated once per solution when read.'),
        validate=_validate_scipy),
    apply=_apply, memory_estimate=None)   # estimates: the type's own (the panel count)


def _enabled_forces(physics_spec) -> int:
    return sum(1 for feature in physics_spec.features if feature.enabled and feature.type == FORCE_FEATURE)


def force_memory_items(physics_spec, panels, dimensions, n_sets) -> tuple:
    """Host item: the panels outside a body with their images (one body at a time)."""
    if not _enabled_forces(physics_spec):
        return ()
    per_panel = dimensions * dimensions + dimensions + 3   # corners, centroid, measure, diameter, density
    return ((f'{FORCE_FEATURE}: panels outside the body and their images',
             int(2 * FLOAT64_BYTES * per_panel * n_sets * panels)),)   # the parts and their concatenation


def force_time_items(physics_spec, panels, conductors, n_sets, fast_parts, elliptic) -> list:
    """Per solve and enabled force_calculation the field sums at the body's panels, guessed as an even share of the
    panels, of the panels outside it; fast_parts(points, panels) -> the ops of H-matrix sums or None (direct);
    elliptic(count) -> the ops of ring-kernel values."""
    count = _enabled_forces(physics_spec)
    if not count or not panels:
        return []
    body = panels / max(conductors, 2)
    outside = n_sets * panels - body
    parts = fast_parts(body, outside)
    if parts is None:
        parts = (te.HostStream(_POINT_ARRAYS * FLOAT64_BYTES * body * outside), numpy_calls(80),
                 *elliptic(2.0 * body * outside))
    return [te.TimeItem(f'{FORCE_FEATURE}: field of the outside charges on the body', 'solve', count, 'guess', parts)]
