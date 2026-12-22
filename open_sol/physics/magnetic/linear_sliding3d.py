"""Mover sliding along a line in magnetic_fields_transient_3d: sliding3d.SlidingInterface3D with a travel coordinate x
[m] in place of the angle (theta -> x, omega -> v [m/s], torque -> force F [N] along the travel, J -> mass). Linear
motors, tubular machines, plungers and armatures that pass poles; the solver method is add_linear_sliding_interface.

Geometry: the window holds one period L of the machine along the travel axis d, and one periodic (sign s = +1) or
antiperiodic (s = -1) translation condition between its two faces normal to d. The mover is everything on one side of a
sliding surface that is a prism along d from one of those faces to the other: a plane, two planes, a tube, a box
channel, an open profile that ends on lateral window faces. A mover shorter than L is a mover with air beside it, in a
channel of air that moves along (moving air is still air); its images stand one period further. Nothing is uncovered:
what leaves the channel at one face enters at the other, x s, exactly as a rotor passes the cut of a sector.

So the ties are those of a sector of "angle" L with N = segments cells of pitch L / N (N_s = N, positions repeating
after N or 2 N): coupling 'matching' ties a copy to the edge or face it lands on (_images: a shift, then - L beyond the
end), coupling 'interpolated' reads the unrolled surface with the axial coordinate scaled to an angle, pi (x - start) /
L, and as height the distance along a flat profile or the arc length of a circular one (closed: fem.cylinder_trace's
girth); the traces are Whitney forms, which an affine map leaves unchanged. dC/dx = (pi / L) dC/d(angle).

Frames: the mover is the drawn mesh in its own frame. With v constant in space E' = E + v x B = -dA'/dt + grad(v . A)
as for the rotor: no v x B term, a gauge change where sigma = 0. Lab totals: the force as it is, the moment about the
origin + x d x F.

Force: matching, the vacuum Maxwell stress on the surface faces along d, F = sum (B . d)(B . S) / mu0 - |B|^2 (S . d) /
(2 mu0), the mean of both sides (S . d = 0 on a prism); interpolated, -(dC/dx A) . R. Either is the total force on one
period of the mover: the stresses on its two end faces are equal and opposite (B x s: a product of two), lateral window
faces are parallel to d and carry no force along d where they are mirror, insulation or periodic faces.

Coils: a winding around the channel (a solenoid around its plunger) links it, so its drive field T, moved off the other
side, keeps the uniform part NI / L along d there (sliding3d.drive_off_side, `cut`): a shift does not change it. In an
antiperiodic model nothing is left (the images carry the opposite current).

Not covered (refused by the build): a mover that ends inside the window at fixed material (end faces across d), a
working gap that closes along the motion, fixed parts inside the channel. Not chosen: remeshing around such a mover. A
is only defined up to gradients and its history drives the eddy currents (dA/dt), so every remesh would need a transfer
that keeps curl A, the gauge and the energy at once; a finite-element interpolation keeps none of them exactly, the
error enters the EMF divided by the time step, and no factorisation could be kept. Host numpy, scipy inside
functions."""
import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .sliding3d import RADIUS_TOLERANCE, WRAP_FRACTION, SlidingInterface3D

_AXES = 'xyz'
_END_FACE = 0.5   # |normal . d| of a surface face that closes the channel (a facetted cylinder's faces tilt far less)
_NEEDS_PERIOD = (
    'needs one periodic_condition of the kind translation between the two window faces normal to the travel (periodic '
    'or antiperiodic): the window holds one period of the machine, what leaves it at one face enters at the other. '
    'For a single mover leave air beside it (its images stand one period further)')


@dataclass(eq=False)
class LinearSlidingInterface3D(SlidingInterface3D):
    """A mover (module header): axis_index the travel axis, segments N equal lengths per period, speed [m/s],
    initial_angle the initial position [m] (a multiple of the pitch), centre unused, mechanics a moving_band.RigidMover,
    start / length [m] the window's face and period along the travel. State: theta the position [m], omega the speed
    [m/s], torque the force [N] along the travel, power and work as the rotor's; the series angles [m], speeds [m/s],
    torques [N], contacts [N]."""
    start: float = 0.0
    length: float = 1.0

    linear: ClassVar[bool] = True
    body: ClassVar[str] = 'mover'
    moving_body: ClassVar[str] = 'sliding mover'
    place_name: ClassVar[str] = 'position'
    load_name: ClassVar[str] = 'force'
    contact_name: ClassVar[str] = 'contact_force'
    series_units: ClassVar[tuple] = ('m', 'm/s', 'N')
    surface_text: ClassVar[str] = ('the sliding surface must separate them everywhere, from one window face normal to '
                                   'the travel to the other')

    @property
    def pitch(self) -> float:
        """Length of one segment [m]."""
        return self.length / self.segments

    @property
    def trace_scale(self) -> float:
        return math.pi / self.length

    def position(self, time) -> float:
        """Prescribed mover position / pitch at `time` [s]."""
        return self.angle(time) / self.pitch

    def angle(self, time) -> float:
        """Prescribed mover position [m] at `time` (unwrapped)."""
        return self.initial_angle + self.speed * float(time)

    def prescribed(self, time) -> tuple:
        return self.angle(time), self.speed

    def reported(self) -> tuple:
        return self.theta, self.omega

    def _lock_text(self, position) -> str:
        return (f'the mover stands {position:.9g} segments of {self.pitch:.9g} m from its drawn place (an integer is '
                f'needed). Choose speed x time_step a multiple of period / segments = {self.pitch:.9g} m and the '
                'initial position a multiple of it')

    def step_text(self, per_step) -> str:
        return (f'moves {per_step:.9g} segments per time step: choose speed x time_step a multiple of period / '
                f'segments = {self.pitch:.9g} m')

    def rotation(self) -> np.ndarray:
        return np.eye(3)

    def to_lab(self, force, moment) -> tuple:
        """(force, moment about the origin) of a mover-frame total in the lab at the committed mesh position."""
        displacement = np.zeros(3)
        displacement[self.axis_index] = self.field_angle
        force = np.asarray(force, dtype=np.float64)
        return force, np.asarray(moment, dtype=np.float64) + np.cross(displacement, force)

    # --- binding ------------------------------------------------------------------
    @property
    def cut(self):
        return self.axis_index, self.start, self.length, self._sign

    @property
    def cut_faces(self) -> frozenset:
        return frozenset(f'{_AXES[self.axis_index]}_{side}' for side in ('lo', 'hi'))

    def sector(self, conditions, tolerance, label) -> tuple:
        """(period [m], sign) of the translation condition along the travel among the physics' periodic conditions;
        ValueError without one, for an oblique translation or a rotation about another axis."""
        axis, found = _AXES[self.axis_index], None
        own = f"{label}: sliding interface '{self.name}'"
        for condition, *_ in conditions:
            symmetry = condition.symmetry
            if symmetry.kind != 'translation':
                if symmetry.axis != self.axis_index:
                    raise ValueError(f'{own}: periodic condition {condition.name!r} turns about another axis than the '
                                     f"travel direction '{axis}' (the turned mover would slide another way)")
                continue
            shift = np.asarray(symmetry.shift, dtype=np.float64)
            along = abs(float(shift[self.axis_index]))
            across = float(np.linalg.norm(np.delete(shift, self.axis_index)))
            if along <= tolerance:
                continue
            if across > tolerance:
                raise ValueError(f'{own}: periodic condition {condition.name!r} translates obliquely to the travel '
                                 f"direction '{axis}'")
            found = (along, float(condition.sign))
        if found is None:
            raise ValueError(f'{own} {_NEEDS_PERIOD}')
        return found

    def mirror_misfit(self, faces) -> str:
        axis = _AXES[self.axis_index]
        across = sorted(face for face in faces if face[0] == axis)
        if not across:
            return ''
        return (f"the mirror plane(s) {', '.join(across)} are normal to the travel direction '{axis}': the image of "
                'the mover would slide the other way (only planes parallel to the travel are compatible)')

    def _bind_sector(self, points, sector, own) -> None:
        length, sign = sector
        if abs(length - self.length) > self._tolerance:
            raise ValueError(f'{own}: the periodic condition along the travel spans {length:.9g} m, not the window of '
                             f'{self.length:.9g} m')
        corners = self._points[self._surface_faces]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        closing = np.abs(normals[:, self.axis_index]) > _END_FACE * np.linalg.norm(normals, axis=1)
        if closing.any():
            raise ValueError(f'{own}: {int(closing.sum())} face(s) between mover and stator lie across the travel: the '
                             'mover must run through the window from one periodic face to the other (select with it '
                             'the air before and behind it, a channel of one cross-section); a gap that closes along '
                             'the motion or a fixed part inside the channel is not available')
        places = points[:, self.axis_index] - self.start
        if max(abs(float(places.min())), abs(float(places.max()) - self.length)) > self._tolerance:
            raise ValueError(f'{own}: the sliding surface spans {float(places.min()):.6g} .. {float(places.max()):.6g} '
                             f'm of the window, not 0 .. {self.length:.6g} m: the mover (with its air) must reach both '
                             'periodic faces')
        self._sector, self._sector_cells, self._sign, self._start = self.length, self.segments, sign, self.start
        self.period = self.segments * (2 if sign < 0.0 else 1)
        relative = self._points[self._edge_nodes][..., self.axis_index] - self.start
        self._end_cut = (np.abs(relative - self.length) <= WRAP_FRACTION * self.pitch).all(axis=1)

    def _along(self, points) -> np.ndarray:
        return points[..., self.axis_index] - self.start + WRAP_FRACTION * self.pitch

    def _turned(self, points, angle) -> np.ndarray:
        moved = points.copy()
        moved[..., self.axis_index] += angle
        return moved

    def _bind_trace(self, own) -> None:
        """The unrolled surface of coupling 'interpolated': one plane parallel to the travel, or one circular cylinder
        about an axis parallel to it, whole or a part (module header); ValueError for any other profile."""
        from ...fem.cylinder_trace import CylinderTrace, QuadraticCylinderTrace
        points = self._points[self._nodes]
        profile = points[:, [(self.axis_index + 1) % 3, (self.axis_index + 2) % 3]]
        profile = profile - profile.mean(axis=0)
        _, _, directions = np.linalg.svd(profile, full_matrices=False)
        extent = float(np.ptp(profile @ directions[0]))
        girth = None
        if float(np.abs(profile @ directions[1]).max()) <= max(RADIUS_TOLERANCE * extent, self._tolerance):
            heights = profile @ directions[0]
        else:
            system = np.column_stack([profile, np.full(len(profile), extent)])   # |p|^2 = 2 c . p + (R^2 - |c|^2)
            solution = np.linalg.lstsq(system, (profile ** 2).sum(axis=1), rcond=None)[0]
            centre = 0.5 * solution[:2]
            offset = profile - centre
            radii = np.linalg.norm(offset, axis=1)
            radius = float(np.median(radii))
            deviation = float(np.abs(radii - radius).max())
            if deviation > max(RADIUS_TOLERANCE * radius, self._tolerance):
                raise ValueError(f"{own}: coupling 'interpolated' needs a sliding surface that is one plane or one "
                                 'circular cylinder along the travel; its nodes lie up to '
                                 f'{deviation:.3g} m off the best cylinder (radius {radius:.6g} m) and on no plane. '
                                 "Use coupling 'matching' (equal cells along the travel) for other channels")
            angles = np.mod(np.arctan2(offset[:, 1], offset[:, 0]), 2.0 * math.pi)
            if self._closed_profile():
                girth = 2.0 * math.pi * radius
            else:   # an open arc: heights from the end behind its largest gap
                ordered = np.sort(angles)
                gaps = np.diff(np.r_[ordered, ordered[0] + 2.0 * math.pi])
                first = ordered[(int(np.argmax(gaps)) + 1) % ordered.size]
                angles = np.mod(angles - first, 2.0 * math.pi)
            heights = radius * angles
        self._trace = (CylinderTrace if self._order == 1 else QuadraticCylinderTrace)(
            (points[:, self.axis_index] - self.start) * self.trace_scale, heights,
            np.searchsorted(self._nodes, self._edge_nodes), np.searchsorted(self._nodes, self._surface_faces), math.pi,
            self._sign, (self._tolerance * self.trace_scale, self._tolerance), own, closed=girth)

    def _closed_profile(self) -> bool:
        """Whether the surface closes on itself across the travel: its rim edges all lie on the two periodic faces."""
        corners = self._surface_faces
        positions, _ = self._surface_edges(np.concatenate([corners[:, pair] for pair in ([0, 1], [1, 2], [0, 2])]))
        rim = np.bincount(positions, minlength=self.edges.size) == 1
        places = self._points[self._edge_nodes[rim]][..., self.axis_index] - self.start
        on_cut = (np.minimum(np.abs(places), np.abs(places - self.length)) <= self._tolerance).all(axis=1)
        return bool(on_cut.all())

    def _unequal(self, steps, count, distance) -> str:
        return (f'the sliding surface is not meshed with {self.segments} equal lengths along the travel: {count} '
                f'surface-edge ends moved by {steps} x {self.pitch:.6g} m land up to {distance:.3g} m from the nearest '
                f'surface node (tolerance {self._tolerance:.3g} m). Mesh the travel with equal cells, `segments` or a '
                'multiple of it (builtin tetrahedra; swept tetrahedra along their sweep axis), and give the channel '
                "one cross-section from face to face, or use coupling 'interpolated' (any mesh of a plane or a "
                'circular cylinder)')

    # --- results ---------------------------------------------------------------------
    def _share(self, traction) -> np.ndarray:
        """Force along the travel of the tractions (faces[, points], 3)."""
        return traction[..., self.axis_index]
