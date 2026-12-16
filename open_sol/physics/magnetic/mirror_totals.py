"""Mirror-plane factors of the totals the magnetic solvers report themselves: every model mirror plane
(core.mirror.mirror_faces; a magnetic symmetry face is one) doubles the window energy and losses, and a coil reaching a
plane joins its image (stranded: in series, solid: in parallel); periodic / sector conditions (periodic.py) multiply the
window totals by their copy count and join a coil reaching a periodic cut with its copies; numpy only."""
import numpy as np

from ...core.constants import FACES_3D
from ...core.mirror import touch_factor


class MirrorTotals:
    """Mixin of the magnetic solvers: the model mirror faces {face: plane sign of this physics' fields} given at create
    (set_mirror_faces, before the first coil), the factor of the whole-window totals and the per-coil factor."""

    mirror_faces = {}   # class default (scripts): no mirror plane, every factor 1
    periodic_faces = frozenset()       # faces of the periodic / sector conditions (source and destination)
    antiperiodic_faces = frozenset()   # those of antiperiodic conditions
    sector_factor = 1                  # copies of the window in the full model (product over the conditions)
    sector_rotation = False            # a rotational sector condition is present

    def set_mirror_faces(self, faces) -> None:
        """Model mirror planes on the window edge, {face: sign} (core.mirror.mirror_faces(spec, physics); the sign is
        this physics' own: 2D A even +1 / odd -1, 3D phi_m even +1 / odd -1): energy and losses count every image
        (x 2 per plane), a coil reaching a plane joins its image. Before any coil (its factor is fixed when added);
        never the axisymmetric axis x_lo (the ring weights already count the revolution) nor its r_max cylinder x_hi
        (no mirror image)."""
        faces = {str(face): int(sign) for face, sign in dict(faces).items()}
        bad = [face for face, sign in faces.items() if face not in FACES_3D or sign not in (1, -1)]
        if bad:
            raise ValueError(f'{self.type_label}: mirror faces need a face of {FACES_3D} and a sign +1 / -1, got '
                             f"{', '.join(f'{face}: {faces[face]}' for face in bad)}")
        if getattr(self, 'axisymmetric', False) and ('x_lo' in faces or 'x_hi' in faces):
            raise ValueError(f"{self.type_label} '{self.name}': x_lo (the rotation axis) and x_hi (the r_max cylinder) "
                             'of an axisymmetric model are no mirror planes, got mirror faces '
                             f"{', '.join(sorted(faces))}")
        if self.coils:
            raise ValueError(f"{self.type_label} '{self.name}': set the mirror faces before adding coils (their image "
                             'factor is fixed when they are added)')
        if self.periodic_faces:
            raise ValueError(f"{self.type_label} '{self.name}': set the mirror faces before the periodic / sector "
                             'conditions (they check their faces against the planes)')
        self.mirror_faces = faces

    def _register_periodic(self, condition) -> None:
        """Count a periodic / sector condition (periodic.PeriodicCondition: faces, sign, symmetry kind, copies) in the
        totals: sector_factor x copies. Before any coil; its faces are no mirror planes, a rotation joins no mirror
        plane nor another condition (the images would not tile), a translation no rotation."""
        label = f"{self.type_label} '{self.name}'"
        faces = set(condition.faces)
        if self.coils:
            raise ValueError(f'{label}: add the periodic / sector condition {condition.name!r} before the coils (their '
                             'copy factor is fixed when they are added)')
        clash = sorted(faces & (set(self.mirror_faces) | set(self.periodic_faces)))
        if clash:
            raise ValueError(f'{label}: periodic / sector condition {condition.name!r} sits on {", ".join(clash)}, '
                             'already a mirror plane or a face of another periodic condition')
        rotation = condition.symmetry.kind == 'rotation'
        if (rotation or self.sector_rotation) and (self.mirror_faces or self.periodic_faces):
            raise ValueError(f'{label}: a rotational sector condition ({condition.name!r} or an earlier one) combines '
                             'with no mirror plane and no other periodic condition (the images would not tile the '
                             'full model); model the sector alone')
        self.periodic_faces = frozenset(self.periodic_faces | faces)
        if condition.sign < 0.0:
            self.antiperiodic_faces = frozenset(self.antiperiodic_faces | faces)
        self.sector_rotation = self.sector_rotation or rotation
        self.sector_factor = self.sector_factor * int(condition.copies)

    @property
    def window_mirror_factor(self) -> float:
        """2 per model mirror plane times sector_factor: the window reaches every plane and is one of sector_factor
        periodic copies, so its energy / losses count each image."""
        return touch_factor(self.mirror_faces, self.mirror_faces) * self.sector_factor

    def _coil_mirror_factor(self, name, touched, solid=False, closed_winding=False) -> float:
        """touch_factor of the mirror planes a coil reaches (`touched`: outer faces its cells / elements reach): its
        image joins it. A solid conductor reaching a plane where A is odd raises (its uniform applied field v would
        have to change sign across the plane). A coil reaching a periodic cut joins all sector_factor copies (stranded:
        in series, solid: in parallel); one reaching an antiperiodic cut raises (its continuation carries the opposite
        current), so does any closed winding (3D) on a cut. A coil off the cuts is one of sector_factor copies."""
        cut = sorted(face for face in self.periodic_faces if face in touched)
        if cut and (closed_winding or any(face in self.antiperiodic_faces for face in cut)):
            reason = ('a closed winding cannot continue into the next sector' if closed_winding else
                      'across an antiperiodic cut its continuation would carry the opposite current, which one coil '
                      'cannot')
            raise ValueError(f"{self.type_label} '{self.name}': coil '{name}' reaches the periodic / sector cut "
                             f"{', '.join(cut)}: {reason}. Draw the coil sides inside the sector (each copy is then "
                             'its own coil side), or choose the sector cut between coil sides')
        periodic = self.sector_factor if cut else 1
        reached = [face for face in self.mirror_faces if face in touched]
        odd = [face for face in reached if self.mirror_faces[face] < 0]
        if solid and odd:
            raise ValueError(f"{self.type_label} '{self.name}': solid conductor '{name}' reaches the mirror plane(s) "
                             f"{', '.join(odd)}, where magnetic insulation makes A (and the conductor's current) odd: "
                             'its image would carry the opposite current at the opposite voltage, which one conductor '
                             'cannot. Keep the conductor off the plane (then its image is a separate conductor), or '
                             'use a symmetry face there')
        return touch_factor(self.mirror_faces, reached) * periodic


def tensor_touched_faces(mask) -> set:
    """Outer faces whose window edge layer holds a True cell of the host bool window mask (2D: x / y faces, 3D also
    z)."""
    mask = np.asarray(mask, dtype=bool)
    touched = set()
    for face in FACES_3D[:2 * mask.ndim]:
        layer = np.take(mask, 0 if face.endswith('lo') else -1, axis='xyz'.index(face[0]))
        if bool(layer.any()):
            touched.add(face)
    return touched


def element_touched_faces(elements, owners_by_face) -> set:
    """Outer faces with a boundary entity owned by a True element of the host bool (n_elements,) mask;
    owners_by_face: {face: int owner array of its window-boundary edges / faces (-1 = none)}."""
    elements = np.asarray(elements, dtype=bool)
    touched = set()
    for face, owners in owners_by_face.items():
        owners = np.asarray(owners).ravel()
        owners = owners[owners >= 0]
        if owners.size and bool(elements[owners].any()):
            touched.add(face)
    return touched
