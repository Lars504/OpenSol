"""Where light from the file of another model lies in the model of the solid: the offset, the mirror images that make
the whole light out of the drawn part, and which of them the drawn part of the solid meets (host numpy)."""
# A point x of the light lies at y = s x + d in the solid's coordinates, s = +-1 per axis (a Placement). The coupling of
# the whole bodies is I_whole / U_whole. Per axis, by who has a mirror plane across it:
#   the light only: the solid is drawn on both sides, so x and its image both count: 2 images, U = 2 U_drawn;
#   both, at the same place: the drawn parts pair up, I_whole / U_whole = I_drawn / U_drawn: 1 image (the reflected one
#     when the two models drew opposite sides), U = U_drawn;
#   the solid only: the light beyond the plane meets the image of the solid, whose vibrations are even about the plane:
#     2 images, each cut at the plane, U = U_drawn;
#   nobody: 1 image.
# m_eff is the whole solid's in every case (mirror_factor). Planes at different places, or two of them across one axis
# that the other model does not have, mean a row of copies without an end: refused.
import itertools
import math
from dataclasses import dataclass

import numpy as np

PLANE_RTOL = 1e-6             # x the largest side of the solid's window: two mirror planes at one place


@dataclass(frozen=True)
class Placement:
    """y = signs x + offset [m] (3 axes) of the light in the solid's coordinates; cuts: ((axis, position [m], +1 the
    drawn part of the solid lies above it, -1 below), ...)."""
    signs: tuple
    offset: tuple
    cuts: tuple = ()

    def points(self, points) -> np.ndarray:
        """(..., 3) points of the light in the solid's coordinates."""
        return np.asarray(points, dtype=np.float64) * np.array(self.signs) + np.array(self.offset)

    def box(self, lower, upper) -> tuple:
        """(lower, upper) in the light's coordinates of a box of the solid."""
        signs, offset = np.array(self.signs), np.array(self.offset)
        ends = np.stack([signs * (np.asarray(lower) - offset), signs * (np.asarray(upper) - offset)])
        return ends.min(axis=0), ends.max(axis=0)

    def drawn(self, points) -> np.ndarray:
        """Bool per point (n, 3) of the light: on the drawn side of every cut."""
        inside = np.ones(len(points), dtype=bool)
        for axis, position, side in self.cuts:
            inside &= side * (self.signs[axis] * points[:, axis] + self.offset[axis] - position) >= 0.0
        return inside

    @property
    def shear_signs(self) -> np.ndarray:
        """(3,) of the yz, xz, xy components of a tensor under the reflection."""
        x, y, z = self.signs
        return np.array([y * z, x * z, x * y], dtype=np.float64)


IDENTITY = Placement((1.0, 1.0, 1.0), (0.0, 0.0, 0.0))


def light_placements(planes, offset, window, faces) -> tuple:
    """([Placement], factor of the energy of the light) of light with the mirror planes [{'axis', 'side', 'position'}]
    in its own coordinates, moved by offset (3,) [m], against a solid drawn in window (x0, y0, z0, x1, y1, z1) [m] whose
    model has mirror planes on `faces` ('x_lo' ...); ValueError where they do not fit (header)."""
    slack = PLANE_RTOL * max(window[axis + 3] - window[axis] for axis in range(3))
    choices, factor = [], 1.0
    for axis, name in enumerate('xyz'):
        shift = float(offset[axis])
        if not math.isfinite(shift):
            raise ValueError(f'light_offset_{name} is {shift}')
        light = sorted((plane['position'] + shift, plane['side']) for plane in planes if plane['axis'] == name)
        solid = sorted((float(window[axis + (3 if side == 'hi' else 0)]), side) for side in ('lo', 'hi')
                       if f'{name}_{side}' in faces)
        same = len(light) == len(solid) and all(abs(own[0] - other[0]) <= slack for own, other in zip(light, solid))
        if max(len(light), len(solid)) > 1:
            if not same:
                raise ValueError(_ROW_TEXT.format(axis=name, light=_planes_text(light), solid=_planes_text(solid)))
            choices.append([(1.0, shift, None)])
        elif light and solid:
            if not same:
                raise ValueError(f'the light has {_planes_text(light)} across {name}, the solid {_planes_text(solid)}: '
                                 f'light_offset_{name} = {shift + solid[0][0] - light[0][0]:.9g} m puts the two at one '
                                 'place; a structure with both would be a row of copies without an end')
            position = light[0][0]
            choices.append([(1.0, shift, None) if light[0][1] == solid[0][1] else (-1.0, 2.0 * position - shift, None)])
        elif light or solid:
            position, side = (light or solid)[0]
            cut = (axis, position, 1.0 if side == 'lo' else -1.0) if solid else None
            choices.append([(1.0, shift, cut), (-1.0, 2.0 * position - shift, cut)])
            factor *= 2.0 if light else 1.0
        else:
            choices.append([(1.0, shift, None)])
    return ([Placement(tuple(part[0] for part in parts), tuple(part[1] for part in parts),
                       tuple(part[2] for part in parts if part[2] is not None))
             for parts in itertools.product(*choices)], factor)


_ROW_TEXT = ('two mirror planes across {axis} repeat what lies between them without an end, so the light and the solid '
             'need the same two: the light has {light}, the solid {solid} (in the coordinates of the solid)')


def _planes_text(planes) -> str:
    return ' and '.join(f'a mirror plane at {position:.6g} m' for position, _ in planes) or 'no mirror plane'
