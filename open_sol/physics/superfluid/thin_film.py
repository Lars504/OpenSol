"""Where a film is too thick for the thin-film equations: against the bend of its wall, the body under it, the gap in
front of it and its own width. Texts for the solver."""
# What the equations drop. Bend: a film h on a wall of curvatures kappa_1, kappa_2 holds h (1 - (kappa_1 + kappa_2) h
# / 2) per area (> 0: hollow), and the attraction of a bent wall differs by the same order. Body: a slab of thickness d
# attracts with alpha (1 / h^3 - 1 / (h + d)^3). Gap: a like wall across the gap g pulls back with alpha / (g - h)^3.
# Width: the flow in a wave of wave number k is the same at every height only for (k h)^2 / 3 << 1; the longest wave has k ~
# 2 / radius.
import math

import numpy as np

BEND_SHARE = 0.1                           # thickness / radius of the wall or of the film above which a warning follows
PULL_SHARE = 0.05                          # the same for the attraction that is left out / that of the wall
_REACH = 1.0 + PULL_SHARE ** (-1.0 / 3.0)  # gap / thickness at PULL_SHARE; a body: one less
_OPPOSITE = -0.9                           # n_i . n_j below which two faces are parallel and look at each other


def thickness_texts(space, coated, thickness, areas, bends, mirror_axes, place) -> list:
    """[(key, text)] of a film at rest. coated: bool per film element (no free surface); thickness [m] and bends
    (largest |curvature|) [1/m] per element; areas [m^2] of the parts (a line: [m]); place(point) -> text."""
    texts, height = [], thickness[coated]
    share = height * bends[coated]
    if share.size and share.max() > BEND_SHARE:
        worst = int(np.argmax(share))
        where = place(space.points[np.flatnonzero(coated)[worst]].mean(axis=0))
        texts.append(('bend', f'the film is {height[worst]:.3g} m thick on a wall of radius {height[worst] / share[worst]:.3g} '
                              f'm near {where}. {_dropped(share[worst])}'))
    if space.kind in ('outline', 'surface'):
        return texts + _facing_texts(space, coated, height, mirror_axes, place)
    radius = 0.5 * areas if space.kind == 'line' else np.sqrt(areas / math.pi)
    volumes = np.bincount(space.component_of_element[coated], weights=(space.element_areas * thickness)[coated],
                          minlength=len(areas))
    width = volumes / areas / radius
    if width.max() > BEND_SHARE:
        worst = int(np.argmax(width))
        texts.append(('width', f'film part {worst + 1} is {volumes[worst] / areas[worst]:.3g} m thick and only '
                               f'{2.0 * radius[worst]:.3g} m wide. {_dropped(width[worst])}'))
    return texts


def _dropped(share) -> str:
    return (f'The thin-film equations leave out terms of about thickness / radius, {100.0 * share:.0f} % here, in '
            'volume, mass and frequency. Take less helium or a larger body')


def _facing_texts(space, coated, height, mirror_axes, place) -> list:
    """Of flat faces: the body behind the film and the gap in front of it."""
    from scipy.spatial import cKDTree
    mesh, elements = space.mesh, np.flatnonzero(coated)
    facets = (mesh.edges if space.kind == 'outline' else mesh.faces)[space.element_entities[elements]]
    corners = mesh.points[facets]
    middles, normals = corners.mean(axis=1), space.normals[elements].mean(axis=1)
    lengths = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=-1).max(axis=1)
    faces = [(middles, normals, height, lengths)]
    for axis in set(mirror_axes):              # half of a body or a gap is drawn: the other face is the mirror image
        for position in np.array(mesh.window)[[axis, axis + middles.shape[1]]]:
            near = np.abs(middles[:, axis] - position) <= _REACH * height
            image, turned = middles[near].copy(), normals[near].copy()
            image[:, axis], turned[:, axis] = 2.0 * position - image[:, axis], -turned[:, axis]
            faces.append((image, turned, height[near], lengths[near]))
    all_middles, all_normals, all_heights, all_lengths = (np.concatenate(part) for part in zip(*faces))
    near = cKDTree(all_middles).query_ball_point(middles, _REACH * height.max() + lengths, workers=-1)
    counts = np.fromiter(map(len, near), dtype=np.int64, count=len(near))
    first = np.repeat(np.arange(len(near)), counts)
    second = np.concatenate([np.asarray(entry, dtype=np.int64) for entry in near])
    chosen = ((all_lengths[second] <= lengths[first] * (1.0 + 1e-9))
              & (np.einsum('kc,kc->k', normals[first], all_normals[second]) < _OPPOSITE))
    first, second = first[chosen], second[chosen]
    apart = all_middles[second] - middles[first]
    distance = np.einsum('kc,kc->k', apart, normals[first])                       # > 0: a gap, < 0: a body
    aside = np.linalg.norm(apart - distance[:, None] * normals[first], axis=1)
    beside = aside < 0.5 * (lengths[first] + all_lengths[second])
    first, distance = first[beside], distance[beside]
    film = np.maximum(height[first], all_heights[second[beside]])
    texts = []
    for key, inside, left, what, change, remedy in (
            ('body', distance < 0.0, film - distance, 'the body under it is only {} m thick: it attracts the film about',
             'less than the thick solid that the run assumes', 'draw a thicker body'),
            ('gap', distance > 2.0 * film, distance - film,        # narrower: the films meet, which is refused
             'the opposite wall is only {} m away: it takes about', 'off the attraction of the wall, which the run leaves out',
             'draw a wider gap')):
        share = np.zeros(len(film))
        share[inside] = (film[inside] / left[inside]) ** 3
        if share.size and share.max() > PULL_SHARE:
            worst = int(np.argmax(share))
            texts.append((key, f'the film is {film[worst]:.3g} m thick near {place(middles[first[worst]])}, where '
                               f'{what.format(format(abs(distance[worst]), ".3g"))} {100.0 * share[worst]:.0f} % {change}. '
                               f'Take less helium or {remedy}'))
    return texts
