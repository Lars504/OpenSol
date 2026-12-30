"""How a picture of a helium film looks, for the print figures and the film page alike: colours, vortex marks, the
lifted and turned surface; the scene itself (core.film_scene, exported from here too) and two made-up ones. numpy
only."""
import math

import numpy as np

from ..core.film_scene import (ABSENT, FREE, KINDS, MASS_NOTE, NOT_DRAWN, NOT_JOINED, PATTERNS, ROUGH, ROUGH_ROUND, FilmBody,
                               FilmCorner, FilmCurrent, FilmMirror, FilmMovingFlow, FilmPin, FilmScene, FilmSnapshots, FilmTrap, FilmVortex,
                               FilmVortexEnergy, FilmVortexSignal, FilmWave, wave_direction, wave_values)

__all__ = ['ABSENT', 'FREE', 'KINDS', 'MASS_NOTE', 'NOT_DRAWN', 'NOT_JOINED', 'PATTERNS', 'ROUGH', 'ROUGH_ROUND', 'FilmBody', 'FilmCorner',
           'FilmCurrent', 'FilmMirror', 'FilmMovingFlow', 'FilmPin', 'FilmScene', 'FilmSnapshots', 'FilmTrap', 'FilmVortex',
           'FilmVortexEnergy', 'FilmVortexSignal', 'FilmWave', 'wave_direction', 'wave_values', 'surface_points', 'turned',
           'turned_cells', 'synthetic_disk', 'synthetic_sphere']

# One look for figures and page: light to dark = thin to thick, blue - grey - red = trough - rest - crest; the two
# turning senses differ in colour and in shape (circle '+', square '-').
THICKNESS_COLORS = ('#e3f0fd', '#b6d5f8', '#84b9f3', '#519ced', '#257de0', '#1757ac', '#0e3d7e')
WAVE_COLORS = ('#0e3d7e', '#257de0', '#84b9f3', '#efefef', '#f4a09a', '#dc3c3d', '#8a1420')
SPEED_COLORS = ('#f6f7f9', '#dde1e7', '#bfc6d0', '#9aa4b2', '#727e8f', '#4c5868', '#28313d')   # vortex marks stand out
WARMTH_COLORS = ('#fbf7f4', '#f7e3d6', '#efc3b2', '#df9592', '#bf6080', '#873a6e', '#4a1f4f')   # of the temperature
BULK_COLOR = '#056670'           # helium in bulk (holes full of it): far beyond every scale, so a colour of no scale
ENERGY_COLORS = ('#21124f', '#46338a', '#7462b8', '#a99cd8', '#d9d2f0', '#faf8ff')     # of a vortex: dark holds it
ENERGY_BELOW = '#b4b6b9'         # below the deepest trap: where the film ends, no trap
LIGHT_COLOR = '#eda400'          # bright spots of a light_pattern
VORTEX_COLORS = {1: '#f47230', -1: '#00a888'}
VORTEX_SHAPES = {1: 'circle', -1: 'square'}
VORTEX_TURNS = {1: 'counter-clockwise', -1: 'clockwise'}         # seen from the helium (from +z on an outline)


def surface_points(scene, height, lift):
    """(n, 3) places of the free surface for heights (n,) [m] above the solid, drawn `lift` times as high."""
    return scene.positions + (lift * np.asarray(height, dtype=np.float64))[:, None] * scene.normals


def turned(points, phi):
    """Points or vectors (n, 3) of the half plane phi = 0 turned around z: (len(phi), n, 3)."""
    phi, points = np.atleast_1d(phi), np.asarray(points, dtype=np.float64)
    c, s = np.cos(phi)[:, None], np.sin(phi)[:, None]
    x, y, z = points.T
    return np.stack([c * x - s * y, s * x + c * y, np.broadcast_to(z, c.shape[:1] + z.shape)], axis=-1)


def turned_cells(segments, n_nodes, n_phi, closed=True) -> np.ndarray:
    """Triangles (.., 3) of the surface that segments (t, 2) sweep over n_phi azimuths, nodes numbered
    i_phi * n_nodes + node as turned() orders them; closed: the last azimuth joins the first."""
    segments = np.asarray(segments)
    here = np.arange(n_phi if closed else n_phi - 1)[:, None] * n_nodes
    there = (np.arange(len(here)) + 1)[:, None] % n_phi * n_nodes
    a, b = here + segments[:, 0], here + segments[:, 1]
    c, d = there + segments[:, 1], there + segments[:, 0]
    return np.concatenate([np.stack([a, b, c], axis=-1).reshape(-1, 3), np.stack([a, c, d], axis=-1).reshape(-1, 3)])


# ---- small made-up scenes for tests and for working on the pictures ----
def synthetic_disk(rings=24, radius=10e-6, thickness=20e-9) -> FilmScene:
    """A coated disk (planar): the lowest J1-like wave, a free vortex with its path, a clockwise pinned one."""
    points, cells = [[0.0, 0.0]], []
    for ring in range(1, rings + 1):
        phi = 2.0 * math.pi * np.arange(6 * ring) / (6 * ring)
        points.extend(np.stack([np.cos(phi), np.sin(phi)], axis=1) * radius * ring / rings)
        inner, outer = 3 * (ring - 1) * (ring - 2) + 1 if ring > 1 else 0, 3 * ring * (ring - 1) + 1
        n_in, n_out = max(6 * (ring - 1), 1), 6 * ring
        for side in range(6):
            for k in range(ring):
                o, i = side * ring + k, side * (ring - 1) + k
                cells.append((inner + i % n_in, outer + o, outer + (o + 1) % n_out))
                if k < ring - 1:
                    cells.append((inner + i % n_in, outer + (o + 1) % n_out, inner + (i + 1) % n_in))
    xy = np.array(points)
    r, phi = np.hypot(*xy.T), np.arctan2(xy[:, 1], xy[:, 0])
    eta = np.sin(0.5 * math.pi * r / radius) * np.cos(phi)
    kappa, core = 9.97e-8, 0.03 * radius
    flow = np.zeros((len(xy), 3))
    places = np.array([[0.35, 0.1], [-0.3, -0.35]]) * radius
    for place, sign in zip(places, (1, -1)):
        dx, dy = (xy - place).T
        speed = sign * kappa / (2.0 * math.pi) / (dx ** 2 + dy ** 2 + core ** 2)
        flow[:, 0] -= speed * dy
        flow[:, 1] += speed * dx
    turn = np.linspace(0.0, 1.2, 40)
    path = np.zeros((40, 3))
    path[:, 0], path[:, 1] = (np.cos(turn) * places[0, 0] - np.sin(turn) * places[0, 1],
                              np.sin(turn) * places[0, 0] + np.cos(turn) * places[0, 1])
    flat = np.column_stack([xy, np.zeros(len(xy))])
    phases = 2.0 * math.pi * np.arange(12) / 12
    return FilmScene(
        kind='planar', positions=flat, cells=np.array(cells), normals=np.tile([0.0, 0.0, 1.0], (len(xy), 1)),
        thickness=thickness * (1.0 - 0.15 * (r / radius) ** 2), flow=flow, critical_speed=6.0,
        waves=[FilmWave(1, 2.0e5, eta.astype(complex) / np.abs(eta).max(), 'wave 1', q_factor=5000.0,
                        effective_mass=1e-15, g0=12.0,
                        velocity=np.column_stack([1j * eta, 0.0 * eta, 0.0 * eta]) * 1e8)],
        snapshots=FilmSnapshots(phases / (2.0 * math.pi * 2.0e5),
                                thickness * (1.0 + 0.1 * np.cos(phases)[:, None] * eta[None, :])),
        vortices=[FilmVortex(np.append(places[0], 0.0), 1, label='vortex 1', path=path,
                             path_times=np.linspace(0.0, 1e-3, 40)),
                  FilmVortex(np.append(places[1], 0.0), -1, pinned=True, hole='site 1', label='vortex 2')],
        title='Synthetic disk', notes=['A made-up scene for tests'])


def synthetic_sphere(order=2, segments=48, radius=5e-6, thickness=15e-9) -> FilmScene:
    """A coated sphere (outline) with one travelling wave of azimuthal order `order` and a current around the axis."""
    angle = math.pi * np.arange(segments + 1) / segments                                      # 0: lower pole
    normals = np.column_stack([np.sin(angle), np.zeros_like(angle), -np.cos(angle)])
    positions = radius * normals
    chain = np.column_stack([np.arange(segments), np.arange(1, segments + 1)])
    inside = np.vstack([positions, np.zeros((1, 3))])
    eta = np.sin(angle) ** max(order, 1)
    ring = np.zeros_like(positions)
    ring[:, 1] = 9.97e-8 / (2.0 * math.pi * np.maximum(positions[:, 0], 0.05 * radius))
    fan = np.column_stack([np.full(segments, segments + 1), chain])
    return FilmScene(
        kind='outline', positions=positions, cells=chain, normals=normals, thickness=np.full(segments + 1, thickness),
        azimuthal_order=order, flow=ring, critical_speed=8.0,
        bodies=[FilmBody('sphere', inside, fan, chain, 'silicon_dioxide')],
        waves=[FilmWave(1, 1.5e5, eta.astype(complex) / eta.max(), 'wave 1', q_factor=2000.0)],
        currents=[FilmCurrent('1 quantum around the axis', 1, 9.97e-8, np.array([0.0, 0.0, radius]), 0.05 * radius)],
        title=f'Synthetic sphere, order {order}', notes=['A made-up scene for tests'])
