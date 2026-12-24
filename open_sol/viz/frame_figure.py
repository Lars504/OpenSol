"""PNG line drawing of a frame_shape result (extras figure 'frame', physics/mechanics/definition_frame.py): the
undeformed members grey and the deformed shape (Hermite cubic curves through the element end displacements and
rotations, linear along the member and on truss bars) magnified to a visible size and coloured by the true |u|; a
large_rotation result (deformed_axes, end_rotations) at its true size, the curves on the turned chords;
plane frames in their plane, space frames in mplot3d. A released (pinned) member end is drawn with the rotation of its
node, not its own released rotation."""
import numpy as np

SAMPLES = 9                  # points per element along a deformed curve
DEFORMED_FRACTION = 0.1      # drawn peak displacement / frame size
UNDEFORMED_COLOR = '#B0B0B0'


def frame_curves(result, samples=SAMPLES) -> tuple:
    """(undeformed segments (m, 2, 3), deformed sample offsets (m, samples, 3) global [m] at true scale, sample bases
    (m, samples, 3) on the undeformed members) of a frame_shape result."""
    nodes = np.asarray(result['nodes'], dtype=np.float64).reshape(-1, 3)
    segments = np.asarray(result['segments'], dtype=np.int64).reshape(-1, 2)
    displacement = np.asarray(result['displacement'], dtype=np.float64).reshape(-1, 6)
    axes = np.asarray(result['local_axes'], dtype=np.float64).reshape(-1, 3, 3)
    start, end = nodes[segments[:, 0]], nodes[segments[:, 1]]
    length = np.linalg.norm(end - start, axis=1)[:, None]
    ends = displacement[segments]                                          # (m, 2, 6) global
    moves = np.einsum('mai,mpi->mpa', axes, ends[:, :, :3])                # local (u, v, w) at both ends
    turns = np.einsum('mai,mpi->mpa', axes, ends[:, :, 3:])                # local (theta_x, theta_y, theta_z)
    truss = np.asarray(result.get('truss', np.zeros(len(segments), dtype=bool)), dtype=bool).reshape(-1)
    turns[truss] = 0.0
    xi = np.linspace(0.0, 1.0, samples)[None, :]
    h1, h3 = 1.0 - 3.0 * xi ** 2 + 2.0 * xi ** 3, 3.0 * xi ** 2 - 2.0 * xi ** 3
    h2, h4 = length * (xi - 2.0 * xi ** 2 + xi ** 3), length * (xi ** 3 - xi ** 2)
    u = (1.0 - xi) * moves[:, :1, 0] + xi * moves[:, 1:, 0]
    v = h1 * moves[:, :1, 1] + h2 * turns[:, :1, 2] + h3 * moves[:, 1:, 1] + h4 * turns[:, 1:, 2]
    w = h1 * moves[:, :1, 2] - h2 * turns[:, :1, 1] + h3 * moves[:, 1:, 2] - h4 * turns[:, 1:, 1]
    offsets = np.einsum('mai,msa->msi', axes, np.stack([u, v, w], axis=2))
    bases = start[:, None, :] + xi[:, :, None] * (end - start)[:, None, :]
    if 'deformed_axes' in result:
        turned = np.asarray(result['deformed_axes'], dtype=np.float64).reshape(-1, 3, 3)
        turns = np.asarray(result['end_rotations'], dtype=np.float64).reshape(-1, 2, 3)
        v = h2 * turns[:, :1, 2] + h4 * turns[:, 1:, 2]
        w = -h2 * turns[:, :1, 1] - h4 * turns[:, 1:, 1]
        chord = (1.0 - xi)[:, :, None] * ends[:, :1, :3] + xi[:, :, None] * ends[:, 1:, :3]
        offsets = chord + v[:, :, None] * turned[:, None, 1] + w[:, :, None] * turned[:, None, 2]
    return np.stack([start, end], axis=1), offsets, bases


def draw_frame_figure(fig, result, title='') -> None:
    """Draw a frame_shape result on fig (one axes; 3D for space frames) with a |u| colour bar."""
    from matplotlib.collections import LineCollection
    from matplotlib.colors import Normalize
    undeformed, offsets, bases = frame_curves(result)
    space = bool(int(result.get('space', 0)))
    dims = 3 if space else 2
    points = undeformed.reshape(-1, 3)
    size = float(np.max(np.ptp(points, axis=0))) if points.size else 1.0
    size = size if size > 0.0 else 1.0
    magnitude = np.linalg.norm(offsets, axis=2)                            # (m, samples) true |u| [m]
    peak = float(magnitude.max()) if magnitude.size else 0.0
    scale = DEFORMED_FRACTION * size / peak if peak > 0.0 else 0.0
    if 'deformed_axes' in result:
        scale = 1.0
    curves = bases + scale * offsets
    pieces = np.stack([curves[:, :-1, :dims], curves[:, 1:, :dims]], axis=2).reshape(-1, 2, dims)
    colors = (0.5 * (magnitude[:, :-1] + magnitude[:, 1:])).reshape(-1)
    norm = Normalize(0.0, peak if peak > 0.0 else 1.0)
    if space:
        from mpl_toolkits.mplot3d.art3d import Line3DCollection
        ax = fig.add_subplot(projection='3d')
        ax.add_collection3d(Line3DCollection(undeformed, colors=UNDEFORMED_COLOR, linewidths=1.0))
        deformed = Line3DCollection(pieces, cmap='viridis', norm=norm, linewidths=2.0)
        deformed.set_array(colors)
        ax.add_collection3d(deformed)
        every = np.concatenate([points, curves.reshape(-1, 3)])
        low, high = every.min(axis=0), every.max(axis=0)
        span = np.maximum(high - low, 1e-3 * size)
        centre = 0.5 * (low + high)
        ax.set_xlim(centre[0] - 0.5 * span[0], centre[0] + 0.5 * span[0])
        ax.set_ylim(centre[1] - 0.5 * span[1], centre[1] + 0.5 * span[1])
        ax.set_zlim(centre[2] - 0.5 * span[2], centre[2] + 0.5 * span[2])
        ax.set_box_aspect(tuple(span))
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        ax.set_zlabel('z (m)')
    else:
        ax = fig.add_subplot()
        ax.add_collection(LineCollection(undeformed[:, :, :2], colors=UNDEFORMED_COLOR, linewidths=1.0))
        deformed = LineCollection(pieces, cmap='viridis', norm=norm, linewidths=2.0)
        deformed.set_array(colors)
        ax.add_collection(deformed)
        ax.autoscale_view()
        ax.set_aspect('equal', adjustable='datalim')
        ax.margins(0.05)
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
    fig.colorbar(deformed, ax=ax, label='|u| (m)', shrink=0.8)
    parts = [title or 'Frame shape', str(result.get('state_label', '')),
             f'deformation x {scale:.3g}' if scale > 0.0 else 'no deformation']
    ax.set_title('  |  '.join(part for part in parts if part))
