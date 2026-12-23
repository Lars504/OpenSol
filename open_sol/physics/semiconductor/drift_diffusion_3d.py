"""Drift-diffusion on the window voxels of a 3D tensor mesh (core.domain3d.Domain3D, Cartesian): DriftDiffusionSystem3D,
the 2D DriftDiffusionSystem's held cells, doping, inputs and outputs on x, y and z faces (flat index (i * wy + j) * wz
+ k, the Domain3D order). Host numpy float64; the Newton core is DriftDiffusionCore."""
import numpy as np

from .drift_diffusion import DriftDiffusionCore, DriftDiffusionSystem


class DriftDiffusionSystem3D(DriftDiffusionSystem):
    """Drift-diffusion on the window voxels of a 3D tensor mesh: interior x, then y, then z faces (face_length = the
    face area [m^2], cell_area = the voxel volume [m^3], so contact currents are in A and gate charges in C). Cartesian
    only; cusolver_qr has no 3D grid order (refused)."""

    # x, y and z faces each tile the window once with their edge volumes (face distance x face area): the edge-based
    # field-driven terms are exact for fields / currents along a grid axis, as in 2D
    supports_field_generation = True

    def __init__(self, dx_window, dy_window, dz_window, label, tolerance=1e-8, max_newton_iterations=50,
                 max_bias_step=0.1, linear_solver=None):
        DriftDiffusionCore.__init__(self, label, tolerance, max_newton_iterations, max_bias_step, linear_solver)
        widths = tuple(np.asarray(width, dtype=np.float64) for width in (dx_window, dy_window, dz_window))
        if any(width.ndim != 1 or width.size < 1 or not np.all(width > 0.0) for width in widths):
            raise ValueError(f'{label()}: 3D window widths must be positive 1D arrays')
        self.dx, self.dy, self.dz = widths
        self.shape = tuple(width.size for width in widths)
        self.n_cells = int(np.prod(self.shape))
        self.axisymmetric = False
        self.cell_area = np.multiply.outer(np.multiply.outer(self.dx, self.dy), self.dz).ravel()   # voxel volume
        self._build_faces()
        self._allocate_cell_inputs()

    def _qr_grid(self, components):
        raise ValueError(f"{self.label()}: back_end 'cusolver_qr' needs a 2D tensor mesh; in 3D use 'auto', "
                         "'scipy_splu' or cuDSS")

    def _build_faces(self):
        """Interior x, y, then z faces (each block in C order of the window with one cell fewer along its axis): lower
        / upper voxel, face area, the two voxel widths along the normal."""
        index = np.arange(self.n_cells).reshape(self.shape)
        widths = (self.dx, self.dy, self.dz)
        lo, hi, area, width_lo, width_hi, axes = [], [], [], [], [], []
        for axis in range(3):
            lower = tuple(slice(None, -1) if other == axis else slice(None) for other in range(3))
            upper = tuple(slice(1, None) if other == axis else slice(None) for other in range(3))
            face_shape = index[lower].shape
            lo.append(index[lower].ravel())
            hi.append(index[upper].ravel())
            # per-axis widths as broadcastable (n, 1, 1) / (1, n, 1) / (1, 1, n) arrays: the normal widths of both
            # voxels, the face area = the product of the other two
            grids = [width.reshape([-1 if other == axis_of else 1 for other in range(3)])
                     for axis_of, width in enumerate(widths)]
            tangential = [grids[other] for other in range(3) if other != axis]
            area.append(np.broadcast_to(tangential[0] * tangential[1], face_shape).ravel())
            width_lo.append(np.broadcast_to(grids[axis][lower], face_shape).ravel())
            width_hi.append(np.broadcast_to(grids[axis][upper], face_shape).ravel())
            axes.append(np.full(lo[-1].size, axis, dtype=np.int64))
        self.face_lo, self.face_hi = np.concatenate(lo), np.concatenate(hi)
        self.face_length = np.concatenate(area)          # face area [m^2] (the 2D 'length' x unit depth)
        self.face_width_lo, self.face_width_hi = np.concatenate(width_lo), np.concatenate(width_hi)
        self.face_distance = 0.5 * (self.face_width_lo + self.face_width_hi)
        self.face_axis = np.concatenate(axes)

    def _outer_faces(self) -> dict:
        index = np.arange(self.n_cells).reshape(self.shape)
        widths, faces = (self.dx, self.dy, self.dz), {}
        for axis, name in enumerate('xyz'):
            first, second = (widths[other] for other in range(3) if other != axis)
            area = np.multiply.outer(first, second).ravel()
            for side, position in (('lo', 0), ('hi', -1)):
                faces[f'{name}_{side}'] = (np.take(index, position, axis=axis).ravel(), area)
        return faces
