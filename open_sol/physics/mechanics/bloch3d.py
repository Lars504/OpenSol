"""Bloch / Floquet unit cells of the tetrahedra solid: the periodic identification of the periodic
axes on the full-mesh scalar map, its vector / coupled (block layout) masters, the prolongation x = P x_r over the free
masters, the bodies the pieces of a solid form across the periodic faces (periodic_bodies: which rigid motions stay)
and the dofs on periodic faces. Host numpy."""
# fem.dofs3d.bloch_masters (the em3d convention): each hi-side dof stands for its lo-side partner times e^{-j k L} per
# crossed period, u(x + L) = u(x) e^{-j k L} with exp(+j omega t); the three u components and phi share the scalar
# dof's master and phase. The test space is the conjugate one, so K_r = P^H K P and M_r = P^H M P: complex Hermitian,
# real symmetric when every phase is +-1 (k L a multiple of pi). A master is fixed with any dof it stands for (a support
# on either side). The displacement is tied between solid and solid only (between_solid, called by every assembly): a
# solid face opposite a void is a free surface of the periodic medium; tied to a dof of no solid element it would be
# held at 0. The potential, which the void carries too, keeps every tie.
# Rigid motions t + w x x of a body, the pieces of the solid joined through the ties: a path through the solid from a
# point to its own image g away (a winding) asks e^{-j k.g} (t + w x x) = t + w x (x + g) for every x: no motion with a
# phase != 1, else w x g = 0. A body without a winding (an island, also one cut in two by a face) keeps all of them at
# any k. A constant potential is a Bloch state at a trivial phase, so a piezoelectric cell needs a ground electrode only
# then. The 2D cells (bloch2d) are BlochCell3Ds with z never periodic; P = fem.dofs.bloch_prolongation of
# vector_masters / coupled_masters.
from dataclasses import dataclass, replace

import numpy as np

from ...fem.dofs3d import bloch_masters

AXES = ('x', 'y', 'z')
_PHASE_TOLERANCE = 1e-12   # |e^{-j k.g} - 1| below which a winding g counts as phase 1


@dataclass(frozen=True, eq=False)
class BlochCell3D:
    """Periodic identification of one assembly's scalar map: master (n,) int64, phase (n,) (float64 when every phase
    is real, else complex128) of the displacement, wavenumbers (kx, ky, kz) [rad/m] (0 off the periodic axes), periodic
    (3,) bool, trivial = every periodic phase is 1 (a constant potential is a Bloch state), extents (3,) the periods [m]
    (1 off the periodic axes); face_master, face_phase: the ties of every dof on the periodic faces, which the potential
    keeps (None: those of the displacement, before between_solid)."""
    master: np.ndarray
    phase: np.ndarray
    wavenumbers: tuple
    periodic: tuple
    trivial: bool
    extents: tuple
    face_master: np.ndarray | None = None
    face_phase: np.ndarray | None = None

    @property
    def potential_ties(self) -> tuple:
        """(master, phase) of the potential."""
        return (self.master, self.phase) if self.face_master is None else (self.face_master, self.face_phase)

    @property
    def on_periodic_faces(self) -> np.ndarray:
        """Bool per scalar dof standing for another or stood for (a dof on a periodic face)."""
        master, _ = self.potential_ties
        moved = master != np.arange(master.size)
        marked = moved.copy()
        marked[master[moved]] = True
        return marked

    def between_solid(self, solid) -> 'BlochCell3D':
        """The cell whose displacement ties join the dofs `solid` (n,) bool only (those of the solid elements): images
        of a dof off the solid stand for the first solid one among them (its phase taken out), a lone one for itself,
        and so does every dof off the solid."""
        solid = np.asarray(solid, dtype=bool)
        face_master, face_phase = self.potential_ties
        members = np.flatnonzero(solid)
        roots = face_master[members]
        first = np.full(face_master.size, -1, dtype=np.int64)
        first[roots[::-1]] = members[::-1]          # the lowest solid member of every tied set
        first[roots[solid[roots]]] = roots[solid[roots]]   # its master where that one is solid
        master = np.arange(face_master.size, dtype=np.int64)
        master[members] = first[roots]
        phase = np.ones_like(face_phase)
        tied = members[master[members] != members]
        phase[tied] = face_phase[tied] * np.conj(face_phase[master[tied]])
        return replace(self, master=master, phase=phase, face_master=face_master, face_phase=face_phase)

    def on_solid_map(self, ids) -> 'BlochCell3D':
        """between_solid of the dofs ids (m,), renumbered to them: the cell of a solid's own dof map."""
        solid = np.zeros(self.master.size, dtype=bool)
        solid[ids] = True
        cell = self.between_solid(solid)
        position = np.full(solid.size, -1, dtype=np.int64)
        position[ids] = np.arange(len(ids))
        return replace(cell, master=position[cell.master[ids]], phase=cell.phase[ids], face_master=None,
                       face_phase=None)

    def vector_masters(self, components=3, potential=False) -> tuple:
        """(master, phase) over the interleaved dofs (dof = components d + component); potential: the last component is
        the potential."""
        offsets = np.arange(components, dtype=np.int64)
        master = components * self.master[:, None] + offsets
        phase = np.repeat(self.phase[:, None], components, axis=1)
        if potential:
            ties = self.potential_ties
            master[:, -1], phase[:, -1] = components * ties[0] + components - 1, ties[1]
        return master.reshape(-1), phase.reshape(-1)

    def coupled_masters(self, components=3) -> tuple:
        """(master, phase) over the coupled block layout [u (components n, interleaved) | phi (n)]."""
        vector_master, vector_phase = self.vector_masters(components)
        master, phase = self.potential_ties
        return (np.concatenate([vector_master, components * master.size + master]),
                np.concatenate([vector_phase, phase]))

    def text(self) -> str:
        """'k_x = 1.2e+06 rad/m, ...' of the periodic axes."""
        return ', '.join(f'k_{axis} = {self.wavenumbers[index]:.6g} rad/m' for index, axis in enumerate(AXES)
                         if self.periodic[index])


def bloch_cell_3d(dofs, periodic, wavenumbers) -> BlochCell3D:
    """BlochCell3D of a Lagrange DofMap3D for periodic (3,) bool axes and wavenumbers (kx, ky, kz) [rad/m]; ValueError
    when the two sides of a periodic axis are meshed differently."""
    periodic = tuple(bool(value) for value in periodic)
    wavenumbers = tuple(float(value) if periodic[index] else 0.0 for index, value in enumerate(wavenumbers))
    master, phase = bloch_masters(dofs, {axis: wavenumbers[axis] for axis in range(3) if periodic[axis]})
    if not np.any(phase.imag):
        phase = np.ascontiguousarray(phase.real)
    trivial = bool(np.all(phase == 1.0))
    bounds = dofs.mesh.bounds
    extents = tuple(float(bounds[3 + axis] - bounds[axis]) if periodic[axis] else 1.0 for axis in range(3))
    return BlochCell3D(master=master, phase=phase, wavenumbers=wavenumbers, periodic=periodic, trivial=trivial,
                       extents=extents)


# ---- bodies across the periodic faces ----
@dataclass(frozen=True, eq=False)
class PeriodicBodies:
    """body (n,) int64: the body of each scalar dof (0-based, -1 off the solid); offset (n, d) [m]: what its piece is
    moved by so that the body hangs together; windings: per body the vectors (m, d) [m] from a point to its own images
    through the solid (m = 0: an island); locked (n_bodies,) bool: a winding has a phase != 1, so no rigid motion is
    left."""
    body: np.ndarray
    offset: np.ndarray
    windings: list
    locked: np.ndarray

    def free_scalar_translations(self, held) -> int:
        """Bodies that a uniform shift of a scalar unknown (the antiplane u_z) leaves free; held (n,) bool."""
        blocked = self.locked.copy()
        blocked[self.body[np.asarray(held, dtype=bool) & (self.body >= 0)]] = True
        return int(np.count_nonzero(~blocked))


def periodic_bodies(pieces, cell, points) -> PeriodicBodies:
    """PeriodicBodies of the pieces of a solid ((n,) int labels per scalar dof, joined without the ties; < 0 off the
    solid) under the displacement ties of `cell`; points (n, 2 | 3) of the dofs [m]."""
    pieces = np.asarray(pieces, dtype=np.int64)
    inside = pieces >= 0
    names, compact = np.unique(pieces[inside], return_inverse=True)
    label = np.full(pieces.size, -1, dtype=np.int64)
    label[inside] = compact
    extents = np.asarray(cell.extents)[:points.shape[1]]
    moved = np.flatnonzero(cell.master != np.arange(pieces.size))
    steps = np.rint((points[moved] - points[cell.master[moved]]) / extents).astype(np.int64)
    neighbours = [[] for _ in names]
    for piece, other, *step in np.unique(np.column_stack([label[moved], label[cell.master[moved]], steps]),
                                         axis=0).tolist():   # `other` moved by +step continues `piece`
        neighbours[piece].append((other, np.array(step)))
        neighbours[other].append((piece, -np.array(step)))
    body_of = np.full(names.size, -1, dtype=np.int64)
    place = np.zeros((names.size, points.shape[1]), dtype=np.int64)   # periods each piece is moved by
    windings, locked = [], []
    turns = np.asarray(cell.wavenumbers)[:points.shape[1]] * extents   # k L per axis
    for start in range(names.size):
        if body_of[start] >= 0:
            continue
        body_of[start], queue, loops = len(windings), [start], set()
        while queue:
            piece = queue.pop()
            for other, step in neighbours[piece]:
                target = place[piece] + step
                if body_of[other] < 0:
                    body_of[other], place[other] = body_of[start], target
                    queue.append(other)
                elif (target != place[other]).any():
                    loops.add(tuple((target - place[other]).tolist()))
        found = np.array(sorted(loops), dtype=np.int64).reshape(-1, points.shape[1])
        windings.append(found * extents)
        locked.append(bool((np.abs(np.exp(-1j * (found @ turns)) - 1.0) > _PHASE_TOLERANCE).any()))
    body = np.full(pieces.size, -1, dtype=np.int64)
    body[inside] = body_of[compact]
    offset = np.zeros(points.shape)
    offset[inside] = place[compact] * extents
    return PeriodicBodies(body=body, offset=offset, windings=windings, locked=np.array(locked, dtype=bool))

