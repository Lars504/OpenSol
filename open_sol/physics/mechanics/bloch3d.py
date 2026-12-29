"""Bloch / Floquet unit cells of the tetrahedra solid: the periodic identification of the periodic
axes on the full-mesh scalar map, its vector / coupled (block layout) masters, the prolongation x = P x_r over the free
masters, the bodies the pieces of a solid form across the periodic faces (periodic_bodies: which rigid motions stay),
the gauge of the static solves of a free cell (cell_gauge, 2D too) and the dofs on periodic faces. Host numpy."""
# fem.dofs3d.bloch_masters (the em3d convention): each hi-side dof stands for its lo-side partner times e^{-j k L} per
# crossed period, u(x + L) = u(x) e^{-j k L} with exp(+j omega t); the three u components and phi share the scalar
# dof's master and phase. On a slanted cell (shift != 0, fem.mesh 'slanted cells') the period of axis y is (shift, L_y):
# BlochCell3D.lattice holds the lattice vectors, extents only their diagonal. The test space is the conjugate one, so
# K_r = P^H K P and M_r = P^H M P: complex Hermitian, real symmetric when every phase is +-1 (k L a multiple of pi). A
# master is fixed with any dof it stands for (a support on either side). The displacement is tied between solid and
# solid only (between_solid, called by every assembly): a solid face opposite a void is a free surface of the periodic
# medium; tied to a dof of no solid element it would be held at 0. The potential, which the void carries too, keeps
# every tie.
# Rigid motions t + w x x of a body, the pieces of the solid joined through the ties: a path through the solid from a
# point to its own image g away (a winding) asks e^{-j k.g} (t + w x x) = t + w x (x + g) for every x: no motion with a
# phase != 1, else w x g = 0. A body without a winding (an island, also one cut in two by a face) keeps all of them at
# any k. A constant potential is a Bloch state at a trivial phase, so a piezoelectric cell needs a ground electrode only
# then. The 2D cells (bloch2d) are BlochCell3Ds with z never periodic; P = fem.dofs.bloch_prolongation of
# vector_masters / coupled_masters.
#
# Static state: periodic at phase 1 whatever the phase of the vibration (at_phase_one), the periodic part of u only: the
# mean strain along the periodic axes is 0 (the cell keeps its size). The rigid motions N (orthonormal columns over the
# reduced unknowns) that neither supports nor windings stop make K_r singular, K_r N = 0: K_r x = f has a solution only
# for N^T f = 0, up to N c. CellGauge takes N N^T f out of f (an error where that is a real net load), pins one unknown
# per motion, whose reaction is then 0, and returns the x with N^T x = 0, so no result knows which unknowns are pinned.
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
    shift: float = 0.0   # x part [m] of the period of axis y (fem.mesh 'slanted cells')

    @property
    def lattice(self) -> np.ndarray:
        """(3, 3) [m] the period of each axis as a row (unit vectors off the periodic axes)."""
        rows = np.diag(np.asarray(self.extents, dtype=np.float64))
        rows[1, 0] = self.shift
        return rows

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

    def at_phase_one(self) -> 'BlochCell3D':
        """The same ties at phase 1: the cell of the static state."""
        if self.trivial:
            return self
        ones = np.ones(self.master.size)
        return replace(self, phase=ones, wavenumbers=(0.0, 0.0, 0.0), trivial=True,
                       face_phase=None if self.face_master is None else ones)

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
                       extents=extents, shift=dofs.mesh.periodic_shift)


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
    lattice = cell.lattice[:points.shape[1], :points.shape[1]]
    moved = np.flatnonzero(cell.master != np.arange(pieces.size))
    steps = np.rint((points[moved] - points[cell.master[moved]]) @ np.linalg.inv(lattice)).astype(np.int64)
    neighbours = [[] for _ in names]
    for piece, other, *step in np.unique(np.column_stack([label[moved], label[cell.master[moved]], steps]),
                                         axis=0).tolist():   # `other` moved by +step continues `piece`
        neighbours[piece].append((other, np.array(step)))
        neighbours[other].append((piece, -np.array(step)))
    body_of = np.full(names.size, -1, dtype=np.int64)
    place = np.zeros((names.size, points.shape[1]), dtype=np.int64)   # periods each piece is moved by
    windings, locked = [], []
    turns = lattice @ np.asarray(cell.wavenumbers)[:points.shape[1]]   # k.a per period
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
        windings.append(found @ lattice)
        locked.append(bool((np.abs(np.exp(-1j * (found @ turns)) - 1.0) > _PHASE_TOLERANCE).any()))
    body = np.full(pieces.size, -1, dtype=np.int64)
    body[inside] = body_of[compact]
    offset = np.zeros(points.shape)
    offset[inside] = place[compact] @ lattice
    return PeriodicBodies(body=body, offset=offset, windings=windings, locked=np.array(locked, dtype=bool))



# ---- gauge of the static solves ----
_PIN_TOLERANCE = 1e-9   # smallest / largest pivot of the rigid motions at the pins
_BALANCED, _UNBALANCED = 1e-6, 1e-3   # net load / sum of the |dead load| of a region: silent below, an error above
_LOAD_ROUND_OFF = 1e-10   # of all nodal forces: the forces of a stress (initial, thermal, K u_fix) sum to 0 up to this


def rigid_rows(relative, component) -> np.ndarray:
    """(m, 3 | 6) displacement component of the rigid motions (translations, then the turn about z | w x x) at the
    points relative (m, 2 | 3) to the centre."""
    dimensions = relative.shape[1]
    rows = np.zeros((len(relative), 3 if dimensions == 2 else 6))
    rows[np.arange(len(relative)), component] = 1.0
    if dimensions == 2:
        rows[:, 2] = np.where(component == 0, -relative[:, 1], relative[:, 0])
    else:
        rows[:, 3:] = np.cross(relative, np.eye(3)[component])
    return rows


@dataclass(frozen=True, eq=False)
class CellGauge:
    """Free rigid motions of a static cell over its reduced unknowns (header), the vector dofs `columns`: motions (n_r, m) CSR
    with orthonormal columns, pins (m,) int64 unknowns whose hold stops them, region_of (n_r,) index into `where` (text per region; -1: no
    free motion) and component (n_r,) of each unknown; warn(text) reports a small net load."""
    columns: np.ndarray
    motions: object
    pins: np.ndarray
    region_of: np.ndarray
    component: np.ndarray
    where: tuple
    label: str
    warn: object

    def kept(self, free=None) -> np.ndarray:
        """Bool (n_r,): the unknowns that are solved (free: of these only)."""
        kept = np.ones(self.motions.shape[0], dtype=bool) if free is None else np.array(free, dtype=bool)
        kept[self.pins] = False
        return kept

    def coupled(self, count) -> 'CellGauge':
        """The gauge over the `count` dofs of a coupled system whose first ones are the vector dofs."""
        unknowns = self.columns
        entries = self.motions.tocoo()
        region_of = np.full(count, -1, dtype=np.int64)
        region_of[unknowns] = self.region_of
        component = np.zeros(count, dtype=np.int64)
        component[unknowns] = self.component
        motions = type(entries)((entries.data, (unknowns[entries.row], entries.col)),
                                shape=(count, entries.shape[1])).tocsr()
        return replace(self, columns=np.arange(count), motions=motions, pins=unknowns[self.pins], region_of=region_of,
                       component=component)

    def balanced(self, load, magnitude, dead) -> np.ndarray:
        """The reduced load without its net force and moment along the free motions; magnitude, dead (n_r,) = P^T |f| of
        the full load f and of its body forces and tractions alone (stress terms balance by themselves and would hide
        a net load). ValueError where a net load is more than round-off or the quadrature error of a balanced one."""
        net = self.motions @ (self.motions.T @ load)
        inside = self.region_of >= 0
        count = len(self.where)
        region = self.region_of[inside]
        excess = (np.bincount(region, np.abs(net[inside]), minlength=count)
                  - _LOAD_ROUND_OFF * np.bincount(region, magnitude[inside], minlength=count))
        shares = np.maximum(excess, 0.0) / np.maximum(np.bincount(region, dead[inside], minlength=count), 1e-300)
        worst = int(np.argmax(shares))
        if shares[worst] > _BALANCED:
            here = self.region_of == worst
            force = [float(net[here & (self.component == axis)].sum()) for axis in range(self.component.max() + 1)]
            total = float(dead[here].sum())
            what = (f"net force ({', '.join(f'{value:.4g}' for value in force)})"
                    if max(map(abs, force)) > 0.01 * shares[worst] * total else 'net moment about a free rotation axis')
            text = (f'{self.label}: the loads on {self.where[worst]} do not balance: {what}, {shares[worst]:.2g} of the '
                    f'sum {total:.4g} of their nodal forces (N; 2D without a thickness N/m), along a direction that no '
                    'support holds')
            if shares[worst] > _UNBALANCED:
                raise ValueError(f'{text}, so no static state exists. Balance the body forces and tractions over the '
                                 'cell, or add a support that takes the net force')
            self.warn(f'{text}. It is taken out, spread over the nodes of that region: refine the mesh if the loads '
                      'should balance')
        return load - net

    def centred(self, solution) -> np.ndarray:
        """The solution without its part along the free motions (zero nodal mean of the translations)."""
        return solution - self.motions @ (self.motions.T @ solution)


def cell_gauge(regions, cell, columns, components, label, warn):
    """CellGauge over the reduced unknowns `columns` (vector dof = components x scalar dof + component) of a phase-1
    cell, None when every region is held. regions: (member scalar dofs, null basis (3 | 6, r) of the free rigid motions
    at the scaled points (x - centre) / scale, centre, scale, points) of each solid region. The pins lie at up to 2 d +
    2 extreme nodes of a region, chosen by QR with column pivoting; RuntimeError when they cannot stop its motions."""
    import scipy.linalg
    import scipy.sparse
    column_of = np.full(components * cell.master.size, -1, dtype=np.int64)
    column_of[columns] = np.arange(columns.size)
    region_of = np.full(columns.size, -1, dtype=np.int64)
    blocks, pins, where = [], [], []
    for members, null_basis, centre, scale, points in regions:
        count = null_basis.shape[1]
        if not count:
            continue
        nodes = members[cell.master[members] == members]   # nodes standing for themselves
        dofs = (components * nodes[:, None] + np.arange(components)).reshape(-1)
        dofs = dofs[column_of[dofs] >= 0]
        node, component = np.divmod(dofs, components)
        values = rigid_rows((points[node] - centre) / scale, component) @ null_basis
        coordinates = points[nodes]
        total = coordinates.sum(axis=1)
        picks = np.concatenate([np.argmin(coordinates, axis=0), np.argmax(coordinates, axis=0),
                                [np.argmin(total), np.argmax(total)]])
        candidates = np.flatnonzero(np.isin(node, nodes[picks]))
        if candidates.size >= count:
            _, triangle, pivots = scipy.linalg.qr(values[candidates].T, mode='economic', pivoting=True)
            diagonal = np.abs(np.diag(triangle))
        if candidates.size < count or diagonal[count - 1] <= _PIN_TOLERANCE * diagonal[0]:
            raise RuntimeError(f'{label}: the {candidates.size} free unknowns at the extreme nodes of a periodic '
                               f'region do not stop its {count} free rigid motion(s)')
        unknowns = column_of[dofs]
        region_of[unknowns] = len(where)
        pins.append(unknowns[candidates[pivots[:count]]])
        blocks.append((unknowns, np.linalg.qr(values)[0]))
        low, high = points[members].min(axis=0), points[members].max(axis=0)
        where.append('the solid region ' + ', '.join(f'{axis} {low[index]:.4g} .. {high[index]:.4g} m'
                                                     for index, axis in enumerate(AXES[:points.shape[1]])))
    if not where:
        return None
    starts = np.concatenate([[0], np.cumsum([block.shape[1] for _, block in blocks])])
    rows = np.concatenate([np.repeat(unknowns, block.shape[1]) for unknowns, block in blocks])
    cols = np.concatenate([np.tile(start + np.arange(block.shape[1]), block.shape[0])
                           for start, (_, block) in zip(starts, blocks)])
    motions = scipy.sparse.csr_matrix((np.concatenate([block.ravel() for _, block in blocks]), (rows, cols)),
                                      shape=(columns.size, int(starts[-1])))
    return CellGauge(columns=np.asarray(columns), motions=motions, pins=np.concatenate(pins), region_of=region_of,
                     component=np.asarray(columns % components), where=tuple(where), label=label, warn=warn)
