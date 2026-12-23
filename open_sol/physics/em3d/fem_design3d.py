"""DesignSystems3D: the driven Nedelec assemblies of em_fdfd_3d on tetrahedra kept per design frequency and refreshed
on the design elements only (inverse design: the optimization study changes eps there every evaluation), with the
unit mass blocks M0_e the adjoint gradient (fem_adjoint3d) contracts."""
# Refresh: a design element's mass block is eps_e M0_e (isotropic eps, M0_e = int W_i . W_j over the element, the
# blocks fem3d assembles with coefficient 1: same rule degree 2 x order, curved elements by their P2 map), so the free
# mass matrix is M = M_rest + sum_e eps_e M0_e. Per kept frequency the CSR of the first assembly stays, with base =
# M.data[slots] - sum_e eps_e M0_e at that assembly; a new design writes M.data[slots] = base + sum_e eps_e' M0_e (one
# bincount over the design entries), the sparsity pattern (and so a cuDSS / MUMPS / PARDISO analysis, refactorised in
# place by fem3d's KeptFactor) never changes, K is untouched. Every system(omega) call reads the element materials
# (fem.element_materials, O(n_elements)) and compares everything but the design elements' eps with the kept snapshot
# (eps elsewhere, 1 / mu everywhere, PEC): any difference (a coupling, a PEC change, sigma_e) re-assembles that
# frequency from scratch; a design element's complete complex eps (sigma_e and poles included) is the refreshed value.
# Slots: the design entries (both dofs free) are looked up in the CSR keys row * n + column (sorted: canonical CSR);
# the Nedelec assembly keeps explicit zeros, so the non-Bloch pattern holds every entry; a Bloch assembly (P^T M P, the
# SpGEMM may drop exact zeros) gets its missing design entries as explicit zeros once (K and M patterns differ there
# anyway: driven_operator sums them pattern-keeping). Bloch with a phase (bloch_k != 0) is refused: P^H A P is not
# complex symmetric, the adjoint solve on the forward factor needs A^T = A (fem_adjoint3d header).
# Kept frequencies: at most `capacity` (the design wavelengths of an optimization; 1 otherwise, like fem3d's own
# driven_system cache): least recently used dropped first. Memory per kept frequency: the K and M CSR (as the plain
# assembly) + base (complex128 per unique design entry) + the material snapshot (3 + 1 complex128 + 1 bool per
# element); once: the slot map (an int per design entry + an int64 per unique) and the M0 blocks (float64 n_d x
# n_local^2) when they fit DESIGN_BLOCK_CACHE_BYTES, else recomputed per DESIGN_CHUNK_ELEMENTS chunk at every refresh
# and gradient (nedelec_blocks_3d of the design elements only: no whole stacks, fem.assembly3d convention).
# Off-diagonal eps (fem_tensor3d) outside the design elements is part of M_rest and of the snapshot; on a design
# element, or a gyration anywhere (A^T != A), it is refused.
# Beam envelope (fem3d driven_system with a wave vector) and nonsymmetric terms are refused (fem3d / fem_adjoint3d);
# harmonic / mixing solves at other frequencies pass through system() too (kept up to capacity, least recent first).
from collections import OrderedDict
from dataclasses import replace

import numpy as np

from ...fem.assembly3d import STREAM_ELEMENTS, nedelec_blocks_3d

DESIGN_BLOCK_CACHE_BYTES = 256 * 2 ** 20   # M0 blocks kept up to this size, else recomputed per chunk
DESIGN_CHUNK_ELEMENTS = STREAM_ELEMENTS    # design elements per streamed block chunk


class _Kept:
    """One kept frequency: the FEMSystem3D, its slot map, base values and the material snapshot."""

    __slots__ = ('system', 'slots', 'base', 'design_eps', 'eps', 'inverse_mu', 'pec', 'tensors')

    def __init__(self, system, slots, base, design_eps, eps, inverse_mu, pec, tensors):
        self.system, self.slots, self.base, self.design_eps = system, slots, base, design_eps
        self.eps, self.inverse_mu, self.pec, self.tensors = eps, inverse_mu, pec, tensors


class _SlotMap:
    """Design entries of one CSR pattern: take (kept flat block entries, both dofs free and M0 != 0), inverse (their
    unique slot), unique (positions in M.data); indptr / indices: the pattern they were found in (compared by value
    for reuse across frequencies)."""

    __slots__ = ('take', 'inverse', 'unique', 'indptr', 'indices')

    def __init__(self, take, inverse, unique, indptr, indices):
        self.take, self.inverse, self.unique, self.indptr, self.indices = take, inverse, unique, indptr, indices

    def matches(self, matrix) -> bool:
        return (matrix.indptr.shape == self.indptr.shape and matrix.indices.shape == self.indices.shape
                and np.array_equal(matrix.indptr, self.indptr) and np.array_equal(matrix.indices, self.indices))


class DesignSystems3D:
    """Driven assemblies of a fem3d.FEMPhysics3D refreshed on design elements (module header): elements (int, sorted
    unique) = every design element of the physics (none in the PML shell, never PEC, isotropic eps); system(omega) is
    what fem.driven_system returns while this object is set as fem.design_systems; block_chunks() (float64 M0_e chunks)
    and element_dofs (n_d, n) of the design elements (full Nedelec numbering) serve the adjoint gradient."""

    def __init__(self, fem, elements, capacity=1):
        elements = np.unique(np.asarray(elements, dtype=np.int64))
        if elements.size == 0:
            raise ValueError('design systems: no design element')
        if elements[0] < 0 or elements[-1] >= fem.mesh.n_elements:
            raise ValueError(f'design systems: element indices outside 0 .. {fem.mesh.n_elements - 1}')
        if fem.bloch is not None and fem.bloch.complex_phase:
            raise ValueError('a design region on a periodic model with a Bloch phase (bloch_k != 0 or an odd phase) is '
                             'not built: P^H A P is not complex symmetric, so the adjoint solve cannot reuse the '
                             'forward factor; set bloch_k 0 or use mirror / pec / pmc faces')
        if fem.pml.active:
            in_shell = ~np.asarray(fem.mesh.window_elements(), dtype=bool)[elements]
            if in_shell.any():
                raise ValueError(f'{int(in_shell.sum()):,} design elements lie in the PML shell: keep design regions '
                                 'inside the window (the shell stretches eps)')
        self.fem = fem
        self.elements = elements
        self.capacity = int(capacity)
        self.element_dofs = np.asarray(fem.dofs.element_dofs[elements], dtype=np.int64)   # (n_d, n)
        n_local = self.element_dofs.shape[1]
        self.block_entries = n_local * n_local
        self._blocks = None   # (n_d, n, n) float64 M0 when they fit DESIGN_BLOCK_CACHE_BYTES
        if elements.size * self.block_entries * 8 <= DESIGN_BLOCK_CACHE_BYTES:
            self._blocks = self._unit_blocks(elements)
        self._is_design = np.zeros(fem.mesh.n_elements, dtype=bool)
        self._is_design[elements] = True
        self._kept = OrderedDict()   # omega -> _Kept, least recently used first
        self._slot_map = None        # _SlotMap of the last pattern (shared by frequencies of one pattern)
        self.counters = {'design_refreshes': 0, 'design_assemblies': 0}

    @property
    def n_elements(self) -> int:
        return int(self.elements.size)

    def _unit_blocks(self, elements) -> np.ndarray:
        """float64 (m, n, n) unit mass blocks M0 of design elements (fem3d's rule degree and curved path)."""
        fem = self.fem
        listed, _, blocks = nedelec_blocks_3d(fem.dofs, None, 1.0, elements=elements, degree=2 * fem.element_order)
        if not np.array_equal(listed, elements):
            raise AssertionError('design systems: nedelec_blocks_3d reordered the design elements')
        if np.iscomplexobj(blocks):
            raise AssertionError('design systems: complex unit mass blocks')
        return np.ascontiguousarray(blocks, dtype=np.float64)

    def block_chunks(self):
        """Yield (start, stop, float64 (stop - start, n, n) M0 blocks) over the design elements in order (views of the
        kept blocks, else computed per chunk)."""
        for start in range(0, self.n_elements, DESIGN_CHUNK_ELEMENTS):
            stop = min(start + DESIGN_CHUNK_ELEMENTS, self.n_elements)
            if self._blocks is not None:
                yield start, stop, self._blocks[start:stop]
            else:
                yield start, stop, self._unit_blocks(self.elements[start:stop])

    @property
    def capacity(self) -> int:
        return self._capacity

    @capacity.setter
    def capacity(self, value):
        value = int(value)
        if value < 1:
            raise ValueError(f'design systems: capacity must be >= 1, got {value}')
        self._capacity = value
        while len(getattr(self, '_kept', ())) > value:
            self._kept.popitem(last=False)

    def host_bytes(self) -> int:
        """Bytes of the blocks, the slot map and every kept base / snapshot (not the K / M matrices)."""
        total = self.element_dofs.nbytes + (0 if self._blocks is None else self._blocks.nbytes)
        if self._slot_map is not None:
            total += self._slot_map.take.nbytes + self._slot_map.inverse.nbytes + self._slot_map.unique.nbytes
        for kept in self._kept.values():
            total += kept.base.nbytes + kept.eps.nbytes + kept.inverse_mu.nbytes + kept.pec.nbytes
        return int(total)

    def release(self):
        """Drop every kept assembly (the next system() re-assembles)."""
        self._kept.clear()
        self._slot_map = None

    # ---- materials ----
    def design_eps(self, eps, pec) -> np.ndarray:
        """complex128 (n_d,) isotropic eps of the design elements; ValueError for a PEC design element or a
        component difference (the design writes every permittivity array the solver reads)."""
        if pec[self.elements].any():
            raise ValueError(f'{int(pec[self.elements].sum()):,} design elements are perfect conductors: a pec_domain '
                             'must not overlap a design region')
        values = eps[self.elements]
        if not (np.array_equal(values[:, 0], values[:, 1]) and np.array_equal(values[:, 0], values[:, 2])):
            raise ValueError('design elements need an isotropic permittivity (eps_xx = eps_yy = eps_r there): the '
                             'design writes every allocated permittivity array; an anisotropic material or coupling '
                             'changed one of them on the design elements')
        return np.ascontiguousarray(values[:, 0], dtype=np.complex128)

    def _materials(self, omega):
        eps, inverse_mu, pec = self.fem.element_materials(omega)
        return (np.asarray(eps, dtype=np.complex128), np.asarray(inverse_mu, dtype=np.complex128),
                np.asarray(pec, dtype=bool))

    def _tensors(self, omega):
        """The off-diagonal eps terms (fem_tensor3d.TensorMaterials3D or None); ValueError for a gyration (no adjoint on
        the forward factor) or terms on design elements (the design writes an isotropic eps)."""
        tensors = self.fem.element_tensors(omega)
        if tensors is None:
            return None
        if tensors.gyrotropic:
            raise ValueError('a design region does not combine with a gyrotropic medium (gyration_x / _y / _z): its '
                             'operator is not complex symmetric, so the adjoint cannot reuse the forward factor')
        shared = np.count_nonzero(self._is_design[tensors.elements])
        if shared:
            raise ValueError(f'{shared:,} design elements hold a material with off-diagonal permittivity '
                             f"({', '.join(tensors.set_names())}): the design writes an isotropic permittivity; give "
                             'the design objects a material without those entries')
        return tensors

    def _unchanged(self, kept, eps, inverse_mu, pec, tensors) -> bool:
        """True when everything but the design elements' eps equals the kept snapshot."""
        if not (np.array_equal(kept.pec, pec) and np.array_equal(kept.inverse_mu, inverse_mu)):
            return False
        if not (kept.tensors is None and tensors is None or tensors is not None and tensors.same_as(kept.tensors)):
            return False
        rest = ~self._is_design
        return bool(np.array_equal(kept.eps[rest], eps[rest]))

    # ---- systems ----
    def system(self, omega):
        """FEMSystem3D at omega [rad/s] (full field) with the current materials: a kept assembly refreshed on the
        design elements, else (first use, a non-design material change, capacity exceeded) a full
        fem.assemble_driven."""
        omega = float(omega)
        eps, inverse_mu, pec = self._materials(omega)
        design_eps = self.design_eps(eps, pec)
        tensors = self._tensors(omega)
        kept = self._kept.pop(omega, None)
        if kept is not None and not self._unchanged(kept, eps, inverse_mu, pec, tensors):
            kept = None   # dropped before the new matrices are assembled
        if kept is None:
            while len(self._kept) >= self.capacity:
                self._kept.popitem(last=False)
            kept = self._assemble(omega, eps, inverse_mu, pec, design_eps, tensors)
        elif not np.array_equal(kept.design_eps, design_eps):
            mass = kept.system.mass
            mass.data[kept.slots.unique] = kept.base + self._scattered(kept.slots, design_eps)
            kept.design_eps = design_eps
            self.counters['design_refreshes'] += 1
        self._kept[omega] = kept   # most recently used last
        return kept.system

    def _assemble(self, omega, eps, inverse_mu, pec, design_eps, tensors) -> _Kept:
        system = self.fem.assemble_driven(omega)
        if not system.mass.has_canonical_format:   # Bloch SpGEMM output: sorted, summed (explicit zeros stay)
            system.mass.sum_duplicates()
        slots, padded = self._slots(system)
        if padded is not None:   # design entries the Bloch pattern lacked, now explicit zeros
            system = replace(system, mass=padded)
        # an owned complex128 data array: refreshed in place (a lossy design eps on a real M; never a shared buffer)
        system.mass.data = np.array(system.mass.data, dtype=np.complex128)
        base = system.mass.data[slots.unique] - self._scattered(slots, design_eps)
        self.counters['design_assemblies'] += 1
        return _Kept(system, slots, base, design_eps, eps.copy(), inverse_mu.copy(), pec.copy(), tensors)

    def _scattered(self, slots, design_eps) -> np.ndarray:
        """complex128 (n_unique,) sum_e eps_e M0_e over the design entries of each unique slot."""
        count, entries = slots.unique.size, self.block_entries
        real, imag = np.zeros(count), np.zeros(count)
        for start, stop, blocks in self.block_chunks():
            low, high = np.searchsorted(slots.take, (start * entries, stop * entries))   # take ascending
            if low == high:
                continue
            take = slots.take[low:high].astype(np.int64)
            values = blocks.reshape(-1)[take - start * entries]
            weights = design_eps[take // entries]   # the design element of each entry
            inverse = slots.inverse[low:high]
            real += np.bincount(inverse, weights=values * weights.real, minlength=count)
            imag += np.bincount(inverse, weights=values * weights.imag, minlength=count)
        return real + 1j * imag

    def _free_index(self, system) -> np.ndarray:
        """int64 (n_dofs,) free index of every dof (-1: pinned / not a free master); ValueError for a Bloch phase
        other than 1 on a design dof (refused at build: here a consistency check)."""
        n_dofs = self.fem.dofs.n_dofs
        index = np.full(n_dofs, -1, dtype=np.int64)
        if system.prolongation is None:
            index[system.free] = np.arange(system.free.size)
            return index
        prolongation = system.prolongation.tocsr()
        counts = np.diff(prolongation.indptr)
        if counts.max(initial=0) > 1:
            raise AssertionError('design systems: a dof stands for several Bloch masters')
        rows = np.flatnonzero(counts == 1)
        index[rows] = prolongation.indices[prolongation.indptr[rows]]
        phases = np.ones(n_dofs, dtype=np.complex128)
        phases[rows] = prolongation.data[prolongation.indptr[rows]]
        if not np.all(phases[self.element_dofs] == 1.0):
            raise ValueError('a design element touches a periodic side with a Bloch phase other than 1: not built '
                             '(the adjoint needs a complex symmetric operator)')
        return index

    def _slots(self, system) -> tuple:
        """(_SlotMap of the design entries in system.mass, padded M or None): the last map when the pattern equals
        its one; missing entries (Bloch) are inserted as explicit zeros into a padded copy of M."""
        mass = system.mass
        if self._slot_map is not None and self._slot_map.matches(mass):
            self._slot_map.indptr, self._slot_map.indices = mass.indptr, mass.indices   # the live pattern only
            return self._slot_map, None
        index = self._free_index(system)
        n_free = mass.shape[0]
        n_local, entries = self.element_dofs.shape[1], self.block_entries
        takes, key_parts = [], []
        for start, stop, blocks in self.block_chunks():
            local = index[self.element_dofs[start:stop]]                   # (m, n) free index or -1
            rows = np.repeat(local, n_local, axis=1).reshape(-1)           # entry (e, i, j): row dof i
            columns = np.tile(local, (1, n_local)).reshape(-1)             # column dof j
            kept = np.flatnonzero((rows >= 0) & (columns >= 0) & (blocks.reshape(-1) != 0.0))
            takes.append(kept + start * entries)
            key_parts.append(rows[kept] * n_free + columns[kept])
            del rows, columns, local
        take = np.concatenate(takes)
        keys = np.concatenate(key_parts)
        del takes, key_parts
        unique_keys, inverse = np.unique(keys, return_inverse=True)
        del keys
        padded = None
        positions, found = self._lookup(mass, unique_keys, n_free)
        if not found.all():
            if system.prolongation is None:
                raise AssertionError(f'design systems: {int((~found).sum())} design entries are missing from the '
                                     'canonical driven mass pattern (the Nedelec assembly keeps every block entry)')
            padded = self._padded(mass, unique_keys[~found], n_free)
            positions, found = self._lookup(padded, unique_keys, n_free)
            if not found.all():
                raise AssertionError('design systems: padding the Bloch mass pattern left design entries out')
            mass = padded
        index_dtype = np.int32 if self.n_elements * entries < 2 ** 31 else np.int64   # flat block entries
        slots = _SlotMap(take.astype(index_dtype), inverse.astype(index_dtype).reshape(-1),
                         positions.astype(np.int64), mass.indptr, mass.indices)
        self._slot_map = slots
        return slots, padded

    @staticmethod
    def _lookup(matrix, unique_keys, n_free) -> tuple:
        """(positions in matrix.data, found) of sorted keys row * n_free + column in a canonical CSR."""
        entry_rows = np.repeat(np.arange(matrix.shape[0], dtype=np.int64), np.diff(matrix.indptr))
        matrix_keys = entry_rows * n_free + matrix.indices.astype(np.int64)
        del entry_rows
        positions = np.searchsorted(matrix_keys, unique_keys)
        inside = positions < matrix_keys.size
        found = np.zeros(unique_keys.size, dtype=bool)
        found[inside] = matrix_keys[positions[inside]] == unique_keys[inside]
        return positions, found

    @staticmethod
    def _padded(matrix, missing_keys, n_free):
        """Canonical CSR of matrix plus explicit zeros at missing_keys (row * n_free + column)."""
        import scipy.sparse
        coo = matrix.tocoo()
        rows = np.concatenate([coo.row.astype(np.int64), missing_keys // n_free])
        columns = np.concatenate([coo.col.astype(np.int64), missing_keys % n_free])
        data = np.concatenate([coo.data, np.zeros(missing_keys.size, dtype=coo.data.dtype)])
        padded = scipy.sparse.csr_matrix((data, (rows, columns)), shape=matrix.shape)   # duplicates summed, zeros kept
        padded.sum_duplicates()
        padded.has_canonical_format = True
        return padded
