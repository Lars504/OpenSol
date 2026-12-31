"""Monolithic magneto-elastic system of magnetostrictive_vibration_3d on affine tetrahedra: the displacement u (vector
Lagrange P1 / P2) and the magnetic vector potential A (Nedelec first kind, degree 1 / 2), coupled through one
magneto-elastic material law per element (magnetoelastic_law.MagnetoelasticLaw or the linear LinearMagnetoelasticLaw):
the static residual / tangent (Newton about the bias), the six operator parts of the harmonic problem on one
FixedPatternCsr, restricted to the free unknowns, and the second-order (mixing) sources. Host numpy / scipy."""
# Unknowns x = [u (3 n, interleaved 3 d + component); A (Nedelec dofs)], both numbered over the whole mesh (dofs no
# element of theirs touches are held by the solver). Voigt frame of the law = fem.elasticity3d (xx, yy, zz, yz, xz, xy,
# engineering shear), B = curl A. Signs as in 2D (vibration_system): R(x) = int S^T sigma + int Q^T H - loads, symmetric
# tangent [[S^T C S, S^T G Q], [Q^T G^T S, Q^T N Q]].
# Gauge: the energy depends on A through curl A only, so without a conductor the tangent is singular on gradients. The
# magnetic part adds gauge int A . W (gauge = gauge_regularization x nu0 / L^2, as magnetic_fields_ac_3d), in the
# residual and in every operator; the loads are orthogonal to gradients, so it only picks the discretely divergence-free
# A. The energy leaves it out.
# Elements without stiffness (E = 0) carry A only: their local blocks have no u rows (6 / 20 wide against 18 / 50).
# Element data are computed per chunk and not kept: strain operator and tangents of a P2 element take ~50 KB.
# Infinite-element layer (set_layer; map and pullback: fem.infinite_elements): its blocks hold the operators of the
# mapped exterior itself, B' = F curl A / det F, A' = F^-T A, dV' = det F dV at a rule 2 degrees higher, so the law, the
# residual, the tangents, the gauge and the energy need no special case. Only the displayed element means are those of
# the drawn coordinates (curl A, H 0), as in the other edge-element types. The layer is linear air without a solid.
from dataclasses import dataclass

import numpy as np

from ...fem.assembly3d import element_chunks_3d
from ...fem.dissection import dof_sites, element_mask, expect_order, solved_rows
from ...fem.dofs3d import lagrange_dofs_3d
from ...fem.elasticity3d import strain_operator_3d, vector_dofs_3d
from ...fem.elements3d import lagrange_basis_3d, nedelec_basis_3d, piola_curls_3d, piola_vectors_3d
from ...fem.fixed_pattern import FixedPatternCsr, scatter_add
from ...fem.quadrature3d import tetrahedron_rule
from ...fem.sampling3d import nedelec_at_reference
from .lorentz3d import rule_positions
from .vibration_system import VOIGT, MagnetoelasticFields, PointStates, tangent_blocks


@dataclass(frozen=True, eq=False)
class VibrationBlock3D:
    """One element chunk at the rule: mesh elements (m,), system indices local (m, n) (u of a solid chunk interleaved,
    then A), n_vector its u columns (0: no solid), weights w |det J| (m, q), |det J| (m,), strain operator (m, q, 6,
    n_vector) or None, curl operator (m, q, 3, b) and vector basis (m, q, b, 3) of A (infinite-element layer: weights,
    curls and vectors of the mapped exterior)."""
    elements: np.ndarray
    local: np.ndarray
    n_vector: int
    weights: np.ndarray
    determinant: np.ndarray
    strain: np.ndarray
    curl: np.ndarray
    vectors: np.ndarray


class VibrationSystem3D(MagnetoelasticFields):
    """Dof maps, laws and assembly (module header) over the window `elements`: Lagrange order = Nedelec degree = order.
    set_laws, then set_layout, before any residual or operator."""

    def __init__(self, mesh, elements, nedelec, order, label):
        self.mesh, self.label = mesh, label
        self.elements = np.asarray(elements, dtype=np.int64)
        self.order = int(order)
        self.nedelec = nedelec
        self.lagrange = lagrange_dofs_3d(mesh, self.order)
        self.n_scalar = int(self.lagrange.n_dofs)
        self.n_vector, self.n_potential = 3 * self.n_scalar, int(nedelec.n_dofs)
        self.n_unknowns = self.n_vector + self.n_potential
        self.rule = tetrahedron_rule(2 * self.order)   # exact for every bilinear form (masses: degree 2 x order)
        self._basis, self._gradients = lagrange_basis_3d(self.order, self.rule.points)
        self._vectors, self._curls = nedelec_basis_3d(self.order, self.rule.points)
        self.laws = []
        self.law_index = None
        self.gauge = 0.0
        self.pattern = None
        self._groups_of_elements = ()     # ((solid, layer, elements), ...)
        self.layer = None                 # fem.infinite_elements.InfiniteElementMap of set_layer

    def set_layer(self, mapping, elements) -> None:
        """Take an infinite-element layer (InfiniteElementMap) and the window `elements` left in the solve (those beyond
        the layer drop out); set_layout must follow."""
        self.layer = mapping
        self.elements = np.asarray(elements, dtype=np.int64)
        self._layer_rule = tetrahedron_rule(mapping.quadrature_degree(2 * self.order))
        self._layer_vectors, self._layer_curls = nedelec_basis_3d(self.order, self._layer_rule.points)
        self.pattern = None

    def expect_order(self, runtime, free) -> None:
        sites = np.concatenate([np.repeat(dof_sites(self.lagrange), 3), self.n_scalar + dof_sites(self.nedelec)])
        expect_order(runtime, self.nedelec, solved_rows(self.n_unknowns, free), site_of_dof=sites,
                     elements=element_mask(self.mesh, self.elements), element='lagrange+nedelec')

    def set_layout(self, solid, free, gauge) -> None:
        """Fix the solid elements (bool per mesh element: those with u), the free unknowns (bool (n_unknowns,)) and the
        gauge coefficient [1 / (H/m m^2)]; builds the CSR pattern of both element kinds and its free restriction."""
        solid = np.asarray(solid, dtype=bool)
        inside = solid[self.elements]
        mapped = np.zeros_like(inside) if self.layer is None else self.layer.layer[self.elements]
        if (inside & mapped).any():
            raise ValueError(f'{self.label}: solid elements in the infinite-element layer')
        self._groups_of_elements = tuple((kind, layer, elements) for kind, layer, elements in (
            (True, False, self.elements[inside]), (False, False, self.elements[~inside & ~mapped]),
            (False, True, self.elements[mapped])) if elements.size)
        self.gauge = float(gauge)
        self.pattern = None   # the old one goes before the new one is built
        self.pattern = FixedPatternCsr(self.n_unknowns, [self._local(kind, elements)
                                                         for kind, _, elements in self._groups_of_elements],
                                       free=free, slots=False)

    def _local(self, solid, elements) -> np.ndarray:
        """(m, n) system indices of elements of one kind."""
        potential = self.n_vector + self.nedelec.element_dofs[elements]
        if not solid:
            return potential
        return np.concatenate([vector_dofs_3d(self.lagrange.element_dofs[elements]), potential], axis=1)

    # ---- point states ----
    def _blocks(self, selection=None):
        """VibrationBlock3D per element chunk; selection: bool per mesh element, None = all solved ones."""
        for solid, layer, elements in self._groups_of_elements:
            if selection is not None:
                elements = elements[selection[elements]]
            for chunk, geometry in element_chunks_3d(self.mesh, elements):
                if layer:
                    yield self._layer_block(chunk, geometry)
                    continue
                determinant = np.abs(geometry.determinant)
                local = self._local(solid, chunk)
                strain = strain_operator_3d(piola_vectors_3d(self._gradients, geometry)) if solid else None
                yield VibrationBlock3D(
                    chunk, local, 3 * self._basis.shape[1] if solid else 0,
                    determinant[:, None] * self.rule.weights, determinant, strain,
                    np.ascontiguousarray(piola_curls_3d(self._curls, geometry).swapaxes(2, 3)),
                    piola_vectors_3d(self._vectors, geometry))

    def _layer_block(self, chunk, geometry) -> VibrationBlock3D:
        """Block of infinite-element layer elements in the mapped exterior (module notes)."""
        rule = self._layer_rule
        determinant = np.abs(geometry.determinant)
        _, forward, inverse, stretch = self.layer.jacobian(rule_positions(self.mesh, chunk, rule.points))
        curls = np.einsum('mqcd,mqbd->mqcb', forward, piola_curls_3d(self._layer_curls, geometry))
        curls /= stretch[:, :, None, None]
        return VibrationBlock3D(chunk, self._local(False, chunk), 0, determinant[:, None] * rule.weights * stretch,
                                determinant, None, curls,
                                np.einsum('mqdc,mqbd->mqbc', inverse, piola_vectors_3d(self._layer_vectors, geometry)))

    def _state(self, block, x) -> PointStates:
        m, q = block.weights.shape
        values = x[block.local]
        u, a = values[:, :block.n_vector], values[:, block.n_vector:]
        if block.strain is None:
            eps = np.zeros((m, q, VOIGT), dtype=x.dtype)
        else:
            eps = np.einsum('mqki,mi->mqk', block.strain, u)
        return PointStates(eps, np.einsum('mqci,mi->mqc', block.curl, a), np.einsum('mqic,mi->mqc', block.vectors, a))

    def block_states(self, x):
        """Iterable of (VibrationBlock3D, PointStates) of a system vector x (real or complex), one chunk at a time."""
        x = np.asarray(x)
        for block in self._blocks():
            yield block, self._state(block, x)

    def nonlinear_states(self, vectors):
        """Iterable of (block, (PointStates per system vector)) over the elements of nonlinear laws alone (each block
        built once; air, coils and the infinite-element layer cost nothing)."""
        nonlinear = np.array([not getattr(law, 'linear', False) for law in self.laws], dtype=bool)
        selection = np.zeros(self.mesh.n_elements, dtype=bool)
        selection[self.elements] = nonlinear[self.law_index[self.elements]]
        for block in self._blocks(selection):
            yield block, tuple(self._state(block, x) for x in vectors)

    def layer_force(self, potential) -> tuple:
        """(int curl'W . H', gauge int W . A') (n_potential,) each over the infinite-element layer alone, of real
        Nedelec coefficients `potential` (n_potential,): its linear curl and gauge operators times `potential`."""
        x = np.concatenate([np.zeros(self.n_vector), potential])
        curl_part, gauge_part = np.zeros(self.n_potential), np.zeros(self.n_potential)
        for chunk, geometry in element_chunks_3d(self.mesh, np.flatnonzero(self.layer.layer)):
            block = self._layer_block(chunk, geometry)
            state = self._state(block, x)
            _, field = self._law_values(block, state, False)
            local = self.nedelec.element_dofs[chunk]
            scatter_add(curl_part, local, np.einsum('mq,mqci,mqc->mi', block.weights, block.curl, field))
            scatter_add(gauge_part, local,
                        self.gauge * np.einsum('mq,mqic,mqc->mi', block.weights, block.vectors, state.A))
        return curl_part, gauge_part

    # ---- element means (displays): the layer in the drawn coordinates ----
    def element_means(self, x, lift=None) -> tuple:
        """MagnetoelasticFields.element_means; in the infinite-element layer B is curl A of the drawn coordinates at the
        centroid, of A - lift beside an external field (lift: (n_potential,) or None)."""
        eps, flux = super().element_means(x)
        if self.layer is not None:
            elements = np.flatnonzero(self.layer.layer)
            potential = np.asarray(x)[self.n_vector:]
            _, flux[elements] = nedelec_at_reference(
                self.nedelec, potential if lift is None else potential - lift, elements,
                np.full((elements.size, 3), 0.25))
        return eps, flux

    def element_law_means(self, x) -> tuple:
        """MagnetoelasticFields.element_law_means; H reads 0 in the infinite-element layer."""
        sigma, field = super().element_law_means(x)
        if self.layer is not None:
            field[self.layer.layer] = 0.0
        return sigma, field

    def flux_norm(self, potential) -> float:
        """sqrt(int |curl A|^2 dV) of Nedelec coefficients (n_potential,) in the drawn coordinates: the size of A free
        of its gauge part."""
        total = 0.0
        for chunk, geometry in element_chunks_3d(self.mesh, self.elements):
            curls = piola_curls_3d(self._curls, geometry)
            flux = np.einsum('mqic,mi->mqc', curls, potential[self.nedelec.element_dofs[chunk]])
            total += float(np.einsum('m,q,mqc,mqc->', np.abs(geometry.determinant), self.rule.weights, flux, flux,
                                     optimize=True))
        return float(np.sqrt(total))

    # ---- residual and tangent ----
    def _internal_local(self, block, state, sigma, field) -> np.ndarray:
        """(m, n) int S^T sigma, int Q^T H + gauge int W . A of a block (state.A None: no gauge term)."""
        fluxes = np.einsum('mq,mqci,mqc->mi', block.weights, block.curl, field)
        if state.A is not None:
            fluxes = fluxes + self.gauge * np.einsum('mq,mqic,mqc->mi', block.weights, block.vectors, state.A)
        if block.strain is None:
            return fluxes
        return np.concatenate([np.einsum('mq,mqki,mqk->mi', block.weights, block.strain, sigma), fluxes], axis=1)

    def _vector_mass(self, block, coefficient=None) -> np.ndarray:
        """(m, b, b) int c W_i . W_j of a block; coefficient (m, 3) per axis, None = 1."""
        m, q, b, _ = block.vectors.shape
        rows = block.vectors * block.weights[:, :, None, None]
        if coefficient is not None:
            rows = rows * coefficient[:, None, None, :]
        return (rows.transpose(0, 2, 1, 3).reshape(m, b, 3 * q)
                @ block.vectors.transpose(0, 2, 1, 3).reshape(m, b, 3 * q).transpose(0, 2, 1))

    def _full(self, block, K_uu=None, K_ua=None, K_aa=None) -> np.ndarray:
        """(m, n, n) blocks over block.local with the given parts."""
        return self._square(K_uu, K_ua, K_aa, block.n_vector, block.curl.shape[-1], len(block.elements))

    def residual_and_tangent(self, x, loads) -> tuple:
        """(R = F_int(x) - loads (n_unknowns,), the static tangent CSR of the free unknowns) at a real state x."""
        internal = np.zeros(self.n_unknowns)
        data = self.pattern.zeros()
        keys = self.pattern._slot_keys()
        for block, state in self.block_states(x):
            sigma, field, stiffness, coupling, reluctivity = self._law_values(block, state, True)
            scatter_add(internal, block.local, self._internal_local(block, state, sigma, field))
            K_uu, K_ua, K_aa = tangent_blocks(block.weights, block.strain, block.curl, stiffness, coupling, reluctivity)
            K_aa = K_aa + self.gauge * self._vector_mass(block)
            self.pattern.add_elements(data, block.local, self._full(block, K_uu, K_ua, K_aa), check=False,
                                      slot_keys=keys)
        return internal - loads, self.pattern.reduced(data)

    def bias_operator(self, x, loss_factor, density, conductivity, held) -> tuple:
        """The six parts of the harmonic operator at the bias x: elastic (S^T C S), elastic x loss factor, coupling
        (S^T G Q + transpose), magnetic (Q^T N Q + gauge mass), inertia (rho N N) and eddy (W . sigma W). -> (parts of
        the free rows and columns, one pattern; parts free x `held` unknowns (int indices), () without any).
        loss_factor, density (n_elements,), conductivity (n_elements, 3) per mesh element."""
        data = [self.pattern.zeros() for _ in range(6)]
        keys = self.pattern._slot_keys()
        scalar_mass = (self._basis.T * self.rule.weights) @ self._basis   # reference int N_a N_b
        for block, state in self.block_states(np.asarray(x, dtype=np.float64)):
            _, _, stiffness, coupling, reluctivity = self._law_values(block, state, True)
            K_uu, K_ua, K_aa = tangent_blocks(block.weights, block.strain, block.curl, stiffness, coupling, reluctivity)
            terms = [(data[3], self._full(block, K_aa=K_aa + self.gauge * self._vector_mass(block)))]
            sigma = conductivity[block.elements]
            if sigma.any():
                terms.append((data[5], self._full(block, K_aa=self._vector_mass(block, sigma))))
            if K_uu is not None:
                terms.append((data[0], self._full(block, K_uu=K_uu)))
                terms.append((data[2], self._full(block, K_ua=K_ua)))
                loss, rho = loss_factor[block.elements], density[block.elements]
                if loss.any():
                    terms.append((data[1], self._full(block, K_uu=K_uu * loss[:, None, None])))
                if rho.any():
                    products = (rho * block.determinant)[:, None, None] * scalar_mass
                    inertia = np.zeros_like(K_uu)
                    for component in range(3):
                        inertia[:, component::3, component::3] = products
                    terms.append((data[4], self._full(block, K_uu=inertia)))
            self.pattern.add_element_terms(terms, block.local, check=False, slot_keys=keys)
        held = np.asarray(held, dtype=np.int64)
        free = np.flatnonzero(self.pattern.free)
        free_parts, held_parts = [], []
        while data:   # each full array goes once it is restricted
            values = data.pop(0)
            free_parts.append(self.pattern.reduced(values))
            if held.size:
                held_parts.append(self.pattern.full(values)[free][:, held].tocsr())
        return tuple(free_parts), tuple(held_parts)
