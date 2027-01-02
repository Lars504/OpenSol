"""Carrier currents of drift_diffusion in a magnetic field (Hall effect, magnetoresistance and magnetoconcentration of
both carriers) on triangle and tetrahedron meshes: HallTransport adds the magnetic part of each element's particle
fluxes to the Scharfetter-Gummel edge fluxes. Host numpy float64."""
# Law per carrier (drift-diffusion with one relaxation time per carrier; J0 = the current without a field:
# drift and diffusion; b = mu_s B, signed Hall mobility mu_s = + r_p mu_p for holes, - r_n mu_n for electrons, r = Hall
# factor, mu = the element's low-field mobility incl. doping and temperature laws):
#     J = J0 + J x b    <=>    J = (J0 + J0 x b + (b . J0) b) / (1 + b^2) = T J0
# The same T holds for the particle fluxes F_n = -J_n / q, F_p = J_p / q. Signs as in potential/hall.py: J along +x and
# B along +z push both carriers towards -y for J_x > 0 (force J x B), E_y = R_H J_x B_z with R_H > 0 for holes. The
# Einstein relation holds for the whole tensor, so J0 = 0 at a flat quasi-Fermi level gives no current in any field.
#
# Discrete form: T = s I + (T - s I), s = 1 / (1 + b^2) its smallest symmetric part.
# - s scales the element's Scharfetter-Gummel edge weights (_carrier_weights): positive edge coefficients on a mesh that
#   has them without a field.
# - The rest needs the current vector: J0_K = the least-squares vector of the element's own SG edge fluxes (as in the
#   outputs), and crosses the dual facet of edge e inside the element as w_e h_e t_e . (T - s I) J0_K (w_e the edge's
#   geometric weight, h_e t_e the edge vector). For a constant vector these facet fluxes sum at a node to -|K| J .
#   grad phi_i, so uniform carriers give the Galerkin form of the tensor and an insulated edge has J . n = 0 weakly.
# Face fluxes: what leaves one site enters the next, so contact currents, heat and conservation stay exact face sums.
# The correction is not monotone: with steep densities and a large b a density can want to go negative; Newton keeps
# them positive and then fails with its error. The mesh has to resolve the density over the element.
#
# Spaces: planar 2D with B along z only (an in-plane B drives a current along z, whose circuit is not defined there);
# axisymmetric (r, z) with any B, components (r, z, phi): d / dphi = 0, so J0_phi = 0 and the (r, z) block of T is
# complete; the right-handed third axis of the drawn plane is -phi. 3D: any B.
import numpy as np

from .drift_diffusion import _COUPLED_LAYOUT, _HI, _LO, _SITE

HALL_FEATURE = 'hall_effect'
_CARRIER_SIGNS = (-1.0, 1.0)   # electrons, holes


def hall_tensor(product):
    """(m, 3, 3) tensor T of J = T J0 for b = mu_s B, product (3, m)."""
    b_x, b_y, b_z = product
    tensor = product.T[:, :, None] * product.T[:, None, :]
    tensor[:, np.arange(3), np.arange(3)] += 1.0
    for (row, column), values in (((0, 1), b_z), ((1, 0), -b_z), ((0, 2), -b_y), ((2, 0), b_y), ((1, 2), b_x),
                                  ((2, 1), -b_x)):
        tensor[:, row, column] += values
    return tensor / (1.0 + np.sum(product * product, axis=0))[:, None, None]


class HallTransport:
    """The magnetic terms of one FEMDriftDiffusionSystem at its current mobilities: `along` (2, m) the factor s per
    window element, `tensor` (2 carriers, m, dim, dim) T for the element currents, and per element in the field the maps
    from its unit SG edge terms to the facet fluxes / node outflows. features: (mask per mesh element, (r_n, r_p), B
    (3, elements) or (3,) [T]); a later one takes shared elements."""

    def __init__(self, system, features):
        elements = system.elements
        dims = len(system._axes)
        flux_density, factors = np.zeros((3, elements.size)), np.zeros((2, elements.size))
        for mask, hall_factors, applied in features:
            chosen = np.flatnonzero(mask[elements])
            applied = np.stack([np.broadcast_to(np.asarray(part, dtype=np.float64), mask.shape) for part in applied])
            flux_density[:, chosen] = applied[:, elements[chosen]]
            factors[:, chosen] = np.asarray(hall_factors, dtype=np.float64)[:, None]
        flux_density[:, ~system.semiconductor_elements] = 0.0
        if not (np.isfinite(flux_density).all() and np.isfinite(factors).all() and np.all(factors >= 0.0)):
            raise ValueError(f'{system.label()}: {HALL_FEATURE} needs a finite flux density and Hall factors >= 0')
        if dims == 2 and not system.axisymmetric and np.any(flux_density[:2]):
            raise ValueError(f'{system.label()}: {HALL_FEATURE} has a flux density in the plane of a planar 2D model: '
                             'it drives a current out of the plane, whose circuit is not defined; give B_z only or use '
                             'a 3D model')
        for face in sorted(system.mirror_faces):
            across = [axis for axis in range(3) if axis != 'xyz'.index(face[0])]
            if np.any(flux_density[across]):
                raise ValueError(f'{system.label()}: {HALL_FEATURE}: the flux density is not along the normal of the '
                                 f'mirror plane {face}, so the mirrored half would have the opposite Hall field; model '
                                 'the whole structure (remove the symmetry)')
        if system.axisymmetric:
            flux_density[2] *= -1.0
        mobilities = (system.mobility_n, system.mobility_p)
        self.n_faces, self.n_cells = system.n_faces, system.n_cells
        self.along = np.ones((2, elements.size))
        self.tensor = np.broadcast_to(np.eye(dims), (2, elements.size, dims, dims)).copy()
        chosen = np.flatnonzero(np.any(flux_density != 0.0, axis=0) & np.any(factors > 0.0, axis=0))
        self.active = bool(chosen.size)
        incidence = system._element_incidence(chosen)
        self.incidence = incidence
        self.faces = incidence['faces']
        outflow = (incidence['lower'] - incidence['upper']).transpose(0, 2, 1)   # (m, node, edge)
        length = system.face_length[self.faces]
        facet = (system.unit_weights[chosen] * length)[:, :, None] * system.face_tangent[self.faces]   # (m, edge, dim)
        # J0_K per unit SG term: V_T mu q_e / h_e along edge e
        unit_vector = system.vt * system._tangent_solve[chosen] / length[:, None, :]                   # (m, dim, edge)
        self.facet_maps, self.node_maps = [], []
        for carrier, sign in enumerate(_CARRIER_SIGNS):
            mobility = mobilities[carrier][chosen]
            tensor = hall_tensor(sign * factors[carrier, chosen] * mobility * flux_density[:, chosen])[:, :dims, :dims]
            squared = np.sum((factors[carrier, chosen] * mobility * flux_density[:, chosen]) ** 2, axis=0)
            along = 1.0 / (1.0 + squared)
            self.along[carrier, chosen], self.tensor[carrier, chosen] = along, tensor
            rest = tensor - along[:, None, None] * np.eye(dims)
            facet_map = np.einsum('mkc,mcd,mde->mke', facet, rest * mobility[:, None, None], unit_vector)
            self.facet_maps.append(facet_map)
            self.node_maps.append(np.einsum('mik,mke->mie', outflow, facet_map))
        positions = {block: index for index, block in enumerate(_COUPLED_LAYOUT)}
        # per carrier row r: _COUPLED_LAYOUT positions of (lo, hi) rows' neighbour carrier, neighbour u and own u, and
        # of the site's own carrier
        self._positions = [([positions[(side, row, other, row)] for side, other in ((_LO, _HI), (_HI, _LO))],
                            [positions[(side, row, other, 0)] for side, other in ((_LO, _HI), (_HI, _LO))],
                            [positions[(side, row, side, 0)] for side in (_LO, _HI)],
                            positions[(_SITE, row, _SITE, row)]) for row in (1, 2)]

    def face_fluxes(self, shapes):
        """[(faces,) magnetic part of the particle face terms per carrier] of the unit SG terms `shapes` (S = c x shape;
        the scale of the carriers in them carries over)."""
        return [np.bincount(self.faces.ravel(), np.einsum('mke,me->mk', facet_map, shape[self.faces]).ravel(),
                            self.n_faces) for facet_map, shape in zip(self.facet_maps, shapes)]

    def gross_fluxes(self, shapes):
        """face_fluxes of the magnitudes: the scale of their round-off."""
        return [np.bincount(self.faces.ravel(), np.einsum('mke,me->mk', np.abs(facet_map), shape[self.faces]).ravel(),
                            self.n_faces) for facet_map, shape in zip(self.facet_maps, shapes)]

    def add_blocks(self, blocks, unit_fluxes):
        """The _COUPLED_LAYOUT values `blocks` plus the exact derivatives of face_fluxes' site sums; unit_fluxes
        DriftDiffusionCore._unit_fluxes. No new pattern entry: every node pair of an element is a face."""
        blocks = list(blocks)
        lower, upper = self.incidence['lower'], self.incidence['upper']
        rows, columns = self.incidence['pair_rows'], self.incidence['pair_columns']
        is_lo, pair_faces = self.incidence['pair_is_lo'], self.incidence['pair_faces'].ravel()
        for node_map, (_, d_lo, d_hi, d_du), (carrier_at, u_at, own_u_at, own_at) in zip(
                self.node_maps, unit_fluxes, self._positions):
            carrier = (np.einsum('mie,mej->mij', node_map * d_lo[self.faces][:, None, :], lower)
                       + np.einsum('mie,mej->mij', node_map * d_hi[self.faces][:, None, :], upper))
            potential = np.einsum('mie,mej->mij', node_map * d_du[self.faces][:, None, :], upper - lower)
            for side in range(2):
                here = is_lo if side == 0 else ~is_lo
                carrier_part, u_part = (np.bincount(pair_faces, np.where(here, values[:, rows, columns], 0.0).ravel(),
                                                    self.n_faces) for values in (carrier, potential))
                blocks[carrier_at[side]] = blocks[carrier_at[side]] + carrier_part
                blocks[u_at[side]] = blocks[u_at[side]] + u_part
                blocks[own_u_at[side]] = blocks[own_u_at[side]] - u_part   # the fluxes depend on du alone
            diagonal = np.einsum('mii->mi', carrier)
            blocks[own_at] = blocks[own_at] + np.bincount(self.incidence['sites'].ravel(), diagonal.ravel(),
                                                          self.n_cells)
        return tuple(blocks)
