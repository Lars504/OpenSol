"""Contacts of drift_diffusion with a finite surface recombination velocity (ohmic_contact velocity_n, velocity_p):
ContactRecombination limits the Scharfetter-Gummel coefficient of the faces between a contact's held sites and the free
semiconductor. Host numpy float64."""
# Law at the contact surface (the plane of the held sites, as for an ideal ohmic contact), per carrier:
#     particle flux out of the semiconductor = S (n_s - n_eq)      (q S (n_s - n_eq) as a current density)
# n_s the density at the surface, n_eq the neutral equilibrium density of the contact, which its held site keeps; the
# potential there is held. S unlimited: n_s = n_eq, the ideal contact.
#
# Discrete form: the face flux between the surface and the next free site is c (w n_s - w' n') (Scharfetter-Gummel, w the
# Bernoulli value of the held side, x tau with a local temperature). Equal to -S a (n_s - n_eq) (a: the contact area of
# the face) this gives n_s, and the flux becomes the one of the ideal contact with the coefficient
#     c r,    r = S a / (S a + c w).
# So every consumer of DriftDiffusionCore._face_coefficients has the contact: fluxes, Jacobian (r depends on du alone),
# contact currents, heat, the hop rates of geiger_mode, and the noise, whose forward and backward rates with c r are
# exactly the noise of the two steps in series. Nothing is stored in the surface: transients need no other term.
# w leaves out the difference of the degeneracy logs (Fermi-Dirac, quantum potentials) between the two sites: 0 in
# equilibrium and of first order in the face distance otherwise, like the discrete density of the site itself.
#
# Area a: tensor meshes the face; element meshes the contact facets around a held node, shared over its edges to free
# nodes by their dual facets (the sum is exact: a slow contact loses S n_s per area on any mesh). There a held node also
# has a share of the elements next to the contact: the pairs generated in it start at its free neighbours, by the same
# shares (an error of second order), since an ideal contact would take them all whatever S is.
import numpy as np

from .drift_diffusion import bernoulli, bernoulli_derivative

UNLIMITED = np.inf


class ContactRecombination:
    """The limited faces of one DriftDiffusionCore at its current inputs (held cells, mesh)."""

    def __init__(self, core, velocities):
        """velocities: {contact index: (S_n, S_p) [m/s], UNLIMITED for the ideal contact}."""
        if getattr(core, '_hall', None) is not None:
            raise ValueError(f'{core.label()}: an ohmic_contact with velocity_n / velocity_p does not work with '
                             'hall_effect (its currents depend on all nodes of an element, not on one face)')
        table = np.full((2, len(core.contact_names) + 1), UNLIMITED)   # the last column: sites of no contact (-1)
        for index, pair in velocities.items():
            table[:, index] = pair
        site_velocity = table[:, np.where(core.contact_cells, core.contact_index, -1)]   # (2, sites)
        lo, hi = core.face_lo, core.face_hi
        free = core.semiconductor & ~core.contact_cells
        limited = np.any(np.isfinite(site_velocity), axis=0)
        self.faces = np.flatnonzero((limited[lo] & free[hi]) | (limited[hi] & free[lo]))
        lower_held = limited[lo[self.faces]]
        held = np.where(lower_held, lo[self.faces], hi[self.faces])
        self.area, self.share = _contact_areas(core, self.faces, held)
        self.held, self.free = held, np.where(lower_held, hi[self.faces], lo[self.faces])
        # per carrier the sign of the SG argument in the held side's Bernoulli value: electrons B(-d_n) below, B(d_n)
        # above the face; holes B(d_p) below, B(-d_p) above
        self.signs = np.stack([np.where(lower_held, -1.0, 1.0), np.where(lower_held, 1.0, -1.0)])
        self.velocity = site_velocity[:, held]
        tau = core.statistics.tau
        self.tau = 1.0 if tau is None else tau[held]

    def free_generation(self, core, generation):
        """Per-site generation [1/(m^3 s)] with that of the limited held sites moved to their free neighbours (tensor
        cells: held cells have none)."""
        moved = self.share * generation[self.held] * core.cell_area[self.held]
        if not np.any(moved):
            return generation
        pairs = (generation * core.cell_area - np.bincount(self.held, moved, core.n_cells)
                 + np.bincount(self.free, moved, core.n_cells))
        pairs[self.held[self.share > 0.0]] = 0.0   # no round-off left
        return pairs / core.cell_area

    def limit(self, core, u, c_n, c_p, dc_n, dc_p):
        """(c_n, c_p, dc_n / du_hi, dc_p / du_hi) of DriftDiffusionCore._face_coefficients with c r on the limited
        faces."""
        faces, results = self.faces, []
        slope = 1.0 if core.face_slope is None else core.face_slope[faces]   # d (SG argument) / du_hi
        for carrier, (coefficient, derivative, argument) in enumerate(zip((c_n, c_p), (dc_n, dc_p),
                                                                          core._sg_arguments(u, None))):
            limited = np.array(coefficient, dtype=np.float64)
            change = np.zeros(limited.size) if derivative is None else np.array(derivative, dtype=np.float64)
            chosen = np.isfinite(self.velocity[carrier])
            if np.any(chosen):
                where, sign = faces[chosen], self.signs[carrier][chosen]
                tau = self.tau if np.ndim(self.tau) == 0 else self.tau[chosen]
                turn = slope if np.ndim(slope) == 0 else slope[chosen]
                value, conductance = limited[where], self.velocity[carrier][chosen] * self.area[chosen]
                along = sign * argument[where]
                weight = bernoulli(along)
                # an edge of negative coefficient (obtuse triangles) is limited by its size: no pole
                total = conductance + np.abs(value) * weight * tau
                ratio = np.divide(conductance, total, out=np.zeros_like(total), where=total > 0.0)
                steepness = bernoulli_derivative(along, weight) * sign * turn * tau   # d (w tau) / du_hi
                limited[where] = value * ratio
                change[where] = (change[where] * ratio * ratio
                                 - np.divide(value * np.abs(value) * ratio * steepness, total,
                                             out=np.zeros_like(total), where=total > 0.0))
            results.append((limited, change))
        (c_n, dc_n), (c_p, dc_p) = results
        return c_n, c_p, dc_n, dc_p


def _contact_areas(core, faces, held):
    """(contact area [m; m^2 in (r, z) and 3D], share of its held site's area) of each limited face (held: that site)."""
    if not hasattr(core, 'element_faces'):
        return core.face_length[faces], np.ones(faces.size)
    facets, nodes, areas = core._element_facets()
    count = nodes.shape[0]
    contact = core.contact_elements
    free = core.semiconductor_elements & ~contact
    outline = ((np.bincount(facets[contact].ravel(), minlength=count) > 0)
               & (np.bincount(facets[free].ravel(), minlength=count) > 0))
    site_area = np.bincount(nodes[outline].ravel(), areas[outline].ravel(), core.n_cells)
    dual = np.maximum(core._face_sum_of(np.where(free[:, None], core.unit_weights, 0.0)), 0.0)[faces]
    dual = dual * core.face_length[faces]
    total = np.bincount(held, dual, core.n_cells)[held]
    share = np.divide(dual, total, out=np.zeros_like(dual), where=total > 0.0)
    return site_area[held] * share, share
