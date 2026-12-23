"""Heat and electric current through a contact pair of the 3D nonlinear solid (contact_pair3d.MortarContactPair3D):
ContactConductanceLaw h(p, g), the runner coupling ContactConduction, which turns the contact points of the last solve
into a fem.surface_links.SurfaceLink of the target, and announce_contact_links for the target's create. Coupling types
and validation: coupling/definitions_contact_conduction.py. Host numpy."""
# Model: flux from the slave to the master body, per undeformed slave area, q = h (u_s - u_m) with
#     h = h_ref (p / p_ref)^m [p > 0]  +  k_gap / (max(g, 0) + g_0),
# contact spots and gap filling side by side (conductances add), g the gap with contact_offset taken off. u = T: q in
# W/m^2, h in W/(m^2 K); u = V: q = J in A/m^2, h in S/m^2, no gap term, Joule heat h [V]^2 per area.
# m: conforming rough surfaces whose asperities yield, h = 1.25 k_s (slope / roughness) (p / H)^0.95 (Cooper, Mikic,
# Yovanovich, Int. J. Heat Mass Transfer 12 (1969) 279, in Yovanovich's fit; review: Yovanovich, IEEE Trans. Compon.
# Packag. Technol. 28 (2005) 182). Current narrows into the same spots by the same Laplace equation, so clean metal
# surfaces share m; oxide or other films on them add a resistance of their own that this law only covers as fitted h_ref
# and m.
# Conservation: slave and master use the same points and weights, so the two sides exchange exactly the same flow.
# Undeformed geometry: weights are undeformed slave areas (p is nominal too) and the target conducts in its undeformed
# mesh; the pairing follows the deformed position. Points exist only where the contact search sees a partner (up to its
# margin): a wider gap conducts nothing.
# The bodies are drawn apart by a void clearance. Its elements must not conduct in the target, or the clearance would
# conduct beside the contact (refused, core.model_check; the test looks at the elements beside the paired faces).
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.mirror import mirror_faces, touch_factor
from ...core.model_check import model_check_of
from ...coupling.coupling_term import CouplingTerm, _lookup

HEAT_CONTACT, CURRENTS_CONTACT = 'solid_heat_contact', 'solid_currents_contact'   # coupling type names
CONDUCTION_ARRAYS = {HEAT_CONTACT: ('k_xx', 'k_yy', 'k_zz'),
                     CURRENTS_CONTACT: ('sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz')}
CONTACT_PARAM = 'contact'


def contact_slot(source, contact) -> str:
    """Pseudo slot of a contact pair in its target: one coupling per pair (validation's writer rule)."""
    return f'{source}.{contact} conductance'


@dataclass(frozen=True)
class ContactConductanceLaw:
    """h(p, g) of the module header (SI)."""
    reference: float
    reference_pressure: float
    exponent: float
    gap_conductivity: float = 0.0
    gap_offset: float = 0.0

    def __call__(self, pressure, gap) -> np.ndarray:
        touching = pressure > 0.0
        conductance = np.zeros(pressure.shape)
        conductance[touching] = self.reference * (pressure[touching] / self.reference_pressure) ** self.exponent
        if self.gap_conductivity > 0.0:
            conductance += self.gap_conductivity / (np.maximum(gap, 0.0) + self.gap_offset)
        return conductance


def announce_contact_links(spec, physics_name, physics) -> None:
    """Tell a heat / electric_currents solver on tetrahedra which contact conductances will reach it, at its create: its
    finalize then leaves the first assembly to the first step (a body held through a contact alone would look
    unanchored before)."""
    for coupling in spec.couplings:
        if coupling.enabled and coupling.type in CONDUCTION_ARRAYS and coupling.target == physics_name:
            physics.system.set_link(coupling.name, None)


class ContactConduction(CouplingTerm):
    """Each transfer replaces the target's conductance between the two bodies of one contact pair by h(p, g) at the
    contact points of the solid's last solve; before its first solve (a time_dependent start) the drawn points with
    p = 0. A hook coupling: the value goes to the target's system, transfer_value returns None."""

    def __init__(self, name, source, target, contact, law, arrays, planes=(), every=None, after_source_step=False):
        """contact: the MortarContactPair3D; arrays: the target's conductivity arrays; planes: the model's mirror
        faces."""
        slot = contact_slot(source, contact.name)
        super().__init__(source, slot, target, slot, every=every, name=name, after_source_step=after_source_step,
                         initial_transfer=True)
        self.contact = contact
        self.law = law
        self.arrays = tuple(arrays)
        self.planes = tuple(planes)
        self._scale = None

    def transfer_value(self, physics_by_name, transform=None):
        """Write the conductance of the present contact state into the target; returns None (nothing to inject, relax
        or mix)."""
        target = _lookup(physics_by_name, self.target, self)
        contact = self.contact
        points = contact.drawn_points() if contact.state is None else contact.contact_points()
        target.system.set_link(self.name, self._link(target, points))

    def _link(self, target, points):
        from ...fem.surface_links import SurfaceLink
        system = target.system
        conducts = system.window_elements.copy()
        materials = target.domain.materials
        conducts &= np.any([np.asarray(to_host(getattr(materials, name))) > 0.0 for name in self.arrays], axis=0)
        field_laws = getattr(target, 'field_law_newton', None)
        if field_laws is not None:   # a sigma_dc(|E|) reaches the arrays with its first solve only
            conducts[field_laws.laws.elements] = True
        joined = conducts[points['slave_element']] & conducts[points['master_element']]
        if joined.size and not joined.any():
            raise ValueError(f"coupling '{self.name}': the elements of '{self.target}' on one side of contact "
                             f"'{self.contact.name}' do not conduct ({self.arrays[0]} ... = 0), so nothing can flow "
                             'through it: give both bodies a conductivity or remove the coupling')
        if not joined.all():   # a part without conductivity takes no flow
            points = {name: values[joined] for name, values in points.items()}
        self._check_clearance(target, conducts, points)
        if self._scale is None:
            self._scale = self._mirror_factor(system.mesh)
        sides = [tuple(points[f'{side}_{part}'] for part in ('face', 'element', 'nodes', 'coordinates'))
                 for side in ('slave', 'master')]
        return SurfaceLink(system.full, *sides, points['weight'], self.law(points['pressure'], points['gap']),
                           scale=self._scale)

    def _check_clearance(self, target, conducts, points) -> None:
        """Refusal of a conducting clearance (module header)."""
        pairs = target.domain.mesh.face_elements
        for side in ('slave', 'master'):
            both = pairs[points[f'{side}_face']]
            across = np.where(both[:, 0] == points[f'{side}_element'], both[:, 1], both[:, 0])
            if (conducts[across] & (across >= 0)).any():
                model_check_of(target.domain).refuse(
                    f"coupling '{self.name}': the clearance between the bodies of contact '{self.contact.name}' "
                    f"conducts in '{self.target}' ({self.arrays[0]} ... > 0 beside the contact faces): give it no "
                    'conductivity there; a gas in the gap is the gap conductivity of a heat coupling',
                    'the clearance and the contact conduct side by side, so the contact resistance comes out too low')
                return

    def _mirror_factor(self, mesh) -> float:
        """core.mirror.touch_factor of the slave faces: 2 per mirror plane they reach."""
        from ...fem.mesh3d import PLANE_TOLERANCE
        if not self.planes:
            return 1.0
        points = mesh.points[np.unique(mesh.faces[self.contact.bound_slaves])]
        low, high = np.asarray(mesh.window[:3]), np.asarray(mesh.window[3:])
        tolerance = PLANE_TOLERANCE * float((high - low).max())
        touched = set()
        for face in self.planes:
            axis = 'xyz'.index(face[0])
            plane = low[axis] if face.endswith('lo') else high[axis]
            if (np.abs(points[:, axis] - plane) <= tolerance).any():
                touched.add(face)
        return touch_factor(self.planes, touched)


def contact_conduction(ctx, coupling_spec, law, every, after_source_step) -> ContactConduction:
    """The ContactConduction of a coupling spec; ValueError when the source solid has no such contact pair."""
    solid = ctx.sim.physics[coupling_spec.source]
    contact_name = coupling_spec.params.get(CONTACT_PARAM)
    contact = next((contact for contact in solid.contacts
                    if contact.name == contact_name and hasattr(contact, 'contact_points')), None)
    if contact is None:
        raise ValueError(f"'{coupling_spec.source}' has no contact pair '{contact_name}' (a contact_pair feature)")
    return ContactConduction(coupling_spec.name, coupling_spec.source, coupling_spec.target, contact, law,
                             CONDUCTION_ARRAYS[coupling_spec.type], tuple(mirror_faces(ctx.spec)), every,
                             after_source_step)
