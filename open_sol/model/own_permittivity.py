"""Which wave physics of a model keep permittivity arrays of their own: those a coupling writes while another wave
shares their mesh."""
from types import SimpleNamespace

from ..coupling.index_terms import index_slots, physics_and_type
from ..physics.em.index_reference import INDEX_SLOTS
from .schema import coupling_writes


def own_permittivity_arrays(spec, registry) -> dict:
    """{physics: MaterialGrid arrays it keeps for itself}: the permittivity an enabled coupling writes into a wave
    physics that shares its mesh with another one, so that the other is not changed with it, and its reference index
    n0 (allocated at the first transfer where no physics registers it); also the conductivity of an overwriting
    coupling (phase-change media write both)."""
    vctx = SimpleNamespace(spec=spec, registry=registry)
    own = {}
    for coupling_spec in spec.couplings:
        if not coupling_spec.enabled:
            continue
        slots = {slot: kind for slot, kind in coupling_writes(vctx, coupling_spec).items() if slot in INDEX_SLOTS}
        physics_spec, _ = physics_and_type(vctx, coupling_spec.target)
        if slots and physics_spec is not None and wave_neighbours(vctx, physics_spec):
            arrays = own.setdefault(physics_spec.name, {})
            arrays.update((name, None) for slot in slots for name in INDEX_SLOTS[slot])
            if '' in slots.values():
                arrays['sigma_e'] = None
    return {name: tuple(arrays) for name, arrays in own.items()}


def wave_neighbours(vctx, physics_spec) -> list:
    """The other physics with a permittivity slot on the mesh of physics_spec (names, spec order)."""
    mesh_spec = vctx.spec.find_mesh(physics_spec)
    if mesh_spec is None:   # reported at the physics
        return []
    found = []
    for other in vctx.spec.physics_on(mesh_spec.name):
        _, other_type = physics_and_type(vctx, other.name)
        if other.name != physics_spec.name and other_type is not None and index_slots(other_type):
            found.append(other.name)
    return found
