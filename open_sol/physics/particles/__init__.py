"""Charged particle tracing: ChargedParticlePhysics (charged_particle_tracing: relativistic particles in the static
fields of other physics on triangle / tetrahedron meshes) over the vectorised pusher of tracer.py; the model definition
lives in definition.py (never imported here)."""
from .solver import ChargedParticlePhysics
from .tracer import trace_particles

__all__ = ['ChargedParticlePhysics', 'trace_particles']
