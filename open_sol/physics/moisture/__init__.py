"""Moisture in solids: MoisturePhysics (triangles) and MoisturePhysics3D (tetrahedra) of moisture_transport; the model
definition lives in definition.py (never imported here)."""
from .solver import MoisturePhysics, MoisturePhysics3D

__all__ = ['MoisturePhysics', 'MoisturePhysics3D']
