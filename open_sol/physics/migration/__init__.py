"""Electromigration and stress migration: MigrationPhysics (triangles) and MigrationPhysics3D (tetrahedra) of
electromigration; the model definition lives in definition.py (never imported here)."""
from .solver import MigrationPhysics, MigrationPhysics3D

__all__ = ['MigrationPhysics', 'MigrationPhysics3D']
