"""Moving / deforming mesh (ALE): MovingMeshPhysics (moving_mesh on triangle meshes) and the coupling transforms that
drive it from a solid and hand its deformed geometry to coefficient_form_pde; the model definition lives in
definition.py (never imported here)."""
from .solver import MovingMeshPhysics

__all__ = ['MovingMeshPhysics']
