"""Equation-based modelling: CoefficientFormPDEPhysics (coefficient_form_pde) and FormPDEPhysics (general_form_pde,
weak_form_pde) on triangle / tetrahedron meshes; the model definitions live in definition.py / definition_forms.py
(never imported here)."""
from .form_solver import FormPDEPhysics
from .solver import CoefficientFormPDEPhysics

__all__ = ['CoefficientFormPDEPhysics', 'FormPDEPhysics']
