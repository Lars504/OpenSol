"""Magnetic force on a body (the shared 'force_calculation' feature of model.definition_force): the (B, H) pair of
magnetoelastic.stress_fields (the solver's own constitutive H: saturation, magnets, AC peak phasors time-averaged)
for the Maxwell stress T = H B - 1/2 (H . B) I, and the FeatureTypes of magnetostatics (2D), magnetostatics_3d,
magnetic_fields_ac, magnetic_fields_ac_3d, magnetic_fields_h_ac, magnetic_fields_h_ac_3d and (per step,
model.definition_force.ForceSeries) magnetic_fields_transient,
magnetic_fields_transient_3d, magnetic_fields_h_transient and magnetic_fields_h_transient_3d (their element-mean H and
B through host_stress_fields). The coils' Lorentz totals (<coil>_force_*) stay the solvers' own."""
import numpy as np

from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.definition_force import force_feature_type
from ...model.schema import PERIODIC_STEADY_STATE_STUDY, Issue
from .magnetoelastic import stress_fields


def magnetic_force_fields(solver) -> tuple:
    """(B, H) tuples of 2 (planar / (r, z)) or 3 per-item arrays of the latest solve: the solver's
    host_stress_fields() when it has one (host element means: no device copy of the whole field for a surface
    gather), else magnetoelastic.stress_fields."""
    host = getattr(solver, 'host_stress_fields', None)
    if host is not None:
        return host()
    B, H, _ = stress_fields(solver)
    return B, H


def magnetic_stress_gaps(solver) -> tuple | None:
    """(mesh faces, mu0 mu_r) of the solver's thin_gap features (thin_layers.gap_stress_faces) and (mesh faces, mu0) of
    its BEM exterior (exterior_stress_faces of the element magnetostatics types: the air just outside the window), None
    without any."""
    from .thin_layers import gap_stress_faces
    exterior = getattr(solver, 'exterior_stress_faces', None)
    parts = [part for part in (gap_stress_faces(solver), None if exterior is None else exterior()) if part is not None]
    if not parts:
        return None
    return tuple(np.concatenate(arrays) for arrays in zip(*parts))


def _periodic_study_refusal(vctx, physics_spec, feature_spec, values, path) -> list:
    """magnetic_fields_transient: no force series in the periodic steady-state study (no time steps to record)."""
    if vctx.spec.study.type != PERIODIC_STEADY_STATE_STUDY:
        return []
    return [Issue('error', path, 'force_calculation records the force per time step: the periodic steady-state study '
                                 'takes none (use a time_dependent study; the rotor torque of the period: '
                                 'machine_outputs)')]


_DESCRIPTION = (
    'Force and torque on the selected body (its objects: an iron part, a magnet, a conductor) from the Maxwell stress '
    'T = H B - 1/2 (H . B) I of the fields just outside it, summed over its outer faces (S outward: F = sum T . S, '
    'M = sum r x (T . S)): the total of the magnetisation force and the Lorentz force on its currents, exact for a body '
    'surrounded by air whatever lies inside. {extra}Tensor meshes take the stress of the free cell beside each body '
    'face (cell-centre fields: first order in the cell size), element meshes the element mean beside each body edge / '
    "face; a face on the window edge or beside an infinite-element layer takes the body's own stress, one on a "
    'bem_exterior face that of the air just outside. A face on a '
    'thin_gap (where a type has it) takes the stress in the gap, B_n^2 / (2 mu0 mu_r) for a normal field, although '
    'the parts are drawn touching. A face directly on other iron or a magnet, without a gap, reads the stress inside '
    'that material, which is not the pull holding the two together: draw a thin_gap or mesh the gap. Under model '
    'mirror planes the body joins its images; a body on a rotational sector cut joins all copies (only the axial '
    'force and the torque about the axis remain); moments about the reference point. Scalars <feature>_force_* / '
    '_torque_* (scalar outputs); evaluated on read from the latest solution.')
_STATIC_SUMMARY = ('Computes the magnetic force and torque on the selected objects, for example the pull of a magnet '
                   'on an iron part or the torque on a motor rotor.')
_AC_SUMMARY = ('Computes the time-averaged magnetic force and torque on the selected objects, for example the '
               'repulsion of a conducting plate above an alternating-current coil.')
_AC_TEXT = 'Time average of the peak phasors (1/2 Re(H B*)), the steady part of the force at twice the frequency. '
_TRANSIENT_SUMMARY = ('Computes the magnetic force and torque on the selected objects at every time step, for example '
                      'the pull of an electromagnet on its armature while the current rises.')
_TRANSIENT_TEXT = ("The step's B and its constitutive H (saturation, magnets, hysteresis: the H the step solved with, "
                   'as magnetostatics takes it). Not in the periodic steady-state study. ')
_H_AC_TEXT = _AC_TEXT + ('From the element means of the edge-element H and B = mu H. Planar totals are per unit depth '
                         '(the thickness setting does not scale them). Beside an infinite-element layer the body and '
                         'the elements around it must lie in the modelled region (build error). ')
_H_TRANSIENT_TEXT = ("The step's element means of the edge-element H and its B (mu H; saturating elements the point "
                     'mean of B(H)), so a superconductor, a conductor or iron needs no special case (the levitation '
                     'force on a superconductor is the Lorentz force of its currents). Planar totals are per unit '
                     'depth (the thickness setting does not scale them). Beside an infinite-element layer the body and '
                     'the elements around it must lie in the modelled region (the layer and the elements beyond it '
                     'carry no physical field; build error). ')


def magnetic_force_feature(dims, grids, ac=False, transient=False, h_formulation=False):
    """The force_calculation FeatureType of a magnetic type running in dims (2 or 3) on grids; transient: the per-step
    series of a time-stepped type (its solver has add_step_recorder); h_formulation (with transient or ac): the H
    types' description (their solvers refuse a body in or beyond an infinite-element layer at the build)."""
    if h_formulation and not (transient or ac):
        raise ValueError('magnetic_force_feature: the H formulation types are time-stepped (transient=True) or '
                         'time-harmonic (ac=True)')
    if transient:
        return force_feature_type(dims, grids=grids, stress_fields=magnetic_force_fields,
                                  stress_gaps=magnetic_stress_gaps, summary=_TRANSIENT_SUMMARY,
                                  description=_DESCRIPTION.format(
                                      extra=_H_TRANSIENT_TEXT if h_formulation else _TRANSIENT_TEXT),
                                  validate=_periodic_study_refusal, transient=True)
    text = (_H_AC_TEXT if h_formulation else _AC_TEXT) if ac else ''
    return force_feature_type(dims, grids=grids, stress_fields=magnetic_force_fields,
                              stress_gaps=magnetic_stress_gaps, summary=_AC_SUMMARY if ac else _STATIC_SUMMARY,
                              description=_DESCRIPTION.format(extra=text))


MAGNETOSTATICS_FORCE_FEATURE = magnetic_force_feature(2, (TENSOR_MESH, TRIANGLE_MESH))
MAGNETOSTATICS_3D_FORCE_FEATURE = magnetic_force_feature(3, (TENSOR_MESH, TETRAHEDRON_MESH))
