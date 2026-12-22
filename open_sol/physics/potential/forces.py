"""Electric force on a body (the shared 'force_calculation' feature of model.definition_force): the (D, E) pair the
Maxwell stress T = E D - 1/2 (E . D) I reads, of electrostatics on tensor grids, triangles and tetrahedra and of
electric_currents_ac (complex peak phasors, D = eps0 Re eps(omega) E with the real permittivity at the solved frequency
(eps_dc plus the dispersion): the time-averaged stress of dielectrophoresis; 0 Hz: the DC values) and of
electric_currents_transient (per step, model.definition_force.ForceSeries: D = eps0 eps_inf E + P of the step), and the
three FeatureTypes. electric_currents carries no permittivity (no eps_dc, no D): no force feature (its validation
refuses one, definition._force_refusal). electrostatics_bem has its own runtime behind the same feature (forces_bem:
the interaction of the panel charges, no stress surface)."""
from dataclasses import replace

import numpy as np

from ...core.backend import to_host
from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.definition_force import FORCE_FEATURE, force_feature_type
from ...model.schema import refusal_issue
from .solver_ac_fem import PotentialACFEMPhysics


def electric_stress_fields(solver) -> tuple:
    """(D, E): tuples of 2 (planar / axisymmetric (r, z)) or 3 per-item arrays of the latest solve (tensor: full grid
    float32 on the run backend, E = D = 0 in held cells; element meshes: element means; electric_currents_ac: host
    complex128 element means, real at 0 Hz; electric_currents_transient: its displacement_fields, host float64
    element means of the latest step, D = eps0 eps_inf E + the ferroelectric and pole polarisations; planar 2D D x the
    thickness setting on both, so the totals are the whole device's like its terminal currents). ValueError for an
    electric_currents solver (no D)."""
    displacement = getattr(solver, 'displacement_fields', None)   # electric_currents_transient
    if displacement is not None:
        D, E = displacement()
        if solver.dimensions == 2 and not solver.axisymmetric:   # whole device: T is linear in D
            D = tuple(solver.thickness * component for component in D)
        return D, E
    if isinstance(solver, PotentialACFEMPhysics):
        axes = 'xyz'[:solver.dimensions]
        values = solver._element_values
        stationary = solver.stationary
        E = []
        for axis in axes:
            real = values[f'E_{axis}_re']
            E.append(real if stationary else real + 1j * values[f'E_{axis}_im'])
        permittivity = solver._permittivity   # (n_elements, d) eps0 Re eps(omega), 0 off the window
        if solver.dimensions == 2 and not solver.axisymmetric:   # whole device: T is linear in D
            permittivity = permittivity * solver.thickness
        D = tuple(permittivity[:, index] * component for index, component in enumerate(E))
        return D, tuple(E)
    if getattr(solver, 'kind', None) != 'electrostatics':
        raise ValueError(f"force_calculation needs the electric displacement D: physics '{solver.name}' solves "
                         f"{getattr(solver, 'kind', type(solver).__name__)} (electric_currents has none; use "
                         'electrostatics, or electric_currents_ac)')
    state = solver.state()
    axes = 'xyz' if 'E_z' in state else 'xy'
    return tuple(state[f'D_{axis}'] for axis in axes), tuple(state[f'E_{axis}'] for axis in axes)


def _electrolytes(physics_spec) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == 'electrolyte']


def _electrolyte_refusal(vctx, physics_spec, feature_spec, values, path) -> list:
    """Electrostatics: refusal (overridable) of a force in a model with an enabled electrolyte: the ions' osmotic
    pressure is not in the stress; the build refuses a body touching one (_refuse_touching_electrolyte)."""
    names = [feature.name for feature in _electrolytes(physics_spec)]
    if not names:
        return []
    return [refusal_issue(
        vctx.spec, path, f"force_calculation in a model with the electrolyte {', '.join(names)}: the force on a body "
                         'in an electrolyte includes the osmotic pressure of the ions, which the Maxwell stress does '
                         'not hold',
        'the Maxwell stress alone, right for a body with no electrolyte cell beside it (one that touches an '
        'electrolyte stops at the build)')]


def _refuse_touching_electrolyte(ctx, feature_spec, surface) -> None:
    """ValueError when a cell / element the body's stress is read from lies in an enabled electrolyte: the osmotic
    pressure there is missing (no override: a term of the same size as the Maxwell stress)."""
    physics_spec = next(physics for physics in ctx.spec.physics
                        if any(feature is feature_spec for feature in physics.features))
    for feature in _electrolytes(physics_spec):
        mask = np.asarray(to_host(ctx.domain_mask(feature.selection)), dtype=bool).reshape(-1)
        touching = int(np.count_nonzero(mask[surface.read_items]))
        if touching:
            raise ValueError(f"{FORCE_FEATURE} '{feature_spec.name}': the body touches the electrolyte "
                             f"'{feature.name}' at {touching:,} of its {surface.read_items.size:,} surface faces, "
                             'where the osmotic pressure of the ions is missing from the Maxwell stress; select a '
                             'body surrounded by a plain dielectric or vacuum')


def _with_electrolyte_check(feature_type):
    """The force FeatureType with _refuse_touching_electrolyte after its build."""
    build = feature_type.apply

    def apply(ctx, solver, feature_spec, values, selection):
        total = build(ctx, solver, feature_spec, values, selection)
        _refuse_touching_electrolyte(ctx, feature_spec, total.surface)
        return total
    return replace(feature_type, apply=apply)


_DESCRIPTION = (
    'Force and torque on the selected body (its objects) from the Maxwell stress T = E D - 1/2 (E . D) I of the '
    'fields just outside it, summed over its outer faces (S outward: F = sum T . S, M = sum r x (T . S)); exact for '
    'a body surrounded by vacuum or a dielectric fluid whatever lies inside (held electrodes, dielectrics). {extra}'
    'Tensor meshes take the stress of the free cell beside each body face (cell-centre fields: first order in the '
    'cell size), element meshes the element mean beside each body edge / face. A face on the window edge takes the '
    "body's own stress (as if the medium continued); under model mirror planes the body joins its images; a body on "
    'a rotational sector cut joins all copies (only the axial force and torque remain); moments about the reference '
    'point. Scalars <feature>_force_* / _torque_* (scalar outputs); evaluated on read from the latest solution.')

ELECTROSTATIC_FORCE_FEATURE = _with_electrolyte_check(force_feature_type(
    None, grids=(TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH), stress_fields=electric_stress_fields,
    summary='Computes the electric force and torque on the selected objects, for example the pull between the plates '
            'of a capacitor or the torque on a rotor electrode.',
    description=_DESCRIPTION.format(
        extra="A model with an electrolyte is refused (its osmotic pressure is not in the stress) unless model_check "
              "is 'warning'; a body touching the electrolyte always is. "),
    validate=_electrolyte_refusal))

AC_FORCE_FEATURE = force_feature_type(
    None, grids=(TRIANGLE_MESH, TETRAHEDRON_MESH), stress_fields=electric_stress_fields,
    summary='Computes the time-averaged electric force and torque on the selected objects, for example the '
            'dielectrophoretic force on a particle in a liquid.',
    description=_DESCRIPTION.format(
        extra='Time average of the peak phasors: 1/2 Re(E D*) with D = eps0 Re(eps(omega)) E (the real permittivity '
              'of the surrounding medium at the frequency, dispersion included, as dielectrophoresis computes it; '
              'conduction currents and the dielectric loss only shape E); at 0 Hz the DC values. 2D planar: the '
              'whole device (x the thickness setting, N and N m, like the terminal currents). '))

TRANSIENT_FORCE_FEATURE = force_feature_type(
    None, grids=(TRIANGLE_MESH, TETRAHEDRON_MESH), stress_fields=electric_stress_fields, transient=True,
    whole_device=True,
    summary='Computes the electric force and torque on the selected objects at every time step, for example the pull '
            'between the electrodes of a switched actuator while it charges.',
    description=_DESCRIPTION.format(
        extra="Instantaneous: the step's E and D = eps0 eps_inf E + P (eps_inf = eps_dc without dispersion; P the "
              'ferroelectric polarisation and the Debye / Lorentz pole polarisations: the displacement the charge '
              'balance holds; conduction currents only shape E). 2D planar: the whole device (x the thickness '
              'setting, N and N m, like the terminal currents). '))
