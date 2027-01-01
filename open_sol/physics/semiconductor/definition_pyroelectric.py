"""Model-layer feature pyroelectric_polarization of drift_diffusion (drift_diffusion._pyroelectric_polarization: P = p
(T - T_ref) at the lattice temperature the carriers see); imported by definition.py."""
from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ...core.mirror import mirror_faces
from ...model.definition_helpers import evaluates_to, merged_materials
from ...model.schema import FeatureType, Issue, Param, feature_path
from ..potential.pyroelectric import PYROELECTRIC_ARRAYS
from .solver import PYROELECTRIC_FEATURE

# float64 per cell: the coefficients of the axes, dT, P and the bound charge (as charge and scaled)
_ARRAYS_BESIDE_AXES, _ARRAYS_PER_AXIS = 3, 2


def _apply(ctx, solver, feature_spec, values, selection):
    reference = values['reference_temperature']
    solver.add_pyroelectric_polarization(ctx.domain_mask(selection.entities),
                                         solver.temperature if reference is None else reference)


def _validate(vctx, physics_spec, feature_spec, values):
    path, axes = feature_path(physics_spec, feature_spec), PYROELECTRIC_ARRAYS[:3 if vctx.spec.is_3d else 2]
    found, unknown = set(), False
    for material, properties, _ in merged_materials(vctx):
        if properties is None:   # reported at the material
            unknown = True
        elif material.selection:
            found.update(name for name in axes
                         if evaluates_to(properties.get(name), vctx.parameters, lambda value: value != 0.0))
    if not found and not unknown:
        return [Issue('error', path, f"no material sets {' / '.join(axes)}: give the pyroelectric coefficient of the "
                                     'crystal along the model axes')]
    normal = sorted(face for face in mirror_faces(vctx.spec) if f'pyroelectric_{face[0]}' in found)
    if normal:
        return [Issue('error', path, f"a pyroelectric coefficient normal to the mirror plane {', '.join(normal)}: the "
                                     'image half would be a crystal with the reversed polar axis. Model the whole '
                                     'crystal')]
    return []


def _memory(values, n_selected_cells, mesh, context):
    axes = 3 if context.spec.is_3d else 2
    return MemoryEstimate.from_items(host_items=[(
        'pyroelectric polarisation (float64)',
        (_ARRAYS_BESIDE_AXES + _ARRAYS_PER_AXIS * axes) * FLOAT64_BYTES * int(mesh.n_cells))])


PYROELECTRIC_POLARIZATION_FEATURE = FeatureType(
    PYROELECTRIC_FEATURE, 'Pyroelectric polarisation', 'domain_condition', 'domain',
    params=(Param('reference_temperature', 'float', None, optional=True, label='Reference temperature', unit='K',
                  min=0.0, min_exclusive=True,
                  help='T_ref of P = p (T - T_ref): the temperature at which surface charge had time to compensate the '
                       'crystal. Empty: the setting temperature.',
                  tip='Temperature at which the crystal shows no charge, usually the one it was stored at. Empty uses '
                      'the temperature of the physics.'),),
    summary='Lets warming or cooling charge a pyroelectric crystal, such as lithium niobate, while free and trapped '
            'carriers move to screen that charge.',
    description='Adds P = p (T - T_ref) to D = eps0 eps_dc E + P on the selected domains (semiconductor or insulator): '
                'bound charge -div P, sheet charge P . n on the surfaces and electrodes. p: material pyroelectric_x / _y '
                '/ _z along the model axes (r, z when axisymmetric). T: the coupled lattice temperature '
                '(heat_semiconductor_temperature, needs temperature_laws), without one the setting temperature '
                "everywhere (a sweep of it). time_stepping 'transient': P follows the temperature of every internal step "
                'and its change is displacement current at the terminals (a shorted plate: p A dT/dt), while carriers '
                "and bulk_traps react; steady studies and 'quasi_static': the carriers' steady state around the charge. "
                'A later feature takes shared cells. The coupled T has single precision (3e-5 K at 300 K): not for the '
                'mK signals of detectors. Without free carriers to resolve, electrostatics and '
                'electric_currents_transient (coupling heat_electric_pyroelectric) are the cheaper models. Not modelled: '
                'the heat a changing field releases.',
    apply=_apply, validate=_validate, memory_estimate=_memory, memory_estimate_context=True,
    grids=(TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH))
