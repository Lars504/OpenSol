"""Model-layer definition of mode_energy, the energy and loss shares of the vibration modes of the solids per material
or in a selection. Registered by definition.py (2D tensor and triangle meshes) and definition3d.py (tetrahedra). No cupy
at module level."""
import numpy as np

from ...core.backend import to_host
from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ...model.schema import FeatureType, Param
from .definition_common import MODAL_STUDIES, element_order
from .mode_energy import (BY_MATERIAL, BY_SELECTION, CHUNK_POINTS, MODE_ENERGY_COLUMNS, NO_MATERIAL, ROW_CHOICES,
                          ModeEnergy)

MODE_ENERGY_FEATURE = 'mode_energy'
_PARAMS = (
    Param('rows', 'choice', BY_MATERIAL, label='One row per', choices=ROW_CHOICES,
          choice_labels=((BY_MATERIAL, 'Material'), (BY_SELECTION, 'Selection')),
          help='material: one row per mode and material (cells painted by that material; mode 1 first, materials in '
               'the order of the model), only the part of each inside the selected domains when there is a selection. '
               'selection: one row per mode, the sum over the selected domains (none selected: the whole solid), the '
               'form a derived value reads: operation at, at = mode number - 1.',
          tip='What each line of the table stands for.\n\n- Material: how the energy and the loss of each vibration '
              'are shared between the materials.\n- Selection: one line per vibration for the selected parts '
              'together. Use '
              'this for a derived value or a sweep plot.'),
)


def _apply(ctx, solver, feature_spec, values, selection):
    """The runtime with the material labels and the selection mask of the elements (cells)."""
    labels = np.zeros(ctx.domain.materials.shape, dtype=np.int16)
    for index, region in enumerate(ctx.material_regions, start=1):
        if region.mask is None:
            raise RuntimeError(f"{MODE_ENERGY_FEATURE} '{feature_spec.name}': the mask of material '{region.name}' was "
                               'released before the feature applied')
        labels[np.asarray(to_host(region.mask), dtype=bool)] = index
    selected, part = None, 'all'
    if selection is not None and selection.entities and not selection.is_all:
        selected = np.asarray(to_host(ctx.domain_mask(selection.entities)), dtype=bool)
        part = ' + '.join(selection.entities)
    return ModeEnergy(feature_spec.name, values['rows'], labels,
                      (NO_MATERIAL, *(region.name for region in ctx.material_regions)), selected, part)


def _result(session, solver, runtime, feature_spec, options):
    return runtime.table(solver)


# float64 per quadrature point of one mode: points 2, inverse Jacobian 4, determinant and weight 2; per real part
# (two: a complex mode) displacement and strain of every element 3 + 6; the outputs of _point_outputs 16
_FLOATS_2D = 2 + 4 + 2 + 2 * (3 + 6) + 16
# tetrahedra, per chunk: weight 1, displacement 3, strain 6, the product with C 6, potential and gradient 4 + 3
_FLOATS_3D = 1 + 3 + 6 + 6 + 4 + 3
_ELEMENT_FLOATS = 4 + 1   # ElementEnergies and one product


def _memory(values, n_selected_cells, mesh, context):
    """Host arrays of one mode at a time and the material labels (int16)."""
    elements = int(mesh.n_cells)
    if mesh.kind == TETRAHEDRON_MESH:
        chunk = CHUNK_POINTS * _FLOATS_3D
    else:
        settings = context.physics_spec.settings if isinstance(context.physics_spec.settings, dict) else {}
        points = 4 if mesh.kind != TRIANGLE_MESH else 7 if element_order(settings) == 2 else 6
        chunk = elements * points * _FLOATS_2D
    return MemoryEstimate.from_items(host_items=(
        ('mode energy: points, strains and energies of one mode',
         FLOAT64_BYTES * (chunk + elements * _ELEMENT_FLOATS) + 2 * elements),))


def mode_energy_feature(grids):
    """The mode_energy FeatureType on the mesh kinds grids."""
    return FeatureType(
        MODE_ENERGY_FEATURE, 'Mode energy shares', 'monitor', 'domain', min_entities=0, params=_PARAMS,
        result_kind='table',
        summary='Lists for each vibration how much of its energy sits in each material, or in a selected part, and how '
                'much of its loss comes from there.',
        description=(
            'Energy and loss of every vibration mode of the last eigen-solve (eigenfrequency, optomechanics, '
            "quantum_noise) by material or in a selection. Result 'table': "
            f"{', '.join(MODE_ENERGY_COLUMNS)}. strain_share and electric_share (piezoelectric; void elements that "
            "carry "
            'the potential included): 1/2 int eps : C eps and 1/2 int E . eps E there over their sum in the whole '
            'solid; '
            'kinetic_share: 1/2 omega^2 int rho |u|^2 likewise; over all materials strain + electric = 1 and kinetic '
            '= 1. '
            'inverse_q: what the part brings to 1 / Q, (mechanical_loss_factor x strain energy + '
            'dielectric_loss_tangent x electric energy) / kinetic energy of the mode, i.e. loss factor x share, less '
            'what '
            'a tension dilutes (stress_stiffening); q_limit = 1 / inverse_q, the Q with this loss alone. The sum over '
            'the '
            'materials is 1 / Q of the material losses, exactly for the damped modes of triangles and tetrahedra; the '
            'modes of a piezoelectric solid and of a 2D tensor mesh are solved without these losses, there it is their '
            'first-order effect (note). Extras per mode: q_material (all materials), other_inverse_q (1 / Q of the '
            'resonance less the materials: absorbing layer, resistive electrode), q_total, dilution (kinetic / '
            '(strain + '
            'electric) energy: above 1 with a tension or springs). Complex (Bloch, damped) modes add real and '
            'imaginary '
            'part. Only the window counts, no absorbing layer. With mirror planes the shares are those of the full '
            'structure. thermoelastic_damping and gas films are losses of their own, not in this table: 1 / Q add. '
            "Mechanical loss of a part versus a parameter: rows selection, a derived value with source "
            "'<physics>.<this "
            "feature>', expression inverse_q, operation at, at = 0 (the first mode). Not on 3D tensor meshes."),
        apply=_apply, result=_result, memory_estimate=_memory, memory_estimate_context=True, grids=grids,
        result_studies=MODAL_STUDIES)
