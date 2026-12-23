"""Feature effective_properties of solid_mechanics_3d on tetrahedra: stiffness, thermal expansion and density of the
uniform material that stands for a periodic cell (wiring layers, bump arrays, fillers): params, apply, result,
validation, estimates (runtime: effective_cell.py)."""
from ...core import time_estimate as te
from ...core.constants import TETRAHEDRON_MESH
from ...core.memory_estimate import FLOAT64_BYTES, INT32_BYTES, MemoryEstimate
from ...model.definition_helpers import element_order
from ...model.schema import STATIONARY_STUDY, FeatureType, Issue, Param
from .definition_process_steps import _ENTRIES_PER_UNKNOWN, _enabled, _refers_to
from .definition_rotating_frame import displacement_dofs

EFFECTIVE_PROPERTIES = 'effective_properties'
_AXES = 'xyz'
_TRACTION, _DISPLACEMENT = 'uniform_traction', 'uniform_displacement'   # = effective_cell.OPEN_FACES
_COMPONENTS = ('xx', 'yy', 'zz', 'yz', 'xz', 'xy')                      # = effective_cell.COMPONENT_NAMES
_COMPATIBLE = frozenset({EFFECTIVE_PROPERTIES, 'solid_probe'})
_SOLVES = 9.0        # six unit strains, three tractions of open faces

_PARAMS = (
    Param('open_faces', 'choice', _TRACTION, label='Faces that are not periodic',
          choices=(_TRACTION, _DISPLACEMENT),
          choice_labels=((_TRACTION, 'Uniform traction (soft neighbours)'),
                         (_DISPLACEMENT, 'Uniform displacement (stiff neighbours)')),
          help='Read when one axis is not periodic (a layer): what the neighbours do on its two faces. '
               'uniform_traction: a constant traction on the solid part of either face, the mean strain across is the '
               'difference of their mean displacements (the softer answer). uniform_displacement: the faces move as '
               'plates with the mean strain (the stiffer answer). A layer whose make-up changes only across it gives '
               'the same with both, and with every axis periodic.',
          tip='A single layer has no neighbour of its own kind above and below. The two choices bracket what the real '
              'neighbours do: if they differ much, model the layer together with its neighbours.'),
    Param('shown_strain', 'choice', 'xx', label='Shown load case', choices=_COMPONENTS,
          help='Mean strain whose displacement, strain and stress the fields show (yz, xz, xy: engineering shear).',
          tip='Which of the six test deformations is drawn.'),
    Param('shown_amount', 'float', 1e-3, label='Shown mean strain', unit='1', min=0.0, min_exclusive=True,
          help='Size of that mean strain; the fields scale with it, the table does not.',
          tip='How much the drawn cell is stretched or sheared.'),
)


def has_effective_cell(physics_spec) -> bool:
    """Whether the solid is a unit cell: its stationary study runs the unit strains."""
    return bool(_enabled(physics_spec, EFFECTIVE_PROPERTIES))


# ---- apply and result ----
def _apply(ctx, solver, feature_spec, values, selection):
    from .effective_cell import EffectiveCell
    from .solver_fem3d import SolidMechanicsFEMPhysics3D
    if not isinstance(solver, SolidMechanicsFEMPhysics3D):
        raise ValueError(f"effective_properties '{feature_spec.name}' needs solid_mechanics_3d on a tetrahedron mesh")
    return EffectiveCell(solver, feature_spec.name, values['open_faces'], values['shown_strain'],
                         values['shown_amount'])


def _result(session, solver, cell, feature_spec, options):
    return cell.result()


# ---- validation ----
def effective_cell_issues(vctx, physics_spec, settings_values, path, tetrahedra) -> list:
    """Physics-level rules of a unit cell."""
    cells = _enabled(physics_spec, EFFECTIVE_PROPERTIES)
    if not (cells and tetrahedra):
        return []   # another mesh: refused by the grids of the feature
    issues = []
    if len(cells) > 1:
        issues.append(Issue('error', path, 'one effective_properties per solid: the cell has one answer'))
    if vctx.study_type != STATIONARY_STUDY:
        issues.append(Issue('error', path, f'effective_properties is solved in a {STATIONARY_STUDY} study, not in '
                                           f'{vctx.study_type}'))
    open_axes = [axis for axis in _AXES if not settings_values.get(f'periodic_{axis}')]
    if len(open_axes) > 1:
        issues.append(Issue('error', path, 'effective_properties: a cell repeats along every axis, or (a layer) along '
                                           f"two: turn on periodic_{' / periodic_'.join(open_axes)}"))
    refused = [text for name, text in (
        ('piezoelectric', 'piezoelectric'), ('geometric_nonlinearity', 'geometric_nonlinearity'),
        ('stress_stiffening', 'stress_stiffening')) if settings_values.get(name)]
    if settings_values.get('formulation') == 'mixed':
        refused.append('formulation mixed')
    refused += [f'bloch_k{axis} != 0' for axis in _AXES
                if axis not in open_axes and settings_values.get(f'bloch_k{axis}')]
    refused += sorted({feature.type for feature in physics_spec.features
                       if feature.enabled and feature.type not in _COMPATIBLE})
    refused += [f"the coupling '{coupling.name}'" for coupling in vctx.spec.couplings
                if coupling.enabled and physics_spec.name in (coupling.source, coupling.target)]
    refused += [f'the feature {name}' for name in _refers_to(vctx, physics_spec)]
    study = vctx.spec.study
    if study.adaptation is not None:
        refused.append('mesh adaptation')
    if any(part is not None and getattr(part, 'reuse_build', False) for part in (study.sweep, study.parameter_study)):
        refused.append('reuse_build of a sweep')   # a new density alone does not solve again
    if refused:
        issues.append(Issue('error', path, 'effective_properties applies its own six unit strains to a cell without '
                                           f"supports and loads: not available with {', '.join(refused)}"))
    return issues


# ---- estimates ----
def _entries(mesh, context) -> tuple:
    nodes, order = displacement_dofs(mesh, context)
    return 3.0 * nodes, _ENTRIES_PER_UNKNOWN[3, order] * 3.0 * nodes


def _memory(values, n_selected_cells, mesh, context):
    unknowns, entries = _entries(mesh, context)
    return MemoryEstimate.from_items(host_items=(
        ('effective cell: reduced stiffness and its product (guess)', int(2 * (FLOAT64_BYTES + INT32_BYTES) * entries)),
        ('effective cell: six load cases (loads, displacements, products)',
         int(4 * 6 * FLOAT64_BYTES * unknowns))))


def with_effective_cell_time(estimate):
    """time_estimate of solid_mechanics_3d: `estimate` + the further load cases of a unit cell."""
    def time_estimate(settings_values, mesh, context):
        base = estimate(settings_values, mesh, context)
        if mesh.kind != TETRAHEDRON_MESH or not has_effective_cell(context.physics_spec):
            return base
        unknowns = 3.0 * (int(mesh.n_nodes) + (int(mesh.n_edges) if element_order(settings_values) == 2 else 0))
        entries = _ENTRIES_PER_UNKNOWN[3, element_order(settings_values)] * unknowns
        item = te.TimeItem('effective cell: load vectors, reduced stiffness (guess)', 'step', 1.0, 'guess',
                           (te.HostStream(60.0 * FLOAT64_BYTES * entries), te.PythonCalls(500.0)))
        return te.combine((base, te.TimeEstimate((item,)), context.solver_work(
            'linear', unknowns=unknowns, nnz=entries, value_bytes=FLOAT64_BYTES, dimensions=3, solves=_SOLVES - 1.0,
            factorizations=0.0)))
    return time_estimate


# ---- feature ----
def effective_properties_feature() -> FeatureType:
    """The effective_properties FeatureType (tetrahedra)."""
    return FeatureType(
        EFFECTIVE_PROPERTIES, 'Effective material of a cell', 'monitor', None, params=_PARAMS, result_kind='table',
        grids=(TETRAHEDRON_MESH,),
        summary='Computes the uniform material that behaves as one repeating cell of a fine structure, such as copper '
                'lines in oxide or an array of solder bumps, for use in a coarse model.',
        description=('Stationary study of a cell with periodic_x, _y and _z on (the structure repeats everywhere), '
                     'or with two of them (one layer that repeats in its plane; open_faces says what its neighbours '
                     'do); no supports or loads, the faces meshed alike. Lines: draw a thin slice, periodic along '
                     'them too. Six unit mean strains on one factorisation give the stiffness c11 .. c66 (Voigt xx, '
                     'yy, zz, yz, xz, xy, engineering shear) from the mean stress over the whole box (voids count as '
                     'volume without stress), the expansion from the stress of the cell heated by 1 K at no mean '
                     "strain, and the mean density. Initial stresses are not read. Result 'table' (quantity, value, "
                     'unit, bounds): c_ij with the averages of stiffness (upper bound) and compliance (lower, 0 with '
                     'voids) on the diagonal, alpha_xx .. alpha_xy, rho, youngs_modulus_x .., poisson_ratio_xy .. '
                     '(contraction along y per stretch along x), shear_modulus_yz .., solid_fraction, '
                     'isotropy_residual (0 = isotropic), and two checks near round-off: symmetry_residual, '
                     'energy_residual (mean stress against strain energy). Each is also a value of its own for '
                     'sweeps. The file <feature>.json (export_file, export_text) is a material entry {name, '
                     'properties} with c11 .. c66, alpha_xx, alpha_yy, alpha_zz and rho: put it on the uniform block '
                     'of the coarse model. Right where the strain of the coarse model hardly changes over one cell; '
                     'the stress inside the cell is not that of the block. Linear elastic only: no yield, creep or '
                     'viscosity.'),
        apply=_apply, result=_result, memory_estimate=_memory, memory_estimate_context=True)
