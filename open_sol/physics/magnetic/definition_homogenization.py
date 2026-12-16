"""FeatureTypes of the coil matrices and the homogenized windings / cores (added to the magnetic definitions'
feature tuples): 'inductance_matrix' (magnetostatics_3d, tetrahedra), 'impedance_matrix' (magnetic_fields_ac and
magnetic_fields_ac_3d), 'laminated_core' (magnetic_fields_ac) and the litz Params of the magnetic_fields_ac coil.
The physics lives in the solvers (inductance_matrix / impedance_matrix / add_lamination) and homogenization.py."""
from ...model.schema import FeatureType, Param
from .homogenization import LAMINATION_NORMALS_2D, LAMINATION_NORMALS_3D, WINDINGS

_MATRIX_DESCRIPTION = (
    'Coil matrix by superposition: after the solve, each coil (and current-driven solid conductor) is driven alone at '
    'unit current on the same factorised operator (one extra direct solve per coil, no refactorisation), every '
    'other source (held potentials, external field, faces, remanence) off. Entries follow the coil results\' mirror '
    'conventions: a coil reaching model mirror planes is the unfolded one (its images in series). The matrix is '
    'symmetric (reciprocity) up to the solver tolerance when the coils share one mirror factor. Saturating models: '
    'the operator at the solved operating point (secant permeability, frozen). Result: a table of (row, column) '
    'entries plus names and the full matrix.')


class _MatrixMarker:
    """Runtime object of a matrix feature: the result reads the solver's matrix at request time."""

    def __init__(self, name):
        self.name = name


def _apply_marker(ctx, solver, feature_spec, values, selection):
    return _MatrixMarker(feature_spec.name)


def _inductance_result(session, solver, marker, feature_spec, options):
    names, matrix = solver.inductance_matrix()
    rows = [[names[i], names[j], float(matrix[i, j])] for i in range(len(names)) for j in range(len(names))]
    return {'kind': 'table', 'columns': ['coil_i', 'coil_j', 'inductance'], 'units': ['', '', 'H'], 'rows': rows,
            'names': list(names), 'matrix': matrix.tolist()}


def _impedance_table(solver, per_length):
    names, matrix = solver.impedance_matrix()
    omega = solver.omega
    units = ['', '', 'Ohm/m', 'H/m'] if per_length else ['', '', 'Ohm', 'H']
    rows = [[names[i], names[j], float(matrix[i, j].real), float(matrix[i, j].imag / omega)]
            for i in range(len(names)) for j in range(len(names))]
    return {'kind': 'table', 'columns': ['coil_i', 'coil_j', 'resistance', 'inductance'], 'units': units,
            'rows': rows, 'names': list(names), 'resistance': matrix.real.tolist(),
            'inductance': (matrix.imag / omega).tolist()}


def _impedance_result_2d(session, solver, marker, feature_spec, options):
    return _impedance_table(solver, not solver.axisymmetric)


def _impedance_result_3d(session, solver, marker, feature_spec, options):
    return _impedance_table(solver, False)


def inductance_matrix_feature(grids) -> FeatureType:
    """'inductance_matrix' of magnetostatics_3d (MagneticFEMPhysics3D.inductance_matrix; the tensor grid refuses)."""
    return FeatureType(
        'inductance_matrix', 'Inductance matrix', 'monitor', None, result_kind='table',
        summary='Self and mutual inductances of all coils, from one extra solve per coil.',
        description=_MATRIX_DESCRIPTION + ' L_ij = flux linkage of coil i per ampere in coil j [H]. Tetrahedra only.',
        apply=_apply_marker, result=_inductance_result, grids=grids)


def impedance_matrix_feature(grids, planar) -> FeatureType:
    """'impedance_matrix' of magnetic_fields_ac (planar True: tensor, triangles; per metre when not axisymmetric) /
    magnetic_fields_ac_3d (planar False)."""
    return FeatureType(
        'impedance_matrix', 'Impedance matrix', 'monitor', None, result_kind='table',
        summary='Resistance and inductance matrices Z = R + j omega L of all coils and current-driven conductors at '
                'the frequency, from one extra solve per device.',
        description=_MATRIX_DESCRIPTION + ' Z_ij = V_i / I_j: resistance Re Z, inductance Im Z / omega (planar 2D: '
                    'per metre of length). Stranded windings include their resistance on the diagonal (litz: its '
                    'skin impedance); voltage-driven solid conductors are refused (drive them by current).',
        apply=_apply_marker, result=_impedance_result_2d if planar else _impedance_result_3d, grids=grids)


def _apply_lamination(ctx, solver, feature_spec, values, selection):
    return solver.add_lamination(feature_spec.name, ctx.domain_mask(selection.entities), values['normal'],
                                 values['stacking_factor'], values['thickness'])


def _normal_param(three_d):
    if three_d:
        return Param('normal', 'choice', 'z', label='Lamination normal', choices=LAMINATION_NORMALS_3D,
                     help='Axis normal to the sheets: that axis gets the series normal permeability, the other two '
                          'the complex sheet permeability.',
                     tip='Direction the sheets are stacked along.')
    return Param('normal', 'choice', 'out_of_plane', label='Lamination normal', choices=LAMINATION_NORMALS_2D,
                 choice_labels=(('x', 'x (r)'), ('y', 'y (z)'), ('out_of_plane', 'Out of plane (phi)')),
                 help="Normal of the sheets: 'out_of_plane' = sheets parallel to the drawing (a planar transformer "
                      "core: both in-plane components get the complex sheet permeability); 'x' / 'y' (axisymmetric r "
                      "/ z) = sheets across the drawing (that component the series normal permeability).",
                 tip='Direction the sheets are stacked along.')


def laminated_core_feature(grids, three_d=False) -> FeatureType:
    """'laminated_core' of magnetic_fields_ac (2D normals) or magnetic_fields_ac_3d (three_d: x / y / z)."""
    return FeatureType(
        'laminated_core', 'Laminated core', 'domain_condition', 'domain',
        params=(_normal_param(three_d),
                Param('stacking_factor', 'float', 0.95, label='Stacking factor', unit='1', min=0.0, max=1.0,
                      min_exclusive=True, help='Sheet share of the stack (insulation and gaps the rest).',
                      tip='Share of the stack that is steel.'),
                Param('thickness', 'float', 0.35e-3, label='Sheet thickness', unit='m', min=0.0, min_exclusive=True,
                      help='Thickness d of one sheet; the eddy currents of each sheet enter as mu_in = F mu_s '
                           'tanh(g d / 2) / (g d / 2) + 1 - F, g^2 = j omega mu0 mu_s sigma (homogenization.py).',
                      tip='Thickness of one sheet.')),
        summary='Homogenizes a stack of thin conducting sheets: anisotropic, frequency-dependent complex permeability '
                'carries the sheet eddy-current loss; no bulk eddy current.',
        description=('The selected domains hold a lamination stack of the material\'s mu_dc (isotropic, the sheet '
                     'permeability; mu_dc_loss adds hysteresis loss) and sigma_dc (the sheet conductivity). In-plane '
                     '(along the sheets): mu_in = F mu_s tanh(g d/2) / (g d/2) + (1 - F), the exact 1D sheet in a '
                     'tangential field (low frequency: the classical loss sigma omega^2 B^2 d^2 / 24 per sheet '
                     'volume); across the sheets: mu_n = 1 / (F / mu_s + 1 - F) (sheets and gaps in series). The '
                     'region carries no eddy current of its own (each sheet\'s net current is zero); losses appear in '
                     'magnetic_loss / q_magnetic. Saturation (effective_curve) acts on the stack permeability, not '
                     'per sheet.'),
        apply=_apply_lamination, grids=grids)


def litz_coil_params() -> tuple:
    """The magnetic_fields_ac coil's winding Params (stranded coils): winding, strands, strand_diameter."""
    stranded = (('conductor', ('stranded',)),)
    return (
        Param('winding', 'choice', 'uniform', label='Winding model', choices=WINDINGS, visible_if=stranded,
              choice_labels=(('uniform', 'Uniform (fill factor)'), ('litz', 'Litz / round strands')),
              help="'uniform': resistance from fill_factor at DC; 'litz': round strands homogenized at the "
                   'frequency (homogenization.py): proximity loss through a complex permeability of the winding '
                   'cells (Maxwell Garnett of the strands), skin effect and the strands\' local field in a complex '
                   'resistance; the fill factor follows turns x strands x pi d^2 / 4 / area (leave fill_factor at '
                   '1). Needs mu_dc = 1 and one sigma_dc (the strand metal) on the winding.',
              tip='How the winding wire is modelled: as a uniform copper share or as many thin round strands (litz '
                  'wire).'),
        Param('strands', 'int', 1, label='Strands per turn', unit='1', min=1, visible_if=stranded,
              help="Round strands in parallel per turn (winding 'litz'; ideal transposition: equal currents).",
              tip='Number of thin strands making up each turn.'),
        Param('strand_diameter', 'float', 0.1e-3, label='Strand diameter', unit='m', min=0.0, min_exclusive=True,
              visible_if=stranded, help="Bare copper diameter of one strand (winding 'litz').",
              tip='Diameter of one strand.'),
    )
