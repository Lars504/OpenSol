"""FeatureTypes of the coil matrices and the homogenized windings / cores (added to the magnetic definitions'
feature tuples): 'inductance_matrix' (magnetostatics on triangles, magnetostatics_3d on tetrahedra), 'impedance_matrix'
(magnetic_fields_ac and magnetic_fields_ac_3d), 'laminated_core' (magnetic_fields_ac) and the litz Params of the
magnetic_fields_ac coil.
The physics lives in the solvers (inductance_matrix / impedance_matrix / add_lamination) and homogenization.py. The
matrix features also write a SPICE subcircuit of the windings (core.circuit_export.lumped_subckt kind 'pair', through
model.definition_helpers.subckt_export)."""
import math

from ...core.circuit_export import lumped_subckt
from ...core.model_check import model_check_of
from ...model.definition_helpers import (EXPORT_CLASH_NOTE, MatrixMarker, apply_matrix_marker, subckt_export,
                                         subckt_name_issues)
from ...model.schema import FeatureType, Param, feature_path
from .homogenization import LAMINATION_NORMALS_2D, LAMINATION_NORMALS_3D, WINDINGS

# feature types whose names are the matrices' ports (coils; 3D AC: then the solid conductors), as the solvers order them
_DEVICE_TYPES = ('coil', 'solid_conductor')
_SUBCKT_TEXT = (
    ' The result also carries a SPICE subcircuit of the windings (export_file \'<feature>.sub\' in the run directory, '
    + EXPORT_CLASH_NOTE + '; pins <device>_p / <device>_n per device, current entering at _p): {network}. A matrix '
    'that has no passive network (not symmetric, e.g. devices of different mirror factors; L not positive definite; '
    'R not positive semidefinite) gives export_note with the reason instead; the matrices stay.')

_MATRIX_DESCRIPTION = (
    'Coil matrix by superposition: after the solve, each coil (and current-driven solid conductor) is driven alone at '
    'unit current on the same factorised operator (one extra direct solve per coil, no refactorisation), every '
    'other source (held potentials, external field, faces, remanence) off. Entries follow the coil results\' mirror '
    'conventions: a coil reaching model mirror planes is the unfolded one (its images in series). The matrix is '
    'symmetric (reciprocity) up to the solver tolerance when the coils share one mirror factor. Saturating models: '
    'the operator at the solved operating point (secant permeability, frozen). Result: a table, one row '
    'per pair: coil_i, coil_j, inductance (AC: resistance, inductance), plus the key names and the full matrix.')


def _inductance_table(solver, marker, feature_spec, per_length):
    """Table [coil_i, coil_j, inductance] of solver.inductance_matrix(), the full matrix and the subcircuit
    (per_length: the per-metre matrix times the feature's length)."""
    names, matrix = solver.inductance_matrix()
    rows = [[names[i], names[j], float(matrix[i, j])] for i in range(len(names)) for j in range(len(names))]
    result = {'kind': 'table', 'columns': ['coil_i', 'coil_j', 'inductance'],
              'units': ['', '', 'H/m' if per_length else 'H'], 'rows': rows, 'names': list(names),
              'matrix': matrix.tolist()}
    length = float(marker.values['length']) if per_length else None
    comment = (f'{feature_spec.name}: inductance matrix of the coils of {solver.type_label} ('
               + (f'planar: per-metre matrix x {length:.12g} m, no end effects' if per_length else 'whole device')
               + '; no winding resistance)')
    result.update(subckt_export(feature_spec.name, lambda: lumped_subckt(
        feature_spec.name, names, 'pair', inductance=matrix, per_length=per_length, length=length, comment=comment,
        model_check=model_check_of(solver.domain))))
    return result


def _inductance_result_2d(session, solver, marker, feature_spec, options):
    """_inductance_table plus 'asymmetry', the reciprocity diagnostic of MagneticFEMPhysics.inductance_matrix."""
    result = _inductance_table(solver, marker, feature_spec, not solver.axisymmetric)
    result['asymmetry'] = solver.inductance_asymmetry
    return result


def _inductance_result_3d(session, solver, marker, feature_spec, options):
    return _inductance_table(solver, marker, feature_spec, False)


def _impedance_result(solver, marker, feature_spec, per_length):
    """Table [coil_i, coil_j, resistance, inductance] of Z = R + j omega L (superconductivity on: + kinetic_inductance
    and kinetic_fraction = L_k,ij / L_ij), the full matrices and the subcircuit (per_length: the per-metre matrices
    times the feature's length)."""
    names, matrix = solver.impedance_matrix()
    omega = solver.omega
    units = ['', '', 'Ohm/m', 'H/m'] if per_length else ['', '', 'Ohm', 'H']
    rows = [[names[i], names[j], float(matrix[i, j].real), float(matrix[i, j].imag / omega)]
            for i in range(len(names)) for j in range(len(names))]
    result = {'kind': 'table', 'columns': ['coil_i', 'coil_j', 'resistance', 'inductance'], 'units': units,
              'rows': rows, 'names': list(names), 'resistance': matrix.real.tolist(),
              'inductance': (matrix.imag / omega).tolist(), 'frequency': solver.frequency}
    kinetic = getattr(solver, 'kinetic_inductance', None)
    if kinetic is not None:
        result['columns'] += ['kinetic_inductance', 'kinetic_fraction']
        units += [units[3], '1']
        for k, row in enumerate(rows):   # a mutual inductance of 0 has no fraction
            row += [float(kinetic.flat[k]), float(kinetic.flat[k]) / row[3] if row[3] else math.nan]
        result['kinetic_inductance'] = kinetic.tolist()
    length = float(marker.values['length']) if per_length else None
    comment = (f'{feature_spec.name}: impedance matrix Z = R + j omega L of {solver.type_label} at '
               f'{solver.frequency:.12g} Hz' + (f' (planar: per-metre matrices x {length:.12g} m, no end effects)'
                                                if per_length else ' (whole device)'))
    result.update(subckt_export(feature_spec.name, lambda: lumped_subckt(
        feature_spec.name, names, 'pair', impedance=matrix, frequency=solver.frequency, per_length=per_length,
        length=length, comment=comment, model_check=model_check_of(solver.domain))))
    return result


def _impedance_result_2d(session, solver, marker, feature_spec, options):
    return _impedance_result(solver, marker, feature_spec, not solver.axisymmetric)


def _impedance_result_3d(session, solver, marker, feature_spec, options):
    return _impedance_result(solver, marker, feature_spec, False)


def _apply_length_marker(ctx, solver, feature_spec, values, selection):
    """MatrixMarker of a planar impedance_matrix / inductance_matrix; its 'length' (read per result) follows a reused
    sweep build (BuildContext.follow_parameters; the solver must be a RerunSolver, else the sweep builds every
    value)."""
    marker = MatrixMarker(feature_spec.name, values)

    def set_length(length):
        if not length > 0.0:
            raise ValueError(f"{feature_spec.type} '{feature_spec.name}': length must be > 0 m, got {length}")
        marker.values['length'] = float(length)

    ctx.follow_parameters(feature_spec.params, values, ('length',), set_length, solver,
                          f"feature '{feature_spec.name}'")
    return marker


def _validate_matrix(vctx, physics_spec, feature_spec, values):
    """Device names the subcircuit export cannot take as ports (warnings: the export is skipped, the matrices stay)."""
    names = [feature.name for feature in physics_spec.features if feature.enabled and feature.type in _DEVICE_TYPES]
    return subckt_name_issues(feature_path(physics_spec, feature_spec), names, 'coil / conductor')


def _length_param(matrices) -> Param:
    """The planar 2D matrix features' 'length' Param (matrices: the per-metre matrices it scales, for the help)."""
    return Param('length', 'float', 1.0, label='Subcircuit length', unit='m', min=0.0, min_exclusive=True,
                 follows_parameters=True,
                 help=f'Planar geometry: out-of-plane length of the device; the subcircuit export multiplies the '
                      f'per-metre {matrices} by it (end windings and end effects are not included). Unused '
                      'axisymmetric (whole rings). Follows a reused sweep build (read per result).',
                 tip='Length of the device perpendicular to the drawing, used for the exported circuit.')


def inductance_matrix_feature(grids, planar=False, memory_estimate=None) -> FeatureType:
    """'inductance_matrix' of magnetostatics (planar True: triangles only, MagneticFEMPhysics.inductance_matrix; per
    metre when not axisymmetric, the 'length' Param scales its subcircuit) / magnetostatics_3d (planar False:
    tetrahedra, MagneticFEMPhysics3D.inductance_matrix). The tensor grids refuse (FeatureType.grids). memory_estimate:
    the FeatureType's, called with the physics' MemoryContext (values, n_cells, mesh, context)."""
    network = ('coupled inductors L_k with K elements k_ij = L_ij / sqrt(L_ii L_jj), no resistance (the coils carry '
               'none here)')
    if planar:
        network += '; planar geometry: the per-metre matrix times the length Param (no end effects), axisymmetric '\
                   'whole rings'
        text = (' L_ij = flux linkage of coil i per ampere in coil j [H/m planar (per metre of depth, as the coil '
                'results), H axisymmetric (whole rings)]. Triangle meshes only (the rectangular-cell solver keeps '
                'no factor for the unit solves). Linear models back-substitute on the kept factor; saturating ones '
                '(and nonlinear magnets: their differential recoil permeability) assemble and factorise the frozen '
                'operator once. The unscaled matrix is checked for reciprocity: result key asymmetry = max |L_ij - '
                'L_ji| / max |L| before the mirror factors; above the linear solver\'s round-off (1e-6 double, 1e-3 '
                'single precision, at least 100 x an iterative tolerance) the run warns: the entries carry solver '
                'errors of that size.')
    else:
        text = (' L_ij = flux linkage of coil i per ampere in coil j [H]. Tetrahedra only. Nonlinear magnets '
                '(magnet_coercivity) count with their recoil permeability (the operator is assembled and factorised '
                'once more).')
    return FeatureType(
        'inductance_matrix', 'Inductance matrix', 'monitor', None, result_kind='table',
        params=(_length_param('inductance matrix'),) if planar else (),
        summary='Self and mutual inductances of all coils, from one extra solve per coil.',
        description=_MATRIX_DESCRIPTION + text + _SUBCKT_TEXT.format(network=network),
        apply=_apply_length_marker if planar else apply_matrix_marker,
        result=_inductance_result_2d if planar else _inductance_result_3d, validate=_validate_matrix, grids=grids,
        memory_estimate=memory_estimate, memory_estimate_context=memory_estimate is not None)


def impedance_matrix_feature(grids, planar) -> FeatureType:
    """'impedance_matrix' of magnetic_fields_ac (planar True: tensor, triangles; per metre when not axisymmetric, the
    'length' Param scales its subcircuit) / magnetic_fields_ac_3d (planar False)."""
    network = ('per device R_kk in series with L_k, K elements for the mutual inductances and CCVS (H) elements for '
               'non-zero mutual resistances, extracted at the frequency (an equivalent valid near it only)')
    if planar:
        network += '; planar geometry: the per-metre matrices times the length Param (no end effects), axisymmetric '\
                   'whole rings'
    params = (_length_param('resistance and inductance matrices'),) if planar else ()
    return FeatureType(
        'impedance_matrix', 'Impedance matrix', 'monitor', None, result_kind='table', params=params,
        summary='Resistance and inductance matrices Z = R + j omega L of all coils and current-driven conductors at '
                'the frequency, from one extra solve per device.',
        description=_MATRIX_DESCRIPTION + ' Z_ij = V_i / I_j: resistance Re Z, inductance Im Z / omega (planar 2D: '
                    'per metre of length). Stranded windings include their resistance on the diagonal (litz: its '
                    'skin impedance); voltage-driven solid conductors are refused (drive them by current). With '
                    'superconductivity also kinetic_inductance: the part of L_ij that the kinetic energy of the '
                    'supercurrents holds, L_k,ij = Re int mu0 lambda^2 J_i . J_j* dV at unit currents (the geometric '
                    'part is the difference; the subcircuit takes the total L), and kinetic_fraction = L_k,ij / L_ij.'
                    + _SUBCKT_TEXT.format(network=network),
        apply=_apply_length_marker if planar else apply_matrix_marker,
        result=_impedance_result_2d if planar else _impedance_result_3d,
        validate=_validate_matrix, grids=grids)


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
                   '1). Needs mu_dc = 1 (up to 1e-3 off it, as copper: computed as 1, with a warning), one '
                   'sigma_dc (the strand metal) on the winding and a fill up to 0.9069 (hexagonal packing); '
                   "solver_defaults.model_check 'warning' runs others: mu_dc as 1, the mean sigma_dc, a fill "
                   'up to 1.',
              tip='How the winding wire is modelled: as a uniform copper share or as many thin round strands (litz '
                  'wire).'),
        Param('strands', 'int', 1, label='Strands per turn', unit='1', min=1, visible_if=stranded,
              help="Round strands in parallel per turn (winding 'litz'; ideal transposition: equal currents).",
              tip='Number of thin strands making up each turn.'),
        Param('strand_diameter', 'float', 0.1e-3, label='Strand diameter', unit='m', min=0.0, min_exclusive=True,
              visible_if=stranded, help="Bare copper diameter of one strand (winding 'litz').",
              tip='Diameter of one strand.'),
    )
