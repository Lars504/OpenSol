"""Terminal-matrix features of the potential physics (model layer, no cupy): the 'admittance_matrix' FeatureType of
electric_currents_ac (the Maxwell admittance Y = G + j omega C of every terminal, the impedance Z = Y^-1 when a ground
exists, and a SPICE subcircuit of the network as an export file), the side-by-side table of several terminal
matrices, the subcircuit export, the feature's validation and its memory / run-time counts. The table and export
helpers take plain (names, matrix) pairs: the static types' capacitance / conductance matrices
(definition_terminals) reuse them."""
import numpy as np

from ...core.circuit_export import REFERENCE_PIN, lumped_subckt, spice_name
from ...core.memory_estimate import COMPLEX128_BYTES, FLOAT64_BYTES, solver_items
from ...core.model_check import model_check_of
from ...fem.diffusion import cudss_back_end
from ...model.definition_helpers import EXPORT_CLASH_NOTE, apply_matrix_marker, subckt_export
from ...model.schema import FeatureType, Issue, feature_path
from .terminal_network import TERMINAL_COLUMNS, matrix_table, principal_pivot

ADMITTANCE_MATRIX_FEATURE = 'admittance_matrix'
# transient phase of the cuDSS block solve of the matrix columns (after the run's own solves; never overlaps them)
MATRIX_SOLVE_PHASE = 'terminal matrix columns'
_TABLE_KEYS = frozenset({'kind', 'columns', 'units', 'rows', 'names'})
_RESERVED_PINS = ('0', 'gnd', REFERENCE_PIN)   # core.circuit_export: ground names and the reference pin


# ---- tables and export (plain arrays) ----
def matrix_tables(names, parts) -> dict:
    """One 'table' of several (n, n) terminal matrices side by side: parts = ((matrix, quantity, unit, complex_split),
    ...), each formatted by terminal_network.matrix_table (same (i, j) rows), their value columns concatenated. Every
    full-matrix key is named after its quantity (a real matrix's 'matrix' key too); a repeated quantity raises."""
    merged = None
    width = len(TERMINAL_COLUMNS)
    for matrix, quantity, unit, complex_split in parts:
        table = matrix_table(names, matrix, quantity, unit, complex_split)
        if 'matrix' in table:
            table[quantity] = table.pop('matrix')
        if merged is None:
            merged = table
            continue
        merged['columns'] += table['columns'][width:]
        merged['units'] += table['units'][width:]
        merged['rows'] = [row + extra[width:] for row, extra in zip(merged['rows'], table['rows'])]
        for key, value in table.items():
            if key in _TABLE_KEYS:
                continue
            if key in merged:
                raise ValueError(f'matrix_tables: quantity {key!r} appears twice')
            merged[key] = value
    if merged is None:
        raise ValueError('matrix_tables needs at least one matrix')
    return merged


def node_subckt_export(feature_name, names, *, model_check, capacitance=None, conductance=None, admittance=None,
                       frequency=None, per_length=False, length=None, comment=None) -> dict:
    """Result keys of a terminal network's SPICE subcircuit (core.circuit_export.lumped_subckt kind 'node': pins = the
    terminals, then 'ref' = the grounds / reference): export_file '<feature>.sub' + export_text, or export_note with
    the reason when the matrices are no passive branch network (a negative branch beyond round-off, e.g. the
    capacitance part of a Maxwell-Wagner admittance: written as it is when model_check, the domain's
    core.model_check.ModelCheck, overrides; a nonsymmetric matrix of mixed mirror factors) or the names do not fit
    SPICE. Matrices are whole-device totals; per_length True divides them by `length` and lets the export
    multiply them back (the subcircuit states that length)."""
    scale = float(length) if per_length else 1.0
    matrices = {'capacitance': None if capacitance is None else np.asarray(capacitance) / scale,
                'conductance': None if conductance is None else np.asarray(conductance) / scale,
                'admittance': None if admittance is None else np.asarray(admittance) / scale}
    return subckt_export(feature_name, lambda: lumped_subckt(
        feature_name, names, kind='node', frequency=frequency, per_length=per_length,
        length=length if per_length else None, comment=comment, model_check=model_check, **matrices))


# ---- admittance_matrix of electric_currents_ac ----
def _admittance_result(session, solver, marker, feature_spec, options):
    """PotentialACFEMPhysics.admittance_matrix as a table [terminal_i, terminal_j, conductance, capacitance (+
    resistance, reactance with a ground)] plus the full matrices, the frequency, the thickness [m] of a
    planar model and the subcircuit export; 0 Hz: the real conductance (and resistance) only."""
    names, admittance = solver.admittance_matrix()
    stationary = solver.omega == 0.0
    if stationary:
        parts = [(admittance.real, 'conductance', 'S', None)]
    else:
        parts = [(admittance, 'conductance', 'S', ('capacitance', 'F', 1.0 / solver.omega))]
    if solver.grounds:
        impedance = principal_pivot(admittance, np.ones(len(names), dtype=bool))   # Z = Y^-1 (no second solve)
        parts.append((impedance.real, 'resistance', 'Ohm', None) if stationary
                     else (impedance, 'resistance', 'Ohm', ('reactance', 'Ohm', 1.0)))
    result = matrix_tables(names, parts)
    result['frequency'] = solver.frequency
    planar = solver.dimensions == 2 and not solver.axisymmetric
    if planar:
        result['thickness'] = float(solver.thickness)      # [m]: the matrices over it are per metre of line
    comment = (f"{feature_spec.name}: Maxwell admittance of the terminals of electric_currents_ac; pin "
               f"{REFERENCE_PIN} = the grounds" + (' (DC conductance, 0 Hz)' if stationary else ''))
    result.update(node_subckt_export(
        feature_spec.name, names, model_check=model_check_of(solver.domain),
        conductance=admittance.real if stationary else None,
        admittance=None if stationary else admittance, frequency=None if stationary else solver.frequency,
        per_length=planar, length=solver.thickness if planar else None, comment=comment))
    return result


def enabled_terminal_count(physics_spec, terminal_type='terminal') -> int:
    """Enabled features of terminal_type in the physics."""
    return sum(1 for feature in physics_spec.features if feature.enabled and feature.type == terminal_type)


def matrix_column_count(physics_spec, matrix_type=ADMITTANCE_MATRIX_FEATURE, terminal_type='terminal') -> int:
    """Columns one result of the matrix feature solves: the enabled terminals when an enabled matrix_type feature
    exists, else 0."""
    if not any(feature.enabled and feature.type == matrix_type for feature in physics_spec.features):
        return 0
    return enabled_terminal_count(physics_spec, terminal_type)


def _validate_admittance(vctx, physics_spec, feature_spec, values):
    """One enabled admittance_matrix per physics, at least one enabled terminal (errors); terminal names the
    subcircuit cannot take (warning: the export is skipped, the matrices stay)."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    matrices = [feature.name for feature in physics_spec.features
                if feature.enabled and feature.type == ADMITTANCE_MATRIX_FEATURE]
    if matrices and matrices[0] != feature_spec.name:
        issues.append(Issue('error', path, f"one admittance_matrix per physics: '{matrices[0]}' already computes it"))
    terminals = [feature.name for feature in physics_spec.features if feature.enabled and feature.type == 'terminal']
    if not terminals:
        issues.append(Issue('error', path, 'admittance_matrix needs at least one enabled terminal'))
    return issues + subckt_pin_issues(path, terminals)


def subckt_pin_issues(path, names) -> list:
    """Warning per terminal name the subcircuit export cannot take as a pin (not a SPICE name, a reserved pin, or the
    same SPICE name as an earlier terminal): the export is skipped, the matrices stay."""
    issues, pins = [], {}
    for name in names:
        try:
            pin = spice_name(name).lower()
        except ValueError:
            pin = ''
        if pin in _RESERVED_PINS or pin in pins or not pin:
            clash = f"the same SPICE name as '{pins[pin]}'" if pin in pins else 'a reserved SPICE pin name'
            issues.append(Issue('warning', path, f"terminal '{name}' gives {clash} ('0', 'gnd', "
                                                 f"'{REFERENCE_PIN}' are taken): the subcircuit export is skipped; "
                                                 'rename the terminal'))
        pins.setdefault(pin, name)
    return issues


def admittance_memory_items(context, n_dofs, n_unknowns, n_columns) -> tuple:
    """(host_items, transient_items) of one admittance_matrix result (solver_ac_fem._hybrid_matrix, n_columns
    terminals): per column the float64 lift and the complex128 values and reactions over all dofs, the complex128
    right-hand side, the coupling product, the block solution and its prolongation over the unknowns (host); on cuDSS
    the device solve vectors of the block (MATRIX_SOLVE_PHASE). Empty without columns."""
    if n_columns <= 0:
        return (), ()
    host_items = (('admittance-matrix columns: lifts (float64), values and reactions (complex128)',
                   n_columns * (FLOAT64_BYTES + 2 * COMPLEX128_BYTES) * int(n_dofs)),
                  ('admittance-matrix block: right-hand sides, coupling product, solutions (complex128)',
                   n_columns * 4 * COMPLEX128_BYTES * int(n_unknowns)))
    back_end = cudss_back_end(context.solvers)
    if back_end is None:
        return host_items, ()
    from ...solvers.direct_estimates import solve_peak_bytes   # lazy: keeps the definition import light
    transient = solver_items('linear', ((MATRIX_SOLVE_PHASE, 'cuDSS block solve of the admittance-matrix columns',
                                         n_columns * solve_peak_bytes(n_unknowns, COMPLEX128_BYTES,
                                                                      back_end == 'cudss_mixed')),))
    return host_items, tuple(transient)


_ADMITTANCE_DESCRIPTION = (
    'Maxwell admittance matrix of every enabled terminal (voltage, current, floating and circuit drives alike; the '
    'grounds are the reference at 0 V): I = Y V with I the currents into the domain, Y = G + j omega C, conductance '
    'Re Y [S] and capacitance Im Y / omega [F], whole device (2D planar x thickness, axisymmetric the whole ring, '
    'model mirror planes unfolded: each row x its terminal\'s mirror factor, as the terminal results). Computed after the solve on the same factorised operator: one block solve with a column '
    'per terminal (a voltage terminal at 1 V, a tied terminal fed 1 A, every other terminal input 0, an external '
    'circuit open), no refactorisation; the solved fields and terminal results are not changed. Reciprocity makes Y '
    'symmetric (mixed mirror factors do not: no subcircuit then); the diagonal is the self admittance, the off-diagonal entries are <= 0 for a passive conductor. With '
    'a ground also the impedance matrix Z = Y^-1 (V = Z I, open-circuit: every terminal current-driven): resistance '
    'Re Z, reactance Im Z [Ohm]; without a ground Y is singular (rows sum to 0) and Z is left out. 0 Hz (stationary '
    'DC conduction): the conductance (and resistance) only, the permittivity is not part of the operator. Result: a '
    'table of (terminal_i, terminal_j) rows plus names, frequency, thickness (2D planar) and the full matrices '
    '(keys conductance, capacitance, resistance, reactance), and a SPICE subcircuit (export_file '
    '<feature>.sub, written into the run '
    f'directory, {EXPORT_CLASH_NOTE}; export_text): pins = the terminals then ref (the grounds), branch capacitors '
    'C and resistors R = 1 / G of the Maxwell matrices (to ref the row sums, between terminals -Y_ij). 2D planar: '
    'the per-length matrices '
    'times the out-of-plane thickness as the length (the subcircuit says so). A network with a negative branch (e.g. '
    'the capacitance part of a frequency-dependent Maxwell-Wagner admittance) has no RC subcircuit: export_note says '
    'why and the matrices stay. One per physics.')


def admittance_matrix_feature(grids) -> FeatureType:
    """'admittance_matrix' of electric_currents_ac (PotentialACFEMPhysics.admittance_matrix)."""
    return FeatureType(
        ADMITTANCE_MATRIX_FEATURE, 'Admittance matrix', 'monitor', None, result_kind='table',
        summary='Conductance and capacitance between all terminals (and the impedance matrix when grounded), plus a '
                'circuit file of the equivalent resistor-capacitor network.',
        description=_ADMITTANCE_DESCRIPTION, apply=apply_matrix_marker, result=_admittance_result,
        validate=_validate_admittance, grids=grids)
