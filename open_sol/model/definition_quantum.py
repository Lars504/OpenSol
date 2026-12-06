"""Shared feature records, feature names, unit conversions and result columns of the quantum features (the
quantum_noise study and the classical extractions it reads: loss budget, mechanical bath, nonlinear mode coupling,
levitated bead); plain data and helpers below the model runtime, imported by physics definitions and the study.

Units: every rate and frequency handed to model.quantum_seam is in rad/s; user-facing values (linewidths kappa / (2 pi),
detunings Delta / (2 pi), g0 / (2 pi) table columns, feedback damping Gamma_fb / (2 pi)) are in Hz and cross only
through hz_to_rad / rad_to_hz. A user value 0 (or empty) means 'from the solve', a positive value replaces the solved
number."""
import math
from dataclasses import dataclass, field

import numpy as np

from ..core.constants import HBAR, K_B
from .schema import QUANTUM_NOISE_STUDY, Param
from .solver_hooks import MechanicalBathSolver, QuantumFeatureSolver

QUANTUM_FEATURES_ATTRIBUTE = 'quantum_features'   # the solver list of solver_hooks.QuantumFeatureSolver

# feature type names (registered by the physics definitions of the later work packages)
LOSS_BUDGET_FEATURE = 'loss_budget'
STORED_PHOTONS_FEATURE = 'stored_photons'
CAVITY_DRIVE_FEATURE = 'cavity_drive'
QUANTUM_READOUT_FEATURE = 'quantum_readout'
NONLINEAR_COUPLING_FEATURE = 'nonlinear_mode_coupling'
PARAMETRIC_SOURCE_FEATURE = 'parametric_source'
MECHANICAL_BATH_FEATURE = 'mechanical_bath'
FEEDBACK_COOLING_FEATURE = 'feedback_cooling'
# features on an optical physics: the quantum_noise study eigen- (or mode-) solves every physics carrying an enabled one
# and every physics a nonlinear_mode_coupling names as its partner (quantum_optical_physics / record_optical_physics:
# the one rule of validation, estimates and run)
OPTICAL_QUANTUM_FEATURES = (LOSS_BUDGET_FEATURE, CAVITY_DRIVE_FEATURE, QUANTUM_READOUT_FEATURE,
                            NONLINEAR_COUPLING_FEATURE, PARAMETRIC_SOURCE_FEATURE)
PARTNER_PHYSICS_PARAM = 'partner_physics'   # nonlinear_mode_coupling: the second optical physics it reads
# the resonance (mode) number, 1-based, an optical quantum feature uses on its own physics / on partner_physics; the
# quantum_noise study selects it for display unless an optomechanical_coupling names that physics (its optical_mode)
OPTICAL_MODE_PARAM = 'optical_mode'
PARTNER_MODE_PARAM = 'partner_mode'
QUANTUM_FEATURES = OPTICAL_QUANTUM_FEATURES + (MECHANICAL_BATH_FEATURE, FEEDBACK_COOLING_FEATURE)
# the shared Param tuples of the features (detuning, input state, bath, readout) are defined here by the work packages
# that add the features (WP3 bath, WP4 drive / readout), not before: a Param nobody reads would only drift

# result tables: column names and their units, aligned (dynamic columns are appended after these by the feature)
LOSS_BUDGET_COLUMNS = ('resonance_number', 'frequency', 'linewidth', 'linewidth_absorption', 'linewidth_out',
                       'linewidth_ports', 'linewidth_radiation', 'q_factor', 'q_absorption', 'q_radiation',
                       'q_external', 'escape_efficiency', 'photons_per_watt', 'budget_residual')
LOSS_BUDGET_UNITS = ('1', 'Hz', 'Hz', 'Hz', 'Hz', 'Hz', 'Hz', '1', '1', '1', '1', '1', '1/W', '1')
BATH_COLUMNS = ('mechanical_mode', 'frequency', 'quality_factor', 'damping_rate', 'bath_temperature',
                'thermal_occupation', 'thermal_decoherence_rate', 'qf_product')
BATH_UNITS = ('1', 'Hz', '1', 'Hz', 'K', '1', 'Hz', 'Hz')
COOLING_COLUMNS = ('g0', 'coupling_rate', 'cooperativity', 'quantum_cooperativity', 'optical_damping',
                   'optical_spring', 'occupation', 'occupation_rates', 'occupation_limit', 'sideband_asymmetry')
COOLING_UNITS = ('Hz', 'Hz', '1', '1', 'Hz', 'Hz', '1', '1', '1', '1')
NONLINEAR_COUPLING_COLUMNS = ('mode', 'partner_mode', 'idler_mode', 'frequency', 'partner_frequency',
                              'frequency_mismatch', 'coupling_rate', 'coupling_phase', 'self_kerr', 'partner_self_kerr',
                              'cross_kerr', 'threshold_power', 'shg_efficiency')
NONLINEAR_COUPLING_UNITS = ('1', '1', '1', 'Hz', 'Hz', 'Hz', 'Hz', 'deg', 'Hz', 'Hz', 'Hz', 'W', '1/W')
LEVITATED_COLUMNS = ('axis', 'trap_frequency', 'stiffness', 'zero_point_motion', 'recoil_heating', 'gas_damping',
                     'gas_heating', 'total_heating', 'detection_efficiency', 'measurement_rate', 'imprecision_noise',
                     'backaction_noise', 'feedback_occupation', 'optimal_feedback_damping', 'conditional_occupation')
LEVITATED_UNITS = ('1', 'Hz', 'N/m', 'm', '1/s', 'Hz', '1/s', '1/s', '1', '1/s', 'm^2/Hz', 'N^2/Hz', '1', 'Hz', '1')
# xy series names (GUI combos and sweep plots read them: never rename) and their units
OUTPUT_NOISE_SERIES = (('output_noise', '1'), ('output_noise_db', 'dB'), ('output_noise_x', '1'),
                       ('output_noise_p', '1'))
DISPLACEMENT_SERIES = (('displacement_imprecision', 'm^2/Hz'), ('displacement_backaction', 'm^2/Hz'),
                       ('displacement_thermal', 'm^2/Hz'), ('displacement_zero_point', 'm^2/Hz'),
                       ('displacement_total', 'm^2/Hz'), ('displacement_sql', 'm^2/Hz'))


@dataclass
class QuantumFeatureRecord:
    """One quantum feature as its apply attached it to its solver (QUANTUM_FEATURES_ATTRIBUTE): the study (or the
    solver) fills `result` (a 'table' / 'xy' result dict); the feature's result callback returns it through
    record_result."""
    feature: str             # feature name (FeatureSpec.name)
    kind: str                # feature type name, e.g. 'cavity_drive'
    physics: str             # owning physics name
    values: dict             # resolved Param values (plain floats / lists / str)
    result: dict | None = None
    notes: list = field(default_factory=list)   # run notes (where numbers came from, skipped items)


def attach(solver, record) -> QuantumFeatureRecord:
    """Append record to the solver's quantum_features list (feature apply) -> record; TypeError when the solver has
    none (a solver type the feature is registered on lacks solver_hooks.QuantumFeatureSolver)."""
    if not isinstance(solver, QuantumFeatureSolver):
        raise TypeError(f"{record.kind} '{record.feature}': the solver {type(solver).__name__} of physics "
                        f"'{record.physics}' has no {QUANTUM_FEATURES_ATTRIBUTE} list (solver_hooks."
                        'QuantumFeatureSolver)')
    solver.quantum_features.append(record)
    return record


def record_result(record, label) -> dict:
    """The record's filled result; ValueError 'not solved yet: <label> ...' while the study has not filled it (label
    says what fills it, e.g. 'the cavity drive needs a quantum_noise study')."""
    if record.result is None:
        raise ValueError(f"not solved yet: {label} ({record.kind} '{record.feature}' of physics '{record.physics}')")
    return record.result


def feature_records(physics_by_name, kind=None) -> list:
    """Every QuantumFeatureRecord of the solvers of physics_by_name (runner order, apply order within a solver); with
    kind, those of that feature type only."""
    return [record for solver in physics_by_name.values() if isinstance(solver, QuantumFeatureSolver)
            for record in solver.quantum_features if kind is None or record.kind == kind]


def quantum_optical_physics(spec) -> tuple:
    """Names (spec order) of the physics a quantum_noise study solves as optical physics through its quantum features:
    the owner of an enabled OPTICAL_QUANTUM_FEATURES feature, and the partner_physics an enabled one names; () in any
    other study. The spec-side twin of record_optical_physics (validation, estimates, eigen_solved)."""
    if spec.study.type != QUANTUM_NOISE_STUDY:
        return ()
    names = set()
    for physics in spec.physics:
        for feature in physics.features:
            if not (feature.enabled and feature.type in OPTICAL_QUANTUM_FEATURES):
                continue
            names.add(physics.name)
            partner = feature.params.get(PARTNER_PHYSICS_PARAM) if isinstance(feature.params, dict) else None
            if isinstance(partner, str) and partner:
                names.add(partner)
    return tuple(physics.name for physics in spec.physics if physics.name in names)


def record_optical_physics(records) -> set:
    """Physics names the quantum records solve as optical physics (the run-side twin of quantum_optical_physics: the
    built records are the enabled features)."""
    names = set()
    for record in records:
        if record.kind in OPTICAL_QUANTUM_FEATURES:
            names.add(record.physics)
            partner = record.values.get(PARTNER_PHYSICS_PARAM)
            if isinstance(partner, str) and partner:
                names.add(partner)
    return names


def hz_to_rad(value):
    """2 pi value: a user frequency or rate in Hz (linewidth kappa / (2 pi), detuning, g0 / (2 pi), damping) as rad/s
    for the seam; float or float64 array; ValueError for a non-finite value."""
    converted = 2.0 * math.pi * np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(converted)):
        raise ValueError(f'hz_to_rad: non-finite frequency {value!r} Hz')
    return float(converted) if converted.ndim == 0 else converted


def rad_to_hz(value):
    """value / (2 pi): a seam rate or frequency in rad/s as the Hz a result column reports; float or float64 array;
    ValueError for a non-finite value."""
    converted = np.asarray(value, dtype=np.float64) / (2.0 * math.pi)
    if not np.all(np.isfinite(converted)):
        raise ValueError(f'rad_to_hz: non-finite rate {value!r} rad/s')
    return float(converted) if converted.ndim == 0 else converted
