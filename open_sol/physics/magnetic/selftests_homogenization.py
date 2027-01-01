"""Self-tests of the homogenized windings and cores and the 2D impedance matrix of magnetic_fields_ac
(homogenization.py, laminated_core, coil winding 'litz', impedance_matrix): the closed-form limits of the
homogenization formulas (CPU), a lamination stack resolved sheet by sheet against its homogenized region and the exact
1D solution, a litz bundle of 4 x 4 resolved round strands against the homogenized winding, and the impedance matrix's
reciprocity and superposition on triangles and tensor cells. cpu backend, host SuperLU. Registered by definition_ac."""
import math

import numpy as np

from ...core.constants import MU0, TENSOR_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import scaled_worst_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           RefinementSpec, SolverDefaultsSpec, StudySpec)
from .selftests import _Y_MIRROR_FACTOR, _derived_value, _mirror_y, _scalar_value
from .selftests_ac import MAGNETIC_AC_TYPE_NAME

_MAGNETIC = 'magnetic'
_COPPER = 5.8e7   # S/m


def _rectangle(name, x0, y0, x1, y1):
    return GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1})


def _ac_model(title, size, features, materials, geometry, frequency, mesh, derived_values=()):
    """Stationary planar magnetic_fields_ac-only P2 model (triangles) or tensor model on `mesh`, cpu backend."""
    settings = {'frequency': frequency, 'discretization': 'quadratic'}
    tensor = mesh.kind == TENSOR_MESH
    return ModelSpec(
        title=title, domain=DomainSpec(size_x=size[0], size_y=size[1]), geometry=list(geometry),
        materials=list(materials),
        physics=[PhysicsSpec(_MAGNETIC, MAGNETIC_AC_TYPE_NAME, settings=settings, features=list(features))],
        **({'mesh': mesh} if tensor else {'meshes': [mesh]}),
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=list(derived_values))


# ---- magnet_ac_homogenization_formulas (CPU) ----
_FORMULA_RADIUS = 1e-4          # m, strand radius
_FORMULA_FILL = 0.4
_FORMULA_SHEET = (1000.0, 2e6, 0.5e-3, 0.9)   # mu_s, sigma [S/m], thickness [m], stacking factor
_FORMULA_TOLERANCE = 1e-3       # relative: series / asymptotes against the Bessel and tanh forms
_NEAR_VACUUM_PERMEABILITY = 0.99999   # copper-like: within materials.NEAR_VACUUM
_BRANCH_TOLERANCE = 1e-9        # series / limit branches against the direct forms at their thresholds


def _strand_omega(ratio):
    """omega [rad/s] at which a / delta = ratio for a copper strand of _FORMULA_RADIUS."""
    delta = _FORMULA_RADIUS / ratio
    return 2.0 / (MU0 * _COPPER * delta ** 2)


def _check_formulas(results_by_name):
    """Low-frequency series and high-frequency asymptotes of the strand impedance, the proximity permeability and the
    lamination permeability; continuity across the series / tanh-limit branches; a litz winding of mu_dc
    _NEAR_VACUUM_PERMEABILITY against mu_dc = 1 (one warning), and mu_dc = 1.01 refused."""
    from ...core.model_check import ModelCheck
    from . import homogenization as h
    a = _FORMULA_RADIUS
    resistance_dc = 1.0 / (math.pi * a ** 2 * _COPPER)
    errors = {}
    small, large = 0.05, 50.0
    impedance = h.strand_internal_impedance(_strand_omega(small), _COPPER, a)
    errors['skin_low_resistance'] = abs((impedance.real / resistance_dc - 1.0) / (small ** 4 / 48.0) - 1.0)
    errors['skin_low_inductance'] = abs(impedance.imag / (_strand_omega(small) * MU0 / (8.0 * math.pi)) - 1.0)
    impedance = h.strand_internal_impedance(_strand_omega(large), _COPPER, a)
    asymptote = large / 2.0 + 0.25 + 3.0 / (64.0 * large)
    errors['skin_high_resistance'] = abs(impedance.real / resistance_dc / asymptote - 1.0)
    permeability = h.litz_proximity_permeability(_strand_omega(small), _COPPER, a, _FORMULA_FILL)
    errors['proximity_low_loss'] = abs(-permeability.imag / (_FORMULA_FILL * small ** 2 / 2.0) - 1.0)
    mu_s, sigma, thickness, stacking = _FORMULA_SHEET
    omega = 0.01 * 2.0 / (MU0 * mu_s * sigma * thickness ** 2)   # (d / delta)^2 = 0.01
    mu_in, mu_normal = h.lamination_permeabilities(omega, np.array([mu_s]), np.array([sigma]), thickness, stacking)
    expected = stacking * mu_s * omega * MU0 * mu_s * sigma * thickness ** 2 / 12.0
    errors['lamination_low_loss'] = abs(-complex(mu_in[0]).imag / expected - 1.0)
    errors['lamination_normal'] = abs(complex(mu_normal[0]) * (stacking / mu_s + 1.0 - stacking) - 1.0)
    # branches: the series just below its threshold and the tanh = 1 limit just beyond it against the direct forms
    from scipy.special import jve
    edge = h._SMALL_ARGUMENT
    for name, z in (('ratio_small_branch', 0.999 * edge * (1 + 1j) / math.sqrt(2.0)),
                    ('ratio_large_branch', 20.01 * (1 + 1j))):
        errors[name] = abs(complex(h.lamination_ratio(np.array([z]))[0]) / (np.tanh(z) / z) - 1.0)
    below = 0.999 * edge / math.sqrt(2.0)   # a / delta with |k a| = sqrt(2) a / delta just below the threshold
    argument = (1.0 - 1.0j) * below
    errors['polarizability_branch'] = abs(h.strand_polarizability(_strand_omega(below), _COPPER, a)
                                          / (jve(2, argument) / jve(0, argument)) - 1.0)
    direct = (argument / a) * jve(0, argument) / (2.0 * math.pi * a * _COPPER * jve(1, argument))
    errors['impedance_branch'] = abs(h.strand_internal_impedance(_strand_omega(below), _COPPER, a) / direct - 1.0)
    tolerances = {name: _BRANCH_TOLERANCE if name.endswith('branch') else _FORMULA_TOLERANCE for name in errors}
    # a litz winding is computed as vacuum: mu_dc just off 1 gives the same reluctivities, bit for bit; overridden, a
    # magnetic one too, and a non-uniform sigma_dc those of its mean
    reports, winding = [], np.array([True, True])

    def litz_reluctivity(mu_r, check=None, sigma=(_COPPER, _COPPER)):
        nu = np.full(2, 1.0 / (MU0 * mu_r))
        coils = [('litz', winding, a, _FORMULA_FILL)]
        return h.homogenized_reluctivities(nu, nu, np.array(sigma), _strand_omega(1.0), (), coils, 'self-test',
                                           check or ModelCheck(report=reports.append))[0]
    vacuum, warned_before = litz_reluctivity(1.0), len(reports)
    errors['litz_near_vacuum'] = float(np.abs(litz_reluctivity(_NEAR_VACUUM_PERMEABILITY) / vacuum - 1.0).max())
    errors['litz_near_vacuum_warnings'] = float(abs(len(reports) - 1) + warned_before)
    try:
        litz_reluctivity(1.01)
    except ValueError:
        errors['litz_magnetic_refused'] = 0.0
    else:
        errors['litz_magnetic_refused'] = 1.0
    overridden = []
    for name, arguments in (('litz_magnetic_overridden', {'mu_r': 1.01}),
                            ('litz_mean_conductivity', {'mu_r': 1.0, 'sigma': (0.5 * _COPPER, 1.5 * _COPPER)})):
        nu = litz_reluctivity(check=ModelCheck('warning', overridden.append), **arguments)
        errors[name] = float(np.abs(nu / vacuum - 1.0).max())
        tolerances[name] = 1e-14
    errors['litz_override_warnings'] = float(abs(len(overridden) - 2))
    tolerances.update(litz_near_vacuum=1e-14, litz_near_vacuum_warnings=0.5, litz_magnetic_refused=0.5,
                      litz_override_warnings=0.5)
    return scaled_worst_result(errors, tolerances)


# ---- magnet_ac_lamination_stack ----
_STACK_ELEMENT = 3.125e-5                          # m (sheet skin depth 0.25 mm at 2 kHz: 8 P2 elements)
_STACK_LENGTH, _STACK_WIDTH = 6e-3, 2 * _STACK_ELEMENT   # m: window, 1D in x (symmetry y faces: two element rows)
_STACK_DRIVE = 0.25e-3                             # m, held strip at x = 0
_STACK_START, _STACK_PITCH, _STACK_SHEETS = 1e-3, 0.625e-3, 6
_SHEET = (1000.0, 2e6, 0.5e-3)                     # mu_s, sigma [S/m], thickness [m]: stacking factor 0.8
_STACK_POTENTIAL = 1e-6                            # T m, held A of the drive strip
_STACK_FREQUENCIES = (500.0, 2000.0)               # Hz: d / delta = 1.0, 2.0
_RESOLVED_TOLERANCE = 3e-3     # resolved sheets (P2, 8 elements per skin depth) against the exact 1D solution
_HOMOGENIZED_TOLERANCE = 1e-6  # homogenized stack: A piecewise linear, exact for P2


def _stack_values():
    return [_scalar_value('P_eddy', f'{_MAGNETIC}_eddy_loss'), _scalar_value('P_mag', f'{_MAGNETIC}_magnetic_loss'),
            _scalar_value('W', f'{_MAGNETIC}_energy')]


def _stack_spec(kind, frequency):
    """'resolved': each sheet a zero-current solid conductor; 'homogenized': one laminated_core over the stack."""
    mu_s, sigma, thickness = _SHEET
    steel = {'mu_dc': mu_s, 'sigma_dc': sigma}
    geometry = [_rectangle('drive', 0.0, 0.0, _STACK_DRIVE, _STACK_WIDTH)]
    features = [FeatureSpec('drive', 'fixed_potential', ['drive'], {'potential': _STACK_POTENTIAL}),
                FeatureSpec('wall', 'magnetic_insulation', ['x_hi']), _mirror_y()]
    if kind == 'resolved':
        names = []
        for index in range(_STACK_SHEETS):
            x0 = _STACK_START + index * _STACK_PITCH
            names.append(f'sheet{index}')
            geometry.append(_rectangle(names[-1], x0, 0.0, x0 + thickness, _STACK_WIDTH))
            features.append(FeatureSpec(names[-1], 'coil', [names[-1]], {'conductor': 'solid', 'drive': 'current',
                                                                          'current': 0.0}))
        materials = [MaterialSpec('steel', properties=steel, selection=names)]
    else:
        stack_end = _STACK_START + _STACK_SHEETS * _STACK_PITCH
        geometry.append(_rectangle('stack', _STACK_START, 0.0, stack_end, _STACK_WIDTH))
        features.append(FeatureSpec('core', 'laminated_core', ['stack'],
                                    {'normal': 'x', 'stacking_factor': thickness / _STACK_PITCH,
                                     'thickness': thickness}))
        materials = [MaterialSpec('steel', properties=steel, selection=['stack'])]
    mesh = MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_STACK_ELEMENT)
    return _ac_model(f'Self-test: lamination stack, {kind}, {frequency:g} Hz (magnetic_fields_ac)',
                     (_STACK_LENGTH, _STACK_WIDTH), features, materials, geometry, frequency, mesh, _stack_values())


def _stack_specs():
    return {f'{kind}_{frequency:g}': _stack_spec(kind, frequency)
            for kind in ('resolved', 'homogenized') for frequency in _STACK_FREQUENCIES}


def _stack_solution(frequency):
    """(loss, energy) of the exact 1D solution x the y mirror images: zero net sheet currents, so H_y = H0 is
    uniform outside the sheets; A0 = mu0 H0 S, S = (L - h) - n d + n mu_s d tanh(g d / 2) / (g d / 2)."""
    from .homogenization import lamination_ratio
    mu_s, sigma, thickness = _SHEET
    omega = 2.0 * math.pi * frequency
    gamma = np.sqrt(1j * omega * MU0 * mu_s * sigma)
    ratio = complex(lamination_ratio(np.array([0.5 * thickness * gamma]))[0])
    path = (_STACK_LENGTH - _STACK_DRIVE) + _STACK_SHEETS * thickness * (mu_s * ratio - 1.0)
    field = _STACK_POTENTIAL / (MU0 * abs(path))
    scale = _Y_MIRROR_FACTOR * _STACK_WIDTH * MU0 * field ** 2
    return -0.5 * omega * scale * path.imag, 0.25 * scale * path.real


def _check_stack(results_by_name):
    """Resolved: eddy_loss and energy against the exact 1D solution (_RESOLVED_TOLERANCE); homogenized:
    magnetic_loss and energy against it (_HOMOGENIZED_TOLERANCE) and no eddy current."""
    errors, tolerances, measured = {}, {}, {}
    for frequency in _STACK_FREQUENCIES:
        loss, energy = _stack_solution(frequency)
        for kind, loss_name, tolerance in (('resolved', 'P_eddy', _RESOLVED_TOLERANCE),
                                           ('homogenized', 'P_mag', _HOMOGENIZED_TOLERANCE)):
            results = results_by_name[f'{kind}_{frequency:g}']
            values = {'loss': _derived_value(results, loss_name), 'energy': _derived_value(results, 'W')}
            measured[f'{kind}_{frequency:g}'] = values
            errors[f'{kind}_{frequency:g}_loss'] = abs(values['loss'] / loss - 1.0)
            errors[f'{kind}_{frequency:g}_energy'] = abs(values['energy'] / energy - 1.0)
            tolerances[f'{kind}_{frequency:g}_loss'] = tolerances[f'{kind}_{frequency:g}_energy'] = tolerance
        eddy = _derived_value(results_by_name[f'homogenized_{frequency:g}'], 'P_eddy')
        errors[f'homogenized_{frequency:g}_no_eddy'] = abs(eddy) / loss
        tolerances[f'homogenized_{frequency:g}_no_eddy'] = _HOMOGENIZED_TOLERANCE
        measured[f'exact_{frequency:g}'] = {'loss': loss, 'energy': energy}
    return scaled_worst_result(errors, tolerances, measured=measured)


# ---- magnet_ac_litz_bundle ----
_LITZ_BOX = 6e-3                       # m, square window, insulation faces
_LITZ_RADIUS, _LITZ_PITCH, _LITZ_SIDE = 0.1e-3, 0.3e-3, 4   # m, m, strands per side (fill 0.349)
_LITZ_RATIOS = (0.5, 1.0, 1.5)         # strand radius / skin depth
_LITZ_ELEMENT, _LITZ_FINE = 0.25e-3, 0.015e-3                # m: outer triangles, in the resolved strands
_LITZ_GAP, _LITZ_HOMOGENIZED = 0.05e-3, 0.1e-3               # m: bundle zone of the resolved / homogenized runs
_LITZ_TOLERANCE = {'resistance': 0.15, 'inductance': 0.03}   # homogenized vs resolved


def _litz_frequency(ratio):
    return 1.0 / (math.pi * MU0 * _COPPER * (_LITZ_RADIUS / ratio) ** 2)


def _litz_spec(kind, ratio):
    centre = 0.5 * _LITZ_BOX
    half = 0.5 * _LITZ_SIDE * _LITZ_PITCH
    geometry = [_rectangle('zone', centre - half - 0.2e-3, centre - half - 0.2e-3, centre + half + 0.2e-3,
                           centre + half + 0.2e-3)]
    if kind == 'resolved':
        names, features = [], []
        for row in range(_LITZ_SIDE):
            for column in range(_LITZ_SIDE):
                names.append(f'strand{row}_{column}')
                geometry.append(GeometrySpec(names[-1], 'circle', {
                    'cx': centre - half + (column + 0.5) * _LITZ_PITCH,
                    'cy': centre - half + (row + 0.5) * _LITZ_PITCH, 'r': _LITZ_RADIUS}))
                features.append(FeatureSpec(names[-1], 'coil', [names[-1]], {'conductor': 'solid',
                                                                              'drive': 'current', 'current': 1.0}))
        selection = names
    else:
        geometry.append(_rectangle('bundle', centre - half, centre - half, centre + half, centre + half))
        features = [FeatureSpec('litz', 'coil', ['bundle'], {
            'conductor': 'stranded', 'turns': _LITZ_SIDE ** 2, 'current': 1.0, 'winding': 'litz', 'strands': 1,
            'strand_diameter': 2.0 * _LITZ_RADIUS})]
        selection = ['bundle']
    # resolved: the skin layers in the strands, the proximity field between them on coarser cells; homogenized: no
    # skin layer is meshed, the zone resolves the smooth field over the bundle
    refinements = ([RefinementSpec('zone', _LITZ_GAP), *(RefinementSpec(name, _LITZ_FINE) for name in selection)]
                   if kind == 'resolved' else [RefinementSpec('zone', _LITZ_HOMOGENIZED)])
    mesh = MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='nonuniform', dx=_LITZ_ELEMENT, refinements=refinements)
    return _ac_model(f'Self-test: litz bundle, {kind}, a / delta = {ratio:g} (magnetic_fields_ac)',
                     (_LITZ_BOX, _LITZ_BOX), features,
                     [MaterialSpec('copper', properties={'sigma_dc': _COPPER}, selection=selection)], geometry,
                     _litz_frequency(ratio), mesh)


def _litz_specs():
    return {f'{kind}_{ratio:g}': _litz_spec(kind, ratio) for kind in ('resolved', 'homogenized')
            for ratio in _LITZ_RATIOS}


def _check_litz(results_by_name):
    """Per a / delta: the series impedance of the 16 resolved strands (each solid, 1 A: Z = sum V_k / 1 A) against
    the homogenized litz winding of 16 turns (R and L relative, _LITZ_TOLERANCE)."""
    errors, tolerances, measured = {}, {}, {}
    for ratio in _LITZ_RATIOS:
        resolved = results_by_name[f'resolved_{ratio:g}']
        voltage = sum(complex(resolved.result(_MAGNETIC, f'strand{row}_{column}')['voltage_re'],
                              resolved.result(_MAGNETIC, f'strand{row}_{column}')['voltage_im'])
                      for row in range(_LITZ_SIDE) for column in range(_LITZ_SIDE))
        omega = 2.0 * math.pi * _litz_frequency(ratio)
        reference = {'resistance': voltage.real, 'inductance': voltage.imag / omega}
        row = results_by_name[f'homogenized_{ratio:g}'].result(_MAGNETIC, 'litz')
        values = {'resistance': float(row['resistance']), 'inductance': float(row['inductance'])}
        measured[f'{ratio:g}'] = {'resolved': reference, 'homogenized': values}
        for name in values:
            errors[f'{ratio:g}_{name}'] = abs(values[name] / reference[name] - 1.0)
            tolerances[f'{ratio:g}_{name}'] = _LITZ_TOLERANCE[name]
    return scaled_worst_result(errors, tolerances, measured=measured)


# ---- magnet_ac_impedance_matrix ----
_MATRIX_BOX = 6e-3                     # m
_MATRIX_FREQUENCY = 1e4                # Hz
_MATRIX_DRIVES = {'c1': (1.0, 0.0), 'c2': (0.5, 30.0), 'bar': (0.2, -45.0)}   # A, deg
_MATRIX_TOLERANCE = 1e-9               # reciprocity: one linear operator, one factor
# superposition: the model run's stranded drive (J_applied per element) is stored in float32, so a current phasor with
# an inexact part (c2 at 30 deg) is off by up to 6e-8 of itself against the matrix's float64 unit currents
_SUPERPOSITION_TOLERANCE = 1e-7
_MATRIX_ELEMENT = 0.25e-3              # m, triangles and tensor cells: the identities hold on any mesh
_MATRIX_LENGTH = 0.05                  # m, the feature's subcircuit length (planar: per-metre Z x length)


def _matrix_spec(mesh_kind):
    mm = 1e-3
    geometry = [_rectangle('c1', 1 * mm, 2 * mm, 2 * mm, 4 * mm), _rectangle('c2', 4 * mm, 2 * mm, 5 * mm, 4 * mm),
                _rectangle('bar', 2.5 * mm, 2.5 * mm, 3.5 * mm, 3.5 * mm)]
    drives = {name: {'current': current, 'phase': phase} for name, (current, phase) in _MATRIX_DRIVES.items()}
    features = [FeatureSpec('c1', 'coil', ['c1'], {'conductor': 'stranded', 'turns': 10, **drives['c1']}),
                FeatureSpec('c2', 'coil', ['c2'], {'conductor': 'stranded', 'turns': 20, 'winding': 'litz',
                                                   'strands': 5, 'strand_diameter': 0.1 * mm, **drives['c2']}),
                FeatureSpec('bar', 'coil', ['bar'], {'conductor': 'solid', 'drive': 'current', **drives['bar']}),
                FeatureSpec('matrix', 'impedance_matrix', [], {'length': _MATRIX_LENGTH, 'loss_matrices': True})]
    if mesh_kind == TRIANGLE_MESH:
        mesh = MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_MATRIX_ELEMENT)
    else:
        mesh = MeshSpec(mode='uniform', dx=_MATRIX_ELEMENT)
    return _ac_model(f'Self-test: impedance matrix ({mesh_kind}, magnetic_fields_ac)', (_MATRIX_BOX, _MATRIX_BOX),
                     features, [MaterialSpec('copper', properties={'sigma_dc': _COPPER},
                                             selection=['c1', 'c2', 'bar'])],
                     geometry, _MATRIX_FREQUENCY, mesh)


def _matrix_specs():
    return {'triangles': _matrix_spec(TRIANGLE_MESH), 'tensor': _matrix_spec(TENSOR_MESH)}


def _subckt_impedance(text, names):
    """Z [n, n] at _MATRIX_FREQUENCY of the exported subcircuit, read back by core.circuit_transient.ac_sweep: 1 A
    into port j (its _n pins grounded), V_i = Z_ij at the _p pins."""
    from ...core.circuit_export import spice_name
    from ...core.circuit_transient import ac_sweep
    ports = [spice_name(name) for name in names]
    instance = 'X1 ' + ' '.join(f'{port}_p 0' for port in ports) + ' matrix\n'
    measured = np.empty((len(ports), len(ports)), dtype=np.complex128)
    for j, driven in enumerate(ports):
        sweep = ac_sweep(text + f'I1 0 {driven}_p AC 1\n' + instance, _MATRIX_FREQUENCY, label='impedance subckt')
        for i, port in enumerate(ports):
            measured[i, j] = sweep['node_voltages'][f'{port}_p']
    return measured


def _check_matrix(results_by_name):
    """Per mesh: Z symmetric (reciprocity, _MATRIX_TOLERANCE), each device's reported voltage = sum_j Z_ij I_j of
    the reported currents (_SUPERPOSITION_TOLERANCE), relative, on triangles sum_k R_k = Re Z (_MATRIX_TOLERANCE),
    and the exported subcircuit's Z (ac_sweep of the
    parsed netlist) = (Z + Z^T) / 2 x _MATRIX_LENGTH (_MATRIX_TOLERANCE; NaN without an export)."""
    errors, notes = {}, {}
    omega = 2.0 * math.pi * _MATRIX_FREQUENCY
    for run, results in results_by_name.items():
        table = results.result(_MAGNETIC, 'matrix')
        names = list(table['names'])
        impedance = (np.asarray(table['resistance'], dtype=np.float64)
                     + 1j * omega * np.asarray(table['inductance'], dtype=np.float64))
        scale = np.abs(impedance).max()
        if run == 'triangles':   # cells average the magnetic loss of the litz coil at its edge
            errors[f'{run}_loss_balance'] = float(table['loss_balance'])
        errors[f'{run}_symmetry'] = float(np.abs(impedance - impedance.T).max() / scale)
        rows = {name: results.result(_MAGNETIC, name) for name in names}
        currents = np.array([complex(rows[name]['current_re'], rows[name]['current_im']) for name in names])
        voltages = np.array([complex(rows[name]['voltage_re'], rows[name]['voltage_im']) for name in names])
        errors[f'{run}_superposition'] = float(np.abs(impedance @ currents - voltages).max() / np.abs(voltages).max())
        if table.get('export_file') != 'matrix.sub' or not table.get('export_text'):
            errors[f'{run}_subckt'] = float('nan')
            notes[run] = table.get('export_note', 'no export_file / export_text')
            continue
        expected = 0.5 * (impedance + impedance.T) * _MATRIX_LENGTH
        measured = _subckt_impedance(str(table['export_text']), names)
        errors[f'{run}_subckt'] = float(np.abs(measured - expected).max() / np.abs(expected).max())
    return scaled_worst_result(errors, {name: _SUPERPOSITION_TOLERANCE if name.endswith('superposition')
                                        else _MATRIX_TOLERANCE for name in errors}, export_notes=notes)


HOMOGENIZATION_SELFTEST_CASES = (
    SelfTestCase(
        name='magnet_ac_homogenization_formulas', label='Magnetic AC homogenization: closed-form limits',
        description=('CPU check of homogenization.py: round-strand internal impedance at a / delta = 0.05 (R / R_dc - '
                     '1 = X^4 / 48, internal inductance mu0 / (8 pi)) and 50 (R / R_dc = X / 2 + 1 / 4 + 3 / (64 X)), '
                     'proximity permeability mu\'\' = phi X^2 / 2 (fill 0.4, X = 0.05), lamination mu_in\'\' = F mu_s '
                     'omega mu0 mu_s sigma d^2 / 12 at (d / delta)^2 = 0.01 and the series normal permeability, each '
                     f'relative {_FORMULA_TOLERANCE:g}; the series branches just below their threshold and the tanh = '
                     f'1 limit just beyond it against the direct Bessel / tanh forms, relative {_BRANCH_TOLERANCE:g}; '
                     f'a litz winding of mu_dc {_NEAR_VACUUM_PERMEABILITY:g} takes the reluctivities of mu_dc 1 '
                     '(1e-14) with one warning; mu_dc 1.01 is refused, overridden (model_check) it takes them too, '
                     'and sigma_dc 0.5 / 1.5 x copper those of its mean (1e-14), one warning each. '
                     'error = the largest error over its tolerance; '
                     'tolerance 1.'),
        specs=lambda: {}, check=_check_formulas),
    SelfTestCase(
        name='magnet_ac_lamination_stack', label='Magnetic AC: laminated core, resolved and homogenized',
        description=(f'Planar magnetic_fields_ac, 1D in x ({_STACK_LENGTH * 1e3:g} x {_STACK_WIDTH * 1e3:g} mm, '
                     f'symmetry y faces, insulation x_hi), A = {_STACK_POTENTIAL:g} T m held on the first '
                     f'{_STACK_DRIVE * 1e3:g} mm; {_STACK_SHEETS} sheets mu_dc {_SHEET[0]:g}, sigma_dc {_SHEET[1]:g} '
                     f'S/m, {_SHEET[2] * 1e3:g} mm at pitch {_STACK_PITCH * 1e3:g} mm (F = 0.8) from x = '
                     f'{_STACK_START * 1e3:g} mm, at {_STACK_FREQUENCIES} Hz (d / delta = 1, 2), P2 triangles of '
                     f'{_STACK_ELEMENT * 1e6:g} um. Resolved: every sheet a solid conductor at 0 A (no net sheet '
                     'current, as closed laminations); homogenized: laminated_core (normal x) over the stack. Exact '
                     '1D solution: H uniform outside the sheets, the sheet flux mu_s d tanh(g d / 2) / (g d / 2); loss '
                     '= -omega mu0 |H0|^2 Im(S) / 2, energy = mu0 |H0|^2 Re(S) / 4 (x 4 mirror images). Resolved '
                     f'eddy_loss and energy relative {_RESOLVED_TOLERANCE:g}; homogenized magnetic_loss and energy '
                     f'relative {_HOMOGENIZED_TOLERANCE:g} (exact for P2) and eddy_loss 0. error = the largest error '
                     'over its tolerance; tolerance 1.'),
        specs=_stack_specs, check=_check_stack),
    SelfTestCase(
        name='magnet_ac_litz_bundle', label='Magnetic AC: litz bundle, resolved strands vs homogenized',
        description=(f'Planar magnetic_fields_ac in a {_LITZ_BOX * 1e3:g} mm insulated square: {_LITZ_SIDE} x '
                     f'{_LITZ_SIDE} copper strands of radius {_LITZ_RADIUS * 1e3:g} mm at pitch '
                     f'{_LITZ_PITCH * 1e3:g} mm (fill 0.349), each a solid conductor at 1 A (ideal transposition, in '
                     f'series: Z = sum V_k / 1 A), against the homogenized stranded coil (winding litz, '
                     f'{_LITZ_SIDE ** 2} turns over the bundle square) at a / delta = {_LITZ_RATIOS}; P2 triangles '
                     f'{_LITZ_FINE * 1e6:g} um in the strands and {_LITZ_GAP * 1e6:g} um around them (resolved), '
                     f'{_LITZ_HOMOGENIZED * 1e6:g} um around the bundle (homogenized). R relative '
                     f'{_LITZ_TOLERANCE["resistance"]:g}, L {_LITZ_TOLERANCE["inductance"]:g} (Maxwell Garnett '
                     'proximity and the local-field term are approximations for a 4 x 4 bundle). error = the largest '
                     'error over its tolerance; tolerance 1.'),
        specs=_litz_specs, check=_check_litz),
    SelfTestCase(
        name='magnet_ac_impedance_matrix', label='Magnetic AC: impedance matrix reciprocity and superposition',
        description=(f'Planar magnetic_fields_ac at {_MATRIX_FREQUENCY:g} Hz in a {_MATRIX_BOX * 1e3:g} mm insulated '
                     'square: a stranded coil (10 turns), a litz coil (20 turns x 5 strands of 0.1 mm) and a '
                     'current-driven solid copper bar, all driven at once (currents and phases differ), with the '
                     f'impedance_matrix feature, on P2 triangles and tensor cells of {_MATRIX_ELEMENT * 1e3:g} mm. Z '
                     f'symmetric, relative {_MATRIX_TOLERANCE:g}, and each reported device voltage = sum_j Z_ij I_j of '
                     f'the reported currents, relative {_SUPERPOSITION_TOLERANCE:g} (float32 storage of the stranded '
                     'drive); on triangles the loss matrices of the three add up to Re Z, '
                     f'relative {_MATRIX_TOLERANCE:g}; the SPICE subcircuit export (length '
                     f'{_MATRIX_LENGTH:g} m: R, L, K, H elements) parsed back by core.circuit_netlist and solved by '
                     'ac_sweep at the frequency (1 A into each port) gives (Z + Z^T) / 2 x length, relative '
                     f'{_MATRIX_TOLERANCE:g}. error = the largest error over its tolerance; tolerance 1.'),
        specs=_matrix_specs, check=_check_matrix),
)
