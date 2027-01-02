"""Model layer of the 'line_parameters' feature of electric_currents_ac (no cupy): R, L, G and C per length of coupled
lines over frequency from one cross-section (line_parameters.LineProblem), their modes, the S parameters of a length and
its SPICE subcircuit or Touchstone file; validation and estimates. Registered by definition_ac."""
import numpy as np

from ...core.backend import to_host
from ...core.constants import TRIANGLE_MESH
from ...core.memory_estimate import COMPLEX128_BYTES, MemoryEstimate
from ...core.model_check import model_check_of
from ...core.sparameters import SParameters, sparameter_result
from ...model.definition_helpers import (EXPORT_CLASH_NOTE, count_value, is_axisymmetric, subckt_export,
                                         subckt_name_issues)
from ...model.geometry import GEOMETRY_KINDS
from ...model.schema import FeatureType, Issue, Param, feature_path
from ...solvers.direct_estimates import mesh_superlu_bytes

LINE_PARAMETERS_FEATURE = 'line_parameters'
EXPORTS = ('none', 'subcircuit', 'touchstone')
_QUANTITIES = (('resistance', 'Ohm/m'), ('inductance', 'H/m'), ('conductance', 'S/m'), ('capacitance', 'F/m'))
_MODE_QUANTITIES = (('impedance', 'Ohm'), ('effective_index', '1'), ('loss', 'dB/m'))
_REFUSED = {'contact_layer': 'contact layers', 'current_shell': 'current shells', 'periodic_condition':
            'a periodic condition'}


class LineMarker:
    """Runtime object: the feature's values, the regions of the grounds and terminals and the last LineResult."""

    def __init__(self, name, values, regions):
        self.name, self.values, self.regions = name, dict(values), regions
        self._kept = None   # (host material arrays, LineResult): results are asked for more than once

    @property
    def frequencies(self) -> np.ndarray:
        start, stop, count = (self.values[key] for key in ('frequency_start', 'frequency_stop', 'n_frequencies'))
        if count == 1:
            return np.array([start], dtype=np.float64)
        return (np.geomspace if self.values['spacing'] == 'logarithmic' else np.linspace)(start, stop, count)

    def extracted(self, solver):
        from .line_parameters import LineProblem   # lazy: numerics
        state = [np.array(to_host(array)) for array in solver._material_arrays().values()]
        if self._kept is None or not all(np.array_equal(old, new) for old, new in zip(self._kept[0], state)):
            self._kept = (state, LineProblem(solver, self.regions).extract(self.frequencies,
                                                                          self.values['skin_effect']))
        return self._kept[1]


def _conductor_features(physics_spec, kinds=('ground', 'terminal')) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type in kinds]


def _line_names(physics_spec) -> list:
    """Terminals that are lines, not floating conductors."""
    return [feature.name for feature in _conductor_features(physics_spec, ('terminal',))
            if not (isinstance(feature.params, dict) and feature.params.get('drive') == 'floating')]


def _apply(ctx, solver, feature_spec, values, selection):
    """LineMarker with the elements inside every ground and terminal (the solve is the result's)."""
    regions, shapes = {}, ctx.resolved_geometry
    for feature in _conductor_features(ctx.spec.physics_by_name(solver.name)):
        objects = [name for name in ctx.selection(feature.selection).objects
                   if name in shapes and GEOMETRY_KINDS[shapes[name].kind].entity_kind == 'domain']
        regions[feature.name] = to_host(ctx.domain_mask(objects)) if objects else None
    return LineMarker(feature_spec.name, values, regions)


def table_columns(names) -> list:
    """(column, unit, quantity, i, j) of the matrices (upper triangle) and (column, unit, quantity, mode, None) of the
    modes; ValueError when two columns get the same name."""
    columns = [(f'{quantity}_{first}_{names[j]}', unit, quantity, i, j) for quantity, unit in _QUANTITIES
               for i, first in enumerate(names) for j in range(i, len(names))]
    columns += [(f'{quantity}_mode_{mode + 1}', unit, quantity, mode, None) for quantity, unit in _MODE_QUANTITIES
                for mode in range(len(names))]
    if len({column for column, *_ in columns}) != len(columns):
        raise ValueError('the terminal names give two table columns of the same name: rename a terminal')
    return columns


def _result(session, solver, marker, feature_spec, options):
    """One table row per frequency, the matrices and modes as arrays, S parameters and the export file."""
    found = marker.extracted(solver)
    lines, values = found.lines, marker.values
    modes = {'impedance': lines.mode_impedance.real, 'effective_index': lines.effective_index,
             'loss': lines.loss_db_per_m}
    columns = table_columns(lines.names)
    data = [getattr(lines, quantity)[:, i, j] if j is not None else modes[quantity][:, i]
            for _, _, quantity, i, j in columns]
    gamma, voltages = lines.modes
    result = {}
    length, reference = values['line_length'], values['reference_impedance']
    if length is not None:
        network = SParameters(
            lines.frequency, lines.s_parameters(length, reference),
            tuple(f'{name}_{end}' for end in (1, 2) for name in lines.names),
            reference_planes=('start',) * len(lines.names) + (f'end, {length:.6g} m',) * len(lines.names),
            normalization='power_wave', references=np.full(2 * len(lines.names), reference),
            source=f'line parameters of {solver.name}')
        result.update(sparameter_result(network, feature_spec.name if values['export'] == 'touchstone' else None))
    result.update({
        'kind': 'table', 'columns': ['frequency'] + [column for column, *_ in columns],
        'units': ['Hz'] + [unit for _, unit, *_ in columns],
        'rows': np.column_stack([lines.frequency, *data]).tolist(), 'names': list(lines.names),
        'frequency': lines.frequency.copy(),
        **{quantity: getattr(lines, quantity).copy() for quantity, _ in _QUANTITIES},
        'propagation_constant_re': gamma.real.copy(), 'propagation_constant_im': gamma.imag.copy(),
        'mode_voltages_re': voltages.real.copy(), 'mode_voltages_im': voltages.imag.copy(),
        'characteristic_impedance_re': lines.characteristic_impedance.real.copy(),
        'characteristic_impedance_im': lines.characteristic_impedance.imag.copy(),
        'dc_resistance': found.dc_resistance.copy(), 'dc_inductance': found.dc_inductance.copy(),
        'external_inductance': found.external_inductance.copy(),
        'surface_impedance': {name: used.tolist() for name, used in found.surface.items()},
        'skin_depth_resolution': found.resolution.copy(), 'asymmetry': found.asymmetry})
    if length is not None and values['export'] == 'subcircuit':
        wanted = values['circuit_frequency']
        index = -1 if wanted is None else int(np.argmin(np.abs(np.log(lines.frequency / wanted))))
        result.update(subckt_export(feature_spec.name, lambda: lines.subckt(
            feature_spec.name, length, index, comment=f'{feature_spec.name}: pins <line>_1 at the start, <line>_2 at '
                                                      'the end, ref = the grounds',
            model_check=model_check_of(solver.domain))))
    return result


def _validate(vctx, physics_spec, feature_spec, values):
    """A planar cross-section with conductors and a ground, nothing the extraction leaves out, an ascending range."""
    path = feature_path(physics_spec, feature_spec)
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    issues = []
    names = _line_names(physics_spec)
    if vctx.spec.is_3d or is_axisymmetric(settings):
        issues.append(Issue('error', path, 'needs a planar 2D cross-section: the lines run perpendicular to the '
                                           'drawing'))
    if not names:
        issues.append(Issue('error', path, "needs at least one enabled terminal (drive other than 'floating') on the "
                                           'outline of a conductor: each one is a line'))
    if not _conductor_features(physics_spec, ('ground',)):
        issues.append(Issue('error', path, 'needs an enabled ground: the return conductor'))
    for feature in physics_spec.features:
        if feature.enabled and feature.type in _REFUSED:
            issues.append(Issue('error', path, f"not with {_REFUSED[feature.type]} ('{feature.name}')"))
    if values is not None:
        if values['n_frequencies'] > 1 and values['frequency_stop'] <= values['frequency_start']:
            issues.append(Issue('error', path, 'the last frequency must be above the first one'))
        if values['export'] != 'none' and values['line_length'] is None:
            issues.append(Issue('error', path, 'an exported file needs a line_length'))
        if values['export'] == 'subcircuit':
            issues += subckt_name_issues(path, names + ['ref'], 'terminal')
    try:
        table_columns(names)
    except ValueError as error:
        issues.append(Issue('error', path, str(error)))
    return issues


# ---- estimates ----
def _enabled(physics_spec) -> list:
    return [feature for feature in physics_spec.features
            if feature.enabled and feature.type == LINE_PARAMETERS_FEATURE]


def line_memory(physics_spec, mesh, order, dofs, entries) -> MemoryEstimate | None:
    """Host arrays of one extraction beside the kept solve; None without the feature."""
    if not _enabled(physics_spec):
        return None
    columns = len(_conductor_features(physics_spec, ('terminal',))) + 1
    return MemoryEstimate.from_items(host_items=(
        ('line parameters: factor at one frequency (complex128, counted fill, per result)',
         mesh_superlu_bytes(mesh, order, dofs, entries, complex_values=True)),
        ('line parameters: loads, solutions and unit potentials (host, per result)',
         6 * columns * COMPLEX128_BYTES * int(dofs))))


def line_time(context, unknowns, entries):
    """Two factorisations per frequency (along and across the line; the second falls away where the insulation has
    neither conductivity nor dispersion: a guess); None without the feature."""
    frequencies = 0
    for feature in _enabled(context.physics_spec):
        frequencies += count_value((feature.params or {}).get('n_frequencies'), context.parameters, _POINTS)
    if not frequencies:
        return None
    columns = len(_conductor_features(context.physics_spec, ('terminal',))) + 1
    return context.solver_work('linear', unknowns=float(unknowns), nnz=float(entries), value_bytes=COMPLEX128_BYTES,
                               dimensions=2, solves=2.0 * frequencies * columns, solves_kind='guess', per_step=False,
                               factorizations=2.0 * frequencies, factorizations_kind='guess',
                               factorizations_per_step=False, backend='cpu')


# ---- the feature ----
_POINTS = 21
_PARAMS = (
    Param('frequency_start', 'float', 1e6, label='First frequency', unit='Hz', min=0.0, min_exclusive=True,
          help='The direct-current limit is always part of the result (dc_resistance, dc_inductance).',
          tip='Lowest frequency of the table. The values at direct current are reported besides.'),
    Param('frequency_stop', 'float', 1e10, label='Last frequency', unit='Hz', min=0.0, min_exclusive=True,
          help='Quasi-TEM: the cross-section must stay far smaller than the wavelength in it.',
          tip='Highest frequency of the table. The cross-section must stay much smaller than the wavelength there.'),
    Param('n_frequencies', 'int', _POINTS, label='Number of frequencies', min=1, max=10000,
          help='Each one is a sparse factorisation (two where the insulation conducts or disperses).',
          tip='How many frequencies to compute.'),
    Param('spacing', 'choice', 'logarithmic', label='Spacing', choices=('logarithmic', 'linear'),
          choice_labels=(('logarithmic', 'Logarithmic'), ('linear', 'Linear')),
          help='Of the frequencies between the first and the last.',
          tip='Logarithmic: the same number per decade. Linear: equal steps, as measured S-parameter files have.'),
    Param('skin_effect', 'choice', 'automatic', label='Skin effect',
          choices=('automatic', 'resolved', 'surface_impedance'),
          choice_labels=(('automatic', 'Automatic'), ('resolved', 'Solve inside the conductors'),
                         ('surface_impedance', 'Surface impedance')),
          help='resolved: the current density inside every conductor (elements at its surface up to one skin depth '
               'deep with quadratic elements, half of one with linear). surface_impedance: (1 + j) / (sigma delta) + '
               'curvature / (2 sigma) on the outline, for conductors far thicker than the skin depth delta. '
               'automatic: per conductor and frequency the surface impedance where the mesh is too coarse for the '
               'skin depth and 2 area / perimeter >= 8 delta, else resolved; a warning where neither holds.',
          tip='At high frequency current flows in a thin skin at the conductor surface.\n\n- Automatic: solves inside '
              'the conductors while the mesh resolves that skin and describes it by a formula above.\n- Solve inside: '
              'needs a fine mesh at the surfaces.\n- Surface impedance: only for conductors much thicker than the '
              'skin.'),
    Param('line_length', 'float', None, label='Line length', unit='m', min=0.0, min_exclusive=True, optional=True,
          help='Of the S parameters and the exported file; the table is per metre. None: neither.',
          tip='Length of the line for its scattering parameters and the exported file. Leave empty for the values per '
              'metre only.'),
    Param('reference_impedance', 'float', 50.0, label='Reference impedance', unit='Ohm', min=0.0, min_exclusive=True,
          help='Of the S parameters (power waves, the same at every port).',
          tip='Impedance the scattering parameters refer to, usually 50 ohm.'),
    Param('export', 'choice', 'none', label='Exported file', choices=EXPORTS,
          choice_labels=(('none', 'None'), ('subcircuit', 'SPICE subcircuit'), ('touchstone', 'Touchstone')),
          help='subcircuit: <feature>.sub, a ladder of R, L and mutual parts between shunt C and G with the matrices '
               'at circuit_frequency, 20 cells per wavelength at that frequency. touchstone: <feature>.s<2n>p over all '
               f'frequencies. In the run directory ({EXPORT_CLASH_NOTE}).',
          tip='- SPICE subcircuit: resistors, inductors and capacitors for a circuit simulator, with the values at '
              'one frequency.\n- Touchstone: scattering parameters at all frequencies.'),
    Param('circuit_frequency', 'float', None, label='Frequency of the circuit', unit='Hz', min=0.0, min_exclusive=True,
          optional=True, visible_if=(('export', ('subcircuit',)),),
          help='The nearest computed frequency gives R, L, G and C of the subcircuit; None: the last one.',
          tip='Resistance and inductance change with frequency; the circuit holds those at the computed frequency '
              'closest to this one. Leave empty for the highest.'),
)
_DESCRIPTION = (
    'Resistance R, inductance L, conductance G and capacitance C per length over frequency of the lines whose '
    'cross-section is drawn (planar 2D, triangles), from one mesh; dV/dz = -(R + j omega L) I, dI/dz = -(G + j omega '
    'C) V, exp(+j omega t). Conductors are drawn objects with their sigma_dc: every enabled terminal on the outline of '
    'one is a line (its drive and value do not matter), a terminal with drive floating a conductor without a '
    'connection, the grounds together the return conductor. A ground on a window side, or on an object without '
    'conductivity, is a perfect conductor. Without such a ground the outer edges are free (no electric or magnetic '
    'flux of the lines passes; keep them a few line spacings away or use infinite_elements) and the return current '
    'flows in the grounded metal, whose resistance counts. Along the line: skin and proximity effect of all '
    'conductors (skin_effect) and eddy currents in other conducting materials, which count as connected to the '
    'ground. Across the line: the complex admittivity of the materials (permittivity, conductivity, dielectric loss '
    'and dispersion) at each frequency, whatever the frequency setting of the physics. Non-magnetic materials. '
    'Quasi-TEM: the cross-section must be far smaller than the wavelength; no radiation. Symmetry planes: every line '
    'must reach all of them. Result table, one row per frequency: resistance_<a>_<b>, inductance_.., conductance_.., '
    'capacitance_<a>_<b> of the lines a, b (Maxwell form: capacitance off the diagonal is negative), then per mode '
    'impedance_mode_<k> (real part; voltage over current on the line with the largest voltage), '
    'effective_index_mode_<k> and loss_mode_<k>. Keys: the full matrices (frequency, line, line), names, '
    'propagation_constant_re / _im, mode_voltages_re / _im (line, mode), characteristic_impedance_re / _im, '
    'dc_resistance, dc_inductance, external_inductance (perfect conductors: mu0 eps0 times the inverse vacuum '
    'capacitance, the high-frequency limit of L), surface_impedance (per conductor and frequency: replaced by its '
    'surface impedance), skin_depth_resolution (element depth over half a skin depth, > 1: too coarse), asymmetry. '
    'With a line_length also S parameters (ports <line>_1 at the start, then <line>_2) and a file (export). Lines '
    'that would amplify or break reciprocity are an error. api.layout_lines_model draws the cross-section from a '
    'chip layout and its process stack. photonic_link.line_extraction.line_from_parameters makes a '
    'travelling-wave electrode of it.')


LINE_PARAMETERS_FEATURE_TYPE = FeatureType(
    LINE_PARAMETERS_FEATURE, 'Line parameters', 'monitor', None, params=_PARAMS, result_kind='table',
    summary='Resistance, inductance, conductance and capacitance per length of coupled lines over frequency from '
            'their cross-section, with wave impedance, loss and a circuit or Touchstone file.',
    description=_DESCRIPTION, apply=_apply, result=_result, validate=_validate, grids=(TRIANGLE_MESH,))
