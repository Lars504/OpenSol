"""Self-tests of an applied field beside model mirror planes (mirror_fields): the rules on a CPU table (which field
fits which plane, the refused pair of odd planes, the reference point), and the 1 x 0.1 mm magnetostatics layout of
selftests (a permeable band across the height, symmetry y faces) in an applied B_y normal to both mirror planes, on the
tensor grid (the outer ring held except the mirror rows: the exact finite-volume solution of the cells) and on
triangles P1 / P2 (the x faces held: the exact continuous solution). Holding the mirror rows too would force A0 there
and bend the field: the 1D answers fail. Specs built fresh; registered by definition_magnetostatics."""
import math

import numpy as np

from ...core.constants import MU0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, max_relative_error, relative_error, scaled_worst_result
from ...model.spec import FeatureSpec, MaterialSpec
from .mirror_fields import external_field_mirror_problems, reference_point
from .selftests import (_APPLIED_FIELD, _BAND, _LENGTH, _TOLERANCE, _WIDTH, _Y_MIRROR_FACTOR, _band_rectangle,
                        _derived_value, _energy_value, _in_range, _mirror_y, _model, _report, _window_field)
from .selftests_fem import _EXACT, _FLOAT32, _PROBE_X, _fem_model, _probe_values, _probes

_BAND_PERMEABILITY = 10.0          # mu_dc of the band (exact in float32): H drops 10x inside it, B_y does not


def _features():
    """Fresh features: symmetry on both y faces (B_y normal to them) and the applied B_y."""
    return [_mirror_y(), FeatureSpec('applied', 'external_field', ['all'], {'B_x': 0.0, 'B_y': _APPLIED_FIELD})]


def _materials():
    return [MaterialSpec('band', properties={'mu_dc': _BAND_PERMEABILITY}, selection=['band'])]


def _tensor_specs():
    """'run': the band in the applied B_y on the uniform 10 um tensor grid (float64 exact CG)."""
    return {'run': _model('Self-test: applied field beside symmetry planes (magnetostatics)', _features(),
                          materials=_materials(), geometry=[_band_rectangle('band', *_BAND)],
                          derived_values=[_energy_value()])}


def _triangle_specs():
    """'linear' / 'quadratic': the band in the applied B_y on 10 um triangles, probes A at _PROBE_X."""
    points, probes = _probes()
    return {order: _fem_model('Self-test: applied field beside symmetry planes on triangles (magnetostatics)',
                              [*_features(), *probes], materials=_materials(),
                              geometry=[_band_rectangle('band', *_BAND), *points], derived_values=[_energy_value()],
                              discretization=order) for order in ('linear', 'quadratic')}


def _check_tensor(results_by_name):
    """The ring columns x_lo / x_hi hold A0 = -B0 x_c at their centres, the mirror rows are free: one H_y = H0 over
    every face between them (no current), H0 = B0 (x_hi_c - x_lo_c) / sum of the face reluctances (half cells mu dx /
    2), so B_y = mu H0 and B_x = 0 in the free cells; energy = sum over the free cells of mu H0^2 / 2 dx dy, x 4 (the
    two y mirror images)."""
    results = results_by_name['run']
    flux_x, edges, _ = _window_field(results, 'B_x')
    flux_y, _, _ = _window_field(results, 'B_y')
    field_y, _, _ = _window_field(results, 'H_y')
    widths = np.diff(edges)
    centres = 0.5 * (edges[:-1] + edges[1:])
    permeability = MU0 * np.where(_in_range(edges, *_BAND), float(np.float32(_BAND_PERMEABILITY)), 1.0)
    half = 0.5 * widths * permeability                     # dA / H over a half cell
    resistance = float(np.sum(half[:-1] + half[1:]))       # the faces between the ring column centres
    field = _APPLIED_FIELD * (centres[-1] - centres[0]) / resistance
    free = slice(1, -1)                                    # every row is free (both y faces are mirror planes)
    expected_y = permeability[free, None] * field
    energy_expected = (_Y_MIRROR_FACTOR * _WIDTH * 0.5 * field ** 2
                       * float(np.sum(permeability[free] * widths[free])))
    energy = _derived_value(results, 'W')
    scale = float(np.max(np.abs(expected_y)))
    errors = {'B_y': max_relative_error(flux_y[free], expected_y, scale),
              'B_x': max_relative_error(flux_x[free], 0.0, scale),
              'H_y': max_relative_error(field_y[free], field, field),
              'energy': relative_error(energy, energy_expected)}
    return _report(energy, energy_expected, errors, H0_A_per_m=field, energy_J_per_m=energy,
                   energy_expected_J_per_m=energy_expected)


def _check_triangles(results_by_name):
    """P1 and P2: A = 0 at x = 0 and -B0 L at x = L (held), the y faces free: H_y = H0 = B0 L / (mu0 (L - t + mu t))
    everywhere, A piecewise linear (in both spaces): probes (float32) and W (float64, x 4: the y mirror images)."""
    lower, upper = _BAND
    thickness = upper - lower
    permeability = float(np.float32(_BAND_PERMEABILITY))
    field = _APPLIED_FIELD * _LENGTH / (MU0 * (_LENGTH - thickness + permeability * thickness))
    band_flux, outer_flux = MU0 * permeability * field, MU0 * field
    positions = np.array(_PROBE_X)
    expected_potential = -(outer_flux * np.minimum(positions, lower) + band_flux * np.clip(positions - lower, 0.0,
                           thickness) + outer_flux * np.maximum(positions - upper, 0.0))
    expected_energy = _Y_MIRROR_FACTOR * _WIDTH * 0.5 * field * _APPLIED_FIELD * _LENGTH
    errors, details = {}, {}
    for order, results in results_by_name.items():
        energy = _derived_value(results, 'W')
        measured_potential = _probe_values(results)
        errors[f'{order}_A_probes'] = max_relative_error(measured_potential, expected_potential)
        errors[f'{order}_energy'] = abs(energy / expected_energy - 1.0)
        details[order] = {'W': energy, 'A_probes': measured_potential.tolist()}
    tolerances = {name: _EXACT if name.endswith('energy') else _FLOAT32 for name in errors}
    return scaled_worst_result(errors, tolerances, measured=details, H_expected=field,
                               A_expected=expected_potential.tolist(), energy_expected=expected_energy)


def _check_rules(_results_by_name):
    """external_field_mirror_problems and reference_point on a table of planes and fields (CPU, no run)."""
    checks = SubChecks()
    field = 1e-3
    table = (   # (name, faces, field, potential, expected number of problems)
        ('2d_even_normal', {'y_lo': 1}, (0.0, field), 'vector_2d', 0),
        ('2d_even_along', {'y_lo': 1}, (field, 0.0), 'vector_2d', 1),
        ('2d_odd_along', {'x_lo': -1}, (0.0, field), 'vector_2d', 0),
        ('2d_odd_normal', {'x_lo': -1}, (field, 0.0), 'vector_2d', 1),
        ('2d_two_odd_varying', {'x_lo': -1, 'x_hi': -1}, (0.0, field), 'vector_2d', 1),
        ('2d_two_odd_constant', {'x_lo': -1, 'x_hi': -1}, (0.0, 0.0), 'vector_2d', 0),
        ('3d_eighth', {'x_lo': -1, 'y_lo': -1, 'z_lo': 1}, (0.0, 0.0, field), 'vector_3d', 0),
        ('3d_tilted', {'z_lo': 1}, (field, 0.0, field), 'vector_3d', 1),
        ('3d_round_off', {'z_lo': 1}, (1e-13 * field, 0.0, field), 'vector_3d', 0),
        ('scalar_odd_normal', {'z_lo': -1}, (0.0, 0.0, field), 'scalar_3d', 0),
        ('scalar_even_normal', {'z_lo': 1}, (0.0, 0.0, field), 'scalar_3d', 1),
        ('scalar_two_odd_varying', {'z_lo': -1, 'z_hi': -1}, (0.0, 0.0, field), 'scalar_3d', 1),
        ('scalar_two_even_along', {'x_lo': 1, 'x_hi': 1}, (0.0, 0.0, field), 'scalar_3d', 0),
    )
    for name, faces, values, potential, expected in table:
        found = len(external_field_mirror_problems(faces, values, potential))
        checks.add(name, found == expected, value=found, expected=expected)
    bounds = ((0.0, 1.0), (0.0, 2.0), (0.0, 3.0))
    points = {'odd_lo_even_hi': ({'x_lo': -1, 'y_hi': 1}, (0.0, 2.0, 1.5)),
              'odd_hi_two_even': ({'x_hi': -1, 'z_lo': 1, 'z_hi': 1}, (1.0, 1.0, 1.5)),
              'none': ({}, (0.5, 1.0, 1.5))}
    for name, (faces, expected) in points.items():
        point = reference_point(faces, bounds, (0.5, 1.0, 1.5))
        checks.add(f'reference_{name}', bool(np.array_equal(point, expected)), value=point.tolist(),
                   expected=list(expected))
    checks.add_raises('unknown_potential', lambda: external_field_mirror_problems({}, (0.0, field), 'vector'))
    checks.add_raises('non_finite_field', lambda: external_field_mirror_problems({}, (math.nan, 0.0), 'vector_2d'))
    return checks.result()


_LAYOUT = (f'the {_LENGTH * 1e3:g} x {_WIDTH * 1e3:g} mm window with a mu_dc {_BAND_PERMEABILITY:g} band x in '
           f'[{_BAND[0] * 1e3:g}, {_BAND[1] * 1e3:g}] mm across the height, symmetry on both y faces (model mirror '
           f'planes, B normal to them: the energy counts x {_Y_MIRROR_FACTOR:g}) and the external_field B_y = '
           f'{_APPLIED_FIELD:g} T')

MIRROR_FIELD_CASES = (
    SelfTestCase(
        name='magnet_mirror_field_rules', label='Applied field beside mirror planes: the rules',
        description=('CPU, no run: mirror_fields.external_field_mirror_problems on a table of planes and fields (2D / '
                     '3D vector potential, 3D scalar potential: a field normal to an even vector-potential plane or '
                     'an odd scalar-potential plane fits, along it does not, and the other way round; two odd planes '
                     'on one axis with the potential varying between them refused; round-off components ignored; a '
                     'non-finite field and an unknown potential raise) and reference_point (the coordinate of the odd '
                     'plane, else of a lone even plane, else the default). Every sub-check exact.'),
        specs=lambda: {}, check=_check_rules),
    SelfTestCase(
        name='magnet_mirror_field_tensor', label='Magnetostatics: applied field beside symmetry planes',
        description=(f'Magnetostatics on uniform 10 um cells, float64 exact CG: {_LAYOUT}. The outer ring is held '
                     'at A0 = -B0 x except the mirror rows, so the free cells hold the exact finite-volume 1D '
                     'solution: one H_y = H0 over the faces between the x ring columns, H0 = B0 (column distance) / '
                     '(sum of the face reluctances), B_y = mu H0, B_x = 0, and the energy over the free cells (x '
                     f'{_Y_MIRROR_FACTOR:g}). Tolerance {_TOLERANCE:g}: CG residual and float32 field storage.'),
        specs=_tensor_specs, check=_check_tensor),
    SelfTestCase(
        name='magnet_mirror_field_triangles', label='Magnetostatics on triangles: applied field beside symmetry planes',
        description=(f'Magnetostatics on 10 um triangles, P1 and P2: {_LAYOUT}. The x faces hold A = 0 and -B0 L, the '
                     'y faces are free: H_y = H0 = B0 L / (mu0 (L - t + mu t)) everywhere, A piecewise linear (in '
                     f'both spaces): the A probes at x = {", ".join(f"{x * 1e3:g}" for x in _PROBE_X)} mm (relative '
                     f'{_FLOAT32:g}, float32) and the energy B0 L H0 W / 2 x {_Y_MIRROR_FACTOR:g} (relative '
                     f'{_EXACT:g}).'),
        specs=_triangle_specs, check=_check_triangles),
)
