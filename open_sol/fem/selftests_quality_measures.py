"""Self-test of the mesh quality formulas the mesh view's "Colour by" quality draws (app_state.mesh_quality; CPU, no
runs: specs() empty, check({}) works directly): triangle smallest angle and radius ratio, tetrahedron radius ratio,
neighbour width ratios of a graded axis, on elements whose values are known in closed form. error = number of failed
sub-checks (tolerance 0) with the measured values in details."""
import math

import numpy as np

from ..model.schema import SelfTestCase
from ..model.selftest_helpers import SubChecks, raises

_RTOL = 1e-12   # closed-form values: float64 rounding only


def _close(value, expected):
    return bool(np.all(np.abs(np.asarray(value) - expected) <= _RTOL * max(1.0, abs(expected))))


def _check_quality_measures(results_by_name):
    from .mesh3d import tetrahedron_quality
    from .quality import neighbour_width_ratios, triangle_radius_ratios, triangle_smallest_angles

    checks = SubChecks()
    # equilateral (side 2 um, rotated and shifted: the formulas are scale and placement free) and right isosceles
    s = 2e-6
    points = np.array([[0.0, 0.0], [s, 0.0], [0.5 * s, 0.5 * math.sqrt(3.0) * s], [0.0, s]]) + [3e-6, -1e-6]
    triangles = np.array([[0, 1, 2], [0, 1, 3]])
    angles, ratios = triangle_smallest_angles(points, triangles), triangle_radius_ratios(points, triangles)
    checks.add('equilateral_angle_60', _close(angles[0], 60.0), float(angles[0]))
    checks.add('equilateral_radius_ratio_1', _close(ratios[0], 1.0), float(ratios[0]))
    checks.add('right_isosceles_angle_45', _close(angles[1], 45.0), float(angles[1]))
    # 2 r_in / R_circ of legs 1, hypotenuse sqrt 2: r_in = (2 - sqrt 2) / 2, R = sqrt 2 / 2
    checks.add('right_isosceles_radius_ratio', _close(ratios[1], 2.0 * math.sqrt(2.0) - 2.0), float(ratios[1]))
    flat = triangle_radius_ratios(np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]), np.array([[0, 1, 2]]))
    checks.add('flat_triangle_ratio_0', bool(flat[0] == 0.0), float(flat[0]))
    # regular tetrahedron (alternate cube corners): 3 r_in / R_circ = 1; a flattened one far below
    corners = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0],
                        [1.0 / 3.0, 1.0 / 3.0, -0.3]]) * 1e-6   # last: just off the first face (x + y - z = 1)
    quality = tetrahedron_quality(corners, np.array([[0, 1, 2, 3], [0, 1, 2, 4]]))
    checks.add('regular_tetrahedron_ratio_1', _close(quality.radius_ratio[0], 1.0), float(quality.radius_ratio[0]))
    checks.add('flat_tetrahedron_ratio_low', bool(quality.radius_ratio[1] < 0.5), float(quality.radius_ratio[1]))
    # graded axis widths 1, 2, 2, 1, 1: each cell's largest ratio to a neighbour
    widths = neighbour_width_ratios([1.0, 2.0, 2.0, 1.0, 1.0])
    checks.add('neighbour_width_ratios', bool(np.array_equal(widths, [2.0, 2.0, 2.0, 2.0, 1.0])), widths.tolist())
    checks.add('uniform_axis_ratio_1', bool(np.array_equal(neighbour_width_ratios([0.5, 0.5, 0.5]), [1.0, 1.0, 1.0])))
    checks.add('zero_width_refused', raises(lambda: neighbour_width_ratios([1.0, 0.0])))
    return checks.result()


QUALITY_MEASURES_SELFTEST_CASES = (
    SelfTestCase(
        name='fem_mesh_quality_measures',
        label='Mesh quality measures: closed-form elements',
        description='CPU checks of the "Colour by" quality formulas: an equilateral triangle has smallest angle '
                    '60 deg and radius ratio 2 r_in / R_circ = 1, a right isosceles one 45 deg and 2 sqrt 2 - 2, a '
                    'flat one ratio 0; a regular tetrahedron has 3 r_in / R_circ = 1, a flattened one < 0.5; the '
                    'neighbour width ratios of widths 1, 2, 2, 1, 1 are 2, 2, 2, 2, 1 and 1 on a uniform axis, a zero '
                    'width is refused. Relative tolerance 1e-12 (closed forms); '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_quality_measures,
        max_wall_time=30.0),
)
