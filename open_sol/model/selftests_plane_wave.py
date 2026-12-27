"""Self-test cases of the plane-wave band solver (plane_wave_*, CPU, no model run): each runs the matching
plane_wave.selftests check with its SubChecks.add (the checks live in plane_wave, which imports no model outside its
selftests module)."""
from .schema import SelfTestCase
from .selftest_helpers import SubChecks


def _plane_wave_check(name):
    """Case check running plane_wave.selftests.<name>."""
    def check(results_by_name):
        from ..plane_wave import selftests
        checks = SubChecks()
        getattr(selftests, name)(checks.add)
        return checks.result()
    check.__name__ = f'_{name}'
    return check


PLANE_WAVE_SELFTEST_CASES = (
    SelfTestCase(
        name='plane_wave_homogeneous',
        label='Photonic crystal bands: empty fcc lattice, refusals',
        description='CPU checks of open_sol.plane_wave (no model run): a homogeneous fcc cell (eps 2.25, 6 x 5 x 5 '
                    'cells) at two general Bloch vectors, 12 bands against c0 |k + G| / sqrt(eps), every level twice '
                    '(1e-7 relative at the residual tolerance 1e-8); refusals of a complex, a negative, an indefinite '
                    'and a NaN inverse permittivity, of a grid axis of two cells and of a NaN Bloch vector. error = '
                    'number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_plane_wave_check('check_plane_wave_homogeneous'),
        max_wall_time=30.0),
    SelfTestCase(
        name='plane_wave_layers',
        label='Photonic crystal bands: layered crystal against its closed-form dispersion',
        description='CPU checks of open_sol.plane_wave (no model run): layers of eps 4 (a quarter of the period) and 1 '
                    'on N x 1 x 1 cells against the closed-form dispersion of a two-layer crystal: 8 bands at normal '
                    'propagation with the interfaces on cell faces (2e-3 at N = 64), 6 bands of both polarisations at '
                    'oblique propagation with the interfaces in mid-cell, averaged by averaged_inverse_eps (4e-3); the '
                    'error falls at least 2.5 times from N = 32 to 64 (second order: 4, first order: 2); the averaged '
                    'tensor of a face in a skew, stretched cell has the exact normal (1e-12). error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_plane_wave_check('check_plane_wave_layers'),
        max_wall_time=30.0),
    SelfTestCase(
        name='plane_wave_operator',
        label='Photonic crystal bands: operator, vectors and zone centre against an explicit matrix',
        description='CPU checks of open_sol.plane_wave (no model run): a skew cell of 5 x 4 x 3 cells with a random '
                    'positive definite inverse permittivity tensor: the matrix-free operator is Hermitian and equals '
                    'the matrix built by plain sums (1e-12 complex128, 1e-5 complex64), 8 bands on a path through k = '
                    '0 equal its eigenvalues (1e-7; 1.2e-4 at the default tolerance) with two exact zero bands in '
                    'front at k = 0, the curl fields give (omega / c0)^2 (1e-6), vectors carried to another Bloch '
                    'vector and the relative gap. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_plane_wave_check('check_plane_wave_operator'),
        max_wall_time=30.0),
    SelfTestCase(
        name='plane_wave_gap_design',
        label='Photonic crystal gap design: first-order model at a degeneracy, quarter-wave stack',
        description='CPU checks of open_sol.plane_wave.design_gap (no model run): a square lattice of 5 x 5 cells with '
                    'tied cells, density filter and projection: the matrix model of the bands follows the true bands '
                    'for a small random change of either sign, at a general Bloch vector and at k = 0, where it splits '
                    'symmetry pairs (5e-3 of the largest shift); layers of eps 4 and 1 on 24 cells climb from a weak '
                    'cosine to the gap of the quarter-wave stack, (4 / pi) asin(1 / 3) (1.5e-2 relative), with a third '
                    'of dense material; refusals of a density outside 0 .. 1, eps_low > eps_high, a gap below the '
                    'third band at k = 0, an unused variable and a filter smaller than a cell. error = number of '
                    'failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_plane_wave_check('check_plane_wave_gap_design'),
        max_wall_time=60.0),
)
