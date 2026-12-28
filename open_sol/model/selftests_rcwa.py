"""Self-test cases of the RCWA package (rcwa_*, CPU, no model run): each runs the matching rcwa.selftests check with
its SubChecks.add (the checks live in rcwa, which imports no model outside its selftests module)."""
import warnings

from .schema import SelfTestCase
from .selftest_helpers import SubChecks


def _rcwa_check(name):
    """Case check running rcwa.selftests.<name>."""
    def check(results_by_name):
        from ..rcwa import selftests
        checks = SubChecks()
        with warnings.catch_warnings():   # the closed forms are those of lossless media
            warnings.filterwarnings('ignore', message='.*absorption (given|was measured)')
            getattr(selftests, name)(checks.add)
        return checks.result()
    check.__name__ = f'_{name}'
    return check


RCWA_SELFTEST_CASES = (
    SelfTestCase(
        name='rcwa_thin_film',
        label='RCWA: uniform stacks against the Airy formula, library media, refusals',
        description='CPU checks of open_sol.rcwa (no model run): a three-layer stack (eps 2.1 / 3.45 - 1.52j / 4.0, '
                    '150 / 40 / 90 nm, on eps 2.25) at 633 nm, theta 37 deg, phi 25 deg, on a 1D (11 harmonics) and a '
                    '2D lattice (25 harmonics) and with the lossy film given as a uniform raster: R, T, absorption '
                    'and the complex s / p amplitudes of the zero order against the Airy recursion of the Fresnel '
                    'coefficients (1e-10 absolute), no cross-polarisation and no power in other orders (1e-12); a bare '
                    'interface and its Jones matrix; library silicon (12.08) and gold at 1550 nm (-116 - 10.6j within '
                    '5e-3), gold n, k table lossy; refusals of an anisotropic library entry, a lossy superstrate, '
                    'gain, theta = 90 deg and a grazing order (Wood anomaly); a superstrate loss tangent of 5e-4 (up '
                    'to 1e-3 allowed) gives the real-permittivity amplitudes and warns once; so does a layer of '
                    'a real permittivity (2.0, not 2.0 + 0j) at two wavelengths. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_rcwa_check('check_rcwa_thin_film'),
        max_wall_time=30.0),
    SelfTestCase(
        name='rcwa_gratings',
        label='RCWA: energy balance, grating equation, symmetry and reciprocity of gratings',
        description='CPU checks of open_sol.rcwa (no model run): a lossless lamellar grating (period 1 um, eps 4 '
                    'bars 0.4 um wide, 0.35 um deep, on eps 2.1025, 800 nm, theta 20 deg, phi 30 deg, 31 harmonics): '
                    'R + T = 1 for s, p and a circular input (1e-9), propagating orders and their directions from the '
                    'grating equation (1e-9 deg), no power in evanescent orders (1e-12); a lossy symmetric bar at '
                    'normal incidence with equal +-1 orders (1e-9); an asymmetric lossy two-bar grating with R_0(23 '
                    'deg) = R_0(-23 deg) for s and p (reciprocity, 1e-9); a lossless square-lattice photonic-crystal '
                    'slab (holes r = 0.25 um, period 0.9 um, eps 6.25, 61 harmonics, 1.3 um, theta 15 deg, phi 40 '
                    'deg) with R + T = 1 (1e-9), and its lossy twin at normal incidence mapping p on order (m, n) to s '
                    'on (n, m) (x <-> y mirror, 1e-9). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_rcwa_check('check_rcwa_gratings'),
        max_wall_time=60.0),
    SelfTestCase(
        name='rcwa_factorization',
        label="RCWA: Li's factorisation rules vs Laurent's, 2D vs 1D, effective-medium limit",
        description='CPU checks of open_sol.rcwa (no model run): the metallic lamellar grating of Li (1996) (eps = '
                    '(0.22 - 6.71j)^2, period = wavelength = depth = 1 um, fill 0.5, theta 30 deg) in TM: the error '
                    'of R_0 at orders -20..20 against Li at -100..100 is below 0.2 x that of Laurent, Li at -40..40 '
                    'within 2e-3, TE identical for both rules (1e-12); a 2D grating uniform along y equals the 1D '
                    'grating (conical incidence, lossy bars: efficiencies and amplitudes 1e-9, orders n != 0 '
                    'empty); a grating of period wavelength / 100 (fill 0.5, eps 4 in air, 200 nm on eps 2.25, '
                    'normal incidence, 1D and 2D) against Airy films of eps 2.5 (s) and 1 / <1 / eps> = 1.6 (p) '
                    'within 5e-4 (second-order effective-medium terms ~1e-4). error = number of failed sub-checks, '
                    'tolerance 0.',
        specs=lambda: {},
        check=_rcwa_check('check_rcwa_factorization'),
        max_wall_time=60.0),
    SelfTestCase(
        name='rcwa_normal_vector',
        label='RCWA: normal-vector factorisation of circles and oblique walls',
        description="CPU checks of open_sol.rcwa (no model run) of factorization 'normal': a 1D metal grating equals "
                    "'li' exactly (difference 0); a uniform raster gives eps I without coupling (1e-12); refusals "
                    'without periods and of a single-cell checkerboard; diagonal stripes on a square lattice (eps 4 in '
                    'air, period 0.5 um, 0.3 um deep, 1 um, orders up to 5) against the 1D grating of period 0.5 um / '
                    'sqrt(2) turned by 45 deg (Li at -40..40): the error of the zero-order r and t across the stripes '
                    "is below 0.5 x Laurent's, along them the rules agree (1e-9); lossless circular pillars (r = 0.25 "
                    'um, period 0.9 um, eps 6.25, 37 harmonics, 1.3 um, theta 15 deg, phi 40 deg) with R + T = 1 '
                    '(1e-9), their lossy twin at normal incidence with r_p = -r_s, t_p = t_s, no cross-polarisation '
                    'and p on order (m, n) equal to s on (n, m) (1e-9); pillars of a mild contrast (eps 2.25 in 1.44, '
                    "121 harmonics) with the amplitudes of 'li' within 3e-3 (common limit). error = number of failed "
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_rcwa_check('check_rcwa_normal_vector'),
        max_wall_time=60.0),
    SelfTestCase(
        name='rcwa_fields',
        label='RCWA: reconstructed fields, interface continuity and plane waves',
        description='CPU checks of open_sol.rcwa (no model run): a three-layer stack (two lossy / dielectric '
                    'gratings around a uniform layer, 600 nm, theta 20 deg, phi 35 deg, 15 harmonics) keeps the '
                    'tangential E and H harmonics continuous at every interface (relative 1e-9); the uniform film '
                    'stack at theta 37 deg gives E_y = incident + r_s reflected in the superstrate and |E| = |t|, Z0 '
                    '|H| = n |t| in the substrate for s and p (1e-10). error = number of failed sub-checks, '
                    'tolerance 0.',
        specs=lambda: {},
        check=_rcwa_check('check_rcwa_fields'),
        max_wall_time=30.0),
)
