"""Self-tests of em_modes' waveguide outputs: the dispersion stencil (beta2, D, beta3, n_group) against bulk silica
Sellmeier and the symmetric slab, the ring integrated dispersion, the roughness loss against the Payne-Lacey slab
closed form, and the fibre coupling (Gaussian-Gaussian closed form, LP01 against its radial quadrature and Marcuse's
Gaussian, a PEC guide against its exact discrete overlap); physics imports inside the checks only."""
import math
from types import SimpleNamespace

import numpy as np

from ...core.constants import C0
from ...model.schema import MODE_ANALYSIS_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, analytic_slab_index, float32_value, normalized_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

_TYPE = 'em_modes'      # = definition_modes.EM_MODES.name (definition_modes imports this module)
_PHYSICS = 'modes'
_TABLE = 'table'
_WAVELENGTH = 1.55e-6   # m, every model run


def _column(result, name, row=0):
    """Value of column `name` in row `row` of a 'table' result (columns looked up by name)."""
    return float(result['rows'][row][list(result['columns']).index(name)])


def _relative(measured, expected):
    return abs(float(measured) / float(expected) - 1.0)


def _cpu(spec):
    spec.solver_defaults.backend = 'cpu'
    return spec


# ---- bulk silica between PEC plates: x periodic over 2 cells, pec y walls. The y-uniform E_y family (n = 0, the TEM
# mode of the plates) has beta^2 = k0^2 eps(omega) exactly on the Yee lattice (as em_modes_bloch_plate at k = 0), so
# its beta(omega) is the plane wave's and the stencil derivatives must match the bulk ones of the Sellmeier silica
# (Malitson: three lossless Lorentz poles on eps_r 1, float32 pole parameters as the MaterialGrid stores them). The
# E_x modes start at K_y = pi / b (n_eff ~1.2 at b = 0.9 um), far below. Budget: stencil truncation (h = 1e-2: ~1e-7
# relative for beta2, ~1e-4 for beta3) and the eigen round-off amplified by 1 / (h omega)^2 (beta2 ~1e-5 relative).
_SELLMEIER = ((0.6961663, 0.0684043e-6), (0.4079426, 0.1162414e-6), (0.8974794, 9.896161e-6))   # (B, lambda_i [m])
_PLATE_CELL = 50e-9                    # m
_PLATE_CELLS = (2, 20)                 # x periodic, y between pec planes: b = 18 cells = 0.9 um
_RING_RADIUS = 100e-6                  # m
_RING_MU_MAX = 20
_BULK_TOLERANCES = {'n_group': 1e-7, 'beta2': 1e-3, 'dispersion_parameter': 1e-3, 'beta3': 1e-2,
                    'fsr': 1e-7, 'd2': 1e-3, 'd3': 1e-2, 'd_int': 1e-2}


def _silica_poles():
    """[(delta_eps, omega_0)] of the Sellmeier terms (exact float64)."""
    return [(strength, 2.0 * math.pi * C0 / wavelength) for strength, wavelength in _SELLMEIER]


def _silica_plate_spec():
    """em_modes, cpu: Sellmeier silica between pec y plates, x periodic, dispersion on, mode table, ring dispersion."""
    size_x, size_y = (cells * _PLATE_CELL for cells in _PLATE_CELLS)
    settings = {'bc_x_lo': 'periodic', 'bc_x_hi': 'periodic', 'bc_y_lo': 'pec', 'bc_y_hi': 'pec',
                'wavelength': _WAVELENGTH, 'n_modes': 1, 'dispersion': True}
    poles = [{'model': 'lorentz', 'delta_eps': strength, 'omega_0': omega_0, 'gamma': 0.0}
             for strength, omega_0 in _silica_poles()]
    return _cpu(ModelSpec(
        title='em_modes dispersion: Sellmeier silica plate',
        domain=DomainSpec(size_x=size_x, size_y=size_y),
        materials=[MaterialSpec('silica_sellmeier', properties={'eps_r': 1.0}, selection=['all'], dispersion=poles)],
        physics=[PhysicsSpec(_PHYSICS, _TYPE, settings=settings, features=[
            FeatureSpec(_TABLE, 'mode_table'),
            FeatureSpec('ring', 'ring_dispersion', params={'mode_number': 1, 'ring_radius': _RING_RADIUS,
                                                           'mu_max': _RING_MU_MAX})])],
        mesh=MeshSpec(mode='uniform', dx=_PLATE_CELL),
        study=StudySpec(type=MODE_ANALYSIS_STUDY)))


def _check_silica_plate(results_by_name):
    """n_group, beta2, D, beta3 of the TEM mode vs bulk_dispersion of the float32 poles; fsr, d2, d3 and D_int of the
    ring vs the inverse-series formulas on those bulk values; measured = error = the worst item in tolerance units."""
    from .mode_dispersion import PS_PER_NM_KM, bulk_dispersion, lorentz_eps_derivatives
    results = results_by_name['run']
    table = results.result(_PHYSICS, _TABLE)
    ring = results.result(_PHYSICS, 'ring')
    omega = 2.0 * math.pi * C0 / _WAVELENGTH
    poles = [(float32_value(strength), float32_value(omega_0)) for strength, omega_0 in _silica_poles()]
    _beta, beta1, beta2, beta3 = bulk_dispersion(lorentz_eps_derivatives(1.0, poles, omega), omega)
    expected = {'n_group': C0 * beta1, 'beta2': beta2, 'beta3': beta3,
                'dispersion_parameter': -(omega ** 2 / (2.0 * math.pi * C0)) * beta2 * PS_PER_NM_KM}
    measured = {name: _column(table, name) for name in expected}
    two_pi = 2.0 * math.pi
    d1 = 1.0 / (_RING_RADIUS * beta1)
    d2 = -beta2 / (_RING_RADIUS ** 2 * beta1 ** 3)
    d3 = (3.0 * beta2 ** 2 - beta1 * beta3) / (_RING_RADIUS ** 3 * beta1 ** 5)
    mu = float(_RING_MU_MAX)
    expected.update(fsr=d1 / two_pi, d2=d2 / two_pi, d3=d3 / two_pi,
                    d_int=(0.5 * d2 * mu ** 2 + d3 * mu ** 3 / 6.0) / two_pi)
    measured.update(fsr=float(ring['fsr']), d2=float(ring['d2']), d3=float(ring['d3']),
                    d_int=float(np.asarray(ring['series']['d_int'])[-1]))
    errors = {name: _relative(measured[name], expected[name]) for name in expected}
    return normalized_result({name: error / _BULK_TOLERANCES[name] for name, error in errors.items()},
                             {'measured': measured, 'expected': expected, 'n_eff': _column(table, 'n_eff')},
                             errors=errors)


# ---- symmetric slab: core n1 = 2 (eps 4), cladding silica eps 1.444^2 (float32), d = 0.4 um, 5 nm cells, x periodic
# over 2 cells, pec y planes 2 um beyond each interface (the TE0 field there ~1e-4 of its peak). TE0 (E_x tangential to
# the interfaces) of the Yee slab converges as h^2 to the continuum: n_eff ~1e-5, the waveguide dispersion beta2 (no
# material dispersion here) ~1e-3. beta2 / n_group reference: the same five-point stencil (h = 1e-3) on
# analytic_slab_index (bisection to round-off). Roughness on both interfaces (walls 'horizontal', each spanning the
# periodic x axis: an infinite wall) must give the Payne-Lacey closed form with the exact n_eff (payne_lacey_slab_loss);
# the fields on the wall are the solved ones, so the budget is their discretisation (~1e-3). index_sensitivity of the core
# against central differences of the analytic index over its eps and its thickness (the same budget). follow_mode: the
# solved mode in a list where another one overtook it (orthogonal sine fields, no solve).
_SLAB_CELL = 5e-9                       # m
_SLAB_CORE_EPS = 4.0
_SLAB_CLADDING_INDEX = 1.444
_SLAB_THICKNESS = 0.4e-6                # m (80 cells)
_SLAB_CLADDING = 2.0e-6                 # m each side (400 cells)
_SLAB_ROUGHNESS = {'rms_roughness': 2e-9, 'correlation_length': 50e-9}   # m
_SLAB_REFERENCE_STEP = 1e-3
_SLAB_TOLERANCES = {'n_eff': 1e-4, 'n_group': 1e-3, 'beta2': 1e-2, 'roughness_exponential': 1e-2,
                    'roughness_gaussian': 1e-2, 'dn_deps': 1e-2, 'dn_dy_hi': 1e-2, 'dn_dgrow': 1e-2}


def _slab_geometry():
    """(size_x, size_y, y0, y1) [m] of the slab model: one ghost cell outside each pec plane."""
    cells = 2 * round(_SLAB_CLADDING / _SLAB_CELL) + round(_SLAB_THICKNESS / _SLAB_CELL) + 2
    y0 = _SLAB_CELL + _SLAB_CLADDING
    return 2 * _SLAB_CELL, cells * _SLAB_CELL, y0, y0 + _SLAB_THICKNESS


def _slab_spec():
    """em_modes, cpu: the TE0 slab with dispersion and roughness_loss (exponential and gaussian) on the core."""
    size_x, size_y, y0, y1 = _slab_geometry()
    settings = {'bc_x_lo': 'periodic', 'bc_x_hi': 'periodic', 'bc_y_lo': 'pec', 'bc_y_hi': 'pec',
                'wavelength': _WAVELENGTH, 'n_modes': 1, 'dispersion': True}
    features = [FeatureSpec(_TABLE, 'mode_table'), FeatureSpec('sensitivity', 'index_sensitivity', ['core'])]
    for autocorrelation in ('exponential', 'gaussian'):
        features.append(FeatureSpec(f'rough_{autocorrelation}', 'roughness_loss', ['core'],
                                    {**_SLAB_ROUGHNESS, 'autocorrelation': autocorrelation, 'walls': 'horizontal'}))
    return _cpu(ModelSpec(
        title='em_modes dispersion and roughness: symmetric slab',
        domain=DomainSpec(size_x=size_x, size_y=size_y),
        geometry=[GeometrySpec('core', 'rectangle', {'x0': 0.0, 'y0': y0, 'x1': size_x, 'y1': y1})],
        materials=[MaterialSpec('cladding', properties={'eps_r': _SLAB_CLADDING_INDEX ** 2}, selection=['all']),
                   MaterialSpec('core_material', properties={'eps_r': _SLAB_CORE_EPS}, selection=['core'])],
        physics=[PhysicsSpec(_PHYSICS, _TYPE, settings=settings, features=features)],
        mesh=MeshSpec(mode='uniform', dx=_SLAB_CELL),
        study=StudySpec(type=MODE_ANALYSIS_STUDY)))


def _slab_beta(omega, cladding_eps, thickness=_SLAB_THICKNESS, core_eps=_SLAB_CORE_EPS):
    """Continuum TE0 beta [1/m] of the slab at omega."""
    k0 = omega / C0
    return k0 * analytic_slab_index(k0, thickness, core_eps, cladding_eps, 'ez')


def _check_follow():
    """ValueError unless ModeFollow finds a mode again that another one overtook, and refuses one that is gone."""
    from .mode_follow import ModeFollow
    x = np.linspace(0.0, 1.0, 65)
    points = SimpleNamespace(x=x, y=np.zeros_like(x), weights=np.full_like(x, x[1]), read=lambda mode: mode.fields)

    def mode(order, n_eff):
        shape = np.sin(order * math.pi * x)
        return SimpleNamespace(n_eff=n_eff, fields={'ex': shape, 'hy': shape, 'ey': 0.0 * x, 'hx': 0.0 * x})

    follow = ModeFollow(1)
    follow.recognise([mode(1, 1.7), mode(2, 1.6)], points, 1.0)
    record, warning = follow.recognise([mode(2, 1.65), mode(1, 1.62)], points, 1.01)
    if record.order != [1, 0] or record.ranks != [2, 1] or warning is not None or abs(record.share - 1.0) > 1e-9:
        raise ValueError(f'follow_mode lost a mode that another one overtook: {record}, {warning}')
    try:
        follow.recognise([mode(2, 1.65), mode(3, 1.6)], points, 1.02)
    except ValueError:
        return
    raise ValueError('follow_mode took another mode for the one that is gone')


def _check_slab(results_by_name):
    """n_eff, n_group, beta2 of TE0 and its index_sensitivity vs the continuum slab, roughness loss vs
    payne_lacey_slab_loss (both autocorrelations), and mode following; measured = error = the worst item in tolerance
    units."""
    from .roughness_loss import payne_lacey_slab_loss
    _check_follow()
    results = results_by_name['run']
    table = results.result(_PHYSICS, _TABLE)
    cladding_eps = float32_value(_SLAB_CLADDING_INDEX ** 2)
    omega = 2.0 * math.pi * C0 / _WAVELENGTH
    step = _SLAB_REFERENCE_STEP * omega
    betas = {s: _slab_beta(omega * (1.0 + s * _SLAB_REFERENCE_STEP), cladding_eps) for s in (-2, -1, 0, 1, 2)}
    beta1 = (8.0 * (betas[1] - betas[-1]) - (betas[2] - betas[-2])) / (12.0 * step)
    beta2 = (-betas[2] + 16.0 * betas[1] - 30.0 * betas[0] + 16.0 * betas[-1] - betas[-2]) / (12.0 * step ** 2)
    expected = {'n_eff': betas[0] / (omega / C0), 'n_group': C0 * beta1, 'beta2': beta2}
    measured = {name: _column(table, name) for name in expected}
    if _column(table, 'te_fraction') < 0.99:
        raise ValueError(f"slab mode 1 is not TE0 (te_fraction {_column(table, 'te_fraction'):.3g})")
    k0, rise = omega / C0, _SLAB_REFERENCE_STEP
    both = (_slab_beta(omega, cladding_eps, thickness=_SLAB_THICKNESS * (1.0 + rise))
            - _slab_beta(omega, cladding_eps, thickness=_SLAB_THICKNESS * (1.0 - rise))) / (2.0 * rise * k0)
    expected.update(
        dn_deps=(_slab_beta(omega, cladding_eps, core_eps=_SLAB_CORE_EPS + rise)
                 - _slab_beta(omega, cladding_eps, core_eps=_SLAB_CORE_EPS - rise)) / (2.0 * rise * k0),
        dn_dy_hi=both / _SLAB_THICKNESS, dn_dgrow=2.0 * both / _SLAB_THICKNESS)
    sensitivity = results.result(_PHYSICS, 'sensitivity')
    measured.update({name: _column(sensitivity, name) for name in ('dn_deps', 'dn_dy_hi', 'dn_dgrow')})
    for autocorrelation in ('exponential', 'gaussian'):
        rough = results.result(_PHYSICS, f'rough_{autocorrelation}')
        reference = payne_lacey_slab_loss(_WAVELENGTH, _SLAB_THICKNESS, math.sqrt(_SLAB_CORE_EPS),
                                          math.sqrt(cladding_eps), _SLAB_ROUGHNESS['rms_roughness'],
                                          _SLAB_ROUGHNESS['correlation_length'], autocorrelation, interfaces=2)
        expected[f'roughness_{autocorrelation}'] = reference['loss_db_per_cm']
        measured[f'roughness_{autocorrelation}'] = _column(rough, 'roughness_loss_db_per_cm')
        if rough['n_walls'] != 2:
            raise ValueError(f"roughness_loss {autocorrelation}: expected 2 walls (the two interfaces), got "
                             f"{rough['n_walls']}")
    errors = {name: _relative(measured[name], expected[name]) for name in expected}
    return normalized_result({name: error / _SLAB_TOLERANCES[name] for name, error in errors.items()},
                             {'measured': measured, 'expected': expected, 'beta2_relative': errors['beta2']},
                             errors=errors)


# ---- fibre coupling of the vacuum PEC guide's TE10 (2.0 x 0.9 um between the wall planes, 50 nm cells, as
# em_modes_pec_waveguide): E_y = sin(pi (x - h) / a) exactly at the cell centres i = 1..40 (H_x proportional at the same
# hi-y faces), uniform in y over the faces j = 0..18 (the two on the wall planes with half their dual length). For a
# y-polarised Gaussian at (xc + dx, yc + dy) the coupling is then exactly eta = (sum_i e_i g_x h)^2 (sum_j w_j g_y)^2 /
# (sum_i e_i^2 h sum_j w_j pi w^2 / 2) (separable g): the check rebuilds it from these sums; an x-polarised fibre sees
# no E_x (eta ~ round-off). Continuum integrals of the same expression differ by the midpoint / trapezoid error only
# (~1e-3, recorded).
_GUIDE_CELL = 50e-9
_GUIDE_CELLS = (42, 20)
_GUIDE_MFD = 1.2e-6                     # m
_GUIDE_CENTRE = (1.05e-6, 0.5e-6)       # m, the guide centre (physical frame)
_GUIDE_SCAN = 0.2e-6                    # m half range, 3 points per axis
_GUIDE_TOLERANCE = 1e-6                 # relative to the discrete sums
_GUIDE_CROSS_TOLERANCE = 1e-12          # x-polarised coupling


def _guide_spec():
    """em_modes, cpu: vacuum PEC guide, fibre_coupling y-polarised with a 3 x 3 scan and x-polarised at the centre."""
    size_x, size_y = (cells * _GUIDE_CELL for cells in _GUIDE_CELLS)
    settings = {f'bc_{face}': 'pec' for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')}
    settings.update(wavelength=_WAVELENGTH, n_modes=1)
    common = {'fibre_mode': 'gaussian', 'mode_field_diameter': _GUIDE_MFD, 'fibre_x': _GUIDE_CENTRE[0],
              'fibre_y': _GUIDE_CENTRE[1]}
    return _cpu(ModelSpec(
        title='em_modes fibre coupling: PEC guide',
        domain=DomainSpec(size_x=size_x, size_y=size_y),
        physics=[PhysicsSpec(_PHYSICS, _TYPE, settings=settings, features=[
            FeatureSpec('fibre_y', 'fibre_coupling', params={**common, 'polarization': 'y',
                                                              'scan_range': _GUIDE_SCAN, 'scan_points': 3}),
            FeatureSpec('fibre_x', 'fibre_coupling', params={**common, 'polarization': 'x'})])],
        mesh=MeshSpec(mode='uniform', dx=_GUIDE_CELL),
        study=StudySpec(type=MODE_ANALYSIS_STUDY)))


def _guide_reference(offset_x, offset_y, discrete=True):
    """eta of TE10 with the y-polarised Gaussian at the centre + offset: the exact discrete sums (layout comment) or
    the continuum integrals (fine trapezoid)."""
    h = _GUIDE_CELL
    a = (_GUIDE_CELLS[0] - 2) * h
    radius = 0.5 * _GUIDE_MFD
    centre_x, centre_y = _GUIDE_CENTRE[0] + offset_x, _GUIDE_CENTRE[1] + offset_y
    if discrete:
        x = (np.arange(1, _GUIDE_CELLS[0] - 1) + 0.5) * h
        x_weights = np.full(x.size, h)
        y = np.arange(1, _GUIDE_CELLS[1]) * h                     # hi-y faces j = 0..18
        y_weights = np.full(y.size, h)
        y_weights[[0, -1]] = 0.5 * h
    else:
        x = np.linspace(h, h + a, 200001)
        y = np.linspace(h, (_GUIDE_CELLS[1] - 1) * h, 200001)
        x_weights = np.full(x.size, x[1] - x[0])
        x_weights[[0, -1]] *= 0.5
        y_weights = np.full(y.size, y[1] - y[0])
        y_weights[[0, -1]] *= 0.5
    field = np.sin(math.pi * (x - h) / a)
    overlap_x = float(np.sum(field * np.exp(-((x - centre_x) / radius) ** 2) * x_weights))
    overlap_y = float(np.sum(np.exp(-((y - centre_y) / radius) ** 2) * y_weights))
    norm = float(np.sum(field ** 2 * x_weights)) * float(np.sum(y_weights))
    return (overlap_x * overlap_y) ** 2 / (norm * 0.5 * math.pi * radius ** 2)


def _check_guide(results_by_name):
    """The y-polarised coupling at the centre and over the 3 x 3 scan vs the exact discrete sums, best offset (0, 0),
    the x-polarised coupling ~0; measured = error = the worst item in tolerance units."""
    results = results_by_name['run']
    fibre_y = results.result(_PHYSICS, 'fibre_y')
    fibre_x = results.result(_PHYSICS, 'fibre_x')
    offsets = np.asarray(fibre_y['offset_x'], dtype=np.float64)
    alignment = np.asarray(fibre_y['alignment_map'], dtype=np.float64)[0]
    errors, normalized = {}, {}
    reference = np.array([[_guide_reference(dx, dy) for dy in offsets] for dx in offsets])
    errors['map'] = float(np.max(np.abs(alignment / reference - 1.0)))
    errors['coupling'] = _relative(_column(fibre_y, 'coupling'), _guide_reference(0.0, 0.0))
    # the scan is symmetric about the centred optimum: any best offset is a whole scan step off
    errors['best_offset'] = (abs(_column(fibre_y, 'best_offset_x'))
                             + abs(_column(fibre_y, 'best_offset_y'))) / _GUIDE_SCAN
    for name in ('map', 'coupling', 'best_offset'):
        normalized[name] = errors[name] / _GUIDE_TOLERANCE
    errors['x_polarised'] = abs(_column(fibre_x, 'coupling'))
    normalized['x_polarised'] = errors['x_polarised'] / _GUIDE_CROSS_TOLERANCE
    continuum = _guide_reference(0.0, 0.0, discrete=False)
    return normalized_result(normalized, {'coupling': _column(fibre_y, 'coupling'), 'discrete_reference':
                                          _guide_reference(0.0, 0.0), 'continuum_reference': continuum,
                                          'alignment_map': alignment.tolist(), 'reference_map': reference.tolist()},
                             errors=errors)


# ---- fibre overlaps on synthetic modes (CPU, no solve) ----
_SMF_CORE_RADIUS = 4.1e-6               # m
_SMF_NA = 0.14
_LP01_MARCUSE_MIN = 0.99                # power overlap of LP01 with Marcuse's Gaussian (~0.996 at V 2.33)


def _synthetic_mode(edges, centres, field):
    """SimpleNamespace CrossSectionMode stand-in polarised along x: E_x = H_y = field(x, y) on the hi-x faces (the
    Yee points fibre_coupling reads), E_y = H_x = 0, uniform dual areas."""
    from .fibre_coupling import yee_point_coordinates
    x, y = yee_point_coordinates(edges, centres, 'x')
    values = field(x[:, None], y[None, :]).astype(np.complex128)
    area = np.full(values.shape, (edges[0][1] - edges[0][0]) * (edges[1][1] - edges[1][0]))
    zeros = np.zeros_like(values)
    return SimpleNamespace(ex=values, hy=values, ey=zeros, hx=zeros, x_face_area=area, y_face_area=area,
                           power=1.0, mirror_factor=1.0)


def _grid(half_width, cell):
    """(edges, centres) per axis of a square grid of +-half_width [m]."""
    edges = np.arange(-half_width, half_width + 0.5 * cell, cell)
    return (edges, edges), (0.5 * (edges[:-1] + edges[1:]),) * 2


def _check_fibre_overlaps(results_by_name):
    """Gaussian map vs the closed form (elliptic mode, offsets), the 1 dB tolerance of a 1D scan, the LP01 dispersion
    relation, its power integral and Marcuse overlap by radial quadrature, the LP01 map of a Gaussian mode vs that
    quadrature."""
    from scipy.special import j0, j1, k0, k1

    from .fibre_coupling import (fibre_coupling_map, gaussian_fibre, gaussian_overlap, marcuse_mode_field_radius,
                                 step_index_fibre, tolerance_width)
    checks = SubChecks()
    # Gaussian: an elliptic Gaussian mode (1.5, 0.8 um) and a 2 um fibre at offsets; spectrally exact sums
    edges, centres = _grid(8e-6, 20e-9)
    waists = (1.5e-6, 0.8e-6)
    mode = _synthetic_mode(edges, centres, lambda x, y: np.exp(-(x / waists[0]) ** 2 - (y / waists[1]) ** 2))
    fibre = gaussian_fibre(4e-6)
    offsets_x, offsets_y = np.array([0.0, 0.3e-6, -1.1e-6]), np.array([0.0, -0.2e-6])
    couplings = fibre_coupling_map(mode, fibre, 'x', edges, centres, (0.0, 0.0), offsets_x, offsets_y)
    expected = np.array([[gaussian_overlap(waists, (2e-6, 2e-6), (dx, dy)) for dy in offsets_y] for dx in offsets_x])
    checks.add_error('gaussian_closed_form', float(np.max(np.abs(couplings / expected - 1.0))), 1e-9)
    # 1 dB tolerance of a fine 1D scan: eta ~ exp(-2 d^2 / S), S = w_a^2 + w_b^2 along x
    scan = np.linspace(-3e-6, 3e-6, 241)
    line = fibre_coupling_map(mode, fibre, 'x', edges, centres, (0.0, 0.0), scan, (0.0,))[:, 0]
    width = tolerance_width(scan, line, int(np.argmax(line)))
    squares = waists[0] ** 2 + 4e-12
    checks.add_relative('tolerance_1db', width, 2.0 * math.sqrt(squares / (20.0 * math.log10(math.e))), 1e-3)
    # LP01 of SMF-28 at 1550 nm
    lp01 = step_index_fibre(_SMF_CORE_RADIUS, _SMF_NA, _WAVELENGTH)
    u, w, v_number = lp01.u, lp01.w_cladding, lp01.v_number
    checks.add_relative('lp01_relation', u * j1(u) / j0(u), w * k1(w) / k0(w), 1e-10)
    checks.add_relative('lp01_v_number', math.hypot(u, w), v_number, 1e-12)
    radii = np.linspace(0.0, 30.0 * _SMF_CORE_RADIUS, 600001)
    weights = np.full(radii.size, radii[1] - radii[0])
    weights[[0, -1]] *= 0.5
    psi = lp01.field(radii)
    power = float(np.sum(psi ** 2 * 2.0 * math.pi * radii * weights))
    checks.add_relative('lp01_power_integral', lp01.power_integral, power, 1e-6)
    marcuse = marcuse_mode_field_radius(_SMF_CORE_RADIUS, v_number)
    gauss = np.exp(-(radii / marcuse) ** 2)
    overlap = float(np.sum(psi * gauss * 2.0 * math.pi * radii * weights)) ** 2 / (
        power * 0.5 * math.pi * marcuse ** 2)
    checks.add_bound('lp01_marcuse_overlap', overlap, _LP01_MARCUSE_MIN, at_least=True)
    # LP01 map path (point by point): a Gaussian mode of Marcuse's radius against the LP01 fibre at the centre
    edges, centres = _grid(25e-6, 50e-9)
    mode = _synthetic_mode(edges, centres, lambda x, y: np.exp(-(x ** 2 + y ** 2) / marcuse ** 2))
    lp01_map = fibre_coupling_map(mode, lp01, 'x', edges, centres, (0.0, 0.0))[0, 0]
    checks.add_relative('lp01_map', lp01_map, overlap, 2e-4)
    return checks.result(lp01={'u': u, 'w': w, 'v_number': v_number, 'marcuse_radius': marcuse,
                               'marcuse_overlap': overlap, 'power_integral': lp01.power_integral})


WAVEGUIDE_OUTPUT_SELFTEST_CASES = (
    SelfTestCase(
        name='em_fibre_coupling_overlaps',
        label='EM modes fibre coupling: overlaps (CPU)',
        description='CPU check of fibre_coupling without a solve, on synthetic x-polarised modes (E_x = H_y on the '
                    'hi-x Yee points, uniform areas). An elliptic Gaussian mode (waists 1.5, 0.8 um) against a 4 um '
                    'MFD Gaussian fibre at offsets (0, 0.3, -1.1) x (0, -0.2) um must give the closed form prod 2 w_a '
                    'w_b / (w_a^2 + w_b^2) exp(-2 d^2 / (w_a^2 + w_b^2)) to 1e-9 (sums of Gaussians on a 20 nm grid '
                    'are spectrally exact); tolerance_width of a 241-point scan the 1 dB full width 2 sqrt(S / (20 '
                    'log10 e)) to 1e-3; SMF-28 LP01 (a = 4.1 um, NA 0.14, 1550 nm, V = 2.33) must satisfy u J1 / J0 = '
                    'w K1 / K0 to 1e-10 and u^2 + w^2 = V^2, its analytic int psi^2 dA must match a radial trapezoid '
                    'to 1e-6, its overlap with the Marcuse Gaussian w / a = 0.65 + 1.619 V^-1.5 + 2.879 V^-6 must '
                    f'exceed {_LP01_MARCUSE_MIN} (literature ~0.996), and the point-by-point LP01 path of '
                    'fibre_coupling_map (Gaussian mode of the Marcuse radius on a 50 nm grid) must reproduce that '
                    'radial overlap to 2e-4 (the LP01 second derivative jumps at the core edge: midpoint error).',
        specs=lambda: {}, check=_check_fibre_overlaps),
    SelfTestCase(
        name='em_modes_dispersion_bulk',
        label='EM modes dispersion: Sellmeier silica and ring',
        description='em_modes on the cpu backend with the dispersion setting (stencil omega (1 + s h), s = +-1, +-2, '
                    'h = 1e-2) on Sellmeier silica (Malitson: three lossless Lorentz poles on eps_r 1) between pec y '
                    'plates 0.9 um apart, x periodic over 2 cells of 50 nm, 1550 nm: mode 1 is the TEM mode of the '
                    'plates, beta = k0 n(omega) exactly on the lattice, so the stencil must give the bulk n_group (to '
                    '1e-7), beta2 and D (to 1e-3: eigen round-off over (h omega)^2) and beta3 (second order, to 1e-2) '
                    'from the analytic derivatives of the float32 poles (mode_dispersion.bulk_dispersion; silica: '
                    'beta2 ~ -2.8e-26 s^2/m, D ~ +22 ps/(nm km)); ring_dispersion at R = 100 um must give fsr = 1 / (2 '
                    'pi R beta1), d2 = -beta2 / (2 pi R^2 beta1^3), d3 = (3 beta2^2 - beta1 beta3) / (2 pi R^3 '
                    'beta1^5) and D_int(mu = 20) from them. measured = error = the worst item in tolerance units.',
        specs=lambda: {'run': _silica_plate_spec()}, check=_check_silica_plate),
    SelfTestCase(
        name='em_modes_roughness_slab',
        label='EM modes dispersion and roughness loss: symmetric slab',
        description='em_modes on the cpu backend: a symmetric slab (core eps 4, cladding n 1.444, d = 0.4 um, 5 nm '
                    'cells, x periodic over 2 cells, pec y planes 2 um beyond each interface) at 1550 nm with the '
                    'dispersion setting and two roughness_loss features on the core (walls horizontal: both '
                    'interfaces, each spanning the periodic axis; sigma 2 nm, L_c 50 nm, exponential and gaussian). '
                    'TE0 must match the continuum slab: n_eff to 1e-4, n_group to 1e-3 and the waveguide dispersion '
                    'beta2 to 1e-2 (Yee discretisation, h^2; reference: the five-point stencil of the bisected slab '
                    'index), and each roughness loss the Payne-Lacey closed form alpha = 2 phi^2(d) (n1^2 - n2^2)^2 '
                    'k0^3 / (4 pi n_eff) int_0^pi R~(beta - n2 k0 cos theta) dtheta with the exact TE0 mode to 1e-2 '
                    '(fields at the walls discretised). index_sensitivity of the core (dn_deps, dn_dy_hi of one '
                    'interface, dn_dgrow of both) must match central differences of the analytic index to 1e-2. Without '
                    'a solve: mode_follow must recognise a mode that another one overtook and refuse one that is '
                    'gone. measured = error = the worst item in tolerance units.',
        specs=lambda: {'run': _slab_spec()}, check=_check_slab),
    SelfTestCase(
        name='em_modes_fibre_coupling',
        label='EM modes fibre coupling: PEC guide',
        description='em_modes on the cpu backend in a vacuum PEC guide (2.0 x 0.9 um between the wall planes, 50 nm '
                    'cells, 1550 nm), mode 1 = TE10 (E_y = sin(pi x / a), exact samples on the lattice). A '
                    f'y-polarised Gaussian fibre (MFD {_GUIDE_MFD * 1e6:g} um) at the guide centre with a 3 x 3 scan '
                    f'of +-{_GUIDE_SCAN * 1e6:g} um must give eta = |S_E S_H| / (|C_ww| pi w^2 / 2) equal to the '
                    'exact discrete sums of the sampled sin x Gaussian (midpoint in x, trapezoid over the faces in y) '
                    f'to {_GUIDE_TOLERANCE:g} at every scan point, the best offset (0, 0); an x-polarised fibre must '
                    f'see no coupling (< {_GUIDE_CROSS_TOLERANCE:g}). The continuum integral is recorded (differs '
                    'by the quadrature error ~1e-3). measured = error = the worst item in tolerance units.',
        specs=lambda: {'run': _guide_spec()}, check=_check_guide),
)
