"""Self-tests of the NLFD-chi nonlinear sheets at Bloch k != 0 (cpu): the site phases across the periodic wrap (shift
invariance, adjoint, transpose, power identity), the oblique SHG of a flat surface and a 2D-material sheet vs the closed
form on the 3-point lattice, a surface chi2 rod moved across the wrap, and the adjoint vs a finite difference."""
import cmath
import math

import numpy as np

from ...core.constants import C0, EPS0
from ...model.schema import NONLINEAR_STUDY, SelfTestCase
from ...model.selftest_helpers import (PERIODIC_Y, no_runs, normalized_result, probe_phasor, relative_error,
                                       single_value, vertical_line)
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)
from . import selftests_adjoint as adjoint_cases
from .selftests import (_BACKWARD_CELL, _FORWARD_GAP, _PHYSICS, _PUMP_AMPLITUDE, _PUMP_OMEGA, _PUMP_WAVELENGTH,
                        _SLAB_START, _STRIP_CELL, _STRIP_ROWS, _channel_probe, _channel_strip_spec, _normalized_result,
                        _pair, _random_complex, _strip_centre, _uniform_medium, _UNIFORM_EPS_R)

_ROUND_OFF = 1e-12
_SMOOTHED_TOLERANCE = 1e-9      # smoothed normals: bisections to 2^-40 of their bracket


# ---- CPU: the sites on both wraps ----
def _shifted(values, shift, wrap):
    """Grid values of a Bloch pattern moved by `shift` cells along x / y over the periodic wraps: the lines that came
    round are read one period below their stored place, so they take the wrap factor e^{+j k L}."""
    moved = np.roll(values, shift, axis=(0, 1))
    moved[:shift[0], :] *= wrap[0]
    moved[:, :shift[1]] *= wrap[1]
    return moved


def _periodic_disk(widths, centre, radius):
    """(cell-centre mask, point test) of a disk and its periodic images drawn only inside the domain [0, L_x) x [0,
    L_y) (False outside: what a drawing cut at the periodic edges gives)."""
    lengths = [float(np.sum(width)) for width in widths]

    def test(x, y):
        x, y = np.asarray(x), np.asarray(y)
        offsets = [np.mod(values - middle + 0.5 * length, length) - 0.5 * length
                   for values, middle, length in zip((x, y), centre, lengths)]
        drawn = (x >= 0.0) & (x < lengths[0]) & (y >= 0.0) & (y < lengths[1])
        return drawn & (offsets[0] ** 2 + offsets[1] ** 2 <= radius ** 2)
    centres = [np.cumsum(width) - 0.5 * width for width in widths]
    return test(centres[0][:, None], centres[1][None, :]), test


def _check_sheet_bloch_sites(results):
    from .mixing import ChannelSpec, build_mixing_table, resolve_channels
    from .sheets import (SELVEDGES, line_sheet, sheet_chi2_local, sheet_cotangents, sheet_grid_density,
                         sheet_site_absorption, sheet_site_polarizations, sheet_site_work, site_fields,
                         surface_local_tensor, surface_sheet)
    from .sources import CellAreas
    rng = np.random.default_rng(41)
    nx, ny = 12, 10
    widths = tuple(rng.uniform(0.7, 1.3, count) * 1e-8 for count in (nx, ny))   # graded
    lengths = [float(np.sum(width)) for width in widths]
    centre, radius = (0.52 * lengths[0], 0.49 * lengths[1]), 0.29 * lengths[1]
    local = surface_local_tensor(1.1, 0.6, 0.6)   # Kleinman symmetric: ntt = tnt
    d3h = sheet_chi2_local('D3h', {'chi_s': 0.8}, 25.0)
    channels, _ = resolve_channels((
        ChannelSpec('p', 'both', wavelength=1.55e-6, bloch_k=(0.9 / lengths[0], -1.7 / lengths[1])),
        ChannelSpec('sh', 'both', combination='2 p')))
    wraps = [tuple(cmath.exp(1j * k * length) for k, length in zip(channel.bloch_k, lengths)) for channel in channels]

    def grid_fields():
        return {index: ((None, None, _random_complex(rng, (nx, ny))) if channel.polarization == 'ez'
                        else (_random_complex(rng, (nx, ny)), _random_complex(rng, (nx, ny)), None))
                for index, channel in enumerate(channels)}

    def moved_fields(grids, shift):
        return {index: tuple(None if part is None else _shifted(part, shift, wraps[index]) for part in grid)
                for index, grid in grids.items()}

    def sheets_at(shift, selvedge, smoothed):
        """({name: SheetMedium}, their grid's widths) of the disk surface and a D3h sheet along y, moved by `shift`."""
        moved = tuple(np.roll(width, step) for width, step in zip(widths, shift))
        middle = tuple(value + float(np.sum(width[:step])) for value, width, step in zip(centre, moved, shift))
        inside, test = _periodic_disk(moved, middle, radius)
        return {'surface': surface_sheet('surface', local, inside, None, moved, (True, True), selvedge,
                                         test if smoothed else None),
                'tmd': line_sheet('tmd', 2, d3h, 'y', (5 + shift[0]) % nx, slice(0, ny), (nx, ny), moved)}, moved

    def densities(sheets, grids, factors):
        """{(target, component): deposited density} and {target: site P_s} of every term of the table."""
        deposited, sites = {}, {}
        for target, channel in enumerate(channels):
            terms = table.terms_for(target)
            sites[target] = sheet_site_polarizations(terms, grids, sheets, channel.components, channel.omega, np,
                                                     wrap_factors=factors)
            density = sheet_grid_density(sites[target], sheets, channel.components, (nx, ny), np,
                                         None if factors is None else factors[target])
            deposited.update({(target, component): values for component, values in density.items()})
        return deposited, sites

    # 1. moving the structure and its fields by any number of cells moves the deposited density and the absorption (the
    # reference disk touches no wrap; the moved ones put every column and row of it on the wraps)
    reference_sheets, _ = sheets_at((0, 0), 'inside', False)
    table = build_mixing_table(channels, [sheet.mixing_tensor() for sheet in reference_sheets.values()])
    grids = grid_fields()
    errors, tolerances, details = {}, {}, {'n_terms': len(table.terms)}
    errors['reference disk on the wrap'] = float(any(periods is not None for periods
                                                     in reference_sheets['surface'].tap_periods))
    tolerances['reference disk on the wrap'] = 0.5
    wrapped_taps = 0
    for selvedge in SELVEDGES:
        for smoothed in (False, True):
            sheets, _ = sheets_at((0, 0), selvedge, smoothed)
            expected, expected_sites = densities(sheets, grids, wraps)
            absorbed = {target: sheet_site_absorption(expected_sites[target], sheets, grids[target], channel.omega,
                                                      CellAreas(widths, np), np, wraps[target])
                        for target, channel in enumerate(channels)}
            worst = worst_absorption = 0.0
            for step in range(nx):
                shift = (step, (3 * step + 1) % ny)
                sheets, moved_widths = sheets_at(shift, selvedge, smoothed)
                wrapped_taps += sum(int(np.any(periods != 0, axis=2).sum())
                                    for periods in sheets['surface'].tap_periods if periods is not None)
                moved = moved_fields(grids, shift)
                measured, sites = densities(sheets, moved, wraps)
                for (target, component), values in measured.items():
                    reference = _shifted(expected[target, component], shift, wraps[target])
                    worst = max(worst, float(np.max(np.abs(values - reference)) / np.max(np.abs(reference))))
                for target, channel in enumerate(channels):
                    values = sheet_site_absorption(sites[target], sheets, moved[target], channel.omega,
                                                   CellAreas(moved_widths, np), np, wraps[target])
                    reference = np.roll(absorbed[target], shift, axis=(0, 1))
                    worst_absorption = max(worst_absorption, float(np.max(np.abs(values - reference))
                                                                   / np.max(np.abs(reference))))
            label = f"{'smoothed' if smoothed else 'staircase'} {selvedge}"
            errors.update({f'shift {label}': worst, f'shift absorption {label}': worst_absorption})
            tolerance = _SMOOTHED_TOLERANCE if smoothed else _ROUND_OFF
            tolerances.update({f'shift {label}': tolerance, f'shift absorption {label}': tolerance})
    details['wrapped_taps'] = wrapped_taps
    errors['no wrapped tap'] = float(wrapped_taps == 0)
    tolerances['no wrapped tap'] = 0.5

    # 2. on a disk straddling both wraps, with any unit factors per channel (matched or not): deposit = adjoint of the
    # sampling, sheet_cotangents = transpose of the deposited density, sum_k W_k = 0, absorption = -site work
    sheets, moved = sheets_at((6, 5), 'outside', True)
    factors = [tuple(np.exp(1j * rng.uniform(-math.pi, math.pi, 2))) for _ in channels]
    dual = [0.5 * (width + np.roll(width, -1)) for width in moved]
    areas = (np.outer(moved[0], dual[1]), np.outer(dual[0], moved[1]), np.outer(moved[0], moved[1]))
    tangents, works = grid_fields(), []
    _, sites = densities(sheets, grids, factors)
    for target, channel in enumerate(channels):
        terms, wrap = table.terms_for(target), factors[target]
        random_sites = {name: _random_complex(rng, (sheet.n_sites, 3)) for name, sheet in sheets.items()}
        density = sheet_grid_density(random_sites, sheets, channel.components, (nx, ny), np, wrap)
        grid_terms = [areas[component] * np.conj(grids[target][component]) * density[component]
                      for component in channel.components]
        site_total = sum(np.sum(sheet.site_length[:, None] * np.conj(site_fields(sheet, grids[target], np, wrap))
                                * random_sites[name]) for name, sheet in sheets.items())
        errors[f'adjoint {channel.name}'] = float(abs(sum(np.sum(term) for term in grid_terms) - site_total)
                                                  / sum(np.sum(np.abs(term)) for term in grid_terms))

        tangent_sites = sheet_site_polarizations(terms, grids, sheets, channel.components, channel.omega, np, tangents,
                                                 factors)
        d_density = sheet_grid_density(tangent_sites, sheets, channel.components, (nx, ny), np, wrap)
        cotangent = {component: _random_complex(rng, (nx, ny)) for component in channel.components}
        transposed = sheet_cotangents(terms, grids, sheets, channel.components, channel.omega, cotangent, (nx, ny), np,
                                      factors)
        products = [cotangent[component] * d_density[component] for component in channel.components]
        backward = sum(np.sum(parts[component] * tangents[index][component]) for index, parts in transposed.items()
                       for component in range(3) if parts[component] is not None).real
        errors[f'transpose {channel.name}'] = float(abs(sum(np.sum(product) for product in products).real - backward)
                                                    / sum(np.sum(np.abs(product)) for product in products))

        work = sheet_site_work(sites[target], sheets, grids[target], channel.omega, np, wrap)
        absorbed = sheet_site_absorption(sites[target], sheets, grids[target], channel.omega, CellAreas(moved, np), np,
                                         wrap)
        errors[f'absorption {channel.name}'] = abs(CellAreas(moved, np).integral(absorbed) + work) / abs(work)
        works.append(work)
    errors['power identity'] = abs(sum(works)) / sum(abs(work) for work in works)

    # 3. factors 1 (k = 0) give the arrays of the call without factors, bit for bit
    plain, _ = densities(sheets, grids, None)
    unit, _ = densities(sheets, grids, [(1.0, 1.0)] * len(channels))
    errors['k = 0 unchanged'] = float(not all(np.array_equal(plain[key], unit[key]) for key in plain))
    tolerances['k = 0 unchanged'] = 0.5
    return _normalized_result(errors, {item: tolerances.get(item, _ROUND_OFF) for item in errors}, details)


# ---- oblique SHG of a flat surface and a 2D-material sheet ----
# The strip of nlfd_shg_bloch (eps 2.25, y periodic, 4 rows, line source in cell 100) with an H_z pump at k_y = 0.9 k0
# (sin theta = 0.6) and an H_z SH: surface_chi2 on the right face (n = +x) of the cells [200, 220) only (interface_with)
# and a D3h sheet (armchair along the line) in cell 240. On the uniform rows every field is F(x) e^{-j k y}, k_sh = 2
# k_p, and a y difference is -j kappa, kappa = (2 / h) sin(k h / 2), so curl H = j omega (eps E + P) and Faraday give
#   D_x^2 H + (omega^2 mu eps - kappa^2) H = -j omega D_x P_y + omega kappa P_x,   E_x = -kappa H / (omega eps),
#   E_y = -(D_x H) / (j omega eps) (pump, no P),
# solved by the lattice Green's function g(n) = j h^2 e^{-j K |n|} / (2 sin K), sin(K / 2) = (h / 2) sqrt(omega^2 mu eps
# - kappa^2) (~ 1 / k_x: an amplitude ~ 1 / cos theta of the tangential dipole's H cos theta and the normal one's H sin
# theta). Surface: E_n = cos(k_p h / 2) E_x of the selvedge cell 219 (mean of the two hi-y faces around its centre), E_t
# = E_y on face 219, P_n = eps0 (chi_nnn E_n^2 + chi_ntt E_t^2) / 2, P_t = eps0 chi_tnt E_n E_t; P_x = cos(k_sh h / 2)
# P_n / h in cell 219, P_y = P_t / h on face 219. Sheet: P_y = eps0 chi_s E_y^2 / (2 h) on face 240. The pump H comes
# from probes, so only the SH CPML reflection is left. Row 0 (next to the wrap) and row 1 are both probed on the
# surface: their ratio is e^{j k_sh h}, which a missing wrap phase of the normal field's taps breaks near the surface.
_OBLIQUE_FRACTION = 0.9         # bloch_ky of the pump / k0
_OBLIQUE_SLAB_CELLS = 20
_OBLIQUE_SHEET_CELL = 240
_OBLIQUE_CHI = {'chi_s_nnn': 3e-18, 'chi_s_ntt': 1e-18, 'chi_s_tnt': 1e-18}   # m^2/V, Kleinman symmetric
_OBLIQUE_SHEET_CHI = 1e-18      # m^2/V, comparable radiation
_ROW_TOLERANCE = 1e-9           # relative, solver round-off
_IMBALANCE_TOLERANCE = 1e-10


def _oblique_specs():
    surface_cell = _SLAB_START + _OBLIQUE_SLAB_CELLS - 1
    forward_cell = _SLAB_START + _OBLIQUE_SLAB_CELLS + _FORWARD_GAP
    probes = [(f'p_hz_{cell}', 'p', 'hz', cell) for cell in (surface_cell, surface_cell + 1, _OBLIQUE_SHEET_CELL,
                                                             _OBLIQUE_SHEET_CELL + 1)]
    probes += [('sh_backward', 'sh', 'hz', _BACKWARD_CELL), ('sh_forward', 'sh', 'hz', forward_cell),
               ('sh_row_1', 'sh', 'hz', surface_cell)]
    channels = [('p', 'hz', {'definition': 'wavelength', 'wavelength': _PUMP_WAVELENGTH,
                             'bloch_ky': _OBLIQUE_FRACTION * _PUMP_OMEGA / C0}),
                ('sh', 'hz', {'definition': 'combination', 'combination': '2 p'})]
    spec = _channel_strip_spec('oblique SHG of a surface and a 2D-material sheet', _uniform_medium(),
                               _OBLIQUE_SLAB_CELLS, ('surface_chi2', {**_OBLIQUE_CHI, 'interface_with': ['facing']}),
                               channels, [('pump', 'p', _PUMP_AMPLITUDE)], probes)
    size_y = _STRIP_ROWS * _STRIP_CELL
    spec.geometry += [
        GeometrySpec('facing', 'rectangle', {'x0': (surface_cell + 1) * _STRIP_CELL, 'y0': 0.0,
                                             'x1': (surface_cell + 6) * _STRIP_CELL, 'y1': size_y}),
        vertical_line('tmd_line', _strip_centre(_OBLIQUE_SHEET_CELL), 0.0, size_y),
        GeometrySpec('row_0_point', 'point', {'x': _strip_centre(surface_cell), 'y': _strip_centre(0)})]
    spec.physics[0].features += [
        FeatureSpec('tmd', 'sheet_nonlinearity', ['tmd_line'], {'sheet_model': 'D3h', 'chi_s': _OBLIQUE_SHEET_CHI,
                                                                'armchair_angle': 0.0}),
        _channel_probe('sh_row_0', 'sh', 'hz', 'row_0_point')]
    spec.derived_values = [DerivedValueSpec('imbalance', f'{_PHYSICS}_power_exchange_imbalance', [], 'mean')]
    spec.solver_defaults.backend = 'cpu'
    return {'run': spec}


def _oblique_lattice(omega, bloch_ky):
    """(kappa [1/m], K [rad per cell]) of the strip's lattice wave with e^{-j k_y y}."""
    kappa = 2.0 / _STRIP_CELL * math.sin(0.5 * bloch_ky * _STRIP_CELL)
    k_x = math.sqrt(_UNIFORM_EPS_R * (omega / C0) ** 2 - kappa ** 2)
    return kappa, 2.0 * math.asin(0.5 * k_x * _STRIP_CELL)


def _check_oblique(results_by_name):
    results = results_by_name['run']
    h, eps = _STRIP_CELL, EPS0 * _UNIFORM_EPS_R
    pump_ky = _OBLIQUE_FRACTION * _PUMP_OMEGA / C0
    sh_ky, sh_omega = 2.0 * pump_ky, 2.0 * _PUMP_OMEGA
    pump_kappa, _ = _oblique_lattice(_PUMP_OMEGA, pump_ky)
    sh_kappa, sh_k = _oblique_lattice(sh_omega, sh_ky)
    face = _SLAB_START + _OBLIQUE_SLAB_CELLS - 1

    def probe(name):
        return probe_phasor(results, _PHYSICS, name)

    def face_ey(cell):   # pump E_y on the hi face of `cell`
        return -(probe(f'p_hz_{cell + 1}') - probe(f'p_hz_{cell}')) / (1j * _PUMP_OMEGA * eps * h)
    e_normal = -math.cos(0.5 * pump_ky * h) * pump_kappa * probe(f'p_hz_{face}') / (_PUMP_OMEGA * eps)
    e_tangential = face_ey(face)
    normal = 0.5 * EPS0 * (_OBLIQUE_CHI['chi_s_nnn'] * e_normal ** 2 + _OBLIQUE_CHI['chi_s_ntt'] * e_tangential ** 2)
    tangential = EPS0 * _OBLIQUE_CHI['chi_s_tnt'] * e_normal * e_tangential
    sheet = 0.5 * EPS0 * _OBLIQUE_SHEET_CHI * face_ey(_OBLIQUE_SHEET_CELL) ** 2

    def green(cells):
        return 1j * h ** 2 * cmath.exp(-1j * sh_k * abs(cells)) / (2.0 * math.sin(sh_k))

    def face_dipole(probe_cell, face_cell, density):   # -j omega D_x P_y of P_y on the hi face of face_cell
        return -1j * sh_omega * density / h * (green(probe_cell - face_cell) - green(probe_cell - face_cell - 1))
    errors, tolerances, details = {}, {}, {}
    for name, cell in (('sh_backward', _BACKWARD_CELL), ('sh_forward', _SLAB_START + _OBLIQUE_SLAB_CELLS
                                                         + _FORWARD_GAP)):
        parts = {'normal': sh_omega * sh_kappa * math.cos(0.5 * sh_ky * h) * normal / h * green(cell - face),
                 'tangential': face_dipole(cell, face, tangential / h),
                 'sheet': face_dipole(cell, _OBLIQUE_SHEET_CELL, sheet / h)}
        measured, expected = probe(name), sum(parts.values())
        errors[name] = relative_error(measured, expected)   # _normalized_result: tolerance 2e-3, as the bulk strips
        details.update({f'{name}_measured': _pair(measured), f'{name}_expected': _pair(expected),
                        **{f'{name}_{part}': _pair(value) for part, value in parts.items()}})
    errors['row 0 / row 1'] = relative_error(probe('sh_row_0'), probe('sh_row_1') * cmath.exp(1j * sh_ky * h))
    tolerances['row 0 / row 1'] = _ROW_TOLERANCE
    errors['power imbalance'] = float(results.summary()['derived']['imbalance'])
    tolerances['power imbalance'] = _IMBALANCE_TOLERANCE
    return _normalized_result(errors, tolerances, details)


# ---- a rod with surface chi2 moved across the periodic wrap ----
# y-periodic grating (period 0.4 um, 40 rows of 10 nm, CPML along x) of rods (eps 4, radius 83.7 nm: no cell centre on
# its circle) in air, H_z pump at sin theta = 0.5, H_z SH from surface_chi2 on the smoothed rod surface. 'centre': one
# rod at half the period; 'wrap': the same grating half a period further, drawn as two rods on the period's edges. A
# lattice shift changes no power; air: the SH's only open order is the zeroth, sin theta_sh = 0.5.
_ROD_PERIOD = 0.4e-6
_ROD_SIZE_X = 1.4e-6
_ROD_X = 0.7e-6
_ROD_RADIUS = 83.7e-9
_ROD_FRACTION = 0.5
_ROD_LINES = {'source': 0.205e-6, 'before': 0.405e-6, 'after': 1.105e-6}   # m, cell centres
_ROD_SHIFT_TOLERANCE = 1e-7     # relative, solver round-off times the reactive / radiated power ratio


def _rod_spec(wrapped):
    centres = {'rod': 0.0, 'rod_image': _ROD_PERIOD} if wrapped else {'rod': 0.5 * _ROD_PERIOD}
    features = [
        FeatureSpec('p', 'harmonic_channel', [], {'definition': 'wavelength', 'wavelength': _PUMP_WAVELENGTH,
                                                  'polarization': 'hz',
                                                  'bloch_ky': _ROD_FRACTION * _PUMP_OMEGA / C0}),
        FeatureSpec('sh', 'harmonic_channel', [], {'definition': 'combination', 'combination': '2 p',
                                                   'polarization': 'hz'}),
        FeatureSpec('surface', 'surface_chi2', list(centres), {**_OBLIQUE_CHI, 'interface': 'smoothed'}),
        FeatureSpec('pump', 'line_source', ['source_line'], {'channel': 'p', 'amplitude': _PUMP_AMPLITUDE,
                                                             'phase': 0.0}),
        *(FeatureSpec(f'sh_{side}', 'flux_monitor', [f'{side}_line'], {'channel': 'sh'})
          for side in ('before', 'after'))]
    spec = ModelSpec(
        title=f"Self-test: em_fdfd_nonlinear oblique surface chi2 rods ({'wrap' if wrapped else 'centre'})",
        domain=DomainSpec(size_x=_ROD_SIZE_X, size_y=_ROD_PERIOD),
        geometry=[*(GeometrySpec(name, 'circle', {'cx': _ROD_X, 'cy': y, 'r': _ROD_RADIUS})
                    for name, y in centres.items()),
                  *(vertical_line(f'{name}_line', x, 0.0, _ROD_PERIOD) for name, x in _ROD_LINES.items())],
        materials=[MaterialSpec('air', properties={'eps_r': 1.0}, selection=['all']),
                   MaterialSpec('dielectric', properties={'eps_r': 4.0}, selection=list(centres))],
        physics=[PhysicsSpec(_PHYSICS, 'em_fdfd_nonlinear', settings=dict(PERIODIC_Y), features=features)],
        mesh=MeshSpec(mode='uniform', dx=_STRIP_CELL), study=StudySpec(type=NONLINEAR_STUDY),
        derived_values=[DerivedValueSpec('sh_work', f'{_PHYSICS}_power_exchange_sh', [], 'mean'),
                        DerivedValueSpec('imbalance', f'{_PHYSICS}_power_exchange_imbalance', [], 'mean')])
    spec.solver_defaults.backend = 'cpu'
    return spec


def _check_rods(results_by_name):
    powers, errors, tolerances = {}, {}, {}
    for run, results in results_by_name.items():
        derived = results.summary()['derived']
        powers[run] = {side: single_value(results.result(_PHYSICS, f'sh_{side}')['power'], f'{run} {side} flux')
                       for side in ('before', 'after')}
        powers[run]['work'] = float(derived['sh_work'])
        errors[f'{run} radiated / work'] = relative_error(powers[run]['after'] - powers[run]['before'],
                                                          powers[run]['work'])
        tolerances[f'{run} radiated / work'] = _ROD_SHIFT_TOLERANCE
        errors[f'{run} power imbalance'] = float(derived['imbalance'])
        tolerances[f'{run} power imbalance'] = _IMBALANCE_TOLERANCE
    for name, value in powers['centre'].items():
        errors[f'shift {name}'] = relative_error(powers['wrap'][name], value)
        tolerances[f'shift {name}'] = _ROD_SHIFT_TOLERANCE
    normalized = {item: error / tolerances[item] for item, error in errors.items()}
    return normalized_result(normalized, {'sh_powers': powers}, relative_errors=errors, normalized_errors=normalized)


# ---- adjoint vs finite difference at k != 0 ----
# The strip, objective line and central difference of selftests_adjoint with an H_z pump at k_y = 0.9 k0 and an H_z SH
# from surface_chi2 on the left face of the cells [222, 262) (interface_with: only that face, else the two sides cancel
# forward); the perturbed block [220, 224) holds the selvedge cell 222, so the gradient passes through the sampled and
# receiving E_x faces, wrap taps included. undepleted: the cascade; depleted: pump_depleted newton with the fictitious
# chi_s = 5e-16 m^2/V (local SH field ~ 0.1 of the pump: back-action ~ 1e-2), which also needs the exact Newton tangent.
_GRADIENT_SURFACE = (222, 262)
_GRADIENT_CHI = 5e-16           # m^2/V, fictitious
_GRADIENT_WEIGHTS = {'sh_flux': 1.0, 'p_flux': 1e-4}
_GRADIENT_SETTINGS = {'undepleted': PERIODIC_Y, 'depleted': adjoint_cases._NEWTON_SETTINGS}


def _gradient_spec(case, block_eps_r):
    cell, rows = adjoint_cases._CELL, adjoint_cases._ROWS
    first = _GRADIENT_SURFACE[0]
    features = [
        FeatureSpec('p', 'harmonic_channel', [], {'definition': 'wavelength', 'polarization': 'hz',
                                                  'wavelength': adjoint_cases._WAVELENGTH,
                                                  'bloch_ky': _OBLIQUE_FRACTION * 2.0 * math.pi
                                                  / adjoint_cases._WAVELENGTH}),
        FeatureSpec('sh', 'harmonic_channel', [], {'definition': 'combination', 'combination': '2 p',
                                                   'polarization': 'hz'}),
        FeatureSpec('surface', 'surface_chi2', ['surface_region'], {
            'chi_s_nnn': _GRADIENT_CHI, 'chi_s_ntt': _GRADIENT_CHI, 'chi_s_tnt': _GRADIENT_CHI,
            'interface_with': ['facing']}),
        FeatureSpec('pump', 'line_source', ['source_line'], {'channel': 'p', 'amplitude': adjoint_cases._AMPLITUDE,
                                                             'phase': 0.0})]
    features += [FeatureSpec(name, 'adjoint_objective', ['objective_line'], {
        'channel': name.split('_')[0], 'quantity': 'flux', 'weight': weight})
        for name, weight in _GRADIENT_WEIGHTS.items()]
    spec = ModelSpec(
        title=f'Self-test: em_fdfd_nonlinear oblique surface chi2 adjoint ({case})',
        domain=DomainSpec(size_x=adjoint_cases._N_X * cell, size_y=rows * cell),
        geometry=[adjoint_cases._cell_line('source_line', adjoint_cases._SOURCE_CELL),
                  adjoint_cases._cell_line('objective_line', adjoint_cases._OBJECTIVE_CELL),
                  adjoint_cases._strip('surface_region', *_GRADIENT_SURFACE),
                  adjoint_cases._strip('facing', first - 5, first),
                  adjoint_cases._strip('block', *adjoint_cases._BLOCK)],
        materials=[MaterialSpec('medium', properties={'eps_r': adjoint_cases._EPS_R}, selection=['all']),
                   MaterialSpec('block', properties={'eps_r': block_eps_r}, selection=['block'])],
        physics=[PhysicsSpec(_PHYSICS, 'em_fdfd_nonlinear', settings=dict(_GRADIENT_SETTINGS[case]),
                             features=features)],
        mesh=MeshSpec(mode='uniform', dx=cell), study=StudySpec(type=NONLINEAR_STUDY),
        derived_values=adjoint_cases._gradient_derived(block_eps_r))
    spec.solver_defaults.backend = 'cpu'
    return spec


def _gradient_specs():
    eps, step = adjoint_cases._EPS_R, adjoint_cases._STEP
    return {f'{case}_{run}': _gradient_spec(case, value) for case in _GRADIENT_SETTINGS
            for run, value in (('gradient', eps), ('plus', eps + step), ('minus', eps - step))}


def _check_gradients(results_by_name):
    return adjoint_cases._check_weighted_gradients(results_by_name, {case: _GRADIENT_WEIGHTS
                                                                     for case in _GRADIENT_SETTINGS})


SHEET_BLOCH_SELFTESTS = (
    SelfTestCase(
        name='nlfd_sheet_bloch_sites',
        label='Nonlinear FDFD: sheet sites across a Bloch wrap',
        description='CPU check of physics/nlfd/sheets.py with Bloch wrap factors on a graded 12 x 10 grid periodic in '
                    'x and y (channels p and sh = 2 p in both polarisations, k_x and k_y != 0, random fields): (1) a '
                    'disk surface (inside / outside selvedge, staircase / smoothed, drawn cut at the periodic edges) '
                    'and a D3h line sheet moved by 0 .. 11 cells along x and various along y with their fields deposit '
                    'the moved density and absorb the moved power of the disk that touches no wrap; (2) on a disk over '
                    'both wraps with arbitrary unit factors per channel: the deposit is the adjoint of the sampling, '
                    'sheet_cotangents the transpose of the deposited density along random tangents, sum_k W_k = 0 '
                    '(ntt = tnt), the absorption sums to -site work; (3) factors 1 return the k = 0 arrays bit for '
                    f'bit. measured = error = the worst error / its tolerance ({_ROUND_OFF:g}; smoothed normals '
                    f'{_SMOOTHED_TOLERANCE:g}, their bisections), tolerance 1.',
        specs=no_runs,
        check=_check_sheet_bloch_sites),
    SelfTestCase(
        name='nlfd_sheet_oblique_shg',
        label='Nonlinear FDFD: oblique SHG of a surface and a 2D-material sheet',
        description='y-periodic strip (4 rows, CPML along x, uniform 10 nm mesh, eps_r 2.25) on the cpu backend, H_z '
                    f'pump at 1.55 um with bloch_ky = {_OBLIQUE_FRACTION:g} k0 (37 degrees), H_z SH sh = 2 p at 2 k_y: '
                    'surface_chi2 (nnn, ntt = tnt) on one x-normal face and a D3h sheet_nonlinearity (armchair along '
                    'the line) 21 cells further. Forward / backward SH H_z vs the exact solution of the lattice '
                    '(normal dipole layer H ~ kappa P_n, tangential dipoles H ~ D_x P_t, Green function ~ 1 / k_x) '
                    'with the dipoles from the probed pump H_z; |relative error| / 2e-3 (SH CPML reflection). Also: SH '
                    f'in the row at the wrap / the next row = exp(j k_sh h) on the surface within {_ROW_TOLERANCE:g} '
                    '(breaks without the wrap phase of the normal field) and power_exchange_imbalance < '
                    f'{_IMBALANCE_TOLERANCE:g}. tolerance 1.',
        specs=_oblique_specs,
        check=_check_oblique),
    SelfTestCase(
        name='nlfd_sheet_oblique_shift',
        label='Nonlinear FDFD: surface chi2 rods moved across the Bloch wrap',
        description='Grating of dielectric rods (eps_r 4, radius 83.7 nm, period 0.4 um along y, 10 nm mesh, CPML '
                    f'along x, cpu backend) with smoothed surface_chi2, H_z pump at sin(theta) = {_ROD_FRACTION:g}, '
                    'H_z SH: one rod inside the period vs the same grating half a period further (two rods on the '
                    'periodic edges, their surfaces cut by the wrap). The SH fluxes on both sides and the site work agree, '
                    'the radiated SH power equals the site work (lossless), each within '
                    f'{_ROD_SHIFT_TOLERANCE:g} relative, and power_exchange_imbalance < {_IMBALANCE_TOLERANCE:g}; '
                    'measured = error = the worst error / its tolerance, tolerance 1.',
        specs=lambda: {'centre': _rod_spec(False), 'wrap': _rod_spec(True)},
        check=_check_rods),
    SelfTestCase(
        name='nlfd_sheet_oblique_adjoint',
        label='NLFD adjoint of an oblique surface chi2 vs finite difference',
        description='The strip, objective line and +-0.01 eps_r central difference of nlfd_cascade_adjoint_gradient on '
                    f'the cpu backend with an H_z pump at bloch_ky = {_OBLIQUE_FRACTION:g} k0 and an H_z SH from '
                    f'surface_chi2 (every chi_s {_GRADIENT_CHI:g} m^2/V, fictitious) on the left face of cell '
                    f'{_GRADIENT_SURFACE[0]}, inside the perturbed 4-cell block: undepleted and pump_depleted newton '
                    '(tolerance 1e-9), J = flux(sh) + 1e-4 flux(p). measured = error = max |adjoint / finite '
                    'difference - 1| / 2e-3 (inf when a forward solve did not converge), tolerance 1.',
        specs=_gradient_specs,
        check=_check_gradients),
)
