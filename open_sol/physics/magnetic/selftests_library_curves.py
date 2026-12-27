"""Self-test of the library soft-magnetic B-H tables (every materials.REGISTRY entry with a 'B-H' table) through the
curve functions the magnetic solvers use (saturation.py), without a model run: the library and model table rules, B(H)
and H(B) strictly increasing from B(0) = 0 with a differential permeability >= mu0, the round trip H(B(H)), the
initial permeability against the entry's mu_dc, the saturation tail against the polarisation its reference states, and
the co-energy W(H) (tabulated_coenergy_terms) and energy w(B) (curve_energy_density) against an independent trapezoid
sum and the Legendre identity W + w = H B. Registered by definition_magnetostatics (LIBRARY_CURVE_CASES)."""
import re

from ...core.constants import MU0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, worst_item

# mu_dc is a rounded datasheet value 'about the secant of the first table row' (materials sub file): relative bound
_PERMEABILITY_TOLERANCE = 2e-2
# the reference states the saturation polarisation to two or three digits ('~1.99 T'), compared with B_n - mu0 H_n
_POLARIZATION_TOLERANCE = 2e-2
_POLARIZATION_TEXT = re.compile(r'saturation polarisation ~([0-9]+(?:\.[0-9]+)?) T')
_TAIL_SLOPE = 1.5                 # x mu0: bound on dB/dH of the last segment (the tables end in saturation)
_ROUND_OFF = 1e-12                # float64 identities: W + w = H B, H(B(H)), mu_d nu_d = 1, W against trapezoid sums
_FRACTIONS = (0.0, 0.25, 0.5, 0.75)   # sample points per segment (start, quarters)
_BEYOND = (1.5, 2.0, 5.0, 10.0)       # x the last H row: samples past the table (the mu0 extension)
_BEYOND_FLUX = (1.1, 1.5, 2.0)        # x the last B row


def _library_tables():
    """[(name, Material)] of the library entries carrying a 'B-H' table, in registry order."""
    from ...materials import BH_TABLE, REGISTRY
    return [(name, material) for name, material in REGISTRY.items() if BH_TABLE in (material.tables or {})]


def _samples(nodes, beyond):
    """Strictly increasing samples: each segment at _FRACTIONS, the last node, then the last node x beyond."""
    import numpy as np
    starts, steps = nodes[:-1], np.diff(nodes)
    inner = (starts[:, None] + np.asarray(_FRACTIONS)[None, :] * steps[:, None]).ravel()
    return np.concatenate((inner, nodes[-1:], nodes[-1] * np.asarray(beyond)))


def _table_problems(name, material):
    """(problems, resolved rows or None) of one entry: the library kind rules (MaterialTable.check_kind), the library
    merge carrying the rows as bh_curve, the model's bh_curve Param (check_value, the rules every magnetic type
    applies: the 3D and H types use the same Param) and saturation.bh_curve; no saturation_polarization beside the
    table (validation refuses both curves in one material); a first row (0, 0)."""
    from ...materials import BH_TABLE, effective_material_data
    from ...model.schema import check_value, resolve_values
    from .definition_magnetostatics import BH_CURVE_PARAM
    from .materials import BH_CURVE_PROPERTY, SATURATION_ARRAY
    from .saturation import bh_curve
    table = material.tables[BH_TABLE]
    problems = []
    try:
        table.check_kind(BH_TABLE, f"material '{name}'")
    except ValueError as exc:
        problems.append(str(exc))
    if (table.x[0], table.y[0]) != (0.0, 0.0):
        problems.append(f'first row {(table.x[0], table.y[0])}, the library tables start at (0, 0)')
    merged, _ = effective_material_data(name, {}, None)
    if merged.get(SATURATION_ARRAY) is not None:
        problems.append(f'{SATURATION_ARRAY} beside the table (validation refuses both curves in one material)')
    rows = merged.get(BH_CURVE_PROPERTY)
    if rows != table.rows():
        problems.append(f'the library merge gives {BH_CURVE_PROPERTY} {rows!r}, not the table rows')
        return problems, None
    message = check_value(BH_CURVE_PARAM, rows, {})
    if message is not None:
        problems.append(f'{BH_CURVE_PROPERTY} Param: {message}')
        return problems, None
    resolved = resolve_values((BH_CURVE_PARAM,), {BH_CURVE_PROPERTY: rows}, {})[BH_CURVE_PROPERTY]
    try:
        bh_curve(resolved)
    except ValueError as exc:
        problems.append(f'saturation.bh_curve: {exc}')
        return problems, None
    return problems, resolved


def _curve_errors(material, resolved):
    """{check: value} of one entry's resolved rows through the solver curve functions (module docstring)."""
    import numpy as np
    from ...materials import BH_TABLE
    from .saturation import bh_curve, curve_energy_density, tabulated_coenergy_terms, tabulated_curve_terms
    curve = bh_curve(resolved)
    table = material.tables[BH_TABLE]
    nodes_h, nodes_b = np.asarray(table.x, dtype=np.float64), np.asarray(table.y, dtype=np.float64)
    slopes = np.diff(nodes_b) / np.diff(nodes_h)                   # dB / dH per segment, from the rows themselves
    values = {}
    # B(H) (H-indexed, the H formulations) and H(B) (B-indexed, the A formulations)
    fields = _samples(nodes_h, _BEYOND)
    secant, differential, coenergy = tabulated_coenergy_terms(fields, curve, np)
    flux = secant * fields
    values['flux_increase'] = float(np.min(np.diff(flux)) / np.max(flux))           # > 0: strictly increasing
    values['differential_min'] = float(np.min(differential) / MU0)                # >= 1: mu_d >= mu0
    fluxes = _samples(nodes_b, _BEYOND_FLUX)
    reluctivity = tabulated_curve_terms(fluxes, curve, np)[0]
    field_of_flux = reluctivity * fluxes
    values['field_increase'] = float(np.min(np.diff(field_of_flux)) / np.max(field_of_flux))
    back = tabulated_curve_terms(flux, curve, np)[0] * flux
    values['round_trip'] = float(np.max(np.abs(back - fields) / np.maximum(fields, nodes_h[1])))
    # B(0) = 0, W(0) = w(0) = 0 through the functions
    origin = np.zeros(1)
    origin_coenergy = tabulated_coenergy_terms(origin, curve, np)
    origin_energy = curve_energy_density(origin, (1.0,), None, [(np.ones(1, dtype=bool), curve)], None, np)
    values['origin'] = float(max(abs(origin_coenergy[0][0] * origin[0]), abs(origin_coenergy[2][0]),
                                 abs(origin_energy[0])))
    # segment slopes: positive, magnetisation never decreasing (>= mu0), the tail within _TAIL_SLOPE mu0
    values['segment_slope_min'] = float(np.min(slopes) / MU0)
    values['tail_slope'] = float(slopes[-1] / MU0)
    middles_h = 0.5 * (nodes_h[:-1] + nodes_h[1:])
    middles_b = 0.5 * (nodes_b[:-1] + nodes_b[1:])
    middle_mu = tabulated_coenergy_terms(middles_h, curve, np)[1]
    middle_nu = tabulated_curve_terms(middles_b, curve, np)[1]
    values['differential_slopes'] = float(np.max(np.abs(middle_mu - slopes) / slopes))
    values['differential_inverse'] = float(np.max(np.abs(middle_mu * middle_nu - 1.0)))
    # co-energy at the rows against the trapezoid sum of B dH (exact: B linear per segment); W + w = H B everywhere
    trapezoid = np.concatenate(([0.0], np.cumsum(0.5 * (nodes_b[:-1] + nodes_b[1:]) * np.diff(nodes_h))))
    node_coenergy = tabulated_coenergy_terms(nodes_h, curve, np)[2]
    products = nodes_h * nodes_b
    values['coenergy_trapezoid'] = float(np.max(np.abs(node_coenergy[1:] - trapezoid[1:]) / products[1:]))
    positive = fields > 0.0
    energy = curve_energy_density(flux, (1.0,), None, [(np.ones(flux.shape, dtype=bool), curve)], None, np)
    legendre = np.abs(coenergy + energy - fields * flux)[positive] / (fields * flux)[positive]
    values['legendre'] = float(np.max(legendre))
    # initial permeability: the first segment's secant (H -> 0) against mu_dc
    initial = float(tabulated_coenergy_terms(origin, curve, np)[0][0]) / MU0
    mu_dc = (material.magnetic or {}).get('mu_dc')
    values['initial_permeability'] = initial
    values['mu_dc'] = float('nan') if mu_dc is None else float(mu_dc)
    values['permeability_error'] = abs(initial - values['mu_dc']) / values['mu_dc']   # nan without mu_dc: fails
    # saturation tail: J_n = B_n - mu0 H_n against the polarisation the reference states
    stated = _POLARIZATION_TEXT.search(table.reference)
    values['polarization_last_row'] = float(nodes_b[-1] - MU0 * nodes_h[-1])
    values['polarization_stated'] = float('nan') if stated is None else float(stated.group(1))
    values['polarization_error'] = (abs(values['polarization_last_row'] - values['polarization_stated'])
                                    / values['polarization_stated'])
    return values


# check -> (kind, bound): 'error' <= bound, 'at_least' >= bound, 'positive' > bound (the worst entry recorded, every
# entry's value beside it)
_CURVE_CHECKS = {
    'flux_increase': ('positive', 0.0),
    'field_increase': ('positive', 0.0),
    'differential_min': ('at_least', 1.0),
    'segment_slope_min': ('at_least', 1.0),
    'tail_slope': ('error', _TAIL_SLOPE),
    'round_trip': ('error', _ROUND_OFF),
    'origin': ('error', 0.0),
    'differential_slopes': ('error', _ROUND_OFF),
    'differential_inverse': ('error', _ROUND_OFF),
    'coenergy_trapezoid': ('error', _ROUND_OFF),
    'legendre': ('error', _ROUND_OFF),
    'permeability_error': ('error', _PERMEABILITY_TOLERANCE),
    'polarization_error': ('error', _POLARIZATION_TOLERANCE),
}


def _check_library_curves(results_by_name):
    """Per check the worst library entry (module docstring); the table rules per entry; at least one entry."""
    import math
    entries = _library_tables()
    checks = SubChecks()
    checks.add('entries', bool(entries), [name for name, _ in entries])
    per_check = {check: {} for check in _CURVE_CHECKS}
    details = {}
    for name, material in entries:
        problems, resolved = _table_problems(name, material)
        checks.add(f'{name}_table_rules', not problems, problems)
        if resolved is None:
            continue
        values = _curve_errors(material, resolved)
        details[name] = values
        for check in _CURVE_CHECKS:
            per_check[check][name] = values[check]
    for check, (kind, bound) in _CURVE_CHECKS.items():
        if not per_check[check]:
            continue
        if kind == 'error':
            item, error = worst_item(per_check[check])
            checks.add_error(check, error, bound, worst_entry=item, values=per_check[check])
            continue
        item = min(per_check[check], key=lambda entry: -math.inf if math.isnan(per_check[check][entry])
                   else per_check[check][entry])
        value = per_check[check][item]
        if kind == 'at_least':
            checks.add_bound(check, value, bound, at_least=True, worst_entry=item, values=per_check[check])
        else:
            checks.add(check, value > bound, value, lower_bound_exclusive=bound, worst_entry=item,
                       values=per_check[check])
    return checks.result(entries=details)


LIBRARY_CURVE_CASES = (
    SelfTestCase(
        name='magnetic_library_bh_curves',
        label='Library soft-magnetic B-H tables: rules, monotone curves, energies',
        description=('Every library material with a B-H table (no model run): the library kind rules, the library '
                     'merge carrying the rows as bh_curve, the bh_curve Param and saturation.bh_curve rules of the '
                     'magnetic types, a first row (0, 0) and no saturation_polarization beside it; through the solver '
                     'curve functions (tabulated_coenergy_terms, tabulated_curve_terms, curve_energy_density) at the '
                     'rows, segment quarters and past the table (1.5 .. 10 x the last H, 1.1 .. 2 x the last B): B(H) '
                     'and H(B) strictly increasing, B(0) = '
                     'W(0) = w(0) = 0, every segment slope and the differential permeability >= mu0 (magnetisation '
                     f'never decreasing), the last slope <= {_TAIL_SLOPE:g} mu0, and to {_ROUND_OFF:g}: H(B(H)) = H, '
                     'mu_d at segment midpoints = the row slope and mu_d nu_d = 1, W at the rows = the trapezoid sum '
                     'of B dH, W + w = H B; the first-row secant against mu_dc (relative '
                     f'{_PERMEABILITY_TOLERANCE:g}: a rounded datasheet value) and B_n - mu0 H_n of the last row '
                     "against the reference's 'saturation polarisation ~J T' (relative "
                     f'{_POLARIZATION_TOLERANCE:g}: the stated digits).'),
        specs=lambda: {}, check=_check_library_curves),
)
