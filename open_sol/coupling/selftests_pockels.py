"""Pockels (electrostatics_em_pockels) self-test runs and check on the y-periodic strip of coupling/selftests.py
(uniform applied field, em_fdfd_hz phase shift; the case is selftests_index_sum's); no physics imports, specs built
fresh."""
import numpy as np

from ..model.schema import STATIONARY_STUDY
from ..model.selftest_helpers import with_exact_cg
from ..model.spec import (CouplingSpec, DomainSpec, FeatureSpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                          StudySpec)
from .selftests import (_CELL, _CURRENTS_LINE_CELLS, _EM, _K0, _N_CELLS, _SIZE, _SLAB_X_RANGE, _discrete_wavenumber,
                        _em_physics, _full_period_rectangle, _line_geometry, _monitor_phases, _strip_outcome,
                        _summaries, _unconverged_failures, _window_field)

POCKELS_TYPE_NAME = 'electrostatics_em_pockels'   # = definitions.POCKELS_TYPE_NAME (definitions imports this module)
_ELECTROSTATICS = 'electrostatics'                # instance name = type name = its default instance
_REFERENCE = 'reference'
_BIASED = 'biased'
_CRYSTAL = 'crystal'

# pockels_phase_index_sum reference / biased runs: the strip of coupling/selftests.py (8.0 x 0.2 um, y-periodic for EM, CPML along x, 20
# nm cells, mode source cell 50, mode monitors cells 75 / 325) in em_fdfd_hz; every cell has eps_r = n0^2 with n0 =
# n_e = 2.138, so the plane-wave mode sees no index step outside the crystal slab x = 2..6 um (cells 100..299, L = 4
# um), and E_y (tangential at normal incidence) sees eps_yy. Electrostatics: voltage 10 V on y_hi, 0 V on y_lo, faces x
# insulated: V = V_top y / d in every column whatever eps_dc(x) (no x flux), so E_y = -V_top / d = -5e7 V/m exactly in
# every cell (crystal eps_dc 43 / eps_dc_yy 28, cladding 3.9). Crystal z along model y: r_yy = r33 = 31e-12, r_xx =
# r13 = 10e-12 m/V, field_component 'y': dn_yy = -1/2 n0^3 r33 E_y = +7.57e-3 (dn / n = 0.35 %), dn_xx = +2.44e-3;
# dphi ~ -k0 dn_yy L = -0.123 rad. The reference run has r = 0 (same solves, no index change); it is also the
# reference of the index_sum combined run (the same EM problem, eps n0^2 through the same index square).
_INDEX = 2.138                         # n0 = n_e of lithium niobate at 1.55 um
_R33 = 31e-12                          # m/V, on the optical component along the applied field (yy here)
_R13 = 10e-12                          # m/V, on the components across it (xx here)
_VOLTAGE = 10.0                        # V on y_hi (y_lo at 0 V)
_FIELD_Y = -_VOLTAGE / _SIZE[1]        # V/m, -5e7
_INDEX_CHANGE = {'xx': -0.5 * _INDEX ** 3 * _R13 * _FIELD_Y, 'yy': -0.5 * _INDEX ** 3 * _R33 * _FIELD_Y}
_CRYSTAL_CELLS = slice(round(_SLAB_X_RANGE[0] / _CELL), round(_SLAB_X_RANGE[1] / _CELL))   # 100..299
_CRYSTAL_LENGTH = _SLAB_X_RANGE[1] - _SLAB_X_RANGE[0]                                      # 4 um
_PHASE_TOLERANCE = 0.01                # relative to the predicted shift
_FIELD_TOLERANCE = 1e-5                # relative to |E_y|: float32 storage of an exact discrete solution
_EPS_TOLERANCE = 1e-3                  # relative to the eps change of the crystal
_MAX_TICKS = 1                         # feed-forward: electrostatics -> EM, one pass


# ---- specs ----
def _pockels_strip_spec(run_name, biased):
    """em_fdfd_hz + electrostatics strip: crystal slab (r33 on r_yy, r13 on r_xx when biased, else r = 0), plates on
    the y faces, the Pockels coupling with field_component 'y' and a stationary study."""
    slab_x0, slab_x1 = _SLAB_X_RANGE
    crystal = {'eps_r': _INDEX ** 2, 'eps_dc': 43.0, 'eps_dc_yy': 28.0}
    if biased:
        crystal.update(r_yy=_R33, r_xx=_R13)
    return with_exact_cg(ModelSpec(
        title=f'Self-test: Pockels phase in a uniform field ({run_name})',
        domain=DomainSpec(size_x=_SIZE[0], size_y=_SIZE[1]),
        geometry=[_full_period_rectangle(_CRYSTAL, slab_x0, slab_x1), *_line_geometry(_CURRENTS_LINE_CELLS)],
        materials=[MaterialSpec('cladding', properties={'eps_r': _INDEX ** 2, 'eps_dc': 3.9}, selection=['all']),
                   MaterialSpec(_CRYSTAL, properties=crystal, selection=[_CRYSTAL])],
        physics=[_em_physics(_CURRENTS_LINE_CELLS, 'em_fdfd_hz'),
                 PhysicsSpec(_ELECTROSTATICS, _ELECTROSTATICS, features=[
                     FeatureSpec('top', 'voltage', ['y_hi'], {'voltage': _VOLTAGE}),
                     FeatureSpec('bottom', 'voltage', ['y_lo'], {'voltage': 0.0})])],
        couplings=[CouplingSpec('pockels', POCKELS_TYPE_NAME, _ELECTROSTATICS, _EM,
                                params={'field_component': 'y'})],
        mesh=MeshSpec(mode='uniform', dx=_CELL),
        study=StudySpec(type=STATIONARY_STUDY)))


def _pockels_strip_specs():
    """'reference' (r = 0) then 'biased' (r33 / r13): the same layout, voltages and study."""
    return {_REFERENCE: _pockels_strip_spec(_REFERENCE, False), _BIASED: _pockels_strip_spec(_BIASED, True)}


# ---- check (CPU, on Results-like objects) ----
def _expected_index(component):
    """(nx,) index n0 + dn_<component> in the crystal cells, n0 elsewhere."""
    index = np.full(_N_CELLS[0], _INDEX)
    index[_CRYSTAL_CELLS] += _INDEX_CHANGE[component]
    return index


def _check_pockels_strip(results_by_name):
    """Uniform E_y, eps_xx / eps_yy = (n0 + dn)^2 and the phase shift biased vs reference against the discrete-k
    prediction; error = max relative error in tolerance units + number of failed checks."""
    summaries = _summaries(results_by_name)
    biased = results_by_name[_BIASED]

    # 1. the applied field: E_y = -V / d in every cell, E_x = 0
    field_y = _window_field(biased, f'{_ELECTROSTATICS}.E_y')
    field_x = _window_field(biased, f'{_ELECTROSTATICS}.E_x')
    err_field = max(float(np.max(np.abs(field_y - _FIELD_Y))), float(np.max(np.abs(field_x)))) / abs(_FIELD_Y)

    # 2. the index transform: eps = (n0 + dn)^2 per component, n0^2 outside the crystal
    eps_errors = {}
    for component in ('xx', 'yy'):
        expected = _expected_index(component) ** 2
        change = abs((_INDEX + _INDEX_CHANGE[component]) ** 2 - _INDEX ** 2)
        measured = _window_field(biased, f'{_EM}.eps_{component}')
        eps_errors[component] = float(np.max(np.abs(measured - expected[:, None]))) / change
    err_eps = max(eps_errors.values())

    # 3. phase between the mode monitors, biased minus reference
    phases, n_eff, dphi_measured = _monitor_phases(results_by_name, _BIASED)
    dphi_predicted = -_CRYSTAL_LENGTH * float(_discrete_wavenumber(_INDEX + _INDEX_CHANGE['yy'])
                                              - _discrete_wavenumber(_INDEX))
    dphi_first_order = -_K0 * _INDEX_CHANGE['yy'] * _CRYSTAL_LENGTH   # -k0 1/2 n0^3 r33 |E| L
    err_phase = abs(dphi_measured - dphi_predicted) / abs(dphi_predicted)

    # 4. feed-forward: one pass, no 'did not converge' warning
    failed = _unconverged_failures(summaries)
    for run_name, summary in summaries.items():
        if int(summary['ticks']) > _MAX_TICKS:
            failed.append(f"{run_name}: {int(summary['ticks'])} iterations > {_MAX_TICKS}")

    normalized_errors = {'phase': err_phase / _PHASE_TOLERANCE, 'field': err_field / _FIELD_TOLERANCE,
                         'eps': err_eps / _EPS_TOLERANCE}
    details = {'err_phase': err_phase, 'err_field': err_field, 'err_eps': eps_errors,
               'E_y_closed_V_per_m': _FIELD_Y, 'E_y_mean_V_per_m': float(np.mean(field_y)),
               'dn_closed': dict(_INDEX_CHANGE), 'dphi_measured_rad': dphi_measured,
               'dphi_predicted_rad': dphi_predicted, 'dphi_first_order_rad': dphi_first_order,
               'first_order_relative_difference': abs(dphi_measured - dphi_first_order) / abs(dphi_first_order),
               'phase_positive_rad': phases, 'n_eff': n_eff}
    return _strip_outcome(normalized_errors, failed, summaries, dphi_measured, dphi_predicted, details)


# The Pockels-alone check runs inside pockels_phase_index_sum (selftests_index_sum.py), which shares its reference run.
POCKELS_DESCRIPTION = (
    'Pockels alone (runs reference and biased): the y-periodic strip of em_heat_thermo_optic_strip (8.0 x 0.2 um, '
    'CPML along x, 20 nm mesh) in em_fdfd_hz with eps_r = n0^2, n0 = 2.138 (n_e of lithium niobate) in every cell, a '
    'mode source at 1.01 um (1 W/m, 1.55 um) and mode monitors at 1.51 and 6.51 um. A crystal slab x = 2..6 um (L = 4 '
    'um, crystal z along model y) carries r_yy = r33 = 31e-12 and r_xx = r13 = 10e-12 m/V, eps_dc 43 / eps_dc_yy 28 '
    '(cladding eps_dc 3.9). Electrostatics (float64 CG to 1e-12): 10 V on y_hi and 0 V on y_lo, x faces insulated, so '
    'V = V_top y / d in every column whatever eps_dc(x) and E_y = -V_top / d = -5e7 V/m exactly in every cell. '
    'electrostatics_em_pockels with field_component y writes dn_ii = -1/2 n0^3 r_ii E_y: dn_yy = +7.57e-3 (dn / n = '
    '0.35 %), dn_xx = +2.44e-3. The reference run has r = 0 (same solves, eps = n0^2 through the same index square). '
    'Checks: (1) err_field = max(|E_y + V / d|, |E_x|) / (V / d) over the window, tolerance 1e-5 (an exact discrete '
    'solution stored as float32). (2) err_eps = max over xx, yy of max |eps - (n0 + dn)^2| / |(n0 + dn)^2 - n0^2| '
    '(n0^2 outside the slab), tolerance 1e-3: the index transform, its sign, the component mapping and the n0 '
    'reference. (3) dphi = wrap([phi_down - phi_up]_biased - [phi_down - phi_up]_reference) from the phase_positive '
    'series of the mode monitors against -L [k_num(n0 + dn_yy) - k_num(n0)] with k_num(n) = (2 / dx) arcsin(n k0 dx / '
    '2), the discrete plane-wave k (E_y is tangential at normal incidence, so eps_yy alone sets it), ~ -k0 1/2 n0^3 '
    'r33 |E| L = -0.123 rad; tolerance 1 %: the monitors sit in unperturbed glass (no re-solved mode offset) and the '
    'slab ends reflect (dn / 2n)^2 ~ 1e-5. The continuum first-order value and its relative difference (~0.4 %: the '
    'discrete dispersion and the second order in dn) are in the details. (4) Feed-forward: each run takes 1 '
    'iteration and no warning contains \'did not converge\'; each violation is a failed check. Its error = '
    'max(err_phase / 0.01, err_field / 1e-5, err_eps / 1e-3) + the number of failed checks, tolerance 1.')
