"""Model definitions of the 2D FDTD physics types 'em_fdtd_ez' (E_z, H_x, H_y) and 'em_fdtd_hz' (H_z, E_x, E_y), built
by one factory: settings, material vocabulary, features; shared callbacks: definition_common / _feature_validation."""
import math
from functools import partial

from ...core.constants import FACES
from ...core.renderer import FieldInfo
from ...core.time_estimate import explicit_step_estimate
from ...model.definition_helpers import STEPPER_ROLE, validate_points_inside
from ...model.schema import PORT_SWEEP_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Param, PhysicsType
from .definition_common import (BOX_CELLS, CPML_BC_HELP, EM_FAMILY, EZ_CURRENT_TIP, EZ_PROBE_COMPONENT_TIP, FACE_MEAN,
                                EZ_GAUSSIAN_BEAM_DESCRIPTION, EZ_LINE_SOURCE_DESCRIPTION, PLANE_WAVE_SPAN,
                                FLUX_PARAMS, FREQUENCY_DOMAIN_STUDY, HZ_PROBE_COMPONENT_TIP, MIRROR_BC_HELP,
                                MODE_MONITOR_PARAMS, MODE_MONITOR_RESULT_TEXT, MODE_SOLVE_TEXT, MODE_SOURCE_PARAMS,
                                MODE_SOURCE_RESULT_TEXT, MODE_SOURCE_TEXT, PERIODIC_BC_HELP, PER_CW_TEXT,
                                POINT_SOURCE_SIGN, PROBE_COMPONENT_CHOICE_LABELS, SPAN_CELLS, apply_dft_monitor,
                                apply_ez_point_source, apply_far_field, apply_field_probe, apply_flux_monitor,
                                apply_gaussian_beam, apply_hz_point_source, apply_line_source, apply_mode_monitor,
                                apply_mode_source, apply_pec, apply_tfsf, beam_params, create_em_physics,
                                fdtd_parked_material_arrays,
                                dft_result_callback, em_material_params, em_unset_values, far_field_params,
                                flux_result_callback, hz_point_source_params, make_far_field_result_callback,
                                make_source_shortest_wavelength, make_validate_physics, mode_end_text,
                                mode_monitor_result_callback, mode_source_result_callback, probe_result_callback,
                                settings_params, sheet_amplitude_param, source_params, source_slot_docs,
                                spectral_params, steps_in_time, waveform_params)
from .definition_feature_validation import (make_validate_dft_monitor, make_validate_mode_monitor,
                                            make_validate_mode_source, validate_ez_line_feature,
                                            validate_ez_point_feature, validate_far_field, validate_flux_monitor,
                                            validate_hz_line_feature, validate_hz_point_source, validate_tfsf)
from .definition_harmonic_fdtd import HARMONIC_FDTD_TEXT, make_validate_harmonic_fdtd
from .definition_resonance import resonance_monitor_feature
from .definition_bloch import bloch_active_axes, bloch_params, fdtd_domain_requirements, with_bloch_validation
from .definition_effective_index import effective_index_feature
from .definition_sparameters import (PULSE_SWEEP, port_sweep_study_issues, pulse_totals_estimate,
                                     sparameters_feature)
from .definition_nonlinear import gain_medium_feature, nonlinear_medium_feature
from .fdtd_solve_methods import YEE_2D_RECIPE
from .definition_phase_change import phase_change_medium_feature
from .materials import EM_MATERIAL_SCHEMAS
from .memory_estimates import (FDTD_NUMBA_STREAMED_ITEMS, dft_monitor_memory_estimate, far_field_memory_estimate,
                               fdtd_memory_estimate, line_spectra_memory_estimate, pec_memory_estimate)
from .placement import PERMITTIVITY_SLOTS
from .port_sweep import sweeps_all_ports
from .renderer import EMRenderer, EMRendererHz

_Q_ACCUM_INFO = FieldInfo('q_accum', 'Absorbed energy density', unit='J/m^3', cmap='magma')
_JZ_TOTAL_INFO = FieldInfo('jz_total', 'Dispersive current density J_z', unit='A/m^2', signed=True, cmap='RdBu_r')


# ---- settings ----
# polarisation -> (wall text, mirror parity text, re-pin text) between the shared boundary help pieces
_BC_TEXTS = {
    'ez': ('pec / pmc are perfect electric / magnetic walls up to one cell inside the domain edge.',
           'E_z: symmetric = E_z even, antisymmetric = E_z odd about the plane.',
           'Walls are re-applied after source injection: a source value in the outermost cell of a pec or pmc face '
           'radiates nothing; a source next to a mirror plane sees its exact image.'),
    'hz': ('pec / pmc are perfect electric / magnetic walls up to one cell inside the domain edge.',
           'H_z: symmetric = H_z odd, antisymmetric = H_z even (tangential E = 0 on the plane, as pec).',
           'Walls are re-applied after source injection, so a source value on a pinned row or face radiates nothing '
           '(validation warns; cases: the point_source, line_source and gaussian_beam texts).'),
}
# polarisation -> (permittivity in the stability bound, the runtime-rewritten arrays)
_COURANT_TEXTS = {'ez': ('eps_r', 'eps_r'), 'hz': ('min(eps_xx, eps_yy)', 'eps_xx / eps_yy')}
_ABSORPTION_SWITCH = ('Switched on automatically when a material expression, derived value, field_transfer, '
                      'em_heat_joule or em_semiconductor_generation reads q_accum, or a derived value reads '
                      'absorbed_power (else absorbed_power is 0). absorbed_power shows the current accumulation '
                      'window, else the last completed one; em_heat_joule resets q_accum at each transfer, else the '
                      'window spans the whole run.')
_TRACK_ABSORPTION_HELP = {
    'ez': ('Accumulate J.E losses (output absorbed_power in W/m^3, state q_accum in J/m^3) also without '
           'em_heat_joule; ~one extra GPU pass per step over the bounding boxes of the conducting and dispersive '
           'cells. q_accum exists only while accumulating (jz_total, the Drude current, with any Drude pole). '
           f'{_ABSORPTION_SWITCH}'),
    'hz': ('Accumulate J.E losses J_x E_x + J_y E_y + sigma_e |E|^2 on the cell faces (output absorbed_power in '
           'W/m^3, state q_accum in J/m^3) also without em_heat_joule; ~one extra full-grid GPU pass per step. A '
           "face's conductivity loss goes to each of its two cells by that cell's sigma_e, a pole current's loss to "
           'the dispersive cells (half / half between two different dispersive cells). q_accum exists only while '
           f'accumulating. {_ABSORPTION_SWITCH}'),
}


def _settings(polarization):
    """Boundary, Courant and absorption-tracking settings of em_fdtd_<polarization>."""
    walls, mirrors, repin = _BC_TEXTS[polarization]
    bc_help = ' '.join((CPML_BC_HELP, walls, PERIODIC_BC_HELP, MIRROR_BC_HELP, mirrors, repin))
    eps_product, rewritten = _COURANT_TEXTS[polarization]
    courant_help = ('Time step as a fraction of the 2D CFL limit: dt = factor / (C0 sqrt(1/dx^2 + 1/dy^2)) (graded '
                    f'mesh: the finest cells). Stable only where {eps_product} * mu_r >= (C0 dt)^2 (1/dx^2 + 1/dy^2) '
                    '+ mu_r P, P = (omega_p dt)^2 / 4 per Drude pole and delta_eps (omega_0 dt)^2 / (4 - (omega_0 '
                    'dt)^2) per Lorentz pole: an eps_inf ~1 metal needs a lower factor at coarse cells. The build '
                    'checks every cell and names the worst one and the largest stable factor (an error; with '
                    "solver_defaults.model_check 'warning' the run goes on, may blow up and stops once non-finite); "
                    f'runtime {rewritten} rewrites (thermo-optic) are not checked.')
    return settings_params(bc_help, courant_help, _TRACK_ABSORPTION_HELP[polarization]) + bloch_params()


# ---- material vocabulary ----
_REAL_EPS = 'n^2 of a lossless dielectric (glass ~2.1-2.25, silicon ~12.1 at 1.55 um).'
_STATE_EPS = ('A state-dependent eps_r (e.g. of T) is rewritten once per step of the physics it reads, not every EM '
              'step.')
_WEAK_ABSORBER = ('Weak absorber of index n, extinction kappa at omega: sigma_e = 2 n kappa omega eps0; model metals '
                  'with a Drude pole, not their DC conductivity.')
_MATCHED_ABSORBER = ('sigma_m / (mu0 mu_r) = sigma_e / (eps0 eps_r) is an impedance-matched absorber (no reflection at '
                     'normal incidence).')
_MATERIAL_HELPS = {
    'ez': {
        'eps_r': f'{_REAL_EPS} E_z sees eps_zz instead when set. With poles it is the background eps_inf (an explicit '
                 f'eps_r or eps_zz wins over the Drude eps_inf). {_STATE_EPS}',
        'sigma_e': f'Ohmic loss J = sigma_e E_z. {_WEAK_ABSORBER}',
        'mu_r': 'Enters the Courant check (eps_r * mu_r) and the local impedance of line sources; 1 for practically '
                'every optical material.',
        'sigma_m': f'Magnetic loss on H_x, H_y; {_MATCHED_ABSORBER}',
    },
    'hz': {
        'eps_r': 'Isotropic in-plane value: sets eps_xx and eps_yy unless the material sets those (a component wins). '
                 f'{_REAL_EPS} E_x / E_y sit on cell faces: {FACE_MEAN} (solver_defaults.subpixel_smoothing averages '
                 'interface faces anisotropically). With poles it is the background eps_inf (an explicit permittivity '
                 f'wins over the Drude eps_inf). {_STATE_EPS}',
        'sigma_e': f'Ohmic loss J = sigma_e E on E_x and E_y ({FACE_MEAN}). {_WEAK_ABSORBER}',
        'mu_r': 'H_z sees mu_zz = mu_r. Enters the Courant check (min(eps_xx, eps_yy) * mu_r) and the local impedance '
                'of line sources; 1 for practically every optical material.',
        'sigma_m': f'Magnetic loss on H_z; {_MATCHED_ABSORBER}',
    },
}


# ---- feature parameters ----
_EZ_POINT_SOURCE_PARAMS = waveform_params() + (
    Param('current', 'float', 1e-3, label='Electric line current', unit='A', tip=EZ_CURRENT_TIP,
          help='Peak z-directed filament current I; mesh-independent field, for cw |E_z| = omega mu0 I / 4 |H0^(2)(k '
               'r)| in a homogeneous non-magnetic medium of wavenumber k (1 mA at wavelength 1 um: ~2e5 V/m at r = 1 '
               f'um). {POINT_SOURCE_SIGN}'),)


def _line_source_params(polarization):
    """Waveform and amplitude of a line source in `polarization`."""
    return waveform_params() + (sheet_amplitude_param(polarization, 'fdtd', beam=False),)


def _gaussian_beam_params(polarization):
    """Waveform, amplitude, waist and centre of a gaussian beam in `polarization`."""
    return waveform_params() + (sheet_amplitude_param(polarization, 'fdtd', beam=True),) + beam_params()


_TFSF_PARAMS = {
    'ez': source_params('Peak incident E_z (computed for vacuum).',
                        'Peak out-of-plane electric field of the incoming plane wave. Fields scale linearly with it; '
                        '1 is typical.'),
    'hz': source_params('Peak incident E_y (computed for vacuum, H_z = E_y / eta0).',
                        'Peak in-plane electric field (along y) of the incoming plane wave. Fields scale linearly with '
                        'it; 1 is typical.'),
}
_PROBE_PARAMS = {
    'ez': (Param('component', 'choice', 'ez', label='Field component', choices=('ez', 'hx', 'hy'),
                 choice_labels=PROBE_COMPONENT_CHOICE_LABELS['ez'], tip=EZ_PROBE_COMPONENT_TIP,
                 help='ez (V/m) at the centre of the cell containing the point; hx / hy (A/m) on its +y / +x face, '
                      'half a time step before the recorded time.'),),
    'hz': (Param('component', 'choice', 'hz', label='Field component', choices=('hz', 'ex', 'ey'),
                 choice_labels=PROBE_COMPONENT_CHOICE_LABELS['hz'], tip=HZ_PROBE_COMPONENT_TIP,
                 help='hz (A/m) at the centre of the cell containing the point, half a time step before the recorded '
                      'time; ex / ey (V/m) on its +y / +x face (raw staggered samples, not averaged).'),),
}
_DFT_N_WAVELENGTHS_TIP = 'Each wavelength needs graphics card memory for the whole rectangle; 1 to 21 is typical.'
_DFT_DOWNSAMPLE_PARAM = Param(
    'downsample', 'int', 1, label='Record every n-th cell', min=1,
    tip='Records only every n-th cell along x and along y, so a large rectangle needs about n x n times less graphics '
        'card memory and work per time step.\n\n1 records every cell. The map then shows one sample per n x n block of '
        'cells, so details smaller than the blocks are missed.',
    help='Stride s in cells along x and y: records cells x_start + min(s, box cells) // 2 + k s (likewise y), point '
         'samples at those centres (hz in-plane E: still the face mean onto each sampled centre), no block averaging; '
         'memory and work per step ~1 / s^2. Result x_centers / y_centers are the sampled centres; extent stays the '
         'whole box. Features smaller than s cells alias.')
_DFT_PARAMS = {
    'ez': spectral_params(
        5, 'GPU memory 2 * n_wavelengths * box cells * 4 B / downsample^2 (1000 x 1000 cells at 10 wavelengths: 80 '
           'MB; validation warns above 1 GiB), and each wavelength adds work per step; 1-21 typical.',
        _DFT_N_WAVELENGTHS_TIP) + (_DFT_DOWNSAMPLE_PARAM,),
    'hz': spectral_params(
        5, 'GPU memory 6 * n_wavelengths * box cells * 4 B / downsample^2 (H_z, E_x, E_y; 1000 x 1000 cells at 10 '
           'wavelengths: 240 MB; validation warns above 1 GiB), and each wavelength adds work per step; 1-21 '
           'typical.', _DFT_N_WAVELENGTHS_TIP) + (_DFT_DOWNSAMPLE_PARAM,),
}
_FAR_FIELD_SPECTRA = {'ez': 'E_z / H', 'hz': 'H_z / E'}


# ---- descriptions ----
# polarisation ->(out-of-plane field in the line cells, in-plane field on their face) of the mode features
_PORT_FIELDS = {'ez': ('E_z', 'H_y (vertical line) / H_x (horizontal line)'),
                'hz': ('H_z', 'E_y (vertical line) / E_x (horizontal line)')}
_PROBE_UNITS = {'ez': 'V/m or A/m', 'hz': 'A/m or V/m'}
_TFSF_TAIL = ("Uniform or graded meshes (the 1D incident line runs on the grid's own x widths: graded cells leak "
              'nothing). The incident field is computed for vacuum, so the box edges must lie in vacuum (warning '
              'otherwise), one scattered-field cell inside the domain on every side, except at a y mirror face of the '
              "wave's parity (ez: symmetric, hz: antisymmetric): there it may reach the plane and its image completes "
              'it (the other parity, or an x mirror face, is an error). Keep flux and mode monitors (hi face '
              f'included) entirely inside or outside the box (validation warns). The box covers {BOX_CELLS}.')


def _mode_source_description(polarization):
    """Description of the mode_source feature in `polarization`."""
    cell_field, face_field = _PORT_FIELDS[polarization]
    return ('Port source launching one guided mode of the cross-section under an axis-aligned line in one direction: '
            f'the mode drives {cell_field} in the line cells and {face_field} on their upstream face (lo face of the '
            f"line cells for positive, hi face for negative). {MODE_SOURCE_TEXT} {MODE_SOLVE_TEXT} "
            f"{mode_end_text(polarization, 'fdtd')} The line covers {SPAN_CELLS}. {MODE_SOURCE_RESULT_TEXT}")


def _mode_monitor_description(polarization):
    """Description of the mode_monitor feature in `polarization`."""
    cell_field, face_field = _PORT_FIELDS[polarization]
    return ('Port monitor splitting the field on an axis-aligned line into the forward (positive: toward +x / +y) and '
            'backward (negative) amplitudes a of one guided mode per monitor wavelength: running DFTs of '
            f'{cell_field} in the line cells and of {face_field} on their hi face are projected on the mode solved '
            'at that wavelength, so each direction is measured separately, unlike a flux_monitor. '
            f"{MODE_SOLVE_TEXT} {mode_end_text(polarization, 'fdtd')} The line covers {SPAN_CELLS}. "
            f'{MODE_MONITOR_RESULT_TEXT}')


_HZ_SHEET_WALLS = ('The line must not lie in the last cell row / column before a non-periodic hi face without PML (the '
                   'sheet would be the outer grid wall), nor, next to a pec or antisymmetric face, put the sheet on the '
                   'inner face of the outermost cell (line in the outermost lo cell or the last-but-one hi cell), which '
                   'the wall pins to 0 every step (warning: it radiates nothing).')
_SPECTRAL_FLUX = ('power in a.u. per unit z length, not normalised by the source spectrum: compare runs by ratios '
                  '(transmission = device run / reference run with the same source); power_per_cw = power / (2 '
                  f'|S(omega)|^2) is the cw power in W/m. {PER_CW_TEXT} The line covers {SPAN_CELLS}.')


# descriptions alike for both polarisations (one text, so describe prints it once)
_TFSF_DESCRIPTION = ('Plane wave along +x on the outline of a total-field box: total field inside, only the scattered '
                     f'field outside (H_z: the outline E faces included). {_TFSF_TAIL}')
_FAR_FIELD_DESCRIPTION = (
    'Near-to-far-field transform of the out-of-plane field and the in-plane one on a rectangle outline: power per '
    'angle rho |E|^2 / eta0 of the far-field |E| (H_z: |eta0 H_z|; a.u.: dt-weighted spectra without the 1/2, so its '
    'angle integral matches a closed flux box) versus angle counter-clockwise from +x, per wavelength; when every '
    'source shares one waveform also power_per_cw [W/(m rad)] = rho |E|^2 / (2 eta0) of the cw source (the em_fdfd '
    "far field's 'power'; NaN outside the source spectrum). Enclose every "
    'scatterer; with a TFSF source keep the box outside the TFSF box, in the scattered field: x0 / y0 edges at least '
    'one cell before those of the TFSF box, x1 / y1 edges in the last TFSF cell or beyond (validation warns '
    'otherwise). The contour runs through the centres of the first box cells and of the cells one beyond x1 / y1 '
    '(keep the box one cell off the x_hi / y_hi edges), the in-plane field averaged onto the centres; graded meshes '
    f'work. The box covers {BOX_CELLS}.')


_DESCRIPTIONS = {
    'ez': {
        'point_source': 'z-directed filament current I in the cell containing the point (a coordinate exactly on a '
                        'cell edge goes to the upper cell), radiating a mesh-independent cylindrical wave.',
        'line_source': EZ_LINE_SOURCE_DESCRIPTION,
        'gaussian_beam': EZ_GAUSSIAN_BEAM_DESCRIPTION,
        'plane_wave_tfsf': _TFSF_DESCRIPTION,
        'pec_domain': 'Perfect electric conductor: E_z = 0 (no dispersive current) in every cell whose centre lies in '
                      'the selected domains, staircased; with solver_defaults.conformal_boundaries the H links from '
                      'free cells put E_z = 0 at the drawn wall (exact wall distance, floored per cell so the time '
                      'step stays stable).',
        'flux_monitor': 'Spectral Poynting flux through an axis-aligned line: the Yee discrete flux through the hi face '
                        f'of the line cells, > 0 toward +x (vertical line) / +y (horizontal). {_SPECTRAL_FLUX}',
        'dft_monitor': 'Running DFT of E_z over a rectangle (exp(-i omega t) at the actual sample times): '
                       '|E_z(omega)|^2 per wavelength (one per freq_index) in a.u., not normalised by the source '
                       'spectrum; intensity '
                       'x intensity_per_cw_factor[freq_index] (1 / |S(omega)|^2) is the cw |E_z|^2 in (V/m)^2. '
                       f'{PER_CW_TEXT} The box covers {BOX_CELLS}.',
        'far_field': _FAR_FIELD_DESCRIPTION,
    },
    'hz': {
        'point_source': 'Current-calibrated, mesh-independent point excitation (see excitation) in the cell containing '
                        'the point (a coordinate exactly on a cell edge goes to the upper cell). Walls overwrite some '
                        'values every step (warning): a magnetic_current in the outermost cell of a pec, pmc, '
                        'symmetric or antisymmetric face radiates nothing, nor does the face-parallel current of an '
                        'electric_dipole in one of the two outermost cells of a pec or antisymmetric face.',
        'line_source': 'Electric sheet current on the hi face of the line cells (+x face of a vertical line, +y face '
                       'of a horizontal one) sending amplitude (tangential E) to each side in the local medium: a '
                       'vertical line (x = const) drives E_y along +x and -x, a horizontal one E_x along +y and -y. '
                       f'{PLANE_WAVE_SPAN} The line covers {SPAN_CELLS}. {_HZ_SHEET_WALLS}',
        'gaussian_beam': 'Line source with the profile exp(-((s - center) / waist)^2) along the line: a beam of peak '
                         'tangential E = amplitude to each side in the local medium (vertical line: E_y, along +x and '
                         '-x; horizontal: E_x, along +y and -y), waist on the line, sheet on the hi face of the line '
                         f'cells. The line covers {SPAN_CELLS}. {_HZ_SHEET_WALLS}',
        'plane_wave_tfsf': _TFSF_DESCRIPTION,
        'pec_domain': 'Perfect electric conductor: tangential E = 0 (no dispersive current) on the four faces of each '
                      'cell whose centre lies in the selected domains, staircased. With '
                      'solver_defaults.conformal_boundaries (Dey-Mittra) only faces wholly inside the drawn metal are '
                      'PEC; cut cells update H_z from their free face lengths and free area (enlarged where needed so '
                      'the time step stays stable).',
        'flux_monitor': 'Spectral Poynting flux through an axis-aligned line: S_x = Re(E_y H_z*) (vertical line), S_y '
                        '= -Re(E_x H_z*) (horizontal), > 0 toward +x / +y; E on the hi face of the line cells, H_z at '
                        f'their centres (time-centred, not interpolated in space). {_SPECTRAL_FLUX}',
        'dft_monitor': 'Running DFT of H_z, E_x and E_y over a rectangle (exp(-i omega t) at the actual sample times, '
                       'H_z half a step earlier; E_x / E_y averaged onto the cell centres): intensity = |E_x(omega)|^2 '
                       '+ |E_y(omega)|^2 and hz_intensity = |H_z(omega)|^2 per wavelength (one per freq_index) in '
                       'a.u., not normalised by the source spectrum; intensity x intensity_per_cw_factor[freq_index] (1 '
                       f'/ |S(omega)|^2) is the cw |E|^2 in (V/m)^2. {PER_CW_TEXT} The box covers {BOX_CELLS}.',
        'far_field': _FAR_FIELD_DESCRIPTION,
    },
}
_DFT_SUMMARY = ('Stores maps of the {fields} intensity over a rectangle at chosen wavelengths, collected over the whole '
                'run. Use it to see resonances, hot spots and mode shapes.')
_SHARED_SUMMARIES = {   # GUI summaries of the features, the same for both polarisations
    'line_source': ('Launches a wave to both sides of a straight line. Across the whole domain it gives a plane wave; '
                    'a shorter line diffracts like a slit.'),
    'gaussian_beam': ('Launches a beam with a bell-shaped profile to both sides of a straight line, narrowest on the '
                      'line. Use it to light an object with a beam of finite width.'),
    'plane_wave_tfsf': ('Sends a plane wave toward +x through the selected rectangle: inside it the full field, '
                        'outside only the light scattered by objects inside. The rectangle edges must lie in vacuum.'),
    'mode_source': ('Launches one guided mode of a waveguide in one direction from a line across the guide. Pair it '
                    'with mode monitors for the transmission and reflection of waveguide devices.'),
    'pec_domain': ('Turns the selected domains into a perfect metal with no field inside, following the mesh cells. '
                   'Use it for idealised metal walls, mirrors and cavities.'),
    'field_probe': ('Records one field component at a point after every time step, as a time trace. Use it to watch a '
                    'signal arrive or a resonator ring down.'),
    'flux_monitor': ('Records the power crossing a straight line at each wavelength, positive toward +x or +y. For '
                     'transmission, divide by the same monitor in a reference run without the device.'),
    'mode_monitor': ('Measures the power of one guided mode crossing a line, separately per direction and wavelength. '
                     'With a single mode source it also gives the transmission and reflection into that mode.'),
    'far_field': ('Computes the power radiated in each direction, per wavelength, from the fields on the outline of a '
                  'rectangle. Enclose every scattering object and keep it outside any plane wave box.'),
}
_SUMMARIES = {
    'ez': {**_SHARED_SUMMARIES,
           'point_source': ('A tiny wire out of the plane carrying an alternating current, which radiates a '
                            'cylindrical wave. Use it to excite resonators or to test a structure.'),
           'dft_monitor': _DFT_SUMMARY.format(fields='electric field')},
    'hz': {**_SHARED_SUMMARIES,
           'point_source': ('Radiates from one point, either as a magnetic line current out of the plane or as an '
                            'in-plane electric dipole. Use it to excite resonators or particles.'),
           'dft_monitor': _DFT_SUMMARY.format(fields='electric and magnetic field')},
}
_PHYSICS_LABELS = {
    'ez': 'Electromagnetic Waves, time domain (2D, electric field out of plane)',
    'hz': 'Electromagnetic Waves, time domain (2D, magnetic field out of plane)',
}
_PHYSICS_SUMMARIES = {
    'ez': ('Light in 2D, simulated step by step in time, so one short pulse gives a whole spectrum. The electric field '
           'points out of the plane: the simpler choice for dielectric waveguides, resonators and photonic crystals.'),
    'hz': ('Light in 2D, simulated step by step in time, so one short pulse gives a whole spectrum. The magnetic field '
           'points out of the plane and the electric field lies in it: choose it for metals, light bound to metal '
           'surfaces (plasmonics) and light polarised in the plane.'),
}
_TIME_DOMAIN_TEXT = ('gaussian and cw sources use a sin carrier (ricker is a real wavelet), DFT-based monitors '
                     'accumulate exp(-i omega t) at the actual sample times, every wavelength is a vacuum wavelength; '
                     'CPML cells are added outside the domain. e_abs / e_intensity / h_abs = |E|, |E|^2, |H| at the '
                     'cell centres: instantaneous values, where em_fdfd_* give phasor moduli. One Courant step per '
                     'runner tick, so every must be 1.')
_PHYSICS_DESCRIPTIONS = {
    'ez': ('2D finite-difference time-domain solver for the E_z polarisation: E_z out of plane in V/m, H_x and H_y in '
           'plane in A/m, x to the right and y up; Yee grid: E_z at cell centres, H_x / H_y on the +y / +x cell faces '
           f'half a time step earlier. {_TIME_DOMAIN_TEXT}'),
    'hz': ('2D finite-difference time-domain solver for the H_z polarisation: H_z out of plane in A/m, E_x and E_y in '
           'plane in V/m, x to the right and y up; Yee grid: H_z at cell centres half a time step before the recorded '
           'time, E_x on the +y and E_y on the +x cell faces (face materials: see eps_r). Curved interfaces are '
           'staircased and plasmon resonances shift on coarse meshes: use cells of a few nm for plasmonics. '
           f'{_TIME_DOMAIN_TEXT} With an em_fdtd_ez physics in the same model (e.g. one per polarisation) it needs '
           'another instance name (e.g. em_hz) and equal bc_* / pml_* settings (one shared boundary configuration).'),
}


_PORT_SWEEP_TEXT = ("A port_sweep study measures the complete S matrix of the mode_monitor ports an 'sparameters' "
                    'feature names, one pulse per port on one build.')
_STEPPER_TEXT = ('Stepper (role stepper, explicit_kernels): precision single (float32, default) or double (float64 '
                 'fields, coefficients, CPML and pole arrays: ~2x field memory and time, for long or high-Q ring-downs '
                 'where float32 coefficient rounding, ~1e-7 of a mode frequency, accumulates into phase drift); '
                 'materials, absorbed power, probe traces and field-map spectra stay float32; nonlinear_medium / '
                 'gain_medium need single.')


def _with_port_sweep_validation(validate_physics):
    """validate_physics plus port_sweep_study_issues."""
    def validate(vctx, physics_spec, settings_values):
        return (list(validate_physics(vctx, physics_spec, settings_values))
                + port_sweep_study_issues(vctx, physics_spec, ('physics', physics_spec.name)))
    return validate


# ---- type factory ----
# polarisation -> (renderer, permittivity slot -> MaterialGrid array, renderer state field names, extra state fields,
# point-source params / apply / validate, line-feature validate); material_schema = EM_MATERIAL_SCHEMAS
_POLARIZATIONS = {
    'ez': (EMRenderer, PERMITTIVITY_SLOTS['ez'], ('ez', 'hx', 'hy', 'eps_r', 'sigma_e'),
           (_JZ_TOTAL_INFO, _Q_ACCUM_INFO),
           _EZ_POINT_SOURCE_PARAMS, apply_ez_point_source, validate_ez_point_feature, validate_ez_line_feature),
    'hz': (EMRendererHz, PERMITTIVITY_SLOTS['hz'], ('hz', 'eps_xx', 'eps_yy', 'sigma_e'),
           (_Q_ACCUM_INFO,),
           hz_point_source_params(waveform_params(), time_domain=True), apply_hz_point_source,
           validate_hz_point_source, validate_hz_line_feature),
}


def _fdtd_physics_type(polarization):
    """PhysicsType 'em_fdtd_<polarization>' ('ez' | 'hz')."""
    (renderer_class, slot_arrays, state_field_names, extra_state_fields, point_source_params, apply_point_source,
     validate_point_source, validate_line) = _POLARIZATIONS[polarization]
    descriptions = _DESCRIPTIONS[polarization]
    summaries = _SUMMARIES[polarization]
    hi_face = polarization == 'hz'   # H_z sheet currents act on the hi face of the line cells
    nf2ff_params = far_field_params(f'Each wavelength accumulates {_FAR_FIELD_SPECTRA[polarization]} spectra along '
                                    'the box outline (little memory); 1-41 typical.',
                                    '1 to 41 is typical; each wavelength needs little memory.')
    features = (
        FeatureType('point_source', 'Point source', 'source', 'point', params=point_source_params,
                    object_kinds=('point',), max_entities=1, description=descriptions['point_source'],
                    summary=summaries['point_source'], apply=apply_point_source, validate=validate_point_source),
        FeatureType('line_source', 'Line source', 'source', 'line', params=_line_source_params(polarization),
                    object_kinds=('line',), max_entities=1, acts_on_hi_face=hi_face,
                    description=descriptions['line_source'], summary=summaries['line_source'],
                    apply=apply_line_source, validate=validate_line),
        FeatureType('gaussian_beam', 'Gaussian beam', 'source', 'line', params=_gaussian_beam_params(polarization),
                    object_kinds=('line',), max_entities=1, acts_on_hi_face=hi_face,
                    description=descriptions['gaussian_beam'], summary=summaries['gaussian_beam'],
                    apply=apply_gaussian_beam, validate=validate_line),
        FeatureType('plane_wave_tfsf', 'Plane wave box (+x)', 'source', 'domain', params=_TFSF_PARAMS[polarization],
                    object_kinds=('rectangle',), max_entities=1,
                    description=descriptions['plane_wave_tfsf'], summary=summaries['plane_wave_tfsf'],
                    apply=apply_tfsf, validate=validate_tfsf),
        FeatureType('mode_source', 'Mode source', 'source', 'line', params=MODE_SOURCE_PARAMS,
                    object_kinds=('line',), max_entities=1, result_kind='table',
                    description=_mode_source_description(polarization), summary=summaries['mode_source'],
                    apply=apply_mode_source, result=mode_source_result_callback,
                    validate=make_validate_mode_source(polarization)),
        FeatureType('pec_domain', 'Perfect electric conductor', 'domain_condition', 'domain',
                    description=descriptions['pec_domain'], summary=summaries['pec_domain'], apply=apply_pec,
                    memory_estimate=pec_memory_estimate(1 if polarization == 'ez' else 2)),
        effective_index_feature(polarization),
        nonlinear_medium_feature(polarization),
        gain_medium_feature(polarization),
        phase_change_medium_feature(polarization),
        FeatureType('field_probe', 'Field probe', 'probe', 'point', params=_PROBE_PARAMS[polarization],
                    object_kinds=('point',), max_entities=1, result_kind='timeseries',
                    description='Time series of one field component in the cell containing the point, sampled after '
                                f'every time step (t in s, values in {_PROBE_UNITS[polarization]}); a coordinate '
                                'exactly on a cell edge goes to the upper cell.',
                    summary=summaries['field_probe'],
                    apply=apply_field_probe, result=probe_result_callback, validate=validate_points_inside),
        resonance_monitor_feature(polarization),
        FeatureType('flux_monitor', 'Flux monitor', 'monitor', 'line', params=FLUX_PARAMS,
                    object_kinds=('line',), max_entities=1, result_kind='flux_spectrum',
                    description=descriptions['flux_monitor'], summary=summaries['flux_monitor'],
                    apply=apply_flux_monitor, result=flux_result_callback, validate=validate_flux_monitor,
                    memory_estimate=line_spectra_memory_estimate),
        FeatureType('mode_monitor', 'Mode monitor', 'monitor', 'line', params=MODE_MONITOR_PARAMS,
                    object_kinds=('line',), max_entities=1, result_kind='xy',
                    description=_mode_monitor_description(polarization), summary=summaries['mode_monitor'],
                    apply=apply_mode_monitor, result=mode_monitor_result_callback,
                    validate=make_validate_mode_monitor(polarization), memory_estimate=line_spectra_memory_estimate),
        sparameters_feature(sweep=PULSE_SWEEP),
        FeatureType('dft_monitor', 'Field map monitor', 'monitor', 'domain', params=_DFT_PARAMS[polarization],
                    object_kinds=('rectangle',), max_entities=1, result_kind='dft_fields',
                    description=descriptions['dft_monitor'], summary=summaries['dft_monitor'],
                    apply=apply_dft_monitor, result=dft_result_callback,
                    validate=make_validate_dft_monitor(polarization),
                    memory_estimate=dft_monitor_memory_estimate(polarization)),
        FeatureType('far_field', 'Far-field pattern', 'monitor', 'domain', params=nf2ff_params,
                    object_kinds=('rectangle',), max_entities=1, result_kind='far_field',
                    description=descriptions['far_field'], summary=summaries['far_field'], apply=apply_far_field,
                    result=make_far_field_result_callback(nf2ff_params), validate=validate_far_field,
                    memory_estimate=far_field_memory_estimate),
    )
    material_properties = em_material_params(polarization, _MATERIAL_HELPS[polarization])
    return PhysicsType(
        name=f'em_fdtd_{polarization}',
        label=_PHYSICS_LABELS[polarization],
        family=EM_FAMILY,
        group='em',
        default_instance_name='em',
        description=f'{_PHYSICS_DESCRIPTIONS[polarization]} {HARMONIC_FDTD_TEXT} {_PORT_SWEEP_TEXT} '
                    f'{_STEPPER_TEXT}',
        summary=_PHYSICS_SUMMARIES[polarization],
        settings=_settings(polarization),
        features=features,
        material_properties=material_properties,
        unset_values=em_unset_values(material_properties, slot_arrays,
                                     ('pec_domain', 'effective_index', 'phase_change_medium'), time_domain=True),
        material_schema=EM_MATERIAL_SCHEMAS[polarization],
        state_fields=tuple(renderer_class.field_infos[name] for name in state_field_names) + extra_state_fields,
        output_fields=tuple(renderer_class.field_infos.values()),
        source_slots=source_slot_docs(slot_arrays, f'{polarization}_source'),
        supported_studies=(TIME_DEPENDENT_STUDY, FREQUENCY_DOMAIN_STUDY, PORT_SWEEP_STUDY),
        default_study={'type': TIME_DEPENDENT_STUDY, 'settings': {'duration': 200e-15}},
        uses_dispersion=True,
        # EMPhysics with dispersive poles (background permittivity written into the slot arrays), absorption tracking
        create=partial(create_em_physics, polarization=polarization, background_targets=tuple(slot_arrays.values())),
        domain_requirements=fdtd_domain_requirements,
        steps_in_time=steps_in_time,
        fixed_time_step='the Yee scheme steps at the limit of its cells',
        shortest_wavelength=make_source_shortest_wavelength({feature.name: feature for feature in features}),
        validate=_with_port_sweep_validation(with_bloch_validation(
            make_validate_harmonic_fdtd(make_validate_physics(slot_arrays)))),
        memory_estimate=fdtd_memory_estimate(polarization),
        parked_material_arrays=partial(fdtd_parked_material_arrays, polarization),
        time_estimate=partial(fdtd_time_step_estimate, polarization),
        solver_roles={'stepper': STEPPER_ROLE},
        backends=('gpu', 'cpu'),   # core.kernels twins: numpy (numba when installed) on the cpu backend
        subpixel_smoothing=True,
        conformal_boundaries=True,
    )


# a 2D Yee launch (CPML fused in, every field set) costs ~3 profile launches of host overhead (as em3d
# _FIELD_LAUNCH_WEIGHT: ~28 arguments per call); the flat 8 + 2 per feature priced 0.087 ms vs 0.33-0.41 ms per gpu step
_FIELD_LAUNCH_WEIGHT = 3
# boundaries.BoundaryManager outer-face rows, one fused launch per kind for every face, applied twice per step (in
# the post, inside the step graphs on the gpu, and again after the sources unless _REPIN_SOURCE_FEATURES / poles are
# absent): ez H rows on pmc faces, E_z rows on pec
# / pmc / mirror faces; hz H_z rows on pec / pmc / mirror faces, E rows on pec / antisymmetric faces
_WALL_ROW_FACES = {'ez': (('pmc',), ('pec', 'pmc', 'symmetric', 'antisymmetric')),
                   'hz': (('pec', 'pmc', 'symmetric', 'antisymmetric'), ('pec', 'antisymmetric'))}
# source features whose writes may reach a wall row: the re-pin after injection runs (fdtd_2d_base._walls_need_repin
# skips it for point sources inside the window and no poles)
_REPIN_SOURCE_FEATURES = frozenset({'line_source', 'gaussian_beam', 'plane_wave_tfsf', 'mode_source'})
_REPIN_MEDIA = frozenset({'nonlinear_medium', 'gain_medium'})   # their writes after the fused rows may reach a row
_PEC_KEEP_LAUNCHES = {'ez': 1, 'hz': 2}   # per field set: ez[pec_box] *= keep / ex, ey on their keeps (advance)
# per field set and pole: J / P update + E correction (hz: x and y faces); inside the E step graph on the gpu without a
# gain medium (an accumulating pole adds its dissipation in its update launch)
_POLE_LAUNCHES = {'ez': 2, 'hz': 4}
# eager loss passes per step while accumulating (absorption accumulator item): ez the ohmic E^{n+1} pass; hz
# q_accum_hz, plus (outside the E graph) the zero fill of each face power total kind (pole, nonlinear) on its x and y
# face boxes
_LOSS_LAUNCHES = {'ez': 1, 'hz': 1}
_LOSS_FILL_LAUNCHES = 2
_E_COMPONENTS = {'ez': 1, 'hz': 2}   # E components the C5 media act on (fdtd_nonlinear / fdtd_gain components)
# Eager launch units per step of a source outside a quiet step (StepTable launches: fdtd_2d_base._StepSchedule), x
# the field sets where the source drives both (Bloch line sources): a cell / line add 1; TFSF box the H-side correction
# + aux H and the E-side correction + aux E; mode source an H and an E correction, each 7 arguments plus a coefficient
# view slice (2 units each)
_SOURCE_LAUNCHES = {'point_source': 1, 'line_source': 1, 'gaussian_beam': 1, 'plane_wave_tfsf': 4, 'mode_source': 4}
_PER_SET_SOURCES = frozenset({'line_source', 'gaussian_beam'})
# Line DFT monitors (flux, mode, NF2FF _LineSpectra): their spectra; gpu one fused line_dft launch per sample (inside the
# E graph of a quiet step), cpu the phase + one line twin per spectrum and field set
_LINE_MONITOR_SPECTRA = {'flux_monitor': 2, 'mode_monitor': 2, 'far_field': 8}
_DFT_BOX_LAUNCHES = {'ez': 1, 'hz': 3}   # DFTMonitor accumulates per field set (+ its phase launch): always eager
# nonlinear medium outside the E graph (gain medium or cpu): E^n store 1 + the 10-array correction 2, per component;
# gain medium: polarisation update, field correction, populations per component (2 units each: many arrays)
_NONLINEAR_LAUNCHES = 3
_GAIN_LAUNCHES = 6
_OTHER_FEATURE_LAUNCHES = 2   # features without a counted per-step path (flat, as before the per-feature table)
# Python calls of the step plumbing outside the launches (each priced as one trivial call): the runner tick,
# EMPhysics.step, advance, the schedule / re-pin / probe checks and _finish_step (~150), per field set the E-set
# closures, graph key and StepGraphCache lookup (~40), per source / monitor its schedule key entry and loop pass (~5)
_STEP_PYTHON_CALLS = 150
_SET_PYTHON_CALLS = 40
_ENTRY_PYTHON_CALLS = 5
# Python calls per step of an advance_steps block (fdtd_2d_base._advance_block: _finish_step's clock, step count, probe
# stamp, monitor pass and table mirror, the block loop); the block's own plumbing (the step plumbing above) is shared
# by its up to STEP_BLOCK_STEPS steps
_BLOCK_STEP_PYTHON_CALLS = 15


def fdtd_time_step_estimate(polarization, settings_values, mesh, context):
    """PhysicsType.time_estimate of em_fdtd_<polarization> (polarization bound by partial). Explicit 2D Yee engine (ez
    / hz): per Courant step (mesh dt) its arrays and its features' (DFT monitors, poles, CPML) streamed once; the H / E
    Yee kernels (CPML fused in, every field set: Bloch k != 0 two; x their host overhead weight; gpu: replayed as two
    step graphs, with the runner hand-off one graph per block of quiet steps), per set the outer-face rows, the PEC
    keep, conformal faces, pole and media kernels; the per-feature launches of _SOURCE_LAUNCHES / the monitor and media
    tables (gpu without a gain medium: a quiet step, sources, re-pins, PEC keep, poles, nonlinear media, line monitors
    and probes inside the step graphs); the step's Python plumbing; cpu: numba Yee twins, numpy for the rest. A
    port_sweep study: totals over the pulses, one per port."""
    features = [feature for feature in context.physics_spec.features if feature.enabled]
    faces = [settings_values.get(f'bc_{face}') for face in FACES]
    n_sets = 2 if bloch_active_axes(settings_values) else 1
    from .solvers.fdtd_2d_base import STEP_BLOCK_STEPS, STEP_GRAPHS
    h_rows, e_rows = _WALL_ROW_FACES[polarization]
    wall_kinds = int(any(face in h_rows for face in faces)) + int(any(face in e_rows for face in faces))
    # an sparameters feature driving its own port sources launches one mode source at a time
    types = ['mode_source' if sweeps_all_ports(feature) else feature.type for feature in features]
    pec = 'pec_domain' in types
    conformal = pec and context.spec.solver_defaults.conformal_boundaries is True
    memory_items = context.memory.items if context.memory is not None else ()
    poles = any(label.endswith('dispersive poles') and size > 0 for label, size in memory_items)
    gain = 'gain_medium' in types
    nonlinear = 'nonlinear_medium' in types
    repin = poles or any(kind in _REPIN_MEDIA or kind in _REPIN_SOURCE_FEATURES for kind in types)
    gpu = context.backend == 'gpu'
    step_graphs = gpu and STEP_GRAPHS
    # quiet step (fdtd_2d_base._quiet_step): every built-in source has StepTable launches; a gain medium (or a coupled
    # source array) keeps the tails eager
    quiet = step_graphs and not gain
    components = _E_COMPONENTS[polarization]
    # per field set: the post's rows (inside the step graphs on the gpu) + the re-pin after the sources, PEC keep,
    # poles (inside the E graph unless a gain medium runs between)
    per_set = 0
    if not quiet:
        per_set += wall_kinds * ((0 if step_graphs else 1) + int(repin)) + (_PEC_KEEP_LAUNCHES[polarization] if pec
                                                                            else 0)
    if poles and not (step_graphs and not gain):
        per_set += _POLE_LAUNCHES[polarization]
    accumulating = any(label.startswith('absorption accumulator') for label, _ in memory_items)
    loss_launches = 0
    if accumulating:   # the loss passes (real set only: accumulation refuses Bloch k != 0)
        fills = int(poles) + int(nonlinear) if polarization == 'hz' and not (step_graphs and not gain) else 0
        loss_launches = _LOSS_LAUNCHES[polarization] + _LOSS_FILL_LAUNCHES * fills
    # cpu: the H and E twins (CPML fused in) call their numba kernel once per field set
    numba_launches = _FIELD_LAUNCH_WEIGHT * n_sets * 2
    if step_graphs:   # one H graph + one E graph, every set in each Yee launch (fdtd_2d_base)
        field_launches = 2
    else:
        field_launches = numba_launches + n_sets * (1 if conformal else 0)
    feature_launches = 0
    tabled = False   # a StepTable row exists: its count launch runs eager outside a quiet step
    for kind in types:
        if kind in _SOURCE_LAUNCHES:
            tabled = True
            if not quiet:
                feature_launches += _SOURCE_LAUNCHES[kind] * (n_sets if kind in _PER_SET_SOURCES else 1)
        elif kind in _LINE_MONITOR_SPECTRA:
            tabled = tabled or gpu
            if not gpu:
                feature_launches += 1 + _LINE_MONITOR_SPECTRA[kind] * n_sets
            elif not quiet:
                feature_launches += 1
        elif kind == 'dft_monitor':
            feature_launches += 1 + _DFT_BOX_LAUNCHES[polarization] * n_sets
        elif kind == 'field_probe':
            feature_launches += 0 if gpu else 1   # gpu: FieldProbeRows inside the real set's E graph
        elif kind == 'nonlinear_medium':
            feature_launches += 0 if step_graphs and not gain else _NONLINEAR_LAUNCHES * components
        elif kind == 'gain_medium':
            feature_launches += _GAIN_LAUNCHES * components
        elif kind != 'pec_domain':   # PEC: its keep is counted per set
            feature_launches += _OTHER_FEATURE_LAUNCHES
    if tabled and not quiet:
        feature_launches += 1   # the StepTable count launch after the eager tails
    if gpu and not quiet and 'field_probe' in types:
        feature_launches += 1   # the probe re-sample after the eager E tail (a gain medium always forces it)
    python_calls = _STEP_PYTHON_CALLS + _SET_PYTHON_CALLS * n_sets + _ENTRY_PYTHON_CALLS * len(features)
    if quiet and not accumulating and _steps_handed_off(context):
        # EMPhysics.advance_ticks: runs of up to STEP_BLOCK_STEPS quiet steps replay as one graph (fdtd_2d_base
        # _advance_block); the per-step host work left books one launch (as acoustics) and _BLOCK_STEP_PYTHON_CALLS
        field_launches = 1
        python_calls = _BLOCK_STEP_PYTHON_CALLS + math.ceil(python_calls / STEP_BLOCK_STEPS)
    launches = field_launches + n_sets * per_set + loss_launches + feature_launches
    # cpu: only the H / E Yee kernels (CPML fused in) have numba twins (fdtd_*_2d_kernels); poles, gain, loss and
    # monitors run numpy twins
    return pulse_totals_estimate(
        explicit_step_estimate(context, YEE_2D_RECIPE, mesh.dt, launches=launches, numba_items=_numba_stepped,
                               numba_launches=numba_launches, python_calls=python_calls), context)


def _steps_handed_off(context) -> bool:
    """Whether the study hands whole chunks to EMPhysics.advance_ticks: every physics at every = 1 and, in a
    time_dependent study, no enabled coupling (coupling/runner.py prepare; a frequency_domain or port_sweep pulse steps
    only the pulsed physics: model/study.py _run_harmonic_pulse, study_port_sweep._run_pulse)."""
    spec = context.spec
    if any(physics.every != 1 for physics in spec.physics):
        return False
    return (context.study.type in (FREQUENCY_DOMAIN_STUDY, PORT_SWEEP_STUDY)
            or not any(coupling.enabled for coupling in spec.couplings))


def _numba_stepped(item_label):
    """Whether a memory item is one the numba Yee twins stream (memory_estimates FDTD_NUMBA_STREAMED_ITEMS)."""
    return item_label.partition(' (')[0] in FDTD_NUMBA_STREAMED_ITEMS


EM_FDTD_EZ = _fdtd_physics_type('ez')
EM_FDTD_HZ = _fdtd_physics_type('hz')
