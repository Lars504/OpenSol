"""Shared pieces of the EM type definitions (em_fdtd_ez / _hz, em_fdfd_ez / _hz, em_modes): pole vocabulary, settings,
feature params and texts, build callbacks, permittivity rules, physics validation (features: definition_feature_validation)."""
import math
from dataclasses import replace

import numpy as np

from ...core import time_estimate as te
from ...core.constants import C0, EPS0, FACE_LABELS, FACES, MU0, TENSOR_MESH, TRIANGLE_MESH
from ...core.mirror import mirror_faces
from ...core.model_check import reported_elsewhere
from ...core.sources import GaussianPulse, RickerWavelet
from ...core.wavelengths import resolved_wavelengths, wavelength_range
from ...model.definition_helpers import (coupled_optical_name, dynamic_material_values, eigen_factorization,
                                         eigen_search, evaluates_to,
                                         is_gas_or_vacuum, merged_materials, parkable_material_arrays, plain_number,
                                         resolved_stepper_precision, study_duration, superlu_size_issues,
                                         validate_points_inside)
from ...model.definition_quantum import quantum_optical_physics
from ...model.expressions import (FIELD_COORDINATE_NAMES, ExpressionError, evaluate_scalar,
                                  referenced_names)
from ...model.geometry import line_orientation, preview_pixel_centers
from ...solvers.arpack_shift_invert import CUDSS_FACTORIZATIONS
from ...solvers.host_direct import HOST_DIRECT_BACK_ENDS
from ...solvers.sparse_direct import LINEAR_SOLVER_CHOICES
from ...solvers.explicit_kernels import stepper_precision
# FREQUENCY_DOMAIN_STUDY (the study whose wavelengths replace the wavelength setting), EIGENFREQUENCY_STUDY and
# OPTOMECHANICAL_STUDIES (studies eigen- or mode-solving an optical physics for g0) are re-exported to the EM
# definitions
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_DOMAIN_STUDY, FREQUENCY_RESPONSE_STUDY,
                             GYRATION_PROPERTY_NAMES, OPTOMECHANICAL_STUDIES, PERMITTIVITY_PROPERTY_NAMES,
                             TIME_DEPENDENT_STUDY, DomainRequirements, Issue, Param, UnsetValue, array_owner,
                             coupling_reads_absorbed_power, coupling_writes, feature_path, known_physics,
                             output_field_names, permittivity_arrays, refusal_issue, resolve_values,
                             state_field_names)
from . import PARKABLE_ARRAYS, EMPhysics
from .boundaries import BoundaryConfig
from .eigenfrequency import LOW_SEARCH_PAIRS, LOW_SEARCH_SUFFIX, ResonanceTable, resonance_filter_time_item
from .material_fit import MAX_LORENTZ_POLES, NK_FIT_DEFAULTS, NK_FIT_MODEL
from .materials import (PERMITTIVITY_ARRAY_AXES, POLE_AXES, AxisPole, DrudePole, LorentzPole, pole_of_arrays,
                        poles_along)
from .placement import PERMITTIVITY_ARRAYS
from .port_sweep import drives_pulse
from .resonance_extras import largest_circle, mode_centre
from .results import (dft_result, far_field_result, flux_result, mode_monitor_result, mode_source_result,
                      probe_result)

EM_FAMILY = 'em'
_BOUNDARY_CHOICES = ('cpml', 'pec', 'pmc', 'periodic', 'symmetric', 'antisymmetric')
_PML_VISIBLE = tuple((f'bc_{face}', ('cpml',)) for face in FACES)
_MIN_CELLS_PER_WAVELENGTH = 10.0
_MIN_CELLS_PER_SKIN_DEPTH = 2.0   # FDFD: cells per lambda0 / (2 pi |Im n|) of a lossy material
OFF_DIAGONAL_PERMITTIVITY_3D = ('eps_xy', 'eps_xz', 'eps_yz')   # symmetric entries of a 3D material tensor
_MIN_PLAUSIBLE_WAVELENGTH = 1e-9   # m: a shorter source / solved wavelength is almost surely a unit slip
_MAX_WAVELENGTH_DIAGONALS = 100.0   # likewise a wavelength above this many domain diagonals (nm typed as m)
# key 'axis' of a drude / lorentz pole dict: the one permittivity entry the pole acts on (materials.AxisPole)
_POLE_AXIS_PARAM = Param(
    'axis', 'choice', None, label='Acts along', choices=POLE_AXES, optional=True,
    choice_labels=((None, 'Every direction'), ('x', 'x only'), ('y', 'y only'), ('z', 'z only')),
    tip='Keep every direction for glass, metals and cubic crystals: the term then acts on any electric field.'
        '\n\n'
        'Crystals such as lithium niobate have another refractive index along their optic axis. Give each term '
        'of such a crystal the one direction it belongs to.',
    help='null or absent = every permittivity entry; x | y | z = only the diagonal entry eps_xx | eps_yy | eps_zz, in '
         'the model axes (axisymmetric models: x = r, y = the rotation axis, z = azimuthal). A uniaxial crystal takes '
         'one set of poles per axis: the n_e poles on the optic axis, the n_o poles twice, on the other two. Library '
         'example: lithium_niobate_x_cut_dispersive. An isotropic type (em_fdfd_sphere, thin_film, RCWA) refuses it.')
# dispersion model -> Params of its pole dict (bounds as make_pole checks them: values >= 0, eps_inf > 0)
DISPERSION_POLE_PARAMS = {
    'drude': (
        Param('omega_p', 'float', 1.37e16, label='Plasma frequency', unit='rad/s', min=0.0,
              tip='Angular plasma frequency of the free electrons, in rad/s (not Hz); gold about 1.37e16.\n\n'
                  'In time-domain runs a large value can need smaller cells or a lower \'Time step factor\'; the '
                  'build says so.',
              help='Plasma angular frequency of the Drude current dJ/dt + gamma J = eps0 omega_p^2 E (every E component '
                   'unless axis names one), rad/s not Hz: chi = -omega_p^2 / (omega^2 - j gamma omega). Example, gold: '
                   '{"model": "drude", "omega_p": 1.37e16, "gamma": 1.02e14, "eps_inf": 9.84}; aluminium ~2.24e16 '
                   '(library aluminum: 1.94e16, a 1.55 um fit). em_fdtd_ez / _hz (leap-frog J, O((omega dt)^2)) are '
                   'stable only where eps_inf * mu_r >= courant_factor^2 + mu_r (omega_p dt)^2 / 4 (square cells; the '
                   'build checks every cell and names the largest stable courant_factor): eps_inf ~1 at 2.24e16 needs '
                   'dx <= 5.4 nm at courant_factor 0.99 (<= 0.967 at 10 nm); otherwise the mesh only resolves the skin '
                   'depth (tens of nm for noble metals in the visible). em_fdfd_ez / _hz use the exact chi(omega) at '
                   'the solve wavelength.'),
        Param('gamma', 'float', 1.02e14, label='Damping rate', unit='rad/s', min=0.0,
              tip='Collision rate of the electrons; it sets the loss of the metal.\n\n'
                  'Use optical values: gold about 1e14, silver about 2.7e13. Values measured for static fields give '
                  'too little loss.',
              help='Collision rate of the Drude current; sets the metal loss. Use optical (visible / near-IR) values: '
                   'gold ~1.0e14 (the DC value ~4e13 gives 2-3x too little near-IR loss), silver ~2.7e13.'),
        Param('eps_inf', 'float', 1.0, label='High-frequency permittivity', unit='1', min=0.0,
              min_exclusive=True, optional=True,
              tip='Relative permittivity from everything except the free electrons; gold about 9.8, silver about '
                  '3.7. Empty means 1.\n\n'
                  'Ignored where the material sets its own relative permittivity.',
              help='Background permittivity of the Drude material, used for a permittivity array only when the '
                   'material sets no permittivity property owning it (eps_r or a component such as eps_zz wins; only '
                   'the first Drude pole of an entry counts, see axis); empty = 1. Gold ~9.8, silver ~3.7.'),
        _POLE_AXIS_PARAM,
    ),
    'lorentz': (
        Param('delta_eps', 'float', 1.0, label='Oscillator strength', unit='1', min=0.0,
              tip='How much this resonance adds to the relative permittivity at frequencies well below it.\n\n'
                  'The static permittivity is the background permittivity plus this value. A term B of a published '
                  'Sellmeier formula is entered here as it is.',
              help='Oscillator strength of d2P/dt2 + gamma dP/dt + omega_0^2 P = eps0 delta_eps omega_0^2 E (every E '
                   'component unless axis names one): chi = delta_eps omega_0^2 / (omega_0^2 - omega^2 + j gamma '
                   'omega), static permittivity = background (eps_r or the component owning the array, as eps_inf) + '
                   'delta_eps. A Sellmeier term B lambda^2 / (lambda^2 - C) with C in um^2 is exactly the pole '
                   'delta_eps = B, omega_0 = 1.8836516e15 / sqrt(C), gamma = 0. Example, silicon near 1.55 um on eps_r '
                   '= 1: {"model": "lorentz", "delta_eps": 10.67, "omega_0": 6.297e15, "gamma": 0}.'),
        Param('omega_0', 'float', 3e15, label='Resonance frequency', unit='rad/s', min=0.0,
              tip='Resonance as an angular frequency in rad/s (not Hz).\n\n'
                  '3e15 rad/s corresponds to a vacuum wavelength of 628 nm. In general, divide 1.884e9 by the '
                  'wavelength in metres.',
              help='Resonance angular frequency (rad/s, not Hz); vacuum wavelength 2 pi C0 / omega_0 (3e15 = 628 '
                   'nm).'),
        Param('gamma', 'float', 1e14, label='Damping rate', unit='rad/s', min=0.0,
              tip='Width of the resonance.\n\n'
                  'Smaller values give a sharper resonance with less loss. 0 is a transparent material without loss, '
                  'as in a Sellmeier formula.',
              help='Full width of the Lorentz resonance in omega; smaller = sharper, less lossy; exactly 0 = a '
                   'lossless Sellmeier term, which the frequency-domain types count as permittivity in subpixel '
                   'smoothing and index couplings.'),
        _POLE_AXIS_PARAM,
    ),
    # A7: expanded by materials.effective_material_data into drude / lorentz dicts before any pole is built
    NK_FIT_MODEL: (
        Param('n_lorentz', 'int', NK_FIT_DEFAULTS['n_lorentz'], label='Number of resonances', min=0,
              max=MAX_LORENTZ_POLES,
              tip='How many resonance terms the fit may use besides the free-electron term.\n\n'
                  '2 suits most visible or near-infrared bands; more terms fit wider bands but slow down '
                  'time-domain runs and use more memory.',
              help='Lorentz poles of the fit; a Drude pole is added when Re eps < 0 in the fit range (metals). Each '
                   'pole adds 1-2 float32 arrays on its bounding box in the FDTD; poles below 1e-6 of |eps| are '
                   'dropped. 2 suits a visible / near-IR octave.'),
        Param('wavelength_start', 'float', NK_FIT_DEFAULTS['wavelength_start'], label='Fit from wavelength',
              unit='m', min=0.0, min_exclusive=True,
              tip='Shortest vacuum wavelength the fit has to match, entered in metres (4e-7 for 400 nm).\n\n'
                  'Cover every wavelength the study uses; outside the range the fitted material is extrapolated.',
              help='Shortest vacuum wavelength of the fit range, a plain number (no parameters: the fit runs once '
                   'per material). Cover the study band: frequency_domain wavelengths, the FDFD / em_modes '
                   'wavelength, or the FDTD source spectra and monitor ranges (validation warns outside). Must lie '
                   'inside the library table.'),
        Param('wavelength_stop', 'float', NK_FIT_DEFAULTS['wavelength_stop'], label='Fit to wavelength', unit='m',
              min=0.0, min_exclusive=True,
              tip='Longest vacuum wavelength the fit has to match, entered in metres (8e-7 for 800 nm).\n\n'
                  "It must be larger than 'Fit from wavelength'.",
              help='Longest vacuum wavelength of the fit range (> wavelength_start), a plain number; a narrower '
                   'range fits better with fewer poles.'),
    ),
}
_POLE_CLASSES = {'drude': DrudePole, 'lorentz': LorentzPole}
# dispersion model -> (pole class, required keys, optional keys); nk_fit has no class (expanded before)
_POLE_MODELS = {model: (_POLE_CLASSES[model], tuple(param.name for param in params if not param.optional),
                        tuple(param.name for param in params if param.optional))
                for model, params in DISPERSION_POLE_PARAMS.items() if model in _POLE_CLASSES}


# ---- settings ----
CPML_BC_HELP = 'cpml: pml_cells absorbing cells outside the face.'
PERIODIC_BC_HELP = ('periodic: on both faces of the axis; period = the meshed window (uniform mesh: rounded up to '
                    'whole cells); k = 0 (normal incidence) unless the type has bloch_kx / bloch_ky '
                    '(em_fdfd_nonlinear: per harmonic_channel).')
MIRROR_BC_HELP = ('symmetric / antisymmetric: mirror plane on the edge itself, E mirror-even (PMC) / -odd (PEC); a '
                  'ghost cell outside (edge-cell width and material) holds the image, so draw the structure about the '
                  'edge (x = 0 for x_lo); the other physics and both polarisations share plane and parity; a '
                  'source in the outermost cell is mirrored. Results count the unfolded structure: flux lines '
                  'reaching a mirror face double per face (extra mirror_factor), derived values reaching it add the '
                  'signed image (an odd field integrates to 0), far fields add the image (at most one mirror per axis), Results.field(unfold=True) and the '
                  'GUI unfold; mode-port powers, source powers and probes stay those of the drawn part. ez / hz walls '
                  'are half a cell apart (E_z pec, H_z pmc at the outermost cell centre; E_z pmc, H_z pec on its inner '
                  'face): a cavity is one cell wider or narrower in the other polarisation.')


def settings_params(bc_help, courant_help, track_absorption_help):
    """Boundary, CPML, Courant and absorption settings of an EM FDTD type (same names, defaults and visibility)."""
    return boundary_settings_params(bc_help) + (
        Param('courant_factor', 'float', 0.99, label='Time step factor', unit='1', min=0.0, min_exclusive=True,
              max=1.0, help=courant_help,
              tip='Time step as a fraction of the largest stable time step.\n\n'
                  'Keep 0.99. Lower it only if the build reports an instability, mostly with metals on a coarse '
                  'mesh; it then names a value that works.'),
        Param('track_absorption', 'bool', False, label='Track absorption', help=track_absorption_help,
              tip="Adds up the light power absorbed in lossy materials and metals, so the 'Absorbed power density' "
                  'result is filled.\n\n'
                  'Switches on by itself when a heating coupling or an expression needs it. When off, that result '
                  'is zero everywhere; tracking costs some speed.'),
    )


_BOUNDARY_TIP = ('What happens to waves at this edge of the domain.\n\n'
                 '- Absorbing layer: waves leave without reflection, as into open space.\n'
                 '- Perfect metal wall: a perfect mirror.\n'
                 '- Perfect magnetic wall: a perfect mirror of the opposite kind.\n'
                 '- Periodic: the domain repeats; set it on both opposite edges. Without a phase step from copy to '
                 "copy (the 'Bloch wave vector' settings, where offered) it is for normal incidence only.\n"
                 '- Mirror, symmetric: the electric field is mirrored unchanged at this edge, to simulate half of a '
                 'symmetric structure drawn up to the edge.\n'
                 '- Mirror, antisymmetric: the electric field is mirrored with the opposite sign at this edge.')
_BOUNDARY_CHOICE_LABELS = (('cpml', 'Absorbing layer'), ('pec', 'Perfect metal wall'),
                           ('pmc', 'Perfect magnetic wall'), ('periodic', 'Periodic'),
                           ('symmetric', 'Mirror, symmetric'), ('antisymmetric', 'Mirror, antisymmetric'))


def boundary_settings_params(bc_help):
    """bc_<face> and pml_* settings shared by every EM type (equal values merge into one BoundaryConfig)."""
    return (
        *(Param(f'bc_{face}', 'choice', 'cpml', label=FACE_LABELS[face], choices=_BOUNDARY_CHOICES,
                help=bc_help, tip=_BOUNDARY_TIP, choice_labels=_BOUNDARY_CHOICE_LABELS)
          for face in FACES),
        Param('pml_cells', 'int', 15, label='Absorbing layer thickness', unit='cells', min=1,
              visible_if=_PML_VISIBLE,
              tip='Thickness of the layer added outside each absorbing edge to soak up outgoing waves, in grid '
                  'cells. The drawn domain keeps its size.\n\n'
                  '10 to 20 is typical. Use more if waves reflect from the edges.',
              help='Added outside every cpml face (the domain keeps its size); dx wide on a uniform grid, on a graded '
                   'one growing by max_ratio per cell from the edge cell up to the base size (an edge cell wider '
                   'than that, as with outer_dx or edges of an axis: all at its width). On triangles x the element '
                   'size at the face (the smallest object size that reaches it). 10-20 typical; thicker '
                   'absorbs grazing and long waves better.'),
        Param('pml_order', 'int', 3, label='Absorbing layer grading', min=1, visible_if=_PML_VISIBLE,
              tip='How steeply the absorption rises from the inner to the outer side of the absorbing layer.\n\n'
                  '3 or 4 is typical and rarely needs changing.',
              help='Polynomial order m of the CPML sigma / kappa grading; 3-4 typical.'),
        Param('pml_sigma_factor', 'float', 1.0, label='Absorbing layer strength', unit='1', min=0.0,
              min_exclusive=True, visible_if=_PML_VISIBLE,
              tip='Absorption strength of the absorbing layer, relative to the best value for vacuum.\n\n'
                  'Keep 1. Where a dense cladding runs into the layer, 1 divided by its refractive index works '
                  'better: about 0.7 for silica, 0.3 for silicon.',
              help='Peak CPML conductivity / the vacuum optimum (m + 1) / (150 pi d) S/m (m = pml_order, d = PML '
                   'cell width); 0.5-2 when tuning. Where a cladding of index n crosses the PML the optimum is ~1/n '
                   '(silica ~0.7, silicon ~0.3).'),
        Param('pml_kappa_max', 'float', 15.0, label='Absorbing layer stretch', unit='1', min=1.0,
              visible_if=_PML_VISIBLE,
              tip='How strongly the absorbing layer stretches space, which helps it absorb fast-decaying and grazing '
                  'waves.\n\n'
                  '1 means no stretch; 5 to 15 is typical.',
              help='Peak real CPML stretch (1 = none); larger damps evanescent and grazing waves; 5-15 typical. On '
                   'triangles and tetrahedra an upper limit: every solve lowers it per face until one stretched '
                   'element layer is at most half a wavelength in its densest medium (a quarter with linear elements), '
                   'and a run warns when the layers are too coarse even so.'),
        Param('pml_alpha_max', 'float', 0.0, label='Absorbing layer low-frequency damping', unit='S/m', min=0.0,
              visible_if=_PML_VISIBLE,
              tip='Extra damping of fast-decaying and long-wavelength waves in the absorbing layer.\n\n'
                  '0 switches it off and is the default. At optical wavelengths it only has an effect from about '
                  '1e4 S/m.',
              help='Peak shift alpha in the stretch kappa + sigma / (alpha + j omega eps0), largest at the inner '
                   'edge; 0 = plain CPML. Damps evanescent and low-frequency waves only where alpha ~ omega eps0 '
                   '(~1.1e4 S/m at 1550 nm, ~0.06 S/m at 1 GHz).'),
    )


# ---- material vocabulary (one table for the 2D EM types; only the help texts differ) ----
FACE_MEAN = 'each face takes the width-weighted mean of its two cells'   # H_z types: material values on the in-plane E faces
_LOSS_AND_MU_ROWS = (   # (name, label, unit, default = lower bound, arrays it writes)
    ('sigma_e', 'Electric conductivity', 'S/m', 0.0, ('sigma_e',)),
    ('mu_r', 'Relative permeability', '1', 1.0, ('mu_r',)),
    ('sigma_m', 'Magnetic conductivity', 'Ohm/m', 0.0, ('sigma_m',)),
)
_EM_MATERIAL_ROWS = {   # isotropic eps_r before its components (a component wins)
    'ez': (('eps_r', 'Relative permittivity', '1', 1.0, ('eps_r',)),
           ('eps_zz', 'Relative permittivity, z (out of plane)', '1', 1.0, ('eps_r',))) + _LOSS_AND_MU_ROWS,
    'hz': (('eps_r', 'Relative permittivity', '1', 1.0, ('eps_xx', 'eps_yy')),
           ('eps_xx', 'Relative permittivity, x', '1', 1.0, ('eps_xx',)),
           ('eps_yy', 'Relative permittivity, y', '1', 1.0, ('eps_yy',))) + _LOSS_AND_MU_ROWS,
    'modes': (('eps_r', 'Relative permittivity', '1', 1.0, ('eps_r', 'eps_xx', 'eps_yy')),
              ('eps_zz', 'Relative permittivity, z (along the guide)', '1', 1.0, ('eps_r',)),
              ('eps_xx', 'Relative permittivity, x', '1', 1.0, ('eps_xx',)),
              ('eps_yy', 'Relative permittivity, y', '1', 1.0, ('eps_yy',))) + _LOSS_AND_MU_ROWS,
}
_MATERIAL_TIPS = {   # GUI tips of the material properties shared by the 2D EM types (em_material_params tips= overrides)
    'eps_r': ('The square of the refractive index: about 2.1 for glass, 12.1 for silicon at 1550 nm. At least 1.\n\n'
              'Describe metals with a dispersion model; for a material with one, this value is the background '
              'permittivity.'),
    'eps_zz': ('Permittivity for the electric field along z, out of the plane: the only one this physics uses.\n\n'
               "When set it replaces 'Relative permittivity'. The library lithium niobate sets it, so change this "
               "value, not 'Relative permittivity'."),
    'eps_xx': ("Permittivity for the electric field along x. When set it replaces 'Relative permittivity' for that "
               'direction.\n\n'
               'Use it for crystals whose optic axis lies along x, for example x-cut lithium niobate: 4.571 at 1550 '
               'nm.'),
    'eps_yy': ("Permittivity for the electric field along y. When set it replaces 'Relative permittivity' for that "
               'direction.\n\n'
               'For a crystal with its optic axis along y, enter the square of its refractive index for light '
               'polarised along that axis.'),
    'sigma_e': ('Makes the material absorb light; 0 means lossless.\n\n'
                'Use it for weak absorbers. Describe metals with a dispersion model: their static conductivity gives '
                'the wrong loss at optical wavelengths.'),
    'mu_r': ('Relative magnetic permeability, at least 1.\n\n'
             'Keep 1: practically every optical material is non-magnetic.'),
    'sigma_m': ('Magnetic loss for artificial absorbers; keep 0 for real materials.\n\n'
                "Set to 'Electric conductivity' times the square of the wave impedance of the material (377 ohm in "
                'vacuum, divided by the refractive index in a non-magnetic material), it absorbs without reflection '
                'at normal incidence.'),
}
_COMPONENT_HELPS = {   # permittivity component helps shared by the FDTD and FDFD type of a polarisation
    'eps_zz': ('Out-of-plane relative permittivity, the only component E_z sees; overrides eps_r here, so an eps_r '
               'override does not change E_z. Anisotropic crystals: eps_r in-plane plus eps_zz, e.g. z-cut lithium '
               'niobate eps_r 4.889, eps_zz 4.571 at 1.55 um.'),
    'eps_xx': (f'x relative permittivity, the only one E_x sees without an off-diagonal eps_xy ({FACE_MEAN}); '
               'overrides eps_r for E_x. E.g. x-cut lithium niobate at 1.55 um (optic axis x): eps_xx 4.571 = '
               'n_e^2, eps_r 4.889 = n_o^2.'),
    'eps_yy': (f'y relative permittivity, the only one E_y sees without an off-diagonal eps_xy ({FACE_MEAN}); '
               'overrides eps_r for E_y; optic axis along y: eps_yy = n_e^2.'),
}


def em_material_params(polarization, helps, tips=None):
    """Material Params of an EM type ('ez' / 'hz' / 'modes') from the shared table; helps: name -> help text (the
    permittivity component helps default to the shared ones), tips: name -> GUI tip overriding the shared one."""
    rows = _EM_MATERIAL_ROWS[polarization]
    names = [row[0] for row in rows]
    helps = {**{name: text for name, text in _COMPONENT_HELPS.items() if name in names}, **helps}
    if set(helps) != set(names):
        raise ValueError(f'em_material_params({polarization!r}): helps for {sorted(helps)}, need {sorted(names)}')
    tips = {**_MATERIAL_TIPS, **(tips or {})}
    return tuple(Param(name, 'float', default, label=label, unit=unit, min=default, field_dependent=True,
                       state_dependent=True, expands_to=arrays, help=helps[name], tip=tips[name])
                 for name, label, unit, default, arrays in rows)


# ---- material values left unset (PhysicsType.unset_values) ----
def _pole_supplies(poles, array):
    """Whether a pole acts on this permittivity array (its eps_inf, or 1, is then the background)."""
    return bool(array_poles(poles, array))


def _absorption_gap(vctx, material, properties, poles):
    """Whether an unset sigma_e is an assumption: not for a gas or vacuum, a material without permittivity (reported as
    such), one with a damped pole, or poles the user wrote (their damping is given, 0 included; an nk_fit or crystal
    entry gives none)."""
    if is_gas_or_vacuum(vctx, properties) or any(
            isinstance(pole, dict) and pole.get('model') not in ('nk_fit', 'crystal')
            for pole in material.dispersion or ()):
        return False
    if any(evaluates_to(pole.get('gamma'), vctx.parameters, lambda gamma: gamma > 0.0) for pole in poles):
        return False
    values = [properties[name] for name in PERMITTIVITY_PROPERTY_NAMES if properties.get(name) is not None]
    return bool(poles) or any(evaluates_to(value, vctx.parameters, lambda eps: abs(eps - 1.0) > 0.01)
                              for value in values)


def _absorption_elsewhere(time_domain, wavelengths_of):
    """UnsetValue.misused of the absorption: names the materials whose library sigma_e (not one the user typed) serves
    wavelengths far from the one it was measured at (materials.absorption_range_text). wavelengths_of: the
    solved_wavelengths hook of the type (None: all_solved_wavelengths); time_domain: the source wavelengths instead."""
    def misused(vctx, physics_spec, physics_type, settings_values, held):
        from ...materials import REGISTRY, absorption_range_text   # materials imports physics.em
        if time_domain:
            wavelengths = [values['wavelength'] for _, values in _source_values(vctx, physics_spec, physics_type)]
        else:
            wavelengths = (wavelengths_of or all_solved_wavelengths)(
                vctx.spec, physics_spec, settings_values, vctx.parameters, vctx.registry) or ()
        wavelengths = _plain_wavelengths(wavelengths)
        found = []
        for material, properties, _ in held:
            entry = REGISTRY.get(material.library) if isinstance(material.library, str) else None
            if entry is None or not isinstance(material.properties, dict) or (
                    material.properties.get('sigma_e') is not None or properties.get('sigma_e') is None):
                continue
            reach = absorption_range_text(entry, wavelengths)
            if reach:
                found.append(f"'{material.name}' ({entry.name}: {reach})")
        if not found:
            return ''
        return (f"the library absorption (sigma_e) of {', '.join(found)} does not hold at the wavelength of the "
                'light: absorption can change by orders of magnitude, so a Q factor, linewidth, propagation loss or '
                'absorbed power is not that of the material. Set sigma_e = eps0 c0 n alpha with the power absorption '
                'alpha [1/m] measured at your wavelength; sigma_e = 0 says that no loss is meant.')
    return misused


_INDEX_TOLERANCE = 3e-3     # relative index error of a one-wavelength library value that is reported: it moves a
# resonance, Bragg or phase-matching wavelength by the same share, 5 nm at 1.55 um (silicon: from about 0.13 um off)
_CONVERSION_RATIO = 1.5     # longest / shortest wavelength of one solve from which one index for both is reported, and
# how far past the end of its formula a library index is used without a word


def _index_elsewhere(time_domain, wavelengths_of, converted_of):
    """UnsetValue.misused of the permittivity: names the materials whose library index (one value, no poles, not typed
    by the user) is more than _INDEX_TOLERANCE off at a wavelength of the run by the formula or table it comes from
    (materials.permittivity_source), and those without such a source that serve wavelengths _CONVERSION_RATIO apart in
    one solve. converted_of: hook of the wavelengths that one solve couples (frequency conversion), None: no such
    type."""
    def misused(vctx, physics_spec, physics_type, settings_values, held):
        from ...materials import REGISTRY, crystal_entry, dispersive_entry, permittivity_source   # materials imports em
        arguments = (vctx.spec, physics_spec, settings_values, vctx.parameters, vctx.registry)
        if time_domain:
            wavelengths = [values['wavelength'] for _, values in _source_values(vctx, physics_spec, physics_type)]
        else:
            wavelengths = list((wavelengths_of or all_solved_wavelengths)(*arguments) or ())
        converted = _plain_wavelengths(converted_of(*arguments) or ()) if converted_of is not None else []
        wavelengths = sorted({*_plain_wavelengths(wavelengths), *converted})
        conversion = bool(converted) and max(converted) >= _CONVERSION_RATIO * min(converted)
        arrays = permittivity_arrays(physics_type.material_properties)
        found, remedies = [], []
        for material, properties, poles in held:
            entry = REGISTRY.get(material.library) if isinstance(material.library, str) else None
            if (entry is None or poles or crystal_entry(material.dispersion) is not None
                    or not isinstance(material.properties, dict)):
                continue
            set_names = [name for name, value in properties.items() if value is not None]
            read = {array_owner(array, physics_type.material_properties, set_names) for array in arrays}
            read = sorted(name for name in read if name is not None and material.properties.get(name) is None
                          and name in (entry.optical or {}))
            text, known = _index_error_text(entry, read, wavelengths, permittivity_source)
            if not text and conversion and not is_gas_or_vacuum(vctx, properties) and any(
                    permittivity_source(entry.name, name) is None for name in read):
                text = (f'one index for {max(converted) * 1e6:.4g} and {min(converted) * 1e6:.4g} um, and the library '
                        'has no formula to correct it')
            if not text:
                continue
            found.append(f"'{material.name}' ({entry.name}: {text})")
            dispersive = dispersive_entry(entry.name) if known else ''
            remedies.append(f"library '{dispersive}' for {entry.name}" if dispersive else
                            f'an nk_fit model for {entry.name}' if known and entry.nk_table is not None else
                            f'for {entry.name} the square of the index at your wavelength as eps_r (and eps_xx / '
                            'eps_yy / eps_zz), or Lorentz poles with these values')
        if not found:
            return ''
        conversion_text = (' This solve couples several wavelengths, so the phase mismatch, coherence length and '
                           'poling period are wrong too.' if conversion else '')
        return (f"the library permittivity of {', '.join(found)} holds at one wavelength, not at the one of the light: "
                'resonances and phases shift by the same share as the index, and the group index lacks the material '
                f"part.{conversion_text} Use {'; '.join(dict.fromkeys(remedies))}.")
    return misused


def _plain_wavelengths(wavelengths) -> list:
    return [value for value in wavelengths if isinstance(value, (int, float)) and 0.0 < value < math.inf]


def _index_error_text(entry, names, wavelengths, permittivity_source) -> tuple:
    """(text, whether its source covers the wavelengths): 'index 2.211 used, 2.259 at 0.775 um' for the largest index
    error over the permittivity properties `names` of a library entry and the wavelengths; '' within _INDEX_TOLERANCE.
    A wavelength past the end of the formula or table is judged at that end, and named as unknown from a factor
    _CONVERSION_RATIO past it."""
    worst, outside = (_INDEX_TOLERANCE, ''), ''
    for name in names:
        source = permittivity_source(entry.name, name)
        if source is None:
            continue
        permittivity, shortest, longest = source
        used = math.sqrt(entry.optical[name])
        for wavelength in wavelengths:
            if not shortest / _CONVERSION_RATIO <= wavelength <= longest * _CONVERSION_RATIO:
                outside = (f'index {used:.4g} used, unknown at {wavelength * 1e6:.4g} um: its source ends at '
                           f'{(shortest if wavelength < shortest else longest) * 1e6:.4g} um')
                continue
            inside = min(max(wavelength, shortest), longest)
            index = math.sqrt(permittivity(inside))
            error = abs(index / used - 1.0)
            if error > worst[0]:
                worst = (error, f'index {used:.4g} used, {index:.4g} at {inside * 1e6:.4g} um')
    return outside or worst[1], not outside


def em_unset_values(material_properties, slots, covered_by=('pec_domain',), time_domain=False,
                    wavelengths=None, converted=None) -> tuple:
    """UnsetValues (permittivity, absorption) of an EM type with these material Params and permittivity slots;
    covered_by: its feature types that replace the material; time_domain: a time-stepping type, where a small sigma_e
    needs more than single precision (_faint_loss_issues), so the remedy says so; wavelengths: solved_wavelengths hook
    of a type that takes them neither from its sources nor from the wavelength setting or study; converted: the same
    for the wavelengths one solve couples (frequency conversion), for the check of one-wavelength library indices."""
    small = (' A very small sigma_e is lost in single-precision time stepping: it needs double precision, where the '
             'type has it, or a frequency-domain type.' if time_domain else '')
    return (
        UnsetValue('permittivity', permittivity_arrays(material_properties),
                   'the field sees vacuum there (relative permittivity 1)',
                   'Set eps_r or a dispersion model; eps_r = 1 says that vacuum is meant.',
                   covered_by=covered_by, slots=tuple(slots), supplied=_pole_supplies,
                   misused=_index_elsewhere(time_domain, wavelengths, converted)),
        UnsetValue('absorption', ('sigma_e',),
                   'the linear absorption is 0 there, so a Q factor, linewidth, propagation loss or absorbed power '
                   'leaves it out',
                   'Set sigma_e or a dispersion model with damping; sigma_e = 0 says that no loss is meant.' + small,
                   instead=('sigma_m',), covered_by=covered_by, concerns=_absorption_gap,
                   misused=_absorption_elsewhere(time_domain, wavelengths)))


# ---- feature parameters ----
SPAN_CELLS = 'cells [cell(start), cell(end) + 1) (an end exactly on a cell edge adds a cell)'
BOX_CELLS = 'cells [cell(lo), cell(hi) + 1) per axis (an edge exactly on a cell edge adds a cell)'
PLANE_WAVE_SPAN = ('For a plane wave span the whole domain (an end on a cpml domain edge continues through the PML; on '
                   'a periodic axis span the whole period); a shorter line diffracts like a slit.')
EZ_LINE_SOURCE_DESCRIPTION = ('Sheet current on an axis-aligned line sending amplitude (E_z) to each side in the local '
                              'medium: a vertical line (x = const) along +x and -x, a horizontal one along +y and -y. '
                              f'{PLANE_WAVE_SPAN} The line covers {SPAN_CELLS}.')   # em_fdfd_ez and em_fdtd_ez
EZ_GAUSSIAN_BEAM_DESCRIPTION = ('Line source with the profile exp(-((s - center) / waist)^2) along the line: a beam of '
                                'peak E_z = amplitude to each side in the local medium (vertical line: along +x and '
                                f'-x; horizontal: along +y and -y), waist on the line. The line covers {SPAN_CELLS}.')
POINT_SOURCE_SIGN = ('Sign: the current is minus the textbook impressed current, so phases (and powers from probe '
                     'fields) are pi off textbook formulas; moduli and fluxes agree.')
SHEET_POWER_DRIFT = ('A recalibration (e.g. thermo-optic eps change in the line cells) keeps the amplitude, so the '
                     'launched power ~ amplitude^2 n / (2 eta0) follows n (~0.5% for dn = 0.01 at n = 2.2).')
MAGNETIC_CURRENT_DRIFT = ('A fixed K_m radiates power ~ n^2 of its cell, so it drifts when eps there changes; a '
                          'filament current or dipole radiates n-independent power.')
LOCAL_MEDIUM_HELP = ('Each line cell is calibrated to its own medium, so across several media (core / cladding) the '
                     'current steps at the interfaces and diffracts (validation warns); keep the line in one medium.')
_DIPOLE_VISIBLE = (('excitation', ('electric_dipole',)),)


def hz_point_source_params(time_params, time_domain):
    """Params of an H_z point_source: time_params (FDTD waveform) after excitation, or (FDFD phase) last."""
    added, cw = ('added to H_z ', 'for cw ') if time_domain else ('', '')
    excitation = Param(
        'excitation', 'choice', 'magnetic_current', label='Excitation', choices=('magnetic_current', 'electric_dipole'),
        choice_labels=(('magnetic_current', 'Magnetic line current'), ('electric_dipole', 'Electric dipole')),
        tip='Kind of point emitter.\n\n'
            '- Magnetic line current: an out-of-plane magnetic current that radiates equally in all directions.\n'
            '- Electric dipole: an in-plane electric current element that radiates most perpendicular to its axis.',
        help=f'magnetic_current: z-directed magnetic line current {added}at the cell centre (isotropic). '
             'electric_dipole: in-plane current element along orientation on the four E faces of the cell.')
    strengths = (
        Param('magnetic_current', 'float', 1.0, label='Magnetic line current', unit='V',
              visible_if=(('excitation', ('magnetic_current',)),),
              tip='Peak strength of the out-of-plane magnetic current. Fields scale linearly with it and do not '
                  'depend on the mesh.\n\n'
                  'Its radiated power follows the permittivity at the point: if the material there changes, for '
                  'example when heated, use an electric dipole instead.',
              help='Peak z-directed magnetic line current K_m (dual of a filament current); mesh-independent field: '
                   f'{cw}in a homogeneous medium of eps_r and wavenumber k, |H_z| = omega eps0 eps_r K_m / 4 '
                   '|H0^(2)(k r)| (1 V at 1 um in vacuum: ~1.3e3 A/m at r = 1 um). '
                   f'{MAGNETIC_CURRENT_DRIFT} {POINT_SOURCE_SIGN}'),
        Param('dipole_moment', 'float', 1e-3, label='Dipole strength', unit='A', visible_if=_DIPOLE_VISIBLE,
              tip='Peak strength of the in-plane electric current element: current times its length, per metre of '
                  'depth.\n\n'
                  'Fields scale linearly with it, so the default 1e-3 is fine.',
              help='Peak in-plane dipole strength M = integral of J over the cross-section (A m of current moment per '
                   f'm of z), along orientation; mesh-independent field: {cw}in a homogeneous medium of wavenumber k, '
                   '|H_z| = k M / 4 |H1^(2)(k r)| |sin(phi - orientation)|, phi counter-clockwise from +x (1 mA at 1 '
                   f'um in vacuum: ~5e2 A/m at r = 1 um broadside). {POINT_SOURCE_SIGN}'),
        Param('orientation', 'float', 0.0, label='Dipole orientation', unit='deg', visible_if=_DIPOLE_VISIBLE,
              tip='Direction of the dipole current, counter-clockwise from +x: 0 is along x, 90 along y.\n\n'
                  'It radiates most perpendicular to this direction and nothing along it.',
              help='Dipole current direction counter-clockwise from +x: 0 drives only the E_x faces, 90 only E_y. '
                   'Radiates most broadside, nothing along it.'),
    )
    if time_domain:
        return (excitation,) + tuple(time_params) + strengths
    return (excitation,) + strengths + tuple(time_params)


_FIELD_SLOT_DOCS = {   # FDTD per-step field slot -> (unit, meaning)
    'ez_source': ('V/m per EM step', 'Raw increment added to E_z every EM step (after the sources) until the next '
                  'transfer, not a calibrated source: a constant b acts like a current density ~ -eps0 eps_r b / dt, '
                  'so it scales with 1/dt (mesh, courant_factor); not in the DFT decimation bound.'),
    'hz_source': ('A/m per EM step', 'Raw increment added to H_z every EM step (after the magnetic sources) until '
                  'the next transfer, not a calibrated source: a constant b acts like a magnetic current density ~ '
                  '-mu0 mu_r b / dt, so it scales with 1/dt (mesh, courant_factor); not in the DFT decimation '
                  'bound.'),
}


def source_slot_docs(slot_arrays, field_slot=None):
    """source_slots of an EM type: the FDTD field slot (if any), then one permittivity slot per slot_arrays entry."""
    docs = {} if field_slot is None else {field_slot: _FIELD_SLOT_DOCS[field_slot]}
    for slot, array in slot_arrays.items():
        docs[slot] = ('1', f'Relative permittivity {array}: each transfer replaces the whole array (PML ring '
                           'included); index couplings (heat_em_thermo_optic) add dn: eps = (n0 + sum dn)^2.')
    return docs


# GUI tips of feature Params that the FDTD and FDFD files define separately but word alike
EZ_CURRENT_TIP = ('Peak current through the point, flowing out of the plane. Fields scale linearly with it and do not '
                  'depend on the mesh.\n\n'
                  'The default 1e-3 is fine: ratios such as transmission do not depend on it.')
_LINE_MATERIAL_TIP = 'Keep the line inside one material'
LINE_AMPLITUDE_TIPS = {   # polarisation -> line source amplitude tip
    'ez': ('Peak out-of-plane electric field sent to each side of the line. Fields scale linearly with it; 1 is '
           f'typical.\n\n{_LINE_MATERIAL_TIP}: where it crosses an interface the launched wave is distorted.'),
    'hz': ('Peak in-plane electric field along the line, sent to each side of it. Fields scale linearly with it; 1 is '
           f'typical.\n\n{_LINE_MATERIAL_TIP}: where it crosses an interface the launched wave is distorted.'),
}
BEAM_AMPLITUDE_TIPS = {   # polarisation -> gaussian beam amplitude tip
    'ez': ('Peak out-of-plane electric field at the beam centre, sent to each side of the line. Fields scale linearly '
           f'with it; 1 is typical.\n\n{_LINE_MATERIAL_TIP}.'),
    'hz': ('Peak in-plane electric field along the line at the beam centre, sent to each side of it. Fields scale '
           f'linearly with it; 1 is typical.\n\n{_LINE_MATERIAL_TIP}.'),
}
_SHEET_FIELDS = {'ez': 'E_z', 'hz': 'tangential E (E_x for a horizontal line, E_y for a vertical one)'}
_FACE_MEDIUM_HELP = ('Its medium is the face mean of the line cell and the cell past its hi face, so on an interface '
                     'sqrt(mean eps) is not the mean index (Si / air: ~14% off).')
_SHEET_CALIBRATIONS = {   # (solver, polarisation) -> how the sheet amplitude is calibrated
    ('fdtd', 'ez'): 'calibrated with |eta| of the line cells at the centre frequency (sigma_e, dispersion included), '
                    'so other frequencies of a pulse in a dispersive medium deviate',
    ('fdtd', 'hz'): 'calibrated with |eta| of the line faces at the centre frequency (sigma_e, dispersion included), '
                    'so other frequencies of a pulse in a dispersive medium deviate',
    ('fdfd', 'ez'): 'calibrated with the complex eps_r (sigma_e, dispersion) and mu of the line cells at the solved '
                    'wavelength: exact in any homogeneous medium',
    ('fdfd', 'hz'): 'calibrated with the complex face permittivity (sigma_e, dispersion) and mu of the line cells at '
                    'the solved wavelength: exact in any homogeneous medium',
}


def sheet_amplitude_param(polarization, solver, beam):
    """'amplitude' Param of a line_source (beam False) or gaussian_beam (beam True) of em_<solver>_<polarization>
    (solver 'fdtd' | 'fdfd'): the sheet field radiated to each side, its calibration and drift."""
    field = _SHEET_FIELDS[polarization]
    calibration = _SHEET_CALIBRATIONS[solver, polarization]
    medium_help = f'{LOCAL_MEDIUM_HELP} {_FACE_MEDIUM_HELP}' if polarization == 'hz' else LOCAL_MEDIUM_HELP
    if beam:
        radiated = f'Peak {field} at the beam centre on the waist line, radiated to each side in the local medium'
    else:
        plane_wave = 'a cw plane wave' if solver == 'fdtd' else 'a plane wave'
        radiated = (f'{field[0].upper()}{field[1:]} radiated to each side of the line in the local medium '
                    f'({plane_wave} of this amplitude when the line spans a periodic axis)')
    return Param('amplitude', 'float', 1.0, label='Amplitude', unit='V/m',
                 help=f'{radiated}; {calibration}. {medium_help} {SHEET_POWER_DRIFT}',
                 tip=(BEAM_AMPLITUDE_TIPS if beam else LINE_AMPLITUDE_TIPS)[polarization])


MODE_POWER_TIP =('Power carried by the launched mode, per metre of depth out of the plane.\n\n'
                  'Fields grow with its square root, so 1 is the usual choice.')
MODE_DIRECTION_CHOICE_LABELS = (('positive', 'Positive (+x or +y)'), ('negative', 'Negative (-x or -y)'))
PROBE_COMPONENT_CHOICE_LABELS = {   # polarisation -> field probe component drop-down texts
    'ez': (('ez', 'Electric field, out of plane (E_z)'), ('hx', 'Magnetic field along x (H_x)'),
           ('hy', 'Magnetic field along y (H_y)')),
    'hz': (('hz', 'Magnetic field, out of plane (H_z)'), ('ex', 'Electric field along x (E_x)'),
           ('ey', 'Electric field along y (E_y)')),
}
EZ_PROBE_COMPONENT_TIP = ('Field recorded at the point; electric fields in V/m, magnetic fields in A/m.\n\n'
                          '- Electric field, out of plane (E_z): the field this physics is named after.\n'
                          '- Magnetic field along x (H_x): in-plane magnetic field.\n'
                          '- Magnetic field along y (H_y): in-plane magnetic field.')
HZ_PROBE_COMPONENT_TIP = ('Field recorded at the point; magnetic fields in A/m, electric fields in V/m.\n\n'
                          '- Magnetic field, out of plane (H_z): the field this physics is named after.\n'
                          '- Electric field along x (E_x): in-plane electric field.\n'
                          '- Electric field along y (E_y): in-plane electric field.')
_GAUSSIAN_PULSE_TIP_LINE = '- Gaussian pulse: a short burst covering a band of wavelengths, for spectra.'
_CW_TIP_LINE = '- Continuous wave: one wavelength, switched on smoothly and steady after about 15 periods.'
_GAUSSIAN_WAVEFORM_HELP = ('gaussian: sin carrier of f0 = C0 / wavelength under exp(-((t - t0) / tau)^2), tau = 1 / '
                           '(pi bandwidth f0), t0 = 4.5 tau, lasting ~2 t0 (550 nm, bandwidth 0.5: ~10 fs); amplitude '
                           '= envelope peak, the carrier is 0 at t0 (source peak ~0.87 at bandwidth 0.5, ~0.66 at 1).')
_CW_WAVEFORM_HELP = 'cw: sin(2 pi f0 t) ramped in by 1 - exp(-t / (3 T)), T = 1 / f0, steady after ~15 periods.'


def source_params(amplitude_help, amplitude_tip):
    """Waveform, wavelength, bandwidth and amplitude params shared by the field-amplitude sources."""
    return waveform_params() + (
        Param('amplitude', 'float', 1.0, label='Amplitude', unit='V/m', help=amplitude_help, tip=amplitude_tip),)


def waveform_params():
    """Waveform choice, centre / peak vacuum wavelength and relative bandwidth (gaussian only)."""
    return (
        Param('waveform', 'choice', 'gaussian', label='Waveform', choices=('gaussian', 'cw', 'ricker'),
              choice_labels=(('gaussian', 'Gaussian pulse'), ('cw', 'Continuous wave'), ('ricker', 'Ricker wavelet')),
              tip=f'Time shape of the source.\n\n{_GAUSSIAN_PULSE_TIP_LINE}\n{_CW_TIP_LINE}\n'
                  '- Ricker wavelet: a single, very broadband pulse.',
              help=f'{_GAUSSIAN_WAVEFORM_HELP} {_CW_WAVEFORM_HELP} ricker: spectral peak f0, delayed 4 / f0 (3 % of '
                   'the peak at 2.5 f0, 1 % at 2.76 f0).'),
        Param('wavelength', 'float', 550e-9, label='Wavelength', unit='m', min=0.0, min_exclusive=True,
              tip='Vacuum wavelength at the centre of the source spectrum, entered in metres (5.5e-7 for 550 nm).\n\n'
                  'The mesh needs at least 10, better 20, cells per wavelength inside each material.',
              help='lambda0 = C0 / f0 of the carrier (ricker: spectral peak), in m, not nm: typical 400e-9 to '
                   '1600e-9 (validation warns below 1e-9 or above 100 domain diagonals). Mesh: >= 10 (better 20) cells '
                   'per lambda0 / n at the highest source frequency.'),
        Param('bandwidth', 'float', 0.5, label='Relative bandwidth', unit='1', min=0.0, min_exclusive=True,
              visible_if=(('waveform', ('gaussian',)),),
              tip='Spectral width of the pulse as a fraction of the centre frequency: 0.5 at 550 nm covers about 440 '
                  'to 730 nm.\n\n'
                  '0.2 to 1 is typical. A wider band gives a shorter pulse but needs a finer mesh.',
              help='Spectral width / f0: amplitude spectrum exp(-((f - f0) / (bandwidth f0))^2), 1/e at f0 (1 +- '
                   'bandwidth), power FWHM ~1.18 bandwidth f0; the mesh check and auto mesh resolve f0 (1 + '
                   'bandwidth). 0.2-1 typical; wider = shorter pulse, finer mesh.'),
    )


def beam_params():
    """Waist and centre params of a gaussian beam along its line."""
    return (
        Param('waist', 'float', 1e-6, label='Waist radius', unit='m', min=0.0, min_exclusive=True,
              tip='Half-width of the beam at its narrowest point, which lies on the line; there the field falls to '
                  '37 % of its peak.\n\n'
                  '1 to 5 wavelengths is typical. Make the line several waists long so the beam is not cut off.',
              help='1/e half-width of the field profile along the line (waist on the line); typical 1-5 '
                   'wavelengths. Keep the line several waists long (validation warns above 1e-2 of the peak at an end '
                   'inside the domain). On-axis field ~ amplitude (1 + 1/(k waist)^2) for E_z, (1 - 1/(k waist)^2) '
                   'for H_z types, k = 2 pi n / lambda0 (+-2.5% at waist = lambda0 / n).'),
        Param('center', 'float', None, label='Beam centre', unit='m', optional=True,
              tip='Position of the beam axis along the line: x for a horizontal line, y for a vertical one.\n\n'
                  'Leave empty for the middle of the line. It must lie on the line.',
              help='Beam axis along the line (x for a horizontal line, y for a vertical one); empty = midpoint. Off '
                   'the line only the tail launches (validation warns).'),
    )


def spectral_params(n_wavelengths, n_wavelengths_help, n_wavelengths_tip):
    """Monitor wavelengths linspace(wavelength_start, wavelength_stop, n_wavelengths) (1 -> the centre);
    n_wavelengths_help / _tip (the feature's cost and typical count) end the n_wavelengths help / tip."""
    return (
        Param('wavelength_start', 'float', 400e-9, label='Shortest wavelength', unit='m', min=0.0,
              min_exclusive=True,
              tip='Shortest vacuum wavelength the monitor records, entered in metres (4e-7 for 400 nm).\n\n'
                  'Keep the range inside the source spectrum; outside it the results get noisy.',
              help='Vacuum wavelength. Keep the range inside the source spectrum (gaussian: lambda0 / (1 +- '
                   'bandwidth / 2), e.g. 440e-9 to 733e-9 m at 550 nm, bandwidth 0.5), else normalised results get '
                   'noisy; validation warns where every enabled source is below 1e-2 of its peak (gaussian beyond f0 '
                   '(1 +- 2.15 bandwidth), ricker outside 0.06-2.76 f0, cw beyond 1 / duration of f0).'),
        Param('wavelength_stop', 'float', 800e-9, label='Longest wavelength', unit='m', min=0.0,
              min_exclusive=True,
              tip='Longest vacuum wavelength the monitor records, entered in metres (8e-7 for 800 nm).\n\n'
                  "It must be larger than 'Shortest wavelength' unless 'Number of wavelengths' is 1.",
              help='> wavelength_start (equal only with n_wavelengths = 1).'),
        Param('n_wavelengths', 'int', n_wavelengths, label='Number of wavelengths', min=1,
              tip="Number of wavelengths, evenly spaced between 'Shortest wavelength' and 'Longest wavelength'; 1 "
                  f'gives the centre of the range.\n\n{n_wavelengths_tip}',
              help=f'Evenly spaced in wavelength (not frequency); 1 = the range centre. {n_wavelengths_help}'),
    )


N_ANGLES_PARAM = Param('n_angles', 'int', 360, label='Number of angles', min=1,
                       tip='Number of directions, evenly spaced over the full circle counter-clockwise from +x.\n\n'
                           '360 gives 1-degree steps.',
                       help='Far-field angles evenly spaced over 360 degrees counter-clockwise from +x.')


def far_field_params(n_wavelengths_help, n_wavelengths_tip):
    """Far-field spectrum params (21 wavelengths by default) plus the number of angles."""
    return spectral_params(21, n_wavelengths_help, n_wavelengths_tip) + (N_ANGLES_PARAM,)


FLUX_PARAMS = spectral_params(100, '50-200 for a smooth spectrum; the work per time step grows with it.',
                              '50 to 200 gives a smooth spectrum; more wavelengths slow down every time step.')

MODE_NUMBER_HELP = ('Mode rank in descending Re(n_eff) (ranked by Re(k^2) of the transverse eigenvalue, so '
                    'evanescent modes come after every propagating one): 1 = fundamental; both parities count (in a '
                    'symmetric slab mode 1 is even, 2 odd); modes localised in the PML of a line continuing through '
                    'it are not counted. The build fails when the line has fewer modes and warns when the selected '
                    'one is not guided (Re(n_eff) not above the index of a span-end cell at a cpml or metal end) or '
                    'carries no forward power.')


def mode_number_param(selection_help, tip=''):
    """mode_number Param of a mode source / monitor; selection_help follows MODE_NUMBER_HELP; tip = the GUI tip."""
    return Param('mode_number', 'int', 1, label='Mode number', min=1, help=f'{MODE_NUMBER_HELP} {selection_help}',
                 tip=tip)


# first tip paragraph of every mode_number Param: .format(verb='launch' / 'measure')
MODE_NUMBER_TIP_START = ('Which guided mode to {verb}: 1 is the fundamental, most strongly guided mode, 2 the next, '
                         'and so on.')
MODE_SOURCE_NUMBER_PARAM = mode_number_param(
    'The result table lists the first max(mode_number + 2, 4) modes.',
    tip=(MODE_NUMBER_TIP_START.format(verb='launch')
         + '\n\nExtend the line well into the cladding on both sides of the guide.'))
MODE_SOURCE_PARAMS = (
    MODE_SOURCE_NUMBER_PARAM,
    Param('direction', 'choice', 'positive', label='Direction', choices=('positive', 'negative'),
          choice_labels=MODE_DIRECTION_CHOICE_LABELS,
          tip='Direction in which the mode travels away from the line.\n\n'
              '- Positive (+x or +y): toward +x from a vertical line, toward +y from a horizontal one.\n'
              '- Negative (-x or -y): toward -x or -y.\n\n'
              'Practically nothing is launched the other way.',
          help='positive launches toward +x from a vertical line (x = const), +y from a horizontal one; negative '
               'toward -x / -y. The total field starts at the line cells.'),
    Param('waveform', 'choice', 'gaussian', label='Waveform', choices=('gaussian', 'cw'),
          choice_labels=(('gaussian', 'Gaussian pulse'), ('cw', 'Continuous wave')),
          tip=f'Time shape of the source.\n\n{_GAUSSIAN_PULSE_TIP_LINE}\n{_CW_TIP_LINE}',
          help=f'{_GAUSSIAN_WAVEFORM_HELP} {_CW_WAVEFORM_HELP} No ricker: the complex profile needs the carrier '
               'and its cos quadrature partner.'),
    Param('wavelength', 'float', 550e-9, label='Wavelength', unit='m', min=0.0, min_exclusive=True,
          tip='Vacuum wavelength of the source, entered in metres (1.55e-6 for 1550 nm).\n\n'
              'The mode shape is computed at this wavelength only, so the launch is exact there.',
          help='Vacuum wavelength lambda0 = C0 / f0 of the carrier, the only one the mode is solved at (profile, '
               'n_eff, impedance): the launch is exact and one-sided there. Typical 1.31e-6 or 1.55e-6; the mesh '
               'needs >= 10 (better 20) cells per lambda0 / n at the highest source frequency.'),
    Param('bandwidth', 'float', 0.3, label='Relative bandwidth', unit='1', min=0.0, min_exclusive=True,
          visible_if=(('waveform', ('gaussian',)),),
          tip='Spectral width of the pulse as a fraction of the centre frequency.\n\n'
              '0.1 to 0.3 is typical. A wider band leaks more power backwards and into radiation at its edges.',
          help='Spectral width / f0 of the gaussian pulse, amplitude spectrum exp(-((f - f0) / (bandwidth * f0))^2) '
               '(1/e at f0 (1 +- bandwidth); the mesh check and auto mesh resolve f0 (1 + bandwidth)). The mode is '
               'solved at f0 only, so backward leakage and radiation grow toward the band edges as the guide '
               'disperses; 0.1-0.3 typical. Above 0.6 the build warns: the cos quadrature partner (not an exact '
               'Hilbert partner) biases fraction_* / phase_* toward the lower band edge and adds a DC part.'),
    Param('power', 'float', 1.0, label='Mode power', unit='W/m', min=0.0, min_exclusive=True, tip=MODE_POWER_TIP,
          help='Power per unit z length of the launched mode, 1/2 Re integral of (E x H*).n over the line (the 2D '
               'port input power): cw = time average after the ramp, gaussian = cycle average at the envelope peak. '
               'Fields scale with sqrt(power) (1 W/m: peak |E| ~1e4 V/m in a 0.3 um silicon slab).'),
)
MODE_MONITOR_PARAMS = (
    mode_number_param('Picked at the middle monitor wavelength and followed to the others by overlap, so it keeps '
                      'its identity where modes cross in n_eff (the build warns where the overlap stays below 0.9 or '
                      'the mode is no longer guided, e.g. past a cutoff).',
                      tip=(MODE_NUMBER_TIP_START.format(verb='measure')
                           + '\n\nPut the line across a straight part of the guide, extending well into the '
                             'cladding.')),
) + spectral_params(21, 'Each wavelength costs a 1D mode solve at build, two complex spectra per line cell and '
                        'work per step; 11-41 typical.',
                    '11 to 41 is typical; each adds a mode calculation at the start of the run.')

# descriptions of the mode features (definition_fdtd adds the fields and span-end conditions)
MODE_SOURCE_TEXT = ('One-sided total-field / scattered-field line: total field from the line cells downstream, only '
                    'reflections upstream. Exact at the source wavelength; toward the '
                    'band edges of a gaussian pulse some power leaks upstream or into radiation (the mode disperses), '
                    'so keep the bandwidth modest in dispersive guides. Mode monitors normalise by it when it is the '
                    'only enabled mode source of the physics. Its interface face holds scattered field, so a flux or '
                    'mode monitor on the line of a negative source mixes both (validation warns).')
MODE_SOLVE_TEXT = ('The 1D line eigenmodes are FDTD-consistent (Yee dispersion, PML stretch, complex line-cell eps '
                   '/ mu), solved at build and re-solved during the run (following the mode by overlap) whenever the '
                   'line materials drift by > 1e-3 relative (thermo-optic, Pockels, state-dependent eps); a mode '
                   'monitor then decomposes its whole-run spectra with the latest modes (run log note), valid only '
                   'for light passing after the medium settled. Put the line across a straight guide, same cross-section a few '
                   'cells either side, locally uniform mesh (validation refuses a line whose face is on the outer '
                   'grid wall and warns when a wall pins the line cell or its face, when its face lies in a CPML '
                   'layer, or when the normal cell widths change by > 1% around it).')
# polarisation -> (span-end conditions at wall faces, the metal condition of an end inside the domain)
_MODE_END_CONDITIONS = {
    'ez': ('an end on a pec domain edge takes E_z = 0, one on a pmc or symmetric edge dE_z/dn = 0 and one on an '
           'antisymmetric edge E_z odd about the plane', 'E_z = 0 in the next cell'),
    'hz': ('an end on a pec or antisymmetric domain edge takes tangential E = 0 on the inner face of the outermost '
           'cell (dH_z/dn = 0), one on a pmc edge H_z = 0 and one on a symmetric edge H_z odd',
           'E along the propagation direction = 0 on the face beyond the end, so dH_z/dn = 0'),
}
_MODE_FACE_PERMITTIVITY = {'fdtd': 'the permittivity the engine uses', 'fdfd': 'the permittivity of the operator'}


def mode_end_text(polarization, solver):
    """Span-end conditions of a mode_source / mode_monitor line of em_<solver>_<polarization> (mode_ports.PortLine,
    alike for FDTD and FDFD); hz adds the face-permittivity note."""
    walls, metal = _MODE_END_CONDITIONS[polarization]
    text = ('Span ends: an end on a cpml domain edge continues the solve through the PML (open); '
            f'{walls}; an end inside the domain, or a partial span of a periodic axis, is metal ({metal}), so extend '
            'the line well into the cladding (the build warns above 1% of the mode peak at a metal end); a span over '
            'a whole periodic axis is periodic.')
    if polarization == 'hz':
        text += (f' The in-plane E faces use {_MODE_FACE_PERMITTIVITY[solver]} ({FACE_MEAN}), so a guide edge on a '
                 'face line takes the core / cladding mean.')
    return text


MODE_TABLE_ROWS =('one row per mode for the first max(mode_number + 2, 4) modes: mode_number, n_eff, n_eff_imag '
                   '(< 0 = loss, exp(+j omega t)), loss_db_per_cm, n_group, edge_field (largest |field| at the line '
                   'ends / peak; above 1e-2 at a metal end the line cuts the mode), selected (the launched '
                   'mode)')   # mode-source result table rows
MODE_SOURCE_RESULT_TEXT = (f"Result 'table' at the source wavelength, {MODE_TABLE_ROWS}; extras wavelength, power, "
                           'direction, mode_number, tracked_mode_number (rank of the launched mode in the latest '
                           'solve, changed by a re-solve during the run; selected follows it).')
PER_CW_TEXT = ('per_cw values need one waveform shared by every source feature (type, wavelength, bandwidth; '
               'coupling drives not counted); S = its dt-weighted spectrum over the steps run; NaN where |S|^2 < 1e-6 '
               'of its source-wavelength value (cw: or |f - f0| >= 1 / (steps x dt)). They match em_fdfd_* at equal '
               'amplitudes, exactly at the source wavelength only.')
MODE_MONITOR_RESULT_TEXT = ("Result 'xy' versus wavelength: power_positive / power_negative = 2 |a|^2 in a.u. "
                            '(flux_monitor convention, comparable with its power); power_per_cw_positive / _negative '
                            '= |a|^2 / |S|^2 in W/m (cw mode power, as em_fdfd_* power_*); with exactly one enabled '
                            'mode_source in the physics also fraction_positive / _negative = mode power / source '
                            'power (transmission into this mode downstream of the source, reflection upstream; NaN '
                            'as for per_cw) and phase_positive / _negative (rad) = the phase of that S-parameter '
                            'relative to the amplitude the source launches on its own line, not de-embedded (each '
                            'profile phased with its largest sample real and positive, the lowest-coordinate one of '
                            'mirror-equal peaks); extras frequency, wavelength, n_eff, n_eff_imag (per wavelength), '
                            'mode_number, tracked_mode_number (rank of the followed mode at the middle wavelength in '
                            'the latest solve), normalized (fractions present). Run until the pulse has passed every '
                            'monitor; the fractions inherit the source leakage, most accurate near its wavelength. '
                            f'{PER_CW_TEXT}')


# ---- build: domain requirements, create ----
def boundary_config_from_settings(settings_values):
    """BoundaryConfig of the four bc_<face> settings with the pml_* CPML parameters."""
    boundary_config = BoundaryConfig(**{face: settings_values[f'bc_{face}'] for face in FACES})
    boundary_config.cpml_npml = int(settings_values['pml_cells'])
    boundary_config.cpml_order = int(settings_values['pml_order'])
    boundary_config.cpml_sigma_factor = float(settings_values['pml_sigma_factor'])
    boundary_config.cpml_kappa_max = float(settings_values['pml_kappa_max'])
    boundary_config.cpml_alpha_max = float(settings_values['pml_alpha_max'])
    return boundary_config


def domain_requirements(settings_values):
    """BoundaryConfig of the four faces + CPML parameters, and the Courant factor."""
    return DomainRequirements(boundary_config=boundary_config_from_settings(settings_values),
                              courant_factor=float(settings_values['courant_factor']))


def quasi_static_domain_requirements(settings_values):
    """The boundary configuration only (FDFD, em_modes): nothing steps in time, so no Courant factor."""
    return DomainRequirements(boundary_config=boundary_config_from_settings(settings_values))


def steps_in_time(settings_values):
    return True


# ---- solved wavelengths of the quasi-static EM types (FDFD, em_modes): the setting, or a frequency_domain list ----
DEFAULT_WAVELENGTH = 1.55e-6                  # [m] wavelength setting default (no unused-setting info at it)


def _study_wavelengths(spec, parameters, registry):
    """Solved wavelengths [m] of the model's frequency_domain study in solve order; ValueError on bad settings."""
    settings = spec.study.settings if isinstance(spec.study.settings, dict) else {}
    return resolved_wavelengths(resolve_values(registry.study_type(FREQUENCY_DOMAIN_STUDY).params, settings,
                                               parameters))


def first_solved_wavelength(ctx, settings_values):
    """Vacuum wavelength [m] of the first solve: a frequency_domain study's first wavelength, else (also for an empty
    range) the wavelength setting."""
    if ctx.study_type != FREQUENCY_DOMAIN_STUDY:
        return settings_values['wavelength']
    wavelengths = _study_wavelengths(ctx.spec, ctx.parameters, ctx.registry)
    return wavelengths[0] if wavelengths else settings_values['wavelength']


def all_solved_wavelengths(spec, physics_spec, settings_values, parameters, registry):
    """Vacuum wavelengths [m] the physics solves (frequency_domain: the study's; otherwise the wavelength setting);
    None when the study settings do not resolve or give none."""
    if spec.study.type != FREQUENCY_DOMAIN_STUDY:
        return [settings_values['wavelength']]
    try:
        wavelengths = _study_wavelengths(spec, parameters, registry)
    except ValueError:   # reported at ('study',)
        return None
    return wavelengths or None


def shortest_solved_wavelength(spec, physics_spec, settings_values, parameters, registry):
    """PhysicsType.shortest_wavelength: min of all_solved_wavelengths, or None."""
    wavelengths = all_solved_wavelengths(spec, physics_spec, settings_values, parameters, registry)
    return min(wavelengths) if wavelengths else None


def unused_wavelength_issues(vctx, settings_values, path):
    """Info when a frequency_domain study replaces a wavelength setting changed from its default."""
    if vctx.study_type != FREQUENCY_DOMAIN_STUDY or settings_values['wavelength'] == DEFAULT_WAVELENGTH:
        return []
    return [Issue('info', path, f"the {FREQUENCY_DOMAIN_STUDY} study solves its own wavelengths (its wavelengths "
                                f"list, else wavelength_start to wavelength_stop), so the wavelength setting "
                                f"({settings_values['wavelength']:.4g} m) is not used")]


# ---- eigenfrequency search 'targets' / 'band' of an optical physics (resonance_shifts) ----
SEARCH_RANGE_FACTOR = 2.0   # largest ratio of a searched frequency to that of the wavelength setting, or its inverse


def _search_settings(spec, parameters, registry) -> dict:
    """Resolved settings of an eigenfrequency study with search 'targets' / 'band', {} for any other study or search, or
    when they do not resolve (reported at ('study',))."""
    if eigen_search(spec) == 'nearest':
        return {}
    try:
        return resolve_values(registry.study_type(spec.study.type).params, spec.study.settings, parameters)
    except (KeyError, ValueError, TypeError):
        return {}


def search_range_issues(vctx, settings_values, path) -> list:
    """Errors for a searched frequency more than SEARCH_RANGE_FACTOR from that of the wavelength setting, at which the
    operator (mesh, absorbing layers, dispersion) is assembled."""
    study = _search_settings(vctx.spec, vctx.parameters, vctx.registry)
    setting = C0 / float(settings_values['wavelength'])
    searched = (list(study.get('target_frequencies') or ()) if study.get('search') == 'targets' else
                [study['frequency_min'], study['frequency_max']] if study else [])
    if all(setting / SEARCH_RANGE_FACTOR <= f <= setting * SEARCH_RANGE_FACTOR for f in searched):
        return []
    return [Issue('error', path,
                  f"eigenfrequency search '{study['search']}' asks for f = {', '.join(f'{f:.4g}' for f in searched)} "
                  f'Hz, but the wavelength setting ({settings_values["wavelength"]:.4g} m, f = {setting:.4g} Hz) '
                  'decides the mesh, the absorbing layers and the material values: keep every searched frequency '
                  f'within a factor of {SEARCH_RANGE_FACTOR:g} of it (move the wavelength setting, or search in '
                  'several runs)')]


def kept_resonances(context, n_resonances) -> int:
    """Resonance fields an eigen solve keeps (memory estimates): n_resonances, x the targets of search 'targets',
    max_resonances (the upper limit) of search 'band'."""
    study = _search_settings(context.spec, context.parameters, context.registry)
    if study.get('search') == 'targets':
        return int(n_resonances) * max(len(study.get('target_frequencies') or ()), 1)
    return int(study['max_resonances']) if study else int(n_resonances)


def searched_text(context) -> str:
    """What a search about several shifts asks for ('' = the resonances nearest the wavelength setting)."""
    study = _search_settings(context.spec, context.parameters, context.registry)
    if not study:
        return ''
    if study['search'] == 'targets':
        named = ', '.join(f'{f:.5g}' for f in study.get('target_frequencies') or ())
        return f"the {study['n_resonances']} nearest each of f = {named} Hz"
    return f"every resonance from f = {study['frequency_min']:.5g} to {study['frequency_max']:.5g} Hz"


# ---- eigen-solved FDFD physics: an eigenfrequency study or the optical side of an optomechanics study ----
_OPTOMECHANICAL_FEATURE = 'optomechanical_coupling'   # feature of a solid or superfluid film naming its optical physics
BOTH_GRIDS = (TENSOR_MESH, TRIANGLE_MESH)   # PhysicsType / FeatureType.grids of host-solved types also on triangles


def mesh_kind(vctx):
    """Kind of the physics' mesh estimate ('tensor' | 'triangles'), None without one."""
    return None if vctx.mesh is None else vctx.mesh.kind


def eigen_solved(spec, physics_name):
    """True when the model's study eigen-solves this physics: an eigenfrequency study, or an optomechanics /
    quantum_noise study with an enabled optomechanical_coupling naming it, or (quantum_noise) an optical quantum feature
    on it or naming it as partner (definition_quantum.quantum_optical_physics; an FDFD physics nothing names solves
    there as a background one)."""
    if spec.study.type == EIGENFREQUENCY_STUDY:
        return True
    if spec.study.type not in OPTOMECHANICAL_STUDIES:
        return False
    return physics_name in quantum_optical_physics(spec) or any(
        feature.enabled and feature.type == _OPTOMECHANICAL_FEATURE
        and coupled_optical_name(feature) == physics_name
        for physics in spec.physics for feature in physics.features)


# ---- optical physics read by brillouin_scattering (solid_mechanics, frequency_response): scan solves ----
BRILLOUIN_FEATURE = 'brillouin_scattering'   # solid_mechanics feature naming an optical (and a collection) physics
_SCAN_OFFSET_PARAMS = ('scan_offsets_x', 'scan_offsets_y')   # its focus offset lists (positions = their product)


def _brillouin_features(spec):
    """Enabled brillouin_scattering features with dict params of the model's physics, in a frequency_response study
    (the only one that binds them); [] otherwise."""
    if spec.study.type != FREQUENCY_RESPONSE_STUDY:
        return []
    return [feature for physics in spec.physics for feature in physics.features
            if feature.enabled and feature.type == BRILLOUIN_FEATURE and isinstance(feature.params, dict)]


def brillouin_scan_positions(spec, physics_name) -> list:
    """Scan positions per enabled brillouin_scattering feature whose optical_physics is physics_name (raw params:
    the product of the scan_offsets_x / _y lengths, an empty, missing or malformed list counting 1; validate reports
    malformed ones), [] outside a frequency_response study."""
    positions = []
    for feature in _brillouin_features(spec):
        if feature.params.get('optical_physics') != physics_name:
            continue
        count = 1
        for name in _SCAN_OFFSET_PARAMS:
            offsets = feature.params.get(name)
            count *= len(offsets) if isinstance(offsets, (list, tuple)) and offsets else 1
        positions.append(count)
    return positions


def brillouin_scan_solves(spec, physics_name) -> int:
    """Extra driven solves (solve_moved_beam, on the kept factor) the brillouin_scattering features request from this
    optical physics: positions - 1 per feature (the first position is the background solve itself)."""
    return sum(count - 1 for count in brillouin_scan_positions(spec, physics_name))


def brillouin_reads(spec, physics_name) -> int:
    """drive_fields calls the brillouin_scattering features make on this physics: one per scan position where it is
    the optical physics, one per feature where it is only the collection physics (offset 0); 0 = not read."""
    collection_only = sum(1 for feature in _brillouin_features(spec)
                          if feature.params.get('collection_physics') == physics_name
                          and feature.params.get('optical_physics') != physics_name)
    return sum(brillouin_scan_positions(spec, physics_name)) + collection_only


def brillouin_drive_time_items(context, unknowns, nnz, window_cells, field_components, host=False):
    """TimeEstimate of what brillouin_scattering asks of this optical physics besides the scan solves themselves (the
    caller adds brillouin_scan_solves to its role's solves): per scan solve the moved beam's right-hand side (2D FDFD:
    the full-grid rhs, its fixed rows and the line-sized gathers of fdfd_sources.one_sided_tfsf_rhs, no operator
    product; host: 2 operator products of the TFSF rows and numpy passes of a host-solved type), per read position
    the drive fields (field_components window phasors to the host and their permittivities, which the 2D FDFD system
    keeps on the host: a host copy). Empty without a reading feature."""
    spec, name = context.spec, context.name
    positions = brillouin_reads(spec, name)
    if not positions:
        return te.TimeEstimate(())
    scan = float(brillouin_scan_solves(spec, name))
    vector = 16.0 * float(unknowns)
    items = []
    if scan:
        rhs_ops = ((te.HostStream(2.0 * 20.0 * float(nnz) + 10.0 * vector),) if host else
                   (te.Elementwise(vector, 2.0 * vector, launches=40),))
        items.append(te.TimeItem('Brillouin scan right-hand sides (moved focused beam, TFSF rows)', 'solve', scan,
                                 'exact', rhs_ops + (te.PythonCalls(40),),
                                 counter=physics_counter(context, 'extra_solves')))
    window_bytes = 16.0 * float(window_cells) * 2.0 * float(field_components)   # fields + their permittivities
    drive_ops = ((te.HostStream(window_bytes + 4.0 * vector),) if host else
                 (te.Elementwise(4.0 * vector, 2.0 * vector, launches=4), te.Transfer(0.5 * window_bytes),
                  te.HostStream(0.5 * window_bytes)))
    items.append(te.TimeItem('Brillouin drive fields (window phasors to the host)', 'position', float(positions),
                             'exact', drive_ops + (te.PythonCalls(20),)))
    return te.TimeEstimate(tuple(items))


def raw_settings(physics_spec) -> dict:
    """The physics' settings as written (a malformed non-dict, reported by validate, reads as {})."""
    return physics_spec.settings if isinstance(physics_spec.settings, dict) else {}


def auto_mesh_issues(vctx, physics_spec, path, text) -> list:
    """Warning `text` when the physics' mesh is an auto mesh (it sizes cells from the material indices, not from a
    feature value); [] otherwise or for an unknown mesh name (reported at the physics)."""
    try:
        mesh_mode = vctx.spec.mesh_of(physics_spec).mode
    except KeyError:
        return []
    return [Issue('warning', path, text)] if mesh_mode == 'auto' else []


def resolved_solved_wavelengths(vctx, physics_spec, physics_type=None) -> list:
    """Solved wavelengths [m] of a frequency-domain EM physics with its settings resolved ([] when they or the study do
    not resolve); physics_type None = the registered type of the physics."""
    if physics_type is None:
        physics_type = vctx.registry.physics_type(physics_spec.type)
    settings = vctx.values(physics_type.settings, raw_settings(physics_spec))
    if settings is None:
        return []
    return all_solved_wavelengths(vctx.spec, physics_spec, settings, vctx.parameters, vctx.registry) or []


# ---- validation blocks shared by the host-solved types (em_modes, em_fdfd_bor, em_fdfd_conical, em_fdtd_bor) ----
def eigen_only_feature_issues(vctx, physics_spec, feature_spec):
    """Warning on a source / monitor feature where the study eigen-solves the physics (it plays no part there)."""
    if not eigen_solved(vctx.spec, physics_spec.name):
        return []
    return [Issue('warning', feature_path(physics_spec, feature_spec),
                  f'the {vctx.study_type} study solves source-free resonances of this physics: this feature plays no '
                  'part (its result stays empty)')]


def validate_driven_point(vctx, physics_spec, feature_spec, values):
    """Point inside the domain; warning where the study eigen-solves the physics (sources and probes play no part)."""
    return (validate_points_inside(vctx, physics_spec, feature_spec, values)
            + eigen_only_feature_issues(vctx, physics_spec, feature_spec))


# ---- resonance_table options (resonance_extras) ----
Q_LIMIT_HELP = (
    ' q_factor is inf only in a model without any loss mechanism (no absorbing layer, no lossy material). Where the '
    'decay is slower than the solve can resolve, q_factor is a lower bound, shown as > value, and a last column '
    'q_limit gives this limit for every row (rounding of the numbers and residual of the eigenvector, usually 1e13 to '
    '1e15). It says nothing about the errors of the model itself, which no single solve knows: reflection of the '
    'absorbing layer, mesh size, outlines drawn as staircases or polygons. For those compare Q at a finer mesh and a '
    'thicker absorbing layer.')
MIN_Q_FACTOR_PARAM = Param(
    'min_q_factor', 'float', 0.0, label='Minimum quality factor', unit='1', min=0.0,
    help='Resonances that decay with a lower Q are left out, and the search goes on for others in their place: up to '
         'twice it doubles the number of eigenvalues, so it may take a few times as long and two to three times the '
         'memory (`check` states the memory of the widest search, the time estimate holds the first one), '
         "and may still find fewer than n_resonances. Where many are left out, search 'band' of the eigenfrequency "
         'study is faster and finds every resonance of a frequency range: there they only shorten its steps. The notes '
         'of the table name the left out ones; resonance_number '
         'counts the kept ones, as everywhere else (selected resonance, optomechanics, sweeps). 0 keeps all.',
    tip='Leaves out resonances that lose their light quickly, for example 1000 to skip the background modes of the '
        'surroundings, and looks for better ones instead.\n\n0 keeps every resonance.')
MODE_VOLUME_PARAM = Param(
    'mode_volume', 'bool', False, label='Mode volume',
    help='Adds the last column mode_volume [m^3] (2D: mode_area [m^2]) for every resonance: int eps |E|^2 / max(eps '
         '|E|^2) over the model without the absorbing layer, mirror images included (periodic faces: of the drawn '
         'period; a polar sector: of the sector). The same number as a derived value of operation \'mode_volume\' of '
         'eps_r * e_intensity (H_z physics: of eps_xx * (ex_re**2 + ex_im**2) + eps_yy * (ey_re**2 + ey_im**2), '
         'for a turned crystal + 2 * eps_xy * (ex_re * ey_re + ex_im * ey_im)). On '
         'rectangular cells a maximum at a curved outline converges slowly. At a sharp corner of a dielectric or metal '
         'the field in the plane (H_z, axisymmetric and 3D physics; not E_z) has no bound: where the maximum lies '
         'there, the value falls as the mesh or the outline gets finer and means nothing (the table warns on triangle '
         'meshes; elsewhere compare two meshes). Derived values that hold: operation \'mode_volume\' with a point '
         'object (point), which divides by the density there, for an emitter at that place; and w1**2 / w2 of the '
         'integrals w1 of the density and w2 of its square, which corners hardly change (another definition, larger). '
         'The two '
         'partners of a degenerate pair come in any mixture, and a standing wave has up to half the mode volume of a '
         'travelling one. Needs no solve.',
    tip='Lists how tightly each resonance confines the light: the space it fills, as a volume (2D: an area).')
MODE_NUMBERS_PARAM = Param(
    'mode_numbers', 'bool', False, label='Mode numbers of a round device',
    help='Adds the last columns azimuthal_number (waves around the circle, +m and -m together: both partners of a '
         'standing cos / sin pair show the same number), azimuthal_share (its part of int |E_z|^2 (H_z) over the '
         'largest circle about the centre that fits the model; below 0.9 the mode is a mixture, e.g. of a dented rim, '
         'and the table says so) and radial_number (maxima along the radius; empty (nan) for a share below 0.5). '
         'Mirror planes must pass through the centre.',
    tip='For disks and rings: how many waves fit around the device and how many rings of light lie across it.\n\n'
        'The share tells how pure that count is.')
MODE_CENTRE_PARAM = Param(
    'mode_centre', 'ref', None, label='Centre object', ref_kind='geometry', optional=True,
    visible_if=(('mode_numbers', (True,)),),
    help="Object with a centre (circle, ellipse, polar_curve; a point object marks its own place) at the centre of the "
         'mode numbers; empty = the centre shared by all circles, ellipses and r(phi) curves of the model. A '
         'rectangle, polygon, spline or combined object needs a point object.',
    tip='The object that marks the centre of the device. Leave empty when all circles, ellipses and r(phi) curves of '
        'the model share one centre.')
RESONANCE_TABLE_PARAMS = (MIN_Q_FACTOR_PARAM, MODE_VOLUME_PARAM, MODE_NUMBERS_PARAM, MODE_CENTRE_PARAM)


def apply_min_q_factor(solver, values) -> None:
    """The min_q_factor of a resonance_table to its solver."""
    if values.get('min_q_factor'):
        solver.set_min_q_factor(values['min_q_factor'])


def resonance_option_issues(vctx, physics_spec, feature_spec, values) -> list:
    """Errors for a second min_q_factor of a physics (the eigen solve takes one) and for mode_numbers without a usable
    centre."""
    path, issues = feature_path(physics_spec, feature_spec), []
    if values.get('min_q_factor'):
        for other in physics_spec.features:
            if other is feature_spec:
                break
            if (other.enabled and other.type == feature_spec.type
                    and (other.params or {}).get('min_q_factor') not in (None, 0, 0.0)):
                issues.append(Issue('error', path, f"resonance_table '{other.name}' has a min_q_factor too: the eigen "
                                                   'solve takes one per physics, for all its tables (set it on one)'))
                break
    if values.get('mode_numbers') and vctx.domain_size is not None:
        if vctx.spec.domain.coordinates != 'cartesian':
            return issues + [Issue('error', path, 'mode_numbers reads circles on a Cartesian drawing: on a '
                                                  f'{vctx.spec.domain.coordinates} grid switch it off')]
        try:
            window = (0.0, 0.0, *vctx.domain_size[:2])
            largest_circle(mode_centre(vctx.shapes, values.get('mode_centre') or '', window), window,
                           mirror_faces(vctx.spec, physics_spec.name))
        except (KeyError, ValueError) as exc:
            issues.append(Issue('error', path, str(exc)))
    return issues


def apply_resonance_table(ctx, solver, feature_spec, values, selection):
    """ResonanceTable marker of a resonance_table without a region (em_fdfd_bor, em_fdfd_conical)."""
    return ResonanceTable()


def resonance_table_study_issues(vctx, physics_spec, feature_spec, optomechanics=True):
    """Warning on a resonance_table in an optomechanics / quantum_noise study that does not eigen-solve the physics
    (optomechanics: the type may be its optical physics); another study type: FeatureType.result_studies says it."""
    if eigen_solved(vctx.spec, physics_spec.name) or vctx.study_type not in OPTOMECHANICAL_STUDIES:
        return []
    studies = ' or '.join(OPTOMECHANICAL_STUDIES)
    filled_by = f'an {EIGENFREQUENCY_STUDY} study' + (f' or as the optical physics of an {studies} study'
                                                      if optomechanics else '')
    return [Issue('warning', feature_path(physics_spec, feature_spec),
                  f'resonance_table is filled only by {filled_by} (this model runs {vctx.study_type}): its result will '
                  'be missing')]


def scipy_issues(type_name, what, path) -> list:
    """Error when scipy (find_spec only: nothing imported on the GUI thread) is missing for the host solvers `what`."""
    from ...solvers.sparse_direct import scipy_available
    if scipy_available():
        return []
    return [Issue('error', path, f'{type_name} needs scipy ({what}), which is not installed: pip install scipy')]


# the host direct back ends / factorizations as help-text words, built from solvers.host_direct (a value dropped there
# drops from every EM help text)
HOST_DIRECT_NAMES = ' / '.join(HOST_DIRECT_BACK_ENDS)


def host_matrix_back_end_issues(solvers, type_name, path) -> list:
    """Error for a 'linear' node with back_end cusolver_qr on a type that factorises a host matrix."""
    resolved = (solvers or {}).get('linear')
    if resolved is None or resolved.values.get('back_end') != 'cusolver_qr':
        return []
    choices = ', '.join(f"'{name}'" for name in LINEAR_SOLVER_CHOICES if name != 'cusolver_qr')
    return [Issue('error', path, f"linear solver '{resolved.node}': {type_name} factorises a host matrix (SuperLU, "
                                 f'cuDSS, MUMPS or PARDISO): use back_end {choices}, or Automatic')]


def missing_source_issues(vctx, physics_spec, path, source_types, driven_studies) -> list:
    """Warning when a driven study (one of driven_studies) solves a physics without an enabled source feature of
    source_types."""
    if vctx.study_type not in driven_studies or any(feature.enabled and feature.type in source_types
                                                    for feature in physics_spec.features):
        return []
    return [Issue('warning', path, f'a {vctx.study_type} study solves the driven problem, but '
                                   f"'{physics_spec.name}' has no enabled {' or '.join(source_types)}: every field "
                                   f'stays zero (use an {EIGENFREQUENCY_STUDY} study for resonances)')]


def fem_size_issues(vctx, physics_spec, settings_values, path, remedy=None) -> list:
    """The host SuperLU size rule of the estimated FEM unknowns of a triangles mesh (fem_modes.size_issue_for_unknowns;
    none on another eigen factorization; remedy: the closing advice, None = fem_modes' default)."""
    from .fem_modes import DISCRETIZATION_ORDERS, estimated_unknowns, size_issue_for_unknowns
    mesh = vctx.mesh
    unknowns = estimated_unknowns(mesh.n_elements, mesh.n_edges, mesh.n_nodes,
                                  DISCRETIZATION_ORDERS[settings_values['discretization']])
    issue = size_issue_for_unknowns(unknowns, *(() if remedy is None else (remedy,)))
    return [Issue(issue.level, path, f'estimated {issue.message}')
            for issue in superlu_size_issues(vctx, physics_spec, issue, unknowns, path, role='eigen')]


def other_em_physics_labels(vctx, own_type, allowed=()) -> list:
    """"'name' (type)" of every other family-'em' physics of the model whose type is neither own_type nor in allowed."""
    return [f"'{physics.name}' ({physics_type.name})"
            for physics, physics_type in known_physics(vctx.spec, vctx.registry)
            if physics_type.family == EM_FAMILY and physics_type.name != own_type and physics_type.name not in allowed]


# ---- run-time estimates of the host-solved types (em_modes, em_fdfd_bor, em_fdfd_conical) ----
def physics_counter(context, name) -> tuple:
    """summary.json path of the estimated physics' own work counter `name` (its work_counters())."""
    return ('solvers', context.name, 'counters', name)


def resonance_eigenpairs(context, optical=True) -> int:
    """Arnoldi eigenpairs of an eigen-solved FD type: 2 x the wanted resonances (optical: the optomechanics study's
    optical count first) + 10."""
    wanted = (context.count('optical_eigenpairs') if optical else 0) or context.count('eigenpairs', 1) or 1
    return 2 * int(wanted) + 10


def over_shifts(context, estimate):
    """The items of one resonance search times the shifts of the eigenfrequency search 'targets' / 'band' (a band: a
    guess, _band_shifts)."""
    if context.count('optical_eigenpairs'):         # an optomechanical study: the search setting is of the vibrations
        return estimate
    band = bool(context.count('eigen_band'))
    shifts = _band_shifts(context) if band else float(context.count('eigen_shifts', 1) or 1)
    if shifts == 1.0 and not band:
        return estimate
    kind = {'count_kind': 'guess'} if band else {}
    return replace(estimate, items=tuple(
        replace(item, count=item.count * shifts, limit=None if item.limit is None else item.limit * shifts, **kind)
        for item in estimate.items))


def _band_shifts(context) -> float:
    """Guessed shifts of a band search (fem.resonance_search._cover_band): the modes of the window filled with its mean
    index in the band (window_modes; an open window's fast decaying ones use up eigenpairs too) over the eigenpairs of
    a shift, the first in the middle, the next ones overlapping by half of 1 - WINDOW_STEP."""
    from ...fem.resonance_search import WINDOW_STEP, band_shift_budget
    study, mesh = context.study.values, context.mesh
    settings_values = resolve_values(context.registry.physics_type(context.physics_spec.type).settings,
                                     context.physics_spec.settings, context.parameters)
    if not 0.0 < float(study['frequency_min']) < float(study['frequency_max']):   # reported by validate
        return float(context.count('eigen_shifts'))
    longest, shortest = C0 / float(study['frequency_min']), C0 / float(study['frequency_max'])
    power = len(window_lengths(mesh))
    index = context.mean_index_power(math.sqrt(longest * shortest), power) ** (1.0 / power)
    modes = (window_modes(settings_values, mesh, shortest / index)
             - window_modes(settings_values, mesh, longest / index))
    per_shift = float(resonance_eigenpairs(context, optical=False))
    sides = math.ceil(max(modes / per_shift - 1.0, 0.0) / (1.0 + WINDOW_STEP))
    return min(1.0 + 2.0 * sides, float(band_shift_budget(study['n_resonances'], study['max_resonances'])))


def cayley_search_time(context, search, eigenpairs, modes_below):
    """search(eigenpairs) near one target with its second search (with_low_search), or once per shift (over_shifts)."""
    if eigen_search(context.spec) == 'nearest':
        return with_low_search(search, eigenpairs, modes_below)
    return over_shifts(context, search(eigenpairs))


def with_low_search(search, eigenpairs, modes_below, searches=1.0, limit_searches=None):
    """search(eigenpairs) (TimeEstimate of a squared-Cayley solve_resonances for 2 n + 10 eigenpairs) + the items of
    its second search below the target (eigenfrequency header "Completeness"), which only the run decides on: a guess
    of 1 in GUESS_RANGE, at most once per search (`searches` as search prices them; limit_searches: the most of them).
    No such items when a closed model has so many modes below the target (modes_below, a vacuum estimate; 0 = unknown,
    or an open model: its false modes use up the pairs) that the first search holds every nearer one: by the mode
    density that takes ~0.35 n + 1 of them in 3D and ~0.48 n + 1 in a cross-section; n + 2 leaves a margin. The
    counters of the eigen role add up over both searches: then no item is compared with them, only the seconds."""
    first = search(eigenpairs)
    if modes_below >= (eigenpairs - 10) // 2 + 2:
        return first
    scale = 1.0 if limit_searches is None else float(limit_searches) / float(searches)
    second = tuple(replace(item, label=item.label + LOW_SEARCH_SUFFIX, count=item.count / te.GUESS_RANGE,
                           count_kind='guess', limit=scale * float(item.count if item.limit is None else item.limit),
                           counter=()) for item in search(LOW_SEARCH_PAIRS).items)
    return replace(first, items=tuple(replace(item, counter=()) if item.role == 'eigen' or item.unit == 'factorisation'
                                      else item for item in first.items) + second)


def window_lengths(mesh) -> tuple:
    """Side lengths [m] of a MeshEstimate: the window of a tensor one, the meshed extent of a triangle / tetrahedron
    one."""
    if mesh.kind == TENSOR_MESH:
        edges = [mesh.window_edges(axis) for axis in ('x', 'y', 'z')[:3 if mesh.nz > 1 else 2]]
        return tuple(float(axis[-1] - axis[0]) for axis in edges)
    return tuple(float(high - low) for low, high in zip(mesh.extent[::2], mesh.extent[1::2]))


def has_absorber(settings_values) -> bool:
    """Whether a face of the window has absorbing layers."""
    return any(name.startswith('bc_') and value == 'cpml' for name, value in settings_values.items())


def window_modes(settings_values, mesh, wavelength) -> float:
    """Modes of the empty window below a wavelength (Weyl): 3D 8 pi V / (3 lambda^3); of an azimuthal order m in a
    window of radius a and height h: h (k a - m)^2 / (2 pi a), the listed order that has fewest; a cross-section: area
    (k^2 - k_z^2) / (2 pi), half of it for a 2D model's one polarization."""
    lengths, k = window_lengths(mesh), 2.0 * math.pi / wavelength
    if len(lengths) == 3:
        return 8.0 * math.pi * math.prod(lengths) / (3.0 * wavelength ** 3)
    width, height = lengths
    if 'azimuthal_order' in settings_values:
        order = max(abs(int(m)) for m in settings_values.get('azimuthal_orders') or
                    (settings_values['azimuthal_order'],))
        return height * max(k * width - order, 0.0) ** 2 / (2.0 * math.pi * width)
    domain_map = getattr(mesh, 'domain_map', None)
    if domain_map is not None and domain_map.mapped:   # height: an angle
        width *= domain_map.radius_min + 0.5 * width
    if 'k_z' not in settings_values:
        return width * height * k ** 2 / (4.0 * math.pi)
    return width * height * max(k ** 2 - float(settings_values['k_z']) ** 2, 0.0) / (2.0 * math.pi)


def closed_modes_below(settings_values, mesh) -> float:
    """window_modes at the target wavelength, 0 of an open window (with_low_search)."""
    if has_absorber(settings_values):
        return 0.0
    return window_modes(settings_values, mesh, float(settings_values['wavelength']))


def eigen_backend_kwargs(context) -> dict:
    """solver_work kwargs of the 'eigen' role: {} on a cuDSS factorization (the run backend), else the host SuperLU
    ({'backend': 'cpu'})."""
    return {} if eigen_factorization(context.solvers) in CUDSS_FACTORIZATIONS else {'backend': 'cpu'}


def role_counter(context, role, name) -> tuple:
    """summary.json path of the work counter `name` of the estimated physics' `role` runtime."""
    return ('solvers', context.name, 'roles', role, 'counters', name)


def kept_line_block_factors(context, unknowns, nnz, factors, block_size):
    """'shifted' (line_block) recipe of `factors` kept factors: factorize / factorize_operators run no sweeps of their
    own, the solves on them are the caller's (solvers.line_block.factor_solve_ops each)."""
    estimate = context.solver_work('shifted', unknowns=unknowns, nnz=nnz, value_bytes=16, solves=factors,
                                   block_size=block_size)
    return replace(estimate, items=tuple(item for item in estimate.items if item.unit != 'sweep'))


def scaled_ops(ops, factor):
    """Ops tuple (entries an op or (multiplicity, op)) with every multiplicity times `factor`."""
    return tuple((factor * entry[0], entry[1]) if isinstance(entry, tuple) else (factor, entry) for entry in ops)


def fem_resonance_time_estimate(settings_values, mesh, context, label, bytes_per_entry, calls, eigenpairs, modes_below,
                                n_orders=1.0, basis_per_wanted=0):
    """Eigen-solved FEM type on a triangles mesh (fem_modes unknowns; em_fdfd_bor, em_fdfd_conical): one FEM assembly
    (`label`, bytes_per_entry per stored entry, `calls` Python calls), the resonance filter (A, M, W; a search per
    order) and per order a factorisation and a squared-Cayley eigen-solve of 'eigen' (two solves per application; host
    SuperLU priced at FEM_LU_FILL_FACTOR x the 2D curve, uncalibrated; cuDSS on the profile's 2D cudss curves at the
    same scale), and its second search (with_low_search; modes_below); basis_per_wanted: fem_bor's Arnoldi basis."""
    from .fem_modes import DISCRETIZATION_ORDERS, FEM_ENTRIES_PER_ROW, FEM_LU_FILL_FACTOR, estimated_unknowns
    from .memory_estimates import search_single_basis   # (memory_estimates imports this module)
    order = DISCRETIZATION_ORDERS[settings_values['discretization']]
    unknowns = float(estimated_unknowns(int(mesh.n_elements), int(mesh.n_edges), int(mesh.n_nodes), order))
    nnz = FEM_ENTRIES_PER_ROW[order] * unknowns
    assembly = te.TimeEstimate((te.TimeItem(label, 'assembly', 1.0, 'exact',
                                            (te.HostStream(bytes_per_entry * nnz), te.PythonCalls(calls))),))

    def search(wanted):
        return te.combine((
            te.TimeEstimate((resonance_filter_time_item(context.backend, unknowns, 3.0 * nnz, wanted * n_orders,
                                                        symmetric=True),)),
            context.solver_work(
                'eigen', unknowns=unknowns, nnz=nnz, value_bytes=16, solves=n_orders, factorizations=n_orders, rhs=2,
                eigenpairs=wanted, factor_scale=FEM_LU_FILL_FACTOR, solve_scale=FEM_LU_FILL_FACTOR,
                default_basis=basis_per_wanted * wanted,
                single_basis=search_single_basis(   # squared Cayley (fem_bor / fem_conical): complex128 basis
                    eigen_factorization(context.solvers), unknowns,
                    eigen_factorization(context.solvers) in CUDSS_FACTORIZATIONS, True, spectral_map='squared_cayley'),
                **eigen_backend_kwargs(context))))
    return te.combine((assembly, cayley_search_time(context, search, eigenpairs, modes_below)))


# features whose media read the permittivity / sigma_e arrays as device arrays (C5 media, phase-change writes)
_DEVICE_PERMITTIVITY_FEATURES = frozenset({'nonlinear_medium', 'gain_medium', 'phase_change_medium'})


def fdtd_parked_material_arrays(polarization, spec, registry, physics_spec, parameters) -> tuple:
    """PhysicsType.parked_material_arrays of em_fdtd_<polarization>: the EMPhysics PARKABLE_ARRAYS under the shared
    rule (definition_helpers.parkable_material_arrays over the type's material properties), moved to the host at
    create, before the engine allocates (physics/em sub file "Parked material arrays"); the permittivity arrays and
    sigma_e stay on the device with a nonlinear / gain / phase-change medium (while accumulating, the per-step loss
    reads a device copy of a parked sigma_e on its loss box); so does an array whose state field a material expression
    reads (a dynamic update would upload it per step) or a field_transfer takes."""
    try:
        physics_type = registry.physics_type(physics_spec.type)
        own_properties = {param.name for param in physics_type.material_properties}
        arrays = set(PARKABLE_ARRAYS[polarization])
        if any(feature.enabled and feature.type in _DEVICE_PERMITTIVITY_FEATURES for feature in physics_spec.features):
            arrays -= {*PERMITTIVITY_ARRAYS[polarization], 'sigma_e'}
        arrays -= state_arrays_read(spec, registry, physics_spec.name, arrays)
    except (KeyError, ValueError, TypeError, ExpressionError):   # reported by validate
        return ()
    return parkable_material_arrays(spec, registry, physics_spec, parameters, own_properties, tuple(sorted(arrays)))


def state_arrays_read(spec, registry, physics_name, arrays) -> set:
    """The names of `arrays` whose state field of physics_name a material expression references or an enabled
    field_transfer out of it takes."""
    names = {name: field for name, (physics, field) in state_field_names(spec, registry).items()
             if physics == physics_name and field in arrays}
    read = {field for name, field in names.items()
            if any(_references_any(value, {name}) for material in spec.materials
                   if isinstance(material.properties, dict) for value in material.properties.values())}
    for coupling in spec.couplings:
        if (coupling.enabled and coupling.source == physics_name and coupling.type == 'field_transfer'
                and isinstance(coupling.params, dict) and coupling.params.get('source_field') in arrays):
            read.add(coupling.params['source_field'])
    return read


def create_em_physics(ctx, physics_spec, settings_values, polarization, background_targets):
    """EMPhysics of `polarization` at the 'stepper' solver's precision (single / double) with dispersive poles, the
    dispersive background written into the MaterialGrid arrays background_targets (e.g. ('eps_r',) or ('eps_xx',
    'eps_yy')), absorption tracking and the material arrays it parks on the host (fdtd_parked_material_arrays);
    never finalizes."""
    em = EMPhysics(ctx.domain, polarization, boundary_config=ctx.domain.boundary_config,
                   precision=stepper_precision(ctx.solvers(physics_spec.name)),
                   park_arrays=fdtd_parked_material_arrays(polarization, ctx.spec, ctx.registry, physics_spec,
                                                           ctx.parameters))
    write_dispersive_materials(ctx, physics_spec, em, background_targets)
    if settings_values['track_absorption'] or _q_accum_referenced(ctx.spec, physics_spec.name, ctx.registry):
        em.engine.enable_q_accum = True
    return em


def unabsorbing_materials(ctx) -> tuple:
    """Names of the materials of the model that let light through without absorption: no electric or magnetic
    conductivity and no damped pole; vacuum and air (permittivity 1) left out. A value that depends on a field counts as
    an absorption."""
    def number(value):
        try:
            return float(ctx.eval_scalar(value))
        except (ExpressionError, TypeError, ValueError):
            return math.inf
    names = []
    for region in ctx.material_regions:
        properties = {name: value for name, value in region.properties.items() if value is not None}
        dense = region.dispersion or any(abs(number(value) - 1.0) > 1e-3 for name, value in properties.items()
                                         if name in PERMITTIVITY_PROPERTY_NAMES)
        lossy = (any(number(properties[name]) != 0.0 for name in ('sigma_e', 'sigma_m') if name in properties)
                 or any(number(pole.get('gamma', 0.0)) != 0.0 for pole in region.dispersion))
        if dense and not lossy:
            names.append(region.name)
    return tuple(names)


def write_dispersive_materials(ctx, physics_spec, solver, background_targets):
    """solver.add_dispersive per pole of every non-empty dispersive material region, its background permittivity
    written into the MaterialGrid arrays background_targets, then solver.materials_changed for those arrays. With
    solver_defaults.conformal_boundaries reaching a solver that has conformal_pole_weights (2D FDTD) the poles take
    the cut-cell shares of the region's drawn outline (BuildContext.conformal_locator_of, material_test)."""
    solver.unabsorbing_materials = unabsorbing_materials(ctx)
    material_property_params = ctx.registry.physics_type(physics_spec.type).material_properties
    materials = ctx.domain.materials
    field_names = FIELD_COORDINATE_NAMES.union(ctx.parameters)   # x, y (+ z in 3D; validate rejects z in 2D)
    locator = (ctx.conformal_locator_of(physics_spec.name) if hasattr(solver, 'conformal_pole_weights')
               else None)
    written_arrays = []
    for material_index, region in enumerate(ctx.material_regions):   # spec.materials order (the locator's)
        if not region.dispersion or not bool(region.mask.any()):
            continue
        weights = (None if locator is None
                   else solver.conformal_pole_weights(region.mask, locator.material_test(material_index)))
        pole_options = {} if weights is None else {'weights': weights}
        for array in background_targets:
            background = background_permittivity(region.properties, region.dispersion, material_property_params,
                                                 array)
            # a background that depends on physics fields is written by the builder's dynamic material update
            if referenced_names(background) <= field_names:
                materials.assign(array, region.mask, ctx.eval_field(background, mask=region.mask))
                if array not in written_arrays:
                    written_arrays.append(array)
        for index, pole in enumerate(region.dispersion):
            try:
                dispersive_pole = make_pole(pole, ctx.eval_scalar)
            except ValueError as exc:
                raise ValueError(f"material '{region.name}', dispersion pole {index + 1}: {exc}") from exc
            if isinstance(dispersive_pole, AxisPole) and not component_permittivities(material_property_params):
                raise ValueError(f"material '{region.name}', dispersion pole {index + 1}: "
                                 f'{axis_pole_refusal(physics_spec.type, dispersive_pole.axis)}')
            dispersive_pole = pole_of_arrays(dispersive_pole, background_targets)
            if dispersive_pole is not None:   # None: of a permittivity entry this solver has no field along
                solver.add_dispersive(dispersive_pole, region.mask, **pole_options)
    if written_arrays:
        solver.materials_changed(tuple(written_arrays))


def _q_accum_referenced(spec, physics_name, registry):
    """True when the model reads q_accum of this physics: a material property names it, a derived value names it or
    absorbed_power, an enabled field_transfer reads it, or an enabled coupling type with reads_absorbed_power reads it
    (pole values are parameter-only)."""
    q_accum_names = frozenset(name for name, (physics, field_name) in state_field_names(spec, registry).items()
                              if physics == physics_name and field_name == 'q_accum')
    if not q_accum_names:
        return False
    absorbed_power_names = frozenset(name for name, (physics, field_name) in output_field_names(spec, registry).items()
                                     if physics == physics_name and field_name == 'absorbed_power')
    if any(_references_any(derived.expression, q_accum_names | absorbed_power_names)
           for derived in spec.derived_values):
        return True
    for coupling in spec.couplings:
        if not coupling.enabled or coupling.source != physics_name:
            continue
        if coupling_reads_absorbed_power(registry, coupling):
            return True
        if (coupling.type == 'field_transfer' and isinstance(coupling.params, dict)
                and coupling.params.get('source_field') == 'q_accum'):
            return True
    return any(_references_any(value, q_accum_names) for material in spec.materials
               if isinstance(material.properties, dict) for value in material.properties.values())


def _references_any(value, names):
    """True when an expression value references any of `names` (numbers and malformed values: False)."""
    if not isinstance(value, str):
        return False
    try:
        return not referenced_names(value).isdisjoint(names)
    except ExpressionError:
        return False


def make_pole(pole, evaluate):
    """DrudePole / LorentzPole, an AxisPole of one with an 'axis', from a dispersion dict whose values are passed
    through evaluate(value) -> float."""
    if not isinstance(pole, dict):
        raise ValueError(f'expected a dict, got {type(pole).__name__}')
    model = pole.get('model')
    if not isinstance(model, str) or model not in _POLE_MODELS:
        raise ValueError(f"'model' must be one of {', '.join(_POLE_MODELS)}, got {model!r}")
    pole_class, required, optional = _POLE_MODELS[model]
    missing = [key for key in required if key not in pole]
    unknown = sorted(str(key) for key in pole if key != 'model' and key not in required + optional)
    if missing or unknown:
        raise ValueError(f'{model} pole needs {", ".join(required)} (optional: {", ".join(optional) or "none"}); '
                         f'missing {missing}, unknown {unknown}')
    axis = pole.get('axis')
    if axis is not None and axis not in POLE_AXES:
        raise ValueError(f"{model} axis must be one of {', '.join(POLE_AXES)}, or null for every axis, got {axis!r}")
    numbers = {key: evaluate(pole[key]) for key in required + optional if key in pole and key != 'axis'}
    negative = [key for key, value in numbers.items() if value < 0]
    if negative:
        raise ValueError(f'{model} pole values must be >= 0: {", ".join(negative)}')
    if numbers.get('eps_inf', 1.0) <= 0:
        raise ValueError(f"drude eps_inf must be > 0, got {numbers['eps_inf']:g}")
    built = pole_class(**numbers)
    return built if axis is None else AxisPole(built, axis)


def array_poles(dispersion, array) -> list:
    """The dispersion dicts whose pole acts on permittivity array `array`: those of its axis and those of every axis."""
    return [pole for pole in dispersion if not isinstance(pole, dict)
            or pole.get('axis') in (None, PERMITTIVITY_ARRAY_AXES[array])]


def component_permittivities(material_property_params) -> bool:
    """Whether a type with these material Params reads the permittivity per axis (an AxisPole), not one eps_r alone."""
    return any(param.name in ('eps_xx', 'eps_yy', 'eps_zz') for param in material_property_params)


def axis_pole_refusal(type_name, axis) -> str:
    """Error text of an isotropic solver for a pole with an 'axis'."""
    return (f"the pole acts along {axis} only, but {type_name} solves an isotropic permittivity: remove 'axis', or "
            'give the material the plain index the light sees (eps_r = n^2 at the solved wavelength)')


# ---- per-array permittivity (the builder's ownership rule: a component wins over the isotropic eps_r) ----
def background_permittivity(properties, dispersion, material_property_params, array):
    """Raw background value of permittivity array `array` for a material (properties merged by effective_material_data:
    no None values): the owning property's value (model.schema.array_owner), else the eps_inf of the first Drude pole
    acting on the array, else 1."""
    owner = array_owner(array, material_property_params, properties)
    if owner is not None:
        return properties[owner]
    for pole in array_poles(dispersion, array):
        if isinstance(pole, dict) and pole.get('model') == 'drude':
            return 1.0 if pole.get('eps_inf') is None else pole['eps_inf']
    return 1.0


def _array_permittivity(properties, dispersion, material_property_params, array, parameters):
    """background_permittivity evaluated over the parameters; ExpressionError when not a plain number."""
    return evaluate_scalar(background_permittivity(properties, dispersion, material_property_params, array),
                           parameters)


def _refractive_index(material_spec, parameters, material_property_params_list, wavelength=None):
    """Static index sqrt(eps * mu_r), eps = the largest background + Lorentz delta_eps over the permittivity arrays of
    the given types' material_properties; wavelength [m]: without the poles that resonate above it (far infrared: light
    there never sees their strength); NaN when not a plain number."""
    slowest = 0.0 if wavelength is None else 2.0 * math.pi * C0 / wavelength

    def strength(pole):
        if not isinstance(pole, dict) or pole.get('model') != 'lorentz' or (
                slowest and evaluate_scalar(pole.get('omega_0', math.inf), parameters) < slowest):
            return 0.0
        return evaluate_scalar(pole.get('delta_eps', 0.0), parameters)
    try:
        properties, dispersion = _effective_material(material_spec)
        eps = max(_array_permittivity(properties, dispersion, params, array, parameters)
                  + sum(strength(pole) for pole in array_poles(dispersion, array))
                  for params in material_property_params_list for array in permittivity_arrays(params))
        eps_mu = eps * evaluate_scalar(properties.get('mu_r', 1.0), parameters)
    except ValueError:
        return math.nan
    return math.sqrt(eps_mu) if eps_mu > 0 else math.nan


def _complex_index(material_spec, parameters, material_property_params, wavelengths):
    """Complex index sqrt(eps mu) per vacuum wavelength [m] as the FDFD assembles it (eps = background - j sigma_e /
    (omega eps0) + every pole's chi, on the permittivity array of largest |eps|); NaN when not a plain number."""
    omega = 2.0 * math.pi * C0 / np.asarray(wavelengths, dtype=np.float64)
    try:
        properties, dispersion = _effective_material(material_spec)
        sigma_e, mu_r, sigma_m = (
            evaluate_scalar(default if properties.get(name) is None else properties[name], parameters)
            for name, default in (('sigma_e', 0.0), ('mu_r', 1.0), ('sigma_m', 0.0)))
        poles = [(make_pole(pole, lambda value: evaluate_scalar(value, parameters)),) for pole in dispersion]
        eps_by_array = np.array([
            _array_permittivity(properties, dispersion, material_property_params, array, parameters)
            - 1j * sigma_e / (omega * EPS0)
            + sum((pole.susceptibility(omega) for pole, in poles_along(poles, PERMITTIVITY_ARRAY_AXES[array])),
                  np.zeros(omega.shape, dtype=np.complex128))
            for array in permittivity_arrays(material_property_params)])
        eps = eps_by_array[np.argmax(np.abs(eps_by_array), axis=0), np.arange(omega.size)]
        mu = mu_r - 1j * sigma_m / (omega * MU0)
    except ValueError:
        return np.full(omega.shape, np.nan, dtype=np.complex128)
    return np.sqrt(eps * mu)


# ---- build: feature apply ----
def single_object(selection, feature_spec, kind):
    """Name of the one geometry object of the resolved selection; ValueError otherwise."""
    if len(selection.objects) != 1:
        raise ValueError(f"feature '{feature_spec.name}' needs exactly one {kind} object, "
                         f"got {selection.objects or 'none'}")
    return selection.objects[0]


def line_placement(ctx, selection, feature_spec):
    """(orientation, position across the line, (start, end) along it) of the feature's axis-aligned line."""
    name = single_object(selection, feature_spec, 'line')
    x0, y0, x1, y1 = ctx.line(name)
    orientation = line_orientation({'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1},
                                   ctx.domain.size_x, ctx.domain.size_y)
    if orientation == 'horizontal':
        return orientation, 0.5 * (y0 + y1), (x0, x1)
    if orientation == 'vertical':
        return orientation, 0.5 * (x0 + x1), (y0, y1)
    raise ValueError(f"feature '{feature_spec.name}': line '{name}' must be horizontal or vertical")


def source_time_kwargs(values):
    """Time dependence of a source feature: phase= of an FDFD phasor (Param 'phase'), the FDTD waveform (wavelength,
    bandwidth, waveform), or both for an FDTD port with a launch phase."""
    kwargs = {'phase': values['phase']} if 'phase' in values else {}
    if 'waveform' in values or 'phase' not in values:
        kwargs.update(wavelength=values['wavelength'], bandwidth=values['bandwidth'], waveform=values['waveform'])
    return kwargs


def _monitor_wavelengths(values):
    """numpy wavelengths [m] of a spectral monitor (n_wavelengths == 1 -> the centre of the range)."""
    return wavelength_range(values['wavelength_start'], values['wavelength_stop'], values['n_wavelengths'])


def _monitor_wavelength_kwargs(values):
    """wavelengths= of an FDTD spectral monitor; {} for an FDFD one (no spectral params: the solves set them)."""
    return {'wavelengths': _monitor_wavelengths(values)} if 'wavelength_start' in values else {}


def apply_ez_point_source(ctx, solver, feature_spec, values, selection):
    x, y = ctx.point(single_object(selection, feature_spec, 'point'))
    return solver.add_point_source(x, y, current=values['current'], **source_time_kwargs(values))


def apply_component_point_source(ctx, solver, feature_spec, values, selection):
    """Point source with a current component (BOR, conical, fdtd_bor): phase or waveform by source_time_kwargs."""
    x, y = ctx.point(single_object(selection, feature_spec, 'point'))
    return solver.add_point_source(x, y, component=values['component'], current=values['current'],
                                   **source_time_kwargs(values))


def apply_hz_point_source(ctx, solver, feature_spec, values, selection):
    x, y = ctx.point(single_object(selection, feature_spec, 'point'))
    if values['excitation'] == 'magnetic_current':
        return solver.add_magnetic_line_current(x, y, magnetic_current=values['magnetic_current'],
                                                **source_time_kwargs(values))
    return solver.add_electric_dipole(x, y, dipole_moment=values['dipole_moment'], orientation=values['orientation'],
                                      **source_time_kwargs(values))


def apply_line_source(ctx, solver, feature_spec, values, selection):
    orientation, position, span = line_placement(ctx, selection, feature_spec)
    axis = 'x' if orientation == 'horizontal' else 'y'   # LineSource axis = direction along the line
    return solver.add_line_source(axis, position, amplitude=values['amplitude'], span=span,
                                  **source_time_kwargs(values))


def apply_gaussian_beam(ctx, solver, feature_spec, values, selection):
    orientation, position, span = line_placement(ctx, selection, feature_spec)
    axis = 'x' if orientation == 'horizontal' else 'y'
    center = values['center'] if values['center'] is not None else 0.5 * (span[0] + span[1])
    return solver.add_gaussian_beam(axis, position, values['waist'], center, amplitude=values['amplitude'],
                                    span=span, **source_time_kwargs(values))


def apply_tfsf(ctx, solver, feature_spec, values, selection, **options):
    x0, y0, x1, y1 = ctx.rect(single_object(selection, feature_spec, 'rectangle'))
    return solver.add_tfsf(x0, y0, x1, y1, amplitude=values['amplitude'], **source_time_kwargs(values), **options)


def apply_harmonic_tfsf(ctx, solver, feature_spec, values, selection):
    """apply_tfsf of an FDFD type (validation judged the y cells of an oblique wave on the same mesh)."""
    return apply_tfsf(ctx, solver, feature_spec, values, selection, model_check=reported_elsewhere())


def apply_pec(ctx, solver, feature_spec, values, selection):
    """Cell mask PEC; with a conformal_locator (solver_defaults.conformal_boundaries) also its drawn outline."""
    mask = ctx.domain_mask(selection.entities)
    locator = getattr(solver, 'conformal_locator', None)
    if locator is not None:
        solver.add_conformal_pec_region(mask, locator.inside(selection.entities))
    else:
        solver.add_pec_region(mask)
    return None


def apply_field_probe(ctx, solver, feature_spec, values, selection):
    x, y = ctx.point(single_object(selection, feature_spec, 'point'))
    return solver.add_field_probe(x, y, values['component'])


def apply_flux_monitor(ctx, solver, feature_spec, values, selection):
    axis, position, span = mode_line(ctx, selection, feature_spec)
    return solver.add_flux_monitor(axis, position, span, **_monitor_wavelength_kwargs(values))


def mode_line(ctx, selection, feature_spec):
    """(axis along the line, position across it, (start, end) sorted along it) of a mode feature's line."""
    orientation, position, span = line_placement(ctx, selection, feature_spec)
    return ('x' if orientation == 'horizontal' else 'y'), position, tuple(sorted(span))


def apply_mode_source(ctx, solver, feature_spec, values, selection):
    axis, position, span = mode_line(ctx, selection, feature_spec)
    return solver.add_mode_source(axis, position, span, power=values['power'], mode_number=values['mode_number'],
                                  direction=values['direction'], **source_time_kwargs(values))


def apply_mode_monitor(ctx, solver, feature_spec, values, selection):
    axis, position, span = mode_line(ctx, selection, feature_spec)
    monitor = solver.add_mode_monitor(axis, position, span, mode_number=values['mode_number'],
                                      **_monitor_wavelength_kwargs(values))
    monitor.feature_name = feature_spec.name   # the port a port_sweep looks up
    return monitor


def apply_dft_monitor(ctx, solver, feature_spec, values, selection):
    x0, y0, x1, y1 = ctx.rect(single_object(selection, feature_spec, 'rectangle'))
    return solver.add_dft_monitor(x0, y0, x1, y1, wavelengths=_monitor_wavelengths(values),
                                  downsample=values['downsample'])


def apply_far_field(ctx, solver, feature_spec, values, selection):
    x0, y0, x1, y1 = ctx.rect(single_object(selection, feature_spec, 'rectangle'))
    return solver.add_near_to_far(x0, y0, x1, y1, **_monitor_wavelength_kwargs(values))


# ---- focused beams (em_fdfd_ez / _hz; em_fdfd_bor builds its own on these pieces) ----
FOCUSED_BEAM_FEATURE = 'focused_beam'
FOCUSED_BEAM_LABEL = 'Focused beam'
_FOCUS_PARAMS = ('focus_x', 'focus_y', 'focus_z')   # drawing-frame focus coordinates a focused_beam may declare
FOCUSED_BEAM_SCAN_TEXT = (
    'A brillouin_scattering feature of a solid_mechanics physics (frequency_response study) reads it as its '
    'illumination: each scan position moves the focus analytically (no remeshing, no snapping to cells) and costs one '
    'more solve on the same factor.')
FOCUSED_BEAM_APERTURE_TEXT = ('NA = n sin(theta_max) of the focusing optics, at most the index n of the medium at the '
                              'line (validation error above)')


def focused_beam_power_param(unit, definition_text, tip):
    """'power' Param of a focused beam in `unit` (W/m planar, W axisymmetric): definition_text says how the power is
    measured; the shared clauses follow."""
    return Param('power', 'float', 1.0, label='Beam power', unit=unit, min=0.0, min_exclusive=True,
                 help=f'Time-averaged power of the incident beam toward its direction, in the unfolded structure (a '
                      f'line ending on a mirror plane launches the drawn part of it). {definition_text} Power-defined, '
                      'not current-calibrated: fields scale with sqrt(power), the same power at every solved '
                      'wavelength; a brillouin_scattering drive divides by it, so 1 is usual.',
                 tip=tip)


def apply_focused_beam(ctx, solver, feature_spec, values, selection):
    """solver.add_focused_beam(axis along the line, position across it, (start, end) along it, focus=(the focus_*
    values in x, y, z order), name=feature name, every other value by its Param name) of an FDFD focused_beam (no
    'waveform' Param: phase only); validation judged the cells of the line on the same mesh."""
    axis, position, span = mode_line(ctx, selection, feature_spec)
    beam = {name: value for name, value in values.items() if name not in _FOCUS_PARAMS}
    focus = tuple(float(values[name]) for name in _FOCUS_PARAMS if name in values)
    return solver.add_focused_beam(axis, position, span, focus=focus, name=feature_spec.name,
                                   model_check=reported_elsewhere(), **beam)


# ---- results ----
def object_result(result_function, with_solver=False):
    """Feature result callback returning result_function(feature object[, solver])."""
    def result_callback(session, solver, feature_object, feature_spec, options):
        return result_function(feature_object, solver) if with_solver else result_function(feature_object)
    return result_callback


def probe_result_callback(session, solver, probe, feature_spec, options):
    return probe_result(probe, solver.renderer().field_info(probe.field_component).unit)


def dft_result_callback(session, solver, monitor, feature_spec, options):
    return dft_result(monitor, session.domain, freq_index=options.get('freq_index'), physics=solver)


flux_result_callback = object_result(flux_result, with_solver=True)
mode_source_result_callback = object_result(mode_source_result)
mode_monitor_result_callback = object_result(mode_monitor_result, with_solver=True)


def make_far_field_result_callback(far_field_feature_params, result_function=far_field_result):
    """Far-field result callback resolving n_angles with the feature type's params, then result_function(monitor,
    n_angles=...) (FDFD fdfd_monitors.harmonic_far_field_result); the default 2D FDTD results.far_field_result also
    gets physics=solver (its power_per_cw)."""
    def far_field_result_callback(session, solver, monitor, feature_spec, options):
        n_angles = resolve_values(far_field_feature_params, feature_spec.params, session.parameters)['n_angles']
        if result_function is far_field_result:
            return far_field_result(monitor, n_angles=n_angles, physics=solver)
        return result_function(monitor, n_angles=n_angles)
    return far_field_result_callback


# ---- validation helpers, also of definition_feature_validation (CPU only) ----
def _window_axes(mesh):
    """Per axis (x, y): (full-grid cell widths, full-grid cell edges in the physical frame (same values as
    Domain.cell_edges, so cell lookups match the runtime exactly), first window cell, last window cell)."""
    axes = []
    for widths, edges, lo_face, hi_face in ((mesh.dx_cells, mesh.x_edges, 'x_lo', 'x_hi'),
                                            (mesh.dy_cells, mesh.y_edges, 'y_lo', 'y_hi')):
        widths = np.asarray(widths, dtype=np.float64)
        edges = np.asarray(edges, dtype=np.float64)
        if edges.size != widths.size + 1:
            raise ValueError(f'MeshEstimate edges ({edges.size}) must cover all {widths.size} cells, PML included')
        first = int(mesh.npml_sides[lo_face])
        last = widths.size - int(mesh.npml_sides[hi_face]) - 1
        axes.append((widths, edges, first, last))
    return axes


def _effective_material(material_spec):
    """materials.effective_material_data of a MaterialSpec (as the builder merges it); ValueError when malformed."""
    from ...materials import effective_material_data   # lazy: open_sol.materials imports physics.em
    return effective_material_data(material_spec.library, material_spec.properties, material_spec.dispersion)


def _uses_failed_parameter(pole, parameter_errors):
    """True when a value of the dispersion dict references a parameter that failed to evaluate."""
    if not isinstance(pole, dict):
        return False
    for key, value in pole.items():
        if key in ('model', 'axis'):
            continue
        try:
            if not referenced_names(value).isdisjoint(parameter_errors):
                return True
        except ExpressionError:
            continue
    return False


def _written_permittivity_slots(vctx, coupling_spec, slot_arrays):
    """Permittivity slots of slot_arrays a coupling rewrites on its target (its CouplingType.writes, any kind)."""
    return tuple(slot for slot in coupling_writes(vctx, coupling_spec) if slot in slot_arrays)


# ---- physics validation (feature validation: definition_feature_validation) ----
def _boundary_issues(settings_values, path):
    """Periodic faces paired."""
    issues = []
    for axis in ('x', 'y'):
        lo, hi = settings_values[f'bc_{axis}_lo'], settings_values[f'bc_{axis}_hi']
        if (lo == 'periodic') != (hi == 'periodic'):
            issues.append(Issue('error', path, f'periodic boundaries must be paired: bc_{axis}_lo is {lo}, '
                                               f'bc_{axis}_hi is {hi}'))
    return issues


def _em_physics_types(vctx):
    """(name of the first EM physics, distinct EM PhysicsTypes in spec order); physics of unknown type skipped."""
    first_name, physics_types = None, {}
    for physics, physics_type in known_physics(vctx.spec, vctx.registry):
        if physics_type.family == EM_FAMILY:
            first_name = physics.name if first_name is None else first_name
            physics_types.setdefault(physics_type.name, physics_type)
    return first_name, list(physics_types.values())


def _axis_pole_issues(path, number, axis, em_types, typed) -> list:
    """Issues of a pole of one axis: an error per isotropic type, a warning when a typed one reaches no permittivity
    entry of the present EM types (a library entry holds the poles of every axis for all of them)."""
    readers = [physics_type for physics_type in em_types if physics_type.uses_dispersion]
    issues = [Issue('error', path, f'dispersion pole {number}: {axis_pole_refusal(physics_type.name, axis)}')
              for physics_type in readers if not component_permittivities(physics_type.material_properties)]
    if typed and readers and not issues and not any(
            PERMITTIVITY_ARRAY_AXES[array] == axis for physics_type in readers
            for array in permittivity_arrays(physics_type.material_properties)):
        issues.append(Issue('warning', path, f'dispersion pole {number} acts along {axis} only, where no present EM '
                                             f"physics ({', '.join(item.name for item in readers)}) has an electric "
                                             'field: it is not used'))
    return issues


def _material_issues(vctx, em_types):
    """Model-wide checks over the permittivity arrays of every present EM type: dispersion dicts build valid poles;
    warnings for a Drude material whose permittivity is set and for a user permittivity property no array uses; an
    error for a non-zero gyration_* a present EM type does not declare (model validate skips gyration names like
    permittivity names), in 3D a refusal for a non-zero eps_xy / _xz / _yz likewise; the nk_fit report
    (definition_material_fit)."""
    em_params = [physics_type.material_properties for physics_type in em_types]
    # permittivity properties some present EM type knows (a registered component of an absent type is dropped)
    em_permittivity_names = tuple(name for name in PERMITTIVITY_PROPERTY_NAMES
                                  if any(param.name == name for params in em_params for param in params))
    em_type_names = ', '.join(physics_type.name for physics_type in em_types)
    issues = []
    for material, properties, dispersion in merged_materials(vctx):
        path = ('material', material.name)
        if properties is None:   # unknown library / malformed properties: reported by the generic material checks
            continue
        for index, pole in enumerate(dispersion):
            try:
                built = make_pole(pole, lambda value: evaluate_scalar(value, vctx.parameters))
            except ValueError as exc:
                if not _uses_failed_parameter(pole, vctx.parameter_errors):
                    issues.append(Issue('error', path, f'dispersion pole {index + 1}: {exc}'))
                continue
            if isinstance(built, AxisPole) and material.selection:
                found = _axis_pole_issues(path, index + 1, built.axis, em_types, material.dispersion is not None)
                issues += found
                if any(issue.level == 'error' for issue in found):   # one refusal names the cause, not one per pole
                    break
        if not material.selection:
            continue
        owners = [array_owner(array, params, properties)
                  for params in em_params for array in permittivity_arrays(params)]
        set_owners = list(dict.fromkeys(owner for owner in owners if owner is not None))
        replaced = list(dict.fromkeys(   # owners of an array that a Drude pole acts on
            owner for params in em_params for array in permittivity_arrays(params)
            if (owner := array_owner(array, params, properties)) is not None
            and any(isinstance(pole, dict) and pole.get('model') == 'drude'
                    for pole in array_poles(dispersion, array))))
        if replaced:
            single = len(replaced) == 1
            issues.append(Issue('warning', path, f"{', '.join(replaced)} {'is' if single else 'are'} set, so "
                                                 f"{'it replaces' if single else 'they replace'} the Drude pole's "
                                                 f"eps_inf as the background permittivity"))
        user_properties = material.properties if isinstance(material.properties, dict) else {}
        if (user_properties.get('eps_r') is not None and owners
                and all(owner not in (None, 'eps_r') for owner in owners)):
            components = ', '.join(set_owners)
            issues.append(Issue('warning', path, f'eps_r is not used: every permittivity array of the present EM '
                                                 f'physics is owned by a component ({components}); set '
                                                 f'{components} instead'))
        for name in GYRATION_PROPERTY_NAMES:
            ignoring = [physics_type.name for physics_type, params in zip(em_types, em_params)
                        if not any(param.name == name for param in params)]
            if ignoring and evaluates_to(properties.get(name), vctx.parameters, lambda value: value != 0.0):
                # the readers are the registered types declaring the Param (a new reader needs no edit here)
                readers = [physics_type.name for physics_type in vctx.registry.physics_types()
                           if any(param.name == name for param in physics_type.material_properties)]
                issues.append(Issue('error', path, f"{name} (a magneto-optic, non-reciprocal medium) is not supported "
                                                   f"by {', '.join(ignoring)}: only {', '.join(readers) or 'no type'} "
                                                   'reads it; remove it or use one of those types'))
        for name in OFF_DIAGONAL_PERMITTIVITY_3D if vctx.spec.is_3d else ():   # user-set or from a crystal entry
            ignoring = [physics_type.name for physics_type, params in zip(em_types, em_params)
                        if not any(param.name == name for param in params)]
            if ignoring and evaluates_to(properties.get(name), vctx.parameters, lambda value: value != 0.0):
                issues.append(refusal_issue(
                    vctx.spec, path, f"{name} (a crystal turned against the axes) is not read by "
                                     f"{', '.join(ignoring)}: use em_fdtd_3d, or em_fdfd_3d on a tetrahedra mesh, or "
                                     'turn the crystal so that its axes follow x, y, z',
                    'only the diagonal entries of the permittivity tensor count there: polarisation coupling and '
                    'walk-off are missing, and the index along the turned axes is off'))
        for name, value in user_properties.items():
            if name in PERMITTIVITY_PROPERTY_NAMES and value is not None and name not in em_permittivity_names:
                issues.append(Issue('warning', path, f"{name} is not used by the present EM physics "
                                                     f"({em_type_names}); set one of "
                                                     f"{', '.join(em_permittivity_names)} instead"))
    from .definition_material_fit import nk_fit_issues   # lazy: it imports this module
    return issues + nk_fit_issues(vctx)


def _permittivity_writer_issues(vctx, physics_spec, slot_arrays, material_property_params):
    """Errors when a coupling writing a permittivity slot of this physics collides with a state-dependent property
    that owns the slot's array for a selected material (the builder's ownership rule; several couplings on one slot:
    the writer rule of model.validate)."""
    writers_by_slot = {slot: [] for slot in slot_arrays}
    for coupling in vctx.spec.couplings:
        if coupling.enabled and coupling.target == physics_spec.name:
            for slot in _written_permittivity_slots(vctx, coupling, slot_arrays):
                writers_by_slot[slot].append(coupling.name)
    issues, collisions = [], {}   # (material, property) -> (coupling, slot) of its first collision
    if not any(writers_by_slot.values()):
        return issues
    # library values are floats, so only a spec property can be dynamic (the builder's DynamicMaterialUpdate rule)
    dynamic = {}   # selected material -> {its dynamic property names}
    for material, name in dynamic_material_values(vctx.spec, vctx.registry):
        if material.selection:
            dynamic.setdefault(material.name, (material, set()))[1].add(name)
    merged = {}   # material name -> its effective properties, merged once (not per slot)
    for material_name, (material, _) in dynamic.items():
        try:
            merged[material_name] = _effective_material(material)[0]
        except ValueError:   # unknown library / malformed properties: reported by the generic material checks
            continue
    for slot, writers in writers_by_slot.items():
        if not writers:
            continue
        for material_name, properties in merged.items():
            # only the owner writes the array (a static component beside a state-dependent eps_r is no second writer)
            owner = array_owner(slot_arrays[slot], material_property_params, properties)
            if owner is not None and owner in dynamic[material_name][1]:
                collisions.setdefault((material_name, owner), (writers[0], slot))
    for (material_name, property_name), (writer, slot) in collisions.items():
        issues.append(Issue('error', ('material', material_name),
                            f"{property_name} depends on physics fields or t while coupling '{writer}' rewrites slot "
                            f"'{slot}' of '{physics_spec.name}': two writers of one permittivity; make "
                            f"{property_name} static or disable the coupling"))
    return issues


def _upper_frequency_ratio(values):
    """Highest significant source frequency / carrier frequency: gaussian 1 + bandwidth (1/e amplitude), ricker 2
    (~20 %), cw 1."""
    if values['waveform'] == 'gaussian':
        return 1.0 + values['bandwidth']
    if values['waveform'] == 'ricker':
        return 2.0
    return 1.0


def make_source_shortest_wavelength(feature_types):
    """PhysicsType.shortest_wavelength of an FDTD type: shortest significant vacuum wavelength [m] over the enabled
    features that launch light (port_sweep.drives_pulse), or None; features whose params do not resolve are skipped
    (reported at their own nodes)."""
    def shortest_wavelength(spec, physics_spec, settings_values, parameters, registry):
        shortest = None
        for feature in physics_spec.features:
            if (not feature.enabled or feature.type not in feature_types
                    or not drives_pulse(feature, feature_types[feature.type])):
                continue
            try:
                values = resolve_values(feature_types[feature.type].params, feature.params, parameters)
            except (ValueError, TypeError):   # e.g. params not a dict
                continue
            wavelength = values['wavelength'] / _upper_frequency_ratio(values)
            shortest = wavelength if shortest is None else min(shortest, wavelength)
        return shortest
    return shortest_wavelength


def _resolution_issues(vctx, physics_spec, wavelengths, material_property_params, time_domain):
    """Warnings (material preview x tensor mesh) for < 10 cells per wavelength in a material: FDTD at the shortest
    vacuum wavelength [m] with the static index; FDFD at every solved one with |n(omega)|, plus < 2 cells per skin
    depth. None on a triangles mesh (no cell widths; its element sizes are the user's / the auto size rule's)."""
    wavelengths = np.array([wavelength for wavelength in wavelengths if isinstance(wavelength, (int, float))
                            and math.isfinite(wavelength) and wavelength > 0], dtype=np.float64)
    if not wavelengths.size or vctx.mesh is None or vctx.mesh.kind != TENSOR_MESH:
        return []
    material_map = vctx.material_map()
    if material_map is None:
        return []
    image, names, extent = material_map
    cell_size, along_arc = _preview_cell_sizes(vctx, preview_pixel_centers(extent, image.shape))
    shortest = float(wavelengths.min())
    # per material (0 = vacuum): (shortest wavelength in it, its vacuum wavelength, index) and (skin depth, vacuum
    # wavelength); NaN lengths (unevaluable materials) are never flagged
    medium_wavelengths, skin_depths = [(shortest, shortest, 1.0)], [(math.inf, shortest)]
    for material in vctx.spec.materials:
        if time_domain:
            index = _refractive_index(material, vctx.parameters, (material_property_params,), shortest)
            medium_wavelengths.append((shortest / index, shortest, index))
            continue
        index = _complex_index(material, vctx.parameters, material_property_params, wavelengths)
        with np.errstate(divide='ignore', invalid='ignore'):
            in_medium = wavelengths / np.abs(index)
            depth = wavelengths / (2.0 * math.pi * np.abs(index.imag))
        k = int(np.argmin(np.nan_to_num(in_medium, nan=np.inf)))
        medium_wavelengths.append((float(in_medium[k]), float(wavelengths[k]), float(abs(index[k]))))
        k = int(np.argmin(np.nan_to_num(depth, nan=np.inf)))
        skin_depths.append((float(depth[k]), float(wavelengths[k])))

    def worst_pixel(length_by_material):
        """(cells per length, material index, cell size text) at the pixel with the fewest cells per length."""
        with np.errstate(divide='ignore'):   # size 0: outside a polar sector
            cells_per_length = np.nan_to_num(np.array(length_by_material)[image] / cell_size, nan=np.inf)
        worst = np.unravel_index(int(np.argmin(cells_per_length)), image.shape)
        text = f'{cell_size[worst]:.3g} m'
        if along_arc is not None:
            text += f' along the {"arc" if along_arc[0][worst] else "radius"} at r = {along_arc[1][worst]:.3g} m'
        return float(cells_per_length[worst]), int(image[worst]), text

    def where(material_index):
        return f"material '{names[material_index - 1]}'" if material_index else 'vacuum'

    path = ('physics', physics_spec.name)
    label, index_label = ('shortest source wavelength', 'n') if time_domain else ('solved wavelength', '|n|')
    issues = []
    cells, material_index, cell = worst_pixel([entry[0] for entry in medium_wavelengths])
    if cells < _MIN_CELLS_PER_WAVELENGTH:
        _, vacuum_wavelength, index = medium_wavelengths[material_index]
        issues.append(Issue('warning', path,
                            f'only {cells:.1f} cells per wavelength in {where(material_index)} ({label} '
                            f'{vacuum_wavelength:.4g} m, {index_label} = {index:.3g}, cell {cell}); use at '
                            f'least {_MIN_CELLS_PER_WAVELENGTH:.0f}, about 20 for accurate results'))
    if not time_domain:
        cells, material_index, cell = worst_pixel([entry[0] for entry in skin_depths])
        if cells < _MIN_CELLS_PER_SKIN_DEPTH:
            depth, vacuum_wavelength = skin_depths[material_index]
            issues.append(Issue('warning', path,
                                f'only {cells:.1f} cells per skin depth in {where(material_index)} ({label} '
                                f'{vacuum_wavelength:.4g} m, skin depth lambda0 / (2 pi |Im n|) = {depth:.3g} m, '
                                f'cell {cell}): the field decay, q_abs and reflection phases are under-resolved; '
                                f'use at least {_MIN_CELLS_PER_SKIN_DEPTH:.0f}, about 4 for accurate results'))
    return issues


def _preview_cell_sizes(vctx, pixel_centres):
    """(larger side [m] of the mesh cell at each preview pixel, None) of a Cartesian window; polar / spherical: (the
    larger of dr and r d_angle, 0 outside the sector, (bool: that is the arc, r [m]) per pixel)."""
    window_map = vctx.domain_map
    mapped = window_map is not None and window_map.mapped
    positions = pixel_centres
    if mapped:
        x_pixels, y_pixels = pixel_centres[0][:, None], pixel_centres[1][None, :]
        positions = window_map.to_logical(x_pixels, y_pixels)
    local_widths = []
    for (widths, edges, first, last), coordinates in zip(_window_axes(vctx.mesh), positions):
        local_widths.append(widths[np.clip(np.searchsorted(edges, coordinates, side='right') - 1, first, last)])
    if not mapped:
        return np.maximum(local_widths[0][:, None], local_widths[1][None, :]), None
    radius = positions[0] + window_map.radius_min
    arc = local_widths[1] * radius
    sizes = np.where(window_map.contains(x_pixels, y_pixels), np.maximum(local_widths[0], arc), 0.0)
    return sizes, (arc > local_widths[0], radius)


def _enabled_features(physics_spec, physics_type):
    """(feature spec, its FeatureType) of the enabled features with dict params and a registered type."""
    for feature in physics_spec.features:
        if not feature.enabled or not isinstance(feature.params, dict):
            continue
        try:
            yield feature, physics_type.feature_type(feature.type)
        except KeyError:
            continue


def _source_values(vctx, physics_spec, physics_type):
    """[(feature spec, resolved params)] of the enabled features that launch light (port_sweep.drives_pulse) with a
    resolving 'wavelength' param."""
    sources = []
    for feature, feature_type in _enabled_features(physics_spec, physics_type):
        if not drives_pulse(feature, feature_type):
            continue
        values = vctx.values(feature_type.params, feature.params)
        if values is not None and isinstance(values.get('wavelength'), (int, float)) and values['wavelength'] > 0:
            sources.append((feature, values))
    return sources


def _wavelength_unit_issues(vctx, labelled_wavelengths):
    """Warning per (path, label, wavelength [m]) below 1e-9 m or above 100 domain diagonals: nm or um typed as m."""
    size = vctx.domain_size
    diagonal = math.hypot(*size) if size is not None else None
    if vctx.domain_map is not None and vctx.domain_map.mapped:   # the drawing-plane box (an angle is no length)
        x_min, x_max, y_min, y_max = vctx.domain_map.extent()
        diagonal = math.hypot(x_max - x_min, y_max - y_min)
    issues = []
    for path, label, wavelength in labelled_wavelengths:
        if wavelength < _MIN_PLAUSIBLE_WAVELENGTH:
            problem = f'is below {_MIN_PLAUSIBLE_WAVELENGTH:g} m'
        elif diagonal and wavelength > _MAX_WAVELENGTH_DIAGONALS * diagonal:
            problem = f'is over {_MAX_WAVELENGTH_DIAGONALS:.0f} x the domain diagonal ({diagonal:.4g} m)'
        else:
            continue
        issues.append(Issue('warning', path, f'{label} {wavelength:.4g} m {problem}: lengths are in m (e.g. 1.55e-6 '
                                             f'for 1550 nm), so this is probably a unit slip'))
    return issues


def _pulse_end(values):
    """End 2 t0 [s] of a gaussian / ricker source waveform (as core.sources builds it); None for cw."""
    f0 = C0 / values['wavelength']
    if values['waveform'] == 'gaussian':
        bandwidth = values['bandwidth']   # a bandwidth <= 0 is reported by the generic param check
        return GaussianPulse(f0, bandwidth).duration if isinstance(bandwidth, (int, float)) and bandwidth > 0 else None
    if values['waveform'] == 'ricker':
        return RickerWavelet(f0).duration
    return None


def _duration_issue(vctx, physics_spec, physics_type, sources, material_property_params):
    """Warning when a time_dependent duration ends before the longest pulse (2 t0), plus the transit time
    diagonal * n_max / C0 when a spectral monitor exists; None otherwise."""
    if vctx.study_type != TIME_DEPENDENT_STUDY:
        return None
    duration = study_duration(vctx)
    pulse_ends = [(end, feature.name) for feature, values in sources
                  if (end := _pulse_end(values)) is not None]
    if not isinstance(duration, (int, float)) or not pulse_ends:
        return None
    pulse_end, source_name = max(pulse_ends)
    needed, what = pulse_end, f"the pulse of source '{source_name}' ends (2 t0 = {pulse_end:.4g} s)"
    spectral_monitors = [feature.name for feature, feature_type in _enabled_features(physics_spec, physics_type)
                         if any(param.name == 'wavelength_start' for param in feature_type.params)]
    size = vctx.domain_size
    if size is not None and vctx.size_z is not None:   # em_fdtd_3d: the 3D diagonal
        size = (*size, vctx.size_z)
    if spectral_monitors and size is not None:
        carrier = max((values['wavelength'] for _, values in sources
                       if isinstance(values.get('wavelength'), (int, float)) and values['wavelength'] > 0.0),
                      default=None)
        indices = [_refractive_index(material, vctx.parameters, (material_property_params,), carrier)
                   for material in vctx.spec.materials]
        n_max = max([1.0] + [index for index in indices if not math.isnan(index)])
        transit = math.hypot(*size) * n_max / C0
        needed += transit
        what += (f' and its light crosses the domain (diagonal x n_max {n_max:.3g} / C0 = {transit:.4g} s), so the '
                 f"spectra of {', '.join(spectral_monitors)} are truncated")
    if duration >= needed:
        return None
    return Issue('warning', ('physics', physics_spec.name),
                 f'study duration {duration:.4g} s ends before {what}; use a duration of at least {needed:.3g} s '
                 f'(plus the ring-down of resonances)')


_IN_BAND_LEVEL = 1e-2   # source amplitude spectrum / its peak below which a monitor wavelength is out of band
_GAUSSIAN_BAND_WIDTHS = math.sqrt(math.log(1.0 / _IN_BAND_LEVEL))   # |f - f0| / (bandwidth f0) at that level
_RICKER_BAND = (0.0608, 2.76)   # f / f_peak where (f / f_peak)^2 exp(1 - (f / f_peak)^2) equals that level


def _source_band(values, duration):
    """(f_lo, f_hi) [Hz] where a source's amplitude spectrum is >= _IN_BAND_LEVEL of its peak; cw: f0 +- 1 / duration
    (the DFT resolution; f0 alone without a duration); None when the bandwidth does not resolve."""
    f0 = C0 / values['wavelength']
    if values['waveform'] == 'gaussian':
        bandwidth = values['bandwidth']   # a bandwidth <= 0 is reported by the generic param check
        if not isinstance(bandwidth, (int, float)) or bandwidth <= 0:
            return None
        half_width = _GAUSSIAN_BAND_WIDTHS * bandwidth * f0
    elif values['waveform'] == 'ricker':
        return _RICKER_BAND[0] * f0, _RICKER_BAND[1] * f0
    else:
        half_width = 1.0 / duration if duration is not None else 1e-9 * f0
    return max(0.0, f0 - half_width), f0 + half_width


def _monitor_band_issues(vctx, physics_spec, physics_type, sources):
    """Warning per enabled spectral monitor with wavelengths outside the union of the enabled sources' _source_band:
    the sources put almost no power there (cw: only switch-on leakage), so normalised results there are noise."""
    duration = study_duration(vctx) if vctx.study_type == TIME_DEPENDENT_STUDY else None
    duration = duration if isinstance(duration, (int, float)) and duration > 0 else None
    bands = [(feature, source_values, band) for feature, source_values in sources
             if (band := _source_band(source_values, duration)) is not None]
    if not bands:
        return []
    band_texts = [f"'{feature.name}' ({source_values['waveform']}) {C0 / f_hi:.4g} to "
                  f"{f'{C0 / f_lo:.4g}' if f_lo > 0 else 'inf'} m" for feature, source_values, (f_lo, f_hi) in bands]
    has_cw = any(source_values['waveform'] == 'cw' for _, source_values, _ in bands)
    issues = []
    for feature, feature_type in _enabled_features(physics_spec, physics_type):
        if not any(param.name == 'wavelength_start' for param in feature_type.params):
            continue
        values = vctx.values(feature_type.params, feature.params)
        if values is None or not all(isinstance(values.get(name), (int, float)) and values[name] > 0
                                     for name in ('wavelength_start', 'wavelength_stop', 'n_wavelengths')):
            continue   # reported by the generic param check / wavelength_range_issues
        monitor_frequencies = C0 / _monitor_wavelengths(values)
        in_band = np.zeros(monitor_frequencies.shape, dtype=bool)
        for _, _, (f_lo, f_hi) in bands:
            in_band |= (monitor_frequencies >= f_lo) & (monitor_frequencies <= f_hi)
        if in_band.all():
            continue
        outside_wavelengths = C0 / monitor_frequencies[~in_band]
        cw_note = (' (a cw source drives only its own wavelength, within 1 / duration in frequency; elsewhere its '
                   'spectrum is switch-on leakage)' if has_cw else '')
        issues.append(Issue('warning', feature_path(physics_spec, feature),
                            f'{outside_wavelengths.size} of {monitor_frequencies.size} monitor wavelengths (between '
                            f'{outside_wavelengths.min():.4g} and {outside_wavelengths.max():.4g} m) lie outside the '
                            f'spectrum of the enabled sources (amplitude >= {_IN_BAND_LEVEL:g} of its peak: '
                            f"{'; '.join(band_texts)}){cw_note}, so the sources put almost no power there and "
                            f'normalised results (fractions, phases, flux ratios) there are noise; narrow the monitor '
                            f'range or widen the source band'))
    return issues


# loss per time step sigma_e dt / (eps0 eps_r) below which single precision garbles it: the E update multiplies by 1 -
# loss, and float32 numbers just below 1 are 6e-8 apart
_SINGLE_PRECISION_LOSS = 10 * 2.0 ** -24
_NOTICED_LOSS = 1e-3          # share of the energy lost over the whole run from which a faint sigma_e counts
_LONGEST_RUN = 1e-10          # s, the run length judged without a study duration (a few million steps)


def _faint_loss_issues(vctx, physics_spec, physics_type):
    """Warning naming the materials whose constant sigma_e is too small for the float32 update of a time-stepping type
    (_SINGLE_PRECISION_LOSS) while the run is long enough for it to take _NOTICED_LOSS of the energy; [] at stepper
    precision 'double' or without a time step estimate."""
    dt = getattr(vctx.mesh, 'dt', None)
    duration = study_duration(vctx)
    duration = duration if isinstance(duration, (int, float)) and duration > 0.0 else _LONGEST_RUN
    if not dt or resolved_stepper_precision(vctx.solvers(physics_spec)) == 'double':
        return []
    faint = []
    for material, properties, _ in merged_materials(vctx):
        if properties is None or not material.selection:
            continue
        sigma_e = plain_number(properties.get('sigma_e'), vctx.parameters)
        permittivity = plain_number(properties.get('eps_r'), vctx.parameters) or 1.0
        capacity = EPS0 * abs(permittivity)
        if sigma_e and _NOTICED_LOSS * capacity / duration < sigma_e < _SINGLE_PRECISION_LOSS * capacity / dt:
            faint.append(f"'{material.name}' ({sigma_e:.3g} S/m)")
    if not faint:
        return []
    role = physics_type.solver_roles.get('stepper')
    double = ("set the precision of its stepper solver to 'double', " if role is not None
              and 'double' in role.precisions else '')
    return [Issue('warning', ('physics', physics_spec.name),
                  f"the absorption sigma_e of {', '.join(faint)} is too small for time stepping in single precision: "
                  f'one step of {dt:.2g} s takes away less than {_SINGLE_PRECISION_LOSS:.0e} of the field, which '
                  'rounding changes by tens of per cent or drops: decay, Q and transmission miss this loss (absorbed '
                  'power, taken from sigma_e and the field, does not); '
                  f'{double}use a frequency-domain type, or set sigma_e to 0 where this loss does not matter')]


def make_validate_physics(slot_arrays, time_domain=True, solved_wavelengths=None):
    """validate(vctx, physics_spec, settings_values) of an EM type: periodic pairing, every == 1 (time_domain),
    materials, slot writers, resolution (FDTD: at the shortest_wavelength hook, the auto mesh's; FDFD: at every
    wavelength of the solved_wavelengths hook, same signature, -> list | None), wavelength unit slips, duration vs
    pulse, monitor wavelengths vs source band and an absorption float32 stepping loses (time_domain)."""
    def validate_physics(vctx, physics_spec, settings_values):
        path = ('physics', physics_spec.name)
        issues = _boundary_issues(settings_values, path)
        # a non-integer / < 1 every is reported by the generic check; without time_domain nothing steps in time
        if time_domain and isinstance(physics_spec.every, int) and physics_spec.every > 1:
            issues.append(Issue('error', path, f'EM advances one Courant step per runner tick and must use every = '
                                               f'1, got every = {physics_spec.every}'))
        first_em_name, em_types = _em_physics_types(vctx)
        if first_em_name == physics_spec.name:   # model-wide checks reported once
            issues.extend(_material_issues(vctx, em_types))
        physics_type = vctx.registry.physics_type(physics_spec.type)
        material_property_params = physics_type.material_properties
        issues.extend(_permittivity_writer_issues(vctx, physics_spec, slot_arrays, material_property_params))
        if solved_wavelengths is None:
            shortest = physics_type.shortest_wavelength(vctx.spec, physics_spec, settings_values, vctx.parameters,
                                                        vctx.registry)
            wavelengths = [] if shortest is None else [shortest]
        else:
            wavelengths = solved_wavelengths(vctx.spec, physics_spec, settings_values, vctx.parameters,
                                             vctx.registry) or []
            shortest = min(wavelengths) if wavelengths else None
        wavelength_label = 'shortest source wavelength' if time_domain else 'shortest solved wavelength'
        issues.extend(_resolution_issues(vctx, physics_spec, wavelengths, material_property_params, time_domain))
        if time_domain:
            sources = _source_values(vctx, physics_spec, physics_type)
            issues.extend(_wavelength_unit_issues(vctx, [
                (feature_path(physics_spec, feature), f"source '{feature.name}' wavelength", values['wavelength'])
                for feature, values in sources]))
            duration = _duration_issue(vctx, physics_spec, physics_type, sources, material_property_params)
            if duration is not None:
                issues.append(duration)
            issues.extend(_monitor_band_issues(vctx, physics_spec, physics_type, sources))
            issues.extend(_faint_loss_issues(vctx, physics_spec, physics_type))
        elif isinstance(shortest, (int, float)) and shortest > 0:
            checked = [(path, wavelength_label, shortest)]
            longest = max(wavelengths)
            if longest != shortest and longest >= _MIN_PLAUSIBLE_WAVELENGTH:   # only its diagonal bound is news
                checked.append((path, 'longest solved wavelength', longest))
            issues.extend(_wavelength_unit_issues(vctx, checked))
        return issues
    return validate_physics
