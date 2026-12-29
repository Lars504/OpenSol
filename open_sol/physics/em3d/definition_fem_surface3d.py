"""Model features of em_fdfd_3d on tetrahedra for RF surfaces and networks: 'surface_impedance' (impedance walls on
outer faces or conductor objects), 'sheet_impedance' (resistive / impedance sheets), 'lumped_port' (a gap driven
through Z0 on a lumped-port sheet) and 'touchstone' (the S matrix of every solved frequency as a Touchstone file in
the run directory, with Z / Y): params, applies, results, validation twins and memory estimates; definition_fdfd3d
appends SURFACE_FEATURES."""
import math
from dataclasses import replace

import numpy as np

from ...core.constants import C0, FACES_3D, LUMPED_PORT_SHEET, PEC_SHEET, RESISTIVE_SHEET, TETRAHEDRON_MESH
from ...core.memory_estimate import COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, MemoryEstimate
from ...model.definition_helpers import EXPORT_CLASH_NOTE
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_DOMAIN_STUDY, OPTIMIZATION_STUDY, FeatureType, Issue,
                             Param, feature_path, resolve_values)
from .boundaries3d import AXES, judged_check
from .definition_fem_ports3d import WAVE_PORT, _PARAMS as _WAVE_PORT_PARAMS
from .fem_surface_terms3d import (ACTIVE_SURFACE_CONSEQUENCE, IMPEDANCE_FACE_TYPE, ROUGHNESS_MODELS,
                                  LumpedPort3D, SurfaceImpedance3D,
                                  input_impedance)

SURFACE_IMPEDANCE = 'surface_impedance'
SHEET_IMPEDANCE = 'sheet_impedance'
LUMPED_PORT = 'lumped_port'
_FACE_PORTS = {WAVE_PORT: 'x_lo', 'periodic_port': 'z_hi'}   # ports on an outer face: default of their face
TOUCHSTONE = 'touchstone'
SUPERCONDUCTOR = 'superconductor'
IMPEDANCE_MODELS = ('conductor', 'impedance', SUPERCONDUCTOR)
SHEET_MODELS = ('impedance', SUPERCONDUCTOR)
PORT_DIRECTIONS = ('+x', '-x', '+y', '-y', '+z', '-z')
_CONDUCTOR = (('model', ('conductor',)),)
_FIXED = (('model', ('impedance',)),)
_SUPERCONDUCTOR = (('model', (SUPERCONDUCTOR,)),)
_ROUGH = (('roughness', ('hammerstad', 'groiss')),)
_GRIDS = (TETRAHEDRON_MESH,)
_END_OFFSET = 1e-3          # x the port length: how far beyond a lumped-port end the conductor test point lies
_SHEET_EDGE_RTOL = 1e-9     # x the domain size: a sheet plane this close to a domain face lies on it
_FACE_ENTRIES = 64          # Nedelec degree 2: 8 x 8 face-block entries per triangle (memory estimates)

_LOSS_TEXT = ("Result 'xy' versus wavelength (ascending): loss_<column> [W] = 1/2 Re(1 / Z_s) int |E_t|^2 dS on its "
              "faces for every solved column (the 'sources' column of the volume sources, each port excitation at 1 W "
              'incident: then the absorbed share), surface_impedance_re / _im [ohm]; extras columns, frequency, '
              'wavelength. With lossless volumes sum |S_ij|^2 over i plus the losses of column j is 1 W.')

_FILM_THICKNESS = Param(
    'film_thickness', 'float', 0.0, label='Film thickness', unit='m', min=0.0, visible_if=_SUPERCONDUCTOR,
    tip='Thickness of the superconducting film; 0 means much thicker than the penetration depth.\n\nFilms thinner '
        'than the penetration depth have a larger kinetic inductance.',
    help='d in Z_s; 0: bulk (d >> lambda). The film is not meshed.')
_FILM_PARAMS = (
    Param('london_depth', 'float', None, label='London penetration depth', unit='m', min=0.0, min_exclusive=True,
          visible_if=_SUPERCONDUCTOR,
          tip='How deep a magnetic field reaches into the superconductor.\n\nMeasured film values are usually 50 to '
              '500 nm and grow towards the critical temperature.',
          help='lambda of the film at its temperature (an expression of parameters, e.g. lambda_0 / sqrt(1 - (T / '
               'T_c)**4)); dirty films: lambda^2 = hbar rho_n / (pi mu0 Delta tanh(Delta / 2 k T)).'),
    _FILM_THICKNESS,
    Param('normal_conductivity', 'float', 0.0, label='Normal conductivity', unit='S/m', min=0.0,
          visible_if=_SUPERCONDUCTOR,
          tip='Conductivity of the electrons that are not superconducting; it causes the loss. 0 means no loss.',
          help='sigma_1 of the complex conductivity sigma_1 - j / (omega mu0 lambda^2), the same at every frequency.'),
)

_IMPEDANCE_PARAMS = (
    Param('model', 'choice', 'conductor', label='Surface model', choices=IMPEDANCE_MODELS,
          choice_labels=(('conductor', 'Good conductor (conductivity)'), ('impedance', 'Fixed surface impedance'),
                         (SUPERCONDUCTOR, 'Superconductor (London depth)')),
          tip='A metal described by its conductivity (skin effect), a fixed surface impedance, or a superconductor.',
          help='conductor: Z_s = K (1 + j) sqrt(omega mu0 mu_r / (2 sigma)) (Leontovich, exp(+j omega t); K the '
               'roughness factor); impedance: Z_s = resistance + j reactance, frequency independent; '
               'superconductor: Z_s = j omega mu0 / gamma coth(gamma d), gamma^2 = 1 / lambda^2 + j omega mu0 '
               'sigma_1 (kinetic plus internal magnetic inductance mu0 lambda coth(d / lambda); field on one side).'),
    Param('conductivity', 'float', 5.8e7, label='Conductivity', unit='S/m', min=0.0, min_exclusive=True,
          visible_if=_CONDUCTOR, tip='Electrical conductivity of the metal (copper 5.8e7 S/m).',
          help='Conductor conductivity sigma; valid while the skin depth is small against the conductor and its '
               'curvature radii.'),
    Param('mu_r', 'float', 1.0, label='Relative permeability', unit='1', min=0.0, min_exclusive=True,
          visible_if=_CONDUCTOR, tip='Relative permeability of the metal (1 for copper).',
          help='Relative permeability of the conductor in Z_s.'),
    Param('roughness', 'choice', 'none', label='Surface roughness', choices=ROUGHNESS_MODELS, visible_if=_CONDUCTOR,
          choice_labels=(('none', 'Smooth'), ('hammerstad', 'Hammerstad'), ('groiss', 'Groiss')),
          tip='Raises the loss for a rough metal surface; Hammerstad and Groiss are two common formulas for it.',
          help='Loss factor K: hammerstad 1 + 2/pi atan(1.4 (Delta / delta)^2), groiss 1 + exp(-(delta / (2 '
               'Delta))^1.6) (delta = skin depth, Delta = rms roughness), applied to the whole Z_s.'),
    Param('rms_roughness', 'float', 0.0, label='RMS roughness', unit='m', min=0.0, visible_if=_ROUGH,
          tip='Root-mean-square height of the surface roughness.',
          help='Delta of the roughness model; 0 = smooth.'),
    Param('resistance', 'float', 1.0, label='Surface resistance', unit='ohm', visible_if=_FIXED,
          soft_min=0.0, soft_consequence=ACTIVE_SURFACE_CONSEQUENCE,
          tip='Real part of the surface impedance (ohms per square).',
          help='R_s of Z_s = R_s + j X_s (>= 0: passive; < 0, an active surface, needs model_check).'),
    Param('reactance', 'float', 0.0, label='Surface reactance', unit='ohm', visible_if=_FIXED,
          tip='Imaginary part of the surface impedance; positive is inductive.',
          help='X_s of Z_s = R_s + j X_s (exp(+j omega t): X > 0 inductive).'),
    *_FILM_PARAMS,
)

_SHEET_PARAM = Param('sheet', 'ref', None, label='Sheet', ref_kind='geometry',
                     tip='The sheet object this feature acts on.',
                     help='Name of a sheet geometry object (its sheet_kind must match the feature).')

_SHEET_PARAMS = (
    _SHEET_PARAM,
    Param('model', 'choice', 'impedance', label='Sheet model', choices=SHEET_MODELS,
          choice_labels=(('impedance', 'Fixed sheet impedance'), (SUPERCONDUCTOR, 'Superconducting film')),
          tip='A fixed resistance and reactance, or a superconducting film with its kinetic inductance.',
          help='impedance: Z_s = resistance + j reactance, frequency independent; superconductor: Z_s(omega) of a '
               'film of london_depth, film_thickness and normal_conductivity (field_side).'),
    Param('resistance', 'float', 377.0, label='Sheet resistance', unit='ohm', visible_if=_FIXED,
          soft_min=0.0, soft_consequence=ACTIVE_SURFACE_CONSEQUENCE,
          tip='Resistance of the film in ohms per square.',
          help='R_s of the sheet impedance Z_s = R_s + j X_s [ohm per square]: tangential E = Z_s J_s on the sheet '
               '(>= 0: passive; < 0, an active sheet, needs model_check).'),
    Param('reactance', 'float', 0.0, label='Sheet reactance', unit='ohm', visible_if=_FIXED,
          tip='Reactance of the film in ohms per square; positive is inductive.',
          help='X_s of Z_s (exp(+j omega t)); Z_s must not be 0 (use sheet_kind pec).'),
    _FILM_PARAMS[0],
    replace(_FILM_THICKNESS, default=None, min_exclusive=True, tip='Thickness of the superconducting film.',
            help='d in Z_s. The sheet carries one tangential E for both faces: for d <~ lambda (warned above).'),
    _FILM_PARAMS[2],
    Param('field_side', 'choice', 'both_sides', label='Magnetic field', choices=('both_sides', 'one_side'),
          visible_if=_SUPERCONDUCTOR,
          choice_labels=(('both_sides', 'On both sides'), ('one_side', 'On one side')),
          tip='Where the magnetic field of the film current is: around it, or only on one side (a strip close to its '
              'ground plane). It matters only for films as thick as the penetration depth.',
          help='both_sides: Z_s = j omega mu0 / (2 gamma) coth(gamma d / 2) (equal E on both faces); one_side: j omega '
               'mu0 / gamma coth(gamma d). Both tend to j omega mu0 lambda^2 / d for d << lambda.'),
)

_LUMPED_PARAMS = (
    _SHEET_PARAM,
    Param('direction', 'choice', '+z', label='Port direction', choices=PORT_DIRECTIONS,
          tip='Direction of the port: from the minus terminal to the plus terminal, along one side of the sheet.',
          help='Axis and sense of the port voltage line, in the sheet plane along one side of the rectangle: the '
               'port drives current from the - to the + terminal, V = -int E . dl along it (averaged over the '
               'width), L = the sheet side along it, W the other side.'),
    Param('impedance', 'float', 50.0, label='Port impedance', unit='ohm', min=0.0, min_exclusive=True,
          tip='Reference (source) resistance of the port, usually 50 ohms.',
          help='Re Z0 of the reference impedance (> 0).'),
    Param('reactance', 'float', 0.0, label='Port reactance', unit='ohm',
          tip='Imaginary part of the port reference impedance; usually 0.',
          help='Im Z0 (complex references: power waves of Kurokawa; a Touchstone file needs real ones).'),
)

_TOUCHSTONE_PARAMS = (
    Param('version', 'choice', '2.0', label='Touchstone version', choices=('1.0', '2.0'),
          tip='Touchstone 2.0 stores a reference impedance per port; 1.0 needs one value for all ports.',
          help="1.0: one reference for every port; 2.0: [Reference] per port (needed when they differ)."),
    Param('data_format', 'choice', 'RI', label='Number format', choices=('RI', 'MA', 'DB'),
          choice_labels=(('RI', 'Real / imaginary'), ('MA', 'Magnitude / angle'), ('DB', 'dB / angle')),
          tip='How the complex S parameters are written.', help='RI, MA (angle in deg) or DB (20 log10 |S|).'),
    Param('frequency_unit', 'choice', 'GHz', label='Frequency unit', choices=('Hz', 'kHz', 'MHz', 'GHz'),
          tip='Unit of the frequency column of the file.', help='Frequency unit of the file.'),
    Param('reference_impedance', 'float', 0.0, label='Reference impedance', unit='ohm', min=0.0,
          tip='Renormalise every port to this impedance (for example 50 ohms); 0 keeps the port impedances.',
          help='0: S at the port impedances (lumped ports: their Z0, real; wave ports need a renormalisation: their '
               'impedances change with frequency); > 0: S renormalised to it at every port (power waves).'),
)

_SURFACE_DESCRIPTION = (
    'Leontovich impedance boundary of em_fdfd_3d on a tetrahedra mesh (frequency_domain; an eigenfrequency study '
    'freezes it at the target wavelength: lossy resonances, Q from Im omega; exact for a superconductor without normal '
    'conductivity). Select outer faces (their bc must be '
    'pmc: the condition replaces that natural one) or conductor objects (they become conductors: their elements '
    'drop out like pec_domain and their surface towards the field carries Z_s; a contact with another conductor '
    'stays PEC). B = j omega mu0 / Z_s int W_t . W_t dS. ' + _LOSS_TEXT)
_SHEET_DESCRIPTION = (
    'Resistive / impedance sheet of em_fdfd_3d on a tetrahedra mesh: the faces of a sheet object of sheet_kind '
    'resistive carry the surface current J_s = E_t / Z_s (two-sided, zero thickness; Z_s = R_s + j X_s ohm per '
    'square); B = j omega mu0 / Z_s int W_t . W_t dS on the sheet faces. A full-section sheet across a TEM guide '
    'of wave impedance eta transmits 2 Z_s / (2 Z_s + eta) and reflects -eta / (2 Z_s + eta). ' + _LOSS_TEXT)
_LUMPED_DESCRIPTION = (
    'Lumped port of em_fdfd_3d on a tetrahedra mesh (frequency_domain): a source of available power 1 W behind the '
    'reference impedance Z0 across the gap a rectangular sheet object of sheet_kind lumped_port spans (inside the '
    'model, or on an outer face whose bc is pmc). The sheet has impedance Z0 W / L along the port direction and the '
    'source drives a uniform current; V = -int E . dl (width-averaged), I = (V_src - V) / Z0, power waves of '
    'Kurokawa a = (V + Z0 I) / (2 sqrt(2 Re Z0)), b = (V - Z0* I) / (2 sqrt(2 Re Z0)). Keep the gap small against the '
    "wavelength and its ends on conductors. Result 'xy' versus wavelength (ascending): s_<i>_<j>_abs / _phase [deg] / "
    "_re / _im for this port's rows i of the S matrix over every column j (1-based over the labels of every port "
    'excitation), z_in_re / z_in_im [ohm] (input impedance from S_ii at Z0), voltage_abs [V] / voltage_phase [deg] and '
    'current_abs [A] / current_phase [deg] in its own excitation column; extras labels, rows, frequency, wavelength, '
    'length, width, reference_impedance (re, im).')
_TOUCHSTONE_DESCRIPTION = (
    'Touchstone export of the S matrix of every solved frequency (em_fdfd_3d on tetrahedra, frequency_domain, port '
    "features: lumped_port, wave_port): '<feature>.s<n>p' in the run directory (summary.json files.exports; "
    f'{EXPORT_CLASH_NOTE}), version 1.0 or 2.0, RI / MA / DB, at the port reference impedances (lumped ports: real '
    "Z0) or renormalised to reference_impedance (wave ports need it). Result 'table', one row per frequency "
    '(ascending): frequency [Hz], '
    'S<i>_<j>_re / _im; arrays frequency, s_re / s_im, z_re / z_im [ohm], y_re / y_im [S] (f, n, n) at the written '
    'references, references [ohm], labels; export_file / export_text (the file); the shared S-parameter entries of '
    "core.sparameters (normalization 'power_wave', port_modes, reference_planes, measured_ports, wavelength), read by "
    'api Results.sparameters / network.')


# ---- applies ----
def _apply_surface_impedance(ctx, solver, feature_spec, values, selection):
    """SurfaceImpedance3D on the selected outer faces, or on the selected objects made conductors (add_pec)."""
    impedance = dict(_impedance_options(values), model_check=judged_check(ctx.domain))
    if selection.outer_faces and selection.objects:   # refused by validate
        raise ValueError(f"surface_impedance '{feature_spec.name}': select outer faces or objects, not both")
    if selection.outer_faces:
        term = SurfaceImpedance3D(feature_spec.name, outer_faces=tuple(selection.outer_faces), **impedance)
    else:
        member = None
        for name in selection.objects:
            window, mask = ctx.object_window_mask(name)
            solver.add_pec(window, mask.copy())
            host = np.asarray(_host(mask), dtype=bool)
            member = host.copy() if member is None else member | host
        term = SurfaceImpedance3D(feature_spec.name, member=member, **impedance)
    solver.add_boundary_term(term)
    solver.add_driven_monitor(term)
    return term


def _host(array):
    from ...core.backend import to_host
    return to_host(array)


def _impedance_options(values) -> dict:
    if values['model'] == 'conductor':
        return {'conductivity': values['conductivity'], 'mu_r': values['mu_r'], 'roughness': values['roughness'],
                'rms_roughness': values['rms_roughness']}
    if values['model'] == SUPERCONDUCTOR:
        return {'superconductor': {'london_depth': values['london_depth'],
                                   'thickness': values['film_thickness'] or math.inf,
                                   'normal_conductivity': values['normal_conductivity'],
                                   'field_side': values.get('field_side', 'one_side')}}
    return {'surface_impedance': complex(values['resistance'], values['reactance'])}


def has_reactive_surface(feature) -> bool:
    """An enabled surface or sheet impedance that may be inductive beyond a metal's skin effect (fixed Z_s or a
    superconductor)."""
    default = {SURFACE_IMPEDANCE: 'conductor', SHEET_IMPEDANCE: 'impedance'}.get(feature.type)
    return bool(default and feature.enabled) and (feature.params or {}).get('model', default) != 'conductor'


def _apply_sheet_impedance(ctx, solver, feature_spec, values, selection):
    term = SurfaceImpedance3D(feature_spec.name, sheet=values['sheet'], **_impedance_options(values))
    solver.add_boundary_term(term)
    solver.add_driven_monitor(term)
    return term


def _apply_lumped_port(ctx, solver, feature_spec, values, selection):
    direction = values['direction']
    port = LumpedPort3D(feature_spec.name, values['sheet'], AXES.index(direction[1]), 1 if direction[0] == '+' else -1,
                        complex(values['impedance'], values['reactance']))
    solver.add_boundary_term(port)
    solver.add_driven_monitor(port)
    return port


def _apply_touchstone(ctx, solver, feature_spec, values, selection):
    return dict(values)   # the result reads solver.scattering_results()


# ---- results ----
def _records_by_wavelength(solver):
    """[(omega, record)] of the solved frequencies, ascending wavelength (descending omega)."""
    return sorted(solver.driven_records.items(), key=lambda item: -item[0])


def _surface_result(term, solver) -> dict:
    """'xy' losses per column and Z_s versus wavelength (_LOSS_TEXT)."""
    omegas = [omega for omega, _ in _records_by_wavelength(solver) if omega in term.losses]
    if not omegas:
        raise ValueError(f"surface term '{term.label}': no driven solve yet (run the frequency_domain study)")
    columns = list(term.losses[omegas[0]])
    series = {f'loss_{column}': np.array([term.losses[omega].get(column, math.nan) for omega in omegas])
              for column in columns}
    units = {name: 'W' for name in series}
    impedance = np.array([term.impedance(omega) for omega in omegas])
    series.update(surface_impedance_re=impedance.real, surface_impedance_im=impedance.imag)
    units.update(surface_impedance_re='ohm', surface_impedance_im='ohm')
    wavelength = 2.0 * math.pi * C0 / np.array(omegas)
    return {'kind': 'xy', 'x': wavelength, 'x_label': 'Wavelength', 'x_unit': 'm', 'y_label': 'Conductor loss',
            'series': series, 'series_units': units, 'frequency': C0 / wavelength, 'wavelength': wavelength.copy(),
            'columns': columns}


def _lumped_port_result(port, solver) -> dict:
    """'xy' S rows, input impedance, port voltage and current versus wavelength (_LUMPED_DESCRIPTION)."""
    items = [(omega, record) for omega, record in _records_by_wavelength(solver) if record['scattering'] is not None]
    if not items:
        raise ValueError(f"lumped port '{port.label}': no driven solve yet (run the frequency_domain study)")
    labels = items[0][1]['scattering'].labels
    if any(record['scattering'].labels != labels for _, record in items):
        raise ValueError('the S-matrix labels changed between frequencies')
    own = port.excitation_labels()[0]
    row = labels.index(own)
    s = np.stack([np.asarray(record['scattering'].s, dtype=np.complex128) for _, record in items])
    series, units = {}, {}
    for column in range(len(labels)):
        values = s[:, row, column]
        name = f's_{row + 1}_{column + 1}'
        series.update({f'{name}_abs': np.abs(values), f'{name}_phase': np.degrees(np.angle(values)),
                       f'{name}_re': values.real.copy(), f'{name}_im': values.imag.copy()})
        units.update({f'{name}_abs': '1', f'{name}_phase': 'deg', f'{name}_re': '1', f'{name}_im': '1'})
    z_in = np.array([input_impedance(value, port.reference) for value in s[:, row, row]])
    voltage = np.array([port.voltages.get(omega, {}).get(own, math.nan) for omega, _ in items])
    current = np.array([port.currents.get(omega, {}).get(own, math.nan) for omega, _ in items])
    series.update(z_in_re=z_in.real, z_in_im=z_in.imag, voltage_abs=np.abs(voltage),
                  voltage_phase=np.degrees(np.angle(voltage)), current_abs=np.abs(current),
                  current_phase=np.degrees(np.angle(current)))
    units.update(z_in_re='ohm', z_in_im='ohm', voltage_abs='V', voltage_phase='deg', current_abs='A',
                 current_phase='deg')
    wavelength = 2.0 * math.pi * C0 / np.array([omega for omega, _ in items])
    return {'kind': 'xy', 'x': wavelength, 'x_label': 'Wavelength', 'x_unit': 'm', 'y_label': 'S parameter',
            'series': series, 'series_units': units, 'frequency': C0 / wavelength, 'wavelength': wavelength.copy(),
            'labels': list(labels), 'rows': [row + 1], 'length': port.length, 'width': port.width,
            'reference_impedance': [port.reference.real, port.reference.imag]}


def touchstone_network(results, reference_impedance=0.0) -> tuple:
    """(frequencies (f,) [Hz], s (f, n, n), references (n,) [ohm], labels) of ScatteringResult3D ascending in
    frequency, renormalised to reference_impedance when > 0 (from the ports' impedances), else at the ports'
    impedances (constant over frequency, real); ValueError when there is none or they cannot be written."""
    from ...core.touchstone import renormalize
    from .fem_driven_terms3d import scattering_arrays
    frequencies, s, labels = scattering_arrays(results)
    impedances = [result.impedances for result in results]
    if any(values is None for values in impedances):
        raise ValueError('the S matrix has no port impedances at some frequency (wave ports need an impedance '
                         'definition; an evanescent mode has none): Touchstone references are undefined')
    impedances = np.stack([np.asarray(values, dtype=np.complex128) for values in impedances])   # (f, n)
    if reference_impedance > 0.0:
        target = np.full(len(labels), float(reference_impedance))
        s = np.stack([renormalize(matrix, row, target) for matrix, row in zip(s, impedances)])
        return frequencies, s, target, labels
    if not np.allclose(impedances, impedances[0], rtol=1e-9, atol=0.0):
        raise ValueError('the port impedances change with frequency (wave ports): set reference_impedance to '
                         'renormalise the Touchstone data')
    return frequencies, s, impedances[0], labels


def _touchstone_result(values, solver, feature_name) -> dict:
    """'table' of S per frequency plus the Touchstone text, Z and Y arrays (_TOUCHSTONE_DESCRIPTION)."""
    from ...core.sparameters import SParameters, label_mode_number, sparameter_result
    from ...core.touchstone import s_to_y, s_to_z
    results = solver.scattering_results()
    if not results:
        raise ValueError(f"touchstone '{feature_name}': no S matrix (run the frequency_domain study with ports)")
    frequencies, s, references, labels = touchstone_network(results, values['reference_impedance'])
    references = np.real(np.asarray(references, dtype=np.complex128))
    network = SParameters(frequencies, s, tuple(labels), tuple(label_mode_number(label) for label in labels),
                          tuple(f'port feature {label.partition(":")[0]}' for label in labels), 'power_wave',
                          references, None,
                          'wave ports: the mode phase at the port plane (fem_ports3d rule); lumped ports: the gap '
                          'voltage', f'em_fdfd_3d {feature_name}')
    z, y = s_to_z(s, references), s_to_y(s, references)
    result = sparameter_result(network, feature_name, version=values['version'], data_format=values['data_format'],
                               frequency_unit=values['frequency_unit'])
    result.update(z_re=z.real.copy(), z_im=z.imag.copy(), y_re=y.real.copy(), y_im=y.imag.copy())
    return result


def _touchstone_callback(session, solver, values, feature_spec, options):
    return _touchstone_result(values, solver, feature_spec.name)


def _surface_callback(session, solver, term, feature_spec, options):
    return _surface_result(term, solver)


def _lumped_callback(session, solver, port, feature_spec, options):
    return _lumped_port_result(port, solver)


# ---- validation ----
def _settings(vctx, physics_spec):
    try:
        return resolve_values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings or {},
                              vctx.parameters)
    except (ValueError, KeyError, TypeError):
        return None


def _study_issues(vctx, path, feature_type, eigen_ok=False):
    study = vctx.spec.study.type
    if study in (FREQUENCY_DOMAIN_STUDY, OPTIMIZATION_STUDY) or (eigen_ok and study == EIGENFREQUENCY_STUDY):
        return []
    return [Issue('warning', path, f"{feature_type} acts only in a {FREQUENCY_DOMAIN_STUDY} or {OPTIMIZATION_STUDY} "
                                   "study"
                                   f"{' (or frozen at the target in an eigenfrequency study)' if eigen_ok else ''}; "
                                   f'the {study} study ignores it')]


def _sheet_shape(vctx, path, values, kind):
    """(shape, issues): the referenced sheet object of sheet_kind `kind`."""
    shape = vctx.shapes.get(values['sheet']) if isinstance(values['sheet'], str) else None
    if shape is None:
        return None, []   # unknown / failed objects: reported by the ref and geometry checks
    if shape.kind != 'sheet':
        return None, [Issue('error', path, f"'{values['sheet']}' is a {shape.kind}; give a sheet object")]
    if shape.values['sheet_kind'] != kind:
        return None, [Issue('error', path, f"sheet '{values['sheet']}' has sheet_kind "
                                           f"{shape.values['sheet_kind']!r}; this feature needs {kind!r}")]
    return shape, []


def _sizes(vctx):
    if vctx.domain_size is None or vctx.size_z is None:
        return None
    return np.array([*vctx.domain_size, vctx.size_z], dtype=np.float64)


def _outer_face_of(shape, sizes):
    """The outer face ('x_lo' ...) a sheet lies on, None inside."""
    if sizes is None:
        return None
    axis = AXES.index(shape.values['normal'])
    position = shape.values['position']
    tolerance = _SHEET_EDGE_RTOL * float(sizes.max())
    if abs(position) <= tolerance:
        return f'{AXES[axis]}_lo'
    if abs(position - sizes[axis]) <= tolerance:
        return f'{AXES[axis]}_hi'
    return None


def _face_type_issues(path, face, settings, what):
    if face is None or settings is None or settings[f'bc_{face}'] == IMPEDANCE_FACE_TYPE:
        return []
    return [Issue('error', path, f"{what} lies on the outer face {face}, which is {settings[f'bc_{face}']}: set "
                                 f'bc_{face} to {IMPEDANCE_FACE_TYPE} (the term replaces that natural condition)')]


def _validate_surface_impedance(vctx, physics_spec, feature_spec, values):
    from ...model.geometry import expand_entities
    path = feature_path(physics_spec, feature_spec)
    issues = _study_issues(vctx, path, feature_spec.type, eigen_ok=True)
    try:
        entities = expand_entities(vctx.spec, feature_spec.selection)
    except (ValueError, KeyError, TypeError):
        return issues
    faces = [name for name in entities if name in FACES_3D]
    objects = [name for name in entities if name not in FACES_3D]
    if faces and objects:
        issues.append(Issue('error', path, 'select outer faces or conductor objects, not both (use two features)'))
    settings = _settings(vctx, physics_spec)
    for face in faces:
        issues += _face_type_issues(path, face, settings, 'the impedance surface')
    for port in physics_spec.features:
        if not port.enabled or port.type not in _FACE_PORTS:
            continue
        port_face = port.params.get('face', _FACE_PORTS[port.type])
        if port_face in faces and port.params.get('location', 'outer_face') == 'outer_face':
            issues.append(Issue('warning', path, f"the impedance surface covers the face {port_face} of {port.type} "
                                                 f"'{port.name}': it lies across the port like a film and "
                                                 'takes power there, so the S-parameters are those of guide and film '
                                                 'together. For walls select the side faces or a conductor object'))
    if objects:
        issues.append(Issue('info', path, f"{', '.join(repr(name) for name in objects)} become conductors: their "
                                          'elements leave the model (as pec_domain) and their surface carries Z_s'))
    if values['model'] == 'impedance' and values['resistance'] == 0.0 and values['reactance'] == 0.0:
        issues.append(Issue('error', path, 'Z_s = 0 is a perfect conductor: use pec_domain or a pec face'))
    return issues


def _validate_sheet_impedance(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = _study_issues(vctx, path, feature_spec.type, eigen_ok=True)
    shape, problems = _sheet_shape(vctx, path, values, RESISTIVE_SHEET)
    issues += problems
    if values['model'] == 'impedance' and values['resistance'] == 0.0 and values['reactance'] == 0.0:
        issues.append(Issue('error', path, 'Z_s = 0 is a perfect conductor: use sheet_kind pec'))
    if values['model'] == SUPERCONDUCTOR and values['film_thickness'] > values['london_depth']:
        issues.append(Issue('warning', path, f"the film ({values['film_thickness']:.4g} m) is thicker than its London "
                                             f"depth ({values['london_depth']:.4g} m): it screens its two faces from "
                                             'each other, but a sheet has one tangential E for both and lets too much '
                                             'through. Draw the film as an object with a surface_impedance instead'))
    if shape is not None:
        issues += _face_type_issues(path, _outer_face_of(shape, _sizes(vctx)), _settings(vctx, physics_spec),
                                    f"sheet '{values['sheet']}'")
    return issues


def _conductor_points(vctx, physics_spec, points, sizes, settings, tolerance) -> np.ndarray:
    """Bool per point (p, 3): inside a pec_domain / surface_impedance object of the physics, on or beyond a pec outer
    face, or within tolerance [m] of a pec sheet's plane inside its outline's box."""
    from ...model.geometry import contains_points_3d, expand_entities
    found = np.zeros(len(points), dtype=bool)
    for feature in physics_spec.features:
        if feature.type not in ('pec_domain', SURFACE_IMPEDANCE) or not feature.enabled:
            continue
        try:
            names = expand_entities(vctx.spec, feature.selection)
        except (ValueError, KeyError, TypeError):
            continue
        for name in names:
            shape = vctx.shapes.get(name)
            if shape is not None and shape.kind not in ('sheet', 'point', 'line'):
                found |= contains_points_3d(name, vctx.shapes, *points.T)
    if sizes is not None and settings is not None:
        for axis in range(3):
            for side, beyond in (('lo', points[:, axis] <= 0.0), ('hi', points[:, axis] >= sizes[axis])):
                if settings[f'bc_{AXES[axis]}_{side}'] == 'pec':
                    found |= beyond
    for shape in vctx.shapes.values():
        if shape.kind != 'sheet' or shape.values['sheet_kind'] != PEC_SHEET:
            continue
        normal = AXES.index(shape.values['normal'])
        first, second = [axis for axis in range(3) if axis != normal]
        polygon = np.asarray(shape.values['polygon'], dtype=np.float64)
        found |= ((np.abs(points[:, normal] - shape.values['position']) <= tolerance)
                  & (points[:, first] >= polygon[:, 0].min()) & (points[:, first] <= polygon[:, 0].max())
                  & (points[:, second] >= polygon[:, 1].min()) & (points[:, second] <= polygon[:, 1].max()))
    return found


def _validate_lumped_port(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = _study_issues(vctx, path, feature_spec.type)
    shape, problems = _sheet_shape(vctx, path, values, LUMPED_PORT_SHEET)
    issues += problems
    if shape is None:
        return issues
    if shape.values['shape'] != 'rectangle':
        issues.append(Issue('error', path, f"sheet '{values['sheet']}' must be a rectangle (shape 'rectangle'): the "
                                           'port voltage is taken along one of its sides'))
        return issues
    axis = AXES.index(values['direction'][1])
    normal = AXES.index(shape.values['normal'])
    if axis == normal:
        issues.append(Issue('error', path, f"the port direction {values['direction']} is normal to sheet "
                                           f"'{values['sheet']}'; give an axis in its plane"))
        return issues
    sizes, settings = _sizes(vctx), _settings(vctx, physics_spec)
    issues += _face_type_issues(path, _outer_face_of(shape, sizes), settings, f"sheet '{values['sheet']}'")
    first, second = [index for index in range(3) if index != normal]   # sheet plane axes in ascending order
    column = 0 if axis == first else 1
    low = np.array([shape.values['x0'], shape.values['y0']])
    high = np.array([shape.values['x1'], shape.values['y1']])
    length = float(high[column] - low[column])
    centre = 0.5 * (low + high)
    ends = []
    for coordinate, sign in ((low[column], -1.0), (high[column], 1.0)):
        point = np.zeros(3)
        point[normal] = shape.values['position']
        point[first], point[second] = centre
        point[axis] = coordinate + sign * _END_OFFSET * length
        ends.append(point)
    touching = _conductor_points(vctx, physics_spec, np.array(ends), sizes, settings, 2.0 * _END_OFFSET * length)
    if not touching.all():
        open_ends = ' and '.join(side for side, ok in zip(('lower', 'upper'), touching) if not ok)
        issues.append(Issue('warning', path, f"the lumped port's {open_ends} end along {AXES[axis]} touches no "
                                             'conductor (pec_domain or surface_impedance object, pec face or pec '
                                             'sheet): a lumped port should span a gap between conductors'))
    return issues


def _validate_touchstone(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = _study_issues(vctx, path, feature_spec.type)
    ports = [feature for feature in physics_spec.features
             if feature.enabled and feature.type in (LUMPED_PORT, WAVE_PORT)]
    if not ports:
        issues.append(Issue('error', path, 'a Touchstone export needs port features (lumped_port, wave_port)'))
        return issues
    for feature in ports:   # twin of touchstone_network's refusal: every column needs a port impedance
        if feature.type != WAVE_PORT:
            continue
        try:
            port_values = resolve_values(_WAVE_PORT_PARAMS, feature.params or {}, vctx.parameters)
        except (ValueError, KeyError, TypeError):   # reported by that feature's own checks
            continue
        if port_values['impedance'] == 'none':
            issues.append(Issue('error', path, f"wave port '{feature.name}' has no impedance definition: Touchstone "
                                               'references need one (power_voltage or power_current with its line)'))
    if values['reference_impedance'] > 0.0:
        return issues
    if any(feature.type == WAVE_PORT for feature in ports):
        issues.append(Issue('error', path, 'wave-port impedances change with frequency: set reference_impedance '
                                           '(the S matrix is renormalised to it for the file)'))
        return issues
    impedances = []
    for feature in ports:
        try:
            port_values = resolve_values(_LUMPED_PARAMS, feature.params or {}, vctx.parameters)
        except (ValueError, KeyError, TypeError):
            continue
        if port_values['reactance'] != 0.0:
            issues.append(Issue('error', path, f"lumped port '{feature.name}' has a complex Z0: Touchstone references "
                                               'are real; set reference_impedance'))
        impedances.append(port_values['impedance'])
    if values['version'] == '1.0' and len(set(impedances)) > 1:
        issues.append(Issue('error', path, 'Touchstone 1.0 has one reference impedance for every port: the lumped '
                                           "ports differ (use version '2.0' or reference_impedance)"))
    return issues


# ---- memory ----
def _surface_memory(values, n_selected_cells, mesh):
    """Host: the face mass T (float64 CSR) and B (complex128 CSR) plus its copy in the summed operator; surface
    triangles ~ 12 n^(2/3) of the selection's bounding-box cells (rough)."""
    if mesh is None or mesh.kind != TETRAHEDRON_MESH:
        return MemoryEstimate.from_items(())
    faces = 12.0 * float(max(n_selected_cells, 1)) ** (2.0 / 3.0)
    entries = int(faces * _FACE_ENTRIES)
    return MemoryEstimate.from_items((), host_items=(
        (f'surface impedance face blocks (~{entries:,} CSR entries: T, B and its copy in the operator)',
         3 * entries * COMPLEX128_CSR_ENTRY_BYTES),))


def _small_memory(values, n_selected_cells, mesh):
    """Host: the port / sheet vectors and face blocks (small next to the volume operator)."""
    if mesh is None or mesh.kind != TETRAHEDRON_MESH:
        return MemoryEstimate.from_items(())
    return MemoryEstimate.from_items((), host_items=(
        ('sheet / port face vectors (one complex128 column of the unknowns)', int(mesh.n_edges) * COMPLEX128_BYTES),))


SURFACE_FEATURES = (
    FeatureType(SURFACE_IMPEDANCE, 'Surface impedance (lossy conductor)', 'boundary_condition', 'boundary',
                params=_IMPEDANCE_PARAMS, result_kind='xy', description=_SURFACE_DESCRIPTION,
                summary='Makes outer faces or the selected objects lossy metal walls (skin-effect surface '
                        'impedance) or superconducting ones and reports the power they absorb.',
                apply=_apply_surface_impedance, result=_surface_callback, validate=_validate_surface_impedance,
                memory_estimate=_surface_memory, grids=_GRIDS),
    FeatureType(SHEET_IMPEDANCE, 'Sheet impedance', 'boundary_condition', None, params=_SHEET_PARAMS,
                result_kind='xy', description=_SHEET_DESCRIPTION,
                summary='Gives a resistive sheet object its sheet resistance and reactance, or those of a '
                        'superconducting film, and reports the power it '
                        'absorbs.',
                apply=_apply_sheet_impedance, result=_surface_callback, validate=_validate_sheet_impedance,
                memory_estimate=_small_memory, grids=_GRIDS),
    FeatureType(LUMPED_PORT, 'Lumped port', 'source', None, params=_LUMPED_PARAMS, result_kind='xy',
                description=_LUMPED_DESCRIPTION,
                summary='A circuit port across a small gap between two conductors: drives it through a reference '
                        'impedance and measures the scattering parameters and the input impedance per frequency.',
                apply=_apply_lumped_port, result=_lumped_callback, validate=_validate_lumped_port,
                memory_estimate=_small_memory, grids=_GRIDS),
    FeatureType(TOUCHSTONE, 'Touchstone export', 'monitor', None, params=_TOUCHSTONE_PARAMS, result_kind='table',
                description=_TOUCHSTONE_DESCRIPTION,
                summary='Writes the scattering parameters of all ports at every frequency to a Touchstone (.sNp) '
                        'file in the run folder.',
                apply=_apply_touchstone, result=_touchstone_callback, validate=_validate_touchstone, grids=_GRIDS),
)
