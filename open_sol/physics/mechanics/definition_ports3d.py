"""Model feature 'waveguide_port' of solid_mechanics_3d on tetrahedra (ports_fem3d.WaveguidePort3D in the
frequency_response study): params, apply, the S-parameter / mode table result, validation (twins of the build
refusals), the memory estimate and the time items definition3d adds to its frequency-response recipe; definition3d
appends WAVEGUIDE_PORT_FEATURES."""
import math

from ...core import time_estimate as te
from ...core.constants import FACES_3D, TETRAHEDRON_MESH
from ...core.memory_estimate import COMPLEX128_BYTES, FLOAT64_CSR_ENTRY_BYTES, MemoryEstimate
from ...model.schema import FeatureType, Issue, Param, feature_path, resolve_values
from ...solvers.sparse_direct import scipy_available
from .definition_frequency_response import FREQUENCY_RESPONSE_STUDY
from .ports_fem3d import MODE_TABLE_COLUMNS, MODE_TABLE_UNITS, WaveguidePort3D
from .safe_modes3d import REFINE_STEPS, SAFE_DENSE_UNKNOWNS
from .viscoelastic import MIXED

WAVEGUIDE_PORT = 'waveguide_port'
S_TABLE_COLUMNS = ('frequency', 'out_label', 'in_label', 'out_port', 'out_mode', 'in_port', 'in_mode', 's_re', 's_im',
                   's_abs', 's_phase')
S_TABLE_UNITS = ('Hz', '', '', '', '1', '', '1', '1', '1', '1', 'deg')
SAFE_ITEM = 'waveguide port SAFE mode solves'
_EIG_FLOPS = 25.0            # x n^3: a dense real nonsymmetric eig with right vectors (LAPACK dgeev, Hessenberg QR)
_COMPLEX_FLOPS = 4.0         # complex arithmetic per real flop (a lossy section)
_LU_FLOPS = 8.0 / 3.0        # x n^3: a dense complex LU (zgetrf: n^3 / 3 complex multiply-adds of 8 real flops)
_TRACTION_FLOPS = 32.0       # x n^3: K2^T U and K3 U of the 2 n complex mode vectors (safe_modes3d traction)
_AXES = 'xyz'

_PARAMS = (
    Param('face', 'choice', 'x_lo', label='Port face', choices=FACES_3D,
          choice_labels=tuple((face, f"{'Lower' if face.endswith('_lo') else 'Upper'} {face[0]} face")
                              for face in FACES_3D),
          tip='Outer face behind which the waveguide runs into its absorbing layer; that face needs its PML on.',
          help='Outer face the port belongs to; pml_<face> must be on (the guide continues unchanged into that PML, '
               'which absorbs the wave the port launches backward and the waves leaving the model). The port plane is '
               'normal to the face axis, inset from the window edge (the PML interface); the model lies on the window '
               'side.'),
    Param('inset', 'float', 0.0, label='Plane inset', unit='m', min=0.0,
          tip='Distance of the port plane from the absorbing layer into the model, in metres; 0 puts it on the layer.',
          help='Port plane position: the window edge of face moved this far into the window (0 = the PML interface). '
               'The plane must be a node plane of the mesh cutting no solid element (builtin meshes: a box object '
               'face or a grading band edge), with the same solid cross-section on both sides.'),
    Param('n_modes', 'int', 1, label='Number of modes', min=1,
          tip='How many guided modes of the waveguide the port carries, fastest-oscillating first. Each mode is one '
              'row and column of the scattering matrix.',
          help='Propagating modes of the port (descending |Re k| at the first frequency: the fundamental flexural, '
               'torsional and longitudinal modes first; then tracked across frequencies by their shapes); each is a '
               'channel <port>:<m>. Every frequency of the sweep needs at least n_modes propagating modes; more '
               'propagating modes warn (their power is missing from S).'),
    Param('n_evanescent', 'int', 0, label='Listed evanescent modes', min=0,
          tip='How many decaying (non-propagating) modes the mode table also lists, slowest decaying first.',
          help='Evanescent modes (ascending |Im k|) listed in the mode table after the propagating ones; they are no '
               'S channels.'),
    Param('excite', 'bool', True, label='Excite',
          tip='Launch this port\'s modes, one solve column each; off: the port only measures outgoing waves.',
          help='True: one excitation column per excited mode (an extra right-hand side on each frequency\'s factor), '
               'S columns <port>:<m>; False: no column (S has rows but no columns for this port; incoming waves '
               'reflected back to it are reported as leakage).'),
    Param('excited_modes', 'str', 'all', label='Excited modes', visible_if=(('excite', (True,)),),
          tip='Which of the port\'s modes are launched: "all", or mode numbers such as "1, 3".',
          help='"all" or comma-separated 1-based mode numbers (<= n_modes) of the excited channels.'),
    Param('reference_shift', 'float', 0.0, label='Reference plane shift', unit='m',
          tip='Moves the reference plane of this port into the model (positive) to remove feed length, or outward '
              '(negative).',
          help='De-embedding distance d: > 0 moves the reference plane into the model (S_ij x e^{j k_i d_i + j k_j '
               'd_j}, k complex: lossy modes are amplified accordingly).'),
)

_DESCRIPTION = (
    'Elastic waveguide port of solid_mechanics_3d on a tetrahedra mesh (frequency_response study, sweep_method '
    'direct, formulation displacement, piezoelectric, prestress and periodic axes off) on an outer face whose elastic '
    'PML (pml_<face>) continues the guide: per frequency the SAFE modes of the plane\'s solid cross-section (the '
    'volume\'s Lagrange order and materials, loss factor included; modes exp(+j omega t - j k s) along the face axis) '
    'are solved densely (at most 1800 unknowns = 3 x plane dofs), normalised by discrete reciprocity to 1 W (power '
    'waves) and tracked across frequencies; each excited mode is one extra right-hand side on the frequency\'s one '
    'factor, launched by a plane force; incident and outgoing amplitudes follow from the plane displacement and the '
    'model-side traction by reciprocity, S = B A^-1 (the PML\'s residual reflection removed). Result \'table\' (the '
    'whole S of the physics, every port\'s result alike): columns frequency [Hz], out_label / in_label '
    '(<port>:<mode>), out_port, out_mode, in_port, in_mode, s_re, s_im, s_abs [1], s_phase [deg] (one row per '
    'frequency, outgoing channel and excited channel; S_ij = outgoing power wave of channel i for a unit incident '
    'power wave of channel j, the others 0; reciprocal media S = S^T, lossless |S| unitary); extras modes (a '
    'table: frequency [Hz], port, mode, kind (propagating / evanescent), channel (1 = an S channel), k_re / k_im '
    '[1/m] (forward wavenumber along +axis), phase_velocity [m/s], energy_velocity [m/s] (propagating, lossless), '
    'power [W] of the normalised forward mode), channels, excitations, frequency, leakage (non-excited incident '
    'amplitude per frequency), port, warnings. Mode phase: the largest displacement entry real positive (ties by '
    'component, then position), sign continuity across frequencies.')


def _excited_modes(text):
    """None (every mode) for 'all' / '', else the 1-based mode numbers of a comma-separated list; ValueError."""
    text = str(text).strip()
    if text.lower() in ('', 'all'):
        return None
    modes = []
    for item in text.replace(';', ',').split(','):
        item = item.strip()
        if not item:
            continue
        if not item.isdigit():
            raise ValueError(f"excited_modes must be 'all' or 1-based mode numbers such as '1, 3', got {text!r}")
        modes.append(int(item))
    if not modes:
        raise ValueError(f"excited_modes must be 'all' or 1-based mode numbers such as '1, 3', got {text!r}")
    return tuple(modes)


def _apply_waveguide_port(ctx, solver, feature_spec, values, selection):
    """WaveguidePort3D attached to the tetrahedral solid (SolidMechanicsFEMPhysics3D.add_boundary_term); None outside
    the frequency_response study (validation warns)."""
    if getattr(ctx, 'study_type', None) != FREQUENCY_RESPONSE_STUDY:
        return None
    if not hasattr(solver, 'add_boundary_term'):
        raise ValueError(f"waveguide port '{feature_spec.name}' needs the tetrahedra solid (mesh kind 'tetrahedra')")
    port = WaveguidePort3D(feature_spec.name, values['face'], inset=values['inset'], n_modes=int(values['n_modes']),
                           n_evanescent=int(values['n_evanescent']), excite=bool(values['excite']),
                           excited_modes=_excited_modes(values['excited_modes']),
                           reference_shift=values['reference_shift'])
    return solver.add_boundary_term(port)


# ---- result ----
def waveguide_port_result(port, solver) -> dict:
    """'table' of the whole S matrix per solved frequency (ascending; S_TABLE_COLUMNS), extras modes (every port's
    mode table), channels, excitations, frequency, leakage, port, warnings; ValueError before a frequency response."""
    if port is None:
        raise ValueError('a waveguide port acts only in a frequency_response study')
    records = sorted(solver.scattering_records, key=lambda record: record.frequency)
    if not records:
        raise ValueError(f"waveguide port '{port.label}': no frequency response solved yet")
    channels, excitations = records[0].channel_labels, records[0].excitation_labels
    if any(record.channel_labels != channels or record.excitation_labels != excitations for record in records):
        raise ValueError('the S-matrix channels changed between frequencies')
    rows, mode_rows = [], []
    for record in records:
        if record.s is not None:
            for column, in_label in enumerate(excitations):
                in_port, in_mode = in_label.rsplit(':', 1)
                for row, out_label in enumerate(channels):
                    out_port, out_mode = out_label.rsplit(':', 1)
                    value = complex(record.s[row, column])
                    rows.append([record.frequency, out_label, in_label, out_port, int(out_mode), in_port, int(in_mode),
                                 value.real, value.imag, abs(value), math.degrees(math.atan2(value.imag, value.real))])
        for extras in record.term_results.values():
            mode_rows.extend(extras.get('modes', ()))
    return {'kind': 'table', 'columns': list(S_TABLE_COLUMNS), 'units': list(S_TABLE_UNITS), 'rows': rows,
            'frequency': [record.frequency for record in records], 'channels': list(channels),
            'excitations': list(excitations), 'leakage': [record.leakage for record in records],
            'modes': {'kind': 'table', 'columns': list(MODE_TABLE_COLUMNS), 'units': list(MODE_TABLE_UNITS),
                      'rows': mode_rows},
            'port': port.label, 'warnings': list(port.warnings)}


def _result_callback(session, solver, feature_object, feature_spec, options):
    return waveguide_port_result(feature_object, solver)


# ---- validation (twins of the build refusals of WaveguidePort3D, safe_modes3d.section_faces and the solver) ----
def _physics_settings(vctx, physics_spec):
    """Resolved settings of the physics, or None when they do not resolve (reported by the physics validate)."""
    try:
        return resolve_values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings or {},
                              vctx.parameters)
    except (ValueError, KeyError, TypeError):
        return None


def _validate_waveguide_port(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if not scipy_available():
        issues.append(Issue('error', path, 'waveguide ports solve their modes with scipy on the host: pip install '
                                           'scipy'))
    if vctx.study_type != FREQUENCY_RESPONSE_STUDY:
        issues.append(Issue('warning', path, f'{WAVEGUIDE_PORT} acts only in a {FREQUENCY_RESPONSE_STUDY} study; the '
                                             f'{vctx.study_type} study ignores it'))
        return issues
    try:
        _excited_modes(values['excited_modes'])
    except ValueError as exc:
        issues.append(Issue('error', path, str(exc)))
    else:
        chosen = _excited_modes(values['excited_modes']) or ()
        bad = [mode for mode in chosen if not 1 <= mode <= int(values['n_modes'])]
        if bad or len(set(chosen)) != len(chosen):
            issues.append(Issue('error', path, f"excited_modes {values['excited_modes']!r} must name distinct modes 1.."
                                               f"{int(values['n_modes'])}"))
    face = values['face']
    settings = _physics_settings(vctx, physics_spec)
    if settings is not None:
        if not settings.get(f'pml_{face}'):
            issues.append(Issue('error', path, f'a waveguide port on {face} needs pml_{face} on: the guide runs into '
                                               'that PML, which absorbs the backward launched wave and the outgoing '
                                               'waves'))
        refused = [name for name in ('piezoelectric', 'stress_stiffening', 'geometric_nonlinearity',
                                     'periodic_x', 'periodic_y', 'periodic_z') if settings.get(name)]
        if settings.get('formulation') == MIXED:
            refused.append('formulation mixed')
        if refused:
            issues.append(Issue('error', path, f"waveguide ports are not available with {', '.join(refused)} (the "
                                               'SAFE modes and the port solve take the plain elastic displacement '
                                               'form)'))
    study = vctx.spec.study
    study_settings = study.settings if isinstance(study.settings, dict) else {}
    method = study_settings.get('sweep_method', 'direct')
    if method != 'direct':
        issues.append(Issue('error', path, f"sweep_method '{method}' is not available with waveguide ports (their "
                                           "columns and modes are solved at every frequency): use 'direct'"))
    size = vctx.domain_size
    if size is not None and vctx.size_z is not None:
        length = (*size, vctx.size_z)[_AXES.index(face[0])]
        if not values['inset'] < length:
            issues.append(Issue('error', path, f"inset {values['inset']:.6g} m must stay inside the window (length "
                                               f'{length:.6g} m along {face[0]})'))
    for feature in physics_spec.features:
        if feature is feature_spec or not feature.enabled or feature.type != WAVEGUIDE_PORT:
            continue
        other = vctx.values(_PARAMS, feature.params or {})
        if other is not None and other['face'] == face:
            issues.append(Issue('error', path, f"waveguide port '{feature.name}' is on {face} too: one port per face"))
    return issues


# ---- estimates ----
def _section_unknowns(values, mesh) -> int:
    """SAFE unknowns of one port: 3 x the (2 a + 1) (2 b + 1) P2 nodes of the whole face of the meshed box cut into a x b
    cells of h_max (a solid that fills part of the face has fewer, a finer graded face more), capped at
    SAFE_DENSE_UNKNOWNS (larger sections are refused at build)."""
    axis = _AXES.index(values['face'][0])
    extent = mesh.extent
    cells = [max(1, math.ceil((extent[2 * other + 1] - extent[2 * other]) / float(mesh.sizing.h_max) - 1e-6))
             for other in range(3) if other != axis]
    return int(min(3 * math.prod(2 * count + 1 for count in cells), SAFE_DENSE_UNKNOWNS))


def _excited_count(values) -> int:
    if not values['excite']:
        return 0
    try:
        chosen = _excited_modes(values['excited_modes'])
    except ValueError:
        chosen = None
    return int(values['n_modes']) if chosen is None else len(chosen)


def _memory_estimate(values, n_selected_cells, mesh):
    """Host: the dense SAFE operators and the per-frequency mode solve of the section (_section_unknowns), the slab rows
    and the excitation columns (load and solution over every vector dof, P2 upper figure)."""
    if mesh is None or mesh.kind != TETRAHEDRON_MESH:
        return MemoryEstimate.from_items(())
    unknowns = _section_unknowns(values, mesh)
    squared = float(unknowns) ** 2
    vector_dofs = 3 * (int(mesh.n_nodes) + int(mesh.n_edges))
    columns = _excited_count(values)
    slab_entries = 3 * (unknowns // 3) * 81   # ~3 slab elements per plane dof, 3 x 27 coupled vector entries a row
    return MemoryEstimate.from_items((), host_items=(
        (f'waveguide port SAFE operators (K1, K2, K3, M, K3^-1 K1 / M / H, the forward / backward mode bases and the '
         f'launch LU, complex128 {unknowns} x {unknowns})', 10 * COMPLEX128_BYTES * squared),
        ('waveguide port SAFE mode solve (2N companion, eigenvectors, LAPACK work, 2N tractions; complex128)',
         16 * COMPLEX128_BYTES * squared),
        ('waveguide port slab K / eta K / M CSRs and their plane rows', 6 * FLOAT64_CSR_ENTRY_BYTES * slab_entries),
        (f'waveguide port excitation columns ({columns} x load and solution over every vector dof, complex128)',
         2 * columns * COMPLEX128_BYTES * vector_dofs)))


def waveguide_port_time(physics_spec, mesh, parameters, frequencies, kind, lossy) -> tuple:
    """(TimeItem tuple, extra right-hand sides per frequency) of the enabled waveguide ports of a solid_mechanics_3d
    frequency response: per port and frequency one dense SAFE eig of size 2N (_EIG_FLOPS (2N)^3, x _COMPLEX_FLOPS
    lossy), the 2N tractions (complex either way), REFINE_STEPS complex LUs per kept mode (n_modes + n_evanescent;
    propagating modes beyond n_modes are refined too, not counted) and the launch LU, host; the excitation columns as
    extra solves of the 'linear' factor (definition3d adds them to its rhs count)."""
    items, columns = [], 0
    for feature in physics_spec.features:
        if not (feature.enabled and feature.type == WAVEGUIDE_PORT):
            continue
        try:
            values = resolve_values(_PARAMS, feature.params or {}, parameters)
        except (ValueError, KeyError, TypeError):   # reported by validation
            continue
        unknowns = float(_section_unknowns(values, mesh))
        kept = int(values['n_modes']) + int(values['n_evanescent'])
        flops = unknowns ** 3 * (_EIG_FLOPS * 8.0 * (_COMPLEX_FLOPS if lossy else 1.0) + _TRACTION_FLOPS
                                 + _LU_FLOPS * (REFINE_STEPS * kept + 1))
        items.append(te.TimeItem(f"{SAFE_ITEM} ('{feature.name}', N ~ {int(unknowns)})", 'solve', float(frequencies),
                                 kind, (te.DenseFlops(flops, host=True), te.PythonCalls(50))))
        columns += _excited_count(values)
    return tuple(items), columns


WAVEGUIDE_PORT_FEATURES = (
    FeatureType(WAVEGUIDE_PORT, 'Waveguide port', 'source', None, params=_PARAMS, result_kind='table',
                description=_DESCRIPTION,
                summary='An elastic waveguide port on a face with an absorbing layer: launches the guide\'s '
                        'vibration modes into the model and measures the scattering matrix, per frequency.',
                apply=_apply_waveguide_port, result=_result_callback, validate=_validate_waveguide_port,
                memory_estimate=_memory_estimate, grids=(TETRAHEDRON_MESH,)),
)
