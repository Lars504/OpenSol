"""Gas-film features of the solids beyond the tetrahedra squeeze film of definition3d: the film-model Params and their
checks, squeeze_film_damping on triangles, slide_film_damping on both element meshes, and what the study estimates need
to know about films. numpy only; the runtimes (squeeze_film, slide_film) are imported in the apply functions."""
import numpy as np

from ...core.constants import FACES_3D, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES, INT32_BYTES, MemoryEstimate
from ...core.mirror import mirror_faces
from ...fem.gas_film import SLIDE_MODELS, gas_density
from ...model.definition_gas_film import (GAS_STATE_PARAMS, GIVEN_FREE_PATH_PARAM, SQUEEZE_FILM_GAS_STATE_PARAMS,
                                          film_gas_issues, film_gas_state, free_path, free_path_issues, plain_values)
from ...model.definition_helpers import AMBIENT_PRESSURE_PARAM, GAS_VISCOSITY_PARAM, is_axisymmetric, on_triangles
from ...model.schema import FREQUENCY_RESPONSE_STUDY, FeatureType, Issue, Param, feature_path
from .definition_common import MODAL_STUDIES, outer_faces
from .squeeze_film import FILM_MODELS, LINE_GAP_SIDES, LINE_VENT_CHOICES

SQUEEZE_FILM = 'squeeze_film_damping'
SLIDE_FILM = 'slide_film_damping'
_STRUCTURE_COUPLING = 'structure_coupling'   # = acoustics.definition_coupling.FEATURE (not imported)
_FILM_STUDIES = MODAL_STUDIES + (FREQUENCY_RESPONSE_STUDY,)
_FREE_MOLECULAR_KNUDSEN = 10.0   # mean free path / gap below which molecules still collide in the gap (warning)
_FILM_PENCIL_COPIES = 3   # padded operator, its sum with the film blocks and the padded mass (GasFilmSystem)
_NORMAL_AXES = ('any', 'x', 'y', 'z')
_COMPLEX_BYTES = 16

FILM_MODEL_PARAMS = (
    Param('film_model', 'choice', 'reynolds', label='Gas model', choices=FILM_MODELS,
          choice_labels=(('reynolds', 'Viscous film (Reynolds equation)'),
                         ('energy_transfer', 'Very low pressure, wall nearby (energy transfer)'),
                         ('free_face', 'Very low pressure, no wall (free face)')),
          help='reynolds: the film pressure with slip, vents and etch holes (good for Kn <= 880 by the slip fit, while '
               'molecules hit the rim rarely compared to the walls). Free-molecular models (mean free path >> gap), '
               'one uniform impedance Z [Pa s/m] on the face, force -Z v, no vents or etch holes: energy_transfer Z = '
               '(2 pi)^-1.5 (L / gap) p_a sqrt(M / (R T)), L = perimeter (Bao 2002; near-square plates; '
               'molecular-dynamics comparisons find up to ~2 x more damping); free_face Z = 2 sqrt(2 / pi) p_a sqrt(M '
               '/ (R T)) for one side without a wall (Christian 1966): select both sides of a plate.',
          tip='How the gas is modelled.\n\nViscous film: the normal choice, also at reduced pressure.\n\nVery low '
              'pressure: gas molecules bounce between the plate and the wall without hitting each other (vacuum '
              'packages).'),
    Param('perimeter', 'float', 0.0, label='Plate perimeter', unit='m', min=0.0,
          visible_if=(('film_model', ('energy_transfer',)),),
          help='Perimeter L of the whole plate (film_model energy_transfer); 0: the rim of the selected footprint '
               '(drawn holes count). A half / quarter model needs the value of the full plate.',
          tip='Length around the plate; 0 takes it from the drawing. Enter it yourself for a half or quarter model.'),
)


def film_gas(values):
    """squeeze_film.FilmGas of evaluated feature values."""
    from .squeeze_film import FilmGas
    return FilmGas(gap=values['gap'], viscosity=values['viscosity'], slip=values['slip'],
                   film_model=values['film_model'], temperature=values['gas_temperature'],
                   molar_mass=values['gas_molar_mass'], perimeter=values.get('perimeter', 0.0),
                   **film_gas_state(values))


def film_model_issues(vctx, values, path) -> list:
    """Checks of the gas values of a solid's squeeze film: definition_gas_film.film_gas_issues, and for a free-molecular
    film_model its pressure, etch holes and Knudsen number; sweep_method modal with a Reynolds film."""
    numbers = plain_values(values, vctx.parameters)
    reynolds = values['film_model'] == 'reynolds'
    issues = film_gas_issues(numbers, path, closed=values['vents'] == 'none', reynolds=reynolds)
    if reynolds:
        settings = vctx.spec.study.settings
        if (vctx.study_type == FREQUENCY_RESPONSE_STUDY and isinstance(settings, dict)
                and settings.get('sweep_method', 'direct') == 'modal'):
            issues.append(Issue('error', path, "sweep_method 'modal' has no film pressure in its basis of structural "
                                               "modes: use sweep_method 'adaptive' or 'direct' with a squeeze film"))
        return issues
    if numbers['ambient_pressure'] is not None and not numbers['ambient_pressure'] > 0.0:
        issues.append(Issue('error', path, f"film_model {values['film_model']} needs ambient_pressure > 0"))
    if values['perforation'] != 'none':
        issues.append(Issue('error', path, f"film_model {values['film_model']} has no etch holes (perforation): the "
                                           'homogenised leak belongs to the Reynolds film; draw the holes or set '
                                           'perforation none'))
    known = all(numbers.get(name) for name in ('ambient_pressure', 'viscosity', 'gas_temperature', 'gas_molar_mass',
                                               'gap'))
    if known and not issues:
        knudsen = free_path(dict(numbers, mean_free_path_source='pressure')) / numbers['gap']
        if knudsen < _FREE_MOLECULAR_KNUDSEN and values['film_model'] == 'energy_transfer':
            issues.append(Issue('warning', path, f'the mean free path is only {knudsen:.3g} x the gap at this '
                                                 'pressure: the free-molecular energy_transfer model needs >> 1 (about '
                                                 f'{_FREE_MOLECULAR_KNUDSEN:g}); film_model reynolds with slip covers '
                                                 'this range'))
    return issues


def film_study_issues(vctx, physics_spec, path, name) -> list:
    """Error for a solid inside an acoustic structure_coupling (its joint system has no film; the build refuses it too),
    warning in a study that does not read the film features."""
    fluids = [physics.name for physics in vctx.spec.physics for feature in physics.features
              if feature.enabled and feature.type == _STRUCTURE_COUPLING
              and (feature.params or {}).get('solid_physics') == physics_spec.name]
    if fluids:
        return [Issue('error', path, f"{name} is not available on a solid coupled to '{fluids[0]}' by "
                                     f'{_STRUCTURE_COUPLING}: their joint system has no film; remove one of them')]
    if vctx.study_type in _FILM_STUDIES:
        return []
    return [Issue('warning', path, f"{name} acts in the {' / '.join(_FILM_STUDIES)} studies only; this "
                                   f'{vctx.study_type} study ignores it')]


# ---- estimates ----
def gas_films(physics_spec) -> list:
    """Enabled gas-film features of a solid."""
    return [feature for feature in getattr(physics_spec, 'features', ())
            if feature.enabled and feature.type in (SQUEEZE_FILM, SLIDE_FILM)]


def pressure_films(physics_spec) -> int:
    """Number of enabled films with pressure unknowns (film_model reynolds)."""
    return sum(1 for feature in gas_films(physics_spec) if feature.type == SQUEEZE_FILM
               and (feature.params or {}).get('film_model', 'reynolds') == 'reynolds')


def padded_pencil_items(physics_spec, entries, value_bytes, lossy=False) -> tuple:
    """Host items of gas_film.GasFilmSystem beside the plain driven pencil of `entries`: its padded copies; () without a
    film of pressure unknowns (those themselves, a face of the mesh, are not counted in the factor)."""
    if not pressure_films(physics_spec):
        return ()
    copies = _FILM_PENCIL_COPIES + int(lossy)
    return (('frequency response pencil copies with the gas-film pressures (CSR)',
             copies * (value_bytes + INT32_BYTES) * entries),)


def _line_film_memory(values, n_selected_cells, mesh):
    """Host items of one film on a triangle solid (the edge count of one side of a compact mesh: uncalibrated)."""
    unknowns = 4 * int(max(int(mesh.n_nodes), 1) ** 0.5) + 1
    return MemoryEstimate.from_items(host_items=(
        ('gas film edge matrices', 8 * 6 * (FLOAT64_BYTES + INT32_BYTES) * unknowns),
        ('gas film rows of the driven pencil', 4 * 6 * (_COMPLEX_BYTES + INT32_BYTES) * unknowns)))


def _slide_film_memory(values, n_selected_cells, mesh):
    """Host items of one slide film: the tangential mass blocks of its surface dofs (a face of a compact 3D mesh or one
    side of a 2D one: uncalibrated)."""
    if mesh.kind == TRIANGLE_MESH:
        return _line_film_memory(values, n_selected_cells, mesh)
    unknowns = 3 * 4 * int(max(int(mesh.n_nodes), 1) ** (2.0 / 3.0)) + 1
    return MemoryEstimate.from_items(host_items=(
        ('slide film tangential mass and its driven term', 6 * 35 * (FLOAT64_BYTES + INT32_BYTES) * unknowns),))


# ---- squeeze_film_damping on triangles ----
def _selected_edges(ctx, solver, selection):
    edges = [solver.system.face_edges(face) for face in selection.outer_faces]
    if selection.objects:
        edges.append(ctx.boundary_edges(selection.objects))
    return np.concatenate(edges) if edges else np.zeros(0, dtype=np.int64)


def _planar(solver) -> bool:
    return not solver._axisymmetric


def _apply_line_film(ctx, solver, feature_spec, values, selection):
    from .squeeze_film import LineSqueezeFilm
    film = LineSqueezeFilm(feature_spec.name, _selected_edges(ctx, solver, selection), film_gas(values),
                           side=values['gap_side'], vents=values['vents'], mirror_planes=tuple(mirror_faces(ctx.spec)),
                           window=ctx.domain.mesh.window, planar=_planar(solver))
    return solver.add_squeeze_film(film)


def film_result(session, solver, film, feature_spec, options):
    """The film's table: driven rows of a frequency response, else modal rows."""
    return film.table()


def _refused_2d(settings_values) -> str:
    """Why the triangle solid of these settings takes no film (solver_fem._gas_refused; '' when it does)."""
    if settings_values.get('axial_wavenumber') is not None:
        return 'axial_wavenumber (guided modes)'
    if is_axisymmetric(settings_values) and settings_values.get('azimuthal_order'):
        return 'azimuthal_order >= 1 (the film is solved for whole rings of order 0)'
    if settings_values.get('periodic_x') or settings_values.get('periodic_y'):
        return 'periodic axes'
    return ''


def triangle_film_issues(vctx, physics_spec, settings_values) -> list:
    """squeeze_film_damping / slide_film_damping on a triangle solid (physics level: the features' own checks need the
    settings)."""
    issues = []
    if not on_triangles(vctx, physics_spec):   # the features' grids refuse the tensor mesh
        return issues
    refused = _refused_2d(settings_values)
    for feature in gas_films(physics_spec):
        path = feature_path(physics_spec, feature)
        issues.extend(film_study_issues(vctx, physics_spec, path, feature.type))
        if refused:
            issues.append(Issue('error', path, f'{feature.type} is not available with {refused}'))
        if settings_values.get('out_of_plane') == 'plane_stress' and feature.type == SQUEEZE_FILM:
            issues.append(Issue('info', path, 'the line film carries the pressure of a strip that is long out of the '
                                              'plane (no flow along z); a plane_stress plate is thin there'))
        if feature.type == SQUEEZE_FILM:
            values = vctx.values(LINE_SQUEEZE_FILM_FEATURE.params, feature.params)
            if values is not None:
                issues.extend(film_model_issues(vctx, values, path))
                if values['film_model'] == 'energy_transfer':
                    issues.append(Issue('error', path, 'film_model energy_transfer needs the perimeter of a plate, '
                                                       'which a 2D section does not have: use reynolds or free_face'))
    return issues


_DRIVEN_TEXT = (
    'frequency_response: part of the solve, so it damps and stiffens the driven response, supports carry the gas force '
    'and the resonance Q follows')
LINE_SQUEEZE_FILM_FEATURE = FeatureType(
    SQUEEZE_FILM, 'Squeeze-film damping', 'monitor', 'boundary',
    params=(*SQUEEZE_FILM_GAS_STATE_PARAMS, *FILM_MODEL_PARAMS[:1],
            Param('gap_side', 'choice', 'auto', label='Gap side', choices=LINE_GAP_SIDES,
                  help='auto: every selected edge with the solid on one side carries the film; x_lo ... y_hi: only '
                       'edges whose normal out of the solid points there (one side of a drawn object).',
                  tip='Which side of a drawn object faces the wall; auto takes all selected edges.'),
            Param('vents', 'choice', 'all', label='Vented ends', choices=LINE_VENT_CHOICES,
                  choice_labels=(('all', 'Both ends vented'),
                                 ('window_sealed', 'Sealed where it touches the domain boundary'),
                                 ('x_sealed', 'Sealed on the x boundary'), ('y_sealed', 'Sealed on the y boundary'),
                                 ('none', 'Closed (no vent)')),
                  help='Ends of the film line open to the ambient (p = 0); the others are sealed: window_sealed / '
                       'x_sealed / y_sealed the ends on the domain boundary (mirror planes); none a closed film (needs '
                       'ambient_pressure > 0 or etch holes). An end on the axis r = 0 is never a vent.',
                  tip='Where the gas can escape from the gap. Ends on a symmetry plane must be sealed.')),
    result_kind='table',
    summary='Damps the vibration by the thin gas layer between an edge of the solid and a fixed wall, as in '
            'micromechanical resonators.',
    description=('Gas film of gap H between solid edges (outer faces, lines, object outlines with gap_side) and a '
                 'fixed conformal wall: d/ds(H^3 / (12 mu_eff) dp/ds) - (g + j omega H / p_a) p = j omega w along the '
                 'edge, w = -u . n_out the gap opening, no flow out of the plane (a long strip; axisymmetric: rings). '
                 f'{_DRIVEN_TEXT}; sweep_method direct or adaptive. eigenfrequency / optomechanics: gas damping per '
                 'mode from its shape (small damping, modes unchanged). Etch holes: perforation. Film_model free_face: '
                 "a free-molecular impedance. Result 'table' per frequency: frequency, force_re / _im = int p ds along "
                 'the opening [N/m; axisymmetric N], power taken from the solid, pressure_max; per mode: '
                 'resonance_number, frequency, effective_mass, gas_damping, gas_stiffness, gamma_gas, q_gas (per m of '
                 'depth, axisymmetric whole rings). Refused: guided modes, azimuthal_order >= 1, periodic axes, '
                 'acoustic couplings; ignored in time_dependent and static studies.'),
    apply=_apply_line_film, result=film_result, memory_estimate=_line_film_memory, grids=(TRIANGLE_MESH,))


# ---- slide_film_damping ----
def _apply_slide_film(ctx, solver, feature_spec, values, selection):
    from .slide_film import SlideFilm
    triangles = ctx.domain.grid_kind == TRIANGLE_MESH
    if triangles:
        entities = _selected_edges(ctx, solver, selection)
    else:
        faces = [solver.system.face_faces(face) for face in selection.outer_faces]
        if selection.objects:
            faces.append(ctx.boundary_faces(selection.objects))
        entities = np.concatenate(faces) if faces else np.zeros(0, dtype=np.int64)
    pressure = values['ambient_pressure']
    density = (gas_density(pressure, values['gas_temperature'], values['gas_molar_mass'])
               if values['slide_model'] != 'couette' else 0.0)
    normal = values['face_normals']
    film = SlideFilm(feature_spec.name, entities, values['slide_model'], values['gap'], values['viscosity'],
                     density=density, mean_free_path=free_path(values), area_factor=values['area_factor'],
                     normal_axis=None if normal == 'any' else 'xyz'.index(normal), triangles=triangles,
                     planar=triangles and _planar(solver))
    return solver.add_squeeze_film(film)


def _validate_slide_film(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    triangles = on_triangles(vctx, physics_spec)
    # triangles: triangle_film_issues has the study rules
    issues = [] if triangles else film_study_issues(vctx, physics_spec, path, SLIDE_FILM)
    numbers = plain_values(values, vctx.parameters)
    issues.extend(free_path_issues(numbers, path))
    model = values['slide_model']
    pressure = numbers.get('ambient_pressure')
    if model != 'couette' and pressure is not None and not pressure > 0.0:
        issues.append(Issue('error', path, f'slide_model {model} needs ambient_pressure > 0 (the gas density)'))
    settings = vctx.spec.study.settings
    if (model != 'couette' and vctx.study_type == FREQUENCY_RESPONSE_STUDY and isinstance(settings, dict)
            and settings.get('sweep_method', 'direct') != 'direct'):
        issues.append(Issue('error', path, f"slide_model {model} grows with the square root of the frequency, which a "
                                           "reduced sweep cannot hold: use sweep_method 'direct' or slide_model "
                                           'couette'))
    if triangles and values['face_normals'] == 'z':
        issues.append(Issue('error', path, 'face_normals z: a 2D section has no such edge (x, y or any)'))
    if not triangles:
        faces = outer_faces(vctx, feature_spec, FACES_3D)
        if values['face_normals'] != 'any' and any(face[0] != values['face_normals'] for face in faces):
            left_out = ', '.join(face for face in faces if face[0] != values['face_normals'])
            issues.append(Issue('error', path, f"face_normals {values['face_normals']} leaves out the selected outer "
                                               f'face(s) {left_out}'))
    return issues


SLIDE_FILM_FEATURE = FeatureType(
    SLIDE_FILM, 'Slide-film damping', 'monitor', 'boundary',
    params=(
        Param('gap', 'float', 2e-6, label='Gap', unit='m', min=0.0, min_exclusive=True,
              help='Distance d of the parallel wall the face slides along (not read by slide_model stokes_open).',
              tip='Distance between the sliding face and the wall beside it, for example between two comb fingers.'),
        GAS_VISCOSITY_PARAM, AMBIENT_PRESSURE_PARAM, GIVEN_FREE_PATH_PARAM, *GAS_STATE_PARAMS,
        Param('slide_model', 'choice', 'couette', label='Flow model', choices=SLIDE_MODELS,
              choice_labels=(('couette', 'Thin gap (Couette)'), ('stokes', 'With gas inertia (Stokes)'),
                             ('stokes_open', 'No wall nearby (Stokes)')),
              help='couette: Z = mu_eff / d, mu_eff = mu / (1 + 2 Kn + 0.2 Kn^0.788 exp(-Kn / 10)) (Veijola 2001), for '
                   'a gap below the viscous depth sqrt(2 mu / (rho omega)) (air: 22 um at 10 kHz); stokes: + the gas '
                   'inertia, first-order slip; stokes_open: the oscillating layer on a free face. rho = p_a M / (R T). '
                   'stokes and stokes_open need sweep_method direct.',
              tip='Thin gap: the gas is sheared evenly, right for comb fingers at usual frequencies.\n\nWith gas '
                  'inertia: high frequencies or wide gaps.\n\nNo wall nearby: the free top or bottom of a '
                  'moving plate.'),
        Param('face_normals', 'choice', 'any', label='Which faces', choices=_NORMAL_AXES,
              choice_labels=(('any', 'All selected faces'), ('x', 'Only faces normal to x'),
                             ('y', 'Only faces normal to y'), ('z', 'Only faces normal to z')),
              help='any: every selected face with the solid on one side; x / y / z: only those whose normal lies along '
                   'the axis (the side walls of drawn fingers, selected as objects).',
              tip='Picks the side walls of a selected object, for example only the faces normal to y.'),
        Param('area_factor', 'float', 1.0, label='Area factor', min=0.0, min_exclusive=True,
              help='Wetted area over drawn area: > 1 for comb fingers that are not drawn (their added mass is not '
                   'included).',
              tip='Multiplies the area, for fingers you did not draw. 1 = as drawn.')),
    result_kind='table',
    summary='Damps the motion of faces that slide along a nearby wall through the sheared gas, as in comb drives and '
            'gyroscopes.',
    description=('Tangential gas drag -Z v_t per area on solid faces (outer faces or objects; triangles: edges, lines, '
                 'in-plane sliding only) moving parallel to a fixed wall; the normal motion is not touched (add '
                 f'squeeze_film_damping). {_DRIVEN_TEXT}; per mode in the eigenfrequency / optomechanics studies '
                 "(small damping; Im Z, the gas inertia, counts as a negative gas_stiffness). Result 'table' per "
                 'frequency: frequency, impedance_re / _im [Pa s/m] (area_factor included), power [W; planar 2D W/m], '
                 'velocity_rms of the sliding faces [m/s]; per mode: the gas columns of squeeze_film_damping; the '
                 'Resonance table and Q totals (tetrahedra) add them. Not modelled: pressure in front of moving finger '
                 'tips, fringe flow at edges, a wall that moves too.'),
    apply=_apply_slide_film, result=film_result, validate=_validate_slide_film, memory_estimate=_slide_film_memory,
    grids=(TRIANGLE_MESH, TETRAHEDRON_MESH))
