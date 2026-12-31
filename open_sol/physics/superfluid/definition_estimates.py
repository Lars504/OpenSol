"""Memory and run-time estimates of the superfluid film types and the solve methods built on them, counted from
static_profile (Newton on n film points), linear and modes (pencil of 2 n unknowns, 3 n with a film temperature)."""
# Uncalibrated. A planar film is booked on every triangle (an upper bound); an outline on _OUTLINE_SIDES x the longer
# side of the drawing; a line on every window cell; a film in 3D on the expected coated area at the smallest element size.
import math

import numpy as np

from ...core import time_estimate as te
from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import (COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT32_BYTES, FLOAT64_BYTES,
                                     FLOAT64_CSR_ENTRY_BYTES, MemoryEstimate, host_counted_lu_bytes, solver_item,
                                     superlu_host_bytes, window_cell_count)
from ...core.solve_method import HeldObject, MethodStep, SolveMethod
from ...fem.diffusion import FEM_FILL_FACTOR, active_dofs, lagrange_entries_per_dof, painted_fraction
from ...model.definition_helpers import (eigen_factorization, eigen_search_counts, element_order, entity_part,
                                         frequency_sweep_counts, linear_host_direct_at, linear_solver_cudss,
                                         numpy_calls, plain_number, possible_material_names, resolved_back_end)
from ...model.definition_quantum import LIGHT_HEATING_FEATURE
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, OPTOMECHANICAL_STUDIES,
                             QUANTUM_NOISE_STUDY, TIME_DEPENDENT_STUDY)
from ...solvers.arpack_shift_invert import CUDSS_FACTORIZATIONS, HOST_DIRECT_FACTORIZATIONS, arnoldi_basis_size
from ...solvers.host_direct import host_direct_precision, solver_host_bytes, superlu_bytes_scale
from ...solvers.solve_steps import PencilNotation, direct_solve_steps, frequency_sweep_steps, shift_invert_steps
from ...solvers.direct_estimates import (MINIMUM_DEGREE_FILL_3D, joined_entries, mesh_factor_entries,
                                         periodic_fill_ratio,
                                         size_factor_entries, time_item_labels)
from .definition_common import (AXISYMMETRIC_TYPE_NAME, COUPLING_FEATURE, DAMPING_FEATURES, DRIVE_FEATURES,
                                EIGEN_STUDIES, EVAPORATION_FEATURE, FILM_TEMPERATURE_FEATURE, LIGHT_DRIVE_FEATURE,
                                MOTION_COUPLING, SURFACE_TYPE_NAME, TENSOR_FEATURE, _expected_film, band_searched,
                                FILM_FEATURE, coated_area, enabled, film_fields, helium_state, study_values,
                                wanted_resonances)
from .laws import dispersion_omega
from .definition_filling import AUTOMATIC, filled_size
from .definition_vortices import (COUNT_FEATURE, FEATURES as VORTEX_RESULTS, FLOW_FEATURES, MAKING_SPEEDS, MOTION_FEATURE,
                                  PIN_TABLE_FEATURE, PIN_FEATURE, SPLITTING_FEATURES, SURFACE_PIN_FEATURE,
                                  SWING_FEATURE, VORTEX_TABLE_FEATURE, flow_sources, moves_vortices)
from .definition_vortices_3d import still_step
from .definition_light_coupling import sees_light
from .definition_nonlinear import POWER, WARMING_FEATURE
from .definition_thermal import SUBSTRATE_FEATURE
from .light_in_time import RAMP_STEPS
from .modes import APPLICATIONS_PER_BASIS, EXTRA_PAIRS
from .nonlinear import STEPS_PER_PERIOD, WAVE_ELEMENTS
from .renderer import STATE_FIELD_NAMES

_OUTLINE_SIDES = 4.0
_WRAP = (4.0, 1.5)       # the surface of a cube as one sheet around it: 6 of its faces, closed along the first side
_FACE_AREA = 0.25 * math.sqrt(3.0)    # of a mesh face, x its edge length squared
_SURFACE_ENTRIES = {1: 7.0, 2: 11.5}  # stored entries per point of a triangulated surface (linear, quadratic)
_NEWTON_ITERATIONS_GUESS = 6
_CURVE_BAND_ENTRIES = 6          # factor entries per unknown and field of a film on a curve (a banded matrix)
_POINT_VALUES = 24               # float64 per quadrature point: points, weights, dual vectors, metric, coefficients
_QUADRATURE_POINTS = {1: 6, 2: 6}
_STREAM_PASSES = 6               # reads and writes of an assembled block in one matrix build
# matrices of n unknowns by the number of fields: their terms, then K, B and the shifted matrix (rho M, L, A; with a
# temperature also the capacity, the conductances and 7 rate terms)
_WAVE_MATRICES = {2: 3 + 2 + 2 + 4, 3: 13 + 8 + 3 + 9}
_FILLED_NODES = {2: 1.0, 3: 2.0}  # solves on a factor of 3 fields per point against one of as many scalar unknowns
OWN_FREQUENCY_ITEM = 'waves again with the solid at their own frequencies'
_CONDUCTIVITIES = ('k', 'k_xx', 'k_yy', 'k_zz')
_WARM_FACTOR = 'factor of a wave with the warming solid'
WARM_SOLID_ITEM = 'waves again with the temperature of the solid'
LEFT_VECTOR_ITEM = 'push on the waves in a flow'
STEADY_LIGHT_ITEM = 'film and solid at rest in the light (heat solves)'
_STEADY_ROUNDS = 6               # light_rest: heat, k(T) and thickness in turn, more for a large steady heating
STATIC_ITEM, WAVE_ASSEMBLY_ITEM = 'static film thickness (assembly)', 'film wave matrices'
STATIC_FACTOR_ITEM = 'static film thickness (factorisations)'
_GEOMETRY, _MATRICES = 'film quadrature data (float64)', 'film matrices (CSR, float64)'
_VECTORS, _STATIC_FACTOR = 'film vectors and shown wave', 'factor of the static film thickness'
_SHAPES, WALL_ITEM = 'shapes of the vibrating solid (float64)', 'helium on the vibrating solid (shapes, forces)'
_MODES_IN_TIME = 6                # wall_in_time: guess of the modes of a solid in a run in time, both partners
_DRIVEN_SHAPES, _DRIVEN_VALUES = 15, 400   # driven_wall: vectors of the solid; values per point and drive for the force
_BAND_WAVES = 'waves of the band (two fields each)'
_LIGHT, LIGHT_ITEM = 'light on the film (samples and coupling)', 'coupling of the film waves to the light'
_LIGHT_VALUES = 60               # float64 per quadrature point: complex fields, points, weights, sampling rows
_OPTICAL_DEFORMATION = 'optical_deformation'     # = definition_optomechanics.DEFORMATION_FEATURE
STEP_ITEM = 'full film per time step (assembly, on a curve also the band solves)'
_STEP_BLOCKS = 'matrix blocks of a time step'
_SOLID_FACTOR, SOLID_ITEM = 'factor of the heat of the solid in time', 'heat of the solid per time step (light_drive)'
_SOLID_ROUNDS = 3.0              # guess: rounds of film and solid temperatures per Newton correction
_HEAT_PASSES, _HEAT_CALLS = 400.0, 250              # of a solved temperature per correction: about as much as the rest
_STEP_ITERATIONS, _STEP_FACTORS = 3.0, 0.5          # guesses per time step: Newton corrections, factorisations
_BAND_ROWS = 22                  # LAPACK band array of both fields of quadratic line elements, float64 per unknown
_FLOW_FACTOR, FLOW_ITEM = 'factor of the vortex flow', 'flow of the vortices and currents'
_NEAR_ELEMENTS, _NEAR_BYTES = 1500, 1e9     # per vortex of a 3D film: halved elements of the flow, bytes of its logarithm
_DRIFT_BYTES = 1.3e9             # per vortex of a 3D film listed in a vortex_table: the test functions of its drift
_EXTRA_MODES = 2                 # = vortices.EXTRA_MODES
_SAMPLES_GUESS = 200             # recorded times of a vortex_motion that names none or a parameter
SWING_ITEM, _SWING_WAVES = 'joint waves at rest, to read the swing', 6      # = swing.WAVES_IN_RUN
_MOTION_SOLVES_GUESS = 3000.0    # 6 per step of the vortex motion, some 500 steps
_CHART_FACTOR, CHART_ITEM = 'factor of the flow of moving vortices', 'motion of the vortices over the solid'
_CHART_SOLVES_GUESS = 2000.0     # 7 per step and what a record or an event adds: 1000 to 5000 for 1 to 3 vortices
_CHART_VALUES = 150              # passes over the points of the film a solve makes beside its factor (logarithms, borders)
_STILL_SOLVES_GUESS = 1500.0     # a single vortex: 500 to 1000 until it leaves or turned once, 2200 into a trap


_BULK_POINTS = {2: {1: 0.5, 2: 2.0}, 3: {1: 0.18, 2: 1.35}}       # dofs per mesh element inside filled volumes, by dimension
_TETRAHEDRON = 0.12                       # volume of a tetrahedron / size^3 (a regular one: 1 / (6 sqrt(2)))
_BULK_ITEM, _BULK_ENTRIES = 'helium in filled volumes (matrices)', {1: 15, 2: 28}      # stored entries per dof


class FilmSize:
    """Counts of a film on an estimated mesh: elements, points (dofs of one field), entries (stored, one field),
    local (dofs per element), on_curve, bulk (dofs of the potential inside filled volumes)."""

    def __init__(self, settings_values, mesh, context):
        self.mesh, self.order = mesh, element_order(settings_values)
        self.fields = film_fields(context.physics_spec)
        solid = mesh.kind == TETRAHEDRON_MESH
        self.bulk = 0
        # of a planar film: the elements it lies on, with the points of the window an upper bound of its own
        self.coated = entity_part(context.spec, [feature.selection
                                                 for feature in enabled(context.physics_spec, FILM_FEATURE)])
        if mesh.kind in (TRIANGLE_MESH, TETRAHEDRON_MESH):     # at the smallest element size, as surface_counts
            single = _TETRAHEDRON * float(mesh.dx_min) ** 3 if solid else _FACE_AREA * float(mesh.dx_min) ** 2
            elements = min(filled_size(context.spec, context.physics_spec, context.parameters) / single,
                           int(mesh.n_cells if solid else mesh.n_elements))
            self.bulk = int(elements * _BULK_POINTS[3 if solid else 2][self.order])
        self.on_curve = (mesh.kind not in (TRIANGLE_MESH, TETRAHEDRON_MESH)
                         or context.physics_spec.type == AXISYMMETRIC_TYPE_NAME)
        if mesh.kind == TETRAHEDRON_MESH:
            area = coated_area(context.spec, context.physics_spec, context.parameters)
            self.elements, self.points = surface_counts(mesh, area, self.order)
            self.entries = int(_SURFACE_ENTRIES[self.order] * self.points)
            self.local = 6 if self.order == 2 else 3
            return
        if not self.on_curve:
            self.elements = int(mesh.n_elements)
            self.points = int(mesh.n_nodes) + (int(mesh.n_edges) if self.order == 2 else 0)
            self.entries = int(lagrange_entries_per_dof(mesh, self.order) * self.points)
            self.local = 6 if self.order == 2 else 3
            return
        if mesh.kind == TRIANGLE_MESH:
            x0, x1, y0, y1 = mesh.extent
            self.elements = max(1, min(int(mesh.n_edges),
                                       math.ceil(_OUTLINE_SIDES * max(x1 - x0, y1 - y0) / float(mesh.dx_min))))
        else:
            self.elements = window_cell_count(mesh)
        self.points = self.order * self.elements + 1
        self.local = self.order + 1
        self.entries = self.elements * self.local ** 2


    @property
    def unknowns(self) -> int:
        """Of the wave system: every field at every point, and the potential inside filled volumes."""
        return self.fields * self.points + self.bulk

    def factor_entries(self, points, waves=False) -> float:
        """Entries of one triangle of a MUMPS / PARDISO factor (nested dissection) over `points` of the film; waves:
        every field there and the filled volumes: banded on a curve, counted on a planar mesh, on the faces of a solid that of
        a box's surface (unrolled: _WRAP, closed around), in filled volumes of a cube (a cross-section: a square) with
        as many vertices."""
        fields = self.fields if waves else 1
        if self.on_curve:
            entries = float(_CURVE_BAND_ENTRIES * fields * points)
        elif self.mesh.kind == TRIANGLE_MESH:
            entries = mesh_factor_entries(self.mesh, self.order, fields * points, fields, part=self.coated)
        else:
            vertices = points / (4.0 if self.order == 2 else 1.0)
            entries = (size_factor_entries(vertices, self.order, fields, lengths=_WRAP)
                       * periodic_fill_ratio((0.0, _WRAP[0], 0.0, _WRAP[1]), vertices, (True, False)))
        if waves and self.bulk:
            dimensions = 3 if self.mesh.kind == TETRAHEDRON_MESH else 2
            entries = joined_entries(entries, size_factor_entries(
                self.bulk / (2.0 ** dimensions if self.order == 2 else 1.0), self.order, dimensions=dimensions))
        return entries

    def superlu_entries(self, points, waves=False) -> float:
        """factor_entries as SuperLU makes them: its own order fills more in volumes (direct_estimates)."""
        own_order = MINIMUM_DEGREE_FILL_3D if waves and self.bulk and self.mesh.kind == TETRAHEDRON_MESH else 1.0
        return own_order * self.factor_entries(points, waves)

    def stored_entries(self, points, waves=False) -> float:
        """Stored entries of the operator that factor_entries counts."""
        entries = self.entries * points / self.points
        if waves:
            entries = self.fields ** 2 * entries + (_BULK_ENTRIES[self.order] * self.bulk if self.bulk else 0)
        return entries


def surface_counts(mesh, area, order) -> tuple:
    """(faces, points) of a film of that area [m^2] on an estimated tetrahedron mesh, at its smallest element size."""
    if mesh.film_triangles:                                     # MeshSpec.film_only: counted on the mesh itself
        return mesh.film_triangles, 2 * mesh.film_triangles + 3
    faces = max(1, min(int(mesh.n_faces), math.ceil(area / (_FACE_AREA * float(mesh.dx_min) ** 2))))
    return faces, (2 * faces if order == 2 else faces // 2) + 3


def _factor_bytes(size, points, complex_values=False, waves=False) -> int:
    """One SuperLU over `points` of the film (waves: of the wave system) at its peak; on a curve its band alone."""
    unknowns = size.unknowns if waves else points
    if size.on_curve and not size.bulk:
        return int(2 * _CURVE_BAND_ENTRIES * unknowns * (COMPLEX128_BYTES if complex_values else FLOAT64_BYTES))
    return superlu_host_bytes(size.superlu_entries(points, waves), unknowns, size.stored_entries(points, waves),
                              complex_values)


def _library_factor_bytes(size, points, library, complex_values=False, symmetric=True, waves=False) -> int:
    """_factor_bytes over `points` of the film (waves: of the wave system) on the `library` that the run takes: MUMPS /
    PARDISO with their counted fill and what they keep beside the factor."""
    unknowns = size.unknowns if waves else points
    if library not in HOST_DIRECT_FACTORIZATIONS:
        return _factor_bytes(size, points, complex_values, waves)
    entries = size.stored_entries(points, waves)
    values = host_counted_lu_bytes(size.factor_entries(points, waves), unknowns) * (
        1.0 if complex_values else FLOAT64_CSR_ENTRY_BYTES / COMPLEX128_CSR_ENTRY_BYTES)
    return int(values * superlu_bytes_scale(library, symmetric=symmetric, complex_values=complex_values)
               ) + solver_host_bytes(unknowns, entries, complex_values=complex_values, symmetric=symmetric,
                                     mixed=host_direct_precision(library) == 'mixed', library=library)


def _pairs(settings_values, context) -> int:
    """Eigenpairs modes._Search asks for first."""
    study = study_values(context.spec, context.registry, context.parameters)
    wanted = wanted_resonances(study)
    if enabled(context.physics_spec, *SPLITTING_FEATURES):                                       # the larger search, at rest
        wanted += _EXTRA_MODES
    return (1 if settings_values['target_frequency'] > 0.0 or band_searched(study) else 2) * wanted + EXTRA_PAIRS


def _damped(context) -> bool:
    """The film matrix is no longer real symmetric (a film temperature without any loss: real, but booked alike; the flow
    of vortices on a plane or a 3D solid: complex Hermitian)."""
    return bool(enabled(context.physics_spec, *DAMPING_FEATURES)) or _flowing(context) and not _ring_flow(context)


def _flowing(context) -> bool:
    """A feature that makes the film's vortices.FilmVortices (also a table of a film without any)."""
    return bool(enabled(context.physics_spec, *FLOW_FEATURES, *SPLITTING_FEATURES, MOTION_FEATURE, SURFACE_PIN_FEATURE,
                        PIN_TABLE_FEATURE, *(feature.name for feature in VORTEX_RESULTS)))


def _ring_flow(context) -> bool:
    """The flow is uniform around an axis: closed form, no stream function, a real pencil."""
    return context.physics_spec.type == AXISYMMETRIC_TYPE_NAME


def _solves_temperature(context) -> bool:
    """A run in time with absorbed power (heating.SolvedHeat) or light that heats (light_in_time.LightHeat)."""
    if _light_in_time(context) and enabled(context.physics_spec, FILM_TEMPERATURE_FEATURE):
        return True
    return any((feature.params or {}).get(POWER) is not None for feature in enabled(context.physics_spec, WARMING_FEATURE))


def _light_in_time(context) -> bool:
    """A run in time with a laser (light_in_time.LightInTime)."""
    return context.spec.study.type == TIME_DEPENDENT_STUDY and bool(enabled(context.physics_spec, LIGHT_DRIVE_FEATURE))


def _warm_solid(context) -> bool:
    """A solid that warms with the wave: the film matrix depends on the frequency (thermal.own_frequencies)."""
    return any((feature.params or {}).get('conductivity') is not None
               for feature in enabled(context.physics_spec, SUBSTRATE_FEATURE))


def _light_heats(context) -> bool:
    """Light whose heat pushes the waves (a coupling table with light_heating)."""
    return _coupled(context) and any((feature.params or {}).get('absorption_rate') != 0.0
                                     for feature in enabled(context.physics_spec, LIGHT_HEATING_FEATURE))


def _heated_solid(context, mesh) -> int:
    """Unknowns of the solid that warms with the waves (the nodes that conduct in the heat_physics of light_heating or
    substrate_conductance; 1 for a solid of one temperature under waves of order 0), 0 without one."""
    settings = context.physics_spec.settings or {}
    turned = context.physics_spec.type == AXISYMMETRIC_TYPE_NAME and settings.get('azimuthal_order', 0) not in (
        0, '0', None)
    for feature in enabled(context.physics_spec, LIGHT_HEATING_FEATURE, SUBSTRATE_FEATURE):
        params = feature.params or {}
        if params.get('absorption_rate') == 0.0:
            continue
        heat = next((entry for entry in context.spec.physics if entry.name == params.get('heat_physics')), None)
        if heat is not None and mesh.kind in (TRIANGLE_MESH, TETRAHEDRON_MESH):
            nodes = int(mesh.n_nodes) + (int(mesh.n_edges) if element_order(heat.settings) == 2 else 0)
            return active_dofs(nodes, painted_fraction(mesh, possible_material_names(
                context.spec, lambda properties: any(name in properties for name in _CONDUCTIVITIES))))
        if params.get('solid_heat_capacity') is not None:
            return int(not turned)
    return 0


def _steady_light(context) -> bool:
    """light_rest: the film at rest is that under steady_photons."""
    if not (_solves_modes(context) or context.spec.study.type == FREQUENCY_RESPONSE_STUDY):
        return False
    heating = [feature.params or {} for feature in enabled(context.physics_spec, LIGHT_HEATING_FEATURE)]
    return any(params.get('steady_photons') is not None and params.get('absorption_rate') != 0.0 for params in heating)


def _solid_factor(heated, mesh) -> tuple:
    """(entries of one factor triangle as SuperLU makes them, stored entries) of `heated` temperatures of the solid."""
    order = 2 if heated > int(mesh.n_nodes) else 1
    own_order = MINIMUM_DEGREE_FILL_3D if mesh.kind == TETRAHEDRON_MESH else 1.0
    return own_order * mesh_factor_entries(mesh, order, heated), lagrange_entries_per_dof(mesh, order) * heated


def _heated_factor_bytes(size, heated) -> int:
    """Complex SuperLU of film and warming solid (one temperature of the whole solid: a full row and column)."""
    entries, stored = size.superlu_entries(size.points, waves=True), size.stored_entries(size.points, waves=True)
    if heated > 1:
        solid, solid_stored = _solid_factor(heated, size.mesh)
        entries, stored = joined_entries(entries, solid), stored + 3 * solid_stored     # and what couples the two
    else:
        entries, stored = entries + size.unknowns, stored + 2 * size.unknowns
    return superlu_host_bytes(entries, size.unknowns + heated, stored)


def _flow_solves(context) -> float:
    """Expected solves of the stream function (planar and 3D films)."""
    count = 1.0
    if enabled(context.physics_spec, *SPLITTING_FEATURES):
        count += flow_sources(context.physics_spec, context.spec.source_folder)
    if enabled(context.physics_spec, COUNT_FEATURE) and _solves_modes(context):       # the map of every pair of waves
        count += 0.5 * wanted_resonances(study_values(context.spec, context.registry, context.parameters))
    moving, swing = moves_vortices(context.physics_spec), bool(enabled(context.physics_spec, SWING_FEATURE))
    if moving and not _on_solid(context):
        count += _STILL_SOLVES_GUESS if _smooth_flow(context) else _MOTION_SOLVES_GUESS
    if ((moving and enabled(context.physics_spec, *SPLITTING_FEATURES) or swing) and _solves_modes(context)
            and not _on_solid(context)):                                                         # vortex_signal
        modes = wanted_resonances(study_values(context.spec, context.registry, context.parameters)) + _EXTRA_MODES
        count += 0.5 * modes * (modes - 1)
    if moving and not _on_solid(context) and enabled(context.physics_spec, COUPLING_FEATURE):     # vortex_light_path
        lights = len(enabled(context.physics_spec, COUPLING_FEATURE))
        samples = (enabled(context.physics_spec, MOTION_FEATURE)[0].params or {}).get('samples')
        count += 2 * lights * (samples if isinstance(samples, int) else _SAMPLES_GUESS)
    if swing and context.spec.study.type == TIME_DEPENDENT_STUDY:
        count += 0.5 * _SWING_WAVES * (_SWING_WAVES - 1)
    return count


def _over_solid(context) -> bool:
    """Vortices move over the faces of a 3D solid (vortex_motion_surface)."""
    return _on_solid(context) and moves_vortices(context.physics_spec) and (
        context.spec.study.type == TIME_DEPENDENT_STUDY
        or (enabled(context.physics_spec, MOTION_FEATURE)[0].params or {}).get('duration') is not None)


def _still(context) -> bool:
    """A run in time over a film at rest (still_film.StillFilm)."""
    return context.spec.study.type == TIME_DEPENDENT_STUDY and _over_solid(context)


def _smooth_flow(context) -> bool:
    """A single vortex on a planar film at rest: vortex_orbits follows its turns in a trap on a fit."""
    pinned = enabled(context.physics_spec, PIN_FEATURE, SURFACE_PIN_FEATURE) or any(
        (feature.params or {}).get(name) is not None
        for feature in enabled(context.physics_spec, MOTION_FEATURE) for name in MAKING_SPEEDS)
    return (not _on_solid(context) and context.spec.study.type != TIME_DEPENDENT_STUDY and not pinned
            and flow_sources(context.physics_spec, context.spec.source_folder) == 1)


def _on_solid(context) -> bool:
    return context.physics_spec.type == SURFACE_TYPE_NAME


def _flow_points(size, context) -> int:
    """Unknowns of the stream function: the points of the film; on a 3D solid of quadratic elements, more at vortices."""
    if not _on_solid(context):
        return size.points
    return 2 * (size.elements + _NEAR_ELEMENTS * flow_sources(context.physics_spec, context.spec.source_folder)) + 3


def _driven_solid(context, mesh) -> int:
    """Unknowns of the solid that a frequency response drives together with this film (every node counted), else 0."""
    if context.spec.study.type != FREQUENCY_RESPONSE_STUDY:
        return 0
    for coupling in context.spec.couplings:
        if coupling.enabled and coupling.type == MOTION_COUPLING and coupling.target == context.physics_spec.name:
            solid = context.spec.physics_by_name(coupling.source)
            return 3 * (int(mesh.n_nodes) + (int(mesh.n_edges) if element_order(solid.settings) == 2 else 0))
    return 0


def _solid_in_time(context) -> bool:
    """A run in time steps the solid with this film (wall_in_time)."""
    return context.spec.study.type == TIME_DEPENDENT_STUDY and any(
        coupling.enabled and coupling.type == MOTION_COUPLING and coupling.target == context.physics_spec.name
        for coupling in context.spec.couplings)


def _driven_cases(context) -> tuple:
    """(films, with the flow as it is and turned around; drives) of a film on a driven solid."""
    tensors = enabled(context.physics_spec, TENSOR_FEATURE)
    turned = _flowing(context) and any(
        _ring_flow(context) or (feature.params or {}).get('read_at') or (feature.params or {}).get('drive') == 'shaking'
        for feature in tensors)
    films = 2 if turned else 1
    return films, 1 + films * (1 if _ring_flow(context) else 2) * len(tensors)


def _coupled(context) -> bool:
    """The film waves are weighed with light (a study that solves both, and a coupling feature on this film; the result
    light_coupling)."""
    return (context.spec.study.type in OPTOMECHANICAL_STUDIES and bool(enabled(context.physics_spec, COUPLING_FEATURE))
            or sees_light(context.spec, context.physics_spec))


def _solves_modes(context) -> bool:
    """The study finds resonances of this film (beside light only with a coupling: a background film stays at rest)."""
    study = context.spec.study.type
    return study in EIGEN_STUDIES and (study not in OPTOMECHANICAL_STUDIES or _coupled(context))


def _on_factor(context, size) -> bool:
    """The 'linear' role prices the wave system (driven solves, steps in time off a curve), not the film at rest."""
    study = context.spec.study.type
    return study == FREQUENCY_RESPONSE_STUDY or (study == TIME_DEPENDENT_STUDY and not size.on_curve)


def _expected_step(settings_values, mesh, context) -> float:
    """[s] time_step, or what nonlinear.FilmTimeStepper.automatic_step gives for the expected film on the smallest elements;
    or what the ramps of a light_drive need; inf when that film is not known before the run. A pressure_signal, a
    heat_signal or the modulation of light may ask for less."""
    if settings_values['time_step'] is not None:
        return float(settings_values['time_step'])
    return min(expected_automatic_step(settings_values, mesh, context, context.physics_spec), _light_step(context))


def _light_step(context) -> float:
    """[s] the longest step that follows rise and fall of a light_drive; inf without."""
    ramps = [plain_number((feature.params or {}).get(name), context.parameters)
             for feature in enabled(context.physics_spec, LIGHT_DRIVE_FEATURE) for name in ('rise_time', 'fall_time')]
    return min((ramp / RAMP_STEPS for ramp in ramps if ramp), default=math.inf)


def expected_automatic_step(settings_values, mesh, context, physics_spec) -> float:
    """See _expected_step; context: of an estimate or a validation."""
    expected = _expected_film(context, physics_spec, settings_values)
    if expected is None:
        return math.inf
    thickness, law = expected
    helium = helium_state(settings_values)
    size = (float(np.diff(mesh.x_edges).min()) if mesh.kind not in (TRIANGLE_MESH, TETRAHEDRON_MESH)
            else float(mesh.dx_min))
    omega = dispersion_omega(2.0 * math.pi / (WAVE_ELEMENTS[element_order(settings_values)] * size), thickness, law,
                             float(helium.superfluid_fraction(np.array(thickness))), helium.surface_tension, helium.density)
    return 2.0 * math.pi / (STEPS_PER_PERIOD * float(omega))


def memory_estimate(settings_values, mesh, context) -> MemoryEstimate:
    """Host: geometry, matrices, factors and basis; device: the element fields only (a cuDSS factor is not booked: the
    host size of the same factor stands for it)."""
    size, study = FilmSize(settings_values, mesh, context), context.spec.study.type

    def linear_bytes(points, **of_factor):
        """_library_factor_bytes of the 'linear' role."""
        unknowns = size.unknowns if of_factor.get('waves') else points
        return _library_factor_bytes(size, points, linear_host_direct_at(context, unknowns), **of_factor)
    waves, damped = _solves_modes(context) or study == FREQUENCY_RESPONSE_STUDY, _damped(context)
    grid = int(mesh.n_elements) if mesh.kind == TRIANGLE_MESH else int(mesh.n_cells)
    static_factor = solver_item('linear', _STATIC_FACTOR)
    # static: Jacobian terms (3 matrices); waves: _WAVE_MATRICES
    matrices = (3 + (_WAVE_MATRICES[size.fields] if waves else 0)) * size.entries
    host = [(_GEOMETRY, (_POINT_VALUES * _QUADRATURE_POINTS[size.order] + size.local ** 2) * FLOAT64_BYTES
             * size.elements * (2 if waves and size.on_curve else 1)),
            (_MATRICES, matrices * FLOAT64_CSR_ENTRY_BYTES * (2 if damped and waves else 1)),
            (_VECTORS, 12 * COMPLEX128_BYTES * size.points),
            (static_factor, linear_bytes(size.points))]
    if size.bulk and waves:
        host.append((_BULK_ITEM, 4 * _BULK_ENTRIES[size.order] * size.bulk * FLOAT64_CSR_ENTRY_BYTES))
    names = {'static': static_factor}
    if _flowing(context) and not _ring_flow(context):
        moving = context.spec.study.type == TIME_DEPENDENT_STUDY and moves_vortices(context.physics_spec)
        flows = 1 if not moving or _on_solid(context) else (
            4 if _light_in_time(context) else 2)                                   # + FlowDivergence, + 2 of FlowShift
        host.append((solver_item('linear', _FLOW_FACTOR),
                     flows * linear_bytes(_flow_points(size, context))))
        if _over_solid(context):
            host.append((solver_item('linear', _CHART_FACTOR), _factor_bytes(size, 2 * size.elements + 3)))
    if _solves_modes(context):
        pairs = _pairs(settings_values, context)
        basis = arnoldi_basis_size(pairs, size.unknowns)
        names['factor'] = solver_item('eigen', 'factor of the film pencil')
        names['basis'] = solver_item('eigen', 'basis vectors')
        host += [(names['factor'], _library_factor_bytes(
                     size, size.points, eigen_factorization(context.solvers, size.unknowns, not damped),
                     complex_values=damped, symmetric=not damped, waves=True)),
                 (names['basis'], (basis + 2 * pairs) * size.unknowns
                  * (COMPLEX128_BYTES if damped else FLOAT64_BYTES))]
        search = study_values(context.spec, context.registry, context.parameters)
        if band_searched(search):                # modes.solve_film_band keeps the waves of every shift
            host.append((_BAND_WAVES, int(search['max_resonances']) * size.unknowns
                         * (COMPLEX128_BYTES if damped else FLOAT64_BYTES)))
        heated = _heated_solid(context, mesh)
        if heated:
            names['warm'] = solver_item('eigen', _WARM_FACTOR)
            host.append((names['warm'], _heated_factor_bytes(size, heated)))
        if _coupled(context):
            host.append((_LIGHT, _LIGHT_VALUES * _QUADRATURE_POINTS[size.order] * FLOAT64_BYTES * size.elements))
        names.update(pairs=pairs, n_basis=basis)
        method = _eigen_method(settings_values, context, size, names)
    elif study == FREQUENCY_RESPONSE_STUDY:
        names['factor'] = solver_item('linear', 'factor of the driven film')
        solid = _driven_solid(context, mesh)
        films = _driven_cases(context)[0] if solid else 1
        heated = _heated_solid(context, mesh)
        host.append((names['factor'], films * linear_bytes(
                         size.points, complex_values=damped, symmetric=not damped, waves=True) if heated < 2 else
                     _heated_factor_bytes(size, heated)))
        if solid:
            host.append((_SHAPES, 2 * _DRIVEN_SHAPES * solid * FLOAT64_BYTES))
        method = _response_method(settings_values, context, size, names)
    elif study == TIME_DEPENDENT_STUDY and not _still(context):
        names['factor'] = 'band factor of a time step' if size.on_curve else solver_item('linear', 'factor of a time step')
        host += [(_STEP_BLOCKS, 14 * FLOAT64_BYTES * size.elements * size.local ** 2
                  + 8 * FLOAT64_CSR_ENTRY_BYTES * size.entries),
                 (names['factor'], 2 * _BAND_ROWS * FLOAT64_BYTES * size.unknowns if size.on_curve
                  else linear_bytes(size.points, symmetric=False, waves=True))]
        heated = _heated_solid(context, mesh) if _light_in_time(context) else 0
        if heated > 1:
            names['solid'] = _SOLID_FACTOR
            entries, stored = _solid_factor(heated, mesh)
            host.append((_SOLID_FACTOR, superlu_host_bytes(entries, heated, stored, complex_values=False)))
        if _solid_in_time(context):              # shapes, border and, over a flow, their values and slopes
            values = 12 * _flowing(context) + bool(_solves_temperature(context))                 # and what it takes up
            host.append((_SHAPES, _MODES_IN_TIME * FLOAT64_BYTES * (
                10 * size.points + values * _QUADRATURE_POINTS[size.order] * size.elements)))
        method = _time_method(settings_values, context, size, names)
    else:
        method = SolveMethod((*_static_steps(size, names, context, last=True),), set_up=_set_up(size), **_teaching())
    return MemoryEstimate.from_items(((f'film element state ({len(STATE_FIELD_NAMES)} x float32)',
                                       len(STATE_FIELD_NAMES) * FLOAT32_BYTES * grid),),
                                     host_items=tuple(host), methods=(method,),
                                     # released by the end of the search for waves
                                     host_search_labels=[names[name] for name in ('factor', 'basis', 'warm')
                                                         if name in names and _solves_modes(context)])


def time_estimate(settings_values, mesh, context) -> te.TimeEstimate:
    """Newton iterations of the static thickness (one factorisation, two solves each), then one shift-invert search, one
    factorisation per frequency on 2 n unknowns, or a few solves per time step."""
    size, study = FilmSize(settings_values, mesh, context), context.study.type
    solves, _, _ = context.static_solves()
    if (_coupled(context) and study in OPTOMECHANICAL_STUDIES
            and enabled(context.physics_spec, _OPTICAL_DEFORMATION)):
        solves += 1                             # without and with the light
    if _flowing(context):
        solves += 1                             # the film without the pressure of the flow
    if (context.physics_spec.settings or {}).get('hole_filling') == AUTOMATIC:
        solves *= 2                             # again once holes changed their state
    if _steady_light(context):
        solves += _STEADY_ROUNDS
    iterations = solves * _NEWTON_ITERATIONS_GUESS
    blocks = float(size.elements * size.local ** 2 * FLOAT64_BYTES)
    quadrature = float(size.elements * _QUADRATURE_POINTS[size.order] * FLOAT64_BYTES)
    items = [te.TimeItem(STATIC_ITEM, 'assembly', iterations, 'guess',
                         (te.HostStream(3 * _STREAM_PASSES * blocks + 40 * quadrature), numpy_calls(120)),
                         counter=('solvers', context.name, 'counters', 'newton_iterations'))]
    scale = 1.0 if size.on_curve else FEM_FILL_FACTOR
    common = {'dimensions': 2, 'factor_scale': scale, 'solve_scale': scale}
    host = {} if linear_solver_cudss(context.solvers) else {'backend': 'cpu'}
    waves = _solves_modes(context) or study == FREQUENCY_RESPONSE_STUDY
    if waves:
        items.append(te.TimeItem(WAVE_ASSEMBLY_ITEM, 'assembly', 1.0, 'exact',
                                 (te.HostStream((12 if size.fields == 2 else 36) * _STREAM_PASSES * blocks
                                                + 60 * quadrature), numpy_calls(300))))
    if _steady_light(context) and _heated_solid(context, mesh) > 1:
        grid = float(_heated_solid(context, mesh)), 3 if mesh.kind == TETRAHEDRON_MESH else 2, False
        items.append(te.TimeItem(
            STEADY_LIGHT_ITEM, 'iteration', _STEADY_ROUNDS, 'guess',
            (te.HostStream(36.0 * _STREAM_PASSES * FLOAT64_BYTES * grid[0]), numpy_calls(300),
             (2.0, te.HostLU(*grid)), (6.0, te.HostSolve(*grid)))))
    if _coupled(context):
        items.append(te.TimeItem(LIGHT_ITEM, 'assembly', 1.0, 'exact',
                                 (te.HostStream(4.0 * _LIGHT_VALUES * quadrature), numpy_calls(400))))
    if _flowing(context):
        planar = not _ring_flow(context)
        # a solve: both triangles once, and the logarithm of every vortex and its image at every film point
        logs = 16.0 * quadrature * max(1, flow_sources(context.physics_spec, context.spec.source_folder))
        solves = _flow_solves(context) if planar else 1.0
        if _on_solid(context):                  # found once, then only read
            listed = _DRIFT_BYTES if enabled(context.physics_spec, VORTEX_TABLE_FEATURE) else 0.0
            logs += (_NEAR_BYTES + listed) * flow_sources(context.physics_spec, context.spec.source_folder) / solves
        factor = _factor_bytes(size, _flow_points(size, context)) if planar else 0
        items.append(te.TimeItem(FLOW_ITEM, 'solve', solves, 'guess',
                                 (te.HostStream(2.0 * factor + logs), numpy_calls(150))))
    if _over_solid(context):
        points = 2 * size.elements + 3
        items.append(te.TimeItem(CHART_ITEM, 'solve', _CHART_SOLVES_GUESS, 'guess', (
            te.HostStream(2.0 * _factor_bytes(size, points) + _CHART_VALUES * FLOAT64_BYTES * points),
            numpy_calls(400))))
    parts = []
    if _on_factor(context, size):   # the 'linear' role's items are those of the wave solves
        items.append(te.TimeItem(STATIC_FACTOR_ITEM, 'iteration', iterations, 'guess',
                                 (te.HostStream(4.0 * _factor_bytes(size, size.points)), numpy_calls(60))))
    if study == FREQUENCY_RESPONSE_STUDY:
        sweep = frequency_sweep_counts(context)
        damped, solid = _damped(context), _driven_solid(context, mesh)
        films, drives = _driven_cases(context) if solid else (1, 1)
        unknowns = size.unknowns + _heated_solid(context, mesh)
        if enabled(context.physics_spec, 'light_drive') and len(enabled(context.physics_spec, *DRIVE_FEATURES)) > 1:
            drives = 2                          # the light and the others
        if solid:
            items.append(te.TimeItem(
                WALL_ITEM, 'frequency', sweep['points'], 'exact',
                (te.HostStream(drives * (_DRIVEN_VALUES * quadrature + 2.0 * _DRIVEN_SHAPES * FLOAT64_BYTES * solid)),
                 numpy_calls(600 + 300 * drives))))
        parts.append(context.solver_work(
            'linear', unknowns=float(unknowns), nnz=float(size.fields ** 2 * size.entries * unknowns / size.unknowns),
            value_bytes=16 if damped else 8,
            solves=drives * sweep['solves'], solves_kind=sweep['solves_kind'], rhs=1.0 if damped else 2.0,
            factorizations=films * sweep['factorizations'], factorizations_kind=sweep['factorizations_kind'],
            plan_reused=True, **common, **host))
    elif study == TIME_DEPENDENT_STUDY and not size.on_curve and not _still(context):
        parts.append(context.solver_work(
            'linear', unknowns=float(size.unknowns), nnz=float(4 * size.entries), value_bytes=8,
            solves=_STEP_ITERATIONS + _STEP_FACTORS * _MODES_IN_TIME * _solid_in_time(context),
            solves_kind='guess', factorizations=_STEP_FACTORS, factorizations_kind='guess', per_step=True,
            factorizations_per_step=True, plan_reused=True, **common, **host))
    else:
        parts.append(context.solver_work(
            'linear', unknowns=float(size.points), nnz=float(size.entries), value_bytes=8, solves=2.0 * iterations,
            solves_kind='guess', factorizations=iterations, factorizations_kind='guess', plan_reused=True, **common,
            **host))
    if _solves_modes(context):
        cudss = eigen_factorization(context.solvers) in CUDSS_FACTORIZATIONS
        # the splitting table: the waves at rest, on an outline also those of the reversed flow
        split = bool(enabled(context.physics_spec, *SPLITTING_FEATURES))
        # light that waves turn around, driven: the waves against the flow (optomechanics.opposite_waves)
        against = float(split and _ring_flow(context)) + float(
            study == QUANTUM_NOISE_STUDY and _ring_flow(context) and _flowing(context) and any(
                isinstance(feature.params, dict) and feature.params.get('scattering') == 'counter_propagating'
                for feature in enabled(context.physics_spec, COUPLING_FEATURE)))
        shift_work, wanted = eigen_search_counts(context)            # one search per shift of a band
        searches = (1.0 + split + against) * shift_work['solves']
        parts.append(context.solver_work(
            'eigen', unknowns=float(size.unknowns), nnz=float(size.fields ** 2 * size.entries),
            value_bytes=16 if _damped(context) else 8, applications_per_basis=APPLICATIONS_PER_BASIS[size.fields],
            eigenpairs=_pairs(settings_values, context), solves=searches, factorizations=searches,
            factorizations_kind=shift_work['factorizations_kind'],
            symmetric=not _damped(context),
            **{**common, 'solve_scale': scale * (1.0 if size.on_curve else _FILLED_NODES[size.fields])},
            **({} if cudss else {'backend': 'cpu'})))
        if _warm_solid(context):                 # thermal.own_frequencies
            solve = te.HostSolve(float(size.unknowns), 2, True, scale=2.0 * scale)
            items.append(te.TimeItem(
                OWN_FREQUENCY_ITEM, 'iteration', wanted, 'guess',
                (te.HostStream(36.0 * _STREAM_PASSES * blocks + 60.0 * quadrature), numpy_calls(300),
                 te.HostLU(float(size.unknowns), 2, True, scale=scale), (4.0, solve))))
        heated = _heated_solid(context, mesh)
        if heated:                               # warm_solid.settled: about 2 factorisations a wave
            grid = float(size.unknowns + heated), 3 if mesh.kind == TETRAHEDRON_MESH and heated > 1 else 2, True
            items.append(te.TimeItem(
                WARM_SOLID_ITEM, 'iteration', wanted + against * (wanted + _EXTRA_MODES), 'guess',
                (te.HostStream(36.0 * _STREAM_PASSES * blocks * grid[0] / size.unknowns + 60.0 * quadrature),
                 numpy_calls(400), (2.0, te.HostLU(*grid)), (6.0, te.HostSolve(*grid, scale=2.0)))))
        if _light_heats(context) and _flowing(context) and not _ring_flow(context):          # thermal.left_vectors
            grid = float(size.unknowns + heated), 3 if mesh.kind == TETRAHEDRON_MESH and heated > 1 else 2, True
            items.append(te.TimeItem(LEFT_VECTOR_ITEM, 'iteration', wanted, 'guess',
                                     (numpy_calls(200), te.HostLU(*grid), (4.0, te.HostSolve(*grid)))))
    limit, missing = math.inf, ()
    if _still(context):
        limit = still_step(context.spec, context.registry, context.parameters, context.physics_spec, settings_values)
    elif study == TIME_DEPENDENT_STUDY:
        band = 4.0 * _BAND_ROWS * FLOAT64_BYTES * size.unknowns if size.on_curve else 0.0          # factor and solves
        warm = _solves_temperature(context)
        items.append(te.TimeItem(STEP_ITEM, 'iteration', _STEP_ITERATIONS, 'guess',
                                 (te.HostStream(6.0 * blocks + (90.0 + warm * _HEAT_PASSES) * quadrature + band),
                                  numpy_calls(110 + warm * _HEAT_CALLS)), per_step=True,
                                 counter=('solvers', context.name, 'counters', 'step_iterations')))
        if _solid_in_time(context):
            items.append(te.TimeItem(WALL_ITEM, 'iteration', _STEP_ITERATIONS, 'guess', (
                te.HostStream(40.0 * quadrature + 8.0 * _MODES_IN_TIME * FLOAT64_BYTES * size.points), numpy_calls(70)),
                per_step=True))
        if enabled(context.physics_spec, SWING_FEATURE):                                         # vortices.response_at
            grid = float(size.unknowns), 2, False
            items.append(te.TimeItem(SWING_ITEM, 'solve', 1.0, 'exact', (
                te.HostStream(12.0 * _STREAM_PASSES * blocks + 60.0 * quadrature), numpy_calls(400),
                te.HostLU(*grid, scale=scale), (4.0 * _SWING_WAVES, te.HostSolve(*grid, scale=scale)))))
        heated = _heated_solid(context, mesh) if _light_in_time(context) else 0
        if heated:                               # light_in_time.LightHeat._settle, beside the temperature of the film
            rounds = _STEP_ITERATIONS * _SOLID_ROUNDS
            work = (te.HostStream(rounds * 60.0 * quadrature), numpy_calls(rounds * 60))
            items.append(te.TimeItem(SOLID_ITEM, 'iteration', 1.0, 'guess', work if heated == 1 else (
                *work, (rounds, te.HostSolve(float(heated), 2))), per_step=True))
        limit = _expected_step(settings_values, mesh, context)
        if not math.isfinite(limit):
            missing = ('automatic time step (the thickness of the film is not known before the run)',)
    return te.combine((te.TimeEstimate(tuple(items), not_estimated=missing, dt_limit=limit), *parts))


# ---- solve methods (core.solve_method: TeX subset) ----
_SYMBOLS = (('h', 'film thickness at rest'), (r'\eta', 'thickness change of the wave'),
            (r'\phi', 'velocity potential: the superfluid flows with grad phi'),
            (r'\alpha', 'van der Waals coefficient of the solid'), ('V', 'other potentials per mass (height, pressure)'),
            (r'\mu_{0}', 'chemical potential, the same everywhere on a connected film'),
            (r'\sigma', 'surface tension'), (r'\rho, \rho_{s}', 'density of the liquid and of its superfluid part'),
            ('f', 'restoring force per mass and thickness, 3 alpha / h^4'))
_NOTATION = PencilNotation(r'\mathbf{K}', r'\mathbf{B}',
                           'the stiffness blocks (flow, surface) and the block that couples the two fields',
                           r'\sigma_{t}', 'the target, 2 pi times the target frequency', r'\omega',
                           'an angular frequency of the film', 'sigma')


def _teaching() -> dict:
    return dict(equation=(r'V - \frac{\alpha}{h^{3}} - \frac{\sigma}{\rho} \nabla^{2} h &= \mu_{0} \\ \rho '
                          r'\frac{\partial \eta}{\partial t} &= -\nabla \cdot \left( \rho_{s} h \nabla \phi \right) \\ '
                          r'\frac{\partial \phi}{\partial t} &= -f \eta + \frac{\sigma}{\rho} \nabla^{2} \eta'),
                symbols=_SYMBOLS)


def _set_up(size) -> str:
    return (f'The film is a surface: up to {size.elements:,} elements with {size.points:,} points carry its thickness and '
            'its velocity potential. The build finds the coated surface and its substrate.')


def _static_steps(size, names, context, last=False) -> tuple:
    """Newton step of the static thickness; last: a stationary study (priced by the 'linear' role)."""
    response = _on_factor(context, size)
    labels = time_item_labels(resolved_back_end(context.solvers) or 'scipy_splu')
    step = MethodStep(
        'static', 'Find the film at rest (damped Newton iteration)',
        f'The thickness at {size.points:,} points is corrected until the chemical potential is the same everywhere; each '
        'round solves one sparse system, a second right-hand side keeps the volume. A uniform film needs one round.',
        role='linear', terms=('damped_newton', 'galerkin_elements'),
        creates=(HeldObject(_GEOMETRY), HeldObject(names['static'], until='static')),
        work=(STATIC_ITEM, STATIC_FACTOR_ITEM) if response else (STATIC_ITEM, labels['factorisations'],
                                                                 labels['solves']),
        also_work=() if response else labels['factor_extras'], diagram='newton:damped=yes',
        equation=(r'\left( f_{k} - \frac{\sigma}{\rho} \nabla^{2} \right) \delta h = \mu_{0} - V + '
                  r'\frac{\alpha}{h_{k}^{3}} + \frac{\sigma}{\rho} \nabla^{2} h_{k}, \quad h_{k+1} = h_{k} + \delta h'),
        symbols=(('h_{k}', 'thickness after k rounds'), (r'\delta h', 'its correction'),
                 (r'f_{k}', 'restoring force 3 alpha / h^4 at that thickness'),
                 (r'\mu_{0}, V, \sigma, \rho, \alpha', 'as in the set-up')))
    if not last:
        return (step,)
    return (step, *_flow_steps(context), MethodStep('fields', 'Write the thickness to the mesh',
                             'The thickness becomes the shown field; the film table lists volume, sound speed and '
                             'lengths.', creates=(_MATRICES, _VECTORS)))


def _flow_steps(context) -> tuple:
    """The steady flow of vortices and persistent currents (vortices, vortex_flow)."""
    if not _flowing(context):
        return ()
    if _ring_flow(context):
        return (MethodStep(
            'flow', 'Add the steady flow around the axis',
            'The circulation of the currents and vortices inside each radius gives the speed there. Its pressure thins the '
            'film, and it carries the waves along.', work=(FLOW_ITEM,),
            equation=r'v_{0} = \frac{\kappa n(r)}{2 \pi r}',
            symbols=((r'\kappa', 'circulation quantum h / m_4'), ('n(r)', 'circulation quanta inside the radius r'))),)
    solid = _on_solid(context)
    return (MethodStep(
        'flow', 'Find the steady flow of the vortices (stream function)',
        'On the film at rest, solved once without the flow, one sparse system gives the flow that goes along every film edge '
        'and has the wanted circulation around holes. The whirl next to each vortex is added in closed form. The pressure '
        'of the flow then thins the film, and the flow carries the waves along.'
        + (' Elements near a vortex are halved for this system until edges, corners and the far side of the solid are '
           'resolved.' if solid else ''),
        terms=('galerkin_elements',), creates=(solver_item('linear', _FLOW_FACTOR),), work=(FLOW_ITEM,),
        equation=(r'\nabla \cdot \left( \frac{1}{\rho_{s} h} \nabla \psi \right) = \kappa \sum_{i} n_{i} \delta_{i}, \quad '
                  r'\rho_{s} h \mathbf{v}_{0} = ' + (r'\mathbf{n}' if solid else r'\hat{\mathbf{z}}')
                  + r' \times \nabla \psi'),
        symbols=((r'\psi', 'stream function: the flow follows its contour lines'),
                 (r'\kappa', 'circulation quantum h / m_4'), ('n_{i}', 'quantum number of vortex i'),
                 *(((r'\mathbf{n}', 'direction out of the solid'),) if solid else ()),
                 (r'\rho_{s}, h', 'as in the set-up'))), *_over_solid_steps(context))


def _over_solid_steps(context) -> tuple:
    """vortex_motion_surface.SurfaceMotion."""
    if not _over_solid(context):
        return ()
    return (MethodStep(
        'motion', 'Follow the vortices over the solid',
        'Every vortex goes with the flow of all others at its place and slides across it by friction. The bent film around it '
        'is laid out flat (keeping angles), where its own whirl is known in closed form; the same sparse factor gives the rest '
        'of the flow for every new place. Steps are as long as the wanted accuracy allows and end where a vortex meets an edge, '
        'a pinning site or another vortex.',
        terms=('galerkin_elements',), creates=(solver_item('linear', _CHART_FACTOR),), work=(CHART_ITEM,),
        equation=(r'\dot{\mathbf{x}}_{i} = (1 - \alpha_{t}) \mathbf{v}_{i} - \alpha s_{i} \, \mathbf{n} \times '
                  r'\mathbf{v}_{i}'),
        symbols=((r'\mathbf{x}_{i}', 'place of vortex i'), ('s_{i}', 'its sense, + 1 or - 1'),
                 (r'\mathbf{v}_{i}', 'velocity of the superfluid that carries it, without its own whirl'),
                 (r'\alpha, \alpha_{t}', 'friction and transverse friction of the feature'),
                 (r'\mathbf{n}', 'direction out of the solid'))),)


def _assemble_step(size) -> MethodStep:
    return MethodStep(
        'assemble', 'Turn the wave equations into matrices (finite elements)',
        f"{'Quadratic' if size.order == 2 else 'Linear'} elements link the thickness change and the velocity potential of "
        f'each point to its neighbours: {size.unknowns:,} unknowns about the film at rest.',
        terms=('galerkin_elements',), creates=(_MATRICES,), work=(WAVE_ASSEMBLY_ITEM,),
        equation=(r'L_{ij} &= \int \rho_{s} h \nabla \varphi_{i} \cdot \nabla \varphi_{j} \, dA \\ A_{ij} &= \int \rho f '
                  r'\varphi_{i} \varphi_{j} + \sigma \nabla \varphi_{i} \cdot \nabla \varphi_{j} \, dA \\ M_{ij} &= \int '
                  r'\rho \varphi_{i} \varphi_{j} \, dA'),
        symbols=((r'\varphi_{i}', 'shape function of point i'), ('L_{ij}', 'flow energy (kinetic)'),
                 ('A_{ij}', 'surface energy: van der Waals attraction and surface tension'),
                 ('M_{ij}', 'mass per thickness: couples thickness and potential'),
                 (r'\rho, \rho_{s}, h, f, \sigma', 'as in the set-up')),
        diagram='fem_p2' if size.order == 2 else 'fem_p1')


def _temperature_steps(size) -> tuple:
    """The third field of a film_temperature feature (thermal)."""
    if size.fields == 2:
        return ()
    return (MethodStep(
        'temperature', 'Add the temperature of the film',
        'Superfluid that leaves a place takes no heat along, so the rest gets warmer; warm helium evaporates, heats '
        'the solid and pulls superfluid back. This makes the matrix complex and unsymmetric.',
        equation=(r'\left( \rho h c + C_{s} \right) \frac{\partial \theta}{\partial t} &= T_{0} s \nabla \cdot '
                  r'\left( \rho_{s} h \nabla \phi \right) - L J - G \theta + q \\ '
                  r'J &= K \left( f \eta + \frac{L}{T_{0}} \theta \right)'),
        symbols=((r'\theta', 'temperature change of the film'), ('T_{0}', 'temperature of the film at rest'),
                 ('c, s', 'specific heat and entropy per mass of the liquid'),
                 ('C_{s}', 'heat capacity per area of its surface, 0 with a typed specific heat'),
                 ('J', 'mass that evaporates per area and time'), ('L', 'latent heat'),
                 ('K', 'speed of evaporation, from the kinetic theory of the gas'),
                 ('G', 'thermal conductance to the solid and the gas'), ('q', 'heat brought in by a heat drive'),
                 (r'\rho, \rho_{s}, h, f, \eta, \phi', 'as in the set-up'))),)


def _steady_light_step(context) -> tuple:
    """light_rest.LightRest."""
    if not _steady_light(context):
        return ()
    return (MethodStep(
        'rest', 'Bring solid and film to rest in the light',
        'The heat of steady_photons warms the solid and the film. Their temperatures, the conductivity of the solid '
        'and the thickness of the film are found in turn until none changes any more. The waves take the helium of the '
        'mean temperature of the film.',
        work=(STATIC_ITEM, STEADY_LIGHT_ITEM),
        equation=r'\left. k \frac{\partial T_{s}}{\partial n} \right|_{film} = G \left( T - T_{s} \right), \quad '
                 r'G \left( T_{s} - T \right) + f = q_{ev}(T)',
        symbols=(('T_{s}, T', 'temperature of solid and film'), ('k, G', 'conductivity, conductance to the film'),
                 ('f', 'light absorbed at the surface that goes to the film'),
                 ('q_{ev}', 'heat that evaporation takes'))),)


def _warm_step(names) -> tuple:
    """warm_solid.WarmSolid.settled."""
    if 'warm' not in names:
        return ()
    return (MethodStep(
        'warm', 'Solve each wave again with the temperature of the solid',
        'The film warms the solid under it and the solid the film. The temperature of the solid is one more field in '
        'the matrices; each wave found is the start of a few solves with them, until its frequency no longer changes.',
        creates=(names['warm'],), work=(WARM_SOLID_ITEM,),
        equation=(r'C_{T} \frac{\partial \vartheta}{\partial t} = \nabla \cdot \left( k \nabla \vartheta \right) + q, '
                  r'\quad \left. k \frac{\partial \vartheta}{\partial n} \right|_{film} = G \left( \theta - '
                  r'\vartheta \right)'),
        symbols=((r'\vartheta', 'temperature change of the solid'),
                 ('C_{T}, k', 'its heat capacity per volume, conductivity'),
                 ('q', 'heat of the absorbed light, if there is any'),
                 ('G', 'thermal conductance between film and solid'),
                 (r'\theta', 'temperature change of the film'))),)


def _eigen_method(settings_values, context, size, names) -> SolveMethod:
    target = float(settings_values['target_frequency'])
    wanted = wanted_resonances(study_values(context.spec, context.registry, context.parameters))
    study = study_values(context.spec, context.registry, context.parameters)
    asked = f'the {wanted} nearest {target:.6g} Hz' if target > 0.0 else f'the {wanted} lowest'
    if band_searched(study):
        asked = (f"every wave from {study['frequency_min']:.6g} to {study['frequency_max']:.6g} Hz, {wanted} around "
                 'each of several shifts until their windows cover the range')
    eigen, damped = (context.solvers or {}).get('eigen'), _damped(context)
    search = MethodStep(
        'transform', f'What is searched: {asked}',
        'A resonance is a motion the matrices only rescale. Every wave appears twice, at +omega and -omega; a constant '
        'potential moves nothing and is taken out.',
        role='eigen', terms=('eigenvector', 'shift_invert'),
        equation=(r'\mathbf{K} \mathbf{x} = \omega \mathbf{B} \mathbf{x}, \quad \mathbf{K} = \left[ L, A \right], \quad '
                  r'\mathbf{x} = \left( \hat{\phi}, \hat{\eta} \right)'),
        symbols=((r'\mathbf{K}', 'the two stiffness blocks L and A on the diagonal'),
                 (r'\mathbf{B}', 'the mass matrix M off the diagonal: potential and thickness drive each other'),
                 (r'\hat{\phi}, \hat{\eta}', 'potential and thickness change of the wave, a quarter period apart'),
                 (r'\omega', 'angular frequency, 2 pi f')))
    factorise, iterate = shift_invert_steps(
        'eigen', eigen_factorization(context.solvers, size.unknowns, not damped), unknowns=size.unknowns,
        symmetric=not damped, wanted='the waves near the target', n_wanted=names['pairs'], n_basis=names['n_basis'],
        lanczos=False, tolerance=float(eigen.values.get('tolerance', 0.0)) if eigen else 0.0, factor=(names['factor'],),
        basis=(names['basis'],), until='check', notation=_NOTATION)
    check = MethodStep(
        'check', 'Combine and check the modes',
        'Modes at the same frequency are separated in a small problem; the search goes on until nothing nearer the target '
        'is missing. Kinetic and surface energy of each mode must agree: they give its effective mass.',
        role='eigen', terms=('rayleigh_quotient',), creates=(_VECTORS,))
    warm = () if not _warm_solid(context) else (MethodStep(
        'own', 'Solve each wave again at its own frequency',
        'How far the solid warms depends on the frequency. The matrices are built anew at the frequency of each wave, '
        'until it no longer changes.', work=(OWN_FREQUENCY_ITEM,)),)
    light = () if not _coupled(context) else (MethodStep(
        'light', 'Weigh each wave with the light on the surface',
        'The solved light is read just outside the coated surface; its strength there times the thickness change of a wave, '
        'added up over the film, is the change of the light frequency. '
        + ('Where thicker and thinner places cancel, or the film is still where the light is, the light sees nothing: '
           'the result light_coupling says which.' if context.spec.study.type == EIGENFREQUENCY_STUDY else
           'A deformation by light enters the film at rest first.'),
        creates=(_LIGHT,), work=(LIGHT_ITEM,)),)
    turned = _flowing(context) and not _ring_flow(context)
    heat = () if not _light_heats(context) else (MethodStep(
        'heat', 'Compare the heat of the light with its pressure',
        'A wave is pushed by heat where the heat meets its own temperature. That product, over the product of the '
        'light and its thickness change, is the force of the heat in units of radiation pressure. '
        + ('In a flow that is not around an axis, temperature and thickness change are those of the wave in the '
           'reversed flow, found with one more factorisation per wave.' if turned else 'No further solve is needed.'),
        work=(LEFT_VECTOR_ITEM,) if turned else (),
        equation=(r'\zeta = -j \frac{\omega_{L} \kappa_{abs}}{T_{0} \omega} \frac{\int q_{1} \vartheta \, dV}'
                  r'{\int G_{1} \eta \, dA}'),
        symbols=((r'\zeta', 'heat_in_phase - j heat_delayed'), (r'\omega_{L}', 'frequency of the light'),
                 (r'\kappa_{abs}', 'part of its linewidth that is absorbed'), ('q_{1}', 'heat of one absorbed watt'),
                 ('G_{1}', 'shift of the light per film thickness and area'), ('T_{0}', 'temperature at rest'),
                 (r'\omega, \eta, \vartheta', 'frequency, thickness and temperature change of the wave'))),)
    return SolveMethod((*_static_steps(size, names, context), *_steady_light_step(context), *_flow_steps(context),
                        _assemble_step(size), *_temperature_steps(size), search,
                        factorise, iterate, check, *warm, *_warm_step(names), *light, *heat),
                       set_up=_set_up(size), **_teaching())


def _joint_steps(context) -> tuple:
    """A film driven together with the solid under it (driven_wall)."""
    if not any(coupling.enabled and coupling.type == MOTION_COUPLING and coupling.target == context.physics_spec.name
               for coupling in context.spec.couplings):
        return ()
    return (MethodStep(
        'solid', 'Add the solid that vibrates under the film',
        'The motion of the solid is a sum of its vibration modes in the band and of its answers to each drive in the '
        'middle of it. Their amplitudes are further unknowns of the film. What this sum leaves out is computed at '
        'every frequency from the forces on all nodes, and added to it where it counts.',
        creates=(_SHAPES,), work=(WALL_ITEM,),
        equation=r'\mathbf{u} = \sum_{j} a_{j} \mathbf{U}_{j}, \quad '
                 r'\left( \mathbf{K}_{s} - \omega^{2} \mathbf{M}_{s} \right) \mathbf{u} = \mathbf{f} '
                 r'+ \mathbf{F}(\phi, \eta, \mathbf{u})',
        symbols=((r'\mathbf{u}', 'displacement of the solid'),
                 (r'\mathbf{U}_{j}, a_{j}', 'shapes and their amplitudes'),
                 (r'\mathbf{K}_{s}, \mathbf{M}_{s}', 'stiffness and mass of the solid'),
                 (r'\mathbf{f}', 'forces of the drives'), (r'\mathbf{F}', 'force of the helium on the solid'),
                 (r'\phi, \eta', 'as in the set-up'))),)


def _light_loop_step(context) -> tuple:
    """light_heating.closed_loop."""
    if not enabled(context.physics_spec, 'light_drive'):
        return ()
    return (MethodStep(
        'loop', 'Close the loop of light and film',
        'The film is solved once for the push of one photon, pressure and heat, and once for the other drives. Its '
        'waves shift the light resonance, the shift changes the number of photons, and that number is the push. The '
        'loop is one number at every frequency.',
        equation=(r'\delta n = \frac{\bar{n} \left( \chi \, \delta \omega_{0} + \chi_{m} m \right)}'
                  r'{1 - \bar{n} \chi H}, \quad \delta \omega_{c} = \delta \omega_{0} + H \, \delta n'),
        symbols=((r'\delta n, \bar{n}', 'change of the number of photons and its mean'),
                 (r'\delta \omega_{c}', 'shift of the light resonance'),
                 (r'\delta \omega_{0}', 'the part of the other drives'), ('H', 'shift of the resonance per photon'),
                 (r'\chi, \chi_{m}', 'answers of the light to a shift and to a change of the laser power'),
                 ('m', 'modulation of the laser power'))),)


def _response_method(settings_values, context, size, names) -> SolveMethod:
    study = study_values(context.spec, context.registry, context.parameters)
    steps = frequency_sweep_steps(
        'linear', resolved_back_end(context.solvers) or 'scipy_splu', study=study, symmetric=not _damped(context),
        solution='One solve gives the complex thickness change and velocity potential of every point.',
        factor=(names['factor'],))
    fields = MethodStep('fields', 'Write the wave to the mesh',
                        'The thickness change of a shown frequency is the result you plot; probes record every frequency.',
                        creates=(_VECTORS,))
    return SolveMethod((*_static_steps(size, names, context), *_steady_light_step(context),
                        *_flow_steps(context), _assemble_step(size),
                        *_temperature_steps(size), *_joint_steps(context), *steps, *_light_loop_step(context),
                        fields),
                       set_up=_set_up(size), **_teaching())


def _heats_solid(context) -> bool:
    """light_heating with a solid that has a temperature of its own."""
    return any((feature.params or {}).get('absorption_rate') != 0.0
               and ((feature.params or {}).get('heat_physics')
                    or (feature.params or {}).get('solid_heat_capacity') is not None)
               for feature in enabled(context.physics_spec, LIGHT_HEATING_FEATURE))


def _time_method(settings_values, context, size, names) -> SolveMethod:
    """nonlinear.FilmTimeStepper: the factor of a curve is its own band solve, else the 'linear' role's."""
    solution = 'One solve corrects the thickness and the potential of every point.'
    advance = MethodStep(
        'advance', 'Set up a time step of the full film (Newton iteration)',
        'Thickness and potential at the end of a step follow from the flow and the pressure halfway, for waves of any '
        'height. The means are chosen so that energy and volume are kept, whatever the step length.'
        + (' What evaporates in a step is booked in both.' if enabled(context.physics_spec, EVAPORATION_FEATURE) else '')
        + (' The temperature of every point is solved within the same iteration.' if _solves_temperature(context) else '')
        + (' The light follows the film at once: its number of photons, its push and its heat are those of the same '
           'iteration.' if _light_in_time(context) else '')
        + (' On a line the matrix has a few diagonals only and is solved at once.' if size.on_curve else ''),
        terms=('newton', 'galerkin_elements'), creates=(_MATRICES, _VECTORS, _STEP_BLOCKS)
        + ((names['factor'],) if size.on_curve else ()), work=(STEP_ITEM,),
        equation=(r'\rho \frac{h^{1} - h^{0}}{\Delta t} &= -\nabla \cdot \left( \rho_{s} \bar{h} \nabla \bar{\phi} \right) \\ '
                  r'\rho \frac{\phi^{1} - \phi^{0}}{\Delta t} &= -\frac{\Delta e}{\Delta h} - \rho \Gamma \bar{\phi}'),
        symbols=(('h^{0}, h^{1}', 'thickness before and after the step'),
                 (r'\phi^{0}, \phi^{1}', 'potential before and after the step'),
                 (r'\bar{h}, \bar{\phi}', 'their means'), (r'\Delta t', 'time step'),
                 (r'\Delta e, \Delta h', 'change of the energy per area over the step, change of the thickness'),
                 (r'\Gamma', 'rate of the linear damping'), (r'\rho, \rho_{s}', 'as in the set-up')))
    light = () if not _light_in_time(context) else (MethodStep(
        'light', 'Photons and heat of the step',
        'The film moves the light resonance under the standing laser line, the photons follow at once. Their number is '
        'averaged along the step, so that light without absorption neither feeds nor damps a wave. '
        + ('Film and solid warm together: what leaves one enters the other. ' if 'solid' in names or
           _heats_solid(context) else '')
        + ('Vortices move after the step, on the film as it is then; the dent that they carry along moves the resonance '
           'too. ' if moves_vortices(context.physics_spec) else '')
        + 'Repeated in every correction of the step until all agree.',
        terms=('newton',), creates=(names['solid'],) if 'solid' in names else (),
        work=(SOLID_ITEM,) if _heats_solid(context) else (),
        equation=(r'\bar{n} &= \frac{n_{m}}{s^{1} - s^{0}} \int_{s^{0}}^{s^{1}} \frac{ds}'
                  r'{1 + \left( 2 (\Delta - s) / \kappa \right)^{2}} \\ '
                  r'C_{s} \frac{\Theta^{1} - \Theta^{0}}{\Delta t} &= -K_{s} \bar{\Theta} + \bar{n} P + Q'),
        symbols=((r'\bar{n}, n_{m}', 'photons of the step, and with the resonance at the laser'),
                 ('s^{0}, s^{1}', 'shift of the resonance by the film before and after the step'),
                 (r'\Delta, \kappa', 'laser minus resonance of the film at rest, linewidth'),
                 (r'\Theta^{0}, \Theta^{1}, \bar{\Theta}', 'warming of the solid before and after the step, its mean'),
                 ('C_{s}, K_{s}', 'heat capacity of the solid and its conduction to the cold places'),
                 ('P, Q', 'absorbed power per photon, heat that comes from the film'), (r'\Delta t', 'time step'))),)
    solid = () if not _solid_in_time(context) else (MethodStep(
        'solid', 'Move the solid within the same step',
        'The solid moves in its vibration modes, each in two directions, as far as the time step resolves them. Its '
        'surface carries, tilts and stretches the film; flow and weight of the helium push back, and a vortex on its '
        'way hands it the momentum that the flow loses. One more solve per mode with each new matrix joins film and '
        'solid, so that the energy of both together is kept.',
        terms=('newton',), creates=(_SHAPES,), work=(WALL_ITEM,),
        equation=(r'\mathbf{M}_{a} \ddot{a} + \frac{d}{dt} \int m \mathbf{V} \cdot \mathbf{U} \, dA'
                  r' + \mathbf{K}_{a} a + \mathbf{C}^{T} \eta = F'),
        symbols=(('a', 'amplitudes of the vibration modes'), (r'\mathbf{U}', 'motion of the surface in each mode'),
                 (r'm, \mathbf{V}',
                  'moving mass per area and velocity of the superfluid, with the flow of the vortices'),
                 (r'\mathbf{M}_{a}, \mathbf{K}_{a}', 'mass of the modes with the helium they carry, their stiffness'),
                 (r'\mathbf{C}^{T} \eta', 'push of the thickness change (surface tension, weight)'),
                 ('F', 'loads and prescribed motion of the solid'))),)
    solves = () if size.on_curve else direct_solve_steps(
        'linear', resolved_back_end(context.solvers) or 'scipy_splu', symmetric=False, solution=solution,
        factor=(names['factor'],), factorised='when the waves have changed enough')
    read = () if not enabled(context.physics_spec, SWING_FEATURE) else (MethodStep(
        'swing', 'Read the swing of the solid',
        'After the run: the joint waves of film and solid at rest give the lines to look for and the splitting by the '
        'vortices at their places. Each line is cut out of the recorded motion with a sliding window, as two waves '
        'that '
        'run around in opposite senses; half the difference of their phases is the direction of the swing.',
        work=(SWING_ITEM,), equation=r'm \theta = \frac{1}{2} \left( \varphi_{+} - \varphi_{-} \right), \quad '
                                     r'm \frac{d \theta}{dt} = \pi \left( f_{+} - f_{-} \right)',
        symbols=((r'\theta', 'direction of the swing'), ('m', 'azimuthal order of the solid'),
                 (r'\varphi_{+}, \varphi_{-}', 'phases of the counter-clockwise and the clockwise wave'),
                 ('f_{+}, f_{-}', 'their frequencies'))),)
    return SolveMethod((*_static_steps(size, names, context), *_flow_steps(context), advance, *solid, *light, *solves, *read),
                       set_up=_set_up(size), **_teaching())
