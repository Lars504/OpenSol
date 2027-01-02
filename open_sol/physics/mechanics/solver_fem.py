"""Static 2D solid mechanics on a triangle mesh: vector Lagrange P2 (default, the
industry-standard quadratic) or P1 elements on the solid window elements, isoparametric on curved boundaries; plane
strain / plane stress / generalized plane strain or axisymmetric (r, z) whole rings; isotropic or anisotropic c_ij
(stiffness.ElementStiffness, per element: D12), thermal strain, initial stress, supports, tractions on outer faces /
lines / object outlines, pressure along the normal (edge_pressure.py), body forces; one factor of K per
assembly (system_fem.ElasticFEMSystem); vibration modes (modal.solve_modes; a
loss factor: damped modes; stress stiffening: K + K_sigma of the static state; a free body about a target > 0; an
elastic PML ring: radiation Q; an azimuthal order m >= 1 of the axisymmetric solid) and the elastic frequency response
with complex probes / reactions per frequency; strain / kinetic energy densities. Geometric nonlinearity
(planar plane strain / plane stress and axisymmetric): total-Lagrangian Newton with load steps,
reactions from the internal force, pencils on its tangent."""
import math
from types import SimpleNamespace

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, FACES, TRIANGLE_MESH
from ...core.damped_iteration import DampedIteration, DampingSettings
from ...core.harmonic_probe import HarmonicProbeRecord
from ...core.metric import ring_angle
from ...core.model_check import model_check_of
from ...core.monitors import FieldProbe
from ...core.solver_base import PhysicsSolver, ResultNotSolved, quasi_static_step
from ...fem.assembly import assemble_load, nodal_average, pattern_sum
from ...fem.dofs import bloch_prolongation, lagrange_dofs
from ...fem.elasticity import (AXIS_TOLERANCE, CENTROID, COMPONENTS, GUIDED_COMPONENTS, GUIDED_ROWS, StressField,
                               TangentAssembler, assemble_body_load, assemble_edge_traction,
                               assemble_elastic_stiffness_groups, assemble_guided_geometric_stiffness,
                               assemble_guided_mass, assemble_guided_stiffness, assemble_stress_load,
                               azimuthal_element_strains, element_strains, green_lagrange_strains,
                               guided_element_strains, initial_stress_force, local_dof_points)
from ...fem.elements import element_geometry, lagrange_basis
from ...fem.indicators import lagrange_at
from ...fem.mixed_elasticity import (assemble_pressure_terms, axis_pressure_dofs, nodal_pressure, pressure_at,
                                     pressure_space)
from ...fem.outline_fields import with_own_values
from ...fem.reduced_outputs import wants_fields
from ...fem.renderer import FEMFieldRenderer
from ...solvers.arpack_shift_invert import ArpackShiftInvertSolver
from .fields import (AZIMUTHAL_IMAG_FIELDS, DESIGN_FIELD, ENERGY_DENSITY_FIELDS, HARMONIC_IMAG_FIELDS, INPUT_ARRAYS,
                     OUTPUT_ARRAYS, PRESSURE_FIELDS, SOURCE_SLOTS, SWELLING_SLOT)
from .bath import triangle_mode_weights, triangle_resonance_quality
from .brillouin_drive import SolidDriveInputs
from .frequency_response import REACTION_WORK, FrequencyPoint
from .gas_film import FilmGeometry, harmonic_system
from .guided_modes import with_group_velocities
from .edge_pressure import EdgePressures
from .generalized_plane_strain import (BENDING_TERMS, condition_matrix, condition_targets, strain_term_values,
                                       terms_about_origin)
from .materials import (DENSITY_SCHEMA, EXPANSION_ARRAYS, LOSS_ARRAYS, MECHANICAL_SCHEMA, PRESTRESS_ARRAYS,
                        PRESTRESS_NAMES, SHEAR_COUPLING_ARRAYS, SHEAR_PHOTOELASTIC_SCHEMA, STIFFNESS_ARRAYS,
                        STIFFNESS_TENSOR_ARRAYS, VISCOELASTIC_ARRAYS)
from .modal import ModalPencil, MultiShiftModes
from .nonlinear_start import NonlinearStart
from .pml2d import DEFAULT_PML_REFLECTION, check_ring, elastic_pml_ring, ring_only_dofs, ring_wave_speed
from .plate_shell_dynamics import validated_check
from .reaction_history import record_reactions
from .renderer import SolidRenderer
from .fatigue import FATIGUE_FIELDS, fatigue_field, record_fatigue, reset_fatigue
from .modal_superposition import MODAL_FIELDS, modal_field, shown_modal_fields
from .safety import SAFETY_FIELDS, StressSamples, shown_field
from .solid_design import shown_design_fields
from .solver import (GENERALIZED_PLANE_STRAIN, GEOMETRIES, OUT_OF_PLANE_CONDITIONS, PLANE_STRAIN, PLANE_STRESS,
                     PhysicsDriveHooks, refuse_reduced_drive_columns)
from .solver_common import (MATERIAL_STATE_ARRAYS, PHASE_ONE_TEXT, FEMSolidCommon, HarmonicOperators,
                            _copy_or_none, host_array as _host, mixed_harmonic_operators)
from .structural_dynamics import DYNAMIC_FIELD_INFOS_2D, DYNAMIC_FIELDS_2D, DynamicSolid
from .stiffness import (HOOP_NAMES, OPERATOR_NAMES, ElementStiffness, check_plane_stiffness, element_stiffness,
                        elastic_stress, harmonic_stiffness_pair, operator_coefficients, plane_stress_strain,
                        thermal_coefficients, unit_operator_coefficients)
from .stress_measures import (STRESS_COMPONENTS_2D, STRESS_MEASURES_2D, measure_field, plane_measure,
                              refuse_missing_shear)
from .system_fem import ElasticFEMSystem
from .tangent_update import TangentPolicy
from .viscoelastic import (DISPLACEMENT, FORMULATIONS, MIXED, element_moduli, group_indices, member_mask,
                           parameter_groups)

DISCRETIZATIONS ={'quadratic': 2, 'linear': 1}   # setting discretization -> Lagrange order
_IMAG_FIELDS = HARMONIC_IMAG_FIELDS + AZIMUTHAL_IMAG_FIELDS   # Im u (u_z_im: the U_phi amplitude of an order m >= 1)
_CENTROID_FIELDS = ENERGY_DENSITY_FIELDS + PRESSURE_FIELDS    # derived display fields kept outside state() per element
# c_ij entries an isotropic C fills (a set one counts even at 0; the shear couplings only when != 0)
_ISOTROPIC_PATTERN = tuple(name for name in STIFFNESS_TENSOR_ARRAYS if name not in SHEAR_COUPLING_ARRAYS)


class _ElementFields:
    """Per-element float32 outputs (element-centroid values, 0 off the solid) and the coupled / applied inputs, on the
    domain's array module: the state() arrays (shape (n_elements,), like a P0 field)."""

    def __init__(self, n_elements, xp):
        self.shape = (int(n_elements),)
        for name in OUTPUT_ARRAYS + INPUT_ARRAYS:
            setattr(self, name, xp.zeros(self.shape, dtype=DTYPE))
        self.swelling_strain = None   # coupled slot fields.SWELLING_SLOT (FEMSolidCommon._slot_array)


# output groups of the shown solution, each computed on its first read (_ensure_outputs, as in 3D): displacement
# (dof values and centroid interpolation, cheap) and strain / stress / energy (element points of the solid). An
# eigenfrequency study selects every mode for its snapshots, which mostly store u_abs only.
_PRIMARY_OUTPUTS = ('u_x', 'u_y', 'u_z', 'u_abs')
_OUTPUT_GROUPS = {'primary': _PRIMARY_OUTPUTS + _IMAG_FIELDS,
                  'derived': tuple(name for name in OUTPUT_ARRAYS if name not in _PRIMARY_OUTPUTS)
                  + _CENTROID_FIELDS}


def _restricted(stiffness, elements) -> ElementStiffness:
    """ElementStiffness of mesh elements as (m, 1) columns (broadcast against (m, q) point values)."""
    return ElementStiffness({name: values[elements][:, None] for name, values in stiffness.values.items()},
                            np.asarray(stiffness.solid)[elements][:, None], stiffness.anisotropic, stiffness.monoclinic)


class SolidMechanicsFEMPhysics(DynamicSolid, PhysicsDriveHooks, FEMSolidCommon, MultiShiftModes, PhysicsSolver):
    """2D static elasticity on a fem.domain.TriangleDomain (window elements; the PML layer ring is void unless pml_faces
    make it an elastic PML: eigenfrequency and frequency response, stretched at target_frequency): host float64 solve,
    state() arrays per element (centroid values), display fields by fem_field (P1 / P2 nodal: displacement exact, strain
    / stress / energy densities smoothed by nodal averaging over the solid elements). azimuthal_order m >= 1
    (axisymmetric; eigenfrequency, and frequency response driven by prescribed displacements): the amplitudes (U_r, U_z,
    U_phi) of u_r, u_z ~ cos(m phi), u_phi ~ sin(m phi) (fields u_x, u_y, u_z). geometric_nonlinearity: every static
    solve total-Lagrangian (Green-Lagrange strain, second Piola-Kirchhoff stress outputs). Viscoelastic moduli
    (viscoelastic.py): the frequency response adds one fixed term per parameter group and part. formulation mixed
    (frequency_response only, P2): Taylor-Hood u-p, x = [u; p] with a P1 pressure per parameter group
    (fem.mixed_elasticity, solver_common.mixed_harmonic_operators; the axis pressure held at 0 at m >= 1), outputs sigma
    = 2 G* dev eps - p I and the pressure fields from the pressure unknowns; the static K of the system (deviatoric
    where K0 is unset, liquids 0) only carries the dof map and the rigid-mode check. dynamics (structural_dynamics.
    DynamicsSettings, a time_dependent study): Newmark / generalised-alpha steps with the consistent mass (planar plane
    strain / plane stress or axisymmetric at order 0, displacement formulation, no prestress). axial_wavenumber k_z
    (planar plane strain, eigenfrequency): guided (2.5D) modes (U_x, U_y, W) of fem.elasticity's guided form, with
    K_sigma(k_z) of the plane-strain static state, mechanical_loss_factor and an elastic PML ring (complex modes), each
    mode's group velocity in the solve info (propagation loss = Im omega / v_g); the static solves stay two-component."""

    _output_groups = _OUTPUT_GROUPS

    name = 'solid'
    material_schema = {**MECHANICAL_SCHEMA, **DENSITY_SCHEMA, **SHEAR_PHOTOELASTIC_SCHEMA}
    output_arrays = OUTPUT_ARRAYS
    input_arrays = INPUT_ARRAYS
    source_slots = SOURCE_SLOTS + (SWELLING_SLOT,)
    piezoelectric = False   # electrode features are tensor only (validation)
    warm_start_extrapolate = True   # a sweep extrapolates warm_start_fields over the last two values (model.study)
    # an external two-way harmonic coupling that solves this solid inside its own monolithic system (acoustics
    # structure_coupling.StructureCoupling; superfluid driven_wall.DrivenWall; each bound by its physics):
    # solid_solution(omega, load, operators) -> (x, A x + the coupling rows' load) replaces _harmonic_solve in
    # solve_frequency_response; its periodic_cell True: it ties the periodic sides (a cell has no driven solve of its
    # own here); None = solved alone
    harmonic_coupling = None
    # its time-domain twin (acoustics structure_coupling_transient): step(t, dt) calls solid_step(t, dt), which steps
    # this solid with its fluid and publishes through show_dynamic_state; None = the quasi-static step
    transient_coupling = None

    def __init__(self, domain, linear_solver=None, eigen_solver=None, target_frequency: float = 0.0,
                 geometry: str = 'planar', out_of_plane: str = PLANE_STRAIN, thickness=None,
                 discretization: str = 'quadratic', axial_force: float = 0.0, bending: str = 'xy',
                 bending_moment_x: float = 0.0, bending_moment_y: float = 0.0, stress_stiffening: bool = False,
                 free_body=None, azimuthal_order: int = 0, pml_faces=(), pml_reflection: float = DEFAULT_PML_REFLECTION,
                 geometric_nonlinearity: bool = False, load_steps: int = 1, nonlinear_tolerance: float = 1e-8,
                 nonlinear_max_iterations: int = 25, tangent_update: str = 'when_slow', periodic=(False, False),
                 bloch_k=(0.0, 0.0), formulation: str = DISPLACEMENT, dynamics=None, axial_wavenumber=None):
        # unknowns: the displacement, or (mixed, frequency_response only) displacement and pressure
        if formulation not in FORMULATIONS:
            raise ValueError(f"formulation must be one of {', '.join(FORMULATIONS)}, got {formulation!r}")
        self.formulation = formulation
        if formulation == MIXED:
            refused = [text for text, flag in (
                ('discretization linear', discretization != 'quadratic'),
                ('out_of_plane plane_stress / generalized_plane_strain',
                 geometry != 'axisymmetric' and out_of_plane != PLANE_STRAIN),
                ('stress_stiffening', stress_stiffening), ('geometric_nonlinearity', geometric_nonlinearity),
                ('periodic axes', any(periodic))) if flag]
            if refused:
                raise ValueError(f"formulation mixed is not available with {', '.join(refused)} (quadratic, plane "
                                 'strain or axisymmetric, no prestress or periodic axes)')
        # [rad/m] k_z of the guided (2.5D) vibration modes (eigenfrequency study: three amplitudes U_x, U_y, W per dof,
        # fem.elasticity guided form); None = in-plane modes. Static solves stay plane strain (the prestress state).
        if axial_wavenumber is not None:
            wavenumber = float(axial_wavenumber)
            if not (math.isfinite(wavenumber) and wavenumber >= 0.0):
                raise ValueError(f'axial_wavenumber must be None or a finite k_z >= 0 [rad/m], got '
                                 f'{axial_wavenumber!r}')
            refused = [text for text, flag in (
                ('geometry axisymmetric', geometry == 'axisymmetric'),
                (f'out_of_plane {out_of_plane}', geometry != 'axisymmetric' and out_of_plane != PLANE_STRAIN),
                ('formulation mixed', formulation == MIXED), ('geometric_nonlinearity', geometric_nonlinearity),
                ('periodic axes', any(periodic))) if flag]
            if refused:
                raise ValueError(f"guided (2.5D) modes (axial_wavenumber) need planar plane strain; not available with "
                                 f"{', '.join(refused)}")
        self.axial_wavenumber = None if axial_wavenumber is None else float(axial_wavenumber)
        # K_sigma of the static state in every pencil; free rigid motions allowed (None: target > 0)
        self.stress_stiffening = bool(stress_stiffening)
        self._free_body = None if free_body is None else bool(free_body)
        if geometry not in GEOMETRIES:
            raise ValueError(f"geometry must be one of {', '.join(GEOMETRIES)}, got {geometry!r}")
        if discretization not in DISCRETIZATIONS:
            raise ValueError(f"discretization must be one of {', '.join(DISCRETIZATIONS)}, got {discretization!r}")
        if bending not in BENDING_TERMS:
            raise ValueError(f"bending must be one of {', '.join(BENDING_TERMS)}, got {bending!r}")
        self._axisymmetric = geometry == 'axisymmetric'
        self.out_of_plane = PLANE_STRAIN if self._axisymmetric else out_of_plane
        if self.out_of_plane not in OUT_OF_PLANE_CONDITIONS:
            raise ValueError(f"out_of_plane must be one of {', '.join(OUT_OF_PLANE_CONDITIONS)}, got {out_of_plane!r}")
        # azimuthal order m of the axisymmetric solid: 0 = torsion-free rings, >= 1 three components
        if isinstance(azimuthal_order, bool) or int(azimuthal_order) != azimuthal_order or int(azimuthal_order) < 0:
            raise ValueError(f'azimuthal_order must be an integer >= 0, got {azimuthal_order!r}')
        self.azimuthal_order = int(azimuthal_order)
        if self.azimuthal_order and not self._axisymmetric:
            raise ValueError(f"azimuthal_order {self.azimuthal_order} needs geometry 'axisymmetric'")
        # elastic PML ring (pml2d): its faces and target reflection (eigenfrequency and frequency_response studies; its
        # strength is set at target_frequency in both)
        self.pml_faces = tuple(pml_faces)
        unknown = [face for face in self.pml_faces if face not in FACES]
        if unknown:
            raise ValueError(f'pml_faces must be outer faces {FACES}, got {unknown}')
        if self.pml_faces and self._axisymmetric and 'x_lo' in self.pml_faces:
            raise ValueError('an axisymmetric solid has no PML on x_lo (the axis r = 0 lies there)')
        if self.pml_faces and self.out_of_plane == GENERALIZED_PLANE_STRAIN:
            raise ValueError('an elastic PML runs in the eigenfrequency and frequency_response studies, which refuse '
                             'generalized plane strain')
        self.pml_reflection = float(pml_reflection)
        # Bloch / Floquet axes (x, y) and wavenumbers [rad/m]: modes on P^H K P (bloch2d), static states at phase 1
        # (bloch3d header); planar only
        self.periodic = tuple(bool(value) for value in periodic)
        self.bloch_k = tuple(float(value) for value in bloch_k)
        if len(self.periodic) != 2 or len(self.bloch_k) != 2:
            raise ValueError(f'periodic and bloch_k take two entries (x, y), got {periodic!r} / {bloch_k!r}')
        if any(self.periodic):
            if self._axisymmetric or self.out_of_plane == GENERALIZED_PLANE_STRAIN:
                raise ValueError('periodic axes (Bloch cells) need a planar plane-strain or plane-stress solid')
            if geometric_nonlinearity:
                raise ValueError('periodic axes (Bloch cells) take no geometric_nonlinearity (K_r = P^H K P has no '
                                 'Newton tangent): use stress_stiffening, about the linear static state')
            on_pml = [face for face in self.pml_faces if self.periodic['xy'.index(face[0])]]
            if on_pml:
                raise ValueError(f'a PML on the periodic face(s) {on_pml}: put it on the other axis')
        # total-Lagrangian Newton of every static solve: load steps and the damped loop
        if isinstance(load_steps, bool) or int(load_steps) != load_steps or load_steps < 1:
            raise ValueError(f'load_steps must be an integer >= 1, got {load_steps!r}')
        self.geometric_nonlinearity = bool(geometric_nonlinearity)
        self.load_steps = int(load_steps)
        if self.geometric_nonlinearity:
            refused = (f'azimuthal order {self.azimuthal_order}' if self.azimuthal_order else
                       'an elastic PML' if self.pml_faces else
                       'generalized plane strain' if self.out_of_plane == GENERALIZED_PLANE_STRAIN else '')
            if refused:
                raise ValueError(f'geometric_nonlinearity is not available with {refused} (planar plane strain / '
                                 'plane stress or axisymmetric at azimuthal order 0 only)')
        # full Newton steps (min_relaxation 1: no relaxation halving, tangent_update module header)
        self._newton = (DampedIteration(DampingSettings(tolerance=float(nonlinear_tolerance),
                                                        max_iterations=int(nonlinear_max_iterations),
                                                        min_relaxation=1.0),
                                        lambda: f'{self._label()} geometrically nonlinear solve',
                                        physics=lambda: self.name,
                                        method='Newton iteration (full steps, halved load increments)',
                                        task='finding the large-deflection equilibrium (stiffness follows the shape)',
                                        quantity='largest displacement update / displacement scale')
                        if self.geometric_nonlinearity else None)
        # tangent refactorised per Newton iteration or kept while the residual falls fast (modified Newton)
        self._tangent_policy = TangentPolicy(tangent_update)
        # (converged every load step, warning or None, Newton iterations) of the last nonlinear solve
        self._nonlinear_record = None
        if thickness is not None and not (math.isfinite(float(thickness)) and float(thickness) > 0.0):
            raise ValueError(f'thickness must be None or a finite value > 0 [m], got {thickness!r}')
        self.thickness = None if thickness is None or self._axisymmetric else float(thickness)
        self.axial_force = float(axial_force)   # [N] net F_z on the drawn cross-section (generalized plane strain)
        self.bending_terms = BENDING_TERMS[bending]
        self.bending_moments = (float(bending_moment_x), float(bending_moment_y))   # [N m] about the drawing origin
        self.order = DISCRETIZATIONS[discretization]
        self.linear_solver = linear_solver   # 'linear' SparseDirectSolver runtime (None: system_fem makes a private one)
        # [Hz] eigenfrequency study target (0 = the lowest modes); with an elastic PML also the reference frequency of
        # its strength (frequency_response too: _pml_ring)
        self.target_frequency = float(target_frequency)
        self._owns_eigen_solver = eigen_solver is None
        self.eigen_solver = ArpackShiftInvertSolver() if eigen_solver is None else eigen_solver
        self.eigen_solve = None          # modal.ModalSolve of the last solve_eigenfrequencies
        self.modal_mass = None           # host CSR consistent mass of that solve
        self.optomechanical_couplings = []   # optomechanics.OptomechanicalCoupling of the features (optomechanics study)
        self.thermoelastic_dampings = {}   # feature name -> thermoelastic.ThermoelasticDamping (quality_from)
        self.light_heatings = []           # photothermal.LightHeating of the features (read by the couplings)
        self.quantum_features = []   # model.definition_quantum.QuantumFeatureRecord of mechanical_bath (apply order)
        self.duffing_features = []         # duffing.DuffingCoefficients of the duffing_coefficients features
        # physics drives (brillouin_drive.BrillouinDrive of brillouin_scattering features, added in every study; only
        # the frequency_response study binds them: bind_physics_drives) and the extra drive columns solved so far
        self.physics_drives = []
        self._column_solves = 0
        self.selected_resonance = None   # 1-based mode shown, None = the static solve
        self.frequency_points = []       # frequency_response.FrequencyPoint per solved frequency (no electrodes)
        # (key, frequency_response.HarmonicSystem on the 'linear' runtime) of the driven solves, see _harmonic_system
        self._harmonic = None
        self.reduced_sweep = None        # its info dict
        self._field_policy = None        # fem.reduced_outputs field policy of that plan
        self._unpublished_frequency = None   # [Hz] solved without showing its fields (field policy)
        self.fields = None
        self.system = None
        self._init_dynamics(dynamics)   # structural_dynamics.DynamicsSettings or None (quasi-static)
        self.prepare(domain)

    def _label(self):
        return f"solid mechanics '{self.name}'"

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        """Register the material arrays, allocate the system and the per-element fields (clears supports, loads and
        probes; axisymmetric: the axis rule on x_lo, u_r = 0 at m = 0, u_z = 0 and u_phi = -u_r at m = 1, all held at
        m >= 2; an elastic PML: the ring's outer side clamped); assembly is deferred."""
        if domain.grid_kind != TRIANGLE_MESH:
            raise ValueError(f'{self._label()}: SolidMechanicsFEMPhysics needs a triangle mesh (fem TriangleDomain); a '
                             'tensor grid uses SolidMechanicsPhysics')
        self.domain = domain
        self.constant_loads = None   # buckling_loads: rebuilt by the features
        domain.materials.add_properties(self.material_schema)
        self.system = ElasticFEMSystem(domain.mesh, self.order, self._axisymmetric, self._label, self.linear_solver,
                                       backend=domain.backend.name, azimuthal_order=self.azimuthal_order)
        # modes about a target > 0 or a frequency response: free rigid motions counted, static solves refused; guided
        # modes count them always (none at k_z > 0; at k_z = 0 _guided_rigid_motions refuses a target 0)
        self.system.rigid_motions_allowed = (True if self.guided else self.target_frequency > 0.0
                                             if self._free_body is None else self._free_body)
        self._held_axial = np.zeros(self.system.n_global, dtype=bool)   # full-mesh dofs with u_z (W) held at 0
        self._guided_prestress = None    # StressField (xx, yy, zz, xy) of the static state's guided K_sigma
        self._output_wavenumber = None   # k_z of a shown guided mode (its 6-row strains), None otherwise
        self.system.warn = self._warn_cell_load
        if any(self.periodic):   # every assembly identifies the periodic sides of its solid map (bloch2d)
            self.system.periodic = (self.periodic, self.bloch_k)
        n_elements = domain.n_elements
        self.fields = _ElementFields(n_elements, domain.xp)
        self._window_elements = np.asarray(domain.window_elements(), dtype=bool)
        self._window_device = domain.xp.asarray(self._window_elements)
        if self.pml_faces:
            check_ring(domain.mesh, self.pml_faces, self._label)
        # elements that may carry stiffness: the window, plus an elastic PML ring (materials extruded into it)
        self._elastic_elements = np.ones(n_elements, dtype=bool) if self.pml_faces else self._window_elements
        self._pml_stiffness = None                   # host stretched K of the last assembly (PML pencils)
        self._derived_centroids = None               # {energy density / pressure: host per-element centroid values}
        self._moduli = None                          # viscoelastic.ElementModuli of the last assembly (None: no array)
        self._frequency_elements = None              # bool members with omega-dependent moduli (None / all False: none)
        self._output_moduli = None                   # (C', C'') ElementStiffness of a shown complex solution, or None
        self._pressure = None                        # mixed: host complex pressure unknowns (n_p,) of a shown response
        self._pressure_space = None                  # mixed: its fem.mixed_elasticity.PressureSpace (shared, read-only)
        self._element_dofs = None                    # P0 map of the input / material fields (fem_field)
        self._body_force = np.zeros((n_elements, COMPONENTS))   # applied [N/m^3] per element
        self._tractions = []                         # [(mesh edges, t_x, t_y)] of the features
        self._pressures = EdgePressures(self)        # along the normal (add_edge_pressure)
        self.squeeze_films = []                      # gas_film.GasFilm runtimes (gas_film.GasFilmSolver)
        self._coupled_traction = None                # (mesh edges, t_x, t_y per mesh edge) of set_coupled_traction
        self._stiffness = None                       # host ElementStiffness of the last assembly (every element)
        self._drop_host_inputs()
        self._coefficients = None                    # host operator coefficients of that assembly (fem.elasticity)
        self._solid = None                           # host bool per element
        self._nodal = {}                             # output name -> host float64 full-mesh nodal values
        self._node_places = {}                       # probe node -> node_place
        self._shows_mode = False                     # a vibration mode is shown: no reactions
        self._shows_harmonic = False                 # a frequency-response solution is shown: no reactions
        self._harmonic_operators = None              # HarmonicOperators of the frequency response
        # bound physics drives: (dof map, n_unknowns, ((drive, first column, count), ...), read-only W (k, n_unknowns)
        # complex: the columns, also the HarmonicSystem functionals) of bind_physics_drives, None while unbound
        # (PhysicsDriveHooks)
        self._drive_columns = None
        self._unit_axial = None                      # generalized plane strain (terms, loads, solutions, matrix)
        self._axial_terms = np.zeros(3)              # its (e0, e1, e2) about the window centre
        x0, y0, x1, y1 = domain.mesh.window
        self._term_geometry = SimpleNamespace(reference=(0.5 * (x0 + x1), 0.5 * (y0 + y1)))
        self._loads_dirty = True
        self.probes = []
        self._output_prestress = True                # the shown stress includes the initial stress
        self._output_green_lagrange = False          # shown strains are Green-Lagrange (nonlinear static)
        self._pending_outputs = set()                # _OUTPUT_GROUPS of the shown solution not computed yet
        # (with_loads, K_sigma host CSR or None, text, the nonlinear tangent K_T host CSR or None)
        self._prestress = None
        self._complex_displacement = None            # host (n_dofs, 2) of a shown frequency response (solid map)
        self._imag_centroids = None                  # {u_x_im, u_y_im: host per-element centroid Im u} of it
        self.frequency_probes = []                   # (HarmonicProbeRecord, mesh node)
        self._supports = []                          # SupportRegion of the support features
        self._harmonic_reactions = {}                # support name -> HarmonicProbeRecord (F_x, F_y)
        self._record_rows = None                     # (dof map, probe rows, support rows): _record_layout
        self._nonlinear_start = NonlinearStart()     # Newton start: sweep seed, last converged state (solid map)
        self._full_seed = None                       # a sweep seed on full-mesh dof rows, mapped by the next solve
        self._tangent_assembler = None               # fem.elasticity.TangentAssembler of the last assembly (lazy)
        if self._axisymmetric:   # the axis rule on the x_lo window edge (r = 0)
            self._hold_axis()
        mesh = domain.mesh
        for face in self.pml_faces:   # the ring's outer side is clamped (W of a guided mode too)
            edges = np.asarray(mesh.edge_tags.get(face, ()), dtype=np.int64)
            ids = self.system.global_ids_of_edges(edges)
            self.system.hold(ids, 0.0, 0.0, 0.0)
            self._held_axial[ids] = True
        self._reset_dynamics()   # time followers, initial values, the integrator
        self.electrostatic_bias = None   # electrostatic_bias.ElectrostaticBias (feature electrostatic_transducer)
        self.inertial_loads, self.modal_results = None, ()   # their features (add_frame_load, add_modal_result)
        self.process_steps = None        # process_steps.ProcessSteps (process_sequence)
        self.cracks = ()                 # fracture.Crack of the crack features (add_crack)
        self._init_design()              # solid_design.SolidDesign (optimization study)

    def _hold_axis(self):
        """Regularity on the axis (x_lo): m = 0 u_r = 0; m = 1 u_z = 0 and u_phi = -u_r (tied); m >= 2 every
        amplitude 0 (_axis_ids: through the y PML rings too)."""
        system = self.system
        ids = self._axis_ids()
        if self.azimuthal_order == 0:
            system.hold(ids, u_x=0.0)
        elif self.azimuthal_order == 1:
            system.hold(ids, u_y=0.0)
            system.tie_axis(ids)
        else:
            system.hold(ids, 0.0, 0.0, 0.0)

    def _axis_ids(self) -> np.ndarray:
        """Full-mesh dof ids on the axis r = 0 of an axisymmetric solid: the window's x_lo edge (face_edges), with an
        elastic PML also its continuation through the y_lo / y_hi rings (the mesh's outer x_lo edges; x_lo itself
        takes no ring), whose axis needs the same regularity rule."""
        system = self.system
        edges = system.face_edges('x_lo')
        if self.pml_faces:
            edges = np.union1d(edges, np.asarray(self.domain.mesh.edge_tags.get('x_lo', ()), dtype=np.int64))
        return system.global_ids_of_edges(edges)

    def finalize(self) -> None:
        """Assemble once (fails early on a solid region that can move as a rigid body)."""
        self._assemble()

    def materials_changed(self, names) -> None:
        names = set(names)
        self._ensure_outputs()   # pending outputs belong to the inputs of their solve
        self._drop_host_inputs()
        if STIFFNESS_ARRAYS & names:
            self.system.operator_dirty = True
            self._loads_dirty = True   # the thermal load scales with the stiffness
        if (EXPANSION_ARRAYS | PRESTRESS_NAMES) & names:
            self._loads_dirty = True
        if {*LOSS_ARRAYS, *DENSITY_SCHEMA} & names:
            self._harmonic_operators = None
        if VISCOELASTIC_ARRAYS & names:   # the frequency terms follow (no re-assembly: a laminar_flow viscosity of T)
            self._harmonic_operators = None
            self._moduli = None
            if self.formulation == MIXED:   # membership follows the viscosity (liquids)
                self.system.operator_dirty = True
        if self.pml_faces and set(DENSITY_SCHEMA) & names:   # the PML strength follows the ring's wave speed
            self.system.operator_dirty = True
        if names:
            self._prestress = None
        self._dynamics_materials_changed(names)

    def _eigen_only(self, azimuthal=True, harmonic=False) -> str:
        """Why the solid runs in the eigenfrequency study only ('' when not): an elastic PML (harmonic: the frequency
        response asks, which solves it too), a Bloch phase != 1 (a plain periodic cell, every bloch_k 0, has static
        solves) or (azimuthal: the static solves ask) an azimuthal order, which also has a frequency response."""
        if self.pml_faces and not harmonic:
            return 'an elastic PML'
        if any(value for value in self.bloch_k):
            return 'periodic axes with a bloch_k != 0 (a Bloch cell)'
        if azimuthal and self.azimuthal_order:
            return f'azimuthal order {self.azimuthal_order}'
        return ''

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Re-solve only when the stiffness, a support, a load or an input changed (always at the first call); probes
        sample after a re-solve and at every dt = inf call. ValueError with an elastic PML or an azimuthal order (the
        eigenfrequency / frequency_response studies only). dynamics: one Newmark / generalised-alpha step of dt
        (structural_dynamics.DynamicSolid._dynamic_step); time followers of feature values at t (quasi-static)."""
        if getattr(self.transient_coupling, 'whole_solid', False):     # a superfluid film moves its vibration modes
            self.transient_coupling.solid_step(t, dt)
            return
        only = self._eigen_only()
        if only:
            studies = ('eigenfrequency study' if self._eigen_only(azimuthal=False, harmonic=True)
                       else 'eigenfrequency and frequency_response studies')
            raise ValueError(f'{self._label()}: {only} is solved by the {studies} only (no stationary or '
                             'time-dependent solve)')
        if self.transient_coupling is not None:
            self._check_transient_coupling()
            self.transient_coupling.solid_step(t, dt)
            return
        if self._dynamic_step(t, dt):
            return
        system = self.system
        quasi_static_step(t, dt, system.operator_dirty or self._loads_dirty or system.n_solves == 0, self._static_solve,
                          self._record_probes)

    def show_dynamic_state(self, displacement, load, residual, t) -> None:
        """Publish a displacement (system unknowns, (n, c)) stepped outside (transient_coupling) with its load and
        residual M a + K u - f (the reactions): outputs, probes at t."""
        self.system.accept_solution(displacement, load, residual=residual)
        self._shows_mode = self._shows_harmonic = False
        self.selected_resonance = None
        self._write_outputs()
        self._record_probes(t, True)

    def _static_solve(self):
        """The static solve of every load, prescribed displacement, initial stress and input (assembling first when
        dirty; an elastic PML ring is an unstretched clamped elastic continuation here, a periodic cell takes phase 1);
        ValueError for a free body and an azimuthal order."""
        system = self.system
        if self.azimuthal_order:
            raise ValueError(f'{self._label()}: azimuthal order {self.azimuthal_order} has no static solve (its loads '
                             'would be cos(m phi) parts; the eigenfrequency and frequency_response studies only)')
        self._refuse_mixed('a static solve')
        if system.operator_dirty:
            self._assemble()
        self._refuse_free_body('a static solve')
        if self.electrostatic_bias is not None:
            system.accept_solution(*self.electrostatic_bias.solve_static())
        elif self.process_steps is not None:
            self.process_steps.solve()
        elif self.geometric_nonlinearity:
            displacement, residual = self._nonlinear_state(with_loads=True)
            system.accept_solution(displacement, self._external_load(), residual=residual)
        else:
            system.solve(self._total_load())
            if self.out_of_plane == GENERALIZED_PLANE_STRAIN:
                self._solve_generalized()
        self._show_static()
        self._loads_dirty = False

    def _show_static(self):
        self._shows_mode = self._shows_harmonic = False
        self.selected_resonance = None
        self._write_outputs(green_lagrange=self.geometric_nonlinearity)

    def _set_cell_phases(self) -> None:
        self.system.set_bloch_k(self.bloch_k)

    # --- geometric nonlinearity (total-Lagrangian Newton) ----

    def _fixed_stress(self, thermal=True):
        """fem.elasticity.StressField of the stress that is no strain response, in the fem Voigt rows: sigma0 (initial
        stress) - beta dT (thermal; plane stress: reduced beta); None when both are 0."""
        initial = self._initial_stress()
        prescribed = None if initial is None else initial[:, self._stress_rows()]
        thermal_stress = None
        if thermal:
            values = self._thermal_rows()
            thermal_stress = values if values.any() else None
        if prescribed is None and thermal_stress is None:
            return None
        return StressField(prescribed=prescribed, thermal=thermal_stress)

    def _solid_dof_points(self):
        """FEMSolidCommon hook: (n_dofs, 2) points of the solid map's dofs (axisymmetric: r, z)."""
        return self.system.dofs.dof_points()

    def _mode_points(self):
        return self.system.dofs.dof_points()

    def _duffing_depth(self) -> tuple:
        """FEMSolidCommon hook: (factor, per m of depth) of the Duffing coefficients: planar thickness (None: 1, per m
        of depth); axisymmetric whole rings (1, False)."""
        if self._axisymmetric:
            return 1.0, False
        return (1.0, True) if self.thickness is None else (self.thickness, False)

    def _newton_layout(self) -> tuple:
        """FEMSolidCommon._nonlinear_state hook: (held bool (n_dofs, 2) on the solid map, None: no inactive dofs)."""
        system = self.system
        return system.held[system.dofs.global_ids], None

    def _newton_assembler(self):
        """fem.elasticity.TangentAssembler of the last assembly (solid map, coefficients, free set), built on first
        use."""
        if self._tangent_assembler is None:
            self._tangent_assembler = TangentAssembler(self.system.dofs, self._coefficients,
                                                       axisymmetric=self._axisymmetric, free=self.system.free)
        return self._tangent_assembler

    def warm_start_fields(self) -> dict:
        """WarmStartSolver: host copies of the last converged nonlinear state on the full-mesh dof rows (n_global, 2):
        u, its external load and held values (0 off the solid map), and its kind 'with_loads'; {} without one (a linear
        solid's direct solve needs no start)."""
        last = self._nonlinear_start.last
        if last is None:
            return {}
        with_loads, state, external, held = last
        system = self.system
        rows = system.dofs.global_ids

        def full_rows(vector):
            values = np.zeros((system.n_global, system.components))
            values[rows] = vector.reshape(-1, system.components)
            return values

        return {'u': full_rows(state), 'external': full_rows(external), 'held': full_rows(held),
                'with_loads': with_loads}

    def seed_warm_start(self, fields) -> tuple:
        """WarmStartSolver: warm_start_fields() of another build start the next nonlinear solve of their kind (mapped
        onto the solid map of that solve; another mesh is ignored with a note); no state slot is seeded."""
        if fields and self.geometric_nonlinearity:
            self._full_seed = dict(fields)
        return ()

    def _take_full_seed(self):
        """Hand a pending full-mesh sweep seed to the NonlinearStart on the current solid map."""
        seed, self._full_seed = self._full_seed, None
        if seed is None:
            return
        system = self.system
        shape = (system.n_global, system.components)
        if any(np.shape(seed[name]) != shape for name in ('u', 'external', 'held')):
            self._nonlinear_start.note = f'the sweep seed has {np.shape(seed["u"])} dof rows, this mesh {shape}: ignored'
            return
        rows = system.dofs.global_ids
        self._nonlinear_start.set_seed(seed.get('with_loads', True),
                                       *(np.asarray(seed[name], dtype=np.float64)[rows].reshape(-1)
                                         for name in ('u', 'external', 'held')))

    # --- prestress (stress stiffening) -------------------------

    def solve_static_state(self, with_loads=True) -> str:
        """PrestressSolver hook: the static state whose K_sigma (int grad N . sigma grad N dA per component, axisymmetric
        + the hoop term) joins every later pencil until the next assembly / material / input change; with_loads: every
        load (the step's static solve, shown afterwards), else the initial stress and thermal strain alone with every
        hold at 0 (a frequency response, whose loads are its drive; dT is static, never a drive). A free body or an
        azimuthal order m >= 1: the initial stress alone, unrelaxed. An elastic PML ring: the static state with the ring
        as a clamped elastic continuation, K_sigma of the ring stretched. A Bloch cell: relaxed at phase 1, free rigid
        motions included (bloch3d header). Geometric nonlinearity: the pencil stiffness
        is the tangent K_T of the nonlinear static state instead. An electrostatic transducer: its biased equilibrium
        (electrostatic_bias.solve_static_state)."""
        if self.electrostatic_bias is not None:
            return self.electrostatic_bias.solve_static_state(with_loads)
        if self.process_steps is not None:
            return self.process_steps.solve_static_state(with_loads)
        system = self.system
        if system.operator_dirty:
            self._assemble()
        if (kept := self._kept_static(with_loads)) is not None:
            return kept
        initial = self._initial_stress()
        rows = self._stress_rows()
        refused = self._static_refused()
        tangent = None
        if refused:
            stress = None if initial is None else StressField(prescribed=initial[:, rows])
            text = (f'stress stiffening: {refused} has no static solve, K_sigma of the initial stress alone'
                    if initial is not None else f'stress stiffening: {refused} without initial stress, K_sigma = 0')
        elif with_loads and self.geometric_nonlinearity:
            self._static_solve()
            self._require_converged_state('the pencils (every load)')
            stress = None
            tangent = self._newton_assembler().tangent(system.unknown, initial_stress=self._fixed_stress(thermal=True))
            text = ('geometric nonlinearity: the pencil stiffness is the tangent K_T of the nonlinear static state '
                    f'(every load, initial stress and thermal strain; {self._nonlinear_text()})')
        elif with_loads:
            self._static_solve()
            stress = self._static_stress()
            text = 'stress stiffening: K_sigma of the static state (every load, initial stress and thermal strain)'
            if system.pml is not None:
                text += '; the PML ring solved as a clamped elastic continuation'
        elif (background := self._fixed_stress(thermal=True)) is None:
            stress = None
            text = ('stress stiffening: no initial stress or thermal strain (the loads are the harmonic drive), '
                    'K_sigma = 0')
        elif self.geometric_nonlinearity:
            displacement, _ = self._nonlinear_state(with_loads=False)
            self._require_converged_state('the pencils (initial stress and thermal strain, holds at 0)')
            stress = None
            tangent = self._newton_assembler().tangent(displacement, initial_stress=background)
            text = ('geometric nonlinearity: the pencil stiffness is the tangent K_T of the nonlinear state of the '
                    f'initial stress and thermal strain (holds at 0, loads are the drive; {self._nonlinear_text()})')
        else:
            relaxed = system.solve_homogeneous(self._total_load(dead_loads=False))
            stress = StressField(prescribed=background.prescribed, material=self._coefficients,
                                 displacement=relaxed.reshape(-1, COMPONENTS), thermal=background.thermal)
            text = ('stress stiffening: K_sigma of the relaxed initial stress and thermal strain (holds at 0, loads '
                    'are the drive)')
        if not refused and system.bloch is not None:
            text += PHASE_ONE_TEXT
        if self.guided:   # the guided pencil assembles K_sigma(k_z) itself from the (xx, yy, zz, xy) field
            self._guided_prestress = None if stress is None else self._guided_field(stress)
            geometric = None
            if stress is not None:
                text += ('; guided: + k_z^2 sigma_zz on every amplitude, sigma_zz of plane strain (initial_stress_zz + '
                         'c13 eps_xx + c23 eps_yy - beta_z dT)')
        else:
            geometric = None if stress is None else system.geometric_stiffness(stress)
        self._prestress = (bool(with_loads), geometric, text, tangent)
        self._keep_static(with_loads and not refused)
        if not refused:   # the pencil / harmonic factorisations follow: free the static factor (cuDSS: device memory)
            system.release_factor()
        return text

    def _static_stress(self) -> StressField:
        """The total stress of the linear static state in system.unknown."""
        initial = self._initial_stress()
        return StressField(prescribed=None if initial is None else initial[:, self._stress_rows()],
                           material=self._coefficients, displacement=self.system.unknown.copy(),
                           thermal=self._thermal_rows())

    def _static_geometric(self):
        return self.system.geometric_stiffness(self._static_stress())

    def _no_pressures(self):
        return EdgePressures(self)

    def _guided_field(self, stress) -> StressField:
        """The plane StressField of a static state in the guided rows (xx, yy, zz, xy): initial stress with its zz,
        thermal beta dT with beta_z, the displacement with the plane-strain coefficients plus c13 / c23 / c33."""
        initial = self._initial_stress()
        return StressField(prescribed=None if stress.prescribed is None else initial[:, [0, 1, 3, 2]],
                           material=None if stress.displacement is None else self._guided_coefficients(),
                           displacement=stress.displacement,
                           thermal=None if stress.thermal is None else self._thermal_rows(axial=True))

    def _static_refused(self) -> str:
        """Why the stress-stiffened pencils take the initial stress alone ('' when a static state exists): an azimuthal
        order m >= 1 or free rigid motions outside a periodic cell (call after an assembly)."""
        if self.azimuthal_order:
            return f'azimuthal order {self.azimuthal_order}'
        if self.system.n_rigid_motions and self.system.bloch is None:
            return f'a free body ({self.system.n_rigid_motions} free rigid motions)'
        return ''

    def _pencil_stiffness(self, with_loads):
        """Host K of the pencils: the system operator (an elastic PML: the stretched one), + K_sigma of the static state
        (stress_stiffening; solved here when none is kept for this study kind); geometric nonlinearity: the tangent K_T
        of the nonlinear state."""
        system = self.system
        if system.pml is None:
            base = system.operator
        else:
            if self._pml_stiffness is None:
                self._pml_stiffness = system.stiffness(self._coefficients, stretched=True)
            base = self._pml_stiffness
        if not self.prestressed:
            return base
        if self._prestress is None or self._prestress[0] != with_loads:
            self.solve_static_state(with_loads)
        _, geometric, _, tangent = self._prestress
        if tangent is not None:
            return tangent
        return base if geometric is None else pattern_sum([base, geometric])

    def _stress_rows(self):
        """Columns of _initial_stress() in the fem.elasticity Voigt rows: planar (xx, yy, xy), axisymmetric (rr = xx,
        zz = yy, hoop = zz, rz = xy)."""
        return [0, 1, 3, 2] if self._axisymmetric else [0, 1, 2]

    def _initial_stress(self):
        """Host (n_elements, 4) initial stress [Pa] (PRESTRESS_ARRAYS order xx, yy, xy, zz) on the solid elements (0
        elsewhere; cached, read-only); None when no material sets one. ValueError for generalized plane strain, and for
        a nonzero zz under plane stress."""
        return self._host_input('initial_stress', self._read_initial_stress)

    def _read_initial_stress(self):
        materials = self.domain.materials
        names = set(materials.property_names())
        if not names.intersection(PRESTRESS_ARRAYS):
            return None
        stress = np.zeros((self.domain.n_elements, len(PRESTRESS_ARRAYS)))
        for column, name in enumerate(PRESTRESS_ARRAYS):
            if name in names:
                stress[:, column] = np.where(self._solid, _host(getattr(materials, name)), 0.0)
        if not stress.any():
            return None
        if self.out_of_plane == GENERALIZED_PLANE_STRAIN:
            raise ValueError(f'{self._label()}: initial stress is not available with generalized plane strain (use '
                             'plane_strain, plane_stress or axisymmetric)')
        if self.out_of_plane == PLANE_STRESS and stress[:, 3].any():
            raise ValueError(f'{self._label()}: plane stress holds sigma_zz = 0, so initial_stress_zz must be 0')
        return stress

    def _thermal_rows(self, axial=False):
        """(n_elements, k) beta dT (+ swelling) of the thermal load in the fem.elasticity Voigt rows (plane stress:
        reduced beta); axial: the four rows (xx, yy, zz, xy) of a planar guided prestress too."""
        stress_x, stress_y, stress_z, stress_xy = self._free_stress(plane_stress=self.out_of_plane == PLANE_STRESS)
        rows = ((stress_x, stress_y, stress_z, stress_xy) if self._axisymmetric or axial
                else (stress_x, stress_y, stress_xy))
        return np.where(self._solid[:, None], np.stack(rows, axis=1), 0.0)

    def inject_source(self, name: str, array) -> None:
        """Write a coupled slot: one value per element (a triangle target of a mesh transfer, or this mesh's own)."""
        if name not in self.source_slots:
            raise ValueError(f"{self._label()} accepts sources {', '.join(self.source_slots)}; got '{name}'")
        xp = self.domain.xp
        values = xp.asarray(array, dtype=DTYPE).reshape(-1)
        target = self._slot_array(name)
        if values.size != target.size:
            raise ValueError(f"{self._label()}: source '{name}' needs one value per element ({target.size}), got "
                             f'{values.size}')
        if self.kept_input(target, values):
            return
        self._ensure_outputs()   # pending outputs belong to the inputs of their solve (the temperature change)
        self._drop_host_inputs()
        xp.copyto(target, values)
        self._loads_dirty = True
        self._prestress = None

    # --- properties --------------------------------------------------------------

    @property
    def axisymmetric(self) -> bool:
        return self._axisymmetric

    @property
    def ring_angle(self) -> float:
        """Angle weight of the (r, z) rings: 2 pi, pi for an azimuthal order m >= 1 (core.metric.ring_angle)."""
        return ring_angle(self.azimuthal_order)

    @property
    def force_unit(self) -> str:
        return 'N' if self._axisymmetric or self.thickness is not None else 'N/m'

    @property
    def axial_strain_terms(self) -> tuple:
        """(e0, e1, e2) of eps_zz = e0 + e1 x + e2 y [1, 1/m, 1/m] (x, y of the drawing) of the last generalized
        plane-strain solve (zeros otherwise)."""
        return terms_about_origin(self._term_geometry, self._axial_terms)

    def work_counters(self) -> dict:
        """The private eigen solver's counters once it ran; the private linear runtime's when no build runtime counts
        them (scripts; also the frequency-response factorisations, which run on it); the Newton loop of a geometrically
        nonlinear solid (its tangent factorisations count on the 'linear' runtime too; tangent_factorizations / _reuses
        split the Newton iterations); column_solves: the extra physics-drive columns solved on the frequency factors."""
        counters = {}
        if self._owns_eigen_solver and self.eigen_solver.n_eigen_solves:
            counters.update(self.eigen_solver.work_counters())
        if self.linear_solver is None and self.system.runtime.n_factorizations:
            counters.update({f'fem_{name}': value for name, value in self.system.linear_solver.work_counters().items()
                             if name != 'back_end'})
        if self._newton is not None and self._newton.n_runs:   # load steps run, Newton iterations, tangent factors
            counters.update(self._newton.work_counters())
            counters.update(self._tangent_policy.counters())
        counters.update(self._dynamic_counters())
        return self._add_drive_counters(counters)

    def solve_summary(self) -> str:
        summary = self.system.solve_summary()
        if self.geometric_nonlinearity and summary:
            summary += f'; geometrically nonlinear: {self._nonlinear_text()}'
        if self._harmonic_operators is not None and summary:
            summary += self._harmonic_operators.summary()
        return summary

    def renderer(self):
        return SolidFEMRenderer(self)

    # --- supports, loads, probes ----------------------------------------------

    def hold_face(self, face: str, u_x=None, u_y=None, u_z=None):
        """Hold u_x and / or u_y [m] (None = free) on every dof of an outer face of the window (u_z: U_phi of an
        azimuthal order m >= 1, any value there (a frequency-response drive; static solves are refused at m >= 1), else
        only None or 0, ignored); returns the held dof mask."""
        if face not in FACES:
            raise ValueError(f"unknown face {face!r}; expected one of {FACES}")
        if u_z not in (None, 0.0) and not self.azimuthal_order:
            raise ValueError(f'hold_face: u_z (U_phi) needs an azimuthal order >= 1 to be held != 0, got {u_z!r}')
        system = self.system
        ids = system.global_ids_of_edges(system.face_edges(face))
        self._hold_axial(ids, u_z)
        return system.hold(ids, u_x, u_y, u_z)

    def hold_mirror_layer(self, face: str) -> None:
        """Hold the normal displacement at 0 where the line of a window face goes on through an elastic PML ring on
        faces of the other axis (the mesh's outer edges there), so that the ring is mirrored as the window. Nothing
        without such a ring, or on a PML face itself. hold_face keeps the window face and its reaction."""
        if face not in FACES:
            raise ValueError(f'unknown face {face!r}; expected one of {FACES}')
        if not self.pml_faces or face in self.pml_faces:
            return
        system = self.system
        line = system.global_ids_of_edges(np.asarray(self.domain.mesh.edge_tags[face], dtype=np.int64))
        system.hold(np.setdiff1d(line, system.global_ids_of_edges(system.face_edges(face))),
                    **{f'u_{face[0]}': 0.0})

    def hold_outline(self, edges, u_x=None, u_y=None, u_z=None):
        """hold_face on the dofs of an object's outline (mesh edges, the surface part: fem.object_surfaces);
        returns the held dof mask."""
        if u_z not in (None, 0.0) and not self.azimuthal_order:
            raise ValueError(f'hold_outline: u_z (U_phi) needs an azimuthal order >= 1 to be held != 0, got {u_z!r}')
        ids = self.system.global_ids_of_edges(edges)
        self._hold_axial(ids, u_z)
        return self.system.hold(ids, u_x, u_y, u_z)

    def hold_cells(self, mask, u_x=0.0, u_y=0.0, u_z=0.0):
        """Hold components [m] (None = free; u_z = u_phi of an azimuthal order m >= 1, any value there, else only None
        or 0) on every dof of the window elements under the element mask (n_elements,); a value may be a callable of
        the held dofs' (n, 2) drawing-plane points [m] (ElasticFEMSystem.hold: a field-dependent prescribed
        displacement)."""
        if (callable(u_z) or u_z not in (None, 0.0)) and not self.azimuthal_order:
            raise ValueError(f'hold_cells: u_z (U_phi) needs an azimuthal order >= 1 to be held != 0, got {u_z!r}')
        system = self.system
        ids = system.global_ids_of_elements(self._element_mask(mask, 'fixed domain'))
        self._hold_axial(ids, u_z)
        return system.hold(ids, u_x, u_y, u_z)

    def _hold_axial(self, ids, u_z) -> None:
        """Mark full-mesh dof ids whose u_z is held (at 0: two components) for the guided modes' W."""
        if u_z is not None and not self.azimuthal_order:
            self._held_axial[ids] = True

    def add_face_traction(self, face: str, t_x: float, t_y: float) -> None:
        """Add a traction (t_x, t_y) [Pa] on an outer face of the window (consistent edge loads)."""
        if face not in FACES:
            raise ValueError(f"unknown face {face!r}; expected one of {FACES}")
        self.add_edge_traction(self.system.face_edges(face), t_x, t_y)

    def add_edge_traction(self, edges, t_x: float, t_y: float) -> None:
        """Add a traction (t_x, t_y) [Pa] on mesh edges (a line entity or outer face): int t N ds per dof, so the total
        is t times the length (axisymmetric: the ring area); edges off the solid add nothing. An entry on the same edges
        takes the sum (a reused sweep build re-adds changes: the list never grows per value)."""
        edges = np.asarray(edges, dtype=np.int64)
        for index, (entry_edges, entry_x, entry_y) in enumerate(self._tractions):
            if entry_edges is edges or np.array_equal(entry_edges, edges):
                self._tractions[index] = (entry_edges, entry_x + float(t_x), entry_y + float(t_y))
                break
        else:
            self._tractions.append((edges, float(t_x), float(t_y)))
        self._loads_dirty = True
        if self.prestressed:   # a loaded static state (K_sigma / K_T, the harmonic factor keyed on it) follows the loads
            self._prestress = None

    def add_edge_pressure(self, edges, pressure: float) -> None:
        """Add a pressure p [Pa] pushing into the solid, along its undeformed normal, on the mesh edges with the solid on
        exactly one side (edge_pressure.py; ValueError at the load assembly when none is left); an entry on the same
        edges takes the sum, as in add_edge_traction."""
        self._pressures.add(edges, pressure)
        self._loads_dirty = True
        if self.prestressed:   # as add_edge_traction
            self._prestress = None

    def loaded_edges(self) -> list:
        """The mesh edges of every applied traction and pressure, one array per load (also a load that is 0 now: it may
        follow the time or a sweep)."""
        return [entry[0] for entry in (*self._tractions, *self._pressures.entries)]

    def set_held_values(self, dof_mask, u_x=None, u_y=None, u_z=None) -> None:
        """Set the held values [m] (None = unchanged) on a hold's dof mask (n_global, components) in place: the held set
        and the assembly stay (a reused sweep build's prescribed displacement)."""
        mask = np.asarray(dof_mask, dtype=bool)
        held_values = self.system.held_values
        for component, value in tuple(enumerate((u_x, u_y, u_z)))[:mask.shape[1]]:
            if value is not None:
                held_values[mask[:, component], component] = float(value)
                self.system.drop_constant_hold(mask[:, component], component)
        self._loads_dirty = True
        if self.prestressed:   # K_sigma / K_T of the static state follow the held values
            self._prestress = None

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): clear the probe and frequency records; the next study run solves the static
        state afresh, a linear solid keeps it while no input changes (sweep_state); the last converged nonlinear state
        stays the Newton start."""
        for probe in self.probes:
            probe.clear()
        reset_fatigue(self)
        self.reset_frequency_response()
        self._drive_columns = None   # the next frequency_response run binds its physics drives afresh
        if self.electrostatic_bias is not None:
            self.electrostatic_bias.reset()
        self.reset_static()
        self._reset_dynamic_state()   # a rerun starts its dynamics afresh

    def add_body_force(self, mask, f_x, f_y) -> None:
        """Add a body force density (f_x, f_y) [N/m^3] (numbers or per-element arrays) on the elements under mask;
        void elements drop it."""
        elements = self._element_mask(mask, 'body force')
        for component, value in enumerate((f_x, f_y)):
            self._body_force[:, component] += np.where(elements, self._element_values(value, 'body force'), 0.0)
        self._loads_dirty = True
        if self.prestressed:   # as add_edge_traction
            self._prestress = None

    def add_crack(self, crack):
        """A fracture.Crack on mesh edges doubled before (split_interfaces); every _assemble finds its tips."""
        label = f"crack '{crack.name}'"
        self._refuse_surface_terms(label)
        split = self.system.interface_split
        if split is None or not np.all(np.isin(crack.facets, split.facets)):
            raise ValueError(f'{self._label()}: {label}: its mesh edges are not doubled (split_interfaces first)')
        for other in self.cracks:
            if np.intersect1d(other.facets, crack.facets).size:
                raise ValueError(f"{self._label()}: {label} and '{other.name}' share a part of a line")
        if self.dynamic and crack.results != 'none':
            raise ValueError(f'{self._label()}: {label}: crack-tip results have no inertia term: integrate '
                             "quasi-static, or ask for results 'none'")
        self.cracks = (*self.cracks, crack)
        self._loads_dirty = True
        self.system.operator_dirty = True
        return crack

    def set_coupled_traction(self, edges, t_x, t_y) -> None:
        """Replace the coupled boundary traction [Pa per reference length] (a coupling hook, e.g. the Maxwell stress of
        pde_solid_electrostatic_force): float64 t_x / t_y per mesh edge (n_edges,) applied on mesh `edges`; edges None
        clears it. Added to the feature tractions in every static load; edges off the solid add nothing."""
        if edges is None:
            self._coupled_traction = None
        else:
            n_edges = len(self.domain.mesh.edges)
            t_x, t_y = (np.asarray(value, dtype=np.float64).reshape(-1) for value in (t_x, t_y))
            if t_x.size != n_edges or t_y.size != n_edges:
                raise ValueError(f'{self._label()}: a coupled traction needs one value per mesh edge ({n_edges}), '
                                 f'got {t_x.size} / {t_y.size}')
            traction = (np.asarray(edges, dtype=np.int64), t_x, t_y)
            if self._coupled_traction is not None and all(map(self.kept_input, self._coupled_traction, traction)):
                return
            self._coupled_traction = traction
        self._loads_dirty = True
        if self.prestressed:   # as add_edge_traction
            self._prestress = None

    @property
    def solid_elements(self):
        """Read-only host bool (n_elements,) of the elements with stiffness in the last assembly (void elements False;
        as SolidMechanicsFEMPhysics3D.solid_elements); None before the first assembly."""
        if self._solid is None:
            return None
        solid = np.array(self._solid, dtype=bool)
        solid.flags.writeable = False
        return solid

    def add_node_probe(self, node: int, component: str = 'u_abs') -> FieldProbe:
        """Record an output field or energy density at mesh node `node` (its nodal value) whenever step records
        probes."""
        allowed = (OUTPUT_ARRAYS + ENERGY_DENSITY_FIELDS + STRESS_MEASURES_2D
                   + (DYNAMIC_FIELDS_2D if self.dynamic else ()))
        if component in STRESS_MEASURES_2D:
            refuse_missing_shear(self, component)
        if component not in allowed:
            raise ValueError(f"probe component {component!r} is not one of {', '.join(allowed)} (velocities and "
                             'accelerations need dynamics)')
        if not 0 <= int(node) < self.domain.mesh.n_points:
            raise ValueError(f'solid probe node {node} is not a mesh node')
        probe = FieldProbe(int(node), 0, component)
        self.probes.append(probe)
        return probe

    def reaction(self, region) -> tuple:
        """Force (F_x, F_y) the support of region exerts on the solid in the last static solve (N/m, N with the
        thickness setting or axisymmetric)."""
        if self._shows_mode or self._shows_harmonic:
            shown = 'a vibration mode' if self._shows_mode else 'a frequency response (complex reactions)'
            raise ResultNotSolved(f'{self._label()}: reactions need a static solve ({shown} is shown)')
        force_x, force_y = self.system.reaction(region.dof_mask)
        depth = 1.0 if self.thickness is None else self.thickness
        return force_x * depth, force_y * depth

    def error_indicator(self):
        """eta^2 per element (float64 (n_elements,)) of the last static solve for mesh refinement (S7.7): the Kelly
        traction jumps of traction_jumps.traction_indicator with c = (c11 + c22) / 2 of the element (interface layers,
        springs, crack faces and the edges of periodic sides at their own tractions); 2 pi r weights axisymmetric;
        nominal tractions after a nonlinear solve. ValueError without a static solve."""
        from ...core.error_indicators import compliance
        from .traction_jumps import KnownTractions, traction_indicator
        system = self.system
        if self._shows_mode or self._shows_harmonic or system.n_solves == 0:
            raise ValueError(f'{self._label()}: the error indicator needs a static solve (not a vibration mode or a '
                             'frequency response)')
        if self.process_steps is not None:
            raise ValueError(f'{self._label()}: the error indicator does not know process steps')
        self._refuse_connectors('the error indicator')
        solid, dofs = self._solid, system.dofs
        diagonal = 0.5 * (_host(self._stiffness['c11']) + _host(self._stiffness['c22']))
        known = KnownTractions(dofs, system.unknown)
        for edges, t_x, t_y in self._tractions:   # an edge listed twice in one traction counts twice
            known.add_traction(edges, (t_x, t_y))
        for edges, pressure in self._pressures.entries:
            known.add_pressure(self._pressures.exposed(edges)[0], pressure)
        if self._coupled_traction is not None:
            edges, t_x, t_y = self._coupled_traction
            known.add_traction(edges, np.stack([t_x, t_y], axis=1))
        for term in system.surface_terms:
            known.add_surface_term(term, self._temperature_change())
        for crack in self.cracks:
            known.add_pressure(crack.facets, crack.pressure_at)
        result = traction_indicator(dofs, solid, np.where(solid, compliance(diagonal), 0.0), self._edge_tractions,
                                    known, system.held[dofs.global_ids], split=system.interface_split,
                                    axisymmetric=self._axisymmetric,
                                    periodic_axes=[axis for axis in (0, 1) if self.periodic[axis]])
        known.report_left_out(self)
        return result

    def _edge_tractions(self, sides, side, rows):
        """(k, q, 2) traction sigma n (n out of side 0, thermal stress included) at the edge points of `rows` from the
        element on `side`; after a nonlinear static solve the nominal traction F S n of the reference edge (Green-Lagrange
        strain, second Piola-Kirchhoff stress S, F = I + H)."""
        dofs, displacement = self.system.dofs, self.system.unknown
        elements = sides.elements[rows, side]
        reference = sides.reference_points(side, rows)
        values_x, gradients_x = lagrange_at(dofs, displacement[:, 0], elements, reference)
        _, gradients_y = lagrange_at(dofs, displacement[:, 1], elements, reference)
        h_xx, h_xy, h_yx, h_yy = gradients_x[..., 0], gradients_x[..., 1], gradients_y[..., 0], gradients_y[..., 1]
        nonlinear = self._output_green_lagrange
        columns = ([h_xx + 0.5 * (h_xx ** 2 + h_yx ** 2), h_yy + 0.5 * (h_xy ** 2 + h_yy ** 2)] if nonlinear
                   else [h_xx, h_yy])
        if self._axisymmetric:   # hoop u_r / r, on the axis its limit d u_r / d r
            radius = sides.points[rows][..., 0]
            x0, y0, x1, y1 = self.domain.mesh.window
            on_axis = radius <= AXIS_TOLERANCE * max(x1 - x0, y1 - y0)
            hoop = np.where(on_axis, h_xx, values_x / np.where(on_axis, 1.0, radius))
            columns.append(hoop + 0.5 * hoop ** 2 if nonlinear else hoop)
        columns.append(h_xy + h_yx + (h_xx * h_xy + h_yx * h_yy if nonlinear else 0.0))
        outputs = self._point_outputs(elements, np.stack(columns, axis=-1), thermal=True, points=sides.points[rows],
                                      prestress=True)
        normal = sides.normals[rows]
        traction_x = outputs['stress_xx'] * normal[..., 0] + outputs['stress_xy'] * normal[..., 1]
        traction_y = outputs['stress_xy'] * normal[..., 0] + outputs['stress_yy'] * normal[..., 1]
        if nonlinear:   # P n = (I + H) S n
            traction_x, traction_y = (traction_x + h_xx * traction_x + h_xy * traction_y,
                                      traction_y + h_yx * traction_x + h_yy * traction_y)
        return np.stack([traction_x, traction_y], axis=-1)

    # --- eigenfrequency study hooks -------------------------------------------

    def solve_eigenfrequencies(self, n_resonances):
        """Up to n_resonances vibration modes nearest target_frequency: the ModalPencil of K (+ K_sigma with
        stress_stiffening) and the consistent mass of the solid elements (supports held at 0; a mechanical_loss_factor:
        the damped modes of K_el (1 + j eta); an elastic PML: the stretched complex pencil, PML modes
        filtered, radiation Q; a free body: its rigid motions asked on top and dropped; azimuthal order 1: on the axis
        tie prolongation) -> ModalSolve, kept as eigen_solve. solve_eigenfrequencies_targets / _band
        (modal.MultiShiftModes) share the _modal_pencil."""
        self.eigen_solve = None
        pencil, finish = self._modal_pencil(self.target_frequency)
        try:
            solve = pencil.solve_at(2.0 * math.pi * self.target_frequency, n_resonances)
        finally:
            pencil.release()
        self.eigen_solve = finish(solve)
        return self.eigen_solve

    def _modal_pencil(self, lowest_target):
        """(modal.ModalPencil of solve_eigenfrequencies' pencil, identity finish; guided: _guided_pencil);
        lowest_target [Hz] (None: a band) <= 0 with free rigid motions raises."""
        system = self.system
        self._refuse_mixed('vibration modes')
        if system.operator_dirty:
            self._assemble()
        self._refuse_gas_films()
        if self.guided:
            return self._guided_pencil(lowest_target)
        if system.n_rigid_motions and lowest_target is not None and lowest_target <= 0.0:
            raise ValueError(f'{self._label()}: {system.n_rigid_motions} rigid motion(s) are free and the target '
                             'frequency is 0, where K - 0 M is singular: set the target > 0 or add supports')
        self.modal_mass = self._per_sweep('modal mass', lambda: system.mass(
            self._solid_density('an eigenfrequency study')))
        stiffness = self._pencil_stiffness(with_loads=self.modal_loads)
        loss = self._per_sweep('stiffness loss', self._stiffness_loss)
        components = system.components
        bloch = system.bloch   # periodic sides: x = P x_r of the Bloch masters (planar, so no axis tie beside it)
        prolongation = (system.prolongation if bloch is None
                        else bloch_prolongation(*bloch.vector_masters(components), system.free)[1])
        bloch_text = '' if bloch is None else bloch.text()
        system.expect_order(self.eigen_solver, prolongation)
        if loss is not None or system.pml is not None:   # complex pencil: K_el (1 + j eta) (K_sigma lossless), PML
            if loss is not None:
                stiffness = pattern_sum([stiffness.astype(np.complex128), 1j * loss])
            pencil = ModalPencil(stiffness, self.modal_mass, system.free, components, self.eigen_solver,
                                 prolongation=prolongation, rigid_motions=system.n_rigid_motions, damped=True,
                                 shell_dofs=None if system.pml is None else system.ring_only_dofs(),
                                 bloch_text=bloch_text, pml_text='' if system.pml is None else system.pml.text(),
                                 loss_text='' if loss is None else 'mechanical_loss_factor')
        else:
            pencil = ModalPencil(stiffness, self.modal_mass, system.free, components, self.eigen_solver,
                                 prolongation=prolongation, rigid_motions=system.n_rigid_motions,
                                 bloch_text=bloch_text)
        return pencil, self._evaluated_films

    def _film_geometry(self) -> FilmGeometry:
        return FilmGeometry(self.domain.mesh, self._solid, self.system.dofs, self._axisymmetric)

    def _gas_refused(self) -> str:
        if self.guided:
            return 'guided modes (axial_wavenumber)'
        if self.azimuthal_order:
            return f'azimuthal_order {self.azimuthal_order} (the film is solved for whole rings of order 0)'
        return 'periodic axes' if any(self.periodic) else ''

    @property
    def guided(self) -> bool:
        """True when the eigenfrequency solve finds guided (2.5D) modes at axial_wavenumber."""
        return self.axial_wavenumber is not None

    def set_axial_wavenumber(self, wavenumber):
        """k_z [rad/m, finite >= 0] of the next guided modal solve; ValueError for a solid made without
        axial_wavenumber (in-plane modes)."""
        if not self.guided:
            raise ValueError(f'{self._label()} solves in-plane modes: create it with axial_wavenumber to set a k_z')
        value = float(wavenumber)
        if not (math.isfinite(value) and value >= 0.0):
            raise ValueError(f'{self._label()}: k_z must be finite and >= 0 [rad/m], got {wavenumber!r}')
        self.axial_wavenumber = value

    def _guided_coefficients(self) -> dict:
        """Host coefficients {c11, c12, c13, c22, c23, c33, c66, c16 = c26 = 0} per element of the guided form
        (plane strain, unreduced); ValueError for c_ij materials (the yz / xz shear moduli c44 / c55 are not
        defined in 2D)."""
        stiffness = self._stiffness
        if stiffness.anisotropic:
            raise ValueError(f'{self._label()}: guided (2.5D) modes take isotropic materials only (youngs_modulus / '
                             'poisson_ratio or the shear / bulk moduli): a c_ij set defines no yz / xz shear modulus '
                             'in 2D')
        return {**self._coefficients, **{name: np.asarray(stiffness[name], dtype=np.float64) for name in HOOP_NAMES}}

    def _guided_rigid_motions(self) -> int:
        """Free rigid motions of the guided pencil: none at k_z > 0; at k_z = 0 the plane ones the assembly counted
        plus a z translation per solid region (joined through its elements; a Bloch cell: per body) without a held
        u_z."""
        if self.axial_wavenumber > 0.0:
            return 0
        if self.system.bodies is not None:
            return self.system.n_rigid_motions + self.system.bodies.free_scalar_translations(
                self._held_axial[self.system.dofs.global_ids])
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        dofs = self.system.dofs
        local = dofs.element_dofs
        first = np.broadcast_to(local[:, :1], local.shape).ravel()
        graph = coo_matrix((np.ones(first.size, dtype=np.int8), (first, local.ravel())),
                           shape=(dofs.n_dofs, dofs.n_dofs))
        n_regions, labels = connected_components(graph, directed=False)
        held_regions = np.unique(labels[self._held_axial[dofs.global_ids]]).size
        return self.system.n_rigid_motions + int(n_regions) - int(held_regions)

    def _guided_pencil(self, lowest_target):
        """(ModalPencil of the guided (2.5D) modes at k_z = axial_wavenumber, finish adding their group velocities):
        K(k_z) of the solid elements (fem.elasticity guided form, isotropic), + K_sigma(k_z) of the plane-strain static
        state (stress_stiffening: the in-plane sigma on every amplitude + k_z^2 sigma_zz), + j K(eta C)
        (mechanical_loss_factor), every term and the mass stretched in an elastic PML ring (x, y only; PML modes
        filtered); free: not held (W by Fixed / Fixed (domain) and the clamped ring side). At k_z = 0 free rigid motions
        need a target > 0 (dropped there)."""
        system = self.system
        wavenumber = self.axial_wavenumber
        coefficients = self._guided_coefficients()
        rigid_motions = self._guided_rigid_motions()
        if rigid_motions and lowest_target is not None and lowest_target <= 0.0:   # a band shifts above 0 itself
            raise ValueError(f'{self._label()}: at axial_wavenumber 0, {rigid_motions} rigid motion(s) of the guided '
                             'modes are free (a solid region without a held u_x / u_y, or without a held u_z: Fixed '
                             'and Fixed (domain) hold it, Roller and Displacement do not) and the target frequency is '
                             '0, where K - 0 M is singular: set target_frequency > 0, add supports or set '
                             'axial_wavenumber > 0')
        dofs = system.dofs
        stretch = system.stretch_arguments().get('stretch')
        self.modal_mass = assemble_guided_mass(dofs, self._solid_density('an eigenfrequency study'), stretch=stretch)
        stiffness = [assemble_guided_stiffness(dofs, coefficients, wavenumber, stretch=stretch)]
        if self.prestressed:
            if self._prestress is None or not self._prestress[0]:
                self.solve_static_state(with_loads=True)
            if self._guided_prestress is not None:
                stiffness.append(assemble_guided_geometric_stiffness(dofs, self._guided_prestress, wavenumber,
                                                                     stretch=stretch))
        eta = self._loss_factors()
        loss = ({name: np.asarray(values, dtype=np.float64) * eta for name, values in coefficients.items()}
                if eta.any() else None)
        if loss is not None:   # K_el (1 + j eta), K_sigma lossless
            stiffness.append(1j * assemble_guided_stiffness(dofs, loss, wavenumber, stretch=stretch))
        held = np.concatenate([system.held[dofs.global_ids], self._held_axial[dofs.global_ids, None]], axis=1)
        shell = (None if system.pml is None else
                 ring_only_dofs(dofs.element_dofs, dofs.mesh.pml_faces[dofs.elements] == 0, dofs.n_dofs,
                                GUIDED_COMPONENTS))
        pencil = ModalPencil(pattern_sum(stiffness) if len(stiffness) > 1 else stiffness[0], self.modal_mass,
                             ~held.reshape(-1), GUIDED_COMPONENTS, self.eigen_solver, rigid_motions=rigid_motions,
                             damped=loss is not None, shell_dofs=shell, axial_wavenumber=wavenumber,
                             pml_text='' if system.pml is None else system.pml.text(),
                             loss_text='' if loss is None else 'mechanical_loss_factor')
        prestress = self._guided_prestress if self.prestressed else None

        def slope():
            """dK / dk_z of every pencil term (stiffness, K_sigma, loss) at k_z."""
            terms = [assemble_guided_stiffness(dofs, coefficients, wavenumber, stretch=stretch, derivative=True)]
            if prestress is not None:
                terms.append(assemble_guided_geometric_stiffness(dofs, prestress, wavenumber, stretch=stretch,
                                                                 derivative=True))
            if loss is not None:
                terms.append(1j * assemble_guided_stiffness(dofs, loss, wavenumber, stretch=stretch, derivative=True))
            return pattern_sum(terms) if len(terms) > 1 else terms[0]

        mass = self.modal_mass
        return pencil, lambda solve: with_group_velocities(solve, slope, mass, wavenumber)

    def modal_overlap_data(self):
        """Host data the g0 overlap (optomechanics_fem) reads after an eigenfrequency solve: kind 'triangles', the solid
        Lagrange map and components of the modes, solid elements, p11 / p12 / p44 per element and the consistent mass."""
        if self.eigen_solve is None or self.modal_mass is None:
            raise ValueError(f'{self._label()}: no eigenfrequency solve yet')
        if self.guided:
            raise ValueError(f'{self._label()}: the optomechanical overlap of guided (2.5D) modes on a triangle mesh '
                             'is not modelled (use a tensor mesh)')
        materials = self.domain.materials
        return {'kind': TRIANGLE_MESH, 'axisymmetric': self._axisymmetric, 'azimuthal_order': self.azimuthal_order,
                'dofs': self.system.dofs, 'components': self.system.components,
                'solid': np.array(self._solid, dtype=bool),
                'p11': _host(materials.photoelastic_p11), 'p12': _host(materials.photoelastic_p12),
                'p44': _host(materials.photoelastic_p44), 'mass': self.modal_mass, 'axial_wavenumber': None}

    def mode_weights(self, number, weighting):
        """MechanicalBathSolver hook: (points (n, 2) [m], weights (n,)) of vibration mode `number` on the solid window
        elements (bath.triangle_mode_weights)."""
        return triangle_mode_weights(self, number, weighting)

    def resonance_quality(self, number):
        """MechanicalBathSolver hook: Q of the damped pencil of vibration mode `number` (inf undamped)."""
        return triangle_resonance_quality(self, number)

    def select_resonance(self, number):
        """Show mode `number` (1-based): displacement, strain and the modal stress (no thermal part, no initial stress)
        of the peak-normalised mode shape and its time-averaged energy densities (a damped complex mode: its real part,
        u_abs = |u|)."""
        resonance = self.eigen_solve.resonances[number - 1]
        wavenumber = self.eigen_solve.info.get('axial_wavenumber')   # a guided solve: (U_x, U_y, W) at its k_z
        components = self.system.components if wavenumber is None else GUIDED_COMPONENTS
        mode = np.asarray(resonance.displacement).reshape(-1, components)
        if np.iscomplexobj(mode):   # eta only: the modes take the relaxed moduli (no omega-dependent ones)
            self._show_harmonic(mode, omega=resonance.omega, viscoelastic=False, wavenumber=wavenumber)
        else:
            self.system.unknown = np.array(mode, dtype=np.float64)
            self._complex_displacement = None
            self._write_outputs(thermal=False, omega=resonance.omega, wavenumber=wavenumber)
        self._shows_mode, self._shows_harmonic = True, False
        self.selected_resonance = number

    def _buckling_refused(self) -> str:
        """FEMSolidCommon.solve_buckling hook: geometric nonlinearity (the linear buckling pencil is about the
        undeformed state), generalized plane strain (K_sigma lacks the axial strain), or _eigen_only's PML, Bloch phase
        or azimuthal order."""
        if self.geometric_nonlinearity:
            return 'geometric_nonlinearity (linear buckling linearises about the undeformed state; turn it off)'
        if self.out_of_plane == GENERALIZED_PLANE_STRAIN:
            return 'out_of_plane generalized_plane_strain (use plane_strain, plane_stress or axisymmetric)'
        return self._eigen_only()

    def _show_buckling_shape(self) -> None:
        self._complex_displacement = None
        self._write_outputs(thermal=False)

    def _stiffness_loss(self):
        """Host CSR eta K of the solid elements (mechanical_loss_factor of the kept operator coefficients; an elastic
        PML ring stretched as K); None when every eta is 0."""
        eta = self._loss_factors()
        if not eta.any():
            return None
        scaled = {name: np.asarray(values, dtype=np.float64) * eta for name, values in self._coefficients.items()}
        return self.system.stiffness(scaled, stretched=self.system.pml is not None)

    # --- frequency_response study hooks -----------------------------------------

    def _clear_harmonic_plans(self):
        """reset_frequency_response hook: the physics drives' records (their bound columns stay: bound before this
        reset) and the kept HarmonicSystem's reduced model."""
        for drive in self.physics_drives:
            drive.reset_records()
        if self._harmonic is not None:
            self._harmonic[1].clear_reduced()

    def _harmonic_inputs(self):
        """(load, HarmonicOperators) of a driven solve: the checks, assembly and harmonic operators (an azimuthal
        order: driven by prescribed displacements only, its load is 0); the load over every unknown (mixed: [f; 0]).
        With physics drives the load is the first bound drive column (bind_physics_drives; ValueError unbound)."""
        operators = self._checked_harmonic_operators()
        system = self.system
        # the load is frequency independent: kept until a load input changes (_loads_dirty) or the dof map / unknown
        # count changes; the dead loads only: the initial stress and thermal strain are static (the prestress), never a
        # drive; the mixed pressure rows carry no load
        kept = self._harmonic_load
        if kept is None or kept[0] is not system.dofs or kept[1].size != operators.n_unknowns:
            if self.physics_drives:   # the drive is the only load (dead loads refused at bind and here)
                load = self._drive_load(system.dofs, operators.n_unknowns)
            else:
                load = self._external_load()
                if self.electrostatic_bias is not None:   # the small voltage on top of the bias
                    load = load + self.electrostatic_bias.drive_load(load.size)
                if load.size < operators.n_unknowns:
                    # booked (estimate): the padded mixed load, float64 (c n_u + n_p,), host (kept per sweep)
                    load = np.concatenate([load, np.zeros(operators.n_unknowns - load.size)])
            load.flags.writeable = False
            self._harmonic_load = (system.dofs, load)
        return self._harmonic_load[1], operators

    def _checked_harmonic_operators(self) -> HarmonicOperators:
        """The HarmonicOperators of a driven solve after its refusals (generalized plane strain; Bloch, periodic axes;
        an elastic PML is solved: its stretched pencil at target_frequency; guided modes) and the assembly they need."""
        if self.guided:
            raise ValueError(f'{self._label()}: axial_wavenumber (guided 2.5D modes) is read by the eigenfrequency '
                             'study only; a frequency response at k_z is not available (create the solid without it)')
        if self.out_of_plane == GENERALIZED_PLANE_STRAIN:
            raise ValueError(f'{self._label()}: generalized plane strain has no frequency response (the uniform eps_zz '
                             'carries no mass)')
        only = '' if getattr(self.harmonic_coupling, 'periodic_cell', False) else (
            self._eigen_only(azimuthal=False, harmonic=True) or ('periodic axes' if any(self.periodic) else ''))
        if only:
            raise ValueError(f'{self._label()}: {only} is solved by the eigenfrequency study only (no frequency '
                             'response yet)')
        system = self.system
        if system.operator_dirty:
            self._assemble()
        if self._harmonic_operators is None:
            self._harmonic_operators = self._build_harmonic_operators()
        return self._harmonic_operators

    def _harmonic_fixed(self, operators) -> np.ndarray:
        """Held values over every unknown of the harmonic system: the system's u values (0 on free dofs), mixed + 0 on
        every pressure dof (the axis ones of m >= 1 and the gauges of enclosed incompressible regions are held at 0);
        ValueError when they change the volume of an enclosed incompressible region (check_held_volumes)."""
        fixed = self.system.fixed_values()
        if fixed.size != operators.n_unknowns:
            fixed = np.concatenate([fixed, np.zeros(operators.n_unknowns - fixed.size)])
        operators.check_held_volumes(fixed, self._label)
        return fixed

    def _split_harmonic(self, solution, operators) -> tuple:
        """(displacement (n_dofs, c), pressure (n_p,) or None) of a harmonic solution over every unknown."""
        n_vector = self.system.components * self.system.dofs.n_dofs
        if solution.size != operators.n_unknowns:
            raise ValueError(f'{self._label()}: a harmonic solution of {solution.size} values, the system has '
                             f'{operators.n_unknowns} unknowns')
        pressure = None if operators.pressure is None else solution[n_vector:]
        return solution[:n_vector].reshape(-1, self.system.components), pressure

    def _harmonic_system(self, operators):
        """The frequency_response.HarmonicSystem of the driven solves (direct and reduced) on the 'linear' runtime (host
        SuperLU, or cuDSS from a DevicePencil: one plan across frequencies; counted there), kept while the assembly,
        the harmonic operators and the relaxed prestress stay (rebuilt otherwise, the old factor handed on as previous);
        an azimuthal order m = 1: on the axis tie prolongation (free over its columns)."""
        if self.prestressed and (self._prestress is None or self._prestress[0]):
            self.solve_static_state(with_loads=False)
        key = (self.system.operator, self._harmonic_operators, self._prestress)
        kept = self._harmonic
        if kept is None or any(old is not new for old, new in zip(kept[0], key)):
            operator = self._pencil_stiffness(with_loads=False) if operators.operator is None else operators.operator
            self._harmonic = (key, harmonic_system(self._gas_coupling(), operator, operators.loss, operators.mass,
                                                   operators.free, column_map=operators.column_map,
                                                   runtime=self.system.runtime,
                                                   previous=None if kept is None else kept[1].factor,
                                                   terms=operators.terms, scale_terms=operators.scale_terms))
        harmonic = self._harmonic[1]
        weights = None if self._drive_columns is None else self._drive_columns[3]
        if harmonic.functionals is not weights:   # bound / dropped physics drives (both None without any drive)
            harmonic.set_functionals(weights)
        return harmonic

    def _harmonic_solve(self, omega, load, operators, fields=True):
        """(x, A x) at omega [rad/s] of (load, operators) = _harmonic_inputs() by the kept HarmonicSystem: one complex
        factor, or its plan_frequency_response model; A x exact only at the record rows; fields False: x too (a direct
        solve keeps its solution for publish_frequency_response, R6)."""
        harmonic = self._harmonic_system(operators)
        if not harmonic.has_output_rows:   # also with fields: A x is read only at the record rows
            harmonic.set_output_rows(self._harmonic_output_rows())
        return harmonic.solve(omega, self._harmonic_fixed(operators), load, fields=fields, product_at_rows=True)

    def _driven_harmonic(self):
        """The HarmonicSystem of the last _harmonic_solve; None with a harmonic_coupling."""
        return None if self.harmonic_coupling is not None else self._harmonic[1]

    def harmonic_parts(self) -> tuple:
        """(load, HarmonicOperators, held values, operator) of a driven solve over every unknown, for an external
        monolithic system (harmonic_coupling): A(omega) = operator + j operators.loss - omega^2 operators.mass + sum_k
        c_k(omega) X_k of operators.terms (host CSR, the unknown numbering of system.dofs x components), the relaxed
        prestress solved first as _harmonic_system does."""
        self._refuse_gas_films('a coupling to sound or to a helium film (their joint system has no film pressure)')
        self._refuse_connectors('a coupling to sound or to a helium film')
        load, operators = self._harmonic_inputs()
        if self.prestressed and (self._prestress is None or self._prestress[0]):
            self.solve_static_state(with_loads=False)
        operator = self._pencil_stiffness(with_loads=False) if operators.operator is None else operators.operator
        return load, operators, self._harmonic_fixed(operators), operator

    def _current_harmonic(self):
        """The kept HarmonicSystem when it belongs to the current harmonic operators (a loss / density change drops
        them only), else None."""
        kept = self._harmonic
        return kept[1] if kept is not None and kept[0][1] is self._harmonic_operators is not None else None

    def _harmonic_output_rows(self) -> np.ndarray:
        """Int64 rows (system dof x c + component) the frequency probes and support reactions read."""
        system = self.system
        components = system.components
        ids = system.dofs.global_ids
        rows = []
        for _, node in self.frequency_probes:
            matches = np.flatnonzero(ids == node)
            if matches.size:
                rows.append(components * int(matches[0]) + np.arange(components))
        for region in self._supports:
            selected = (np.asarray(to_host(region.dof_mask), dtype=bool) & system.held)[ids]
            rows.append(np.flatnonzero(selected.ravel()))
        rows.append(self._gas_output_rows())
        if self.electrostatic_bias is not None:
            rows.append(self.electrostatic_bias.output_rows())
        rows.append(self._surface_rows())   # spring supports, interface layers
        rows.append(self._connector_rows())
        return np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)

    def _refuse_reduced(self, method) -> None:
        """plan_frequency_response hook: ValueError for sweep_method 'modal' with an elastic PML and for several bound
        drive columns (refuse_reduced_drive_columns)."""
        if method == 'modal' and self.pml_faces:
            raise ValueError(f"{self._label()}: sweep_method 'modal' needs the real (K, M) modes of the solid, but an "
                             'elastic PML stretches them complex (its PML modes would fill the basis): use '
                             "sweep_method 'adaptive' or 'direct'")
        if self._drive_columns is not None:
            refuse_reduced_drive_columns(self._label(), method, len(self._drive_columns[3]))

    def _plan_reduced(self, omegas, method, load, operators, reduced):
        """plan_frequency_response hook: the reduced model of the kept HarmonicSystem (_harmonic_system) over omegas
        [rad/s] with the record rows precomputed -> its info dict."""
        harmonic = self._harmonic_system(operators)
        info = harmonic.plan_reduced(omegas, method, self._harmonic_fixed(operators), load, **reduced)
        harmonic.set_output_rows(self._harmonic_output_rows())
        return info

    def solve_frequency_response(self, frequency):
        """frequency_response study hook: the driven harmonic response at frequency [Hz] > 0 of every load and
        prescribed displacement (amplitudes at phase 0; the initial stress is no drive) with the mechanical loss factor,
        (K (1 + j eta) + K_sigma - omega^2 M) u = f by one complex symmetric factor of the kept HarmonicSystem on the
        'linear' runtime (host SuperLU or cuDSS LDL^T, plan reused across frequencies; a free body is regular at f > 0)
        or the plan_frequency_response model; records the frequency probes and support reactions, shows the real parts,
        u_abs = |u| where the field policy asks (a skipped frequency is solved at the record rows only). Mixed: x = [u;
        p], the reactions are the u rows of A x - f (they hold the coupling -B^T p, so they include the pressure)."""
        frequency = float(frequency)
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self._label()}: a frequency response needs a frequency > 0 Hz, got {frequency!r}')
        fields = wants_fields(self._field_policy, frequency)
        omega = 2.0 * math.pi * frequency
        load, operators = self._harmonic_inputs()
        if self.harmonic_coupling is None:
            solution, product = self._harmonic_solve(omega, load, operators, fields)
        else:   # solved inside the coupling's monolithic system; kept for a fields-free publish
            solution, product = self.harmonic_coupling.solid_solution(omega, load, operators)
            self._unpublished_solution = None if fields else solution
        self._add_power_balance(self._driven_harmonic(), frequency)
        self.frequency_points.append(FrequencyPoint(frequency, {}))
        displacement, _ = self._split_harmonic(solution, operators)
        residual, _ = self._split_harmonic(product - load, operators)
        self._record_harmonic(frequency, displacement, residual)
        self._record_gas(omega, solution)
        if self.electrostatic_bias is not None:
            self.electrostatic_bias.record_response(frequency, displacement)
        if self._drive_columns is not None:   # physics drives: every column's readout on this factor
            self._record_drives(frequency, omega)
        if fields:
            self._show_frequency_response(solution, omega)
        self._unpublished_frequency = None if fields else frequency

    def _show_frequency_response(self, solution, omega):
        """Show a response over every unknown of the current harmonic operators (mixed: x = [u; p], the pressure
        unknowns on their space)."""
        operators = self._harmonic_operators
        displacement, pressure = self._split_harmonic(solution, operators)
        self._show_harmonic(displacement, omega=omega, pressure=pressure, space=operators.pressure)

    # --- physics drives (PhysicsDriveHooks: brillouin_scattering) ---

    def _drive_target(self) -> tuple:
        """(dof map, unknown count, (HarmonicOperators,)) for bind_physics_drives after the assembly and harmonic
        operators; ValueError with plane stress / generalized plane strain (the optical stress pairs the plane-strain
        rows). An elastic PML: the drive acts on the window elements only (_drive_inputs), the ring absorbs (its
        radiated power is part of -Im(w^H u): an open, passive system)."""
        if not self._axisymmetric and self.out_of_plane != PLANE_STRAIN:
            raise ValueError(f'{self._label()}: a physics drive (brillouin_scattering) needs out_of_plane plane_strain '
                             f'(its optical stress pairs the plane-strain rows), got {self.out_of_plane}')
        operators = self._checked_harmonic_operators()
        return self.system.dofs, operators.n_unknowns, (operators,)

    def _drive_load_counts(self) -> tuple:
        """(dofs with a dead load: tractions, applied or coupled body forces; dofs held at a value != 0)."""
        loaded = int(np.count_nonzero(self._external_load()))   # m >= 1: raises itself for cos(m phi) loads
        return loaded, int(np.count_nonzero(self.system.fixed_values()))

    def _drive_inputs(self, operators) -> SolidDriveInputs:
        """brillouin_drive.SolidDriveInputs of the last assembly (host copies of every material property, the element
        moduli in their required form); the solved members of the window only (an elastic PML ring is no physical
        medium: no drive point or reference cell there; without a ring every member is a window element)."""
        materials = self.domain.materials
        values = {name: np.array(_host(getattr(materials, name))) for name in materials.property_names()}   # copies
        for array in values.values():
            array.flags.writeable = False
        moduli = self._viscoelastic_moduli()
        if moduli is None:   # E / nu (or c_ij) only: the laws of the relaxed moduli
            window = self._elastic_elements
            moduli = element_moduli(materials, window, np.where(window, values['youngs_modulus'], 0.0),
                                    np.where(window, values['poisson_ratio'], 0.0), self._label, required=True)
        return SolidDriveInputs(label=self._label(), dofs=self.system.dofs, axisymmetric=self._axisymmetric,
                                azimuthal_order=self.azimuthal_order, ring_angle=self.ring_angle,
                                n_unknowns=int(operators.n_unknowns),
                                solid=np.asarray(self._solid, dtype=bool) & self._window_elements,
                                window=np.asarray(self._window_elements, dtype=bool), materials=values,
                                moduli=moduli, locate=self.domain.locate, projection=operators.drive_projection())

    # --- complex records of the frequency response (K4) ------------------------

    def add_frequency_probe(self, node, label='') -> HarmonicProbeRecord:
        """Record the complex displacement (u_x, u_y; an azimuthal order m >= 1: also u_z = U_phi) [m] at mesh node
        `node` at every solved frequency."""
        if not 0 <= int(node) < self.domain.mesh.n_points:
            raise ValueError(f'frequency probe node {node} is not a mesh node')
        components = ('u_x', 'u_y', 'u_z')[:self.system.components]
        record = HarmonicProbeRecord(components, unit='m', label=label or 'Displacement')
        self.frequency_probes.append((record, int(node)))
        return record

    def register_support(self, region):
        """Keep a support feature's region: its complex reaction is recorded per solved frequency."""
        self._supports.append(region)
        self._harmonic_reactions[region.name] = HarmonicProbeRecord(('F_x', 'F_y', REACTION_WORK),
                                                                    unit=self.force_unit,
                                                                    label=f'Reaction of {region.name}')
        return region

    def _record_harmonic(self, frequency, displacement, residual):
        """Record the frequency probes (complex displacement (n_dofs, c) of the solid map at their nodes, 0 off the
        solid) and the support reactions (sum of the complex A x - f over each support's held dofs, x the thickness;
        azimuthal order 1: F_x = sum R_r - sum R_phi, the net force along x (phi = 0) of the cos phi / sin phi
        tractions with the pi ring weight, F_y = 0; m >= 2: no net force, both 0) with their work W = sum R u_held over
        every held component (U_phi included: for a rigid tilt by theta the torque x theta)."""
        probes, supports = self._record_layout()
        system = self.system
        components = system.components
        for (record, _), row in zip(self.frequency_probes, probes):
            values = displacement[row] if row >= 0 else np.zeros(components, dtype=np.complex128)
            record.record(frequency, {name: complex(values[component])
                                      for component, name in enumerate(record.components)})
        depth = 1.0 if self.thickness is None else self.thickness
        order = self.azimuthal_order
        ids = system.dofs.global_ids   # the rows are solid-map dofs, held_values full-mesh ids
        for region, rows in zip(self._supports, supports):
            totals = [depth * complex(residual[component_rows, component].sum())
                      for component, component_rows in enumerate(rows)]
            work = depth * sum(complex(residual[component_rows, component]
                                       @ system.held_values[ids[component_rows], component])
                               for component, component_rows in enumerate(rows))
            if order == 1:
                totals = [totals[0] - totals[2], 0j]
            elif order >= 2:
                totals = [0j, 0j]
            self._harmonic_reactions[region.name].record(frequency, {'F_x': totals[0], 'F_y': totals[1],
                                                                     REACTION_WORK: work})
        self._record_surface_terms(frequency, displacement)
        self._record_connectors(frequency, displacement, residual)

    def _record_layout(self):
        """([solid-map row of each frequency probe node, -1 off the solid], [(held dof rows per component)] per
        support) of the frequency-response records: kept per sweep (reset_frequency_response) and dof map."""
        system = self.system
        kept = self._record_rows
        if kept is None or kept[0] is not system.dofs:
            ids = system.dofs.global_ids
            probes = []
            for _, node in self.frequency_probes:
                matches = np.flatnonzero(ids == node)
                probes.append(int(matches[0]) if matches.size else -1)
            supports = []
            for region in self._supports:
                selected = (np.asarray(to_host(region.dof_mask), dtype=bool) & system.held)[ids]
                supports.append(tuple(np.flatnonzero(selected[:, component])
                                      for component in range(system.components)))
            kept = self._record_rows = (system.dofs, probes, supports)
        return kept[1], kept[2]

    def _build_harmonic_operators(self) -> HarmonicOperators:
        """HarmonicOperators of the last assembly: the loss operator eta K or None (eta = mechanical_loss_factor of the
        solid elements, viscoelastic ones included: eta multiplies their G0, K0), the consistent mass, the system's
        free set (m = 1: the axis tie prolongation, free over its columns) and the viscoelastic group terms (operator
        None: the pencil stiffness); formulation mixed: _mixed_operators. An elastic PML: every term stretched like K
        (loss, mass, group terms: complex symmetric; the pencil stiffness is the stretched K)."""
        if self.formulation == MIXED:
            return self._mixed_operators()
        system = self.system
        loss = self._stiffness_loss()   # stretched with a PML (as the modal pencil), else the plain eta K
        mass = system.mass(self._solid_density('a frequency response'))
        column_map = system.prolongation
        free = system.free if column_map is None else np.ones(column_map.shape[1], dtype=bool)
        terms, groups = self._viscoelastic_terms()
        terms = tuple(terms) + self._spring_frequency_terms()
        return HarmonicOperators(None, loss, mass, free, system.components * system.dofs.n_dofs,
                                 column_map=column_map, terms=terms, groups=groups)

    def _mixed_operators(self) -> HarmonicOperators:
        """HarmonicOperators of the mixed u-p frequency response (solver_common.mixed_harmonic_operators) on the solid
        map of the last assembly: the parameter groups of every member (viscoelastic.parameter_groups: the pressure
        zones, at most MAX_GROUPS), their unit-shear stiffness D_g (one gradient pass), the P1 pressure space and B /
        M_p,g (fem.mixed_elasticity, the elasticity ring weights), the consistent mass; pressure dofs on the axis held
        at 0 at an azimuthal order m >= 1 (through the PML rings too: _axis_ids), the column map at m = 1
        block_diag(axis ties, free pressure selection). An elastic PML: D_g, B, M_p,g and the mass stretched (complex
        symmetric: the stretched coordinates of every integral, so the saddle point keeps its complex symmetry and B^T 1
        its exact row sums). ValueError outside quadratic plane strain / axisymmetric or with a prestress (also refused
        by the constructor and validation)."""
        label = self._label
        if self.order != 2 or (not self._axisymmetric and self.out_of_plane != PLANE_STRAIN) or self.prestressed:
            raise ValueError(f'{label()}: formulation mixed needs discretization quadratic, plane strain or '
                             'axisymmetric and no stress_stiffening / geometric_nonlinearity')
        moduli = self._viscoelastic_moduli()
        if moduli is None:
            raise ValueError(f'{label()}: formulation mixed needs the element moduli (a bug: they are required)')
        system = self.system
        dofs = system.dofs
        n_elements = self.domain.n_elements
        groups = parameter_groups(moduli, self._solid, label)
        indices = group_indices(groups, n_elements)
        stretch = system.stretch_arguments()   # {} without an elastic PML
        # booked (estimate): the unit-shear D_g CSR per group (_unit_group_stiffness), transient until embedded
        # (mixed_harmonic_operators)
        deviatoric = [matrices[0] for matrices in self._unit_group_stiffness(('shear',), indices, len(groups))]
        space = pressure_space(dofs, indices, len(groups))
        coupling, pressure_masses = assemble_pressure_terms(dofs, space, axisymmetric=self._axisymmetric,
                                                            azimuthal_order=self.azimuthal_order, **stretch)
        pressure_free = np.ones(space.n_dofs, dtype=bool)
        if self.azimuthal_order:   # a cos(m phi) pressure is regular on the axis only when 0 there (x_lo: r = 0)
            pressure_free[axis_pressure_dofs(space, self._axis_ids())] = False
        return mixed_harmonic_operators(groups, deviatoric, coupling, pressure_masses, space,
                                        system.mass(self._solid_density('a frequency response')), system.free,
                                        pressure_free, system.prolongation, label)

    def _refuse_frequency_moduli(self) -> None:
        """FEMSolidCommon._viscoelastic_terms hook: ValueError with plane stress (its sigma_zz = 0 condensation is not
        linear in the moduli)."""
        if self.out_of_plane == PLANE_STRESS:
            raise ValueError(f'{self._label()}: frequency-dependent moduli are not available with plane_stress (its '
                             'sigma_zz = 0 condensation is not linear in the moduli): use plane_strain')

    def _unit_group_stiffness(self, parts, indices, n_groups):
        """[per group [CSR per part]] of the unit-modulus stiffness ('shear': G = 1 deviatoric, 'bulk': K = 1) of each
        parameter group (indices: group per element, -1 outside), one gradient pass for every group (the viscoelastic
        group terms, the mixed D_g); an elastic PML: stretched as K."""
        system = self.system
        n_elements = self.domain.n_elements
        # booked (estimate): the group CSRs (float64; complex128 stretched with an elastic PML, as K; solid-map
        # numbering) of every (group, part), kept with the operators (mixed D_g: transient until embedded)
        return assemble_elastic_stiffness_groups(
            system.dofs, [unit_operator_coefficients(part, n_elements, self._axisymmetric) for part in parts],
            indices, n_groups, axisymmetric=self._axisymmetric, azimuthal_order=self.azimuthal_order,
            **system.stretch_arguments())

    def _harmonic_pair(self, shear, bulk, loss, members, deviatoric=False):
        """FEMSolidCommon._harmonic_moduli hook: stiffness.harmonic_stiffness_pair of the last assembly."""
        return harmonic_stiffness_pair(self._stiffness, shear, bulk, loss, members, deviatoric=deviatoric)

    def _show_harmonic(self, displacement, omega=None, pressure=None, viscoelastic=True, space=None, wavenumber=None):
        """Write the real parts of a complex response or damped mode (n_dofs, c) into the outputs (no thermal part, no
        initial stress: both are static), u_abs = |u| (nodal and at the centroids), the imaginary parts (u_x_im /
        u_y_im / u_z_im), the complex-correct stresses Re(C*(omega) eps(u)) (viscoelastic False: a damped mode, eta
        only) with the pressure fields and the time-averaged energy densities at omega [rad/s]; reactions become
        unavailable. pressure: the mixed formulation's complex pressure unknowns (n_p,) on its PressureSpace `space`
        (sigma = 2 G* dev eps - p I, the pressure fields from p), else None (the displacement formulation). wavenumber:
        k_z of a guided mode (displacement (n_dofs, 3)), else None."""
        if (pressure is None) != (self.formulation != MIXED) or (pressure is None) != (space is None):
            raise ValueError(f'{self._label()}: a shown mixed response needs its pressure unknowns and space (and only '
                             'the mixed formulation has them)')
        self.system.unknown = np.ascontiguousarray(displacement.real)
        omega = 0.0 if omega is None else float(omega)
        self._write_outputs(thermal=False, prestress=False, omega=omega,
                            imaginary=np.ascontiguousarray(displacement.imag),
                            moduli=self._harmonic_moduli(omega, viscoelastic), wavenumber=wavenumber)
        if pressure is not None:   # after _write_outputs (which resets them), as the complex displacement
            # booked (estimate): the shown pressure, complex128 (n_p,), host (one per snapshot solution state)
            self._pressure = np.array(pressure, dtype=np.complex128)
            self._pressure_space = space
        self._complex_displacement = np.array(displacement, dtype=np.complex128)   # read by the primary group
        self._shows_mode, self._shows_harmonic = False, True
        self.selected_resonance = None

    # --- snapshot solutions (FEMSolidCommon.solution_state hooks) ----------------
    def _shown_solution(self) -> dict:
        """Host copies of what the pending outputs compute from: displacement, a shown complex response, the
        generalized plane-strain terms and the _write_outputs settings."""
        return {'unknown': np.array(self.system.unknown), 'complex': _copy_or_none(self._complex_displacement),
                'imaginary': _copy_or_none(self._output_imaginary), 'axial_terms': np.array(self._axial_terms),
                'thermal': self._output_thermal, 'prestress': self._output_prestress, 'omega': self._output_omega,
                'green_lagrange': self._output_green_lagrange, 'wavenumber': self._output_wavenumber,
                'moduli': self._output_moduli,   # read-only (C', C'') of that frequency: shared, never written
                'pressure': _copy_or_none(self._pressure),
                'pressure_space': self._pressure_space,   # read-only, shared (its operators may be rebuilt since)
                'process': None if self.process_steps is None else self.process_steps.shown_state()}

    def _show_solution_state(self, shown) -> None:
        """Show a _shown_solution again: its outputs pending, computed on the next read."""
        self.system.unknown = shown['unknown'].copy()
        if self.process_steps is not None:
            self.process_steps.show_state(shown['process'])
        self._axial_terms = shown['axial_terms'].copy()
        self._write_outputs(thermal=shown['thermal'], prestress=shown['prestress'], omega=shown['omega'],
                            imaginary=_copy_or_none(shown['imaginary']), green_lagrange=shown['green_lagrange'],
                            moduli=shown.get('moduli'), wavenumber=shown.get('wavenumber'))
        self._pressure = _copy_or_none(shown.get('pressure'))
        self._pressure_space = shown.get('pressure_space')
        self._complex_displacement = _copy_or_none(shown['complex'])   # after _write_outputs, as _show_harmonic

    def _computed_outputs(self) -> dict:
        """Host copies of the computed centroid values kept outside the state arrays (Im u, energy densities)."""
        return {name: None if kept is None else {key: values.copy() for key, values in kept.items()}
                for name, kept in (('imag', self._imag_centroids), ('energy', self._derived_centroids))}

    def _restore_computed_outputs(self, computed) -> None:
        """Set _computed_outputs back (None: none, nothing shown)."""
        computed = computed or {'imag': None, 'energy': None}
        self._imag_centroids, self._derived_centroids = (
            None if computed[name] is None else {key: values.copy() for key, values in computed[name].items()}
            for name in ('imag', 'energy'))

    # --- display fields ---------------------------------------------------------

    def field_dofs(self, name):
        """fem DofMap of state field or source slot `name` (the transfer contract): every one is per element (P0)."""
        if name not in self.state() and name not in self.source_slots:
            raise ValueError(f"{self._label()} has no state field or source slot '{name}'")
        return self._p0_dofs()

    def _p0_dofs(self):
        if self._element_dofs is None:
            self._element_dofs = lagrange_dofs(self.domain.mesh, 0)
        return self._element_dofs

    def fem_field(self, component):
        """(Lagrange DofMap, host coefficients) of a field: outputs on the full-mesh P1 / P2 map (0 off the solid),
        inputs and E / nu per element (P0)."""
        self._check_rate_field(component)
        if component in STRESS_MEASURES_2D:   # of the averaged nodal stress components, kept beside them
            refuse_missing_shear(self, component)
            self._ensure_outputs(STRESS_COMPONENTS_2D)
            if 'stress_xx' not in self._nodal:
                return self.system.full_dofs, np.zeros(self.system.n_global)
            if component not in self._nodal:
                self._nodal[component] = measure_field(component, 2, self._nodal.__getitem__)
            return self.system.full_dofs, self._nodal[component]
        if component in SAFETY_FIELDS:   # per element (P0)
            return self._p0_dofs(), shown_field(component, self._utilisation())
        if component in FATIGUE_FIELDS:
            return self._p0_dofs(), fatigue_field(self, component)
        if component == DESIGN_FIELD:
            return self._p0_dofs(), self.design_density()
        if component in MODAL_FIELDS:
            return self.system.full_dofs, modal_field(self, component)
        if (component in OUTPUT_ARRAYS or component in _IMAG_FIELDS or component in _CENTROID_FIELDS
                or component in DYNAMIC_FIELDS_2D):
            self._ensure_outputs((component,))
            values = self._nodal.get(component)   # Im u: 0 unless a complex one is shown (u_z_im: m >= 1 only)
            return self.system.full_dofs, (np.zeros(self.system.n_global) if values is None else values)
        if component in INPUT_ARRAYS or component in MATERIAL_STATE_ARRAYS:
            source = self.fields if component in INPUT_ARRAYS else self.domain.materials
            return self.field_dofs(component), _host(getattr(source, component))
        raise ValueError(f"{self._label()}: field '{component}' is not available on a triangle mesh")

    def window_field(self, component):
        """Backend float32 values of a per-element field on the window elements (renderer.device_field)."""
        xp = self.domain.xp
        if component in SAFETY_FIELDS:
            return xp.asarray(shown_field(component, self._utilisation()), dtype=DTYPE)[self._window_device]
        if component in FATIGUE_FIELDS:
            return xp.asarray(fatigue_field(self, component), dtype=DTYPE)[self._window_device]
        if component == DESIGN_FIELD:
            return xp.asarray(self.design_density(), dtype=DTYPE)[self._window_device]
        if component in MODAL_FIELDS:   # of the nodal values
            centroids = (with_own_values(modal_field(self, component)[self.system.full_dofs.element_dofs], slice(None),
                                         self.own_values(component)) @ lagrange_basis(self.order, CENTROID)[0][0])
            return xp.asarray(np.where(self._solid, centroids, 0.0), dtype=DTYPE)[self._window_device]
        if component in STRESS_MEASURES_2D:   # of the centroid stresses
            refuse_missing_shear(self, component)
            self._ensure_outputs(STRESS_COMPONENTS_2D)
            return measure_field(component, 2, lambda name: getattr(self.fields, name)[self._window_device], DTYPE)
        self._ensure_outputs((component,))
        if component in DYNAMIC_FIELDS_2D:
            self._check_rate_field(component)
            return xp.asarray(self._rate_centroids(component), dtype=DTYPE)[self._window_device]
        if component in _IMAG_FIELDS or component in _CENTROID_FIELDS:
            kept = self._imag_centroids if component in _IMAG_FIELDS else self._derived_centroids
            values = None if kept is None else kept.get(component)   # u_z_im: kept at m >= 1 only
            values = np.zeros(self.domain.n_elements) if values is None else values
            return xp.asarray(values, dtype=DTYPE)[self._window_device]
        source = self.domain.materials if component in MATERIAL_STATE_ARRAYS else self.fields
        return getattr(source, component)[self._window_device]

    def _rate_centroids(self, component) -> np.ndarray:
        """Host (n_elements,) centroid values of a rate field (v_* / a_*) from its nodal values on the full map (0 off
        the solid)."""
        basis = lagrange_basis(self.order, CENTROID)[0][0]   # (n_local,) at the reference centroid
        element_dofs = self.system.full_dofs.element_dofs   # every mesh element, numbered by the global ids
        prefix, axis = component.split('_')
        axes = ('x', 'y') if axis == 'abs' else (axis,)
        parts = []
        for name in axes:
            nodal = self._nodal.get(f'{prefix}_{name}')
            parts.append(np.zeros(element_dofs.shape[0]) if nodal is None else nodal[element_dofs] @ basis)
        values = np.sqrt(sum(part ** 2 for part in parts)) if axis == 'abs' else parts[0]
        return np.where(self._solid, values, 0.0)

    # --- structural dynamics hooks (structural_dynamics.DynamicSolid) ---------------

    def _refuse_dynamic_settings(self) -> list:
        refused = []
        if self.azimuthal_order:
            refused.append(f'azimuthal order {self.azimuthal_order}')
        if self.out_of_plane == GENERALIZED_PLANE_STRAIN:
            refused.append('out_of_plane generalized_plane_strain')
        if self.pml_faces:
            refused.append('an elastic PML')
        if any(self.periodic):
            refused.append('periodic axes')
        return refused

    def _dynamic_held_index(self) -> np.ndarray:
        return np.flatnonzero(~self.system.free)

    def _dynamic_nodal(self, vector) -> np.ndarray:
        system = self.system
        nodal = np.zeros((system.n_global, system.components))
        nodal[np.searchsorted(system.full_dofs.global_ids, system.dofs.global_ids)] = np.reshape(
            vector, (-1, system.components))
        return nodal

    def _initial_dofs(self, elements) -> tuple:
        system = self.system
        ids = system.global_ids_of_elements(elements)
        return ids, system.full_dofs.dof_points()[ids]

    def _initial_vector(self, values) -> np.ndarray:
        return np.array(values[self.system.dofs.global_ids], dtype=np.float64).reshape(-1)

    def _dynamic_depth(self) -> float:
        return 1.0 if self.thickness is None else self.thickness

    # --- internals ----------------------------------------------------------------

    def _element_stiffness(self):
        """(host ElementStiffness of the window elements, viscoelastic.ElementModuli or None): E / nu, the shear_modulus /
        bulk_modulus route (relaxed G0, K0; an unset K0 (mixed): deviatoric) or the c_ij entries; ring elements void
        unless an elastic PML makes them stiff. ValueError for a poisson_ratio outside (-1, 0.5), a c_ij set that is not
        positive definite or mixed with isotropic / viscoelastic moduli in one element, shear couplings in an
        axisymmetric solid and any c_ij entry with an azimuthal order m >= 1."""
        materials = self.domain.materials
        window = self._elastic_elements
        lame_lambda, mu, moduli = self._relaxed_lame()
        names = set(materials.property_names())
        tensor = {name: np.where(window, _host(getattr(materials, name)), np.nan) if name in names else None
                  for name in STIFFNESS_TENSOR_ARRAYS}
        self._refuse_mixed_routes(tensor, moduli, _ISOTROPIC_PATTERN)
        stiffness = element_stiffness(lame_lambda, mu, tensor, np.float64)
        if self.azimuthal_order and stiffness.anisotropic:
            raise ValueError(f'{self._label()}: azimuthal order {self.azimuthal_order} takes isotropic materials only '
                             '(youngs_modulus / poisson_ratio; the r-phi and z-phi shear moduli of a c_ij set are not '
                             'defined in 2D)')
        check_plane_stiffness(stiffness, self._label, self._axisymmetric, self.out_of_plane == PLANE_STRAIN,
                              self.out_of_plane, model_check_of(self.domain))
        return stiffness, moduli

    def _assemble(self):
        """Element stiffness, the operator coefficients of the condition (plane stress condensed, generalized plane
        strain = plane strain; axisymmetric with the hoop terms) and the system assembly (the factor follows lazily);
        the members of the formulation (viscoelastic.member_mask) and the omega-dependent ones."""
        self._ensure_outputs()   # pending outputs read the stiffness, dof map and unknown of their solve
        self._check_connectors()
        stiffness, moduli = self._element_stiffness()
        self._drop_host_inputs()   # beta and the solid-masked inputs follow the new stiffness
        self._stiffness = stiffness
        self._moduli = moduli
        if moduli is None:   # no modulus / viscoelastic array: the relaxed stiffness decides (displacement)
            self._solid = np.asarray(stiffness.solid, dtype=bool)
            self._frequency_elements = None
        else:
            self._solid = member_mask(moduli, self._elastic_elements, self.formulation, self._label, stiffness.solid,
                                      validated_check(self.domain))
            self._frequency_elements = self._solid & moduli.frequency_dependent
        self._keep_present_elements()
        coefficients = dict(zip(OPERATOR_NAMES, operator_coefficients(stiffness, self.out_of_plane == PLANE_STRESS)))
        if self._axisymmetric:
            coefficients.update({name: stiffness[name] for name in HOOP_NAMES})
        self._coefficients = coefficients
        self._harmonic_operators = None
        self._prestress = None
        self._unit_axial = None
        self._pml_stiffness = None
        self._tangent_assembler = None            # the solid map, held set or coefficients may have changed
        self._nonlinear_start.forget_last()
        if self.pml_faces:
            self.system.pml = self._pml_ring()
        self.system.assemble(coefficients, self._solid)
        for crack in self.cracks:   # tips and rings on this solid
            crack.bind(self)

    def _pml_ring(self):
        """fem.pml.PMLStretch of the elastic PML ring at target_frequency (the eigenfrequency target; the reference of
        a frequency response sweep: frequency independent, absorbing R^(f / target) at f) for the fastest wave
        sqrt(max c_II / rho) of the ring's solid elements (the window's when the ring is void; relaxed moduli: K0 + 4 /
        3 G0 of a mixed liquid). ValueError when no ring member carries a wave (incompressible liquids only)."""
        coefficients = self._coefficients
        names = ('c11', 'c22', 'c66') + (('c33',) if self._axisymmetric else ())
        diagonal = np.max(np.stack([np.asarray(_host(coefficients[name])) for name in names]), axis=0)
        speed = ring_wave_speed(diagonal, _host(self.domain.materials.rho), self._solid, self._window_elements,
                                self._label)
        if not speed > 0.0:   # mixed: every ring member incompressible without a shear modulus (c_II = 0)
            raise ValueError(f'{self._label()}: the elastic PML ring holds no member with a wave speed (an '
                             'incompressible liquid, no bulk_modulus or shear modulus, has no sound wave to set the '
                             'PML strength): give the liquid at the PML faces a bulk_modulus')
        return elastic_pml_ring(self.domain.mesh, self.pml_faces, 2.0 * math.pi * self.target_frequency, speed,
                                self.pml_reflection, self._axisymmetric, self._label)

    # --- generalized plane strain (superposition, as generalized_plane_strain.py on the tensor mesh) ---------------

    def _term_values(self, term, points):
        """h_term at points (..., 2): 1, x - x_ref, y - y_ref (reference = the window centre)."""
        if term == 0:
            return np.ones(points.shape[:-1])
        return points[..., term - 1] - self._term_geometry.reference[term - 1]

    def _term_integral(self, values, *terms) -> float:
        """Integral over the solid elements of per-element values times the product of the terms' h (quadrature exact
        on straight elements: sum of the load vector of the solid map, the shape functions sum to 1)."""
        values = np.asarray(values, dtype=np.float64)

        def integrand(points, elements):
            product = np.broadcast_to(values[elements][:, None], points.shape[:-1])
            for term in terms:
                product = product * self._term_values(term, points)
            return product
        return float(np.sum(assemble_load(self.system.dofs, integrand, degree=2 * self.order + 2,
                                          axisymmetric=False)))

    def _unit_axial_solves(self):
        """(terms, loads f_k = -int B^T (c13, c23, c36) h_k dA, homogeneous solutions u_k, condition matrix S_mk =
        int c33 h_k h_m dA - u_k . f_m) of the free terms; ValueError when S is not positive definite."""
        system, stiffness = self.system, self._stiffness
        coupling = np.stack([_host(stiffness.entry('1', '3')), _host(stiffness.entry('2', '3')),
                             _host(stiffness.entry('3', '6'))], axis=1)
        terms = self.bending_terms
        loads, solutions = [], []
        for term in terms:
            load = -assemble_stress_load(system.dofs, coupling,
                                         weight=lambda points, term=term: self._term_values(term, points))
            loads.append(load)
            solutions.append(system.solve_homogeneous(load))
        c33 = _host(stiffness['c33'])
        matrix = condition_matrix(terms, loads, solutions,
                                  lambda term_k, term_m: self._term_integral(c33, term_k, term_m),
                                  lambda solution, load: float(solution @ load), self._label(), 'elements')
        return terms, loads, solutions, matrix

    def _solve_generalized(self):
        """eps_zz = e0 + e1 (x - x_ref) + e2 (y - y_ref) on the eps_zz = 0 static solve by superposition of the unit
        terms (kept until the next assembly): int sigma_zz h_m dA = (F, moments) hold exactly (int c3J S_J h_m = -u .
        f_m by the same quadrature); the kept load gains sum e_k f_k, so reactions stay K u - f."""
        system = self.system
        if self._unit_axial is None:
            self._unit_axial = self._unit_axial_solves()
        terms, loads, solutions, matrix = self._unit_axial
        thermal_stress_z = self._free_stress()[2]
        targets = condition_targets(self._term_geometry, self.axial_force, *self.bending_moments)
        displacement = system.unknown.reshape(-1)
        values = strain_term_values(matrix, terms, loads, targets,
                                    lambda term: self._term_integral(thermal_stress_z, term),
                                    lambda load: float(displacement @ load))
        coefficients = np.zeros(3)
        for term, value, load, solution in zip(terms, values, loads, solutions):
            coefficients[term] = value
            displacement = displacement + value * solution
            system.load = system.load + value * load
        system.unknown = displacement.reshape(-1, COMPONENTS)
        self._axial_terms = coefficients

    def _axial_strain_at(self, points):
        """eps_zz of the last generalized plane-strain solve at points (..., 2)."""
        return sum(self._axial_terms[term] * self._term_values(term, points) for term in range(3))

    # --- outlines between bodies (solid_outlines.SolidOutlines) ---
    def _outline_stiffness(self) -> np.ndarray:
        values = np.stack([_host(column) for column in self._stiffness.values.values()], axis=1)
        return np.where(np.asarray(self._stiffness.solid, dtype=bool)[:, None], values, 0.0)

    def _outline_expansion(self) -> np.ndarray:
        return np.stack(self._expansion(), axis=1)

    def _expansion(self):
        """Host (alpha_xx, alpha_yy, alpha_zz) [1/K] per element (cached, read-only)."""
        materials = self.domain.materials
        return self._host_input('expansion', lambda: tuple(_host(getattr(materials, name))
                                                           for name in ('alpha_xx', 'alpha_yy', 'alpha_zz')))

    def _thermal_coefficients(self, plane_stress=False):
        """(beta_x, beta_y, beta_z, beta_xy) of the last assembly's stiffness (plane_stress: reduced; cached)."""
        return self._host_input(('beta', plane_stress), lambda: thermal_coefficients(
            self._stiffness, *self._expansion(), plane_stress=plane_stress))

    def _free_strain(self):
        """Host (x, y, z) free strain alpha dT + the coupled swelling strain per element (cached, read-only)."""
        def compute():
            change, swelling = self._temperature_change(), self._swelling()
            return tuple(alpha * change if swelling is None else alpha * change + swelling
                         for alpha in self._expansion())
        return self._host_input('free strain', compute)

    def _free_stress(self, plane_stress=False):
        """Host (x, y, z, xy) stress C : _free_strain that would hold the free strain back: beta dT + the swelling part
        (plane_stress: reduced; cached, read-only)."""
        def compute():
            change, swelling = self._temperature_change(), self._swelling()
            stress = tuple(_host(beta) * change for beta in self._thermal_coefficients(plane_stress=plane_stress))
            if swelling is None:
                return stress
            added = thermal_coefficients(self._stiffness, swelling, swelling, swelling, plane_stress=plane_stress)
            return tuple(thermal + _host(part) for thermal, part in zip(stress, added))
        return self._host_input(('free stress', plane_stress), compute)

    def _total_load(self, dead_loads=True):
        """Load vector of the solid dofs: (dead_loads) tractions and applied + coupled body forces on the solid
        elements, the free-strain load int B^T C (alpha dT + swelling) (plane stress: reduced C) and the initial-stress
        force -int B^T sigma0 dV."""
        system = self.system
        dofs = system.dofs
        axisymmetric = self._axisymmetric
        load = self._external_load() if dead_loads else np.zeros(COMPONENTS * dofs.n_dofs)
        if system.bloch is not None:
            system.dead_load = load.copy()   # what must balance (bloch3d.CellGauge)
        initial = self._initial_stress()
        if initial is not None:
            load += initial_stress_force(dofs, initial[:, self._stress_rows()], axisymmetric=axisymmetric)
        stress_x, stress_y, stress_z, stress_xy = self._free_stress(plane_stress=self.out_of_plane == PLANE_STRESS)
        rows = (stress_x, stress_y, stress_z, stress_xy) if axisymmetric else (stress_x, stress_y, stress_xy)
        load += assemble_stress_load(dofs, np.stack(rows, axis=1), axisymmetric=axisymmetric)
        self._add_opening_load(load)   # heated interface layers
        return load

    def _external_load(self):
        """The dead-load part of _total_load (2 n_dofs): tractions and the applied + coupled body forces of the solid
        window elements (no initial-stress or thermal term; no load in an elastic PML ring). An azimuthal order m >= 1
        (a frequency response driven by prescribed displacements): zeros (c n_dofs), ValueError when a traction or body
        force is set (cos(m phi) loads are not modelled)."""
        dofs = self.system.dofs
        axisymmetric = self._axisymmetric
        if self.azimuthal_order:
            coupled = (np.any(_host(self.fields.body_force_x)[self._solid] != 0.0)
                       or np.any(_host(self.fields.body_force_y)[self._solid] != 0.0))
            if (any(t_x or t_y for _, t_x, t_y in self._tractions) or self._pressures.loaded
                    or self._body_force[self._solid].any() or coupled or self._coupled_traction is not None):
                raise ValueError(f'{self._label()}: azimuthal order {self.azimuthal_order}: cos(m phi) tractions and '
                                 'body forces are not modelled; drive the frequency response by prescribed '
                                 'displacements')
            return np.zeros(self.system.components * dofs.n_dofs)
        load = np.zeros(COMPONENTS * dofs.n_dofs)
        for edges, t_x, t_y in self._tractions:
            load += assemble_edge_traction(dofs, edges, t_x, t_y, axisymmetric=axisymmetric)
        self._pressures.add_load(load)
        if self._coupled_traction is not None:
            load += assemble_edge_traction(dofs, *self._coupled_traction, axisymmetric=axisymmetric)
        coupled = np.stack([_host(self.fields.body_force_x), _host(self.fields.body_force_y)], axis=1)
        # window members only: an elastic PML ring takes no load (a coupled slot reaches its elements by the clamped-
        # centroid rule; without a ring every member is a window element)
        body = np.where((self._solid & self._window_elements)[:, None], self._body_force + coupled, 0.0)
        body = self._designed_body_force(body)
        load += assemble_body_load(dofs, body[:, 0], body[:, 1], axisymmetric=axisymmetric)
        if self.inertial_loads is not None:   # acceleration_load, centrifugal_load
            load += self.inertial_loads.vector()
        for crack in self.cracks:   # the pressure on its faces
            load += crack.load(dofs, axisymmetric)
        for connector in self.system.connectors:   # force and moment on its reference point
            connector.add_load(load)
        return load

    def _point_outputs(self, elements, strains, thermal, points=None, prestress=False, energy_scale=0.5,
                       material=None, imaginary_strains=None, pressure=None):
        """{output: (m, q)} strain / stress values at points (m, q, 2) of mesh elements from Voigt strains (m, q, k; k
        = 6 for an azimuthal order or a guided mode: the outputs are the cos parts at phi = 0): the out-of-plane strain
        of the condition (plane stress sigma_zz = 0, generalized plane strain e0 + e1 x + e2 y, axisymmetric the hoop
        row, guided k_z W), sigma = C eps - C : (alpha dT + swelling) (thermal False: no free strain and eps_zz = 0, a
        mode shape) + the initial stress sigma0 (prestress: a static solve); strain_energy_density = energy_scale x
        (C eps_el) : eps_el (no sigma0; azimuthal: + the sin shears mu (g_zt^2 + g_rt^2)); pressure = -tr(sigma) / 3,
        pressure_im 0. material (C', C'') ElementStiffness (a shown response / damped mode, _harmonic_moduli; thermal
        and prestress False): _complex_point_outputs of the real strains and imaginary_strains (None = 0) with the
        pressure unknowns at the points (complex (m, q) or None, the mixed formulation)."""
        if material is not None:
            if thermal or prestress:
                raise ValueError(f'{self._label()}: complex outputs take no thermal part or initial stress')
            return self._complex_point_outputs(elements, strains, imaginary_strains, material, pressure, energy_scale)
        stiffness = _restricted(self._stiffness, elements)
        rows = strains.shape[-1]
        strain_xx, strain_yy, shear = strains[..., 0], strains[..., 1], strains[..., 2 if rows == 3 else 3]
        free_xx = free_yy = free_zz = held_xx = held_yy = held_zz = held_xy = 0.0   # free strain, C : free strain
        if thermal:
            free_xx, free_yy, free_zz = (values[elements][:, None] for values in self._free_strain())
            held_xx, held_yy, held_zz, held_xy = (values[elements][:, None] for values in self._free_stress())
        if self._axisymmetric or rows == GUIDED_ROWS:   # the hoop row, or zz = k_z W of guided strains (planar)
            strain_zz = strains[..., 2]
        elif self.out_of_plane == PLANE_STRESS:
            strain_zz = plane_stress_strain(stiffness, strain_xx, strain_yy, shear, held_zz)
        elif self.out_of_plane == GENERALIZED_PLANE_STRAIN and thermal:
            strain_zz = self._axial_strain_at(points)
        else:
            strain_zz = np.zeros_like(strain_xx)
        stress_xx, stress_yy, stress_zz, stress_xy = elastic_stress(stiffness, strain_xx, strain_yy, strain_zz, shear)
        stress_xx = stress_xx - held_xx
        stress_yy = stress_yy - held_yy
        stress_xy = stress_xy - held_xy
        stress_zz = np.zeros_like(strain_xx) if self.out_of_plane == PLANE_STRESS else stress_zz - held_zz
        elastic_xx = strain_xx - free_xx
        elastic_yy = strain_yy - free_yy
        elastic_zz = strain_zz - free_zz   # axisymmetric: the hoop part
        contraction = stress_xx * elastic_xx + stress_yy * elastic_yy + stress_zz * elastic_zz + stress_xy * shear
        if rows == GUIDED_ROWS:   # the sin-part shears of an azimuthal order / guided mode (isotropic: c44 = c55 = c66)
            contraction = contraction + stiffness['c66'] * (strains[..., 4] ** 2 + strains[..., 5] ** 2)
        initial = self._initial_stress() if prestress else None
        if initial is not None:   # columns xx, yy, xy, zz (axisymmetric: rr, zz, rz, hoop)
            stress_xx = stress_xx + initial[elements, 0][:, None]
            stress_yy = stress_yy + initial[elements, 1][:, None]
            stress_xy = stress_xy + initial[elements, 2][:, None]
            stress_zz = stress_zz + initial[elements, 3][:, None]
        von_mises = np.sqrt(0.5 * ((stress_xx - stress_yy) ** 2 + (stress_yy - stress_zz) ** 2
                                   + (stress_zz - stress_xx) ** 2) + 3.0 * stress_xy ** 2)
        return {'strain_xx': strain_xx, 'strain_yy': strain_yy, 'strain_xy': 0.5 * shear,
                'elastic_strain_xx': elastic_xx, 'elastic_strain_yy': elastic_yy, 'elastic_strain_zz': elastic_zz,
                'stress_xx': stress_xx, 'stress_yy': stress_yy, 'stress_xy': stress_xy, 'stress_zz': stress_zz,
                'von_mises': von_mises, 'strain_energy_density': energy_scale * contraction,
                'pressure': -(stress_xx + stress_yy + stress_zz) / 3.0, 'pressure_im': np.zeros_like(strain_xx)}

    def _part_strains(self, storage, strains):
        """(xx, yy, zz, shear) of Voigt strains (m, q, k) of one part of a complex solution: zz the hoop row, the plane
        stress condensation (on the storage C', its eps_zz is real-linear) or 0."""
        rows = strains.shape[-1]
        strain_xx, strain_yy, shear = strains[..., 0], strains[..., 1], strains[..., 2 if rows == 3 else 3]
        if self._axisymmetric or rows == GUIDED_ROWS:
            strain_zz = strains[..., 2]
        elif self.out_of_plane == PLANE_STRESS:
            strain_zz = plane_stress_strain(storage, strain_xx, strain_yy, shear, 0.0)
        else:
            strain_zz = np.zeros_like(strain_xx)
        return strain_xx, strain_yy, strain_zz, shear

    def _complex_point_outputs(self, elements, strains, imaginary_strains, material, pressure, energy_scale):
        """_point_outputs of a complex solution u_r + j u_i with C* = C' + j C'': Re sigma* = C' eps_r - C'' eps_i
        (- Re p I), pressure / pressure_im = -tr(sigma*) / 3 (the mixed pressure unknowns p replace the volumetric part
        there), strain_energy_density = energy_scale x (eps_r : C' eps_r + eps_i : C' eps_i) (- energy_scale Re(p
        conj(tr eps)), mixed): the storage part; strains / elastic strains the real parts (no thermal part)."""
        storage, loss = (_restricted(part, elements) for part in material)
        rows = strains.shape[-1]
        if imaginary_strains is None:
            imaginary_strains = np.zeros_like(strains)
        real_parts = self._part_strains(storage, strains)
        imaginary_parts = self._part_strains(storage, imaginary_strains)
        storage_real = elastic_stress(storage, *real_parts)
        storage_imaginary = elastic_stress(storage, *imaginary_parts)
        loss_real = elastic_stress(loss, *real_parts)
        loss_imaginary = elastic_stress(loss, *imaginary_parts)
        stress = [a - b for a, b in zip(storage_real, loss_imaginary)]        # xx, yy, zz, xy: Re sigma*
        stress_im = [a + b for a, b in zip(storage_imaginary, loss_real)]     # Im sigma*
        if self.out_of_plane == PLANE_STRESS and not self._axisymmetric:
            stress[2] = np.zeros_like(stress[2])
            stress_im[2] = np.zeros_like(stress_im[2])
        contraction = sum(sigma * strain for sigma, strain in zip(storage_real, real_parts)) + sum(
            sigma * strain for sigma, strain in zip(storage_imaginary, imaginary_parts))
        if rows == GUIDED_ROWS:   # the sin-part shears of an azimuthal order / guided mode (isotropic)
            contraction = contraction + storage['c66'] * (strains[..., 4] ** 2 + strains[..., 5] ** 2
                                                          + imaginary_strains[..., 4] ** 2
                                                          + imaginary_strains[..., 5] ** 2)
        if pressure is not None:   # sigma = 2 G* dev eps - p I (material: the deviatoric pair)
            for normal in range(3):
                stress[normal] = stress[normal] - pressure.real
                stress_im[normal] = stress_im[normal] - pressure.imag
            contraction = contraction - (pressure.real * sum(real_parts[:3]) + pressure.imag * sum(imaginary_parts[:3]))
        stress_xx, stress_yy, stress_zz, stress_xy = stress
        strain_xx, strain_yy, strain_zz, shear = real_parts
        von_mises = np.sqrt(0.5 * ((stress_xx - stress_yy) ** 2 + (stress_yy - stress_zz) ** 2
                                   + (stress_zz - stress_xx) ** 2) + 3.0 * stress_xy ** 2)
        return {'strain_xx': strain_xx, 'strain_yy': strain_yy, 'strain_xy': 0.5 * shear,
                'elastic_strain_xx': strain_xx, 'elastic_strain_yy': strain_yy, 'elastic_strain_zz': strain_zz,
                'stress_xx': stress_xx, 'stress_yy': stress_yy, 'stress_xy': stress_xy, 'stress_zz': stress_zz,
                'von_mises': von_mises, 'strain_energy_density': energy_scale * contraction,
                'pressure': -(stress_xx + stress_yy + stress_zz) / 3.0,
                'pressure_im': -(stress_im[0] + stress_im[1] + stress_im[2]) / 3.0}

    def _strains(self, displacement, reference_points):
        """(displacement (m, q, c), Voigt strains (m, q, k)) of the solid map at reference points: fem.elasticity
        element_strains (Green-Lagrange strains after a nonlinear static solve), or azimuthal_element_strains for an
        order m >= 1."""
        dofs = self.system.dofs
        if self.azimuthal_order:
            return azimuthal_element_strains(dofs, displacement, reference_points, self.azimuthal_order)
        if self._output_wavenumber is not None:   # a shown guided mode (U_x, U_y, W)
            return guided_element_strains(dofs, displacement, reference_points, self._output_wavenumber)
        values, strains = element_strains(dofs, displacement, reference_points, axisymmetric=self._axisymmetric)
        if self._output_green_lagrange:
            strains = green_lagrange_strains(dofs, displacement, reference_points, axisymmetric=self._axisymmetric)
        elif self.process_steps is not None and self._output_thermal:   # a static state: strained since the deposit
            strains = self.process_steps.strain_since_birth(strains, reference_points)
        return values, strains

    def _pressure_points(self, reference_points):
        """Complex (m, q) pressure unknowns of a shown mixed response at reference points of every solid-map element
        (fem.mixed_elasticity.pressure_at), None in the displacement formulation."""
        if self._pressure is None:
            return None
        return pressure_at(self.system.dofs, self._pressure_space, self._pressure, reference_points)

    def _density_values(self):
        """Host rho per element on the solid (0 elsewhere; cached, read-only)."""
        return self._host_input('density', lambda: np.where(self._solid, _host(self.domain.materials.rho), 0.0))

    def _output_values(self, displacement, imaginary, reference_points, thermal, points, prestress, omega):
        """(displacement values (m, q, c), {output: (m, q)}) at reference points of the solid elements: _point_outputs
        and the energy densities, static (omega None) 1/2 sigma : eps_el and 0, else the time averages 1/4 (sigma_r :
        eps_r + sigma_i : eps_i) and 1/4 rho omega^2 |u|^2 (imaginary: Im u (n_dofs, c) or None)."""
        elements = self.system.dofs.elements
        values, strains = self._strains(displacement, reference_points)
        scale = 0.5 if omega is None else 0.25
        squared = np.sum(values ** 2, axis=-1)
        moduli = self._output_moduli
        if moduli is not None:   # C* = C' + j C'': the complex-correct stress and the storage energy in one pass
            imaginary_strains = None
            if imaginary is not None:
                imaginary_values, imaginary_strains = self._strains(imaginary, reference_points)
                squared = squared + np.sum(imaginary_values ** 2, axis=-1)
            outputs = self._point_outputs(elements, strains, thermal, points, prestress, energy_scale=scale,
                                          material=moduli, imaginary_strains=imaginary_strains,
                                          pressure=self._pressure_points(reference_points))
        else:
            outputs = self._point_outputs(elements, strains, thermal, points, prestress, energy_scale=scale)
            if imaginary is not None:
                imaginary_values, imaginary_strains = self._strains(imaginary, reference_points)
                imaginary_outputs = self._point_outputs(elements, imaginary_strains, False, points, False,
                                                        energy_scale=scale)
                outputs['strain_energy_density'] = (outputs['strain_energy_density']
                                                    + imaginary_outputs['strain_energy_density'])
                outputs['pressure_im'] = imaginary_outputs['pressure']   # lossless C: Im sigma = C eps_i
                squared = squared + np.sum(imaginary_values ** 2, axis=-1)
        if omega is None:
            outputs['kinetic_energy_density'] = np.zeros_like(squared)
        else:
            outputs['kinetic_energy_density'] = (0.25 * omega ** 2 * self._density_values()[elements][:, None]
                                                 * squared)
        return values, outputs

    def _element_stresses(self) -> StressSamples:
        """stress_samples: the element's own stresses at its dof points (not averaged)."""
        refuse_missing_shear(self, 'safety_factor')
        dofs = self.system.dofs
        points = dofs.dof_points()[dofs.element_dofs]
        _, values = self._output_values(self.system.unknown, self._output_imaginary, local_dof_points(self.order),
                                        self._output_thermal, points, self._output_prestress, self._output_omega)
        return StressSamples(tuple(values[name] for name in STRESS_COMPONENTS_2D), np.asarray(dofs.elements),
                             lambda index: points.reshape(-1, points.shape[-1])[index], int(self.domain.n_elements))

    def element_stresses(self):
        """Host (xx, yy, xy) stress [Pa] of the shown solution at the six P2 nodes of every mesh element, (n_elements, 6,
        3), 0 off the solid, one element not averaged with the next; None on linear elements. Quadratic elements balance
        it against every P2 test function: int sigma_ij d_j v = 0 at a dof without a load or support."""
        if self.order != 2:
            return None
        dofs = self.system.dofs
        points = dofs.dof_points()[dofs.element_dofs] if self.out_of_plane == GENERALIZED_PLANE_STRAIN else None
        _, values = self._output_values(self.system.unknown, self._output_imaginary, local_dof_points(2),
                                        self._output_thermal, points, self._output_prestress, self._output_omega)
        stresses = np.zeros((self.domain.n_elements, 6, 3))
        stresses[dofs.elements] = np.stack([values[name] for name in ('stress_xx', 'stress_yy', 'stress_xy')], axis=-1)
        return stresses

    def _write_outputs(self, thermal=True, prestress=None, omega=None, imaginary=None, green_lagrange=False,
                       moduli=None, wavenumber=None):
        """Mark the outputs of system.unknown pending; each _OUTPUT_GROUPS group is computed on its first read
        (_ensure_outputs): nodal display values (displacement exact, strain / stress / energy densities averaged from
        the element values at the dof points over the solid elements) and the per-element centroid fields (0 off the
        solid); probes read the nodal values. prestress None = thermal: the stress includes the initial stress (a static
        solve). omega None: a static solve (strain energy 1/2 sigma : eps_el, kinetic 0); omega [rad/s]: a mode or a
        response (time averages, imaginary = Im u of a complex one, _output_values; _show_harmonic sets the complex
        displacement after; moduli: the (C', C'') pair of its complex-correct stresses, None = C). green_lagrange:
        Green-Lagrange strains and second Piola-Kirchhoff stresses of a nonlinear static solve. An azimuthal order: u_z =
        U_phi, the strain / stress outputs the cos parts (phi = 0). wavenumber: k_z of a shown guided mode
        (system.unknown (n_dofs, 3) = U_x, U_y, W; outputs the phi = 0 values, elastic_strain_zz = k_z W)."""
        self._output_thermal = thermal
        self._output_prestress = thermal if prestress is None else prestress
        self._output_omega = omega
        self._output_imaginary = imaginary
        self._output_moduli = moduli
        self._pressure = self._pressure_space = None   # a shown mixed response sets them after this (as the complex u)
        self._output_green_lagrange = bool(green_lagrange)
        self._output_wavenumber = None if wavenumber is None else float(wavenumber)
        self._complex_displacement = self._imag_centroids = self._derived_centroids = None
        self._points_current, self._kept_samples = True, None
        self._nodal = {}
        self._pending_outputs = set(_OUTPUT_GROUPS)

    def _write_element_field(self, name, values):
        """The per-element state array `name`: values on the solid map's elements, 0 elsewhere."""
        full_values = np.zeros(self.domain.n_elements)
        full_values[self.system.dofs.elements] = values
        xp = self.domain.xp
        xp.copyto(getattr(self.fields, name), xp.asarray(full_values, dtype=DTYPE))

    def _write_primary_outputs(self):
        """Displacement (nodal exact; centroids by the basis weights, no element geometry), u_abs (|u| of a complex
        solution) and the imaginary parts u_x_im / u_y_im (u_z_im at an azimuthal order) of a complex one."""
        system = self.system
        dofs = system.dofs
        displacement = system.unknown
        full_index = np.searchsorted(system.full_dofs.global_ids, dofs.global_ids)
        nodal = self._nodal
        components = displacement.shape[1]   # 3: an azimuthal order or a shown guided mode
        names = ('u_x', 'u_y', 'u_z')[:components]
        if self.guided and components == COMPONENTS:   # a static state after a guided mode: no stale W
            nodal['u_z'] = np.zeros(system.n_global)
            self._write_element_field('u_z', np.zeros(len(dofs.elements)))
        for component, name in enumerate(names):
            nodal[name] = np.zeros(system.n_global)
            nodal[name][full_index] = displacement[:, component]
        basis = lagrange_basis(self.order, CENTROID)[0][0]   # (n_local,) at the reference centroid
        centre = np.einsum('n,mnc->mc', basis, displacement[dofs.element_dofs])
        for component, name in enumerate(names):
            self._write_element_field(name, centre[:, component])
        complex_displacement = self._complex_displacement
        if complex_displacement is None:
            nodal['u_abs'] = np.sqrt(sum(nodal[name] ** 2 for name in names))
            self._write_element_field('u_abs', np.sqrt(np.sum(centre ** 2, axis=-1)))
            return
        nodal['u_abs'] = np.zeros(system.n_global)
        nodal['u_abs'][full_index] = np.sqrt(np.sum(np.abs(complex_displacement) ** 2, axis=1))
        centre_imag = np.einsum('n,mnc->mc', basis, complex_displacement.imag[dofs.element_dofs])
        self._write_element_field('u_abs', np.sqrt(np.sum(centre ** 2 + centre_imag ** 2, axis=-1)))
        self._imag_centroids = {}
        for component, name in enumerate(_IMAG_FIELDS[:components]):
            nodal[name] = np.zeros(system.n_global)
            nodal[name][full_index] = complex_displacement[:, component].imag
            self._imag_centroids[name] = np.zeros(self.domain.n_elements)
            self._imag_centroids[name][dofs.elements] = centre_imag[:, component]

    def _write_derived_outputs(self):
        """Strain / stress / von Mises, the energy densities and the pressure fields (_output_values): nodal averages
        over the solid elements and their centroid values; the electric outputs stay 0 (no piezoelectric)."""
        system = self.system
        dofs = system.dofs
        displacement = system.unknown
        thermal, prestress, omega = self._output_thermal, self._output_prestress, self._output_omega
        imaginary = self._output_imaginary
        full_index = np.searchsorted(system.full_dofs.global_ids, dofs.global_ids)
        generalized = self.out_of_plane == GENERALIZED_PLANE_STRAIN
        local_points = dofs.dof_points()[dofs.element_dofs] if generalized else None   # local dof k = column k
        _, local = self._output_values(displacement, imaginary, local_dof_points(self.order), thermal, local_points,
                                       prestress, omega)
        averaged = nodal_average(dofs, np.stack(list(local.values()), axis=-1))
        self._keep_own_values(local, np.asarray(dofs.elements))
        for column, name in enumerate(local):
            self._nodal[name] = np.zeros(system.n_global)
            self._nodal[name][full_index] = averaged[:, column]
        if self._pressure is not None:   # mixed: the P1 pressure unknowns themselves (groups at a node averaged)
            # booked (estimate): a complex128 (n_global,) temporary, then the two float64 nodal fields (replacing the
            # averaged ones), host; pressure_at's (m, q) complex128 per output pass is transient
            nodal = nodal_pressure(system.full_dofs, self._pressure_space, self._pressure)
            self._nodal['pressure'], self._nodal['pressure_im'] = nodal.real.copy(), nodal.imag.copy()
        centre_points = (element_geometry(dofs.mesh, dofs.elements, CENTROID, dofs.geometry_order).points
                         if generalized else None)
        _, centre = self._output_values(displacement, imaginary, CENTROID, thermal, centre_points, prestress, omega)
        for name in _OUTPUT_GROUPS['derived']:
            if name in OUTPUT_ARRAYS:   # electric outputs: not in centre, 0
                self._write_element_field(name, centre[name][:, 0] if name in centre else 0.0)
        self._derived_centroids = {}
        for name in _CENTROID_FIELDS:
            values = np.zeros(self.domain.n_elements)
            values[dofs.elements] = centre[name][:, 0]
            self._derived_centroids[name] = values

    def _record_probes(self, t, replace_same_time):
        record_fatigue(self, t)
        record_reactions(self, t)
        self._record_crack_fronts(t, replace_same_time)
        names = {probe.field_component for probe in self.probes}
        measured = names.intersection(STRESS_MEASURES_2D)
        self._ensure_outputs(names.union(STRESS_COMPONENTS_2D) if measured else names)
        full_ids = self.system.full_dofs.global_ids
        for probe in self.probes:
            sided = self.node_side_value(probe.field_component, probe.ix)
            if sided is not None:   # on an outline between bodies
                probe.record_value(np.float32(sided), t, replace_same_time)
                continue
            if probe.field_component in measured:
                node = np.searchsorted(full_ids, probe.ix)
                stresses = [np.float64(self._nodal[name][node]) if name in self._nodal else np.float64(0.0)
                            for name in STRESS_COMPONENTS_2D]
                probe.record_value(np.float32(plane_measure(probe.field_component, *stresses)), t, replace_same_time)
                continue
            values = self._nodal.get(probe.field_component)
            value = 0.0 if values is None else values[np.searchsorted(full_ids, probe.ix)]
            probe.record_value(np.float32(value), t, replace_same_time)


class SolidFEMRenderer(SolidRenderer):
    """SolidRenderer of a SolidMechanicsFEMPhysics: fem_field (Session on triangle meshes) and per-window-element
    device_field values. No om_integrand (the BOR coupling table has none), so default snapshots do not store it. A
    dynamic solid also lists the velocity / acceleration fields."""
    absent_fields = ('om_integrand',)

    def __init__(self, physics):
        super().__init__(physics)
        if physics.dynamic:
            self.field_infos = {**self.field_infos, **DYNAMIC_FIELD_INFOS_2D}
        self.field_infos = {**self.field_infos, **shown_modal_fields(physics, 2), **shown_design_fields(physics)}

    def device_field(self, component: str):
        self.field_info(component)
        return self.physics.window_field(component)

    def fem_field(self, component: str):
        self.field_info(component)
        return self.physics.fem_field(component)

    one_sided_field, outline_cut = FEMFieldRenderer.one_sided_field, FEMFieldRenderer.outline_cut
    outline_void, field_elements = FEMFieldRenderer.outline_void, FEMFieldRenderer.field_elements
