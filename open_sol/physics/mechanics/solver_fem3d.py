"""Static 3D solid mechanics on a tetrahedron mesh (the solid_mechanics_3d create branch on 'tetrahedra'): vector
Lagrange P2 (default) or P1 on the solid window elements (affine), isotropic E / nu or the 21 c_IJ (stiffness3d),
thermal strain, supports and
tractions on window faces or object interface faces, body forces; one factorisation per assembly
(system_fem3d.ElasticFEMSystem3D); vibration modes nearest a target for the eigenfrequency study (modal.solve_modes on
the 'eigen' role: SuperLU or cuDSS LDL^T of K - sigma M). Setting piezoelectric: a potential on the window elements,
electrodes, the static coupled solve (piezo_fem3d + piezo.PiezoSystem on the 'linear' runtime) and the short / open
circuit modes of the coupled pencil (the 'eigen' role). Frequency response (elastic or piezoelectric, with losses): one
complex symmetric factor per frequency by the 'linear' runtime (frequency_response.HarmonicSystem). Periodic axes (Bloch
/ Floquet unit cells): the complex Hermitian pencil P^H K P of bloch3d, complex modes; static states at phase 1. PML faces
(elastic or piezoelectric): the mesh's shell stretched (pml3d) at 2 pi target_frequency, complex symmetric pencil,
radiation Q in the eigenfrequency study, the same stretch for every frequency of a response. Boundary terms
(driven_terms3d.ElasticBoundaryTerm3D, e.g. the waveguide ports of ports_fem3d) add excitation columns to every
frequency's factor and record a scattering matrix. A free body
(target_frequency > 0 or a frequency response): rigid motions counted, their modes dropped, static solves refused.
Prestress: initial_stress materials load every static solve; stress_stiffening adds K_sigma of the
static state to every pencil. A mechanical_loss_factor damps the modes (complex). Complex probes / reactions per
frequency. Geometric nonlinearity: total-Lagrangian Newton with load steps, reactions from the internal
force, pencils on its tangent. Strain / kinetic energy densities. Squeeze-film gas damping per resonance after
each eigen solve and part of the frequency response (gas_film.GasFilmSolver). Forces in N."""
import math
import time

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, EPS0, FACES_3D, TETRAHEDRON_MESH
from ...core.damped_iteration import DampedIteration, DampingSettings
from ...core.harmonic_probe import HarmonicProbeRecord
from ...core.model_check import model_check_of
from ...core.monitors import FieldProbe
from ...core.solver_base import PhysicsSolver, ResultNotSolved, quasi_static_step
from ...fem.assembly import pattern_sum
from ...fem.assembly3d import assemble_lagrange_gradient_load_3d
from ...fem.dofs import bloch_prolongation
from ...fem.dofs3d import lagrange_dofs_3d
from ...fem.elasticity import StressField
from ...fem.elasticity3d import (CENTROID_3D, COMPONENTS, TangentAssembler3D, assemble_body_load_3d,
                                 assemble_elastic_stiffness_3d, assemble_elastic_stiffness_groups_3d,
                                 assemble_face_pressure_3d, assemble_face_traction_3d,
                                 assemble_geometric_stiffness_3d, assemble_stress_load_3d, element_gradients_3d,
                                 element_strains_3d, initial_stress_force_3d,
                                 local_dof_points_3d, nodal_average_3d)
from ...fem.elements3d import lagrange_basis_3d
from ...fem.mesh3d import POOR_RADIUS_RATIO
from ...fem.mixed_elasticity3d import (assemble_pressure_terms_3d, nodal_pressure_3d, pressure_at_3d,
                                       pressure_space_3d)
from ...fem.outline_fields import beside_walls
from ...fem.reduced_outputs import wants_fields
from ...fem.renderer3d import LagrangeSampleRenderer
from ...fem.sampling3d import centroid_values_3d, evaluate_lagrange_3d
from ...solvers.arpack_shift_invert import ArpackShiftInvertSolver
from .bath import tetrahedra_mode_weights, tetrahedra_resonance_quality
from .bloch3d import bloch_cell_3d
from .fields import DESIGN_FIELD, SWELLING_SLOT
from .fields3d import (ELECTRIC_OUTPUT_ARRAYS_3D, ENERGY_OUTPUT_ARRAYS_3D, HARMONIC_IMAG_FIELDS_3D, INPUT_ARRAYS_3D,
                       OUTPUT_ARRAYS_3D, PRESSURE_FIELDS_3D, SOURCE_SLOTS_3D)
from .driven_terms3d import ElasticBoundaryTerm3D, ElasticTermInputs, scattering_record
from .frequency_response import REACTION_WORK, FrequencyPoint
from .gas_film import FilmGeometry, harmonic_system
from .iterative_solid3d import check_solid
from .materials import (DENSITY_SCHEMA, ELECTROMECHANICAL_ARRAYS_3D, EXPANSION_ARRAYS, ISOTROPIC_PATTERN_3D,
                        LOSS_ARRAYS, MECHANICAL_SCHEMA, PERMITTIVITY_TENSOR_ARRAYS_3D, PIEZO_DEFAULTS_3D,
                        PIEZO_TENSOR_ARRAYS_3D, PRESTRESS_ARRAYS_3D, PRESTRESS_NAMES, PYROELECTRIC_ARRAYS,
                        STIFFNESS_ARRAYS,
                        STIFFNESS_TENSOR_ARRAYS_3D, VISCOELASTIC_ARRAYS)
from .modal import ModalPencil, MultiShiftModes
from .nonlinear_start import NonlinearStart
from .piezo import ELECTRODE_CONNECTIONS, RESISTIVE_LOAD, Electrode, PiezoSystem
from .piezo_fem3d import (block_layout, check_permittivity_3d, coupled_mass_3d, coupled_operator_3d,
                          permittivity_tensor_3d, piezo_tensor_3d, potential_active)
from .piezo_mirror import PotentialMirrors
from .plate_shell_dynamics import validated_check
from .pml3d import DEFAULT_PML_REFLECTION, elastic_pml_shell_3d, ring_only_dofs, ring_wave_speed
from .reaction_history import record_reactions
from .renderer3d import SolidRenderer3D
from .fatigue import FATIGUE_FIELDS, fatigue_field, record_fatigue, reset_fatigue
from .modal_superposition import MODAL_FIELDS, modal_field, shown_modal_fields
from .safety import SAFETY_FIELDS, StressSamples, checked_fields, shown_field
from .solid_design import shown_design_fields
from .solver_common import (MATERIAL_STATE_ARRAYS, PHASE_ONE_TEXT, FEMSolidCommon, HarmonicOperators,
                            _copy_or_none, host_array as _host, mixed_harmonic_operators)
from .stiffness3d import (check_positive_definite_3d, element_stiffness_3d, harmonic_matrix_pair_3d, stress_3d,
                          thermal_stress_3d, unit_modulus_matrix_3d)
from .stress_measures import STRESS_COMPONENTS_3D, STRESS_MEASURES_3D, measure_field, solid_measure
from .structural_dynamics import DYNAMIC_FIELD_INFOS_3D, DYNAMIC_FIELDS_3D, DynamicSolid
from .system_fem3d import ElasticFEMSystem3D
from .tangent_update import TangentPolicy
from .viscoelastic import DISPLACEMENT, FORMULATIONS, MIXED, group_indices, member_mask, parameter_groups

_EXPANSION_NAMES = ('alpha_xx', 'alpha_yy', 'alpha_zz')
# MaterialGrid arrays the kept static state (prestress) depends on; another changed array (optics) keeps it
_PRESTRESS_INPUTS = STIFFNESS_ARRAYS | EXPANSION_ARRAYS | PRESTRESS_NAMES
# output groups of the shown solution, each computed on its first read (_ensure_outputs): displacement and potential
# (dof values, cheap), strain / stress (element points of the solid), E / D (element points of the window). An
# eigenfrequency study selects every mode for its snapshots, which mostly store u_abs / electric_potential only.
_PRIMARY_OUTPUTS = ('u_x', 'u_y', 'u_z', 'u_abs', 'electric_potential')
_ELECTRIC_POINT_OUTPUTS = tuple(name for name in ELECTRIC_OUTPUT_ARRAYS_3D if name not in _PRIMARY_OUTPUTS)
_OUTPUT_GROUPS = {'primary': _PRIMARY_OUTPUTS,
                  'mechanical': tuple(name for name in OUTPUT_ARRAYS_3D if name not in _PRIMARY_OUTPUTS)
                  + PRESSURE_FIELDS_3D,   # pressure / pressure_im: nodal only (no state() arrays)
                  'electric': _ELECTRIC_POINT_OUTPUTS,
                  'energy': ENERGY_OUTPUT_ARRAYS_3D}
# mode_surface_tensors columns (the mode_shapes result's stress / strain component order)
_SURFACE_STRESS = ('stress_xx', 'stress_yy', 'stress_zz', 'stress_xy', 'stress_xz', 'stress_yz')
_SURFACE_STRAIN = ('strain_xx', 'strain_yy', 'strain_zz', 'strain_xy', 'strain_xz', 'strain_yz')
# initial-stress force share on the free dofs above which sigma0 counts as not self-equilibrated with the supports
_UNBALANCED_INITIAL_STRESS = 1e-6


class _ElementFields:
    """Per-element float32 outputs (element-centroid values, 0 off the solid; electric ones 0 off the window) and the
    coupled / applied inputs on the domain's array module: the state() arrays (shape (n_elements,), D12)."""

    def __init__(self, n_elements, xp):
        self.shape = (int(n_elements),)
        for name in OUTPUT_ARRAYS_3D + ELECTRIC_OUTPUT_ARRAYS_3D + ENERGY_OUTPUT_ARRAYS_3D + INPUT_ARRAYS_3D:
            setattr(self, name, xp.zeros(self.shape, dtype=DTYPE))
        self.swelling_strain = None   # coupled slot fields.SWELLING_SLOT (FEMSolidCommon._slot_array)


class SolidMechanicsFEMPhysics3D(PotentialMirrors, DynamicSolid, FEMSolidCommon, MultiShiftModes, PhysicsSolver):
    """3D static elasticity on a fem.domain3d.TetrahedronDomain (window elements; a PML shell is void unless pml_faces
    make it an elastic PML: eigenfrequency and frequency response): host float64
    assembly, state() arrays per element (centroid values), display fields by lagrange_field (P1 / P2 nodal:
    displacement and potential exact, strain / stress averaged at each dof over the solid elements around it, E / D over
    the window elements); both computed per _OUTPUT_GROUPS group on first read after a solve or mode selection.
    dynamics (structural_dynamics.DynamicsSettings, a time_dependent study): Newmark / generalised-alpha steps with the
    consistent mass (no piezoelectric, PML, periodic axes, prestress or mixed formulation)."""

    _output_groups = _OUTPUT_GROUPS
    _own_dtype = np.float32   # solid_outlines: own values in many elements
    _coupled_inputs = (*FEMSolidCommon._coupled_inputs, 'fields.body_force_z')
    _dynamic_fields = DYNAMIC_FIELDS_3D
    _dynamic_shown_flags = ('_shows_mode', '_shows_harmonic', '_shows_complex')

    name = 'solid'
    material_schema = {**MECHANICAL_SCHEMA, **DENSITY_SCHEMA}
    output_arrays = OUTPUT_ARRAYS_3D + ELECTRIC_OUTPUT_ARRAYS_3D + ENERGY_OUTPUT_ARRAYS_3D
    input_arrays = INPUT_ARRAYS_3D
    source_slots = SOURCE_SLOTS_3D + (SWELLING_SLOT,)
    warm_start_extrapolate = True   # a sweep extrapolates warm_start_fields over the last two values (model.study)
    # external two-way couplings that solve this solid inside their monolithic systems (acoustics
    # structure_coupling3d, superfluid driven_wall, bound by them; as solver_fem):
    # harmonic_coupling.solid_solution(omega, load, operators) -> (x, A x + the coupling rows' load) replaces
    # _harmonic_solve in solve_frequency_response; transient_coupling.solid_step(t, dt) replaces the quasi-static step
    # and publishes through show_dynamic_state; None = solved alone
    harmonic_coupling = None
    transient_coupling = None

    def __init__(self, domain, order: int = 2, linear_solver=None, eigen_solver=None, target_frequency: float = 0.0,
                 piezoelectric: bool = False, periodic=(False, False, False), bloch_k=(0.0, 0.0, 0.0), pml_faces=(),
                 pml_reflection: float = DEFAULT_PML_REFLECTION, stress_stiffening: bool = False, free_body=None,
                 geometric_nonlinearity: bool = False, load_steps: int = 1, nonlinear_tolerance: float = 1e-8,
                 nonlinear_max_iterations: int = 25, tangent_update: str = 'when_slow',
                 formulation: str = DISPLACEMENT, dynamics=None):
        if order not in (1, 2):
            raise ValueError(f'order must be 1 (linear) or 2 (quadratic), got {order!r}')
        # unknowns: the displacement, or (mixed, frequency_response only) displacement and pressure
        if formulation not in FORMULATIONS:
            raise ValueError(f"formulation must be one of {', '.join(FORMULATIONS)}, got {formulation!r}")
        self.formulation = formulation
        if formulation == MIXED:
            refused = [text for text, flag in (
                ('discretization linear', order != 2), ('piezoelectric', piezoelectric),
                ('stress_stiffening', stress_stiffening), ('geometric_nonlinearity', geometric_nonlinearity),
                ('an elastic PML', bool(tuple(pml_faces))), ('periodic axes', any(periodic))) if flag]
            if refused:
                raise ValueError(f"formulation mixed is not available with {', '.join(refused)} (quadratic, no "
                                 'piezoelectric, prestress, PML or periodic axes)')
        if stress_stiffening and piezoelectric:
            raise ValueError('stress_stiffening is not available with piezoelectric on')
        if geometric_nonlinearity and piezoelectric:
            raise ValueError('geometric_nonlinearity is not available with piezoelectric on')
        if isinstance(load_steps, bool) or int(load_steps) != load_steps or load_steps < 1:
            raise ValueError(f'load_steps must be an integer >= 1, got {load_steps!r}')
        # total-Lagrangian Newton of every static solve: load steps and the damped loop
        self.geometric_nonlinearity = bool(geometric_nonlinearity)
        self.load_steps = int(load_steps)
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
        # (converged every load step, warning or None, Newton iterations, start origin text) of the last nonlinear solve
        self._nonlinear_record = None
        # K_sigma of the static state in every pencil; free rigid motions allowed (None: target > 0)
        self.stress_stiffening = bool(stress_stiffening)
        self._free_body = None if free_body is None else bool(free_body)
        pml_faces = tuple(pml_faces)
        unknown = [face for face in pml_faces if face not in FACES_3D]
        if unknown:
            raise ValueError(f'pml_faces must be outer faces {FACES_3D}, got {unknown}')
        if pml_faces and any(periodic):
            raise ValueError('an elastic PML shell runs with no periodic axis')
        # elastic PML shell (pml3d): its faces and target reflection; stretched at 2 pi target_frequency (the eigen
        # target and the frequency response reference)
        self.pml_faces = pml_faces
        self.pml_reflection = float(pml_reflection)
        target_frequency = float(target_frequency)
        if not (math.isfinite(target_frequency) and target_frequency >= 0.0):
            raise ValueError(f'target_frequency must be finite and >= 0 [Hz], got {target_frequency!r}')
        bloch_k = tuple(float(value) for value in bloch_k)
        if len(bloch_k) != 3 or not all(math.isfinite(value) for value in bloch_k):
            raise ValueError(f'bloch_k must be three finite wavenumbers [rad/m], got {bloch_k!r}')
        self.order = int(order)
        self.linear_solver = linear_solver
        self.target_frequency = target_frequency
        # Bloch / Floquet axes (x, y, z) and their wavenumbers: the eigenfrequency study on P^H K P (bloch3d)
        self.periodic = tuple(bool(value) for value in periodic)
        self.bloch_k = bloch_k
        # potential + electrodes, the static coupled solve on the 'linear' runtime (piezo_fem3d, piezo.PiezoSystem)
        self.piezoelectric = bool(piezoelectric)
        self._piezo_counters = {'piezo_solves': 0}
        self._owns_eigen_solver = eigen_solver is None
        self.eigen_solver = ArpackShiftInvertSolver() if eigen_solver is None else eigen_solver
        self.eigen_solve = None          # modal.ModalSolve of the last solve_eigenfrequencies
        self.modal_mass = None           # host CSR consistent mass of that solve
        self.optomechanical_couplings = []   # optomechanics.OptomechanicalCoupling of the features (optomechanics study)
        self.thermoelastic_dampings = {}   # feature name -> thermoelastic.ThermoelasticDamping (quality_from)
        self.light_heatings = []           # photothermal.LightHeating of the features (read by the couplings)
        self.electromechanical_couplings = []   # electromechanical.ElectromechanicalCoupling of the features
        self.quantum_features = []   # model.definition_quantum.QuantumFeatureRecord of mechanical_bath (apply order)
        self.duffing_features = []         # duffing.DuffingCoefficients of the duffing_coefficients features
        self.selected_resonance = None   # 1-based mode shown, None = the static solve
        self.frequency_points = []       # frequency_response.FrequencyPoint per solved frequency, in solve order
        self.boundary_terms = []         # driven_terms3d.ElasticBoundaryTerm3D (waveguide ports), apply order
        self.scattering_records = []     # driven_terms3d.ScatteringRecord3D per solved frequency, in solve order
        self._driven_warnings = []       # append-only (boundary-term warnings per frequency): runtime_warnings
        self.finalize_warnings = []
        self.finalize_notes = []         # info lines the builder logs: the assembly time by part
        self._assembly_seconds = {}      # part -> wall s of the last _assemble
        self.fields = None
        self.system = None
        self._init_dynamics(dynamics)   # structural_dynamics.DynamicsSettings or None (quasi-static)
        self.prepare(domain)

    def _label(self):
        return f"solid mechanics 3D '{self.name}'"

    def _bloch_cell(self):
        try:
            return bloch_cell_3d(self.system.full, self.periodic, self.bloch_k)
        except ValueError as exc:
            raise ValueError(f'{self._label()}: {exc}') from None

    def _set_cell_phases(self) -> None:
        system = self.system
        system.set_bloch_cell(self._bloch_cell())
        if self._piezo_system is not None and not system.operator_dirty:   # its ties: the static solves' at phase 1
            self._piezo_system.set_bloch_phase(None, require_ground=system.bloch.trivial)

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        """Register the material arrays, allocate the system and the per-element fields (clears supports, loads and
        probes); assembly is deferred."""
        if domain.grid_kind != TETRAHEDRON_MESH:
            raise ValueError(f'{self._label()}: SolidMechanicsFEMPhysics3D needs a tetrahedron mesh (fem '
                             'TetrahedronDomain); a tensor grid uses SolidMechanics3DPhysics')
        self.domain = domain
        self.constant_loads = None   # buckling_loads: rebuilt by the features
        domain.materials.add_properties(self.material_schema)
        if self.piezoelectric:
            domain.materials.add_properties(PIEZO_DEFAULTS_3D)   # no-op for the arrays a material allocated
        self.system = ElasticFEMSystem3D(domain.mesh, self.order, self._label, self.linear_solver,
                                         backend=domain.backend.name)
        check_solid(self)   # an iterative linear solver: static states of a real positive definite stiffness only
        if any(self.periodic):
            self.system.bloch = self._bloch_cell()
        self.system.warn = self._warn_cell_load
        # modes about a target > 0, a frequency response or a static periodic cell: free rigid motions counted (the
        # create passes free_body by the study; scripts: target > 0); static solves of a free body refused
        self.system.rigid_motions_allowed = (self.target_frequency > 0.0 if self._free_body is None
                                             else self._free_body)
        n_elements = domain.n_elements
        self.fields = _ElementFields(n_elements, domain.xp)
        self._window_elements = np.asarray(domain.window_elements(), dtype=bool)
        # elements that may carry stiffness: the window, plus the PML shell (materials extruded into it)
        self._elastic_elements = np.ones(n_elements, dtype=bool) if self.pml_faces else self._window_elements
        for face in self.pml_faces:   # the shell's outer side is clamped
            self.system.hold(self.system.full.face_dofs(np.asarray(domain.mesh.face_tags[face], dtype=np.int64)),
                             0.0, 0.0, 0.0)
        self._element_map = lagrange_dofs_3d(domain.mesh, 0)   # P0: inputs, materials, field_dofs
        self._body_force = np.zeros((n_elements, COMPONENTS))   # applied [N/m^3] per element
        self._tractions = []                                     # [(mesh faces, (t_x, t_y, t_z))]
        self._pressures = []                                     # [(mesh faces, p)] of add_surface_pressure
        self._coupled_traction = None   # (mesh faces, (t_x, t_y, t_z) per mesh face) of set_coupled_traction
        self._stiffness = None                                   # host (n_elements, 6, 6) of the last assembly
        self._drop_host_inputs()
        self._solid = None
        self._nodal = {}                                         # output name -> host float64 full-mesh nodal values
        self._pending_outputs = set()                            # _OUTPUT_GROUPS of the shown solution not computed
        self._point_cache = {}                                   # (imaginary, points) -> _point_values of the solid
        self._output_thermal = True                              # their stress includes -beta dT
        self._complex_displacement = None                        # host (n_dofs, 3): u_abs = |u| of a complex solution
        self._shows_mode = False
        self._shows_harmonic = False                             # a frequency-response solution is shown
        self._shows_complex = False                              # the shown solution is complex (harmonic, Bloch)
        self._harmonic_operators = None                          # HarmonicOperators of the frequency response
        self._moduli = None                                      # viscoelastic.ElementModuli of the last assembly
        self._frequency_elements = None                          # bool members with omega-dependent moduli, or None
        self._output_moduli = None                               # (C', C'') (n, 6, 6) of a shown complex solution
        self._potential_im = None                                # Im phi of a shown piezoelectric response
        self._pressure = None                                    # mixed: complex pressure unknowns of a shown one
        self._pressure_space = None                              # mixed: its fem PressureSpace3D (shared, read-only)
        self._harmonic = None                                    # elastic frequency_response.HarmonicSystem
        self.reduced_sweep = None                                # info of plan_frequency_response, or None
        self._field_policy = None                                # fem.reduced_outputs field policy of that plan
        self._unpublished_frequency = None                       # [Hz] solved without showing its fields (field policy)
        self._unpublished_solution = None   # its piezoelectric direct solution (elastic: HarmonicSystem.last_solution)
        self._loads_dirty = True
        self.probes = []                                         # (FieldProbe, element, reference)
        self._electrodes = []                                    # piezo.Electrode of the electrode features
        self._piezo_system = None                                # piezo.PiezoSystem of the last assembly
        self._piezo_stretched = None                             # (that system, its PML-stretched operator)
        self._piezo_tensor = None                                # host (n_elements, 3, 6) e of that assembly
        self._permittivity = None                                # host (n_elements, 3, 3) relative eps of it
        self._potential = None                                   # host scalar-map phi [V] of the last static solve
        self._piezo_reaction = None                              # host (n_dofs, 3) u rows of A x - f [N]
        self._electrode_values = {}                              # {electrode name: (V, Q [C])} of that solve
        self._output_prestress = True                            # the shown stress includes the initial stress
        self._output_green_lagrange = False                      # shown strains are Green-Lagrange (nonlinear static)
        self._output_omega = None                                # rad/s of a shown mode / response (None: static)
        # (with_loads, K_sigma host CSR or None, text, the nonlinear tangent K_T host CSR or None)
        self._prestress = None
        self._pencil_factor = None   # the static K_ff factor solve_static_state kept for the modal pencil (owned here)
        self.frequency_probes = []                               # (HarmonicProbeRecord, element, reference)
        self._supports = []                                      # SupportRegion of the support features
        self._harmonic_reactions = {}                            # support name -> HarmonicProbeRecord (F_x, F_y, F_z)
        self._record_rows = None                                 # (key, probe weights, support rows): _record_layout
        self.squeeze_films = []                                  # gas_film.GasFilm runtimes (gas_film.GasFilmSolver)
        self._nonlinear_start = NonlinearStart()                 # Newton start: sweep seed, last converged state
        self._tangent_assembler = None                           # TangentAssembler3D of the last assembly (lazy)
        self._reset_dynamics()                                   # time followers, initial values, the integrator
        self.electrostatic_bias = None                           # electrostatic_bias.ElectrostaticBias (feature)
        self.inertial_loads, self.modal_results = None, ()       # add_frame_load, add_modal_result (features)
        self.process_steps = None                                # process_steps.ProcessSteps (process_sequence)
        self._init_design()                                      # solid_design.SolidDesign (optimization study)
        self.effective_cell = None                               # effective_cell.EffectiveCell (its feature)

    def finalize(self) -> None:
        """Assemble once (fails early on a solid region that can move as a rigid body); a warning on sliver elements
        and on an initial stress that is not self-equilibrated where no static solve relaxes it (a note elsewhere)."""
        self._assemble()
        seconds = self._assembly_seconds
        self.finalize_notes = [f"assembly {sum(seconds.values()):.3g} s: "
                               + ', '.join(f'{part} {value:.2f} s' for part, value in seconds.items())]
        if self.system.n_rigid_motions and self.system.bloch is None:
            self.finalize_notes.append(f'{self.system.n_rigid_motions} free rigid motion(s) (free body): the '
                                       'eigenfrequency study drops their 0 Hz modes; static solves are refused')
        quality = self.domain.mesh.quality
        self.finalize_warnings = [] if not quality.n_poor else [
            f'{quality.n_poor:,} of {self.domain.n_elements:,} tetrahedra have a radius ratio below '
            f'{POOR_RADIUS_RATIO:g} and an obtuse dihedral angle (smallest ratio {quality.smallest:.3g}): such '
            'slivers stiffen the elements and worsen the conditioning; check thin gaps in the geometry or set h_min']
        share = self.initial_stress_imbalance()
        if share is not None and share > _UNBALANCED_INITIAL_STRESS:
            refused = self._static_refused()
            if refused and self.prestressed:
                self.finalize_warnings.append(
                    f'the initial stress is not self-equilibrated with the supports (largest unbalanced nodal force '
                    f'{share:.3g} of the largest initial-stress nodal force: free surfaces, material jumps or a '
                    f'varying sigma0 load the solid), and {refused} has no static solve to relax it: K_sigma of the '
                    'unrelaxed sigma0 is not that of an equilibrium state. Balance it (supports or boundary loads on '
                    'the stressed faces, a uniform sigma0 across the cell) or solve the relaxed state in a model that '
                    'has a static solve')
            else:
                self.finalize_notes.append(f'initial stress: not self-equilibrated with the supports (largest '
                                           f'unbalanced nodal force {share:.3g} of the largest initial-stress nodal '
                                           'force); a static solve relaxes it (total stress sigma0 + C eps)')

    def initial_stress_imbalance(self):
        """Largest |initial-stress force| on the free dofs (folded onto the Bloch masters at phase 1) over its largest
        |value| anywhere: ~0 when sigma0 is self-equilibrated with the supports; None without an initial stress (call
        after an assembly)."""
        initial = self._initial_stress()
        if initial is None:
            return None
        system = self.system
        force = self._initial_stress_force()
        largest = float(np.abs(force).max())
        if not largest > 0.0:
            return None
        if system.bloch is not None:   # the static folding: every hi-side dof's force joins its lo-side master
            master, _ = system.bloch.vector_masters()
            _, prolongation = bloch_prolongation(master, np.ones(master.size), system.free)
            unbalanced = prolongation.T @ force
        else:
            unbalanced = force[system.free]
        return float(np.abs(unbalanced).max()) / largest if unbalanced.size else 0.0

    def materials_changed(self, names) -> None:
        names = set(names)
        self._ensure_outputs()   # pending outputs belong to the inputs of their solve (alpha, rho, sigma0)
        self._drop_host_inputs()
        if STIFFNESS_ARRAYS & names:
            self.system.operator_dirty = True
            self._loads_dirty = True   # the thermal load scales with the stiffness
        if EXPANSION_ARRAYS & names:
            self._loads_dirty = True
        if self.piezoelectric and ELECTROMECHANICAL_ARRAYS_3D & names:
            self.system.operator_dirty = True
        if self.piezoelectric and set(PYROELECTRIC_ARRAYS) & names:
            self._loads_dirty = True
        if PRESTRESS_NAMES & names:
            self._loads_dirty = True
        if {*LOSS_ARRAYS, *DENSITY_SCHEMA} & names:
            self._harmonic_operators = None
            self._drop_harmonic()
        if VISCOELASTIC_ARRAYS & names:   # the frequency terms follow (no re-assembly: a laminar_flow viscosity of T)
            self._harmonic_operators = None
            self._moduli = None
            self._drop_harmonic()
            if self.formulation == MIXED:   # membership follows the viscosity (liquids)
                self.system.operator_dirty = True
        electric = ELECTROMECHANICAL_ARRAYS_3D.union(PYROELECTRIC_ARRAYS) if self.piezoelectric else set()
        if names & (_PRESTRESS_INPUTS | electric):
            self._drop_prestress()   # the static state and K_sigma (optics or other arrays leave them)
        self._dynamics_materials_changed(names)

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Re-solve only when the stiffness, a support, a load or an input changed (always at the first call); probes
        sample after a re-solve and at every dt = inf call; with a transient_coupling: its coupled step (first: it
        refuses dynamics settings its own Newmark step does not carry). dynamics: one Newmark / generalised-alpha step
        of dt (structural_dynamics.DynamicSolid._dynamic_step); time followers of feature values at t (quasi-static)."""
        if self.transient_coupling is not None:
            self._check_transient_coupling()
            self.transient_coupling.solid_step(t, dt)
            return
        if self._dynamic_step(t, dt):
            return
        system = self.system
        refused = ('an elastic PML' if self.pml_faces else
                   'periodic axes with a bloch_k != 0 (a Bloch cell)' if any(self.bloch_k) and any(self.periodic) else '')
        if refused:
            raise ValueError(f'{self._label()}: {refused} is solved by the eigenfrequency study only (its static state '
                             'relaxes the prestress of the pencils), not by stationary / time_dependent steps')
        if self.geometric_nonlinearity and system.bloch is not None:
            raise ValueError(f'{self._label()}: geometric_nonlinearity has no static solve of a periodic cell (K_r = '
                             'P^T K P has no Newton tangent): turn it off')
        quasi_static_step(t, dt, system.operator_dirty or self._loads_dirty or system.n_solves == 0, self._static_solve,
                          self._record_probes)

    def show_dynamic_state(self, displacement, load, residual, t) -> None:
        """Publish a displacement ((n_dofs, 3)) stepped outside (transient_coupling) with its load and residual M a + K
        u - f (the reactions): outputs, probes at t."""
        self.system.accept_solution(displacement, load, residual=residual)
        self._shows_mode = self._shows_harmonic = self._shows_complex = False
        self.selected_resonance = None
        self._write_outputs()
        self._record_probes(t, True)

    def _static_refused(self) -> str:
        """Why the solid has no static state ('' when it has one): free rigid motions outside a Bloch cell (call after
        an assembly). A Bloch cell has one at phase 1 (bloch3d header), an elastic PML with the shell as a clamped
        elastic continuation (system_fem3d)."""
        if self.system.n_rigid_motions and self.system.bloch is None:
            return f'a free body ({self.system.n_rigid_motions} free rigid motions)'
        return ''

    def _linear_static_only(self) -> str:
        """Why the static state stays linear under geometric_nonlinearity ('' = Newton): a Bloch cell or an elastic
        PML, whose pencils phase / stretch K and K_sigma while a tangent K_T has no such form."""
        if self.system.bloch is not None:
            return 'a Bloch cell (periodic axes)'
        if self.pml_faces:
            return 'an elastic PML'
        return ''

    def _static_solve(self):
        """The static solve of every load, prescribed displacement, initial stress and input (assembling first when
        dirty; a Bloch cell on its phase-1 cell, an elastic PML with the shell as a clamped elastic continuation, both
        linear); ValueError for a free body."""
        system = self.system
        self._refuse_mixed('a static solve')
        if system.operator_dirty:
            self._assemble()
        self._refuse_free_body('a static solve')
        nonlinear = self.geometric_nonlinearity and not self._linear_static_only()
        if self.electrostatic_bias is not None:
            system.accept_solution(*self.electrostatic_bias.solve_static())
        elif self.process_steps is not None:
            self.process_steps.solve()
        elif self.effective_cell is not None:   # writes its own state (no thermal part or initial stress)
            self.effective_cell.solve()
            return
        elif self.piezoelectric:
            self._solve_piezo(self._total_load())
        elif nonlinear:
            displacement, residual = self._nonlinear_state(with_loads=True)
            system.accept_solution(displacement, self._external_load(), residual=residual)
        else:
            system.solve(self._total_load())
        self._show_static(green_lagrange=nonlinear)
        self._loads_dirty = False

    def _show_static(self, green_lagrange=False):
        self._shows_mode = self._shows_harmonic = self._shows_complex = False
        self.selected_resonance = None
        self._write_outputs(green_lagrange=green_lagrange)

    # --- geometric nonlinearity (total-Lagrangian Newton) ----

    def _fixed_stress(self, thermal=True):
        """fem.elasticity.StressField of the stress that is no strain response: sigma0 (initial stress) - beta dT
        and the swelling part (thermal); None when all are 0."""
        initial = self._initial_stress()
        thermal_stress = None
        if thermal:
            values = np.where(self._solid[:, None], self._free_stress(), 0.0)
            thermal_stress = values if values.any() else None
        if initial is None and thermal_stress is None:
            return None
        return StressField(prescribed=initial, thermal=thermal_stress)

    def _solid_dof_points(self):
        """FEMSolidCommon hook: (n, 3) points of the active (solid) dofs of the full map."""
        return self.system.full.dof_points()[self.system.active]

    def _mode_points(self):
        return self.system.full.dof_points()

    def _duffing_depth(self) -> tuple:
        """FEMSolidCommon hook: whole bodies (1, not per m of depth)."""
        return 1.0, False

    def _newton_layout(self) -> tuple:
        """FEMSolidCommon._nonlinear_state hook: (held active dofs bool (n_dofs, 3) on the full map, the active flat
        unknowns bool (3 n_dofs,): a start state is zeroed off them)."""
        system = self.system
        return system.held & system.active[:, None], np.repeat(system.active, COMPONENTS)

    def _newton_assembler(self):
        """fem.elasticity3d.TangentAssembler3D of the last assembly (solid elements, free set), built on first use; on
        the GPU with a cuDSS 'linear' back end a device assembler (tangents assembled and refactorised there)."""
        if self._tangent_assembler is None:
            self._tangent_assembler = TangentAssembler3D(self.system.full, self._stiffness, elements=self._solid,
                                                         free=self.system.free, device=self.system.device_tangent)
        return self._tangent_assembler

    # --- prestress (stress stiffening) -------------------------

    def solve_static_state(self, with_loads=True) -> str:
        """PrestressSolver hook: the static state whose K_sigma (int grad N . sigma grad N dV x I3 of its total stress)
        joins every later pencil until the next assembly / material / input change; with_loads: every load (the step's
        static solve, shown afterwards), else the initial stress and thermal strain alone with every hold at 0 (a
        frequency response, whose loads are its drive; dT is static, never a drive). A free body: the initial stress
        alone, unrelaxed. A Bloch cell: relaxed at phase 1, free rigid motions included (bloch3d header); an
        elastic PML: the shell solved as a clamped elastic continuation, its K_sigma stretched as its K. Geometric
        nonlinearity: the pencil stiffness is the tangent K_T of the nonlinear static state instead (a Bloch cell or a
        PML: K + K_sigma of the linear static state). An electrostatic transducer: its biased equilibrium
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
        refused = self._static_refused()
        linear_only = self._linear_static_only() if self.geometric_nonlinearity else ''
        nonlinear = self.geometric_nonlinearity and not linear_only
        tangent = None
        if refused:
            stress = None if initial is None else StressField(prescribed=initial)
            text = (f'stress stiffening: {refused} has no static solve, K_sigma of the initial stress alone'
                    if initial is not None else f'stress stiffening: {refused} and no initial stress, K_sigma = 0')
        elif with_loads and nonlinear:
            self._static_solve()
            self._require_converged_state('the pencils (every load)')
            stress = None
            tangent = self._newton_assembler().tangent(system.unknown, initial_stress=self._fixed_stress(thermal=True))
            text = ('geometric nonlinearity: the pencil stiffness is the tangent K_T of the nonlinear static state '
                    f'(every load, initial stress and thermal strain; {self._nonlinear_text()})')
        elif with_loads:
            # a K_ff factor the modal pencil refactorises takes the pencil's kind (LDL^T, not the SPD request)
            system.linear_solver.positive_definite = not self._pencil_handover()
            try:
                self._static_solve()
            finally:
                system.linear_solver.positive_definite = True
            stress = self._static_stress()
            text = 'stress stiffening: K_sigma of the static state (every load, initial stress and thermal strain)'
        elif (background := self._fixed_stress(thermal=True)) is None:
            stress = None
            text = ('stress stiffening: no initial stress or thermal strain (the loads are the harmonic drive), '
                    'K_sigma = 0')
        elif nonlinear:
            displacement, _ = self._nonlinear_state(with_loads=False)
            self._require_converged_state('the pencils (initial stress and thermal strain, holds at 0)')
            stress = None
            tangent = self._newton_assembler().tangent(displacement, initial_stress=background)
            text = ('geometric nonlinearity: the pencil stiffness is the tangent K_T of the nonlinear state of the '
                    f'initial stress and thermal strain (holds at 0, loads are the drive; {self._nonlinear_text()})')
        else:
            relaxed = system.solve_homogeneous(self._total_load(dead_loads=False))
            stress = StressField(prescribed=background.prescribed, material=self._stiffness, displacement=relaxed,
                                 thermal=background.thermal)
            text = ('stress stiffening: K_sigma of the relaxed initial stress and thermal strain (holds at 0, loads '
                    'are the drive)')
        if not refused:
            if system.bloch is not None:
                text += PHASE_ONE_TEXT
            elif system.pml is not None:
                text += '; the PML shell solved as a clamped elastic continuation, its K_sigma stretched as its K'
            if linear_only:
                text += (f'; geometric nonlinearity: {linear_only} keeps the linear static state (K + K_sigma, no '
                         'tangent K_T)')
        geometric = None if stress is None else self._geometric_stiffness(stress)
        self._prestress = (bool(with_loads), geometric, text, tangent)
        self._keep_static(with_loads and not refused)
        self._drop_harmonic()
        if not refused:   # the pencil / harmonic factorisations follow: free the static factor (cuDSS: device memory)
            if with_loads and tangent is None and self._pencil_handover():
                # the modal pencil's first shift factor refactorises it on the kept analysis / plan (same free pattern:
                # K + K_sigma on K's kept pattern, M inside it); released with the pencil, or by _drop_harmonic
                self._pencil_factor = system.hand_over_factor()
            else:
                system.release_factor()
        return text

    def _static_stress(self) -> StressField:
        """The total stress of the linear static state in system.unknown."""
        return StressField(prescribed=self._initial_stress(), material=self._stiffness,
                           displacement=self.system.unknown.copy(),
                           thermal=np.where(self._solid[:, None], self._free_stress(), 0.0))

    def _static_geometric(self):
        return self._geometric_stiffness(self._static_stress())

    def _pencil_handover(self) -> bool:
        """True when the static K_ff factor can be the real symmetric modal pencil's first shift factor: the 'linear'
        back end (cuDSS or MUMPS / PARDISO) is the eigen factorization, no piezoelectric pencil and no loss (complex)."""
        from ...solvers.sparse_direct import CUDSS_BACK_ENDS, HOST_DIRECT_BACK_ENDS
        back_end = self.system.runtime.back_end
        return (back_end in CUDSS_BACK_ENDS + HOST_DIRECT_BACK_ENDS
                and self.system.bloch is None and self.system.pml is None   # a K_r / unstretched K: another pattern
                and not self.system.connectors
                and getattr(self.eigen_solver, 'factorization', None) == back_end and not self.piezoelectric
                and not self._loss_factors().any())

    def _take_pencil_factor(self):
        factor, self._pencil_factor = self._pencil_factor, None
        return factor

    def warm_start_fields(self) -> dict:
        """WarmStartSolver: host copies of the last converged nonlinear state (u (n_dofs, 3), its external load and held
        values, flat) and its kind 'with_loads'; {} without one (a linear solid's direct solve needs no start)."""
        last = self._nonlinear_start.last
        if last is None:
            return {}
        with_loads, state, external, held = last
        return {'u': state.reshape(-1, COMPONENTS).copy(), 'external': external.copy(), 'held': held.copy(),
                'with_loads': with_loads}

    def seed_warm_start(self, fields) -> tuple:
        """WarmStartSolver: warm_start_fields() of another build start the next nonlinear solve of their kind (sizes
        checked there, another size ignored with a note); no state slot is seeded."""
        if fields and self.geometric_nonlinearity:
            self._nonlinear_start.set_seed(fields.get('with_loads', True), fields['u'], fields['external'],
                                           fields['held'])
        return ()

    def _geometric_stiffness(self, stress):
        """Host CSR K_sigma of a fem.elasticity.StressField over the solid elements (an elastic PML: the shell's part
        stretched as its K)."""
        system = self.system
        if system.pml is None:
            return assemble_geometric_stiffness_3d(system.full, stress, elements=self._solid).tocsr()
        window = self.domain.mesh.window_elements()
        return pattern_sum([
            assemble_geometric_stiffness_3d(system.full, stress, elements=self._solid & window),
            assemble_geometric_stiffness_3d(system.full, stress, elements=self._solid & ~window,
                                            stretch=system.pml.stretches)])

    def _drop_prestress(self):
        super()._drop_prestress()
        self._drop_harmonic()

    def _drop_harmonic(self):
        """Drop the elastic HarmonicSystem and a static factor kept for the modal pencil, releasing their factors first
        (a cuDSS / MUMPS / PARDISO factor lives outside the cupy pool / numpy)."""
        getattr(self._take_pencil_factor(), 'release', lambda: None)()
        if self._harmonic is not None and self._harmonic.factor is not None:
            getattr(self._harmonic.factor, 'release', lambda: None)()
        self._harmonic = None

    def _pencil_stiffness(self, with_loads):
        """Host K of the pencils: the system operator, + K_sigma of the static state (stress_stiffening; solved here
        when none is kept for this study kind); geometric nonlinearity: the tangent K_T of the nonlinear state."""
        if not self.prestressed:
            return self.system.operator
        if self._prestress is None or self._prestress[0] != with_loads:
            self.solve_static_state(with_loads)
        _, geometric, _, tangent = self._prestress
        if tangent is not None:
            return tangent
        return self.system.operator if geometric is None else pattern_sum([self.system.operator, geometric])

    def _initial_stress(self):
        """Host (n_elements, 6) initial stress [Pa] in Voigt rows on the solid elements (0 elsewhere; cached,
        read-only); None when no material sets one."""
        return self._host_input('initial_stress', self._read_initial_stress)

    def _read_initial_stress(self):
        materials = self.domain.materials
        names = set(materials.property_names())
        if not names.intersection(PRESTRESS_ARRAYS_3D):
            return None
        stress = np.zeros((self.domain.n_elements, len(PRESTRESS_ARRAYS_3D)))
        for row, name in enumerate(PRESTRESS_ARRAYS_3D):
            if name in names:
                stress[:, row] = np.where(self._solid, _host(getattr(materials, name)), 0.0)
        return stress if stress.any() else None

    def initial_elastic_strain(self):
        """Host (n_elements, 6) Voigt strain C^-1 sigma0 (engineering shear) that holds the initial stress, 0 without
        one (cached, read-only): the part of the elastic strain the elastic_strain_* outputs leave out (they are the
        strain since the initial state). None without an initial stress or before the first assembly."""
        initial = self._initial_stress()
        if initial is None or self._stiffness is None:
            return None

        def compute():
            strain = np.zeros_like(initial)
            stressed = np.flatnonzero(np.any(initial != 0.0, axis=1))
            stiffness = self._stiffness[stressed]
            spectrum = np.linalg.eigvalsh(stiffness)
            if not np.all(spectrum[:, 0] > 1e-9 * spectrum[:, -1]):   # the mixed formulation without a bulk modulus
                raise ValueError(f'{self._label()}: an initial stress in a material without a bulk stiffness has no '
                                 'elastic strain')
            strain[stressed] = np.linalg.solve(stiffness, initial[stressed][:, :, None])[:, :, 0]
            return strain
        return self._host_input('initial_elastic_strain', compute)

    def inject_source(self, name: str, array) -> None:
        """Write a coupled slot: one value per element (this mesh's own: same-mesh couplings)."""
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
        self._ensure_outputs()   # pending outputs belong to the inputs of their solve (the thermal stress)
        self._drop_host_inputs()
        xp.copyto(target, values)
        self._loads_dirty = True
        self._drop_prestress()

    # --- records ---------------------------------------------------------------

    def work_counters(self) -> dict:
        """The private eigen solver's counters once it ran; the private linear runtime's when no build runtime counts
        them (scripts); piezoelectric: the coupled back substitutions (their factorisations count on the runtime)."""
        counters = {}
        if self._owns_eigen_solver and self.eigen_solver.n_eigen_solves:
            counters.update(self.eigen_solver.work_counters())
        if self.linear_solver is None and self.system.runtime.n_factorizations:
            counters.update({f'fem_{name}': value for name, value in self.system.linear_solver.work_counters().items()
                             if name != 'back_end'})
        if self.piezoelectric:
            counters.update(self._piezo_counters)
        if self._newton is not None and self._newton.n_runs:   # load steps run, Newton iterations, tangent factors
            counters.update(self._newton.work_counters())
            counters.update(self._tangent_policy.counters())
        counters.update(self._dynamic_counters())
        return counters

    def solve_summary(self) -> str:
        summary = self.system.solve_summary()
        if self.geometric_nonlinearity and summary:
            summary += f'; geometrically nonlinear: {self._nonlinear_text()}'
        if self.piezoelectric and self._piezo_system is not None and summary:
            summary += (f'; piezoelectric: {int(self._piezo_system.free.sum()):,} free coupled dofs (the factor above is '
                        'the coupled one)')
        if self.system.bloch is not None and summary:
            summary += f'; Bloch cell ({self.system.bloch.text()})'
        if self.system.pml is not None and summary:
            summary += f'; elastic PML ({self.system.pml.text()})'
        if self._harmonic_operators is not None and summary:
            summary += self._harmonic_operators.summary()
        return summary

    def renderer(self):
        infos = ({**SolidRenderer3D.field_infos, **DYNAMIC_FIELD_INFOS_3D} if self.dynamic
                 else SolidRenderer3D.field_infos)
        infos = self.potential_infos(infos)
        return LagrangeSampleRenderer(self, 'solid', {**infos, **checked_fields(self), **shown_modal_fields(self, 3),
                                                      **shown_design_fields(self)}, self._time_label)

    def _time_label(self):
        return f'solve {self.n_solves}'

    # --- supports, loads, probes ----------------------------------------------

    def hold_face(self, face: str, u_x=None, u_y=None, u_z=None):
        """Hold components [m] (None = free) on every dof of an outer face of the window; returns the held dof mask."""
        if face not in FACES_3D:
            raise ValueError(f'unknown face {face!r}; expected one of {FACES_3D}')
        return self.hold_faces(self.system.face_faces(face), u_x, u_y, u_z)

    def hold_mirror_layer(self, face: str) -> None:
        """Hold the normal displacement at 0 where the plane of a window face goes on through an elastic PML shell on
        faces of other axes (the mesh's outer faces there, blocks where two layers meet included), so that the
        shell is mirrored as the window. Nothing without such a shell, or on a PML face itself. hold_face keeps the
        window face and its reaction."""
        if face not in FACES_3D:
            raise ValueError(f'unknown face {face!r}; expected one of {FACES_3D}')
        if not self.pml_faces or face in self.pml_faces:
            return
        system = self.system
        plane = system.dofs_of_faces(self.domain.mesh.face_tags[face])
        system.hold(np.setdiff1d(plane, system.dofs_of_faces(system.face_faces(face))), **{f'u_{face[0]}': 0.0})

    def hold_faces(self, faces, u_x=None, u_y=None, u_z=None):
        """Hold components [m] (None = free) on every dof of mesh faces (an object's interface faces); returns the held
        dof mask."""
        system = self.system
        return system.hold(system.dofs_of_faces(faces), u_x, u_y, u_z)

    def hold_cells(self, mask, u_x=0.0, u_y=0.0, u_z=0.0):
        """Hold components [m] (None = free) on every dof of the window elements under the element mask."""
        system = self.system
        return system.hold(system.full.element_dofs_of(self._element_mask(mask, 'fixed domain')), u_x, u_y, u_z)

    def add_face_traction(self, face: str, t_x: float, t_y: float, t_z: float) -> None:
        """Add a traction (t_x, t_y, t_z) [Pa] on an outer face of the window (consistent face loads)."""
        if face not in FACES_3D:
            raise ValueError(f'unknown face {face!r}; expected one of {FACES_3D}')
        self.add_surface_traction(self.system.face_faces(face), t_x, t_y, t_z)

    def add_surface_traction(self, faces, t_x: float, t_y: float, t_z: float) -> None:
        """Add a traction [Pa] on mesh faces (window faces or an object's interface faces): int t N dA per dof, so the
        total is t times the area of the faces beside a solid element (others add nothing). An entry on the same faces
        takes the sum (a reused sweep build re-adds changes: the list never grows per value)."""
        faces = np.asarray(faces, dtype=np.int64)
        traction = (float(t_x), float(t_y), float(t_z))
        for index, (entry_faces, entry_traction) in enumerate(self._tractions):
            if entry_faces is faces or np.array_equal(entry_faces, faces):
                self._tractions[index] = (entry_faces, tuple(a + b for a, b in zip(entry_traction, traction)))
                break
        else:
            self._tractions.append((faces, traction))
        self._loads_dirty = True
        if self.prestressed:   # a loaded static state (K_sigma / K_T, the harmonic factor keyed on it) follows the loads
            self._drop_prestress()

    def add_surface_pressure(self, faces, pressure: float) -> None:
        """Add a pressure p [Pa] pushing into the solid (traction -p n of the undeformed outward normal n, per point on
        curved elements) on the mesh faces beside exactly one solid element; faces between two solid elements or away
        from the solid carry none (ValueError at the load assembly when no face is left). Entries merge as in
        add_surface_traction."""
        faces = np.asarray(faces, dtype=np.int64)
        for index, (entry_faces, entry_pressure) in enumerate(self._pressures):
            if entry_faces is faces or np.array_equal(entry_faces, faces):
                self._pressures[index] = (entry_faces, entry_pressure + float(pressure))
                break
        else:
            self._pressures.append((faces, float(pressure)))
        self._loads_dirty = True
        if self.prestressed:   # as add_surface_traction
            self._drop_prestress()

    def _exposed_faces(self, faces) -> tuple:
        """(faces beside exactly one solid element, bool per face: that solid lies against the normal (b - a) x (c - a)
        of the ascending face nodes) of mesh faces."""
        mesh = self.domain.mesh
        first, second = mesh.face_elements[faces, 0], mesh.face_elements[faces, 1]
        first_solid = self._solid[first]
        second_solid = (second >= 0) & self._solid[np.maximum(second, 0)]
        exposed = first_solid != second_solid
        faces = faces[exposed]
        if not faces.size:
            raise ValueError(f'{self._label()}: a pressure load has no face with the solid on exactly one side (a '
                             'pressure acts on the surface of the solid): select an object whose surface borders void, '
                             'or an outer face of the solid')
        beside = np.where(first_solid, first, second)[exposed]
        corners = mesh.points[mesh.faces[faces]]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        inward = mesh.points[mesh.tets[beside]].mean(axis=1) - corners[:, 0]
        return faces, np.einsum('kd,kd->k', normals, inward) < 0.0

    def set_held_values(self, dof_mask, u_x=None, u_y=None, u_z=None) -> None:
        """Set the held values [m] (None = unchanged) on a hold's dof mask (n_dofs, 3) in place: the held set and the
        assembly stay (a reused sweep build's prescribed displacement)."""
        mask = np.asarray(dof_mask, dtype=bool)
        for component, value in enumerate((u_x, u_y, u_z)):
            if value is not None:
                self.system.held_values[mask[:, component], component] = float(value)
                self.system.drop_constant_hold(mask[:, component], component)
        self._loads_dirty = True
        if self.prestressed:   # K_sigma / K_T of the static state follow the held values
            self._drop_prestress()

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): clear the probe and frequency records; the next study run solves the static
        state afresh, a linear solid keeps it while no input changes (sweep_state); the last converged nonlinear state
        stays the Newton start."""
        for probe, _, _ in self.probes:
            probe.clear()
        reset_fatigue(self)
        self.reset_frequency_response()
        if self.electrostatic_bias is not None:
            self.electrostatic_bias.reset()
        self.reset_static()
        self._reset_dynamic_state()   # a rerun starts its dynamics afresh

    def add_body_force(self, mask, f_x, f_y, f_z) -> None:
        """Add a body force density [N/m^3] (numbers or per-element arrays) on the window elements under mask; void
        elements drop it."""
        elements = self._element_mask(mask, 'body force')
        for component, value in enumerate((f_x, f_y, f_z)):
            self._body_force[:, component] += np.where(elements, self._element_values(value, 'body force'), 0.0)
        self._loads_dirty = True
        if self.prestressed:   # as add_surface_traction
            self._drop_prestress()

    def set_coupled_traction(self, faces, t_x, t_y, t_z) -> None:
        """Replace the coupled surface traction [Pa per reference area] (a coupling hook: the Maxwell stress of
        electrostatic_solid_force, physics/ale): float64 t_x / t_y / t_z per mesh face (n_faces,) applied on mesh
        `faces`; faces None clears it. Added to the feature tractions in every static load (faces beside a solid
        element only)."""
        if faces is None:
            self._coupled_traction = None
        else:
            n_faces = int(self.domain.mesh.n_faces)
            values = tuple(np.asarray(value, dtype=np.float64).reshape(-1) for value in (t_x, t_y, t_z))
            if any(value.size != n_faces for value in values):
                raise ValueError(f'{self._label()}: a coupled traction needs one value per mesh face ({n_faces}), '
                                 f'got {[value.size for value in values]}')
            current = self._coupled_traction
            faces = np.asarray(faces, dtype=np.int64)
            if current is not None and all(map(self.kept_input, (current[0], *current[1]), (faces, *values))):
                return
            self._coupled_traction = (faces, values)
        self._loads_dirty = True
        if self.prestressed:   # as add_surface_traction
            self._drop_prestress()

    def add_probe_at(self, point, component: str = 'u_abs') -> FieldProbe:
        """Record an output field at (x, y, z) [m] (its nodal display field evaluated in the containing element)
        whenever step records probes."""
        allowed = self.output_arrays + STRESS_MEASURES_3D + (DYNAMIC_FIELDS_3D if self.dynamic else ())
        if component not in allowed:
            raise ValueError(f"probe component {component!r} is not one of {', '.join(allowed)} (velocities and "
                             'accelerations need dynamics)')
        elements, reference = self.domain.locate(np.asarray(point, dtype=np.float64).reshape(1, 3))
        if elements[0] < 0:
            raise ValueError(f'solid probe at {tuple(float(value) for value in point)} m lies outside the mesh')
        probe = FieldProbe(int(elements[0]), 0, component)
        self.probes.append((probe, int(elements[0]), reference[0]))
        return probe

    def reaction(self, region) -> tuple:
        """Force (F_x, F_y, F_z) [N] the support of region exerts on the solid in the last static solve (piezoelectric:
        the u rows of A x - f, the coupling term included)."""
        if self._shows_mode or self._shows_harmonic:
            shown = 'a vibration mode' if self._shows_mode else 'a frequency response (complex reactions)'
            raise ResultNotSolved(f'{self._label()}: support reactions need a static solve ({shown} is shown)')
        if not self.piezoelectric:
            return self.system.reaction(region.dof_mask)
        if self._piezo_reaction is None:
            raise ResultNotSolved(f'{self._label()}: reactions need a static solve first')
        system = self.system
        selected = np.asarray(region.dof_mask, dtype=bool) & system.held & system.active[:, None]
        totals = np.where(selected, self._piezo_reaction, 0.0).sum(axis=0)
        return float(totals[0]), float(totals[1]), float(totals[2])

    # --- piezoelectric electrodes ---------------------------------------------

    def add_face_electrode(self, name, faces, connection='voltage', voltage=0.0, charge=0.0,
                           load_resistance=50.0) -> Electrode:
        """Electrode on every node of outer faces of the window (edges and corners included): connection 'voltage'
        holds phi at voltage [V], 'floating' shares one phi carrying the net charge [C], 'resistive_load' shares one phi
        tied to ground through load_resistance [Ohm] (eigenfrequency and frequency response only)."""
        for face in faces:
            if face not in FACES_3D:
                raise ValueError(f'unknown face {face!r}; expected one of {FACES_3D}')
            if face in self.pml_faces:
                raise ValueError(f"{self._label()}: electrode '{name}' on the PML face {face}: that side continues "
                                 'into the absorbing shell; put the electrode on another face or on a drawn object')
        mesh_faces = [self.system.face_faces(face) for face in faces]
        return self.add_surface_electrode(name, np.concatenate(mesh_faces) if mesh_faces else [], connection, voltage,
                                          charge, load_resistance)

    def add_surface_electrode(self, name, faces, connection='voltage', voltage=0.0, charge=0.0,
                              load_resistance=50.0) -> Electrode:
        """Electrode on every node of mesh faces (window faces or an object's interface faces); connection, voltage,
        charge and load_resistance as add_face_electrode."""
        return self._add_electrode(name, self.system.full.face_dofs(np.asarray(faces, dtype=np.int64)), connection,
                                   voltage, charge, load_resistance)

    def add_cell_electrode(self, name, mask, connection='voltage', voltage=0.0, charge=0.0,
                           load_resistance=50.0) -> Electrode:
        """Electrode on every node of the window elements under the element mask (a meshed metal electrode)."""
        elements = self._element_mask(mask, f"electrode '{name}'")
        return self._add_electrode(name, self.system.full.element_dofs_of(elements), connection, voltage, charge,
                                   load_resistance)

    def _add_electrode(self, name, scalar_dofs, connection, voltage, charge, load_resistance):
        if not self.piezoelectric:
            raise ValueError(f"{self._label()}: electrode '{name}' needs piezoelectric=True")
        connections = ELECTRODE_CONNECTIONS + (RESISTIVE_LOAD,)
        if connection not in connections:
            raise ValueError(f"electrode connection must be one of {', '.join(connections)}, got {connection!r}")
        load_resistance = float(load_resistance)
        if connection == RESISTIVE_LOAD and not (math.isfinite(load_resistance) and load_resistance > 0.0):
            raise ValueError(f"electrode '{name}': load_resistance must be finite and > 0 Ohm, got {load_resistance!r}")
        dofs = COMPONENTS * self.system.n_dofs + np.unique(np.asarray(scalar_dofs, dtype=np.int64))
        electrode = Electrode(str(name), dofs, connection, float(voltage), float(charge), load_resistance)
        self._electrodes.append(electrode)
        self.system.operator_dirty = True   # the held / tied potentials change the reduced operator
        self._loads_dirty = True
        return electrode

    @property
    def electrodes(self) -> tuple:
        """piezo.Electrode of the electrode features, in apply order."""
        return tuple(self._electrodes)

    def electrode_values(self, electrode) -> tuple:
        """(V [V], Q [C]) of an electrode in the last static solve or the shown vibration mode (per its 1 m peak
        displacement): its potential and the net free charge on it (a voltage electrode: the charge its source
        delivered)."""
        if self._shows_complex:
            shown = ('a frequency response: read them through an Admittance feature' if self._shows_harmonic
                     else 'a complex mode (a Bloch cell or a resistive_load electrode: the Resonance table gives its '
                          'damping)')
            raise RuntimeError(f"{self._label()}: electrode '{electrode.name}' values are complex for {shown}")
        if electrode.name not in self._electrode_values:
            raise ResultNotSolved(f"{self._label()}: electrode '{electrode.name}' values need a static solve or a "
                                  'shown vibration mode first')
        return self._electrode_values[electrode.name]

    def error_indicator(self):
        """eta^2 per tetrahedron of the last static solve for mesh refinement (solid_indicators: traction jumps over the
        faces); ValueError without a static solve or with what it does not know."""
        from .solid_indicators import tetrahedron_indicator
        return tetrahedron_indicator(self)

    # --- eigenfrequency study hooks -------------------------------------------

    def solve_eigenfrequencies(self, n_resonances):
        """Up to n_resonances vibration modes nearest target_frequency (0 = the lowest) on the _modal_pencil, then the
        gas damping of every squeeze_film_damping feature per resonance -> ModalSolve, kept as eigen_solve.
        solve_eigenfrequencies_targets / _band (modal.MultiShiftModes) share the pencil and the films."""
        self.eigen_solve = None
        pencil, finish = self._modal_pencil(self.target_frequency)
        try:
            solve = pencil.solve_at(2.0 * math.pi * self.target_frequency, n_resonances)
        finally:
            pencil.release()
        self.eigen_solve = finish(solve)
        return self.eigen_solve

    def set_axial_wavenumber(self, wavenumber):
        """Guided (2.5D) k_z of the optomechanics study: not available on a tetrahedron mesh (ValueError)."""
        raise ValueError(f'{self._label()}: no guided (2.5D) modes on a tetrahedron mesh')

    def modal_overlap_data(self):
        """Host data the g0 overlap (optomechanics_fem) reads after an eigenfrequency solve: kind 'tetrahedra', the full
        Lagrange map of the modes, solid elements, p11 / p12 per element and the consistent mass (piezoelectric: of the
        displacement dofs alone, with those dofs: PiezoSystem.displacement_block)."""
        if self.eigen_solve is None or self.modal_mass is None:
            raise ValueError(f'{self._label()}: no eigenfrequency solve yet')
        if self.system.bloch is not None:
            raise ValueError(f'{self._label()}: the optomechanical overlap of a Bloch cell (periodic axes) is not '
                             'modelled')
        materials = self.domain.materials
        return {'kind': TETRAHEDRON_MESH, 'dofs': self.system.full, 'components': COMPONENTS,
                'solid': np.array(to_host(self._solid), dtype=bool),
                'p11': _host(materials.photoelastic_p11), 'p12': _host(materials.photoelastic_p12),
                'p44': (_host(materials.photoelastic_p44) if 'photoelastic_p44' in materials.property_names()
                        else None),   # optional array: None = isotropic (p11 - p12) / 2 everywhere
                'mass': self.modal_mass, 'axial_wavenumber': None,
                **(self._piezo_system.displacement_block(self.modal_mass) if self.piezoelectric else {})}

    def mode_weights(self, number, weighting):
        """MechanicalBathSolver hook: (points (n, 3) [m], weights (n,)) of vibration mode `number` on the solid window
        elements (bath.tetrahedra_mode_weights; piezoelectric solids refused)."""
        return tetrahedra_mode_weights(self, number, weighting)

    def resonance_quality(self, number):
        """MechanicalBathSolver hook: Q of the damped pencil of vibration mode `number` with the squeeze-film gas
        damping (inf undamped)."""
        return tetrahedra_resonance_quality(self, number)

    @property
    def solid_elements(self):
        """Read-only host bool (n_elements,) of the elements with stiffness in the last assembly (c11 > 0: the solid of
        the window and of any PML shell; void elements False); None before the first assembly."""
        if self._solid is None:
            return None
        solid = np.array(to_host(self._solid), dtype=bool)
        solid.flags.writeable = False
        return solid

    def _film_geometry(self) -> FilmGeometry:
        return FilmGeometry(self.domain.mesh, self._solid, self.system.full)

    def _gas_refused(self) -> str:
        return 'a Bloch cell (periodic axes)' if self.system.bloch is not None else ''

    def _modal_pencil(self, lowest_target):
        """(modal.ModalPencil, finish) of K (+ K_sigma) and the consistent mass of the solid elements (supports held at
        0; piezoelectric: the coupled pencil of PiezoSystem, voltage electrodes shorted, floating ones open,
        resistive_load ones damped through their resistor (complex modes); periodic axes: on the Bloch prolongation,
        complex modes; loss / PML: the damped complex pencil); finish(ModalSolve) expands piezo modes and evaluates the
        squeeze films. lowest_target [Hz] (None: a band) <= 0 with free rigid motions raises."""
        system = self.system
        self._refuse_mixed('vibration modes')
        if system.operator_dirty:
            self._assemble()
        if system.n_rigid_motions and lowest_target is not None and lowest_target <= 0.0:
            raise ValueError(f'{self._label()}: {system.n_rigid_motions} rigid motion(s) are free and the target '
                             'frequency is 0, where K - 0 M is singular: set the target > 0 (the 0 Hz rigid-body modes '
                             'are then dropped) or add supports')
        self.modal_mass = self._per_sweep('modal mass', lambda: system.mass(
            self._solid_density('an eigenfrequency study')))
        bloch = system.bloch
        bloch_text = '' if bloch is None else bloch.text()
        if self.piezoelectric:   # coupled pencil: voltage electrodes short-circuited, floating ones open, loads damp
            piezo = self._piezo_system
            self.modal_mass = coupled_mass_3d(self.modal_mass)
            prolongation = None if bloch is None else bloch_prolongation(*bloch.coupled_masters(), piezo.free)[1]
            piezo.set_pencil(self._piezo_pencil_operator())
            pencil = piezo.modal_pencil(self.modal_mass, self.eigen_solver, prolongation=prolongation,
                                        bloch_text=bloch_text, rigid_motions=system.n_rigid_motions,
                                        **self._piezo_shell())
            return pencil, lambda solve: self._evaluated_films(piezo.expanded(solve))
        stiffness = self._pencil_stiffness(with_loads=self.modal_loads)
        # eta K of the elastic stiffness only (K_sigma carries no loss)
        loss = self._per_sweep('stiffness loss', self._stiffness_loss)
        prolongation = (system.prolongation if bloch is None   # rigid connectors, else None
                        else bloch_prolongation(*bloch.vector_masters(), system.free)[1])
        system.expect_order(self.eigen_solver, prolongation)
        if system.pml is not None or loss is not None:   # complex pencil: radiation and / or material Q
            if loss is not None:
                stiffness = pattern_sum([stiffness.astype(np.complex128), 1j * loss])
            pencil = ModalPencil(stiffness, self.modal_mass, system.free, COMPONENTS, self.eigen_solver,
                                 prolongation=prolongation, rigid_motions=system.n_rigid_motions, damped=True,
                                 shell_dofs=None if system.pml is None else system.shell_only_dofs(),
                                 bloch_text=bloch_text, pml_text='' if system.pml is None else system.pml.text(),
                                 loss_text='' if loss is None else 'mechanical_loss_factor')
        else:
            pencil = ModalPencil(stiffness, self.modal_mass, system.free, COMPONENTS, self.eigen_solver,
                                 prolongation=prolongation, rigid_motions=system.n_rigid_motions, bloch_text=bloch_text)
            if prolongation is None:   # the static K_ff factor: previous= of the first shift (released with the pencil)
                pencil.factor = self._take_pencil_factor()
        getattr(self._take_pencil_factor(), 'release', lambda: None)()   # a complex pencil cannot refactorise it
        return pencil, self._evaluated_films

    def _piezo_pencil_operator(self):
        """Coupled operator of the piezoelectric modal / driven pencils: the static one, or with an elastic PML the one
        whose shell is stretched in every block (kept per assembly; the static one stays the real scale and free
        set)."""
        system, piezo = self.system, self._piezo_system
        if system.pml is None:
            return piezo.operator
        if self._piezo_stretched is None or self._piezo_stretched[0] is not piezo:
            self._piezo_stretched = (piezo, coupled_operator_3d(
                system.full, self._pencil_stiffness(with_loads=False), self._piezo_tensor, self._permittivity,
                self._solid, self._elastic_elements, shell=~self._window_elements, stretch=system.pml.stretches))
        return self._piezo_stretched[1]

    def _piezo_shell(self) -> dict:
        """PiezoSystem.modal_pencil's elastic PML arguments: the dofs (u, phi) only shell elements touch, its text."""
        system = self.system
        if system.pml is None:
            return {}
        potential = ring_only_dofs(system.full.element_dofs, self._window_elements, system.n_dofs, 1)
        return {'shell_dofs': np.concatenate([system.shell_only_dofs(), potential]), 'pml_text': system.pml.text()}

    def _stiffness_loss(self, stretched=True):
        """Host CSR eta K of the solid elements (mechanical_loss_factor; an elastic PML shell stretched as K unless
        stretched is False); None when every eta is 0."""
        eta = self._loss_factors()
        if not eta.any():
            return None
        material = eta[:, None, None] * self._stiffness
        system = self.system
        if system.pml is None or not stretched:
            return assemble_elastic_stiffness_3d(system.full, material, elements=self._solid).tocsr()
        window = self.domain.mesh.window_elements()
        return pattern_sum([
            assemble_elastic_stiffness_3d(system.full, material, elements=self._solid & window),
            assemble_elastic_stiffness_3d(system.full, material, elements=self._solid & ~window,
                                          stretch=system.pml.stretches)])

    def select_resonance(self, number):
        """Show mode `number` (1-based): displacement, strain and the modal stress (no thermal part) of the
        peak-normalised mode shape; piezoelectric: its potential, E / D and the electrode values of the mode; a complex
        Bloch mode: its real part (phase 0) and u_abs = |u|, no electrode values."""
        resonance = self.eigen_solve.resonances[number - 1]
        mode = np.asarray(resonance.displacement)
        omega = float(resonance.omega)   # the time-averaged energy densities of the mode
        if np.iscomplexobj(mode):
            self._write_complex_outputs(mode, omega=omega, viscoelastic=False)   # modes: the relaxed moduli
        else:
            mode = mode.astype(np.float64, copy=False)
            n_vector = COMPONENTS * self.system.n_dofs
            self.system.unknown = mode[:n_vector].reshape(-1, COMPONENTS)
            if self.piezoelectric:
                self._potential = mode[n_vector:]
                self._electrode_values = self._piezo_system.electrode_values(mode, self._piezo_system.operator @ mode)
            self._write_outputs(thermal=False, omega=omega)
            self._shows_complex = False
        self._shows_mode, self._shows_harmonic = True, False
        self.selected_resonance = number

    def _buckling_refused(self) -> str:
        """FEMSolidCommon.solve_buckling hook: geometric nonlinearity (the linear buckling pencil is about the
        undeformed state), a piezoelectric solid (K_sigma of the elastic part only), a Bloch cell or an elastic PML."""
        if self.geometric_nonlinearity:
            return 'geometric_nonlinearity (linear buckling linearises about the undeformed state; turn it off)'
        if self.piezoelectric:
            return 'a piezoelectric solid'
        if self.system.bloch is not None:
            return 'a Bloch cell (periodic axes)'
        if self.pml_faces:
            return 'an elastic PML'
        return ''

    def _show_buckling_shape(self) -> None:
        self._write_outputs(thermal=False)
        self._shows_complex = False

    def mode_surface_tensors(self, surface, strain=True) -> dict:
        """{'stress': complex128 (r, n, 6) [Pa], 'strain' (strain=True): complex128 (r, n, 6) [1]} of every resonance of
        the last eigen solve at the n nodes of a mode_shapes.SolidSurface, components (xx, yy, zz, xy, xz, yz),
        tensor shear strain: the nodal values select_resonance shows (the modal stress, no thermal part or initial
        stress; piezoelectric: - e^T E of the mode's potential), averaged over only the solid elements touching those
        dofs (exact there: every element around a dof touches it), at a node of one element (an outline) that element's
        own; real and imaginary parts of a complex mode each."""
        full, dofs = self.system.full, surface.dofs
        n_vector = COMPONENTS * self.system.n_dofs
        solid = np.flatnonzero(self._solid)
        elements = solid[np.isin(full.element_dofs[solid], dofs).any(axis=1)]
        own = np.flatnonzero(surface.elements >= 0)
        own_row = np.searchsorted(elements, surface.elements[own])
        own_column = (full.element_dofs[surface.elements[own]] == dofs[own][:, None]).argmax(axis=1)
        points = local_dof_points_3d(self.order)
        names = _SURFACE_STRESS + (_SURFACE_STRAIN if strain else ())
        resonances = list(self.eigen_solve.resonances)
        values = np.zeros((len(resonances), len(dofs), len(names)), dtype=np.complex128)
        for index, resonance in enumerate(resonances):
            mode = np.asarray(resonance.displacement)
            for part, unit in ((mode.real, 1.0), (mode.imag, 1j)) if np.iscomplexobj(mode) else ((mode, 1.0),):
                displacement = np.ascontiguousarray(part[:n_vector], dtype=np.float64).reshape(-1, COMPONENTS)
                strains = element_strains_3d(full, displacement, points, elements=elements)[1]
                field = (-element_gradients_3d(full, part[n_vector:], points, elements=elements)[1]
                         if self.piezoelectric else None)
                local = self._point_outputs(elements, strains, False, field, prestress=False)
                stacked = np.stack([local[name] for name in names], axis=-1)
                at_nodes = nodal_average_3d(full, stacked, elements=elements)[dofs]
                at_nodes[own] = stacked[own_row, own_column]
                values[index] += unit * at_nodes
        out = {'stress': values[..., :len(_SURFACE_STRESS)]}
        if strain:
            out['strain'] = values[..., len(_SURFACE_STRESS):]
        return out

    def mode_surface_potential(self, dofs):
        """Complex (r, n) piezoelectric potential [V] of every resonance of the last eigen solve at the scalar dofs
        `dofs`; None without the piezoelectric setting."""
        if not self.piezoelectric:
            return None
        n_vector = COMPONENTS * self.system.n_dofs
        return np.array([np.asarray(resonance.displacement)[n_vector:][dofs]
                         for resonance in self.eigen_solve.resonances], dtype=np.complex128)

    def mode_surface_density(self, surface):
        """Mass density rho [kg/m^3] (n,) at the nodes of a mode_shapes.SolidSurface: the mean over the solid elements
        around each, at a node of one element its own."""
        full, dofs = self.system.full, surface.dofs
        solid = np.flatnonzero(self._solid)
        elements = solid[np.isin(full.element_dofs[solid], dofs).any(axis=1)]
        density = self._host_input('density', lambda: _host(self.domain.materials.rho))
        local = np.repeat(density[elements][:, None], full.element_dofs.shape[1], axis=1)
        return np.where(surface.elements >= 0, density[surface.elements],
                        nodal_average_3d(full, local, elements=elements)[dofs])

    # --- frequency_response study hooks -----------------------------------------

    def _clear_harmonic_plans(self):
        """reset_frequency_response hook: the reduced models of the elastic HarmonicSystem and the PiezoSystem."""
        if self._harmonic is not None:
            self._harmonic.clear_reduced()
        if self._piezo_system is not None:
            self._piezo_system.clear_harmonic_plan()

    def _current_harmonic(self):
        """The elastic HarmonicSystem (dropped with its harmonic operators: _drop_harmonic), or None."""
        return self._harmonic

    def _harmonic_inputs(self):
        """(load, HarmonicOperators) of a driven solve: the checks, assembly, harmonic operators, relaxed prestress and
        the elastic HarmonicSystem (kept as _harmonic; with the viscoelastic group terms; mixed: the u-p system); the
        load over every unknown (mixed: [f; 0])."""
        system = self.system
        if system.bloch is not None:
            raise ValueError(f'{self._label()}: periodic axes (Bloch cells) are solved by the eigenfrequency study '
                             'only, not by a frequency response')
        if system.operator_dirty:
            self._assemble()
        if self._harmonic_operators is None:
            self._harmonic_operators = self._build_harmonic_operators()
        operators = self._harmonic_operators
        # frequency independent: kept until a load input changes (_loads_dirty), an assembly replaces the solid set or
        # the unknown count changes; the dead loads only: the initial stress and thermal strain are static (the
        # prestress), never a drive; the mixed pressure rows carry no load
        key = (system.full, self._solid)
        kept = self._harmonic_load
        n_load = operators.n_unknowns if operators.pressure is not None else COMPONENTS * system.n_dofs
        if kept is None or any(old is not new for old, new in zip(kept[0], key)) or kept[1].size != n_load:
            load = self._external_load()
            if self.electrostatic_bias is not None:   # the small voltage on top of the bias
                load = load + self.electrostatic_bias.drive_load(load.size)
            if load.size < n_load:
                # booked (estimate): the padded mixed load, float64 (3 n_u + n_p,), host (kept per sweep)
                load = np.concatenate([load, np.zeros(n_load - load.size)])
            load.flags.writeable = False
            self._harmonic_load = (key, load)
        load = self._harmonic_load[1]
        if self.piezoelectric:
            self._piezo_system.gas = self._gas_coupling()
            self._piezo_system.set_pencil(self._piezo_pencil_operator())
        else:
            if self.prestressed and (self._prestress is None or self._prestress[0]):
                self.solve_static_state(with_loads=False)   # drops _harmonic
            if self._harmonic is None:
                operator = (self._pencil_stiffness(with_loads=False) if operators.operator is None
                            else operators.operator)
                self._harmonic = harmonic_system(self._gas_coupling(), operator, operators.loss, operators.mass,
                                                 operators.free, column_map=operators.column_map,
                                                 runtime=system.runtime, terms=operators.terms,
                                                 scale_terms=operators.scale_terms)
        return load, operators

    def _harmonic_solve(self, omega, load, operators, fields=True):
        """(x, A x) over every dof at omega [rad/s] (elastic: A x exact only at the output rows); fields False: x too
        (the reduced model, or a direct solve whose solution the HarmonicSystem keeps for publish, R6)."""
        system = self.system
        if self.piezoelectric:
            return self._piezo_system.solve_harmonic(omega, operators.mass, operators.loss, load, system.held_values,
                                                     self._piezo_counters, fields=fields)
        if not self._harmonic.has_output_rows:   # also with fields: A x is read only at the record rows
            self._harmonic.set_output_rows(self._harmonic_output_rows())
        return self._harmonic.solve(omega, self._harmonic_fixed(operators), load, fields=fields, product_at_rows=True)

    def harmonic_parts(self) -> tuple:
        """(load, HarmonicOperators, held values, operator) of a driven solve over every unknown (3 x full dof +
        component), for an external monolithic system (harmonic_coupling, as solver_fem): A(omega) = operator + j
        operators.loss - omega^2 operators.mass + sum_k c_k(omega) X_k (host CSR); the relaxed prestress solved first by
        _harmonic_inputs. ValueError with piezoelectric on (its potential rows are no displacement unknowns)."""
        if self.piezoelectric:
            raise ValueError(f'{self._label()}: a piezoelectric solid has no displacement-only harmonic parts')
        self._refuse_gas_films('a coupling to sound or to a helium film (their joint system has no film pressure)')
        self._refuse_connectors('a coupling to sound or to a helium film')
        load, operators = self._harmonic_inputs()
        operator = self._pencil_stiffness(with_loads=False) if operators.operator is None else operators.operator
        return load, operators, self._harmonic_fixed(operators), operator

    def _harmonic_fixed(self, operators) -> np.ndarray:
        """Held values over every unknown of the elastic harmonic system: the system's u values (0 on free and inactive
        dofs), mixed + 0 on every pressure dof (the gauges of enclosed incompressible regions are held at 0); ValueError
        when they change the volume of an enclosed incompressible region (check_held_volumes)."""
        fixed = self.system.fixed_values()
        if operators.pressure is None:
            return fixed
        fixed = np.concatenate([fixed, np.zeros(operators.n_unknowns - fixed.size)])
        operators.check_held_volumes(fixed, self._label)
        return fixed

    def _harmonic_output_rows(self) -> np.ndarray:
        """Int64 rows (node x 3 + component) the frequency probes and support reactions read."""
        system = self.system
        rows = [(COMPONENTS * np.asarray(system.full.element_dofs[element], dtype=np.int64)[:, None]
                 + np.arange(COMPONENTS)).ravel() for _, element, _ in self.frequency_probes]
        for region in self._supports:
            selected = np.asarray(to_host(region.dof_mask), dtype=bool) & system.held & system.active[:, None]
            rows.append(np.flatnonzero(selected.ravel()))
        rows.append(self._gas_output_rows())
        if self.electrostatic_bias is not None:
            rows.append(self.electrostatic_bias.output_rows())
        rows.append(self._surface_rows())   # spring supports, interface layers
        rows.append(self._connector_rows())
        return np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)

    def _refuse_reduced(self, method) -> None:
        """plan_frequency_response hook: ValueError for sweep_method 'modal' with an elastic PML and for any reduced
        sweep with boundary terms (waveguide ports: their excitation columns and per-frequency mode solves need the
        factor of every frequency)."""
        if method == 'modal' and self.pml_faces:
            raise ValueError(f"{self._label()}: sweep_method 'modal' needs the real (K, M) modes of the solid, but an "
                             'elastic PML stretches them complex (its PML modes would fill the basis): use '
                             "sweep_method 'adaptive' or 'direct'")
        if self.boundary_terms:
            labels = ', '.join(term.label for term in self.boundary_terms)
            raise ValueError(f"{self._label()}: sweep_method '{method}' is not available with boundary terms "
                             f'({labels}): their excitation columns are solved on the factor of every frequency; use '
                             "sweep_method 'direct'")

    def _plan_reduced(self, omegas, method, load, operators, reduced):
        """plan_frequency_response hook: the reduced model of the HarmonicSystem (piezo: the PiezoSystem's) over omegas
        [rad/s] with the record rows precomputed -> its info dict."""
        rows = self._harmonic_output_rows()
        if self.piezoelectric:
            return self._piezo_system.plan_harmonic(omegas, method, operators.mass, operators.loss, load,
                                                    self.system.held_values, self._piezo_counters, rows=rows,
                                                    **reduced)
        info = self._harmonic.plan_reduced(omegas, method, self._harmonic_fixed(operators), load, **reduced)
        self._harmonic.set_output_rows(rows)
        return info

    def solve_frequency_response(self, frequency):
        """frequency_response study hook: the driven harmonic response at frequency [Hz] > 0 of every load, prescribed
        displacement and electrode (amplitudes at phase 0; the initial stress is no drive) with the mechanical /
        dielectric losses (and K_sigma of the relaxed initial stress with stress_stiffening): one complex symmetric
        factor of the reduced pencil per frequency by the 'linear' runtime (host SuperLU or cuDSS LDL^T, plan reused
        across frequencies), or the plan_frequency_response model; a free body is regular at f > 0. Appends a
        FrequencyPoint, records the frequency probes and support reactions and shows the response (real parts, u_abs =
        the amplitude |u|) where the field policy asks."""
        frequency = float(frequency)
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self._label()}: a frequency response needs a frequency > 0 Hz, got {frequency!r}')
        system = self.system
        load, operators = self._harmonic_inputs()
        omega = 2.0 * math.pi * frequency
        fields = wants_fields(self._field_policy, frequency)
        planned = self.reduced_sweep is not None
        coupled = self.harmonic_coupling is not None
        if coupled:   # solved inside the coupling's monolithic system; kept for a fields-free publish
            solution, product = self.harmonic_coupling.solid_solution(omega, load, operators)
        else:   # a skipped piezoelectric direct frequency still solves in full (its electrode charges read every phi row)
            solution, product = self._harmonic_solve(omega, load, operators,
                                                     fields or (not planned and self.piezoelectric))
        self._add_power_balance(None if coupled else self._piezo_system.last_harmonic if self.piezoelectric
                                else self._harmonic, frequency)
        electrodes = self._piezo_system.electrode_values(solution, product) if self.piezoelectric else {}
        self.frequency_points.append(FrequencyPoint(frequency, electrodes))
        n_vector = COMPONENTS * system.n_dofs
        # mixed (x = [u; p]): the reactions are the u rows of A x - f, which hold the coupling -B^T p
        self._record_harmonic(frequency, solution[:n_vector].reshape(-1, COMPONENTS),
                              (product[:n_vector] - load[:n_vector]).reshape(-1, COMPONENTS))
        self._record_gas(omega, solution)
        if self.electrostatic_bias is not None:
            self.electrostatic_bias.record_response(frequency, solution)
        if self.boundary_terms:   # the excitation columns on this frequency's factor, S = B A^-1
            self._solve_boundary_terms(omega)
        if fields:
            self._show_frequency_response(solution, omega)
        self._unpublished_frequency = None if fields else frequency
        # elastic direct: the HarmonicSystem keeps the solution (last_solution); piezoelectric direct: kept here
        # coupled: kept here as well (the solid's own systems never saw it)
        self._unpublished_solution = (None if fields or not (coupled or (self.piezoelectric and not planned))
                                      else solution)

    # --- boundary terms of the frequency response (driven_terms3d: waveguide ports) ---------------------------------

    def add_boundary_term(self, term) -> ElasticBoundaryTerm3D:
        """Attach a driven_terms3d.ElasticBoundaryTerm3D (feature apply: waveguide_port); ValueError for a duplicate
        label or a solid that cannot carry one (piezoelectric, formulation mixed, periodic axes, a prestress)."""
        if not isinstance(term, ElasticBoundaryTerm3D):
            raise ValueError(f'{self._label()}: a boundary term must be an ElasticBoundaryTerm3D, got '
                             f'{type(term).__name__}')
        refused = [text for text, flag in (
            ('piezoelectric', self.piezoelectric), ('formulation mixed', self.formulation == MIXED),
            ('periodic axes', any(self.periodic)), ('stress_stiffening', self.stress_stiffening),
            ('an electrostatic_transducer', self.electrostatic_bias is not None),
            ('geometric_nonlinearity', self.geometric_nonlinearity)) if flag]
        if refused:
            raise ValueError(f"{self._label()}: boundary term '{term.label}' is not available with "
                             f"{', '.join(refused)}")
        if any(other.label == term.label for other in self.boundary_terms):
            raise ValueError(f"{self._label()}: two boundary terms are labelled '{term.label}'")
        self.boundary_terms.append(term)
        return term

    def reset_frequency_response(self):
        """FEMSolidCommon.reset_frequency_response, then the scattering records and the boundary terms' sweep state
        (mode tracking)."""
        super().reset_frequency_response()
        self.scattering_records = []
        for term in self.boundary_terms:
            term.reset()

    def _boundary_term_inputs(self) -> ElasticTermInputs:
        """driven_terms3d.ElasticTermInputs of the last assembly (read-only views of the solver's arrays)."""
        system = self.system
        frequency = self._frequency_elements
        return ElasticTermInputs(
            mesh=self.domain.mesh, dofs=system.full, solid=self._solid, window=self._window_elements,
            stiffness=self._stiffness, loss_factor=self._loss_factors(),
            density=self._solid_density('a waveguide port'),
            frequency_dependent=None if frequency is None or not frequency.any() else frequency,
            free=system.free, pml=system.pml, key=(system.full, self._solid),
            model_check=model_check_of(self.domain))

    def _solve_boundary_terms(self, omega) -> None:
        """Every boundary term prepared at omega [rad/s], their excitation loads solved as one block on the factor of
        this frequency's column-0 solve (HarmonicSystem.solve_block), the ScatteringRecord3D appended and its warnings
        added to _driven_warnings (driven_terms3d header)."""
        if self.piezoelectric or self.formulation == MIXED or self.harmonic_coupling is not None:
            raise ValueError(f'{self._label()}: boundary terms (waveguide ports) need the elastic displacement '
                             'frequency response solved alone (no piezoelectric, formulation mixed or acoustic '
                             'coupling)')
        if self.reduced_sweep is not None:
            raise ValueError(f'{self._label()}: boundary terms need a direct sweep (a reduced model keeps no factor)')
        terms = self.boundary_terms
        inputs = self._boundary_term_inputs()
        n_vector = COMPONENTS * self.system.n_dofs
        for term in terms:
            term.prepare(inputs, omega)
            if term.matrix(omega) is not None:
                raise ValueError(f"{self._label()}: boundary term '{term.label}' returns a matrix; boundary-term "
                                 'matrices are not built in the elastic frequency response (ports have none)')
        owners, loads = [], []
        for index, term in enumerate(terms):
            for excitation in range(int(term.n_excitations)):
                load = np.asarray(term.load(omega, excitation))
                if load.shape != (n_vector,) or load.dtype != np.complex128 or not np.all(np.isfinite(load)):
                    raise ValueError(f"boundary term '{term.label}': load must be finite complex128 ({n_vector},), "
                                     f'got {load.dtype} {load.shape}')
                owners.append((index, excitation))
                loads.append(load)
        # booked (definition_ports3d): the (3 n, m) complex load block and its (3 n, m) solutions, per frequency
        solutions = (self._harmonic.solve_block(omega, np.stack(loads, axis=1)) if loads
                     else np.zeros((n_vector, 0), dtype=np.complex128))
        record = scattering_record(terms, omega, solutions, owners, model_check=model_check_of(self.domain))
        self.scattering_records.append(record)
        self._driven_warnings.extend(record.warnings)   # each text names its frequency

    def _show_frequency_response(self, solution, omega):
        """Show a response over every unknown (mixed: x = [u; p], the pressure unknowns on the operators' space)."""
        operators = self._harmonic_operators
        if operators is not None and operators.pressure is not None:
            if solution.size != operators.n_unknowns:
                raise ValueError(f'{self._label()}: a mixed solution of {solution.size} values, the system has '
                                 f'{operators.n_unknowns} unknowns')
            n_vector = COMPONENTS * self.system.n_dofs
            self._write_complex_outputs(solution, omega=omega, pressure=solution[n_vector:],
                                        space=operators.pressure)
        else:
            self._write_complex_outputs(solution, omega=omega)
        self._shows_mode, self._shows_harmonic = False, True
        self.selected_resonance = None

    # --- complex records of the frequency response (K4) ------------------------

    def add_frequency_probe_at(self, point, label='') -> HarmonicProbeRecord:
        """Record the complex displacement (u_x, u_y, u_z) [m] at (x, y, z) [m] (the nodal field evaluated in the
        containing element) at every solved frequency."""
        elements, reference = self.domain.locate(np.asarray(point, dtype=np.float64).reshape(1, 3))
        if elements[0] < 0:
            raise ValueError(f'frequency probe at {tuple(float(value) for value in point)} m lies outside the mesh')
        record = HarmonicProbeRecord(('u_x', 'u_y', 'u_z'), unit='m', label=label or 'Displacement')
        self.frequency_probes.append((record, int(elements[0]), reference[0]))
        return record

    def register_support(self, region):
        """Keep a support feature's region: its complex reaction is recorded per solved frequency."""
        self._supports.append(region)
        self._harmonic_reactions[region.name] = HarmonicProbeRecord(('F_x', 'F_y', 'F_z', REACTION_WORK), unit='N',
                                                                    label=f'Reaction of {region.name}')
        return region

    def _record_harmonic(self, frequency, displacement, residual):
        """Record the frequency probes (complex nodal displacement (n_dofs, 3) at their points) and the support
        reactions (sum of the complex A x - f (n_dofs, 3) over each support's held active dofs) with their work W = sum
        R u_held."""
        probes, supports = self._record_layout()
        for (record, _, _), (dofs, weights) in zip(self.frequency_probes, probes):
            values = weights @ displacement[dofs]   # (3,) complex: the basis at the point, 0 on inactive dofs
            record.record(frequency, {name: complex(values[component])
                                      for component, name in enumerate(record.components)})
        held_values = self.system.held_values   # full-mesh rows, as the residual
        for region, rows in zip(self._supports, supports):
            totals = [complex(residual[component_rows, component].sum())
                      for component, component_rows in enumerate(rows)]
            work = sum(complex(residual[component_rows, component] @ held_values[component_rows, component])
                       for component, component_rows in enumerate(rows))
            self._harmonic_reactions[region.name].record(frequency, {'F_x': totals[0], 'F_y': totals[1],
                                                                     'F_z': totals[2], REACTION_WORK: work})
        self._record_surface_terms(frequency, displacement)
        self._record_connectors(frequency, displacement, residual)

    def _record_layout(self):
        """([(element dofs, basis weights at the point, 0 on inactive dofs)] per frequency probe, [(held active dof
        rows per component)] per support) of the frequency-response records: kept per sweep (reset_frequency_response)
        and assembly (the record pass reads only these rows per frequency)."""
        system = self.system
        key = (system.full, self._solid)
        kept = self._record_rows
        if kept is None or any(old is not new for old, new in zip(kept[0], key)):
            probes = []
            for _, element, reference in self.frequency_probes:
                dofs = np.asarray(system.full.element_dofs[element], dtype=np.int64)
                basis = lagrange_basis_3d(system.full.order, reference[None, :])[0][0]
                probes.append((dofs, np.where(system.active[dofs], basis, 0.0)))
            supports = []
            for region in self._supports:
                selected = np.asarray(to_host(region.dof_mask), dtype=bool) & system.held & system.active[:, None]
                supports.append(tuple(np.flatnonzero(selected[:, component]) for component in range(COMPONENTS)))
            kept = self._record_rows = (key, probes, supports)
        return kept[1], kept[2]

    def _build_harmonic_operators(self) -> HarmonicOperators:
        """HarmonicOperators of the last assembly: the consistent mass of the solid elements (piezoelectric: with the
        massless potential block), the loss operator eta K (mechanical_loss_factor of the solid elements, viscoelastic
        ones included: eta multiplies their G0, K0; piezoelectric: [[eta K, 0], [0, +tan delta K_phiphi]] with the
        dielectric_loss_tangent of the potential's elements, stretched in an elastic PML shell), the system's free set
        and the viscoelastic group terms (operator None: the pencil stiffness; piezoelectric: the PiezoSystem route, no
        terms); formulation mixed:
        _mixed_operators."""
        import scipy.sparse
        if self.formulation == MIXED:
            return self._mixed_operators()
        system = self.system
        mass = system.mass(self._solid_density('a frequency response'))   # stretched in an elastic PML shell
        stiffness_loss = self._stiffness_loss()   # stretched as K in an elastic PML shell
        n_unknowns = COMPONENTS * system.n_dofs
        if not self.piezoelectric:
            terms, groups = self._viscoelastic_terms()
            terms = tuple(terms) + self._spring_frequency_terms()
            column_map = system.prolongation   # rigid connectors: free over its columns
            free = system.free if column_map is None else np.ones(column_map.shape[1], dtype=bool)
            return HarmonicOperators(None, stiffness_loss, mass, free, n_unknowns, column_map=column_map, terms=terms,
                                     groups=groups)
        self._viscoelastic_moduli()   # refreshes _frequency_elements
        if self._frequency_elements is not None and self._frequency_elements.any():
            raise ValueError(f'{self._label()}: frequency-dependent moduli (viscosity, relaxation branches) are not '
                             'available with piezoelectric on')
        carriers = self._elastic_elements   # the window (+ the elastic PML shell): the potential lives there
        tan_delta = self._loss_values(LOSS_ARRAYS[1], carriers)
        if stiffness_loss is None and not tan_delta.any():
            return HarmonicOperators(None, None, coupled_mass_3d(mass), None, n_unknowns + system.n_dofs)
        if stiffness_loss is None:
            stiffness_loss = scipy.sparse.csr_matrix(system.operator.shape)
        loss = coupled_operator_3d(system.full, stiffness_loss, np.zeros_like(self._piezo_tensor),
                                   -tan_delta[:, None, None] * self._permittivity, self._solid, carriers,
                                   **({} if system.pml is None else {'shell': ~self._window_elements,
                                                                     'stretch': system.pml.stretches}))
        return HarmonicOperators(None, loss, coupled_mass_3d(mass), None, n_unknowns + system.n_dofs)

    def _mixed_operators(self) -> HarmonicOperators:
        """HarmonicOperators of the mixed u-p frequency response (solver_common.mixed_harmonic_operators) on the full
        P2 map of the last assembly: the parameter groups of every member (viscoelastic.parameter_groups: the pressure
        zones, at most MAX_GROUPS), their unit-shear stiffness D_g (one gradient pass), the P1 pressure space and B /
        M_p,g (fem.mixed_elasticity3d), the consistent mass; no column map (u free = the system's free set). ValueError
        outside quadratic elements or with piezoelectric / a prestress (also refused by the constructor and
        validation)."""
        label = self._label
        if self.order != 2 or self.piezoelectric or self.prestressed:
            raise ValueError(f'{label()}: formulation mixed needs discretization quadratic, no piezoelectric and no '
                             'stress_stiffening / geometric_nonlinearity')
        moduli = self._viscoelastic_moduli()
        if moduli is None:
            raise ValueError(f'{label()}: formulation mixed needs the element moduli (a bug: they are required)')
        system = self.system
        mesh = self.domain.mesh
        n_elements = self.domain.n_elements
        groups = parameter_groups(moduli, self._solid, label)
        indices = group_indices(groups, n_elements)
        # booked (estimate): the unit-shear D_g CSR per group (_unit_group_stiffness), transient until embedded
        # (mixed_harmonic_operators)
        deviatoric = [matrices[0] for matrices in self._unit_group_stiffness(('shear',), indices, len(groups))]
        space = pressure_space_3d(mesh, indices, len(groups))
        coupling, pressure_masses = assemble_pressure_terms_3d(system.full, space)
        from ...fem.dissection import dof_sites, expect_order, free_rows
        operators = mixed_harmonic_operators(groups, deviatoric, coupling, pressure_masses, space,
                                             system.mass(self._solid_density('a frequency response')), system.free,
                                             np.ones(space.n_dofs, dtype=bool), None, label)
        # SuperLU's elimination order: a pressure dof lies on its mesh node, a site of its own number
        sites = np.concatenate([np.repeat(dof_sites(system.full), 3), *space.nodes])
        expect_order(system.runtime, system.full, free_rows(operators.free), site_of_dof=sites)
        return operators

    def _unit_group_stiffness(self, parts, indices, n_groups):
        """[per group [CSR per part]] of the unit-modulus stiffness ('shear': G = 1 deviatoric, 'bulk': K = 1) of each
        parameter group (indices: group per element, -1 outside), one gradient pass for every group (the viscoelastic
        group terms, the mixed D_g); an elastic PML shell (frequency response): stretched as K (the mixed formulation
        and the time integration refuse a PML)."""
        n_elements = self.domain.n_elements
        pml = self.system.pml
        # booked (estimate): the group CSRs (float64; complex128 stretched with an elastic PML, as K; full numbering
        # 3 n_u) of every (group, part), kept with the operators (mixed D_g: transient until embedded)
        return assemble_elastic_stiffness_groups_3d(
            self.system.full, [unit_modulus_matrix_3d(part, n_elements) for part in parts], indices, n_groups,
            stretch=None if pml is None else pml.stretches)

    def _harmonic_pair(self, shear, bulk, loss, members, deviatoric=False):
        """FEMSolidCommon._harmonic_moduli hook: stiffness3d.harmonic_matrix_pair_3d of the last assembly."""
        return harmonic_matrix_pair_3d(self._stiffness, shear, bulk, loss, members, deviatoric=deviatoric)

    def _write_complex_outputs(self, solution, omega=None, viscoelastic=True, pressure=None, space=None):
        """Write the real parts of a complex solution (a response, a Bloch mode) over every (coupled) dof into the
        outputs (no thermal part, no initial stress: both are static) and u_abs = |u| (nodal and at the centroids), the
        complex-correct stresses Re(C*(omega) eps(u)) (viscoelastic False: a damped mode, eta only) with the pressure
        fields, the energy densities as time averages at omega [rad/s]; electrode tables become unavailable. pressure:
        the mixed formulation's complex pressure unknowns (n_p,) on its PressureSpace3D `space` (sigma = 2 G* dev eps -
        p I, the pressure fields from p), else None."""
        if (pressure is None) != (self.formulation != MIXED) or (pressure is None) != (space is None):
            raise ValueError(f'{self._label()}: a shown mixed response needs its pressure unknowns and space (and only '
                             'the mixed formulation has them)')
        system = self.system
        n_vector = COMPONENTS * system.n_dofs
        displacement = solution[:n_vector].reshape(-1, COMPONENTS)
        system.unknown = np.ascontiguousarray(displacement.real)
        if self.piezoelectric:
            self._potential = np.ascontiguousarray(solution[n_vector:].real)
        self._write_outputs(False, complex_displacement=np.array(displacement), prestress=False, omega=omega,
                            moduli=self._harmonic_moduli(omega, viscoelastic))
        if self.piezoelectric:   # after _write_outputs (which resets it): Im phi for pressure_im
            self._potential_im = np.ascontiguousarray(solution[n_vector:].imag)
        if pressure is not None:   # after _write_outputs (which resets them)
            # booked (estimate): the shown pressure, complex128 (n_p,), host (one per snapshot solution state)
            self._pressure = np.array(pressure, dtype=np.complex128)
            self._pressure_space = space
        self._electrode_values = {}
        self._shows_complex = True

    # --- snapshot solutions (FEMSolidCommon.solution_state hooks) ----------------
    def _shown_solution(self) -> dict:
        """Host copies of what the pending outputs compute from: displacement, potential, a shown complex solution and
        the _write_outputs settings."""
        return {'unknown': np.array(self.system.unknown), 'potential': _copy_or_none(self._potential),
                'complex': _copy_or_none(self._complex_displacement), 'thermal': self._output_thermal,
                'prestress': self._output_prestress, 'omega': self._output_omega,
                'green_lagrange': self._output_green_lagrange,
                'moduli': self._output_moduli,   # read-only (C', C'') of that frequency: shared, never written
                'potential_im': _copy_or_none(self._potential_im), 'pressure': _copy_or_none(self._pressure),
                'pressure_space': self._pressure_space,   # read-only, shared (its operators may be rebuilt since)
                'process': None if self.process_steps is None else self.process_steps.shown_state()}

    def _show_solution_state(self, shown) -> None:
        """Show a _shown_solution again: its outputs pending, computed on the next read."""
        self.system.unknown = shown['unknown'].copy()
        if self.process_steps is not None:
            self.process_steps.show_state(shown['process'])
        self._potential = _copy_or_none(shown['potential'])
        self._write_outputs(shown['thermal'], complex_displacement=_copy_or_none(shown['complex']),
                            prestress=shown['prestress'], green_lagrange=shown['green_lagrange'], omega=shown['omega'],
                            moduli=shown.get('moduli'))
        self._potential_im = _copy_or_none(shown.get('potential_im'))
        self._pressure = _copy_or_none(shown.get('pressure'))
        self._pressure_space = shown.get('pressure_space')

    def _computed_outputs(self) -> dict:
        """Host copy of the complex solution the Im u fields read directly (lagrange_field), beside the computed
        outputs."""
        return {'complex': _copy_or_none(self._complex_displacement)}

    def _restore_computed_outputs(self, computed) -> None:
        """Set _computed_outputs back (None: nothing shown)."""
        self._complex_displacement = None if computed is None else _copy_or_none(computed['complex'])
        self._point_cache = {}

    # --- display fields ---------------------------------------------------------

    def field_dofs(self, name):
        """fem DofMap3D of state field or source slot `name` (the transfer contract): every one is per element (P0)."""
        if name not in (*self.output_arrays, *self.input_arrays, *MATERIAL_STATE_ARRAYS, *self.source_slots):
            raise ValueError(f"{self._label()} has no state field or source slot '{name}'")
        return self._element_map

    def lagrange_field(self, component) -> tuple:
        """(DofMap3D, host coefficients) of a renderer component: outputs on the full-mesh P1 / P2 map (0 off the
        solid), inputs and E / nu per element (P0)."""
        self._check_rate_field(component)
        if component in STRESS_MEASURES_3D:   # of the averaged nodal stress components, kept beside them
            self._ensure_outputs(STRESS_COMPONENTS_3D)
            if 'stress_xx' not in self._nodal:
                return self.system.full, np.zeros(self.system.n_dofs)
            if component not in self._nodal:
                self._nodal[component] = measure_field(component, 3, self._nodal.__getitem__)
            return self.system.full, self._nodal[component]
        if component in SAFETY_FIELDS:   # per element (P0)
            return self._element_map, shown_field(component, self._utilisation())
        if component in FATIGUE_FIELDS:
            return self._element_map, fatigue_field(self, component)
        if component == DESIGN_FIELD:
            return self._element_map, self.design_density()
        if component in MODAL_FIELDS:
            return self.system.full, modal_field(self, component)
        if (component in self.output_arrays or component in PRESSURE_FIELDS_3D   # pressure: nodal, no state() array
                or component in DYNAMIC_FIELDS_3D):   # v_* / a_* of a dynamic run: nodal, set by _publish_dynamic
            self._ensure_outputs((component,))
            values = self._nodal.get(component)
            return self.system.full, (np.zeros(self.system.n_dofs) if values is None else values)
        if component in HARMONIC_IMAG_FIELDS_3D:   # Im of a shown complex solution (0 for a real one)
            complex_displacement = self._complex_displacement
            if complex_displacement is None:
                return self.system.full, np.zeros(self.system.n_dofs)
            column = HARMONIC_IMAG_FIELDS_3D.index(component)
            return self.system.full, np.where(self.system.active, complex_displacement[:, column].imag, 0.0)
        if component in INPUT_ARRAYS_3D or component in MATERIAL_STATE_ARRAYS:
            source = self.fields if component in INPUT_ARRAYS_3D else self.domain.materials
            return self._element_map, _host(getattr(source, component))
        raise KeyError(f"{self._label()} has no field '{component}'")

    # --- structural dynamics hooks (structural_dynamics.DynamicSolid) ---------------

    def _refuse_dynamic_settings(self) -> list:
        refused = []
        if self.piezoelectric:
            refused.append('piezoelectric (the massless potential makes a saddle-point step not built here)')
        if self.pml_faces:
            refused.append('an elastic PML')
        if any(self.periodic):
            refused.append('periodic axes')
        return refused

    def _dynamic_held_index(self) -> np.ndarray:
        system = self.system
        return np.flatnonzero((system.held & system.active[:, None]).reshape(-1))

    def _dynamic_nodal(self, vector) -> np.ndarray:
        return np.where(self.system.active[:, None], np.reshape(vector, (-1, COMPONENTS)), 0.0)

    def _initial_dofs(self, elements) -> tuple:
        full = self.system.full
        ids = full.element_dofs_of(elements)
        return ids, full.dof_points()[ids]

    def _initial_vector(self, values) -> np.ndarray:
        return np.where(self.system.active[:, None], values, 0.0).reshape(-1)

    # --- outlines between bodies (solid_outlines.SolidOutlines) ---
    def _outline_stiffness(self) -> np.ndarray:
        return self._stiffness.reshape(self.domain.n_elements, -1).view()   # no copy (millions of elements)

    def _outline_expansion(self) -> np.ndarray:
        return self._expansion()

    def _potential_region(self) -> np.ndarray:
        return self._window_elements

    # --- internals ----------------------------------------------------------------

    def _assemble(self):
        """Element Voigt stiffness of the window elements (E / nu, the shear_modulus / bulk_modulus route (relaxed G0,
        K0; an unset K0 (mixed): deviatoric) or the c_IJ entries; others void; ValueError for a poisson_ratio outside
        (-1, 0.5) where youngs_modulus > 0, a c_IJ set that is not positive definite or mixed with isotropic /
        viscoelastic moduli in one element), the members of the formulation (viscoelastic.member_mask) and the
        omega-dependent ones, then the system assembly (the factor follows lazily)."""
        self._ensure_outputs()   # pending outputs read the stiffness of their solve
        self._check_connectors()
        started = time.perf_counter()
        materials = self.domain.materials
        window = self._elastic_elements
        lame_lambda, mu, moduli = self._relaxed_lame()
        names = set(materials.property_names())
        tensor = {name: np.where(window, _host(getattr(materials, name)), np.nan)
                  for name in STIFFNESS_TENSOR_ARRAYS_3D if name in names}
        self._refuse_mixed_routes(tensor, moduli, ISOTROPIC_PATTERN_3D)
        stiffness = element_stiffness_3d(lame_lambda, mu, tensor)
        check_positive_definite_3d(stiffness, self._label, model_check_of(self.domain))
        self._drop_host_inputs()   # beta and the solid-masked inputs follow the new stiffness
        self._stiffness = stiffness.matrix
        self._moduli = moduli
        if moduli is None:   # no modulus / viscoelastic array: the relaxed stiffness decides (displacement)
            self._solid = stiffness.solid
            self._frequency_elements = None
        else:
            self._solid = member_mask(moduli, window, self.formulation, self._label, stiffness.solid,
                                      validated_check(self.domain))
            self._frequency_elements = self._solid & moduli.frequency_dependent
        self._keep_present_elements()
        self._point_cache = {}                    # its point values are per solid element
        self._harmonic_operators = self._prestress = None
        self._drop_harmonic()
        self._tangent_assembler = None            # the solid / held sets or the stiffness may have changed
        self._nonlinear_start.forget_last()
        if self.pml_faces:
            self.system.pml = self._pml_shell()
        self._assembly_seconds = {'element stiffness': time.perf_counter() - started}
        # geometric nonlinearity: K at first use (a static Newton solve never reads it; pencils / piezo do)
        self.system.assemble(stiffness.matrix, self._solid,
                             defer_operator=self.geometric_nonlinearity and not self.piezoelectric)
        self._assembly_seconds.update(self.system.assembly_seconds)
        if self.piezoelectric:
            self._assemble_piezo()

    def _pml_shell(self):
        """pml3d.ElasticPMLShell3D at the target frequency for the fastest wave sqrt(max c_II / rho) of the shell's solid
        elements (the window's when the shell is void)."""
        wave_speed = ring_wave_speed(np.einsum('mii->mi', self._stiffness).max(axis=1),
                                     _host(self.domain.materials.rho), self._solid, self._window_elements, self._label)
        try:
            return elastic_pml_shell_3d(self.domain.mesh, self.pml_faces, 2.0 * math.pi * self.target_frequency,
                                        wave_speed, self.pml_reflection)
        except ValueError as exc:
            raise ValueError(f'{self._label()}: {exc}') from None

    def _assemble_piezo(self):
        """piezo.PiezoSystem of the current materials (e of the solid elements, eps_dc of every window element, with an
        elastic PML also of its shell: unstretched here, _piezo_pencil_operator stretches the pencils) on the assembled
        K_uu and the electrodes; its factor (the 'linear' runtime) follows with the first static solve, an earlier
        factor handed over for cuDSS plan reuse. ValueError for a permittivity that is not positive definite."""
        started = time.perf_counter()
        system = self.system
        materials = self.domain.materials
        window = self._elastic_elements   # the window elements (+ the elastic PML shell)
        n_elements = self.domain.n_elements
        names = set(materials.property_names())
        piezo = piezo_tensor_3d({name: np.where(self._solid, _host(getattr(materials, name)), 0.0)
                                 for name in PIEZO_TENSOR_ARRAYS_3D if name in names}, n_elements)
        permittivity = permittivity_tensor_3d({name: _host(getattr(materials, name))
                                               for name in PERMITTIVITY_TENSOR_ARRAYS_3D if name in names}, n_elements)
        check_permittivity_3d(permittivity, window, self._label)
        bloch = system.bloch
        if bloch is not None:   # a tied / held phi there would contradict its periodic image
            on_periodic = bloch.on_periodic_faces
            for electrode in self._electrodes:
                if on_periodic[np.asarray(electrode.dofs) - COMPONENTS * system.n_dofs].any():
                    raise ValueError(f"{self._label()}: electrode '{electrode.name}' touches a periodic face: electrodes "
                                     'of a Bloch cell must stay off its periodic faces')
        # system.operator with a PML is the stretched K: the real one here
        operator = coupled_operator_3d(system.full, system.static_operator, piezo, permittivity, self._solid, window)
        coupled = time.perf_counter()
        displacement_dofs, potential_dofs = block_layout(system.n_dofs)
        previous = None if self._piezo_system is None else self._piezo_system.factor
        sites = system.full.entity_ids()
        self._piezo_system = PiezoSystem(operator, self._electrodes, displacement_dofs, potential_dofs,
                                         system.held & system.active[:, None], self._label,
                                         potential_active=potential_active(system.full, window), runtime=system.runtime,
                                         previous=previous, require_ground=bloch is None or bloch.trivial,
                                         order_sites=(system.full, np.concatenate([np.repeat(sites, COMPONENTS),
                                                                                   sites]),
                                                      window), planes=self.potential_planes())
        self._piezo_tensor, self._permittivity = piezo, permittivity
        self._assembly_seconds.update({'piezo coupling, dielectric and block operator': coupled - started,
                                       'electrode reduction G^T A G': time.perf_counter() - coupled})

    def _plane_potential_dofs(self, face) -> np.ndarray:
        """PotentialMirrors hook: phi on the plane of a window face, an elastic PML shell of other axes included."""
        system = self.system
        faces = np.union1d(system.face_faces(face), np.asarray(self.domain.mesh.face_tags[face], dtype=np.int64))
        return COMPONENTS * system.n_dofs + system.full.face_dofs(faces)

    def _solve_piezo(self, load):
        """The static coupled solve (piezo.PiezoSystem): u into the system unknown, phi, reactions and electrode values
        kept."""
        system = self.system
        polarisation = self._pyroelectric_polarisation()
        potential_load = None if polarisation is None else -assemble_lagrange_gradient_load_3d(
            system.full, polarisation, elements=np.flatnonzero(polarisation.any(axis=1)))
        if system.bloch is not None:
            self._piezo_system.set_static_cell(system.static_gauge(), system.dead_load,
                                               system.bloch.at_phase_one().coupled_masters())
        solution, product = self._piezo_system.solve_static(load, system.held_values, self._piezo_counters,
                                                            potential_load)
        n_vector = COMPONENTS * system.n_dofs
        system.accept_solution(solution[:n_vector], load)
        self._potential = solution[n_vector:]
        self._piezo_reaction = (product[:n_vector] - load).reshape(-1, COMPONENTS)
        self._electrode_values = self._piezo_system.electrode_values(solution, product, static=True)

    def _pyroelectric_polarisation(self):
        """Host (n_elements, 3) P = p^S dT [C/m^2] on the window elements (0 elsewhere; cached, read-only), None without
        a pyroelectric array or where it is 0; ValueError on non-finite values."""
        def compute():
            materials = self.domain.materials
            allocated = materials.property_names()
            if not any(name in allocated for name in PYROELECTRIC_ARRAYS):
                return None
            rise = np.where(self._window_elements, self._temperature_change(), 0.0)
            polarisation = np.stack([_host(getattr(materials, name)) * rise if name in allocated
                                     else np.zeros(rise.size) for name in PYROELECTRIC_ARRAYS], axis=1)
            if not np.isfinite(polarisation).all():
                raise ValueError(f'{self._label()}: the pyroelectric polarisation p dT is not finite')
            return polarisation if polarisation.any() else None
        return self._host_input('pyroelectric', compute)

    def _expansion(self):
        """Host (n_elements, 3) alpha_xx / yy / zz [1/K] (cached, read-only)."""
        materials = self.domain.materials
        return self._host_input('expansion', lambda: np.stack([_host(getattr(materials, name))
                                                               for name in _EXPANSION_NAMES], axis=1))

    def _thermal_stress(self):
        """Host (n_elements, 6) Voigt beta_I = c_IJ alpha_J [Pa/K] (shear rows non-zero for an anisotropic c; cached,
        read-only)."""
        return self._host_input('beta', lambda: thermal_stress_3d(self._stiffness, self._expansion()))

    def _free_strain(self):
        """Host (n_elements, 3) free strain alpha dT + the coupled swelling strain (cached, read-only)."""
        def compute():
            thermal, swelling = self._expansion() * self._temperature_change()[:, None], self._swelling()
            return thermal if swelling is None else thermal + swelling[:, None]
        return self._host_input('free strain', compute)

    def _free_stress(self):
        """Host (n_elements, 6) Voigt stress C : _free_strain that would hold the free strain back: beta dT + the
        swelling part (cached, read-only)."""
        def compute():
            thermal, swelling = self._thermal_stress() * self._temperature_change()[:, None], self._swelling()
            if swelling is None:
                return thermal
            return thermal + thermal_stress_3d(self._stiffness, np.repeat(swelling[:, None], 3, axis=1))
        return self._host_input('free stress', compute)

    def _total_load(self, dead_loads=True):
        """Load vector (3 n_dofs): (dead_loads) tractions on faces beside a solid element and the applied + coupled body
        forces of the solid elements, the thermal stress load int B^T beta dT (+ swelling) and the initial-stress force
        -int B^T sigma0 dV."""
        full = self.system.full
        load = self._external_load() if dead_loads else np.zeros(COMPONENTS * full.n_dofs)
        if self.system.bloch is not None:
            self.system.dead_load = load.copy()   # what must balance (bloch3d.CellGauge)
        if self._initial_stress() is not None:
            load += self._initial_stress_force()
        load += assemble_stress_load_3d(full, np.where(self._solid[:, None], self._free_stress(), 0.0),
                                        elements=self._solid)
        self._add_opening_load(load)   # heated interface layers
        return load

    def _initial_stress_force(self):
        """Host (3 n_dofs,) -int B^T sigma0 dV of the solid elements (call with an initial stress; cached read-only with
        the host inputs: the finalize imbalance check and the static load share it)."""
        return self._host_input('initial_stress_force', lambda: initial_stress_force_3d(
            self.system.full, self._initial_stress(), elements=self._solid))

    def _external_load(self):
        """The dead-load part of _total_load (3 n_dofs): tractions on faces beside a solid element, pressures on the
        solid's surface and the applied + coupled body forces of the solid elements (no initial-stress or thermal
        term)."""
        full = self.system.full
        load = np.zeros(COMPONENTS * full.n_dofs)
        pairs = self.domain.mesh.face_elements
        tractions = list(self._tractions)
        if self._coupled_traction is not None:
            tractions.append(self._coupled_traction)
        for faces, traction in tractions:
            first, second = pairs[faces, 0], pairs[faces, 1]
            beside_solid = self._solid[first] | ((second >= 0) & self._solid[np.maximum(second, 0)])
            load += assemble_face_traction_3d(full, faces[beside_solid], traction)
        for faces, pressure in self._pressures:
            load += assemble_face_pressure_3d(full, *self._exposed_faces(faces), pressure)
        coupled = np.stack([_host(getattr(self.fields, name)) for name in ('body_force_x', 'body_force_y',
                                                                            'body_force_z')], axis=1)
        body = np.where(self._solid[:, None], self._body_force + coupled, 0.0)
        body = self._designed_body_force(body)
        load += assemble_body_load_3d(full, tuple(body[:, component] for component in range(COMPONENTS)),
                                      elements=self._solid)
        if self.inertial_loads is not None:   # acceleration_load, centrifugal_load
            load += self.inertial_loads.vector()
        for connector in self.system.connectors:   # force and moment on its reference point
            connector.add_load(load)
        return load

    def _point_outputs(self, elements, strains, thermal, field=None, prestress=False, material=None,
                       imaginary_strains=None, pressure=None, imaginary_field=None):
        """{output: (m, q)} strain / stress values at points of mesh elements from Voigt strains (m, q, 6): T = c S -
        c (alpha dT + swelling) (thermal False: no free strain, a mode shape) - e^T E with the electric field (m, q, 3)
        at the points (None: no potential) + the initial stress sigma0 (prestress: a static solve); pressure = -tr(T) /
        3. material (C', C'')
        (n_elements, 6, 6) of a shown complex solution (_harmonic_moduli; thermal and prestress False): Re T* = C' S_r -
        C'' S_i - e^T E_r (- Re p I with the mixed pressure unknowns p (m, q) complex), pressure / pressure_im = -tr(T*)
        / 3 (imaginary_strains / imaginary_field the Im parts, None = 0); material None with imaginary parts (a shown
        complex solution of a real C: a piezoelectric response with dielectric loss only, a resistive electrode):
        Im T = C S_i - e^T E_i. pressure_im is 0 without imaginary parts."""
        free_strain = self._free_strain()[elements] if thermal else np.zeros((len(elements), 3))
        free_stress = self._free_stress()[elements] if thermal else np.zeros((len(elements), 6))
        normal = [strains[..., axis] for axis in range(3)]
        imaginary_voigt = None
        complex_parts = imaginary_strains is not None or imaginary_field is not None or pressure is not None
        if (material is not None or complex_parts) and (thermal or prestress):
            raise ValueError(f'{self._label()}: complex outputs take no thermal part or initial stress')
        if material is None:
            stiffness = self._stiffness[elements]
            voigt = stress_3d(stiffness, strains)
            if complex_parts:   # lossless C: Im T = C S_i (- e^T E_i below)
                imaginary_voigt = (np.zeros_like(voigt) if imaginary_strains is None
                                   else stress_3d(stiffness, imaginary_strains))
        else:
            storage, loss = (part[elements] for part in material)
            voigt = stress_3d(storage, strains)
            imaginary_voigt = stress_3d(loss, strains)
            if imaginary_strains is not None:
                voigt = voigt - stress_3d(loss, imaginary_strains)
                imaginary_voigt = imaginary_voigt + stress_3d(storage, imaginary_strains)
        if imaginary_field is not None:
            imaginary_voigt = imaginary_voigt - np.einsum('mkJ,mqk->mqJ', self._piezo_tensor[elements],
                                                          imaginary_field)
        if pressure is not None:
            voigt[..., :3] -= pressure.real[..., None]
            imaginary_voigt[..., :3] -= pressure.imag[..., None]
        if field is not None:
            voigt = voigt - np.einsum('mkJ,mqk->mqJ', self._piezo_tensor[elements], field)
        initial = self._initial_stress() if prestress else None
        if initial is not None:
            voigt = voigt + initial[elements][:, None, :]
        stresses = [voigt[..., row] - free_stress[:, row:row + 1] for row in range(6)]
        shear_yz, shear_xz, shear_xy = stresses[3:]
        von_mises = np.sqrt(0.5 * ((stresses[0] - stresses[1]) ** 2 + (stresses[1] - stresses[2]) ** 2
                                   + (stresses[2] - stresses[0]) ** 2)
                            + 3.0 * (shear_xy ** 2 + shear_xz ** 2 + shear_yz ** 2))
        outputs = {}
        for axis, letter in enumerate('xyz'):
            outputs[f'strain_{letter}{letter}'] = normal[axis]
            outputs[f'elastic_strain_{letter}{letter}'] = normal[axis] - free_strain[:, axis:axis + 1]
            outputs[f'stress_{letter}{letter}'] = stresses[axis]
        outputs.update({'strain_xy': 0.5 * strains[..., 5], 'strain_xz': 0.5 * strains[..., 4],
                        'strain_yz': 0.5 * strains[..., 3], 'stress_xy': shear_xy, 'stress_xz': shear_xz,
                        'stress_yz': shear_yz, 'von_mises': von_mises,
                        'pressure': -(stresses[0] + stresses[1] + stresses[2]) / 3.0,
                        'pressure_im': (np.zeros_like(stresses[0]) if imaginary_voigt is None
                                        else -(imaginary_voigt[..., 0] + imaginary_voigt[..., 1]
                                               + imaginary_voigt[..., 2]) / 3.0)})
        return outputs

    def _element_stresses(self) -> StressSamples:
        """stress_samples: the element's own stresses at its dof points (not averaged)."""
        solid = np.flatnonzero(self._solid)
        local_points, full = local_dof_points_3d(self.order), self.system.full
        values = self._point_outputs(solid, self._point_values(local_points)[1], self._output_thermal,
                                     self._electric_field(solid, local_points), self._output_prestress,
                                     **self._complex_output_parts(solid, local_points))
        self._release_point_values('mechanical')

        def position(index):
            row, column = np.unravel_index(index, values['stress_xx'].shape)
            return full.dof_points()[full.element_dofs[solid[row], column]]
        return StressSamples(tuple(values[name] for name in STRESS_COMPONENTS_3D), solid, position,
                             int(self.domain.n_elements))

    def _write_outputs(self, thermal=True, complex_displacement=None, prestress=None, green_lagrange=False,
                       omega=None, moduli=None):
        """Mark the outputs of system.unknown / _potential pending (thermal False: no -beta dT, a mode shape;
        complex_displacement: u_abs = |u| of a complex solution; prestress None = thermal: the stress includes sigma0;
        green_lagrange: Green-Lagrange strains, a nonlinear static solve; omega [rad/s]: energy densities as time
        averages of a mode / response, None static; moduli: the (C', C'') pair of a complex solution's complex-correct
        stresses, None = C); each _OUTPUT_GROUPS group is computed on its first read (_ensure_outputs)."""
        self._output_moduli = moduli
        self._potential_im = self._pressure = self._pressure_space = None   # a shown complex solution sets them after
        self._nodal = {}
        self._output_thermal = thermal
        self._output_prestress = thermal if prestress is None else prestress
        self._output_green_lagrange = bool(green_lagrange)
        self._output_omega = None if omega is None else float(omega)
        self._complex_displacement = complex_displacement
        self._pending_outputs = set(_OUTPUT_GROUPS)
        self._points_current, self._kept_samples = True, None
        self._point_cache = {}

    def _write_element_field(self, name, elements, values):
        """The per-element state array `name`: values on `elements`, 0 elsewhere."""
        full_values = np.zeros(self.domain.n_elements)
        full_values[elements] = values
        xp = self.domain.xp
        xp.copyto(getattr(self.fields, name), xp.asarray(full_values, dtype=DTYPE))

    def _write_primary_outputs(self):
        """Displacement and u_abs (nodal exact, 0 off the solid; centroids of the solid elements) and the potential
        (nodal exact; centroids of the window elements)."""
        system = self.system
        displacement = system.unknown
        solid = np.flatnonzero(self._solid)
        nodal = self._nodal
        for component, name in enumerate(('u_x', 'u_y', 'u_z')):
            nodal[name] = np.where(system.active, displacement[:, component], 0.0)
        def centroid_displacement(field):   # (m, 3) at the solid centroids: basis weights only, no element geometry
            field = np.asarray(field, dtype=np.float64)
            return np.stack([centroid_values_3d(system.full, field[:, component], solid)
                             for component in range(COMPONENTS)], axis=1)
        centre = centroid_displacement(displacement)
        centre_values = {name: centre[:, component] for component, name in enumerate(('u_x', 'u_y', 'u_z'))}
        complex_displacement = self._complex_displacement
        if complex_displacement is None:
            nodal['u_abs'] = np.sqrt(nodal['u_x'] ** 2 + nodal['u_y'] ** 2 + nodal['u_z'] ** 2)
            centre_values['u_abs'] = np.sqrt(np.sum(centre ** 2, axis=-1))
        else:
            nodal['u_abs'] = np.where(system.active, np.sqrt(np.sum(np.abs(complex_displacement) ** 2, axis=1)), 0.0)
            centre_imag = centroid_displacement(complex_displacement.imag)
            centre_values['u_abs'] = np.sqrt(np.sum(centre ** 2 + centre_imag ** 2, axis=-1))
        for name, values in centre_values.items():
            self._write_element_field(name, solid, values)
        if self._potential is not None:
            nodal['electric_potential'] = self._potential.copy()
            window = np.flatnonzero(self._window_elements)
            self._write_element_field('electric_potential', window,
                                      centroid_values_3d(system.full, self._potential, window))

    def _write_mechanical_outputs(self):
        """Strain / stress / von Mises: nodal values averaged from the element values at the dof points over the solid
        elements (0 off the solid) and the centroid values of the solid elements."""
        full = self.system.full
        solid = np.flatnonzero(self._solid)
        thermal = self._output_thermal
        local_points = local_dof_points_3d(self.order)
        prestress = self._output_prestress
        local = self._point_outputs(solid, self._point_values(local_points)[1], thermal,
                                    self._electric_field(solid, local_points), prestress,
                                    **self._complex_output_parts(solid, local_points))
        self._keep_own_values(local, solid)
        names = list(local)
        averaged = nodal_average_3d(full, np.stack([local[name] for name in names], axis=-1), elements=solid)
        self._nodal.update({name: averaged[:, column] for column, name in enumerate(names)})
        if self._pressure is not None:   # mixed: the P1 pressure unknowns themselves (groups at a node averaged)
            # booked (estimate): a complex128 (n_dofs,) temporary, then the two float64 nodal fields (replacing the
            # averaged ones), host; pressure_at_3d's (m, q) complex128 per output pass is transient
            nodal = nodal_pressure_3d(full, self._pressure_space, self._pressure)
            self._nodal['pressure'], self._nodal['pressure_im'] = nodal.real.copy(), nodal.imag.copy()
        centre = self._point_outputs(solid, self._point_values(CENTROID_3D)[1], thermal,
                                     self._electric_field(solid, CENTROID_3D), prestress,
                                     **self._complex_output_parts(solid, CENTROID_3D))
        for name in names:
            if name not in PRESSURE_FIELDS_3D:   # nodal only (no state() array)
                self._write_element_field(name, solid, centre[name][:, 0])
        self._release_point_values('mechanical')

    def _complex_output_parts(self, solid, reference_points) -> dict:
        """_point_outputs keywords of a shown complex solution: with a (C', C'') pair material and the mixed pressure
        unknowns; the imaginary strains (shared _point_values) and Im E of a piezoelectric potential whenever they exist
        (also without a pair: pressure_im = -tr(C S_i - e^T E_i) / 3, as the 2D solid); {} for a real solution."""
        parts = {}
        if self._output_moduli is not None:
            parts.update(material=self._output_moduli, pressure=self._pressure_points(solid, reference_points))
        if self._complex_displacement is not None:
            parts['imaginary_strains'] = self._point_values(reference_points, imaginary=True)[1]
        if self._potential_im is not None:
            parts['imaginary_field'] = -element_gradients_3d(self.system.full, self._potential_im, reference_points,
                                                             elements=solid)[1]
        return parts

    def _pressure_points(self, solid, reference_points):
        """Complex (m, q) pressure unknowns of a shown mixed response at reference points of the solid elements `solid`
        (sorted mesh indices; fem.mixed_elasticity3d.pressure_at_3d), None in the displacement formulation."""
        if self._pressure is None:
            return None
        return pressure_at_3d(self._pressure_space, self._pressure, solid, reference_points)

    def _point_values(self, reference_points, imaginary=False):
        """Read-only (values (m, q, 3), Voigt strains (m, q, 6)) of the shown solution (imaginary: the imaginary part of
        a complex one) at reference points of the solid elements (Green-Lagrange after a nonlinear static solve, else
        linear); one evaluation per solution, part and point set, shared by the output groups."""
        key = (bool(imaginary), np.asarray(reference_points, dtype=np.float64).tobytes())
        found = self._point_cache.get(key)
        if found is None:
            displacement = (np.ascontiguousarray(self._complex_displacement.imag) if imaginary
                            else self.system.unknown)
            found = element_strains_3d(self.system.full, displacement, reference_points,
                                       elements=np.flatnonzero(self._solid),
                                       green_lagrange=self._output_green_lagrange and not imaginary)
            if self.process_steps is not None and self._output_thermal and not imaginary:   # a static state
                found = found[0], self.process_steps.strain_since_birth(found[1], reference_points)
            for array in found:
                array.flags.writeable = False
            self._point_cache[key] = found
        return found

    def _release_point_values(self, group):
        """Drop the shared _point_values once no other pending output group (besides `group`, being written) reads
        them (electric only with a potential)."""
        readers = self._pending_outputs - {'primary', group}
        if self._potential is None:
            readers.discard('electric')
        if not readers:
            self._point_cache = {}

    def _energy_values(self, elements, reference_points):
        """(strain, kinetic) energy densities (m, q) [J/m^3] at reference points of the solid elements (elements =
        np.flatnonzero(_solid)): static 1/2 eps_el : C eps_el and 0 (eps_el = eps - free strain, Green-Lagrange after a
        nonlinear solve); a mode / response at omega the time averages 1/4 (eps_r : C eps_r + eps_i : C eps_i) and
        1/4 rho omega^2 |u|^2 (u = u_r + j u_i); with a (C', C'') pair the storage C' (C itself without
        frequency-dependent moduli; mixed: the deviatoric C' and - 1/4 Re(p conj(tr eps)) of the pressure unknowns p,
        the volumetric storage part Re(K*) |tr eps|^2 / 4 of a compressible group)."""
        stiffness = (self._stiffness if self._output_moduli is None else self._output_moduli[0])[elements]
        values, strains = self._point_values(reference_points)
        if self._output_thermal:
            strains = strains.copy()
            strains[..., :3] -= self._free_strain()[elements][:, None, :]
        omega = self._output_omega
        factor = 0.5 if omega is None else 0.25
        strain_energy = factor * np.einsum('mqi,mij,mqj->mq', strains, stiffness, strains)
        if omega is None:
            return strain_energy, np.zeros_like(strain_energy)
        squared = np.sum(values ** 2, axis=-1)
        imaginary_strains = None
        if self._complex_displacement is not None:
            imaginary, imaginary_strains = self._point_values(reference_points, imaginary=True)
            strain_energy = strain_energy + 0.25 * np.einsum('mqi,mij,mqj->mq', imaginary_strains, stiffness,
                                                             imaginary_strains)
            squared = squared + np.sum(imaginary ** 2, axis=-1)
        pressure = self._pressure_points(elements, reference_points)
        if pressure is not None:   # mixed: - 1/4 Re(p conj(tr eps)) (= Re(K*) |tr eps|^2 / 4 where p = -K* tr eps)
            work = pressure.real * np.sum(strains[..., :3], axis=-1)
            if imaginary_strains is not None:
                work = work + pressure.imag * np.sum(imaginary_strains[..., :3], axis=-1)
            strain_energy = strain_energy - 0.25 * work
        density = self._host_input('density', lambda: _host(self.domain.materials.rho))[elements]
        return strain_energy, 0.25 * omega * omega * density[:, None] * squared

    def _write_energy_outputs(self):
        """Strain / kinetic energy densities: nodal values averaged from the element values at the dof points over the
        solid elements (0 off the solid) and the centroid values of the solid elements."""
        solid = np.flatnonzero(self._solid)
        local = self._energy_values(solid, local_dof_points_3d(self.order))
        self._keep_own_values(dict(zip(ENERGY_OUTPUT_ARRAYS_3D, local)), solid)
        averaged = nodal_average_3d(self.system.full, np.stack(local, axis=-1), elements=solid)
        centre = self._energy_values(solid, CENTROID_3D)
        for column, name in enumerate(ENERGY_OUTPUT_ARRAYS_3D):
            self._nodal[name] = averaged[:, column]
            self._write_element_field(name, solid, centre[column][:, 0])
        self._release_point_values('energy')

    def _electric_field(self, elements, reference_points):
        """E = -grad phi (m, q, 3) [V/m] of the last static solve at reference points of mesh elements; None without
        one."""
        if self._potential is None:
            return None
        return -element_gradients_3d(self.system.full, self._potential, reference_points, elements=elements)[1]

    def _electric_values(self, reference_points):
        """(window elements, {electric output: (m, q)}) at reference points of the window elements: phi, E = -grad phi
        and D = eps0 eps E + e S (S of the solid elements), + P = p^S dT for a static solution."""
        system = self.system
        full = system.full
        window = np.flatnonzero(self._window_elements)
        potential, gradients = element_gradients_3d(full, self._potential, reference_points, elements=window)
        field = -gradients
        flux = EPS0 * np.einsum('mij,mqj->mqi', self._permittivity[window], field)
        solid_rows = self._solid[window]
        if solid_rows.any():   # the solid window elements' rows of the shared _point_values (over every solid element)
            strains = self._point_values(reference_points)[1][np.searchsorted(np.flatnonzero(self._solid),
                                                                              window[solid_rows])]
            flux[solid_rows] += np.einsum('miJ,mqJ->mqi', self._piezo_tensor[window[solid_rows]], strains)
        polarisation = self._pyroelectric_polarisation() if self._output_thermal else None
        if polarisation is not None:
            flux += polarisation[window][:, None, :]
        values = {'electric_potential': potential}
        for axis, letter in enumerate('xyz'):
            values[f'electric_field_{letter}'] = field[..., axis]
            values[f'electric_displacement_{letter}'] = flux[..., axis]
        return window, values

    def _write_electric_outputs(self):
        """E / D (piezoelectric only): nodal values averaged over the window elements at each dof and the centroid
        values of the window elements (0 off the window)."""
        if self._potential is None:
            if self.piezoelectric:   # no potential solved: the fields read 0
                window = np.flatnonzero(self._window_elements)
                self._keep_own_values(dict.fromkeys(_ELECTRIC_POINT_OUTPUTS, np.zeros(
                    (len(window), self.system.full.element_dofs.shape[1]))), window)
            return
        window, local = self._electric_values(local_dof_points_3d(self.order))
        self._keep_own_values({name: local[name] for name in _ELECTRIC_POINT_OUTPUTS}, window)
        averaged = nodal_average_3d(self.system.full, np.stack([local[name] for name in _ELECTRIC_POINT_OUTPUTS],
                                                               axis=-1), elements=window)
        self._nodal.update({name: averaged[:, column] for column, name in enumerate(_ELECTRIC_POINT_OUTPUTS)})
        _, centre = self._electric_values(CENTROID_3D)
        for name in _ELECTRIC_POINT_OUTPUTS:
            self._write_element_field(name, window, centre[name][:, 0])
        self._release_point_values('electric')

    def _record_probes(self, t, replace_same_time):
        record_fatigue(self, t)
        record_reactions(self, t)
        self._record_crack_fronts(t, replace_same_time)
        names = {probe.field_component for probe, _, _ in self.probes}
        measured = names.intersection(STRESS_MEASURES_3D)
        self._ensure_outputs(names.union(STRESS_COMPONENTS_3D) if measured else names)
        for number, (probe, element, reference) in enumerate(self.probes):
            sided = self.probe_side_value(probe.field_component, number, element, reference)
            if sided is not None:   # on an outline between bodies
                probe.record_value(np.float32(sided), t, replace_same_time)
                continue
            if probe.field_component in measured:   # the measure at the element's nodes, interpolated as the field is
                nodes = np.asarray(self.system.full.element_dofs_of(np.array([element]))).ravel()
                values = np.zeros(self.system.n_dofs)
                if 'stress_xx' in self._nodal:
                    values[nodes] = solid_measure(probe.field_component,
                                                  *(self._nodal[name][nodes] for name in STRESS_COMPONENTS_3D))
            else:
                values = self._nodal.get(probe.field_component)
            located, void = (np.array([element]), reference[None, :]), self.outline_void(probe.field_component)
            if void is not None:
                located = beside_walls(self.domain.mesh, *located, void)
            value = 0.0 if values is None else float(evaluate_lagrange_3d(
                self.system.full, values, *located, gradients=False, own=self.own_values(probe.field_component))[0][0])
            probe.record_value(np.float32(value), t, replace_same_time)
