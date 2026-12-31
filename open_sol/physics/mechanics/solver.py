"""Static 2D solid mechanics: planar per unit z length (plane strain, plane stress or generalized plane strain) or
axisymmetric (r, z) whole rings; small strain, isotropic or anisotropic (c_ij, stiffness.py) linear elastic cells,
thermal strain from the temperature-rise slot, supports, tractions and body forces; one ElasticSystem solve per change;
vibration modes for the eigenfrequency study (modal.solve_modes on the host, or 2.5D guided modes at k_z); the driven
harmonic response of the frequency_response study (host SuperLU, real without a loss, on a HarmonicSystem kept per
harmonic operators; with physics drives, brillouin_scattering, also its functionals and drive columns); piezoelectric
(setting): nodal potential and electrodes, host coupled solves (piezo.PiezoSystem)."""
import math
from types import SimpleNamespace

import numpy as np
from ...core.backend import to_host

from ...core.constants import DTYPE, FACES
from ...core.fv_diffusion import edge_extension_views
from ...core.model_check import model_check_of
from ...core.monitors import FieldProbe
from ...core.power_balance import DrivenPowerRecords
from ...core.solver_base import ResultNotSolved
from ...fem.dofs import bloch_prolongation
from ...fem.reduced_outputs import field_policy, wants_fields
from ...solvers.arpack_shift_invert import ArpackShiftInvertSolver
from .fields import ELECTRIC_OUTPUT_ARRAYS, INPUT_ARRAYS, OUTPUT_ARRAYS, SOURCE_SLOTS, MechanicsFields2D
from .bath import tensor_mode_weights, tensor_resonance_quality
from .guided_modes import (GUIDED_COMPONENTS, check_antiplane_supports, guided_free_dofs, guided_operators,
                           with_group_velocities)
from .brillouin_drive import BrillouinDrive, CellDriveInputs
from .frequency_response import FrequencyPoint, HarmonicSystem, add_driven_powers, new_power_balance
from .materials import (DENSITY_SCHEMA, ELECTROMECHANICAL_ARRAYS, LOSS_ARRAYS, MECHANICAL_SCHEMA, PERMITTIVITY_ARRAYS,
                        PIEZO_ARRAYS, PIEZO_DEFAULTS, PIEZO_OUT_OF_PLANE_ARRAYS, PYROELECTRIC_ARRAYS,
                        SHEAR_PHOTOELASTIC_SCHEMA,
                        STIFFNESS_TENSOR_ARRAYS, VISCOELASTIC_PROPERTY_NAMES)
from .bloch2d import tensor_bloch_cell
from .modal import ModalPencil, MultiShiftModes
from .piezo import (DISPLACEMENT_COMPONENTS, ELECTRODE_CONNECTIONS, PIEZO_COMPONENTS, Electrode, PiezoSystem,
                    coupled_mass, coupled_operator, interleaved_layout, node_potential_dofs, polarisation_load)
from .piezo_mirror import PotentialMirrors
from .renderer import SolidRenderer
from .safety import tensor_samples
from .solver_common import SolidMechanicsBase
from .stiffness import (check_plane_stiffness, element_stiffness, elastic_stress, operator_coefficients,
                        plane_stress_strain, thermal_coefficients)
from .stress_measures import STRESS_COMPONENTS_2D, STRESS_MEASURES_2D, refuse_missing_shear
from .system import (FACE_NODES, ElasticPattern, ElasticSystem, axisymmetric_mass_stencil, gauss_stiffness_stencil,
                     mass_stencil, stiffness_stencil)
from .generalized_plane_strain import BENDING_TERMS, solve_strain_terms, terms_about_origin, unit_strain_solves
from .viscoelastic import element_moduli

# out_of_plane conditions of a planar solid: eps_zz = 0, sigma_zz = 0, or eps_zz = e0 + e1 x + e2 y set by the net
# axial force and the two bending moments (generalized plane strain)
PLANE_STRAIN, PLANE_STRESS, GENERALIZED_PLANE_STRAIN = 'plane_strain', 'plane_stress', 'generalized_plane_strain'
OUT_OF_PLANE_CONDITIONS = (PLANE_STRAIN, PLANE_STRESS, GENERALIZED_PLANE_STRAIN)
GEOMETRIES = ('planar', 'axisymmetric')


class PhysicsDriveHooks:
    """The physics-drive wrappers (solver_hooks.PhysicsDriveSolver: brillouin_scattering) both solid solvers share
    (SolidMechanicsPhysics, solver_fem.SolidMechanicsFEMPhysics); the rules are the module functions at the end of this
    file. The solver sets physics_drives = [], _column_solves = 0 (the extra columns solved so far), _drive_columns =
    None (bound: (dof-map key, unknown count, ((drive, first column, count), ...), W) of bind_physics_drives),
    _harmonic_load (its kept harmonic load, None = rebuilt by the next solve) and _harmonic ((key, kept
    frequency_response.HarmonicSystem) of the driven solves, or None), and gives _label(), _drive_target(),
    _drive_inputs(*arguments) and _drive_load_counts()."""

    def add_physics_drive(self, drive) -> None:
        """Add the BrillouinDrive of a brillouin_scattering feature (its apply, in every study): inert until the
        frequency_response study binds it (bind_physics_drives); bound, its columns are the solid's only load and
        every column is read out per frequency."""
        self.physics_drives.append(checked_physics_drive(drive, self._label()))
        self._drive_columns = None
        self._harmonic_load = None

    def bind_physics_drives(self, physics_by_name, progress=None) -> list:
        """PhysicsDriveSolver hook (frequency_response, after the background stage and the static states): the solver's
        refusals, assembly and harmonic operators (_drive_target), the load refusal, then each drive's bind on the
        solver's _drive_inputs against the solved physics (progress(done, total) per scan position; a cancel keeps the
        previous state); keeps the columns W (k, n_unknowns) complex read-only (mixed: 0 on the pressure rows) as the
        load (column 1) and the HarmonicSystem functionals -> [(log level, text)]. ValueError for a formulation the
        drives do not model (_drive_target) or beside another load (tractions, body forces, a prescribed displacement
        != 0: the FDT readout takes the drive as the only load)."""
        if not self.physics_drives:
            return []
        key, n_unknowns, arguments = self._drive_target()
        self._refuse_drive_loads()
        bound, weights, messages = bind_drive_columns(self.physics_drives, self._drive_inputs(*arguments),
                                                      physics_by_name, progress, n_unknowns, self._label())
        self._drive_columns = (key, n_unknowns, bound, weights)
        self._harmonic_load = None
        return messages

    def _refuse_drive_loads(self) -> None:
        """ValueError when a dead load (tractions, applied or coupled body forces) or a non-zero held value sits beside
        the physics drives (counted by _drive_load_counts)."""
        refuse_drive_loads(self._label(), *self._drive_load_counts())

    def _drive_load(self, key, n_unknowns) -> np.ndarray:
        """The first bound drive column (the harmonic load, read-only) for the current dof-map key and unknown count;
        ValueError unbound, after a re-assembly that changed them since bind, or with a dead load set since."""
        label = self._label()
        bound = self._drive_columns
        if bound is None:
            raise ValueError(f'{label}: its physics drives (brillouin_scattering) are not bound: the '
                             'frequency_response study binds them after its background stage (another study has no '
                             'drive)')
        if bound[0] is not key or bound[1] != n_unknowns:
            raise ValueError(f'{label}: the solid was re-assembled with another dof map since its physics drives were '
                             'bound (a material change of the solid set during the sweep?): bind them again')
        self._refuse_drive_loads()
        return bound[3][0]

    def _record_drives(self, frequency, omega) -> None:
        """Readouts w_s^H u_s of every bound column at omega [rad/s] after the main solve of the kept HarmonicSystem:
        the first from its functionals, the others by solve_columns on its factor (direct sweeps only); each drive
        records its slice; the extra columns count in _column_solves."""
        _, _, bound, weights = self._drive_columns
        self._column_solves += record_drive_columns(self._harmonic[1], bound, weights, frequency, omega, self._label())

    def _add_drive_counters(self, counters) -> dict:
        """counters plus column_solves (the extra physics-drive columns solved on the frequency factors) once any."""
        if self._column_solves:
            counters['column_solves'] = self._column_solves
        return counters


class SolidMechanicsPhysics(PotentialMirrors, DrivenPowerRecords, PhysicsDriveHooks, MultiShiftModes,
                            SolidMechanicsBase):
    """2D static elasticity on the physical window (Q1 elements on the cells, displacement on the cell corners,
    block-Jacobi PCG; piezoelectric: + nodal phi, host SuperLU): planar plane strain / stress / generalized plane strain
    or axisymmetric (r, z); outputs at the cell centres, 0 in void cells (phi / E on every window cell), edge-extended
    into the PML. Arrays on the domain's backend (gpu or cpu)."""

    material_schema = {**MECHANICAL_SCHEMA, **DENSITY_SCHEMA, **SHEAR_PHOTOELASTIC_SCHEMA}
    output_arrays = OUTPUT_ARRAYS
    input_arrays = INPUT_ARRAYS
    source_slots = SOURCE_SLOTS

    def __init__(self, domain, tol: float = 1e-8, max_iter: int = 10000, precision: str = 'float64',
                 compute_residual: bool = False, linear_solver=None, target_frequency: float = 0.0,
                 eigen_solver=None, axial_wavenumber=None, guided_by_study=False, piezoelectric: bool = False,
                 geometry: str = 'planar', out_of_plane: str = PLANE_STRAIN, axial_force: float = 0.0,
                 thickness=None, bending: str = 'xy', bending_moment_x: float = 0.0, bending_moment_y: float = 0.0,
                 periodic=(False, False), bloch_k=(0.0, 0.0), optomechanics_study: bool = True):
        if geometry not in GEOMETRIES:
            raise ValueError(f"geometry must be one of {', '.join(GEOMETRIES)}, got {geometry!r}")
        if out_of_plane not in OUT_OF_PLANE_CONDITIONS:
            raise ValueError(f"out_of_plane must be one of {', '.join(OUT_OF_PLANE_CONDITIONS)}, got {out_of_plane!r}")
        if bending not in BENDING_TERMS:
            raise ValueError(f"bending must be one of {', '.join(BENDING_TERMS)}, got {bending!r}")
        # (r, z) body of revolution about the x_lo window edge; the out-of-plane condition is the hoop strain u_r / r
        self._axisymmetric = geometry == 'axisymmetric'
        self.out_of_plane = PLANE_STRAIN if self._axisymmetric else out_of_plane
        self.axial_force = float(axial_force)   # [N] net F_z on the drawn cross-section (generalized plane strain)
        # generalized plane strain: free eps_zz terms (0 uniform, 1 x, 2 y) and the moments [N m] about the drawing
        # origin, M_x = integral y sigma_zz dA, M_y = -integral x sigma_zz dA
        self.bending_terms = BENDING_TERMS[bending]
        self.bending_moments = (float(bending_moment_x), float(bending_moment_y))
        # [m] out-of-plane thickness of a planar solid (the industry-standard d): reactions in N; None = per m of
        # depth (N/m)
        if thickness is not None and not (math.isfinite(float(thickness)) and float(thickness) > 0.0):
            raise ValueError(f'thickness must be None or a finite value > 0 [m], got {thickness!r}')
        self.thickness = None if thickness is None or self._axisymmetric else float(thickness)
        if (self._axisymmetric or self.out_of_plane != PLANE_STRAIN) and (
                piezoelectric or axial_wavenumber is not None or guided_by_study):
            raise ValueError('piezoelectric and guided (2.5D) modes need planar plane strain (geometry planar, '
                             'out_of_plane plane_strain)')
        system = ElasticSystem(precision, float(tol), int(max_iter), label=lambda: f"solid mechanics '{self.name}'",
                               compute_residual=compute_residual, linear_solver=linear_solver,
                               backend=domain.backend.name)
        system.axisymmetric = self._axisymmetric
        self.target_frequency = float(target_frequency)   # [Hz] eigenfrequency study target (0 = the lowest modes)
        # nodal potential + electrodes, static and modal solves of the coupled operator on the host (piezo.py)
        self.piezoelectric = bool(piezoelectric)
        if self.piezoelectric and (axial_wavenumber is not None or guided_by_study):
            raise ValueError('a piezoelectric solid_mechanics has no guided (2.5D) modes: leave axial_wavenumber unset')
        self._piezo_counters = {'piezo_factorizations': 0, 'piezo_solves': 0, 'piezo_factor_host_bytes': 0,
                                'piezo_harmonic_factorizations': 0}
        # frequency_response study: complex host factorisations outside any solver role (piezoelectric: piezo_*)
        self._harmonic_counters = {'harmonic_factorizations': 0, 'harmonic_factor_host_bytes': 0}
        self.frequency_points = []   # frequency_response.FrequencyPoint per solved frequency, in solve order
        self._reduced_harmonic = None   # elastic frequency_response.HarmonicSystem of plan_frequency_response, or None
        self._harmonic = None           # set again by prepare; here for a materials_changed before it
        self.reduced_sweep = None       # info of plan_frequency_response
        self._field_policy = None       # fem.reduced_outputs field policy of that plan
        self._unpublished_frequency = None   # [Hz] solved without showing its fields (field policy)
        self._unpublished_solution = None    # direct solution at _unpublished_frequency (None: re-solve the reduced model)
        # physics drives (brillouin_drive.BrillouinDrive of brillouin_scattering features, added in every study; only
        # the frequency_response study binds them: bind_physics_drives) and the extra drive columns solved so far
        self.physics_drives = []
        self._column_solves = 0
        # [rad/m] k_z of the guided (2.5D) vibration modes; None = plane-strain modes (and every static solve), or not
        # set yet when guided_by_study (backward Brillouin: the optomechanics study sets 2 Re beta before the solve)
        if axial_wavenumber is not None and not (math.isfinite(float(axial_wavenumber)) and axial_wavenumber >= 0.0):
            raise ValueError(f'axial_wavenumber must be None or a finite k_z >= 0 [rad/m], got {axial_wavenumber!r}')
        self.axial_wavenumber = None if axial_wavenumber is None else float(axial_wavenumber)
        self._guided = axial_wavenumber is not None or bool(guided_by_study)
        self._owns_eigen_solver = eigen_solver is None   # scripts: a private runtime, reported in work_counters
        self.eigen_solver = ArpackShiftInvertSolver() if eigen_solver is None else eigen_solver
        self.eigen_solve = None          # modal.ModalSolve of the last solve_eigenfrequencies
        self.modal_mass = None           # host scipy CSR consistent mass [kg/m] of that solve (all dofs)
        self.selected_resonance = None   # 1-based mode shown in the outputs, None = the static solve
        self.optomechanical_couplings = []   # optomechanics.OptomechanicalCoupling of the features (optomechanics study)
        # False: the study the solid runs in never evaluates those couplings (a study outside OPTOMECHANICAL_STUDIES, or
        # a background solid of StudySpec.solved_physics), so it has no om_integrand (optomechanics.integrand_refusal)
        self.optomechanics_study = bool(optomechanics_study)
        self._guided_loss = None   # (modal mass of the guided solve it belongs to, eta K at its k_z): guided_loss
        self.thermoelastic_dampings = {}   # feature name -> thermoelastic.ThermoelasticDamping (quality_from)
        self.electromechanical_couplings = []   # electromechanical.ElectromechanicalCoupling of the features
        self.quantum_features = []   # model.definition_quantum.QuantumFeatureRecord of mechanical_bath (apply order)
        # Bloch / Floquet axes (x, y) and wavenumbers [rad/m]: eigenfrequency modes on P^H K P (bloch2d)
        self.periodic = tuple(bool(value) for value in periodic)
        self.bloch_k = tuple(float(value) for value in bloch_k)
        if len(self.periodic) != 2 or len(self.bloch_k) != 2:
            raise ValueError(f'periodic and bloch_k take two entries (x, y), got {periodic!r} / {bloch_k!r}')
        if any(self.periodic) and (self._axisymmetric or self.out_of_plane != PLANE_STRAIN):
            raise ValueError('periodic axes (Bloch cells) need planar plane strain')
        self._init_solid(system, domain)

    def prepare(self, domain) -> None:
        """Base prepare plus the per-element applied body force and the held-u_z node mask of the guided modes; assembly
        is deferred."""
        super().prepare(domain)
        system = self.system
        xp = system.xp
        self._applied_body_force = None   # (2, *element_shape) [N/m^3] per element: the first add_body_force
        self._held_axial = xp.zeros(system.node_shape, dtype=xp.bool_)   # u_z held at 0 in a guided modal solve
        self._axial_nodes = None   # nodal u_z amplitude [m] of the shown guided mode
        self._lame = None              # (lambda, mu) of the guided-mode coefficients (isotropic only)
        self._stiffness = None         # stiffness.ElementStiffness of the last assembly
        self._solid = None
        self._electrodes = []          # piezo.Electrode of the electrode features
        self._piezo_system = None      # piezo.PiezoSystem of the last assembly
        # window (e11, e12, e16, e21, e22, e26, e13, e23) [C/m^2] of the solid cells, solve dtype
        self._piezo_coefficients = None
        self._potential_nodes = None   # nodal phi [V] of the shown solve / mode
        self._piezo_reaction = None    # host (nx_nodes, ny_nodes, 2) (A x)_u - f [N/m] of the last static solve
        self._electrode_values = {}    # {electrode name: (V, Q [C/m])} of the last static solve
        # generalized plane strain: (e0, e1, e2) of eps_zz = e0 + e1 x + e2 y [1, 1/m, 1/m] (x, y of the drawing) and
        # its element-centre field of the last solve; the unit-term solves of the last assembly (None = stale)
        self._axial_strain = (0.0, 0.0, 0.0)
        self._axial_strain_field = 0.0
        self._unit_axial_solve = None  # generalized_plane_strain.UnitStrainSolves
        self._harmonic_operators = None   # host (K or A, loss, M) of the frequency response; None = stale
        # bound physics drives: (None, n_dofs, ((drive, first column, count), ...), read-only W (k, n_dofs) complex: the
        # columns, also the HarmonicSystem functionals) of bind_physics_drives, None while unbound (PhysicsDriveHooks)
        self._drive_columns = None
        # (harmonic operators, HarmonicSystem) of the elastic driven solves, with or without drives (_kept_harmonic):
        # one per operators across a sweep, dropped wherever _harmonic_operators is (_drop_harmonic_operators)
        self._harmonic = None
        if self.piezoelectric:
            domain.materials.add_properties(PIEZO_DEFAULTS)   # no-op for the arrays a material allocated
        if self._axisymmetric:   # the axis rule: u_r = 0 on the x_lo nodes (r = 0)
            self.hold_face('x_lo', u_x=0.0)
        system.bloch = None
        if any(self.periodic):   # the window sides of the periodic axes; free translations counted about a target > 0
            system.bloch = tensor_bloch_cell(system.node_shape, (float(system.dx_window.sum()),
                                                                 float(system.dy_window.sum())),
                                             self.periodic, self.bloch_k)
            system.rigid_motions_allowed = self.target_frequency > 0.0

    @property
    def _loads_dirty(self) -> bool:
        return self._loads_dirty_flag

    @_loads_dirty.setter
    def _loads_dirty(self, dirty) -> None:
        """Every load change sets the flag, so it also drops the kept frequency-response load."""
        self._loads_dirty_flag = bool(dirty)
        if dirty:
            self._harmonic_load = None

    @property
    def axisymmetric(self) -> bool:
        """True for an (r, z) body of revolution (Session ring-weights field derived values)."""
        return self._axisymmetric

    @property
    def ring_angle(self) -> float:
        """Angle [rad] of the ring weights: 2 pi (no azimuthal order)."""
        return 2.0 * math.pi

    @property
    def force_unit(self) -> str:
        """Unit of tractions times areas, reactions and nodal loads: N (whole ring) or N/m (per m of depth)."""
        return 'N' if self._axisymmetric or self.thickness is not None else 'N/m'

    @property
    def axial_strain_terms(self) -> tuple:
        """(e0, e1, e2) of eps_zz = e0 + e1 x + e2 y [1, 1/m, 1/m] (x, y from the window corner) of the last
        generalized plane-strain solve (zeros otherwise)."""
        return self._axial_strain

    def work_counters(self) -> dict:
        """The private eigen solver's counters once it ran (a build-injected one reports in its role record), plus the
        piezoelectric or frequency-response host factorisations / solves (outside any solver role) and column_solves
        (the extra physics-drive columns)."""
        counters = {}
        if self._owns_eigen_solver and self.eigen_solver.n_eigen_solves:
            counters.update(self.eigen_solver.work_counters())
        if self.piezoelectric:
            counters.update(self._piezo_counters)
        elif self._harmonic_counters['harmonic_factorizations']:
            counters.update(self._harmonic_counters)
        return self._add_drive_counters(counters)

    def materials_changed(self, names) -> None:
        """Base rules; with piezoelectric a piezo_e* / eps_dc_* change re-assembles the coupled operator; a loss or rho
        change rebuilds the frequency-response operators."""
        super().materials_changed(names)
        if self.piezoelectric and ELECTROMECHANICAL_ARRAYS & set(names):
            self.system.operator_dirty = True
            self._loads_dirty = True
        if self.piezoelectric and set(PYROELECTRIC_ARRAYS) & set(names):
            self._loads_dirty = True
        if {*LOSS_ARRAYS, *DENSITY_SCHEMA} & set(names):
            self._drop_harmonic_operators()

    @property
    def guided(self) -> bool:
        """True when the eigenfrequency solve finds 2.5D guided modes (axial_wavenumber set, or set by the study)."""
        return self._guided

    def set_axial_wavenumber(self, axial_wavenumber):
        """k_z [rad/m, finite > 0] of the next guided modal solve (the optomechanics study: 2 Re beta of the backward
        Brillouin pump); ValueError for a plane-strain solid."""
        if not self._guided:
            raise ValueError(f'{self.system.label()} solves plane-strain modes: create it with axial_wavenumber or '
                             'guided_by_study to set a k_z')
        wavenumber = float(axial_wavenumber)
        if not (math.isfinite(wavenumber) and wavenumber > 0.0):
            raise ValueError(f'{self.system.label()}: k_z must be finite and > 0 [rad/m], got {axial_wavenumber!r}')
        self.axial_wavenumber = wavenumber
        self.eigen_solve = None

    def finalize(self) -> None:
        """Plane strain: the base assembly (rigid-mode check). Guided: element coefficients only (k_z > 0 has no rigid
        motion), at k_z = 0 the plane-strain and antiplane support checks."""
        if not self.guided:
            super().finalize()
            return
        self._guided_coefficients()

    def renderer(self):
        return SolidRenderer(self)

    # --- supports, loads, probes ----------------------------------------------

    def hold_face(self, face: str, u_x=None, u_y=None, u_z=None):
        """Hold u_x and / or u_y [m] (None = free) on every node of an outer face, and u_z (only 0: read by a guided
        modal solve, plane strain has no u_z); returns the held in-plane dof mask."""
        if face not in FACES:
            raise ValueError(f"unknown face {face!r}; expected one of {FACES}")
        if u_z not in (None, 0.0):
            raise ValueError(f'hold_face: u_z can only be held at 0 (a guided mode is homogeneous), got {u_z!r}')
        system = self.system
        dof_mask = system.xp.zeros((*system.node_shape, 2), dtype=system.xp.bool_)
        values = system.xp.zeros((*system.node_shape, 2), dtype=system.dtype)
        nodes = FACE_NODES[face]
        for component, value in ((0, u_x), (1, u_y)):
            if value is not None:
                dof_mask[nodes + (component,)] = True
                values[nodes + (component,)] = float(value)
        system.hold(dof_mask, values)
        if u_z is not None:
            self._held_axial[nodes] = True
        return dof_mask

    def hold_cells(self, mask, u_x: float = 0.0, u_y: float = 0.0):
        """Hold both components [m] (and u_z at 0 for a guided modal solve) on every corner node of the window cells
        under the full-grid mask; returns the held in-plane dof mask."""
        system = self.system
        nodes = system.cell_nodes(system.window_mask(mask, 'fixed domain'))
        dof_mask = system.xp.stack((nodes, nodes), axis=-1)
        values = system.xp.zeros((*system.node_shape, 2), dtype=system.dtype)
        values[..., 0] = float(u_x)
        values[..., 1] = float(u_y)
        system.hold(dof_mask, values)
        self._held_axial |= nodes
        return dof_mask

    def add_face_traction(self, face: str, t_x: float, t_y: float) -> None:
        """Add a traction (t_x, t_y) [Pa = N/m^2] on an outer face: each node gets t times its tributary length."""
        if face not in FACES:
            raise ValueError(f"unknown face {face!r}; expected one of {FACES}")
        system = self.system
        lengths = system.face_node_lengths(face)
        nodes = FACE_NODES[face]
        system.applied_load[nodes + (0,)] += float(t_x) * lengths
        system.applied_load[nodes + (1,)] += float(t_y) * lengths
        self._loads_dirty = True

    def add_segment_traction(self, start, end, t_x: float, t_y: float) -> None:
        """Add a traction (t_x, t_y) [Pa] on the axis-parallel segment start -> end ((x, y) [m], physical) acting on
        the node line nearest to it (an outer face or an interior line): each node gets t times the integral of its
        shape function over the segment's part inside the window (axisymmetric: whole-ring weights, N)."""
        system = self.system
        (x0, y0), (x1, y1) = ((float(x), float(y)) for x, y in (start, end))
        node_x, node_y = system.node_positions('x'), system.node_positions('y')
        tolerance = 1e-9 * max(float(node_x[-1]), float(node_y[-1]))
        if abs(y1 - y0) <= tolerance:   # along x on the nearest node row
            row = int(np.argmin(np.abs(node_y - 0.5 * (y0 + y1))))
            nodes = (slice(None), row)
            lengths = system.segment_node_lengths('x', min(x0, x1), max(x0, x1))
        elif abs(x1 - x0) <= tolerance:   # along y on the nearest node column
            column = int(np.argmin(np.abs(node_x - 0.5 * (x0 + x1))))
            nodes = (column, slice(None))
            lengths = system.segment_node_lengths('y', min(y0, y1), max(y0, y1), radius=node_x[column])
        else:
            raise ValueError(f'a segment load needs a horizontal or vertical segment, got ({x0:g}, {y0:g}) -> '
                             f'({x1:g}, {y1:g})')
        system.applied_load[nodes + (0,)] += float(t_x) * lengths
        system.applied_load[nodes + (1,)] += float(t_y) * lengths
        self._loads_dirty = True

    def add_body_force(self, mask, f_x, f_y) -> None:
        """Add a body force density (f_x, f_y) [N/m^3] (scalars or full-grid arrays) on the window cells under mask;
        void cells (effective c11 <= 0) drop it."""
        system = self.system
        mask_window = system.window_mask(mask, 'body force')
        for component, value in ((0, f_x), (1, f_y)):
            density = system.window_values(value, 'body force density', system.dtype)
            if self._applied_body_force is None:
                self._applied_body_force = system.xp.zeros((2, *system.element_shape), dtype=system.dtype)
            self._applied_body_force[component] += system.xp.where(mask_window, density, 0.0)
        self._loads_dirty = True

    def add_temperature_change(self, mask, delta_T) -> None:
        """Add a temperature change [K] above the stress-free state (scalar or full-grid array) to temperature_rise_ext
        on the window cells under mask."""
        system = self.system
        mask_window = system.window_mask(mask, 'temperature change')
        change = system.window_values(delta_T, 'temperature change', DTYPE)
        self.fields.temperature_rise_ext[system.window] += system.xp.where(mask_window, change, DTYPE(0.0))
        self._loads_dirty = True

    def stress_samples(self):
        """safety.StressSamples of the shown solution at the cell centres."""
        refuse_missing_shear(self, 'safety_factor')
        return tensor_samples(self, STRESS_COMPONENTS_2D)

    def add_probe(self, ix: int, iy: int, component: str = 'u_abs') -> FieldProbe:
        """Record an output field at full-grid cell (ix, iy) whenever step records probes."""
        if component not in OUTPUT_ARRAYS + STRESS_MEASURES_2D:
            raise ValueError(f"probe component {component!r} is not one of "
                             f"{', '.join(OUTPUT_ARRAYS + STRESS_MEASURES_2D)}")
        if component in STRESS_MEASURES_2D:
            refuse_missing_shear(self, component)
        window_x, window_y = self.system.window
        if not (window_x.start <= ix < window_x.stop and window_y.start <= iy < window_y.stop):
            raise ValueError(f"solid probe cell ({ix}, {iy}) lies outside the solve window x [{window_x.start}, "
                             f"{window_x.stop}), y [{window_y.start}, {window_y.stop})")
        probe = FieldProbe(ix, iy, component)
        self.probes.append(probe)
        return probe

    def add_probe_at(self, x: float, y: float, component: str = 'u_abs') -> FieldProbe:
        """add_probe in the cell containing physical (x, y) [m]."""
        self.domain.validate_physical_pos(x, y, 'Solid probe')
        return self.add_probe(*self.domain.pos_to_cell(x, y), component)

    # --- piezoelectric electrodes ---------------------------------------------

    def add_face_electrode(self, name, faces, connection='voltage', voltage=0.0, charge=0.0) -> Electrode:
        """Electrode on every node of the outer faces (corners included): connection 'voltage' holds phi at voltage [V]
        (0 in a modal solve), 'floating' shares one phi carrying charge [C/m] (0 in a modal solve)."""
        nodes = np.zeros(self.system.node_shape, dtype=bool)
        for face in faces:
            if face not in FACES:
                raise ValueError(f"unknown face {face!r}; expected one of {FACES}")
            nodes[FACE_NODES[face]] = True
        return self._add_electrode(name, nodes, connection, voltage, charge)

    def add_cell_electrode(self, name, mask, connection='voltage', voltage=0.0, charge=0.0) -> Electrode:
        """Electrode on every corner node of the window cells under the full-grid mask (a drawn metal electrode);
        connection, voltage and charge as add_face_electrode."""
        system = self.system
        nodes = np.array(to_host(system.cell_nodes(system.window_mask(mask, f"electrode '{name}'"))))
        return self._add_electrode(name, nodes, connection, voltage, charge)

    def _add_electrode(self, name, nodes, connection, voltage, charge):
        if not self.piezoelectric:
            raise ValueError(f"{self.system.label()}: electrode '{name}' needs piezoelectric=True")
        if connection not in ELECTRODE_CONNECTIONS:
            raise ValueError(f"electrode connection must be one of {', '.join(ELECTRODE_CONNECTIONS)}, got "
                             f'{connection!r}')
        electrode = Electrode(str(name), node_potential_dofs(nodes), connection, float(voltage), float(charge))
        self._electrodes.append(electrode)
        self.system.operator_dirty = True   # the held / tied potentials change the reduced operator
        self._loads_dirty = True
        return electrode

    @property
    def electrodes(self) -> tuple:
        """piezo.Electrode of the electrode features, in apply order."""
        return tuple(self._electrodes)

    def electrode_values(self, electrode) -> tuple:
        """(V [V], Q [C/m]) of an electrode in the last static solve: its potential and the net free charge on it (a
        voltage electrode: the charge its source delivered)."""
        if electrode.name not in self._electrode_values:
            raise ResultNotSolved(f"{self.system.label()}: electrode '{electrode.name}' values need a static solve "
                                  'first')
        return self._electrode_values[electrode.name]

    def reaction(self, region) -> tuple:
        """Base reaction; piezoelectric: the u rows of A x - f of the last static solve (the coupling term included);
        times thickness when set (N instead of N/m)."""
        if not self.piezoelectric:
            force_x, force_y = super().reaction(region)
        else:
            if self._piezo_reaction is None:
                raise ResultNotSolved(f'{self.system.label()}: reactions need a static solve first')
            totals = np.where(to_host(region.dof_mask), self._piezo_reaction, 0.0).sum(axis=(0, 1))
            force_x, force_y = float(totals[0]), float(totals[1])
        depth = 1.0 if self.thickness is None else self.thickness
        return force_x * depth, force_y * depth

    # --- eigenfrequency study hooks -------------------------------------------

    def solve_eigenfrequencies(self, n_resonances):
        """eigenfrequency study hook: up to n_resonances vibration modes nearest target_frequency (modal.solve_modes with
        the 'eigen' solver on the host float64 stiffness and consistent mass of the solid cells; guided: the 2.5D pencil
        at axial_wavenumber) -> ModalSolve, kept as eigen_solve. solve_eigenfrequencies_targets / _band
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
        """(modal.ModalPencil, finish) of the host float64 stiffness and consistent mass of the solid cells (supports
        held; piezoelectric: the coupled pencil, voltage electrodes short-circuited, floating ones open, finish expands
        the modes; guided: the 2.5D pencil at axial_wavenumber); lowest_target unused (no free rigid motions here)."""
        if self.guided:
            return self._guided_pencil(), self._guided_finish()
        if self.out_of_plane == GENERALIZED_PLANE_STRAIN:
            raise ValueError(f'{self.system.label()}: generalized plane strain has no vibration modes (the uniform '
                             'eps_zz carries no mass): use plane_strain or plane_stress')
        system = self.system
        if system.operator_dirty:
            self._assemble()
        self._check_bloch_target(lowest_target)
        bloch = system.bloch
        bloch_text = '' if bloch is None else bloch.text()
        if self.piezoelectric:   # coupled pencil: voltage electrodes short-circuited, floating ones open
            solid_density = system.xp.where(self._solid, self._solid_density(), 0.0)
            self.modal_mass = coupled_mass(to_host(solid_density).astype(np.float64), system.dx_window,
                                           system.dy_window)
            piezo = self._piezo_system
            prolongation = (None if bloch is None else
                            bloch_prolongation(*bloch.vector_masters(PIEZO_COMPONENTS, potential=True),
                                               piezo.free)[1])
            return (piezo.modal_pencil(self.modal_mass, self.eigen_solver, prolongation=prolongation,
                                       bloch_text=bloch_text, rigid_motions=system.n_rigid_motions), piezo.expanded)
        if self._harmonic_operators is None:   # host float64 K / M, never the solve-precision device CSR
            self._harmonic_operators = self._build_harmonic_operators()
        stiffness, _, self.modal_mass = self._harmonic_operators
        free = to_host(system.free) > 0.5
        prolongation = None if bloch is None else bloch_prolongation(*bloch.vector_masters(2), free)[1]
        return (ModalPencil(stiffness, self.modal_mass, free, 2, self.eigen_solver, prolongation=prolongation,
                            rigid_motions=system.n_rigid_motions, bloch_text=bloch_text),
                lambda solve: solve)

    def _check_bloch_target(self, lowest_target):
        """ValueError for free rigid motions (a trivial-phase Bloch cell) at a target 0 (K - 0 M singular)."""
        system = self.system
        if system.n_rigid_motions and lowest_target is not None and lowest_target <= 0.0:
            raise ValueError(f'{system.label()}: {system.n_rigid_motions} rigid motion(s) of the Bloch cell are free '
                             'and the target frequency is 0, where K - 0 M is singular: set the target > 0 (the 0 Hz '
                             'rigid-body modes are then dropped), a bloch_k != 0 or supports')

    def _solid_density(self):
        """Window rho in the solve dtype; ValueError when a solid cell has none (rho <= 0)."""
        system = self.system
        density = self.domain.materials.rho[system.window].astype(system.dtype)
        massless = self._solid & ~(density > 0)
        if bool(massless.any()):
            raise ValueError(f'{system.label()}: {int(massless.sum())} solid cell(s) (youngs_modulus or c11 > 0) have '
                             'no density rho > 0: an eigenfrequency or frequency_response study needs the mass of '
                             'every solid cell')
        return density

    def _guided_coefficients(self):
        """Element (lambda, mu) and solid cells from the current materials, without the plane-strain assembly; at k_z =
        0 the plane-strain rigid-mode check and the antiplane support check (both raise)."""
        lame_lambda, mu, solid = self._element_lame()
        self._stiffness = element_stiffness(lame_lambda, mu, self._tensor_arrays(), self.system.dtype)
        if self._stiffness.anisotropic:
            raise ValueError(f'{self.system.label()}: guided (2.5D) modes need isotropic cells (youngs_modulus / '
                             'poisson_ratio); a material sets c_ij entries')
        self._lame = (lame_lambda, mu)
        self._solid = solid
        self.system.tie_solid(solid)
        if self.axial_wavenumber == 0.0:
            self.system._check_rigid_modes(solid)
            if self.system.bloch is None:   # a Bloch cell counts its free u_z translation (_guided_pencil)
                check_antiplane_supports(to_host(solid), to_host(self._held_axial), self.system.label)

    def _guided_pencil(self):
        """ModalPencil of the guided (2.5D) modes at k_z = axial_wavenumber: guided_modes host pencil of the solid
        cells, free = touching a solid cell and not held (u_z by Fixed / Fixed (domain)), 3 components per node."""
        system = self.system
        if self.axial_wavenumber is None:
            raise ValueError(f'{system.label()}: the guided vibration modes have no k_z yet: the optomechanics study '
                             'sets 2 Re beta of the optical mode (backward scattering) before this solve')
        self._guided_coefficients()
        density = system.xp.where(self._solid, self._solid_density(), 0.0)
        lame_lambda, mu = (to_host(values).astype(np.float64) for values in self._lame)
        stiffness, self.modal_mass = guided_operators(lame_lambda, mu, to_host(density).astype(np.float64),
                                                      system.dx_window, system.dy_window, self.axial_wavenumber)
        free = guided_free_dofs(stiffness, to_host(system.held), to_host(self._held_axial))
        bloch = system.bloch
        rigid_motions = 0
        if bloch is not None:   # every guided component shares the node phase (u_z -> -i u_z keeps P^H K P Hermitian)
            rigid_motions = self._guided_bloch_rigid_motions(free)
            self._check_bloch_target(self.target_frequency if rigid_motions else None)
        prolongation = None if bloch is None else bloch_prolongation(*bloch.vector_masters(GUIDED_COMPONENTS), free)[1]
        return ModalPencil(stiffness, self.modal_mass, free, GUIDED_COMPONENTS, self.eigen_solver,
                           prolongation=prolongation, rigid_motions=rigid_motions,
                           axial_wavenumber=self.axial_wavenumber, bloch_text='' if bloch is None else bloch.text())

    def guided_loss(self, eta):
        """Host eta K of the last guided solve at its k_z for the window loss factors eta (bath.
        tensor_resonance_quality: the guided pencil itself is undamped); kept for the other modes of that solve."""
        if self._guided_loss is None or self._guided_loss[0] is not self.modal_mass:
            system = self.system
            lame_lambda, mu = (to_host(values).astype(np.float64) * eta for values in self._lame)
            self._guided_loss = (self.modal_mass, guided_operators(
                lame_lambda, mu, np.zeros_like(mu), system.dx_window, system.dy_window, self.axial_wavenumber)[0])
        return self._guided_loss[1]

    def _guided_finish(self):
        """finish of the guided pencil: the group velocity of every mode (guided_modes.with_group_velocities) with
        dK / dk_z = (K(2 k_z) - K(0)) / (2 k_z), exact since the stencil is quadratic in k_z (Hermitian products on a
        Bloch cell)."""
        system, wavenumber = self.system, self.axial_wavenumber
        lame_lambda, mu = (to_host(values).astype(np.float64) for values in self._lame)
        density = np.zeros_like(mu)   # the mass of guided_operators is not read here

        def slope():
            upper = guided_operators(lame_lambda, mu, density, system.dx_window, system.dy_window, 2.0 * wavenumber)[0]
            lower = guided_operators(lame_lambda, mu, density, system.dx_window, system.dy_window, 0.0)[0]
            return (upper - lower) / (2.0 * wavenumber)

        return lambda solve: with_group_velocities(solve, slope, self.modal_mass, wavenumber,
                                                   conjugate=system.bloch is not None)

    def _guided_bloch_rigid_motions(self, free) -> int:
        """Free rigid motions of a guided Bloch cell: none at k_z > 0; at k_z = 0 the plane ones counted by the assembly
        check plus the u_z translation of every body without a held u_z; refused (ValueError) without a target > 0."""
        system = self.system
        if self.axial_wavenumber:
            return 0
        count = system.n_rigid_motions + system.bodies.free_scalar_translations(
            np.asarray(to_host(self._held_axial)).reshape(-1))
        if count and not self.target_frequency > 0.0:
            raise ValueError(f'{system.label()}: a guided Bloch cell at axial_wavenumber 0 keeps {count} free rigid '
                             'motion(s): set target_frequency > 0, a bloch_k != 0, '
                             'axial_wavenumber > 0 or supports')
        return count

    def modal_overlap_data(self):
        """Host data the g0 overlap (optomechanics) reads after an eigenfrequency solve: window slices, node shape,
        window widths / node edges [m], solid cells, photoelastic p11 / p12 / p44 (NaN = unset), the consistent mass of
        that solve and its axial_wavenumber (guided modes: 3 dofs per node; None = plane strain); piezoelectric: the
        mass of the displacement dofs alone and those dofs (PiezoSystem.displacement_block)."""
        if self.eigen_solve is None or self.modal_mass is None:
            raise ValueError(f'{self.system.label()}: no eigenfrequency solve yet')
        if self._axisymmetric or self.out_of_plane != PLANE_STRAIN:
            raise ValueError(f'{self.system.label()}: the optomechanical overlap needs planar plane strain')
        system = self.system
        window_x, window_y = system.window
        x_edges, y_edges = self.domain.cell_edges()
        materials = self.domain.materials
        return {'window': system.window, 'node_shape': system.node_shape, 'dx': system.dx_window,
                'dy': system.dy_window, 'x_nodes': np.asarray(x_edges[window_x.start:window_x.stop + 1]),
                'y_nodes': np.asarray(y_edges[window_y.start:window_y.stop + 1]),
                'solid': np.array(to_host(self._solid)),
                'p11': to_host(materials.photoelastic_p11[system.window]).astype(np.float64),
                'p12': to_host(materials.photoelastic_p12[system.window]).astype(np.float64),
                'p44': to_host(materials.photoelastic_p44[system.window]).astype(np.float64),
                'mass': self.modal_mass, 'axial_wavenumber': self.axial_wavenumber if self.guided else None,
                **(self._piezo_system.displacement_block(self.modal_mass) if self.piezoelectric else {})}

    def mode_shape(self, resonance):
        """ModeShapeSolver hook: displacements at the grid nodes, the diagonal of the mass."""
        x_edges, y_edges = self.domain.cell_edges()
        window_x, window_y = self.system.window
        points = np.stack(np.meshgrid(x_edges[window_x.start:window_x.stop + 1],
                                      y_edges[window_y.start:window_y.stop + 1], indexing='ij'), axis=-1).reshape(-1, 2)
        values = np.asarray(resonance.displacement).reshape(len(points), -1)
        components = values.shape[1]
        if self.piezoelectric:   # the potential is no motion
            values = values[:, :DISPLACEMENT_COMPONENTS]
        return points, values, np.abs(self.modal_mass.diagonal()[::components])

    def mode_weights(self, number, weighting):
        """MechanicalBathSolver hook: (points (n, 2) [m], weights (n,)) of vibration mode `number` on the solid cells
        (bath.tensor_mode_weights; guided and piezoelectric modes refused)."""
        return tensor_mode_weights(self, number, weighting, self.out_of_plane == PLANE_STRESS)

    def resonance_quality(self, number):
        """MechanicalBathSolver hook: Q of vibration mode `number`, the loss factor perturbatively
        (bath.tensor_resonance_quality; inf undamped)."""
        return tensor_resonance_quality(self, number)

    def select_resonance(self, number):
        """Show mode `number` (1-based) of the last eigenfrequency solve in the outputs: displacement, strain and the
        modal stress (no thermal part) of the peak-normalised mode shape."""
        resonance = self.eigen_solve.resonances[number - 1]
        system = self.system
        xp = system.xp
        if np.iscomplexobj(resonance.displacement):   # a Bloch mode: its real part (phase 0) and u_abs = |u|
            self._show_complex_mode(resonance.displacement)
            self.selected_resonance = number
            return
        if self.guided:   # (u_x, u_y) into the plane-strain unknown, the u_z amplitude w beside it
            nodes = resonance.displacement.reshape(*system.node_shape, GUIDED_COMPONENTS)
            xp.copyto(system.unknown, xp.asarray(nodes[..., :2].reshape(-1), dtype=system.dtype))
            self._axial_nodes = xp.array(nodes[..., 2], dtype=system.dtype)
        elif self.piezoelectric:   # (u_x, u_y) into the unknown, the mode's phi beside it
            nodes = resonance.displacement.reshape(*system.node_shape, PIEZO_COMPONENTS)
            xp.copyto(system.unknown, xp.asarray(nodes[..., :DISPLACEMENT_COMPONENTS].reshape(-1), dtype=system.dtype))
            self._potential_nodes = xp.array(nodes[..., DISPLACEMENT_COMPONENTS], dtype=system.dtype)
        else:
            xp.copyto(system.unknown, xp.asarray(resonance.displacement, dtype=system.dtype))
        self._show_outputs(thermal=False)
        self.selected_resonance = number

    def _show_complex_mode(self, displacement):
        """Show a complex (Bloch) mode over every node: plane strain (u_x, u_y), guided (+ the u_z amplitude) or
        piezoelectric (+ phi); real parts and u_abs = |u| of the complex centre displacement (in-plane components)."""
        system = self.system
        components = GUIDED_COMPONENTS if self.guided else PIEZO_COMPONENTS if self.piezoelectric else 2
        nodes = np.asarray(displacement).reshape(*system.node_shape, components)
        if self.guided:
            self._axial_nodes = system.xp.array(nodes[..., 2].real, dtype=system.dtype)
        self._show_harmonic(nodes[..., :DISPLACEMENT_COMPONENTS],
                            nodes[..., DISPLACEMENT_COMPONENTS] if self.piezoelectric else None,
                            axial=nodes[..., 2] if self.guided else None)

    # --- frequency_response study hooks -----------------------------------------

    def reset_frequency_response(self):
        """Forget the FrequencyPoints and any reduced model of an earlier frequency_response run (the study calls it
        first)."""
        self.frequency_points = []
        self._reduced_harmonic, self.reduced_sweep = None, None
        self._field_policy, self._unpublished_frequency, self._unpublished_solution = None, None, None
        self._harmonic_load = None
        self._power_balance = new_power_balance(self.physics_drives)
        if self._piezo_system is not None:
            self._piezo_system.clear_harmonic_plan()
        for drive in self.physics_drives:   # the bound columns stay (bound before this reset)
            drive.reset_records()
        if self._harmonic is not None:
            self._harmonic[1].clear_reduced()
        self._drop_harmonic_factor()
        if self._harmonic is not None and self._harmonic[0] is not self._harmonic_operators:
            self._harmonic = None   # a planned system of operators dropped since (_drop_harmonic_operators)

    def _checked_harmonic_operators(self):
        """(operator, loss, mass) of a driven solve after its refusals (guided modes, generalized plane strain, Bloch
        cells) and the assembly they need."""
        system = self.system
        if self.guided or self.out_of_plane == GENERALIZED_PLANE_STRAIN:
            raise ValueError(f'{system.label()}: the frequency response is not modelled for guided (2.5D) modes or '
                             'generalized plane strain (the uniform eps_zz carries no mass)')
        if system.bloch is not None:
            raise ValueError(f'{system.label()}: periodic axes (a Bloch cell) on the rectangular-cell mesh are solved by '
                             'the eigenfrequency study only')
        if system.operator_dirty:
            self._assemble()
        if self._harmonic_operators is None:
            self._harmonic_operators = self._build_harmonic_operators()
        return self._harmonic_operators

    def _harmonic_inputs(self):
        """(operator, loss, mass, load, held / fixed values) of a driven solve: the checks, assembly and operators; with
        physics drives the load is the first bound drive column (bind_physics_drives; ValueError unbound)."""
        system = self.system
        operator, loss, mass = self._checked_harmonic_operators()
        if self._harmonic_load is None and self.physics_drives:   # the drive is the only load (refused otherwise)
            self._harmonic_load = (self._drive_load(None, system.n_dofs),
                                   to_host(system.fixed_values).astype(np.float64))
        if self._harmonic_load is None:   # kept until a load change (_loads_dirty) or an assembly: one per sweep
            # the drive: tractions and body forces; the thermal strain is static, never a harmonic drive
            system.build_rhs(self._total_load(thermal=False))
            self._loads_dirty = True   # load_full now holds the drive: the next step rebuilds the static load
            self._harmonic_load = (
                to_host(system.load_full).astype(np.float64),
                to_host(system.held_values if self.piezoelectric else system.fixed_values).astype(np.float64))
        load, held = self._harmonic_load
        return operator, loss, mass, load, held

    def _harmonic_solve(self, omega, fields=True):
        """(x, A x) at omega [rad/s]: the PiezoSystem's HarmonicSystem, the plan_frequency_response model (fields
        False: exact only at the electrode rows), or one factor (real for a lossless pencil) of the kept elastic
        HarmonicSystem (_kept_harmonic: the private host SuperLU, the free-dof reduction and summed pattern once per
        operators, not per frequency; A x is 0 there, never read; with physics drives also their functionals). That
        factor stays on the kept system for the drive columns of this frequency: every caller ends with
        _drop_harmonic_factor (a private SuperLU reuses nothing: no factor kept between frequencies)."""
        operator, loss, mass, load, held = self._harmonic_inputs()
        if self.piezoelectric:
            return self._piezo_system.solve_harmonic(omega, mass, loss, load, held, self._piezo_counters, fields=fields)
        if self._reduced_harmonic is not None:
            return self._reduced_harmonic.solve(omega, held, load, fields=fields)
        harmonic = self._kept_harmonic(operator, loss, mass)
        harmonic.factor = None   # one factor at a time (the private host route keeps no plan to hand on)
        solution, product = harmonic.solve(omega, held, load, product_at_rows=True)   # A x is not read: rows ()
        counters = self._harmonic_counters
        counters['harmonic_factorizations'] += 1
        counters['harmonic_factor_host_bytes'] = max(counters['harmonic_factor_host_bytes'],
                                                     int(harmonic.factor.host_bytes or 0))
        return solution, product

    def plan_frequency_response(self, frequencies, options):
        """ReducedSweepSolver hook (after reset_frequency_response): options {method, tolerance, moments, max_points,
        modal_count, fields}; 'direct' -> None (only the field policy, R6), else a reduced model of the pencil on the
        kept HarmonicSystem (_kept_harmonic; piezoelectric: on the PiezoSystem's, electrode rows precomputed) over
        frequencies [Hz] -> its info dict."""
        method = options.get('method', 'direct')
        if method == 'direct':
            self._field_policy = field_policy(options, frequencies)
            return None
        frequencies = np.asarray(frequencies, dtype=np.float64).ravel()
        if not (frequencies.size and np.all(np.isfinite(frequencies)) and np.all(frequencies > 0.0)):
            raise ValueError(f'{self.system.label()}: a reduced frequency sweep needs frequencies > 0 Hz')
        operator, loss, mass, load, held = self._harmonic_inputs()
        omegas = 2.0 * math.pi * frequencies
        reduced = dict(tolerance=options.get('tolerance', 1e-6), moments=options.get('moments', 4),
                       max_points=options.get('max_points', 40), modal_count=options.get('modal_count', 20),
                       eigen_solver=self.eigen_solver, label=self.system.label())
        if self.piezoelectric:
            info = self._piezo_system.plan_harmonic(omegas, method, mass, loss, load, held, self._piezo_counters,
                                                    **reduced)
        else:
            if self._drive_columns is not None:   # physics drives: one column (the kept system's functionals)
                refuse_reduced_drive_columns(self.system.label(), method, len(self._drive_columns[3]))
            harmonic = self._kept_harmonic(operator, loss, mass)
            harmonic.factor = None   # one factor at a time: the model's training factorises afresh
            before = harmonic.factorizations
            info = harmonic.plan_reduced(omegas, method, held, load, **reduced)
            harmonic.set_output_rows(np.zeros(0, dtype=np.int64))
            counters = self._harmonic_counters
            counters['harmonic_factorizations'] += harmonic.factorizations - before
            counters['harmonic_factor_host_bytes'] = max(counters['harmonic_factor_host_bytes'],
                                                         int(getattr(harmonic.factor, 'host_bytes', 0) or 0))
            self._reduced_harmonic = harmonic
        self.reduced_sweep = info
        self._field_policy = field_policy(options, frequencies)
        return info

    def solve_frequency_response(self, frequency):
        """frequency_response study hook: the driven harmonic response at frequency [Hz] > 0 of every load, prescribed
        displacement and electrode (amplitudes at phase 0) with the mechanical / dielectric losses (one host SuperLU of
        the kept HarmonicSystem, real without a loss, or the plan_frequency_response model); appends a FrequencyPoint,
        records every bound physics-drive column (the extra ones solved on the same factor), drops that factor
        (_drop_harmonic_factor) and shows the response (real parts, u_abs = the amplitude |u|) where the field policy
        asks."""
        frequency = float(frequency)
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self.system.label()}: a frequency response needs a frequency > 0 Hz, got {frequency!r}')
        omega = 2.0 * math.pi * frequency
        fields = wants_fields(self._field_policy, frequency)
        planned = self.reduced_sweep is not None
        solution, product = self._harmonic_solve(omega, fields or not planned)
        add_driven_powers(self._power_balance, self._piezo_system.last_harmonic if self.piezoelectric
                          else self._reduced_harmonic or self._harmonic[1], frequency)
        electrodes = self._piezo_system.electrode_values(solution, product) if self.piezoelectric else {}
        self.frequency_points.append(FrequencyPoint(frequency, electrodes))
        if self._drive_columns is not None:   # physics drives: every column's readout on this factor
            self._record_drives(frequency, omega)
        self._drop_harmonic_factor()   # nothing reads it after the readouts: no factor alive between frequencies
        if fields:
            self._show_frequency_response(solution)
        self._unpublished_frequency = None if fields else frequency
        self._unpublished_solution = None if fields or planned else solution

    def publish_frequency_response(self):
        """ReducedSweepSolver hook (the study calls it after every sweep): show the last solved frequency when the
        field policy skipped it (the kept direct solution, or a re-solve of the reduced model); then drop the factor
        of the kept HarmonicSystem (_drop_harmonic_factor)."""
        frequency, self._unpublished_frequency = self._unpublished_frequency, None
        solution, self._unpublished_solution = self._unpublished_solution, None
        if frequency is not None:
            if solution is None:
                solution = self._harmonic_solve(2.0 * math.pi * frequency)[0]
            self._show_frequency_response(solution)
        self._drop_harmonic_factor()

    def _drop_harmonic_factor(self) -> None:
        """Drop the private host SuperLU factor the kept elastic HarmonicSystem holds after its last solve or a reduced
        model's training (memory outside numpy, invisible to the ledgers; the estimate books one factor during the
        sweep only): every direct solve factorises afresh (_harmonic_solve) and the drive columns of a frequency are
        read before it is dropped (solve_frequency_response), so nothing reads it later. A scipy_splu Factorization
        has no release(): dropping the reference frees it."""
        if self._harmonic is not None:
            self._harmonic[1].factor = None

    def _drop_harmonic_operators(self) -> None:
        """Mark the host harmonic operators stale and drop the HarmonicSystem kept on them (its reduced copies,
        summed pattern and factor) with them, before the next assembly or operator build allocates: the kept pair
        would otherwise hold the previous operators alive beside the new ones until the next driven solve. While a
        reduced model of plan_frequency_response is planned on that system it stays (the plan holds it anyway and its
        drive readouts read it: _record_drives) until reset_frequency_response."""
        self._harmonic_operators = None
        if self._harmonic is not None and self._harmonic[1] is not self._reduced_harmonic:
            self._harmonic = None

    # --- physics drives (PhysicsDriveHooks: brillouin_scattering) ---

    def _label(self) -> str:
        """The solid's label in messages (its system's)."""
        return self.system.label()

    def _drive_target(self) -> tuple:
        """(None, n_dofs, ()) for bind_physics_drives (no dof-map key: the window's node grid is fixed; _drive_inputs
        takes no argument) after the assembly and harmonic operators; ValueError unless planar plane strain without
        piezoelectric (the optical stress pairs the plane-strain rows of the Q1 cells; drive inputs:
        brillouin_drive.CellDriveInputs, the optics on this mesh, one point per window cell)."""
        if self._axisymmetric or self.out_of_plane != PLANE_STRAIN or self.piezoelectric:
            form = ('geometry axisymmetric' if self._axisymmetric else 'piezoelectric' if self.piezoelectric
                    else f'out_of_plane {self.out_of_plane}')
            raise ValueError(f'{self._label()}: a physics drive (brillouin_scattering) on the rectangular-cell mesh '
                             f'needs planar plane strain without piezoelectric (its optical stress pairs the '
                             f'plane-strain rows of the cells), got {form}: use plane_strain, or a triangle mesh for '
                             'axisymmetric solids')
        self._checked_harmonic_operators()
        return None, self.system.n_dofs, ()

    def _drive_load_counts(self) -> tuple:
        """(dofs with a dead load: tractions, applied or coupled body forces; dofs held at a value != 0)."""
        system = self.system
        return (int(np.count_nonzero(to_host(self._total_load(thermal=False)))),
                int(np.count_nonzero(to_host(system.fixed_values))))

    def _drive_inputs(self) -> CellDriveInputs:
        """brillouin_drive.CellDriveInputs of the last assembly: host float64 window copies (flat) of the material
        properties the solid reads, the solid cells, the window centres / widths and the E / nu ElementModuli;
        ValueError for a viscoelastic or shear / bulk modulus property in a solid cell (the rectangular-cell solid takes
        E / nu or c_ij with a constant mechanical_loss_factor only)."""
        system = self.system
        window = system.window
        materials = self.domain.materials
        read = {*self.material_schema, *LOSS_ARRAYS, *STIFFNESS_TENSOR_ARRAYS, *VISCOELASTIC_PROPERTY_NAMES}
        values = {}
        for name in materials.property_names():
            if name in read:   # copies (window slice, flat C order)
                values[name] = np.array(to_host(getattr(materials, name)[window]), dtype=np.float64).reshape(-1)
                values[name].flags.writeable = False
        solid = np.array(to_host(self._solid), dtype=bool).reshape(-1)
        moduli = element_moduli(SimpleNamespace(property_names=lambda: tuple(values), **values), solid,
                                np.where(solid, values['youngs_modulus'], 0.0),
                                np.where(solid, values['poisson_ratio'], 0.0), system.label, required=True)
        refused = solid & (moduli.moduli_route | moduli.frequency_dependent)
        if refused.any():
            raise ValueError(f'{system.label()}: {int(refused.sum())} solid cell(s) set shear_modulus / bulk_modulus '
                             'or viscoelastic properties (viscosity, relaxation branches), which the rectangular-cell '
                             'solid does not solve: its frequency response takes youngs_modulus / poisson_ratio (or '
                             'c_ij) with mechanical_loss_factor; use a triangle mesh for viscoelastic moduli')
        x, y = (np.array(np.asarray(centres, dtype=np.float64)[part])
                for centres, part in zip(self.domain.cell_centers(), window))
        return CellDriveInputs(label=system.label(), x=x, y=y, dx=system.dx_window, dy=system.dy_window,
                               n_unknowns=int(system.n_dofs), solid=solid, materials=values, moduli=moduli)

    def _kept_harmonic(self, operator, loss, mass) -> HarmonicSystem:
        """The kept frequency_response.HarmonicSystem of the elastic driven solves, direct and reduced (runtime None:
        the private host SuperLU, one factor per frequency), rebuilt when the harmonic operators are (every assembly:
        stiffness, holds, the free set; a loss or rho change); its inputs are those operators and the free set of
        their assembly, while omega, the load and the held values go into each solve. No output rows (A x is never
        read: product_at_rows gives zeros); the bound drive columns are its functionals (None without drives)."""
        kept = self._harmonic
        if kept is None or kept[0] is not self._harmonic_operators:
            harmonic = HarmonicSystem(operator, loss, mass, to_host(self.system.free) > 0.5)
            harmonic.set_output_rows(np.zeros(0, dtype=np.int64))
            self._harmonic = (self._harmonic_operators, harmonic)
        harmonic = self._harmonic[1]
        weights = None if self._drive_columns is None else self._drive_columns[3]
        if harmonic.functionals is not weights:   # bound / dropped physics drives (both None without any drive)
            harmonic.set_functionals(weights)
        return harmonic

    def _show_frequency_response(self, solution):
        """Show a complex response over every dof (piezoelectric: with its potential)."""
        system = self.system
        if self.piezoelectric:
            nodes = solution.reshape(*system.node_shape, PIEZO_COMPONENTS)
            self._show_harmonic(nodes[..., :DISPLACEMENT_COMPONENTS], nodes[..., DISPLACEMENT_COMPONENTS])
        else:
            self._show_harmonic(solution.reshape(*system.node_shape, DISPLACEMENT_COMPONENTS), None)

    def _build_harmonic_operators(self):
        """Host float64 (stiffness or the coupled operator, loss operator or None, consistent mass) of the last
        assembly for the frequency response: loss = eta K (+ tan delta K_phiphi with piezoelectric), None when every
        loss value is 0."""
        import scipy.sparse
        system = self.system
        solid = self._solid
        density = to_host(system.xp.where(solid, self._solid_density(), 0.0)).astype(np.float64)
        materials = self.domain.materials
        names = set(materials.property_names())
        eta_name, tan_name = LOSS_ARRAYS
        eta = (to_host(system.xp.where(solid, materials.mechanical_loss_factor[system.window], 0.0)).astype(np.float64)
               if eta_name in names else None)
        tan_delta = (to_host(materials.dielectric_loss_tangent[system.window]).astype(np.float64)
                     if tan_name in names and self.piezoelectric else None)
        # lossless is read from the values, never from an allocated array (a material may set a loss of 0): an all-zero
        # loss gives no loss operator, so the pencil and its factor stay real (HarmonicSystem; the estimators book a
        # complex factor only for a loss a material sets != 0)
        eta, tan_delta = (None if values is None or not values.any() else values for values in (eta, tan_delta))
        if self.piezoelectric:
            mass = coupled_mass(density, system.dx_window, system.dy_window)
            loss = None
            if eta is not None or tan_delta is not None:
                elastic = tuple(to_host(values).astype(np.float64) * (0.0 if eta is None else eta)
                                for values in operator_coefficients(self._stiffness, False))
                zeros = np.zeros(system.element_shape)
                permittivity = tuple(-to_host(getattr(materials, name)[system.window]).astype(np.float64)
                                     * (0.0 if tan_delta is None else tan_delta) for name in PERMITTIVITY_ARRAYS)
                loss = coupled_operator(elastic, (zeros,) * len(PIEZO_ARRAYS), permittivity, system.dx_window,
                                        system.dy_window)
            return self._piezo_system.operator, loss, mass
        pattern = ElasticPattern(*system.node_shape, xp=np)
        if self._axisymmetric:
            mass_values = axisymmetric_mass_stencil(density, system.dx_window, system.dy_window, system.r_nodes[:-1],
                                                    np.float64, xp=np)
        else:
            mass_values = mass_stencil(density, system.dx_window, system.dy_window, np.float64, xp=np)
        mass = pattern.csr(mass_values, scipy.sparse)
        loss = None if eta is None else pattern.csr(self._host_stiffness_stencil(eta), scipy.sparse)
        return pattern.csr(self._host_stiffness_stencil(None), scipy.sparse), loss, mass

    def _host_stiffness_stencil(self, scale):
        """Host float64 stencil of the assembled formulation's stiffness, every coefficient times the window array scale
        (None = 1): the frequency response's K and its loss part eta K."""
        system = self.system
        stiffness = self._stiffness
        factor = 1.0 if scale is None else scale
        coefficients = operator_coefficients(stiffness, self.out_of_plane == PLANE_STRESS)
        c11, c12, c22, c66, c16, c26 = (to_host(values).astype(np.float64) * factor for values in coefficients)
        if self._axisymmetric:
            hoop = tuple(to_host(stiffness[name]).astype(np.float64) * factor for name in ('c13', 'c23', 'c33'))
            return gauss_stiffness_stencil(c11, c12, c22, c66, system.dx_window, system.dy_window, np.float64,
                                           element_r_lo=system.r_nodes[:-1], hoop=hoop, xp=np)
        monoclinic = stiffness.monoclinic
        return stiffness_stencil(c11, c12, c22, c66, system.dx_window, system.dy_window, np.float64, xp=np,
                                 c16=c16 if monoclinic else None, c26=c26 if monoclinic else None)

    def _show_harmonic(self, displacement, potential, axial=None):
        """Write the real parts of a complex nodal response ((nx_nodes, ny_nodes, 2) u, (nx_nodes, ny_nodes) phi or
        None) into the outputs (no thermal part: the temperature change is static), u_abs = the amplitude of the complex
        centre displacement (a guided Bloch mode's complex w nodes `axial`: |u_z| and its phi = 0 shear in von_mises
        too); reactions and static electrode values become unavailable."""
        system = self.system
        xp = system.xp
        xp.copyto(system.unknown, xp.asarray(displacement.real.reshape(-1), dtype=system.dtype))
        if potential is not None:
            self._potential_nodes = xp.array(potential.real, dtype=system.dtype)
        self._piezo_reaction = None
        self._electrode_values = {}
        self._write_outputs(thermal=False)
        centre = 0.25 * (displacement[:-1, :-1] + displacement[1:, :-1] + displacement[:-1, 1:] + displacement[1:, 1:])
        amplitude_squared = np.sum(np.abs(centre) ** 2, axis=-1)
        if axial is not None:
            amplitude_squared = amplitude_squared + self._show_axial_shear(axial, centre)
        amplitude = xp.asarray(np.sqrt(amplitude_squared), dtype=DTYPE)
        self.fields.u_abs[system.window] = xp.where(self._solid, amplitude, 0.0)
        self._extend_into_pml()
        self.selected_resonance = None

    def _show_axial_shear(self, axial, centre) -> np.ndarray:
        """Add the phi = 0 shears of a complex guided mode (gamma_xz = Im(w,x - k u_x), gamma_yz likewise; isotropic
        cells, tau = c66 gamma) to the shown von_mises; returns |u_z|^2 = |w|^2 at the cell centres (host)."""
        system = self.system
        xp = system.xp
        axial_centre = 0.25 * (axial[:-1, :-1] + axial[1:, :-1] + axial[:-1, 1:] + axial[1:, 1:])
        width_x = np.asarray(system.dx_window, dtype=np.float64)[:, None]
        width_y = np.asarray(system.dy_window, dtype=np.float64)[None, :]
        axial_dx = ((axial[1:, :-1] - axial[:-1, :-1]) + (axial[1:, 1:] - axial[:-1, 1:])) / (2.0 * width_x)
        axial_dy = ((axial[:-1, 1:] - axial[:-1, :-1]) + (axial[1:, 1:] - axial[1:, :-1])) / (2.0 * width_y)
        wavenumber = float(self.axial_wavenumber)
        shear_modulus = to_host(self._stiffness['c66']).astype(np.float64)
        stress_xz = shear_modulus * np.imag(axial_dx - wavenumber * centre[..., 0])
        stress_yz = shear_modulus * np.imag(axial_dy - wavenumber * centre[..., 1])
        window = system.window
        in_plane = to_host(self.fields.von_mises[window]).astype(np.float64)
        von_mises = np.sqrt(in_plane ** 2 + 3.0 * (stress_xz ** 2 + stress_yz ** 2))
        self.fields.von_mises[window] = xp.where(self._solid, xp.asarray(von_mises, dtype=DTYPE), 0.0)
        return np.abs(axial_centre) ** 2

    # --- base-class hooks -----------------------------------------------------

    def _new_fields(self, grid_shape):
        if len(grid_shape) != 2:
            raise ValueError(f'{self.system.label()} needs a 2D grid, got shape {grid_shape} (3D: solid_mechanics_3d)')
        return MechanicsFields2D(*grid_shape, self.system.xp)

    def _pml_copy_pairs(self):
        window_x, window_y = self.system.window
        x_range, y_range = (window_x.start, window_x.stop), (window_y.start, window_y.stop)
        return [pair for name in OUTPUT_ARRAYS
                for pair in edge_extension_views(getattr(self.fields, name), x_range, y_range)]

    def _assemble(self):
        """Element stiffness (stiffness.ElementStiffness: E / nu or the c_ij entries; c11 <= 0 is void) and the CSR
        assembly (rigid-mode check): plane strain / generalized plane strain C, plane stress the reduced C (sigma_zz =
        0), axisymmetric C with the hoop terms (orthotropic only); piezoelectric: also the host coupled operator with its
        electrode reduction."""
        stiffness = self._element_stiffness()
        self._stiffness = stiffness
        self._solid = stiffness.solid
        self._unit_axial_solve = None
        self._drop_harmonic_operators()
        self._harmonic_load = None   # held / fixed values of the new assembly
        c11, c12, c22, c66, c16, c26 = operator_coefficients(stiffness, self.out_of_plane == PLANE_STRESS)
        if self._axisymmetric:
            self.system.assemble(c11, c12, c22, c66, stiffness.solid,
                                 hoop=(stiffness['c13'], stiffness['c23'], stiffness['c33']))
        else:
            self.system.assemble(c11, c12, c22, c66, stiffness.solid, c16=c16 if stiffness.monoclinic else None,
                                 c26=c26 if stiffness.monoclinic else None)
        if self.piezoelectric:
            self._assemble_piezo()

    def _tensor_arrays(self):
        """{c_ij: window view of its material array, None where the array is not allocated (= the isotropic value)}."""
        materials = self.domain.materials
        names = set(materials.property_names())
        return {name: getattr(materials, name)[self.system.window] if name in names else None
                for name in STIFFNESS_TENSOR_ARRAYS}

    def _element_stiffness(self):
        """ElementStiffness of the current materials; ValueError for a c_ij set that is not positive definite (the
        block the formulation reads) and for c16 / c26 / c36 in an axisymmetric solid."""
        lame_lambda, mu, _ = self._element_lame()
        stiffness = element_stiffness(lame_lambda, mu, self._tensor_arrays(), self.system.dtype)
        check_plane_stiffness(stiffness, self.system.label, self._axisymmetric, self.out_of_plane == PLANE_STRAIN,
                              self.out_of_plane, model_check_of(self.domain))
        return stiffness

    def _assemble_piezo(self):
        """piezo.PiezoSystem of the current materials (e of the solid cells, eps_dc of every window cell) and
        electrodes; ValueError for a permittivity that is not positive definite."""
        system = self.system
        materials = self.domain.materials
        window = system.window
        solid = self._solid
        names = set(materials.property_names())
        self._piezo_coefficients = tuple(
            system.xp.where(solid, getattr(materials, name)[window], 0.0).astype(system.dtype) if name in names
            else system.xp.zeros(system.element_shape, dtype=system.dtype)
            for name in PIEZO_ARRAYS + PIEZO_OUT_OF_PLANE_ARRAYS)
        eps_xx, eps_yy, eps_xy = (getattr(materials, name)[window].astype(np.float64) for name in PERMITTIVITY_ARRAYS)
        indefinite = ~((eps_xx > 0.0) & (eps_yy > 0.0) & (eps_xx * eps_yy > eps_xy * eps_xy))
        if bool(indefinite.any()):
            raise ValueError(f'{system.label()}: {int(indefinite.sum())} window cell(s) have a static permittivity that '
                             'is not positive definite (need eps_dc_xx > 0, eps_dc_yy > 0 and eps_dc_xy^2 < eps_dc_xx '
                             'eps_dc_yy)')
        elastic = tuple(to_host(values).astype(np.float64) for values in operator_coefficients(self._stiffness, False))
        operator = coupled_operator(elastic, tuple(to_host(values).astype(np.float64)
                                                   for values in self._piezo_coefficients[:len(PIEZO_ARRAYS)]),
                                    tuple(to_host(values) for values in (eps_xx, eps_yy, eps_xy)),
                                    system.dx_window, system.dy_window)
        displacement_dofs, potential_dofs = interleaved_layout(operator.shape[0] // PIEZO_COMPONENTS)
        bloch = system.bloch
        if bloch is not None:   # a tied phi on a periodic side would contradict its periodic image
            on_periodic = bloch.on_periodic_faces
            for electrode in self._electrodes:
                if electrode.connection != 'voltage' and on_periodic[np.asarray(electrode.dofs) // PIEZO_COMPONENTS].any():
                    raise ValueError(f"{system.label()}: {electrode.connection} electrode '{electrode.name}' touches a "
                                     'periodic side: a tied potential there would contradict its periodic image (keep '
                                     'it inside the cell, or use connection voltage)')
        self._piezo_system = PiezoSystem(operator, self._electrodes, displacement_dofs, potential_dofs,
                                         np.array(to_host(system.held)), system.label,
                                         require_ground=bloch is None or bloch.trivial, planes=self.potential_planes())

    def _plane_potential_dofs(self, face) -> np.ndarray:
        """PotentialMirrors hook: phi on the nodes of an outer face."""
        nodes = np.zeros(self.system.node_shape, dtype=bool)
        nodes[FACE_NODES[face]] = True
        return node_potential_dofs(nodes)

    def _solve_system(self):
        """PCG of the plane-strain system; piezoelectric: the host SuperLU solve of the coupled system (u into the
        unknown, phi, reactions and electrode values kept); generalized plane strain: + the eps_zz terms."""
        if self.system.bloch is not None:
            raise ValueError(f'{self.system.label()}: periodic axes (a Bloch cell) on the rectangular-cell mesh are '
                             'solved by the eigenfrequency study only (no static periodic solve)')
        if self.out_of_plane == GENERALIZED_PLANE_STRAIN:
            self._solve_generalized()
            return
        if not self.piezoelectric:
            self.system.solve()
            return
        system = self.system
        xp = system.xp
        piezo_system = self._piezo_system
        solution, product = piezo_system.solve_static(to_host(system.load_full).astype(np.float64),
                                                      to_host(system.held_values).astype(np.float64),
                                                      self._piezo_counters, self._pyroelectric_load())
        nodes = solution.reshape(*system.node_shape, PIEZO_COMPONENTS)
        xp.copyto(system.unknown, xp.asarray(nodes[..., :DISPLACEMENT_COMPONENTS].reshape(-1), dtype=system.dtype))
        self._potential_nodes = xp.array(nodes[..., DISPLACEMENT_COMPONENTS], dtype=system.dtype)
        load = to_host(system.load_full).astype(np.float64).reshape(*system.node_shape, DISPLACEMENT_COMPONENTS)
        self._piezo_reaction = (product.reshape(*system.node_shape, PIEZO_COMPONENTS)[..., :DISPLACEMENT_COMPONENTS]
                                - load)
        self._electrode_values = piezo_system.electrode_values(solution, product)
        system.direct_solves += 1

    def _pyroelectric_load(self):
        """piezo.polarisation_load of P = p^S dT (in-plane) on every window element, None without a pyroelectric array
        or where P is 0; ValueError on non-finite values."""
        system = self.system
        materials = self.domain.materials
        names = [name for name in PYROELECTRIC_ARRAYS[:DISPLACEMENT_COMPONENTS] if name in materials.property_names()]
        if not names:
            return None
        rise = to_host(self._temperature_change()).astype(np.float64)
        polarisation = {name: to_host(getattr(materials, name)[system.window]).astype(np.float64) * rise
                        for name in names}
        if not all(np.isfinite(values).all() for values in polarisation.values()):
            raise ValueError(f'{system.label()}: the pyroelectric polarisation p dT is not finite')
        if not any(values.any() for values in polarisation.values()):
            return None
        return polarisation_load(*(polarisation.get(name, np.zeros(rise.shape)) for name in PYROELECTRIC_ARRAYS[:2]),
                                 to_host(system.dx_window), to_host(system.dy_window))

    def _solve_generalized(self):
        """Generalized plane strain eps_zz = e0 + e1 x + e2 y (the free terms of the bending setting) by superposition
        (generalized_plane_strain.py): the eps_zz = 0 solve plus unit-term solves kept until the next assembly; the
        axial force and both bending moments hold exactly for bilinear u. The kept load gains sum e_k f_k, so reactions
        stay K u - f."""
        system = self.system
        stiffness = self._stiffness
        system.solve()
        if self._unit_axial_solve is None:   # in-plane stress per unit eps_zz: c13, c23, c36
            self._unit_axial_solve = unit_strain_solves(
                system, (stiffness.entry('1', '3'), stiffness.entry('2', '3'), stiffness.entry('3', '6')),
                stiffness['c33'], self.bending_terms)
        _, _, beta_z, _ = self._thermal_coefficients()
        geometry = self._unit_axial_solve.geometry
        coefficients = solve_strain_terms(system, self._unit_axial_solve, beta_z * self._temperature_change(),
                                          self.axial_force, *self.bending_moments)
        self._axial_strain = terms_about_origin(geometry, coefficients)
        self._axial_strain_field = geometry.strain_field(coefficients)

    def _build_rhs(self):
        self.system.build_rhs(self._total_load())

    def _expansion_coefficients(self):
        """(alpha_xx, alpha_yy, alpha_zz) [1/K] per element in the solve dtype."""
        materials = self.domain.materials
        window = self.system.window
        dtype = self.system.dtype
        return tuple(getattr(materials, name)[window].astype(dtype) for name in ('alpha_xx', 'alpha_yy', 'alpha_zz'))

    def _thermal_coefficients(self, plane_stress=False):
        """(beta_x, beta_y, beta_z, beta_xy) [Pa/K] per element: the 3D thermal stress C : alpha per kelvin (z = the
        out-of-plane axis; axisymmetric: x = r, y = z, z = the hoop theta); plane_stress: beta_x / _y / _xy reduced by
        sigma_zz = 0."""
        return thermal_coefficients(self._stiffness, *self._expansion_coefficients(), plane_stress=plane_stress)

    def _out_of_plane_strain(self, strain_xx, strain_yy, shear, centre_x, temperature_change):
        """eps_zz per element: plane strain 0, plane stress the sigma_zz = 0 value (beta_z dT - c31 eps_xx - c32 eps_yy
        - c36 g) / c33, generalized plane strain e0 + e1 x + e2 y at the centres, axisymmetric the hoop u_r / r_c."""
        if self._axisymmetric:
            return centre_x / self.system.r_centres
        if self.out_of_plane == PLANE_STRESS:
            _, _, beta_z, _ = self._thermal_coefficients()
            return plane_stress_strain(self._stiffness, strain_xx, strain_yy, shear, beta_z * temperature_change)
        if self.out_of_plane == GENERALIZED_PLANE_STRAIN:
            return self._axial_strain_field
        return 0.0

    def _temperature_change(self):
        window = self.system.window
        return (self.fields.temperature_rise[window] + self.fields.temperature_rise_ext[window]).astype(
            self.system.dtype)

    def _total_load(self, thermal=True):
        """Nodal load [N/m; axisymmetric N]: features' tractions + body forces (applied + coupled, solid cells only) +
        (thermal) the thermal load integral of B^T C eps_th per element (plane stress: the reduced thermal stress beta_I
        - c_I3 beta_z / c33; axisymmetric: with the hoop part; monoclinic: with the shear part beta_xy)."""
        system = self.system
        xp = system.xp
        window = system.window
        dtype = system.dtype
        load = system.applied_load.copy()
        if thermal:
            beta_x, beta_y, beta_z, beta_xy = self._thermal_coefficients(plane_stress=self.out_of_plane == PLANE_STRESS)
            temperature_change = self._temperature_change()
            system.add_stress_load(load, beta_x * temperature_change, beta_y * temperature_change,
                                   beta_z * temperature_change if self._axisymmetric else None,
                                   stress_xy=beta_xy * temperature_change if self._stiffness.monoclinic else None)

        fields = self.fields
        for component, coupled in ((0, fields.body_force_x), (1, fields.body_force_y)):
            density = coupled[window].astype(dtype)
            if self._applied_body_force is not None:
                density += self._applied_body_force[component]
            system.add_volume_load(load[..., component], xp.where(self._solid, density, 0.0))
        return load

    def _write_outputs(self, thermal=True):
        """Displacement, strain, stress and von Mises at the cell centres of the window (0 in void cells; thermal False:
        dT = 0, a mode shape or a harmonic response; a shown guided mode adds u_z = its quadrature amplitude and strain_zz = k_z u_z, the phi
        = 0 values; the _zz outputs are the out-of-plane, axisymmetric the hoop components); the base step then
        edge-extends them into the PML."""
        system = self.system
        window = system.window
        solid = self._solid
        stiffness = self._stiffness
        centre, d_dx, d_dy = system.element_kinematics()
        strain_xx = d_dx[..., 0]
        strain_yy = d_dy[..., 1]
        shear = d_dy[..., 0] + d_dx[..., 1]   # engineering shear g = 2 strain_xy
        strain_xy = 0.5 * shear               # tensor shear strain
        axial = self._axial_nodes if not thermal else None
        temperature_change = self._temperature_change() if thermal else 0.0
        if axial is None:   # the out-of-plane (axisymmetric: hoop) strain of the condition
            u_z = 0.0
            strain_zz = self._out_of_plane_strain(strain_xx, strain_yy, shear, centre[..., 0], temperature_change)
        else:
            u_z = 0.25 * (axial[:-1, :-1] + axial[1:, :-1] + axial[:-1, 1:] + axial[1:, 1:])
            strain_zz = self.axial_wavenumber * u_z
        stress_xx, stress_yy, stress_zz, stress_xy = elastic_stress(stiffness, strain_xx, strain_yy, strain_zz, shear)
        if thermal:   # thermal False (modes, harmonic responses): dT = 0, so no C : alpha pass (launch-bound sweeps)
            beta_x, beta_y, beta_z, beta_xy = self._thermal_coefficients()
            stress_xx = stress_xx - beta_x * temperature_change
            stress_yy = stress_yy - beta_y * temperature_change
            stress_xy = stress_xy - beta_xy * temperature_change
            stress_zz = stress_zz - beta_z * temperature_change
        if self.out_of_plane == PLANE_STRESS:
            stress_zz = 0.0   # = the expression up to rounding
        electric = self._electric_outputs()
        if electric is not None:   # T_J -= e_kJ E_k (J = xx, yy, xy, zz: the e_k3 column only enters stress_zz)
            _, field_x, field_y = electric
            e11, e12, e16, e21, e22, e26, e13, e23 = self._piezo_coefficients
            stress_xx = stress_xx - (e11 * field_x + e21 * field_y)
            stress_yy = stress_yy - (e12 * field_x + e22 * field_y)
            stress_xy = stress_xy - (e16 * field_x + e26 * field_y)
            stress_zz = stress_zz - (e13 * field_x + e23 * field_y)
            for name, values in zip(ELECTRIC_OUTPUT_ARRAYS, electric):
                getattr(self.fields, name)[window] = values
        xp = system.xp
        von_mises = xp.sqrt(0.5 * ((stress_xx - stress_yy) ** 2 + (stress_yy - stress_zz) ** 2
                                   + (stress_zz - stress_xx) ** 2) + 3.0 * stress_xy ** 2)
        if thermal:
            alpha_xx, alpha_yy, alpha_zz = self._expansion_coefficients()
            elastic_strains = (strain_xx - alpha_xx * temperature_change, strain_yy - alpha_yy * temperature_change,
                               strain_zz - alpha_zz * temperature_change)   # axisymmetric: the hoop part
        else:
            elastic_strains = (strain_xx, strain_yy, strain_zz)
        outputs = {'u_x': centre[..., 0], 'u_y': centre[..., 1], 'u_z': u_z,
                   'u_abs': xp.sqrt(centre[..., 0] ** 2 + centre[..., 1] ** 2 + u_z ** 2),
                   'strain_xx': strain_xx, 'strain_yy': strain_yy, 'strain_xy': strain_xy,
                   'elastic_strain_xx': elastic_strains[0], 'elastic_strain_yy': elastic_strains[1],
                   'elastic_strain_zz': elastic_strains[2],
                   'stress_xx': stress_xx, 'stress_yy': stress_yy, 'stress_xy': stress_xy, 'stress_zz': stress_zz,
                   'von_mises': von_mises}
        for name, values in outputs.items():
            getattr(self.fields, name)[window] = xp.where(solid, values, 0.0)

    def _electric_outputs(self):
        """(phi [V], E_x, E_y [V/m]) at the window cell centres (mean of the 4 corners, E = -grad phi of the bilinear
        element) of the shown piezoelectric solve / mode; None without one."""
        potential = self._potential_nodes if self.piezoelectric else None
        if potential is None:
            return None
        system = self.system
        south_west, south_east = potential[:-1, :-1], potential[1:, :-1]
        north_east, north_west = potential[1:, 1:], potential[:-1, 1:]
        centre = 0.25 * (south_west + south_east + north_east + north_west)
        field_x = -((south_east - south_west) + (north_east - north_west)) / (2.0 * system.dx_device[:, None])
        field_y = -((north_west - south_west) + (north_east - south_east)) / (2.0 * system.dy_device[None, :])
        return centre, field_x, field_y


# --- physics drives (solver_hooks.PhysicsDriveSolver: brillouin_scattering): the rules of every mesh kind ---
# (SolidMechanicsPhysics and solver_fem.SolidMechanicsFEMPhysics call these through PhysicsDriveHooks; their bound
# state holds ((drive, first column, count), ...) and W (k, n_unknowns) complex128 read-only: row 0 is the harmonic
# load, every row a functional)
def checked_physics_drive(drive, label):
    """The drive of a brillouin_scattering apply; TypeError unless it is a brillouin_drive.BrillouinDrive."""
    if not isinstance(drive, BrillouinDrive):
        raise TypeError(f'{label}: a physics drive is a brillouin_drive.BrillouinDrive, got {type(drive).__name__}')
    return drive


def refuse_drive_loads(label, loaded, held) -> None:
    """ValueError when `loaded` dofs carry a dead load (tractions, body forces) or `held` dofs a prescribed displacement
    != 0 beside the physics drives (the FDT readout takes the drive as the only load)."""
    if loaded:
        raise ValueError(f'{label}: a physics drive (brillouin_scattering) is the only load of the frequency '
                         f'response, but tractions / body forces load {loaded} dofs: disable them (the FDT readout '
                         'takes the drive as the only load)')
    if held:
        raise ValueError(f'{label}: a physics drive (brillouin_scattering) needs held displacements of 0, but '
                         f'{held} dofs are prescribed != 0: hold them at 0 (supports) or drop the prescribed '
                         'displacement')


def bind_drive_columns(drives, inputs, physics_by_name, progress, n_unknowns, label) -> tuple:
    """(((drive, first column, count), ...), W, [(log level, text)]) of every drive's bind on the solid's inputs
    (brillouin_drive.SolidDriveInputs / CellDriveInputs) against the solved physics: W (k, n_unknowns) complex128,
    read-only, the drives' columns in order (one array: no copy for one drive); ValueError for columns of another
    shape. Contract: a drive's bind hands its returned columns over to the solid (n_columns x n_unknowns x 16 B, never
    copied): with one drive that very array becomes W and is frozen in place (writeable False), so a drive must
    neither keep a writable reference to it nor rewrite it after bind."""
    bound, blocks, messages, start = [], [], [], 0
    for drive in drives:
        columns, lines = drive.bind(inputs, physics_by_name, progress)
        if columns.ndim != 2 or columns.shape[1] != n_unknowns or not len(columns):
            raise ValueError(f'{label}: drive {drive.name} returned columns of shape {columns.shape}, expected '
                             f'(k >= 1, {n_unknowns}) (a bug)')
        bound.append((drive, start, len(columns)))
        blocks.append(columns)
        start += len(columns)
        messages.extend(lines)
    # booked (estimate): the columns, kept as the load and the functional weights (one array, no copy for one drive)
    weights = blocks[0] if len(blocks) == 1 else np.concatenate(blocks)
    del blocks
    weights.flags.writeable = False
    if len(weights) > 1:
        messages.append(('info', f'{label}: {len(weights)} drive columns: one factorisation and '
                                 f'{len(weights) - 1} extra solves on it per frequency'))
    return tuple(bound), weights, messages


def refuse_reduced_drive_columns(label, method, n_columns) -> None:
    """ValueError for a reduced sweep (adaptive / modal: one load) with more than one bound drive column."""
    if n_columns > 1:
        raise ValueError(f"{label}: sweep_method '{method}' reduces one load, but its physics drives have "
                         f"{n_columns} columns (scan positions x azimuthal parts): use sweep_method 'direct'")


def record_drive_columns(harmonic, bound, weights, frequency, omega, label) -> int:
    """Readouts w_s^H u_s of every bound column at omega [rad/s] after the main solve of the HarmonicSystem (functionals
    W): the first from its last_functionals, the others by solve_columns on its factor (direct sweeps only); each drive
    records its slice -> the extra columns solved (the solid's column_solves counter)."""
    readouts = np.empty(len(weights), dtype=np.complex128)
    readouts[0] = harmonic.last_functionals[0]
    extra = 0
    if len(weights) > 1:
        if harmonic.reduced_model is not None:
            raise ValueError(f'{label}: {len(weights)} drive columns need sweep_method direct')
        # booked (estimate): one column's free rhs and solution at a time (complex128)
        readouts[1:] = harmonic.solve_columns(omega, weights[1:], np.arange(1, len(weights)))
        extra = len(weights) - 1
    for drive, start, count in bound:
        drive.record(frequency, readouts[start:start + count])
    return extra
