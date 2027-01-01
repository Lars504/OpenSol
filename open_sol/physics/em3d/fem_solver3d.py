"""FEMResonancePhysics3D: em_fdfd_3d on a 'tetrahedra' mesh: the PhysicsSolver around
fem3d.FEMPhysics3D with per-element materials read from the TetrahedronDomain's MaterialGrid at every assembly, the
eigenfrequency study hooks of FDFDPhysics3D, the frequency_domain hook (driven solves with volume sources and
attached boundary terms, S matrices per frequency) and FEMRenderer3D (point samples for the Session)."""
# Materials per element at omega (host): eps_xx / eps_yy / eps_r (eps_r for an unallocated component) - j sigma_e /
# (omega eps0) + each pole's chi on its element mask, mu_r - j sigma_m / (omega mu0), PEC = the union of the pec_domain
# element masks (their elements and every dof they touch drop out). Subpixel smoothing and conformal boundaries do not
# apply (schema: element meshes follow the outlines; gmsh conforms to the 3D objects, sheets and CAD solids).
# Off-diagonal permittivity (fem_tensor3d.TENSOR_ARRAYS, real, no dispersion; allocated only when a material sets them):
# _element_tensors, read beside the diagonal at every assembly. A coupling may add changes to the symmetric entries
# (slots SHEAR_SHIFT_SLOTS: solid_em_strain_optic_3d); they are kept apart from the materials' own arrays
# (_coupled_shear), since mirror planes and port faces judge the two differently (fem_tensor3d header).
# Driven records: per solved omega the DrivenSolve3D outputs without the column solutions (S matrix, source powers,
# outgoing waves of the sources column, term extras), kept for the feature results of every wavelength; the column
# solutions of the last solve only (the shown field; snapshots keep host copies through solution_state).
# Absorbed power (fem_absorption3d): every driven solve integrates the losses of all its columns (absorption, float64
# per element and column); the shown driven column's density [W/m^3] is the renderer's absorbed_power and the EM loss
# protocol's take_absorbed_power (em_heat_joule, photogeneration: the sources column after a solve, else the first
# excitation; a resonance has none). Region totals of the absorbed_power_total features go into the driven record
# ('absorbed'), the sources column's em_power_balance (worst over the solves) into conservation_records.
# Coupled wavelength scan (model.study _run_coupled_wavelengths): the omega setter moves the target and step() then
# solves the driven problem whenever omega or the materials changed since the last solve; without the setter step()
# does nothing (the eigenfrequency and frequency_domain hooks solve). A shown generated harmonic or mixing channel keeps
# the pump column's absorbed power (their own losses are not built).
# Beam envelope (set_beam_envelope, fem_envelope3d) and generated harmonics (add_nonlinear_medium /
# add_harmonic_generation, fem_nonlinear3d): after a pump frequency's monitors, every harmonic_generation solves its
# polarisation at n omega (fem3d.solve_generated, twin boundary terms) and records it under driven_records[omega]
# ['harmonics'][label]; only envelope_safe monitors run under an envelope, and the error indicator refuses it.
# Nonlinear mixing (add_nonlinear_mixing, fem_mixing3d): after the monitors and before the harmonic generations (which
# refactorise the pump's 'driven' factor slot), every nonlinear_mixing iterates its channels on the kept pump channel
# (solve_driven(keep_channel=True)) and its own factor slots and records under driven_records[omega]['mixing'][label];
# the pump channel is dropped after the frequency. Mirror faces and Bloch k != 0 are refused for both features.
# Inverse design (add_design_region / add_objective, fem_design3d / fem_adjoint3d): solve_design (the optimization
# study's DesignAdjointSolver hook) runs solve_harmonic_adjoint per design wavelength: the driven solve keeps its
# channel, the adjoint solve runs on its factor before _after_driven (whose mixings / harmonics may refactorise the
# 'driven' slot), then the usual records; the objectives are driven monitors (recorded in every driven study).
import math
import time

import numpy as np

from ...core.backend import to_host
from ...core.constants import C0, DTYPE, TETRAHEDRON_MESH
from ...core.iteration_log import IterationStream, active_log
from ...core.model_check import model_check_of
from ...core.solver_base import PhysicsSolver
from ...fem.mesh3d import POOR_RADIUS_RATIO
from ..em.materials import check_pole, material_solution_state, restore_material_solution
from ..em.resonance_shifts import MultiShiftResonances
from ..em.wavelength_rerun import WavelengthRerun
from .fem3d import FEMPhysics3D
from .fem_absorption3d import element_losses, power_balance_record
from .fem_adjoint3d import OBJECTIVE_UNITS_3D, adjoint_gradient, is_objective_3d, solve_design
from .fem_driven3d import SOURCES_COLUMN, PointDipole3D, VolumeCurrent3D
from .fem_driven_terms3d import DrivenMonitor3D
from .fem_far_field3d import port_incident_power
from .fem_nonlinear3d import (HarmonicGeneration3D, NonlinearMedium3D, NonlinearPolarizationSource3D,
                              boundary_config_issue, harmonic_wavelength)
from .fem_indicator3d import nedelec_error_indicator
from .fem_mixing3d import NonlinearMixing3D
from .fem_tensor3d import GYRATION_ARRAYS_3D, SHEAR_ARRAYS, SHEAR_SHIFT_SLOTS, TENSOR_ARRAYS, tensor_materials
from .physics3d import MATERIAL_ARRAYS, StaticEM3DContract, complex_cell_materials
from .renderer_fem3d import FEMRenderer3D

_AXIS_VECTORS = {'x': (1.0, 0.0, 0.0), 'y': (0.0, 1.0, 0.0), 'z': (0.0, 0.0, 1.0)}


class FEMResonancePhysics3D(MultiShiftResonances, WavelengthRerun, StaticEM3DContract, PhysicsSolver):
    """3D resonances and driven solves on a fem.domain3d.TetrahedronDomain (BoundaryConfig3D faces cpml / pec / pmc /
    mirrors / periodic with Bloch k on matching mesh sides): solve_eigenfrequencies / select_resonance as
    FDFDPhysics3D; solve_harmonic(omega) of the frequency_domain study with add_dipole / add_volume_current sources and
    add_boundary_term terms (ports, impedances: fem_driven_terms3d); PEC and dispersive poles on per-element masks,
    permittivity slots for the thermo-optic coupling; the absorbed power of the driven solves (take_absorbed_power,
    add_absorption_region, conservation_records) and a settable omega with step() for the coupled wavelength scan
    (module header)."""

    counts_undamped_poles = True   # index couplings: n0 with chi(omega) of the undamped poles (em.index_reference)

    name = 'em'
    type_label = 'em_fdfd_3d'

    def __init__(self, domain, boundary_config, wavelength=1.55e-6, eigen_solver=None, element_order=2,
                 linear_solver=None):
        if domain.grid_kind != TETRAHEDRON_MESH:
            raise ValueError('FEMResonancePhysics3D needs a fem.domain3d.TetrahedronDomain (a tetrahedra mesh); '
                             'tensor grids take FDFDPhysics3D')
        boundary_config.validate()
        self.domain = domain
        self.xp = domain.xp
        self.boundary_config = boundary_config
        self.pec_masks = []            # run-backend bool (n_elements,) PEC element masks
        self.dispersive_regions = []   # [(pole, None, run-backend bool (n_elements,) mask)]
        self._coupled_shear = {}       # SHEAR_ARRAYS name -> host float32 (n_elements,) change by a coupling
        self.finalize_warnings = []
        self._shell_noted = False
        self.runtime_warnings = []     # the study logs entries appended during a run (driven size warnings)
        self.eigen_solve = None
        self.selected_resonance = None
        self.driven_shown = False      # the renderer shows a driven column (fem.shown_column)
        self.driven_records = {}       # omega [rad/s] -> driven record (module header)
        self.driven_monitors = []      # fem_driven_terms3d.DrivenMonitor3D: record(fem, solve) after each driven solve
        self.host_factor_bytes = None
        self.last_driven_info = None   # DrivenSolve3D.info of the last driven solve
        self.enable_q_accum = False    # EM loss protocol flag (runner); every driven solve integrates its losses
        self.absorption = None         # fem_absorption3d.ElementLosses3D of the last driven solve
        self.absorption_regions = {}   # absorbed_power_total label -> (host bool (n_elements,) mask or None, factor)
        self.state_revision = 0        # shown-field changes (coupling_term.state_revisions: a new q_abs to transfer)
        self.n_power_balances = 0      # driven solves with a judged em_power_balance record
        self._power_balance = None     # worst em_power_balance record (or the first skip) since the build
        self._shown_absorbed = None    # host float32 (n_elements,) [W/m^3] of the shown driven column, None otherwise
        self._q_abs = None             # run-backend float32 copy handed out by take_absorbed_power
        self._q_abs_revision = None    # state_revision _q_abs was copied at
        self._volumes = None           # host float64 affine element volumes (density = power / volume)
        self._coupled_scan = False     # the omega setter was used: step() solves (module header)
        self._solution_current = False   # the last driven solve is of the current omega and materials
        self._absorption_counters = {'absorption_passes': 0, 'absorption_seconds': 0.0}
        self.nonlinear_media = []      # fem_nonlinear3d.NonlinearMedium3D (chi2_medium / chi3_medium)
        self.harmonic_generations = []   # fem_nonlinear3d.HarmonicGeneration3D, solved after every pump frequency
        self.last_generated_info = {}  # generation label -> DrivenSolve3D.info of its last harmonic solve
        self.nonlinear_mixings = []    # fem_mixing3d.NonlinearMixing3D, iterated after every pump frequency
        self.design_regions = []       # design_density.ElementDesignRegion (inverse design: fem_design3d)
        self.objectives = []           # fem_adjoint3d objectives (also driven monitors: recorded every solve)
        self._sensitivity = None       # EpsSensitivity of the last solve_design
        self.fem = FEMPhysics3D(domain.mesh, boundary_config, materials=self._element_materials,
                                element_order=element_order, wavelength=wavelength, eigen_solver=eigen_solver,
                                linear_solver=linear_solver, tensor_materials=self._element_tensors)
        self.fem.model_check = model_check_of(domain)

    @property
    def omega(self) -> float:
        """Target angular frequency [rad/s] (the wavelength setting; the coupled wavelength scan sets it)."""
        return self.fem.omega

    @omega.setter
    def omega(self, omega):
        """Coupled wavelength scan: the next step() solves the driven problem at omega [rad/s] (module header)."""
        omega = float(omega)
        if not (math.isfinite(omega) and omega > 0.0):
            raise ValueError(f'{type(self).__name__} omega must be finite and > 0 [rad/s], got {omega!r}')
        self._set_omega(omega)
        self._coupled_scan = True

    def _set_omega(self, omega):
        """A new omega; not the start of a coupled scan (WavelengthRerun: the wavelength setting)."""
        if omega != self.fem.omega:
            self.fem.omega = omega
            self.fem.system = None   # the eigen assembly belongs to the old target (driven systems are keyed by omega)
            self._solution_current = False

    def _clear_records(self):
        self.driven_records = {}
        for item in (*self.fem.boundary_terms, *self.driven_monitors, *self.harmonic_generations,
                     *self.nonlinear_mixings):
            item.clear()

    def _forget_solves(self):
        self._coupled_scan = self._solution_current = self.driven_shown = False
        self._power_balance = self.absorption = self._shown_absorbed = self._sensitivity = None
        self.last_driven_info = None
        self.n_power_balances = 0
        self.last_generated_info = {}
        self.state_revision += 1

    @property
    def order(self) -> int:
        """Nedelec degree (1 / 2): the element order the adaptive refinement sizes by (study_adaptation)."""
        return self.fem.element_order

    @property
    def linear_solver(self):
        """The 'linear' role's SparseDirectSolver of the driven solves (a private host SuperLU one in scripts)."""
        return self.fem.linear_solver

    # ---- PhysicsSolver contract (+ StaticEM3DContract) ----
    def finalize(self):
        """finalize_warnings = a note on slivers (TetrahedronQuality.n_poor: radius ratio below POOR_RADIUS_RATIO and an
        obtuse dihedral angle); ValueError for repeated boundary-term / source labels."""
        self.fem.driven_labels()
        quality = self.domain.mesh.quality
        self.finalize_warnings = [] if not quality.n_poor else [
            f'{quality.n_poor:,} of {self.domain.n_elements:,} tetrahedra have a radius ratio below '
            f'{POOR_RADIUS_RATIO:g} and an obtuse dihedral angle (smallest ratio {quality.smallest:.3g}): such '
            'slivers worsen the conditioning and the accuracy; check thin gaps in the geometry or set h_min']

    @property
    def objective_unit(self) -> str:
        """Unit of J of the adjoint objectives: 'W' (port power), 'V^2/m^2' (field intensity); '' when mixed."""
        units = {OBJECTIVE_UNITS_3D[item.quantity] for item in self.objectives}
        return units.pop() if len(units) == 1 else ('W' if not units else '')

    def inject_source(self, name, array):
        """The permittivity slots of EM3DSlots.inject_source and the shear slots (SHEAR_SHIFT_SLOTS: eps_xy_shift, ..):
        the change of a symmetric off-diagonal entry per element, copied, replacing the slot's last one."""
        shear = SHEAR_SHIFT_SLOTS.get(name)
        if shear is None:
            super().inject_source(name, array)
            return
        values = np.array(to_host(array), dtype=np.float32)
        if values.shape != (self.domain.n_elements,):
            raise ValueError(f"em_fdfd_3d: slot '{name}' needs one value per element ({self.domain.n_elements},), got "
                             f'shape {values.shape}')
        self._coupled_shear[shear] = values
        self.materials_changed((shear,))

    def coupled_shear(self) -> dict:
        """{'eps_xy' | 'eps_xz' | 'eps_yz': host float32 (n_elements,)} changes the shear slots hold (read-only by
        convention; {} without a coupling into them)."""
        return dict(self._coupled_shear)

    def materials_changed(self, names):
        if not set(MATERIAL_ARRAYS + TENSOR_ARRAYS).isdisjoint(names):
            self.fem.invalidate()
            self._solution_current = False

    def step(self, t=None, dt=None):
        """Coupled wavelength scan (after the omega setter): the driven solve at omega when omega or the materials
        changed since the last solve; nothing otherwise (module header)."""
        if self._coupled_scan and not self._solution_current:
            self.solve_harmonic(self.fem.omega)

    # ---- EM loss protocol (coupling/definitions.py header) ----
    def take_absorbed_power(self, merge_previous: bool = False):
        """Absorbed power density [W/m^3] of the shown driven column (float32 run backend (n_elements,), element-exact
        losses over the affine element volume: fem_absorption3d), overwritten by the next solve; None before a driven
        solve or while a resonance is shown. merge_previous is ignored (no accumulation window)."""
        if self._shown_absorbed is None:
            return None
        if self._q_abs is None or self._q_abs_revision != self.state_revision:
            xp = self.xp
            if self._q_abs is None:
                self._q_abs = xp.zeros(self.domain.n_elements, dtype=DTYPE)
            xp.copyto(self._q_abs, xp.asarray(self._shown_absorbed, dtype=DTYPE))
            self._q_abs_revision = self.state_revision
        return self._q_abs

    @property
    def shown_absorbed(self):
        """Host float32 (n_elements,) absorbed power density [W/m^3] of the shown driven column (read-only by
        convention), None while a resonance or nothing is shown (renderer_fem3d absorbed_power)."""
        return self._shown_absorbed

    def element_volumes(self) -> np.ndarray:
        """Host float64 (n_elements,) affine element volumes [m^3] (kept: the mesh does not change)."""
        if self._volumes is None:
            self._volumes = np.asarray(self.domain.mesh.volumes(), dtype=np.float64)
        return self._volumes

    def add_absorption_region(self, label, mask=None, mirror_factor=1.0):
        """absorbed_power_total feature: total absorbed power [W] per solved column inside a host bool per-element mask
        (None: the whole model) times mirror_factor (the images it joins), recorded per frequency in the driven
        record's 'absorbed' -> label."""
        label = str(label)
        if label in self.absorption_regions:
            raise ValueError(f"absorbed power region '{label}' is already attached")
        if mask is not None:
            mask = np.asarray(to_host(mask), dtype=bool)
            if mask.shape != (self.domain.n_elements,):
                raise ValueError(f"absorbed power region '{label}': mask {mask.shape} does not match the "
                                 f'{self.domain.n_elements} elements')
        mirror_factor = float(mirror_factor)
        if not (math.isfinite(mirror_factor) and mirror_factor >= 1.0):
            raise ValueError(f"absorbed power region '{label}': mirror_factor must be >= 1, got {mirror_factor!r}")
        self.absorption_regions[label] = (mask, mirror_factor)
        return label

    def conservation_records(self):
        """ConservationSolver: the worst em_power_balance of the driven solves' sources columns since the build
        (fem_absorption3d.power_balance_record), or why none was judged; [] before any driven solve."""
        record = self._power_balance
        if record is None:
            return []
        record = dict(record)
        if 'skipped' not in record:
            record['terms'] = {**record['terms'], 'solves_checked': self.n_power_balances}
        return [record]

    def _note_absorption(self, solve):
        """Losses of every column of a driven solve (absorption), the sources column's power balance and the region
        totals of the frequency (driven record 'absorbed')."""
        started = time.perf_counter()
        fem = self.fem
        self.absorption = losses = element_losses(fem, solve.solutions, solve.omega, solve.labels, fem.boundary_terms,
                                                  envelope=solve.info.get('wave_vector') is not None)
        record = power_balance_record(losses, solve, fem.pml.active)
        previous = self._power_balance
        if 'skipped' in record:
            if previous is None:
                self._power_balance = record
        else:
            self.n_power_balances += 1
            if previous is None or 'skipped' in previous or record['residual'] > previous['residual']:
                self._power_balance = record
        self._absorption_counters['absorption_passes'] += 1
        self._absorption_counters['absorption_seconds'] += time.perf_counter() - started
        return {label: {column: factor * float(total) for column, total in zip(losses.labels, losses.totals(mask))}
                for label, (mask, factor) in self.absorption_regions.items()}

    def _show_absorbed(self):
        """_shown_absorbed = the density of the shown driven column (None for a resonance or before a solve); a new
        shown field (state_revision)."""
        column = self.fem.shown_column
        if self.driven_shown and column is not None and self.absorption is not None:
            self._shown_absorbed = self.absorption.density(column, self.element_volumes()).astype(np.float32)
        else:
            self._shown_absorbed = None
        self.state_revision += 1

    def renderer(self):
        return FEMRenderer3D(self)

    def work_counters(self) -> dict:
        """Assemblies and their host seconds, driven solves (+ a private eigen / linear solver's counters), the free
        dofs."""
        counters = self.fem.work_counters()
        counters.update(self._absorption_counters)
        if self.fem.design_systems is not None:
            counters.update(self.fem.design_systems.counters)
        if self.nonlinear_mixings:
            for name in ('sweeps', 'channel_solves', 'jacobian_products'):
                counters[f'mixing_{name}'] = sum(mixing.counters[name] for mixing in self.nonlinear_mixings)
        if self.fem.system is not None:
            counters['unknowns'] = int(len(self.fem.system.free))
        elif self.fem.driven is not None:
            counters['unknowns'] = int(self.fem.driven.info['unknowns'])
        return counters

    @property
    def has_shown_field(self) -> bool:
        """A selected resonance or a driven column is shown (the renderer samples it; zeros otherwise)."""
        return self.selected_resonance is not None or self.driven_shown

    # ---- model items ----
    def add_pec(self, window, mask):
        """PEC elements on a run-backend bool per-element mask (window: all elements)."""
        self.pec_masks.append(mask)
        self.fem.invalidate()

    def set_resonance_region(self, region):
        """resonance_table selection: an eigenfrequency.ResonanceRegion with one bool per element (FEMPhysics3D
        reports the share on the dofs those elements touch and drops resonances below region.min_fraction)."""
        if region.cells.shape != (self.domain.n_elements,):
            raise ValueError(f'resonance region cells {region.cells.shape} do not match the {self.domain.n_elements} '
                             'elements')
        self.fem.resonance_region = region

    def set_min_q_factor(self, value):
        """The eigen solve leaves out decaying resonances of a lower quality factor and searches on (0: none)."""
        self.fem.min_q_factor = float(value)

    def set_subpixel_smoothing(self, geometry):
        """Ignored: element meshes follow the material outlines (schema refuses it on tetrahedra)."""
        return

    def add_dispersive(self, pole, window, mask):
        """Drude / Lorentz pole on a per-element bool mask (window: all elements); the arrays are its background."""
        check_pole(pole)
        self.dispersive_regions.append((pole, None, mask))
        self.fem.invalidate()

    def add_boundary_term(self, term):
        """Attach a fem_driven_terms3d.DrivenBoundaryTerm3D (feature applies of ports / impedances call this at build;
        labels unique per physics) -> the term."""
        return self.fem.add_boundary_term(term)

    def add_driven_monitor(self, monitor):
        """Attach a fem_driven_terms3d.DrivenMonitor3D (feature applies of far fields call this at build) -> it."""
        if not isinstance(monitor, DrivenMonitor3D):
            raise TypeError(f'add_driven_monitor needs a DrivenMonitor3D, got {type(monitor).__name__}')
        self.driven_monitors.append(monitor)
        return monitor

    def set_beam_envelope(self, envelope):
        """Solve every driven frequency as a beam envelope (fem_envelope3d.BeamEnvelope3D, FEMPhysics3D.set_envelope)
        from the build on."""
        self.fem.set_envelope(envelope)

    def add_nonlinear_medium(self, medium):
        """Attach a fem_nonlinear3d.NonlinearMedium3D (chi2_medium / chi3_medium applies) -> it."""
        if not isinstance(medium, NonlinearMedium3D):
            raise TypeError(f'add_nonlinear_medium needs a NonlinearMedium3D, got {type(medium).__name__}')
        self.nonlinear_media.append(medium)
        return medium

    def add_harmonic_generation(self, generation):
        """Attach a fem_nonlinear3d.HarmonicGeneration3D (harmonic_generation apply; labels unique among them) -> it."""
        if not isinstance(generation, HarmonicGeneration3D):
            raise TypeError(f'add_harmonic_generation needs a HarmonicGeneration3D, got {type(generation).__name__}')
        if any(other.label == generation.label for other in self.harmonic_generations):
            raise ValueError(f"harmonic generation label '{generation.label}' is already used")
        issue = boundary_config_issue(self.boundary_config)
        if issue is not None:
            raise ValueError(f"harmonic generation '{generation.label}': {issue}")
        self.harmonic_generations.append(generation)
        return generation

    def add_nonlinear_mixing(self, mixing):
        """Attach a fem_mixing3d.NonlinearMixing3D (nonlinear_mixing apply; labels unique among them) -> it; ValueError
        with mirror faces / Bloch k != 0 or the nedelec_krylov solver."""
        if not isinstance(mixing, NonlinearMixing3D):
            raise TypeError(f'add_nonlinear_mixing needs a NonlinearMixing3D, got {type(mixing).__name__}')
        if any(other.label == mixing.label for other in self.nonlinear_mixings):
            raise ValueError(f"nonlinear mixing label '{mixing.label}' is already used")
        issue = boundary_config_issue(self.boundary_config) or self.fem.mixing_solver_issue()
        if issue is not None:
            raise ValueError(f"nonlinear mixing '{mixing.label}': {issue}")
        self.nonlinear_mixings.append(mixing)
        return mixing

    def add_dipole(self, x, y, z, axis, current_moment, phase=0.0, label='dipole'):
        """Driven point dipole of moment I l [A m] along axis 'x' / 'y' / 'z' at (x, y, z) [m], phase [deg]
        (fem_driven3d.PointDipole3D: the em_fdtd_3d dipole_source amplitude and sign)."""
        if axis not in _AXIS_VECTORS:
            raise ValueError(f"dipole axis must be 'x', 'y' or 'z', got {axis!r}")
        return self.fem.add_source(PointDipole3D((x, y, z), _AXIS_VECTORS[axis], current_moment, phase=phase,
                                                 label=label))

    def add_volume_current(self, mask, current_density, label='current'):
        """Driven uniform current density (3,) [A/m^2] (complex: per-component phases; FDTD sign) on a run-backend
        bool per-element mask (fem_driven3d.VolumeCurrent3D)."""
        return self.fem.add_source(VolumeCurrent3D(np.asarray(to_host(mask), dtype=bool), current_density,
                                                   label=label))

    # ---- eigenfrequency study ----
    def solve_eigenfrequencies(self, n_resonances):
        """eigenfrequency study hook: FEMPhysics3D.solve_eigenfrequencies on the current materials -> EigenSolve."""
        self.eigen_solve = None
        self.selected_resonance = None
        self.driven_shown = False
        self.eigen_solve = self.fem.solve_eigenfrequencies(n_resonances, shift_request=self.shift_request)
        self.host_factor_bytes = self.eigen_solve.info['factor_host_bytes']
        self._note_shell_issue()
        self._show_absorbed()
        return self.eigen_solve

    def _note_shell_issue(self):
        """The FEM's shell_issue (a PML shell too coarse for the wave) into runtime_warnings, once."""
        text = self.fem.shell_issue
        if text and not self._shell_noted:
            self._shell_noted = True
            self.runtime_warnings.append(f'em_fdfd_3d on tetrahedra: {text}')

    def mode_shape(self, resonance):
        """ModeShapeSolver hook (em.resonance_mode_shape): sqrt(|eps|) E at the degree-2 quadrature points of the window
        elements."""
        from ...fem.quadrature3d import tetrahedron_rule
        from ...fem.sampling3d import nedelec_at_reference
        from .absorbed_light import resonance_coefficients
        fem, rule = self.fem, tetrahedron_rule(2)
        mesh, count = fem.mesh, len(rule.points)
        eps, _, pec = fem.element_materials(fem.omega)
        elements = np.flatnonzero(np.asarray(mesh.window_elements(), dtype=bool) & ~np.asarray(pec, dtype=bool))
        repeated = np.repeat(elements, count)
        field, _ = nedelec_at_reference(fem.dofs, resonance_coefficients(fem, resonance), repeated,
                                        np.tile(rule.points, (len(elements), 1)))
        corners = mesh.points[mesh.tets[elements]]
        points = corners[:, :1] + np.einsum('qc,kcd->kqd', rule.points, corners[:, 1:] - corners[:, :1])   # straight
        return (points.reshape(-1, 3), np.sqrt(np.abs(np.asarray(eps)[repeated])) * field,
                np.repeat(mesh.volumes(elements) / count, count))

    def select_resonance(self, number):
        """Show resonance `number` (1-based) of the last solve (the renderer samples its Nedelec field)."""
        self.fem.select_resonance(number)
        self.selected_resonance = number
        self.driven_shown = False
        self._show_absorbed()

    # ---- frequency_domain study (solver_hooks.HarmonicSolver) ----
    def solve_harmonic(self, omega):
        """frequency_domain hook: FEMPhysics3D.solve_driven at omega [rad/s] (every source and excitation on one
        factor); shows column 0, integrates the absorbed power of every column (module header) and records the
        frequency's S matrix / source powers / region totals (driven_records)."""
        self.selected_resonance = None
        self.driven_shown = False
        if self.fem.envelope is not None:
            unsafe = [monitor.label for monitor in self.driven_monitors if not monitor.envelope_safe]
            if unsafe:
                raise ValueError(f'driven monitors {unsafe} read the field itself (voltages, far fields), which the '
                                 'beam envelope does not give (fem_envelope3d header); remove them or the '
                                 'beam_envelope')
        self.absorption = None
        solve = self.fem.solve_driven(omega, keep_channel=bool(self.nonlinear_mixings))
        try:
            return self._after_driven(omega, solve)
        finally:
            self.fem.release_channel()

    def _after_driven(self, omega, solve):
        """Records, monitors, nonlinear mixings and harmonic generations of the frequency's pump solve."""
        self.driven_shown = True
        self._solution_current = float(omega) == self.fem.omega
        absorbed = self._note_absorption(solve)
        self._show_absorbed()
        self.host_factor_bytes = solve.info['factor_host_bytes']
        self.last_driven_info = dict(solve.info)
        self._note_shell_issue()
        for warning in solve.info['warnings']:   # size rule: once per run
            if warning not in self.runtime_warnings:
                self.runtime_warnings.append(warning)
        self.driven_records[float(omega)] = {
            'labels': solve.labels, 'scattering': solve.scattering, 'source_powers': dict(solve.source_powers),
            'outgoing': None if solve.outgoing is None else dict(solve.outgoing),
            'term_results': dict(solve.term_results), 'absorbed': absorbed}
        raised = list(solve.info.get('term_warnings', ()))
        for monitor in self.driven_monitors:   # far fields: the column solutions exist only now
            monitor.record(self.fem, solve)
            raised += [f'{monitor.label}: {text}' for text in monitor.take_warnings()]
        mixings = {}
        for mixing in self.nonlinear_mixings:   # before the harmonics: they refactorise the pump's factor slot
            mixings[mixing.label] = self._solve_mixing(mixing, solve)
            info = mixing.last_info
            raised += list(info['term_warnings'])
            for warning in info['warnings']:   # size rule: once per run
                if warning not in self.runtime_warnings:
                    self.runtime_warnings.append(warning)
        if mixings:
            self.driven_records[float(omega)]['mixing'] = mixings
        self.fem.release_channel()
        harmonics = {}
        for generation in self.harmonic_generations:   # after the monitors: they read the pump columns
            harmonics[generation.label], generated = self._solve_generation(generation, solve)
            raised += list(generated.info.get('term_warnings', ()))
            for warning in generated.info['warnings']:   # size rule: once per run
                if warning not in self.runtime_warnings:
                    self.runtime_warnings.append(warning)
        if harmonics:
            self.driven_records[float(omega)]['harmonics'] = harmonics
        # term / monitor warnings (port mode tracking, degenerate modes, ...): one entry per frequency, logged by the
        # study after this wavelength (model.study _SolverWarnings reads runtime_warnings)
        wavelength = f'{2.0 * math.pi * C0 / float(omega) * 1e9:.6g} nm'
        self.runtime_warnings.extend(f'{wavelength}: {text}' for text in raised)
        return solve

    def _solve_mixing(self, mixing, solve) -> dict:
        """The record of one nonlinear_mixing at the pump solve (fem_mixing3d.NonlinearMixing3D.solve), each sweep /
        Newton step logged to the iteration log; shows its channel when asked."""
        log = active_log()
        after_sweep = None
        if log is not None:
            newton = mixing.settings.iteration_method == 'newton'
            stream = IterationStream(
                f'{self.name}/mixing/{mixing.label}', self.name,
                "making the mixing channels consistent: each wave is driven by the others' newest fields",
                'Newton-Krylov (GMRES on the channel solves)' if newton else 'block Gauss-Seidel fixed point',
                'largest relative change of a channel field |G(x) - x| / |G(x)|',
                tolerance=float(mixing.settings.tolerance), solve_label='pump power')

            def after_sweep(step, sweep, residual):
                log.add(stream, sweep, residual)
        record, shown = mixing.solve(self.fem, solve, self.fem.driven_channel, list(self.nonlinear_media),
                                     after_sweep)
        if shown is not None:
            self.fem.show_field(*shown)
        return record

    def _solve_generation(self, generation, solve) -> tuple:
        """(record, DrivenSolve3D) of one harmonic_generation after the pump solve (module header): generated_power
        [W] (delivered by the polarisation), pump_power [W] (1 W of a port column, the work of the sources of the
        sources column; NaN for an evanescent port mode), port_powers {term label: (n_exc,) |b|^2 [W] (evanescent port
        modes 0)}, the harmonic wavelength [m] and the wave vector of its envelope (None: full field)."""
        if generation.pump is None:
            column = 0
        elif generation.pump in solve.labels:
            column = solve.labels.index(generation.pump)
        else:
            raise ValueError(f"harmonic generation '{generation.label}': pump column '{generation.pump}' is not one of "
                             f'{solve.labels}')
        media = [medium for medium in self.nonlinear_media if medium.order == generation.harmonic]
        if not media:
            raise ValueError(f"harmonic generation '{generation.label}': no chi{generation.harmonic} medium")
        if generation.twins is None:   # once: wave-port twins track their modes over the pump sweep
            generation.twins = [term.harmonic_twin() for term in self.fem.boundary_terms]
        omega_harmonic = generation.harmonic * solve.omega
        pump_vector = solve.info.get('wave_vector')
        wave_vector = None if pump_vector is None else generation.harmonic * np.asarray(pump_vector, dtype=np.float64)
        source = NonlinearPolarizationSource3D(generation.label, media, generation.harmonic,
                                               solve.solutions[:, column], omega_harmonic, wave_vector)
        generated = self.fem.solve_generated(omega_harmonic, generation.twins, [source], wave_vector)
        port_powers = {}
        for label, amplitudes in (generated.outgoing or {}).items():
            powers = np.abs(np.asarray(amplitudes)) ** 2
            propagating = generated.term_results.get(label, {}).get('propagating')
            if propagating is not None:   # wave ports: an evanescent mode's b carries no power
                powers = powers * (np.asarray(propagating, dtype=np.float64) > 0.0)
            port_powers[label] = powers
        label = solve.labels[column]
        pump_power = (float(sum(solve.source_powers.values())) if label == SOURCES_COLUMN
                      else port_incident_power(self.fem, label, solve.omega))
        record = {'harmonic': generation.harmonic, 'pump_column': label, 'pump_power': pump_power,
                  'generated_power': float(generated.source_powers[generation.label]), 'port_powers': port_powers,
                  'wavelength': harmonic_wavelength(solve.omega, generation.harmonic),
                  'wave_vector': generated.info.get('wave_vector'), 'term_results': dict(generated.term_results)}
        generation.records[float(solve.omega)] = record
        self.last_generated_info[generation.label] = dict(generated.info)
        if generation.show:
            self.fem.show_generated(generated)
        return record, generated

    def start_reduced_wavelengths(self, tolerance, max_basis):
        """frequency_domain sweep_method 'reduced' (solver_hooks.ReducedWavelengthSolver): FEMPhysics3D.start_reduced
        (every column of a wavelength from the residual-checked basis, else one exact factorisation added to it);
        ValueError with a nonlinear mixing (it iterates on the pump factor)."""
        if self.nonlinear_mixings:
            raise ValueError('the reduced frequency sweep gives no pump factor to iterate the nonlinear mixing on; use '
                             "sweep_method 'direct'")
        self.fem.start_reduced(tolerance, max_basis)

    def finish_reduced_wavelengths(self):
        """End the reduced sweep -> its record (summary wavelength_sweep), {} when none ran."""
        return self.fem.finish_reduced()

    def show_driven_column(self, column):
        """Show column `column` (index or label: 'sources' or an excitation label) of the last driven solve."""
        self.fem.show_driven_column(column)
        self.selected_resonance = None
        self.driven_shown = True
        self._show_absorbed()

    def scattering_results(self) -> list:
        """ScatteringResult3D of every solved frequency, ascending frequency (Touchstone order); [] without
        excitations; ValueError when the labels changed between frequencies."""
        results = [record['scattering'] for _, record in sorted(self.driven_records.items())
                   if record['scattering'] is not None]
        if any(result.labels != results[0].labels for result in results[1:]):
            raise ValueError('the S-matrix labels changed between frequencies')
        return results

    def driven_record_items(self) -> list:
        """[(wavelength [m], record)] of every solved frequency, ascending wavelength (feature results)."""
        return sorted(((2.0 * math.pi * C0 / omega, record) for omega, record in self.driven_records.items()),
                      key=lambda item: item[0])

    def solve_summary(self):
        """One line on the last driven solve for the study log (unknowns, columns, back end, times); None before."""
        info = self.last_driven_info
        if info is None:
            return None
        host_bytes = '' if not info.get('factor_host_bytes') else (
            f", host factor {info['factor_host_bytes'] / 2 ** 20:.4g} MiB")
        if info.get('reduced'):
            host_bytes += f" (reduced basis, relative residual {info['reduced_residual']:.2g}: no factorisation)"
        if info.get('iterations'):   # nedelec_krylov: GMRES iterations per column (host bytes: the coarse factor)
            host_bytes += f", GMRES iterations per column {list(info['iterations'])}"
        if info.get('wave_vector') is not None:
            host_bytes += f", beam envelope k = ({', '.join(f'{value:.6g}' for value in info['wave_vector'])}) rad/m"
        for mixing in self.nonlinear_mixings:
            if mixing.last_info is not None:
                host_bytes += (f"; nonlinear mixing '{mixing.label}': {mixing.last_info['channels']} channels, "
                               f"{mixing.last_info['method']} {mixing.last_info['sweeps']} sweeps, "
                               f"{mixing.last_info['channel_solves']} channel solves")
        for label, generated in self.last_generated_info.items():
            host_bytes += (f"; harmonic '{label}': {generated['columns']} right-hand side, factorisation "
                           f"{generated['factor_seconds']:.3g} s")
        return (f"{info['unknowns']:,} Nedelec unknowns (degree {self.fem.element_order}, "
                f"{self.domain.n_elements:,} tetrahedra), {info['columns']} right-hand side(s), linear solver "
                f"{info['back_end']} ({'symmetric' if info['symmetric'] else 'general'}): assembly "
                f"{info['assembly_seconds']:.3g} s, factorisation {info['factor_seconds']:.3g} s, solves "
                f"{info['solve_seconds']:.3g} s{host_bytes}")

    # ---- mesh refinement (solver_hooks.ErrorIndicatorSolver) ----
    def error_indicator(self):
        """eta^2 per element (float64 (n_elements,)) of fem_indicator3d: every column of the last driven solve (its
        frequency; volume currents and point dipoles in the sources column's residual), or the shown resonance;
        ValueError before either."""
        fem = self.fem
        if fem.envelope is not None:
            raise ValueError('the mesh error indicator reads the full field; a beam-envelope solve (beam_envelope) '
                             'has the envelope only (no adaptive refinement with it)')
        if self.selected_resonance is not None and fem.coefficients is not None:
            fields, material_omega = [(fem.coefficients, fem.field_omega, None, None)], fem.omega
        elif self.driven_shown and fem.driven is not None:
            solve = fem.driven
            currents = None
            volume = [source for source in fem.sources if isinstance(source, VolumeCurrent3D)]
            if volume:
                currents = np.zeros((self.domain.n_elements, 3), dtype=np.complex128)
                for source in volume:
                    currents[source.elements] += source.current_density
            points = []   # point dipoles: (element, reference coordinates, moment vector I l e^{j phase} u)
            for source in fem.sources:
                if isinstance(source, PointDipole3D):
                    elements, reference = fem.locate(source.position[None, :])
                    points.append((int(elements[0]), reference[0], source.phasor * source.direction))
            fields = [(solve.solutions[:, column], solve.omega, *((currents, points or None)
                                                                  if label == SOURCES_COLUMN else (None, None)))
                      for column, label in enumerate(solve.labels)]
            material_omega = solve.omega
        else:
            raise ValueError('em_fdfd_3d on tetrahedra: no solution to estimate the mesh error of (an eigenfrequency '
                             'or frequency_domain study first)')
        eps, inverse_mu, pec = fem.element_materials(material_omega)
        return nedelec_error_indicator(fem.dofs, fields, eps, inverse_mu, pec, self.domain.mesh.window_elements(),
                                       tensors=fem.element_tensors(material_omega))

    # ---- snapshot solutions (solver_hooks.SolutionStateSolver) ----
    def solution_state(self, materials=False):
        """Host copies of the shown field (coefficients, its omega and 1 / mu, resonance / driven column, its absorbed
        power density, the design densities and sensitivity); materials: the MaterialGrid arrays the couplings
        write too."""
        state = {'shown': self.fem.shown_state(), 'driven_shown': self.driven_shown,
                 'absorbed': None if self._shown_absorbed is None else self._shown_absorbed.copy(),
                 'design': [(region.density.copy(), region.map.projection_beta) for region in self.design_regions],
                 'sensitivity': self._sensitivity}   # a frozen EpsSensitivity of host arrays: shared, never written
        if materials:
            state['materials'] = material_solution_state(self, (*self.permittivity_arrays, 'sigma_e'))
            state['coupled_shear'] = {name: values.copy() for name, values in self._coupled_shear.items()}
        return state

    def restore_solution(self, state):
        """Write a solution_state back in place (the renderer samples it; a snapshot read only renders: no
        materials_changed, no reassembly)."""
        self.fem.restore_shown(state['shown'])
        self.selected_resonance = state['shown']['selected_resonance']
        self.driven_shown = state['driven_shown']
        if len(state['design']) != len(self.design_regions):
            raise RuntimeError(f"em_fdfd_3d restore_solution: {len(state['design'])} design regions in the state, "
                               f'{len(self.design_regions)} in the solver (a state of another build?)')
        for region, (density, beta) in zip(self.design_regions, state['design']):
            region.density = density.copy()
            region.map.projection_beta = beta
        self._sensitivity = state['sensitivity']
        absorbed = state.get('absorbed')
        self._shown_absorbed = None if absorbed is None else np.asarray(absorbed, dtype=np.float32).copy()
        self.state_revision += 1
        if 'materials' in state:
            restore_material_solution(self, state['materials'])
            self._coupled_shear = {name: values.copy() for name, values in state.get('coupled_shear', {}).items()}

    # ---- inverse design (fem_design3d, fem_adjoint3d; optimization study: solver_hooks.DesignAdjointSolver) ----
    def add_design_region(self, mask, eps_min, eps_max, initial_density=0.5, filter_radius=0.0, projection_beta=0.0,
                          projection_eta=0.5, extruded=False):
        """Density design region on the elements of a run-backend bool (n_elements,) mask: writes eps_min + rho_bar
        (eps_max - eps_min) into every allocated permittivity array (isotropic eps), conic filter over the element
        centroids (extruded: one density per column along z, core DesignMap.extruded); the driven assemblies are then
        refreshed on the design elements only (fem_design3d.DesignSystems3D: ValueError for design elements in the PML
        shell or with a Bloch phase)."""
        from ...core.design_density import ElementDesignRegion
        from .fem_design3d import DesignSystems3D
        mesh = self.domain.mesh
        region = ElementDesignRegion(self.domain, mask, self.permittivity_arrays, mesh.centroids(), mesh.volumes(),
                                     eps_min, eps_max, initial_density, filter_radius, projection_beta,
                                     projection_eta, objective_unit=self.objective_unit, extruded=extruded)
        if any(region.overlaps(other) for other in self.design_regions):
            raise ValueError('design regions of one physics must not share elements')
        elements = np.concatenate([other.elements for other in self.design_regions] + [region.elements])
        self.fem.design_systems = None   # the old blocks go before the new ones are built
        self.fem.design_systems = DesignSystems3D(self.fem, elements)
        self.design_regions.append(region)
        region.write()
        self.materials_changed(self.permittivity_arrays)
        return region

    def add_objective(self, objective):
        """Attach a fem_adjoint3d objective (PortPowerObjective3D, FieldIntensityObjective3D): recorded after every
        driven solve (a driven monitor), summed into J by solve_design -> the objective."""
        if not is_objective_3d(objective):
            raise TypeError(f'add_objective needs a fem_adjoint3d objective, got {type(objective).__name__}')
        if any(item.label == objective.label for item in self.objectives):
            raise ValueError(f"repeated objective label '{objective.label}'")
        self.objectives.append(objective)
        self.add_driven_monitor(objective)
        for region in self.design_regions:
            region.objective_unit = self.objective_unit
        return objective

    def solve_design(self):
        """solver_hooks.DesignAdjointSolver: a driven and an adjoint solve per design wavelength (the objectives'
        wavelengths, else the wavelength setting; fem_adjoint3d.solve_design) -> EpsSensitivity (also
        eps_sensitivity())."""
        self._sensitivity = None
        for region in self.design_regions:
            region.objective_unit = self.objective_unit
        self._sensitivity = solve_design(self)
        return self._sensitivity

    def solve_harmonic_adjoint(self, omega, objectives) -> tuple:
        """(J, dJ/d eps per design element) at omega [rad/s] of the objectives: solve_harmonic with the driven channel
        kept for one adjoint solve on its factor (fem_adjoint3d.adjoint_gradient), then the frequency's records,
        monitors, mixings and harmonics as solve_harmonic."""
        self.selected_resonance = None
        self.driven_shown = False
        solve = self.fem.solve_driven(omega, keep_channel=True)
        try:
            result = adjoint_gradient(self.fem, self.fem.design_systems, solve, self.fem.driven_channel, objectives)
            self._after_driven(omega, solve)
        finally:
            self.fem.release_channel()
        return result

    def eps_sensitivity(self):
        """EpsSensitivity of the last solve_design (J, dJ/d eps per element, density per volume); ValueError
        before one."""
        if self._sensitivity is None:
            raise ValueError('eps_sensitivity: no design solve yet (only the optimization study computes the adjoint '
                             'gradient of em_fdfd_3d)')
        return self._sensitivity

    def design_density(self):
        """Host float32 (n_elements,) projected density rho_bar of every design region, 0 elsewhere."""
        density = np.zeros(self.domain.n_elements, dtype=np.float32)
        for region in self.design_regions:
            density[region.elements] = region.physical_density()
        return density

    def _element_materials(self, omega):
        """((m, 3) complex eps, (m,) complex 1 / mu, (m,) bool pec) per element at omega (module header)."""
        cell_eps, _, mu = complex_cell_materials(self.domain.materials, omega,
                                                 [(pole, Ellipsis, mask) for pole, _, mask in self.dispersive_regions])
        return np.stack(cell_eps, axis=1), 1.0 / mu, self._pec_elements()

    def _pec_elements(self) -> np.ndarray:
        """Host bool (n_elements,): the union of the pec_domain masks."""
        pec = np.zeros(self.domain.n_elements, dtype=bool)
        for mask in self.pec_masks:
            pec |= np.asarray(to_host(mask), dtype=bool)
        return pec

    def _element_tensors(self, omega):
        """fem_tensor3d.TensorMaterials3D of the allocated off-diagonal arrays and the coupled changes (the same at
        every omega), None without either or a non-zero value."""
        materials = self.domain.materials
        allocated = materials.property_names()

        def columns(names):
            if not any(name in allocated for name in names):
                return None
            values = np.zeros((self.domain.n_elements, 3))
            for column, name in enumerate(names):
                if name in allocated:
                    values[:, column] = to_host(getattr(materials, name))
            return values
        shear, gyration = columns(SHEAR_ARRAYS), columns(GYRATION_ARRAYS_3D)
        coupled = None
        if self._coupled_shear:
            coupled = np.zeros((self.domain.n_elements, 3))
            for column, name in enumerate(SHEAR_ARRAYS):
                if name in self._coupled_shear:
                    coupled[:, column] = self._coupled_shear[name]
        if shear is None and gyration is None and coupled is None:
            return None
        return tensor_materials(shear, gyration, self._pec_elements(), coupled)
