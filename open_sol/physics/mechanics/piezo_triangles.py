"""PiezoSolidFEMPhysics: solid_mechanics with piezoelectric on, on a triangle mesh (planar plane strain or
axisymmetric): the potential phi beside the displacement of solver_fem, electrodes with loads, static / modal / driven
solves with an elastic PML, Bloch cells (electrode gratings), a static prestress and Newmark / generalised-alpha time
stepping."""
# Unknowns x = [u (2 n_solid, interleaved, the solid map of system_fem) | phi (n_full, the full-mesh map of the same
# order)], operator [[K_uu, K_uphi], [K_uphi^T, -K_phiphi]] (fem.piezo2d; signs, electrodes, charges as piezo.py: T = c
# S - e^T E, D = e S + eps E, E = -grad phi, Q = -sum of an electrode's phi rows of A x). phi lives on the window
# elements (void ones dielectric, eps_dc) and, with an elastic PML, on its ring; elsewhere it is 0 and inactive. Outer
# sides without an electrode carry no charge (D . n = 0), the outer side of a PML ring too (u is clamped there, phi is
# not: no hidden ground).
# Axisymmetric (r, z): x = r, y = z, the z index 3 = hoop, whole rings (2 pi r): D_r, D_z from e_1J, e_2J over (rr, zz,
# tt, rz), charges in C. The constants follow the local (r, z, hoop) axes at every angle, which a homogeneous crystal
# does only when it is transversely isotropic about z (check: model_check refusal, a radially poled ring overrides it).
# PML: K_uu, K_uphi, K_phiphi, M and the losses share one coordinate stretch (gradients / s_i, weights x s_x s_y (r~ /
# r)): the coupled equations continue analytically, complex symmetric. The static operator stays unstretched (scale s,
# free set, the prestress).
# Bloch cell: u and phi on the hi side = phase x lo side (bloch2d cells of both maps). k L a multiple of pi: real ties,
# a symmetric pencil; else a general complex LU per frequency (piezo.BlochHarmonicSystem). Electrode voltages are those
# of the cell's own fingers, the next period carries them x exp(-j k L). Static states: phase 1 (bloch3d header).
# Prestress: K_sigma of the total static stress C S - beta dT + sigma0 - e^T E on the K_uu block (modes: every load,
# voltage and charge; a driven response: initial stress, thermal strain and pyroelectric charge with holds and voltages
# at 0, the loads and voltages being its drive). The material constants stay those of the unstressed crystal.
# Dynamics: M a + C v + K_uu u + K_uphi phi = f, K_uphi^T u - K_phiphi phi = -q at every step end: PiezoDynamics is
# LinearDynamics on the reduced unknowns x_r (x = T x_r, piezo.PiezoSystem.drive_map) with phi massless. Its rows get
# the (1 - alpha_f) weighting of the others, which keeps J symmetric and, the start satisfying them, holds them exactly
# at each step end. rayleigh_beta damps K_uu only (a dissipating potential row would be a leaking dielectric).
import math
from collections import Counter
from dataclasses import replace

import numpy as np

from ...core.constants import EPS0, FACES
from ...core.model_check import model_check_of
from ...core.solver_base import ResultNotSolved
from ...fem.assembly import element_dof_mean, pattern_sum
from ...fem.dofs import bloch_prolongation
from ...fem.elasticity import CENTROID, COMPONENTS, StressField, local_dof_points
from ...fem.piezo2d import (assemble_dielectric, assemble_piezo_coupling, assemble_polarisation_load,
                            assemble_potential_prestress, potential_gradients)
from .bloch2d import triangle_bloch_cell
from .materials import LOSS_ARRAYS, PERMITTIVITY_ARRAYS, PIEZO_DEFAULTS, PYROELECTRIC_ARRAYS
from .frequency_response import FrequencyPoint
from .piezo import ELECTRODE_CONNECTIONS, RESISTIVE_LOAD, Electrode, PiezoSystem
from .piezo_mirror import PotentialMirrors
from .pml2d import ring_only_dofs
from .solver import PLANE_STRAIN
from .solver_common import DTYPE, PHASE_ONE_TEXT, HarmonicOperators, _copy_or_none, host_array
from .solver_fem import SolidMechanicsFEMPhysics
from .structural_dynamics import STEP_RTOL, LinearDynamics, dynamic_operators

CONNECTIONS = ELECTRODE_CONNECTIONS + (RESISTIVE_LOAD,)
ELECTRIC_NAMES = ('electric_potential', 'electric_field_x', 'electric_field_y')
_TENSOR_COLUMNS = ('1', '2', '3', '6')           # piezo_e<i><J>: J = xx (rr), yy (zz), zz (hoop), xy (rz)
_STRESS_NAMES = ('stress_xx', 'stress_yy', 'stress_zz', 'stress_xy')   # the outputs of those columns
ISOTROPY_TOLERANCE = 1e-3   # relative: constants of an axisymmetric solid off transverse isotropy about z


class PiezoDynamics(LinearDynamics):
    """LinearDynamics on the reduced coupled unknowns x_r with the massless potential rows `potential` (bool): the start
    solves phi from its own rows, then the acceleration of the displacement rows; the strain energy is the elastic
    one, 1/2 u^T K_uu u (`elastic` = its reduced matrix, renewed with the operators)."""

    def __init__(self, settings, label, potential, elastic):
        super().__init__(settings, label)
        self._potential_rows = potential
        self.elastic = elastic

    def _solve_block(self, matrix, rows, rhs) -> np.ndarray:
        from ...solvers.sparse_direct import release_factor   # lazy: the solver stack
        factor = self.runtime.factorize_host(matrix[rows][:, rows].tocsr(), real=True, symmetric=True)
        try:
            solution = factor.solve_host(rhs)
        finally:
            release_factor(factor)
        self.n_factorizations += 1
        if not np.all(np.isfinite(solution)):
            raise ValueError(f'{self.label()}: the start of the time integration is not finite (rho > 0 on every solid '
                             'element, a voltage electrode?)')
        return solution

    def start(self, t0, x0, v0, load) -> None:
        """State at t0 from u0 (its free phi rows are ignored and solved), v0 and the reduced load f0."""
        ops = self.operators
        x0, v0, load = (np.array(vector, dtype=np.float64).reshape(-1) for vector in (x0, v0, load))
        if not (x0.size == v0.size == load.size == ops.n):
            raise ValueError(f'{self.label()}: initial state of {x0.size}, {v0.size}, {load.size} values, expected '
                             f'{ops.n}')
        potential = ops.free[self._potential_rows[ops.free]]
        moving = ops.free[~self._potential_rows[ops.free]]
        x0[potential] = 0.0
        if potential.size:   # -K_phiphi phi = f - K_phiu u0 - (held phi): the negative definite block, negated
            x0[potential] = self._solve_block(-ops.stiffness, potential, (ops.stiffness @ x0 - load)[potential])
        acceleration = np.zeros(ops.n)
        residual = load - ops.stiffness @ x0 - self._damping_product(v0)
        if np.any(residual[moving]):
            acceleration[moving] = self._solve_block(ops.mass, moving, residual[moving])
        self.time = float(t0)
        self.u, self.v, self.a, self.load = x0, v0, acceleration, load
        self.dissipated = 0.0

    def energies(self, depth=1.0) -> dict:
        kinetic = 0.5 * float(self.v @ (self.operators.mass @ self.v)) * depth
        strain = 0.5 * float(self.u @ (self.elastic @ self.u)) * depth
        return {'kinetic_energy': kinetic, 'strain_energy': strain, 'mechanical_energy': kinetic + strain,
                'dissipated_energy': self.dissipated * depth}


class PiezoSolidFEMPhysics(PotentialMirrors, SolidMechanicsFEMPhysics):
    """SolidMechanicsFEMPhysics with the coupled potential (module header); constructor arguments as there. Electrode
    API of the tetrahedra solid: add_face_electrode / add_cell_electrode, electrodes, electrode_values; 2D charges in
    C per m of depth (axisymmetric: C, whole rings)."""

    piezoelectric = True
    _static_attributes = ('_potential', '_electrode_values')

    def __init__(self, domain, **options):
        refused = [text for text, flag in (
            ('formulation mixed', options.get('formulation', 'displacement') != 'displacement'),
            (f"out_of_plane {options.get('out_of_plane')}", options.get('geometry', 'planar') != 'axisymmetric'
             and options.get('out_of_plane', PLANE_STRAIN) != PLANE_STRAIN),
            (f"azimuthal_order {options.get('azimuthal_order')}", bool(options.get('azimuthal_order'))),
            ('axial_wavenumber', options.get('axial_wavenumber') is not None),
            ('geometric_nonlinearity', bool(options.get('geometric_nonlinearity')))) if flag]
        if refused:
            raise ValueError(f"a piezoelectric solid on a triangle mesh is not available with {', '.join(refused)} "
                             '(planar plane strain or axisymmetric at azimuthal order 0, small strain, displacement '
                             'formulation)')
        self._reset_piezo()
        super().__init__(domain, **options)

    # --- set-up and assembly -----------------------------------------------------

    def _reset_piezo(self) -> None:
        self._electrodes = []               # Electrode with the scalar full-map ids as dofs (numbered at assembly)
        self.electromechanical_couplings = []   # electromechanical.ElectromechanicalCoupling of the features
        self._piezo_system = None
        self._piezo_counters = Counter()
        self._piezo_tensor = None           # host (n_elements, 2, 4) e_iJ [C/m^2], J = xx, yy, zz, xy
        self._permittivity = None           # host (n_elements, 2, 2) eps0 eps_dc [F/m]
        self._potential_elements = None     # bool: elements carrying phi
        self._bloch_ties = None             # (master, phase) over the coupled dofs, or None
        self._coupled_pencil = None         # (key, host CSR) of _pencil_operator
        self._dynamic_layout = None         # (T, T^T, held scale) of the time integration
        self._potential = self._potential_im = None   # host (n_full,) of the shown solution
        self._electrode_values = {}
        self._response_values = {}
        self.electrode_records = {}

    def prepare(self, domain) -> None:
        self._reset_piezo()
        super().prepare(domain)
        domain.materials.add_properties(PIEZO_DEFAULTS)   # no-op for the arrays a material allocated

    def materials_changed(self, names) -> None:
        super().materials_changed(names)
        names = set(names)
        if names & set(PIEZO_DEFAULTS):
            self.system.operator_dirty = True
            self._loads_dirty = True
        if names & set(PYROELECTRIC_ARRAYS):
            self._loads_dirty = True

    @property
    def _n_vector(self) -> int:
        """Displacement unknowns: phi follows them in x."""
        return COMPONENTS * self.system.dofs.n_dofs

    @property
    def electrode_depth(self):
        """Depth factor of the charges (admittance): thickness, None per m of depth, 1 for whole rings."""
        return 1.0 if self._axisymmetric else self.thickness

    def _assemble(self):
        super()._assemble()
        self._assemble_piezo()

    def _assemble_piezo(self) -> None:
        """Tensors of the materials (e on the solid elements, eps_dc on every phi element), the static coupled operator
        and its PiezoSystem; ValueError for a permittivity that is not positive definite."""
        if self.electrostatic_bias is not None:
            raise ValueError(f'{self._label()}: an electrostatic transducer is not available on a piezoelectric solid')
        self._refuse_gas_films('piezoelectric on')
        system, full = self.system, self.system.full_dofs
        materials = self.domain.materials
        n_elements = self.domain.n_elements
        active = self._potential_elements = np.array(self._elastic_elements, dtype=bool)   # the window (+ PML ring)
        tensor = np.zeros((n_elements, 2, len(_TENSOR_COLUMNS)))
        for row in range(2):
            for column, index in enumerate(_TENSOR_COLUMNS):
                values = host_array(getattr(materials, f'piezo_e{row + 1}{index}'))
                tensor[:, row, column] = np.where(self._solid, values, 0.0)
        eps_xx, eps_yy, eps_xy = (host_array(getattr(materials, name)) for name in PERMITTIVITY_ARRAYS)
        indefinite = active & ~((eps_xx > 0.0) & (eps_yy > 0.0) & (eps_xx * eps_yy > eps_xy * eps_xy))
        if indefinite.any() or not np.isfinite(tensor).all():
            raise ValueError(f'{self._label()}: {int(indefinite.sum())} element(s) have a static permittivity that is '
                             'not positive definite (need eps_dc_xx > 0, eps_dc_yy > 0 and eps_dc_xy^2 < eps_dc_xx '
                             'eps_dc_yy), or a piezo_e* entry is not finite')
        self._piezo_tensor = tensor
        self._permittivity = EPS0 * np.stack([np.stack([eps_xx, eps_xy], axis=-1),
                                              np.stack([eps_xy, eps_yy], axis=-1)], axis=-2)
        if self._axisymmetric:
            self._check_transverse_isotropy()
        operator = self._block(system.operator, stretched=False)
        n_vector = self._n_vector
        potential_active = np.zeros(full.n_dofs, dtype=bool)
        potential_active[full.element_dofs[active].ravel()] = True
        self._bloch_ties = None if system.bloch is None else self._coupled_ties()
        previous = None if self._piezo_system is None else self._piezo_system.factor
        self._piezo_system = PiezoSystem(
            operator, [replace(electrode, dofs=n_vector + electrode.dofs,
                               load_resistance=electrode.load_resistance * (self.electrode_depth or 1.0))
                       for electrode in self._electrodes],
            np.arange(n_vector), n_vector + np.arange(full.n_dofs), system.held[system.dofs.global_ids], self._label,
            potential_active=potential_active, runtime=system.runtime, previous=previous,
            require_ground=self._needs_ground(), components=COMPONENTS,
            bloch=self._bloch_ties, planes=self.potential_planes())
        self._coupled_pencil = None

    def _plane_potential_dofs(self, face) -> np.ndarray:
        """PotentialMirrors hook: phi on the line of a window face, an elastic PML ring of the other axis included."""
        edges = np.union1d(self.system.face_edges(face), np.asarray(self.domain.mesh.edge_tags[face], dtype=np.int64))
        return self._n_vector + self.system.global_ids_of_edges(edges)

    def _needs_ground(self) -> bool:
        """A constant potential is free: a trivial phase, or a static state (at phase 1 whatever bloch_k is)."""
        return self.system.bloch is None or self.system.bloch.trivial or self.prestressed

    def _set_cell_phases(self) -> None:
        super()._set_cell_phases()
        if self._piezo_system is not None and not self.system.operator_dirty:
            self._bloch_ties = self._coupled_ties()
            self._piezo_system.set_bloch_phase(self._bloch_ties[1], self._needs_ground())

    def _check_transverse_isotropy(self) -> None:
        """Axisymmetric: refusal (overridable) of constants off transverse isotropy about z (module header)."""
        solid = self._solid
        stiffness, tensor = self._stiffness, self._piezo_tensor
        c = {name: np.asarray(stiffness[name], dtype=np.float64)[solid] for name in ('c11', 'c12', 'c23', 'c33')}
        e, eps = tensor[solid], self._permittivity[solid]
        parts = [(np.abs(c['c11'] - c['c33']), c['c11']), (np.abs(c['c12'] - c['c23']), c['c11'])]
        scale = np.abs(e).max(axis=(1, 2))
        parts += [(np.abs(e[:, 0, column]), scale) for column in range(3)]          # e11, e12, e13
        parts += [(np.abs(e[:, 1, 3]), scale), (np.abs(e[:, 1, 0] - e[:, 1, 2]), scale),   # e26, e21 = e23
                  (np.abs(eps[:, 0, 1]), eps[:, 0, 0])]
        off = np.zeros(int(solid.sum()), dtype=bool)
        for difference, size in parts:
            off |= difference > ISOTROPY_TOLERANCE * size
        if off.any():
            model_check_of(self.domain).refuse(
                f'{self._label()}: {int(off.sum())} axisymmetric element(s) have constants that are not transversely '
                'isotropic about the axis z = y (needs c11 = c33, c12 = c23, e21 = e23, e11 = e12 = e13 = e26 = 0, '
                'eps_dc_xy = 0): a homogeneous crystal of this kind is not axisymmetric',
                'the constants are taken along the local (r, z, hoop) axes at every angle, as in a radially poled ring',
                key=(self.name, 'transverse isotropy'))

    def _block(self, stiffness, stretched):
        """Host CSR of the coupled operator around the displacement block `stiffness`."""
        import scipy.sparse
        system = self.system
        stretch = system.stretch_arguments() if stretched else {}
        columns = [0, 1, 2, 3] if self._axisymmetric else [0, 1, 3]
        coupling = assemble_piezo_coupling(system.dofs, system.full_dofs, self._piezo_tensor[:, :, columns],
                                           axisymmetric=self._axisymmetric, **stretch)
        dielectric = assemble_dielectric(system.full_dofs, self._permittivity, self._potential_elements,
                                         axisymmetric=self._axisymmetric, **stretch)
        return scipy.sparse.bmat([[stiffness, coupling], [coupling.T, -dielectric]], format='csr')

    def _coupled_ties(self) -> tuple:
        """(master, phase) of the periodic sides over [u | phi]."""
        try:
            cell = triangle_bloch_cell(self.system.full_dofs, *self.system.periodic)
        except ValueError as exc:
            raise ValueError(f'{self._label()}: electric potential: {exc}') from None
        vector_master, vector_phase = self.system.bloch.vector_masters(COMPONENTS)
        return (np.concatenate([vector_master, self._n_vector + cell.master]),
                np.concatenate([vector_phase, cell.phase]))

    def _pencil_operator(self, with_loads):
        """Coupled operator of the modal / driven pencil: stretched in an elastic PML, + K_sigma of the static state
        (stress_stiffening); the static one itself without either. Kept while the assembly and the prestress stay."""
        piezo = self._piezo_system
        if self.prestressed and (self._prestress is None or self._prestress[0] != with_loads):
            self.solve_static_state(with_loads)
        if self.system.pml is None and not self.prestressed:
            return piezo.operator
        key = (piezo, self._prestress)
        kept = self._coupled_pencil
        if kept is None or any(old is not new for old, new in zip(kept[0], key)):
            stiffness = self._pencil_stiffness(with_loads)
            self._coupled_pencil = (key, self._block(stiffness, stretched=self.system.pml is not None))
        return self._coupled_pencil[1]

    def _coupled_mass(self, mass):
        """The displacement mass with massless potential rows."""
        import scipy.sparse
        n_full = self.system.full_dofs.n_dofs
        return scipy.sparse.block_diag((mass, scipy.sparse.csr_matrix((n_full, n_full))), format='csr')

    # --- electrodes ----------------------------------------------------------------

    def add_face_electrode(self, name, faces, connection='voltage', voltage=0.0, charge=0.0,
                           load_resistance=50.0) -> Electrode:
        """Electrode on every node of outer faces of the window: connection 'voltage' holds phi [V], 'floating' shares
        one phi carrying the net charge, 'resistive_load' one phi tied to ground through load_resistance [Ohm] (planar:
        of the drawn thickness, 1 m of depth without one)."""
        for face in faces:
            if face not in FACES:
                raise ValueError(f'unknown face {face!r}; expected one of {FACES}')
            if face in self.pml_faces:
                raise ValueError(f"{self._label()}: electrode '{name}' on the PML face {face}: that side continues "
                                 'into the absorbing ring; put the electrode on another face or on a drawn object')
        ids = [self.system.global_ids_of_edges(self.system.face_edges(face)) for face in faces]
        return self._add_electrode(name, np.concatenate(ids) if ids else np.zeros(0, dtype=np.int64), connection,
                                   voltage, charge, load_resistance)

    def add_cell_electrode(self, name, mask, connection='voltage', voltage=0.0, charge=0.0,
                           load_resistance=50.0) -> Electrode:
        """Electrode on every node of the window elements under the element mask (a meshed metal electrode)."""
        elements = self._element_mask(mask, f"electrode '{name}'")
        return self._add_electrode(name, self.system.global_ids_of_elements(elements), connection, voltage, charge,
                                   load_resistance)

    def _add_electrode(self, name, ids, connection, voltage, charge, load_resistance) -> Electrode:
        if connection not in CONNECTIONS:
            raise ValueError(f"electrode connection must be one of {', '.join(CONNECTIONS)}, got {connection!r}")
        load_resistance = float(load_resistance)
        if connection == RESISTIVE_LOAD and not (math.isfinite(load_resistance) and load_resistance > 0.0):
            raise ValueError(f"electrode '{name}': load_resistance must be finite and > 0 Ohm, got {load_resistance!r}")
        electrode = Electrode(str(name), np.unique(np.asarray(ids, dtype=np.int64)), connection, float(voltage),
                              float(charge), load_resistance)
        self._electrodes.append(electrode)
        self.system.operator_dirty = True   # the held / tied potentials change the reduced operator
        self._loads_dirty = True
        return electrode

    @property
    def electrodes(self) -> tuple:
        """piezo.Electrode of the electrode features, in apply order (dofs = full-mesh scalar ids)."""
        return tuple(self._electrodes)

    def set_electrode_drive(self, name, voltage=None, charge=None) -> None:
        """New voltage [V] / net charge of an electrode (values of time t); the next solve or step takes it."""
        for index, electrode in enumerate(self._electrodes):
            if electrode.name == name:
                break
        else:
            raise ValueError(f"{self._label()}: no electrode '{name}'")
        self._electrodes[index] = replace(electrode, voltage=electrode.voltage if voltage is None else float(voltage),
                                          charge=electrode.charge if charge is None else float(charge))
        if self._piezo_system is not None:
            self._piezo_system.set_electrode_drive(name, voltage, charge)
        self._loads_dirty = True
        self._drop_prestress()   # the voltages are loads of the static state

    def electrode_values(self, electrode) -> tuple:
        """(V [V], Q) of an electrode in the last static solve, time step or shown real vibration mode (per its 1 m peak
        displacement): its potential and the net free charge on it (C/m of depth; axisymmetric C)."""
        if electrode.name not in self._electrode_values:
            if self._shows_harmonic or self._potential_im is not None:
                raise ResultNotSolved(f"{self._label()}: electrode '{electrode.name}' values are complex for a "
                                      'frequency response or a damped / travelling mode: read a response through an '
                                      'Admittance feature')
            raise ResultNotSolved(f"{self._label()}: electrode '{electrode.name}' values need a solve first")
        return self._electrode_values[electrode.name]

    # --- static solves ---------------------------------------------------------------

    def _pyroelectric_load(self):
        """phi rows -int grad N . P of P = p^S dT, None without a pyroelectric array or where it is 0."""
        materials = self.domain.materials
        allocated = set(materials.property_names())
        if not any(name in allocated for name in PYROELECTRIC_ARRAYS[:2]):
            return None
        rise = np.where(self._potential_elements, self._temperature_change(), 0.0)
        polarisation = np.stack([host_array(getattr(materials, name)) * rise if name in allocated
                                 else np.zeros(rise.size) for name in PYROELECTRIC_ARRAYS[:2]], axis=1)
        if not np.isfinite(polarisation).all():
            raise ValueError(f'{self._label()}: the pyroelectric polarisation p dT is not finite')
        if not polarisation.any():
            return None
        if self._axisymmetric and polarisation[:, 0].any():
            raise ValueError(f'{self._label()}: a radial pyroelectric polarisation (pyroelectric_x) is not '
                             'axisymmetric with a finite value on the axis: only pyroelectric_y (along the axis) is '
                             'taken')
        return assemble_polarisation_load(self.system.full_dofs, polarisation, axisymmetric=self._axisymmetric)

    def _static_solve(self):
        system = self.system
        if system.operator_dirty:
            self._assemble()
        self._refuse_free_body('a static solve')
        load = self._total_load()
        self._piezo_system.set_static_cell(system.static_gauge(), system.dead_load)
        solution, product = self._piezo_system.solve_static(load, system.fixed_values(), self._piezo_counters,
                                                            self._pyroelectric_load())
        n_vector = self._n_vector
        system.accept_solution(solution[:n_vector], load, residual=product[:n_vector] - load)
        self._show_static()
        self._potential = np.array(solution[n_vector:])
        self._electrode_values = self._piezo_system.electrode_values(solution, product, static=True)
        self._loads_dirty = False

    def solve_static_state(self, with_loads=True) -> str:
        """PrestressSolver hook (module header, Prestress): K_sigma of the coupled static state for later pencils."""
        system = self.system
        if system.operator_dirty:
            self._assemble()
        if self._static_refused():   # a free body: the initial stress alone
            return super().solve_static_state(with_loads)
        if (kept := self._kept_static(with_loads)) is not None:
            return kept
        initial = self._initial_stress()
        rows = self._stress_rows()
        pyroelectric = self._pyroelectric_load()
        fixed = self._fixed_stress(thermal=True)
        if with_loads:
            self._static_solve()
            displacement, potential = system.unknown.copy(), self._potential
            text = ('stress stiffening: K_sigma of the coupled static state (every load, voltage and charge, initial '
                    'stress and thermal strain; the stress includes -e^T E)')
        elif fixed is None and pyroelectric is None:
            self._prestress = (False, None, 'stress stiffening: no initial stress or thermal strain (the loads and '
                               'voltages are the harmonic drive), K_sigma = 0', None)
            return self._prestress[2]
        else:
            load = self._total_load(dead_loads=False)
            self._piezo_system.set_static_cell(system.static_gauge(), system.dead_load)
            solution, _ = self._piezo_system.solve_static(load, system.fixed_values(),
                                                          self._piezo_counters, pyroelectric, homogeneous=True)
            displacement = solution[:self._n_vector].reshape(-1, COMPONENTS)
            potential = solution[self._n_vector:]
            text = ('stress stiffening: K_sigma of the relaxed initial stress and thermal strain (holds and voltages '
                    'at 0, floating electrodes uncharged; the loads and voltages are the drive; the stress includes '
                    '-e^T E)')
        if system.pml is not None:
            text += '; the PML ring solved as a clamped elastic continuation'
        if system.bloch is not None:
            text += PHASE_ONE_TEXT
        stress = StressField(prescribed=None if initial is None else initial[:, rows], material=self._coefficients,
                             displacement=displacement, thermal=self._thermal_rows())
        geometric = system.geometric_stiffness(stress)
        if np.any(potential) and self._piezo_tensor.any():
            columns = [0, 1, 2, 3] if self._axisymmetric else [0, 1, 3]
            geometric = pattern_sum([geometric, assemble_potential_prestress(
                system.dofs, system.full_dofs, self._piezo_tensor[:, :, columns], potential,
                axisymmetric=self._axisymmetric, **system.stretch_arguments())])
        self._prestress = (bool(with_loads), geometric, text, None)
        self._keep_static(with_loads)
        self._piezo_system.release_factor()
        return text

    # --- eigenfrequency study --------------------------------------------------------

    def _modal_pencil(self, lowest_target):
        system = self.system
        if system.operator_dirty:
            self._assemble()
        if system.n_rigid_motions and lowest_target is not None and lowest_target <= 0.0:
            raise ValueError(f'{self._label()}: {system.n_rigid_motions} rigid motion(s) are free and the target '
                             'frequency is 0, where K - 0 M is singular: set the target > 0 or add supports')
        piezo = self._piezo_system
        self.modal_mass = self._coupled_mass(system.mass(self._solid_density('an eigenfrequency study')))
        piezo.set_pencil(self._pencil_operator(with_loads=self.modal_loads))
        prolongation = shell = None
        if self._bloch_ties is not None:
            prolongation = bloch_prolongation(*self._bloch_ties, piezo.free)[1]
        if system.pml is not None:
            full = system.full_dofs
            shell = np.concatenate([system.ring_only_dofs(),
                                    ring_only_dofs(full.element_dofs, self._window_elements, full.n_dofs, 1)])
        pencil = piezo.modal_pencil(self.modal_mass, self.eigen_solver, prolongation=prolongation,
                                    bloch_text='' if system.bloch is None else system.bloch.text(),
                                    rigid_motions=system.n_rigid_motions, shell_dofs=shell,
                                    pml_text='' if system.pml is None else system.pml.text())
        return pencil, piezo.expanded

    def select_resonance(self, number):
        """Show mode `number` (1-based): displacement, potential, strain and modal stress c S - e^T E; the electrode
        tables hold V and Q of a real mode (per 1 m of peak displacement)."""
        resonance = self.eigen_solve.resonances[number - 1]
        mode = np.asarray(resonance.displacement)
        n_vector = self._n_vector
        displacement = mode[:n_vector].reshape(-1, COMPONENTS)
        values = {}
        if np.iscomplexobj(mode):
            self._show_harmonic(displacement, omega=resonance.omega, viscoelastic=False)
        else:
            self.system.unknown = np.array(displacement, dtype=np.float64)
            self._write_outputs(thermal=False, omega=resonance.omega)
            piezo = self._piezo_system
            values = piezo.electrode_values(mode, piezo.operator @ mode)
        self._show_potential(mode[n_vector:])
        self._electrode_values = values
        self._shows_mode, self._shows_harmonic = True, False   # complex: _potential_im refuses its electrode values
        self.selected_resonance = number

    def modal_overlap_data(self):
        raise ValueError(f'{self._label()}: the optomechanical overlap of piezoelectric modes on a triangle mesh is '
                         'not available (rectangular cells or tetrahedra)')

    def _buckling_refused(self) -> str:
        return 'a piezoelectric solid'

    def solve_duffing_coefficients(self, progress=None):
        if self.duffing_features:
            raise ValueError(f'{self._label()}: duffing_coefficients are not available for a piezoelectric solid (the '
                             'nonlinear static solves carry no potential)')

    # --- frequency_response study ------------------------------------------------------

    def _checked_harmonic_operators(self) -> HarmonicOperators:
        if self.physics_drives:
            raise ValueError(f'{self._label()}: a brillouin_scattering drive is not available on a piezoelectric solid')
        if self.harmonic_coupling is not None:
            raise ValueError(f'{self._label()}: an acoustic coupling is not available for a piezoelectric solid')
        if self.system.operator_dirty:
            self._assemble()
        if self._harmonic_operators is None:
            self._harmonic_operators = self._build_harmonic_operators()
        return self._harmonic_operators

    def _build_harmonic_operators(self) -> HarmonicOperators:
        """Mass (massless phi), loss [[eta K_uu, 0], [0, +tan_delta K_phiphi]] (stretched as the pencil in a PML)."""
        import scipy.sparse
        self._viscoelastic_moduli()   # refreshes _frequency_elements
        if self._frequency_elements is not None and self._frequency_elements.any():
            raise ValueError(f'{self._label()}: frequency-dependent moduli (viscosity, relaxation branches) are not '
                             'available with piezoelectric on')
        system, full = self.system, self.system.full_dofs
        n_vector = self._n_vector
        n_unknowns = n_vector + full.n_dofs
        mass = self._coupled_mass(system.mass(self._solid_density('a frequency response')))
        stiffness_loss = self._stiffness_loss()
        tangent = self._loss_values(LOSS_ARRAYS[1], self._potential_elements)
        loss = None
        if stiffness_loss is not None or tangent.any():
            dielectric = (scipy.sparse.csr_matrix((full.n_dofs, full.n_dofs)) if not tangent.any()
                          else assemble_dielectric(full, tangent[:, None, None] * self._permittivity, tangent != 0.0,
                                                   axisymmetric=self._axisymmetric, **system.stretch_arguments()))
            if stiffness_loss is None:
                stiffness_loss = scipy.sparse.csr_matrix((n_vector, n_vector))
            loss = scipy.sparse.block_diag((stiffness_loss, dielectric), format='csr')
        return HarmonicOperators(None, loss, mass, self._piezo_system.free, n_unknowns)

    def _harmonic_solve(self, omega, load, operators, fields=True):
        """(x, A x) of the PiezoSystem; the electrode values of this frequency kept for its FrequencyPoint. A skipped
        direct frequency still solves in full (kept for publish_frequency_response)."""
        piezo = self._piezo_system
        piezo.set_pencil(self._pencil_operator(with_loads=False))
        full = fields or self.reduced_sweep is None
        solution, product = piezo.solve_harmonic(omega, operators.mass, operators.loss, load[:self._n_vector],
                                                 self.system.fixed_values(), self._piezo_counters, fields=full)
        self._unpublished_solution = solution if full and not fields else None
        self._response_values = piezo.electrode_values(solution, product)
        return solution, product

    def _driven_harmonic(self):
        return self._piezo_system.last_harmonic

    def solve_frequency_response(self, frequency):
        """SolidMechanicsFEMPhysics.solve_frequency_response on the coupled pencil: loads, prescribed displacements,
        voltages and floating charges are amplitudes at phase 0; the point keeps (V, Q) of every electrode."""
        super().solve_frequency_response(frequency)
        self.frequency_points[-1] = FrequencyPoint(float(frequency), self._response_values)

    def _show_frequency_response(self, solution, omega):
        super()._show_frequency_response(solution, omega)
        self._show_potential(np.asarray(solution)[self._n_vector:])

    def _refuse_reduced(self, method) -> None:
        super()._refuse_reduced(method)
        if method == 'modal':
            raise ValueError(f"{self._label()}: sweep_method 'modal' needs a purely elastic pencil (the electrodes "
                             "couple a massless potential): use sweep_method 'adaptive' or 'direct'")

    def _plan_reduced(self, omegas, method, load, operators, reduced):
        piezo = self._piezo_system
        piezo.set_pencil(self._pencil_operator(with_loads=False))
        return piezo.plan_harmonic(omegas, method, operators.mass, operators.loss, load[:self._n_vector],
                                   self.system.fixed_values(), self._piezo_counters, rows=self._harmonic_output_rows(),
                                   **reduced)

    def _clear_harmonic_plans(self):
        super()._clear_harmonic_plans()
        if self._piezo_system is not None:
            self._piezo_system.clear_harmonic_plan()

    def _current_harmonic(self):
        return None

    def harmonic_parts(self) -> tuple:
        raise ValueError(f'{self._label()}: a piezoelectric solid has no displacement-only harmonic parts')

    # --- time stepping (structural_dynamics hooks) ---------------------------------------

    def _check_transient_coupling(self) -> None:
        raise ValueError(f'{self._label()}: an acoustic structure coupling does not step a piezoelectric solid')

    def _reset_dynamic_state(self) -> None:
        super()._reset_dynamic_state()
        self._dynamic_layout = None
        self.electrode_records = {}

    def _dynamic_refusal(self) -> str:
        refused = super()._dynamic_refusal()
        if refused:
            return refused
        if self._loss_values(LOSS_ARRAYS[1], self._potential_elements).any():
            return 'dielectric_loss_tangent (a hysteretic loss has no causal time-domain form)'
        if self._piezo_system.loads:
            return ("a resistive_load electrode (its circuit equation joins the charge and its integral; use the "
                    'frequency_response study)')
        return ''

    def _build_dynamic_operators(self):
        """LinearDynamics' operators over x_r (header): T^T M T, T^T A T and C beyond rayleigh_alpha M."""
        import scipy.sparse
        system, piezo = self.system, self._piezo_system
        column_map, free = piezo.drive_map
        transpose = column_map.T.tocsr()
        n_full = system.full_dofs.n_dofs
        padding = scipy.sparse.csr_matrix((n_full, n_full))

        def reduced(block):
            return (transpose @ scipy.sparse.block_diag((block, padding), format='csr') @ column_map).tocsr()
        viscous = self._viscous_damping()
        if self.dynamics.rayleigh_beta:
            stiffness_part = self.dynamics.rayleigh_beta * system.operator
            viscous = stiffness_part if viscous is None else (viscous + stiffness_part).tocsr()
        held = np.zeros(column_map.shape[0], dtype=bool)
        held[piezo.displacement_dofs] = piezo.held_displacement
        for electrode in piezo.electrodes:
            if electrode.connection == 'voltage':
                held[electrode.dofs] = True
        held &= column_map.diagonal() != 0.0   # a periodic image follows its master
        held = np.flatnonzero(held)
        self._dynamic_layout = (column_map, transpose, column_map.diagonal()[held], reduced(system.operator))
        return dynamic_operators(reduced(system.mass(self._solid_density('a dynamic time integration'))),
                                 (transpose @ piezo.operator @ column_map).tocsr(),
                                 None if viscous is None else reduced(viscous), np.flatnonzero(free), held,
                                 self._stiffness)

    def _refresh_dynamic_operators(self) -> None:
        super()._refresh_dynamic_operators()
        self._integrator.elastic = self._dynamic_layout[3]

    def _dynamic_inputs(self) -> tuple:
        """(held values of x_r, reduced load) at the present followers' time."""
        piezo = self._piezo_system
        _, transpose, held_scale, _ = self._dynamic_layout
        fixed, load = piezo.fixed_and_load(self._total_load(), self.system.fixed_values())
        pyroelectric = self._pyroelectric_load()
        if pyroelectric is not None:
            load[piezo.potential_dofs] = pyroelectric
        reduced = transpose @ load
        for master, value in piezo.charge_terms():
            reduced[master] -= value
        return fixed, reduced, held_scale

    def _start_dynamics(self, t0) -> None:
        settings = self.dynamics
        system = self.system
        if system.operator_dirty:
            self._assemble()
        refused = self._dynamic_refusal()
        if refused:
            raise ValueError(f'{self._label()}: time_integration {settings.time_integration} is not available with '
                             f'{refused}')
        self._follow_time(t0)
        operators = self._build_dynamic_operators()
        n_vector = self._n_vector
        integrator = PiezoDynamics(replace(settings, rayleigh_beta=0.0), self._label,
                                   np.arange(operators.n) >= n_vector, self._dynamic_layout[3])
        integrator.set_operators(operators, system.runtime)
        self._dynamics_dirty = False
        if settings.initial_state == 'static_equilibrium':
            if self._initial_u_set:
                raise ValueError(f'{self._label()}: initial_state static_equilibrium takes no initial displacement '
                                 '(initial_values u_*); use initial_state initial_values')
            solution, _ = self._piezo_system.solve_static(self._total_load(), system.fixed_values(),
                                                          self._piezo_counters, self._pyroelectric_load())
            displacement = solution[:n_vector]
            self._piezo_system.release_factor()
        else:
            displacement = self._initial_vector(self._initial_u)
        fixed, load, held_scale = self._dynamic_inputs()
        held = operators.held
        state, velocity = np.zeros(operators.n), np.zeros(operators.n)
        state[:n_vector] = displacement
        velocity[:n_vector] = self._initial_vector(self._initial_v)
        state[held], velocity[held] = fixed[held] / held_scale, 0.0
        self._integrator = integrator
        try:
            integrator.start(t0, state, velocity, load)
        except Exception:
            self._reset_dynamic_state()
            raise
        self._publish_dynamic()

    def _dynamic_step(self, t, dt) -> bool:
        if self.dynamics is None:
            return super()._dynamic_step(t, dt)
        t = 0.0 if t is None else float(t)
        if self._integrator is None:
            self._start_dynamics(t)
        integrator = self._integrator
        if dt is None or not math.isfinite(dt):
            self._record_probes(integrator.time, True)
            return True
        if not dt > 0.0:
            raise ValueError(f'{self._label()}: a dynamic time step needs dt > 0, got {dt}')
        if abs(t - integrator.time) > STEP_RTOL * max(abs(t), dt):
            raise RuntimeError(f'{self._label()}: a dynamic step from t = {t:.9g} s, but the state is at '
                               f'{integrator.time:.9g} s')
        end = t + float(dt)
        self._follow_time(end)
        self._refresh_dynamic_operators()
        fixed, load, held_scale = self._dynamic_inputs()
        integrator.step(dt, load, fixed[integrator.operators.held] / held_scale)
        integrator.time = end
        self._publish_dynamic()
        return True

    def _publish_dynamic(self) -> None:
        integrator, system, piezo = self._integrator, self.system, self._piezo_system
        column_map = self._dynamic_layout[0]
        n_vector = self._n_vector
        solution = column_map @ integrator.u
        load = self._total_load()
        # the u rows of A x + M a + C v - f (reactions on the held ones), the phi rows of A x (charges)
        product = piezo.operator @ solution
        pyroelectric = self._pyroelectric_load()
        if pyroelectric is not None:
            product[piezo.potential_dofs] -= pyroelectric
        residual = np.zeros(n_vector)
        held = np.flatnonzero(piezo.held_displacement)
        inertia = integrator.reaction_residual()   # over x_r: held u rows are their own columns
        residual[held] = inertia[held]
        system.accept_solution(solution[:n_vector], load, residual=residual)
        for flag in self._dynamic_shown_flags:
            setattr(self, flag, False)
        self.selected_resonance = None
        self._write_outputs()
        self._potential = np.array(solution[n_vector:])
        self._electrode_values = piezo.electrode_values(solution, product)
        self._nodal.update(self._rate_nodal())
        self._loads_dirty = False
        self._record_probes(integrator.time, False)

    def _dynamic_nodal(self, vector) -> np.ndarray:
        """Full-map rates of the displacement part of a reduced vector."""
        return super()._dynamic_nodal((self._dynamic_layout[0] @ vector)[:self._n_vector])

    def _record_probes(self, t, replace_same_time):
        """Probes, then (t, V, Q, I) of every electrode: I = the mean dQ/dt over the step that ends at t (0 at the
        first record), which conserves the charge exactly."""
        super()._record_probes(t, replace_same_time)
        for name, (voltage, charge) in self._electrode_values.items():
            records = self.electrode_records.setdefault(name, [])
            if records and records[-1][0] == t:
                if not replace_same_time and self.dynamics is not None:
                    continue
                records.pop()
            step = t - records[-1][0] if records else 0.0
            current = (charge - records[-1][2]) / step if step > 0.0 else 0.0
            records.append((float(t), float(voltage), float(charge), float(current)))

    # --- outputs -------------------------------------------------------------------------

    def _write_outputs(self, *arguments, **options):
        super()._write_outputs(*arguments, **options)
        self._potential = self._potential_im = None   # the caller sets those of its solution
        self._electrode_values = {}

    def _show_potential(self, potential) -> None:
        potential = np.asarray(potential)
        self._potential = np.array(potential.real, dtype=np.float64)
        self._potential_im = np.array(potential.imag) if np.iscomplexobj(potential) else None

    def _electric_stress(self, potential, reference_points) -> np.ndarray:
        """(m, q, 4) e^T grad phi = -e^T E (xx, yy, zz, xy) on the solid map's elements."""
        elements = self.system.dofs.elements
        _, slope = potential_gradients(self.system.full_dofs, potential, elements, reference_points)
        return np.einsum('mik,mqi->mqk', self._piezo_tensor[elements], slope)

    def _output_values(self, displacement, imaginary, reference_points, thermal, points, prestress, omega):
        """The elastic outputs with the electric stress -e^T E added (von_mises and the pressures follow the total;
        strain_energy_density stays the elastic part 1/2 S : c S)."""
        values, outputs = super()._output_values(displacement, imaginary, reference_points, thermal, points, prestress,
                                                 omega)
        if self._potential is None:
            return values, outputs
        electric = self._electric_stress(self._potential, reference_points)
        for column, name in enumerate(_STRESS_NAMES):
            outputs[name] = outputs[name] + electric[..., column]
        xx, yy, zz, xy = (outputs[name] for name in _STRESS_NAMES)
        outputs['von_mises'] = np.sqrt(0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) + 3.0 * xy ** 2)
        outputs['pressure'] = -(xx + yy + zz) / 3.0
        if self._potential_im is not None:
            electric = self._electric_stress(self._potential_im, reference_points)
            outputs['pressure_im'] = outputs['pressure_im'] - electric[..., :3].sum(axis=-1) / 3.0
        return values, outputs

    def _write_derived_outputs(self):
        super()._write_derived_outputs()
        full = self.system.full_dofs
        potential = np.zeros(full.n_dofs) if self._potential is None else self._potential
        elements = np.flatnonzero(self._potential_elements)
        _, slope = potential_gradients(full, potential, elements, local_dof_points(self.order))
        nodal = element_dof_mean(full.n_dofs, full.element_dofs[elements], -slope)
        self._keep_own_values({name: -slope[..., axis] for axis, name in enumerate(ELECTRIC_NAMES[1:])}, elements)
        centre_potential, centre_slope = potential_gradients(full, potential, elements, CENTROID)
        xp = self.domain.xp
        for name, at_nodes, at_centre in zip(ELECTRIC_NAMES, (np.array(potential), nodal[:, 0], nodal[:, 1]),
                                             (centre_potential[:, 0], -centre_slope[:, 0, 0], -centre_slope[:, 0, 1])):
            self._nodal[name] = np.ascontiguousarray(at_nodes)
            values = np.zeros(self.domain.n_elements)
            values[elements] = at_centre
            xp.copyto(getattr(self.fields, name), xp.asarray(values, dtype=DTYPE))

    def _potential_region(self) -> np.ndarray:
        return self._potential_elements

    def _shown_solution(self) -> dict:
        return {**super()._shown_solution(), 'potential': _copy_or_none(self._potential),
                'potential_im': _copy_or_none(self._potential_im)}

    def _show_solution_state(self, shown) -> None:
        super()._show_solution_state(shown)
        self._potential = _copy_or_none(shown['potential'])
        self._potential_im = _copy_or_none(shown['potential_im'])

    def solution_state(self, materials=False) -> dict:
        state = super().solution_state(materials)
        state['electrodes'] = dict(self._electrode_values)
        return state

    def restore_solution(self, state) -> None:
        super().restore_solution(state)
        self._electrode_values = dict(state['electrodes'])

    def error_indicator(self):
        raise ValueError(f'{self._label()}: mesh refinement by the error indicator is not available for a '
                         'piezoelectric solid (its residual holds no electric part)')

    def work_counters(self) -> dict:
        counters = super().work_counters()
        counters.update({name: value for name, value in self._piezo_counters.items() if value})
        return counters

    def solve_summary(self) -> str:
        summary = super().solve_summary()
        if summary and self._piezo_system is not None:
            nodes = int(self._piezo_system.free[self._piezo_system.potential_dofs].sum())
            summary += f'; piezoelectric: {nodes:,} free potentials, {len(self._electrodes)} electrode(s)'
        return summary
