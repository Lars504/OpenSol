"""Electromigration and stress migration in confined metal: MigrationPhysics (triangles, planar or axisymmetric) and
MigrationPhysics3D (tetrahedra) on the shared FEM diffusion systems.

Unknown: sigma [Pa], the hydrostatic stress (tension > 0), continuous in the metal. The balance of the atoms (laws.py:
force, signs, sources), as atomic volume per volume and time:

    (1 / B) d sigma / dt = div(m (grad sigma - F)),   m = D Omega / (k T),   kappa = B m,

F the drive of the electric field and the temperature gradient. F does not depend on sigma, so its divergence is a
source of a pure diffusion equation: no advection, no upwinding. Weak form, natural condition = no atoms
through the surface:

    int v (1 / B) d sigma / dt + int m grad sigma . grad v = int m F . grad v.

Linear elements, row-sum lumped storage, F and m constant per element: the atoms are conserved exactly and a steady
sigma that is linear per element is exact. Materials without migration constants are no part of the system: a wall.

Time step: two stages of the diagonally implicit Runge-Kutta method of second order, g = 1 - 1 / sqrt(2) (R. Alexander,
SIAM J. Numer. Anal. 14, 1006 (1977)), L-stable: any step is stable and what is much faster than the step decays. Both
stages are an implicit Euler step of g dt with one operator (one factorisation):

    s1 from s0;   s2 from s0 + (1 - g) / g (s1 - s0);   sigma(t + dt) = s2.

It is not free of overshoot: after a jump (a void opens) single steps can pass the end value a little. The atoms a held
surface gives to the metal in the step are dt ((1 - g) r1 + g r2), r the reactions of the stages: the same balance as
the storage term, so void volume = int (sigma_start - sigma) / B dV.

Steady state: a piece of metal without a held surface only fixes the gradient of sigma. One node of it is held for the
solve and the piece then shifted to keep its atoms, int sigma / B dV = the start value.

The equations are divided by one constant (`_scale`, the largest m at the first temperature): m ~ 1e-28 in SI units
would underflow a single-precision solve. Reactions convert with it."""
import math

import numpy as np

from ...core.backend import to_host, write_host_into
from ...core.constants import DTYPE
from ...core.fv_diffusion import BCSide, host_copies, write_host_copies
from ...core.model_check import model_check_of
from ...core.solver_base import ONE_LONG_STEP
from ...fem.diffusion import FEMDiffusionPhysicsBase, element_means
from ...fem.diffusion3d import FEMDiffusionPhysicsBase3D
from ...fem.mesh3d import sliver_warnings
from ...fem.renderer import FEMFieldRenderer
from ...fem.renderer3d import LagrangeSampleRenderer
from .laws import (ATOMIC_VOLUME, DIFFUSION_ENERGY, DIFFUSIVITY, MIGRATION_SCHEMA, MODULUS, REQUIRED, SIGNED,
                   driving_gradient, mobility)
from .records import MigrationRecord, VoidSurface, crossing_time
from .renderer import ATOM_FLUX, FIELD_INFOS, STRESS, STRESS_DIFFUSIVITY, TEMPERATURE

NONE, UNIFORM, COUPLED = 'none', 'uniform', 'coupled'
FIELD_SLOT = 'electric_field'               # E [V/m], (d, n_elements)
TEMPERATURE_SLOT = 'temperature_state'      # T [K] and grad T [K/m], (1 + d, n_elements)
INITIAL_STRESS_SLOT = 'initial_stress'      # [Pa], (n_elements,)
STAGE = 1.0 - math.sqrt(0.5)                # g of the module header
_ANCHOR_TEXT = 'held surface'
_REMEDY_TEXT = 'A steady state needs a held surface or a pinned node on every separate piece of metal'
_STEP_MATCH = 1e-9        # relative difference below which two step lengths share the assembled operator
_VOLUME_NOISE = 1e-9      # void volume below - this x (int 1/B dV) x the largest stress counts as negative


class MigrationMixin:
    """The migration physics over a FEMDiffusionPhysicsBase[3D]; a subclass gives element_nodes and the facet hooks
    (facet_elements, facet_nodes, face_facets, _add_facet_condition, _set_facet_condition, _facet_condition,
    _held_facet_dofs)."""

    name = 'migration'
    material_schema = MIGRATION_SCHEMA
    solves_every_step = True
    long_step = ONE_LONG_STEP
    variable_time_step = True
    slot_names = (FIELD_SLOT, TEMPERATURE_SLOT, INITIAL_STRESS_SLOT)
    _probe_field = STRESS

    def _init_migration(self, transient, time_step, electric_field, temperature, initial_stress) -> None:
        """Checked settings (before _init_fem): electric_field None (no current), a vector E [V/m] or COUPLED;
        temperature [K] or COUPLED; initial_stress [Pa] or COUPLED."""
        if transient and not (math.isfinite(float(time_step)) and float(time_step) > 0.0):
            raise ValueError(f'time_step must be finite and > 0 [s], got {time_step!r}')
        self.transient = bool(transient)
        self.time_step = float(time_step) if transient else math.inf
        self._coupled = {slot: isinstance(value, str) and value == COUPLED for slot, value in (
            (FIELD_SLOT, electric_field), (TEMPERATURE_SLOT, temperature), (INITIAL_STRESS_SLOT, initial_stress))}
        self._uniform_field = None if electric_field is None or self._coupled[FIELD_SLOT] else np.asarray(
            electric_field, dtype=np.float64)
        self._uniform_temperature = None if self._coupled[TEMPERATURE_SLOT] else float(temperature)
        if self._uniform_temperature is not None and not (math.isfinite(self._uniform_temperature)
                                                          and self._uniform_temperature > 0.0):
            raise ValueError(f'temperature must be finite and > 0 K, got {temperature!r}')
        self._uniform_stress = None if self._coupled[INITIAL_STRESS_SLOT] else float(initial_stress)
        self._slots = {}                # slot -> host float64 (n_elements,) or (n_elements, components)
        self.time = 0.0
        self.started = False            # a time step was taken: the initial stress is used up
        self.records = []
        self.runtime_warnings = []      # append-only study log
        self.finalize_notes = []
        self._laws_dirty = self._drive_dirty = self._start_dirty = True
        self._start_values = None       # nodal stress at the start, None: a coupled one has not arrived
        self._scale = None              # m the assembled equations are divided by [m^2/(s Pa)]
        self._assembled_step = None     # stage length of the assembled operator, None: assemble at the next solve
        self._solved = False

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Register the material arrays and allocate the per-element state."""
        self.domain = domain
        domain.materials.add_properties(self.material_schema)
        xp = self.xp
        self._arrays = {name: xp.zeros(domain.mesh.n_elements, dtype=DTYPE) for name in FIELD_INFOS}

    def finalize(self) -> None:
        """Read the materials, find the separate pieces of metal, resolve surfaces and records and set a given start
        stress."""
        self._read_materials()
        nodes = self.element_nodes()[self.migrates]
        self.metal_nodes = np.zeros(self.domain.mesh.points.shape[0], dtype=bool)
        self.metal_nodes[nodes.ravel()] = True
        self._compliance = self.system.row_sum_masses(self._inverse_modulus, self.migrates)   # int phi_i / B
        self._regions = _node_regions(nodes, self.metal_nodes.size)
        self._check_contacts()
        self.system.values[...] = 0.0
        for record in self.records:
            record.bind(self)
        for void in self.voids:
            void.handle = self._add_facet_condition(void.facets, self._side(void))
        if not self.transient:
            self._pin_blocked_regions()
        if self._uniform_stress is not None:
            self._set_start_stress()
        self._note_time_scale()

    @property
    def voids(self) -> list:
        return [record for record in self.records if isinstance(record, VoidSurface)]

    def _label(self) -> str:
        return f"migration '{self.name}'"

    def _read_materials(self) -> None:
        """Host law constants per element and the migrating elements (bool); ValueError for a bad constant, a material
        with only some of REQUIRED, or no migrating element."""
        laws = {}
        for name in MIGRATION_SCHEMA:
            values = np.asarray(to_host(getattr(self.domain.materials, name)), dtype=np.float64).reshape(-1)
            if not np.isfinite(values).all():
                raise ValueError(f'{self._label()}: {name} is not finite')
            if name not in SIGNED and (values < 0.0).any():
                raise ValueError(f'{self._label()}: {name} must be >= 0')
            laws[name] = values
        given = np.stack([laws[name] > 0.0 for name in REQUIRED])
        if (given.any(axis=0) != given.all(axis=0)).any():
            raise ValueError(f"{self._label()}: a material sets only some of {', '.join(REQUIRED)}; a metal with "
                             'migration needs all of them, any other material none')
        self._laws = laws
        self.migrates = given.all(axis=0) & self.system.window_elements
        if not self.migrates.any():
            raise ValueError(f"{self._label()}: no element of the window migrates: set {', '.join(REQUIRED)} on at "
                             'least one material')
        self._inverse_modulus = np.where(self.migrates, 1.0 / np.where(self.migrates, laws[MODULUS], 1.0), 0.0)

    def _check_contacts(self) -> None:
        """Refusal where metals of different atomic volume touch: the model has one kind of atom per piece."""
        pairs = np.asarray(self.facet_elements(), dtype=np.int64)
        touching = pairs[(pairs >= 0).all(axis=1)]
        touching = touching[self.migrates[touching].all(axis=1)]
        volume = self._laws[ATOMIC_VOLUME][touching]
        if (volume[:, 0] != volume[:, 1]).any():
            model_check_of(self.domain).refuse(
                f'{self._label()}: metals with different {ATOMIC_VOLUME} touch: two kinds of atoms would mix, which '
                f'this model does not describe. Put a blocking material between them or leave the {DIFFUSIVITY} of one '
                'of them empty',
                'atoms cross the contact as if both sides were one metal, with the volume of the flux continuous')

    def _note_time_scale(self) -> None:
        if self._uniform_temperature is None:
            return
        self._set_laws()
        diffusivity = (self._mobility * self._laws[MODULUS])[self.migrates]
        extent = float(np.ptp(self.domain.mesh.points[self.metal_nodes], axis=0).max())
        self.finalize_notes = [
            f'{self._label()}: stress diffusivity {diffusivity.min():.4g} to {diffusivity.max():.4g} m^2/s at '
            f'{self._uniform_temperature:g} K; stress crosses the longest extent of the metal, {extent:.4g} m, in '
            f'about {extent ** 2 / diffusivity.max():.4g} s (L^2 / kappa)']

    def materials_changed(self, names) -> None:
        if self._solved and set(names) & set(MIGRATION_SCHEMA):
            raise ValueError(f'{self._label()}: its materials changed after a solve; this physics cannot follow')

    def dt_limit(self) -> float:
        return self.time_step

    def state(self) -> dict:
        return dict(self._arrays)

    def inject_source(self, name: str, array) -> None:
        """electric_field (d, n): E [V/m]; temperature_state (1 + d, n): T [K], grad T [K/m]; initial_stress (n,): [Pa],
        before the first time step only."""
        if name not in self.slot_names:
            raise ValueError(f"{self._label()} accepts the sources {', '.join(self.slot_names)}; got '{name}'")
        if not self._coupled[name]:
            raise ValueError(f"{self._label()}: source '{name}' arrives, but the settings do not ask for it")
        values = np.array(to_host(array), dtype=np.float64)
        dimensions, count = self.domain.mesh.points.shape[1], self.migrates.size
        expected = {FIELD_SLOT: (dimensions, count), TEMPERATURE_SLOT: (1 + dimensions, count),
                    INITIAL_STRESS_SLOT: (count,)}[name]
        if values.shape != expected:
            raise ValueError(f"{self._label()}: source '{name}' has shape {values.shape}, expected {expected}")
        if not np.isfinite(values[..., self.migrates]).all():
            raise FloatingPointError(f"{self._label()}: source '{name}' is not finite in the metal")
        if name == INITIAL_STRESS_SLOT and self.started:
            raise RuntimeError(f'{self._label()}: an initial stress arrived after the first time step')
        if name == TEMPERATURE_SLOT:
            if (values[0, self.migrates] <= 0.0).any():
                raise ValueError(f'{self._label()}: the coupled temperature must be > 0 K in the metal')
            # elements without metal need no law: any valid value keeps their arrays finite
            values = np.where(self.migrates, values, np.array([1.0] + [0.0] * dimensions)[:, None])
        else:
            values = np.where(self.migrates, values, 0.0)
        previous = self._slots.get(name)
        if previous is not None and np.array_equal(previous, values):   # keeps the assembled operator
            return
        self._slots[name] = values
        if name == INITIAL_STRESS_SLOT:
            self._start_dirty = True
        else:
            self._drive_dirty = True
            self._laws_dirty |= name == TEMPERATURE_SLOT

    def _slot(self, name):
        value = self._slots.get(name)
        if value is None:
            raise RuntimeError(f"{self._label()}: the settings ask for a coupled '{name}', but none has arrived: add "
                               'the coupling from the other physics')
        return value

    def solve_start(self, t) -> None:
        if self._start_dirty:
            self._set_start_stress()

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Time-dependent: one step over [t, t + dt] (module header); else the steady state."""
        t = 0.0 if t is None else float(t)
        if self._start_dirty:
            self._set_start_stress()
        if not self.transient:
            self._solve_steady()
            self._finish(t)
            return
        if dt is None or not (math.isfinite(dt) and dt > 0.0):
            raise ValueError(f'{self._label()}: a time step needs a finite dt > 0, got {dt}')
        if not self.started:
            for void in self.voids:
                if not void.is_open and void.largest_stress(self) >= void.critical:
                    self._open(void, t)
            self._record(t)   # the start state
            self.started = True
        self._advance(t, float(dt))
        self._finish(t + float(dt))

    def _advance(self, time, time_step) -> None:
        """One step from `time` (module header), then the voids it opens."""
        system = self.system
        start = system.values.copy()          # before _assemble, which writes the held values
        closed = [(void, void.largest_stress(self)) for void in self.voids if not void.is_open]
        self._update_laws()
        self._assemble(STAGE * time_step)
        drive = self._drive_load()
        storage = self._compliance / (STAGE * time_step * self._scale)
        system.solve(extra_load=drive + storage * (start - system.values))   # solve adds storage x system.values
        first = [self._outflow(void) for void in self.voids]
        base = start + (1.0 - STAGE) / STAGE * (system.values - start)
        system.solve(extra_load=drive + storage * (base - system.values))
        for void, outflow in zip(self.voids, first):
            if void.is_open:
                void.rate = -self._outflow(void)
                void.volume += time_step * (STAGE * void.rate - (1.0 - STAGE) * outflow)
                self._check_volume(void, time + time_step)
        for void, before in closed:
            largest = void.largest_stress(self)
            if largest >= void.critical:
                self._open(void, crossing_time(before, largest, time, time + time_step, void.critical))

    def _solve_steady(self) -> None:
        """The steady state; pieces without a held surface keep their atoms (module header)."""
        self._update_laws()
        self._assemble(math.inf)
        system = self.system
        system.values[self._pinned] = 0.0   # a solve before shifted them, the lift is that of 0
        system.solve(extra_load=self._drive_load())
        lost = self._compliance * (self._start_values - system.values)
        count = self._blocked.size
        labels = self._regions[self.metal_nodes]
        lost = np.bincount(labels, weights=lost[self.metal_nodes], minlength=count)
        storage = np.bincount(labels, weights=self._compliance[self.metal_nodes], minlength=count)
        shift = np.where(self._blocked, lost / np.where(self._blocked, storage, 1.0), 0.0)
        system.values[self.metal_nodes] += shift[labels]
        for void in self.voids:
            pieces = np.unique(self._regions[void.nodes])
            shared = any(np.isin(self._regions[other.nodes], pieces).any() for other in self.voids if other is not void)
            void.rate = -self._outflow(void)
            void.volume = math.nan if shared else float(lost[pieces].sum()) * self.volume_factor
            if shared:
                self._warn_once(void, f"{self._label()}: '{void.name}' shares its piece of metal with another held "
                                'surface: a steady state does not tell which of them gave the atoms, its volume is not '
                                'a number (a time-dependent study tells)')

    def _finish(self, time) -> None:
        if not np.isfinite(self.system.values).all():
            raise FloatingPointError(f'{self._label()}: the stress is not finite at t = {time:.6g} s')
        self.time = time
        self._solved = True
        self._publish()
        self._record(time)

    def _record(self, time) -> None:
        for record in self.records:
            record.sample(self, time)

    # --- start state, laws and operator ----------------------------------------
    def _set_start_stress(self) -> None:
        """Nodal start stress: the uniform value, or the element values averaged to the nodes with the weights int phi /
        B (which keeps the atoms)."""
        if self._uniform_stress is not None:
            values = np.where(self.metal_nodes, self._uniform_stress, 0.0)
        else:
            stress = np.where(self.migrates, self._slot(INITIAL_STRESS_SLOT), 0.0)
            sums = self.system.row_sum_masses(self._inverse_modulus * stress, self.migrates)
            values = np.where(self.metal_nodes, sums / np.where(self.metal_nodes, self._compliance, 1.0), 0.0)
        self._start_values = values
        self.system.values[self.metal_nodes] = values[self.metal_nodes]
        self._publish_field(STRESS, np.where(self.migrates, self.system.centroid_values(), 0.0))
        self._start_dirty = False

    def _temperature(self):
        return (self._uniform_temperature if self._uniform_temperature is not None
                else self._slot(TEMPERATURE_SLOT)[0])

    def _set_laws(self) -> None:
        """Mobility per element at the current temperature."""
        laws = self._laws
        values = np.where(self.migrates, mobility(laws[DIFFUSIVITY], laws[DIFFUSION_ENERGY], laws[ATOMIC_VOLUME],
                                                  self._temperature()), 0.0)
        if not (np.isfinite(values).all() and (values[self.migrates] > 0.0).all()):
            raise ValueError(f'{self._label()}: the mobility of the atoms is 0 or not finite at the given temperature: '
                             f'check {DIFFUSIVITY} [m^2/s] and {DIFFUSION_ENERGY} [eV]')
        if self._scale is None:
            self._scale = float(values.max())
        self._mobility = values
        self._assembled_step = None
        self._laws_dirty = False

    def _update_laws(self) -> None:
        """Mobility and drive F from the newest inputs."""
        if self._laws_dirty:
            self._set_laws()
        if not self._drive_dirty:
            return
        shape = (self.migrates.size, self.domain.mesh.points.shape[1])
        field = None
        if self._coupled[FIELD_SLOT]:
            field = self._slot(FIELD_SLOT).T
        elif self._uniform_field is not None:
            field = np.broadcast_to(self._uniform_field, shape)
        gradient = self._slot(TEMPERATURE_SLOT)[1:].T if self._coupled[TEMPERATURE_SLOT] else None
        self._drive = driving_gradient(self._laws, self.migrates, field, self._temperature(), gradient)
        self._drive_dirty = False

    def _drive_load(self) -> np.ndarray:
        """int (m / scale) F . grad phi_i, full numbering (after an assembly)."""
        if self._drive is None:
            return np.zeros(self.system.values.size)
        return self.system.gradient_load((self._mobility / self._scale)[:, None] * self._drive)

    def _assemble(self, stage) -> None:
        """Assemble the operator of a stage length [s] (inf: steady) unless it stands."""
        system = self.system
        held = self._assembled_step
        if held is not None and not system.operator_dirty and (
                held == stage or (math.isfinite(stage) and abs(held - stage) <= _STEP_MATCH * stage)):
            return
        axes = self.domain.mesh.points.shape[1]
        tensor = (self._mobility / self._scale)[:, None, None] * np.eye(axes)
        if math.isfinite(stage):
            system.assemble(tensor, self._inverse_modulus / (self._scale * stage), lumped=self.migrates)
        else:
            system.assemble(tensor)
        self._assembled_step = stage

    def _pin_blocked_regions(self) -> None:
        """Steady state: hold the first node of every piece of metal without a held surface (`_blocked` per piece)."""
        count = int(self._regions.max()) + 1
        present = np.zeros(count, dtype=bool)
        present[self._regions[self.metal_nodes]] = True
        self._blocked = present.copy()
        for void in self.voids:
            self._blocked[self._regions[void.nodes]] = False
        nodes = np.flatnonzero(self.metal_nodes)
        _, first = np.unique(self._regions[nodes], return_index=True)
        pinned = nodes[first]
        self._pinned = pinned[self._blocked[self._regions[pinned]]]
        if self._pinned.size:
            self.system.add_fixed_dofs(self._pinned, 0.0)

    # --- held surfaces ---------------------------------------------------------
    def _side(self, void) -> BCSide:
        return BCSide('dirichlet', value=void.stress) if void.is_open else BCSide('neumann')

    def _open(self, void, time) -> None:
        """A blocked surface becomes a held one; it acts from the next step on."""
        void.is_open, void.nucleation_time = True, float(time)
        self._set_facet_condition(void.handle, self._side(void))

    def _outflow(self, void) -> float:
        """Atomic volume leaving the metal through a held surface in the last solve [m^3/s; planar m^2/s]."""
        if not void.is_open:
            return 0.0
        system = self.system
        facets, _, sequence = self._facet_condition(void.handle)
        dofs = self._held_facet_dofs(facets)
        return system.reaction(dofs[system._dof_owner[dofs] == sequence]) * self._scale * self.volume_factor

    def _check_volume(self, void, time) -> None:
        noise = _VOLUME_NOISE * float(self._compliance.sum()) * float(np.abs(self.system.values).max())
        if void.critical is not None and void.volume < -noise * self.volume_factor:
            self._warn_once(void, f"{self._label()}: the volume of the void at '{void.name}' falls below 0 at t = "
                            f'{time:.6g} s: atoms arrive there. A closed void would block them again; this model keeps '
                            'the surface open, as if the metal grew out of it (a hillock)')

    def _warn_once(self, void, text) -> None:
        if not getattr(void, 'warned', False):
            void.warned = True
            self.runtime_warnings.append(text)

    # --- results -------------------------------------------------------------
    @property
    def volume_factor(self) -> float:
        """Whole body over the assembled integrals: the ring angle of (r, z), else 1 (planar: per m of depth)."""
        return self.ring_angle if self.axisymmetric else 1.0

    def _publish(self) -> None:
        _, gradient = element_means(self.system.element_integrals())
        if self._drive is not None:
            gradient = gradient - self._drive
        volume = np.where(self.migrates, self._laws[ATOMIC_VOLUME], 1.0)
        fields = {STRESS: np.where(self.migrates, self.system.centroid_values(), 0.0),
                  ATOM_FLUX: self._mobility / volume * np.linalg.norm(gradient, axis=1),
                  STRESS_DIFFUSIVITY: self._mobility * self._laws[MODULUS],
                  TEMPERATURE: np.where(self.migrates, self._temperature(), 0.0)}
        for name, values in fields.items():
            self._publish_field(name, values)

    def _publish_field(self, name, values) -> None:
        self.xp.copyto(self._arrays[name], self.xp.asarray(values, dtype=DTYPE))

    def scalars(self) -> dict:
        """PhysicsType.scalar_outputs: largest_stress, smallest_stress, total_void_volume, per held surface
        <feature>_volume and <feature>_nucleation_time."""
        if not self._solved:
            return {}
        stress = self.system.values[self.metal_nodes]
        lost = float(self._compliance @ (self._start_values - self.system.values)) * self.volume_factor
        values = {'largest_stress': float(stress.max()), 'smallest_stress': float(stress.min()),
                  'total_void_volume': lost}
        for void in self.voids:
            values[f'{void.name}_volume'] = void.volume
            values[f'{void.name}_nucleation_time'] = void.nucleation_time
        return values

    def add_record(self, record) -> MigrationRecord:
        """Add a record or a held surface (before finalize)."""
        self.records.append(record)
        return record

    def _field(self, component) -> tuple:
        if component not in FIELD_INFOS:
            raise KeyError(f"{self._label()} has no field '{component}'")
        return self.element_field(self._arrays[component])

    def _time_label(self):
        return f't = {self.time:.6g} s' if self.transient else None

    def _before_mesh_motion(self) -> None:
        raise NotImplementedError(f'{self._label()}: migration does not follow a moving mesh')

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ---
    def solution_state(self, materials=False) -> dict:
        return {'values': self.system.values.copy(), 'arrays': host_copies(self._arrays), 'time': self.time,
                'start': self._start_values, 'started': self.started, 'slots': dict(self._slots),
                'voids': [(void.is_open, void.nucleation_time, void.volume, void.rate) for void in self.voids]}

    def restore_solution(self, state) -> None:
        """Write a solution_state back (also the start of the next step)."""
        write_host_into(self.system.values, state['values'])
        write_host_copies(self._arrays, state['arrays'])
        self.time, self._start_values, self.started = state['time'], state['start'], state['started']
        self._slots = dict(state['slots'])   # the arrays are replaced, never written in place
        self._laws_dirty = self._drive_dirty = True
        self._start_dirty = self._start_values is None
        for void, (is_open, nucleation_time, volume, rate) in zip(self.voids, state['voids']):
            changed = void.is_open != is_open
            void.is_open, void.nucleation_time, void.volume, void.rate = is_open, nucleation_time, volume, rate
            if changed:
                self._set_facet_condition(void.handle, self._side(void))


def _node_regions(element_nodes, n_nodes) -> np.ndarray:
    """Number of the connected piece of metal per node (int; nodes off the metal: pieces of their own)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    first = np.repeat(element_nodes[:, 0], element_nodes.shape[1] - 1)
    others = element_nodes[:, 1:].ravel()
    graph = coo_matrix((np.ones(others.size, dtype=np.int8), (first, others)), shape=(n_nodes, n_nodes))
    return connected_components(graph, directed=False)[1].astype(np.int64)


class MigrationPhysics(MigrationMixin, FEMDiffusionPhysicsBase):
    """Migration on a fem.domain.TriangleDomain: linear triangles, planar (per metre of depth) or (r, z)."""

    def __init__(self, domain, transient=False, time_step=math.inf, electric_field=None, temperature=COUPLED,
                 initial_stress=0.0, axisymmetric=False, linear_solver=None):
        self._init_migration(transient, time_step, electric_field, temperature, initial_stress)
        self._init_fem(domain, 1, linear_solver, axisymmetric, self._label, 'hydrostatic stress', _ANCHOR_TEXT,
                       _REMEDY_TEXT)
        self.prepare(domain)

    def renderer(self):
        return FEMFieldRenderer(self, self.name, FIELD_INFOS, self._time_label)

    fem_field = MigrationMixin._field

    def element_nodes(self) -> np.ndarray:
        return np.asarray(self.domain.mesh.triangles, dtype=np.int64)

    def facet_elements(self) -> np.ndarray:
        return self.domain.mesh.edge_elements

    def facet_nodes(self) -> np.ndarray:
        return self.domain.mesh.edges

    def face_facets(self, face) -> np.ndarray:
        return self.system.face_edges(face)

    def _add_facet_condition(self, facets, side) -> int:
        return self.add_edge_condition(facets, side)

    def _set_facet_condition(self, handle, side) -> None:
        self.set_edge_condition(handle, side)

    def _facet_condition(self, handle) -> tuple:
        return self.system.edge_conditions[handle]

    def _held_facet_dofs(self, facets) -> np.ndarray:
        return self.system.dofs.edge_dofs(facets)


class MigrationPhysics3D(MigrationMixin, FEMDiffusionPhysicsBase3D):
    """Migration on a fem.domain3d.TetrahedronDomain: linear tetrahedra."""

    def __init__(self, domain, transient=False, time_step=math.inf, electric_field=None, temperature=COUPLED,
                 initial_stress=0.0, linear_solver=None):
        self._init_migration(transient, time_step, electric_field, temperature, initial_stress)
        self.finalize_warnings = []
        self._init_fem(domain, 1, linear_solver, self._label, 'hydrostatic stress', _ANCHOR_TEXT, _REMEDY_TEXT)
        self.prepare(domain)

    def finalize(self) -> None:
        """Also: warnings of badly shaped tetrahedra."""
        super().finalize()
        self.finalize_warnings = sliver_warnings(self.domain.mesh)

    def renderer(self):
        return LagrangeSampleRenderer(self, self.name, FIELD_INFOS, self._time_label)

    lagrange_field = MigrationMixin._field

    def element_nodes(self) -> np.ndarray:
        return np.asarray(self.domain.mesh.tets, dtype=np.int64)

    def facet_elements(self) -> np.ndarray:
        return self.domain.mesh.face_elements

    def facet_nodes(self) -> np.ndarray:
        return self.domain.mesh.faces

    def face_facets(self, face) -> np.ndarray:
        return self.system.face_faces(face)

    def _add_facet_condition(self, facets, side) -> int:
        return self.add_surface_condition(facets, side)

    def _set_facet_condition(self, handle, side) -> None:
        self.set_surface_condition(handle, side)

    def _facet_condition(self, handle) -> tuple:
        return self.system.surface_conditions[handle]

    def _held_facet_dofs(self, facets) -> np.ndarray:
        return self.system._dirichlet_dofs(facets)
