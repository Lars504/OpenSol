"""What the nonlinear solids (nonlinear_solid.py, nonlinear_solid3d.py) share with the rest of a model: NonlinearState,
their part that publishes their fields to other physics (state, field_dofs), takes the surface traction of a coupling,
starts a run with inertia from its static equilibrium or tells that it starts under a sudden load, and takes a step
back (coupling.threshold_switch). Host numpy; the state arrays on the run backend."""
# The mesh never moves: every field belongs to the material point that lay there in the undeformed body, also where
# another physics reads it. A coupling that needs the place in space goes through solid_moving_mesh, which moves the
# mesh by the displacement itself (any size of it; the mesh must not fold).
# Coupled traction: per undeformed length / area, as the forces of definitions_ale (a facet's whole force over its
# reference size, so it is right at any deformation). It runs through a TemperatureInput slot: over a time step from
# the value the last one ended at to the present one, and with the load factor in a stationary solve.
# Start of a run with inertia (step, before the first one): static_equilibrium ramps every input at the start time over
# load_steps increments with the machinery of the stationary solve (snaps and unstable states are told, rate-dependent
# laws are relaxed), then the start acceleration of _initial_state is that of the Newton residual, zero but for its
# tolerance. initial_values: from the undeformed or the given shape; inputs that are already there then act as a shock.
# A step taken back: the arrays of the committed state are kept by reference (none is written in place, see
# snap_through._STATE), contacts, fatigue records and the turning loss are copied. n_solves goes on: a repeated step is
# a new state for the couplings.
import copy
from collections.abc import Mapping

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE
from ...core.model_check import model_check_of
from ...core.monitors import probe_counts, rewind_probes
from .point_hold import PointHolds
from .stress_measures import STRESS_MEASURES_2D, STRESS_MEASURES_3D

INITIAL_VALUES, STATIC_EQUILIBRIUM = 'initial_values', 'static_equilibrium'
INITIAL_STATES = (INITIAL_VALUES, STATIC_EQUILIBRIUM)   # = structural_dynamics.INITIAL_STATES
JUMP_SHARE = 0.5             # of the largest initial speed: a change of velocity within one element that is a jump
SUDDEN_SHARE = 1e-6          # of an input one step later: a smaller start value is round-off of its time function
SUDDEN_TEMPERATURE = 1e-3    # [K] a smaller start value is round-off of the single-precision temperature field
SUDDEN_STRAIN = 1e-9         # the same of a swelling strain
SHAPE_WITH_EQUILIBRIUM = ('initial_state static_equilibrium finds the start shape itself and takes no initial '
                          'displacement (u_x, u_y, u_z of initial_values): leave them empty, or set initial_state to '
                          'initial_values')
_CENTROID_WEIGHTS = {(3, 1): (1.0 / 3.0, 0.0), (3, 2): (-1.0 / 9.0, 4.0 / 9.0),   # (corners, order) -> basis at the
                     (4, 1): (0.25, 0.0), (4, 2): (-0.125, 0.25)}                  # centroid: of a corner, of an edge


def published_fields(infos) -> tuple:
    """The FieldInfos other physics may read (PhysicsType.state_fields) of a nonlinear solid's display fields."""
    return tuple(info for info in infos if info.name not in STRESS_MEASURES_2D + STRESS_MEASURES_3D
                 and not info.on_request)


class _SolidState(Mapping):
    """state(): one value per mesh element (0 off the solid; displacements and velocities at the element centre),
    computed on access and kept until the state changes."""

    def __init__(self, solid):
        self._solid = solid

    def __getitem__(self, name):
        return self._solid._state_array(name)

    def __iter__(self):
        return iter(self._solid.state_names)

    def __contains__(self, name):   # without computing it
        return name in self._solid.state_names

    def __len__(self):
        return len(self._solid.state_names)


class NonlinearState(PointHolds):
    """NonlinearSolidPhysics's part (module header)."""

    initial_state = INITIAL_VALUES
    _shock = False              # inputs acted on the body at rest at the start (_tell_sudden_start)
    _static_phase = False       # the equilibrium of the start is being solved
    _state_arrays = None        # (the outputs it belongs to, {name: array}) of _state_array
    _inputs_at_start = False    # step_state fixed the coupled inputs of the first dynamic step
    _coupled_traction = None    # (facets, (t_x, t_y[, t_z]) per mesh facet) of set_coupled_traction
    _coupled_load = None        # TemperatureInput of its load vector (_assemble)
    _initial_values = ()        # (element mask, displacement, velocity) of add_initial_values
    _initial_shape = False      # one of them sets a displacement

    # ---- fields for other physics ----
    @property
    def state_names(self) -> tuple:
        return tuple(info.name for info in published_fields(self.field_infos.values()))

    def state(self) -> Mapping:
        return _SolidState(self)

    def field_dofs(self, name):
        """fem dof map of a state field or source slot (the transfer contract): one value per element (P0)."""
        if name not in self.state_names and name not in self.source_slot_names:
            raise ValueError(f"{self._label()} has no state field or source slot '{name}'")
        return self._p0_dofs()

    def _state_array(self, name):
        if name not in self.state_names:
            raise KeyError(f'{self._label()}: no state field {name!r}')
        if self._assembler is None:   # a material expression at the build, before the solid is assembled
            return self.domain.xp.zeros(self.domain.n_elements, dtype=DTYPE)
        outputs, kept = self._ensure_outputs(), self._state_arrays   # another dict for every shown state
        if kept is None or kept[0] is not outputs:
            kept = self._state_arrays = outputs, {}
        if name not in kept[1]:
            kept[1][name] = self.domain.xp.asarray(self._element_values(name), dtype=DTYPE)
        return kept[1][name]

    def _element_values(self, name) -> np.ndarray:
        values = self._ensure_outputs()[name]
        if name not in self.nodal_outputs:
            return values
        if name == 'u_abs':
            axes = [other for other in self.nodal_outputs if other.startswith('u_') and other != 'u_abs']
            return np.sqrt(sum(self._element_values(axis) ** 2 for axis in axes))
        dofs = self._display_dofs()
        corners = 4 if self.system.components == 3 else 3
        at_corner, at_edge = _CENTROID_WEIGHTS[corners, self.order]
        local = np.asarray(values)[dofs.element_dofs]
        centre = at_corner * local[:, :corners].sum(axis=1) + at_edge * local[:, corners:].sum(axis=1)
        return np.where(self._solid, centre, 0.0)

    @property
    def solid_elements(self):
        """Read-only host bool (n_elements,) of the elements with stiffness; None before the first assembly."""
        if self._assembler is None:
            return None
        solid = np.array(to_host(self._solid), dtype=bool)
        solid.flags.writeable = False
        return solid

    def assemble_start(self) -> None:
        """The assembly of the first step, for a coupling that reads solid_elements before it."""
        if self._dirty:
            self._assemble()

    # ---- traction of a coupling ----
    def set_coupled_traction(self, facets, *tractions) -> None:
        """Replace the coupled surface traction [Pa per undeformed length / area] (a coupling hook, physics/ale): t_x,
        t_y (, t_z) per mesh edge / face, applied on mesh `facets` beside a solid element; facets None clears it."""
        if facets is None:
            self._coupled_traction = None
        else:
            mesh = self.domain.mesh
            count = int(mesh.n_faces) if self.system.components == 3 else len(mesh.edges)
            values = tuple(np.array(value, dtype=np.float64).reshape(-1) for value in tractions)
            if len(values) != self.system.components or any(value.size != count for value in values):
                raise ValueError(f'{self._label()}: a coupled traction needs {self.system.components} components with '
                                 f'one value per mesh facet ({count}), got {[value.size for value in values]}')
            self._coupled_traction = np.array(facets, dtype=np.int64), values
        if self._coupled_load is not None:
            changed = self._coupled_load.set_coupled(self._coupled_traction_vector())
            self._loads_dirty = self._loads_dirty or changed

    def _bind_coupled_traction(self, n_vector) -> None:
        """A new assembly: the slot of its load vector."""
        from .material_points import TemperatureInput
        self._coupled_load = TemperatureInput(n_vector, slot='coupled_traction')
        if self._coupled_traction is not None:
            self._coupled_load.set_coupled(self._coupled_traction_vector())

    def _coupled_traction_vector(self) -> np.ndarray:
        if self._coupled_traction is None:
            return np.zeros(self._assembler.n_vector)
        facets, values = self._coupled_traction
        return self._traction_vector(facets, values)

    @property
    def _slots(self) -> tuple:
        """The coupled inputs that arrive between the steps."""
        slots = self._temperature, self._swelling
        return slots if self._coupled_load is None else (*slots, self._coupled_load)

    # ---- the start of a run with inertia ----
    def add_initial_values(self, mask, displacement, velocity) -> None:
        """Initial displacement / velocity components (each a number, a callable of the (n, d) dof points or None =
        unset) on every dof of the solid elements under mask; held dofs keep their prescribed values, at rest. A later
        feature overwrites the components it sets."""
        if not self.dynamic:
            raise ValueError(f'{self._label()}: initial values need time_integration newmark or generalized_alpha in a '
                             'time_dependent study')
        self._initial_values = (*self._initial_values, (np.asarray(to_host(mask), dtype=bool).reshape(-1),
                                                        tuple(displacement), tuple(velocity)))
        self._dirty = True

    def _place_initial_values(self) -> None:
        """_u, _v of the initial values on the assembled dofs (the reference state without any)."""
        self._initial_shape = False
        if not self._initial_values:
            return
        dofs, components = self._solid_dofs(), self.system.components
        points = np.asarray(dofs.dof_points(), dtype=np.float64)
        rows = getattr(dofs, 'elements', None)   # 2D: the map of the solid elements alone
        state = [np.zeros((len(points), components)) for _ in range(2)]
        for mask, *entries in self._initial_values:
            chosen = mask & self._solid
            members = np.unique(dofs.element_dofs[chosen if rows is None else chosen[rows]])
            for index, (target, values) in enumerate(zip(state, entries)):
                for component, value in enumerate(values):
                    if value is None:
                        continue
                    target[members, component] = value(points[members]) if callable(value) else float(value)
                    self._initial_shape = self._initial_shape or index == 0
        if not all(np.isfinite(values).all() for values in state):
            raise ValueError(f'{self._label()}: an initial value is not finite at some node')
        if self._initial_shape and self.initial_state == STATIC_EQUILIBRIUM:
            raise ValueError(f'{self._label()}: {SHAPE_WITH_EQUILIBRIUM}')
        self._u = state[0].reshape(-1)
        self._v = np.where(self.system.free, state[1].reshape(-1), 0.0)

    def _start_dynamics(self, start, end) -> None:
        """Before the first step [start, end] of a run with inertia: the coupled inputs at its start and, asked for,
        the equilibrium under every input there."""
        if not self._inputs_at_start:
            for slot in self._slots:
                slot.start_at_slot()
        if self.initial_state != STATIC_EQUILIBRIUM:
            return
        slots = self._slots
        for slot in slots:
            slot.open_step_to(start, end, slot.committed)   # rise(start): the value at the start of the step
        self._load_time, self._static_phase = start, True
        try:
            final = self._inputs(start)
            self._branch_ends = final.unloaded, final
            for index in range(self.load_steps):
                self._march(index / self.load_steps, (index + 1) / self.load_steps, 0, self._branch_increment)
        except RuntimeError as exc:
            raise RuntimeError(f'{exc}. This is the static equilibrium the run starts from (initial_state '
                               f'{STATIC_EQUILIBRIUM}); with initial_state {INITIAL_VALUES} it starts from the '
                               'undeformed body instead') from None
        finally:
            self._branch_ends, self._static_phase = None, False
        for slot in slots:
            slot.close_step()
        self._solved, self.time = True, start
        self.n_solves += 1
        self._record_probes(start, False)

    def _tell_velocity_jump(self) -> None:
        """One line when the initial velocity jumps within an element and rayleigh_beta meets it: there the damping
        stress beta rho c^2 dv / h outweighs that of the impact itself, rho c dv / 2, where beta c / h > 1 / 2."""
        beta = self.rayleigh[1]
        if not self._initial_values or not beta > 0.0:
            return
        dofs = self._solid_dofs()
        corners = dofs.element_dofs[:, :self.system.components + 1]
        speeds = self._v.reshape(-1, self.system.components)
        points = np.asarray(dofs.dof_points(), dtype=np.float64)
        change, size = (np.linalg.norm(np.ptp(values[corners], axis=1), axis=1) for values in (speeds, points))
        largest = float(np.linalg.norm(speeds, axis=1).max(initial=0.0))
        if not change.max(initial=0.0) > JUMP_SHARE * largest:
            return
        rows = getattr(dofs, 'elements', None)   # 2D: the map of the solid elements alone
        density, modulus = self._density, self._assembler.element_means(self._reference_moduli()[:, 0, 0])
        if rows is not None:
            density, modulus = density[rows], modulus[rows]
        sizes = np.maximum(density, 0.0) * modulus   # (rho c)^2
        stress = beta * modulus * change / size
        found = (change > JUMP_SHARE * largest) & (stress > 0.5 * np.sqrt(sizes) * change) & (sizes > 0.0)
        if not found.any():
            return
        worst = int(np.argmax(np.where(found, stress, 0.0)))
        place = ', '.join(f'{value:.4g}' for value in points[corners[worst]].mean(axis=0))
        model_check_of(self.domain).warn(
            f'{self._label()}: the initial velocity jumps by {change[worst]:.3g} m/s within one element near ({place}) '
            'm, between material that moves and material at rest (or a support)',
            f'rayleigh_beta resists this jump at once with about {stress[worst]:.3g} Pa, a value that grows as the '
            'mesh is refined, which takes energy out and throws the first steps (they are cut, above all with '
            'contact). Set rayleigh_beta to 0 and damp the vibrations with generalized_alpha (rho_infinity below 1), '
            'let the velocity change over several elements (an expression of the coordinates), or start at rest and '
            'speed the part up by a short push', key=(self.name, 'velocity jump'))

    def _tell_sudden_start(self, start, end) -> None:
        """One line when inputs that are already there at the start hit a body at rest: nothing for those that begin at
        zero, nor for a body the user deflected. _initial_state(start) has run; [start, end]: the first step."""
        if self._initial_shape or self.initial_state == STATIC_EQUILIBRIUM:
            return
        found, free = [], self.system.free

        def sudden(value, later) -> bool:
            size, next_size = (float(np.abs(part).max(initial=0.0)) for part in (value, later))
            return size > SUDDEN_SHARE * next_size

        if sudden(self._external0[free], self._external(end)[free]):
            found.append('a load')
        pressures = [contact.pressure for contact in self.contacts if hasattr(contact, 'pressure')]
        if any(sudden(np.atleast_1d(pressure(start)), np.atleast_1d(pressure(end))) for pressure in pressures):
            found.append('a pressure')
        held, now = ~free, self.system.held_values.copy()
        self._set_held(end)
        later = self.system.fixed_values()[held]
        self.system.held_values[...] = now
        if sudden(self.system.fixed_values()[held], later):
            found.append('a prescribed displacement')
        rise, swelling = self._temperature.rise(start), self._swelling.rise(start)
        if rise is not None and self._expansion_coefficients().any():
            size = float(np.abs(rise[self._solid]).max(initial=0.0))
            if size > SUDDEN_TEMPERATURE:
                found.append(f'a temperature change of up to {size:.3g} K')
        if swelling is not None:
            size = float(np.abs(swelling[self._solid]).max(initial=0.0))
            if size > SUDDEN_STRAIN:
                found.append(f'a swelling strain of up to {size:.3g}')
        self._shock = bool(found)
        if found:
            model_check_of(self.domain).warn(
                f'{self._label()}: at the start (t = {start:.4g} s) {" and ".join(found)} already act'
                f'{"s" if len(found) == 1 else ""} on the undeformed body at rest',
                'this is a shock: the body swings about its equilibrium, at first up to about twice the static '
                f'displacement. To start in equilibrium set initial_state to {STATIC_EQUILIBRIUM}; to load it gently '
                'let the input grow from zero', key=(self.name, 'sudden start'))

    # ---- points held in place (point_hold.py) ----
    _contact_size = _force_scale = 0.0   # sum of the nodal contact forces, force scale of the last increment

    def _force_sizes(self) -> tuple:
        load, internal = self.system.force_sizes()
        return load + self._contact_size, max(internal, self._force_scale)

    # ---- steps taken back (PhysicsSolver.repeat_refusal) ----
    _STEPPED = ('_a', '_internal0', '_contact0', '_external0', '_last_step', '_last_curvature', '_largest_curvature',
                '_unstable_told', '_snaps_told', '_solved', 'time', '_inputs_at_start')

    def repeat_refusal(self) -> str:
        return ''   # not stepping: every solve starts from the undeformed state, so it follows from the inputs alone

    @property
    def follows_inputs(self) -> bool:
        """A step that ends on inputs handed over just before it is right at any step length (coupling.threshold_switch
        lets the physics that feed this one step first)."""
        return self.stepping

    def step_state(self):
        """The committed state, what the next step starts from beside it, and the records."""
        samples = probe_counts(self.probes), probe_counts(self._averages)
        if not self.stepping:
            return {'samples': samples}
        if self._dirty:
            self._assemble()
        if self.dynamic and self._a is None and not self._inputs_at_start:   # the first step: its inputs may arrive
            for slot in self._slots:                                         # for its end before it runs
                slot.start_at_slot()
            self._inputs_at_start = True
        return {'state': self._static_state(), 'stepped': {name: getattr(self, name) for name in self._STEPPED},
                'slots': [slot.committed for slot in self._slots],
                'turning': copy.copy(self._turning_loss),   # its numbers change, its arrays do not
                'fatigue': [check.recorded() for check in getattr(self, 'fatigue_checks', ())], 'samples': samples}

    def restore_step(self, state) -> None:
        for entries, counts in zip((self.probes, self._averages), state['samples']):
            rewind_probes(entries, counts)
        if not self.stepping:
            return
        self._put_state(state['state'])
        for name, value in state['stepped'].items():
            setattr(self, name, value)
        for slot, committed in zip(self._slots, state['slots']):
            slot.start_from(committed)
        self._turning_loss = copy.copy(state['turning'])
        for check, recorded in zip(getattr(self, 'fatigue_checks', ()), state['fatigue']):
            check.put_back(recorded)
        self._untold_step = None
        self.n_solves += 1   # another state than the one the couplings read last

    def accept_step(self, state) -> None:
        """A repeated step that went over a known snap in one motion (continued_solid._pass_snap) is marched once more
        to find and tell the moment of its snap; then the accepted state is put back."""
        if self._untold_step is None:
            return
        (start, end), self._untold_step = self._untold_step, None
        final, stepped = self._static_state(), {name: getattr(self, name) for name in self._STEPPED}
        reached = [slot.committed for slot in self._slots]
        self._put_state(state['state'])
        for name, value in state['stepped'].items():
            setattr(self, name, value)
        self._told_start, self._unstable_told = None, True   # search again; an unstable state is told already
        for slot, committed, value in zip(self._slots, state['slots'], reached):
            slot.start_from(committed)
            slot.open_step_to(start, end, value)
        try:
            self._step_march(start, end)
        except RuntimeError as exc:
            model_check_of(self.domain).warn(
                f'{self._label()}: snap-through in the step from t = {start:.6g} s to {end:.6g} s, whose moment the '
                f'search did not find ({exc})')
        finally:
            self._put_state(final)
            for name, value in stepped.items():
                if name != '_snaps_told':
                    setattr(self, name, value)
            for slot in self._slots:
                slot.close_step()
