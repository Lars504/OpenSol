"""StillFilm: the time stepper of a run in time in which the film stays at rest and only what lives on it moves, the vortices
of a 3D film."""
import math

import numpy as np

from .nonlinear import FilmState
from .solver import ShownWave


class StillFilm:
    """In the place of nonlinear.FilmTimeStepper: the solver's time_participants move over the film at rest. longest [s]: of
    a step, at whose end their places are recorded. Whatever would move the film is refused."""

    still, wall, light = True, None, None
    temperature_change = None

    def __init__(self, solver, longest):
        if not (math.isfinite(longest) and longest > 0.0):
            raise ValueError(f'{solver.label}: the time step must be > 0, got {longest!r}')
        self.solver, self.longest = solver, float(longest)
        self.time, self.steps, self._started = 0.0, 0, False

    # ---- registration: nothing that moves the film ----
    def _refuse(self, name, *_, **__):
        raise ValueError(f"{self.solver.label}: '{name}' moves or heats the film, which is at rest in a run in time with "
                         f"vortices "
                         'that move on a 3D solid')
    add_drive = add_initial = set_light = _refuse

    def set_heat(self, make) -> None:
        self._refuse('heat')

    def set_solid(self, make) -> None:
        self._refuse('solid_superfluid_motion')

    def add_record(self, record):
        return self._refuse(type(record).__name__)

    def include(self, name) -> None:
        """A term that acts on waves: there are none."""

    # ---- steps ----
    def dt_limit(self) -> float:
        return self.longest

    def start(self, time=0.0) -> None:
        """The film at rest, solved once."""
        if not self._started:
            self._started, self.time = True, float(time)
            self._show()

    def step(self, solver, t, dt) -> None:
        self.start(t)
        if dt is None or not (math.isfinite(dt) and dt > 0.0):
            return                                         # a flush at the end of a run
        parts = max(1, math.ceil(dt / self.longest * (1.0 - 1e-9)))
        for part in range(parts):
            begin, span = t + part * dt / parts, dt / parts
            state = FilmState(begin + span, self.thickness, self.velocity_potential, self.thickness_change)
            for participant in solver.time_participants.values():
                participant.advance(solver, state, begin, span)
            self.steps += 1
        self.time = float(t + dt)
        self._show()

    def _show(self) -> None:
        self.solver.show_later(ShownWave(self.thickness_change, 0j * self.thickness_change, f't = {self.time:.6g} s'))

    # ---- what the solver shows and stores ----
    @property
    def thickness(self) -> np.ndarray:
        return self.solver.profile.thickness

    @property
    def thickness_change(self) -> np.ndarray:
        return np.zeros(self.solver.static_space.n_dofs)

    velocity_potential = thickness_change

    @property
    def background_velocity(self):
        """(m, q, 3) [m/s] of the vortices where they were drawn, on which the film at rest is built."""
        return self.solver.background_velocity(self.solver.static_space)

    def warmth(self, time) -> None:
        return None

    def scalars(self, solver) -> dict:
        return {}

    def conservation_records(self) -> list:
        """solver_hooks.ConservationSolver: that of the vortices."""
        history = None if self.solver.vortices is None else self.solver.vortices.history
        if history is None or len(history.times) < 2:
            return [{'check': 'vortex_energy_balance', 'skipped': 'no time step was taken'}]
        balance = history.balance()
        scale = max(abs(history.energies[0]), *(abs(own) for own in history.losses[-1].values()))
        return [{'check': 'vortex_energy_balance', 'residual': abs(balance[-1] - balance[0]) / scale if scale else 0.0,
                 'terms': {'kinetic_energy': history.energies[-1] - history.energies[0],
                           'pin_energy': history.pin_energies[-1] - history.pin_energies[0], **history.losses[-1]}}]

    def solution_state(self) -> dict:
        return {'time': self.time, 'steps': self.steps, 'started': self._started}

    def restore_solution(self, state) -> None:
        state = state or {'time': 0.0, 'steps': 0, 'started': False}
        self.time, self.steps, self._started = state['time'], state['steps'], state['started']
