"""Load path of the large-deflection shell and the large-rotation frame (load_path study): their Newton solver
(shell_large_deflection.LargeDeflection) as an arc_length.PathProblem, the hooks solve_load_path / select_path_point
(LoadPathFollowing, a mixin of the two physics and, with the problem of solid_load_path.py, of the nonlinear solids)
and the table of the points."""
# The equations: f_int(u; s_c + lambda s_l) = f_c + lambda f_l. The constant part (f_c, s_c: loads with constant_load,
# film stress, bias voltages, and what load_path_scales leaves constant) is applied first by the ordinary static solve,
# whose refusal of an unstable state stays in force there; the rest, taken at t = 0, is multiplied by lambda from 0 on.
# s are the element loads the Newton solver takes beside the nodal ones: initial stress resultants of a shell, member
# and thermal loads of a frame; f_int is affine in them, so the drive is
# dr/dlambda = f_l - (f_int(u; s_l) - f_int(u; 0)).
# States on the path are never refused as unstable: the number of unstable motions is reported per point. The Newton
# solver keeps its rule (LargeDeflection.show marks a path state as shown only: the next static solve starts from the
# unloaded structure).
from dataclasses import dataclass, field

import numpy as np

from .arc_length import LIMIT_KIND, PathOptions, PathProblem, StepFailed, follow_path
from .plate_shell_dynamics import equilibrated_superlu
from .shell_large_deflection import _NotConverged

# what the load factor multiplies: the loads (the temperature is constant), the temperature (the loads are), or both
SCALE_LOADS, SCALE_TEMPERATURE, SCALE_ALL = LOAD_PATH_SCALES = ('loads', 'temperature', 'all')


class _PathFactor:
    """HostFactor of the tangent on the free unknowns, for vectors over all."""

    def __init__(self, newton, matrix, symmetric):
        self.newton, self.matrix, self.symmetric = newton, matrix, symmetric
        try:
            self.factor = equilibrated_superlu(matrix)
        except RuntimeError as exc:   # 'Factor is exactly singular'
            raise StepFailed(f'singular tangent ({exc})') from None
        newton.n_factorizations += 1

    def solve(self, rhs) -> np.ndarray:
        solution = np.zeros(self.newton.n_dofs)
        solution[self.newton.free] = self.factor.solve(rhs[self.newton.free])
        return solution

    def negative(self):
        """Unstable motions; an unsymmetric tangent (moments of a fixed axis on a space frame): 1 when det K < 0, which
        proves at least one, else 0."""
        from ...solvers.sparse_direct import superlu_counting_inertia, superlu_inertia
        inertia = superlu_inertia(self.factor.lu)
        if inertia is None:   # rows were exchanged: a factor for counting only
            scale = self.factor.scale
            scaled = self.matrix.copy()
            scaled.data *= np.repeat(scale, np.diff(scaled.indptr)) * scale[scaled.indices]
            try:
                inertia = superlu_counting_inertia(scaled)
            except RuntimeError:
                return None
            self.newton.n_factorizations += 1
        if inertia is None:
            return None
        return inertia[1] if self.symmetric else inertia[1] % 2


class NewtonPathProblem(PathProblem):
    """PathProblem of a LargeDeflection solver (or subclass): constant and live = (nodal loads (n_dofs,), element loads
    (m, 6)); weight as PathProblem.weight; symmetric: whether the tangent is."""

    def __init__(self, newton, constant, live, weight, symmetric=True):
        self.newton, self.constant, self.live, self.symmetric = newton, constant, live, symmetric
        self.weight = np.where(newton.free_mask, weight, 0.0)
        self._live_elements = bool(np.any(live[1]))
        self._linearised = None

    def loads(self, load_factor) -> tuple:
        """(nodal loads, element loads) at lambda."""
        return tuple(fixed + load_factor * scaled for fixed, scaled in zip(self.constant, self.live))

    def equilibrium(self, state, load_factor):
        newton = self.newton
        nodal, elements = self.loads(load_factor)
        try:
            operator, resultants = newton.tangent_operator(state), newton.resultants(state, elements)
            internal = newton._forces(state, operator, resultants)
            drive = self.live[0].copy()
            if self._live_elements:
                drive -= newton.element_load_forces(state, operator, self.live[1])
        except _NotConverged as exc:
            raise StepFailed(str(exc)) from None
        residual = nodal - internal
        residual[~newton.free_mask] = 0.0
        drive[~newton.free_mask] = 0.0
        self._linearised = operator, resultants
        return residual, drive, max(newton._norm(nodal), newton._norm(internal))

    def factorize(self):
        newton = self.newton
        return _PathFactor(newton, newton.pattern.reduced(newton.tangent_data(*self._linearised)), self.symmetric)

    def measure(self, force):
        return self.newton._norm(force)

    def advance(self, state, increment):
        return self.newton._moved(state, increment)

    # what LoadPathFollowing asks beside
    @property
    def start(self):
        return self.newton.accepted[0]

    @property
    def tolerance(self) -> float:
        return self.newton.tolerance

    @property
    def max_iterations(self) -> int:
        return self.newton.max_iterations

    @property
    def scales_nothing(self) -> bool:
        return not (np.any(self.live[0]) or np.any(self.live[1]))

    def finish(self, path) -> None:
        """Take the work of a followed path into the solver's counters."""
        newton = self.newton
        newton.n_iterations += path.n_iterations
        newton.n_cuts += path.n_cuts
        newton._note_rotation(max((point.state for point in path.points),
                                  key=lambda state: float(np.abs(state).max())))


class _ShownProblem(NewtonPathProblem):
    """NewtonPathProblem of a physics (LoadPathFollowing), which shows its states."""

    def __init__(self, physics, *args):
        super().__init__(*args)
        self.physics = physics

    def show(self, state, load_factor) -> None:
        """The physics at a point of the path."""
        nodal, elements = self.loads(load_factor)
        reaction = self.newton.internal_forces(state, elements) - nodal
        self.newton.show(state, nodal, elements)
        self.physics._show_path_state(state, (nodal, elements), reaction, load_factor)


def checked_scales(value) -> str:
    """The setting load_path_scales of a physics."""
    if value not in LOAD_PATH_SCALES:
        raise ValueError(f"load_path_scales must be one of {', '.join(LOAD_PATH_SCALES)}, got {value!r}")
    return value


@dataclass(eq=False)
class LoadPathSolve:
    """A followed path: the EquilibriumPath (points filled while it runs) and one row of numbers per point."""
    problem: PathProblem
    points: list = field(default_factory=list)
    rows: list = field(default_factory=list)   # {'largest_displacement', 'probes': {name}, 'reactions': {name: {..}}}
    path: object = None

    def label(self, index) -> str:
        point = self.points[index]
        count = point.negative
        state = ('stability unknown' if count is None else 'stable' if count == 0 else
                 f"{count} unstable motion{'s' if count > 1 else ''}")
        return (f'load factor = {point.load_factor:.6g}, {state}'
                + (f', {LIMIT_KIND}' if point.kind == LIMIT_KIND else ''))

    def labels(self) -> list:
        return [self.label(index) for index in range(len(self.points))]

    @property
    def warnings(self) -> list:
        return self.path.warnings

    def summary(self) -> str:
        path = self.path
        limits = ', '.join(f"{limit.load_factor:.6g} ({'maximum' if limit.maximum else 'minimum'})"
                           for limit in path.limits)
        return (f'{len(self.points)} points of the load path, {path.ended}; '
                + (f'limit points at load factor {limits}' if limits else 'no limit point')
                + f' ({path.n_iterations} Newton iterations, {path.n_cuts} steps cut)')


@dataclass(frozen=True)
class PathStop:
    """End of a path where |value| of the probe feature `probe` reaches `value`."""
    name: str
    probe: str
    value: float


class LoadPathFollowing:
    """solve_load_path / select_path_point of a physics with a LargeDeflection solver (a nonlinear solid:
    solid_load_path.py, with its own _path_problem). The physics provides
      _path_start() -> (LargeDeflection, (nodal, element) constant loads, the same scaled ones, symmetric): solves the
          static state of the constant loads first; ValueError without its large-deflection setting,
      _path_weight() -> PathProblem.weight over the unknowns,
      _show_path_state(u, loads, reaction, load_factor): loads = (nodal, element); reaction over the unknowns,
      _path_reactions() -> {support: {column: force}}, _largest_displacement() [m],
      _probe_values() -> {probe feature: value of the shown state}, _probe_unit(probe feature) -> str,
      _reaction_unit: of the forces of _path_reactions."""

    _reaction_unit = 'N'

    def _prepare_load_path(self) -> None:
        self.path_solve, self.selected_path_point, self.path_stops = None, None, []

    def add_path_stop(self, name, probe, value) -> None:
        self.path_stops.append(PathStop(name, probe, abs(float(value))))

    def solve_load_path(self, options, progress=None) -> LoadPathSolve:
        """The path of the load_path study (options: its settings by name); progress(points kept, label) after every
        point (raise to cancel). The last point stays shown."""
        problem = self._path_problem()
        if problem.scales_nothing:
            raise ValueError(f'{self._label()}: the load path has nothing to scale with load_path_scales '
                             f'{self.load_path_scales}: it is constant or zero at t = 0')
        for stop in self.path_stops:
            if stop.probe not in self._probe_values():
                raise ValueError(f"{self._label()}: '{stop.name}' stops at '{stop.probe}', which is no probe of it")
        solve = self.path_solve = LoadPathSolve(problem)
        largest = float(options['largest_displacement'])

        def keep(point):
            solve.points.append(point)
            self.select_path_point(len(solve.points))
            solve.rows.append({'largest_displacement': self._largest_displacement(), 'probes': self._probe_values(),
                               'reactions': self._path_reactions()})
            if progress is not None:
                progress(len(solve.points), solve.label(-1))

        def stop(point):
            row = solve.rows[-1]
            if 0.0 < largest <= row['largest_displacement']:
                return f"largest displacement {row['largest_displacement']:.6g} m reached"
            for entry in self.path_stops:
                if abs(row['probes'][entry.probe]) >= entry.value:
                    return f"'{entry.probe}' = {row['probes'][entry.probe]:.6g} reached ('{entry.name}')"
            return None

        solve.path = follow_path(problem, problem.start, PathOptions(
            load_max=float(options['load_factor_max']), load_min=float(options['load_factor_min']),
            first_load_step=float(options['first_load_step']), largest_load_step=float(options['largest_load_step']),
            max_points=int(options['max_points']), tolerance=problem.tolerance, max_iterations=problem.max_iterations,
            max_cuts=int(options['max_step_cuts'])), stop, keep)
        problem.finish(solve.path)
        return solve

    def _path_problem(self) -> PathProblem:
        """The PathProblem of the study with what NewtonPathProblem adds to it (start, show, ...), after the static
        state of the constant loads."""
        newton, constant, live, symmetric = self._path_start()
        return _ShownProblem(self, newton, constant, live, self._path_weight(), symmetric)

    def select_path_point(self, number) -> None:
        """Show point `number` (1-based) of the followed path."""
        if self.path_solve is None or not 1 <= int(number) <= len(self.path_solve.points):
            raise ValueError(f'{self._label()}: no point {number} on a load path')
        point = self.path_solve.points[int(number) - 1]
        self.path_solve.problem.show(point.state, point.load_factor)
        self.selected_path_point = int(number)

    def path_label(self) -> str:
        return f'path point {self.selected_path_point}: {self.path_solve.label(self.selected_path_point - 1)}'

    def path_table(self) -> dict:
        """Result 'table' of the equilibrium_path feature (columns: definition_load_path)."""
        solve = self.path_solve
        if solve is None or solve.path is None:
            raise ValueError(f"{self._label()}: no load path: run a 'load_path' study")
        first = solve.rows[0]
        columns = ['point', 'load_factor', 'unstable_motions', 'limit_point', 'largest_displacement']
        units = ['', '', '', '', 'm']
        for probe in first['probes']:
            columns.append(probe)
            units.append(self._probe_unit(probe))
        for support, forces in first['reactions'].items():
            columns += [f'{support}_{name}' for name in forces]
            units += [self._reaction_unit if name.startswith('F') else 'N*m' for name in forces]
        rows = [[index + 1, point.load_factor, point.negative,
                 int(point.kind == LIMIT_KIND), row['largest_displacement'], *row['probes'].values(),
                 *(value for forces in row['reactions'].values() for value in forces.values())]
                for index, (point, row) in enumerate(zip(solve.points, solve.rows))]
        limits = [limit.load_factor for limit in solve.path.limits]
        return {'kind': 'table', 'columns': columns, 'units': units, 'rows': rows, 'ended': solve.path.ended,
                'ordered': True,   # curves over a column follow the path (analytic.table_xy)
                'limit_load_factors': limits, 'first_limit_load_factor': limits[0] if limits else float('nan'),
                'second_limit_load_factor': limits[1] if len(limits) > 1 else float('nan'),
                'last_load_factor': solve.points[-1].load_factor}
