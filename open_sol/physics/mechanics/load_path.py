"""Load path of the large-deflection shell and the large-rotation frame (load_path study): their Newton solver
(shell_large_deflection.LargeDeflection) as an arc_length.PathProblem, the hooks solve_load_path / select_path_point
(LoadPathFollowing, a mixin of the two physics) and the table of the points."""
# The equations: f_int(u; s_c + lambda s_l) = f_c + lambda f_l. The constant part (f_c, s_c: loads with constant_load,
# film stress, temperature, bias voltages) is applied first by the ordinary static solve, whose refusal of an unstable
# state stays in force there; the rest, taken at t = 0, is multiplied by lambda from 0 on. s are the element loads the
# Newton solver takes beside the nodal ones: initial stress resultants of a shell, member and thermal loads of a frame;
# f_int is affine in them, so the drive is dr/dlambda = f_l - (f_int(u; s_l) - f_int(u; 0)).
# States on the path are never refused as unstable: the number of unstable motions is reported per point. The Newton
# solver keeps its rule (LargeDeflection.show marks a path state as shown only: the next static solve starts from the
# unloaded structure).
from dataclasses import dataclass, field

import numpy as np

from .arc_length import LIMIT_KIND, PathOptions, PathProblem, StepFailed, follow_path
from .plate_shell_dynamics import equilibrated_superlu
from .shell_large_deflection import _NotConverged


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


@dataclass(eq=False)
class LoadPathSolve:
    """A followed path: the EquilibriumPath (points filled while it runs) and one row of numbers per point."""
    problem: NewtonPathProblem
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
    """solve_load_path / select_path_point of a physics with a LargeDeflection solver. The physics provides
      _path_start() -> (LargeDeflection, (nodal, element) constant loads, the same scaled ones, symmetric): solves the
          static state of the constant loads first; ValueError without its large-deflection setting,
      _path_weight() -> PathProblem.weight over the unknowns,
      _show_path_state(u, loads, reaction, load_factor): loads = (nodal, element); reaction over the unknowns,
      _path_reactions() -> {support: {column: force}}, _largest_displacement() [m],
      _probe_values() -> {probe feature: value of the shown state}, _probe_unit(probe feature) -> str."""

    def _prepare_load_path(self) -> None:
        self.path_solve, self.selected_path_point, self.path_stops = None, None, []

    def add_path_stop(self, name, probe, value) -> None:
        self.path_stops.append(PathStop(name, probe, abs(float(value))))

    def solve_load_path(self, options, progress=None) -> LoadPathSolve:
        """The path of the load_path study (options: its settings by name); progress(points kept, label) after every
        point (raise to cancel). The last point stays shown."""
        newton, constant, live, symmetric = self._path_start()
        if not (np.any(live[0]) or np.any(live[1])):
            raise ValueError(f'{self._label()}: the load path needs a load to scale: every load is constant or zero at '
                             't = 0')
        for stop in self.path_stops:
            if stop.probe not in self._probe_values():
                raise ValueError(f"{self._label()}: '{stop.name}' stops at '{stop.probe}', which is no probe of it")
        solve = self.path_solve = LoadPathSolve(NewtonPathProblem(newton, constant, live, self._path_weight(),
                                                                  symmetric))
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

        solve.path = follow_path(solve.problem, newton.accepted[0], PathOptions(
            load_max=float(options['load_factor_max']), load_min=float(options['load_factor_min']),
            first_load_step=float(options['first_load_step']), largest_load_step=float(options['largest_load_step']),
            max_points=int(options['max_points']), tolerance=newton.tolerance, max_iterations=newton.max_iterations,
            max_cuts=int(options['max_step_cuts'])), stop, keep)
        newton.n_iterations += solve.path.n_iterations
        newton.n_cuts += solve.path.n_cuts
        newton._note_rotation(max((point.state for point in solve.points),
                                  key=lambda state: float(np.abs(state).max())))
        return solve

    def select_path_point(self, number) -> None:
        """Show point `number` (1-based) of the followed path."""
        if self.path_solve is None or not 1 <= int(number) <= len(self.path_solve.points):
            raise ValueError(f'{self._label()}: no point {number} on a load path')
        point, problem = self.path_solve.points[int(number) - 1], self.path_solve.problem
        nodal, elements = problem.loads(point.load_factor)
        reaction = problem.newton.internal_forces(point.state, elements) - nodal
        problem.newton.show(point.state, nodal, elements)
        self._show_path_state(point.state, (nodal, elements), reaction, point.load_factor)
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
            units += ['N' if name.startswith('F') else 'N*m' for name in forces]
        rows = [[index + 1, point.load_factor, point.negative,
                 int(point.kind == LIMIT_KIND), row['largest_displacement'], *row['probes'].values(),
                 *(value for forces in row['reactions'].values() for value in forces.values())]
                for index, (point, row) in enumerate(zip(solve.points, solve.rows))]
        limits = [limit.load_factor for limit in solve.path.limits]
        return {'kind': 'table', 'columns': columns, 'units': units, 'rows': rows, 'ended': solve.path.ended,
                'limit_load_factors': limits, 'first_limit_load_factor': limits[0] if limits else float('nan'),
                'last_load_factor': solve.points[-1].load_factor}
