"""Rest shape of the membrane under electrodes, static pressure and its own stretching: Newton solves at given voltages or
at a given deflection (through pull-in), and the operators and the Duffing terms of small motion about it."""
# Residual on the free dofs of the real static system (no PML stretch, no ports; an absorbing ring is film held at its outer
# side): R(w) = K w + F(w) - mu f_e(w) - f. K: tension + bending at rest; F: stretching.py, its in-plane solve exact at
# every w; f_e: the electrodes at their bias voltages, mu = (factor on every bias)^2; f: the static pressures. The tangent K
# + int N0 (grad u x grad v) + (the nonlocal part, stretching.DeflectedFilm / DeflectedLine, with its extra unknowns) - mu c / g^3 is
# exact, so Newton ends quadratically.
#
# At a deflection q of the control point (the dof that the field moves most against its gap) mu is an unknown: with A a = -R, A
# b = f_e, dw = a + dmu b follows from w_control = q. dmu / dq = 1 / b_control along the curve: > 0 on the stable branch, 0 at
# the pull-in point (found as the root of it), < 0 beyond.
#
# Small motion about w0: the harmonic system of the film holds T + N0 in its coefficients (physics._read_coefficients, so
# the loss layers, ports and checks see the raised tension) and the rest, int A : (a x grad u) ... and - c / g^3, as a
# RestExtension of its matrices. What reads the pencil afterwards (modal stiffness, energies, reactions of the clamps, reduced
# sweeps, ports) then holds for the deflected film. loss_factor turns T + N0, stretching_loss_factor the nonlocal
# part; the field has no loss.
#
# Large motion w0 + Re(a phi e^jwt) + a^2 (x0 + Re(x2 e^2jwt)), P(u, v) = R(grad u x grad v) the relaxed tension of a
# product: with the quadratic force Q(u, v) and the cubic C(u, v, y) (symmetric, second and third derivative of the
# residual),
#     K1 x0 = -1/4 Q(phi, phi*),   (K - 4 w^2 M) x2 = -1/4 Q(phi, phi),
#     3/4 k3 = Re phi* . [Q(phi, x0) + 1/2 Q(phi*, x2) + 1/8 C(phi, phi, phi*)];
# a quadratic spring k2 alone, 2 w off every mode: k3 = -(10/9) k2^2 / k. Of the field Q = -p'' u v, C = -p''' u v y. The
# imaginary part is the loss that large motion adds (stretching_loss_factor): every P that oscillates gains j P''.
import math
from dataclasses import dataclass, field

import numpy as np

NEWTON_TOLERANCE = 1e-9    # last Newton step / largest deflection
ROUNDING_TOLERANCE = 1e-6  # the same where the steps no longer shrink (rounding in a stiff film)
MAX_ITERATIONS = 60
FOLD_STEPS = 40
FOLD_TOLERANCE = 1e-7      # of the deflection of the pull-in point
CLOSING_SHARE = 0.7        # largest part of the remaining gap a Newton step may close
CHECKED_DEFLECTION = 0.2   # x gap: from here on the way to an equilibrium is followed from the flat film
PATH_STEP = 0.1            # x gap


class NoEquilibrium(ValueError):
    """No equilibrium of the wanted kind (above pull-in, a closed gap, an iteration that does not settle)."""


@dataclass(eq=False)
class RestPoint:
    """One equilibrium: factor on the bias voltages, control deflection [m] towards the electrode from the state at 0 V,
    free-dof values, electrical gaps at the points, and d mu / d deflection."""
    factor: float
    deflection: float
    w: np.ndarray
    gaps: np.ndarray
    slope: float
    iterations: int = 0


@dataclass(eq=False)
class RestCurve:
    """Equilibria in the order of the deflection (solver_hooks.PullInSolver curve); fold: the pull-in point or None;
    voltage: bias [V] of the electrode of the control point at factor 1."""
    points: list
    voltage: float
    unit: str
    capacitances: list
    fold: RestPoint = None
    warnings: list = field(default_factory=list)
    moved: tuple = ()

    def summary(self) -> str:
        """Log line of the curve."""
        fold = 'no pull-in in the range' if self.fold is None else (
            f'pull-in at {abs(self.fold.factor * self.voltage):.6g} V, deflection {self.fold.deflection:.4g} m')
        return f'{len(self.points)} equilibria in {sum(point.iterations for point in self.points)} Newton steps: {fold}'

    def labels(self) -> list:
        return [f'V = {point.factor * self.voltage:.6g} V, deflection = {point.deflection * 1e9:.6g} nm'
                + (' (pull-in)' if point is self.fold else '') for point in self.points]


class RestExtension:
    """What a deflected film adds to the matrices of a harmonic system of `n_film` dofs beyond its raised tension: count
    further unknowns behind them (in-plane motion, massless) and one CSR on all of them."""

    def __init__(self, n_film, count, matrix, negative=0, masked=None):
        self.n_film, self.count, self.matrix, self.negative = n_film, count, matrix, negative
        self._masked = masked

    def masked(self, weight) -> 'RestExtension':
        """The energy form of the elements with weight 1 alone; None: nothing added, the same unknowns."""
        import scipy.sparse
        size = self.n_film + self.count
        matrix = scipy.sparse.csr_matrix((size, size)) if weight is None else self._masked(weight)
        return RestExtension(self.n_film, self.count, matrix)


class ExtendedSystem:
    """Mixin of the harmonic systems of the membrane: a RestExtension in their matrices (None: unchanged), its unknowns
    numbered behind those of w in the system and in the full numbering."""

    extension = None

    def set_extension(self, extension) -> None:
        kept = 0 if self.extension is None else self.extension.count
        self.extension = extension
        added = 0 if extension is None else extension.count
        if added != kept:
            self.values = np.zeros(self.values.size - kept + added, dtype=np.complex128)
        self.operator_dirty = True

    @property
    def extra_count(self) -> int:
        return 0 if self.extension is None else self.extension.count

    @property
    def film_ids(self) -> np.ndarray:
        """Full-numbering ids of the system's dofs of w."""
        return self.global_ids[:len(self.global_ids) - self.extra_count]

    @property
    def film_free(self) -> np.ndarray:
        """Free system dofs of w (the extra unknowns, all free, follow them)."""
        free = self.pencil.free
        return free[:free.size - self.extra_count]

    def _extended(self, terms) -> dict:
        """The _assemble_terms with the extension."""
        if self.extension is None:
            return terms
        count, n_film = self.extension.count, len(terms['global_ids'])
        if n_film != self.extension.n_film:
            raise RuntimeError(f'{self.label()}: the terms of the rest shape belong to another numbering')
        if count:
            for name in ('stiffness', 'damping', 'mass'):
                terms[name] = [_enlarged(matrix, n_film + count) for matrix in terms[name]]
            first = self.values.size - count
            terms['global_ids'] = np.concatenate((terms['global_ids'], first + np.arange(count)))
            terms['boundary_load'] = np.concatenate((terms['boundary_load'], np.zeros(count)))
            terms['in_window'] = np.concatenate((terms['in_window'], np.ones(count, dtype=bool)))
        terms['stiffness'].append(self.extension.matrix)
        return terms

    def _padded(self, values, fill=0):
        """A system vector of w with `fill` on the extra unknowns."""
        count = self.extra_count
        return np.concatenate((values, np.full(count, fill, dtype=values.dtype))) if count else values


def _enlarged(matrix, size):
    """CSR (size, size) of a square matrix with empty rows and columns behind it."""
    matrix = matrix.tocsr(copy=True)
    matrix.resize(size, size)
    return matrix


class RestShape:
    """Equilibria of one membrane. system: its assembled static system; film: ElectrodeFilm or None; stretch: its
    StretchingBase (uncondensed) or None; load: free-dof static load; factorize(real symmetric CSR) -> factor with
    solve_host."""

    def __init__(self, label, system, film, stretch, load, factorize, displacements, images=None):
        self.label, self.system, self.film, self.stretch, self.load = label, system, film, stretch, load
        self._factorize = factorize
        pencil = system.pencil
        self.free, self.n_film = pencil.free, pencil.shape[0]
        self.stiffness = pencil.part('stiffness').real.tocsr()
        self.displacements = displacements       # bool per free dof: w itself (no slope, no extra)
        self.images = images                     # per free dof, or None
        self.scale = self._extra_scale()
        self.point = None                        # the RestPoint at the bias
        self.flat = None                         # the RestPoint at 0 V
        self.iterations = 0
        if film is not None:
            self._control_point()

    # ---- operators ----
    def _extra_scale(self) -> float:
        if self.stretch is None:
            return 1.0
        size = float(np.mean(np.abs(self.stiffness.diagonal()))) or 1.0
        if self.stretch.gradient_rows == 1:
            held = self.stretch._stiffness_host
            return 1.0 / math.sqrt(size * float(held.max())) if held.any() else 1.0
        return math.sqrt(size / float(np.mean(self.stretch._stiffness.diagonal()))) if self.stretch.n_in_plane else 1.0

    def _forces(self, w, square) -> tuple:
        """(R, N or None, gaps or None, f_e or None) at w, mu = square."""
        residual = self.stiffness @ w - self.load
        tension = gaps = pull = None
        if self.stretch is not None:
            force, _, tension = self.stretch.evaluate(w)
            residual = residual + force
        if self.film is not None:
            gaps = self.film.gaps(w)
            pull = self.film.force(gaps, self.film.bias)
            residual = residual - square * pull
        return residual, tension, gaps, pull

    def _tangent(self, w, tension, gaps, square):
        """Real CSR on the free dofs of w and the extra unknowns."""
        import scipy.sparse
        matrix = self.stiffness
        if self.film is not None and square:
            matrix = matrix - self.film.stiffness(square * self.film.spring(gaps, self.film.bias))
        if self.stretch is None or not w.any():
            return matrix.tocsr(), 0
        matrix = matrix + self.stretch.tension_stiffness(tension)
        part = self.stretch.deflected(w, self.scale)
        keep = self._film_columns(part)
        form = part.matrix().real.tocsr()[keep][:, keep]
        padded = scipy.sparse.block_diag((matrix, scipy.sparse.csr_matrix((part.count,) * 2)))
        return (padded + form).tocsr(), part.count

    def _film_columns(self, part, free=True):
        """Columns of a deflected film's matrix: the dofs of the system (free ones), then the extra unknowns."""
        rows = np.arange(self.n_film) if part.n_film == self.n_film else self.system.global_ids[:self.n_film]
        return np.concatenate((rows[self.free] if free else rows, part.n_film + np.arange(part.count)))

    def _solver(self, w, tension, gaps, square, held=False):
        """solve(free-dof load) -> free-dof answer of the tangent, and its release; held: with control_spring at the control
        dof, which keeps it regular at the pull-in point."""
        import scipy.sparse
        matrix, count = self._tangent(w, tension, gaps, square)
        if held:
            matrix = matrix + scipy.sparse.csr_matrix(([self.control_spring], ([self.control], [self.control])),
                                                      shape=matrix.shape)
        try:
            factor = self._factorize(matrix)
        except RuntimeError as exc:
            raise NoEquilibrium(f'{self.label}: the film has no stiffness against a static load ({exc}): it needs tension or '
                                'bending_stiffness, and a hold') from None

        def solve(load):
            answer = np.real(factor.solve_host(np.concatenate((load, np.zeros(count)))))
            if not np.all(np.isfinite(answer)):
                raise NoEquilibrium(f'{self.label}: the static stiffness of the film is singular: it needs tension or '
                                    'bending_stiffness, and a hold')
            return answer[:load.size]
        return solve, getattr(factor, 'release', lambda: None)

    # ---- Newton ----
    def _shortened(self, w, step, gaps) -> float:
        """Largest factor <= 1 on a step that leaves every gap open."""
        if self.film is None:
            return 1.0
        closing = self.film.side * (self.film.matrix @ step)
        room = CLOSING_SHARE * (gaps - self.film.dielectric)
        over = closing > room
        return float(np.min(room[over] / closing[over])) if over.any() else 1.0

    def _newton(self, w, square, target=None) -> RestPoint:
        """The equilibrium at mu = square, or at the control deflection target (absolute [m]; mu then unknown)."""
        before = math.inf
        for iteration in range(1, MAX_ITERATIONS + 1):
            residual, tension, gaps, pull = self._forces(w, square)
            if self.film is not None and self.film.closed(gaps).any():
                raise NoEquilibrium(f'{self.label}: the film touches the electrode')
            solve, release = self._solver(w, tension, gaps, square, target is not None)
            try:
                if target is not None:      # the force of the spring at the wanted step
                    ahead = target - self._travel(w)
                    residual[self.control] -= self.control_sign * self.control_spring * ahead
                step = -solve(residual)
                along = None if pull is None else solve(pull)
                compliance = 0.0 if target is None else solve(self._unit_load())[self.control]
            finally:
                release()
            rise = 0.0
            if target is not None:
                rise = (ahead - self._travel(step)) / self._travel(along)
                step = step + rise * along
            short = self._shortened(w, step, gaps)
            w, square = w + short * step, square + short * rise
            self.iterations += 1
            size = float(np.abs(w[self.displacements]).max())
            change = float(np.abs(step[self.displacements]).max())
            if not math.isfinite(change):
                break
            settled = change <= NEWTON_TOLERANCE * size or (0.5 * before <= change <= ROUNDING_TOLERANCE * size)
            before = change
            if settled or size == 0.0:
                if square < 0.0:
                    break
                gaps = None if self.film is None else self.film.gaps(w)
                slope = math.inf if along is None or not self._travel(along) else 1.0 / self._travel(along)
                if target is not None:          # of the film without the spring
                    slope *= 1.0 - self.control_spring * compliance
                base = 0.0 if self.flat is None else self._travel(self.flat.w)
                return RestPoint(math.sqrt(square), 0.0 if self.film is None else self._travel(w) - base, w, gaps, slope,
                                 iteration)
        raise NoEquilibrium(f'{self.label}: the equilibrium did not settle in {iteration} Newton steps (last change '
                            f'{change / size if size else change:.1e} of the deflection; near 1e-6 it is rounding: a part '
                            'of the film is then stiffer than the rest by many orders of magnitude)')

    # ---- control point ----
    def _control_point(self) -> None:
        """The free displacement dof in front of an electrode whose gap the field closes first."""
        film, zero = self.film, np.zeros(self.free.size)
        gaps = film.gaps(zero)
        volts = film.bias if film.bias.any() else np.ones(len(film.electrodes))
        solve, release = self._solver(zero, None, None, 0.0)
        try:
            moved = solve(film.force(gaps, volts))
            alone = max(float(np.abs(solve(film.force(gaps, np.where(np.arange(len(volts)) == index, volts, 0.0)))
                                     [self.displacements]).max()) for index in range(len(volts)))
            # electrodes on both sides whose pulls cancel: the film stays flat up to an instability, no curve to follow
            self.balanced = float(np.abs(moved[self.displacements]).max()) <= 1e-9 * alone
            best = (-1.0, 0, 0)
            for index, electrode in enumerate(film.electrodes):
                if volts[index] == 0.0:
                    continue
                touched = np.unique(film.matrix[film.owner == index].indices)
                touched = touched[self.displacements[touched]]
                closing = np.where(moved[touched] * self._side(electrode) > 0.0, np.abs(moved[touched]), 0.0) / electrode.gap
                top = int(np.argmax(closing))
                if closing[top] > best[0]:
                    best = (float(closing[top]), int(touched[top]), index)
            _, self.control, self.control_electrode = best
            self.control_spring = 1.0 / float(solve(self._unit_load())[self.control])   # [N/m], see _solver
        finally:
            release()
        self.control_sign = self._side(film.electrodes[self.control_electrode])
        self.gap = film.electrodes[self.control_electrode].electrical_gap

    def _unit_load(self) -> np.ndarray:
        load = np.zeros(self.free.size)
        load[self.control] = 1.0
        return load

    @staticmethod
    def _side(electrode) -> float:
        return 1.0 if electrode.side == 'above' else -1.0

    def _travel(self, w) -> float:
        return self.control_sign * float(w[self.control])

    # ---- equilibria ----
    def _flat_point(self) -> RestPoint:
        """The equilibrium at 0 V (the static loads alone)."""
        if self.flat is None:
            zero = np.zeros(self.free.size)
            if not self.load.any():
                gaps = None if self.film is None else self.film.gaps(zero)
                point = RestPoint(0.0, 0.0, zero, gaps, math.inf)
                if self.film is not None:
                    solve, release = self._solver(zero, None, gaps, 0.0)
                    try:
                        point.slope = 1.0 / self._travel(solve(self.film.force(gaps, self.film.bias))) \
                            if self.film.bias.any() else math.inf
                    finally:
                        release()
            else:
                point = self._newton(zero, 0.0)
                point.deflection = 0.0
            self.flat = point
        return self.flat

    def solve(self) -> RestPoint:
        """The stable equilibrium at the bias voltages; NoEquilibrium above pull-in, naming it."""
        start = self._flat_point()
        if self.film is None or not self.film.bias.any():
            self.point = start
            return start
        point = None
        try:
            point = self._newton(start.w, 1.0)
        except NoEquilibrium:
            pass
        if self.balanced:
            if point is None:
                raise NoEquilibrium(f'{self.label}: no equilibrium found between the electrodes at these voltages')
        elif point is None or not point.slope > 0.0 or abs(point.deflection) > CHECKED_DEFLECTION * self.gap:
            point = self._along_path(point)
        self.point = point
        return point

    def _along_path(self, found) -> RestPoint:
        """The equilibrium at the bias on the branch that starts at the flat film."""
        last, fold = self._flat_point(), None
        while last.factor < 1.0:
            if found is not None and found.slope > 0.0 and last.deflection < found.deflection \
                    <= last.deflection + PATH_STEP * self.gap:
                return found
            ahead = last.deflection + PATH_STEP * self.gap
            try:
                point = self._at_deflection(ahead, last)
            except NoEquilibrium as error:
                raise NoEquilibrium(f'{error}: no equilibrium found at {self._volts(1.0)} (past pull-in, or the film '
                                    'touches the electrode; an electrostatic_pull_in study gives the curve)') from None
            if point.factor < 1.0 and not point.slope > 0.0:
                fold = self._fold(last, point)
                if fold.factor < 1.0:
                    raise NoEquilibrium(
                        f'{self.label}: the bias {self._volts(1.0)} lies above the pull-in voltage '
                        f'{self._volts(fold.factor)} (deflection {fold.deflection:.4g} m): the film has no stable equilibrium '
                        'there and snaps to the electrode. Lower the voltage')
                point = fold
            before, last = last, point
        # between two points of the rising branch
        share = (1.0 - before.factor ** 2) / (last.factor ** 2 - before.factor ** 2)
        for _ in range(FOLD_STEPS):
            point = self._at_deflection(before.deflection + share * (last.deflection - before.deflection), before)
            if abs(point.factor - 1.0) < 1e-3:
                break
            before, last = (point, last) if point.factor < 1.0 else (before, point)
            share = (1.0 - before.factor ** 2) / (last.factor ** 2 - before.factor ** 2)
        return self._newton(point.w, 1.0)

    def _volts(self, factor) -> str:
        return f'{abs(factor * self.film.bias[self.control_electrode]):.6g} V'

    def _at_deflection(self, deflection, near) -> RestPoint:
        """The equilibrium at a control deflection [m] from the state at 0 V, from a solved point near it."""
        base = self._flat_point()
        target = self._travel(base.w) + deflection
        if near.deflection and near is not base:
            start = base.w + (near.w - base.w) * (deflection / near.deflection)
        else:
            start = near.w
        square = near.factor ** 2 if near.factor else 0.0
        if self.film.closed(self.film.gaps(start)).any():
            start = near.w
        return self._newton(start, square, target)

    def _fold(self, low, high) -> RestPoint:
        """The pull-in point between two points with d mu / dq > 0 and <= 0: the root of that slope."""
        ends, values = [low, high], [low.slope, high.slope]
        side = 0
        best = low
        for _ in range(FOLD_STEPS):
            a, b = ends[0].deflection, ends[1].deflection
            if b - a <= FOLD_TOLERANCE * b:
                break
            trial = 0.5 * (a + b) if not math.isfinite(values[0]) else (a * values[1] - b * values[0]) / (values[1] - values[0])
            trial = min(max(trial, a + 0.01 * (b - a)), b - 0.01 * (b - a))
            best = self._at_deflection(trial, ends[0] if ends[0].factor else ends[1])
            if abs(best.slope) * b <= 1e-7 * best.factor ** 2:
                break
            if best.slope > 0.0:             # Illinois
                ends[0], values = best, [best.slope, values[1] * (0.5 if side == -1 else 1.0)]
                side = -1
            else:
                ends[1], values = best, [values[0] * (0.5 if side == 1 else 1.0), best.slope]
                side = 1
        return best

    def curve(self, n_points, reach) -> RestCurve:
        """V over the deflection up to reach x the electrical gap in n_points equal steps, and the pull-in point."""
        film = self.film
        if self.balanced:
            raise NoEquilibrium(f'{self.label}: the electrodes on both sides pull equally, so the film stays flat and no voltage '
                                'belongs to a deflection: raise bias_voltage until the lowest eigenfrequency reaches 0')
        if not film.bias.any():
            film.bias = np.ones(len(film.electrodes))      # one common voltage
            self.flat = None
        first = self._flat_point()
        curve = RestCurve([first], float(film.bias[self.control_electrode]), self.unit, [])
        for number in range(1, n_points + 1):
            try:
                curve.points.append(self._at_deflection(reach * self.gap * number / n_points, curve.points[-1]))
            except NoEquilibrium as error:
                if len(curve.points) < 3:
                    raise
                curve.warnings.append(f'the equilibrium curve ends at a deflection of {curve.points[-1].deflection:.4g} m: '
                                      f'{error}')
                break
        points = curve.points
        top = next((k for k in range(1, len(points)) if points[k - 1].slope > 0.0 >= points[k].slope), None)
        if top is None:
            curve.warnings.append(f'no pull-in up to a deflection of {points[-1].deflection:.4g} m (the voltage still rises, '
                                  f'{abs(points[-1].factor * curve.voltage):.6g} V): raise deflection_range (now {reach:g} of '
                                  f'the electrical gap {self.gap:.4g} m), or the film is stable down to the electrode')
        else:
            curve.fold = self._fold(points[top - 1], points[top])
            points.append(curve.fold)
            points.sort(key=lambda point: point.deflection)
        curve.capacitances = [film.capacitances(point.gaps) for point in points]
        return curve

    unit = 'F'

    # ---- small motion about the rest shape ----
    @property
    def deflected(self) -> bool:
        return bool(self.point.w.any())

    def raised(self, n_elements):
        """The tension increase at rest: (mesh elements, 7, 3) at the P2 nodes and centroids (triangles), (cells,) along
        x (a line); None without stretching."""
        if self.stretch is None or not self.deflected:
            return None
        if self.stretch.gradient_rows == 2:
            return self.stretch.node_tension(self.point.w)
        tension = self.stretch.evaluate(self.point.w)[2][0]
        cells = np.zeros(n_elements)
        cells[self.stretch.point_elements()] = tension
        return cells

    def extension(self) -> RestExtension:
        """RestExtension of the harmonic systems with the numbering of the static one."""
        import scipy.sparse
        spring = None
        if self.film is not None and self.film.bias.any():
            spring = self.film.spring(self.point.gaps, self.film.bias)
        part = self.stretch.deflected(self.point.w, self.scale) if self.stretch is not None and self.deflected else None
        count = 0 if part is None else part.count
        keep = None if part is None else self._film_columns(part, free=False)
        size = self.n_film + count

        def form(weight):
            total = scipy.sparse.csr_matrix((size, size)) if part is None else part.matrix(weight).tocsr()[keep][:, keep]
            if spring is not None:
                local = spring if weight is None else spring * weight[self.film.elements]
                field_part = self.film.stiffness(local, every=True)
                total = total - scipy.sparse.block_diag((field_part, scipy.sparse.csr_matrix((count, count))))
            return total.tocsr()
        return RestExtension(self.n_film, count, form(None), 0 if part is None else part.negative, form)

    # ---- large motion about the rest shape ----
    def static_solver(self):
        """(solve, release) of the real tangent at the rest shape."""
        _, tension, gaps, _ = self._forces(self.point.w, 1.0)
        return self._solver(self.point.w, tension, gaps, 1.0)

    def duffing(self, mode, solve_static, solve_double) -> tuple:
        """(complex 3/4 k3 [N/m^3] of the drawn film: its imaginary part the loss that large motion adds, the parts of it by
        x0 and by x2) of a free-dof mode at 1 m peak; solve_double(load) solves (K - 4 w^2 M) x = load on the free
        dofs of w."""
        stretch, film = self.stretch, self.film
        mode = np.asarray(mode, dtype=np.complex128)
        steady_load = np.zeros(self.free.size)
        double_load = np.zeros(self.free.size, dtype=np.complex128)
        cubic = 0.0
        if stretch is not None:
            rest, slope = stretch.gradient(self.point.w), stretch.gradient(mode)
            lost = stretch.loss_tension if stretch.lossy else (lambda tension: 0.0 * tension)
            mixed = stretch._relaxed(stretch._products(rest, slope))                      # P(w0, phi)
            steady = stretch._relaxed(stretch._products(slope, slope.conj()).real)        # P(phi, phi*)
            double = stretch._relaxed(stretch._products(slope, slope))                    # P(phi, phi)
            mixed_lost, double_lost = lost(mixed), lost(double)
            once, twice = mixed + 1j * mixed_lost, double + 1j * double_lost
            steady_load = 0.25 * np.real(stretch._integrated(2.0 * np.real(stretch._flux(once, slope.conj()))
                                                             + stretch._flux(steady, rest)))
            double_load = 0.25 * stretch._integrated(2.0 * stretch._flux(once, slope) + stretch._flux(twice, rest))
            cubic = 0.125 * complex(stretch._paired(twice, stretch._products(slope.conj(), slope.conj()))
                                    + 2.0 * stretch._paired(steady, stretch._products(slope, slope.conj())))
        if film is not None:
            second, third = film.curvatures(self.point.gaps, film.bias)
            shape = film.matrix @ mode
            steady_load = steady_load - 0.25 * (film.transposed @ (film.weights * second * np.abs(shape) ** 2))
            double_load = double_load - 0.25 * (film.transposed @ (film.weights * second * shape ** 2))
            cubic -= 0.125 * float(film.weights @ (third * np.abs(shape) ** 4))
        static, double_motion = solve_static(-steady_load), solve_double(-double_load)
        from_steady = from_double = 0.0
        if stretch is not None:
            slope_0, slope_2 = stretch.gradient(static), stretch.gradient(double_motion)
            pair = stretch._products(slope_0, slope.conj())
            from_steady = complex(2.0 * np.real(stretch._paired(mixed, pair))
                                  + 2.0j * np.real(stretch._paired(mixed_lost, pair))
                                  + stretch._paired(steady, stretch._products(rest, slope_0)))
            from_double = 0.5 * complex(
                2.0 * stretch._paired(mixed.conj(), stretch._products(slope_2, slope.conj()))
                + stretch._paired(double.conj() + 1j * double_lost.conj(), stretch._products(rest, slope_2)))
        if film is not None:
            from_steady -= complex(film.weights @ (second * np.abs(shape) ** 2 * (film.matrix @ static)))
            from_double -= 0.5 * complex(film.weights @ (second * shape.conj() ** 2 * (film.matrix @ double_motion)))
        return cubic + from_steady + from_double, from_steady, from_double
