"""Nonlinear vibration of a film about its deflected rest shape (electrodes, static pressure) for steady_states.py: the
driven operator without the in-plane unknowns (BiasedOperator), the force of one harmonic with the constant shift and the
motion at twice the frequency that the quadratic terms make (BiasedForce), the same on the basis as two tensors
(BiasedReduction), and the size of what both leave out."""
# w = w0 + X0 + Re(W e^jwt) + Re(X2 e^2jwt). About w0 the force of the stretching and of the field has a quadratic part Q(u, v)
# and a cubic part (rest_shape.py), so X0 and X2 are of order W^2 and act back on W at the same order as the cubic force:
#     K0 X0 = -1/4 Q(W, W*),   A X2 = -1/4 Q(W, W),   A = T(2 w),
#     F1 = F1 of stretching.py + Q(W, X0) + 1/2 Q(W*, X2) - 1/8 p''' |W|^2 W,
# K0 the static tangent. F1 is then cubic in W as without a bias, and the error is of order W^5. X0 and X2 follow W at once: right
# while the amplitude changes slowly against the distance of 2 w from every resonance (ratio `crowding`).
#
# On the basis, for the pair (i, k) of shapes: q_ik = Q(v_i, v_k), and with the loss operator L of the stretching (N'' = L N)
# m_ik = L P(w0, v_i) . v_k + L P(w0, v_k) . v_i, r_ik = L P(v_i, v_k) . w0 (loads; P(u, v) the relaxed tension of a product):
#     S_jl = 1/4 Re(a_i a_k*) Gs[ik, jl],  Gs = G + c / 3 - q_ik K0^-1 (q + j m)_jl,
#     D_jl = 1/8 a_i a_k Gd[ik, jl],       Gd = G + j H + c / 3 - (q + j (m + r))_ik A^-1 (q + j r)_jl,
# c_ikjl = -int p''' v_i v_k v_j v_l, F1 = S a + D a*. Left out, in both places alike: the steady load of first order in the loss,
# which a single real shape does not have, and in X2's force the part of the loss that is odd in (j, l).
# Over a band A(w) = A - s M, s = 4 (w^2 - w_d^2) from the factor at 2 w_d: on the basis projected on A^-1 q and A^-1 M A^-1 q of
# every pair (right to s^3, and through a resonance at 2 w), on the mesh a Krylov solve. The damping and port terms at 2 w stay
# those at 2 w_d.
#
# What the order W^3 leaves out is measured on the worst states (neglected): the force of the sampled motion itself, its
# harmonics 0 to 3, put back into the motion once. The same with the voltage V_dc + Re(v e^jwt) in place of the linear drive.
import math

import numpy as np

from .harmonic_reduction import DrivenOperator, HarmonicReduction

_SAMPLES = 16                  # of a period
_KRYLOV_STEPS = 60
_KRYLOV_TOLERANCE = 1e-12
_DEPENDENT = 1e-14             # smallest eigenvalue of the Gram matrix of unit vectors that counts as a direction


class BiasedOperator(DrivenOperator):
    """DrivenOperator of the dofs of w alone: the massless in-plane unknowns behind them (rest_shape.RestExtension)
    eliminated. extras(W): their values."""

    def _read_matrices(self, system) -> None:
        pencil = system.pencil
        self.free, every = system.film_free, pencil.free
        count = self.free.size
        whole = pencil.part('stiffness')
        self.stiffness, self.mass = whole[:count, :count].tocsr(), pencil.part('mass')[:count, :count].tocsr()
        self.damping = pencil.part('damping')[:count, :count].tocsr() if pencil.has_damping else None
        self._coupling = self._extra_factor = None
        if every.size > count:
            self._coupling, self._coupling_back = whole[:count, count:].tocsr(), whole[count:, :count].tocsr()
            self._extra_factor = system.linear_solver.factorize_host(whole[count:, count:].tocsr(), symmetric=True)

    def release(self) -> None:
        factor, self._extra_factor = self._extra_factor, None
        getattr(factor, 'release', lambda: None)()

    def extras(self, vectors) -> np.ndarray:
        """Values of the in-plane unknowns of free-dof columns of w (real for real columns of a film without loss)."""
        vectors = np.asarray(vectors)
        if self._coupling is None:
            return np.zeros((0,) + vectors.shape[1:], dtype=vectors.dtype)
        loads = -(self._coupling_back @ vectors)
        answer = np.asarray(self._extra_factor.solve_host_block(loads.reshape(len(loads), -1).astype(np.complex128)))
        answer = answer.reshape(loads.shape)
        return answer if np.iscomplexobj(loads) else answer.real.copy()

    def _stiffness_product(self, vectors):
        """K w without the in-plane unknowns, in the precision of the vectors."""
        result = self.stiffness @ vectors
        if self._coupling is None:
            return result
        wide = vectors.dtype in (np.longdouble, np.clongdouble)
        extras = self.extras(vectors.astype(np.complex128 if np.iscomplexobj(vectors) else np.float64) if wide else vectors)
        if wide:
            extras = extras.astype(np.clongdouble if np.iscomplexobj(extras) else np.longdouble)
        return result + self._coupling @ extras


class BiasedForce:
    """Quadratic and cubic force on a motion about rest (rest_shape.RestShape with its `point`) at the free dofs of w, host
    arrays. solve_static(loads), solve_double(loads): K0^-1 and A^-1 of real / complex free-dof columns, A at 2 x omega_double;
    mass: M of the free dofs."""

    def __init__(self, rest, solve_static, solve_double, omega_double, mass, label):
        self.rest, self.stretch, self.film = rest, rest.stretch, rest.film
        self.solve_static, self.solve_double = solve_static, solve_double
        self.omega_double, self.mass, self.label = float(omega_double), mass, label
        self.lossy = self.stretch is not None and self.stretch.lossy
        if self.film is not None:
            second, third = self.film.curvatures(rest.point.gaps, self.film.bias)
            self._second, self._third = self.film.weights * second, self.film.weights * third
        if self.stretch is not None:
            self.slope = self.stretch.gradient(rest.point.w)
            self.tension = self.stretch.evaluate(rest.point.w)[2]

    # ---- pieces ----
    def _mixed(self, gradient):
        """P(w0, u) from grad u."""
        return self.stretch._relaxed(self.stretch._products(self.slope, gradient))

    def _load(self, tension, gradient):
        return self.stretch._integrated(self.stretch._flux(tension, gradient))

    def shift(self, omega) -> float:
        """s = 4 (omega^2 - omega_double^2)."""
        return 4.0 * (omega - self.omega_double) * (omega + self.omega_double)

    def double_motion(self, load, omega) -> np.ndarray:
        """-(A - s M)^-1 load at omega."""
        first = -self.solve_double(load[:, None])[:, 0]
        shift, size = self.shift(omega), float(np.linalg.norm(first))
        if shift == 0.0 or size == 0.0:
            return first
        # GMRES of (1 - s A^-1 M) X2 = first: as many steps as resonances near 2 w take part
        basis = [first / size]
        matrix = np.zeros((_KRYLOV_STEPS + 1, _KRYLOV_STEPS), dtype=np.complex128)
        for step in range(_KRYLOV_STEPS):
            vector = basis[step] - shift * self.solve_double((self.mass @ basis[step])[:, None])[:, 0]
            for _ in range(2):
                for row, known in enumerate(basis):
                    part = np.vdot(known, vector)
                    matrix[row, step] += part
                    vector = vector - part * known
            rest = float(np.linalg.norm(vector))
            matrix[step + 1, step] = rest
            target = np.zeros(step + 2)
            target[0] = size
            values, *_ = np.linalg.lstsq(matrix[:step + 2, :step + 1], target, rcond=None)
            if (np.linalg.norm(matrix[:step + 2, :step + 1] @ values - target) <= _KRYLOV_TOLERANCE * size
                    or rest <= _KRYLOV_TOLERANCE):
                return sum(value * known for value, known in zip(values, basis))
            basis.append(vector / rest)
        raise ValueError(f'{self.label}: the motion at twice the drive frequency, near {2.0 * omega / (2.0 * math.pi):.6g} Hz, '
                         'does not converge: too many resonances of the film lie there. Sweep a smaller range')

    def loads(self, vector) -> tuple:
        """(1/4 Q(W, W*) real, 1/4 Q(W, W)) of the amplitude W."""
        steady_load, double_load = np.zeros(vector.size), np.zeros(vector.size, dtype=np.complex128)
        if self.stretch is not None:
            stretch = self.stretch
            gradient = stretch.gradient(vector)
            mixed = self._mixed(gradient)
            steady = stretch._relaxed(stretch._products(gradient, gradient.conj()).real)
            double = stretch._relaxed(stretch._products(gradient, gradient))
            steady_load = 0.25 * (2.0 * self._load(mixed, gradient.conj()).real + self._load(steady, self.slope))
            if self.lossy:
                mixed, double = mixed + 1j * stretch.loss_tension(mixed), double + 1j * stretch.loss_tension(double)
            double_load = 0.25 * (2.0 * self._load(mixed, gradient) + self._load(double, self.slope))
        if self.film is not None:
            shape = self.film.matrix @ vector
            steady_load = steady_load - 0.25 * (self.film.transposed @ (self._second * np.abs(shape) ** 2))
            double_load = double_load - 0.25 * (self.film.transposed @ (self._second * shape ** 2))
        return steady_load, double_load

    def response(self, vector, omega) -> tuple:
        """(X0, X2) of the amplitude W."""
        steady_load, double_load = self.loads(vector)
        return -self.solve_static(steady_load[:, None])[:, 0], self.double_motion(double_load, omega)

    def first_harmonic(self, vector, omega) -> tuple:
        """(F1, the part of it from X2, X0, X2) of the amplitude W at omega."""
        steady, double = self.response(vector, omega)
        force = np.zeros(vector.size, dtype=np.complex128)
        from_double = np.zeros_like(force)
        if self.stretch is not None:
            stretch = self.stretch
            force = force + stretch.first_harmonic(vector)[0]
            gradient, slope_0, slope_2 = (stretch.gradient(part) for part in (vector, steady, double))
            mixed = self._mixed(gradient)
            crossed = stretch._relaxed(stretch._products(gradient, slope_0))
            once = mixed
            if self.lossy:
                once, crossed = (part + 1j * stretch.loss_tension(part) for part in (mixed, crossed))
            force = force + self._load(once, slope_0) + self._load(self._mixed(slope_0), gradient) + self._load(crossed, self.slope)
            twice = self._mixed(slope_2)
            if self.lossy:
                twice = twice + 1j * stretch.loss_tension(twice)
            back = stretch._relaxed(stretch._products(gradient.conj(), slope_2))
            from_double = 0.5 * (self._load(mixed.conj(), slope_2) + self._load(back, self.slope)
                                 + self._load(twice, gradient.conj()))
        if self.film is not None:
            film = self.film
            shape, shape_0, shape_2 = (film.matrix @ part for part in (vector, steady, double))
            force = force - film.transposed @ (self._second * shape * shape_0 + 0.125 * self._third * np.abs(shape) ** 2 * shape)
            from_double = from_double - 0.5 * (film.transposed @ (self._second * shape.conj() * shape_2))
        return force + from_double, from_double, steady, double

    # ---- the whole force, sampled ----
    def _whole(self, w, voltages=None):
        """Real force of the stretching less the pull of the electrodes at the deflection w (from flat)."""
        force = np.zeros(w.size) if self.stretch is None else np.asarray(self.stretch.force(w))
        if self.film is not None:
            force = force - self.film.force(self.film.gaps(w), self.film.bias if voltages is None else voltages)
        return force

    def _tangent(self, vector):
        """Its derivative at rest times a complex amplitude, without loss."""
        force = np.zeros(vector.size, dtype=np.complex128)
        if self.stretch is not None:
            gradient = self.stretch.gradient(vector)
            force = force + self._load(self.tension, gradient) + self._load(self._mixed(gradient), self.slope)
        if self.film is not None:
            spring = self.film.weights * self.film.spring(self.rest.point.gaps, self.film.bias)
            force = force - self.film.transposed @ (spring * (self.film.matrix @ vector))
        return force

    def closest(self, motion) -> float:
        """Smallest share of the gap at rest left over during a motion (X0, W, X2, ...) (1 without electrodes, <= 0: it
        touches)."""
        if self.film is None:
            return 1.0
        film, rest = self.film, self.rest.point.gaps
        moved = [film.side * (film.matrix @ part) for part in motion]
        phases = 2.0 * math.pi * np.arange(2 * _SAMPLES) / (2 * _SAMPLES)
        swing = sum(np.real(part[:, None] * np.exp(1j * order * phases)) for order, part in enumerate(moved))
        room = rest - film.dielectric
        return float((1.0 - swing.max(axis=1) / room).min())

    def _sampled(self, motion, voltages) -> list:
        """Harmonics 0 to 3 of the force beyond rest and its tangent over the motion (X0, W, X2, X3); voltages: per
        electrode the complex amplitude beside the bias, whose linear drive is taken off."""
        rest = self.rest.point.w
        still = self._whole(rest)
        harmonics = np.zeros((4, rest.size), dtype=np.complex128)
        for step in range(_SAMPLES):
            turn = np.exp(1j * 2.0 * math.pi * step / _SAMPLES * np.arange(4))
            w = rest + sum(np.real(part * factor) for part, factor in zip(motion, turn))
            level = None if voltages is None else self.film.bias + np.real(voltages * turn[1])
            force = self._whole(w, level) - still
            harmonics += (np.array([1.0, 2.0, 2.0, 2.0]) * turn.conj())[:, None] * force / _SAMPLES
        for order, part in enumerate(motion):
            harmonics[order] -= self._tangent(part)
        if voltages is not None:
            harmonics[1] += voltages @ self.film.transduction(self.rest.point.gaps, self.film.bias)
        return list(harmonics)

    def neglected(self, vector, omega, load, voltages, solve_triple) -> dict:
        """What F1 leaves out at the amplitude W under `load`, as shares of |W F1| + |W load|: 'higher_order' (terms beyond W^3
        and the motion at 3 omega), 'alternating' (terms of the alternating voltages beyond the linear drive); and
        'third_harmonic' |X3| / |W| as vector X3 (None without solve_triple)."""
        force, _, steady, double = self.first_harmonic(vector, omega)
        scale = abs(np.vdot(vector, force)) + abs(np.vdot(vector, load))

        def settled(level):
            """Force harmonic 1 after the motion has answered once."""
            motion = [steady.astype(np.complex128), vector, double, np.zeros_like(vector)]
            kept = self._sampled(motion, level)
            motion[0] = -self.solve_static(kept[0].real[:, None])[:, 0].astype(np.complex128)
            motion[2] = self.double_motion(kept[2], omega)
            if solve_triple is not None:
                motion[3] = -solve_triple(kept[3][:, None])[:, 0]
            if not self.closest(motion) > 0.0:
                return None, motion[3]
            return self._sampled(motion, level)[1], motion[3]
        plain, third = settled(None)
        result = {'higher_order': math.inf if plain is None else abs(np.vdot(vector, plain - force).real) / scale,
                  'third_harmonic': None if solve_triple is None else third, 'alternating': 0.0}
        if voltages is not None and np.any(voltages != 0.0) and plain is not None:
            driven, _ = settled(voltages)
            result['alternating'] = math.inf if driven is None else abs(np.vdot(vector, driven - plain)) / scale
        return result


class BiasedReduction(HarmonicReduction):
    """HarmonicReduction with the force of BiasedForce: two tensors of pairs, [ik, jl]."""

    def __init__(self, operator, force):
        self.force_model = force
        size = operator.free.size
        self.operator, self.stretching = operator, force.stretch
        self.basis = np.zeros((size, 0))
        self.force_tensor = np.zeros((0,) * 4)
        self.loss_tensor = np.zeros((0,) * 4) if force.lossy else None
        self._gradients, self._tensions, self._kept = [], [], {}
        self._banded = operator.omega_high > operator.omega_low
        self._pairs = []                         # (i, k), i <= k
        self._parts = {name: np.zeros((size, 0), dtype) for name, dtype in (
            ('q', np.float64), ('m', np.float64), ('r', np.float64), ('steady', np.float64), ('double', np.complex128),
            ('turned', np.complex128), ('double_next', np.complex128), ('turned_next', np.complex128))}
        self._mixed = []                         # P(w0, v) per shape, and L of it
        self._tensors = None

    def _grow_tensor(self, first) -> None:
        if self.stretching is not None:
            super()._grow_tensor(first)
        model, count = self.force_model, self.size
        stretch, film = model.stretch, model.film
        if stretch is not None:
            for index in range(first, count):
                mixed = model._mixed(self._gradients[index])
                self._mixed.append((mixed, stretch.loss_tension(mixed) if model.lossy else None))
        shapes = None if film is None else film.matrix @ self.basis
        new = [(earlier, later) for later in range(first, count) for earlier in range(later + 1)]
        q, m, r = (np.zeros((self.basis.shape[0], len(new))) for _ in range(3))
        for column, (i, k) in enumerate(new):
            if stretch is not None:
                one, two = self._gradients[i], self._gradients[k]
                both = stretch._relaxed(stretch._products(one, two))
                q[:, column] = (model._load(self._mixed[i][0], two) + model._load(self._mixed[k][0], one)
                                + model._load(both, model.slope))
                if model.lossy:
                    m[:, column] = model._load(self._mixed[i][1], two) + model._load(self._mixed[k][1], one)
                    r[:, column] = model._load(stretch.loss_tension(both), model.slope)
            if film is not None:
                q[:, column] -= film.transposed @ (model._second * shapes[:, i] * shapes[:, k])
        parts = {'q': q, 'steady': model.solve_static(q)}
        whole = q + 1j * (m + r) if model.lossy else q
        parts['double'] = model.solve_double(whole)
        if model.lossy:
            parts.update(m=m, r=r, turned=model.solve_double(q + 1j * r))
        if self._banded:
            parts['double_next'] = model.solve_double(model.mass @ parts['double'])
            if model.lossy:
                parts['turned_next'] = model.solve_double(model.mass @ parts['turned'])
        for name, part in parts.items():
            self._parts[name] = np.concatenate((self._parts[name], part), axis=1)
        self._pairs += new
        self._join()

    def _join(self) -> None:
        """The tensors of all pairs."""
        model, count, parts = self.force_model, self.size, self._parts
        place = np.empty((count, count), dtype=np.int64)
        for index, (i, k) in enumerate(self._pairs):
            place[i, k] = place[k, i] = index

        def spread(matrix):
            return matrix[place[:, :, None, None], place[None, None]]
        right = parts['q'] + 1j * parts['m'] if model.lossy else parts['q']
        steady = self.force_tensor.astype(np.complex128) if self.stretching is not None else np.zeros((count,) * 4, dtype=np.complex128)
        double = steady.copy()
        if self.loss_tensor is not None:
            double += 1j * self.loss_tensor
        steady -= spread(parts['steady'].T @ right)
        if model.film is not None:
            shapes = model.film.matrix @ self.basis
            products = np.stack([shapes[:, i] * shapes[:, k] for i, k in self._pairs], axis=1)
            cubic = spread(products.T @ (model._third[:, None] * products)) / 3.0
            steady -= cubic
            double -= cubic
        last = parts['q'] + 1j * parts['r'] if model.lossy else parts['q']
        if self._banded:
            self._poles = self._projected(last)
        else:
            double -= spread(parts['double'].T @ last)
        self._place = place
        self._tensors = steady.reshape(count ** 2, count ** 2), double.reshape(count ** 2, count ** 2)
        self._double = {}

    def _projected(self, last) -> tuple:
        """(left, mu, right) with whole^T (A - s M)^-1 last = left diag(1 / (1 - s mu)) right (module header)."""
        model, parts = self.force_model, self._parts
        whole = parts['q'] + 1j * (parts['m'] + parts['r']) if model.lossy else parts['q']
        names = ('double', 'double_next') + (('turned', 'turned_next') if model.lossy else ())
        vectors = np.concatenate([parts[name] for name in names], axis=1)
        weighted = model.mass @ vectors
        pairs = whole.shape[1]
        images = [whole, weighted[:, :pairs]] + ([last, weighted[:, 2 * pairs:3 * pairs]] if model.lossy else [])
        sizes = np.linalg.norm(vectors, axis=0)
        scale = np.where(sizes > 0.0, 1.0 / np.where(sizes > 0.0, sizes, 1.0), 0.0)
        values, turn = np.linalg.eigh(scale[:, None] * (vectors.conj().T @ vectors) * scale)
        kept = values > _DEPENDENT * max(values.max(initial=0.0), 1.0)
        turn = scale[:, None] * turn[:, kept] / np.sqrt(values[kept])
        operator = turn.T @ np.concatenate([vectors.T @ image for image in images], axis=1) @ turn
        mu, modes = np.linalg.eig(np.linalg.solve(operator, turn.T @ (vectors.T @ weighted) @ turn))
        loads = (turn.T @ (vectors.T @ part) for part in (whole, last))
        left, right = next(loads).T @ modes, np.linalg.solve(modes, np.linalg.solve(operator, next(loads)))
        return left, mu, right

    def _double_tensor(self, detuning) -> tuple:
        """(Gd, dGd / domega) at reference + detuning; the slope None where the factor is that of every frequency asked."""
        omega = self.operator.reference + (0.0 if detuning is None else detuning)
        kept = self._double.get(omega)
        if kept is None:
            total = self._tensors[1]
            slope = None
            if self._banded:
                (left, mu, right), place = self._poles, self._place
                answer = 1.0 / (1.0 - self.force_model.shift(omega) * mu)

                def spread(weights):
                    return ((left * weights) @ right)[place[:, :, None, None], place[None, None]].reshape(total.shape)
                slope = -8.0 * omega * spread(mu * answer * answer)
                total = total - spread(answer)
            kept = total, slope
            self._double = {omega: kept}
        return kept

    def stretching_terms(self, a, detuning=None) -> tuple:
        size = self.size
        steady = 0.25 * np.real(np.outer(a, a.conj())).reshape(-1) @ self._tensors[0]
        double = 0.125 * np.outer(a, a).reshape(-1) @ self._double_tensor(detuning)[0]
        return steady.reshape(size, size), double.reshape(size, size)

    def force(self, a, detuning=None) -> np.ndarray:
        steady, double = self.stretching_terms(a, detuning)
        return steady @ a + double @ a.conj()

    def force_by_detuning(self, a, detuning) -> np.ndarray:
        size, slope = self.size, self._double_tensor(detuning)[1]
        return None if slope is None else (0.125 * np.outer(a, a).reshape(-1) @ slope).reshape(size, size) @ a.conj()

    def force_and_slopes(self, a, detuning=None) -> tuple:
        size = self.size
        steady, double = self.stretching_terms(a, detuning)
        along = (self._tensors[0].reshape(-1, size) @ a).reshape(size, size, size)                 # (m, k, j)
        twice = (self._double_tensor(detuning)[0].reshape(-1, size) @ a.conj()).reshape(size, size, size)
        turned = 0.25 * np.einsum('mkj,k->jm', twice, a)
        slope_x = steady + double + 0.5 * np.einsum('mkj,k->jm', along, a.real) + turned
        slope_y = 1j * steady - 1j * double + 0.5 * np.einsum('mkj,k->jm', along, a.imag) + 1j * turned
        return steady @ a + double @ a.conj(), slope_x, slope_y
