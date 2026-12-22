"""Jiles-Atherton hysteresis of magnetic_fields_transient_3d (solver_transient_fem3d.py): hysteresis.JilesAtherton
(model 'component') or vector_hysteresis.VectorJilesAtherton (model 'vector', the physics setting hysteresis_model)
with three components on JA rows. Where the state lives: Nedelec degree 1 has a constant curl per element, so one row per
hysteretic element (B there is one value; H is broadcast to the rule points); degree 2 has a linear curl, so one row
per point of the Newton rule tetrahedron_rule(2 x degree) (row = position x points + point, position the element's
index in the hysteretic list). Every rule point is then integrated with its own history, as the weak form needs. The
Newton tangent of the component-wise model is diagonal, dH_i / dB_i = the slope of the last explicit sub-increment (in
the first pass of a step the reversible slope: the direction of B is not known yet), floored at MIN_TANGENT_FRACTION nu0
as in 2D: symmetric, so the step operator stays one real LDL^T. The vector model's tangent is the full symmetric 3 x 3
dH / dB (six pair entries), its eigenvalues floored at the same value. Host only (the models' host twins)."""
import numpy as np

from ...core.constants import MU0
from ...core.model_check import STRICT
from .hysteresis import JilesAtherton
from .solver_transient_fem import MIN_TANGENT_FRACTION
from .vector_hysteresis import VectorJilesAtherton

HYSTERESIS_MODELS = ('component', 'vector')
_PAIR_ROWS, _PAIR_COLUMNS = (0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)   # fem.assembly3d pair order xx yy zz xy xz yz


class HysteresisPoints3D:
    """JA rows of the hysteretic window elements `elements` (window positions, ascending): parameters (ms, a, k, c,
    alpha) per element, points = 1 (degree 1) or the Newton rule's point count (degree 2), model 'component' or 'vector'
    (HYSTERESIS_MODELS), check: the ModelCheck of the parameter rule (hysteresis.JilesAtherton).
    evaluate() collects the trial pieces of one pass over the elements (begin() clears them), commit() accepts them as
    the new state."""

    def __init__(self, elements, parameters, points, label, model='component', check=STRICT):
        if model not in HYSTERESIS_MODELS:
            raise ValueError(f"{label}: hysteresis model must be one of {', '.join(HYSTERESIS_MODELS)}, got {model!r}")
        self.kind = model
        self.elements = np.asarray(elements, dtype=np.int64)
        self.points = int(points)
        if self.points < 1:
            raise ValueError(f'{label}: needs points >= 1, got {points}')
        law = JilesAtherton if model == 'component' else VectorJilesAtherton
        self.model = law(*(np.repeat(np.asarray(value, dtype=np.float64), self.points)
                                     for value in parameters), label=label, components=3, check=check)
        self._pending = []
        self._first_pass = False
        self._tangents = True

    @property
    def size(self) -> int:
        return self.elements.size

    @property
    def state(self):
        """The accepted hysteresis.JAState (never written in place: keep it by reference)."""
        return self.model.state

    def restore(self, state) -> None:
        if state.B.shape != self.model.state.B.shape:
            raise ValueError(f'{self.model.label}: a saved hysteresis state of shape {state.B.shape} does not fit '
                             f'{self.model.state.B.shape}')
        self.model.accept(state)
        self._pending = []

    def reset(self) -> None:
        self.model.reset()
        self._pending = []

    def rows(self, positions) -> np.ndarray:
        """JA rows (m x points,) of hysteretic positions (m,), element-major."""
        positions = np.asarray(positions, dtype=np.int64)
        return (positions[:, None] * self.points + np.arange(self.points)).reshape(-1)

    def _sampled(self, flux) -> np.ndarray:
        """The rule-point flux (m, q, 3) at the JA rows of each element (m, points, 3)."""
        if self.points == flux.shape[1]:
            return flux
        if self.points == 1:
            return flux[:, :1, :]   # degree 1: curl W is constant, every rule point holds the same B
        raise ValueError(f'{self.model.label}: {flux.shape[1]} rule points against {self.points} JA rows per element')

    def begin(self, first_pass=False, tangents=True) -> None:
        """Start a pass over the hysteretic elements (the trial pieces of the last pass are dropped); first_pass: at
        the accepted B of a new step, where evaluate returns the reversible tangent; tangents False: a pass whose
        tangents are not used (a line search), evaluate returns zeros there (the vector model skips its turned
        paths)."""
        self._pending = []
        self._first_pass = bool(first_pass)
        self._tangents = bool(tangents)

    def evaluate(self, positions, flux) -> tuple:
        """(H (m, q, 3) [A/m], tangent (m, q, 6) [m/H] in fem.assembly3d pair order: diagonal for 'component', the
        full symmetric matrix for 'vector') at rule-point flux (m, q, 3) of the hysteretic positions (m,) from the
        accepted state; the trial joins the pending pieces."""
        count, quadrature, _ = flux.shape
        rows = self.rows(positions)
        wanted = self._tangents and not self._first_pass
        options = {} if self.kind == 'component' else {'tangent': wanted}
        field, slope, trial = self.model.evaluate(self._sampled(flux).reshape(-1, 3), rows, **options)
        self._pending.append((rows, trial))
        shape = (count, self.points, 3)
        H = np.broadcast_to(field.reshape(shape), (count, quadrature, 3)).copy()
        if not self._tangents:
            return H, np.zeros((count, quadrature, 6))
        if self._first_pass:
            slope = self.model.reversible_slope(rows)
        floor = MIN_TANGENT_FRACTION / MU0
        if self.kind == 'component':
            tangent = np.zeros((count, quadrature, 6))
            tangent[..., :3] = np.maximum(slope, floor).reshape(shape)
            return H, tangent
        values, vectors = np.linalg.eigh(slope)
        floored = np.einsum('nij,nj,nkj->nik', vectors, np.maximum(values, floor), vectors)
        pairs = floored[:, _PAIR_ROWS, _PAIR_COLUMNS].reshape(count, self.points, 6)
        return H, np.broadcast_to(pairs, (count, quadrature, 6)).copy()

    def commit(self) -> None:
        """Accept the pending pieces of the last pass (the converged state of a step); RuntimeError when that pass did
        not cover every row once."""
        covered = sum(rows.size for rows, _ in self._pending)
        if covered != self.model.size:
            raise RuntimeError(f'{self.model.label}: the last pass evaluated {covered} of {self.model.size} JA rows')
        self.model.accept_rows(self._pending)
        self._pending = []

    def accepted(self, state, positions) -> tuple:
        """(B, H) of a JAState at hysteretic positions (m,) as (m, points, 3) arrays."""
        rows = self.rows(positions)
        shape = (np.asarray(positions).size, self.points, 3)
        return state.B[rows].reshape(shape), state.H[rows].reshape(shape)
