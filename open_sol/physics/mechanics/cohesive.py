"""CohesiveInterface: an interface layer of the nonlinear solids (interface_terms.InterfaceLayer: doubled dofs, normals
of the undeformed facets) that softens and debonds: bilinear traction-separation with mixed-mode onset and energy,
damage as irreversible history committed with the increment, frictionless contact after debonding, optional viscous
regularisation, an initially debonded part, and the energy bookkeeping of the dissipated work. The owner reaches it
through the contact protocol (contact.py header) only. Host numpy."""
# Law (energy-driven damage). Jump d = d_n n + d_t, d_n+ = max(d_n, 0):
#   t = (1 - D) (k_n d_n+ n + k_t d_t) + k_n min(d_n, 0) n      (closure keeps its full stiffness, no friction)
#   kappa^2 = k_n d_n+^2 + k_t |d_t|^2                          (twice the undamaged energy density)
#   B = k_t |d_t|^2 / kappa^2                                   (= G_II / (G_I + G_II) of the undamaged layer)
#   onset 1 / kappa_0^2 = k_n (1 - B) / S_n^2 + k_t B / S_t^2   (<=> (t_n / S_n)^2 + (t_t / S_t)^2 = 1)
#   G_c(B) = G_I + (G_II - G_I) B^eta                           Benzeggagh, Kenane, Compos. Sci. Technol. 56 (1996) 439
#        or  [((1 - B) / G_I)^a + (B / G_II)^a]^(-1 / a)        power law
#   kappa_f = 2 G_c / kappa_0, D(kappa) = kappa_f (kappa - kappa_0) / (kappa (kappa_f - kappa_0)), 0 below, 1 above
# so (1 - D) kappa falls linearly from kappa_0 to 0 at kappa_f and int 1/2 kappa^2 dD = G_c at constant B in any mode.
# The dissipated energy at damage D is 1/2 kappa_0^2 kappa_f D / (kappa_f - D (kappa_f - kappa_0)). kappa_f > kappa_0
# (stiffness above strength^2 / (2 G_c)) is required in every mode.
# History: D (never decreasing), B, kappa^2 and the dissipated energy per point, changed only in accept (a cut increment
# leaves them). B of an already damaged point is that of the committed state (first order in the increment), so the
# algorithmic tangent dt / dd = (1 - D) K+ - D'(kappa) / kappa s s^T (s = k_n d_n+ n + k_t d_t) is exact and symmetric;
# in the increment that starts the damage B follows the jump and its derivative is dropped (not symmetric; Newton is
# then linear, not quadratic, unless the opening is proportional). Softening makes the tangent indefinite: `curved`.
# Viscous regularisation (time-dependent studies): the traction uses D_v with tau dD_v / dt = D - D_v, implicit Euler
# D_v = (tau D_v,n + dt D) / (tau + dt): extra dissipation tau-dependent, choose tau well below the loading time.
# Points: the trace nodes (Lobatto edges, P1 faces; P2 faces Gauss), as Gauss points on edges let a stiff layer's
# traction oscillate at the crack front.
import numpy as np

from ...fem.fixed_pattern import scatter_add
from .interface_terms import InterfaceLayer, normal_tangential

MIXED_LAWS = ('benzeggagh_kenane', 'power_law')
FULL_DAMAGE = 1.0 - 1e-9        # D above which a point counts as debonded
ZONE_ELEMENTS = 3               # facets the cohesive zone needs (Turon et al., Eng. Fract. Mech. 74 (2007) 1665)
NEAR_STRENGTH = 0.8             # share of the onset from which a facet counts as about to soften
_MODE_SAMPLES = 101             # mode ratios the constants are checked at
HISTORY_COLUMNS = ('time', 'load_factor', 'force_n', 'crack_area', 'damaged_area', 'dissipated_energy', 'energy')


class CohesiveLaw:
    """Constants of the module header: strengths [Pa], toughnesses G_I, G_II [J/m^2], the mixed law (MIXED_LAWS) and its
    exponent eta or a, for a layer of stiffness k_n, k_t [Pa/m]; ValueError where the curve would snap back."""

    def __init__(self, stiffness, strengths, toughnesses, mixed='benzeggagh_kenane', exponent=1.75):
        self.k_n, self.k_t = (float(value) for value in stiffness)
        self.strength_n, self.strength_t = (float(value) for value in strengths)
        self.g_1, self.g_2 = (float(value) for value in toughnesses)
        self.mixed, self.exponent = mixed, float(exponent)
        values = (self.k_n, self.k_t, self.strength_n, self.strength_t, self.g_1, self.g_2, self.exponent)
        if not all(np.isfinite(value) and value > 0.0 for value in values):
            raise ValueError('a cohesive law needs stiffnesses, strengths, toughnesses and exponent > 0')
        if mixed not in MIXED_LAWS:
            raise ValueError(f'unknown mixed-mode law {mixed!r}; expected one of {", ".join(MIXED_LAWS)}')
        onset, final = self.thresholds(np.linspace(0.0, 1.0, _MODE_SAMPLES))
        if np.any(final <= onset):
            raise ValueError(
                f'the layer is too soft for its strength: failure would come before the peak. Mode I needs k_n > '
                f'S_n^2 / (2 G_I) = {self.strength_n ** 2 / (2.0 * self.g_1):.3g} Pa/m (is {self.k_n:.3g}), mode II '
                f'k_t > S_t^2 / (2 G_II) = {self.strength_t ** 2 / (2.0 * self.g_2):.3g} Pa/m (is {self.k_t:.3g}), and '
                'mixed modes between them: raise the stiffness or the toughness, or lower the strength')

    def toughness(self, mode) -> np.ndarray:
        """G_c [J/m^2] at mode ratios B."""
        if self.mixed == 'benzeggagh_kenane':
            return self.g_1 + (self.g_2 - self.g_1) * mode ** self.exponent
        return (((1.0 - mode) / self.g_1) ** self.exponent
                + (mode / self.g_2) ** self.exponent) ** (-1.0 / self.exponent)

    def thresholds(self, mode) -> tuple:
        """(kappa_0, kappa_f) at mode ratios B."""
        onset = 1.0 / np.sqrt(self.k_n * (1.0 - mode) / self.strength_n ** 2 + self.k_t * mode / self.strength_t ** 2)
        return onset, 2.0 * self.toughness(mode) / onset

    def damage(self, kappa, mode) -> tuple:
        """(D, dD / dkappa) of a monotonic loading to kappa at mode ratio B."""
        onset, final = self.thresholds(mode)
        softening = (kappa > onset) & (kappa < final)
        safe = np.where(softening, kappa, final)
        damage = np.where(kappa >= final, 1.0, 0.0)
        damage = np.where(softening, final * (safe - onset) / (safe * (final - onset)), damage)
        return damage, np.where(softening, final * onset / ((final - onset) * safe * safe), 0.0)

    def zone_length(self, youngs_modulus, mode) -> np.ndarray:
        """Cohesive zone length E G_c / S^2 [m] at mode ratios B, S the traction at the onset: E G_I / S_n^2 in mode I,
        E G_II / S_t^2 in mode II (a scale: its factor lies between about 0.2 and 1)."""
        onset, _ = self.thresholds(mode)
        return youngs_modulus * self.toughness(mode) / (onset ** 2 * (self.k_n * (1.0 - mode) + self.k_t * mode))

    def dissipated(self, damage, mode) -> np.ndarray:
        """Energy per area [J/m^2] dissipated up to damage D at mode ratio B."""
        onset, final = self.thresholds(mode)
        return 0.5 * onset ** 2 * final * damage / (final - damage * (final - onset))


class CohesiveInterface(InterfaceLayer):
    """InterfaceLayer with a CohesiveLaw (module header). debonded: bool per facet or None, the initial crack (D = 1, no
    dissipation booked); viscosity [s] (0: none; ignored where time does not advance); check(self): called after every
    accepted increment until it returns True (the owner's mesh warning)."""

    kind = 'cohesive interface'
    curved = True
    nodal = True
    columns = ('interface_area', 'crack_area', 'damaged_area', 'dissipated_energy', 'energy', 'opening_max', 'slip_max',
               'traction_n_max', 'traction_t_max', 'force_n')

    def __init__(self, name, facets, elements, law, debonded=None, viscosity=0.0, check=None):
        super().__init__(name, facets, elements, ('normal', (law.k_n, law.k_t)), debonded=debonded)
        self.law = law
        self.viscosity = float(viscosity)
        if not self.viscosity >= 0.0:
            raise ValueError(f"{self.kind} '{self.name}': viscosity must be >= 0 s")
        self.check = check

    def softening_facets(self) -> tuple:
        """(facets (m,), mode ratio B (m,) of the most loaded point of each) of the committed state outside the initial
        crack that are damaged or loaded to NEAR_STRENGTH of their onset."""
        onset, _ = self.law.thresholds(self.mode)
        loading = np.sqrt(self.kappa_squared) / onset
        softening = ((self.damage > 0.0) | (loading >= NEAR_STRENGTH)).any(axis=1) & ~self.debonded
        facets = np.flatnonzero(softening)
        return facets, self.mode[facets, np.argmax(loading[facets], axis=1)]

    # ---- contact protocol ----
    def bind(self, *_) -> None:
        """The intact layer (the initial crack debonded), no history, time 0."""
        shape = self.rule.weights.shape
        self.damage = np.broadcast_to(self.debonded[:, None], shape).astype(np.float64)
        self.effective = self.damage.copy()     # D_v of the traction (= D without viscosity)
        self.mode = np.zeros(shape)
        self.kappa_squared = np.zeros(shape)
        self.dissipation = np.zeros(shape)      # J/m^2 per point
        self.time = 0.0
        self.history = []
        self.state = None
        self.front_history = []
        if self.fronts is not None:
            shape = (self.fronts.count,)
            self.front_state = {**{name: np.zeros(shape) for name in ('damage', 'effective', 'mode', 'kappa_squared')},
                                'dissipated': np.zeros((*shape, self.rule.dimension))}

    def evaluate(self, displacement, t, n_vector, motion_scale=1.0) -> tuple:
        law, normals = self.law, self.rule.normals
        jump = self.jump(displacement)
        opening = np.einsum('kqa,kqa->kq', jump, normals)
        slip = jump - opening[..., None] * normals
        opened = np.maximum(opening, 0.0)
        shear_energy = law.k_t * np.einsum('kqa,kqa->kq', slip, slip)
        share = self._damage_share(t)
        kappa_squared, loaded, safe, mode, slope, growing, damage, effective = self._respond(
            opened, shear_energy, share, self.damage, self.effective, self.mode, self.kappa_squared)
        intact = 1.0 - effective
        smooth = law.k_n * opened[..., None] * normals + law.k_t * slip   # traction of the undamaged open layer
        traction = intact[..., None] * smooth + (law.k_n * np.minimum(opening, 0.0))[..., None] * normals
        push = self.rule.load_blocks(traction)
        push = push.reshape(len(push), -1)
        force = np.zeros(n_vector)
        scatter_add(force, self.vector_local, np.concatenate([push, -push], axis=1))

        def tangent():
            normal = law.k_n * np.where(opening > 0.0, intact, 1.0)
            moduli = normal_tangential(normals, normal[..., None, None], (law.k_t * intact)[..., None, None])
            softening = np.where(growing & loaded, share * slope / np.sqrt(safe), 0.0)
            moduli = moduli - softening[..., None, None] * smooth[..., :, None] * smooth[..., None, :]
            return [(None, self._jump_blocks(self.rule.mass_blocks(moduli)))]

        return force, tangent, {'jump': jump, 'traction': traction, 'damage': damage, 'effective': effective,
                                'mode': np.where(loaded, np.minimum(shear_energy / safe, 1.0), self.mode),
                                'used_mode': mode, 'kappa_squared': kappa_squared, 'time': float(t),
                                'scale': float(motion_scale),
                                'fronts': None if self.fronts is None else self.fronts.jump(displacement)}

    def _damage_share(self, t) -> float:
        """dD_v / (D - D_v) of the increment to t (module header); 1 without viscosity."""
        step = float(t) - self.time
        return step / (self.viscosity + step) if self.viscosity > 0.0 and step > 0.0 else 1.0

    def _respond(self, opened, shear_energy, share, damage, effective, mode, before) -> tuple:
        """The law at points with opening d_n+ and k_t |d_t|^2, from the committed D, D_v, B and kappa^2: (kappa^2, it
        is > 0, kappa^2 or 1, B used, dD / dkappa, D grows, D, D_v)."""
        kappa_squared = self.law.k_n * opened * opened + shear_energy
        loaded = kappa_squared > 0.0
        safe = np.where(loaded, kappa_squared, 1.0)
        mode = np.where((damage > 0.0) & (before > 0.0), mode, np.minimum(shear_energy / safe, 1.0))
        trial, slope = self.law.damage(np.sqrt(kappa_squared), mode)
        growing = trial > damage
        reached = np.where(growing, trial, damage)
        return (kappa_squared, loaded, safe, mode, slope, growing, reached,
                effective + share * (reached - effective))

    def _dissipated(self, damage, effective, before, reached, reached_effective, kappa_squared, mode) -> np.ndarray:
        """Energy per area dissipated in an increment: closed form at the mode it used; with viscosity the trapezoid of
        1/2 kappa^2 dD_v."""
        if self.viscosity > 0.0:
            return 0.25 * (before + kappa_squared) * (reached_effective - effective)
        return np.where(reached > damage, self.law.dissipated(reached, mode) - self.law.dissipated(damage, mode), 0.0)

    def _accept_fronts(self, record) -> None:
        """The same law at the crack fronts, from the accepted jump, and their rows: stored + dissipated energy."""
        old, law = self.front_state, self.law
        opening, slip = self.fronts.parts(record['fronts'])
        opened, shear = np.maximum(opening, 0.0), law.k_t * slip
        total = shear.sum(axis=1)
        kappa_squared, loaded, safe, mode, _, _, damage, effective = self._respond(
            opened, total, self._damage_share(record['time']), old['damage'], old['effective'], old['mode'],
            old['kappa_squared'])
        grown = self._dissipated(old['damage'], old['effective'], old['kappa_squared'], damage, effective,
                                 kappa_squared, mode)
        across = np.where(total[:, None] > 0.0, shear / np.where(total > 0.0, total, 1.0)[:, None],
                          np.eye(1, slip.shape[1]))       # of the shear energy: across and along the front
        dissipated = old['dissipated'] + np.column_stack([(1.0 - mode) * grown, (mode * grown)[:, None] * across])
        self.front_state = {'damage': damage, 'effective': effective, 'kappa_squared': kappa_squared,
                            'mode': np.where(loaded, np.minimum(total / safe, 1.0), old['mode']),
                            'dissipated': dissipated}
        stored = 0.5 * (1.0 - effective)[:, None] * np.column_stack([law.k_n * opened ** 2, shear])
        energies = stored + dissipated
        sums = energies.sum(axis=1)
        critical = law.toughness(energies[:, 1:].sum(axis=1) / np.where(sums > 0.0, sums, 1.0))
        self.front_history += self.fronts.rows_at(record['time'], record['scale'], energies, critical)

    @property
    def front_columns(self) -> tuple:
        return self.fronts.columns(True)

    def accept(self, record) -> None:
        """Commit damage, mode, time and the energy dissipated in the increment; one history row, one per crack
        front."""
        if self.fronts is not None:
            self._accept_fronts(record)   # before the time moves on
        self.dissipation = self.dissipation + self._dissipated(
            self.damage, self.effective, self.kappa_squared, record['damage'], record['effective'],
            record['kappa_squared'], record['used_mode'])
        self.damage, self.effective = record['damage'], record['effective']
        self.mode, self.kappa_squared, self.time = record['mode'], record['kappa_squared'], record['time']
        self.state = record
        self.history.append([record['time'], record['scale'], self._normal_force(record['traction']), *self._areas(),
                             float(np.sum(self.rule.weights * self.dissipation)), self._stored()])
        if self.check is not None and self.check(self):
            self.check = None

    # ---- results ----
    def _normal_force(self, traction) -> float:
        return float(np.einsum('kq,kqa,kqa->', self.rule.weights, traction, self.rule.normals))

    def _areas(self) -> tuple:
        """(debonded, partly damaged) share of the interface: length in 2D [m], area in 3D [m^2] (not the ring area)."""
        gone = self.damage >= FULL_DAMAGE
        partly = (self.damage > 0.0) & ~gone
        return float(self.rule.measure[gone].sum()), float(self.rule.measure[partly].sum())

    def _stored(self) -> float:
        """Recoverable energy 1/2 int t . d dS of the committed state."""
        return 0.5 * float(np.einsum('kq,kqa,kqa->', self.rule.weights, self.state['traction'], self.state['jump']))

    def _require_state(self):
        if self.state is None:
            from ...core.solver_base import ResultNotSolved
            raise ResultNotSolved(f"{self.kind} '{self.name}': no converged solve yet")
        return self.state

    def result(self, displacement=None, temperature_change=None) -> dict:
        state = self._require_state()
        opening, slip, normal, shear = self._point_values(state['jump'], state['traction'])
        crack, partly = self._areas()
        return {'force': np.einsum('kq,kqa->a', self.rule.weights, state['traction']),
                'values': (float(self.rule.measure.sum()), crack, partly,
                           float(np.sum(self.rule.weights * self.dissipation)), self._stored(), float(opening.max()),
                           float(slip.max()), float(normal.max()), float(shear.max()),
                           self._normal_force(state['traction']))}

    def points(self, displacement=None, temperature_change=None) -> list:
        """InterfaceLayer.points with the damage as the last column."""
        state = self._require_state()
        return self._sorted_rows((*self._point_values(state['jump'], state['traction']), self.damage))
