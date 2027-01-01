"""Charge trapping in wide-gap crystals and insulators inside electric_currents_transient: one trap level in band
transport (the one-centre model of photorefractive crystals) with the free carriers eliminated, for materials whose
carriers live far shorter than the space charge takes to build up. ChargeTraps, driven by
solver_transient_fem.PotentialTransientFEMPhysics; names and texts: definition_charge_traps.py. Host numpy, scipy inside
functions; imports no model layer and no solver.

Model. Traps of density N, N_filled of them hold an electron, N_empty = N - N_filled do not; at N_filled0 the crystal is
neutral, so the trapped charge is rho = e (N_empty - N_empty0). The carriers follow generation and capture at once:
    n = (s I + beta) S / (gamma K)      electrons: source S = N_filled, sink K = N_empty; holes: the reverse.
Only ratios enter, so the coefficients are those one measures at neutral filling: the conductivity
    sigma_0 = photoconductivity I + trap_dark_conductivity (= e mu (s I + beta) S_0 / (gamma K_0))
and the photovoltaic current b I. With F = (S / S_0) / (K / K_0), V_T = k T / e and + for electrons, - for holes
    J = sigma_0 F E +- V_T grad(sigma_0 F) + b I S / S_0,      d rho / dt = -div J.
sigma_dc is a second conductivity of other carriers (ions, protons): its charge is no trap filling. An electrode holds
the filling beside it at the neutral one; any other surface lets no trap carrier through: the traps there charge up."""
# Conventions:
# - One unknown, phi. The charge rows (G + s C) phi + f(phi, rho) = rhs hold f_i = -int J . grad N_i, so the trap charge
#   of a corner is what the other terms leave: s V rho = V h + W^T ((G + s C) phi - rhs), s = c0 / dt, V = int lambda
#   over the trap elements, h the scheme's history of rho, W the corner hats (lambda = N + 1/2 mid-edge N). rho is
#   affine in phi, which gives the exact tangent G + s C + f_phi + f_rho (W^T (G + s C)) / (s V): unsymmetric,
#   two elements wide.
# - What is committed is this rho, not the one J gives: the total charge is exact, the Newton error stays in J.
# - sigma_0 and the densities are averaged to (material part, corner): the diffusion current needs the gradient of the
#   light pattern, and two materials must not mix. Corners two trap materials share have one rho.
# - J . grad N takes mean(sigma) E with the full stiffness plus the element vector that makes the fluxes along the edges
#   right: each corner's carriers leave at the rate of their own drift, by field and light together (_corner_rate:
#   exponential fitting). So no region is emptied below 0 on a mesh without obtuse angles, whatever the light pattern
#   does between two corners; an open crystal at rest, where the two drifts cancel, stays second order; and a layer
#   thinner than an element holds its voltage. Field and light upwinded apart diffuse at rest; an average over the
#   element empties corners.
# - Newton trial states may leave 0 <= S; a solution may not (UNDERSHOOT). K may: below LEAST_SINK K_0, 1 / K goes on
#   linearly, which is the charge of free carriers of density LEAST_SINK^2 K_0 F on top of full traps. That density only
#   sets the voltage of such a layer, by V_T per factor e; the run warns.
from collections import namedtuple

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, K_B
from .photovoltaic import LIGHT_ARRAYS, PHOTOCONDUCTIVITY_ARRAY, PHOTOVOLTAIC_ARRAYS

TRAP_DENSITY, TRAP_FILLED = 'trap_density', 'trap_filled_density'
TRAP_CONDUCTIVITY, TRAP_TEMPERATURE = 'trap_dark_conductivity', 'trap_temperature'
TRAP_ARRAYS = (TRAP_DENSITY, TRAP_FILLED, TRAP_CONDUCTIVITY, TRAP_TEMPERATURE)
# each array is allocated by the material property of its name
OPTIONAL_TRAP_SCHEMA = {name: (0.0, (name,)) for name in TRAP_ARRAYS}
TRAP_CARRIERS = ('none', 'electrons', 'holes')   # setting trap_carrier; none: the trap materials are not read
TRAP_FIELDS = ('trap_charge', 'trap_filling', 'trap_conductivity')
LEAST_SINK = 1e-4          # of K / K_0: below it 1 / K goes on linearly
UNDERSHOOT = 0.01          # of S / S_0 below 0 a solution may have beside an emptied region (obtuse elements)

# A solved step: rho per state corner [C/m^3], the full-numbering int sigma grad phi . grad v and int J_i . grad v (J_i:
# diffusion + photovoltaic), per trap element the current density (m, d), the joule density and the conductivity
TrapStep = namedtuple('TrapStep', 'charge conduction load current joule conductivity')
_Evaluation = namedtuple('_Evaluation', 'local conduction load current joule mean by_potential by_charge')


class _Geometry:
    """The trap elements on one dof map: stiffness blocks, mean gradients of the basis and of the corner hats."""

    def __init__(self, dofs, elements, order, dimensions, axisymmetric):
        from .field_law_iteration import LawDofs, unit_blocks
        from .space_charge import basis_integrals
        rows = elements if dimensions == 3 else dofs.element_position[elements]
        self.element_dofs = dofs.element_dofs[rows]
        self.pattern = LawDofs(self.element_dofs, dofs.n_dofs)
        shape = () if dimensions == 3 else (axisymmetric, dofs.geometry_order)
        self.stiffness, _ = unit_blocks(dofs.mesh, elements, dofs.n_local, order, dimensions, *shape)
        self.measure, values, gradients, hats = basis_integrals(dofs, elements, axisymmetric)
        self.hats = hats                                                         # (d + 1, n): lambda_a of the basis
        self.hat_integrals = values @ hats.T                                     # (m, d + 1)
        self.gradients = gradients / self.measure[:, None, None]                 # (m, n, d)
        self.hat_gradients = np.einsum('an,mnc->mac', hats, self.gradients)      # (m, d + 1, d)
        # per edge (first corner, second corner, x_2 - x_1 (m, d), weight (m,)): a constant vector v is sum weight
        # (v . edge) edge, so edge fluxes q give the element current sum weight q edge with the same rows
        corner = np.concatenate([np.zeros((self.measure.size, 1, dimensions)),
                                 np.linalg.inv(self.hat_gradients[:, 1:]).transpose(0, 2, 1)], axis=1)
        self.edges = [(first, second, corner[:, second] - corner[:, first],
                       -np.einsum('mc,mc->m', self.hat_gradients[:, first], self.hat_gradients[:, second]))
                      for first in range(dimensions + 1) for second in range(first + 1, dimensions + 1)]


class _Layout:
    """The state corners of one partition (held / free, ties): their volumes, W^T and the (part, corner) pairs."""

    def __init__(self, geometry, parts, host, label):
        from scipy import sparse
        reduction, corners = host.reduction, geometry.element_dofs[:, :geometry.hats.shape[0]]
        if reduction.second is not None:
            raise NotImplementedError(f'{label}: charge traps beside ties of a dof to two others')
        n_dofs, n_reduced = geometry.pattern.n_dofs, reduction.n_reduced
        column, sign = np.full(n_dofs, -1, dtype=np.int64), np.ones(n_dofs)
        column[host.free], sign[host.free] = reduction.column, reduction.sign
        if (sign[geometry.element_dofs] < 0.0).any():
            raise NotImplementedError(f'{label}: charge traps at an antiperiodic face: the trapped charge would have '
                                      'to change its sign there')
        electrode = np.zeros(n_reduced + 1, dtype=bool)
        electrode[host.columns] = True
        electrode[-1] = True                                 # column -1: a held dof
        state_columns = np.unique(column[corners])
        state_columns = state_columns[~electrode[state_columns]]
        state_of = np.full(n_reduced + 1, -1, dtype=np.int64)
        state_of[state_columns] = np.arange(state_columns.size)
        self.columns, self.count = state_columns, int(state_columns.size)
        self.state = state_of[column[corners]]               # (m, d + 1): row of rho, -1 at an electrode
        on = self.state >= 0
        self.volume = np.bincount(self.state[on], geometry.hat_integrals[on], minlength=self.count)
        key = np.where(column[corners] >= 0, column[corners], n_reduced + corners)
        _, pair = np.unique(parts[:, None] * np.int64(n_reduced + n_dofs) + key, return_inverse=True)
        self.pair = pair.reshape(corners.shape)
        self.pair_count = int(self.pair.max()) + 1
        self.pair_state = np.full(self.pair_count, -1, dtype=np.int64)
        self.pair_state[self.pair.reshape(-1)] = self.state.reshape(-1)
        self.pair_weight = np.bincount(self.pair.reshape(-1), geometry.hat_integrals.reshape(-1),
                                       minlength=self.pair_count)
        self.weights = geometry.hat_integrals
        self.hats = self._hat_rows(host.dofs, column, state_of, geometry.hats, n_reduced)
        self.free = np.full(n_dofs, -1, dtype=np.int64)
        self.free[host.free] = reduction.column
        rows = np.repeat(self.free[geometry.element_dofs][:, :, None], corners.shape[1], axis=2)
        columns = np.repeat(self.state[:, None, :], geometry.element_dofs.shape[1], axis=1)
        self.kept = (rows >= 0) & (columns >= 0)
        self.coupling = (rows[self.kept], columns[self.kept])
        self._coo, self._shape = sparse.coo_matrix, (n_reduced, self.count)

    def _hat_rows(self, dofs, column, state_of, hats, n_reduced):
        """W^T (states, reduced columns): 1 at the corner, 1/2 per end at each mid-edge dof around it."""
        from scipy import sparse
        local, n_corners = dofs.element_dofs, hats.shape[0]
        state = state_of[column[local[:, :n_corners]]]
        entries, values = [np.stack([np.arange(self.count), self.columns])], [np.ones(self.count)]
        for mid in range(n_corners, hats.shape[1]):
            ends, middle = np.flatnonzero(hats[:, mid]), column[local[:, mid]]
            for end in ends:
                on = (state[:, end] >= 0) & (middle >= 0)
                entries.append(np.stack([state[on, end], middle[on]]))
                # both ends in one tie class (a period one element wide): the mid-edge function counts whole
                values.append(0.5 * (state[on][:, ends] == state[on, end][:, None]).sum(axis=1))
        # an edge belongs to several elements, a tied one also to its image: one entry
        entry, first = np.unique(np.concatenate(entries, axis=1), axis=1, return_index=True)
        return sparse.csr_matrix((np.concatenate(values)[first], entry), shape=(self.count, n_reduced))

    def averaged(self, values) -> np.ndarray:
        """Per (part, corner) the volume-weighted mean of element values."""
        return np.bincount(self.pair.reshape(-1), (self.weights * values[:, None]).reshape(-1),
                           minlength=self.pair_count) / self.pair_weight

    def coupled(self, blocks):
        """(reduced rows, states) CSR of blocks (m, n, d + 1)."""
        return self._coo((blocks[self.kept], self.coupling), shape=self._shape).tocsr()


class ChargeTraps:
    """The trap elements of one solver (trap_density > 0). Material values at neutral filling; the light comes from the
    solver's ImpressedCurrents, which leaves these elements to this class."""

    def __init__(self, solver, carrier):
        self.solver = solver
        self.holes = carrier == 'holes'
        self.on = carrier != TRAP_CARRIERS[0]
        self.sign = -1.0 if self.holes else 1.0     # of the diffusion current V_T grad(sigma F)
        self._mask = None
        self._densities = None                      # (N, N_filled0) per trap element, fixed for the run
        self._geometry = self._layout = None
        self._layout_key = None
        self._stale = True
        self.changed()

    # --- material -----------------------------------------------------------------------
    def changed(self) -> None:
        """A material value changed: read again before the next step."""
        self._stale = True

    @property
    def mask(self):
        """(n_elements,) bool, None without traps."""
        self._read()
        return self._mask

    def __bool__(self) -> bool:
        return self.mask is not None

    def _read(self) -> None:
        if not self._stale:
            return
        solver, label = self.solver, self.solver._label()
        density = solver._allocated_material(TRAP_DENSITY) if self.on else None
        mask = None if density is None else (density > 0.0) & solver.window
        self._stale = False
        if mask is None or not mask.any():
            if self._densities is not None:
                raise RuntimeError(f'{label}: {TRAP_DENSITY} changed during the run')
            if self.on:
                raise ValueError(f'{label}: trap_carrier is set, but no material in the model has a {TRAP_DENSITY} '
                                 '> 0')
            self._mask = None
            return
        def values(name):
            array = solver._allocated_material(name)
            return np.zeros(int(mask.sum())) if array is None else array[mask]
        total, filled = density[mask], values(TRAP_FILLED)
        if not ((filled > 0.0) & (filled < total) & np.isfinite(total)).all():
            raise ValueError(f'{label}: {TRAP_FILLED} must lie between 0 and {TRAP_DENSITY} (both exclusive) in every '
                             'material with traps: without a filled trap nothing is released, without an empty one '
                             'nothing is captured')
        conductivity, temperature = values(TRAP_CONDUCTIVITY), values(TRAP_TEMPERATURE)
        if not (np.isfinite(conductivity) & (conductivity >= 0.0)).all():
            raise ValueError(f'{label}: {TRAP_CONDUCTIVITY} must be finite and >= 0')
        if not (np.isfinite(temperature) & (temperature > 0.0)).all():
            raise ValueError(f'{label}: {TRAP_TEMPERATURE} must be > 0 K in every material with traps (it sets the '
                             'diffusion current)')
        if self._densities is not None and not (np.array_equal(mask, self._mask)
                                                and np.array_equal(total, self._densities[0])
                                                and np.array_equal(filled, self._densities[1])):
            raise RuntimeError(f'{label}: {TRAP_DENSITY} or {TRAP_FILLED} changed during the run: the trapped charge '
                               'belongs to the first values')
        self._mask, self._densities = mask, (total, filled)
        self.elements = np.flatnonzero(mask)
        self._dark = conductivity
        self._thermal_voltage = K_B * temperature / ELEMENTARY_CHARGE
        coefficient = {name: solver._allocated_material(name) for name in LIGHT_ARRAYS}
        photo = coefficient[PHOTOCONDUCTIVITY_ARRAY]
        self._photo = np.zeros(mask.sum()) if photo is None else photo[mask]
        columns = [coefficient[name] for name in PHOTOVOLTAIC_ARRAYS[:solver.dimensions]]
        self._photovoltaic = np.stack([np.zeros(mask.sum()) if column is None else column[mask] for column in columns],
                                      axis=1)
        if not np.isfinite(self._photo).all() or (self._photo < 0.0).any() or not np.isfinite(self._photovoltaic).all():
            raise ValueError(f'{label}: {PHOTOCONDUCTIVITY_ARRAY} must be finite and >= 0, the photovoltaic '
                             'coefficients finite, in every material with traps')

    def check(self, poles, ferro, tensor, laws) -> None:
        """NotImplementedError for what the traps do not go with (each host build)."""
        solver, label = self.solver, self.solver._label()
        off = solver._layer_elements()
        for present, text in (
                (ferro is not None, 'ferroelectric hysteresis (its own Newton iteration)'),
                (laws is not None, 'a conductivity or permittivity that depends on the field strength, solved in the '
                                   'physics (an activated conductivity of the temperature alone is taken)'),
                (tensor is not None, 'a piezoresistive conductivity change'),
                (poles is not None and poles.elements_mask[self.mask].any(), 'dielectric dispersion in its material'),
                (off is not None and off[self.mask].any(), 'infinite elements in its material')):
            if present:
                raise NotImplementedError(f'{label}: charge traps ({TRAP_DENSITY}) take no {text}')

    # --- a step -----------------------------------------------------------------------------
    def prepare(self, host) -> _Layout:
        """The layout on `host` (kept while the dof map and the partition stay)."""
        solver = self.solver
        self._read()
        if self._geometry is None or self._geometry[0] is not host.dofs:
            self._geometry = (host.dofs, _Geometry(host.dofs, self.elements, solver.order, solver.dimensions,
                                                   solver.axisymmetric))
            self._layout_key = None
        key = (host.free, host.reduction.column, host.columns)
        if self._layout_key is None or not all(np.array_equal(a, b) for a, b in zip(key, self._layout_key)):
            parts = (solver._material_parts[0] if solver._material_parts is not None
                     else np.zeros(solver.window.size, dtype=np.int32))
            layout = _Layout(self._geometry[1], parts[self.elements].astype(np.int64), host, solver._label())
            if self._layout is not None and self._layout.count != layout.count:
                raise RuntimeError(f'{solver._label()}: the corners that hold trapped charge changed during the run')
            total, filled = (layout.averaged(values) for values in self._densities)
            # source S and sink K at neutral filling per (part, corner) [C/m^3]
            filled, empty = ELEMENTARY_CHARGE * filled, ELEMENTARY_CHARGE * (total - filled)
            layout.source, layout.sink = (empty, filled) if self.holes else (filled, empty)
            self._layout, self._layout_key = layout, key
        return self._layout

    def neutral(self, host) -> np.ndarray:
        return np.zeros(self.prepare(host).count)

    def coefficients(self, time) -> tuple:
        """(sigma_0 per element, per (part, corner), b I (m, d)) at the light of `time`; after prepare."""
        intensity = self.solver._impressed.intensity(time)
        sigma, current = self._dark, np.zeros(self._photovoltaic.shape)
        if intensity is not None:
            light = intensity[self.elements]
            sigma = sigma + self._photo * light
            current = self._photovoltaic * light[:, None]
        return sigma, self._layout.averaged(sigma), current

    def relation(self, host, matrix, rhs, scale, history) -> tuple:
        """(offset, L) of rho = offset + L x for reduced potentials x of a step with the operator `matrix`, its
        right-hand side and the history h [C/(m^3 s)] of rho."""
        from scipy import sparse
        layout = self._layout
        weights = sparse.diags(1.0 / (scale * layout.volume)) @ layout.hats
        return history / scale - weights @ rhs, (weights @ matrix).tocsr()

    def evaluate(self, values, charge, coefficients) -> _Evaluation:
        """Residual rows of the trap current at phi `values` and rho `charge`, with its derivatives."""
        geometry, layout = self._geometry[1], self._layout
        _, sigma, photovoltaic = coefficients
        rho = np.where(layout.pair_state >= 0, charge[layout.pair_state] if charge.size else 0.0, 0.0)
        toward = -1.0 if not self.holes else 1.0     # d(source charge) / d rho
        source = 1.0 + toward * rho / layout.source
        sink = 1.0 - toward * rho / layout.sink
        kept = np.maximum(sink, LEAST_SINK)
        inverse = 1.0 / kept + np.maximum(LEAST_SINK - sink, 0.0) / LEAST_SINK ** 2       # K_0 / K, continued
        pair = layout.pair
        # per element corner: S / S_0, the conductivity per S / S_0 and their derivatives to rho
        filling, filling_slope = source[pair], (toward / layout.source)[pair]
        carry, carry_slope = (sigma * inverse)[pair], (sigma * toward / layout.sink / kept ** 2)[pair]
        gradients, blocks = geometry.gradients, geometry.stiffness
        local = values[geometry.element_dofs]
        field = -np.einsum('mnc,mn->mc', gradients, local)
        mean = (filling * carry).mean(axis=1)
        mean_slope = (filling_slope * carry + filling * carry_slope) / pair.shape[1]
        product = np.einsum('mij,mj->mi', blocks, local)
        conduction = mean[:, None] * product
        measure = geometry.measure
        joule = mean * np.einsum('mi,mi->m', local, product) / measure
        impressed = -mean[:, None] * field
        by_field = -mean[:, None, None] * np.eye(field.shape[1])
        by_corner = -field[:, None, :] * mean_slope[:, :, None]
        for first, second, edge, weight in geometry.edges:
            along, lit = np.einsum('mc,mc->m', field, edge), np.einsum('mc,mc->m', photovoltaic, edge)
            directed = weight[:, None] * edge
            of_field = np.zeros(len(pair))
            for corner, side in ((first, -self.sign), (second, self.sign)):
                # current along the edge that the carriers at this corner bring: `side` x filling x rate
                drift = along * carry[:, corner] + lit
                rate, of_drift, of_diffusion = _corner_rate(
                    side * drift, self._thermal_voltage * carry[:, corner], weight)
                impressed += (side * filling[:, corner] * rate)[:, None] * directed
                of_field += filling[:, corner] * of_drift * carry[:, corner]
                by_corner[:, corner] += (side * (filling_slope[:, corner] * rate + filling[:, corner] * (
                    of_drift * side * along + of_diffusion * self._thermal_voltage) * carry_slope[:, corner])
                                         )[:, None] * directed
            by_field += of_field[:, None, None] * directed[:, :, None] * edge[:, None, :]
        load = measure[:, None] * np.einsum('mnc,mc->mn', gradients, impressed)
        by_potential = (mean[:, None, None] * blocks
                        + np.einsum('m,mnc,mcd,mkd->mnk', measure, gradients, by_field, gradients, optimize=True))
        by_charge = (product[:, :, None] * mean_slope[:, None, :]
                     - measure[:, None, None] * np.einsum('mnc,mac->mna', gradients, by_corner))
        return _Evaluation(conduction - load, conduction, load, mean[:, None] * field + impressed, joule, mean,
                           by_potential, by_charge)

    def residual(self, host, evaluation) -> np.ndarray:
        """The reduced rows of the trap current."""
        return host.reduction.restrict(self.gathered(evaluation.local)[host.free])

    def gathered(self, local) -> np.ndarray:
        from ...fem.assembly import scatter_local
        geometry = self._geometry[1]
        return scatter_local(geometry.pattern.n_dofs, geometry.element_dofs, local)

    def tangent(self, host, evaluation, slopes, split):
        """Reduced f_phi + f_rho L (slopes None: rho kept)."""
        from ...fem.assembly import blocks_csr
        pattern = self._geometry[1].pattern
        free, _ = split.split(blocks_csr(pattern, pattern.rows, evaluation.by_potential), host.free, host.fixed)
        reduced = host.reduction.reduce(free)
        return reduced if slopes is None else reduced + self._layout.coupled(evaluation.by_charge) @ slopes

    def outside(self, charge) -> str:
        """Text when rho empties traps that are empty, '' else."""
        source = self._shares(charge)[0]
        if source < -UNDERSHOOT:
            return (f'a trap region is emptied beyond its last carrier (share left {source:.2e}): refine the mesh or '
                    'the time step there')
        return ''

    def _shares(self, charge) -> tuple:
        """Smallest S / S_0 and K / K_0 of all corners."""
        layout = self._layout
        rho = np.where(layout.pair_state >= 0, charge[layout.pair_state] if charge.size else 0.0, 0.0)
        toward = -1.0 if not self.holes else 1.0
        return float((1.0 + toward * rho / layout.source).min()), float((1.0 - toward * rho / layout.sink).min())

    def overfull(self, charge) -> bool:
        """Whether some place holds more charge than its traps can: the rest counts as free carriers."""
        return self._shares(charge)[1] < 0.0

    def step(self, charge, evaluation) -> TrapStep:
        return TrapStep(charge, self.gathered(evaluation.conduction), self.gathered(evaluation.load),
                        evaluation.current, evaluation.joule, evaluation.mean)

    # --- results ----------------------------------------------------------------------------
    def total(self, charge) -> float:
        """Trapped charge of the drawn window (per depth / radian)."""
        return float(self._layout.volume @ charge)

    def used_share(self, charge) -> float:
        """Largest share of the filled or empty traps the trapped charge has used up (above 1: free carriers)."""
        return max(1.0 - min(self._shares(charge)), 0.0)

    def element_fields(self, charge, step) -> dict:
        """{TRAP_FIELDS name: (n_elements,)}: element means of rho and of N_filled / N, the trap carriers' conductivity
        (at the start: 0)."""
        layout, fields = self._layout, {name: np.zeros(self.solver.window.size) for name in TRAP_FIELDS}
        corner = np.where(layout.state >= 0, charge[layout.state] if charge.size else 0.0, 0.0)
        mean = np.einsum('ma,ma->m', corner, layout.weights) / layout.weights.sum(axis=1)
        total, filled = self._densities
        fields['trap_charge'][self.elements] = mean
        fields['trap_filling'][self.elements] = (filled - mean / ELEMENTARY_CHARGE) / total
        if step is not None:
            fields['trap_conductivity'][self.elements] = step.conductivity
        return fields


def _corner_rate(drift, diffusion, weight) -> tuple:
    """(rate, d / d drift, d / d diffusion) at which the carriers of a corner cross an edge towards it from there:
    drift / (1 - exp(-drift / diffusion)), exact for a constant field along the edge (Scharfetter-Gummel), > 0, the
    upstream value for a strong drift. Where the edge faces an obtuse angle (weight < 0) the exchange runs the other
    way: the mirrored rate 2 diffusion + drift - rate."""
    diffusing = diffusion > 0.0
    ratio = np.where(diffusing, drift / np.where(diffusing, diffusion, 1.0), 0.0)
    bounded = np.clip(ratio, -700.0, 700.0)
    small = np.abs(bounded) < 1e-4
    safe = np.where(small, 1.0, bounded)
    loss = -np.expm1(-safe)                            # 1 - exp(-u)
    value = np.where(small, 1.0 + bounded / 2.0 + bounded ** 2 / 12.0, safe / loss)
    of_drift = np.where(small, 0.5 + bounded / 6.0, (1.0 - value * (1.0 - loss)) / loss)
    rate = np.where(ratio > 700.0, drift, diffusion * value)
    of_diffusion = value - bounded * of_drift
    rate = np.where(diffusing, rate, np.maximum(drift, 0.0))
    of_drift = np.where(diffusing, of_drift, (drift > 0.0).astype(float))
    of_diffusion = np.where(diffusing, of_diffusion, 1.0)
    obtuse = weight < 0.0
    return (np.where(obtuse, 2.0 * diffusion + drift - rate, rate), np.where(obtuse, 1.0 - of_drift, of_drift),
            np.where(obtuse, 2.0 - of_diffusion, of_diffusion))
