"""Numeric guide modes of the membrane ports: the film strip of a port cross-section (Lagrange on the port's edge
nodes, per-element tension / density / loss), its modes at one angular frequency (real, or complex for the resonances
with ports), the outgoing branch, the exact semi-discrete Dirichlet-to-Neumann map, and the port terms / outputs /
twin guides that film ports (ports.MembranePort) and plate ports (plate_ports.PlatePort) share. Host numpy, scipy
inside functions."""
# exp(+j omega t); s along the port face, d the outward distance beyond it (the FE outward normal n). The guide outside
# the domain is straight and invariant in d with the cross-section of the port cut: every strip element is one port edge
# and carries the coefficients of that edge's window element, so tension, density and loss may vary across the port
# (several strips of different media side by side, coupled through their shared nodes).
# Film strip: w(d, s) = sum_i W_i(d) N_i(s), N the Lagrange basis of the FE order on the port's edge nodes (the FE trace
# space), walls held (w = 0) or free (a symmetry face). Per strip element
#   K1 = int T_nn (1 + j eta) N N ds,   K0 = int T_ss (1 + j eta) N' N' ds - omega^2 int rho_s N N ds
# (T_ns = 0 assumed: the port refuses a shear tension above its tension_tolerance). Modes W = phi exp(-j beta d):
# (K0 + lambda K1) phi = 0, lambda = beta^2, n roots (n free strip dofs; T_nn > 0 everywhere: K1 nonsingular). The
# exterior flux at d = 0 enters the weak form as V^T K1 W'(0); with ALL n modes a trace t = Phi a and the DtN term added
# to the operator is t(v)^T Z t(w), Z = R Phi^-1 with columns r_k = j beta_k K1 phi_k (K1-orthogonal modes: Z = K1 Phi
# diag(j beta) Phi^T K1 for K1-normalised phi, complex symmetric; kept so by symmetrising round-off). Truncating to fewer
# modes would break the exact discrete power balance. Incident mode m (amplitude A, A phi_m exp(+j beta_m d)): the
# incoming partner (beta -> -beta) has traces t_m^- = t_m and weights r_m^- = -r_m, the load is A (Z t_m^- - r_m^-) =
# 2 j beta_m A K1 phi_m. Outgoing amplitudes b = Phi^-1 (t - A t_m^-), modal power P_k = (omega / 2) Im(r_k . conj t_k)
# |b_k|^2 = (omega / 2) Re(beta_k phi_k^H K1 phi_k) |b_k|^2 [W] (only real-beta modes carry power when lossless, their
# cross terms vanish): the discrete power balance is exact. Normalisation: int |phi|^2 ds = W / 2 with the first nodal
# value reaching half the peak real positive, so a uniform guide gives sin(n pi s / W) (a free wall at s = 0: cos), the
# amplitudes of the analytic profiles (ports.strip_profiles) to the strip's discretisation error. Numbering by cut-off:
# Re lambda descending (propagating first). A lossless strip at a real omega goes through the real symmetric-definite
# eigh (exactly real lambda), else the general eig.
# Outgoing branch (outgoing_beta): at a real omega Im beta <= 0, and a real beta takes the sign of positive power flux
# (callers flip backward modes: backward_modes). At a complex omega (resonances with ports, Im omega > 0 decays) the
# branch is continued from the real axis per mode: Re lambda > 0 (propagating at Re omega) -> the principal root (Re beta
# > 0; it grows outward, Im beta > 0: the leaky field of a decaying resonance), Re lambda <= 0 (evanescent) -> -j
# sqrt(-lambda) (Im beta < 0). A port mode near its cut-off (lambda ~ 0, the branch point) makes that choice ambiguous.
from dataclasses import dataclass

import numpy as np

REAL_BETA_RTOL = 1e-9        # |Im beta| below this x |beta|: a propagating mode (direction from its power flux)
REAL_OMEGA_RTOL = 1e-12      # |Im omega| below this x |omega|: a real angular frequency
STRIP_TWIN_RTOL = 1e-12      # two port guides whose matrices agree to this share their modes (round-off only)
TRACE_RULE_DEGREE = 6        # Gauss degree along the port edges of the trace projection (P2 x P2: exact on lines)


def real_frequency(omega) -> bool:
    """True when the angular frequency omega [rad/s] (real or complex) is real to REAL_OMEGA_RTOL."""
    omega = complex(omega)
    return abs(omega.imag) <= REAL_OMEGA_RTOL * abs(omega)


def outgoing_beta(squared, omega) -> np.ndarray:
    """Complex beta [rad/m] of lambda = beta^2 (any shape) on the outgoing branch at omega [rad/s] (module header)."""
    squared = np.asarray(squared, dtype=np.complex128)
    if real_frequency(omega):
        beta = np.sqrt(squared)
        return np.where(beta.imag > 0.0, -beta, beta)
    return np.where(squared.real > 0.0, np.sqrt(squared), -1j * np.sqrt(-squared))


def backward_modes(beta, flux, omega) -> np.ndarray:
    """Bool mask of real-beta modes whose power flux points inward at a real omega (their outgoing wave is -beta)."""
    if not real_frequency(omega):
        return np.zeros(np.shape(beta), dtype=bool)
    beta = np.asarray(beta)
    return (np.abs(beta.imag) <= REAL_BETA_RTOL * np.abs(beta)) & (np.asarray(flux) < 0.0)


def mode_flux(weights, traces, omega) -> np.ndarray:
    """Outward power per |amplitude|^2 [W] of each mode column: (Re omega / 2) Im(r_k . conj t_k)."""
    return 0.5 * complex(omega).real * np.imag(np.sum(weights * np.conj(traces), axis=0))


@dataclass(frozen=True, eq=False)
class GuideModes:
    """The modes of one strip at one angular frequency omega [rad/s] (complex for a resonance) in cut-off order:
    lambda = beta^2 [1/m^2], beta [rad/m], traces Phi and weights R per column (the strip's trace layout), flux = outward
    power per |amplitude|^2 [W] (power_factor 1; Re omega), the LU of Phi, the symmetric DtN matrix Z = R Phi^-1, and the
    signs turning a mode's traces / weights into those of its incoming partner (beta -> -beta)."""
    omega: complex
    squared: np.ndarray
    beta: np.ndarray
    traces: np.ndarray
    weights: np.ndarray
    flux: np.ndarray
    factor: tuple
    impedance: np.ndarray
    trace_signs: np.ndarray
    weight_signs: np.ndarray

    @property
    def count(self) -> int:
        return int(self.beta.size)

    def incoming(self, index) -> tuple:
        """(traces, weights) of the incoming partner of mode `index` (0-based)."""
        return self.traces[:, index] * self.trace_signs, self.weights[:, index] * self.weight_signs

    def inflow(self, index) -> float:
        """Power [W] per |amplitude|^2 the incoming partner of mode `index` carries into the domain (power_factor 1)."""
        traces, weights = self.incoming(index)
        return float(-0.5 * complex(self.omega).real * np.imag(np.sum(weights * np.conj(traces))))


def guide_modes(omega, squared, beta, traces, weights, flux, trace_signs, weight_signs) -> GuideModes:
    """GuideModes with the LU of the traces and Z = R Phi^-1 (symmetrised); ValueError when the modes do not span the
    strip (a singular trace matrix: e.g. a degenerate pair at a cut-off)."""
    import scipy.linalg
    try:
        factor = scipy.linalg.lu_factor(traces, check_finite=True)
    except (ValueError, scipy.linalg.LinAlgError) as exc:
        raise ValueError(f'port: the strip modes do not span the strip ({exc})') from None
    if np.any(np.abs(np.diag(factor[0])) <= 1e-14 * np.abs(np.diag(factor[0])).max(initial=0.0)):
        raise ValueError(f'port: the strip modes at omega = {complex(omega):.6g} rad/s are linearly dependent (a mode '
                         'at its cut-off frequency: move the frequency slightly)')
    impedance = scipy.linalg.lu_solve(factor, weights.T, trans=1).T    # Z = R Phi^-1 (R^T = weights^T)
    impedance = 0.5 * (impedance + impedance.T)
    return GuideModes(complex(omega), squared, beta, traces, weights, flux, factor, impedance,
                      np.asarray(trace_signs, dtype=np.float64), np.asarray(weight_signs, dtype=np.float64))


def normalized_shapes(shapes, value_rows, norm_matrix=None, norm=1.0) -> np.ndarray:
    """Mode shapes (n, m) scaled to peak |w| 1 (norm_matrix given: int |w|^2 = norm with that real mass matrix of the
    value rows) with the first w dof reaching half the peak (in s order) real positive."""
    values = shapes[value_rows]
    magnitudes = np.abs(values)
    peaks = magnitudes.max(axis=0)
    if not (peaks > 0.0).all():
        raise ValueError('port: a strip mode has no displacement (slopes only)')
    first = np.argmax(magnitudes >= 0.5 * peaks[None, :], axis=0)
    lead = values[first, np.arange(values.shape[1])]
    phase = lead / np.abs(lead)
    if norm_matrix is None:
        return shapes / (phase * peaks)[None, :]
    squares = np.real(np.einsum('im,ij,jm->m', np.conj(values), norm_matrix, values))
    return shapes / (phase * np.sqrt(squares / float(norm)))[None, :]


def same_matrices(first, second) -> bool:
    """True when two dicts of strip arrays (equal keys) agree within STRIP_TWIN_RTOL (translated nodes of the same
    spacing differ by round-off only)."""
    if first.keys() != second.keys():
        return False
    for name, value in first.items():
        other = second[name]
        value, other = np.asarray(value), np.asarray(other)
        if value.shape != other.shape:
            return False
        scale = float(np.abs(value).max(initial=0.0))
        if not np.allclose(value, other, rtol=STRIP_TWIN_RTOL, atol=STRIP_TWIN_RTOL * scale):
            return False
    return True


def link_twin_guides(ports) -> None:
    """Point each port of `ports` (guides built) at the first earlier one of the same kind whose guide matrices agree
    (its twin), whose modes it reuses at an equal omega (both ends of a straight guide: one dense eig per frequency);
    the link holds while both keep the guide objects of this call (StripPortTerms.modes)."""
    for index, port in enumerate(ports):
        port.twin = next((other for other in ports[:index]
                          if other.twin is None and type(other) is type(port)
                          and same_matrices(other.guide_matrices(), port.guide_matrices())), None)
        port._twin_guides = None if port.twin is None else (port.twin._guide, port._guide)


def edge_trace_projection(dofs, edges, positions, strip_basis_at, tangent_axis, degree=TRACE_RULE_DEGREE) -> tuple:
    """(B (n_free, len(positions)) = int N_f(s) v_j(s) ds over the edges, the system dofs v_j at `positions`) of a
    Lagrange DofMap's trace on mesh edges against a strip basis (strip_basis_at(s) -> (len(s), n_free))."""
    from ...fem.assembly import _edge_quadrature
    kept, element_dofs, values, weights, lengths, points = _edge_quadrature(dofs, edges, degree)
    if len(kept) != len(edges):
        raise ValueError('port: an edge of the port has no active element')
    count, points_per_edge = len(kept), weights.size
    basis = strip_basis_at(points[..., tangent_axis].ravel())                      # (k q, n_free)
    columns = np.searchsorted(positions, element_dofs)                             # (k, n_local)
    columns = np.minimum(columns, positions.size - 1)
    on_trace = positions[columns] == element_dofs                                   # interior dofs: no trace
    rows = np.broadcast_to(np.arange(count * points_per_edge).reshape(count, points_per_edge, 1), values.shape)
    flat = (rows * positions.size + columns[:, None, :])[np.broadcast_to(on_trace[:, None, :], values.shape)]
    line_weights = weights[None, :] * lengths                                       # (k, q)
    weighted = (values * line_weights[:, :, None])[np.broadcast_to(on_trace[:, None, :], values.shape)]
    trace = np.bincount(flat, weights=weighted, minlength=count * points_per_edge * positions.size)
    return basis.T @ trace.reshape(count * points_per_edge, positions.size)


# ---- film strip ----
@dataclass(frozen=True, eq=False)
class FilmStrip:
    """Lagrange strip across a film port: line dofs (fem.line_fem) of the FE order on the port's edge nodes s [m], the
    free dofs (held walls dropped), the unit mass int N N of the free block (trace projection, mode norm), its width."""
    dofs: object
    free: np.ndarray
    mass: np.ndarray
    width: float

    @property
    def size(self) -> int:
        return int(self.free.size)

    def basis_at(self, positions) -> np.ndarray:
        """(len(positions), size) free basis N_f(s) at s [m] on the strip; ValueError off the strip."""
        from ...fem.line_fem import line_evaluation_matrix
        positions = np.asarray(positions, dtype=np.float64).ravel()
        lo, hi = float(self.dofs.edges[0]), float(self.dofs.edges[-1])
        slack = 1e-9 * (hi - lo)
        if np.any((positions < lo - slack) | (positions > hi + slack)):
            raise ValueError('port: a trace point lies off the strip')
        return line_evaluation_matrix(self.dofs, np.clip(positions, lo, hi)).toarray()[:, self.free]


def film_strip(nodes, order, held_walls) -> FilmStrip:
    """FilmStrip on the nodes s [m] (sorted unique edge ends) of Lagrange `order`, held_walls (at the first node, at the
    last): w = 0 there."""
    from ...fem.line_fem import assemble_line_matrix, end_dofs, line_dofs
    dofs = line_dofs(np.unique(np.asarray(nodes, dtype=np.float64)), 'lagrange', int(order))
    held = [end_dofs(dofs, face) for face, hold in zip(('x_lo', 'x_hi'), held_walls) if hold]
    held = np.concatenate(held) if held else np.zeros(0, dtype=np.int64)
    free = np.setdiff1d(np.arange(dofs.n_dofs), held).astype(np.int64)
    if not free.size:
        raise ValueError('port: the film strip has no free dofs')
    mass = assemble_line_matrix(dofs, 1.0, 0, 0).toarray()[np.ix_(free, free)]
    return FilmStrip(dofs, free, mass, float(dofs.edges[-1] - dofs.edges[0]))


@dataclass(frozen=True, eq=False)
class FilmGuide:
    """A FilmStrip with its medium (per strip element): the dense free blocks normal = K1 = int T_nn (1 + j eta) N N,
    transverse = int T_ss (1 + j eta) N' N', inertia = int rho_s N N (real dtype when lossless)."""
    strip: FilmStrip
    normal: np.ndarray
    transverse: np.ndarray
    inertia: np.ndarray

    def matrices(self) -> dict:
        return {'normal': self.normal, 'transverse': self.transverse, 'inertia': self.inertia}


def film_guide(strip, tension_normal, tension_transverse, density) -> FilmGuide:
    """FilmGuide of per-strip-element T_nn (1 + j eta), T_ss (1 + j eta) [N/m] and rho_s [kg/m^2] (arrays in s order);
    ValueError unless Re T_nn > 0 in every element (the strip modes need K1 nonsingular)."""
    from ...fem.line_fem import assemble_line_matrix
    count = strip.dofs.n_elements
    arrays = [np.asarray(values).reshape(-1) for values in (tension_normal, tension_transverse, density)]
    if any(values.size != count for values in arrays):
        raise ValueError(f'port: the film strip needs one medium value per strip element ({count})')
    if not np.all(np.real(arrays[0]) > 0.0):
        raise ValueError('port: the normal tension (across the face) must be > 0 in every port element of a film port')
    free = np.ix_(strip.free, strip.free)

    def block(coefficient, derivative):
        return assemble_line_matrix(strip.dofs, coefficient, derivative, derivative).toarray()[free]
    return FilmGuide(strip, block(arrays[0], 0), block(arrays[1], 1), block(arrays[2].real.astype(np.float64), 0))


def film_modes(guide, omega) -> GuideModes:
    """GuideModes of a FilmGuide at omega [rad/s] (module header; traces = phi, weights = j beta K1 phi)."""
    import scipy.linalg
    strip = guide.strip
    zeroth = guide.transverse - (omega * omega) * guide.inertia
    real = (real_frequency(omega) and not np.iscomplexobj(guide.normal) and not np.iscomplexobj(guide.transverse))
    if real:
        squared, shapes = scipy.linalg.eigh(-np.real(zeroth), guide.normal)
        squared = squared.astype(np.complex128)
    else:
        squared, shapes = scipy.linalg.eig(-zeroth, guide.normal)
        if not np.all(np.isfinite(squared)):
            raise ValueError('port: the film strip pencil has infinite roots (normal tension 0 somewhere)')
    order = np.lexsort((squared.imag, -squared.real))
    squared = squared[order]
    shapes = normalized_shapes(shapes[:, order].astype(np.complex128), np.arange(strip.size), strip.mass,
                               0.5 * strip.width)
    beta = outgoing_beta(squared, omega)
    weights = guide.normal @ (shapes * (1j * beta)[None, :])
    flux = mode_flux(weights, shapes, omega)
    backward = backward_modes(beta, flux, omega)
    if backward.any():
        beta = np.where(backward, -beta, beta)
        weights = guide.normal @ (shapes * (1j * beta)[None, :])
        flux = mode_flux(weights, shapes, omega)
    return guide_modes(omega, squared, beta, shapes, weights, flux, np.ones(strip.size), -np.ones(strip.size))


# ---- the port side shared by film and plate ports ----
class StripPortTerms:
    """Mixin of MembranePort and PlatePort: per-omega modes (cached, a twin's reused), the DtN block on the port's
    positions, the incident load and the outputs, on the trace map Pi (strip traces of the FE dofs at `positions`).
    The class provides name, mode_count, incidents, power_factor, positions, _trace_map, _guide, _cached, twin,
    _twin_guides and _strip_modes(omega)."""

    def guide_matrices(self) -> dict:
        """The guide's medium matrices (twin comparison; RuntimeError before set_medium)."""
        if self._guide is None:
            raise RuntimeError(f"port '{self.name}': medium not set (coefficients not applied yet)")
        return self._guide.matrices()

    @property
    def trace_map(self) -> np.ndarray:
        """Pi (strip rows, len(positions)): the strip traces of the FE dofs at `positions` (set at assembly)."""
        return self._trace_map

    def modes(self, omega) -> GuideModes:
        """GuideModes at omega [rad/s] (real or complex; the last one cached, a twin's reused at an equal omega)."""
        if self._guide is None or self._trace_map is None:
            raise RuntimeError(f"port '{self.name}': medium or strip not set (coefficients not applied yet)")
        omega = complex(omega)
        if self._cached is None or self._cached.omega != omega:
            twin = self.twin
            if (twin is not None and self._twin_guides == (twin._guide, self._guide) and twin._cached is not None
                    and twin._cached.omega == omega):
                modes = twin._cached   # the same strip matrices: the same modes (one dense eig per guide)
            else:
                modes = self._strip_modes(omega.real if real_frequency(omega) else omega)
            if modes.count < self.mode_count:
                raise ValueError(f"port '{self.name}': mode_count {self.mode_count} exceeds the {modes.count} strip "
                                 'modes of the port (one per free film strip dof, two per free plate strip dof)')
            self._cached = modes
        return self._cached

    def impedance_block(self, omega) -> np.ndarray:
        """Dense (k, k) DtN block Pi^T Z Pi on positions at omega [rad/s] (real or complex)."""
        trace_map = self._trace_map
        return trace_map.T @ self.modes(omega).impedance @ trace_map

    def terms(self, omega) -> tuple:
        """(dense (k, k) DtN block Pi^T Z Pi on positions, (k,) incident load) at a real omega [rad/s]."""
        modes = self.modes(omega)
        trace_map = self._trace_map
        block = trace_map.T @ modes.impedance @ trace_map
        load = np.zeros(trace_map.shape[0], dtype=np.complex128)
        for number, amplitude in self.incidents:
            traces, weights = modes.incoming(number - 1)
            load += amplitude * (modes.impedance @ traces - weights)
        return block, trace_map.T @ load

    def outputs(self, omega, solution) -> dict:
        """{'beta', 'total', 'outgoing' (b_n), 'power' (P_n [W]), 'incident_power' [W]} of the first mode_count modes at
        omega [rad/s] (powers of the unfolded guide: power_factor) for a system-numbering solution."""
        import scipy.linalg
        modes = self.modes(omega)
        traces = self._trace_map @ np.asarray(solution)[self.positions]
        incident_power = 0.0
        for number, amplitude in self.incidents:
            incoming, _ = modes.incoming(number - 1)
            traces = traces - amplitude * incoming
            incident_power += self.power_factor * modes.inflow(number - 1) * abs(amplitude) ** 2
        outgoing = scipy.linalg.lu_solve(modes.factor, traces)[:self.mode_count]
        total = outgoing.copy()
        for number, amplitude in self.incidents:
            total[number - 1] += amplitude
        power = self.power_factor * modes.flux[:self.mode_count] * np.abs(outgoing) ** 2
        return {'beta': modes.beta[:self.mode_count], 'total': total, 'outgoing': outgoing, 'power': power,
                'incident_power': float(incident_power)}

    def power_flow(self, omega, solution, scale=1.0) -> dict:
        """Time-averaged powers [W] through the port cut of the drawn film (power_factor not applied) for a
        system-numbering solution driven at `scale` x the incident amplitudes: 'incident', 'outgoing' (every strip mode,
        reported or not), 'interference' (into the film, of the two waves together: 0 unless the guide has losses or the
        incident mode is below its cut-off) and their sum 'net' = incident - outgoing +
        interference, taken from the mode amplitudes."""
        import scipy.linalg
        modes = self.modes(omega)
        traces = self._trace_map @ np.asarray(solution)[self.positions]
        incoming, incident = np.zeros((2, traces.size), dtype=np.complex128), 0.0   # traces, weights of the drive
        for number, amplitude in self.incidents:
            incoming += scale * amplitude * np.array(modes.incoming(number - 1))
            incident += modes.inflow(number - 1) * abs(scale * amplitude) ** 2
        outgoing = scipy.linalg.lu_solve(modes.factor, traces - incoming[0])
        weights = modes.weights @ outgoing + incoming[1]
        net = -0.5 * complex(omega).real * float(np.imag(np.sum(weights * np.conj(traces))))
        leaving = float(np.sum(modes.flux * np.abs(outgoing) ** 2))
        return {'incident': incident, 'outgoing': leaving, 'interference': net - incident + leaving, 'net': net}
