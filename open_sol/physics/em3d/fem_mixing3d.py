"""Coupled frequency-domain nonlinear optics of the driven tetrahedral Nedelec solve (em_fdfd_3d on tetrahedra, feature
nonlinear_mixing): pump depletion and back-conversion of SHG / THG, sum- and difference-frequency generation, Kerr
self- and cross-phase modulation and two-photon absorption, solved as one multi-channel fixed point on the channel
factorisations with the 2D nlfd mixing table and iteration loops (Picard + Anderson, Newton-Krylov)."""
# Unknowns: one free-dof Nedelec vector per frequency channel (CoefficientStore3D, host complex128). Every channel keeps
# its own driven operator A_c(omega_c) and factor (fem_driven3d.DrivenChannel3D: the pump's from solve_driven, the
# others prepared with twin boundary terms, fem3d.prepare_mixing_channel, kept in their own factor slots across the
# wavelengths). The nonlinearity sits in the right-hand side only:
#   A_c e_c = f_lin,c + f_NL,c,  f_NL,c = omega_c^2 mu0 int W . P_c dV  (the load j omega mu0 g of the current
#   g = int W . J_F, J_F = -J_std = -j omega P: fem_nonlinear3d header),
# P_c = eps0 sum over the mixing terms landing on c of factor chi : E_s1 .. E_sn (nlfd.mixing: E_{-m} = conj(E_m), the
# factor 2^(1-n) x orderings x process scale; SPM 3/4, XPM 3/2 for isotropic chi3). x = G(x) = A^-1 (f_lin + f_NL(x)):
# every iteration is a back-substitution on the kept factors (no lagged Kerr operator: it would refactorise per sweep,
# and the (E . E) E* part of chi3 is conjugate-linear). nlfd.iteration runs the loops unchanged (duck-typed channels,
# store, linearisation): picard = block Gauss-Seidel in solve order with Anderson mixing; newton = Newton-Krylov on
# F(x) = x - G_J(x), GMRES in the real inner product (the map is only real-linear), J v = v - A^-1 dN(x)[v] exact by the
# product rule (a conjugated slot takes conj V), Armijo backtracking. A channel solve's backward residual is checked
# against min(DIRECT_RESIDUAL_RTOL, max(tolerance, MIXING_RESIDUAL_FLOOR)).
# Quadrature: every term of one medium uses the same points (fem_nonlinear3d.medium_chunks, degree (n + 1) p, +2
# curved, capped at 8), so for a real Kleinman tensor the delivered powers W_c = (omega_c / 2) Im(e_c^H m_c) (m_c = int
# W . P_c dV) sum to 0 and the Manley-Rowe relations W_a / omega_a = ... hold to the iteration tolerance; complex chi3
# (TPA) absorbs nonlinear_absorbed_power = -sum W_c. A non-Kleinman tensor breaks sum W = 0 legitimately.
# Inputs: the pump column (a port excitation of the pump solve: 1 W incident, scaled by sqrt(pump power)) and for SFG /
# DFG / XPM a second input at its own wavelength (an excitation of the twin terms, sqrt(second power)). Generated
# channels have no load. Ports report |b|^2 per mode (evanescent modes 0); wave_amplitudes subtracts a unit incident
# wave, so a driven column reads e / sqrt(P) and scales back.
# Beam envelope (fem_envelope3d): input channels use their own envelope wave vector (the second input's from its twin
# port at its own omega), a generated channel the exact combination k_c = sum_i n_i k_i, so the polarisation of the
# envelopes is the envelope of P (loads phase-free); a term landing on a channel by frequency only (inexact) has
# another k and is refused under the envelope.
# Shared terms: harmonic_twin() of surface impedances and lumped ports returns the term itself, whose prepared omega is
# then shared state: DrivenChannel3D snapshots loads, operator and border at prepare, and the terms shared between
# channels are prepared again at a channel's omega before its wave_amplitudes / result (and at the pump omega at the
# end). Wave ports get one twin set per non-pump channel name, kept across wavelengths (mode tracking).
# Power sweep: natural continuation along the given power list (warm-started from the previous point; the store is
# cleared per wavelength); an unconverged point is retried once from zero, then RuntimeError, or with fem.model_check
# overriding it the last finite iterate (converged False; bistable branches need the ordered list up then down, and
# newton near a fold). Not built: pseudo-arclength, mirror faces / Bloch k (refused:
# fem_nonlinear3d.nonlinear_boundary_issue), the nedelec_krylov solver and reduced sweeps (refused), free carriers,
# Miller scaling, adjoints; host only (numpy; cuDSS only behind the factors' solve_host_block).
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0, EPS0, MU0
from ...core.model_check import model_check_of
from ..em.wavelength_rerun import PerSolveRecords
from ..nlfd.iteration import PumpDepletedSettings, solve_newton_krylov, solve_pump_depleted
from ..nlfd.mixing import (ChannelSpec, MediumTensor, build_mixing_table, describe_mixing, resolve_channels,
                           solve_order, source_text)
from .fem_driven3d import DIRECT_RESIDUAL_RTOL, FROM_FEM
from .fem_nonlinear3d import medium_chunks, medium_elements

MIXING_PROCESSES = ('shg', 'thg', 'sfg', 'dfg', 'kerr')
MIXING_ORDERS = {'shg': 2, 'thg': 3, 'sfg': 2, 'dfg': 2, 'kerr': 3}   # the medium order that drives each process
PUMP_CHANNEL = 'pump'
SECOND_CHANNEL = 'second'
GENERATED_CHANNELS = {'shg': ('sh', '2 pump'), 'thg': ('th', '3 pump'), 'sfg': ('sum', 'pump + second'),
                      'dfg': ('idler', 'pump - second')}   # process -> (channel name, nlfd combination)
SECOND_INPUT = {'shg': 'refused', 'thg': 'refused', 'sfg': 'required', 'dfg': 'required', 'kerr': 'optional'}
MIXING_RESIDUAL_FLOOR = 1e-10   # channel-solve backward residual check never tighter (direct-solve rounding level)
PORT_POWER_FLOOR = 1e-12        # linear |b|^2 [W at 1 W] below which a nonlinear phase is undefined (NaN)


@dataclass(frozen=True)
class Channel3D:
    """A resolved nlfd channel on tetrahedra: every Cartesian component (the table's Channel.components is tied to
    the 2D ez / hz split)."""
    name: str
    omega: float
    coefficients: tuple
    rank: int
    components: tuple = (0, 1, 2)


def channel_names(process, second) -> tuple:
    """Channel names of a process in declaration order (pump, the second input when given, the generated channel)."""
    names = [PUMP_CHANNEL] + ([SECOND_CHANNEL] if second else [])
    if process in GENERATED_CHANNELS:
        names.append(GENERATED_CHANNELS[process][0])
    return tuple(names)


def mixing_channels(process, pump_wavelength, second_wavelength=None) -> tuple:
    """(Channel3D tuple, input names) of a process at the pump wavelength [m] (nlfd.mixing.resolve_channels: ValueError
    for a frequency <= 0, e.g. DFG with the second input above the pump, or two channels at one frequency)."""
    if process not in MIXING_PROCESSES:
        raise ValueError(f"nonlinear mixing: process must be one of {', '.join(MIXING_PROCESSES)}, got {process!r}")
    specs = [ChannelSpec(PUMP_CHANNEL, wavelength=float(pump_wavelength))]
    if second_wavelength is not None:
        specs.append(ChannelSpec(SECOND_CHANNEL, wavelength=float(second_wavelength)))
    if process in GENERATED_CHANNELS:
        name, combination = GENERATED_CHANNELS[process]
        specs.append(ChannelSpec(name, combination=combination))
    channels, inputs = resolve_channels(specs)
    return tuple(Channel3D(channel.name, channel.omega, channel.coefficients, channel.rank)
                 for channel in channels), inputs


def media_tensors(media) -> list:
    """nlfd.mixing.MediumTensor of every fem_nonlinear3d.NonlinearMedium3D (tensor and process scales)."""
    return [MediumTensor.from_tensor(medium.label, medium.order, medium.tensor, medium.process_scales)
            for medium in media]


def inexact_terms(table) -> list:
    """Labels of the terms landing on their channel by frequency only (another wave vector under an envelope)."""
    return [f'{term.process} {source_text(table.channels, term.sources)} -> {table.channels[term.target].name}'
            for term in table.terms if not term.exact]


def _outer(factors) -> np.ndarray:
    """(count, 3^n) products f1_j1 f2_j2 .. of (count, 3) slot values."""
    product = factors[0]
    for factor in factors[1:]:
        product = (product[:, :, None] * factor[:, None, :]).reshape(product.shape[0], -1)
    return product


class _Slots:
    """Slot values of one chunk: the fields (count, 3) per channel and their conjugates, made once per chunk."""

    def __init__(self, values):
        self.values = values
        self._conjugates = {}

    def get(self, index, conjugate):
        if not conjugate:
            return self.values[index]
        if index not in self._conjugates:
            self._conjugates[index] = np.conj(self.values[index])
        return self._conjugates[index]


def mixing_moments(fem, fields, terms, media, tangent=None) -> np.ndarray:
    """(n_dofs,) complex128 int W_i . P dV [C m] of the polarisation of mixing terms (nlfd.mixing.MixingTerm, any
    targets: the caller passes one target's) from full-numbering coefficients fields {channel index: (n_dofs,)}, media
    {name: (NonlinearMedium3D, its non-PEC elements)}; P = eps0 sum factor chi : E_s1 .. E_sn (conjugated slots
    conj(E)). tangent {channel index: (n_dofs,)}: the directional derivative d/dt P(E + t V) at real t = 0 instead
    (product rule, a conjugated slot takes conj V). Per chunk: the slot fields once, the products of every term summed,
    one GEMM with chi (3^n, 3), pulled back (module header "Quadrature")."""
    dofs = fem.dofs
    moments = np.zeros(dofs.n_dofs, dtype=np.complex128)
    grouped = {}
    for term in terms:
        grouped.setdefault(term.medium, []).append(term)
    for name, medium_terms in grouped.items():
        medium, elements = media[name]
        if any(term.order != medium.order for term in medium_terms):
            raise ValueError(f"nonlinear medium '{name}': a mixing term of another order than chi{medium.order}")
        indices = sorted({index for term in medium_terms for index, _ in term.sources})
        matrix = medium.tensor.reshape(3, -1).T                         # (3^n, 3): row (j1..jn), column k
        for chunk in medium_chunks(fem, medium, elements):
            count = len(chunk.elements) * chunk.n_points
            values = _Slots({index: chunk.field(dofs, fields[index]).reshape(count, 3) for index in indices})
            slopes = None if tangent is None else _Slots(
                {index: chunk.field(dofs, tangent[index]).reshape(count, 3) for index in indices})
            products = np.zeros((count, 3 ** medium.order), dtype=np.complex128)
            for term in medium_terms:
                if slopes is None:
                    products += term.factor * _outer([values.get(index, conjugate)
                                                      for index, conjugate in term.sources])
                    continue
                for slot in range(len(term.sources)):
                    products += term.factor * _outer([(slopes if position == slot else values).get(index, conjugate)
                                                      for position, (index, conjugate) in enumerate(term.sources)])
            polarization = (products @ matrix).reshape(len(chunk.elements), chunk.n_points, 3)
            del products
            chunk.add_moments(moments, dofs, polarization, EPS0)
    return moments


class CoefficientStore3D:
    """The fields every nonlinear source reads (nlfd.iteration store protocol): one flat host complex128 vector of the
    channels' free-dof blocks (blocks[index]), versions bumped by capture / write / clear (the sources' cache keys);
    full(index) expands a block to the full numbering through its DrivenChannel3D."""

    xp = np

    def __init__(self, channels):
        self.channels = tuple(channels)   # DrivenChannel3D per channel index
        offsets = np.concatenate(([0], np.cumsum([channel.unknowns for channel in self.channels]))).astype(int)
        self.blocks = tuple(slice(int(start), int(stop)) for start, stop in zip(offsets[:-1], offsets[1:]))
        self.size = int(offsets[-1])
        self.versions = [0] * len(self.channels)
        self.values = None

    def vector(self) -> np.ndarray:
        if self.values is None:
            self.values = np.zeros(self.size, dtype=np.complex128)
        return self.values

    def read(self, index, physics, vector) -> None:
        """Copy channel `index`'s last solve (MixingChannel3D.solution) into its block of a store-layout vector."""
        vector[self.blocks[index]] = physics.solution

    def capture(self, index, physics) -> None:
        self.read(index, physics, self.vector())
        self.versions[index] += 1

    def write(self, values) -> None:
        np.copyto(self.vector(), values)
        self.versions = [version + 1 for version in self.versions]

    def clear(self) -> None:
        """Zero every stored field (a cold start) and bump every version."""
        self.vector().fill(0)
        self.versions = [version + 1 for version in self.versions]

    def key(self, indices) -> tuple:
        return tuple(self.versions[index] for index in indices)

    def full(self, index, vector=None) -> np.ndarray:
        """(n_dofs,) complex128 full-numbering coefficients of channel `index` in the store (or a store-layout vector)."""
        vector = self.vector() if vector is None else vector
        return self.channels[index].expand_vector(vector[self.blocks[index]])


class LoadSource3D:
    """A linear input load: amplitude x the restricted excitation load (n_free,) of 1 W incident (amplitude = sqrt of
    the input power [W])."""

    def __init__(self, label, free_load, amplitude):
        self.label = str(label)
        self.free_load = free_load
        self.amplitude = float(amplitude)

    def add_to_rhs(self, rhs, physics, system) -> None:
        rhs += self.amplitude * self.free_load


class MixingSource3D:
    """The nonlinear load of one target channel: omega^2 mu0 int W . P dV restricted to its free dofs, P of the target's
    mixing terms from the stored fields (cached per store versions of the source channels)."""

    def __init__(self, fem, target, terms, store, media):
        self.fem = fem
        self.target = int(target)
        self.terms = tuple(terms)
        self.store = store
        self.media = media
        self.omega = float(store.channels[self.target].omega)
        self.indices = tuple(sorted({index for term in self.terms for index, _ in term.sources}))
        self._cached = None   # (store key, full moments)

    def moments(self) -> np.ndarray:
        """(n_dofs,) int W . P dV of the stored fields (cached until a source channel's version changes)."""
        key = self.store.key(self.indices)
        if self._cached is None or self._cached[0] != key:
            self._cached = None
            fields = {index: self.store.full(index) for index in self.indices}
            moments = mixing_moments(self.fem, fields, self.terms, self.media)
            if not np.all(np.isfinite(moments)):
                raise RuntimeError(f'nonlinear mixing: non-finite polarisation of the channel at omega '
                                   f'{self.omega:.6g} rad/s (the fields diverged)')
            self._cached = (key, moments)
        return self._cached[1]

    def add_to_rhs(self, rhs, physics, system) -> None:
        rhs += physics.channel.restrict(self.omega ** 2 * MU0 * self.moments())


class TangentSource3D:
    """The free right-hand side of one Jacobian-vector product's channel solve (omega^2 mu0 int W . dP dV, restricted)."""

    def __init__(self, free_rhs):
        self.free_rhs = free_rhs

    def add_to_rhs(self, rhs, physics, system) -> None:
        rhs += self.free_rhs


class MixingLinearization3D:
    """Jacobian pieces of the Newton-Krylov solve at the stored x (nlfd.iteration linearisation protocol): per target
    channel the derivative of its polarisation load along a store-layout tangent (TangentSource3D)."""

    def __init__(self, fem, sources, store, media):
        self.fem = fem
        self.sources = dict(sources)   # target index -> MixingSource3D
        self.store = store
        self.media = media
        self._key = None
        self._fields = None

    def tangent_context(self, tangent) -> tuple:
        """(full fields at x (cached per store versions), full tangent fields) of one product."""
        indices = range(len(self.store.channels))
        key = tuple(self.store.versions)
        if key != self._key:
            self._fields = None
            self._fields = {index: self.store.full(index) for index in indices}
            self._key = key
        return self._fields, {index: self.store.full(index, tangent) for index in indices}

    def source(self, target, context):
        """TangentSource3D of channel `target`, None without a nonlinear load."""
        source = self.sources.get(target)
        if source is None:
            return None
        fields, tangents = context
        moments = mixing_moments(self.fem, fields, source.terms, self.media, tangent=tangents)
        return TangentSource3D(self.store.channels[target].restrict(source.omega ** 2 * MU0 * moments))


class MixingChannel3D:
    """One channel of the coupled solve (nlfd.iteration channel protocol): _solve back-substitutes the sum of its
    sources' right-hand sides on its DrivenChannel3D factor (residual-checked at rtol); solution = the free solution."""

    def __init__(self, index, name, channel, sources, rtol):
        self.index, self.name = int(index), str(name)
        self.channel = channel
        self.omega = float(channel.omega)
        self.sources = list(sources)
        self.rtol = float(rtol)
        self.solution = None
        self.solves = 0

    def _solve(self, record_monitors=False) -> None:
        rhs = np.zeros(self.channel.unknowns, dtype=np.complex128)
        for source in self.sources:
            source.add_to_rhs(rhs, self, None)
        self.solution = self.channel.solve_free(rhs[:, None], self.rtol)[:, 0]
        self.solves += 1

    def record_monitors(self) -> None:
        return None


class NonlinearMixing3D(PerSolveRecords):
    """One nonlinear_mixing feature (module header): process (MIXING_PROCESSES), pump = the pump solve's excitation
    column (None: the first excitation), pump_power [W] or power_sweep (pump powers in solve order: natural
    continuation), second_pump (an excitation label of the twin terms) at second_wavelength [m] with second_power [W]
    (SFG / DFG required, Kerr optional = XPM probe, SHG / THG refused), method 'picard' | 'newton', tolerance,
    max_iterations, anderson_depth, relaxation, show (a channel name or None). records: pump omega [rad/s] -> {'powers',
    'points' (one per power), 'channels', 'terms'}; twins: channel name -> its boundary terms (non-pump channels)."""
    record_names = ('records',)

    def __init__(self, label, process, pump=None, pump_power=1.0, second_pump=None, second_wavelength=None,
                 second_power=1.0, power_sweep=(), method='picard', tolerance=1e-8, max_iterations=50,
                 anderson_depth=5, relaxation=1.0, show=None):
        self.label = str(label)
        if process not in MIXING_PROCESSES:
            raise ValueError(f"nonlinear mixing '{label}': process must be one of {', '.join(MIXING_PROCESSES)}, got "
                             f'{process!r}')
        self.process = process
        if pump is not None and (not isinstance(pump, str) or not pump):
            raise ValueError(f"nonlinear mixing '{label}': pump must be an excitation label or None, got {pump!r}")
        self.pump = pump
        need = SECOND_INPUT[process]
        if need == 'required' and second_pump is None:
            raise ValueError(f"nonlinear mixing '{label}': {process} needs a second input (second_pump)")
        if need == 'refused' and second_pump is not None:
            raise ValueError(f"nonlinear mixing '{label}': {process} has one input; remove second_pump")
        if second_pump is not None:
            if not isinstance(second_pump, str) or not second_pump:
                raise ValueError(f"nonlinear mixing '{label}': second_pump must be an excitation label, got "
                                 f'{second_pump!r}')
            if second_wavelength is None or not (math.isfinite(second_wavelength) and second_wavelength > 0.0):
                raise ValueError(f"nonlinear mixing '{label}': second_wavelength must be finite and > 0 [m], got "
                                 f'{second_wavelength!r}')
        self.second_pump = second_pump
        self.second_wavelength = None if second_pump is None else float(second_wavelength)
        powers = tuple(float(value) for value in power_sweep) or (float(pump_power),)
        for value in powers + (float(second_power),):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"nonlinear mixing '{label}': input powers must be finite and > 0 [W], got {value!r}")
        self.powers = powers
        self.swept = bool(tuple(power_sweep))
        self.second_power = float(second_power)
        self.settings = PumpDepletedSettings(tolerance=float(tolerance), max_iterations=int(max_iterations),
                                             relaxation=float(relaxation), anderson_depth=int(anderson_depth),
                                             continuation_steps=1, iteration_method=method)
        names = channel_names(process, second_pump is not None)
        if show is not None and show not in names:
            raise ValueError(f"nonlinear mixing '{label}': show must be one of the channels {', '.join(names)}, got "
                             f'{show!r}')
        self.show = show
        self.twins = {}      # channel name -> [DrivenBoundaryTerm3D] (made once: wave ports track their modes)
        self.records = {}
        self.last_info = None
        self.counters = {'sweeps': 0, 'channel_solves': 0, 'jacobian_products': 0, 'factorizations': 0}

    def clear(self):
        super().clear()
        self.twins = {}   # new ones: their wave ports rank their modes again

    @property
    def channel_names(self) -> tuple:
        return channel_names(self.process, self.second_pump is not None)

    # ---- one pump wavelength ----
    def solve(self, fem, solve, pump_channel, media, after_sweep=None) -> tuple:
        """(record, shown) of every power at the pump solve's omega (module header): solve = its DrivenSolve3D,
        pump_channel = its DrivenChannel3D (factored, kept by solve_driven(keep_channel=True)), media = the
        NonlinearMedium3D list, after_sweep(step, sweep, residual) per sweep / Newton step (iteration log). shown =
        (full coefficients, omega, wave vector) of the shown channel at the last power, None without show. Every
        further channel's factor stays in its slot ('mixing', label, channel)."""
        if pump_channel is None or pump_channel.factor is None:
            raise RuntimeError(f"nonlinear mixing '{self.label}': the pump solve kept no factored channel "
                               '(solve_driven(keep_channel=True), no reduced sweep)')
        omega_pump = float(solve.omega)
        channels, inputs = mixing_channels(self.process, 2.0 * math.pi * C0 / omega_pump, self.second_wavelength)
        table = build_mixing_table(channels, media_tensors(media))
        if not table.terms:
            raise ValueError(f"nonlinear mixing '{self.label}': no mixing term of the media couples the channels "
                             f"{', '.join(channel.name for channel in channels)} (zero tensor components, or no "
                             f'chi{MIXING_ORDERS[self.process]} medium)')
        targets = {}
        for term in table.terms:
            targets.setdefault(term.target, []).append(term)
        for index, channel in enumerate(channels):
            if channel.name not in inputs and index not in targets:
                raise ValueError(f"nonlinear mixing '{self.label}': no mixing term generates channel {channel.name}")
        enveloped = pump_channel.wave_vector is not None
        if enveloped and inexact_terms(table):
            raise ValueError(f"nonlinear mixing '{self.label}': under the beam envelope the terms "
                             f"{inexact_terms(table)} land on their channel by frequency only (another wave vector): "
                             'not built; solve the full field or choose wavelengths whose combination is exact')
        pec = fem.pec_elements()
        by_name = {medium.label: (medium, medium_elements(fem, medium, pec)) for medium in media}
        used = sorted({term.medium for term in table.terms})
        if not any(by_name[name][1].size for name in used):
            raise ValueError(f"nonlinear mixing '{self.label}': the media {used} have no element outside perfect "
                             'conductors')
        # the channels: the pump's from its solve, the others prepared and factored on their twin terms
        pump_index = [channel.name for channel in channels].index(PUMP_CHANNEL)
        prepared = [None] * len(channels)
        prepared[pump_index] = pump_channel
        input_vectors = {PUMP_CHANNEL: pump_channel.wave_vector}
        order_prepare = sorted(range(len(channels)), key=lambda index: (channels[index].name not in inputs, index))
        for index in order_prepare:
            channel = channels[index]
            if index == pump_index:
                continue
            twins = self.twins.get(channel.name)
            if twins is None:
                twins = self.twins[channel.name] = [term.harmonic_twin() for term in fem.boundary_terms]
            slot = ('mixing', self.label, channel.name)
            if channel.name in inputs:
                prepared[index] = fem.prepare_mixing_channel(channel.omega, twins, FROM_FEM, slot, excite=True)
                input_vectors[channel.name] = prepared[index].wave_vector
            else:
                wave_vector = None
                if enveloped:
                    wave_vector = sum(float(count) * np.asarray(input_vectors[name], dtype=np.float64)
                                      for count, name in zip(channel.coefficients, inputs))
                prepared[index] = fem.prepare_mixing_channel(channel.omega, twins, wave_vector, slot, excite=False)
            self.counters['factorizations'] += 1
        shared = _shared_terms(prepared)
        try:
            return self._solve_powers(fem, solve, channels, inputs, table, targets, prepared, by_name, shared,
                                      pump_index, after_sweep)
        finally:
            _ready(fem, prepared[pump_index], shared)   # leave the shared terms at the pump omega

    def _input_column(self, channel, label, name) -> int:
        """Column of an excitation label among a channel's excitation columns (None label: the first excitation)."""
        excitations = [column for column, owner in enumerate(channel.owners) if owner is not None]
        if not excitations:
            raise ValueError(f"nonlinear mixing '{self.label}': the {name} needs a port excitation (wave_port or "
                             'lumped_port): a volume source carries no defined input power')
        if label is None:
            return excitations[0]
        columns = [column for column in excitations if channel.labels[column] == label]
        if not columns:
            raise ValueError(f"nonlinear mixing '{self.label}': {name} '{label}' is not one of the excitation columns "
                             f"{[channel.labels[column] for column in excitations]}")
        return columns[0]

    def _solve_powers(self, fem, solve, channels, inputs, table, targets, prepared, media, shared, pump_index,
                      after_sweep):
        store = CoefficientStore3D(prepared)
        rtol = min(DIRECT_RESIDUAL_RTOL, max(self.settings.tolerance, MIXING_RESIDUAL_FLOOR))
        loads, physics, driven = {}, [], {}   # driven: channel index -> (term index, excitation) of its input
        for index, channel in enumerate(channels):
            sources = []
            if channel.name in inputs:
                label, name = ((self.pump, 'pump') if channel.name == PUMP_CHANNEL
                               else (self.second_pump, 'second_pump'))
                column = self._input_column(prepared[index], label, name)
                amplitude = math.sqrt(self.powers[0] if channel.name == PUMP_CHANNEL else self.second_power)
                loads[index] = LoadSource3D(channel.name, prepared[index].restrict(prepared[index].loads[column]),
                                            amplitude)
                driven[index] = (prepared[index].owners[column], column)
                sources.append(loads[index])
            if index in targets:
                sources.append(MixingSource3D(fem, index, targets[index], store, media))
            physics.append(MixingChannel3D(index, channel.name, prepared[index], sources, rtol))
        mixing_sources = {index: source for index, item in enumerate(physics) for source in item.sources
                          if isinstance(source, MixingSource3D)}
        linearization = MixingLinearization3D(fem, mixing_sources, store, media)
        # linear outgoing waves per input at 1 W (the nonlinear phase reference)
        linear = {}
        for index, (owner, column) in driven.items():
            if index == pump_index:
                solution = solve.solutions[:, column]
            else:
                solution = prepared[index].expand_vector(prepared[index].solve_free(
                    prepared[index].restrict(prepared[index].loads[column])[:, None], rtol)[:, 0])
            _ready(fem, prepared[index], shared)
            linear[index] = _port_amplitudes(prepared[index], solution, owner, 1.0)
        order = solve_order(channels)
        points = []
        store.clear()
        for number, power in enumerate(self.powers):
            loads[pump_index].amplitude = math.sqrt(power)
            record, restarted = self._iterate(physics, channels, order, store, linearization, after_sweep, number,
                                              model_check_of(fem))
            points.append(self._point(fem, channels, inputs, prepared, store, physics, driven, loads, linear, shared,
                                      power, record, restarted))
        names = [channel.name for channel in channels]
        result = {'powers': self.powers, 'points': points, 'terms': tuple(describe_mixing(table)),
                  'channels': {channel.name: {'omega': channel.omega, 'wavelength': 2.0 * math.pi * C0 / channel.omega,
                                              'wave_vector': None if prepared[index].wave_vector is None else
                                              tuple(float(value) for value in prepared[index].wave_vector)}
                               for index, channel in enumerate(channels)}}
        self.records[float(solve.omega)] = result
        self.last_info = {'channels': len(channels), 'unknowns': [item.unknowns for item in prepared],
                          'method': self.settings.iteration_method,
                          'sweeps': sum(point['sweeps'] for point in points),
                          'channel_solves': sum(point['channel_solves'] for point in points),
                          'jacobian_products': sum(point['jacobian_products'] for point in points),
                          'warnings': tuple(text for item in prepared for text in getattr(item, 'warnings', ())),
                          'term_warnings': tuple(f'{channel.name}: {term.label}: {text}'
                                                 for index, channel in enumerate(channels) if index != pump_index
                                                 for term in prepared[index].terms if id(term) not in shared
                                                 for text in term.take_warnings())}
        shown = None
        if self.show is not None:
            index = names.index(self.show)
            shown = (store.full(index), channels[index].omega, prepared[index].wave_vector)
        return result, shown

    def _iterate(self, physics, channels, order, store, linearization, after_sweep, number, model_check) -> tuple:
        """(CascadeRecord, restarted) of one power: warm-started from the store, one cold restart (store cleared) for a
        later power point that does not converge or diverges, then RuntimeError (diverged, or model_check does not
        override a finite unconverged one)."""
        attempts = (False, True) if number > 0 else (False,)
        failure = None
        for restarted in attempts:
            if restarted:
                store.clear()
            try:
                if self.settings.iteration_method == 'newton':
                    record = solve_newton_krylov(physics, channels, order, store, linearization, self.settings,
                                                 (MixingSource3D, TangentSource3D), after_sweep=after_sweep)
                else:
                    record = solve_pump_depleted(physics, channels, order, store, {}, self.settings,
                                                 (MixingSource3D, TangentSource3D), after_sweep=after_sweep)
            except RuntimeError as exc:   # non-finite fields (diverged) or a failed channel solve
                record, failure = None, str(exc)
                continue
            self.counters['sweeps'] += record.sweeps
            self.counters['channel_solves'] += record.channel_solves
            self.counters['jacobian_products'] += record.gmres_iterations
            if record.converged:
                return record, restarted
            failure = (f'{record.method} stopped after {record.sweeps} sweeps at a relative change '
                       f'{record.residual:.3g} > tolerance {record.tolerance:g} ({record.stop_reason})')
        text = (f"nonlinear mixing '{self.label}' at pump power {self.powers[number]:.6g} W: {failure}"
                f"{' (also after a cold restart)' if number > 0 else ''}; try method 'newton', relaxation < 1, a finer "
                'power_sweep (natural continuation) or more max_iterations')
        if record is None or not math.isfinite(record.residual):
            raise RuntimeError(text)
        try:   # the store holds the last iterate
            model_check.refuse(text, 'the powers and phases of this point are those of the last iterate: the channels '
                               'do not fit each other, so energy balance and conversion are off by about that change '
                               'or more')
        except ValueError as exc:
            raise RuntimeError(str(exc)) from None
        return record, restarted

    def _point(self, fem, channels, inputs, prepared, store, physics, driven, loads, linear, shared, power, record,
               restarted) -> dict:
        """Outputs of one converged power (module header): port powers per channel, exchanged powers, the nonlinear
        absorbed power, the nonlinear phases of the inputs, the term results per channel (n_eff, propagating, ...),
        iteration counts."""
        exchanged, port_powers, phases, term_results = {}, {}, {}, {}
        for index, channel in enumerate(channels):
            field = store.full(index)
            source = next((item for item in physics[index].sources if isinstance(item, MixingSource3D)), None)
            delivered = 0.0
            if source is not None:
                delivered = 0.5 * channel.omega * float(np.imag(np.vdot(field, source.moments())))
            exchanged[channel.name] = delivered
            _ready(fem, prepared[index], shared)
            owner, amplitude = None, 1.0
            if index in driven:
                owner, amplitude = driven[index][0], loads[index].amplitude
            amplitudes = _port_amplitudes(prepared[index], field, owner, amplitude)
            results = term_results[channel.name] = {term.label: dict(term.result(channel.omega))
                                                    for term in prepared[index].terms}
            port_powers[channel.name] = {label: np.abs(values) ** 2 * _propagating(results[label], values.shape)
                                         for label, values in amplitudes.items()}
            if index in linear:
                phases[channel.name] = {
                    label: np.where((np.abs(linear[index][label]) ** 2 > PORT_POWER_FLOOR)
                                    & (_propagating(results[label], values.shape) > 0.0),
                                    np.angle(values / amplitude * np.conj(linear[index][label])), np.nan)
                    for label, values in amplitudes.items()}
        return {'power': float(power), 'second_power': self.second_power if self.second_pump is not None else None,
                'port_powers': port_powers, 'exchanged_power': exchanged,
                'nonlinear_absorbed_power': -float(sum(exchanged.values())), 'nonlinear_phase': phases,
                'term_results': term_results,
                'sweeps': int(record.sweeps), 'converged': bool(record.converged), 'residual': float(record.residual),
                'channel_solves': int(record.channel_solves), 'jacobian_products': int(record.gmres_iterations),
                'backtracks': int(record.backtracks), 'restarted': bool(restarted)}


def _shared_terms(prepared) -> set:
    """ids of the boundary terms appearing in more than one channel (harmonic_twin() is self)."""
    counts = {}
    for channel in prepared:
        for term in {id(term): term for term in channel.terms}.values():
            counts[id(term)] = counts.get(id(term), 0) + 1
    return {key for key, count in counts.items() if count > 1}


def _ready(fem, channel, shared) -> None:
    """Prepare the shared terms of a channel at its omega again (module header "Shared terms")."""
    for term in channel.terms:
        if id(term) in shared:
            term.prepare(fem, channel.omega)


def _port_amplitudes(channel, solution, owner, amplitude) -> dict:
    """{term label: (n_excitations,) outgoing b [sqrt W]} of a full solution; owner (term index, excitation) of the
    input driven in it at `amplitude` sqrt(W) (read on solution / amplitude: wave_amplitudes subtracts a unit incident
    wave), None for an undriven channel."""
    result = {}
    for index, term in enumerate(channel.terms):
        if int(term.n_excitations) == 0:
            continue
        if owner is not None and owner[0] == index:
            result[term.label] = channel.amplitudes(index, solution / amplitude, owner[1]) * amplitude
        else:
            result[term.label] = channel.amplitudes(index, solution, None)
    return result


def _propagating(result, shape) -> np.ndarray:
    """1 / 0 per mode of a term result's 'propagating' (wave ports), ones for other terms."""
    propagating = result.get('propagating')
    if propagating is None:
        return np.ones(shape)
    return (np.asarray(propagating, dtype=np.float64) > 0.0).astype(np.float64)
