"""Elastic waveguide port of solid_mechanics_3d on tetrahedra (feature waveguide_port, frequency_response study): the
port plane behind which the guide runs into the face's elastic PML, its SAFE cross-section modes per frequency
(safe_modes3d), the launch loads of unit incident power per excited mode and the incident / outgoing amplitudes by
discrete reciprocity (WaveguidePort3D, a driven_terms3d.ElasticBoundaryTerm3D); mode table rows. Host numpy / scipy."""
# Geometry: the port sits on an outer face F with pml_F on; its plane is normal to F's axis d at the window edge moved
# `inset` [m] into the window (0: the PML interface), the device (the model) on the window side: side +1 for *_lo
# faces (device at larger s), -1 for *_hi. The cross-section is every solid window face on the plane
# (safe_modes3d.section_faces: no element cut, no transverse PML, the same solid behind the plane so the guide
# continues unchanged into the PML). Plane dofs must be free (no support or clamp on the plane).
# Modes: SAFE pairs (U_+, U_-) of the section at each frequency, R(U_+, U_-) = 4 j / omega, defined w.r.t. +s for
# both port orientations (the same phase rule on both ports, so a uniform guide between two ports gives S21 =
# e^{-j k L}). Channels: the n_modes propagating modes, ranked at the first frequency, then tracked: every later
# frequency assigns its propagating modes to the previous channels by the largest |U_prev^H M U| (Hungarian), negates a
# matched pair whose overlap has a negative real part (sign continuity) and warns below TRACK_MIN_OVERLAP. Fewer
# propagating modes than n_modes at a frequency: ValueError (lower n_modes or start the sweep above the cutoff); more:
# a warning (S misses their power: raise n_modes). Evanescent modes are listed (n_evanescent) but are no channels.
# Incident direction: *_lo ports (device on +s): incident U_+, outgoing U_-; *_hi ports: incident U_-, outgoing U_+.
# Amplitudes: device-side traction T = -side (K_slab + j L_slab - omega^2 M_slab) u at the plane rows (the slab: device-
# side solid window elements touching a plane node, unstretched), U = u at the plane rows; with R(field, w) = U^T T_w -
# U_w^T T: a_n = R(field, out_n) / R(in_n, out_n), b_n = R(field, in_n) / R(out_n, in_n) (bi-orthogonality: exact for
# the SAFE pairs, up to the 3D discretisation's departure from the semi-discrete guide). reference_shift d [m] (> 0
# into the model): a e^{-j k d}, b e^{+j k d} (S_ij x e^{j k_i d_i + j k_j d_j}; complex k amplify lossy modes).
# Launch: a nodal force f on the plane rows jumps the traction by -f and launches c_m = U_out,m^T f / R(U_+m, U_-m) of
# mode m into the device (and the partner wave into the PML). Per excited channel e: the f with c_m = delta_me over
# all N outgoing SAFE modes (the propagating ones beyond n_modes and every evanescent one get 0), f = C^-1 r with C
# rows U_out,m^T (SectionModes bases, the kept pairs' normalised vectors in their slots). A launch exciting evanescent
# modes would leave a near field on the launch plane that the amplitudes read through the 3D-vs-SAFE mismatch (first
# order in it, worst for the fast-decaying modes); this one leaves it second order. Condition: the 1-norm estimate of
# C with unit rows <= LAUNCH_CONDITION. S = B A_e^-1 removes what the PML returns (driven_terms3d).
# Losses: the section uses C (1 + j eta) of its owners; frequency-dependent (viscoelastic) moduli at the port are
# refused. Mixed formulation, piezoelectric, prestress (stress_stiffening / geometric_nonlinearity) and periodic axes:
# refused by the solver (add_boundary_term) and validation.
import math
from dataclasses import replace

import numpy as np

from .driven_terms3d import SINGULAR_CONDITION, ElasticBoundaryTerm3D
from .safe_modes3d import BIORTHOGONALITY_WARNING, SectionOperators, section_faces

PORT_FACES = ('x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi')
TRACK_MIN_OVERLAP = 0.5     # normalised |U_prev^H M U| below which tracking warns (a mode crossing or a new shape)
LAUNCH_CONDITION = 1e10     # cond_1 of the outgoing modal matrix (unit rows) above which the port refuses
MAX_WARNINGS = 20           # kept per port (WaveguidePort3D.warnings)
MODE_TABLE_COLUMNS = ('frequency', 'port', 'mode', 'kind', 'channel', 'k_re', 'k_im', 'phase_velocity',
                      'energy_velocity', 'power')
MODE_TABLE_UNITS = ('Hz', '', '1', '', '1', '1/m', '1/m', 'm/s', 'm/s', 'W')


class _PortGeometry:
    """The cached plane of one assembly: SectionOperators, plane rows and the slab's traction rows (complex K + j L at
    the plane rows, real M at the plane rows)."""

    def __init__(self, port, inputs):
        import scipy.sparse
        from ...fem.assembly3d import assemble_lagrange_mass_3d
        from ...fem.elasticity3d import assemble_elastic_stiffness_groups_3d, component_identity_csr
        mesh, dofs = inputs.mesh, inputs.dofs
        face = port.face
        if inputs.pml is None or face not in inputs.pml.faces:
            raise ValueError(f"waveguide port '{port.label}': pml_{face} must be on (the PML behind the port absorbs "
                             'the backward launched wave and the outgoing one)')
        axis = 'xyz'.index(face[0])
        window = tuple(float(value) for value in mesh.window)
        length = window[3 + axis] - window[axis]
        if not (0.0 <= port.inset < length):
            raise ValueError(f"waveguide port '{port.label}': inset {port.inset!r} m must lie in [0, {length:.6g}) m "
                             'along the port axis')
        side = 1 if face.endswith('_lo') else -1
        position = window[axis] + port.inset if side > 0 else window[3 + axis] - port.inset
        section = section_faces(mesh, axis, position, side, inputs.solid, inputs.window, inputs.model_check)
        if inputs.frequency_dependent is not None:
            touched = np.asarray(inputs.frequency_dependent, dtype=bool)[np.union1d(section.slab,
                                                                                     section.faces.elements)]
            if touched.any():
                raise ValueError(f"waveguide port '{port.label}': frequency-dependent (viscoelastic) moduli at the "
                                 'port plane are not supported by its SAFE modes; keep them away from the port')
        self.section = section
        self.operators = SectionOperators(dofs, section, inputs.stiffness, inputs.loss_factor, inputs.density)
        rows = self.operators.rows
        held = ~np.asarray(inputs.free, dtype=bool)[rows]
        if held.any():
            raise ValueError(f"waveguide port '{port.label}': {int(held.sum())} plane displacements are held (a "
                             'support or the PML clamp on the port plane); the port needs them free')
        groups = np.full(mesh.n_elements, -1, dtype=np.int64)
        groups[section.slab] = 0
        eta = np.asarray(inputs.loss_factor, dtype=np.float64)
        stiffness = np.asarray(inputs.stiffness, dtype=np.float64)
        # booked (definition_ports3d): the slab's K and eta K CSRs (CsrAccumulator: never kept_pattern), then rows only
        real, loss = assemble_elastic_stiffness_groups_3d(dofs, [stiffness, eta[:, None, None] * stiffness], groups,
                                                          1)[0]
        operator = (real + 1j * loss).tocsr() if eta[section.slab].any() else real.tocsr()
        mass = component_identity_csr(assemble_lagrange_mass_3d(dofs, np.asarray(inputs.density, dtype=np.float64),
                                                                elements=section.slab))
        self.stiffness_rows = scipy.sparse.csr_matrix(operator[rows])
        self.mass_rows = scipy.sparse.csr_matrix(mass[rows])
        self.rows = rows
        self.n_full = 3 * int(dofs.n_dofs)


class WaveguidePort3D(ElasticBoundaryTerm3D):
    """Elastic waveguide port (module header) on outer face `face` with its plane `inset` [m] into the window: n_modes
    propagating channels, excited ones (excite False: none; excited_modes 1-based channel numbers, None = all),
    n_evanescent evanescent modes listed in the mode table, reference_shift [m] (> 0 into the model)."""

    def __init__(self, label, face, inset=0.0, n_modes=1, n_evanescent=0, excite=True, excited_modes=None,
                 reference_shift=0.0):
        if face not in PORT_FACES:
            raise ValueError(f"waveguide port '{label}': face must be one of {', '.join(PORT_FACES)}, got {face!r}")
        if isinstance(n_modes, bool) or int(n_modes) != n_modes or n_modes < 1:
            raise ValueError(f"waveguide port '{label}': n_modes must be an integer >= 1, got {n_modes!r}")
        if isinstance(n_evanescent, bool) or int(n_evanescent) != n_evanescent or n_evanescent < 0:
            raise ValueError(f"waveguide port '{label}': n_evanescent must be an integer >= 0, got {n_evanescent!r}")
        for name, value in (('inset', inset), ('reference_shift', reference_shift)):
            if not math.isfinite(float(value)):
                raise ValueError(f"waveguide port '{label}': {name} must be finite [m], got {value!r}")
        self.label = str(label)
        self.face = face
        self.inset = float(inset)
        self.n_modes = int(n_modes)
        self.n_evanescent = int(n_evanescent)
        self.reference_shift = float(reference_shift)
        if not excite:
            excited = ()
        elif excited_modes is None:
            excited = tuple(range(self.n_modes))
        else:
            excited = tuple(int(mode) - 1 for mode in excited_modes)
            if (not excited or len(set(excited)) != len(excited)
                    or any(mode < 0 or mode >= self.n_modes for mode in excited)):
                raise ValueError(f"waveguide port '{label}': excited_modes must be distinct channel numbers 1.."
                                 f'{self.n_modes}, got {excited_modes!r}')
            excited = tuple(sorted(excited))
        self._excited = excited
        self.warnings = []            # every warning of the run (newest last, at most MAX_WARNINGS)
        self._pending = []            # since the last take_warnings
        self._geometry = None         # (inputs.key, _PortGeometry)
        self.reset()

    # ---- contract ----
    @property
    def n_channels(self) -> int:
        return self.n_modes

    def channel_labels(self) -> tuple:
        return tuple(f'{self.label}:{mode + 1}' for mode in range(self.n_modes))

    def excited_channels(self) -> tuple:
        return self._excited

    def reset(self) -> None:
        self._omega = None
        self._modes = None           # safe_modes3d.SectionModes of the prepared omega (channels first, tracked order)
        self._previous = None        # forward U of the channels at the last prepared frequency (tracking)
        self._launch = None          # (N, n_excitations) complex plane forces of the prepared omega
        self.warnings = []
        self._pending = []

    def _warn(self, text) -> None:
        self.warnings.append(text)
        del self.warnings[:-MAX_WARNINGS]
        if len(self._pending) < MAX_WARNINGS:
            self._pending.append(text)

    def take_warnings(self) -> list:
        texts, self._pending = self._pending, []
        return texts

    def prepare(self, inputs, omega) -> None:
        if self._geometry is None or any(old is not new for old, new in zip(self._geometry[0], inputs.key)):
            self._geometry = (inputs.key, _PortGeometry(self, inputs))
            self._previous = None   # a new mesh / solid: tracking restarts
        operators = self._geometry[1].operators
        modes = operators.modes(omega, self.n_evanescent)
        frequency = omega / (2.0 * math.pi)
        count = modes.n_propagating
        if count < self.n_modes:
            raise ValueError(f"waveguide port '{self.label}' at {frequency:.6g} Hz: {count} propagating mode(s), "
                             f'n_modes is {self.n_modes} (a mode below its cutoff: lower n_modes or start the sweep '
                             'higher)')
        order = self._track(modes, frequency)
        modes = _reordered(modes, order)
        if count > self.n_modes:
            self._warn(f'{frequency:.6g} Hz: {count} propagating modes, n_modes {self.n_modes}: the power carried '
                       f'by modes {self.n_modes + 1}..{count} is missing from S (raise n_modes)')
        if modes.biorthogonality > BIORTHOGONALITY_WARNING:
            self._warn(f'{frequency:.6g} Hz: the SAFE pairs are bi-orthogonal only to {modes.biorthogonality:.3g}')
        for cluster in modes.near_degenerate:   # positions after the reordering: channels are 0..n_modes - 1
            channels = [index + 1 for index in range(self.n_modes) if index in cluster]
            if channels:
                self._warn(f'{frequency:.6g} Hz: channel(s) {channels} lie in a (near) degenerate mode group: the '
                           'channel shapes may rotate with frequency (break the cross-section symmetry or include '
                           'every member)')
        self._modes = modes
        self._omega = omega
        self._previous = modes.forward[:, :self.n_modes].copy()
        self._launch = self._launch_forces(modes, omega, frequency, inputs.model_check) if self._excited else None

    def _track(self, modes, frequency) -> list:
        """Propagating mode index per channel (then the other modes in rank order): ranked at the first frequency,
        else the Hungarian assignment maximising |U_prev^H M U|; flips matched pairs to a positive real overlap."""
        count = modes.n_propagating
        if self._previous is None:
            channels = list(range(self.n_modes))
        else:
            from scipy.optimize import linear_sum_assignment
            mass = self._geometry[1].operators.mass
            candidates = modes.forward[:, :count]
            overlap = self._previous.conj().T @ (mass @ candidates)                  # (n_modes, count)
            norms = np.sqrt(np.real(np.einsum('ij,ij->j', self._previous.conj(), mass @ self._previous)))
            candidate_norms = np.sqrt(np.real(np.einsum('ij,ij->j', candidates.conj(), mass @ candidates)))
            overlap = overlap / (norms[:, None] * candidate_norms[None, :])
            magnitude = np.abs(overlap)
            rows, columns = linear_sum_assignment(-magnitude)
            channels = [int(column) for _, column in sorted(zip(rows, columns))]
            for index, column in enumerate(channels):
                if magnitude[index, column] < TRACK_MIN_OVERLAP:
                    self._warn(f'{frequency:.6g} Hz: channel {index + 1} overlaps its previous shape by only '
                               f'{magnitude[index, column]:.3g} (a mode crossing or a new mode; check n_modes and '
                               'the frequency step)')
                if overlap[index, column].real < 0.0:
                    modes.flip(column)
        rest = [index for index in range(modes.wavenumbers.size) if index not in channels]
        return channels + rest

    def _launch_forces(self, modes, omega, frequency, model_check) -> np.ndarray:
        """(N, n_excitations) plane forces launching a = 1 of each excited channel and 0 of every other outgoing SAFE
        mode, propagating or evanescent (module header): one dense LU of the N x N outgoing modal matrix."""
        import scipy.linalg
        if self._geometry[1].section.side > 0:   # outgoing U_-
            basis, slots, kept = modes.backward_basis, modes.backward_slots, modes.backward
        else:
            basis, slots, kept = modes.forward_basis, modes.forward_slots, modes.forward
        outgoing = np.array(basis, dtype=np.complex128)
        outgoing[:, slots] = kept                        # the normalised pairs (tracked signs); the rest: target 0
        scale = 1.0 / np.linalg.norm(outgoing, axis=0)
        constraints = outgoing.T * scale[:, None]        # C (N, N) with unit rows: row m . f = c_m R_m / |U_out,m|
        factor = scipy.linalg.lu_factor(constraints, check_finite=False)
        gecon = scipy.linalg.get_lapack_funcs('gecon', (factor[0],))
        rcond, info = gecon(factor[0], np.linalg.norm(constraints, 1), norm='1')
        if info != 0 or not (np.isfinite(rcond) and rcond * LAUNCH_CONDITION >= 1.0):
            text = (f"waveguide port '{self.label}' at {frequency:.6g} Hz: the outgoing SAFE modes cannot be launched "
                    f'independently from the plane (cond_1 ~ {1.0 / max(rcond, 1e-300):.3g} > {LAUNCH_CONDITION:g}); '
                    'refine the port cross-section')
            if info != 0 or not (np.isfinite(rcond) and rcond * SINGULAR_CONDITION >= 1.0):
                raise ValueError(text)
            model_check.refuse(text, 'the launch loads lose about as many digits as the condition number has, so other '
                                     'modes are launched along with the excited one: S divides out what the channels '
                                     'measure, evanescent and unlisted modes stay (reported at the first frequency)',
                               key=(self.label, 'launch condition'))
        targets = np.zeros((outgoing.shape[1], len(self._excited)), dtype=np.complex128)
        for column, channel in enumerate(self._excited):
            row = slots[channel]
            targets[row, column] = (4j / omega) * scale[row]                         # c = U_out^T f / R = 1
        return scipy.linalg.lu_solve(factor, targets, check_finite=False)

    def load(self, omega, excitation) -> np.ndarray:
        self._require(omega)
        geometry = self._geometry[1]
        values = np.zeros(geometry.n_full, dtype=np.complex128)
        values[geometry.rows] = self._launch[:, int(excitation)]
        return values

    def _require(self, omega) -> None:
        if self._modes is None or self._omega != omega:
            raise RuntimeError(f"waveguide port '{self.label}': prepared at omega {self._omega!r}, asked at {omega!r} "
                               'rad/s (prepare first)')

    def wave_amplitudes(self, omega, u, excitation) -> tuple:
        self._require(omega)
        geometry = self._geometry[1]
        u = np.asarray(u, dtype=np.complex128)
        if u.shape != (geometry.n_full,):
            raise ValueError(f"waveguide port '{self.label}': a solution of shape {u.shape}, expected "
                             f'({geometry.n_full},)')
        side = geometry.section.side
        vectors = u[geometry.rows]
        tractions = -side * (geometry.stiffness_rows @ u - (omega * omega) * (geometry.mass_rows @ u))
        modes = self._modes
        channels = slice(0, self.n_modes)
        reciprocity = modes.reciprocity(vectors, tractions)[channels]               # (n, 2): vs U_-, vs U_+
        unit = 4j / omega                                                            # R(U_+, U_-)
        if side > 0:   # incident U_+, outgoing U_-
            incident, outgoing = reciprocity[:, 0] / unit, reciprocity[:, 1] / (-unit)
        else:          # incident U_-, outgoing U_+
            incident, outgoing = reciprocity[:, 1] / (-unit), reciprocity[:, 0] / unit
        if self.reference_shift:
            phase = np.exp(1j * modes.wavenumbers[channels] * self.reference_shift)
            incident, outgoing = incident / phase, outgoing * phase
        return incident, outgoing

    def result(self, omega) -> dict:
        """{'modes': mode table rows (MODE_TABLE_COLUMNS) of this frequency}: channels first, then the other
        propagating modes, then the listed evanescent ones."""
        self._require(omega)
        modes = self._modes
        frequency = omega / (2.0 * math.pi)
        rows = []
        for index, wavenumber in enumerate(modes.wavenumbers):
            propagating = index < modes.n_propagating
            phase_velocity = omega / wavenumber.real if wavenumber.real != 0.0 else math.nan
            rows.append([frequency, self.label, index + 1, 'propagating' if propagating else 'evanescent',
                         1 if index < self.n_modes else 0, float(wavenumber.real), float(wavenumber.imag),
                         float(phase_velocity), float(modes.energy_velocity[index]), float(modes.power[index])])
        return {'modes': rows}


def _reordered(modes, order):
    """SectionModes with its pairs in `order` (a permutation): channels first."""
    order = np.asarray(order, dtype=np.int64)
    position = np.empty_like(order)
    position[order] = np.arange(order.size)

    def remap(clusters):
        return tuple(tuple(int(position[index]) for index in cluster) for cluster in clusters)
    return replace(modes, wavenumbers=modes.wavenumbers[order], forward=modes.forward[:, order],
                   backward=modes.backward[:, order], forward_traction=modes.forward_traction[:, order],
                   backward_traction=modes.backward_traction[:, order], power=modes.power[order],
                   energy_velocity=modes.energy_velocity[order], degenerate=remap(modes.degenerate),
                   near_degenerate=remap(modes.near_degenerate), forward_slots=modes.forward_slots[order],
                   backward_slots=modes.backward_slots[order])
