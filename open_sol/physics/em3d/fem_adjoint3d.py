"""Adjoint gradient of the driven tetrahedral Nedelec solve (em_fdfd_3d inverse design): the objectives
PortPowerObjective3D (|b|^2 of a wave-port mode) and FieldIntensityObjective3D (|E|^2 at a point), the one adjoint
solve per frequency on the forward factor (adjoint_gradient: dJ/d eps per design element) and solve_design, the
optimization hook of FEMResonancePhysics3D summing every design wavelength."""
# Gradient (exp(+j omega t), unconjugated Galerkin; fem_driven_terms3d header). The driven system A e = f with A = K -
# k0^2 M + sum_b B_b restricted to the free dofs (ports: the bordered form, fem_driven3d header) and a real objective
# J(e) of the column solution e: dJ = 2 Re(g^T de) with the holomorphic cotangent g = (dJ/de)^T (J = |b|^2, b = c^T e
# + b0: g = conj(b) c; J = |E(x0)|^2, E = V^T e: g = V conj(E)). From A de = -dA e: dJ = -2 Re(lambda^T dA e) with
# A^T lambda = g. A design element's eps enters only its mass block: dA / d eps_e = -k0^2 M0_e (M0_e: the unit mass
# block, fem_design3d), so dJ / d eps_e = 2 k0^2 Re(lambda_e^T M0_e e_e) over the element's dofs (full numbering, no
# sign arrays: ascending node orientation). Reciprocal media without a Bloch phase make A complex symmetric (A^T = A:
# symmetric K, M of diagonal eps / nu, port B = U D U^T, impedance terms; fem_driven3d info['symmetric']), and the
# bordered matrix [[S, U], [U^T, -D^-1]] too, so lambda solves the bordered system with [g_free; 0] on the forward
# factor (one multi-column solve_host_block over every objective column; no transposed factorisation). A solve with a
# nonsymmetric term (or a Bloch phase: refused by fem_design3d) is refused here. Bloch with phase 1: P real, P^T g =
# P^H g and lambda = P lambda_free, so the element formula holds on the full numbering.
# Held fixed (not differentiated): wave-port modes (their face's materials: a design element on a port face is
# refused), sources, sigma_e / poles / mu of design elements (eps_e is the design's whole complex eps; the design
# derivative is d eps_r). Several design wavelengths: J and dJ/d eps are summed over them (each objective its own
# wavelengths, default the physics' wavelength setting); one forward and one adjoint solve per wavelength, every
# objective column in that one adjoint block.
import math

import numpy as np

from ...core.constants import C0
from ..em.adjoint import EpsSensitivity
from .fem_driven3d import SOURCES_COLUMN, expand_vectors, restrict_vectors
from .fem_driven_terms3d import DrivenMonitor3D

OBJECTIVE_QUANTITIES_3D = ('port_power', 'field_intensity')
INTENSITY_COMPONENTS = ('all', 'x', 'y', 'z')
OBJECTIVE_UNITS_3D = {'port_power': 'W', 'field_intensity': 'V^2/m^2'}
GRADIENT_CHUNK_ELEMENTS = 65_536   # design elements per vectorised gradient chunk (bounds (m, n) complex temporaries)
# |b from the cotangent form - WavePort3D.wave_amplitudes| relative bound (the same formula twice: round-off only)
AMPLITUDE_CONSISTENCY_RTOL = 1e-9


def _check_weight(weight, label) -> float:
    weight = float(weight)
    if not math.isfinite(weight):
        raise ValueError(f"objective '{label}': weight must be finite, got {weight!r}")
    return weight


def _check_wavelengths(wavelengths, label):
    """None, or a tuple of finite wavelengths > 0 [m] (distinct)."""
    if wavelengths is None:
        return None
    values = tuple(float(value) for value in np.atleast_1d(np.asarray(wavelengths, dtype=np.float64)))
    if not values or not all(math.isfinite(value) and value > 0.0 for value in values):
        raise ValueError(f"objective '{label}': wavelengths must be finite values > 0 [m], got {wavelengths!r}")
    if len(set(values)) != len(values):
        raise ValueError(f"objective '{label}': repeated wavelengths {values}")
    return values


def _column(solve, drive, label) -> int:
    """Column index of the drive label ('' = column 0: the sources, else the first excitation)."""
    if not drive:
        return 0
    if drive not in solve.labels:
        raise ValueError(f"objective '{label}': drive {drive!r} is not a driven column of the solve "
                         f'({", ".join(solve.labels)}: {SOURCES_COLUMN!r} = every volume source, else a port '
                         'excitation label)')
    return solve.labels.index(drive)


class _Objective3D(DrivenMonitor3D):
    """Shared part of the objectives: label, weight, drive column, wavelengths (None: the physics' setting) and the
    value recorded per solved omega (DrivenMonitor3D.record after every driven solve: also outside an optimization)."""

    quantity = ''

    def __init__(self, label, drive='', weight=1.0, wavelengths=None):
        self.label = str(label)
        self.drive = str(drive or '')
        self.weight = _check_weight(weight, label)
        self.wavelengths = _check_wavelengths(wavelengths, label)
        self.values = {}   # omega [rad/s] -> objective value of the last solve there

    @property
    def unit(self) -> str:
        return OBJECTIVE_UNITS_3D[self.quantity]

    def omegas(self, default_omega) -> tuple:
        """The design angular frequencies [rad/s] of this objective."""
        if self.wavelengths is None:
            return (float(default_omega),)
        return tuple(2.0 * math.pi * C0 / wavelength for wavelength in self.wavelengths)

    def record(self, fem, solve) -> None:
        self.values[float(solve.omega)] = self.evaluate(fem, solve)[0]

    def recorded_objective(self) -> tuple:
        """(omegas ascending, values) of every recorded solve."""
        omegas = np.array(sorted(self.values), dtype=np.float64)
        return omegas, np.array([self.values[omega] for omega in omegas], dtype=np.float64)

    def evaluate(self, fem, solve) -> tuple:
        """(value, column index, cotangent g (n_dofs,) complex128 full numbering) of the solve (module header)."""
        raise NotImplementedError


class PortPowerObjective3D(_Objective3D):
    """|b_m|^2 [W]: the outgoing power wave of mode mode_number (1-based) of the wave port labelled `port` in the
    drive column (its reference plane shift included: WavePort3D.wave_amplitudes)."""

    quantity = 'port_power'

    def __init__(self, label, port, mode_number=1, drive='', weight=1.0, wavelengths=None):
        super().__init__(label, drive, weight, wavelengths)
        if isinstance(mode_number, bool) or int(mode_number) != mode_number or int(mode_number) < 1:
            raise ValueError(f"objective '{label}': mode_number must be an integer >= 1, got {mode_number!r}")
        self.port_label = str(port)
        self.mode_number = int(mode_number)

    def _port(self, fem):
        from .fem_ports3d import WavePort3D
        ports = [term for term in fem.boundary_terms if term.label == self.port_label]
        if not ports or not isinstance(ports[0], WavePort3D):
            labels = [term.label for term in fem.boundary_terms if isinstance(term, WavePort3D)]
            raise ValueError(f"objective '{self.label}': no wave port labelled {self.port_label!r} (wave ports: "
                             f"{', '.join(labels) or 'none'})")
        port = ports[0]
        if self.mode_number > port.n_excitations:
            raise ValueError(f"objective '{self.label}': mode_number {self.mode_number} exceeds the "
                             f'{port.n_excitations} modes of wave port {self.port_label!r}')
        return port

    def evaluate(self, fem, solve) -> tuple:
        port = self._port(fem)
        column = _column(solve, self.drive, self.label)
        omega = solve.omega
        index = self.mode_number - 1
        mode = port.modes[index]   # prepared at this omega by the solve (wave_amplitudes checks it)
        labels = port.excitation_labels()
        driving = solve.labels[column]
        excitation = labels.index(driving) if driving in labels else None
        field = solve.solutions[:, column]
        reported = complex(port.wave_amplitudes(omega, field, excitation)[index])
        shift = complex(np.exp(1j * mode.beta * port.reference_shift))
        linear = -shift / mode.norm * mode.u                                # b = linear . e[port_dofs] + offset
        offset = -shift * shift if excitation == index else 0.0
        amplitude = complex(linear @ field[port.port_dofs]) + offset
        if not abs(amplitude - reported) <= AMPLITUDE_CONSISTENCY_RTOL * max(abs(reported), abs(offset), 1e-300):
            raise AssertionError(f"objective '{self.label}': b = {amplitude:.9g} from the port vectors but "
                                 f'{reported:.9g} from WavePort3D.wave_amplitudes (port formula changed?)')
        cotangent = np.zeros(fem.dofs.n_dofs, dtype=np.complex128)
        cotangent[port.port_dofs] = np.conj(amplitude) * linear
        return float(abs(amplitude) ** 2), column, cotangent


class FieldIntensityObjective3D(_Objective3D):
    """|E|^2 [V^2/m^2] at a point (component 'all': |Ex|^2 + |Ey|^2 + |Ez|^2, or one of 'x' / 'y' / 'z') of the drive
    column, from the Nedelec field of the element holding the point (ValueError outside the mesh or in a PEC
    element)."""

    quantity = 'field_intensity'

    def __init__(self, label, point, component='all', drive='', weight=1.0, wavelengths=None):
        super().__init__(label, drive, weight, wavelengths)
        self.point = np.asarray(point, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(self.point)):
            raise ValueError(f"objective '{label}': the point must be finite [m]")
        if component not in INTENSITY_COMPONENTS:
            raise ValueError(f"objective '{label}': component must be one of {', '.join(INTENSITY_COMPONENTS)}, got "
                             f'{component!r}')
        self.component = component
        self._basis = None   # (dofs object, element, element dofs (n,), vectors (n, 3)) of the last dof map

    def element(self, fem) -> int:
        """The element holding the point (ValueError outside the mesh or inside a perfect conductor)."""
        return self._located(fem)[1]

    def _located(self, fem) -> tuple:
        if self._basis is not None and self._basis[0] is fem.dofs:
            return self._basis
        from ...fem.curved3d import p2_geometry, p2_reference
        from ...fem.elements3d import nedelec_basis_3d, tetrahedron_geometry
        elements, reference = fem.locate(self.point[None, :])
        element = int(elements[0])
        if element < 0:
            raise ValueError(f"objective '{self.label}': the point {self.point.tolist()} m lies outside the mesh")
        if fem.pec_elements()[element]:
            raise ValueError(f"objective '{self.label}': the point {self.point.tolist()} m lies inside a perfect "
                             'conductor (the field is 0 there)')
        if fem.mesh.curved_elements()[element]:   # as fem_driven3d.PointDipole3D: J^-T at the P2 point itself
            reference = p2_reference(fem.mesh, elements[:1], self.point[None, :], reference[:1])
            inverse = p2_geometry(fem.mesh, elements[:1], reference[:, None, :])[3][0, 0]
        else:
            inverse = tetrahedron_geometry(fem.mesh, elements[:1]).inverse[0]
        reference_vectors, _ = nedelec_basis_3d(fem.dofs.order, reference[:1])   # (1, n, 3)
        vectors = np.einsum('ji,nj->ni', inverse, reference_vectors[0])          # covariant Piola (n, 3)
        if self.component != 'all':
            keep = np.zeros(3)
            keep['xyz'.index(self.component)] = 1.0
            vectors = vectors * keep[None, :]
        self._basis = (fem.dofs, element, np.asarray(fem.dofs.element_dofs[element], dtype=np.int64), vectors)
        return self._basis

    def evaluate(self, fem, solve) -> tuple:
        _, _, dofs, vectors = self._located(fem)
        column = _column(solve, self.drive, self.label)
        field = vectors.T @ solve.solutions[dofs, column]                       # (3,) E (selected components)
        cotangent = np.zeros(fem.dofs.n_dofs, dtype=np.complex128)
        cotangent[dofs] = vectors @ np.conj(field)
        return float(np.sum(np.abs(field) ** 2)), column, cotangent


def is_objective_3d(item) -> bool:
    return isinstance(item, _Objective3D)


def check_design_ports(fem, systems):
    """ValueError when a design element owns a wave-port triangle (the port modes are solved from those elements'
    materials and held fixed by the gradient)."""
    from .fem_ports3d import WavePort3D
    for term in fem.boundary_terms:
        if isinstance(term, WavePort3D) and term.port is not None:
            shared = np.intersect1d(np.asarray(term.port.face_set.elements, dtype=np.int64), systems.elements)
            if shared.size:
                raise ValueError(f"{shared.size:,} design elements touch wave port '{term.label}' with a face: the "
                                 'port modes would change with the design, which the gradient holds fixed; keep '
                                 'design regions at least one element away from port planes')


def adjoint_gradient(fem, systems, solve, objectives) -> tuple:
    """(J, dJ/d eps (n_design,) float64 per design element of systems) at one driven solve (module header): every
    objective evaluated on its column, one adjoint block solve on fem.driven_factor (kept by the solve:
    fem.keep_driven_factor). RuntimeError without the factor (a reduced-sweep solve), ValueError for a nonsymmetric
    solve."""
    if not solve.info['symmetric']:
        raise ValueError('adjoint gradient: the driven operator is not complex symmetric (a nonsymmetric boundary term '
                         'or a Bloch phase), so the forward factor cannot solve the adjoint system')
    factor = fem.driven_factor
    if factor is None:
        raise RuntimeError('adjoint gradient: the driven solve kept no factor (set fem.keep_driven_factor before '
                           'solve_driven; a reduced-sweep solve has none)')
    check_design_ports(fem, systems)
    n_dofs = fem.dofs.n_dofs
    objective = 0.0
    cotangents = np.zeros((n_dofs, len(solve.labels)), dtype=np.complex128, order='F')
    for item in objectives:
        value, column, cotangent = item.evaluate(fem, solve)
        objective += item.weight * value
        if item.weight != 0.0:
            cotangents[:, column] += item.weight * cotangent
    gradient = np.zeros(systems.n_elements, dtype=np.float64)
    columns = np.flatnonzero(np.any(cotangents != 0.0, axis=0))
    if columns.size == 0:
        return objective, gradient
    system = fem.driven_system(solve.omega)   # the kept (refreshed) system of this solve: free dofs, prolongation
    free, prolongation = system.free, system.prolongation
    rhs = restrict_vectors(cotangents[:, columns], free, prolongation)   # P^H = P^T (phase 1)
    del cotangents
    rank = int(solve.info['border_rank'])
    if rank:
        rhs = np.concatenate([rhs, np.zeros((rank, rhs.shape[1]), dtype=np.complex128)])
    adjoint = np.asarray(factor.solve_host_block(rhs), dtype=np.complex128)[:len(free)]
    adjoint = expand_vectors(adjoint, n_dofs, free, prolongation)        # (n_dofs, k) lambda, full numbering
    k0_squared = (solve.omega / C0) ** 2
    blocks, element_dofs = systems.blocks, systems.element_dofs
    for start in range(0, systems.n_elements, GRADIENT_CHUNK_ELEMENTS):
        stop = min(start + GRADIENT_CHUNK_ELEMENTS, systems.n_elements)
        dofs = element_dofs[start:stop]
        chunk = blocks[start:stop]
        for index, column in enumerate(columns):
            field = solve.solutions[:, column][dofs]                      # (m, n) e_e
            weighted = np.einsum('mij,mj->mi', chunk, field.real) + 1j * np.einsum('mij,mj->mi', chunk, field.imag)
            gradient[start:stop] += 2.0 * k0_squared * np.real(np.sum(adjoint[:, index][dofs] * weighted, axis=1))
    return objective, gradient


def design_omegas(objectives, default_omega) -> tuple:
    """Distinct design angular frequencies [rad/s] of the objectives, ascending wavelength (the solve order)."""
    omegas = {omega for item in objectives for omega in item.omegas(default_omega)}
    return tuple(sorted(omegas, reverse=True))


def solve_design(physics) -> EpsSensitivity:
    """DesignAdjointSolver.solve_design of a fem_solver3d.FEMResonancePhysics3D: per design wavelength one
    solve_harmonic (records, warnings, monitors as the frequency_domain study) with the factor kept, one adjoint
    solve, J and dJ/d eps summed (module header) -> EpsSensitivity with cell_gradients {'eps_r': float64
    (n_elements,)} (every permittivity array the design writes moves together: one isotropic eps) and density
    float32 dJ/d eps per element volume [J unit / m^3]."""
    fem = physics.fem
    objectives = list(physics.objectives)
    if not objectives:
        raise ValueError('solve_design: no adjoint_objective on this physics')
    systems = fem.design_systems
    if systems is None:
        raise ValueError('solve_design: no design region on this physics')
    omegas = design_omegas(objectives, physics.omega)
    systems.capacity = len(omegas)   # every design wavelength keeps its refreshed assembly
    total = 0.0
    gradient = np.zeros(systems.n_elements, dtype=np.float64)
    fem.keep_driven_factor = True
    try:
        for omega in omegas:
            solve = physics.solve_harmonic(omega)
            active = [item for item in objectives if any(abs(omega - own) <= 1e-12 * omega
                                                         for own in item.omegas(physics.omega))]
            value, part = adjoint_gradient(fem, systems, solve, active)
            fem.driven_factor = None   # a host SuperLU factor goes now (a kept cuDSS one stays in fem's KeptFactor)
            total += value
            gradient += part
    finally:
        fem.keep_driven_factor = False
        fem.driven_factor = None
    n_elements = fem.mesh.n_elements
    cell_gradient = np.zeros(n_elements, dtype=np.float64)
    cell_gradient[systems.elements] = gradient
    density = np.zeros(n_elements, dtype=np.float32)
    density[systems.elements] = gradient / fem.mesh.volumes(systems.elements)
    return EpsSensitivity(float(total), float(omegas[-1]), {'eps_r': cell_gradient}, density)


def objective_result_3d(objective) -> dict:
    """'xy' result of an objective versus ascending wavelength: series value (the quantity) and weighted (weight x
    value); extras frequency, wavelength, quantity, weight, unit."""
    omegas, values = objective.recorded_objective()
    if not omegas.size:
        raise ValueError(f"objective '{objective.label}': no driven solve yet (frequency_domain or optimization "
                         'study)')
    order = np.argsort(-omegas)   # ascending wavelength
    omegas, values = omegas[order], values[order]
    frequency = omegas / (2.0 * math.pi)
    wavelength = C0 / frequency
    unit = objective.unit
    return {'kind': 'xy', 'x': wavelength, 'x_label': 'Wavelength', 'x_unit': 'm', 'y_label': 'Objective term',
            'series': {'value': values, 'weighted': objective.weight * values},
            'series_units': {'value': unit, 'weighted': unit}, 'frequency': frequency,
            'wavelength': wavelength.copy(), 'quantity': objective.quantity, 'weight': objective.weight,
            'unit': unit}
