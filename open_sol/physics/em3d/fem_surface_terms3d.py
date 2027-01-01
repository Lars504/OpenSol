"""Surface terms of the driven tetrahedral Nedelec solve (em_fdfd_3d on tetrahedra): SurfaceImpedance3D (Leontovich
impedance walls on outer faces, on the surface of conductor regions and on resistive / impedance sheets, with the
conductor loss per solved column), LumpedPort3D (a voltage-driven gap of reference impedance Z0 on a lumped-port sheet,
power waves, port voltage and current) and the conductor surface impedance with roughness factors."""
# Weak form (exp(+j omega t), unconjugated; fem_driven_terms3d header): integrating curl(nu curl E) by parts leaves
# + int_S W . (n x nu curl E) dS = -j omega mu0 int_S W . (n x H) dS per face of the active region (n outward).
# Impedance wall (Leontovich): E_t = Z_s (H x n) with n into the conductor (out of the field region), so n x H = -E_t /
# Z_s and the term is
#     B = j omega mu0 / Z_s T,   T_ij = int_S W_t,i . W_t,j dS   (fem.nedelec_faces3d.assemble_tangential_mass)
# (Z_s = eta0 is the first-order absorbing condition +j k0 T). Good conductor: Z_s = (1 + j) sqrt(omega mu0 mu_r / (2
# sigma)) times a roughness factor K >= 1 (Hammerstad: 1 + 2/pi atan(1.4 (Delta / delta)^2); Groiss: 1 + exp(-(delta /
# (2 Delta))^1.6); delta = sqrt(2 / (omega mu0 mu_r sigma)) the skin depth, Delta the rms roughness).
# Superconductor (core.superconducting_film.film_surface_impedance; field on one side of the film): Z_s = j omega mu0 /
# gamma coth(gamma d), gamma^2 = 1 / lambda^2 + j omega mu0 sigma_1. Without normal fluid B = T / (lambda coth(d /
# lambda)): real and independent of frequency, so the eigen path, which freezes B at the target, is exact there.
# Sheet (two-sided, zero thickness): E_t is continuous and n x (H2 - H1) = J_s (n from side 1 to 2); the two sides'
# terms add to j omega mu0 int W . J_s dS. A resistive / impedance sheet carries J_s = E_t / Z_s: the same B on its
# faces (one tangential mass: both sides share the traces). Z_s -> 0 is a PEC sheet. A superconducting film as a sheet:
# field_side 'both_sides' (equal E on both faces) or 'one_side'; for d <~ lambda, where E crosses the film unchanged.
# Conductor regions (`member`): the region's elements leave the active set as PEC elements (the feature adds them with
# add_pec), and the term claims the dofs of its surface faces (claimed_dofs: free although those PEC elements touch
# them) except the dofs other PEC elements touch (a contact with another conductor stays PEC). Its surface = the faces
# between a member element and an active (non-PEC) element; faces on the outer boundary or against other PEC elements
# carry no term. Outer faces: the face's boundary type must be natural ('pmc'; a pec face pins its dofs, cpml absorbs).
# Loss: P = 1/2 Re int_S E . (H* x n) dS = 1/2 Re(1 / Z_s) int_S |E_t|^2 dS = 1/2 Re(1 / Z_s) e^H T e, evaluated from
# E_t (the trace the discrete condition imposes), so with lossless volumes the power balance sum |b|^2 + losses = sum
# |a|^2 holds to round-off; the H_t of curl E would add a discretisation difference. The same loss per face is the
# term's element_losses (absorbed power that heats: fem_absorption3d), on the conductor element of a member surface,
# the window element of an outer face, half to each side of a sheet.
# Lumped port (sheet of kind lumped_port, a rectangle with one side along the port direction d): a source V_src in
# series with Z0 across the gap; d points from the - to the + terminal, the port voltage is V = -int E . dl along d
# averaged over the width, V = -(1 / W) g^T e with g_i = int_S W_i . d dS, and the current I = (V_src - V) / Z0 flows
# through the port from - to + (out of the + terminal into the structure). Its sheet current J_s = (I / W) d: the
# passive part is a sheet of impedance Z0 W / L acting on the d component only, the source part an impressed current:
#     B = j omega mu0 L / (W Z0) P,   P_ij = int_S (W_i . d)(W_j . d) dS,   f = -j omega mu0 V_src / (Z0 W) g
# (the volume-source sign of fem_driven3d: f = -j omega mu0 int W . J_impressed). Power waves (Kurokawa, peak phasors,
# |a|^2 = incident power): a = (V + Z0 I) / (2 sqrt(2 Re Z0)), b = (V - Z0* I) / (2 sqrt(2 Re Z0)); a = 1 W needs V_src
# = sqrt(8 Re Z0) [V]. Z_in = (Z0* + Gamma Z0) / (1 - Gamma), Gamma = b / a. On an outer face the same terms hold with
# side 2 absent (H2 = 0), so a port rectangle on a natural ('pmc') outer face is a lumped port too. The uniform-E
# assumption makes L / W the only geometry: keep the port small against the wavelength.
import math

import numpy as np

from ...core.constants import LUMPED_PORT_SHEET, MU0, RESISTIVE_SHEET
from ...core.model_check import STRICT
from ...core.superconducting_film import film_surface_impedance
from ...fem.assembly import scatter_local
from ...fem.assembly3d import element_blocks_csr
from ...fem.mesh3d import plane_slack
from ...fem.nedelec_faces3d import (FACE_CHUNK, _trace_coefficients, assemble_tangential_mass, face_local_dofs,
                                    face_set, tangential_mass_blocks)
from ...fem.quadrature3d import triangle_face_rule
from .fem_absorption3d import quadratic_forms
from .fem_driven_terms3d import DrivenBoundaryTerm3D, DrivenMonitor3D

ROUGHNESS_MODELS = ('none', 'hammerstad', 'groiss')
IMPEDANCE_FACE_TYPE = 'pmc'   # boundary type of an outer face carrying a surface impedance or a lumped port
RECTANGLE_RTOL = 1e-6         # lumped-port sheet area vs L x W of its bounding rectangle


def skin_depth(omega, conductivity, mu_r=1.0) -> float:
    """delta = sqrt(2 / (omega mu0 mu_r sigma)) [m]."""
    return math.sqrt(2.0 / (float(omega) * MU0 * float(mu_r) * float(conductivity)))


def roughness_factor(omega, conductivity, model='none', rms_roughness=0.0, mu_r=1.0) -> float:
    """Surface-roughness loss factor K >= 1 (module header: Hammerstad, Groiss; 'none' or Delta = 0: 1)."""
    if model not in ROUGHNESS_MODELS:
        raise ValueError(f"roughness model must be one of {', '.join(ROUGHNESS_MODELS)}, got {model!r}")
    rms_roughness = float(rms_roughness)
    if model == 'none' or rms_roughness == 0.0:
        return 1.0
    if not (math.isfinite(rms_roughness) and rms_roughness > 0.0):
        raise ValueError(f'rms roughness must be finite and >= 0 [m], got {rms_roughness!r}')
    delta = skin_depth(omega, conductivity, mu_r)
    if model == 'hammerstad':
        return 1.0 + 2.0 / math.pi * math.atan(1.4 * (rms_roughness / delta) ** 2)
    return 1.0 + math.exp(-(delta / (2.0 * rms_roughness)) ** 1.6)


def conductor_surface_impedance(omega, conductivity, mu_r=1.0, roughness='none', rms_roughness=0.0) -> complex:
    """Z_s = K (1 + j) sqrt(omega mu0 mu_r / (2 sigma)) [ohm] of a good conductor (exp(+j omega t), module header)."""
    omega, conductivity, mu_r = float(omega), float(conductivity), float(mu_r)
    if not (math.isfinite(conductivity) and conductivity > 0.0 and math.isfinite(mu_r) and mu_r > 0.0):
        raise ValueError(f'conductor surface impedance: sigma and mu_r must be finite and > 0, got {conductivity!r}, '
                         f'{mu_r!r}')
    resistance = math.sqrt(omega * MU0 * mu_r / (2.0 * conductivity))
    return complex(1.0, 1.0) * resistance * roughness_factor(omega, conductivity, roughness, rms_roughness, mu_r)


def input_impedance(reflection, reference) -> complex:
    """Z_in [ohm] of a power-wave reflection Gamma at a (complex) reference Z0: (Z0* + Gamma Z0) / (1 - Gamma)."""
    reflection, reference = complex(reflection), complex(reference)
    return (reference.conjugate() + reflection * reference) / (1.0 - reflection)


def _sheet_entry(mesh, label, kind, owner):
    """SheetFaces of sheet `label` of `kind` on the mesh; ValueError when it is missing or of another kind."""
    entry = (mesh.sheets or {}).get(label)
    if entry is None:
        raise ValueError(f"{owner}: the mesh has no sheet {label!r} (sheets on it: {sorted(mesh.sheets or {})})")
    if entry.kind != kind:
        raise ValueError(f"{owner}: sheet {label!r} is of kind {entry.kind!r}, it needs sheet_kind {kind!r}")
    return entry


def _outer_face_set(fem, faces, owner):
    """FaceSet of outer mesh faces ('x_lo' ...) whose boundary type is IMPEDANCE_FACE_TYPE (mesh.face_tags)."""
    mesh = fem.mesh
    rows = []
    for face in faces:
        kind = getattr(fem.boundary_config, face)
        if kind != IMPEDANCE_FACE_TYPE:
            raise ValueError(f'{owner} on {face}: the face is {kind}; it must be {IMPEDANCE_FACE_TYPE} (the term '
                             'replaces that natural condition: pec would pin it, cpml absorb it)')
        rows.append(np.asarray(mesh.face_tags[face], dtype=np.int64))
    rows = np.unique(np.concatenate(rows))
    return face_set(mesh, rows, mesh.face_elements[rows, 0])


# an overridden Re Z_s < 0 (core.model_check), for the validation and the build
ACTIVE_SURFACE_CONSEQUENCE = (
    'the surface feeds power into the fields instead of taking it: its loss is counted negative, |S| can exceed 1, and '
    'where the gain outweighs the losses the steady state solved for is not the one a real structure settles in')


class SurfaceImpedance3D(DrivenBoundaryTerm3D, DrivenMonitor3D):
    """Impedance surface (module header) on outer faces ('x_lo' ...; boundary type pmc), on the surface of a conductor
    region (member: bool per element; the feature makes those elements PEC) or on a resistive sheet (its label in
    TetrahedronMesh.sheets); Z_s from a conductivity [S/m] (mu_r, roughness model and rms roughness [m]), from a
    superconductor (dict: the keywords of core film_surface_impedance beside omega) or a fixed complex
    surface_impedance [ohm] (sheets: the sheet impedance, ohm per square; Re < 0 through model_check). Without
    sources (n_excitations 0); as a driven monitor it records the loss 1/2 Re(1 / Z_s) e^H T e [W] of every solved
    column (`losses`)."""
    record_names = ('losses',)

    envelope_safe = True   # e^H T e: the beam-envelope phase cancels pointwise (fem_driven_terms3d header)

    def __init__(self, label, outer_faces=(), member=None, sheet=None, conductivity=None, surface_impedance=None,
                 mu_r=1.0, roughness='none', rms_roughness=0.0, superconductor=None, model_check=STRICT):
        targets = int(bool(outer_faces)) + int(member is not None) + int(sheet is not None)
        if targets != 1:
            raise ValueError(f"surface impedance '{label}': give exactly one of outer_faces, member and sheet")
        if sum(value is not None for value in (conductivity, surface_impedance, superconductor)) != 1:
            raise ValueError(f"surface impedance '{label}': give exactly one of conductivity, surface_impedance and "
                             'superconductor')
        self.label = str(label)
        self.outer_faces = tuple(outer_faces)
        self.member = None if member is None else np.asarray(member, dtype=bool)
        self.sheet = None if sheet is None else str(sheet)
        self.conductivity = None if conductivity is None else float(conductivity)
        self.fixed_impedance = None if surface_impedance is None else complex(surface_impedance)
        self.superconductor = None if superconductor is None else dict(superconductor)
        self.mu_r = float(mu_r)
        self.roughness = roughness
        self.rms_roughness = float(rms_roughness)
        if self.fixed_impedance is not None:
            if not (np.isfinite(self.fixed_impedance) and self.fixed_impedance != 0.0):
                raise ValueError(f"surface impedance '{label}': Z_s must be finite and nonzero, got "
                                 f'{surface_impedance!r}')
            if self.fixed_impedance.real < 0.0:
                model_check.refuse(f"surface impedance '{label}': Z_s = {self.fixed_impedance:.6g} ohm is active (Re < "
                                   '0), a passive surface has Re >= 0', ACTIVE_SURFACE_CONSEQUENCE)
        if self.conductivity is not None:
            conductor_surface_impedance(1.0, self.conductivity, self.mu_r, roughness, rms_roughness)   # checks now
        if self.superconductor is not None:
            film_surface_impedance(1.0, **self.superconductor)   # checks now
        self.faces = None          # FaceSet (built at the first claimed_dofs / prepare; the mesh does not change)
        self._mass = None          # (dofs, T CSR full numbering) of the last dof map
        self._state = None         # (omega, Z_s)
        self.losses = {}           # omega [rad/s] -> {column label: loss [W]}

    @property
    def n_excitations(self) -> int:
        return 0

    def impedance(self, omega) -> complex:
        """Z_s [ohm] at omega [rad/s]."""
        if self.fixed_impedance is not None:
            return self.fixed_impedance
        if self.superconductor is not None:
            return film_surface_impedance(float(omega), **self.superconductor)
        return conductor_surface_impedance(omega, self.conductivity, self.mu_r, self.roughness, self.rms_roughness)

    # ---- geometry ----
    def _build(self, fem):
        if self.faces is not None:
            return
        owner = f"surface impedance '{self.label}'"
        mesh = fem.mesh
        if self.outer_faces:
            self.faces = _outer_face_set(fem, self.outer_faces, owner)
        elif self.sheet is not None:
            entry = _sheet_entry(mesh, self.sheet, RESISTIVE_SHEET, owner)
            rows = entry.faces.astype(np.int64)
            self.faces = face_set(mesh, rows, mesh.face_elements[rows, 0])
        else:
            if self.member.shape != (mesh.n_elements,):
                raise ValueError(f'{owner}: member mask {self.member.shape} does not match the {mesh.n_elements} '
                                 'elements')
            pec = np.asarray(fem.pec_elements(), dtype=bool)
            if not pec[self.member].all():
                raise ValueError(f'{owner}: the conductor region must be perfect-conductor elements (add_pec of the '
                                 'same mask: the surface_impedance feature does this), else it would stay in the '
                                 'volume')
            pairs = mesh.face_elements.astype(np.int64)
            first = self.member[pairs[:, 0]]
            second = np.where(pairs[:, 1] >= 0, self.member[np.maximum(pairs[:, 1], 0)], False)
            other = np.where(first, pairs[:, 1], pairs[:, 0])
            surface = (first ^ second) & (other >= 0) & ~pec[np.maximum(other, 0)]
            rows = np.flatnonzero(surface).astype(np.int64)
            if rows.size == 0:
                raise ValueError(f'{owner}: the conductor region touches no active element (no surface to carry the '
                                 'impedance)')
            self.faces = face_set(mesh, rows, np.where(first, pairs[:, 0], pairs[:, 1])[rows])

    def claimed_dofs(self, fem):
        """Conductor region: the surface-face dofs minus those other PEC elements touch (module header); None
        otherwise."""
        if self.member is None:
            return None
        self._build(fem)
        dofs = fem.dofs
        local = np.unique(face_local_dofs(self.faces, dofs))
        others = np.asarray(fem.pec_elements(), dtype=bool) & ~self.member
        return np.setdiff1d(local, dofs.element_dofs_of(others)) if others.any() else local

    def tangential_mass(self, fem):
        """T (n_dofs, n_dofs) CSR of the faces on fem's dof map (mesh-constant, cached per map)."""
        self._build(fem)
        if self._mass is None or self._mass[0] is not fem.dofs:
            self._mass = (fem.dofs, assemble_tangential_mass(self.faces, fem.dofs))
        return self._mass[1]

    # ---- DrivenBoundaryTerm3D ----
    def prepare(self, fem, omega) -> None:
        omega = float(omega)
        self.tangential_mass(fem)
        self._state = (omega, self.impedance(omega))

    def matrix(self, omega):
        if self._state is None or self._state[0] != float(omega):
            raise RuntimeError(f"surface impedance '{self.label}': used at omega {omega!r} before prepare")
        scaled = self._mass[1].astype(np.complex128)
        scaled.data *= 1j * float(omega) * MU0 / self._state[1]
        return scaled

    def load(self, omega, excitation) -> np.ndarray:
        raise ValueError(f"surface impedance '{self.label}' has no excitation")

    def wave_amplitudes(self, omega, e, excitation) -> np.ndarray:
        return np.zeros(0, dtype=np.complex128)

    def result(self, omega) -> dict:
        """surface_impedance (complex Z_s [ohm]) at omega."""
        return {'surface_impedance': complex(self.impedance(omega))}

    def element_losses(self, fem, solutions, omega):
        """(elements, float64 (k, n_c) [W]) of the loss 1/2 Re(1 / Z_s) e_f^H T_f e_f per face (module header) booked on
        the element behind it: the conductor element of a member surface, the owner of an outer face (the wall lies
        outside the mesh), half to each side of a sheet (all of it on a sheet face of the outer boundary)."""
        self._build(fem)
        faces = self.faces
        conductance = (1.0 / self.impedance(omega)).real
        local = np.asarray(solutions)[face_local_dofs(faces, fem.dofs)]          # (k, n, n_c) complex
        values = (0.5 * conductance) * quadratic_forms(tangential_mass_blocks(faces, fem.dofs), local)
        owners = np.asarray(faces.elements, dtype=np.int64)
        if self.sheet is None:
            return owners, values
        pairs = fem.mesh.face_elements[faces.faces].astype(np.int64)
        others = np.where(pairs[:, 0] == owners, pairs[:, 1], pairs[:, 0])
        two_sided = others >= 0
        shares = np.where(two_sided[:, None], 0.5, 1.0) * values
        return (np.concatenate([owners, others[two_sided]]),
                np.concatenate([shares, shares[two_sided]], axis=0))

    def harmonic_twin(self):
        """self: its only frequency state is the prepared omega (fem_driven_terms3d "Generated harmonics")."""
        return self

    # ---- DrivenMonitor3D ----
    def record(self, fem, solve) -> None:
        """Loss [W] of every column of the frequency's solve (module header)."""
        mass = self.tangential_mass(fem)
        conductance = (1.0 / self.impedance(solve.omega)).real
        products = mass @ solve.solutions                                       # (n_dofs, columns)
        energy = np.real(np.einsum('ic,ic->c', np.conj(solve.solutions), products))
        self.losses[float(solve.omega)] = {label: 0.5 * conductance * float(value)
                                           for label, value in zip(solve.labels, energy)}


def direction_terms(faces, dofs, direction) -> tuple:
    """(g (n_dofs,) float64 = int_S W_i . d dS, P CSR (n_dofs, n_dofs) = int_S (W_i . d)(W_j . d) dS) of a face set and
    a unit vector d (3,) on the full Nedelec numbering (rule degree 2 x the Nedelec degree: exact for both); flat faces
    only (the chord traces and areas): ValueError on curved FaceSet rows."""
    if faces.curved is not None:
        raise ValueError(f'direction_terms: {int(faces.curved.sum())} faces are curved (an edge on a curved surface of '
                         'a geometry_order 2 mesh); a lumped port needs flat faces')
    direction = np.asarray(direction, dtype=np.float64).reshape(3)
    rule_degree = 2 * dofs.order
    phi = _trace_coefficients(dofs.order, rule_degree)                         # (q, n, 3) on the gradients
    _, rule_weights = triangle_face_rule(rule_degree)
    local = face_local_dofs(faces, dofs)
    loads, blocks = [], []
    for start in range(0, len(faces), FACE_CHUNK):
        rows = slice(start, start + FACE_CHUNK)
        along = faces.gradients[rows] @ direction                               # (k, 3) g_p . d
        projected = np.einsum('qnp,kp->kqn', phi, along)                        # W_n . d at the rule points
        weights = faces.areas[rows, None] * rule_weights[None, :]
        loads.append(np.einsum('kqn,kq->kn', projected, weights))
        blocks.append(np.einsum('kqn,kqm,kq->knm', projected, projected, weights))
    g = scatter_local(dofs.n_dofs, local, np.concatenate(loads))
    return g, element_blocks_csr(dofs.n_dofs, local, (np.concatenate(blocks),))[0]


class LumpedPort3D(DrivenBoundaryTerm3D, DrivenMonitor3D):
    """Lumped port (module header) on the sheet `sheet` of kind lumped_port (TetrahedronMesh.sheets: a rectangle with a
    side along the port axis 0 / 1 / 2), direction sign +1 / -1 (from the - to the + terminal), reference impedance Z0
    [ohm] (complex, Re > 0). One excitation (1 W available power); as a driven monitor it records the port voltage
    and current of every solved column (`voltages`, `currents`)."""
    record_names = ('voltages', 'currents')

    def __init__(self, label, sheet, axis, sign=1, impedance=50.0):
        if axis not in (0, 1, 2) or sign not in (1, -1):
            raise ValueError(f"lumped port '{label}': axis must be 0 / 1 / 2 and sign +1 / -1, got {axis!r}, {sign!r}")
        impedance = complex(impedance)
        if not (np.isfinite(impedance) and impedance.real > 0.0):
            raise ValueError(f"lumped port '{label}': the reference impedance needs a finite Re > 0, got {impedance!r}")
        self.label = str(label)
        self.sheet = str(sheet)
        self.axis = int(axis)
        self.sign = int(sign)
        self.reference = impedance
        self.faces = None           # FaceSet of the port sheet
        self.length = None          # L [m] along the port axis
        self.width = None           # W [m] across it
        self._terms = None          # (dofs, g, P) of the last dof map
        self._omega = None
        self.voltages = {}          # omega -> {column label: V [V]}
        self.currents = {}          # omega -> {column label: I [A]}

    @property
    def n_excitations(self) -> int:
        return 1

    @property
    def source_voltage(self) -> float:
        """V_src = sqrt(8 Re Z0) [V]: 1 W available power (a = 1)."""
        return math.sqrt(8.0 * self.reference.real)

    def _build(self, fem):
        if self.faces is not None:
            return
        owner = f"lumped port '{self.label}'"
        mesh = fem.mesh
        entry = _sheet_entry(mesh, self.sheet, LUMPED_PORT_SHEET, owner)
        rows = entry.faces.astype(np.int64)
        faces = face_set(mesh, rows, mesh.face_elements[rows, 0])
        normals = np.abs(faces.normals).mean(axis=0)
        normal = int(np.argmax(normals))
        if normal == self.axis:
            raise ValueError(f"{owner}: the port axis {'xyz'[self.axis]} is the sheet's normal; give an in-plane axis")
        across = 3 - normal - self.axis
        points = mesh.points[faces.nodes.reshape(-1)]
        extent = points.max(axis=0) - points.min(axis=0)
        area = float(faces.areas.sum())
        if abs(area - extent[self.axis] * extent[across]) > RECTANGLE_RTOL * area:
            raise ValueError(f"{owner}: the sheet must be a rectangle with sides along {'xyz'[self.axis]} and "
                             f"{'xyz'[across]} (area {area:.6g} m^2, bounding rectangle "
                             f'{extent[self.axis] * extent[across]:.6g} m^2)')
        if extent[normal] > plane_slack(mesh.bounds):
            raise ValueError(f'{owner}: the sheet is not planar')
        self.faces = faces
        self.length, self.width = float(extent[self.axis]), float(extent[across])

    def _vectors(self, fem):
        """(g, P) of the port on fem's dof map (cached per map)."""
        self._build(fem)
        if self._terms is None or self._terms[0] is not fem.dofs:
            direction = np.zeros(3)
            direction[self.axis] = float(self.sign)
            self._terms = (fem.dofs, *direction_terms(self.faces, fem.dofs, direction))
        return self._terms[1], self._terms[2]

    def _prepared(self, omega):
        if self._terms is None or self._omega != float(omega):
            raise RuntimeError(f"lumped port '{self.label}': used at omega {omega!r} before prepare")
        return self._terms[1], self._terms[2]

    # ---- DrivenBoundaryTerm3D ----
    def prepare(self, fem, omega) -> None:
        self._vectors(fem)
        self._omega = float(omega)

    def matrix(self, omega):
        _, projected = self._prepared(omega)
        scaled = projected.astype(np.complex128)
        scaled.data *= 1j * float(omega) * MU0 * self.length / (self.width * self.reference)
        return scaled

    def load(self, omega, excitation) -> np.ndarray:
        if int(excitation) != 0:
            raise ValueError(f"lumped port '{self.label}' has one excitation, got {excitation!r}")
        g, _ = self._prepared(omega)
        return (-1j * float(omega) * MU0 * self.source_voltage / (self.reference * self.width)) * g

    def voltage_current(self, e, driven) -> tuple:
        """(V [V], I [A]) of a full-numbering solution e; driven: this port's excitation drives e (V_src applied)."""
        g, _ = self._terms[1], self._terms[2]
        voltage = complex(-(g @ np.asarray(e)) / self.width)
        source = self.source_voltage if driven else 0.0
        return voltage, (source - voltage) / self.reference

    def wave_amplitudes(self, omega, e, excitation) -> np.ndarray:
        self._prepared(omega)
        voltage, current = self.voltage_current(e, excitation is not None)
        scale = 2.0 * math.sqrt(2.0 * self.reference.real)
        return np.array([(voltage - self.reference.conjugate() * current) / scale], dtype=np.complex128)

    def result(self, omega) -> dict:
        """impedance: the reference Z0 [ohm] (complex, (1,)); length L and width W [m] of the gap."""
        return {'impedance': np.array([self.reference]), 'length': self.length, 'width': self.width}

    def harmonic_twin(self):
        """self: its only frequency state is the prepared omega (fem_driven_terms3d "Generated harmonics")."""
        return self

    # ---- DrivenMonitor3D ----
    def record(self, fem, solve) -> None:
        """Port voltage and current of every column (the own excitation column with V_src applied)."""
        self._vectors(fem)
        own = self.excitation_labels()[0]
        voltages, currents = {}, {}
        for column, label in enumerate(solve.labels):
            voltages[label], currents[label] = self.voltage_current(solve.solutions[:, column], label == own)
        self.voltages[float(solve.omega)] = voltages
        self.currents[float(solve.omega)] = currents
