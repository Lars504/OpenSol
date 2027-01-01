"""WavePort3D: modal wave ports of the driven tetrahedral Nedelec solve (em_fdfd_3d on tetrahedra, frequency_domain):
port modes solved per frequency on the port face by physics.em.fem_modes, the modal boundary operator and loads on the
full 3D numbering, outgoing power waves, reference-plane shifts, power-voltage / power-current impedances, and the
power-wave renormalisation of an S matrix to reference impedances."""
# Geometry: a port is (a rectangle of) an outer mesh face whose boundary type is 'pmc' (natural: the port operator
# replaces it; pec / cpml faces would pin or absorb its dofs). Its triangles form fem.nedelec_faces3d.PortFace (2D mesh
# in (u, v, d) = ((d + 1) % 3, (d + 2) % 3, d)); triangles owned by PEC elements are PEC in the 2D solve. The 2D walls:
# where the port reaches a domain face, that face's type (pec, pmc; cpml = the 2D PML ring, which must then cover the
# whole 3D shell with its stretches: fem_modes.pml_ring and fem3d.pml_shell_3d grade alike, _with_shell_stretch hands
# the solved kappa over); elsewhere the port outline is a PEC wall (the industry-standard port rule: put the outline on
# conductors). Mirror and periodic faces touching the port are refused (open). Interior ports: a mesh plane strictly
# inside the window (its faces must cover the port exactly) with a PEC block behind every port triangle (opposite to
# inside); the port claims its face dofs off the 2D walls (claimed_dofs), so the backing block's PEC pinning leaves them
# free and the plane is a natural boundary of the active region that the port condition closes, exactly like an outer
# pmc face.
# Fields: modes of fem_modes travel +d (e^{-j beta d}); with the domain on either side, the incident mode (into the
# domain, xi = -n) has E_t = e_t and xi x H_t = d x h_t of the solver mode (a backward mode flips H_t and xi together),
# so every formula below uses the solver fields unchanged on both sides: |S11| = 1 for a shorted guide on either side.
# Port condition (exp(+j omega t), unconjugated Galerkin; fem_driven_terms3d header): the natural term of the weak form
# int W . (n x nu' curl E) dS = -j omega mu0 int W . (n x H) dS with H_t = sum_m (a_m - b_m) h_m, E_t = sum_m (a_m +
# b_m) e_m and the unconjugated orthogonality int (e_m x h_n) . d dS = N_m delta_mn (valid for lossy / PML modes):
#   u_m,i = int W_i . (d x h_m) dS,   a_m + b_m = -u_m^T e / N_m,   N_m = -u_m^T t_m (t_m: the 3D trace of e_m),
#   B = j omega mu0 sum_m u_m u_m^T / N_m,   f_j = -2 j omega mu0 a_j u_j,   b_m = -u_m^T e / N_m - a_m.
# Only the modelled modes carry the condition: other tangential fields see the natural (PMC-like) condition, so place
# ports where unmodelled modes have decayed (no absorbing tail term). B is dense on the port dofs but of rank n_modes:
# it goes to the core as low_rank (U = [u_m] on the port dofs, D = diag(j omega mu0 / N_m)), which borders the system
# with n_modes unknowns instead of storing the dense block, so the port size is bounded only by the face mesh (the
# border's pattern is fixed per mesh: cuDSS plan reuse across frequencies).
# Normalisation (|b|^2 = power): a propagating mode (|P| >= POWER_FLOOR x int |E||H|) is scaled to P = 1/2 Re int (e x
# h*) . d dS = 1 W (conjugated: power waves; for a lossless mode e_t and h_t are then real, so N = 2 and S is
# reciprocal), an evanescent one to |N| / 2 = 1 (its b is a field amplitude, carrying no real power). Phase: with an
# impedance line the line integral (voltage or current) is real positive, else at the first frequency int e . w dS with
# w = PHASE_WEIGHTS over the port rectangle (_weighted_field): the same sign on every mesh and on both ends of a guide
# (max |delta S| of the mesh refinement compares S over meshes; an edge coefficient has the sign of its edge); no
# parity lets it vanish. Below PHASE_MIN_SHARE of int |e||w| dS the largest 3D trace coefficient (lowest dof index
# among those within PHASE_TIE_RTOL of the largest) takes its place.
# Mode tracking: every later frequency solves n_modes + TRACK_EXTRA_MODES candidates and assigns them to the previous
# frequency's modes by the largest normalised |int e_prev . conj(e) dS| (Hungarian), keeping the previous order (so S
# rows / columns follow the physical mode through crossings) and, without an impedance line, turning each matched mode
# to a real positive overlap (sign / phase continuity); low overlaps and degenerate pairs warn (`warnings`). Tracking
# follows the solve order of the study's wavelength list: sort it for continuous curves.
# Reference shift d [m] (positive: the reference plane moves into the model, removing feed length): a load drives a = 1
# at the shifted plane (a = e^{gamma d} at the port, gamma = j beta) and b is reported there (b e^{gamma d}), so S_ij
# picks up e^{gamma_i d_i + gamma_j d_j}.
# Impedances (real, Re P = 1 W): power_voltage Z = |V|^2 / (2 P), V = int E . dl along the voltage line; power_current Z
# = 2 P / |I|^2, I = closed int H . dl around the current loop (counter-clockwise in (u, v)); NaN for evanescent modes.
# renormalize_scattering maps S of power-normalised single-mode ports with these impedances to reference impedances.
import math
from dataclasses import dataclass, replace

import numpy as np

from ...core.constants import C0, MU0
from ...core.model_check import STRICT, model_check_of
from ...fem.indicators import lagrange_at, nedelec_at
from ...fem.mesh import FACE_BITS
from ...fem.mesh3d import plane_slack
from ...fem.nedelec_faces3d import assemble_tangential_load, face_local_dofs, port_face_mesh, port_frame
from ...fem.quadrature3d import triangle_face_rule
from ...fem.sampling import PointLocator
from ..em.boundaries import BoundaryConfig
from ..em.fem_modes import (FEMModeMaterials, _faraday, fem_mode_layout, prepare_fem_modes, reshifted_fem_problem,
                            solve_fem_modes)
from ..em.guided_modes import complete_search
from .boundaries3d import AXES, MIRROR_TYPES_3D
from .fem_driven_terms3d import DrivenBoundaryTerm3D
from .fem_tensor3d import refuse_tensor_face

PORT_FACE_TYPE = 'pmc'        # boundary type a port face needs (natural: the port condition replaces it)
POWER_FLOOR = 1e-6            # |P| below this share of 1/2 int |e_u h_v| + |e_v h_u| dS: evanescent normalisation
# w = (c exp(p xi + q eta)) per component (c, p, q), xi and eta in 0 .. 1 over the port: the phase rule
PHASE_WEIGHTS = ((1.0, 1.0, 0.6), (0.8, 0.6, 1.0))
PHASE_MIN_SHARE = 1e-6        # a smaller |int e . w| is round-off: the largest trace coefficient fixes the phase
PHASE_TIE_RTOL = 1e-6         # trace coefficients this close to the largest tie; the lowest dof index wins
CONSISTENCY_RTOL = 1e-8       # N from the 2D fields vs -u^T t from the 3D trace (the dof map and quadrature agree)
LINE_SEGMENT_POINTS = 5       # Gauss-Legendre points per sub-interval of an impedance line
LINE_SUBINTERVALS = 64        # sub-intervals per straight impedance segment (piecewise polynomial E / H)
IMPEDANCE_DEFINITIONS = ('none', 'power_voltage', 'power_current')
COVERAGE_RTOL = 1e-9          # interior plane: port face area vs the rectangle / mesh cross-section (conformal plane)
TRACK_EXTRA_MODES = 2         # candidate modes solved beyond n_modes, so a crossing mode can be followed
TRACK_MIN_OVERLAP = 0.5       # normalised |overlap| with the previous frequency's mode below which it warns (new shape)
DEGENERATE_OVERLAP = 0.3      # a second candidate this close to a previous mode: degenerate pair warning
DEGENERATE_SPLIT = 1e-3       # |beta_i^2 - beta_j^2| / |beta_i^2| of two candidates below which they count degenerate
MAX_WARNINGS = 20             # kept per port (WavePort3D.warnings)
PORT_SIDES = ('lo', 'hi')
# 2D face -> (column of (u, v), side)
_PLANE_FACES = {'x_lo': (0, 'lo'), 'x_hi': (0, 'hi'), 'y_lo': (1, 'lo'), 'y_hi': (1, 'hi')}


def port_rule_degree(order) -> int:
    """Face rule degree of the port integrals: Nedelec degree + 2 (exact for e_t . (d x h) of the trace space)."""
    return int(order) + 2


@dataclass(frozen=True, eq=False)
class PortMode:
    """One normalised port mode at one omega (module header): beta [1/m] (Re > 0 propagating, Im < 0 decaying), n_eff,
    the port-dof vectors u (int W . (d x h)) and trace t (3D Nedelec coefficients of e_t), N = -u^T t, P [W] = 1/2 Re
    int (e x h*) . d dS, propagating, impedance [ohm] (NaN without a definition or for an evanescent mode), line
    integral (V [V] or I [A], 0 without a line)."""
    beta: complex
    n_eff: complex
    u: np.ndarray
    trace: np.ndarray
    norm: complex
    power: float
    propagating: bool
    impedance: float
    line_integral: complex
    field: np.ndarray         # complex (k, q, 2) e_t at the port rule points (u, v): overlaps of mode tracking


def _rephased(mode, phase) -> PortMode:
    """The PortMode times the unit phase (u, trace, field, line integral; N times phase^2; P unchanged)."""
    return replace(mode, u=mode.u * phase, trace=mode.trace * phase, field=mode.field * phase,
                   line_integral=mode.line_integral * phase, norm=mode.norm * phase ** 2)


WINDOW_OUTLINE_CONSEQUENCE = (
    'the port mode is solved with a metal wall on that outline while the 3D field continues into the PML: a mode with '
    'field there is distorted, so its n_eff, impedance and S-parameters are unreliable')


def port_boundary_config(port, boundary_config, model_check=STRICT) -> BoundaryConfig:
    """2D BoundaryConfig of the mode solve on a PortFace (module header: walls) with the CPML settings of the 3D
    BoundaryConfig3D; ValueError for a port touching a mirror / periodic face or entering a PML shell only partly; an
    outline on a PML window plane through model_check (a PEC wall there)."""
    mesh = port.face_set.mesh
    u, v, _ = port.frame
    low, high = port.mesh.points.min(axis=0), port.mesh.points.max(axis=0)
    bounds, window = mesh.bounds, mesh.window
    slack = plane_slack(bounds)
    kinds = {}
    for face, (column, side) in _PLANE_FACES.items():
        axis = (u, v)[column]
        name = f'{AXES[axis]}_{side}'
        kind = getattr(boundary_config, name)
        offset = 0 if side == 'lo' else 3
        extent = low[column] if side == 'lo' else high[column]
        reaches = abs(extent - bounds[axis + offset]) <= slack
        on_window = abs(extent - window[axis + offset]) <= slack
        ring = bool((port.mesh.pml_faces & FACE_BITS[face]).any())
        if kind == 'cpml':
            if ring and not reaches:
                raise ValueError(f'wave port: it ends inside the PML shell beyond {name}; extend it through the whole '
                                 'shell (whole face) or keep its outline inside the window')
            if not ring and on_window:
                model_check.refuse(f'wave port: its outline lies on the PML window plane of {name}, where the field '
                                   'continues into the shell; extend the port through the shell (whole face) or keep '
                                   'its outline on conductors inside the window', WINDOW_OUTLINE_CONSEQUENCE)
            kinds[face] = 'cpml' if ring else 'pec'
        elif reaches and (kind in MIRROR_TYPES_3D or kind == 'periodic'):
            raise ValueError(f'wave port: it touches the {kind} face {name}; ports on mirror or periodic faces are not '
                             'built (model the whole cross-section there)')
        else:
            kinds[face] = kind if reaches else 'pec'   # pec / pmc where the port reaches that face, else a PEC outline
    config = BoundaryConfig(**kinds)
    config.cpml_npml = int(boundary_config.cpml_npml)
    config.cpml_order = int(boundary_config.cpml_order)
    config.cpml_sigma_factor = float(boundary_config.cpml_sigma_factor)
    config.cpml_kappa_max = float(boundary_config.cpml_kappa_max)
    config.cpml_alpha_max = float(boundary_config.cpml_alpha_max)
    return config


def renormalize_scattering(s, impedances, reference) -> np.ndarray:
    """(n, n) complex S' of an S matrix of power-normalised single-mode ports with real port impedances (n,) [ohm] at
    real reference impedances (number or (n,)) [ohm]: S' = K (S - G) (I - G S)^-1 K^-1, G = diag((Z_r - Z) / (Z_r + Z)),
    K = diag((Z + Z_r) / (2 sqrt(Z Z_r))) (pseudo-waves of real impedances); ValueError for non-positive / non-finite
    impedances."""
    s = np.asarray(s, dtype=np.complex128)
    count = s.shape[0]
    if s.shape != (count, count):
        raise ValueError(f'renormalize_scattering: S must be square, got {s.shape}')
    impedance = np.asarray(impedances, dtype=np.float64).reshape(-1)
    target = np.broadcast_to(np.asarray(reference, dtype=np.float64), (count,))
    if impedance.shape != (count,):
        raise ValueError(f'renormalize_scattering: {impedance.size} impedances for {count} ports')
    if not (np.all(np.isfinite(impedance)) and np.all(impedance > 0.0) and np.all(np.isfinite(target))
            and np.all(target > 0.0)):
        raise ValueError(f'renormalize_scattering: impedances must be finite and > 0 ohm, got {impedance.tolist()} -> '
                         f'{target.tolist()}')
    gamma = (target - impedance) / (target + impedance)
    kappa = (impedance + target) / (2.0 * np.sqrt(impedance * target))
    shifted = s - np.diag(gamma)
    inverse = np.linalg.solve((np.eye(count) - gamma[:, None] * s).T, shifted.T).T   # shifted (I - G S)^-1
    return kappa[:, None] * inverse / kappa[None, :]


def column_impedances(terms, term_results):
    """(n,) float64 port impedances [ohm] of the S columns (excitation terms in order, a mode per column) when every
    excitation term is a WavePort3D with an impedance definition and finite impedances in term_results ({label:
    term.result(omega)}, e.g. a driven record's), else None (ScatteringResult3D.impedances, renormalize_scattering)."""
    owners = [term for term in terms if int(term.n_excitations) > 0]
    if not owners or not all(isinstance(term, WavePort3D) and term.impedance != 'none' for term in owners):
        return None
    values = np.concatenate([np.asarray(term_results[term.label]['impedance'], dtype=np.float64) for term in owners])
    return values if np.all(np.isfinite(values)) else None


def _plane_reference(port, bary) -> np.ndarray:
    """(k, q, 2) reference coordinates in each stored 2D triangle of face barycentrics (q, 3) in the ascending node
    order: (a, b, c) -> (L_b, L_c), swapped (b, a, c) -> (L_a, L_c) (nedelec_faces3d header)."""
    return np.where(port.swapped[:, None, None], bary[None, :, [0, 2]], bary[None, :, [1, 2]])


class WavePort3D(DrivenBoundaryTerm3D):
    """Wave port (module header) on an outer face 'x_lo' ... 'z_hi' (boundary type 'pmc'), or with face None on the
    interior plane x_axis = position (axis 0 / 1 / 2) backed by a PEC block on the side opposite to inside (+1: the
    mode launches toward +axis); bounds (u0, v0, u1, v1) [m] of a rectangle in port_frame of the axis (None: the whole
    face / plane), n_modes modes (n_eff_guess None: fem_modes' default shift), reference_shift [m], impedance 'none' /
    'power_voltage' (line ((u0, v0), (u1, v1)) [m]) / 'power_current' (line = the corners of the current loop
    rectangle); reference_impedance [ohm] (None: none) is read by the feature result's renormalisation; eigen_solver
    None = the FEMPhysics3D's eigen runtime; model_check None = the FEMPhysics3D's (port_boundary_config). Modes are
    tracked across frequencies (module header); `warnings` lists tracking warnings."""
    record_names = ('_pending_warnings',)

    def __init__(self, label, face=None, bounds=None, n_modes=1, n_eff_guess=None, reference_shift=0.0,
                 impedance='none', line=None, reference_impedance=None, eigen_solver=None, axis=None, position=None,
                 inside=None, model_check=None):
        self._arguments = dict(face=face, bounds=bounds, n_modes=n_modes, n_eff_guess=n_eff_guess,
                               reference_shift=reference_shift, impedance=impedance, line=line,
                               reference_impedance=reference_impedance, eigen_solver=eigen_solver, axis=axis,
                               position=position, inside=inside, model_check=model_check)   # harmonic_twin
        self._model_check = model_check
        self.interior = face is None
        if self.interior:
            if axis not in (0, 1, 2) or position is None or inside not in (1, -1):
                raise ValueError(f"wave port '{label}': an interior port needs axis 0 / 1 / 2, a position and inside "
                                 f'+1 / -1, got {axis!r}, {position!r}, {inside!r}')
        else:
            if face not in ('x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi'):
                raise ValueError(f"wave port '{label}': face must be one of x_lo .. z_hi, got {face!r}")
            if axis is not None or position is not None or inside is not None:
                raise ValueError(f"wave port '{label}': give a face or (axis, position, inside), not both")
        if isinstance(n_modes, bool) or not isinstance(n_modes, (int, np.integer)) or n_modes < 1:
            raise ValueError(f"wave port '{label}': n_modes must be an integer >= 1, got {n_modes!r}")
        if impedance not in IMPEDANCE_DEFINITIONS:
            raise ValueError(f"wave port '{label}': impedance must be one of {IMPEDANCE_DEFINITIONS}, got "
                             f'{impedance!r}')
        if (impedance == 'none') != (line is None):
            raise ValueError(f"wave port '{label}': an impedance definition needs its line, and a line its definition")
        self.label = str(label)
        self.face = face
        self.axis = int(axis) if self.interior else AXES.index(face[0])
        self.side = None if self.interior else face[2:]
        self.position = None if position is None else float(position)
        self.inside = None if inside is None else int(inside)
        self.bounds = None if bounds is None else tuple(float(value) for value in bounds)
        self._n_modes = int(n_modes)
        self.n_eff_guess = None if n_eff_guess is None else complex(n_eff_guess)
        self.reference_shift = float(reference_shift)
        if not math.isfinite(self.reference_shift):
            raise ValueError(f"wave port '{label}': reference_shift must be finite [m]")
        self.impedance = impedance
        self.line = None if line is None else np.asarray(line, dtype=np.float64).reshape(2, 2)
        self.reference_impedance = None if reference_impedance is None else float(reference_impedance)
        if self.reference_impedance is not None and not (math.isfinite(self.reference_impedance)
                                                         and self.reference_impedance > 0.0):
            raise ValueError(f"wave port '{label}': reference_impedance must be finite and > 0 ohm")
        self.eigen_solver = eigen_solver
        self.port = None            # PortFace (built at the first prepare; the mesh does not change)
        self.port_dofs = None       # sorted int64 3D dofs of the port face
        self._plane_config = None   # 2D BoundaryConfig of the mode solve
        self._layouts = {}          # PEC triangle mask bytes -> FEMModeLayout
        self._line_points = None    # (points (p, 2), dl vectors (p, 2), fem.sampling Location) of the line / loop
        self._tracked = None        # (layout, [PortMode], [FEMMode]) of the last solve: tracking, ARPACK start vector
        self._weights = None        # (k, q) rule weights x areas of the port face (overlaps)
        self._state = None          # (omega, [PortMode], (U CSC, D) low-rank B) of the last prepare
        self.warnings = []          # mode-tracking warnings (newest last, at most MAX_WARNINGS)
        self._pending_warnings = []   # raised since the last take_warnings (the study log per frequency)

    @property
    def n_excitations(self) -> int:
        return self._n_modes

    # ---- geometry (once per mesh) ----
    def _build(self, fem):
        mesh = fem.mesh
        if self.interior:
            port = self._interior_port(mesh)
        else:
            kind = getattr(fem.boundary_config, self.face)
            if kind != PORT_FACE_TYPE:
                raise ValueError(f"wave port '{self.label}' on {self.face}: the face is {kind}; a port face must be "
                                 f"{PORT_FACE_TYPE} (the port condition replaces that natural one)")
            offset = 0 if self.side == 'lo' else 3
            position = float(mesh.window[self.axis + offset])
            if abs(position - mesh.bounds[self.axis + offset]) > plane_slack(mesh.bounds):
                raise ValueError(f"wave port '{self.label}': the mesh extends beyond the window at {self.face} (a PML "
                                 'shell there); a port face needs the mesh to end on it')
            port = port_face_mesh(mesh, self.axis, position, bounds=self.bounds)
        port_dofs = np.unique(face_local_dofs(port.face_set, fem.dofs))
        check = model_check_of(fem) if self._model_check is None else self._model_check
        self._plane_config = port_boundary_config(port, fem.boundary_config, check)
        self.port, self.port_dofs = port, port_dofs
        self._weights = port.face_set.rule_points(port_rule_degree(fem.element_order))[1]
        if self.line is not None:
            points, vectors = self._line_quadrature()
            location = PointLocator(port.mesh, geometry_order=1).locate(points)
            if not location.found.all():
                raise ValueError(f"wave port '{self.label}': {int((~location.found).sum())} impedance line points lie "
                                 'outside the port face')
            self._line_points = (points, vectors, location)

    def _interior_port(self, mesh):
        """PortFace of an interior plane: strictly inside the window along the axis, its faces covering the rectangle
        (or the mesh cross-section) exactly (a plane the mesh does not follow is refused)."""
        window, bounds = mesh.window, mesh.bounds
        slack = plane_slack(bounds)
        name = AXES[self.axis]
        if not window[self.axis] + slack < self.position < window[3 + self.axis] - slack:
            raise ValueError(f"wave port '{self.label}': the interior plane {name} = {self.position:.6g} m must lie "
                             f'strictly inside the window along {name}; use a port on the outer face there')
        port = port_face_mesh(mesh, self.axis, self.position, bounds=self.bounds, inside=self.inside)
        u, v = port_frame(self.axis)
        if self.bounds is None:
            expected = (bounds[3 + u] - bounds[u]) * (bounds[3 + v] - bounds[v])
        else:
            expected = (self.bounds[2] - self.bounds[0]) * (self.bounds[3] - self.bounds[1])
        area = float(port.face_set.areas.sum())
        if abs(area / expected - 1.0) > COVERAGE_RTOL:
            raise ValueError(f"wave port '{self.label}': mesh faces cover {area:.6g} of the {expected:.6g} m^2 port on "
                             f'{name} = {self.position:.6g} m: the mesh does not follow that plane (builtin: a node '
                             'plane, e.g. a box object face; gmsh: a face of a geometry object)')
        return port

    def _check_backing(self, pec):
        """ValueError unless the element behind every port triangle (opposite to inside) is a perfect conductor."""
        faces = self.port.face_set
        pairs = faces.mesh.face_elements[faces.faces].astype(np.int64)
        back = np.where(pairs[:, 0] == faces.elements, pairs[:, 1], pairs[:, 0])
        open_back = (back < 0) | ~pec[np.maximum(back, 0)]
        if open_back.any():
            raise ValueError(f"wave port '{self.label}': {int(open_back.sum())} of {len(faces)} port triangles have no "
                             'perfect conductor behind them; an interior port needs a pec_domain block on the side '
                             'opposite to its direction')

    def claimed_dofs(self, fem):
        """Interior port: the port-face dofs of non-PEC triangles off the 2D walls (fem_driven_terms3d header: free
        although the backing PEC block touches them); None for an outer-face port."""
        if not self.interior:
            return None
        if self.port is None:
            self._build(fem)
        pec = np.asarray(fem.pec_elements(), dtype=bool)
        self._check_backing(pec)
        faces, plane = self.port.face_set, self.port.mesh
        live = ~pec[faces.elements]
        local = np.unique(face_local_dofs(faces, fem.dofs)[live])
        pairs = plane.edge_elements
        live_sides = live[pairs[:, 0]].astype(np.int64) + np.where(pairs[:, 1] >= 0, live[np.maximum(pairs[:, 1], 0)],
                                                                   False)
        walls = self.port.edges[live_sides < 2].astype(np.int64)   # 2D walls: the outline and PEC triangle edges
        wall_dofs = walls if fem.dofs.order == 1 else np.concatenate([2 * walls, 2 * walls + 1])
        return np.setdiff1d(local, wall_dofs)

    def clear(self):
        """PerSolveRecords.clear; the next solve ranks its modes instead of following the last ones."""
        super().clear()
        self._tracked = self._state = None

    def _warn(self, text) -> None:
        self.warnings.append(text)
        del self.warnings[:-MAX_WARNINGS]
        self._pending_warnings.append(text)

    def _line_quadrature(self) -> tuple:
        """(points (p, 2), dl vectors (p, 2)) [m] of the voltage line or of the counter-clockwise current loop."""
        start, end = self.line
        if self.impedance == 'power_voltage':
            segments = [(start, end)]
        else:
            (u0, v0), (u1, v1) = np.minimum(start, end), np.maximum(start, end)
            if not (u1 > u0 and v1 > v0):
                raise ValueError(f"wave port '{self.label}': the current loop corners must span a rectangle")
            corners = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1], [u0, v0]])
            segments = list(zip(corners[:-1], corners[1:]))
        nodes, weights = np.polynomial.legendre.leggauss(LINE_SEGMENT_POINTS)
        steps = (np.arange(LINE_SUBINTERVALS)[:, None] + 0.5 * (nodes[None, :] + 1.0)).ravel() / LINE_SUBINTERVALS
        step_weights = np.tile(0.5 * weights, LINE_SUBINTERVALS) / LINE_SUBINTERVALS
        points, vectors = [], []
        for first, second in segments:
            if not np.linalg.norm(second - first) > 0.0:
                raise ValueError(f"wave port '{self.label}': the impedance line has zero length")
            points.append(first[None, :] + steps[:, None] * (second - first)[None, :])
            vectors.append(step_weights[:, None] * (second - first)[None, :])
        return np.concatenate(points), np.concatenate(vectors)

    # ---- per frequency ----
    def prepare(self, fem, omega) -> None:
        """Port face (first call), 2D materials of the inside elements at omega, n_modes modes by fem_modes,
        normalisation, u / t vectors and the port operator (module header)."""
        omega = float(omega)
        if self.port is None:
            self._build(fem)
        port = self.port
        eps, inverse_mu, pec = fem.element_materials(omega)
        pec = np.asarray(pec, dtype=bool)
        if self.interior:
            self._check_backing(pec)
        pec_plane = np.asarray(port.element_values(pec), dtype=bool)
        if pec_plane.all():
            raise ValueError(f"wave port '{self.label}': every port triangle belongs to a perfect conductor")
        owners = np.asarray(port.face_set.elements, dtype=np.int64)
        refuse_tensor_face(model_check_of(fem), fem, owners[~pec[owners]], omega, f"wave port '{self.label}'",
                           key=('wave port tensor permittivity', self.label), normal_axis=port.frame[2])
        tensors = fem.element_tensors(omega)   # the entry between u and v: fem_modes takes it (fem_tensor3d header)
        in_plane = None if tensors is None else tensors.in_plane_shear(owners, port.frame[2])
        if in_plane is not None:
            in_plane = np.where(pec_plane, 0.0, in_plane)
        components = port.frame_components(np.asarray(eps, dtype=np.complex128))
        mu = np.ones(len(pec_plane), dtype=np.complex128)
        live_inverse = np.asarray(port.element_values(np.asarray(inverse_mu, dtype=np.complex128)))[~pec_plane]
        mu[~pec_plane] = 1.0 / live_inverse
        for column in range(3):
            components[pec_plane, column] = 1.0
        materials = FEMModeMaterials(eps_xx=components[:, 0], eps_yy=components[:, 1], eps_zz=components[:, 2], mu=mu,
                                     pec=pec_plane, eps_xy=in_plane)
        key = pec_plane.tobytes()
        layout = self._layouts.get(key)
        if layout is None:
            layout = fem_mode_layout(port.mesh, fem.element_order, self._plane_config, pec=pec_plane)
            self._layouts[key] = layout
        dofs = layout
        layout = self._with_shell_stretch(layout, fem.shell_at(omega))
        tracked = self._tracked if self._tracked is not None and self._tracked[0] is dofs else None
        eigen_solver = fem.eigen_solver if self.eigen_solver is None else self.eigen_solver
        solve = solve_fem_modes(layout, materials, omega, self._n_modes + TRACK_EXTRA_MODES,
                                n_eff_guess=self.n_eff_guess, start_vector=None if tracked is None else tracked[2],
                                eigen_solver=eigen_solver)
        if len(solve.modes) < self._n_modes:   # modes of the absorbing layer took the places: search further down
            problem = prepare_fem_modes(layout, materials, omega, self.n_eff_guess)
            solve, _ = complete_search(solve, self._n_modes, None, lambda index, count: solve_fem_modes(
                layout, materials, omega, count + TRACK_EXTRA_MODES, eigen_solver=eigen_solver,
                problem=reshifted_fem_problem(problem, index)), guided_only=False)
        if len(solve.modes) < self._n_modes:
            raise ValueError(f"wave port '{self.label}': the mode solve found {len(solve.modes)} of {self._n_modes} "
                             f"modes at {omega / (2.0 * math.pi):.6g} Hz ({'; '.join(solve.info['warnings'])}); set "
                             'n_eff_guess near the wanted modes or lower n_modes')
        candidates = [self._port_mode(fem, layout, mode, mu, omega) for mode in solve.modes]
        if tracked is None:   # first frequency (or a new PEC layout): the ranking, deterministic phases
            order = list(range(self._n_modes))
        else:
            order, candidates = self._track(tracked[1], candidates, omega)
        modes = [candidates[index] for index in order]
        self._tracked = (dofs, modes, [solve.modes[index] for index in order])
        self._state = (omega, modes, self._operator(fem, modes, omega))

    def _with_shell_stretch(self, layout, shell):
        """The plane's layout with the 3D shell's own stretch in its ring: the field crosses the port without a step."""
        kappa = {face: shell.kappa_max[f'{AXES[self.port.frame[column]]}_{side}']
                 for face, (column, side) in _PLANE_FACES.items()}
        return replace(layout, ring=replace(layout.ring, kappa_max=kappa))

    def _track(self, previous, candidates, omega) -> tuple:
        """(candidate index per previous mode, candidates with continuous phases): the assignment maximising the
        normalised |int e_prev . conj(e_cand) dS| (Hungarian), each matched candidate turned to a real positive overlap
        with its previous mode unless an impedance line fixes its phase; warnings for low overlaps (a new mode shape)
        and degenerate pairs (two candidates close to one previous mode)."""
        from scipy.optimize import linear_sum_assignment
        weights = self._weights

        def inner(first, second):
            return complex(np.sum(np.einsum('kqc,kqc->kq', first.field, np.conj(second.field)) * weights))

        previous_norms = np.sqrt([inner(mode, mode).real for mode in previous])
        candidate_norms = np.sqrt([inner(mode, mode).real for mode in candidates])
        overlap = np.array([[inner(candidate, mode) for candidate in candidates] for mode in previous])
        overlap /= previous_norms[:, None] * candidate_norms[None, :]
        magnitude = np.abs(overlap)
        rows, columns = linear_sum_assignment(-magnitude)
        order = [int(column) for _, column in sorted(zip(rows, columns))]
        candidates = list(candidates)
        frequency = omega / (2.0 * math.pi)
        for index, column in enumerate(order):
            if magnitude[index, column] < TRACK_MIN_OVERLAP:
                self._warn(f"wave port '{self.label}' at {frequency:.6g} Hz: mode {index + 1} overlaps its previous "
                           f'shape by only {magnitude[index, column]:.3g} (a mode crossing or a new mode; check '
                           'n_modes and the frequency step)')
            others = np.delete(magnitude[index], column)
            squared = np.array([candidate.beta ** 2 for candidate in candidates])
            split = np.abs(np.delete(squared, column) - squared[column]) / max(abs(squared[column]), 1e-300)
            if (others.size and others.max() > DEGENERATE_OVERLAP) or (split.size and split.min() < DEGENERATE_SPLIT):
                self._warn(f"wave port '{self.label}' at {frequency:.6g} Hz: mode {index + 1} may mix with another "
                           f'mode (overlap {others.max(initial=0.0):.2g}, beta^2 split '
                           f'{split.min(initial=math.inf):.2g}); make the cross-section asymmetric or include both '
                           'modes')
            if self.line is None and magnitude[index, column] > 0.0:
                phase = np.conj(overlap[index, column]) / magnitude[index, column]
                candidates[column] = _rephased(candidates[column], phase)
        return order, candidates

    def _mode_fields(self, layout, mode, mu, omega, elements, reference, points) -> tuple:
        """(e (m, q, 2), h (m, q, 2)) complex in-plane fields of a FEMMode at per-triangle reference points of 2D
        triangles `elements` (m,) with their (u, v) points (m, q, 2); 0 on PEC triangles (outside the layout)."""
        e_field = np.zeros(reference.shape, dtype=np.complex128)
        h_field = np.zeros(reference.shape, dtype=np.complex128)
        live = layout.nedelec.element_position[elements] >= 0
        if not live.any():
            return e_field, h_field
        rows = elements[live]
        n_tangential = layout.nedelec.n_dofs
        e_t, curl = nedelec_at(layout.nedelec, mode.coefficients[:n_tangential], rows, reference[live])
        e_z, grad_z = lagrange_at(layout.lagrange, mode.coefficients[n_tangential:], rows, reference[live])
        s_x, s_y = layout.ring.stretch(points[live], omega)
        element_mu = mu[rows][:, None]
        fields = _faraday(e_t, curl, e_z, grad_z, mode.beta, omega,
                          (element_mu * s_y / s_x, element_mu * s_x / s_y, element_mu * s_x * s_y))
        e_field[live] = e_t
        h_field[live, :, 0] = fields['hx']
        h_field[live, :, 1] = fields['hy']
        return e_field, h_field

    def _line_integral(self, layout, mode, mu, omega) -> complex:
        """V = int E . dl (power_voltage) or I = closed int H . dl (power_current) of a FEMMode (raw scale)."""
        points, vectors, location = self._line_points
        e_field, h_field = self._mode_fields(layout, mode, mu, omega, location.element,
                                             location.reference[:, None, :], points[:, None, :])
        field = e_field if self.impedance == 'power_voltage' else h_field
        return complex(np.einsum('pc,pc->', field[:, 0, :], vectors))

    def _port_mode(self, fem, layout, mode, mu, omega) -> PortMode:
        """PortMode of a FEMMode: fields at the face rule points, N, P, u, t, normalisation and phase (module
        header)."""
        port, faces = self.port, self.port.face_set
        rule_degree = port_rule_degree(fem.element_order)
        bary, _ = triangle_face_rule(rule_degree)
        points, weights = faces.rule_points(rule_degree)
        u_axis, v_axis, _ = port.frame
        e_field, h_field = self._mode_fields(layout, mode, mu, omega, np.arange(len(faces)),
                                             _plane_reference(port, bary), points[..., [u_axis, v_axis]])
        cross = e_field[..., 0] * h_field[..., 1] - e_field[..., 1] * h_field[..., 0]
        norm = complex(np.sum(cross * weights))
        power = 0.5 * float(np.real(np.sum((e_field[..., 0] * np.conj(h_field[..., 1])
                                            - e_field[..., 1] * np.conj(h_field[..., 0])) * weights)))
        magnitude = 0.5 * float(np.sum((np.abs(e_field[..., 0] * h_field[..., 1])
                                        + np.abs(e_field[..., 1] * h_field[..., 0])) * weights))
        d_cross_h = np.stack([-h_field[..., 1], h_field[..., 0]], axis=-1)            # d x h in (u, v)
        u = assemble_tangential_load(faces, fem.dofs, port.vectors_3d(d_cross_h), degree=rule_degree)[self.port_dofs]
        trace = port.trace_coefficients(fem.dofs, layout.nedelec,
                                        mode.coefficients[:layout.nedelec.n_dofs])[self.port_dofs]
        check = -complex(u @ trace)
        if not abs(check - norm) <= CONSISTENCY_RTOL * max(abs(norm), magnitude):
            raise AssertionError(f"wave port '{self.label}': N = {norm:.6g} from the 2D fields but -u^T t = "
                                 f'{check:.6g} from the 3D trace (port dof map / quadrature mismatch)')
        propagating = abs(power) >= POWER_FLOOR * magnitude
        scale_basis = abs(power) if propagating else 0.5 * abs(norm)
        if not scale_basis > 0.0:
            raise ValueError(f"wave port '{self.label}': a port mode carries no field on the port face")
        line_integral = 0j if self._line_points is None else self._line_integral(layout, mode, mu, omega)
        reference = line_integral
        if not abs(reference) > 0.0:
            reference = (self._weighted_field(e_field, weights, points[..., [u_axis, v_axis]])
                         or self._largest_coefficient(trace))
        factor = (np.conj(reference) / abs(reference)) / math.sqrt(scale_basis)
        u, trace, line_integral = u * factor, trace * factor, line_integral * factor
        norm, power = norm * factor ** 2, power * abs(factor) ** 2
        impedance = math.nan
        if propagating and power < 0.0:   # the formulas take the incident wave as power into the model
            self._warn(f"wave port '{self.label}': mode n_eff {complex(mode.n_eff):.6g} at omega {omega:.6g} rad/s "
                       'carries its power toward -d (a backward wave or a PML-ring mode): its S entries are not power '
                       'waves and it gets no impedance (no renormalisation)')
        elif propagating and self.impedance == 'power_voltage':
            impedance = abs(line_integral) ** 2 / (2.0 * power)
        elif propagating and self.impedance == 'power_current':
            impedance = 2.0 * power / abs(line_integral) ** 2
        return PortMode(beta=complex(mode.beta), n_eff=complex(mode.n_eff), u=u, trace=trace, norm=complex(norm),
                        power=power, propagating=bool(propagating), impedance=float(impedance),
                        line_integral=complex(line_integral), field=e_field * factor)

    @staticmethod
    def _weighted_field(e_field, weights, points) -> complex:
        """int e . w dS of the phase rule (module header) from e, weights and (u, v) at the face rule points; 0 below
        PHASE_MIN_SHARE."""
        flat = points.reshape(-1, 2)
        low, high = flat.min(axis=0), flat.max(axis=0)
        xi, eta = np.moveaxis((points - low) / (high - low), -1, 0)
        products = np.stack([scale * np.exp(p * xi + q * eta) * weights * e_field[..., axis]
                             for axis, (scale, p, q) in enumerate(PHASE_WEIGHTS)])
        integral = complex(products.sum())
        return integral if abs(integral) > PHASE_MIN_SHARE * float(np.abs(products).sum()) else 0j

    @staticmethod
    def _largest_coefficient(trace) -> complex:
        """The trace coefficient of the phase rule: the lowest index within PHASE_TIE_RTOL of the largest |t|."""
        magnitude = np.abs(trace)
        largest = float(magnitude.max())
        if not largest > 0.0:
            raise ValueError('wave port: a port mode has a zero trace on the port face')
        return complex(trace[int(np.flatnonzero(magnitude >= (1.0 - PHASE_TIE_RTOL) * largest)[0])])

    def _operator(self, fem, modes, omega):
        """(U CSC complex128 (n_dofs, n_modes), D (n_modes,)) of B = U diag(D) U^T = j omega mu0 sum_m u_m u_m^T / N_m:
        U holds u_m on the port dofs (every port dof stored: the pattern is fixed per mesh)."""
        import scipy.sparse
        port_dofs = self.port_dofs
        count = port_dofs.size
        vectors = np.stack([mode.u for mode in modes], axis=1)                       # (p, n_modes)
        weights = np.array([1j * omega * MU0 / mode.norm for mode in modes], dtype=np.complex128)
        n_dofs = fem.dofs.n_dofs
        indptr = np.arange(0, count * len(modes) + 1, count, dtype=np.int64)
        indices = np.tile(port_dofs.astype(np.int64), len(modes))
        columns = scipy.sparse.csc_matrix((np.ascontiguousarray(vectors.T.ravel(), dtype=np.complex128), indices,
                                           indptr), shape=(n_dofs, len(modes)))
        return columns, weights

    def _prepared(self, omega) -> list:
        if self._state is None or self._state[0] != float(omega):
            raise RuntimeError(f"wave port '{self.label}': used at omega {omega!r} before prepare(fem, omega)")
        return self._state[1]

    def _shift(self, mode) -> complex:
        """e^{gamma d} of the reference shift (gamma = j beta)."""
        return complex(np.exp(1j * mode.beta * self.reference_shift))

    # ---- DrivenBoundaryTerm3D ----
    def matrix(self, omega):
        return None   # low_rank gives B

    def low_rank(self, omega):
        """(U, D) of B (module header): the core borders the system with one unknown per mode."""
        self._prepared(omega)
        return self._state[2]

    def take_warnings(self) -> list:
        """Mode-tracking warnings raised since the last call (study log, per frequency)."""
        pending, self._pending_warnings = self._pending_warnings, []
        return pending

    def load(self, omega, excitation) -> np.ndarray:
        modes = self._prepared(omega)
        mode = modes[int(excitation)]
        result = np.zeros(self._state[2][0].shape[0], dtype=np.complex128)
        result[self.port_dofs] = -2j * float(omega) * MU0 * self._shift(mode) * mode.u
        return result

    def wave_amplitudes(self, omega, e, excitation) -> np.ndarray:
        modes = self._prepared(omega)
        local = np.asarray(e, dtype=np.complex128)[self.port_dofs]
        amplitudes = np.empty(len(modes), dtype=np.complex128)
        for index, mode in enumerate(modes):
            incident = self._shift(mode) if excitation is not None and index == int(excitation) else 0.0
            amplitudes[index] = (-(mode.u @ local) / mode.norm - incident) * self._shift(mode)
        return amplitudes

    def result(self, omega) -> dict:
        """Per mode (arrays over the modes): beta [1/m], n_eff, power [W], propagating (1 / 0), impedance [ohm] (NaN:
        none), line_integral (V or A)."""
        modes = self._prepared(omega)
        return {'beta': np.array([mode.beta for mode in modes]), 'n_eff': np.array([mode.n_eff for mode in modes]),
                'power': np.array([mode.power for mode in modes]),
                'propagating': np.array([float(mode.propagating) for mode in modes]),
                'impedance': np.array([mode.impedance for mode in modes]),
                'line_integral': np.array([mode.line_integral for mode in modes])}

    @property
    def modes(self) -> list:
        """PortModes of the last prepare ([] before)."""
        return [] if self._state is None else list(self._state[1])

    def harmonic_twin(self):
        """A new port of the same settings and label (fem_driven_terms3d "Generated harmonics"): its own modes and
        mode tracking at the harmonic frequencies."""
        return WavePort3D(self.label, **self._arguments)

    @property
    def inward_direction(self) -> int:
        """+1 / -1: the axis direction pointing into the domain (outer face lo: +1, hi: -1; interior: inside)."""
        if self.interior:
            return self.inside
        return 1 if self.side == 'lo' else -1

    def propagation_vector(self, omega, mode=0) -> np.ndarray:
        """(3,) float64 Re(beta) of mode `mode` (0-based) times the inward unit normal [rad/m] (the beam-envelope wave
        vector, fem_envelope3d); the port must be prepared at omega; ValueError for a mode the port does not model or
        an evanescent one."""
        modes = self._prepared(omega)
        if not 0 <= int(mode) < len(modes):
            raise ValueError(f"wave port '{self.label}': mode {int(mode) + 1} requested, the port models {len(modes)}")
        chosen = modes[int(mode)]
        if not chosen.propagating or not chosen.beta.real > 0.0:
            raise ValueError(f"wave port '{self.label}': mode {int(mode) + 1} is evanescent at "
                             f'{2.0 * math.pi * C0 / float(omega):.6g} m (beta = {chosen.beta:.6g}); no '
                             'beam-envelope wave vector')
        vector = np.zeros(3)
        vector[self.axis] = self.inward_direction * float(chosen.beta.real)
        return vector


def port_plane_axes(face) -> tuple:
    """(u, v) axis names of the port rectangle / line coordinates on an outer face ('x_lo' -> ('y', 'z'))."""
    u, v = port_frame(AXES.index(face[0]))
    return AXES[u], AXES[v]
