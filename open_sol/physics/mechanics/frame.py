"""Plane and space frames (type frame, definition_frame.py): straight members joined at nodes on a 2D model (plane
frame: u_x, u_y and the rotation theta_z per node) or a 3D model (space frame: three translations and three rotations
per node), two-node Euler-Bernoulli / Timoshenko frame elements (axial E A, St Venant torsion G J, bending about the
local y and z axes) or axial-only truss members, end releases by static condensation, nodal / interior supports and
springs, nodal, distributed and self-weight loads; stationary, eigenfrequency (consistent mass), linear_buckling
(geometric stiffness of the static axial forces; loads that stay constant: buckling_loads.py), time_dependent and
frequency_response (line_dynamics.py) studies; static large rotations (setting large_rotation) in
frame_large_rotation.py, with stops and springs of a given force-travel curve in frame_links.py, their load path
(load_path study) in load_path.py. Host numpy / scipy (SuperLU)."""
# Geometry. Members come from the features (drawn line objects, member tables) as straight segments in model
# coordinates [m] (2D: z = 0). Member ends closer than NODE_TOLERANCE x the frame size are one node; a node (a member
# end or a support / load / probe point) on the inside of another member splits it there (a T joint, an interior
# support); members crossing elsewhere are not joined. Each member segment between nodes takes n_elements elements.
# Local axes per element: e1 along the member (start -> end); plane frames e3 = global z, e2 = e3 x e1; space frames
# e2 = the member's reference vector made normal to e1 (a member parallel to it takes global z, or global x when it lies
# along z), e3 = e1 x e2. Local dofs per node (u, v, w, theta_x, theta_y, theta_z) along (e1, e2, e3); theta_z = dv/dx,
# theta_y = -dw/dx (right-hand rule). Bending in the e1-e2 plane uses I_z and the shear area A_y (Timoshenko phi_y = 12
# E I_z / (G A_y h^2)), in the e1-e3 plane I_y and A_z; torsion G J; the consistent mass has rho A (Hermite cubic in
# bending, linear axially), the torsional inertia rho (I_y + I_z) and, with rotary_inertia, rho I_y / rho I_z; the
# geometric stiffness per axial force N (tension > 0) is the Hermite form in both planes plus N (I_y + I_z) / (A h) on
# the twist. Timoshenko mass and geometric stiffness are the Hermite forms (as the beam type).
# Section forces at a station x of an element (local axes; s = K_e u_e - f_e the force the start node exerts on the
# element, q the uniform load per length): N = -s_u - q_x x (tension > 0), V_y = s_v + q_y x = dM_z/dx, V_z = s_w +
# q_z x = -dM_y/dx, T = -s_theta_x = G J dtheta_x/dx, M_y = -s_theta_y - x s_w - q_z x^2 / 2 = E I_y dtheta_y/dx, M_z =
# -s_theta_z + x s_v + q_y x^2 / 2 = E I_z dtheta_z/dx: exact for nodal and uniform member loads (2D: N, V_y, M_z as
# the beam type's N, V, M). Element loads are (m, 6): q along global x, y, z and the thermal resultants N_th, M_y,th,
# M_z,th in local axes (line_thermal.py; trusses: N_th only), whose end vectors go through the condensation too.
# Releases: 'pinned' frees the bending moments (theta_y, theta_z) at a member end: the element is condensed (T_c = [I;
# -K_rr^-1 K_ra], K_c = T_c^T K T_c, same for M, K_G and the loads) and the released rotations are recovered for the
# end forces. Truss members carry E A only (consistent translational mass, string geometric stiffness N / h) and are
# one element. A node every element end of which is rotation-free (truss ends; pinned ends of a plane frame) has its
# rotations held at zero (they are decoupled); a nodal moment there raises. Mechanisms: an unsupported connected part,
# a dof with no stiffness or a singular K factor (near-zero pivot) raises with the nodes the mechanism moves.
import math
import time
from dataclasses import dataclass

import numpy as np

from ...core.constants import DTYPE, TENSOR_MESH
from ...core.model_check import model_check_of
from ...core.monitors import FieldProbe
from ...core.renderer import FieldInfo, PhysicsRenderer
from ...core.solver_base import ONE_LONG_STEP, PhysicsSolver, quasi_static_step
from ...model.schema import FREQUENCY_RESPONSE_STUDY
from ...solvers.block_krylov import self_adjoint_pairs
from .beam import THEORIES, TIME_INTEGRATIONS, BeamEigenSolve, BeamResonance
from .buckling import MU_FLOOR, BucklingMode, BucklingSolve
from .buckling_loads import SplitLoads, require_stable, split_pencil
from .final_temperature import FinalTemperature
from .frame_links import GROUND_LINK, NODE_LINK, FrameLink, LinkSet
from .line_dynamics import DRIVING, EVERY, PRESTRESS_SOURCES, LineFrequencyResponse, prestressed_stiffness, takes
from .line_settlement import settled_displacement, static_only
from .line_thermal import EXPANSION_ARRAYS, TEMPERATURE_SLOT, LineTemperature, end_vectors, material_cells
from .load_path import SCALE_LOADS, SCALE_TEMPERATURE, LoadPathFollowing, checked_scales
from .materials import LOSS_ARRAYS
from .plate_shell_dynamics import (KEPT_STEP_FACTORS, check_structure_poisson, checked_rayleigh, equilibrated_superlu,
                                   kept_step_size, pivot_ratio, validated_check)
from .reaction_history import record_reactions

MEMBER_KINDS = ('beam', 'truss')
RELEASES = ('rigid', 'pinned')
GLOBAL_COMPONENTS = ('x', 'y', 'z', 'rotation_x', 'rotation_y', 'rotation_z')
PLANE_COMPONENTS = (0, 1, 5)            # of the six global components: u_x, u_y, theta_z
SPACE_COMPONENTS = (0, 1, 2, 3, 4, 5)
FORCE_NAMES = ('F_x', 'F_y', 'F_z', 'M_x', 'M_y', 'M_z')
FORCE_UNITS = ('N', 'N', 'N', 'N*m', 'N*m', 'N*m')
DISPLACEMENT_NAMES = ('u_x', 'u_y', 'u_z', 'rotation_x', 'rotation_y', 'rotation_z')
DISPLACEMENT_UNITS = ('m', 'm', 'm', 'rad', 'rad', 'rad')
SECTION_FORCE_NAMES = ('axial_force', 'shear_force_y', 'shear_force_z', 'torsion_moment', 'bending_moment_y',
                       'bending_moment_z')
SECTION_FORCE_UNITS = ('N', 'N', 'N', 'N*m', 'N*m', 'N*m')
PLANE_SECTION_FORCES = (0, 1, 5)        # N, V_y, M_z of a plane frame
# global components held; roller: its normal; guided: every one but the translation along its axis
SUPPORT_HOLDS = {'fixed': SPACE_COMPONENTS, 'pinned': (0, 1, 2)}
ROLLER_NORMALS = ('x', 'y', 'z')
NODE_TOLERANCE = 1e-9                   # x the frame size: member ends / points this close are one node
PIVOT_FLOOR = 1e-11                     # smallest / largest |U_ii| of the equilibrated K_ff factor below this: singular
NEGATIVE_SPRING_CONSEQUENCE = ('the negative spring is assembled as given (its force pushes away from the undeformed '
                               'position): the equilibrium may be unstable, a dynamic run then grows without bound, '
                               'and an eigenfrequency or buckling study stops where the total stiffness is not '
                               'positive definite')
DENSE_BUCKLING_DOFS = 600               # dense generalized eigh up to this many free dofs, ARPACK above
SAMPLES_PER_CELL = 2                    # field rasterisation: samples per smallest window cell along each element
_MECHANISM_NODES = 4                    # nodes named in a mechanism message

_SHOWN_DISPLACEMENTS = DISPLACEMENT_NAMES + ('u_abs',)
FIELD_INFOS = {info.name: info for info in (
    FieldInfo('u_abs', 'Displacement |u|', unit='m', cmap='viridis', primary=True),
    FieldInfo('u_x', 'Displacement u_x', unit='m', signed=True, cmap='RdBu_r'),
    FieldInfo('u_y', 'Displacement u_y', unit='m', signed=True, cmap='RdBu_r'),
    FieldInfo('u_z', 'Displacement u_z', unit='m', signed=True, cmap='RdBu_r'),
    FieldInfo('rotation_x', 'Rotation about x', unit='rad', signed=True, cmap='RdBu_r'),
    FieldInfo('rotation_y', 'Rotation about y', unit='rad', signed=True, cmap='RdBu_r'),
    FieldInfo('rotation_z', 'Rotation about z', unit='rad', signed=True, cmap='RdBu_r'),
    FieldInfo('axial_force', 'Axial force N (tension > 0)', unit='N', signed=True, cmap='RdBu_r'),
    FieldInfo('shear_force_y', 'Shear force V_y (local y)', unit='N', signed=True, cmap='RdBu_r'),
    FieldInfo('shear_force_z', 'Shear force V_z (local z)', unit='N', signed=True, cmap='RdBu_r'),
    FieldInfo('torsion_moment', 'Torsion moment T', unit='N*m', signed=True, cmap='RdBu_r'),
    FieldInfo('bending_moment_y', 'Bending moment M_y (about local y)', unit='N*m', signed=True, cmap='RdBu_r'),
    FieldInfo('bending_moment_z', 'Bending moment M_z (about local z)', unit='N*m', signed=True, cmap='RdBu_r'),
    # frequency_response: Im of the complex displacement (the fields above hold real parts, phase 0)
    *(FieldInfo(f'{name}_im', f'Displacement {name}, imaginary part', unit='m', signed=True, cmap='RdBu_r',
                requires_study=FREQUENCY_RESPONSE_STUDY) for name in DISPLACEMENT_NAMES[:3]),
)}
PROBE_COMPONENTS = _SHOWN_DISPLACEMENTS


@dataclass(frozen=True, eq=False)
class FrameSection:
    """Section constants of a member [m^2, m^4]: area A, second moments I_y / I_z about the local y / z axes, torsion
    constant J, shear areas A_y / A_z (Timoshenko)."""
    area: float
    second_moment_y: float
    second_moment_z: float
    torsion_constant: float
    shear_area_y: float
    shear_area_z: float


def frame_section(area, second_moment_y, second_moment_z, torsion_constant, shear_area_y=None, shear_area_z=None):
    """FrameSection with every value finite and > 0; shear areas None = 5/6 A."""
    values = {'area': area, 'second_moment_y': second_moment_y, 'second_moment_z': second_moment_z,
              'torsion_constant': torsion_constant,
              'shear_area_y': 5.0 / 6.0 * float(area) if shear_area_y is None else shear_area_y,
              'shear_area_z': 5.0 / 6.0 * float(area) if shear_area_z is None else shear_area_z}
    for label, value in values.items():
        if not (math.isfinite(float(value)) and float(value) > 0.0):
            raise ValueError(f'frame section: {label} must be finite and > 0, got {value!r}')
    return FrameSection(**{label: float(value) for label, value in values.items()})


def rectangle_section(thickness, depth) -> FrameSection:
    """FrameSection of a rectangle: thickness along local y, depth along local z; the St Venant torsion constant from
    its series solution (a b^3 / 3 (1 - 0.63 b / a + ..), a >= b)."""
    long, short = max(thickness, depth), min(thickness, depth)
    odd = np.arange(1, 40, 2)
    series = float(np.sum(np.tanh(0.5 * math.pi * odd * long / short) / odd ** 5))
    return frame_section(thickness * depth, thickness * depth ** 3 / 12.0, depth * thickness ** 3 / 12.0,
                         long * short ** 3 / 3.0 * (1.0 - 192.0 * short / (math.pi ** 5 * long) * series))


@dataclass(frozen=True, eq=False)
class FrameMember:
    """One member as given by a feature: name, end points (3,) [m], section, reference vector, kind, end releases,
    elements per segment between nodes."""
    name: str
    start: np.ndarray
    end: np.ndarray
    section: FrameSection
    reference: np.ndarray
    kind: str
    release_start: str
    release_end: str
    n_elements: int


@dataclass(frozen=True, eq=False)
class FrameMembers:
    """Runtime object of a member feature: its feature name and member names."""
    name: str
    members: tuple


@dataclass(eq=False)
class FrameSupport:
    """A support feature: name, points ((label, (3,) [m]), ...), held global components (hold) with their
    prescribed values (callables of t or None for 0), or spring stiffnesses (6,) [N/m, N m/rad]
    (spring); constant: a load path does not scale the values; nodes resolved at assembly."""
    name: str
    points: tuple
    held: tuple = ()
    values: tuple = ()
    springs: np.ndarray | None = None
    constant: bool = False
    nodes: np.ndarray | None = None


@dataclass(frozen=True, eq=False)
class FramePoint:
    """A probe point: label and position (3,) [m] (its node: FramePhysics._node_of after assembly)."""
    label: str
    position: np.ndarray


class FrameMarker:
    """Runtime object of a frame result feature (member_forces, frame_shape) whose result reads the solver."""


def _constant(value):
    value = float(value)
    return lambda t: value


def _callable(value):
    return value if callable(value) else _constant(value)


def _point(value) -> np.ndarray:
    point = np.zeros(3)
    values = np.asarray(value, dtype=np.float64).reshape(-1)
    if values.size not in (2, 3) or not np.all(np.isfinite(values)):
        raise ValueError(f'frame: a point needs 2 or 3 finite coordinates, got {value!r}')
    point[:values.size] = values
    return point


# ---- element blocks (vectorised over elements) ----
def _bending_block(rigidity, phi, h):
    """(m, 4, 4) stiffness of (w1, t1, w2, t2), t = dw/dx (interdependent interpolation; Hermite at phi = 0)."""
    c = rigidity / ((1.0 + phi) * h ** 3)
    one = np.ones_like(h)
    rows = [[12 * one, 6 * h, -12 * one, 6 * h], [6 * h, (4 + phi) * h ** 2, -6 * h, (2 - phi) * h ** 2],
            [-12 * one, -6 * h, 12 * one, -6 * h], [6 * h, (2 - phi) * h ** 2, -6 * h, (4 + phi) * h ** 2]]
    return c[:, None, None] * np.stack([np.stack(row, 1) for row in rows], 1)


def _hermite_mass(h):
    """(m, 4, 4) Hermite consistent mass per unit rho A h / 420."""
    one = np.ones_like(h)
    rows = [[156 * one, 22 * h, 54 * one, -13 * h], [22 * h, 4 * h ** 2, 13 * h, -3 * h ** 2],
            [54 * one, 13 * h, 156 * one, -22 * h], [-13 * h, -3 * h ** 2, -22 * h, 4 * h ** 2]]
    return np.stack([np.stack(row, 1) for row in rows], 1)


def _cubic(h):
    """(m, 4, 4) integral of N_i' N_j' of the Hermite cubic (geometric stiffness per unit N; rotary inertia per
    rho I)."""
    one = np.ones_like(h)
    rows = [[36 * one, 3 * h, -36 * one, 3 * h], [3 * h, 4 * h ** 2, -3 * h, -h ** 2],
            [-36 * one, -3 * h, 36 * one, -3 * h], [3 * h, -h ** 2, -3 * h, 4 * h ** 2]]
    return np.stack([np.stack(row, 1) for row in rows], 1) / (30.0 * h)[:, None, None]


_XY = np.ix_((1, 5, 7, 11), (1, 5, 7, 11))   # (v1, theta_z1, v2, theta_z2)
_XZ = np.ix_((2, 4, 8, 10), (2, 4, 8, 10))   # (w1, theta_y1, w2, theta_y2): theta_y = -dw/dx
_XZ_SIGNS = np.outer((1.0, -1.0, 1.0, -1.0), (1.0, -1.0, 1.0, -1.0))


def _pair(blocks, i, j, value):
    """Add value [[1, -1], [-1, 1]] on local dofs (i, j)."""
    blocks[:, i, i] += value
    blocks[:, j, j] += value
    blocks[:, i, j] -= value
    blocks[:, j, i] -= value


def _mass_pair(blocks, i, j, total):
    """Add the linear-element consistent mass total / 6 [[2, 1], [1, 2]] on local dofs (i, j)."""
    blocks[:, i, i] += total / 3.0
    blocks[:, j, j] += total / 3.0
    blocks[:, i, j] += total / 6.0
    blocks[:, j, i] += total / 6.0


def local_blocks(h, youngs, shear_modulus, rho, sections, truss, timoshenko, rotary_inertia):
    """(K, M, K_G per unit tension) local (m, 12, 12) blocks of frame / truss elements; sections: dict of (m,) arrays
    area, second_moment_y, second_moment_z, torsion_constant, shear_area_y, shear_area_z."""
    m = h.size
    beam = (~truss).astype(np.float64)
    bar = truss.astype(np.float64)
    area, iy, iz = sections['area'], sections['second_moment_y'], sections['second_moment_z']
    polar = iy + iz
    stiffness, mass, geometric = (np.zeros((m, 12, 12)) for _ in range(3))
    _pair(stiffness, 0, 6, youngs * area / h)
    _pair(stiffness, 3, 9, beam * shear_modulus * sections['torsion_constant'] / h)
    if timoshenko:
        phi_y = 12.0 * youngs * iz / (shear_modulus * sections['shear_area_y'] * h ** 2)
        phi_z = 12.0 * youngs * iy / (shear_modulus * sections['shear_area_z'] * h ** 2)
    else:
        phi_y = phi_z = np.zeros(m)
    stiffness[:, _XY[0], _XY[1]] += beam[:, None, None] * _bending_block(youngs * iz, phi_y, h)
    stiffness[:, _XZ[0], _XZ[1]] += beam[:, None, None] * _XZ_SIGNS * _bending_block(youngs * iy, phi_z, h)
    line = rho * area * h
    _mass_pair(mass, 0, 6, line)
    _mass_pair(mass, 1, 7, bar * line)
    _mass_pair(mass, 2, 8, bar * line)
    _mass_pair(mass, 3, 9, beam * rho * polar * h)
    hermite = (line / 420.0)[:, None, None] * _hermite_mass(h)
    cubic = _cubic(h)
    rotary = 1.0 if rotary_inertia else 0.0
    mass[:, _XY[0], _XY[1]] += beam[:, None, None] * (hermite + rotary * (rho * iz)[:, None, None] * cubic)
    mass[:, _XZ[0], _XZ[1]] += beam[:, None, None] * _XZ_SIGNS * (hermite
                                                                   + rotary * (rho * iy)[:, None, None] * cubic)
    geometric[:, _XY[0], _XY[1]] += beam[:, None, None] * cubic
    geometric[:, _XZ[0], _XZ[1]] += beam[:, None, None] * _XZ_SIGNS * cubic
    _pair(geometric, 3, 9, beam * polar / (area * h))
    _pair(geometric, 1, 7, bar / h)
    _pair(geometric, 2, 8, bar / h)
    return stiffness, mass, geometric


def local_loads(q_local, h, truss) -> np.ndarray:
    """(m, 12) consistent local vectors of uniform loads per length q_local (m, 3) along (e1, e2, e3); trusses carry
    the transverse load to their ends as forces only."""
    q_x, q_y, q_z = q_local[:, 0], q_local[:, 1], q_local[:, 2]
    moment = np.where(truss, 0.0, 1.0) * h * h / 12.0
    loads = np.zeros((h.size, 12))
    loads[:, 0] = loads[:, 6] = q_x * h / 2.0
    loads[:, 1] = loads[:, 7] = q_y * h / 2.0
    loads[:, 2] = loads[:, 8] = q_z * h / 2.0
    loads[:, 5], loads[:, 11] = q_y * moment, -q_y * moment
    loads[:, 4], loads[:, 10] = -q_z * moment, q_z * moment
    return loads


def condensation(stiffness, release_start, release_end, truss):
    """(T_c, W) (m, 12, 12) of the end releases: full local u = T_c u + W f (T_c = identity and W = 0 where nothing is
    released; released rows of T_c = -K_rr^-1 K_ra, W[r, r] = K_rr^-1)."""
    m = stiffness.shape[0]
    transform = np.broadcast_to(np.eye(12), (m, 12, 12)).copy()
    recovery = np.zeros((m, 12, 12))
    beam = ~truss
    for start, end in ((True, False), (False, True), (True, True)):
        chosen = np.flatnonzero(beam & (release_start == start) & (release_end == end))
        if not chosen.size:
            continue
        released = ((4, 5) if start else ()) + ((10, 11) if end else ())
        kept = tuple(index for index in range(12) if index not in released)
        inverse = np.linalg.inv(stiffness[np.ix_(chosen, released, released)])
        coupling = inverse @ stiffness[np.ix_(chosen, released, kept)]
        transform[np.ix_(chosen, released, released)] = 0.0
        transform[np.ix_(chosen, released, kept)] = -coupling
        recovery[np.ix_(chosen, released, released)] = inverse
    return transform, recovery


def _congruent(transform, blocks):
    """T^T A T per element."""
    return np.einsum('mki,mkl,mlj->mij', transform, blocks, transform, optimize=True)


def _to_global(blocks, axes):
    """(m, 12, 12) local blocks -> global, axes (m, 3, 3) rows e1, e2, e3 (u_local = axes u_global per node)."""
    m = blocks.shape[0]
    rotated = np.einsum('mai,mpaqb,mbj->mpiqj', axes, blocks.reshape(m, 4, 3, 4, 3), axes, optimize=True)
    return rotated.reshape(m, 12, 12)


def local_axes(starts, ends, references, space) -> tuple:
    """(lengths (m,), axes (m, 3, 3) rows e1, e2, e3) of straight elements (module header rule)."""
    delta = ends - starts
    lengths = np.linalg.norm(delta, axis=1)
    e1 = delta / lengths[:, None]
    if not space:
        e3 = np.broadcast_to(np.array([0.0, 0.0, 1.0]), e1.shape)
        e2 = np.cross(e3, e1)
        return lengths, np.stack([e1, e2, e3], axis=1)
    reference = np.array(references, dtype=np.float64)
    parallel = np.linalg.norm(np.cross(e1, reference), axis=1) <= 1e-6 * np.linalg.norm(reference, axis=1)
    along_z = np.abs(e1[:, 2]) > 1.0 - 1e-12
    fallback = np.where(along_z[:, None], np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    reference = np.where(parallel[:, None], fallback, reference)
    e2 = reference - np.sum(reference * e1, axis=1)[:, None] * e1
    e2 /= np.linalg.norm(e2, axis=1)[:, None]
    return lengths, np.stack([e1, e2, np.cross(e1, e2)], axis=1)


def section_forces(ends, q_local, x) -> np.ndarray:
    """(m, 6) N, V_y, V_z, T, M_y, M_z at stations x [m] (m,) from the start-end forces `ends` (m, >= 6) and the uniform
    local loads q_local (m, 3) (module header formulas)."""
    q_x, q_y, q_z = q_local[:, 0], q_local[:, 1], q_local[:, 2]
    return np.stack([-ends[:, 0] - q_x * x, ends[:, 1] + q_y * x, ends[:, 2] + q_z * x, -ends[:, 3],
                     -ends[:, 4] - x * ends[:, 2] - 0.5 * q_z * x * x,
                     -ends[:, 5] + x * ends[:, 1] + 0.5 * q_y * x * x], axis=1)


class FramePhysics(SplitLoads, LineFrequencyResponse, FinalTemperature, LoadPathFollowing, PhysicsSolver):
    """Frame on a 2D (plane) or 3D (space) Cartesian tensor model (module header). Members, supports and loads come
    from the features; youngs_modulus, poisson_ratio (G = E / (2 (1 + nu))) and rho are read per element at its
    midpoint cell."""

    coordinate_grids = ('cartesian',)
    long_step = ONE_LONG_STEP
    variable_time_step = True

    def __init__(self, domain, theory='euler_bernoulli', rotary_inertia=True, stepping=False,
                 time_integration='newmark', time_step=1e-3, rho_infinity=0.8, rayleigh_alpha=0.0, rayleigh_beta=0.0,
                 target_frequency=0.0, prestressed_modes=False, large_rotation=False, load_steps=1,
                 newton_tolerance=1e-6, max_iterations=30, max_cuts=6, load_path_scales='loads'):
        if theory not in THEORIES:
            raise ValueError(f"frame: theory must be one of {', '.join(THEORIES)}, got {theory!r}")
        if time_integration not in TIME_INTEGRATIONS:
            raise ValueError(f"frame: time_integration must be one of {', '.join(TIME_INTEGRATIONS)}, got "
                             f'{time_integration!r}')
        if not (math.isfinite(float(time_step)) and float(time_step) > 0.0):
            raise ValueError(f'frame: time_step must be finite and > 0, got {time_step!r}')
        if not (math.isfinite(float(target_frequency)) and float(target_frequency) >= 0.0):
            raise ValueError(f'frame: target_frequency must be finite and >= 0, got {target_frequency!r}')
        if not 0.0 <= float(rho_infinity) <= 1.0:
            raise ValueError(f'frame: rho_infinity must lie in [0, 1], got {rho_infinity!r}')
        from .nonlinear_solid import time_parameters
        self.theory = theory
        self.rotary_inertia = bool(rotary_inertia)
        self.stepping = bool(stepping)
        self.time_integration = time_integration
        self.dynamic = self.stepping and time_integration != 'quasi_static'
        self.time_step = float(time_step)
        self.rayleigh = checked_rayleigh(domain, 'frame', rayleigh_alpha, rayleigh_beta)
        self.target_frequency = float(target_frequency)
        self.prestressed_modes = bool(prestressed_modes)
        self.large_rotation = bool(large_rotation)
        self.load_path_scales = checked_scales(load_path_scales)
        self._newton = {'load_steps': load_steps, 'tolerance': newton_tolerance, 'max_iterations': max_iterations,
                        'max_cuts': max_cuts}
        if self.large_rotation and self.dynamic:
            raise ValueError(f'frame: large_rotation is static: set time_integration quasi_static, not '
                             f'{time_integration} (inertia of large rotations is not built)')
        self._alpha_m, self._alpha_f, self._gamma, self._beta = time_parameters(time_integration, rho_infinity)
        self.material_schema = {'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0}
        self.prepare(domain)   # features add members, supports and loads right after create, before finalize

    def _label(self):
        return f"frame '{self.name}'"

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        """Register the material arrays and the window (clears members, supports, loads and probes)."""
        coordinates = getattr(domain, 'coordinates', None)
        if (domain.grid_kind != TENSOR_MESH or coordinates is None or coordinates.line
                or coordinates.grid != 'cartesian'):
            raise ValueError(f'{self._label()}: needs a 2D or 3D Cartesian model on rectangular cells')
        self.domain = domain
        self.constant_loads = None   # buckling_loads: rebuilt by the features
        self.xp = domain.xp
        self.space = int(getattr(domain, 'dimensions', 2)) == 3
        self.components = SPACE_COMPONENTS if self.space else PLANE_COMPONENTS
        self.per_node = len(self.components)
        self.force_columns = tuple(FORCE_NAMES[c] for c in self.components)
        self.section_columns = (SECTION_FORCE_NAMES if self.space
                                else tuple(SECTION_FORCE_NAMES[i] for i in PLANE_SECTION_FORCES))
        domain.materials.add_properties(self.material_schema)
        self._window = tuple(domain.physical_window())
        edges = domain.cell_edges()
        self._window_edges = tuple(np.asarray(edges[axis], dtype=np.float64)[window.start:window.stop + 1]
                                   for axis, window in enumerate(self._window))
        self._members = []
        self._groups = {}        # member / member_table feature name -> member names
        self._supports = []
        self._links = []         # frame_links.FrameLink
        # loads, each with `constant` last: not scaled by a load path (part of the state it starts from), no drive of a
        # frequency response (part of its static state)
        self._nodal_loads = []   # (points, values (6 callables), constant)
        self._distributed = []   # (member names or None = every member, q (3,) [N/m], factor(t), constant)
        self._self_weight = []   # (g (3,) [m/s^2], factor(t), constant)
        self._thermal_loads = []   # (member names or None = every member, (dT, g_y, g_z), factor(t))
        self.temperature = LineTemperature()
        self.probes = []         # (FieldProbe, FramePoint)
        self._probe_names = []   # their feature names
        self.eigen_solve = None
        self.selected_resonance = None
        self.buckling_solve = None
        self.selected_buckling_mode = None
        self.time = 0.0
        self.n_static_solves = self.n_time_steps = self.n_eigen_solves = self.n_buckling_solves = 0
        self.n_factorizations = 0
        self.auto_held_nodes = 0
        self._solved = False
        self._dirty = True
        self._assembled = False
        self._factors = {}
        self._shown_u = None
        self._shown_time = 0.0
        self._outputs = None
        self.finalize_notes = []
        self._clear_response()
        self._harmonic_system = None   # frequency_response.HarmonicSystem of the running sweep
        self._prepare_load_path()
        self._large = None             # frame_large_rotation.LargeRotation of the assembled frame (large_rotation)

    def finalize(self) -> None:
        self._assemble()

    def materials_changed(self, names) -> None:
        if set(names) & {*self.material_schema, *EXPANSION_ARRAYS}:
            self._dirty = True

    def inject_source(self, name, array) -> None:
        """temperature_rise [K], a full-grid array read at the cell of every element midpoint: added to the thermal_load
        features from the next solve or time step on (the stiffness and its factor stay)."""
        if name != TEMPERATURE_SLOT:
            raise KeyError(f"{self._label()} has no source '{name}'")
        if self._dirty:
            self._assemble()
        self.temperature.inject(self._label(), array[self._element_cells])

    def dt_limit(self) -> float:
        return self.time_step if self.stepping else math.inf

    def state(self) -> dict:
        return {}

    def solve_start(self, t) -> None:
        """quasi_static: the static solve of the loads at t."""
        if self.stepping and not self.dynamic:
            if self._dirty:
                self._assemble()
            self._static_solve(float(t))
            self._solved = True

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Stationary (dt None / inf or not stepping): the static solve of the loads at t; time_dependent: one step to
        t + dt (quasi_static: the static solve at t + dt), probes sampled at the end."""
        t = 0.0 if t is None else float(t)
        finite = dt is not None and math.isfinite(dt)
        if not finite or not self.stepping:
            quasi_static_step(t, dt, self._dirty or self.temperature.changed or not self._solved,
                              lambda: self._static_solve(t), self._record_probes)
            return
        if not dt > 0.0:
            raise ValueError(f'{self._label()}: a time step needs dt > 0, got {dt}')
        if self._dirty:
            self._assemble()
        end = t + float(dt)
        if self.dynamic:
            self._dynamic_step(t, end)
        else:
            self._static_solve(end)
        self.time = end
        self.n_time_steps += 1
        self._solved = True
        self._record_probes(end, False)

    def renderer(self):
        return FrameRenderer(self)

    def work_counters(self) -> dict:
        return {'static_solves': self.n_static_solves, 'time_steps': self.n_time_steps,
                'eigen_solves': self.n_eigen_solves, 'buckling_solves': self.n_buckling_solves,
                'factorizations': self.n_factorizations, 'frequency_solves': self.n_frequency_solves,
                **({} if self._large is None else {'newton_iterations': self._large.n_iterations,
                                                   'load_step_halvings': self._large.n_cuts})}

    def solution_state(self, materials=False) -> dict:
        if not self._solved:
            return {}
        return {'shown': self._shown_u.copy(), 'factor': self._shown_factor, 'loads': self._shown_loads.copy(),
                'u': self._u.copy(), 'v': self._v.copy(), 'reaction': self._reaction.copy(), 'time': self.time,
                'large_shown': self._large is not None and self._large.shown_only,
                'large_rotation': None if self._large is None else self._large.accepted,
                'frequency': self._shown_frequency,
                'imaginary': None if self._shown_imaginary is None else self._shown_imaginary.copy()}

    def restore_solution(self, state) -> None:
        if not state:
            return
        self._u, self._v, self._reaction = state['u'].copy(), state['v'].copy(), state['reaction'].copy()
        self.time = state['time']
        if self._large is not None:
            self._large.accepted, self._large.shown_only = state['large_rotation'], state['large_shown']
        self._show(state['shown'], state['time'], state['factor'], state['loads'], state['imaginary'],
                   state['frequency'])

    # --- features --------------------------------------------------------------

    def add_member(self, name, start, end, section, reference=(0.0, 0.0, 1.0), kind='beam', release_start='rigid',
                   release_end='rigid', n_elements=1) -> FrameMember:
        """One straight member from start to end [m] ((x, y) or (x, y, z))."""
        if kind not in MEMBER_KINDS:
            raise ValueError(f"{self._label()}: member kind must be one of {', '.join(MEMBER_KINDS)}, got {kind!r}")
        for release in (release_start, release_end):
            if release not in RELEASES:
                raise ValueError(f"{self._label()}: end release must be one of {', '.join(RELEASES)}, got "
                                 f'{release!r}')
        if isinstance(n_elements, bool) or int(n_elements) != n_elements or int(n_elements) < 1:
            raise ValueError(f'{self._label()}: n_elements must be an integer >= 1, got {n_elements!r}')
        if kind == 'truss' and int(n_elements) != 1:
            raise ValueError(f"{self._label()}: truss member '{name}' is one element (n_elements 1): a chain of truss "
                             'elements is a mechanism')
        start, end, reference = _point(start), _point(end), _point(reference)
        if not self.space and (start[2] != 0.0 or end[2] != 0.0):
            raise ValueError(f"{self._label()}: member '{name}' leaves the plane z = 0 of a plane frame")
        if self.space and not np.linalg.norm(reference) > 0.0:
            raise ValueError(f"{self._label()}: member '{name}' needs a nonzero reference vector")
        member = FrameMember(str(name), start, end, section, reference, kind, release_start, release_end,
                             int(n_elements))
        self._members.append(member)
        self._dirty = True
        return member

    def add_members(self, name, members) -> FrameMembers:
        """Name a group of members (a member or member_table feature): member loads may name the group."""
        group = FrameMembers(str(name), tuple(member.name for member in members))
        if group.name in self._groups:
            raise ValueError(f"{self._label()}: two member groups named '{group.name}'")
        self._groups[group.name] = group.members
        return group

    def _check_components(self, label, values, what):
        if self.space:
            return
        for component, value in enumerate(values):
            if component not in PLANE_COMPONENTS and value is not None and float(_callable(value)(0.0)) != 0.0:
                raise ValueError(f"{self._label()}: {label} sets {what[component]} = {_callable(value)(0.0)!r}, "
                                 'out of the plane of a plane frame (use u_x, u_y and rotation_z only)')

    def add_support(self, name, points, kind, normal='y', values=(), constant=False) -> FrameSupport:
        """Hold the SUPPORT_HOLDS[kind] global components (roller: the translation along `normal`) at the nodes of
        points ((label, (x, y[, z])), ...), at the prescribed values (per component a callable of t or None; default
        zero), which a load path scales unless constant. guided: all but the translation along `normal`."""
        if kind in ('roller', 'guided'):
            if normal not in ROLLER_NORMALS or (kind == 'guided' and normal == 'z' and not self.space):
                raise ValueError(f"{self._label()}: {kind} '{name}' needs one of the axes "
                                 f"{', '.join(ROLLER_NORMALS if self.space else ROLLER_NORMALS[:2])}, got {normal!r}")
            axis = ROLLER_NORMALS.index(normal)
            held = (axis,) if kind == 'roller' else tuple(k for k in SPACE_COMPONENTS if k != axis)
        elif kind in SUPPORT_HOLDS:
            held = SUPPORT_HOLDS[kind]
        else:
            raise ValueError(f"{self._label()}: support kind must be fixed, pinned, roller or guided, got {kind!r}")
        values = dict(zip(held, tuple(values) or (None,) * len(held)))
        if any(value is not None for component, value in values.items() if component not in self.components):
            raise ValueError(f"{self._label()}: support '{name}' prescribes a displacement out of the plane of a plane "
                             'frame')
        static_only(self._label(), name, values.values(), self.dynamic)
        held = tuple(component for component in held if component in self.components)
        if not held:
            raise ValueError(f"{self._label()}: roller '{name}' with normal {normal} holds nothing in the plane of a "
                             'plane frame: use normal x or y')
        return self._support(FrameSupport(str(name), self._points(name, points), held=held,
                                          values=tuple(values[component] for component in held),
                                          constant=bool(constant)))

    def add_spring_support(self, name, points, stiffness) -> FrameSupport:
        """Springs to ground (6,) [N/m along x, y, z; N m/rad about x, y, z] at the nodes of points."""
        values = np.asarray([float(value) for value in stiffness], dtype=np.float64)
        if values.shape != (6,) or not np.all(np.isfinite(values)):
            raise ValueError(f"{self._label()}: spring_support '{name}' needs six finite stiffnesses")
        if np.any(values < 0.0):
            validated_check(self.domain).refuse(f"{self._label()}: spring_support '{name}' needs stiffnesses >= 0, got "
                                                f'{float(np.min(values)):g}', NEGATIVE_SPRING_CONSEQUENCE)
        self._check_components(f"spring_support '{name}'", values,
                               ('k_x', 'k_y', 'k_z', 'k_rotation_x', 'k_rotation_y', 'k_rotation_z'))
        if not np.any(values[list(self.components)]):
            raise ValueError(f"{self._label()}: spring_support '{name}' has no stiffness (every spring is 0)")
        return self._support(FrameSupport(str(name), self._points(name, points), springs=values))

    def add_link(self, name, kind, between, points, direction, curve) -> FrameLink:
        """A stop or a spring of a force-travel curve (frame_links.ForceCurve) at the nodes of points: GROUND_LINK, one
        per point, its travel the motion of the node along `direction`; NODE_LINK, one between two points, its travel
        the motion of the first relative to the second along `direction`."""
        if not self.large_rotation:
            raise ValueError(f"{self._label()}: '{name}' has a force that is not proportional to its travel: switch "
                             'large_rotation on (the solve then iterates)')
        points = self._points(name, points)
        direction = np.array([float(value) for value in direction])
        size = float(np.linalg.norm(direction))
        if not (math.isfinite(size) and size > 0.0) or (not self.space and direction[2] != 0.0):
            raise ValueError(f"{self._label()}: '{name}' needs a direction of length > 0"
                             f"{'' if self.space else ' in the plane of the frame'}, got {direction.tolist()}")
        if between == NODE_LINK and len(points) != 2:
            raise ValueError(f"{self._label()}: '{name}' acts between two points, got {len(points)}")
        link = FrameLink(str(name), kind, between, points, direction / size, curve)
        self._links.append(link)
        self._dirty = True
        return link

    def _support(self, support):
        self._supports.append(support)
        self._dirty = True
        return support

    def _points(self, name, points) -> tuple:
        points = tuple((str(label), _point(position)) for label, position in points)
        if not points:
            raise ValueError(f"{self._label()}: '{name}' selects no point")
        if not self.space and any(position[2] != 0.0 for _, position in points):
            raise ValueError(f"{self._label()}: '{name}': plane frame points lie at z = 0")
        return points

    def add_nodal_load(self, name, points, values, constant=False) -> None:
        """Forces (F_x, F_y, F_z) [N] and moments (M_x, M_y, M_z) [N m] (callables of t or numbers) at the nodes of
        points; a point inside a member becomes a node. constant (every load): held while a load path scales the
        others."""
        values = tuple(_callable(value) for value in values)
        if len(values) != 6:
            raise ValueError(f'{self._label()}: a nodal load takes six values (F_x, F_y, F_z, M_x, M_y, M_z)')
        self._check_components(f"nodal_load '{name}'", values, FORCE_NAMES)
        self._nodal_loads.append((self._points(name, points), values, bool(constant)))
        self._dirty = True

    def add_member_load(self, members, q, factor, constant=False) -> None:
        """Uniform load per length q (3,) [N/m] along global x, y, z on the members named (None = every member) times
        factor(t)."""
        q = np.asarray([float(value) for value in q], dtype=np.float64)
        if q.shape != (3,) or not np.all(np.isfinite(q)):
            raise ValueError(f'{self._label()}: a member load needs three finite components (q_x, q_y, q_z)')
        if not self.space and q[2] != 0.0:
            raise ValueError(f'{self._label()}: q_z = {q[2]!r} is out of the plane of a plane frame')
        self._distributed.append((None if members is None else tuple(members), q, _callable(factor), bool(constant)))
        self._dirty = True

    def add_thermal_load(self, members, change, gradient_y, gradient_z, factor) -> None:
        """Temperature change [K] at the centroid and its gradients along local y and z [K/m] on the members named
        (None = every member) times factor(t)."""
        values = tuple(float(value) for value in (change, gradient_y, gradient_z))
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f'{self._label()}: a thermal load needs finite values, got {values}')
        if not self.space and values[2] != 0.0:
            raise ValueError(f'{self._label()}: temperature_gradient_z = {values[2]!r} bends a plane frame out of its '
                             'plane')
        self._thermal_loads.append((None if members is None else tuple(members), values, _callable(factor)))
        self._dirty = True

    def add_self_weight(self, gravity, factor, constant=False) -> None:
        """rho A g per length on every member (g (3,) [m/s^2]) times factor(t)."""
        gravity = np.asarray([float(value) for value in gravity], dtype=np.float64)
        if gravity.shape != (3,) or not np.all(np.isfinite(gravity)) or not np.any(gravity != 0.0):
            raise ValueError(f'{self._label()}: self_weight needs a finite, nonzero gravity vector')
        if not self.space and gravity[2] != 0.0:
            raise ValueError(f'{self._label()}: g_z = {gravity[2]!r} is out of the plane of a plane frame')
        self._self_weight.append((gravity, _callable(factor), bool(constant)))
        self._dirty = True

    def add_probe(self, label, position, component, name='') -> FieldProbe:
        """A node's value per solve or time step; name: the feature's, under which a load path lists it."""
        if component not in PROBE_COMPONENTS:
            raise ValueError(f"frame probe component {component!r} is not one of {', '.join(PROBE_COMPONENTS)}")
        point = FramePoint(str(label), self._points(label, [(label, position)])[0][1])
        probe = FieldProbe(0, 0, component)
        self.probes.append((probe, point))
        self._probe_names.append(name or f'probe_{len(self.probes)}')
        self._dirty = True
        return probe

    def add_frequency_probe(self, label_position, components):
        """LineFrequencyResponse.add_frequency_probe at a ((label, (x, y[, z]))) point, which becomes a node."""
        label, position = label_position
        point = FramePoint(str(label), self._points(label, [(label, position)])[0][1])
        self._dirty = True
        return super().add_frequency_probe(point, components)

    # --- topology ------------------------------------------------------------------

    def _split_points(self) -> list:
        """(label, (3,)) of every support, load and probe point (each becomes a node)."""
        points = [point for support in self._supports for point in support.points]
        points += [point for link in self._links for point in link.points]
        points += [point for load_points, _, _ in self._nodal_loads for point in load_points]
        points += [(point.label, point.position) for _, point in self.probes + self.frequency_probes]
        return points

    def _build_topology(self):
        """Nodes (merged ends and points), member splits at interior nodes, subdivision; sets node_xyz, element_nodes,
        element_member, element_positions, release / truss flags and the point -> node map."""
        import scipy.sparse
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree
        members = self._members
        if not members:
            raise ValueError(f'{self._label()}: no members (add a member or member_table feature)')
        n_members = len(members)
        starts = np.array([member.start for member in members])
        ends = np.array([member.end for member in members])
        points = self._split_points()
        point_xyz = np.array([position for _, position in points], dtype=np.float64).reshape(-1, 3)
        candidates = np.concatenate([starts, ends, point_xyz])
        lengths = np.linalg.norm(ends - starts, axis=1)
        size = max(float(np.max(np.ptp(candidates, axis=0))), float(lengths.max()))
        tolerance = NODE_TOLERANCE * size
        short = [member.name for member, length in zip(members, lengths) if not length > tolerance]
        if short:
            raise ValueError(f"{self._label()}: zero-length member(s) {', '.join(short[:5])}")
        pairs = cKDTree(candidates).query_pairs(tolerance, output_type='ndarray')
        count = len(candidates)
        graph = scipy.sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(count, count))
        _, cluster = connected_components(graph, directed=False)
        _, first, cluster = np.unique(cluster, return_index=True, return_inverse=True)
        node_xyz = candidates[first]
        start_node, end_node = cluster[:n_members], cluster[n_members:2 * n_members]
        point_node = cluster[2 * n_members:]
        if np.any(start_node == end_node):
            raise ValueError(f'{self._label()}: a member whose ends are one node')
        near = cKDTree(node_xyz).query_ball_point(0.5 * (starts + ends), 0.5 * lengths + 2.0 * tolerance)
        coordinates = [node_xyz]
        n_nodes = len(node_xyz)
        element_nodes, element_member, element_positions, first_of_member, last_of_member = [], [], [], [], []
        for index, member in enumerate(members):
            axis = (ends[index] - starts[index]) / lengths[index]
            candidates_near = np.asarray(near[index], dtype=np.int64)
            offset = node_xyz[candidates_near] - starts[index]
            along = offset @ axis
            distance = np.linalg.norm(offset - along[:, None] * axis, axis=1)
            inside = (distance <= tolerance) & (along > tolerance) & (along < lengths[index] - tolerance)
            order = np.argsort(along[inside])
            chain = [int(start_node[index]), *candidates_near[inside][order].tolist(), int(end_node[index])]
            stations = [0.0, *along[inside][order].tolist(), float(lengths[index])]
            if member.kind == 'truss' and len(chain) > 2:
                raise ValueError(f"{self._label()}: truss member '{member.name}' has a node inside it (a member end or "
                                 'a point): a chain of truss elements is a mechanism; split it into braced members')
            first_element = len(element_nodes)
            for (node_a, node_b), (station_a, station_b) in zip(zip(chain[:-1], chain[1:]),
                                                                  zip(stations[:-1], stations[1:])):
                fractions = np.arange(1, member.n_elements) / member.n_elements
                inner = station_a + (station_b - station_a) * fractions
                inner_nodes = list(range(n_nodes, n_nodes + inner.size))
                if inner.size:
                    coordinates.append(starts[index] + inner[:, None] * axis)
                    n_nodes += inner.size
                sequence = [node_a, *inner_nodes, node_b]
                positions = [station_a, *inner.tolist(), station_b]
                for k in range(len(sequence) - 1):
                    element_nodes.append((sequence[k], sequence[k + 1]))
                    element_positions.append((positions[k], positions[k + 1]))
                    element_member.append(index)
            first_of_member.append(first_element)
            last_of_member.append(len(element_nodes) - 1)
        self.node_xyz = np.concatenate(coordinates)
        self.element_nodes = np.asarray(element_nodes, dtype=np.int64)
        self.element_member = np.asarray(element_member, dtype=np.int64)
        self.element_positions = np.asarray(element_positions, dtype=np.float64)
        m = len(element_nodes)
        self.element_truss = np.array([members[k].kind == 'truss' for k in element_member], dtype=bool)
        self.release_start = np.zeros(m, dtype=bool)
        self.release_end = np.zeros(m, dtype=bool)
        for index, member in enumerate(members):
            self.release_start[first_of_member[index]] = member.release_start == 'pinned'
            self.release_end[last_of_member[index]] = member.release_end == 'pinned'
        used = np.zeros(len(self.node_xyz), dtype=bool)
        used[self.element_nodes.ravel()] = True
        for (label, position), node in zip(points, point_node):
            if not used[node]:
                raise ValueError(f"{self._label()}: point '{label}' at {self._where(position)} lies on no member")
        self._point_nodes = {tuple(position.tolist()): int(node)
                             for (_, position), node in zip(points, point_node)}
        self.n_nodes, self.n_elements = len(self.node_xyz), m
        self.n_dofs = self.per_node * self.n_nodes
        self.tolerance = tolerance

    def _node_of(self, position) -> int:
        return self._point_nodes[tuple(position.tolist())]

    def _where(self, position) -> str:
        values = position if self.space else position[:2]
        return '(' + ', '.join(f'{float(value):.6g}' for value in values) + ') m'

    # --- assembly ----------------------------------------------------------------

    def _cells_at(self, points) -> tuple:
        """Full-grid index (run-backend arrays) of the window cells holding points (m, 3) [m]."""
        index = []
        for axis, window in enumerate(self._window):
            cells = np.searchsorted(self._window_edges[axis], points[:, axis], side='right') - 1
            index.append(np.clip(cells, 0, window.stop - window.start - 1) + window.start)
        return tuple(self.xp.asarray(cells) for cells in index)

    def _element_expansion(self) -> np.ndarray:
        """alpha (m,) [1/K] per element; ValueError where the material expands unequally along x, y, z."""
        arrays = [np.broadcast_to(material_cells(self.domain, name, self._element_cells), (self.n_elements,))
                  for name in EXPANSION_ARRAYS]
        if any(np.any(array != arrays[0]) for array in arrays[1:]):
            raise ValueError(f'{self._label()}: a member lies in a material with different alpha_xx, alpha_yy, '
                             'alpha_zz; members take one expansion coefficient: set alpha only')
        return arrays[0]

    def element_loss_factors(self) -> np.ndarray:
        """(m,) structural loss factor eta at the element midpoint cells (0 where no material sets it)."""
        return np.broadcast_to(material_cells(self.domain, LOSS_ARRAYS[0], self._element_cells), (self.n_elements,))

    def _check_density(self, what):
        if np.any(~(self.rho > 0.0)):
            raise ValueError(f'{self._label()}: {what} needs rho > 0 on every member')

    def _assemble(self):
        """Topology, element blocks, global K, M (C), the supports, loads and the checked K_ff factor."""
        import scipy.sparse
        self._build_topology()
        members = self._members
        nodes = self.element_nodes
        starts, ends = self.node_xyz[nodes[:, 0]], self.node_xyz[nodes[:, 1]]
        references = np.array([members[k].reference for k in self.element_member])
        self.lengths, self.axes = local_axes(starts, ends, references, self.space)
        self._element_cells = self._cells_at(0.5 * (starts + ends))
        youngs, poisson, rho = (material_cells(self.domain, name, self._element_cells)
                                for name in ('youngs_modulus', 'poisson_ratio', 'rho'))
        if np.any(~np.isfinite(youngs) | (youngs <= 0.0)):
            raise ValueError(f'{self._label()}: youngs_modulus must be > 0 on every member')
        check_structure_poisson(self.domain, self._label(), poisson, 'every member')
        self.youngs, self.rho = youngs, rho
        shear = youngs / (2.0 * (1.0 + poisson))
        sections = {name: np.array([getattr(members[k].section, name) for k in self.element_member])
                    for name in FrameSection.__dataclass_fields__}
        self.sections = sections
        stiffness, mass, geometric = local_blocks(self.lengths, youngs, shear, rho, sections, self.element_truss,
                                                  self.theory == 'timoshenko', self.rotary_inertia)
        transform, recovery = condensation(stiffness, self.release_start, self.release_end, self.element_truss)
        self.local_stiffness, self.condensation, self.recovery = stiffness, transform, recovery
        self.local_geometric = geometric
        selected = np.array([6 * end + component for end in (0, 1) for component in self.components])
        self._selected = selected

        def global_blocks(blocks):
            return _to_global(_congruent(transform, blocks), self.axes)[:, selected][:, :, selected]
        self.element_stiffness = global_blocks(stiffness)
        self.element_mass = global_blocks(mass)
        self.element_geometric = global_blocks(geometric)
        self.element_dofs = (nodes[:, :, None] * self.per_node + np.arange(self.per_node)).reshape(self.n_elements, -1)
        self.structure_stiffness = self._global(self.element_stiffness)
        self.mass = self._global(self.element_mass)
        self._assemble_supports()
        self.stiffness = (self.structure_stiffness + scipy.sparse.diags(self.springs)).tocsr()
        if len(self._link_set):   # their stiffness at no travel (a stop: none)
            dofs, blocks = self._link_set.dofs, self._link_set.blocks(np.zeros(self.n_dofs))
            width = dofs.shape[1]
            self.stiffness = self.stiffness + scipy.sparse.csr_matrix(
                (blocks.ravel(), (np.repeat(dofs, width, axis=1).ravel(), np.tile(dofs, (1, width)).ravel())),
                shape=self.stiffness.shape)
        alpha, beta = self.rayleigh
        self.damping = ((alpha * self.mass + beta * self.stiffness).tocsr() if (alpha != 0.0 or beta != 0.0)
                        else None)
        if self.dynamic and np.any(~(rho > 0.0)):
            raise ValueError(f'{self._label()}: dynamics ({self.time_integration}) needs rho > 0 on every member')
        self._assemble_loads()
        self._assemble_sampling()
        self._factors = {}
        self._free_dofs = np.flatnonzero(~self.held)
        self._static_factor = self._factor('static', self.stiffness)
        if self.large_rotation:
            self._large = self._large_solver()
        self._a = None
        if not (self._assembled and self._u.size == self.n_dofs):   # a re-assembly (materials changed) keeps the state
            self._u = np.zeros(self.n_dofs)
            self._v = np.zeros(self.n_dofs)
            self._reaction = np.zeros(self.n_dofs)
            self._show(self._u, self.time, None, np.zeros((self.n_elements, 6)))
        self._outputs = None
        self._dirty = False
        self._assembled = True
        self.finalize_notes = [f'{self._label()}: {self.n_nodes} nodes, {self.n_elements} elements, {self.n_dofs} '
                               f"dofs ({'space' if self.space else 'plane'} frame)"]
        if self.auto_held_nodes:
            self.finalize_notes.append(f'{self._label()}: rotations held at {self.auto_held_nodes} node(s) joined only '
                                       'by truss members or pinned ends (they carry no moment)')

    def _large_solver(self):
        """LargeRotation of the assembled frame; a pinned member end of a plane frame gets its own rotation unknown
        behind the nodal dofs."""
        from .frame_large_rotation import FrameElements, LargeRotation
        released = np.stack([self.release_start, self.release_end], axis=1) & ~self.element_truss[:, None]
        if self.space and np.any(released):
            names = dict.fromkeys(self._members[self.element_member[k]].name for k in np.flatnonzero(released.any(1)))
            raise ValueError(f"{self._label()}: large_rotation with pinned member ends is built for plane frames only "
                             f"(member(s) {', '.join(list(names)[:5])}): use truss members or rigid ends")
        dofs = self.element_dofs.copy()
        elements, ends = np.nonzero(released)
        dofs[elements, ends * self.per_node + self.per_node - 1] = self.n_dofs + np.arange(elements.size)
        own = self.local_stiffness[elements, 6 * ends + 5, 6 * ends + 5]
        nodes = np.flatnonzero(self.springs.reshape(-1, self.per_node).any(axis=1))
        springs = np.zeros((nodes.size, 6))
        springs[:, list(self.components)] = self.springs.reshape(-1, self.per_node)[nodes]
        chords = self.node_xyz[self.element_nodes[:, 1]] - self.node_xyz[self.element_nodes[:, 0]]
        return LargeRotation(
            self._label(), FrameElements(chords, self.lengths, self.axes, self.local_stiffness, self.local_geometric,
                                         self.element_truss, dofs, self._selected, self.space),
            (nodes[:, None] * self.per_node + np.arange(self.per_node), springs), self._link_set,
            np.concatenate([self.stiffness.diagonal(), own]),
            np.concatenate([~self.held, np.ones(elements.size, dtype=bool)]),
            model_check=model_check_of(self.domain), **self._newton)

    def _global(self, blocks):
        """Host CSR (n_dofs, n_dofs) of element blocks (m, d, d)."""
        import scipy.sparse
        width = self.element_dofs.shape[1]
        rows = np.repeat(self.element_dofs, width, axis=1).ravel()
        columns = np.tile(self.element_dofs, (1, width)).ravel()
        return scipy.sparse.csr_matrix((blocks.ravel(), (rows, columns)), shape=(self.n_dofs, self.n_dofs))

    def _assemble_supports(self):
        """held (n_dofs,) bool, springs (n_dofs,), the rotations of rotation-free nodes; ValueError for an
        unsupported connected part."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        per_node = self.per_node
        held = np.zeros(self.n_dofs, dtype=bool)
        springs = np.zeros(self.n_dofs)
        for support in self._supports:
            support.nodes = np.array([self._node_of(position) for _, position in support.points], dtype=np.int64)
            if support.springs is not None:
                for position, component in enumerate(self.components):
                    springs[support.nodes * per_node + position] += support.springs[component]
            else:
                for component in support.held:
                    held[support.nodes * per_node + self.components.index(component)] = True
        supported = (held | (springs != 0.0)).reshape(-1, per_node).any(axis=1)
        nodes = joined = self.element_nodes
        for link in self._links:
            ends = np.array([self._node_of(position) for _, position in link.points], dtype=np.int64)
            link.nodes = np.repeat(ends[:, None], 2, axis=1) if link.between == GROUND_LINK else ends[None]
            if np.any(link.curve.slope_at_rest()):   # a stop holds nothing until it is reached
                if link.between == GROUND_LINK:
                    supported[ends] = True
                else:
                    joined = np.concatenate([joined, link.nodes])
        self._link_set = LinkSet(self._links, per_node, 3 if self.space else 2)
        graph = coo_matrix((np.ones(len(joined)), (joined[:, 0], joined[:, 1])), shape=(self.n_nodes,) * 2)
        n_parts, part = connected_components(graph, directed=False)
        part_supported = np.bincount(part, weights=supported.astype(np.float64), minlength=n_parts) > 0.0
        if not np.all(part_supported):
            loose = np.flatnonzero(~part_supported[part])
            raise ValueError(f'{self._label()}: {n_parts - int(part_supported.sum())} connected part(s) of the frame '
                             'have no support (a free body): nodes at '
                             f"{', '.join(self._where(self.node_xyz[node]) for node in loose[:_MECHANISM_NODES])}"
                             f"{' ...' if loose.size > _MECHANISM_NODES else ''}; add a support or join the members")
        rotation_free = np.stack([self.element_truss | (self.release_start & (not self.space)),
                                  self.element_truss | (self.release_end & (not self.space))], axis=1)
        incident = np.bincount(nodes.ravel(), minlength=self.n_nodes)
        free_ends = np.bincount(nodes.ravel(), weights=rotation_free.ravel().astype(np.float64), minlength=self.n_nodes)
        auto = (incident > 0) & (free_ends == incident)
        rotations = [position for position, component in enumerate(self.components) if component >= 3]
        self._auto_held = np.zeros(self.n_dofs, dtype=bool)
        for position in rotations:
            self._auto_held[np.flatnonzero(auto) * per_node + position] = True
        self.auto_held_nodes = int(auto.sum())
        self.held = held | self._auto_held
        self.springs = np.where(self._auto_held, 0.0, springs)

    def _assemble_loads(self):
        """(unit vector (n_dofs,), q per element (m, 3) global or None, value(t)) terms of every mechanical load; the
        thermal loads go to self.temperature."""
        terms, constants = [], []   # self._constant_terms: per term, constant
        per_node = self.per_node
        for points, values, constant in self._nodal_loads:
            for position_index, component in enumerate(self.components):
                unit = np.zeros(self.n_dofs)
                dofs = np.array([self._node_of(position) for _, position in points]) * per_node + position_index
                unit[dofs] = 1.0
                if component >= 3 and np.any(self._auto_held[dofs]) and float(values[component](0.0)) != 0.0:
                    raise ValueError(f'{self._label()}: a nodal moment {FORCE_NAMES[component]} acts on a node joined '
                                     'only by truss members or pinned ends, which carries no moment (a mechanism)')
                terms.append((unit, None, values[component]))
                constants.append(constant)
        for names, q, factor, constant in self._distributed:
            loads = np.where(self._chosen_elements(names)[:, None], q, 0.0)
            terms.append((self._load_vector(loads), loads, factor))
            constants.append(constant)
        for gravity, factor, constant in self._self_weight:
            if np.any(~(self.rho > 0.0)):
                raise ValueError(f'{self._label()}: self_weight needs rho > 0 on every member')
            loads = (self.rho * self.sections['area'])[:, None] * gravity
            terms.append((self._load_vector(loads), loads, factor))
            constants.append(constant)
        self._load_terms, self._constant_terms = terms, constants
        beam = ~self.element_truss
        self.temperature.bind(self._element_expansion(), self.youngs * self.sections['area'],
                              beam * self.youngs * self.sections['second_moment_y'],
                              beam * self.youngs * self.sections['second_moment_z'])
        self.temperature.terms = [
            (*(np.where(self._chosen_elements(names), value, 0.0) for value in values), factor)
            for names, values, factor in self._thermal_loads]

    def _chosen_elements(self, names) -> np.ndarray:
        """Bool (m,) of the elements of the named members and member groups (None: every element)."""
        if names is None:
            return np.ones(self.n_elements, dtype=bool)
        member_index = {member.name: index for index, member in enumerate(self._members)}
        missing = [name for name in names if name not in member_index and name not in self._groups]
        if missing:
            raise ValueError(f"{self._label()}: member load on unknown member(s) or member feature(s) "
                             f"{', '.join(missing)}")
        return np.isin(self.element_member, [member_index[member] for name in names
                                             for member in ((name,) if name in member_index else self._groups[name])])

    def _local_vectors(self, loads) -> tuple:
        """(uncondensed local element vectors (m, 12), q (m, 3) along the local axes) of element loads (m, 3) q global
        [N/m] or (m, 6) with the thermal resultants."""
        q_local = np.einsum('mai,mi->ma', self.axes, loads[:, :3])
        vectors = local_loads(q_local, self.lengths, self.element_truss)
        if loads.shape[1] == 6 and np.any(loads[:, 3:]):
            columns, values = end_vectors(loads[:, 3:])
            vectors[:, columns] += values
        return vectors, q_local

    def _element_vectors(self, loads) -> np.ndarray:
        """(m, 2 per_node) global consistent element vectors of element loads (_local_vectors)."""
        condensed = np.einsum('mki,mk->mi', self.condensation, self._local_vectors(loads)[0])
        vectors = np.einsum('mai,mpa->mpi', self.axes, condensed.reshape(-1, 4, 3)).reshape(-1, 12)
        return vectors[:, self._selected]

    def _load_vector(self, loads) -> np.ndarray:
        return np.bincount(self.element_dofs.ravel(), weights=self._element_vectors(loads).ravel(),
                           minlength=self.n_dofs)

    def _external(self, t, part=EVERY):
        """(load vector (n_dofs,), element loads (m, 6): q global [N/m] and the thermal resultants) at time t of a part
        of the loads (line_dynamics)."""
        loads = np.zeros(self.n_dofs)
        q = np.zeros((self.n_elements, 6))
        for (unit, element_q, value), constant in zip(self._load_terms, self._constant_terms):
            if not takes(part, constant):
                continue
            factor = float(value(t))
            loads += factor * unit
            if element_q is not None:
                q[:, :3] += factor * element_q
        resultants = None if part == DRIVING else self.temperature.resultants(t)
        if resultants is not None:
            element_thermal = np.zeros((self.n_elements, 6))
            q[:, 3:] = element_thermal[:, 3:] = resultants
            loads += self._load_vector(element_thermal)
        return loads, q

    def _assemble_sampling(self):
        """Element samples and their window cells for the rasterised fields (SAMPLES_PER_CELL per smallest cell)."""
        widths = min(float(np.min(np.diff(edges))) for edges in self._window_edges)
        counts = np.maximum(2, np.ceil(self.lengths * SAMPLES_PER_CELL / widths).astype(np.int64) + 1)
        elements = np.repeat(np.arange(self.n_elements), counts)
        offsets = np.arange(elements.size) - np.repeat(np.cumsum(counts) - counts, counts)
        xi = offsets / (counts[elements] - 1.0)
        nodes = self.element_nodes
        points = (self.node_xyz[nodes[elements, 0]]
                  + xi[:, None] * (self.node_xyz[nodes[elements, 1]] - self.node_xyz[nodes[elements, 0]]))
        cells = []
        for axis, edges in enumerate(self._window_edges):
            cells.append(np.clip(np.searchsorted(edges, points[:, axis], side='right') - 1, 0, edges.size - 2))
        self._samples = (elements, xi, tuple(cells))
        self._window_shape = tuple(edges.size - 1 for edges in self._window_edges)

    # --- factors and mechanisms -------------------------------------------------------

    def _factor(self, key, matrix):
        """Checked, cached (SuperLU, scale) of the equilibrated free-dof block of matrix (mechanism named on a zero
        diagonal or a near-zero pivot)."""
        if key in self._factors:
            return self._factors[key]
        from ...fem.line_fem import restrict
        free = self._free_dofs
        if free.size == 0:
            raise ValueError(f'{self._label()}: every dof is held, nothing to solve')
        block = restrict(matrix, free)
        diagonal = block.diagonal()
        empty = np.flatnonzero(~(np.abs(diagonal) > 0.0))   # negative ones (a negative spring or damping) factorise
        if empty.size:
            raise ValueError(self._mechanism_text(free[empty[:_MECHANISM_NODES]], 'has no stiffness'))
        try:
            factor = equilibrated_superlu(block)
        except RuntimeError as exc:   # exactly singular
            raise ValueError(f'{self._label()}: singular stiffness ({exc}): a mechanism the supports and joints do not '
                             'hold') from None
        if not pivot_ratio(factor.lu) > PIVOT_FLOOR:
            raise ValueError(self._mechanism_text(free[self._null_dofs(factor.lu, factor.scale)], 'moves freely'))
        self.n_factorizations += 1
        self._factors[key] = (factor.lu, factor.scale)
        return self._factors[key]

    def _null_dofs(self, factor, scale) -> np.ndarray:
        """Free-dof indices carrying the near-null vector (three inverse iterations on the singular factor)."""
        from ...solvers.sparse_direct import superlu_solve
        vector = np.random.default_rng(0).standard_normal(scale.size)
        for _ in range(3):
            vector = superlu_solve(factor, vector)
            vector /= np.linalg.norm(vector)
        vector = np.abs(scale * vector)
        order = np.argsort(-vector)
        return order[vector[order] >= 0.1 * vector[order[0]]]

    def _mechanism_text(self, dofs, what) -> str:
        nodes = dict.fromkeys(int(dof) // self.per_node for dof in dofs)
        parts = []
        for node in list(nodes)[:_MECHANISM_NODES]:
            names = [GLOBAL_COMPONENTS[self.components[int(dof) % self.per_node]] for dof in dofs
                     if int(dof) // self.per_node == node]
            parts.append(f"{self._where(self.node_xyz[node])} along {' / '.join(dict.fromkeys(names))}")
        return (f"{self._label()}: singular stiffness, the frame {what} at node(s) {'; '.join(parts)}"
                f"{' ...' if len(nodes) > _MECHANISM_NODES else ''}: a mechanism the supports and joints do not hold "
                '(check the supports, pinned ends and truss bracing; a space-frame node with pinned members only needs '
                'truss members or a fixed support)')

    def _solve(self, factor, rhs) -> np.ndarray:
        """Full (n_dofs,) solution with held dofs 0 of a free-dof factor and a full rhs."""
        from ...solvers.sparse_direct import superlu_solve
        lu, scale = factor
        solution = np.zeros(self.n_dofs)
        solution[self._free_dofs] = scale * superlu_solve(lu, scale * rhs[self._free_dofs])
        if not np.all(np.isfinite(solution)):
            raise ValueError(f'{self._label()}: non-finite solution (a mechanism or a degenerate section)')
        return solution

    # --- solves -------------------------------------------------------------------

    def reset_frequency_response(self) -> None:
        import scipy.sparse

        from ...fem.line_fem import _equilibration
        from .frequency_response import FrequencyTerm, HarmonicSystem
        self._refuse_large_rotation('a frequency response')
        super().reset_frequency_response()
        response = self._response
        damping = () if response.damping is None else (
            FrequencyTerm(response.damping, lambda omega: 1j * omega, 'Rayleigh damping', (1j, 1)),)
        # the column map scales translations and rotations (N/m, N m) to a unit stiffness diagonal
        self._harmonic_system = HarmonicSystem(
            response.stiffness, response.loss, response.mass, ~self.held,
            column_map=scipy.sparse.diags(_equilibration(response.stiffness)).tocsr(), terms=damping)

    def _solve_response(self, omega, loads):
        """Complex (u, A u) of the harmonic system at omega: one SuperLU per frequency."""
        return self._harmonic_system.solve(omega, np.zeros(self.n_dofs), loads)

    def _settled(self, t, takes_part=lambda support: True):
        """(n_dofs,) prescribed values of the held dofs at t, 0 for the supports that do not take part; None when no
        support prescribes any."""
        settled = settled_displacement(self._label(), self.n_dofs, (
            (support.name, support.nodes * self.per_node + self.components.index(component),
             value if value is None or takes_part(support) else (lambda t: 0.0))
            for support in self._supports for component, value in zip(support.held, support.values)), t)
        if settled is not None and np.any(settled[self._auto_held]):
            raise ValueError(f'{self._label()}: a support prescribes the rotation of a node joined only by truss '
                             'members or pinned ends, which nothing would feel')
        return settled

    def _solve_static(self, loads, t) -> np.ndarray:
        """K u = loads on the free dofs with the supports at their prescribed values at t."""
        settled = self._settled(t)
        if settled is None:
            return self._solve(self._static_factor, loads)
        return settled + self._solve(self._static_factor, loads - self.stiffness @ settled)

    def _empty_loads(self) -> dict:
        """buckling_loads.SplitLoads hook."""
        return {**{name: [] for name in ('_supports', '_nodal_loads', '_distributed', '_self_weight', '_thermal_loads',
                                         'temperature.terms')}, 'temperature.injected': None}

    def _constant_geometric(self):
        """K_sigma of the static state of the constant loads alone (buckling_loads); None without any."""
        if not self.splits_loads:
            return None
        inputs = self.constant_load_inputs()
        if self.constant_coupled_loads:
            inputs.share(('temperature.injected',))
        for name in ('_load_terms', '_constant_terms'):   # rebuilt inside
            inputs.put(name, [])
        with inputs.active():
            for support in self._supports:
                support.nodes = np.array([self._node_of(position) for _, position in support.points], dtype=np.int64)
            self._assemble_loads()
            loads, element_loads = self._external(self.time)
            return self._geometric_stiffness(self._solve_static(loads, self.time), element_loads)

    # --- load path (load_path.LoadPathFollowing) ------------------------------------

    def _path_loads(self, constant) -> tuple:
        """(nodal loads over the unknowns, element loads (m, 6)[, held values]) at t = 0 of what a load path keeps
        constant, or of what it scales (load_path_scales); held values where a support prescribes any."""
        scales = self.load_path_scales
        nodal, elements = np.zeros(self._large.n_dofs), np.zeros((self.n_elements, 6))
        for (unit, element_q, value), fixed in zip(self._load_terms, self._constant_terms):
            if (fixed or scales == SCALE_TEMPERATURE) == constant:
                if element_q is None:
                    nodal[:self.n_dofs] += float(value(0.0)) * unit
                else:
                    elements[:, :3] += float(value(0.0)) * element_q
        thermal = self.temperature.resultants(0.0) if constant == (scales == SCALE_LOADS) else None
        if thermal is not None:
            elements[:, 3:] = thermal
        held = self._large_held(0.0, lambda support: (support.constant or scales == SCALE_TEMPERATURE) == constant)
        return nodal, elements, *held

    def _large_held(self, t, takes_part=lambda support: True) -> tuple:
        """(_settled over the unknowns of the large-rotation solver,), () when no support prescribes a value."""
        settled = self._settled(t, takes_part)
        return () if settled is None else (np.concatenate([settled, np.zeros(self._large.n_dofs - self.n_dofs)]),)

    def _path_start(self) -> tuple:
        if not self.large_rotation:
            raise ValueError(f'{self._label()}: a load path needs large_rotation (without it the deflection is '
                             'proportional to the load)')
        if self._dirty:
            self._assemble()
        constant, live = self._path_loads(True), self._path_loads(False)
        self._large.shown_only = True   # from the unloaded frame
        self._large.solve(*constant)
        self.n_static_solves += 1
        turning = np.zeros(self._large.n_dofs, dtype=bool)   # unknowns on which a moment makes the tangent unsymmetric
        if self.space:
            turning.reshape(-1, 6)[:, 3:] = True
        moments = turning & self._large.free_mask & ((constant[0] != 0.0) | (live[0] != 0.0))
        return self._large, constant, live, not np.any(moments)

    def _path_weight(self) -> np.ndarray:
        """Share of the members' length per translation, x the squared radius of gyration per rotation."""
        section = self.sections
        bending = section['second_moment_z'] + (section['second_moment_y'] if self.space else 0.0)
        share = np.repeat((0.5 * self.lengths / self.lengths.sum())[:, None], 2 * self.per_node, axis=1)
        turning = np.tile([component >= 3 for component in self.components], 2)
        share[:, turning] *= (bending / section['area'])[:, None]
        return np.bincount(self._large.dofs.ravel(), weights=share.ravel(), minlength=self._large.n_dofs)

    def _show_path_state(self, u, loads, reaction, load_factor) -> None:
        self._u, self._reaction = u[:self.n_dofs].copy(), reaction[:self.n_dofs]
        self._solved = True
        self.selected_resonance = self.selected_buckling_mode = None
        self._show(self._u, 0.0, None, loads[1])

    def _path_reactions(self) -> dict:
        forces = {support.name: sum(self._support_forces(support, node, self._u, self._reaction)
                                    for node in support.nodes) for support in self._supports}
        return {**{name: dict(zip(self.force_columns, (float(value) for value in total)))
                   for name, total in forces.items()},
                **{link.name: {'F_along': float(self._link_state(link)[1].sum())} for link in self._links}}

    def _link_state(self, link) -> tuple:
        """(travel [m], force [N]) per link of a feature in the last solved state."""
        links, part = self._link_set, self._link_set.slices[link.name]
        travel = links.travel(self._u)
        return travel[part], links.force(travel)[part]

    def _largest_displacement(self) -> float:
        return float(np.linalg.norm(self.nodal_displacements()[:, :3], axis=1).max())

    def _probe_values(self) -> dict:
        return {name: self.node_value(self._node_of(point.position), probe.field_component)
                for name, (probe, point) in zip(self._probe_names, self.probes)}

    def _probe_unit(self, name) -> str:
        return FIELD_INFOS[self.probes[self._probe_names.index(name)][0].field_component].unit

    def _refuse_large_rotation(self, what):
        if self.large_rotation:
            raise ValueError(f'{self._label()}: {what} is linear about the undeformed frame: switch large_rotation off')

    def _static_solve(self, t):
        """K u = f(t) with the supports held (large_rotation: the Newton solve); reactions K u - f."""
        if self._dirty:
            self._assemble()
        loads, q = self._external(t)
        if self._large is not None:
            nodal = np.zeros(self._large.n_dofs)
            for unit, element_q, value in self._load_terms:
                if element_q is None:
                    nodal[:self.n_dofs] += float(value(t)) * unit
            solution = self._large.solve(nodal, q, *self._large_held(t))
            self._u = solution[:self.n_dofs].copy()
            self._reaction = self._large.state_forces(solution, nodal, q)[2][:self.n_dofs]
        else:
            self._u = self._solve_static(loads, t)
            self._reaction = self.stiffness @ self._u - loads
        self.n_static_solves += 1
        self._solved = True
        self.selected_resonance = self.selected_buckling_mode = None
        self._show(self._u, t, None, q)
        return loads

    def _dynamic_step(self, start, end):
        """One generalised-alpha (Newmark: alpha_m = alpha_f = 0) step [start, end]; linear: one solve on the cached
        factor of the effective matrix."""
        kept = [key[1] for key in self._factors if key[0] == 'effective']
        dt = kept_step_size(end - start, kept)
        mass, damping, stiffness = self.mass, self.damping, self.stiffness
        alpha_m, alpha_f, gamma, beta = self._alpha_m, self._alpha_f, self._gamma, self._beta
        if self._a is None:   # rest start: M_ff a0 = (f0 - K u0 - C v0)_f
            loads0, _ = self._external(start)
            rhs = loads0 - stiffness @ self._u - (damping @ self._v if damping is not None else 0.0)
            self._a = self._solve(self._factor('mass', mass), rhs)
            self._loads0 = loads0
        u0, v0, a0, loads0 = self._u, self._v, self._a, self._loads0
        loads1, q = self._external(end)

        def kinematics(u1):
            a1 = (u1 - u0 - dt * v0) / (beta * dt * dt) - (0.5 / beta - 1.0) * a0
            return a1, v0 + dt * ((1.0 - gamma) * a0 + gamma * a1)

        a_zero, v_zero = kinematics(np.zeros(self.n_dofs))
        residual = (mass @ ((1.0 - alpha_m) * a_zero + alpha_m * a0) + alpha_f * (stiffness @ u0)
                    - ((1.0 - alpha_f) * loads1 + alpha_f * loads0))
        if damping is not None:
            residual += damping @ ((1.0 - alpha_f) * v_zero + alpha_f * v0)
        key = ('effective', dt)
        if key not in self._factors:
            if len(kept) >= KEPT_STEP_FACTORS:
                self._factors.pop(('effective', kept[0]))
            effective = ((1.0 - alpha_m) / (beta * dt * dt)) * mass + (1.0 - alpha_f) * stiffness
            if damping is not None:
                effective = effective + ((1.0 - alpha_f) * gamma / (beta * dt)) * damping
            self._factor(key, effective.tocsr())
        u1 = self._solve(self._factors[key], -residual)
        a1, v1 = kinematics(u1)
        self._u, self._v, self._a, self._loads0 = u1, v1, a1, loads1
        self._reaction = mass @ a1 + stiffness @ u1 - loads1 + (damping @ v1 if damping is not None else 0.0)
        self._show(u1, end, None, q)

    def _translation_normalised(self, vector) -> np.ndarray:
        """vector / s, s the peak node translation magnitude signed so that its largest component is positive; a mode
        that barely translates (peak translation below 1e-8 x frame size x peak rotation, such as the torsion modes of
        a straight space frame member) is scaled to a peak rotation of 1 rad instead."""
        per_node = vector.reshape(-1, self.per_node)
        moves = 3 if self.space else 2
        translations, rotations = per_node[:, :moves], per_node[:, moves:]
        magnitude = np.linalg.norm(translations, axis=1)
        turn = np.linalg.norm(rotations, axis=1)
        size = self.tolerance / NODE_TOLERANCE
        chosen = translations
        if not magnitude.max() > 1e-8 * size * turn.max():
            chosen, magnitude = rotations, turn
        peak = int(np.argmax(magnitude))
        if not magnitude[peak] > 0.0:
            raise ValueError(f'{self._label()}: a zero mode vector')
        value = chosen[peak, int(np.argmax(np.abs(chosen[peak])))]
        return vector / (magnitude[peak] * math.copysign(1.0, value))

    def _geometric_stiffness(self, displacement, element_loads):
        """CSR sum N K_G1 of the axial forces N (at the element middles) of a static state."""
        ends, q_local, _ = self._end_state(displacement, element_loads)
        axial = section_forces(ends, q_local, 0.5 * self.lengths)[:, 0]
        return self._global(axial[:, None, None] * self.element_geometric)

    def _prestressed_stiffness(self, part=EVERY):
        """K + K_sigma of the static state of the settled supports and a part of the loads (EVERY, STATIC) at the
        current time."""
        loads, element_loads = self._external(self.time, part)
        geometric = self._geometric_stiffness(self._solve_static(loads, self.time), element_loads)
        return prestressed_stiffness(self._label(), self.stiffness, geometric, self._free_dofs,
                                     PRESTRESS_SOURCES[part])

    def solve_eigenfrequencies(self, n_resonances):
        """BeamEigenSolve of the n_resonances undamped modes nearest target_frequency (K - omega^2 M on the free
        dofs, line_fem.line_eigenpairs; prestressed_modes: K + K_sigma of the static state of every load); mode 1
        shown."""
        from ...fem.line_fem import line_eigenpairs
        self._refuse_large_rotation('an eigenfrequency solve')
        if self._dirty:
            self._assemble()
        self._check_density('an eigenfrequency solve')
        count = int(n_resonances)
        if count < 1:
            raise ValueError(f'{self._label()}: n_resonances must be >= 1, got {n_resonances!r}')
        started = time.perf_counter()
        free = self._free_dofs
        warnings = []
        if count > free.size:
            warnings.append(f'{count} modes asked, the frame has {free.size} free dofs')
            count = free.size
        target = (2.0 * math.pi * self.target_frequency) ** 2
        stiffness = self._prestressed_stiffness() if self.prestressed_modes else self.stiffness
        values, vectors = line_eigenpairs(stiffness, self.mass, free, count, target)
        if np.any(np.iscomplex(values)) or np.any(values.real <= 0.0):
            raise ValueError(f'{self._label()}: non-positive or complex omega^2 ({values}): check rho > 0 and the '
                             'supports')
        resonances = []
        for value, vector in zip(values.real, vectors.T.real):
            omega = math.sqrt(float(value))
            resonances.append(BeamResonance(omega / (2.0 * math.pi), omega, self._translation_normalised(vector)))
        self.eigen_solve = BeamEigenSolve(resonances, {
            'n_requested': int(n_resonances), 'n_free': int(free.size), 'target_frequency': self.target_frequency,
            'eigen_seconds': time.perf_counter() - started, 'warnings': warnings})
        self.n_eigen_solves += 1
        self._solved = True
        self.selected_buckling_mode = None
        if resonances:
            self.select_resonance(1)
        return self.eigen_solve

    def select_resonance(self, number):
        if self.eigen_solve is None or not 1 <= int(number) <= len(self.eigen_solve.resonances):
            raise ValueError(f'{self._label()}: no resonance {number}')
        self.selected_resonance = int(number)
        self._show(self.eigen_solve.resonances[number - 1].displacement, self.time, None,
                   np.zeros((self.n_elements, 6)))

    def solve_buckling(self, n_modes):
        """BucklingSolve: the static state of every load (element axial force N at the element middle), K_G = sum N
        K_G1, then the smallest positive lambda of (K + lambda K_G) phi = 0 (-K_G phi = mu K phi, lambda = 1 / mu:
        dense eigh up to DENSE_BUCKLING_DOFS free dofs, else ARPACK 'LA' with the cached K_ff factor); mode 1 shown.
        Constant loads: K + K_G of their state in place of K, K_G that of the others (buckling_loads)."""
        import scipy.linalg

        from ...fem.line_fem import _equilibration, _scaled, restrict
        count = int(n_modes)
        if count < 1:
            raise ValueError(f'{self._label()}: n_modes must be >= 1, got {n_modes!r}')
        self._refuse_large_rotation('a buckling solve')
        started = time.perf_counter()
        self._static_solve(self.time)
        elastic, geometric = self.stiffness, self._geometric_stiffness(self._u, self._shown_loads)
        constant = self._constant_geometric()
        if constant is not None:
            elastic, geometric = split_pencil(self._label(), elastic, geometric, constant)
        free = self._free_dofs
        if free.size < 2:
            raise ValueError(f'{self._label()}: {free.size} free dof(s), nothing can buckle')
        stiffness = restrict(elastic, free)
        pencil = -restrict(geometric, free)
        if not np.any(pencil.data):
            raise ValueError(f'{self._label()}: no axial force in the static state: apply a load that compresses a '
                             'member')
        wanted = min(count, free.size - 1)
        if free.size <= DENSE_BUCKLING_DOFS:
            scale = _equilibration(stiffness)
            if constant is not None:
                require_stable(self._label(), _scaled(stiffness, scale))
            mu, vectors = scipy.linalg.eigh(_scaled(pencil, scale).toarray(), _scaled(stiffness, scale).toarray())
            vectors = scale[:, None] * vectors
        else:
            if np.any(self.springs < 0.0):   # an indefinite inner product: wrong factors without a sign of it
                raise ValueError(f'{self._label()}: linear buckling with a negative spring stiffness is solved up to '
                                 f'{DENSE_BUCKLING_DOFS} free dofs only, got {free.size} (its eigensolver needs a '
                                 'positive definite stiffness)')
            if constant is None:
                lu, scale = self._static_factor
            else:
                factor = equilibrated_superlu(stiffness)
                lu, scale = factor.lu, factor.scale
                require_stable(self._label(), _scaled(stiffness, scale), lu)
            from ...solvers.sparse_direct import superlu_solve
            mu, vectors = self_adjoint_pairs(
                lambda rows: scale[:, None] * superlu_solve(lu, scale[:, None] * (pencil @ rows)),
                lambda rows: stiffness @ rows, free.size, wanted, algebraic=True)
        top = float(np.max(np.abs(mu))) if mu.size else 0.0
        positive = np.flatnonzero(mu > MU_FLOOR * top)
        order = positive[np.argsort(-mu[positive])][:count]
        modes = []
        for index in order:
            full = np.zeros(self.n_dofs)
            full[free] = vectors[:, index]
            modes.append(BucklingMode(load_factor=float(1.0 / mu[index]),
                                      displacement=self._translation_normalised(full),
                                      scaled_only=constant is not None))
        warnings = []
        if len(modes) < count:
            warnings.append(f'{len(modes)} of {count} positive buckling load factors found: the frame is mostly in '
                            'tension (the reversed load may buckle) or has too few free dofs')
        seconds = time.perf_counter() - started
        self.buckling_solve = BucklingSolve(modes, {
            'n_requested': count, 'n_free': int(free.size), 'eigenvalues_requested': int(wanted),
            'eigenvalues_converged': int(mu.size), 'negative': int(mu.size - positive.size),
            'operator_applications': 0, 'factor_seconds': 0.0, 'eigen_seconds': seconds, 'wall_seconds': seconds,
            'warnings': warnings, **({} if constant is None else {'constant_loads': True})})
        self.n_buckling_solves += 1
        self.selected_resonance = None
        if modes:
            self.select_buckling_mode(1)
        return self.buckling_solve

    def select_buckling_mode(self, number):
        if self.buckling_solve is None or not 1 <= int(number) <= len(self.buckling_solve.modes):
            raise ValueError(f'{self._label()}: no buckling mode {number}')
        self.selected_buckling_mode = int(number)
        mode = self.buckling_solve.modes[number - 1]
        self._show(mode.displacement, self.time, mode.load_factor, np.zeros((self.n_elements, 6)))

    # --- outputs ------------------------------------------------------------------

    def _show(self, displacement, t, factor, loads, imaginary=None, frequency=None):
        """Show a displacement over every dof with its element loads (m, 6) (zero for a mode shape); imaginary,
        frequency [Hz]: the imaginary part of a frequency response whose real part `displacement` is."""
        self._shown_imaginary, self._shown_frequency = imaginary, frequency
        self._shown_u = np.array(displacement, dtype=np.float64)
        self._shown_loads = np.array(loads, dtype=np.float64)
        self._shown_factor = factor
        self._shown_time = t
        self._outputs = self.selected_path_point = None

    def nodal_displacements(self, displacement=None) -> np.ndarray:
        """(n_nodes, 6) global (u_x, u_y, u_z, theta_x, theta_y, theta_z) of the shown state (or `displacement`)."""
        values = self._shown_u if displacement is None else displacement
        full = np.zeros((self.n_nodes, 6))
        full[:, list(self.components)] = values.reshape(-1, self.per_node)
        return full

    def mode_surface(self):
        """structural_modes.ModeSurface of the frame: every element an equal-area square tube (clipped to a visible
        width) moving with its end displacements, released end rotations included."""
        from .structural_modes import display_half_widths, tube_surface
        if self._dirty:
            self._assemble()
        half = display_half_widths(0.5 * np.sqrt(self.sections['area']), self.tolerance / NODE_TOLERANCE)
        low, high = np.zeros(3), np.zeros(3)
        for axis, edges in enumerate(self._window_edges):
            low[axis], high[axis] = edges[0], edges[-1]

        def local_ends(vector):
            ends = self.nodal_displacements(vector)[self.element_nodes]
            local = np.einsum('mai,mpi->mpa', self.axes, ends.reshape(-1, 4, 3)).reshape(-1, 12)
            return np.einsum('mij,mj->mi', self.condensation, local).reshape(-1, 2, 6)
        return tube_surface(self.node_xyz[self.element_nodes[:, 0]], self.node_xyz[self.element_nodes[:, 1]], self.axes,
                            np.stack([half, half], axis=1), self.rho, self.element_truss, (low, high), local_ends)

    def _end_state(self, displacement, element_loads, imaginary=None) -> tuple:
        """(start-end local forces (m, 12) s = K u - f with the released rotations recovered, local loads (m, 3),
        element end displacements (m, 2, 6) global) of a state; imaginary: Im u of a frequency response (forces at
        phase 0 with the structural loss, line_dynamics)."""
        ends_global = strained = self.nodal_displacements(displacement)[self.element_nodes]
        if self._large is not None:   # the shown state is the last converged one
            if self._large.accepted is None:
                return np.zeros((self.n_elements, 12)), np.zeros((self.n_elements, 3)), ends_global
            return (*self._large.state_forces(*self._large.accepted)[:2], ends_global)
        if imaginary is not None:
            strained = ends_global - (self.element_loss_factors()[:, None, None]
                                      * self.nodal_displacements(imaginary)[self.element_nodes])
        local = np.einsum('mai,mpi->mpa', self.axes, strained.reshape(-1, 4, 3)).reshape(-1, 12)
        loads, q_local = self._local_vectors(element_loads)
        full = (np.einsum('mij,mj->mi', self.condensation, local)
                + np.einsum('mij,mj->mi', self.recovery, loads))
        return np.einsum('mij,mj->mi', self.local_stiffness, full) - loads, q_local, ends_global

    def large_shape(self) -> dict:
        """{deformed_axes (m, 3, 3), end_rotations (m, 2, 3)} of a converged large_rotation state, else {}."""
        if self._large is None or self._large.accepted is None:
            return {}
        axes, turns = self._large.shape(self._large.accepted[0])
        return {'deformed_axes': np.array(axes), 'end_rotations': np.array(turns)}

    def _ensure_outputs(self) -> dict:
        if self._outputs is None:
            ends, q_local, ends_global = self._end_state(self._shown_u, self._shown_loads, self._shown_imaginary)
            self._outputs = {'ends': ends, 'q_local': q_local, 'ends_global': ends_global, 'fields': {}}
        return self._outputs

    def element_section_forces(self) -> np.ndarray:
        """(m, 2, 6) N, V_y, V_z, T, M_y, M_z at both ends of every element in the shown state."""
        outputs = self._ensure_outputs()
        return np.stack([section_forces(outputs['ends'], outputs['q_local'], 0.0 * self.lengths),
                         section_forces(outputs['ends'], outputs['q_local'], self.lengths)], axis=1)

    def _sample_values(self, component) -> np.ndarray:
        """(n_samples,) values of a field at the element samples of the shown state."""
        outputs = self._ensure_outputs()
        elements, xi, _ = self._samples
        if component in SECTION_FORCE_NAMES:
            index = SECTION_FORCE_NAMES.index(component)
            return section_forces(outputs['ends'][elements], outputs['q_local'][elements],
                                  xi * self.lengths[elements])[:, index]
        def along(ends):
            return (1.0 - xi)[:, None] * ends[:, 0] + xi[:, None] * ends[:, 1]
        if component.endswith('_im') or (component == 'u_abs' and self._shown_imaginary is not None):
            if self._shown_imaginary is None:
                return np.zeros(xi.size)
            imaginary = along(self.nodal_displacements(self._shown_imaginary)[self.element_nodes][elements])
            if component != 'u_abs':
                return imaginary[:, DISPLACEMENT_NAMES.index(component[:-3])]
            return np.linalg.norm(along(outputs['ends_global'][elements])[:, :3] + 1j * imaginary[:, :3], axis=1)
        values = along(outputs['ends_global'][elements])
        if component == 'u_abs':
            return np.linalg.norm(values[:, :3], axis=1)
        return values[:, DISPLACEMENT_NAMES.index(component)]

    def window_field(self, component):
        """Float32 window-shaped run-backend array of a field rasterised along the members (0 off them; a cell several
        members cross shows the last one)."""
        if component not in FIELD_INFOS:
            raise KeyError(f"{self._label()} has no field '{component}'")
        if not self._assembled:
            return self.xp.zeros(tuple(w.stop - w.start for w in self._window), dtype=DTYPE)
        fields = self._ensure_outputs()['fields']
        if component not in fields:
            values = np.zeros(self._window_shape, dtype=DTYPE)
            values[self._samples[2]] = self._sample_values(component)
            fields[component] = values
        return self.xp.asarray(fields[component])

    def node_value(self, node, component) -> float:
        values = self.nodal_displacements()[node]
        if component == 'u_abs':
            return float(np.linalg.norm(values[:3]))
        return float(values[DISPLACEMENT_NAMES.index(component)])

    def probe_phasors(self, point, components) -> dict:
        """{u_x / u_y / u_z: complex amplitude} at the node of a probe point in the shown frequency response."""
        node = self._node_of(point.position)
        real, imaginary = (self.nodal_displacements(part)[node] for part in (self._shown_u, self._shown_imaginary))
        return {name: complex(real[index], imaginary[index])
                for index, name in enumerate(DISPLACEMENT_NAMES) if name in components}

    @property
    def supports(self) -> list:
        return self._supports

    def _support_forces(self, support, node, displacement, reaction) -> np.ndarray:
        """(per_node,) force of a support on one of its nodes: the reaction it holds, or the spring force -k u."""
        dofs = node * self.per_node + np.arange(self.per_node)
        if support.springs is not None:
            if self._large is not None:
                return -self._large.spring_forces(support.springs[None], displacement[dofs][None])[0]
            return -support.springs[list(self.components)] * displacement[dofs]
        forces = np.where(self.held[dofs], reaction[dofs], 0.0)
        return np.where([component in support.held for component in self.components], forces, 0.0)

    def harmonic_support_forces(self, support) -> dict:
        """{force column: complex amplitude} of the last frequency solve, summed over the support's nodes."""
        total = sum(self._support_forces(support, node, self._harmonic_u, self._harmonic_reaction)
                    for node in support.nodes)
        return dict(zip(self.force_columns, total))

    def support_rows(self, support) -> list:
        """[[feature, x, y(, z), forces...]] per node of a support at the end of the last solve: the reaction (holds;
        dynamics: with inertia and damping) or the spring force -k u, global components."""
        if not self._solved:
            raise ValueError(f"support '{support.name}': not solved yet")
        rows = []
        for node in support.nodes:
            forces = self._support_forces(support, node, self._u, self._reaction)
            position = self.node_xyz[node][:3 if self.space else 2]
            rows.append([support.name, *(float(value) for value in position), *(float(value) for value in forces)])
        return rows

    def link_rows(self, link) -> list:
        """[[feature, point(s), travel, force]] per link at the end of the last solve."""
        if not self._solved:
            raise ValueError(f"'{link.name}': not solved yet")
        labels = [label for label, _ in link.points]
        if link.between == NODE_LINK:
            labels = [' - '.join(labels)]
        return [[link.name, label, float(travel), float(force)]
                for label, travel, force in zip(labels, *self._link_state(link))]

    def member_force_rows(self) -> list:
        """[[member, element, end, position, section forces...]] of every element end in the shown state (position
        along the member from its start [m])."""
        forces = self.element_section_forces()
        chosen = list(PLANE_SECTION_FORCES) if not self.space else list(range(6))
        rows = []
        for element in range(self.n_elements):
            name = self._members[self.element_member[element]].name
            for end, label in enumerate(('start', 'end')):
                rows.append([name, element + 1, label, float(self.element_positions[element, end]),
                             *(float(value) for value in forces[element, end, chosen])])
        return rows

    def time_label(self):
        if self.selected_path_point is not None:
            return self.path_label()
        if self.selected_resonance is not None:
            resonance = self.eigen_solve.resonances[self.selected_resonance - 1]
            return f'resonance {self.selected_resonance}: {resonance.text()}'
        if self.selected_buckling_mode is not None:
            mode = self.buckling_solve.modes[self.selected_buckling_mode - 1]
            return f'buckling mode {self.selected_buckling_mode}: {mode.text()}'
        if self._shown_frequency is not None:
            return f'f = {self._shown_frequency:.6g} Hz'
        return f't = {self._shown_time:.6g} s' if self.stepping else None

    def _record_probes(self, t, replace_same_time):
        record_reactions(self, t)
        for probe, point in self.probes:
            probe.record_value(np.float32(self.node_value(self._node_of(point.position), probe.field_component)), t,
                               replace_same_time)


class FrameRenderer(PhysicsRenderer):
    """Window fields of a frame rasterised along its members (FramePhysics.window_field)."""

    field_infos = FIELD_INFOS

    def __init__(self, physics):
        self.physics = physics
        self.name = physics.name

    def device_field(self, component):
        self.field_info(component)
        return self.physics.window_field(component)

    def time_label(self):
        return self.physics.time_label()
