"""Flat-facet Reissner-Mindlin shell (type shell, definition_shell.py): the 2D triangle mesh is the parameter domain
(x, y) of a surface in 3D ('flat': X = x, Y = y, Z = 0; 'cylinder' of radius R about the Y axis: x the arc length,
X = R sin(x / R), Y = y, Z = R cos(x / R); 'sphere' of radius R: x = R lambda, y = R beta (longitude and latitude
arcs, pole on the Y axis), X = R cos(beta) sin(lambda), Y = R sin(beta), Z = R cos(beta) cos(lambda); 'explicit':
X = x, Y = y, Z = f(x, y); outward / upward normals), every triangle the flat facet through its three mapped nodes. Six
global dofs per node (u_X, u_Y, u_Z, theta_X, theta_Y, theta_Z: right-hand rotations about the global axes); per facet
a local frame, a CST membrane, MITC3 bending + transverse shear (plate.mitc3_blocks) and a drilling penalty, rotated to
the global dofs. Stationary (pressure along the facet normal, global surface loads, edge loads, point forces),
eigenfrequency (consistent mass), linear_buckling (geometric stiffness of the membrane forces), time_dependent
(quasi_static, Newmark, generalised-alpha with Rayleigh damping: plate_shell_dynamics) and frequency_response
(plate_shell_response) studies. Host numpy assembly, scipy sparse solves."""
# Facet frame: J = dX/dp of the facet (3 x 2) from its edges, e1 = J[:, 0] / |J[:, 0]| (the mesh x direction: hoop on
# the cylinder), e3 = J[:, 0] x J[:, 1] / |...| (the surface normal for counterclockwise parameter triangles), e2 = e3 x
# e1; R (rows e1, e2, e3) maps global vectors to local ones, translations and rotations alike. Local element dofs 6 k +
# (u_1, u_2, u_3, theta_1, theta_2, theta_3). Membrane: CST, N = D_m (du_1/dx_1, du_2/dx_2, du_1/dx_2 + du_2/dx_1),
# D_m = E h / (1 - nu^2) [[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]. Bending: the plate's MITC3 on (w, beta_x,
# beta_y) = (u_3, theta_2, -theta_1) (in-plane displacement z beta = z (theta_2, -theta_1)). Drilling: alpha G h
# int (theta_3 - omega)^2 dA, omega = (du_2/dx_1 - du_1/dx_2) / 2 (CST constant, theta_3 P1, edge-midpoint rule:
# exact), zero for rigid rotations; it only removes the singular theta_3 of flat regions (alpha 1e-3 default; theta_3
# is P1 in the integral, so no zero-mean checkerboard of theta_3 escapes it). Mass: rho h P1 consistent on the
# translations, rho h^3 / 12 on all three rotations (isotropic: the same in global dofs). K_sigma = int grad(u_c)^T N
# grad(u_c) dA summed over the three local translation components (an isotropic block, the same in global dofs).
# Flat surface + pinned edges + theta_X held on x faces / theta_Y on y faces is exactly the plate's hard simple
# support: the bending and membrane blocks decouple and the bending block is the plate's. Supports: fixed (6 dofs),
# pinned (translations), constraint (chosen global dofs, on edges or points), symmetry on outer faces (u along the
# plane normal and the two in-plane rotation components; the plane normal must be a global axis there). Surfaces: the
# node positions and the exact node frames (symmetry planes, u_normal) are analytic, except 'explicit', whose slopes
# f_x, f_y are central differences of f at the nodes (step 1e-5 of the mesh's coordinate scale: ~1e-10 relative); the
# sphere refuses its poles (|y| >= pi R / 2: the parameterisation degenerates there, model a polar cap with a hole or
# as an explicit surface). Closed seam (cylinder, sphere, mesh x span 2 pi R, matching x_lo / x_hi nodes from the
# periodic mesher): each x_hi node is tied to its x_lo partner (_node_map): element dofs, loads, supports and initial
# values use the x_lo node, the x_hi node is held and its shown values copied (the geometry keeps the x_hi
# positions, which coincide). Loads are callables of t evaluated at the end of each step (as the beam); couplings add
# the source slots coupled_load_x / _y / _z (kept until the next injection); dynamics:
# plate_shell_dynamics.LinearDynamics on K and the consistent mass (initial values at the nodes, held dofs start at 0,
# rest-start acceleration). Layered sections (laminate.py: `layers`, a LayerStack): N = A eps + B kappa + N0, M = B eps
# + D kappa + M0 in the facet frame, the shear stiffness of the stack, the mass per area with the first moment m1 (local
# u_1 with theta_2: +m1, u_2 with theta_1: -m1), m2 on all three rotations, the drilling scale from A; the initial
# resultants N0, M0 (film stress, thermal strain, voltages) are the load f = -int (B_m^T N0 + B_b^T M0) dA. Prestress:
# the linear static solve has no stress stiffening; prestressed_modes adds K_sigma of the static membrane forces (N0
# included) to K for the modes, linear_buckling scales every load, N0 and M0 included, with lambda, but those marked
# constant (constant=True, buckling_loads). large_deflection: shell_large_deflection.py replaces the static solve,
# shell_large_dynamics.py the time step with inertia, load_path.py follows the equilibria beyond a limit point; the
# modes are those of the tangent at the static state. The frequency response vibrates about the same static states, but
# of the constant loads alone (constant=True). Several
# patches (shell_patches: `structure`, None for one surface): each drawn patch has its own placement; joined lines share
# dof-owning nodes through _node_map like a closed seam, or hang on each other (`_ties`): then K, M, K_sigma, the loss
# operator and every load vector are reduced by E^T . E right after their assembly, hanging dofs count as unused and
# _expand gives their values, so all solves see the reduced system only. No penalty and no extra drilling stiffness at a
# joint: a rotation about the normal of one patch is a bending rotation of the other, whose stiffness holds it; the
# moment about a facet's normal goes through its in-plane forces, not through the drilling penalty. Ribs (shell_ribs)
# add their stiffness, mass and geometric stiffness on the shell's dofs before that reduction. Not
# here: shells meshed in 3D (tetrahedral models' sheets are planar zero-thickness EM conditions), curved / higher-order
# (MITC6) elements, Allman membrane (the CST membrane locks in bending-dominated curved shells: refine),
# finite curvature, follower pressure.
import math
import time
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import TRIANGLE_MESH
from ...core.model_check import model_check_of
from ...core.monitors import FieldProbe
from ...core.renderer import FieldInfo
from ...core.run_log import modes_text
from ...core.solver_base import ONE_LONG_STEP, PhysicsSolver, quasi_static_step
from ...fem.assembly import scatter_local
from ...fem.renderer import FEMFieldRenderer
from ...solvers.block_krylov import self_adjoint_pairs
from .buckling import MU_FLOOR, BucklingMode, BucklingSolve
from .buckling_loads import require_stable, split_pencil
from .final_temperature import FinalTemperature
from .laminate import LAYER_FIELD_INFOS, TEMPERATURE_SLOT, LaminateSection, LayerStack, curvature_fit
from .load_path import SCALE_LOADS, SCALE_TEMPERATURE, LoadPathFollowing, checked_scales
from .plate import mitc3_blocks
from .plate_shell_dynamics import (TIME_INTEGRATIONS, CoupledLoads, LinearDynamics, check_rigid_motions,
                                   base_acceleration_load, check_structure_poisson, checked_nodes, energy_monitor,
                                   host_solve, host_superlu, record_energy_monitors, restrict, section_side_value,
                                   shift_invert_modes, time_callable)
from .plate_shell_dynamics import energies as state_energies
from .plate_shell_response import FrequencyResponse, ShownResponse, element_loss_factors, response_field
from .reaction_history import record_reactions
from .shell_large_deflection import LargeDeflection, ShellElements
from .shell_large_dynamics import LargeDynamics
from .shell_patches import ShellStructure
from .shell_ribs import ShellRibs

COMPONENTS = 6            # u_X, u_Y, u_Z, theta_X, theta_Y, theta_Z per node
SURFACES = ('flat', 'cylinder', 'sphere', 'explicit')
CLOSABLE_SURFACES = ('cylinder', 'sphere')   # closed_seam: x spans one turn 2 pi R
SUPPORT_KINDS = ('fixed', 'pinned', 'symmetry', 'constraint')
# source slot (global force per area of the drawn parameter mesh [Pa]) -> (node dof, global axis): CoupledLoads
COUPLED_LOAD_SLOTS = {'coupled_load_x': (0, 'x'), 'coupled_load_y': (1, 'y'), 'coupled_load_z': (2, 'z')}
_SEAM_TOLERANCE = 1e-6    # closed seam: |x span / (2 pi R) - 1|
_SLOPE_STEP = 1e-5        # explicit surface: central-difference step / the mesh's coordinate scale
DOF_NAMES = ('u_x', 'u_y', 'u_z', 'theta_x', 'theta_y', 'theta_z')
_MIDPOINTS = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]])   # barycentrics of the edge midpoints
_P1_MASS = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]) / 12.0
# the plate's (w, beta_x, beta_y) of node k inside the 18 local dofs: (u_3, theta_2, -theta_1)
_BENDING_INDEX = np.array([6 * k + c for k in range(3) for c in (2, 4, 3)])
_BENDING_SIGN = np.tile([1.0, 1.0, -1.0], 3)
_AXIS_TOLERANCE = 1e-9    # symmetry: |plane normal . axis| >= 1 - this on every node of the face
FIELD_INFOS = {info.name: info for info in (
    FieldInfo('displacement', 'Displacement magnitude', unit='m', signed=False, cmap='viridis', primary=True),
    FieldInfo('u_x', 'Displacement u_X', unit='m', signed=True, cmap='RdBu_r'),
    FieldInfo('u_y', 'Displacement u_Y', unit='m', signed=True, cmap='RdBu_r'),
    FieldInfo('u_z', 'Displacement u_Z', unit='m', signed=True, cmap='RdBu_r'),
    FieldInfo('u_normal', 'Normal displacement u . n', unit='m', signed=True, cmap='RdBu_r'),
    FieldInfo('theta_x', 'Rotation theta_X', unit='rad', signed=True, cmap='RdBu_r'),
    FieldInfo('theta_y', 'Rotation theta_Y', unit='rad', signed=True, cmap='RdBu_r'),
    FieldInfo('theta_z', 'Rotation theta_Z', unit='rad', signed=True, cmap='RdBu_r'),
    FieldInfo('membrane_11', 'Membrane force N_11 (facet e1: mesh x)', unit='N/m', signed=True, cmap='RdBu_r'),
    FieldInfo('membrane_22', 'Membrane force N_22 (facet e2: mesh y)', unit='N/m', signed=True, cmap='RdBu_r'),
    FieldInfo('membrane_12', 'Membrane shear force N_12', unit='N/m', signed=True, cmap='RdBu_r'),
    FieldInfo('moment_11', 'Bending moment M_11', unit='N', signed=True, cmap='RdBu_r'),
    FieldInfo('moment_22', 'Bending moment M_22', unit='N', signed=True, cmap='RdBu_r'),
    FieldInfo('moment_12', 'Twisting moment M_12', unit='N', signed=True, cmap='RdBu_r'),
    FieldInfo('shear_1', 'Transverse shear force Q_1', unit='N/m', signed=True, cmap='RdBu_r'),
    FieldInfo('shear_2', 'Transverse shear force Q_2', unit='N/m', signed=True, cmap='RdBu_r'),
    FieldInfo('velocity', 'Velocity magnitude', unit='m/s', signed=False, cmap='viridis'),
    FieldInfo('v_x', 'Velocity v_X', unit='m/s', signed=True, cmap='RdBu_r'),
    FieldInfo('v_y', 'Velocity v_Y', unit='m/s', signed=True, cmap='RdBu_r'),
    FieldInfo('v_z', 'Velocity v_Z', unit='m/s', signed=True, cmap='RdBu_r'),
    FieldInfo('v_normal', 'Normal velocity v . n', unit='m/s', signed=True, cmap='RdBu_r'),
    FieldInfo('position_x', 'Position X of the undeformed surface', unit='m', signed=True, cmap='viridis'),
    FieldInfo('position_y', 'Position Y of the undeformed surface', unit='m', signed=True, cmap='viridis'),
    FieldInfo('position_z', 'Position Z of the undeformed surface', unit='m', signed=True, cmap='viridis'),
)}
_VELOCITY = {'velocity': 'displacement', 'v_x': 'u_x', 'v_y': 'u_y', 'v_z': 'u_z', 'v_normal': 'u_normal'}
_POSITIONS = {'position_x': 0, 'position_y': 1, 'position_z': 2}
_NODAL = {name: index for index, name in enumerate(DOF_NAMES)}
RESPONSE_FIELD_INFOS = {info.name: info for info in (
    response_field('u_x_im', 'Displacement u_X, imaginary part', 'm'),
    response_field('u_y_im', 'Displacement u_Y, imaginary part', 'm'),
    response_field('u_z_im', 'Displacement u_Z, imaginary part', 'm'),
    response_field('u_normal_im', 'Normal displacement u . n, imaginary part', 'm'),
)}


@dataclass(frozen=True, eq=False)
class ShellResonance:
    """One undamped mode: frequency [Hz], angular frequency [rad/s], shape over every dof (peak node |u| 1 m)."""
    frequency: float
    omega: float
    displacement: np.ndarray
    q_factor = None   # undamped: the solve knows no Q (solver_hooks.EigenfrequencySolver)

    def text(self) -> str:
        return f'f = {self.frequency:.6g} Hz'


@dataclass(frozen=True, eq=False)
class ShellEigenSolve:
    resonances: list
    info: dict

    def summary(self) -> str:
        info = self.info
        return (f"{len(self.resonances)} of {info['n_requested']} shell modes nearest {info['target_frequency']:.6g} Hz"
                + modes_text(self.resonances))

    def solver_summary(self) -> str:
        return f"{self.info['n_free']:,} free dofs ({self.info['eigen_seconds']:.3g} s)"


@dataclass(eq=False)
class ShellSupport:
    name: str
    dofs: np.ndarray    # flat held dof indices (symmetry planes of a shell of patches: from the first assembly on)


def _height_values(height, x, y) -> np.ndarray:
    """f(x, y) of the explicit surface as a finite float64 array shaped like x."""
    if height is None:
        raise ValueError("shell surface 'explicit' needs the height f(x, y)")
    values = np.array(np.broadcast_to(np.asarray(height(x, y), dtype=np.float64), x.shape))
    if not np.all(np.isfinite(values)):
        raise ValueError("shell surface 'explicit': the height f(x, y) is not finite at every node")
    return values


def _height_slopes(height, points) -> tuple:
    """(f_x, f_y) at parameter points (n, 2) by central differences (module header)."""
    scale = float(np.abs(points).max()) if points.size else 0.0
    step = _SLOPE_STEP * (scale if scale > 0.0 else 1.0)
    x, y = points[:, 0], points[:, 1]
    slope_x = (_height_values(height, x + step, y) - _height_values(height, x - step, y)) / (2.0 * step)
    slope_y = (_height_values(height, x, y + step) - _height_values(height, x, y - step)) / (2.0 * step)
    return slope_x, slope_y


def surface_points(surface, radius, points, height=None) -> np.ndarray:
    """(n, 3) positions X(x, y) of parameter points (n, 2) on the surface (module header); height: f(x, y) of
    'explicit'."""
    x, y = points[:, 0], points[:, 1]
    if surface == 'flat':
        return np.stack([x, y, np.zeros_like(x)], axis=1)
    if surface == 'cylinder':
        phi = x / radius
        return np.stack([radius * np.sin(phi), y, radius * np.cos(phi)], axis=1)
    if surface == 'sphere':
        longitude, latitude = x / radius, y / radius
        ring = radius * np.cos(latitude)
        return np.stack([ring * np.sin(longitude), radius * np.sin(latitude), ring * np.cos(longitude)], axis=1)
    if surface == 'explicit':
        return np.stack([x, y, _height_values(height, x, y)], axis=1)
    raise ValueError(f"shell surface must be one of {', '.join(SURFACES)}, got {surface!r}")


def surface_frames(surface, radius, points, height=None) -> tuple:
    """(unit tangent along x, unit tangent along y, unit normal), each (n, 3), at parameter points (n, 2)."""
    n = len(points)
    along_y = np.tile([0.0, 1.0, 0.0], (n, 1))
    if surface == 'flat':
        return np.tile([1.0, 0.0, 0.0], (n, 1)), along_y, np.tile([0.0, 0.0, 1.0], (n, 1))
    zero = np.zeros(n)
    if surface == 'cylinder':
        phi = points[:, 0] / radius
        return (np.stack([np.cos(phi), zero, -np.sin(phi)], axis=1), along_y,
                np.stack([np.sin(phi), zero, np.cos(phi)], axis=1))
    if surface == 'sphere':
        longitude, latitude = points[:, 0] / radius, points[:, 1] / radius
        sin_lon, cos_lon, sin_lat, cos_lat = np.sin(longitude), np.cos(longitude), np.sin(latitude), np.cos(latitude)
        return (np.stack([cos_lon, zero, -sin_lon], axis=1),
                np.stack([-sin_lat * sin_lon, cos_lat, -sin_lat * cos_lon], axis=1),
                np.stack([cos_lat * sin_lon, sin_lat, cos_lat * cos_lon], axis=1))
    if surface == 'explicit':
        slope_x, slope_y = _height_slopes(height, points)
        one = np.ones(n)
        tangent_x = np.stack([one, zero, slope_x], axis=1)
        tangent_y = np.stack([zero, one, slope_y], axis=1)
        normal = np.stack([-slope_x, -slope_y, one], axis=1)
        return tuple(vectors / np.linalg.norm(vectors, axis=1)[:, None] for vectors in (tangent_x, tangent_y, normal))
    raise ValueError(f"shell surface must be one of {', '.join(SURFACES)}, got {surface!r}")


def _drilling_blocks(gradients, area, scale) -> np.ndarray:
    """(m, 18, 18) drilling penalty scale int (theta_3 - omega)^2 at the edge midpoints (local dofs)."""
    m = len(area)
    spin = np.zeros((m, 18))
    spin[:, 0::6] = -0.5 * gradients[..., 1]
    spin[:, 1::6] = 0.5 * gradients[..., 0]
    drill = np.zeros((m, 3, 18))
    drill[:, :, 5::6] = _MIDPOINTS[None]
    drill -= spin[:, None, :]
    return (scale * area / 3.0)[:, None, None] * np.einsum('mqi,mqj->mij', drill, drill)


def _unit(vectors, label, what):
    length = np.linalg.norm(vectors, axis=-1)
    if np.any(~(length > 0.0)):
        raise ValueError(f'{label}: a degenerate facet ({what} of zero length)')
    return vectors / length[..., None]


class ShellPhysics(FrequencyResponse, LoadPathFollowing, FinalTemperature, PhysicsSolver):
    """Flat-facet MITC3 + CST shell on the window elements with youngs_modulus > 0 (module header)."""

    long_step = ONE_LONG_STEP
    variable_time_step = True
    response_components, response_forces = COMPONENTS, {'F_x': 0, 'F_y': 1, 'F_z': 2}
    response_displacements = {'u_x': 0, 'u_y': 1, 'u_z': 2}
    # setting: the source slots are constant loads (linear_buckling, load_path: not scaled; frequency_response: static)
    constant_coupled_loads = False

    def __init__(self, domain, surface='flat', radius=1.0, thickness=1e-3, shear_correction=5.0 / 6.0,
                 drilling_factor=1e-3, target_frequency=0.0, height=None, closed_seam=False, stepping=False,
                 time_integration='newmark', time_step=1e-4, rho_infinity=0.8, rayleigh_alpha=0.0, rayleigh_beta=0.0,
                 stack_reference='middle', stack_offset=0.0, stress_layer='', stress_position='extreme',
                 large_deflection=False, load_steps=1, newton_tolerance=1e-6, max_iterations=30, max_cuts=6,
                 prestressed_modes=False, patches=(), joints=(),
                 load_path_scales='loads'):
        """patches (shell_patches.ShellPatch), joints (shell_patches.Joint): the placement in space, known before any
        feature applies."""
        if surface not in SURFACES:
            raise ValueError(f"shell: surface must be one of {', '.join(SURFACES)}, got {surface!r}")
        for label, value in (('radius', radius), ('thickness', thickness), ('shear_correction', shear_correction),
                             ('drilling_factor', drilling_factor), ('time_step', time_step)):
            if not (math.isfinite(float(value)) and float(value) > 0.0):
                raise ValueError(f'shell: {label} must be finite and > 0, got {value!r}')
        if not (math.isfinite(float(target_frequency)) and float(target_frequency) >= 0.0):
            raise ValueError(f'shell: target_frequency must be finite and >= 0, got {target_frequency!r}')
        if surface == 'explicit' and not callable(height):
            raise ValueError("shell: surface 'explicit' needs the height f(x, y) as a callable")
        if closed_seam and surface not in CLOSABLE_SURFACES:
            raise ValueError(f"shell: closed_seam needs surface {' or '.join(CLOSABLE_SURFACES)}, got {surface!r}")
        if time_integration not in TIME_INTEGRATIONS:
            raise ValueError(f"shell: time_integration must be one of {', '.join(TIME_INTEGRATIONS)}, got "
                             f'{time_integration!r}')
        self.load_path_scales = checked_scales(load_path_scales)
        self.surface = surface
        self.radius = float(radius)
        self.height = height
        self.closed_seam = bool(closed_seam)
        self.thickness = float(thickness)
        self.shear_correction = float(shear_correction)
        self.drilling_factor = float(drilling_factor)
        self.target_frequency = float(target_frequency)
        self.stepping = bool(stepping)
        self.time_integration = time_integration
        self.dynamic = self.stepping and time_integration != 'quasi_static'
        self.time_step = float(time_step)
        self.rayleigh_settings = (rayleigh_alpha, rayleigh_beta)
        self.layers = LayerStack(domain.n_elements, stack_reference, stack_offset, stress_layer, stress_position)
        self.large_deflection, self.prestressed_modes = bool(large_deflection), bool(prestressed_modes)
        if not (0.0 < float(newton_tolerance) < 1.0 and int(load_steps) >= 1 and int(max_iterations) >= 1
                and int(max_cuts) >= 0):
            raise ValueError('shell: newton_tolerance must lie in (0, 1), load_steps and max_iterations be >= 1, '
                             'max_cuts >= 0')
        self._newton_settings = {'load_steps': int(load_steps), 'tolerance': float(newton_tolerance),
                                 'max_iterations': int(max_iterations), 'max_cuts': int(max_cuts)}
        # validates the scheme constants now; bound to K and M at every assembly
        self.dynamics = (LinearDynamics('shell', time_integration, rho_infinity, rayleigh_alpha, rayleigh_beta,
                                         domain)
                         if self.dynamic else None)
        self.material_schema = {'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0}
        self._placement = tuple(patches), tuple(joints)
        self.prepare(domain)   # features add supports / loads right after create, before finalize

    def _label(self):
        return f"shell '{self.name}'"

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        if domain.grid_kind != TRIANGLE_MESH:
            raise ValueError(f'{self._label()}: needs a triangle mesh (the parameter domain), got {domain.grid_kind}')
        self.domain = domain
        domain.materials.add_properties(self.material_schema)
        mesh = domain.mesh
        points = np.asarray(mesh.points, dtype=np.float64)
        self.n_points = int(mesh.n_points)
        self.n_dofs = COMPONENTS * self.n_points
        self._node_map, self._seam_nodes = self._seam(mesh, points)
        if self.surface == 'sphere' and float(np.abs(points[:, 1]).max()) >= 0.5 * math.pi * self.radius * (1.0 - 1e-9):
            raise ValueError(f'{self._label()}: the mesh reaches a pole of the sphere (|y| >= pi R / 2 = '
                             f'{0.5 * math.pi * self.radius:.6g} m), where the parameterisation degenerates: leave a '
                             "hole at the pole or model the cap as an 'explicit' surface")
        self._xyz = surface_points(self.surface, self.radius, points, self.height)
        self._tangent_x, self._tangent_y, self._node_normals = surface_frames(self.surface, self.radius, points,
                                                                              self.height)
        self.structure = self._ties = None    # ShellStructure and its hanging nodes (None: one surface, no joint)
        if any(self._placement):
            self._place(mesh)
        self._window = np.asarray(to_host(domain.window_elements()), dtype=bool)
        self.held = np.zeros(self.n_dofs, dtype=bool)
        self.supports = []
        # loads, each with `constant` last: no drive of a frequency response, part of the static state under it; not
        # scaled by a linear buckling solve
        self._pressures = []      # (per-element array [Pa] along the facet normal, factor(t), constant)
        self._surface_loads = []  # (per-element (n_elements, 3) global force per area [Pa], factor(t), constant)
        self._edge_loads = []     # (node pairs (k, 2), three force-per-length callables of t [N/m], constant)
        self._point_forces = []   # (node, three force callables of t [N], constant)
        self.ribs = []            # shell_ribs.ShellRib; _rib_sums: their matrices on this assembly (None: no rib)
        self._rib_sums = None
        self._mirrors = []        # symmetry supports of a shell of patches: (support, face, its mesh edges)
        self._base_accelerations = []   # (three callables a_X, a_Y, a_Z of t [m/s^2] of the supports, constant)
        self._load_terms = []     # (load vector (n_dofs,), factor(t)), built by _assemble
        self._constant_terms = []   # per load term: constant
        self._coupled = CoupledLoads(COUPLED_LOAD_SLOTS, COMPONENTS, domain.n_elements)
        self.probes = []          # (FieldProbe, node)
        self._probe_names = []    # their feature names
        self.energy_monitors = []
        self.eigen_solve = self.buckling_solve = None
        self.selected_resonance = self.selected_buckling_mode = None
        self.time = 0.0
        self.n_static_solves = self.n_eigen_solves = self.n_buckling_solves = self.n_time_steps = 0
        self.n_static_factorizations = 0
        self._solved = False
        self._dirty = True
        self._u = np.zeros(self.n_dofs)   # time state on the tied dofs (x_hi seam nodes 0)
        self._v = np.zeros(self.n_dofs)
        self._a = None                    # None: the next dynamic step starts from rest (M a0 = f0 - K u0 - C v0)
        self._loads0 = None
        self._reaction = np.zeros(self.n_dofs)
        self._static_factor = None
        self._shown = self._u
        self._shown_v = self._v
        self._outputs = None
        self._element_map = None
        self.elements = None
        # layered sections: the section integrals, the initial-stress values, resultants (N0, M0) (m, 6) and load of
        # the last solve; the shown state's initial resultants (None: a mode shape) and layer stresses
        self._section = self._conditions = self._initial = self._initial_load = None
        self._shown_is_state, self._shown_conditions, self._layer_outputs = True, None, None
        self._newton = None               # LargeDeflection of the assembled shell
        self._large_dynamics = None       # its time steps (dynamic with large_deflection)
        self._prepare_response()
        self._prepare_load_path()

    def _seam(self, mesh, points):
        """(node map (n_points,) to the dof-owning node, x_hi seam nodes) of the closed seam (module header); the
        identity and no nodes without it. Refuses a one-turn span without closed_seam (override: a slit
        tube) and a closed seam whose x span is not 2 pi R."""
        identity = np.arange(self.n_points, dtype=np.int64)
        if self.surface not in CLOSABLE_SURFACES:
            return identity, np.zeros(0, dtype=np.int64)
        turn = 2.0 * math.pi * self.radius
        span = float(points[:, 0].max() - points[:, 0].min())
        if not self.closed_seam:
            if span >= turn * (1.0 - _SEAM_TOLERANCE):
                model_check_of(self.domain).refuse(
                    f'{self._label()}: the mesh spans {span:.6g} m along x, a full turn of the {self.surface} (2 pi '
                    f'R = {turn:.6g} m): set closed_seam to tie x_lo to x_hi, or model a sector with symmetry',
                    'x_lo and x_hi stay separate free edges, so a tube slit along that line is computed (far softer in '
                    'torsion and bending than the closed one)', key=(self.name, 'slit'))
            return identity, np.zeros(0, dtype=np.int64)
        if abs(span / turn - 1.0) > _SEAM_TOLERANCE:
            raise ValueError(f'{self._label()}: closed_seam needs the mesh x span to be one turn 2 pi R = {turn:.6g} '
                             f'm, got {span:.6g} m (domain size_x = 2 pi R)')
        from ...fem.mesh import periodic_node_partners
        partners = periodic_node_partners(mesh, 0)
        seam = np.flatnonzero(partners >= 0)
        identity[seam] = partners[seam]
        return identity, seam

    def _place(self, mesh):
        """The ShellStructure of the patches and joints: node positions, frames, the dof-owning nodes and the ties."""
        structure = ShellStructure(self._label(), mesh,
                                   (self._xyz, self._tangent_x, self._tangent_y, self._node_normals), self._node_map,
                                   *self._placement, self.large_deflection)
        self.structure, self._ties = structure, structure.ties
        self._xyz, self._node_normals = structure.xyz, structure.normals
        self._tangent_x, self._tangent_y = structure.tangent_x, structure.tangent_y
        self._node_map = structure.node_map
        self._seam_nodes = np.flatnonzero(self._node_map != np.arange(self.n_points))
        self.finalize_notes = structure.notes

    def _tied(self, vector) -> np.ndarray:
        """A load vector with the hanging nodes of joints eliminated (E^T f; unchanged without them)."""
        return vector if self._ties is None else self._ties.reduce_vector(vector)

    def _expand(self, full) -> np.ndarray:
        """Copy of a vector over every dof with the values of the nodes without dofs of their own: hanging nodes from
        their main line, x_hi seam nodes and joint partners from the dof-owning node."""
        full = np.array(full, dtype=np.float64)
        if self._ties is not None:
            self._ties.expand(full.reshape(-1, COMPONENTS))
        if self._seam_nodes.size:
            nodes = full.reshape(-1, COMPONENTS)
            nodes[self._seam_nodes] = nodes[self._node_map[self._seam_nodes]]
        return full

    def finalize(self) -> None:
        self._assemble()

    def materials_changed(self, names) -> None:
        if set(names) & set(self.material_schema):
            self._dirty = True

    def dt_limit(self) -> float:
        return self.time_step if self.stepping else math.inf

    def state(self) -> dict:
        return {}

    def inject_source(self, name, array) -> None:
        """coupled_load_x / _y / _z: global force per area of the parameter mesh [Pa] (the mid-surface area on a flat
        sheet and on a cylinder), one value per mesh element, on the translations: added to the load features from the
        next solve or time step on (the stiffness and its factor stay). temperature_rise [K] of a layered section:
        added to the thermal loads."""
        if name == TEMPERATURE_SLOT:
            self.layers.inject(self._label(), array)
            return
        self._coupled.inject(self._label(), name, array)

    def solve_start(self, t) -> None:
        """quasi_static: the static solve of the loads at t."""
        if self.stepping and not self.dynamic:
            if self._dirty:
                self._assemble()
            self._static_solve(float(t))
            self._solved = True

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Stationary (dt None / inf or not stepping): the static solve of the loads at t; time_dependent: one step to
        t + dt (quasi_static: the static solve at t + dt), probes and energy monitors sampled at the end."""
        t = 0.0 if t is None else float(t)
        if dt is None or not math.isfinite(dt) or not self.stepping:
            quasi_static_step(t, dt, self._dirty or self._coupled.changed or self.layers.changed or not self._solved,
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

    def _temperature_changed(self) -> bool:
        return self.layers.changed

    def renderer(self):
        infos = {**FIELD_INFOS, **(LAYER_FIELD_INFOS if self.layers else {}), **RESPONSE_FIELD_INFOS}
        return FEMFieldRenderer(self, self.name, infos, self._time_label)

    def _time_label(self):
        if self.shown_response is not None:
            return self.shown_response.text()
        if self.selected_path_point is not None:
            return self.path_label()
        if self.selected_resonance is not None:
            return (f'resonance {self.selected_resonance}: '
                    f'{self.eigen_solve.resonances[self.selected_resonance - 1].text()}')
        if self.selected_buckling_mode is not None:
            return (f'buckling mode {self.selected_buckling_mode}: '
                    f'{self.buckling_solve.modes[self.selected_buckling_mode - 1].text()}')
        return f't = {self.time:.6g} s' if self.stepping else None

    def work_counters(self) -> dict:
        factorizations = self.n_static_factorizations + (self.dynamics.n_factorizations if self.dynamics else 0)
        counters = {'static_solves': self.n_static_solves, 'eigen_solves': self.n_eigen_solves,
                    'buckling_solves': self.n_buckling_solves, 'time_steps': self.n_time_steps,
                    'factorizations': factorizations, **self._response_counters()}
        if self._newton is not None:
            counters['factorizations'] += self._newton.n_factorizations
            counters.update(newton_iterations=self._newton.n_iterations, load_step_cuts=self._newton.n_cuts)
        return counters

    def scalars(self) -> dict:
        """kinetic_energy, strain_energy, total_energy [J] of the time state (the last stationary solve or time step);
        with injected coupled_load_* slots also their totals coupled_force_x / _y / _z [N]; {} before a solve and for a
        frequency response."""
        return {**self.energies(), **self._coupled.force} if self._solved and self.shown_response is None else {}

    def energies(self) -> dict:
        if self.elements is None:
            raise RuntimeError(f'{self._label()}: not assembled yet')
        if self._newton is not None and self._newton.accepted is not None:
            strain = self._newton.strain_energy(self._u, self._newton.accepted[2])
            kinetic = 0.5 * float(self._v @ (self.mass @ self._v))
            return {'kinetic_energy': kinetic, 'strain_energy': strain, 'total_energy': kinetic + strain}
        return state_energies(self.stiffness, self.mass, self._u, self._v, self._initial_load)

    def solution_state(self, materials=False) -> dict:
        """SolutionStateSolver: host copies of the time state and the shown one."""
        if not self._solved:
            return {}
        return {'u': self._u.copy(), 'v': self._v.copy(), 'a': None if self._a is None else self._a.copy(),
                'loads0': None if self._loads0 is None else self._loads0.copy(), 'reaction': self._reaction.copy(),
                'time': self.time, 'shown': self._shown.copy(), 'shown_v': self._shown_v.copy(),
                'coupled': self._coupled.state(), 'shown_is_state': self._shown_is_state,
                'layers': self._layer_state(), 'response': self._response_state(),
                'newton_shown': self._newton is not None and self._newton.shown_only,
                'newton': None if self._newton is None or self._newton.accepted is None else
                tuple(values.copy() for values in self._newton.accepted)}

    def _layer_state(self):
        """Host copies of the injected temperature and the initial-stress values, resultants and load (None without
        layers)."""
        if not self.layers:
            return None
        copied = [None if values is None else values.copied() for values in (self._conditions, self._shown_conditions)]
        arrays = [None if values is None else values.copy()
                  for values in (self.layers.injected, self._initial, self._initial_load)]
        return {'conditions': copied[0], 'shown': copied[1], 'injected': arrays[0], 'initial': arrays[1],
                'initial_load': arrays[2]}

    def restore_solution(self, state) -> None:
        if not state:
            return
        self._u, self._v, self._reaction = state['u'].copy(), state['v'].copy(), state['reaction'].copy()
        self._a = None if state['a'] is None else state['a'].copy()
        self._loads0 = None if state['loads0'] is None else state['loads0'].copy()
        self.time = state['time']
        self._coupled.restore(state['coupled'])
        self.selected_resonance = self.selected_buckling_mode = self.selected_path_point = None
        self._shown, self._shown_v = state['shown'].copy(), state['shown_v'].copy()
        self._shown_is_state, self.shown_response = state['shown_is_state'], state['response']
        self._outputs = self._layer_outputs = None
        if self._newton is not None:
            self._newton.accepted = state['newton']   # replaced, never written in place
            self._newton.shown_only = state['newton_shown']
        layers = state['layers']
        if layers is not None:
            self.layers.injected, self.layers.changed = layers['injected'], False
            self._conditions, self._shown_conditions = layers['conditions'], layers['shown']
            self._initial, self._initial_load = layers['initial'], layers['initial_load']

    # --- features --------------------------------------------------------------

    def add_layer(self, layer):
        """A laminate.Layer on top (along the facet normal) of those added before (module header)."""
        self.layers.add(layer)
        self._dirty = True
        return layer

    def add_thermal_load(self, temperature, gradient, factor=None, constant=False) -> None:
        """Temperature change [K] on the drawn surface and its gradient [K/m] along the facet normal (numbers or
        per-element arrays) times factor(t), acting on every layer with a thermal expansion. constant: not
        scaled by a linear buckling solve."""
        self.layers.add_thermal_load(temperature, gradient, time_callable(1.0 if factor is None else factor), constant)
        self._dirty = True

    def _symmetry_components(self, name, face, tangent):
        """Held components of a symmetry plane on an outer face: the plane normal is the surface tangent (n, 3) across
        the face (x faces: along x); it must be one global axis a on every node -> (a, the two rotations about the
        other axes)."""
        axis = int(np.argmax(np.abs(tangent[0])))
        if np.any(np.abs(tangent[:, axis]) < 1.0 - _AXIS_TOLERANCE):
            raise ValueError(f"{self._label()}: symmetry '{name}' on {face}: the mirror plane is not normal to one "
                             f'global axis along the whole face (the {self.surface} surface turns there); only '
                             'X, Y or Z mirror planes are supported')
        return (axis, *(3 + other for other in range(3) if other != axis))

    def add_support(self, name, kind, face_edges, outline_edges, components=None, point_nodes=()) -> ShellSupport:
        """Hold dofs on the nodes of mesh edges: face_edges {face: edges} of outer faces, outline_edges object
        outline / line edges, point_nodes mesh nodes of point objects (not symmetry); kind 'constraint' holds the
        global components (indices into DOF_NAMES) given. A closed seam's x_hi nodes hold their x_lo partners."""
        if kind not in SUPPORT_KINDS:
            raise ValueError(f"{self._label()}: support kind must be one of {', '.join(SUPPORT_KINDS)}, got {kind!r}")
        if kind == 'constraint':
            components = tuple(sorted(set(int(index) for index in components or ())))
            if not components or not set(components) <= set(range(COMPONENTS)):
                raise ValueError(f"{self._label()}: constraint '{name}' holds no dof (or one outside 0..5): "
                                 f'{components!r}')
        else:
            components = {'fixed': tuple(range(COMPONENTS)), 'pinned': (0, 1, 2), 'symmetry': None}[kind]
        edges = self.domain.mesh.edges
        held = []
        mirrored = kind == 'symmetry' and self.structure is not None
        for face, face_edge_ids in face_edges.items():
            nodes = np.unique(edges[np.asarray(face_edge_ids, dtype=np.int64)].ravel())
            if not nodes.size:
                continue
            if mirrored:   # the patches beside the face are known at the assembly (_hold_mirrors)
                continue
            chosen = (self._symmetry_components(name, face, (self._tangent_x if face in ('x_lo', 'x_hi') else
                                                             self._tangent_y)[nodes])
                      if kind == 'symmetry' else components)
            held.append((COMPONENTS * nodes[:, None] + np.asarray(chosen)[None, :]).ravel())
        if len(outline_edges):
            if kind == 'symmetry':
                raise ValueError(f"{self._label()}: symmetry '{name}' acts on outer faces only")
            nodes = np.unique(edges[np.asarray(outline_edges, dtype=np.int64)].ravel())
            held.append((COMPONENTS * nodes[:, None] + np.asarray(components)[None, :]).ravel())
        if len(point_nodes):
            if kind == 'symmetry':
                raise ValueError(f"{self._label()}: symmetry '{name}' acts on outer faces only")
            nodes = np.unique(np.asarray(point_nodes, dtype=np.int64))
            held.append((COMPONENTS * nodes[:, None] + np.asarray(components)[None, :]).ravel())
        dofs = np.unique(self._fold(np.concatenate(held))) if held else np.zeros(0, np.int64)
        if not dofs.size and not mirrored:
            raise ValueError(f"{self._label()}: support '{name}' selects no mesh edge or point")
        self.held[dofs] = True
        support = ShellSupport(name, dofs)
        self.supports.append(support)
        if mirrored:
            self._mirrors += [(support, face, ids) for face, ids in face_edges.items()]
        self._dirty = True
        return support

    def _hold_mirrors(self):
        """Hold the symmetry planes of a shell of patches: per face and patch the plane normal to that patch there."""
        mirrors, self._mirrors = self._mirrors, []
        for support, face, edge_ids in mirrors:
            for nodes, tangent in self.structure.face_groups(edge_ids, self.domain.mesh.edges, self.elements,
                                                             face in ('x_lo', 'x_hi')):
                chosen = np.asarray(self._symmetry_components(support.name, face, tangent))
                dofs = self._fold((COMPONENTS * nodes[:, None] + chosen).ravel())
                support.dofs = np.union1d(support.dofs, dofs)
                self.held[dofs] = True
        for support, _, _ in mirrors:
            if not support.dofs.size:
                raise ValueError(f"{self._label()}: symmetry '{support.name}' lies on no edge of the shell")

    def _fold(self, dofs) -> np.ndarray:
        """Flat dof indices moved to the dof-owning node of a closed seam (unchanged without one)."""
        dofs = np.asarray(dofs, dtype=np.int64)
        return COMPONENTS * self._node_map[dofs // COMPONENTS] + dofs % COMPONENTS

    def _element_values(self, values, columns, what):
        values = np.asarray(to_host(values), dtype=np.float64)
        n = self.domain.n_elements
        if values.size != n * columns or not np.all(np.isfinite(values)):
            raise ValueError(f'{self._label()}: the {what} must be finite, {columns} value(s) per mesh element')
        return values.reshape(n) if columns == 1 else values.reshape(n, columns)

    def add_pressure(self, pressure, factor=None, constant=False) -> None:
        """Pressure along the facet normal e3 [Pa] (outward on the cylinder and sphere, upward explicit, +Z flat): a
        per-element array (0 off the selection) or a number, times factor(t) (callable or number; None = 1). constant
        (every load): not a drive of the frequency response but part of the static state it vibrates about, and not
        scaled by a linear buckling solve."""
        values = np.asarray(to_host(pressure), dtype=np.float64)
        values = values.reshape(-1) if values.ndim else np.full(self.domain.n_elements, float(values))
        self._pressures.append((self._element_values(values, 1, 'pressure'),
                                time_callable(1.0 if factor is None else factor), bool(constant)))
        self._dirty = True

    def add_surface_load(self, force_per_area, factor=None, constant=False) -> None:
        """Global force per area [Pa] (n_elements, 3) (0 off the selection): self-weight, snow, ...; times factor(t)
        (callable or number; None = 1)."""
        self._surface_loads.append((self._element_values(force_per_area, 3, 'surface load'),
                                    time_callable(1.0 if factor is None else factor), bool(constant)))
        self._dirty = True

    def add_base_acceleration(self, acceleration, constant=False) -> None:
        """Global acceleration [m/s^2] (three numbers or callables of t) of all supports together: the load -M a, the
        displacement relative to the supports."""
        self._base_accelerations.append((self._force_functions(acceleration, 'base acceleration'), bool(constant)))
        self._dirty = True

    def _force_functions(self, force, what):
        functions = tuple(time_callable(value) for value in force)
        if len(functions) != 3:
            raise ValueError(f'{self._label()}: the {what} needs three global components, got {len(functions)}')
        return functions

    def add_edge_load(self, edge_ids, force_per_length, constant=False) -> None:
        """Global force per length [N/m] (three numbers or callables of t) on mesh edges (lengths measured on the
        mapped surface)."""
        edge_ids = np.asarray(edge_ids, dtype=np.int64)
        if not edge_ids.size:
            raise ValueError(f'{self._label()}: an edge load needs mesh edges')
        self._edge_loads.append((self.domain.mesh.edges[edge_ids].astype(np.int64),
                                 self._force_functions(force_per_length, 'edge load'), bool(constant)))
        self._dirty = True

    def add_point_force(self, node, force, constant=False) -> None:
        """Global force [N] (three numbers or callables of t) at a mesh node."""
        node = int(checked_nodes(node, self.n_points, self._label())[0])
        self._point_forces.append((node, self._force_functions(force, 'point force'), bool(constant)))
        self._dirty = True

    def add_rib(self, rib):
        """A shell_ribs.ShellRib: a beam welded to the shell along mesh edges."""
        if self.large_deflection:
            raise ValueError(f"{self._label()}: rib '{rib.name}': large_deflection has no ribs (their eccentric "
                             'connection is linear in the rotations): model the rib as a patch of the shell on a '
                             'joint, or switch large_deflection off')
        self.ribs.append(rib)
        self._dirty = True
        return rib

    def rib_rows(self, rib) -> list:
        """ShellRib.rows of the shown state (a frequency response: its real part, a mode: of the shape)."""
        if not self._solved:
            raise ValueError(f"rib '{rib.name}': not solved yet")
        return rib.rows(self._shown)

    def set_initial_values(self, nodes, displacement, velocity) -> None:
        """Initial global (u, theta) and their rates (k, 6) at mesh nodes (k,) for the dynamic time integrations (held
        dofs start at 0; closed seam: written to the x_lo partner); before the first step."""
        nodes = self._node_map[checked_nodes(nodes, self.n_points, self._label())]
        if self.n_time_steps:
            raise ValueError(f'{self._label()}: initial values must be set before the first time step')
        for name, values in (('displacement', displacement), ('velocity', velocity)):
            values = np.asarray(values, dtype=np.float64)
            if values.shape != (nodes.size, COMPONENTS) or not np.all(np.isfinite(values)):
                raise ValueError(f'{self._label()}: initial {name} must be finite, {COMPONENTS} values per node')
        dofs = COMPONENTS * nodes[:, None] + np.arange(COMPONENTS)[None, :]
        self._u[dofs] = displacement
        self._v[dofs] = velocity
        self._a = None

    def add_energy_monitor(self, quantity) -> FieldProbe:
        """Timeseries of one of ENERGY_QUANTITIES [J] per solve / time step."""
        monitor = energy_monitor(quantity)
        self.energy_monitors.append(monitor)
        return monitor

    def add_probe(self, node, component, name='') -> FieldProbe:
        """A node's value per solve or time step; name: the feature's, under which a load path lists it."""
        if component not in FIELD_INFOS and component not in LAYER_FIELD_INFOS:   # the latter refused without layers
            raise ValueError(f"shell probe component {component!r} is not one of "
                             f"{', '.join((*FIELD_INFOS, *LAYER_FIELD_INFOS))}")
        node = int(checked_nodes(node, self.n_points, self._label())[0])
        probe = FieldProbe(node, 0, component)
        self.probes.append((probe, node))
        self._probe_names.append(name or f'probe_{len(self.probes)}')
        return probe

    def reaction(self, support) -> np.ndarray:
        """Total force (F_X, F_Y, F_Z) [N] the support exerts on the shell in the last static solve or time step
        (dynamics: inertia and damping included)."""
        if not self._solved:
            raise ValueError(f"support '{support.name}': not solved yet")
        force = np.zeros(3)
        for component in range(3):
            force[component] = self._reaction[support.dofs[support.dofs % COMPONENTS == component]].sum()
        return force

    # --- assembly ----------------------------------------------------------------

    def _assemble(self):
        """Facet frames, element stiffness (membrane + MITC3 + drilling) rotated to the global dofs, mass, loads."""
        import scipy.sparse
        self.layers.check(self._label())
        materials = self.domain.materials
        youngs = np.asarray(to_host(materials.youngs_modulus), dtype=np.float64).reshape(-1)
        poisson = np.asarray(to_host(materials.poisson_ratio), dtype=np.float64).reshape(-1)
        rho = np.asarray(to_host(materials.rho), dtype=np.float64).reshape(-1)
        shell = self._window & ((youngs > 0.0) | self.layers.covered if self.layers else youngs > 0.0)
        if not shell.any():
            raise ValueError(f'{self._label()}: no window element has youngs_modulus > 0')
        check_structure_poisson(self.domain, self._label(), poisson[shell], 'every shell element')
        self.elements = np.flatnonzero(shell)
        mesh = self.domain.mesh
        if self.structure is not None:
            self.structure.check(self.elements, self.domain)
            self._hold_mirrors()
        corners = mesh.triangles[self.elements][:, :3].astype(np.int64)
        m = len(self.elements)
        label = self._label()
        # facet frames from the parameter and mapped edges
        parameter = np.asarray(mesh.points, dtype=np.float64)[corners]        # (m, 3, 2)
        mapped = self._xyz[corners]                                             # (m, 3, 3)
        parameter_edges = np.swapaxes(parameter[:, 1:] - parameter[:, :1], 1, 2)   # (m, 2, 2) columns = edges
        if np.any(np.linalg.det(parameter_edges) <= 0.0):
            raise ValueError(f'{label}: a parameter triangle is degenerate or clockwise')
        jacobian = np.swapaxes(mapped[:, 1:] - mapped[:, :1], 1, 2) @ np.linalg.inv(parameter_edges)   # (m, 3, 2)
        e1 = _unit(jacobian[:, :, 0], label, 'dX/dx')
        e3 = _unit(np.cross(jacobian[:, :, 0], jacobian[:, :, 1]), label, 'normal')
        e2 = np.cross(e3, e1)
        rotation = np.stack([e1, e2, e3], axis=1)                                # (m, 3, 3) rows: local axes
        local = np.einsum('mij,mkj->mki', rotation, mapped - mapped[:, :1])[..., :2]   # (m, 3, 2) facet coordinates
        e, nu = youngs[self.elements], poisson[self.elements]
        thickness = self.thickness
        section = None
        if self.layers:
            section = LaminateSection(self.layers, self.elements, e, nu, rho[self.elements], thickness,
                                      self.shear_correction, label)
            shear = section.shear
            blocks = mitc3_blocks(local, None, shear, None, label, modulus=section.bending)
            membrane_modulus = section.membrane
            drilling_scale = self.drilling_factor * section.shear_modulus_thickness
            surface_density, first_density, rotary_density = section.mass
        else:
            flexural = e * thickness ** 3 / (12.0 * (1.0 - nu ** 2))
            modulus_g = e / (2.0 * (1.0 + nu))
            shear = self.shear_correction * modulus_g * thickness
            blocks = mitc3_blocks(local, flexural, shear, nu, label)
            extensional = e * thickness / (1.0 - nu ** 2)
            membrane_modulus = np.zeros((m, 3, 3))
            membrane_modulus[:, 0, 0] = membrane_modulus[:, 1, 1] = extensional
            membrane_modulus[:, 0, 1] = membrane_modulus[:, 1, 0] = extensional * nu
            membrane_modulus[:, 2, 2] = extensional * (1.0 - nu) / 2.0
            drilling_scale = self.drilling_factor * modulus_g * thickness
            surface_density = rho[self.elements] * thickness
            rotary_density = rho[self.elements] * thickness ** 3 / 12.0
        self._section, self._surface_density = section, surface_density
        area, gradients = blocks.area, blocks.gradients
        # membrane (CST)
        membrane = np.zeros((m, 3, 18))
        membrane[:, 0, 0::6] = gradients[..., 0]
        membrane[:, 1, 1::6] = gradients[..., 1]
        membrane[:, 2, 0::6] = gradients[..., 1]
        membrane[:, 2, 1::6] = gradients[..., 0]
        stiffness = area[:, None, None] * np.einsum('mai,mab,mbj->mij', membrane, membrane_modulus, membrane)
        # bending + transverse shear (MITC3) on (u_3, theta_2, -theta_1)
        signs = _BENDING_SIGN[:, None] * _BENDING_SIGN[None, :]
        stiffness[:, _BENDING_INDEX[:, None], _BENDING_INDEX[None, :]] += signs[None] * blocks.stiffness
        bending = None
        if section is not None or self.large_deflection:   # the curvature operator on the 18 local dofs
            bending = np.zeros((m, 3, 18))
            bending[:, :, _BENDING_INDEX] = blocks.bending * _BENDING_SIGN
        if section is not None:
            mixed = area[:, None, None] * np.einsum('mai,mab,mbj->mij', membrane, section.coupling, bending)
            stiffness += mixed + np.swapaxes(mixed, 1, 2)
        drilling = _drilling_blocks(gradients, area, drilling_scale)
        stiffness += drilling
        # local -> global: K_g = T^T K T, T = diag(R, ..., R)
        stiffness = np.einsum('mpi,mapbq,mqj->maibj', rotation, stiffness.reshape(m, 6, 3, 6, 3),
                              rotation).reshape(m, 18, 18)
        self._rotation, self._membrane, self._membrane_modulus = rotation, membrane, membrane_modulus
        self._blocks, self._shear, self._area, self._gradients = blocks, shear, area, gradients
        self._drilling_scale = drilling_scale
        self._curvature_operator = bending
        owners = self._node_map[corners]   # dof-owning nodes (closed seam: x_lo partners)
        dofs = (COMPONENTS * owners[:, :, None] + np.arange(COMPONENTS)[None, None, :]).reshape(m, 18)
        self._element_dofs, self._corners = dofs, corners
        mass = np.zeros((m, 18, 18))
        surface = surface_density * area
        rotary = rotary_density * area
        for component in range(3):
            mass[:, component::6, component::6] = surface[:, None, None] * _P1_MASS
            mass[:, 3 + component::6, 3 + component::6] = rotary[:, None, None] * _P1_MASS
        if section is not None and np.any(first_density):
            # in-plane velocity of the height z: (v_1 + z omega_2, v_2 - z omega_1); R^T C R with C = [[0, 1], [-1, 0]]
            turned = np.einsum('mi,mj->mij', e1, e2) - np.einsum('mi,mj->mij', e2, e1)
            pairs = np.einsum('m,kl,mij->mkilj', first_density * area, _P1_MASS, turned)
            grid = 6 * np.arange(3)[:, None] + np.arange(3)
            mass[:, grid.ravel()[:, None], 3 + grid.ravel()[None, :]] = pairs.reshape(m, 9, 9)
            mass[:, 3 + grid.ravel()[:, None], grid.ravel()[None, :]] = np.swapaxes(pairs.reshape(m, 9, 9), 1, 2)
        self._rows = np.repeat(dofs, 18, axis=1).ravel()
        self._columns = np.tile(dofs, (1, 18)).ravel()
        shape = (self.n_dofs, self.n_dofs)
        self.stiffness = scipy.sparse.csr_matrix((stiffness.ravel(), (self._rows, self._columns)), shape=shape)
        self.mass = scipy.sparse.csr_matrix((mass.ravel(), (self._rows, self._columns)), shape=shape)
        self._rib_sums = None
        if self.ribs:
            self._bind_ribs(e3, (e, nu, rho[self.elements]))
        if self._ties is not None:
            self.stiffness, self.mass = (self._ties.reduce_matrix(matrix) for matrix in (self.stiffness, self.mass))
        self._load_terms = self._build_load_terms(owners, area, e3)
        self._coupled.bind(self.elements, owners, 0.5 * np.linalg.det(parameter_edges), self.n_dofs)
        used = np.zeros(self.n_points, dtype=bool)
        used[owners.ravel()] = True
        if self._ties is not None:
            used[self._ties.nodes] = False
            self._check_tied_supports()
        # off-shell, x_hi seam and joined or hanging nodes: held at 0 (no dofs of their own)
        self._unused = np.repeat(~used, COMPONENTS)
        self._static_factor = None
        if self.large_deflection:
            self._bind_newton(owners, drilling)
        if self.dynamics is not None:
            if np.any(~(surface_density > 0.0)):
                raise ValueError(f'{label}: dynamics ({self.time_integration}) needs rho > 0 on every shell element')
            self.dynamics.label = label
            self.dynamics.bind(self.stiffness, self.mass, self._free())
            if self.large_deflection:
                self._large_dynamics = LargeDynamics(self._newton, self.dynamics)
        self._a = None   # a re-assembly restarts the dynamics from the current (u, v) at rest acceleration
        self._outputs = self._layer_outputs = None
        self._dirty = False

    def _bind_ribs(self, normals, material):
        """Add the ribs' stiffness and mass; material: (E, nu, rho) (m,) of the facets."""
        loss = element_loss_factors(self.domain.materials, self.elements)
        material = (*material, np.zeros(len(self.elements)) if loss is None else loss)
        for rib in self.ribs:
            rib.bind(self._label(), self.domain.mesh, self._xyz, self._node_map, self.elements, normals, material)
        self._rib_sums = ShellRibs(self.ribs, self.n_dofs)
        self.stiffness = self.stiffness + self._rib_sums.stiffness()
        self.mass = self.mass + self._rib_sums.mass()

    def _check_tied_supports(self):
        """A dof held on a hanging node is held through its main line: the dofs it follows there must be held."""
        free = self._ties.loosely_held(self.held)
        if free.any():
            node, component = np.argwhere(free)[0]
            place = ', '.join(f'{value:.6g}' for value in self._xyz[self._ties.nodes[node]])
            raise ValueError(f'{self._label()}: a support holds {DOF_NAMES[component]} at ({place}) m on a joint whose '
                             'nodes do not match, where the node follows the other line: put the support on that line '
                             'too, or give the lines the same length and element size')

    def _bind_newton(self, owners, drilling):
        """The LargeDeflection solver of this assembly (its first solve starts from the unloaded shell)."""
        elements = self._shell_elements(owners, drilling, self._shear, self._membrane_modulus, self._blocks.modulus,
                                        None if self._section is None else self._section.coupling)
        previous = self._newton
        self._newton = self._large_deflection(elements)
        if previous is not None:   # run totals
            for counter in ('n_factorizations', 'n_iterations', 'n_cuts'):
                setattr(self._newton, counter, getattr(previous, counter))

    def _large_deflection(self, elements) -> LargeDeflection:
        return LargeDeflection(self._label(), elements, self.stiffness.diagonal(), ~(self.held | self._unused),
                               model_check=model_check_of(self.domain), **self._newton_settings)

    def _shell_elements(self, owners, drilling, shear, membrane, bending, coupling) -> ShellElements:
        """Element data of this assembly with the section stiffnesses given (coupling None: 0)."""
        blocks, area = self._blocks, self._area
        m = len(area)
        rest = drilling.copy()
        strain = blocks.shear_strain
        weighted = (np.einsum('mde,mqej->mqdj', shear, strain) if shear.ndim == 3
                    else shear[:, None, None, None] * strain)
        signs = _BENDING_SIGN[:, None] * _BENDING_SIGN[None, :]
        rest[:, _BENDING_INDEX[:, None], _BENDING_INDEX[None, :]] += (
            signs[None] * (area / 3.0)[:, None, None] * np.einsum('mqdi,mqdj->mij', strain, weighted))
        stiffness = np.zeros((m, 6, 6))
        stiffness[:, :3, :3], stiffness[:, 3:, 3:] = membrane, bending
        if coupling is not None:
            stiffness[:, :3, 3:] = stiffness[:, 3:, :3] = coupling
        curvature = self._curvature_operator
        if curvature is None:
            curvature = np.zeros((m, 3, 18))
            curvature[:, :, _BENDING_INDEX] = blocks.bending * _BENDING_SIGN
        return ShellElements(area, self._gradients, self._rotation, self._membrane, curvature, stiffness, rest, owners)

    def _build_load_terms(self, owners, area, normal) -> list:
        """(load vector (n_dofs,), factor(t)) per load and global component on the dof-owning nodes (no np.add.at:
        scatter_local); _constant_terms along."""
        m = len(owners)
        translations = (COMPONENTS * owners[:, :, None] + np.arange(3)[None, None, :]).reshape(m, 9)
        terms, constants = [], []
        for pressure, factor, constant in self._pressures:
            share = (pressure[self.elements] * area / 3.0)[:, None, None] * normal[:, None, :]
            terms.append((scatter_local(self.n_dofs, translations, np.broadcast_to(share, (m, 3, 3)).reshape(m, 9)),
                          factor))
            constants.append(constant)
        for force, factor, constant in self._surface_loads:
            share = (area / 3.0)[:, None, None] * force[self.elements][:, None, :]
            terms.append((scatter_local(self.n_dofs, translations, np.broadcast_to(share, (m, 3, 3)).reshape(m, 9)),
                          factor))
            constants.append(constant)
        for pairs, functions, constant in self._edge_loads:
            length = np.linalg.norm(self._xyz[pairs[:, 1]] - self._xyz[pairs[:, 0]], axis=1)
            ends = COMPONENTS * self._node_map[pairs]   # (k, 2) first dof of each end's owning node
            for component, factor in enumerate(functions):
                half = np.repeat(0.5 * length[:, None], 2, axis=1)
                terms.append((scatter_local(self.n_dofs, ends + component, half), factor))
                constants.append(constant)
        for node, functions, constant in self._point_forces:
            for component, factor in enumerate(functions):
                unit = np.zeros(self.n_dofs)
                unit[COMPONENTS * self._node_map[node] + component] = 1.0
                terms.append((unit, factor))
                constants.append(constant)
        if self._ties is not None:
            terms = [(self._tied(vector), factor) for vector, factor in terms]
        for functions, constant in self._base_accelerations:
            for component, factor in enumerate(functions):
                terms.append((base_acceleration_load(self.mass, component, COMPONENTS, self._label()), factor))
                constants.append(constant)
        self._constant_terms = constants
        return terms

    def _update_initial(self, t, constant=False):
        """Initial-stress values, resultants (m, 6) and load vector of the layers at time t (constant: without the
        voltages that drive a frequency response)."""
        self._set_initial(self.layers.conditions(t, driven=not constant))

    def _set_initial(self, conditions):
        self._conditions = conditions
        self._initial = np.concatenate(self._section.initial_resultants(self._conditions), axis=1)
        self._initial_load = self._resultant_load(self._initial)

    def _resultant_load(self, resultants) -> np.ndarray:
        """-int (B_m^T N + B_b^T M) dA (n_dofs,) of resultants (N, M) (m, 6)."""
        local = (np.einsum('mai,ma->mi', self._membrane, resultants[:, :3])
                 + np.einsum('mai,ma->mi', self._curvature_operator, resultants[:, 3:]))
        m = len(local)
        turned = np.einsum('mji,maj->mai', self._rotation, local.reshape(m, 6, 3)).reshape(m, 18)
        return self._tied(scatter_local(self.n_dofs, self._element_dofs, -self._area[:, None] * turned))

    def _external(self, t, constant=False) -> np.ndarray:
        """Load vector (n_dofs,) at time t, the coupled loads as last injected, with the initial stress of the layers
        (large_deflection: without it). constant: only what does not drive a frequency response."""
        self._load_time = t   # error_indicator: the edge loads of the last solve
        loads = np.zeros(self.n_dofs)
        for (vector, factor), is_constant in zip(self._load_terms, self._constant_terms):
            if is_constant or not constant:
                loads += float(factor(t)) * vector
        coupled = None if constant and not self.constant_coupled_loads else self._coupled.vector()
        if coupled is not None:
            loads += self._tied(coupled)
        if self.layers:
            self._update_initial(t, constant)
            if not self.large_deflection:
                loads += self._initial_load
        return loads

    def _free(self):
        return np.flatnonzero(~(self.held | self._unused))

    def _check_rigid_motions(self):
        """ValueError naming a rigid motion (u = t + omega x x, theta = omega) the supports leave free on a connected
        part (plate_shell_dynamics.check_rigid_motions); the dynamics and eigen solves allow free bodies."""
        def rows(relative, component):
            motion = np.zeros((component.size, 6))
            motion[np.arange(component.size), component] = 1.0
            translation = component < 3
            motion[translation, 3:] = np.cross(relative[translation], np.eye(3)[component[translation]])
            return motion

        corners = self._element_dofs[:, ::COMPONENTS] // COMPONENTS
        if self._ties is not None:
            corners = np.concatenate([corners, self.structure.tie_corners()])
        check_rigid_motions(self._label(), self._xyz, corners,
                            self.held.reshape(-1, COMPONENTS), rows, np.eye(6),
                            'a closed seam leaves the two translations across the axis and the rotation about it to '
                            'tangential holds at three points' if self.closed_seam else
                            'the translations held on a line and the rotation about it, or at three points not in a '
                            'line')

    # --- solves -------------------------------------------------------------------

    def _static_solve(self, t=0.0, constant=False):
        """K u = f(t) with the supports held (one kept factor of K_ff: quasi-static steps reuse it), or the Newton
        solve of large_deflection; reactions. constant: as _external."""
        if self._dirty:
            self._assemble()
        loads = self._external(t, constant)
        if self.large_deflection:
            return self._large_static(loads)
        free = self._free()
        if self._static_factor is None:
            self._check_rigid_motions()
            self._static_factor = host_superlu(restrict(self.stiffness, free), self._label(),
                                               'shell system (hold the translations on a line and the rotation about '
                                               'it, or three points not in a line)', model_check_of(self.domain))
            self.n_static_factorizations += 1
        solution = np.zeros(self.n_dofs)
        solution[free] = host_solve(self._static_factor, loads[free], self._label())
        self._accept_static(solution, self.stiffness @ solution - loads)

    def _large_static(self, loads):
        if self._newton.accepted is None:
            self._check_rigid_motions()
        initial = np.zeros((len(self.elements), 6)) if self._initial is None else self._initial
        solution = self._newton.solve(loads, initial)
        self._accept_static(solution, self._newton.internal_forces(solution, initial) - loads)

    def _accept_static(self, solution, reaction):
        self._u = solution
        self._v = np.zeros(self.n_dofs)
        self._a = None
        self._reaction = reaction
        self.n_static_solves += 1
        self._solved = True
        self.selected_resonance = self.selected_buckling_mode = None
        self._show(solution, self._v)

    def _dynamic_step(self, start, end):
        """One generalised-alpha / Newmark step [start, end] (plate_shell_dynamics); the first starts from the initial
        values at rest acceleration (held dofs 0). large_deflection: shell_large_dynamics."""
        if self.large_deflection:
            return self._large_dynamic_step(start, end)
        dynamics = self.dynamics
        if self._a is None:
            fixed = self.held | self._unused
            self._u[fixed] = 0.0
            self._v[fixed] = 0.0
            self._loads0 = self._external(start)
            self._a = dynamics.initial_acceleration(self._u, self._v, self._loads0)
        loads1 = self._external(end)
        u1, v1, a1 = dynamics.step(self._u, self._v, self._a, self._loads0, loads1, end - start)
        self._u, self._v, self._a, self._loads0 = u1, v1, a1, loads1
        self._reaction = dynamics.reaction(u1, v1, a1, loads1)
        self.selected_resonance = self.selected_buckling_mode = None
        self._show(u1, v1)

    def _large_loads(self, t) -> tuple:
        """(external load vector, initial resultants (m, 6)) at t."""
        external = self._external(t)
        return external, np.zeros((len(self.elements), 6)) if self._initial is None else self._initial

    def _large_dynamic_step(self, start, end):
        stepper = self._large_dynamics
        if self._a is None:
            fixed = self.held | self._unused
            self._u[fixed] = 0.0
            self._v[fixed] = 0.0
            state = stepper.initial_state(self._u, self._v, *self._large_loads(start))
        else:
            state = self._u, self._v, self._a, self._loads0
        state = stepper.advance(state, self._large_loads, start, end)
        self._u, self._v, self._a, self._loads0 = state   # _loads0: external less internal forces at the end
        self._reaction = stepper.reaction(state)
        self.selected_resonance = self.selected_buckling_mode = None
        self._show(self._u, self._v)

    def _show(self, displacement, velocity):
        """Shown state (seam nodes expanded); velocity None (a mode shape) shows zero velocity."""
        self._shown = self._expand(displacement)
        self._shown_v = np.zeros(self.n_dofs) if velocity is None else self._expand(velocity)
        self._shown_is_state = velocity is not None
        self._shown_conditions = self._conditions if self._shown_is_state else None
        self._outputs = self._layer_outputs = self.shown_response = self.selected_path_point = None

    def solve_eigenfrequencies(self, n_resonances):
        """ShellEigenSolve of the n_resonances modes nearest target_frequency (shift-invert eigsh of K - omega^2 M on
        the free dofs: plate_shell_dynamics.shift_invert_modes); mode 1 shown. prestressed_modes / large_deflection:
        about the static state of the loads at t = 0, K = its tangent stiffness (module header)."""
        if self._dirty:
            self._assemble()
        if np.any(~(self._surface_density > 0.0)):
            raise ValueError(f'{self._label()}: an eigenfrequency solve needs rho > 0 on every shell element')
        count = int(n_resonances)
        free = self._free()
        if not 1 <= count < free.size:
            raise ValueError(f'{self._label()}: n_resonances must lie in [1, {free.size - 1}], got {n_resonances!r}')
        started = time.perf_counter()
        prestressed = self.prestressed_modes or self.large_deflection
        stiffness = restrict(self._prestressed_stiffness() if prestressed else self.stiffness, free)
        shift = (2.0 * math.pi * self.target_frequency) ** 2
        cause = 'a rigid motion the supports leave' + (' or a prestress at the buckling load' if prestressed else '')
        values, vectors = shift_invert_modes(stiffness, restrict(self.mass, free), count, shift, self._label(), cause,
                                             model_check_of(self.domain))
        resonances = []
        for index in range(count):
            full = np.zeros(self.n_dofs)
            full[free] = vectors[:, index]
            omega = math.sqrt(float(values[index]))
            shape = self._peak_normalised(self._expand(full))
            resonances.append(ShellResonance(omega / (2.0 * math.pi), omega, shape))
        self.eigen_solve = ShellEigenSolve(resonances, {
            'n_requested': count, 'n_free': int(free.size), 'target_frequency': self.target_frequency,
            'eigen_seconds': time.perf_counter() - started, 'warnings': []})
        self.n_eigen_solves += 1
        self._solved = True
        self.selected_buckling_mode = None
        self.select_resonance(1)
        return self.eigen_solve

    def _prestressed_stiffness(self, constant=False):
        """Tangent stiffness (n_dofs, n_dofs) at the static state of the loads at t = 0 (constant: as _external): K_T(u)
        of large_deflection (its stability is checked there), else K + K_sigma, refused when the prestress has buckled
        the shell."""
        self._static_solve(constant=constant)
        if self.large_deflection:
            return self._newton.tangent(self._u, self._newton.accepted[2])
        from ...fem.line_fem import _equilibration, _scaled
        from ...solvers.sparse_direct import superlu_counting_inertia
        stiffness = (self.stiffness + self._geometric_stiffness(self._u)).tocsr()
        block = restrict(stiffness, self._free())
        inertia = superlu_counting_inertia(_scaled(block, _equilibration(block)))
        self.n_static_factorizations += 1
        if inertia is not None and inertia[1]:
            raise ValueError(f'{self._label()}: the static loads or initial stresses exceed the buckling load '
                             f'({inertia[1]} motion(s) with a negative stiffness), so vibrations about the unbuckled '
                             'state do not exist: reduce them, or use large_deflection with a small imperfection')
        return stiffness

    # --- frequency response (plate_shell_response) ----------------------------------

    def _response_operators(self) -> tuple:
        """(K, or the tangent at the static state of everything constant, with L, f): the driving loads and the layer
        voltages at t = 0 as amplitudes, on the deformed shell with large_deflection."""
        prestressed = self.prestressed_modes or self.large_deflection
        stiffness = self._prestressed_stiffness(constant=True) if prestressed else self.stiffness
        load, driven = self._driving_loads()
        if driven is not None:
            load += (-self._newton.stress_forces(self._u, driven) if self.large_deflection
                     else self._resultant_load(driven))
        return stiffness, self._loss_stiffness(), load

    def _driving_loads(self) -> tuple:
        """What _external(constant=True) leaves out, at t = 0: (load vector of the features and coupled loads that are
        not constant, initial resultants (m, 6) of the layer voltages or None without layers)."""
        load = np.zeros(self.n_dofs)
        for (vector, factor), constant in zip(self._load_terms, self._constant_terms):
            if not constant:
                load += float(factor(0.0)) * vector
        coupled = None if self.constant_coupled_loads else self._coupled.vector()
        if coupled is not None:
            load += self._tied(coupled)
        if not self.layers:
            return load, None
        return load, np.concatenate(self._section.initial_resultants(self.layers.drive_conditions(0.0)), axis=1)

    # --- load path (load_path.LoadPathFollowing) ------------------------------------

    def _path_start(self) -> tuple:
        if not self.large_deflection:
            raise ValueError(f'{self._label()}: a load path needs large_deflection (without it the deflection is '
                             'proportional to the load)')
        if self._dirty:
            self._assemble()
        self._newton.shown_only = True   # from the unloaded shell
        loads = self.load_path_scales != SCALE_TEMPERATURE
        constant = self._external(0.0, constant=loads)
        live = self._driving_loads()[0] if loads else np.zeros(self.n_dofs)
        driven = np.zeros((len(self.elements), 6))
        if self.layers:
            fixed, scaled = self._path_conditions = self.layers.path_conditions(loads,
                                                                                self.load_path_scales != SCALE_LOADS)
            self._set_initial(fixed)
            driven = np.concatenate(self._section.initial_resultants(scaled), axis=1)
        self._large_static(constant)
        _, load, initial = self._newton.accepted
        return self._newton, (load, initial), (live, driven), True

    def _path_weight(self) -> np.ndarray:
        """Share of the shell's area per translation, x h^2 / 12 per rotation (h the thickness or stack height)."""
        height = self.thickness if self._section is None else self._section.height
        share = np.repeat((self._area / (3.0 * self._area.sum()))[:, None], 18, axis=1).reshape(-1, 6, 3)
        share[:, 1::2] *= np.broadcast_to(height, self._area.shape)[:, None, None] ** 2 / 12.0
        return scatter_local(self.n_dofs, self._element_dofs, share.reshape(-1, 18))

    def _show_path_state(self, u, loads, reaction, load_factor) -> None:
        if self.layers:
            fixed, scaled = self._path_conditions
            self._conditions = fixed.plus(scaled, load_factor)
            self._initial = loads[1]
            self._initial_load = self._resultant_load(self._initial)
        self._u, self._v, self._a, self._reaction = u, np.zeros(self.n_dofs), None, reaction
        self._solved = True
        self.selected_resonance = self.selected_buckling_mode = None
        self._show(u, self._v)

    def _path_reactions(self) -> dict:
        return {support.name: dict(zip(('F_x', 'F_y', 'F_z'), (float(value) for value in self.reaction(support))))
                for support in self.supports}

    def _largest_displacement(self) -> float:
        return float(self._nodal(self._shown, 'displacement').max())

    def _probe_values(self) -> dict:
        return {name: self.value_at_node(node, probe.field_component)
                for name, (probe, node) in zip(self._probe_names, self.probes)}

    def _probe_unit(self, name) -> str:
        component = self.probes[self._probe_names.index(name)][0].field_component
        return {**FIELD_INFOS, **LAYER_FIELD_INFOS}[component].unit

    def _loss_stiffness(self):
        """Loss operator L (n_dofs, n_dofs) of the loss factors on the shell as deformed (None without one): the
        elastic tangent with the loss section, at no stress."""
        shell = self._facet_loss_stiffness()
        ribs = None if self._rib_sums is None else self._rib_sums.loss_stiffness()
        if shell is None and ribs is None:
            return None
        loss = shell if ribs is None else ribs if shell is None else shell + ribs
        return loss if self._ties is None else self._ties.reduce_matrix(loss)

    def _facet_loss_stiffness(self):
        """The loss operator of the facets (hanging nodes with their own dofs), None without a loss factor."""
        drawn = element_loss_factors(self.domain.materials, self.elements)
        section = self._section
        if section is not None:
            loss = section.loss_section(np.zeros(len(self.elements)) if drawn is None else drawn)
            if loss is None:
                return None
            parts = loss.shear, loss.membrane, loss.bending, loss.coupling
            drilling = self.drilling_factor * loss.shear_modulus_thickness
        elif drawn is None:
            return None
        else:
            factor = drawn[:, None, None]
            parts = drawn * self._shear, factor * self._membrane_modulus, factor * self._blocks.modulus, None
            drilling = drawn * self._drilling_scale
        owners = self._element_dofs[:, ::COMPONENTS] // COMPONENTS
        elements = self._shell_elements(owners, _drilling_blocks(self._gradients, self._area, drilling), *parts)
        lossy = self._large_deflection(elements)
        displacement = self._u if self.large_deflection else np.zeros(self.n_dofs)
        return lossy.tangent(displacement, -lossy.resultants(displacement, 0.0))

    def _response_node(self, node) -> int:
        return int(self._node_map[node])

    def _record_response(self, frequency, displacement, reaction):
        if self._ties is not None:   # a probe may sit on a hanging node
            displacement = self._expand(displacement.real) + 1j * self._expand(displacement.imag)
        super()._record_response(frequency, displacement, reaction)

    def _show_response(self, displacement, omega, frequency):
        """The response u (n_dofs,) complex as shown state: its real part, the velocity Re(j omega u) and the drive's
        initial stress; the imaginary part kept in shown_response."""
        self._solved = True
        self.selected_resonance = self.selected_buckling_mode = None
        self._show(displacement.real, None)   # like a mode shape: linearised about the static state
        self._shown_v = self._expand(-omega * displacement.imag)
        self._shown_conditions = self.layers.drive_conditions(0.0) if self.layers else None
        self.shown_response = ShownResponse(frequency, self._expand(displacement.imag))

    def _response_charge(self, name, displacement) -> complex:
        conditions = self.layers.drive_conditions(0.0)
        real, imaginary = (self._layered().layer_charge(name, *self._linear_strains(part), given, self._area)[0]
                           for part, given in ((displacement.real, conditions), (displacement.imag, None)))
        return complex(real, imaginary)

    def _linear_strains(self, displacement) -> tuple:
        """(eps, kappa) (m, 3) of a small displacement; large_deflection: linearised about the static state."""
        if not self.large_deflection:
            return self._strain_operator(displacement)
        strains = np.einsum('mai,mi->ma', self._newton.tangent_operator(self._u), displacement[self._element_dofs])
        return strains[:, :3], strains[:, 3:]

    def _response_output(self, component) -> np.ndarray:
        """(n_elements,) means of a RESPONSE_FIELD_INFOS field (0 before the first solved frequency)."""
        full = np.zeros(self.domain.n_elements)
        if self.shown_response is not None:
            full[self.elements] = self._element_means(self.shown_response.imaginary, component.removesuffix('_im'))
        return full

    def _geometric_stiffness(self, displacement, initial=None):
        """K_sigma (n_dofs, n_dofs) of the membrane forces, and of the axial forces in the ribs, of a state (initial:
        as _membrane_forces)."""
        geometric = self._geometric(self._membrane_forces(displacement, initial))
        if self._rib_sums is not None:
            geometric = geometric + self._rib_sums.geometric(self._expand(displacement))
        return geometric if self._ties is None else self._ties.reduce_matrix(geometric)

    def _geometric(self, forces):
        """K_sigma (n_dofs, n_dofs) of membrane forces (m, 3) N_11, N_22, N_12."""
        import scipy.sparse
        tensor = np.stack([forces[:, [0, 2]], forces[:, [2, 1]]], axis=1)                       # (m, 2, 2)
        pair = self._area[:, None, None] * np.einsum('mkd,mde,mle->mkl', self._gradients, tensor, self._gradients)
        block = np.zeros((len(self.elements), 18, 18))
        for component in range(3):
            block[:, component::6, component::6] = pair
        return scipy.sparse.csr_matrix((block.ravel(), (self._rows, self._columns)), shape=(self.n_dofs, self.n_dofs))

    def _peak_normalised(self, full):
        """full / s, s the peak node |u| (translations), signed so the largest translation there is positive."""
        translations = full.reshape(-1, COMPONENTS)[:, :3]
        magnitude = np.linalg.norm(translations, axis=1)
        peak = int(np.argmax(magnitude))
        if not magnitude[peak] > 0.0:
            raise ValueError(f'{self._label()}: a mode without translation (a pure drilling rotation: raise '
                             'drilling_factor)')
        value = translations[peak, int(np.argmax(np.abs(translations[peak])))]
        return full / (float(magnitude[peak]) * math.copysign(1.0, value))

    def select_resonance(self, number):
        if self.eigen_solve is None or not 1 <= int(number) <= len(self.eigen_solve.resonances):
            raise ValueError(f'{self._label()}: no resonance {number}')
        self.selected_resonance = int(number)
        self._show(self.eigen_solve.resonances[number - 1].displacement, None)

    def _membrane_forces(self, displacement, initial=None):
        """(m, 3) N_11, N_22, N_12 [N/m] of a global static displacement over every dof, with the initial stress of the
        layers of the last solve, or initial (m, 6) (linear kinematics)."""
        local = self._local_dofs(displacement)
        forces = np.einsum('mab,mbi,mi->ma', self._membrane_modulus, self._membrane, local)
        if self._section is None:
            return forces
        curvature = np.einsum('mai,mi->ma', self._curvature_operator, local)
        return forces + np.einsum('mab,mb->ma', self._section.coupling, curvature) + (
            self._initial if initial is None else initial)[:, :3]

    def _local_dofs(self, displacement):
        m = len(self.elements)
        if self._ties is not None:
            displacement = self._expand(displacement)
        nodal = displacement[self._element_dofs].reshape(m, 6, 3)
        return np.einsum('mij,maj->mai', self._rotation, nodal).reshape(m, 18)

    def _constant_geometric(self):
        """K_sigma of the static state of the constant loads alone, on the kept factor of K_ff (buckling_loads); None
        without any."""
        if not (any(self._constant_terms) or self.layers.has_constant or self.constant_coupled_loads):
            return None
        loads, initial = np.zeros(self.n_dofs), None
        for (vector, factor), is_constant in zip(self._load_terms, self._constant_terms):
            if is_constant:
                loads += float(factor(0.0)) * vector
        coupled = self._coupled.vector() if self.constant_coupled_loads else None
        if coupled is not None:
            loads += self._tied(coupled)
        if self.layers:
            conditions = self.layers.constant_conditions(0.0, self.constant_coupled_loads)
            initial = np.concatenate(self._section.initial_resultants(conditions), axis=1)
            loads += self._resultant_load(initial)
        free = self._free()
        solution = np.zeros(self.n_dofs)
        solution[free] = host_solve(self._static_factor, loads[free], self._label())
        self.n_static_solves += 1
        return self._geometric_stiffness(solution, initial)

    def mode_surface(self):
        """structural_modes.ModeSurface of the shell: a closed slab per piece of the shell thickness around the mapped
        surface (a closed seam welded), under layers between the underside and the upper side of each stack; ribs as
        bars."""
        from .structural_modes import joined_surface, rib_surface, slab_surface
        section, owners = self._section, self._node_map[self._corners]
        if section is None:
            below = above = 0.5 * self.thickness
            density = np.asarray(to_host(self.domain.materials.rho), dtype=np.float64).reshape(-1)[self.elements]
        else:
            below, above, density = -section.bottom, section.bottom + section.height, section.mass[0] / section.height
        if self.structure is None:
            normals, piece = self._node_normals[owners], 0
        else:                    # pieces share the nodes of folds and joints, never their normals
            normals = self.structure.corner_normals(self.elements)
            piece = self.structure.element_patch[self.elements]

        def mid_motion(vector):
            values = vector.reshape(-1, COMPONENTS)
            return values[:, :3], values[:, 3:]
        placed = self._xyz if self.structure is None else self._xyz[np.unique(self._corners)]
        window = placed.min(axis=0), placed.max(axis=0)
        bodies = [slab_surface(self._xyz, normals, owners, below, above, density, window, mid_motion, piece=piece),
                  *(rib_surface(rib, window) for rib in self.ribs)]
        return joined_surface(bodies, as_drawn=self.structure is None)

    def solve_buckling(self, n_modes):
        """BucklingSolve: the static state of every load, K_sigma of its membrane forces, then the smallest positive
        lambda of (K + lambda K_sigma) phi = 0 (-K_sigma phi = mu K phi, lambda = 1 / mu: ARPACK regular mode, 'LA',
        K^-1 by one LU of the symmetrically scaled K); mode 1 shown. Constant loads: K + K_sigma of their state in place
        of K, K_sigma that of the others (buckling_loads)."""

        from ...fem.line_fem import _equilibration, _scaled
        if self.large_deflection:
            raise ValueError(f'{self._label()}: linear_buckling is a small-deflection analysis: switch '
                             'large_deflection off, or ramp the load in a quasi-static time-dependent study')
        count = int(n_modes)
        if count < 1:
            raise ValueError(f'{self._label()}: n_modes must be >= 1, got {n_modes!r}')
        started = time.perf_counter()
        self._static_solve()
        elastic, geometric = self.stiffness, self._geometric_stiffness(self._u)
        constant = self._constant_geometric()
        if constant is not None:
            elastic, geometric = split_pencil(self._label(), elastic, geometric, constant)
        free = self._free()
        wanted = min(count, free.size - 1)
        stiffness = elastic[free][:, free].tocsr()
        scale = _equilibration(stiffness)
        stiffness = _scaled(stiffness, scale).tocsc()
        pencil = _scaled(-geometric[free][:, free].tocsr(), scale)
        if not np.any(pencil.data):
            raise ValueError(f'{self._label()}: no membrane force in the static state: apply an in-plane load')
        factor = host_superlu(stiffness, self._label(), 'shell stiffness (the supports leave a rigid motion)',
                              model_check_of(self.domain))
        if constant is not None:
            require_stable(self._label(), stiffness, factor.lu)
        mu, vectors = self_adjoint_pairs(lambda rows: factor.solve(pencil @ rows), lambda rows: stiffness @ rows,
                                         stiffness.shape[0], wanted, algebraic=True)
        top = float(np.max(np.abs(mu))) if mu.size else 0.0
        positive = np.flatnonzero(mu > MU_FLOOR * top)
        order = positive[np.argsort(-mu[positive])][:count]
        modes = []
        for index in order:
            full = np.zeros(self.n_dofs)
            full[free] = scale * vectors[:, index]
            modes.append(BucklingMode(load_factor=float(1.0 / mu[index]),
                                      displacement=self._peak_normalised(self._expand(full)),
                                      scaled_only=constant is not None))
        warnings = []
        if len(modes) < count:
            warnings.append(f'{len(modes)} of {count} positive buckling load factors found: the shell is mostly in '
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
        self._show(self.buckling_solve.modes[number - 1].displacement, None)

    # --- outputs ------------------------------------------------------------------

    def _nodal(self, displacement, component) -> np.ndarray:
        """(n_points,) nodal value of a DOF_NAMES component, 'displacement' or 'u_normal' (on a fold: along the normal
        of the first of its patches)."""
        nodes = displacement.reshape(-1, COMPONENTS)
        if component == 'displacement':
            size = np.linalg.norm(nodes[:, :3], axis=1)
            if self.shown_response is None:
                return size
            # a frequency response: the amplitude |u| of the complex vector, of the velocity j omega u likewise
            other = (self.shown_response.imaginary if displacement is self._shown else
                     2.0 * math.pi * self.shown_response.frequency * self._shown)
            return np.hypot(size, np.linalg.norm(other.reshape(-1, COMPONENTS)[:, :3], axis=1))
        if component == 'u_normal':
            return np.einsum('ni,ni->n', nodes[:, :3], self._node_normals)
        return nodes[:, _NODAL[component]]

    def _element_means(self, displacement, component) -> np.ndarray:
        """(m,) corner means of a nodal component; u_normal of a shell of patches along the normal of the element's
        own patch."""
        if component == 'u_normal' and self.structure is not None:
            translations = displacement.reshape(-1, COMPONENTS)[self._corners, :3]
            return np.einsum('mki,mki->m', translations, self.structure.corner_normals(self.elements)) / 3.0
        return self._nodal(displacement, component)[self._corners].mean(axis=1)

    def _ensure_outputs(self) -> dict:
        """{field: (n_elements,) values}: element means of the nodal fields, the constant membrane forces and moments
        and the shear force at the centroid in the facet frame (0 off the shell)."""
        if self._outputs is None:
            if self.elements is None:
                raise RuntimeError(f'{self._label()}: not assembled yet')
            shown = self._shown
            local = self._local_dofs(shown)
            bending = local[:, _BENDING_INDEX] * _BENDING_SIGN[None, :]
            blocks = self._blocks
            shear_strain = np.einsum('mqdi,mi->md', blocks.shear_strain, bending)
            if self._curvature_operator is None:
                membrane = np.einsum('mab,mbi,mi->ma', self._membrane_modulus, self._membrane, local)
                moments = np.einsum('mab,mbi,mi->ma', blocks.modulus, blocks.bending, bending)
            else:
                membrane, moments = self._section_resultants()
            shear = (self._shear[:, None] * shear_strain if self._shear.ndim == 1
                     else np.einsum('mde,me->md', self._shear, shear_strain)) / 3.0
            columns = {name: self._element_means(shown, name) for name in ('displacement', 'u_normal', *DOF_NAMES)}
            columns.update({name: self._element_means(self._shown_v, source) for name, source in _VELOCITY.items()})
            columns.update({name: self._xyz[self._corners, axis].mean(axis=1) for name, axis in _POSITIONS.items()})
            columns.update({'membrane_11': membrane[:, 0], 'membrane_22': membrane[:, 1],
                            'membrane_12': membrane[:, 2], 'moment_11': moments[:, 0], 'moment_22': moments[:, 1],
                            'moment_12': moments[:, 2], 'shear_1': shear[:, 0], 'shear_2': shear[:, 1]})
            outputs = {}
            for name, values in columns.items():
                full = np.zeros(self.domain.n_elements)
                full[self.elements] = values
                outputs[name] = full
            self._outputs = outputs
        return self._outputs

    def error_indicator(self):
        """eta^2 per mesh element of the shown state for mesh refinement (section_jumps: jumps of the edge moment,
        membrane and shear force, over folds and the closed seam too); ValueError for a mode shape or without a
        solve."""
        from .section_jumps import shell_indicator
        return shell_indicator(self)

    # --- section state -------------------------------------------------------------

    def _strain_operator(self, displacement) -> tuple:
        """(eps, kappa) (m, 3) in the facet frame of a small displacement."""
        local = self._local_dofs(displacement)
        return (np.einsum('mai,mi->ma', self._membrane, local),
                np.einsum('mai,mi->ma', self._curvature_operator, local))

    def section_state(self) -> tuple:
        """(eps, kappa) (m, 3) of the shown state; a mode shape of large_deflection: linearised about the static
        state."""
        if not (self.large_deflection and self._shown_is_state):
            return self._linear_strains(self._shown)
        strains = self._newton.strains(self._shown)
        return strains[:, :3], strains[:, 3:]

    def _section_resultants(self) -> tuple:
        """(N, M) (m, 3) of the shown state, with the initial stress of the layers (a mode shape: without)."""
        strain, curvature = self.section_state()
        force = np.einsum('mab,mb->ma', self._membrane_modulus, strain)
        moment = np.einsum('mab,mb->ma', self._blocks.modulus, curvature)
        section = self._section
        if section is not None:
            force += np.einsum('mab,mb->ma', section.coupling, curvature)
            moment += np.einsum('mab,mb->ma', section.coupling, strain)
            if self._shown_conditions is not None:
                initial = section.initial_resultants(self._shown_conditions)
                force, moment = force + initial[0], moment + initial[1]
        return force, moment

    def _element_output(self, component) -> np.ndarray:
        """(n_elements,) values of a field, 0 off the shell."""
        if component in RESPONSE_FIELD_INFOS:
            return self._response_output(component)
        if component not in LAYER_FIELD_INFOS:
            return self._ensure_outputs()[component]
        if self._layer_outputs is None:
            fields = self._layered().stress_fields(*self.section_state(), self._shown_conditions)
            self._layer_outputs = {}
            for name, values in fields.items():
                full = np.zeros(self.domain.n_elements)
                full[self.elements] = values
                self._layer_outputs[name] = full
        return self._layer_outputs[component]

    def _layered(self) -> LaminateSection:
        if self._section is None:
            raise ValueError(f'{self._label()}: no layered section (add layer features)')
        return self._section

    def layer_stress_rows(self, cells) -> list:
        """LaminateSection.stress_rows of the shown state over the mesh elements `cells` (n_elements,) bool."""
        section = self._layered()
        strain, curvature = self.section_state()
        return section.stress_rows(strain, curvature, self._shown_conditions, self._area, cells[self.elements])

    def layer_charge(self, name) -> dict:
        """Charge, capacitances and open-circuit voltage of a piezoelectric layer in the last static solve or time step
        (laminate.py); the free capacitance and open-circuit voltage only of a linear static state (kept factor of
        K)."""
        section = self._layered()
        if not self._solved or self._conditions is None:
            raise ValueError(f"layer '{name}': not solved yet")
        if self.large_deflection:
            strains = self._newton.strains(self._u)
            state = strains[:, :3], strains[:, 3:]
        else:
            state = self._strain_operator(self._u)
        charge, blocked, voltage = section.layer_charge(name, *state, self._conditions, self._area)
        result = {'voltage': voltage, 'charge': charge, 'capacitance_blocked': blocked}
        if self._static_factor is not None:
            free, unit = self._free(), np.zeros(self.n_dofs)
            load = self._resultant_load(np.concatenate(section.unit_voltage(name), axis=1))
            unit[free] = host_solve(self._static_factor, load[free], self._label())
            result['capacitance'] = blocked + section.layer_charge(name, *self._strain_operator(unit), None,
                                                                   self._area)[0]
            result['open_circuit_voltage'] = voltage - charge / result['capacitance']
        return result

    def curvature(self, cells) -> dict:
        """laminate.curvature_fit of the shown normal displacement over the drawn (parameter) positions of the nodes of
        the mesh elements `cells` (n_elements,)."""
        corners = self._corners[cells[self.elements]]
        if not corners.size:
            raise ValueError(f'{self._label()}: the curvature fit selects no shell element')
        nodes = np.unique(corners)
        return curvature_fit(np.asarray(self.domain.mesh.points, dtype=np.float64)[nodes],
                             self._nodal(self._shown, 'u_normal')[nodes])

    def fem_field(self, component) -> tuple:
        """(P0 DofMap, per-element values) of a component."""
        from ...fem.dofs import lagrange_dofs
        if (component not in FIELD_INFOS and component not in RESPONSE_FIELD_INFOS
                and not (self.layers and component in LAYER_FIELD_INFOS)):
            raise ValueError(f"{self._label()} has no field '{component}'")
        if self._element_map is None:
            self._element_map = lagrange_dofs(self.domain.mesh, 0)
        return self._element_map, self._element_output(component)

    def section_columns(self) -> tuple:
        """(stiffnesses, initial resultants): the arrays per shell element in which two sections differ."""
        stiffnesses, section = [self._membrane_modulus, self._blocks.modulus, self._shear], self._section
        if section is None:
            return stiffnesses, []
        return ([*stiffnesses, section.membrane, section.coupling, section.height],
                [] if self._shown_conditions is None else section.initial_resultants(self._shown_conditions))

    def value_at_node(self, node, component) -> float:
        """Displacements and rotations: the nodal value; forces, moments and layer stresses: the mean over the shell
        elements at the node, on a line where the section changes those of one side (section_side_value)."""
        if component in _NODAL or component in ('displacement', 'u_normal'):
            return float(self._nodal(self._shown, component)[node])
        if component in _VELOCITY:
            return float(self._nodal(self._shown_v, _VELOCITY[component])[node])
        if component in _POSITIONS:
            return float(self._xyz[node, _POSITIONS[component]])
        touching = np.flatnonzero(np.any(self._corners == node, axis=1))
        if not touching.size:
            raise ValueError(f'{self._label()}: probe node {node} touches no shell element')
        values = self._element_output(component)[self.elements[touching]]
        sided = section_side_value(self, component, node, self._corners[touching], values, touching)
        return float(values.mean()) if sided is None else sided

    def _record_probes(self, t, replace_same_time):
        record_reactions(self, t)
        for probe, node in self.probes:
            probe.record_value(np.float32(self.value_at_node(node, probe.field_component)), t, replace_same_time)
        if self.energy_monitors:
            record_energy_monitors(self.energy_monitors, self.energies(), t, replace_same_time)
