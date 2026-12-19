"""Self-tests of the 2D moving conductors (motion2d + definition_motion2d, Eulerian; magnetic_fields_transient and
magnetic_fields_ac on triangles). A conducting belt fills a 1D slice (perfect magnetic conductor on y_lo / y_hi: plain
natural faces, not mirror planes, so the belt may touch both) and runs along x at constant speed v from the insulated
x_lo (A = 0) towards x_hi, where a constant tangential H0 is applied: the steady state A'' = mu0 sigma v A' gives B_y =
mu0 H0 exp(Rm (x - W) / W) (the field swept downstream; Rm = mu0 sigma v W), J = sigma v B_y and the loss per depth
and height v (mu0 H0)^2 (1 - exp(-2 Rm)) / (2 mu0) = -power = -v F_x (the magnetic pressure difference across the
belt). Backward Euler with steps far beyond the belt's decay time reaches it in a few steps. Function level (no run):
the invariance and mirror-plane refusals that every solved case and example passes trivially or switches off
(refuse_variant_region, refuse_mirror_misfit on a structured triangle grid), and the motion terms on one skewed
triangle (P1 and P2, planar translation and rotation, axisymmetric axial translation): the motional EMF at the rule
points, the coupling block C against -sigma int g e dV and the streamline block against int B . N B dV in closed form.
upwind_weight itself is checked by magnetic_transient_3d_streamline_weight (shared). magnetic_fields_ac has no 1D
moving-slice case: its only Neumann face is symmetry (a mirror plane), and a region on both mirror planes normal to one
axis is refused by core.body_totals.reached_planes. Registered by definition_transient."""
import math

import numpy as np

from ...core.constants import MU0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import FeatureSpec, GeometrySpec, MaterialSpec
from .selftests_transient import _scalar_value, _spec

# ---- magnetic_transient_moving_belt_reynolds (a solved 1D slice) ----
_BELT_SIZE = (4e-3, 0.2e-3)            # m: W along the motion, the slice height (2 elements)
_BELT_ELEMENT = 0.1e-3                 # m: k h = Rm h / W = 0.025, element Peclet number k h / 2 ~ 0.02 (longest edge)
_BELT_SIGMA = 1e7                      # S/m (float32-exact)
_BELT_SPEED = 20.0                     # m/s along +x: Rm = mu0 sigma v W = 1.005
_BELT_FIELD = 8e4                      # A/m tangential H_y applied on x_hi from t = 0+ (mu0 H0 = 0.1 T)
_BELT_THICKNESS = 0.05                 # m (planar depth of every total)
# the slowest decay rate ((pi / 2 W)^2 + k^2 / 4) / (mu0 sigma) ~ 1.35e4 / s: each 0.02 s backward-Euler step damps the
# start-up by ~1 / 270, so 4 steps leave ~2e-10 of it
_BELT_STEP, _BELT_STEPS = 0.02, 4
_BELT_LOSS_TOLERANCE = 2e-3            # P1 on the unstructured slice: ~(k h)^2 = 6e-4
_BELT_STEADY_TOLERANCE = 1e-6          # power = -loss and eddy_loss = belt loss once dA/dt has died out
_BELT_IDENTITY_TOLERANCE = 1e-9        # v F_x = power, mechanical_power = power (the same rule-point sums)
_BELT_BALANCE_TOLERANCE = 1e-8         # |energy_balance_error| / eddy_energy (a linear model: solve rounding)
_BELT_VALUES = {'loss': 'belt_loss', 'power': 'belt_power', 'force': 'belt_force_x', 'mechanical': 'mechanical_power',
                'eddy': 'eddy_loss', 'balance': 'energy_balance_error', 'eddy_energy': 'eddy_energy'}


def _belt_specs():
    """'run': the belt filling the window, insulation x_lo, H_y applied on x_hi, perfect magnetic conductor y faces."""
    width, height = _BELT_SIZE
    features = [FeatureSpec('inlet', 'magnetic_insulation', ['x_lo']),
                FeatureSpec('applied', 'magnetic_field', ['x_hi'],
                            {'H_x': 0.0, 'H_y': _BELT_FIELD, 'waveform': 'constant'}),
                FeatureSpec('sides', 'perfect_magnetic_conductor', ['y_lo', 'y_hi']),
                FeatureSpec('belt', 'moving_conductor', ['conductor'],
                            {'motion': 'translation', 'velocity_x': _BELT_SPEED, 'velocity_y': 0.0,
                             'max_peclet': 1.0})]
    return {'run': _spec('Transient magnetics: conducting belt running through an applied field (moving conductor)',
                         _BELT_SIZE, features, _BELT_ELEMENT,
                         [MaterialSpec('belt_metal', properties={'sigma_dc': _BELT_SIGMA}, selection=['conductor'])],
                         [GeometrySpec('conductor', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': width, 'y1': height})],
                         {'time_step': _BELT_STEP, 'time_scheme': 'backward_euler', 'thickness': _BELT_THICKNESS},
                         _BELT_STEP * _BELT_STEPS,
                         derived_values=[_scalar_value(name, scalar) for name, scalar in _BELT_VALUES.items()])}


def _belt_loss() -> tuple:
    """(steady loss [W] = thickness H v (mu0 H0)^2 (1 - exp(-2 Rm)) / (2 mu0), Rm): int sigma v^2 B_y^2 dV of B_y =
    mu0 H0 exp(k (x - W)), k = mu0 sigma v."""
    width, height = _BELT_SIZE
    reynolds = MU0 * _BELT_SIGMA * _BELT_SPEED * width
    flux = MU0 * _BELT_FIELD
    loss = _BELT_THICKNESS * height * _BELT_SPEED * flux ** 2 * -math.expm1(-2.0 * reynolds) / (2.0 * MU0)
    return loss, reynolds


def _check_belt(results_by_name):
    """The belt loss against _belt_loss; power = -loss (steady state, a brake), v F_x = power, mechanical_power =
    power, eddy_loss = the belt loss (the whole window moves), |energy_balance_error| / eddy_energy."""
    derived = results_by_name['run'].summary()['derived']
    values = {name: float(derived[name]) for name in _BELT_VALUES}
    expected, reynolds = _belt_loss()
    checks = SubChecks()
    checks.add_relative('loss', values['loss'], expected, _BELT_LOSS_TOLERANCE)
    checks.add_relative('power', values['power'], -values['loss'], _BELT_STEADY_TOLERANCE)
    checks.add_relative('force', _BELT_SPEED * values['force'], values['power'], _BELT_IDENTITY_TOLERANCE)
    checks.add_relative('mechanical_power', values['mechanical'], values['power'], _BELT_IDENTITY_TOLERANCE)
    checks.add_relative('eddy_loss', values['eddy'], values['loss'], _BELT_STEADY_TOLERANCE)
    checks.add_error('balance', abs(values['balance']) / abs(values['eddy_energy']), _BELT_BALANCE_TOLERANCE,
                     balance=values['balance'])
    return checks.result(expected_loss=expected, reynolds=reynolds,
                         expected_force=-expected / _BELT_SPEED)


# ---- magnetic_moving_conductor_2d_terms (function level, no run): one skewed triangle ----
_TERM_POINTS = ((1.0e-3, 0.2e-3), (2.1e-3, 0.3e-3), (1.3e-3, 1.1e-3))   # m (r > 0: also the axisymmetric section)
_TERM_MU_R = 2.0                       # initial relative permeability (Pe scales with it)
_TERM_FIELD = (0.3, -0.5)              # T: planar uniform B of A_z = B_x y - B_y x
_TERM_AXIAL = (0.4, -0.2)              # T: (B_r, B_z) of A_phi = B_z r / 2 - B_r z (B = (B_r, B_z - B_r z / r))
_TERM_VELOCITY = (2.0, -1.0)           # m/s planar translation (oblique: both N components used)
_TERM_CENTRE, _TERM_RPM = (-0.5e-3, 2.0e-3), 3000.0   # planar rotation (outside the triangle)
_TERM_AXIAL_SPEED = 1.5                # m/s axisymmetric v_z
_TERM_PECLET = {'translation': 5.0, 'rotation': 2.0, 'axial': 3.0}   # element Peclet numbers sigma is chosen for
_TERM_TEST = (1.0, 300.0, -200.0)      # test function g = g0 + g1 x + g2 y [1, 1/m, 1/m] of the coupling check
_TERM_TOLERANCE = 1e-10                # exact rules on an affine element: rounding


def _linear_product(area, first, second) -> float:
    """int f g dA over a triangle of two linear functions given by their corner values (3,): area / 12 (sum f_a g_a +
    sum f_a sum g_a)."""
    return area / 12.0 * (float(first @ second) + float(first.sum() * second.sum()))


def _term_region(kind):
    from .motion2d import moving_conductor_2d
    mask = np.ones(1, dtype=bool)
    label = 'motion terms self-test'
    if kind == 'translation':
        return moving_conductor_2d('slab', mask, 'translation', _TERM_VELOCITY, (0.0, 0.0), 0.0, 1.0, label, False,
                                   stabilization='streamline')
    if kind == 'rotation':
        return moving_conductor_2d('rotor', mask, 'rotation', (0.0, 0.0), _TERM_CENTRE, _TERM_RPM, 1.0, label, False,
                                   stabilization='streamline')
    return moving_conductor_2d('tube', mask, 'translation', (0.0, _TERM_AXIAL_SPEED), (0.0, 0.0), 0.0, 1.0, label,
                               True, stabilization='streamline')


def _term_emf(kind, points, field) -> np.ndarray:
    """(v x B) . e_out by hand at points (..., 2): planar v_x B_y - v_y B_x (rotation v = omega (-(y - c_y), x - c_x)),
    axisymmetric v_z B_r (e_z x e_r = e_phi; B_r uniform)."""
    points = np.asarray(points, dtype=np.float64)
    if kind == 'axial':
        return np.full(points.shape[:-1], _TERM_AXIAL_SPEED * field[0])
    if kind == 'translation':
        velocity = np.broadcast_to(np.asarray(_TERM_VELOCITY), points.shape)
    else:
        omega = _TERM_RPM * 2.0 * math.pi / 60.0
        relative = points - np.asarray(_TERM_CENTRE)
        velocity = omega * np.stack((-relative[..., 1], relative[..., 0]), axis=-1)
    return velocity[..., 0] * field[1] - velocity[..., 1] * field[0]


def _term_speeds(kind, corners) -> float:
    """Largest corner speed |v| [m/s]."""
    if kind == 'translation':
        return float(np.linalg.norm(_TERM_VELOCITY))
    if kind == 'axial':
        return abs(_TERM_AXIAL_SPEED)
    omega = _TERM_RPM * 2.0 * math.pi / 60.0
    return float(omega * np.linalg.norm(corners - np.asarray(_TERM_CENTRE), axis=1).max())


def _check_terms(_results):
    """Per Lagrange order 1 / 2 and motion (planar translation at Pe 5, planar rotation at Pe 2, axisymmetric axial
    translation at Pe 3; mu_r 2): with a the exact interpolant of a uniform B (planar) or of B_r uniform (axisymmetric),
    the motional EMF e(a) at the rule points against _term_emf; g . C a against -sigma int g e dV (g linear, dV
    r-weighted axisymmetric); a . K a of the streamline block against nu_a / |v|_max^2 int (v x B)^2 dV, nu_a = xi(Pe)
    sigma |v|_max h / 2 (h the longest edge, sigma chosen for Pe), and K symmetric; planar translation also B along v:
    a . K a = 0."""
    from ...fem.dofs import lagrange_dofs
    from ...fem.magnetostatics import curl_quadrature
    from ...fem.mesh import build_triangle_mesh
    from .motion2d import motion_block, motional_emf, streamline_block
    from .selftests_transient3d_motion import _upwind_reference
    corners = np.asarray(_TERM_POINTS)
    mesh = build_triangle_mesh(corners, [[0, 1, 2]], window=(*corners.min(axis=0), *corners.max(axis=0)))
    corners = mesh.points[mesh.triangles[0]]
    (ax, ay), (bx, by) = corners[1] - corners[0], corners[2] - corners[0]
    area = 0.5 * abs(float(ax * by - ay * bx))
    longest = max(float(np.linalg.norm(corners[a] - corners[b])) for a in range(3) for b in range(a + 1, 3))
    places = np.concatenate([mesh.points, mesh.midside_points])   # Lagrange P1 / P2 dof entities
    test = _TERM_TEST[0] + _TERM_TEST[1] * corners[:, 0] + _TERM_TEST[2] * corners[:, 1]
    permeability = np.full(1, _TERM_MU_R)
    along = np.asarray(_TERM_VELOCITY) / float(np.linalg.norm(_TERM_VELOCITY))
    checks = SubChecks()
    for order in (1, 2):
        for kind in ('translation', 'rotation', 'axial'):
            axisymmetric = kind == 'axial'
            dofs = lagrange_dofs(mesh, order)
            blocks = curl_quadrature(dofs, axisymmetric)
            if len(blocks) != 1:
                raise RuntimeError(f'motion terms self-test: one element gave {len(blocks)} curl blocks')
            block = blocks[0]
            positions = places[dofs.global_ids][block.element_dofs[0]]   # (n, 2) local dof points
            region = _term_region(kind)
            fastest = _term_speeds(kind, corners)
            peclet = _TERM_PECLET[kind]
            sigma = 2.0 * peclet / (MU0 * _TERM_MU_R * fastest * longest)
            reluctivity = _upwind_reference(peclet) * sigma * fastest * longest / 2.0
            weight = corners[:, 0] if axisymmetric else np.ones(3)   # ring weight r per radian
            fields = [('field', _TERM_AXIAL if axisymmetric else _TERM_FIELD)]
            if kind == 'translation':
                fields.append(('along_v', tuple(0.6 * along)))
            for label, field in fields:
                if axisymmetric:
                    values = field[1] * positions[:, 0] / 2.0 - field[0] * positions[:, 1]
                else:
                    values = field[0] * positions[:, 1] - field[1] * positions[:, 0]
                name = f'order{order}_{kind}_{label}'
                upwind = streamline_block(mesh, block, region, permeability, np.full(1, sigma))[0]
                energy = float(values @ upwind @ values)
                if label == 'along_v':   # no reluctivity along v: zero against a field of the same size across v
                    across = (-field[1], field[0])
                    emf = _term_emf(kind, corners, across)
                    scale = reluctivity / fastest ** 2 * _linear_product(area, emf, emf * weight)
                    checks.add_error(name, abs(energy) / scale, _TERM_TOLERANCE, value=energy)
                    continue
                emf_basis = motional_emf(block, region, axisymmetric)
                emf_points = emf_basis[0] @ values
                expected_points = _term_emf(kind, block.points[0], field)
                checks.add_error(f'{name}_emf', float(np.abs(emf_points - expected_points).max()
                                                       / np.abs(expected_points).max()), _TERM_TOLERANCE)
                coupling = motion_block(block, np.full(1, sigma), emf_basis)[0]
                tests = _TERM_TEST[0] + _TERM_TEST[1] * positions[:, 0] + _TERM_TEST[2] * positions[:, 1]
                emf = _term_emf(kind, corners, field)   # linear (or constant) over the triangle
                checks.add_relative(f'{name}_coupling', float(tests @ coupling @ values),
                                    -sigma * _linear_product(area, test, emf * weight), _TERM_TOLERANCE)
                checks.add_relative(f'{name}_streamline', energy,
                                    reluctivity / fastest ** 2 * _linear_product(area, emf, emf * weight),
                                    _TERM_TOLERANCE)
                checks.add_error(f'{name}_symmetry', float(np.abs(upwind - upwind.T).max() / np.abs(upwind).max()),
                                 _TERM_TOLERANCE)
    return checks.result(peclet=_TERM_PECLET)


# ---- magnetic_moving_conductor_2d_invariance_refusal (function level, no run) ----
# 16 x 16 squares of 0.5 mm, each split along its rising diagonal; the bar spans 10 x 10 of them (x, y in 1.5 - 6.5
# mm), so rotating it by the 0.7 rad test angle moves its corner edges ~0.8 mm (beyond the one-layer tolerance) off its
# sides, while the images stay inside the window; the strip spans the full width (y in 3 - 5 mm)
_INV_SIZE, _INV_CELLS = 8e-3, 16       # m, squares per side
_INV_BAR = (1.5e-3, 6.5e-3)            # m: the bar's x and y range (square edges)
_INV_STRIP = (3e-3, 5e-3)              # m: the strip's y range
_INV_CENTRE = (4e-3, 4e-3)             # m: the bar's centre (the rotation centre)


def _grid_mesh(size, cells):
    """Square size x size window of cells x cells squares, each split along its rising diagonal."""
    from ...fem.mesh import build_triangle_mesh
    edges = np.linspace(0.0, size, cells + 1)
    points = np.column_stack([np.repeat(edges, cells + 1), np.tile(edges, cells + 1)])
    i, j = (index.ravel() for index in np.meshgrid(np.arange(cells), np.arange(cells), indexing='ij'))
    a, b = i * (cells + 1) + j, (i + 1) * (cells + 1) + j
    triangles = np.concatenate([np.column_stack([a, b, b + 1]), np.column_stack([a, b + 1, a + 1])])
    return build_triangle_mesh(points, triangles, window=(0.0, 0.0, size, size))


def _check_invariance(_results):
    """refuse_variant_region (with touched_sides): a square bar rotating about its centre is refused (its corners
    sweep out of it), and so is an in-plane anisotropic mu_dc of a rotating region; a strip through the window
    translating along itself passes (it touches x_lo / x_hi), translating across it is refused. refuse_mirror_misfit
    on a model mirror plane y_lo: a rotation is refused, a translation along the plane passes, across it is refused."""
    from types import SimpleNamespace
    from ...fem.sampling import PointLocator
    from .motion2d import moving_conductor_2d, refuse_mirror_misfit, refuse_variant_region, touched_sides
    mesh = _grid_mesh(_INV_SIZE, _INV_CELLS)
    domain = SimpleNamespace(mesh=mesh, point_locator=lambda: PointLocator(mesh))   # the members the check reads
    centroids = mesh.centroids()
    low, high = _INV_BAR
    bar = ((centroids > low) & (centroids < high)).all(axis=1)
    strip = (centroids[:, 1] > _INV_STRIP[0]) & (centroids[:, 1] < _INV_STRIP[1])
    label = 'invariance self-test'

    def region(mask, motion, velocity=(0.0, 0.0)):
        return moving_conductor_2d('conductor', mask, motion, velocity, _INV_CENTRE, 100.0, 1.0, label, False)

    def refusal(mask, motion, velocity=(0.0, 0.0), anisotropy=1.0):
        elements = np.flatnonzero(mask)
        permeability = np.column_stack([np.ones(elements.size), np.full(elements.size, anisotropy)])
        try:
            refuse_variant_region(domain, region(mask, motion, velocity), elements, touched_sides(mesh, mask),
                                  permeability, label)
        except ValueError as exc:
            return str(exc)
        return None

    def misfit(motion, velocity=(0.0, 0.0)):
        try:
            refuse_mirror_misfit(region(bar, motion, velocity), {'y_lo'}, label)
        except ValueError as exc:
            return str(exc)
        return None

    checks = SubChecks()
    message = refusal(bar, 'rotation')
    checks.add('rotating_square_bar_refused', message is not None and 'not invariant under its rotation' in message,
               message)
    message = refusal(bar, 'rotation', anisotropy=2.0)
    checks.add('rotating_anisotropic_mu_refused', message is not None and 'mu_dc_xx and mu_dc_yy differ' in message,
               message)
    touched = touched_sides(mesh, strip)
    checks.add('strip_touches_x_sides', touched == frozenset({'x_lo', 'x_hi'}), sorted(touched))
    message = refusal(strip, 'translation', (1.0, 0.0))
    checks.add('translation_along_strip_passes', message is None, message)
    message = refusal(strip, 'translation', (0.0, 1.0))
    checks.add('translation_across_strip_refused',
               message is not None and 'not invariant under its translation' in message, message)
    message = misfit('rotation')
    checks.add('rotation_on_mirror_plane_refused', message is not None and 'turns the other way' in message, message)
    message = misfit('translation', (1.0, 0.0))
    checks.add('translation_along_mirror_plane_passes', message is None, message)
    message = misfit('translation', (0.3, 1.0))
    checks.add('translation_across_mirror_plane_refused',
               message is not None and 'velocity parallel to the plane' in message, message)
    return checks.result(bar_elements=int(bar.sum()), strip_elements=int(strip.sum()),
                         mesh_elements=int(mesh.n_elements))


MOTION2D_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_transient_moving_belt_reynolds',
        label='Magnetic fields transient: conducting belt running through an applied field (moving conductor)',
        description=(f'A {_BELT_SIGMA:g} S/m belt filling a {_BELT_SIZE[0] * 1e3:g} x {_BELT_SIZE[1] * 1e3:g} mm 1D '
                     f'slice (triangles of {_BELT_ELEMENT * 1e3:g} mm, thickness {_BELT_THICKNESS:g} m) runs at '
                     f'{_BELT_SPEED:g} m/s along x (moving_conductor translation, Eulerian) from the insulated x_lo '
                     f'towards x_hi, where H_y = {_BELT_FIELD:g} A/m is applied from t = 0+; perfect magnetic '
                     f'conductor y faces (not mirror planes). {_BELT_STEPS} backward-Euler steps of {_BELT_STEP:g} s '
                     'reach the steady state B_y = mu0 H0 exp(Rm (x - W) / W), Rm = mu0 sigma v W = 1.0. The belt '
                     f'loss against the closed form v (mu0 H0)^2 (1 - exp(-2 Rm)) / (2 mu0) x height x thickness '
                     f'({_BELT_LOSS_TOLERANCE:g}: P1), power = -loss and eddy_loss = belt loss (steady state, '
                     f'{_BELT_STEADY_TOLERANCE:g}), v force_x = power = mechanical_power '
                     f'({_BELT_IDENTITY_TOLERANCE:g}), |energy_balance_error| / eddy_energy '
                     f'({_BELT_BALANCE_TOLERANCE:g}).'),
        specs=_belt_specs, check=_check_belt),
    SelfTestCase(
        name='magnetic_moving_conductor_2d_terms',
        label='2D moving conductors: motional EMF, coupling and streamline blocks against closed forms (no run)',
        description=('Function level (compute-light, no run): on one skewed triangle, Lagrange P1 and P2, mu_r '
                     f'{_TERM_MU_R:g}, a planar translation at Pe {_TERM_PECLET["translation"]:g}, a planar rotation '
                     f'at Pe {_TERM_PECLET["rotation"]:g} and an axisymmetric axial translation at Pe '
                     f'{_TERM_PECLET["axial"]:g}, with the exact interpolant a of a uniform B (axisymmetric: A_phi = '
                     'B_z r / 2 - B_r z): motion2d.motional_emf at the rule points against (v x B) . e_out by hand '
                     '(planar v_x B_y - v_y B_x, axisymmetric v_z B_r), g . C a of motion_block against -sigma int g e '
                     'dV (g linear, r-weighted axisymmetric), a . K a of streamline_block against nu_a / |v|_max^2 int '
                     '(v x B)^2 dV, nu_a = xi(Pe) sigma |v|_max h / 2, zero for B along the translation, K symmetric '
                     f'({_TERM_TOLERANCE:g}: exact rules).'),
        specs=lambda: {}, check=_check_terms),
    SelfTestCase(
        name='magnetic_moving_conductor_2d_invariance_refusal',
        label='2D moving conductors: invariance and mirror-plane refusals (no run)',
        description=('Function level (compute-light, no run): motion2d.refuse_variant_region on a 16 x 16 grid of '
                     '0.5 mm squares (two triangles each): a 5 x 5 mm square bar rotating about its centre is refused '
                     '(its corners sweep about 0.8 mm out of it, beyond the one-layer tolerance), so is an in-plane '
                     'anisotropic mu_dc of a rotating region; a 2 mm strip through the window (touching x_lo / x_hi) '
                     'translating along itself passes, across itself is refused. refuse_mirror_misfit on a mirror '
                     'plane y_lo: a rotation is refused, a translation along the plane passes, across it is refused.'),
        specs=lambda: {}, check=_check_invariance),
)
