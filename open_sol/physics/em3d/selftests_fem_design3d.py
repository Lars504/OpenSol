"""Self-tests of the tetrahedral inverse design (fem_design3d.DesignSystems3D, fem_adjoint3d; CPU, specs() empty,
check({}) on a structured Kuhn mesh of a PEC rectangular waveguide with two wave ports and a lossy design block in its
middle): the refreshed mass against a fresh assembly, the adjoint dJ/d eps against central differences for port
power (transmission, reflection) and field intensity objectives, the element conic filter / projection chain rule,
gradient-ascent steps that raise J, two kept wavelengths, and the refusals (a design element on a port face, a PEC
design element)."""
import math

import numpy as np

from ...core.constants import C0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, max_relative_error

_A = 0.02                       # broad side [m] (along y)
_B = 0.01                       # narrow side [m] (along z)
_LENGTH = 0.03                  # guide length [m] (along x)
_CELLS = (8, 4, 2)              # Kuhn cells along x, y, z (384 tetrahedra)
_ORDER = 2
_K0 = 1.5 * math.pi / _A        # TE10 only
_DESIGN_X = (0.0075, 0.0225)    # design block: elements with centroid x inside (two cells clear of each port face)
_EPS_RANGE = (1.5, 3.0)         # random real part of the design eps
_EPS_LOSS = -0.1j               # imaginary part of the design eps (a complex refresh on the real vacuum mass)
_STEP = 1e-4                    # central-difference step of eps along the unit-max direction
_GRADIENT_TOLERANCE = 1e-5      # |FD - adjoint| / max(|FD|, |adjoint|): O(step^2) truncation, the 1e-12 solve floor
_REFRESH_TOLERANCE = 1e-12      # refreshed mass vs a fresh assembly (relative to max |M|)
_CHAIN_STEP = 1e-6              # central-difference step of rho for the DesignMap chain rule
_CHAIN_TOLERANCE = 1e-6
_FILTER_RADIUS = 0.006          # conic filter radius [m] (~1.6 cells)
_BETA, _ETA = 4.0, 0.5          # tanh projection of the chain-rule and ascent checks
_ASCENT_STEPS = 4
_ASCENT_SIZE = 0.02             # max density change per step
_POINT = (0.027, 0.5 * _A, 0.5 * _B)   # field-intensity point between the design block and port 2
_SEED = 11


# ---- builders ----
def _model(design_x=_DESIGN_X, pec_design=False):
    """(fem, systems, eps (m, 3) complex128 live material array, design elements) of the guide: x faces pmc with
    wave ports 'port1' (x_lo) / 'port2' (x_hi), y / z faces pec, vacuum outside the design block."""
    from ...fem.mesh3d import structured_box_mesh
    from .boundaries3d import BoundaryConfig3D
    from .fem3d import FEMPhysics3D
    from .fem_design3d import DesignSystems3D
    from .fem_ports3d import WavePort3D
    mesh = structured_box_mesh(np.linspace(0.0, _LENGTH, _CELLS[0] + 1), np.linspace(0.0, _A, _CELLS[1] + 1),
                               np.linspace(0.0, _B, _CELLS[2] + 1))
    count = mesh.n_elements
    centres = mesh.centroids()
    design = np.flatnonzero((centres[:, 0] > design_x[0]) & (centres[:, 0] < design_x[1]))
    eps = np.ones((count, 3), dtype=np.complex128)
    inverse_mu = np.ones(count, dtype=np.complex128)
    pec = np.zeros(count, dtype=bool)
    if pec_design:
        pec[design[:1]] = True

    def materials(omega):
        return eps, inverse_mu, pec

    walls = {'x_lo': 'pmc', 'x_hi': 'pmc', 'y_lo': 'pec', 'y_hi': 'pec', 'z_lo': 'pec', 'z_hi': 'pec'}
    fem = FEMPhysics3D(mesh, BoundaryConfig3D(walls), materials=materials, element_order=_ORDER)
    fem.add_boundary_term(WavePort3D('port1', 'x_lo'))
    fem.add_boundary_term(WavePort3D('port2', 'x_hi'))
    systems = DesignSystems3D(fem, design)
    fem.design_systems = systems
    return fem, systems, eps, design


def _set_design(eps, design, values):
    eps[design] = np.asarray(values, dtype=np.complex128)[:, None]


def _objective_values(fem, objective_sets, omega):
    """{name: J = sum weight x value} of every objective set on one plain driven solve (no channel kept)."""
    solve = fem.solve_driven(omega)
    return {name: float(sum(item.weight * item.evaluate(fem, solve)[0] for item in objectives))
            for name, objectives in objective_sets.items()}


def _adjoint(fem, systems, objectives, omega):
    """(J, dJ/d eps per design element) of one driven solve with its channel kept."""
    from .fem_adjoint3d import adjoint_gradient
    solve = fem.solve_driven(omega, keep_channel=True)
    try:
        return adjoint_gradient(fem, systems, solve, fem.driven_channel, objectives)
    finally:
        fem.release_channel()


def _objectives():
    from .fem_adjoint3d import FieldIntensityObjective3D, PortPowerObjective3D
    return {
        'transmission': [PortPowerObjective3D('t', 'port2', drive='port1')],
        'reflection': [PortPowerObjective3D('r', 'port1', drive='port1')],
        'intensity': [FieldIntensityObjective3D('e', _POINT, drive='port1')],
        'intensity_y': [FieldIntensityObjective3D('ey', _POINT, component='y', drive='port2')],
        'weighted': [PortPowerObjective3D('t', 'port2', drive='port1', weight=2.0),
                     PortPowerObjective3D('r', 'port1', drive='port1', weight=-0.5),
                     FieldIntensityObjective3D('e', _POINT, drive='port2', weight=1e-3)],
    }


# ---- checks ----
def _check_gradient(_):
    """Refreshed mass vs fresh assembly, then per objective set the adjoint dJ/d eps . d against the central
    difference along two random directions (and the gradient being nonzero). The directions are shared: each +-
    solve evaluates every objective set (4 difference solves, not 4 per set)."""
    checks = SubChecks()
    add = checks.add_bound
    fem, systems, eps, design = _model()
    omega = _K0 * C0
    rng = np.random.default_rng(_SEED)
    base = rng.uniform(*_EPS_RANGE, design.size) + _EPS_LOSS
    _set_design(eps, design, base)
    systems.system(omega)
    _set_design(eps, design, base + 0.3)
    refreshed = systems.system(omega).mass
    fresh = fem.assemble_driven(omega).mass
    add('refresh_matches_assembly', max_relative_error((refreshed - fresh).toarray(), 0.0,
                                                       scale=np.max(np.abs(fresh.data))), _REFRESH_TOLERANCE)
    add('one_assembly', float(systems.counters['design_assemblies']), 1.0)
    add('refreshed', float(systems.counters['design_refreshes']), 1.0, at_least=True)
    objective_sets = _objectives()
    _set_design(eps, design, base)
    adjoint = {name: _adjoint(fem, systems, objectives, omega) for name, objectives in objective_sets.items()}
    worst = dict.fromkeys(objective_sets, 0.0)
    for _ in range(2):
        direction = rng.standard_normal(design.size)
        direction /= np.max(np.abs(direction))
        _set_design(eps, design, base + _STEP * direction)
        plus = _objective_values(fem, objective_sets, omega)
        _set_design(eps, design, base - _STEP * direction)
        minus = _objective_values(fem, objective_sets, omega)
        for name, (_, gradient) in adjoint.items():
            finite = (plus[name] - minus[name]) / (2.0 * _STEP)
            analytic = float(gradient @ direction)
            worst[name] = max(worst[name], abs(finite - analytic) / max(abs(finite), abs(analytic), 1e-300))
    details = {}
    for name, (value, gradient) in adjoint.items():
        add(f'{name}_gradient_nonzero', float(np.max(np.abs(gradient))), 1e-300, at_least=True)
        add(f'{name}_adjoint_vs_fd', worst[name], _GRADIENT_TOLERANCE)
        details[name] = {'objective': value, 'relative_error': worst[name]}
    add('assemblies_after_fd', float(systems.counters['design_assemblies']), 1.0)
    return checks.result(objectives=details)


def _check_chain_and_ascent(_):
    """DesignMap.from_points chain rule (filter + projection) against central differences of a linear functional,
    then gradient-ascent steps on the densities that raise the reflected power, and two kept wavelengths."""
    from ...core.design_density import DesignMap
    checks = SubChecks()
    add = checks.add_bound
    fem, systems, eps, design = _model()
    centres, volumes = fem.mesh.centroids()[design], fem.mesh.volumes()[design]
    design_map = DesignMap.from_points(centres, volumes, 1.0, 4.0, _FILTER_RADIUS, _BETA, _ETA)
    add('filter_has_neighbours', float(design_map.filter_entries), float(2 * design.size), at_least=True)
    rng = np.random.default_rng(_SEED)
    density = rng.uniform(0.3, 0.7, design.size)
    weights = rng.standard_normal(design.size)
    chain = design_map.density_gradient(density, weights)
    finite = np.empty(design.size)
    for index in range(design.size):
        step = np.zeros(design.size)
        step[index] = _CHAIN_STEP
        finite[index] = (weights @ design_map.permittivity(density + step)
                         - weights @ design_map.permittivity(density - step)) / (2.0 * _CHAIN_STEP)
    add('chain_rule', max_relative_error(chain, finite), _CHAIN_TOLERANCE)
    # ascent on |S11|^2 (the matched empty guide reflects little)
    from .fem_adjoint3d import PortPowerObjective3D
    objectives = [PortPowerObjective3D('r', 'port1', drive='port1')]
    omega = _K0 * C0
    density = np.full(design.size, 0.5)
    history = []
    for _ in range(_ASCENT_STEPS + 1):
        _set_design(eps, design, design_map.permittivity(density))
        value, gradient = _adjoint(fem, systems, objectives, omega)
        history.append(value)
        density_gradient = design_map.density_gradient(density, gradient)
        density = np.clip(density + _ASCENT_SIZE * density_gradient / np.max(np.abs(density_gradient)), 0.0, 1.0)
    add('ascent_raises_objective', float(history[-1] - history[0]), 0.0, at_least=True)
    add('ascent_monotone', float(sum(later < earlier for earlier, later in zip(history, history[1:]))), 0.0)
    add('ascent_single_assembly', float(systems.counters['design_assemblies']), 1.0)
    # two kept wavelengths: alternating solves re-assemble each once, then refresh
    systems.capacity = 2
    omegas = (omega, 1.1 * omega)
    for step in range(4):
        _set_design(eps, design, design_map.permittivity(np.full(design.size, 0.2 + 0.1 * step)))
        fem.solve_driven(omegas[step % 2])
    add('two_wavelength_assemblies', float(systems.counters['design_assemblies']), 2.0)
    return checks.result(history=history)


def _check_refusals(_):
    """A design element with a face on a wave port and a PEC design element are refused."""
    checks = SubChecks()
    fem, systems, _, _ = _model(design_x=(0.0, 0.01))
    from .fem_adjoint3d import PortPowerObjective3D
    objectives = [PortPowerObjective3D('t', 'port2', drive='port1')]
    checks.add_raises('design_on_port_face', lambda: _adjoint(fem, systems, objectives, _K0 * C0))
    pec_fem, _, _, _ = _model(pec_design=True)
    checks.add_raises('pec_design_element', lambda: pec_fem.solve_driven(_K0 * C0))
    return checks.result()


FEM_DESIGN_3D_CASES = (
    SelfTestCase(
        name='em3d_fem_design_gradient',
        label='em3d FEM: adjoint design gradient vs finite differences',
        description='CPU: FEMPhysics3D (quadratic Nedelec, 8 x 4 x 2 Kuhn cells) of a 30 mm PEC guide (20 x 10 mm) '
                    'with wave ports on x_lo / x_hi at k0 = 1.5 pi / a and a design block (x 7.5-22.5 mm, eps 1.5-3 '
                    "random - 0.1j): the design elements' refreshed mass = a fresh assembly (1e-12), one assembly for "
                    'every solve; dJ/d eps (fem_adjoint3d, one adjoint solve on the forward factor) . d vs central '
                    'differences (step 1e-4) along two random directions shared by every objective, relative 1e-5, for |b2|^2, |b1|^2 (the '
                    'incident-wave offset), |E|^2 and |Ey|^2 at a point and a weighted sum. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_gradient,
        max_wall_time=180.0),
    SelfTestCase(
        name='em3d_fem_design_ascent',
        label='em3d FEM: element filter chain rule and design ascent',
        description='CPU: the design guide of em3d_fem_design_gradient: DesignMap.from_points (conic filter radius 6 '
                    'mm over the element centroids, tanh projection beta 4) chain rule vs central differences (1e-6); '
                    'four gradient-ascent steps (max density change 0.02) on the densities raise |S11|^2 monotonically '
                    'on one assembly (refreshes only); two kept design wavelengths assemble twice over four '
                    'alternating solves. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_chain_and_ascent,
        max_wall_time=180.0),
    SelfTestCase(
        name='em3d_fem_design_refusals',
        label='em3d FEM: design refusals',
        description='CPU: a design block with elements on a wave-port face (the adjoint gradient refuses it: the port '
                    'modes are held fixed) and a PEC design element (the design systems refuse it). error = number of '
                    'failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_refusals,
        max_wall_time=60.0),
)
