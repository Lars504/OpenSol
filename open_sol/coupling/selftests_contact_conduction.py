"""Self-tests of conduction through a 3D contact (solid_heat_contact, solid_currents_contact: definitions_contact_
conduction.py, physics/mechanics/contact_conduction.py, fem/surface_links.py): two pressed blocks with non-matching
meshes against the 1D series resistance, the operator term itself, open and unsolved contacts, refusals (hand-built
meshes, no model run), and two small models through the builder. All CPU, a few hundred elements."""
import numpy as np

from ..model.schema import GLOBAL_DERIVED_OPERATION, STATIONARY_STUDY, SelfTestCase
from ..model.selftest_helpers import SubChecks, cpu_defaults, float32_value, no_runs
from ..model.spec import CouplingSpec, DerivedValueSpec, FeatureSpec, GeometrySpec, MaterialSpec, PhysicsSpec, StudySpec
from ..physics.mechanics.selftests_contact3d import _YOUNGS, _block_mesh, _faces_at, _solid
from ..physics.mechanics.selftests_nonlinear_solid3d import _spec

# = contact_conduction / definitions names (not imported)
HEAT_CONTACT, CURRENTS_CONTACT = 'solid_heat_contact', 'solid_currents_contact'
_JOULE, _THERMAL_STRAIN = 'currents_heat_joule', 'heat_solid_thermal_strain'
_SOLID, _HEAT, _CURRENTS = 'structure', 'heat', 'currents'

# ---- contact_conduction_blocks (no model run): the two unit cubes of nonlinear_solid_3d_contact_pair_patch (2 x 2 x 1
# and 3 x 3 x 1 cells, 0.05 apart with that contact_offset), pressed by d: p = E d / 2 everywhere. Conductivities 2 / 4
# below / above, u = 400 on top, 300 at the bottom, insulated sides: 1D flow in series, flow = 100 / (1 / 2 + 1 / 4 +
# 1 / h(p)) and u linear in each cube (in the P1 space), exact up to the pressure (patch tolerance 1e-6) and the solves.
# Checked: flow, what enters at the top, u on both contact faces (uniform although the meshes do not match), for the
# currents the loss of the contact and the integral of q_joule = drop x current; between two runs with p doubled the
# contact resistance falls by 2^-m. The solid's order, the target's order and d differ between the runs.
_CLEARANCE = 0.05
_LOWER, _UPPER = 2.0, 4.0
_HOT, _COLD = 400.0, 300.0
_LAWS = {_HEAT: (4.0, 1e6, 0.95), _CURRENTS: (3.0, 1e6, 0.5)}   # h_ref, p_ref, m: 1 / h beside 1 / 2 and 1 / 4
_RUNS = (('linear', 1, 1e-3), ('linear', 2, 2e-3), ('quadratic', 2, 1e-3))   # solid, target order, d
_TOLERANCE = 1e-5
_ARRAYS = {_HEAT: ('k_xx', 'k_yy', 'k_zz'), _CURRENTS: ('sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz')}
_LINK = 'contact link'


def _blocks():
    return _block_mesh(((0.0, 1.0, 2), (0.0, 1.0, 2), (0.0, 1.0, 1)),
                       ((0.0, 1.0, 3), (0.0, 1.0, 3), (1.0 + _CLEARANCE, 2.0 + _CLEARANCE, 1)))


def _pressed(mesh, push, discretization='linear', offset=_CLEARANCE):
    """(solid, contact pair) of two blocks held as in the patch test, the top moved down by push; not solved."""
    solid = _solid(mesh, 0.25, discretization=discretization)
    for axis, name in enumerate(('u_x', 'u_y', 'u_z')):
        solid.hold_faces(_faces_at(mesh, axis, 0.0), **{name: 0.0})
    solid.hold_faces(_faces_at(mesh, 2, 2.0 + _CLEARANCE), u_z=-push)
    slave, master = (_plane_faces(mesh, height) for height in (1.0 + _CLEARANCE, 1.0))
    return solid, solid.add_contact_pair('pair', slave, master, 100.0, 'augmented_lagrangian', contact_offset=offset)


def _plane_faces(mesh, height) -> np.ndarray:
    """Every mesh face in the plane z = height (outer or between elements)."""
    return np.flatnonzero((np.abs(mesh.points[mesh.faces.astype(np.int64)][..., 2] - height) <= 1e-9).all(axis=1))


def _target(kind, solid, order, hold_top=True):
    """Heat / currents solver on the solid's domain, held at the bottom (and top), announcing the contact link."""
    from ..core.fv_diffusion import BCSide
    from ..physics.heat.solver_fem3d import FEMHeatPhysics3D
    from ..physics.potential.solver_fem3d import FEMPotentialPhysics3D
    domain, mesh = solid.domain, solid.domain.mesh
    target = (FEMHeatPhysics3D(domain, order=order) if kind == _HEAT
              else FEMPotentialPhysics3D(domain, 'currents', order=order))
    lower = mesh.centroids()[:, 2] < 1.0
    for name in _ARRAYS[kind]:
        domain.materials.assign(name, None, np.where(lower, _LOWER, _UPPER))
    target.add_surface_condition(_faces_at(mesh, 2, 0.0), BCSide('dirichlet', value=_COLD))
    if hold_top:
        target.add_surface_condition(_faces_at(mesh, 2, 2.0 + _CLEARANCE), BCSide('dirichlet', value=_HOT))
    target.system.set_link(_LINK, None)
    target.finalize()
    return target


def _transfer(kind, solid, contact, target, *law) -> None:
    from ..physics.mechanics.contact_conduction import ContactConductanceLaw, ContactConduction
    ContactConduction(_LINK, _SOLID, kind, contact, ContactConductanceLaw(*(law or _LAWS[kind])),
                      _ARRAYS[kind]).apply_now({_SOLID: solid, kind: target})


def _check_series(checks, label, target, conductance) -> float:
    """The series flow against link totals, top reaction and the two contact faces; returns the contact resistance."""
    system, mesh = target.system, target.domain.mesh
    expected = (_HOT - _COLD) / (1.0 / _LOWER + 1.0 / _UPPER + 1.0 / conductance)
    flow, loss, _ = system.link_totals()
    values = system.values + target.reference_value
    above, below = (values[system.full.face_dofs(_plane_faces(mesh, height))] for height in (1.0 + _CLEARANCE, 1.0))
    checks.add_relative(f'{label}: flow', flow, expected, _TOLERANCE)
    checks.add_relative(f'{label}: inflow at the top',
                        system.reaction(system.full.face_dofs(_faces_at(mesh, 2, 2.0 + _CLEARANCE))), expected,
                        _TOLERANCE)
    checks.add_error(f'{label}: slave face', np.abs(above - (_HOT - expected / _UPPER)).max() / (_HOT - _COLD),
                     _TOLERANCE)
    checks.add_error(f'{label}: master face', np.abs(below - (_COLD + expected / _LOWER)).max() / (_HOT - _COLD),
                     _TOLERANCE)
    checks.add_relative(f'{label}: contact loss', loss, expected ** 2 / conductance, _TOLERANCE)
    return (above.mean() - below.mean()) / flow


def _check_blocks(results_by_name):
    checks = SubChecks()
    mesh = _blocks()
    resistances = {kind: [] for kind in _LAWS}
    for discretization, order, push in _RUNS:
        solid, contact = _pressed(mesh, push, discretization)
        solid.finalize()
        solid.step()
        pressure = 0.5 * _YOUNGS * push
        for kind, (reference, reference_pressure, exponent) in _LAWS.items():
            label = f'{kind}, solid {discretization}, order {order}, push {push:g}'
            target = _target(kind, solid, order)
            if order == 1:
                checks.add_raises(f'{label}: a solve before the contact state is refused', target.step, RuntimeError)
            _transfer(kind, solid, contact, target)
            target.step()
            resistances[kind].append(_check_series(checks, label, target,
                                                   reference * (pressure / reference_pressure) ** exponent))
            if kind == _CURRENTS:
                heat = float(np.asarray(target.fields['q_joule'], dtype=np.float64)
                             @ target.system.element_integrals()['measure'])
                checks.add_relative(f'{label}: q_joule', heat, (_HOT - _COLD) * target.system.link_totals()[0],
                                    _TOLERANCE)
    for kind, (_, _, exponent) in _LAWS.items():
        checks.add_relative(f'{kind}: resistance at twice the pressure', resistances[kind][1] / resistances[kind][0],
                            2.0 ** -exponent, _TOLERANCE)
    return checks.result()


# ---- contact_conduction_states (no model run), same cubes: (a) the operator term with random conductances (every third
# point 0) and values, P1 and P2: symmetric, row sums 0, positive semidefinite, u^T K u = the loss, the net flow out of
# the slave side = the flow (nothing lost for any pressure field), and the stored pattern of a fully conducting one;
# (b) the unsolved solid, drawn 0.02 apart beyond the contact offset: no flow, or a gas in the gap alone, k / (0.02 +
# g_0) in series with the cubes; an open contact leaves a body without a fixed value: refused; (c) one box with a thin
# layer as clearance: refused where the layer conducts or one body does not, accepted otherwise.
_GAP = 0.02
_GAS = (0.1, 0.01)   # k_gap, g_0: h = 10 / 3
_TERM_TOLERANCE = 1e-12


def _check_term(checks, mesh, points) -> None:
    from ..fem.dofs3d import lagrange_dofs_3d
    from ..fem.surface_links import SurfaceLink
    rng = np.random.default_rng(20261223)
    sides = [tuple(points[f'{side}_{part}'] for part in ('face', 'element', 'nodes', 'coordinates'))
             for side in ('slave', 'master')]
    conductance = rng.uniform(0.5, 2.0, points['weight'].size)
    conductance[::3] = 0.0
    for order in (1, 2):
        full = lagrange_dofs_3d(mesh, order)
        link = SurfaceLink(full, *sides, points['weight'], conductance)
        stored = link.matrix(full.n_dofs)
        matrix, scale = stored.toarray(), abs(stored).max()
        values = rng.uniform(-1.0, 1.0, full.n_dofs)
        flow, loss, _ = link.totals(values)
        slave = full.face_dofs(np.unique(points['slave_face']))
        label = f'P{order} term'
        checks.add_error(f'{label}: symmetry', np.abs(matrix - matrix.T).max() / scale, _TERM_TOLERANCE)
        checks.add_error(f'{label}: row sums', np.abs(matrix.sum(axis=1)).max() / scale, _TERM_TOLERANCE)
        checks.add_bound(f'{label}: smallest eigenvalue', np.linalg.eigvalsh(matrix).min() / scale, -_TERM_TOLERANCE,
                         at_least=True)
        checks.add_relative(f'{label}: loss', values @ matrix @ values, loss, 1e-10)
        checks.add_error(f'{label}: flow out of the slave side', abs((matrix @ values)[slave].sum() - flow)
                         / np.abs(matrix @ values).sum(), _TERM_TOLERANCE)
        closed = SurfaceLink(full, *sides, points['weight'], np.ones_like(conductance)).matrix(full.n_dofs)
        checks.add(f'{label}: pattern of a closed contact', np.array_equal(closed.indices, stored.indices)
                   and np.array_equal(closed.indptr, stored.indptr))


def _check_states(results_by_name):
    from ..fem.mesh3d import structured_box_mesh
    checks = SubChecks()
    mesh = _blocks()
    solid, contact = _pressed(mesh, 1e-3, offset=_CLEARANCE - _GAP)
    solid.finalize()
    _check_term(checks, mesh, contact.drawn_points())
    law = _LAWS[_HEAT]
    heat = _target(_HEAT, solid, 1)
    _transfer(_HEAT, solid, contact, heat)
    heat.step()
    checks.add_error('open contact: flow', abs(heat.system.link_totals()[0]), 0.0)
    checks.add_error('open contact: the upper body keeps its temperature', np.abs(
        heat.system.values[heat.system.full.face_dofs(_plane_faces(mesh, 1.0 + _CLEARANCE))] + heat.reference_value
        - _HOT).max() / (_HOT - _COLD), 1e-9)
    _transfer(_HEAT, solid, contact, heat, *law, *_GAS)
    heat.step()
    _check_series(checks, 'gas in the open gap', heat, _GAS[0] / (_GAP + _GAS[1]))
    loose = _target(_HEAT, solid, 1, hold_top=False)
    _transfer(_HEAT, solid, contact, loose)
    checks.add_raises('open contact: a body without a fixed temperature is refused', loose.step)

    levels = np.array([0.0, 1.0, 1.0 + _CLEARANCE, 2.0 + _CLEARANCE])
    layered = structured_box_mesh(np.array([0.0, 1.0]), np.array([0.0, 1.0]), levels)
    height = layered.centroids()[:, 2]
    clearance = (height > levels[1]) & (height < levels[2])
    solid, contact = _pressed(layered, 1e-3)
    materials = solid.domain.materials
    materials.assign('youngs_modulus', clearance, 0.0)
    solid.finalize()
    heat = _target(_HEAT, solid, 1)
    checks.add_raises('conducting clearance refused', lambda: _transfer(_HEAT, solid, contact, heat))
    for name in _ARRAYS[_HEAT]:
        materials.assign(name, clearance, 0.0)
    _transfer(_HEAT, solid, contact, heat)
    checks.add('void clearance accepted', not heat.system.awaits_links)
    for name in _ARRAYS[_HEAT]:
        materials.assign(name, height > levels[2], 0.0)
    checks.add_raises('a body that does not conduct refused', lambda: _transfer(_HEAT, solid, contact, heat))
    return checks.result()


# ---- contact_conduction_model: the two boxes 1 x 1 x 0.5 mm with one void cell layer of nonlinear_solid_3d_contact_
# pair_model through the builder, linear elements.
# - 'one_way': solid -> currents and heat, currents -> heat (Joule). Pushed 1 um: p = E 1 um / 1 mm. Current V A /
#   (2 H / sigma + 1 / G(p)) and its contact loss; heat flow through the contact dT A / (2 H / k + 1 / h(p)): the Joule
#   heat is the same in both boxes, so it sends nothing through the contact.
# - 'two_way': every side face on rollers (no lateral strain), k 400 below / 100 above, thermal expansion back into the
#   solid: p = M push / (2 H) + (3 lambda + 2 mu) alpha mean(T - T0), M = lambda + 2 mu, mean(T) from the series flow
#   through h(p), solved here as a scalar fixed point. T varies between the tetrahedra of one cell layer, so p ripples
#   over the area; F_n still follows the mean T, the flow is off by the square of the ripple (a few percent, estimated
#   by hand): tolerance 1e-3.
_SIDE, _HEIGHT, _CELL, _PUSH = 1e-3, 0.5e-3, 0.25e-3, 1e-6
_HEAT_LAW = {'reference_conductance': 1e6, 'reference_pressure': 1e8, 'exponent': 0.95}
_CURRENT_LAW = {'reference_conductance': 2e10, 'reference_pressure': 1e8, 'exponent': 0.5}
_SIGMA, _VOLTAGE, _RISE, _T0 = 1e7, 0.05, 40.0, 293.15
_K = {'one_way': (400.0, 400.0), 'two_way': (400.0, 100.0)}   # lower, upper
_ELASTIC = {'one_way': (200e9, 0.25), 'two_way': (100e9, 0.25)}
_ALPHA = 1e-5
_MODEL_TOLERANCES = {'one_way': 1e-5, 'two_way': 1e-3}
_SCALARS = {'one_way': {'current': f'{_CURRENTS}_solid_contact_current', 'loss': f'{_CURRENTS}_solid_contact_loss',
                        'heat_flow': f'{_HEAT}_solid_contact_heat_flow'},
            'two_way': {'heat_flow': f'{_HEAT}_solid_contact_heat_flow'}}


def _model_spec(run):
    top = 2.0 * _HEIGHT + _CELL
    boxes = [GeometrySpec(name, 'box', {'x0': 0.0, 'y0': 0.0, 'z0': low, 'x1': _SIDE, 'y1': _SIDE,
                                        'z1': low + _HEIGHT})
             for name, low in (('lower', 0.0), ('upper', _HEIGHT + _CELL))]
    rollers = ['x_lo', 'y_lo', 'z_lo'] + (['x_hi', 'y_hi'] if run == 'two_way' else [])
    features = [FeatureSpec('rollers', 'roller', rollers),
                FeatureSpec('push', 'displacement', ['z_hi'], {'u_x': None, 'u_y': None, 'u_z': -_PUSH}),
                FeatureSpec('interface', 'contact_pair', ['upper'],
                            {'master': ['lower'], 'method': 'augmented_lagrangian', 'contact_offset': _CELL})]
    youngs, poisson = _ELASTIC[run]
    spec = _spec(f'conduction through a 3D contact ({run})', (_SIDE, _SIDE, top),
                 {'discretization': 'linear', 'tolerance': 1e-9, 'contact_tolerance': 1e-8}, features, {}, _CELL,
                 StudySpec(type=STATIONARY_STUDY, settings={'max_iterations': 40, 'tolerance': 1e-5}), geometry=boxes)
    extra = {'sigma_dc': _SIGMA} if run == 'one_way' else {'alpha': _ALPHA}
    spec.materials = [MaterialSpec(f'{name}_material', properties={
        'youngs_modulus': youngs, 'poisson_ratio': poisson, 'k': conductivity, **extra}, selection=[name])
        for name, conductivity in zip(('lower', 'upper'), _K[run])]
    if run == 'one_way':
        terminals = [FeatureSpec('drive', 'voltage', ['z_hi'], {'voltage': _VOLTAGE}),
                     FeatureSpec('ground', 'voltage', ['z_lo'], {'voltage': 0.0})]
        spec.physics.append(PhysicsSpec(_CURRENTS, 'electric_currents', settings={'discretization': 'linear'},
                                        features=terminals))
    spec.physics.append(PhysicsSpec(_HEAT, 'heat', settings={'T0': _T0, 'discretization': 'linear'}, features=[
        FeatureSpec('hot', 'temperature', ['z_hi'], {'temperature': _T0 + _RISE}),
        FeatureSpec('cold', 'temperature', ['z_lo'], {'temperature': _T0})]))
    spec.couplings = [CouplingSpec('heat_contact', HEAT_CONTACT, _SOLID, _HEAT,
                                   params={'contact': 'interface', **_HEAT_LAW})]
    spec.couplings += ([CouplingSpec('currents_contact', CURRENTS_CONTACT, _SOLID, _CURRENTS,
                                     params={'contact': 'interface', **_CURRENT_LAW}),
                        CouplingSpec('joule', _JOULE, _CURRENTS, _HEAT)] if run == 'one_way' else
                       [CouplingSpec('expansion', _THERMAL_STRAIN, _HEAT, _SOLID)])
    spec.solver_defaults = cpu_defaults()
    spec.derived_values = [DerivedValueSpec(name, expression, [], GLOBAL_DERIVED_OPERATION)
                           for name, expression in _SCALARS[run].items()]
    return spec


def _model_specs():
    return {run: _model_spec(run) for run in _K}


def _law_value(law, pressure) -> float:
    return law['reference_conductance'] * (pressure / law['reference_pressure']) ** law['exponent']


def _expected_model(run) -> dict:
    """Closed forms of the case comment; F_n = p A."""
    area = _SIDE ** 2
    youngs, poisson = (float32_value(value) for value in _ELASTIC[run])
    lower, upper = (_HEIGHT / float32_value(value) for value in _K[run])   # m^2 K / W

    def heat_flux(pressure):
        return _RISE / (lower + upper + 1.0 / _law_value(_HEAT_LAW, pressure))
    if run == 'one_way':
        pressure = youngs * _PUSH / (2.0 * _HEIGHT)
        conductance = _law_value(_CURRENT_LAW, pressure)
        density = _VOLTAGE / (2.0 * _HEIGHT / float32_value(_SIGMA) + 1.0 / conductance)
        return {'F_n': pressure * area, 'current': density * area, 'loss': density ** 2 / conductance * area,
                'heat_flow': heat_flux(pressure) * area}
    lame, shear = youngs * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson)), youngs / (2.0 * (1.0 + poisson))
    pressed = (lame + 2.0 * shear) * _PUSH / (2.0 * _HEIGHT)
    pressure = pressed
    for _ in range(200):
        flux = heat_flux(pressure)
        mean_rise = 0.5 * (0.5 * flux * lower + _RISE - 0.5 * flux * upper)
        pressure = pressed + (3.0 * lame + 2.0 * shear) * float32_value(_ALPHA) * mean_rise
    return {'F_n': pressure * area, 'heat_flow': heat_flux(pressure) * area}


def _check_model(results_by_name):
    checks = SubChecks()
    for run, results in results_by_name.items():
        measured = {name: float(value) for name, value in results.summary()['derived'].items()}
        measured['F_n'] = float(results.result(_SOLID, 'interface')['F_n'])
        for name, expected in _expected_model(run).items():
            checks.add_relative(f'{run}: {name}', measured[name], expected, _MODEL_TOLERANCES[run])
    return checks.result()


CONTACT_CONDUCTION_CASES = (
    SelfTestCase(
        name='contact_conduction_blocks',
        label='Heat and current through a 3D contact: two pressed blocks in series',
        description=('Two cubes with non-matching meshes pressed together by a uniform pressure, linear and quadratic '
                     'elements: heat flow and current through bulk and contact resistance in series, the temperature / '
                     f'potential on both contact faces, the Joule heat V I ({_TOLERANCE:g}), and the contact '
                     'resistance at twice the pressure, 2^-m of the first. error = number of failed sub-checks '
                     '(tolerance 0).'),
        specs=no_runs, check=_check_blocks),
    SelfTestCase(
        name='contact_conduction_states',
        label='Conduction through a 3D contact: conservation, open contacts and refusals',
        description=('The contact term with random conductances is symmetric, positive semidefinite and conserves the '
                     'flow exactly; an open contact insulates, gas in the gap conducts k / (gap + g_0); refused are a '
                     'body left without a fixed temperature, a conducting clearance and a body without conductivity. '
                     'error = number of failed sub-checks (tolerance 0).'),
        specs=no_runs, check=_check_states),
    SelfTestCase(
        name='contact_conduction_model',
        label='Heat and current through a 3D contact: coupled models of two boxes',
        description=('Two boxes pressed together through the builder: current, contact loss and heat flow with Joule '
                     f'heating ({_MODEL_TOLERANCES["one_way"]:g}), and heat flow and force with the thermal expansion '
                     f'acting back on the pressure ({_MODEL_TOLERANCES["two_way"]:g}). error = number of failed '
                     'sub-checks (tolerance 0).'),
        specs=_model_specs, check=_check_model),
)
