"""Pockels coupling in 3D: the index transform with a full tensor against hand-evaluated formulas, the validation and
array rules, and em_eme_3d guides between electrodes against guides whose index is set by hand."""
import math

import numpy as np

from ..model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ..model.selftest_helpers import SubChecks, cpu_defaults, max_relative_error, no_runs, with_exact_cg
from ..model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                          PhysicsSpec, StudySpec)

_COUPLING = 'electrostatics_em_pockels'   # = definitions_pockels.POCKELS_TYPE_NAME (it imports this module lazily)
_ELECTROSTATICS = 'electrostatics'
_EM = 'em'
_EME_TYPE = 'em_eme_3d'
_R33, _R13 = 30.8e-12, 8.6e-12            # m/V, along / across the applied field
_FLOAT32_TOLERANCE = 1e-6

# ---- transform: a (2, 3, 2) grid of random fields, indices and coefficients ----
_SHAPE = (2, 3, 2)
_SLOTS = {'eps_xx_update': ('eps_xx', 'r_xx', 1), 'eps_yy_update': ('eps_yy', 'r_yy', 2),
          'eps_r_update': ('eps_r', 'r_zz', 3)}   # slot -> (permittivity array, r array, tensor row)
_FIELD_SCALE, _COEFFICIENT_SCALE = 1e7, 3e-11     # V/m, m/V

# ---- em_eme_3d: a 0.4 x 0.3 um lithium niobate core in glass, 0.1 um cells, pec side walls, 1.2 um long ----
_CELL = 0.1e-6
_SIZE = (10 * _CELL, 8 * _CELL, 12 * _CELL)
_CORE = {'x0': 3 * _CELL, 'y0': 3 * _CELL, 'z0': 0.0, 'x1': 7 * _CELL, 'y1': 6 * _CELL, 'z1': _SIZE[2]}
_WAVELENGTH = 1.55e-6
_EPS_O, _EPS_E, _EPS_CLADDING = 4.889, 4.571, 2.1
_EPS_DC = 10.0                            # core and cladding alike: the applied field is uniform
_FIELD = 4e7                              # V/m
_N_PORT_MODES = 2
# optic axis (= applied field) -> (permittivity property of n_e, core Pockels properties, field_component): x through
# r_ii E_k, z through the third tensor column alone (the default field_component: tensor entries ignore it)
_GUIDES = {'x': ('eps_xx', {'r': _R13, 'r_xx': _R33}, 'x'),
           'z': ('eps_zz', {'pockels_r13': _R13, 'pockels_r23': _R13, 'pockels_r33': _R33}, 'x')}
# 3 ulp of a float32 eps over k0 L = 4.9 rad: ~2e-6 rad
_S_TOLERANCE = 1e-5
_MIN_SHIFT = 3e-4                         # |S21 - S21(no field)|: the expected phases are several 1e-3 rad


class _Materials:
    """MaterialGrid stand-in of the transform: named float32 arrays, none parked."""
    parked = frozenset()

    def __init__(self, arrays):
        self._arrays = dict(arrays)

    def __getattr__(self, name):
        try:
            return self.__dict__['_arrays'][name]
        except KeyError:
            raise AttributeError(name) from None

    def property_names(self):
        return tuple(self._arrays)

    def add_property(self, name, default):
        return self._arrays.setdefault(name, np.full(_SHAPE, default, dtype=np.float32))


class _Electrostatics:
    """Electrostatics stand-in: domain.materials and state()."""

    def __init__(self, materials, fields):
        self.materials, self._fields = materials, fields

    @property
    def domain(self):
        return self

    def state(self):
        return self._fields


def _check_transform(results_by_name):
    """dn of every slot for each allocated subset of the coefficient arrays, fields along x, y, z alone and together."""
    from ..physics.em.index_reference import record_reference_index
    from ..physics.potential.pockels import APPLIED_FIELDS, make_pockels_transform
    rng = np.random.default_rng(20261222)

    def random_array(scale, low=-1.0):
        return (scale * rng.uniform(low, 1.0, _SHAPE)).astype(np.float32)

    permittivity = {name: 2.0 + random_array(3.0, 0.0) for name in ('eps_r', 'eps_xx', 'eps_yy')}
    diagonal = {name: random_array(_COEFFICIENT_SCALE) for name in ('r_xx', 'r_yy', 'r_zz')}
    in_plane = {f'pockels_r{row}{column}': random_array(_COEFFICIENT_SCALE) for row in (1, 2, 3, 6)
                for column in (1, 2)}
    along_z = {f'pockels_r{row}3': random_array(_COEFFICIENT_SCALE) for row in (1, 2, 3)}
    applied = {f'E_{axis}': random_array(_FIELD_SCALE) for axis in 'xyz'}
    zero = np.zeros(_SHAPE, dtype=np.float32)
    field_sets = {'E_xyz': applied, **{f'E_{axis}_only': {name: values if name == f'E_{axis}' else zero
                                                          for name, values in applied.items()} for axis in 'xyz'},
                  'E_2d': {name: applied[name] for name in ('E_x', 'E_y')}}   # a 2D solver: no E_z
    subsets = {'r': {}, 'in_plane': in_plane, 'along_z': along_z, 'full': {**in_plane, **along_z}}
    checks = SubChecks()
    for subset, tensor in subsets.items():
        materials = _Materials({**permittivity, **diagonal, **tensor})
        record_reference_index(materials)
        for case, fields in field_sets.items():
            solver = _Electrostatics(materials, fields)
            for component, field_name in APPLIED_FIELDS.items():
                if field_name not in fields:
                    continue
                for slot, (eps_name, r_name, row) in _SLOTS.items():
                    response = diagonal[r_name].astype(np.float64) * fields[field_name]
                    for column, axis in enumerate('xyz', start=1):
                        coefficient = tensor.get(f'pockels_r{row}{column}')
                        if coefficient is not None and f'E_{axis}' in fields:
                            response = response + coefficient.astype(np.float64) * fields[f'E_{axis}']
                    expected = -0.5 * permittivity[eps_name].astype(np.float64) ** 1.5 * response
                    measured = make_pockels_transform(slot)(fields[field_name], solver)
                    scale = 0.5 * 5.0 ** 1.5 * _COEFFICIENT_SCALE * _FIELD_SCALE
                    checks.add_error(f'{subset}_{case}_{component}_{slot}',
                                     max_relative_error(measured, expected, scale), _FLOAT32_TOLERANCE)
    return checks.result()


# ---- coupled guides ----
def _guide_spec(axis, run):
    """The em_eme_3d guide with its optic axis along `axis`; run 'biased' (electrodes on both `axis` faces and the
    Pockels coupling), 'by_hand' (the shifted permittivities as material values) or 'unbiased'."""
    extraordinary, pockels, field_component = _GUIDES[axis]
    core = {'eps_r': _EPS_O, extraordinary: _EPS_E}
    cladding = {'eps_r': _EPS_CLADDING}
    if run == 'by_hand':
        core = {}
        for name in ('eps_xx', 'eps_yy', 'eps_zz'):
            eps, coefficient = (_EPS_E, _R33) if name == extraordinary else (_EPS_O, _R13)
            index = math.sqrt(eps)
            core[name] = (index - 0.5 * index ** 3 * coefficient * _FIELD) ** 2
    walls = {f'bc_{face}': 'pec' for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')}
    physics = [PhysicsSpec(_EM, _EME_TYPE, settings={'wavelength': _WAVELENGTH, 'n_modes': 6, **walls}, features=[
        FeatureSpec('ports', 'eme_ports', params={'n_port_modes': _N_PORT_MODES}),
        FeatureSpec('sections', 'eme_section_table')])]
    couplings = []
    if run == 'biased':
        core.update(pockels, eps_dc=_EPS_DC)
        cladding['eps_dc'] = _EPS_DC
        voltage = _FIELD * _SIZE['xyz'.index(axis)]
        physics.insert(0, PhysicsSpec(_ELECTROSTATICS, _ELECTROSTATICS, features=[
            FeatureSpec('signal', 'voltage', [f'{axis}_lo'], {'voltage': voltage}),
            FeatureSpec('ground', 'voltage', [f'{axis}_hi'], {'voltage': 0.0})]))
        couplings.append(CouplingSpec('pockels', _COUPLING, _ELECTROSTATICS, _EM,
                                      params={'field_component': field_component}))
    return with_exact_cg(ModelSpec(
        title=f'Self-test: 3D Pockels phase, field along {axis} ({run})',
        domain=DomainSpec(size_x=_SIZE[0], size_y=_SIZE[1], size_z=_SIZE[2]),
        geometry=[GeometrySpec('core', 'box', dict(_CORE))],
        materials=[MaterialSpec('glass', properties=cladding, selection=['all']),
                   MaterialSpec('crystal', properties=core, selection=['core'])],
        physics=physics, couplings=couplings,
        mesh=MeshSpec(mode='uniform', dx=_CELL),
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=STATIONARY_STUDY)))


def _guide_specs():
    return {f'{axis}_{run}': _guide_spec(axis, run) for axis in _GUIDES for run in ('biased', 'by_hand', 'unbiased')}


def _transmissions(results):
    """Diagonal of S21 over the reported modes: exp(-j k_m L) of a uniform guide, free of the mode phase choice."""
    ports = results.result(_EM, 'ports')
    matrix = np.asarray(ports['s_matrix_real']) + 1j * np.asarray(ports['s_matrix_imag'])
    n_lo = int(ports['s_matrix_modes']['lo'])
    return np.diagonal(matrix[n_lo:, :n_lo])


def _check_guides(results_by_name):
    checks = SubChecks()
    for axis in _GUIDES:
        measured, by_hand, unbiased = (_transmissions(results_by_name[f'{axis}_{run}'])
                                       for run in ('biased', 'by_hand', 'unbiased'))
        checks.add_error(f'{axis}_s21', np.max(np.abs(measured - by_hand)), _S_TOLERANCE,
                         phases_rad=np.angle(measured / unbiased).tolist(),
                         phases_by_hand_rad=np.angle(by_hand / unbiased).tolist())
        checks.add_bound(f'{axis}_shift_seen', np.min(np.abs(measured - unbiased)), _MIN_SHIFT, at_least=True)
        # the z-uniform index change keeps one section (one mode solve) for the whole guide
        sections = results_by_name[f'{axis}_biased'].result(_EM, 'sections')['rows']
        checks.add(f'{axis}_one_section', len(sections) == 1, value=len(sections))
    return checks.result()


# ---- validation and allocation rules ----
def _fdtd_spec(coupled=True):
    """The biased x guide with em_fdtd_3d (isotropic materials) as the wave physics; validated only."""
    spec = _guide_spec('x', 'biased')
    for material in spec.materials:
        material.properties.pop('eps_xx', None)
    spec.physics[1] = PhysicsSpec(_EM, 'em_fdtd_3d')
    spec.study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': 1e-15})
    if not coupled:
        spec.couplings = []
    return spec


def _flat_spec():
    """2D electrostatics + em_fdfd_hz with field_component 'z'."""
    return ModelSpec(
        title='Self-test: Pockels field_component z in a 2D model',
        domain=DomainSpec(size_x=_SIZE[0], size_y=_SIZE[1]),
        materials=[MaterialSpec('crystal', properties={'eps_r': _EPS_O, 'eps_dc': _EPS_DC, 'r': _R33},
                                selection=['all'])],
        physics=[PhysicsSpec(_ELECTROSTATICS, _ELECTROSTATICS, features=[
                     FeatureSpec('ground', 'voltage', ['x_lo'], {'voltage': 0.0})]),
                 PhysicsSpec(_EM, 'em_fdfd_hz')],
        couplings=[CouplingSpec('pockels', _COUPLING, _ELECTROSTATICS, _EM, params={'field_component': 'z'})],
        mesh=MeshSpec(mode='uniform', dx=_CELL), study=StudySpec(type=STATIONARY_STUDY))


def _own_permittivity(spec):
    """(whether what a coupling writes into one of two waves on one mesh stays there, the values) on a build of spec."""
    from ..model.builder import build
    session = build(spec)
    try:
        first, second = (session.physics[name] for name in (_EM, 'second'))
        first.inject_source('eps_xx_update', session.context.xp.full(first.domain.materials.eps_xx.shape, 9.0))
        values = [float(solver.domain.materials.eps_xx[0, 0]) for solver in (first, second)]
    finally:
        session.close()
    return values[0] == 9.0 and math.isclose(values[1], _EPS_O, rel_tol=1e-6), values


def _check_rules(results_by_name):
    """Errors of field_component 'z' in 2D and of off-diagonal eps_dc in 3D; no error of the em_fdtd_3d modulator's
    static part; the eps_xx / eps_yy arrays the coupling allocates."""
    from ..model.meshing import optional_material_arrays
    from ..model.schema import get_registry
    from ..model.validate import validate
    registry = get_registry()
    checks = SubChecks()

    def errors(spec, path, text=''):
        return [issue.message for issue in validate(spec, registry)
                if issue.level == 'error' and issue.path[:len(path)] == path and text in issue.message]

    checks.add('z_refused_in_2d', bool(errors(_flat_spec(), ('coupling', 'pockels'), '3D model')))
    shared = _flat_spec()
    shared.physics.append(PhysicsSpec('second', 'em_fdfd_hz'))
    shared.couplings = [CouplingSpec(name, _COUPLING, _ELECTROSTATICS, target, params={'field_component': 'x'})
                        for name, target in (('pockels', _EM), ('again', 'second'))]
    checks.add('two_waves_on_one_mesh', not errors(shared, ('coupling',)),   # each keeps its own permittivity
               value=errors(shared, ('coupling',)))
    checks.add('own_permittivity', *_own_permittivity(shared))
    for path in (('coupling', 'pockels'), ('physics', _ELECTROSTATICS), ('material', 'crystal')):
        found = errors(_fdtd_spec(), path)
        checks.add(f'fdtd_{path[0]}_accepted', not found, value=found)
    # a mirror plane without electrode: the field normal to it, and its index change, are odd there
    for component, mirror, warned in (('x', 'y_lo', False), ('y', 'y_lo', True), ('x', 'x_lo', False)):
        halved = _fdtd_spec()
        halved.physics[1].settings = {f'bc_{mirror}': 'symmetric'}
        halved.couplings[0].params = {'field_component': component}
        found = [issue.message for issue in validate(halved, registry)
                 if issue.path == ('coupling', 'pockels') and 'mirror plane' in issue.message]
        checks.add(f'mirror_{mirror}_field_{component}', bool(found) == warned, value=found)
    skewed = _fdtd_spec()
    skewed.materials[1].properties['eps_dc_yz'] = 1.0
    checks.add('eps_dc_yz_refused', bool(errors(skewed, ('material', 'crystal'), 'eps_dc_xy / _yz / _xz')))
    em_type = [registry.physics_type('em_fdtd_3d')]
    for coupled in (True, False):
        arrays = optional_material_arrays(_fdtd_spec(coupled), em_type)
        checks.add(f'eps_xx_eps_yy_allocated_{coupled}'.lower(),
                   set(arrays) == ({'eps_xx', 'eps_yy'} if coupled else set()), value=sorted(arrays))
    return checks.result()


POCKELS_3D_CASES = (
    SelfTestCase(
        name='pockels_3d_transform', label='Pockels index change with a full tensor (hand formulas)',
        description=(
            'CPU check of the transform of electrostatics_em_pockels on a 2 x 3 x 2 grid of random fields, indices and '
            'coefficients (no model run): for the slots eps_xx, eps_yy and eps_r, field_component x, y and z, and the '
            'coefficient arrays r_ii alone, + pockels_r<I>1 / _r<I>2, + pockels_r<I>3 and all of them, dn_ii = -1/2 '
            'n0^3 (r_ii E_k + r_i1 E_x + r_i2 E_y + r_i3 E_z), with the field along x, y or z alone and along all '
            'three; without E_z in the state (a 2D solver) the third column adds nothing. Error relative to the '
            f'largest possible dn <= {_FLOAT32_TOLERANCE:g} (float32).'),
        specs=no_runs, check=_check_transform),
    SelfTestCase(
        name='pockels_3d_rules', label='Pockels coupling in 3D: validation and allocated arrays',
        description=(
            "CPU check (validation and one small build): field_component 'z' in a 2D model is an error; 3D "
            'electrostatics on the box grid of em_fdtd_3d with a Pockels coupling has no error at the coupling, the '
            'electrostatics or the crystal, but one at the material for a non-zero eps_dc_yz; a mirror plane '
            'normal to the driving field warns unless an electrode lies on it; two wave physics on one '
            'mesh, each with the coupling, are accepted and keep their own permittivity; an em_fdtd_3d target gets '
            'the eps_xx and eps_yy arrays with the coupling and none without it (isotropic materials).'),
        specs=no_runs, check=_check_rules),
    SelfTestCase(
        name='pockels_3d_eme_phase', label='3D electro-optic phase shift: electrostatics + em_eme_3d',
        description=(
            f'Electrostatics on the box grid of em_eme_3d (stationary, cpu, {_CELL * 1e6:g} um cells): a 0.4 x 0.3 um '
            f'lithium niobate core (n^2 = {_EPS_O:g} / {_EPS_E:g}) in glass, {_SIZE[2] * 1e6:g} um long, eps_dc '
            f'{_EPS_DC:g} everywhere, so the electrodes on two opposite faces give a uniform field of {_FIELD:g} V/m. '
            'Optic axis and field along x (r = r13, r_xx = r33, field_component x) and along z, the propagation axis '
            '(tensor column pockels_r13 / _r23 / _r33). S21 of the first two modes equals that of the same guide '
            'with eps_ii = (n_i - 1/2 n_i^3 r_i E)^2 set by hand as eps_xx, eps_yy, eps_zz, to '
            f'{_S_TOLERANCE:g} (float32 permittivities); the shift from the guide without field is seen (at least '
            f'{_MIN_SHIFT:g}), and the section table keeps one section.'),
        specs=_guide_specs, check=_check_guides),
)
