"""Pockels coupling with the electrostatics on a mesh of its own, CPU: the material-wise transfer between every pair of
mesh kinds, a layered capacitor whose optical permittivity is known in closed form, a copied mesh, the phase and V_pi of
a guide, and the rules for a material one mesh misses."""
import math

import numpy as np

from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..model.schema import STATIONARY_STUDY, SelfTestCase
from ..model.selftest_helpers import SubChecks, cpu_defaults, no_runs, with_exact_cg
from ..model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                          PhysicsSpec, StudySpec)
from .selftests import _EM, _discrete_wavenumber, _monitor_phases, _WAVELENGTH
from .selftests_pockels import (_BIASED, _CRYSTAL_LENGTH, _ELECTROSTATICS, _INDEX, _INDEX_CHANGE, _R33, _SIZE, _VOLTAGE,
                                POCKELS_TYPE_NAME, _pockels_strip_specs)

_ELECTRIC, _OPTICAL = 'electric', 'optical'   # mesh names

# ---- pockels_meshes_transfer: a unit square / cube, material 1 below y = 0.437, 2 above ----
_INTERFACE = 0.437                        # on no cell edge
_UNIFORM = {1: 1.0, 2: 7.0}               # one value per material: a jump of the size of eps_c / eps_silica
_EXACT = 1e-12                            # float64 means of equal values
_SHAPES = {(2, 'coarse'): (5, 5), (2, 'fine'): (12, 12), (3, 'coarse'): (4, 5, 3), (3, 'fine'): (7, 9, 8)}
_FAR_CELLS = 40                           # cells along the strip of the island check

# ---- pockels_meshes_layers: 0.4 x 0.8 (x 0.4) um, plates at y_lo (0 V) and y_hi ----
_LAYER_SIZE = (0.4e-6, 0.8e-6, 0.4e-6)
_LAYER_TOP = 0.442e-6                     # box grids and builtin tetrahedra resolve it as a multiple of their cell
_LAYER_VOLTAGE = 100.0
_LAYERS = {'crystal': (2.2, 28.0, {'r_xx': 10e-12, 'r_yy': 31e-12, 'r_zz': 15e-12}),
           'glass': (1.45, 3.9, {'r_xx': 5e-12, 'r_yy': 3e-12, 'r_zz': 8e-12})}   # n0, eps_dc, r
_ELECTRIC_CELL, _OPTICAL_CELL, _ELEMENT = 0.1e-6, 0.04e-6, 0.1e-6
_TETRAHEDRON, _BRICK = 0.2e-6, 0.08e-6
# float32 permittivities (6e-8 relative) over changes of ~1e-3 of them
_LAYER_TOLERANCE = 1e-3
_KEPT_TOLERANCE = 3e-6                    # an unshifted float32 permittivity ~5 squared back from its index
_COPY_TOLERANCE = 2e-6                    # two exact-CG solves of one matrix, float32 permittivities

# ---- pockels_meshes_phase: the strip of selftests_pockels (20 nm), its electrostatics on 50 nm ----
_STRIP_ELECTRIC_CELL = 50e-9
_PHASE_TOLERANCE = 0.01                   # as the one-mesh case: reflections at the slab ends
_V_PI_TOLERANCE = 0.015                   # + the grid dispersion and second order in dn (~0.4 %)


# ---- pockels_meshes_transfer ----
def _triangles(shape):
    from ..fem.mesh import build_triangle_mesh
    from ..fem.domain import TriangleDomain
    nodes = np.meshgrid(*(np.linspace(0.0, 1.0, count + 1) for count in shape), indexing='ij')
    points = np.column_stack([axis.ravel() for axis in nodes])
    index = np.arange(len(points)).reshape(nodes[0].shape)
    a, b, c, d = (part.ravel() for part in (index[:-1, :-1], index[1:, :-1], index[1:, 1:], index[:-1, 1:]))
    elements = np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    return TriangleDomain(build_triangle_mesh(points, elements, window=(0.0, 0.0, 1.0, 1.0)), backend='cpu')


def _tetrahedra(shape):
    from ..fem.domain3d import TetrahedronDomain
    from ..fem.mesh3d import structured_box_mesh
    return TetrahedronDomain(structured_box_mesh(*(np.linspace(0.0, 1.0, count + 1) for count in shape)),
                             backend='cpu')


class _Boxes:
    """Box-grid stand-in of a domain on the unit window: the edges per axis and `padding` PML cells on every side."""
    grid_kind = TENSOR_MESH

    def __init__(self, shape, padding=0, size=None):
        from types import SimpleNamespace

        from ..core.metric import CARTESIAN
        self.dimensions, self.coordinates, self._padding = len(shape), CARTESIAN, padding
        self._edges = [np.arange(-padding, count + padding + 1) * (length / count)
                       for count, length in zip(shape, size or (1.0,) * len(shape))]
        self.materials = SimpleNamespace(shape=tuple(len(edges) - 1 for edges in self._edges))

    def cell_edges(self):
        return self._edges

    def cell_widths(self):
        return [np.diff(edges) for edges in self._edges]

    def cell_centers(self):
        return [0.5 * (edges[:-1] + edges[1:]) for edges in self._edges]

    def physical_window(self):
        return tuple(slice(self._padding, count - self._padding) for count in self.materials.shape)


def _cell_centres(domain):
    """(n, d) centres of every cell / element."""
    if domain.grid_kind != TENSOR_MESH:
        return domain.host_centroids()
    return np.column_stack([axis.ravel() for axis in np.meshgrid(*domain.cell_centers(), indexing='ij')])


def _measures(domain):
    """(n,) areas / volumes of every cell / element."""
    if domain.grid_kind == TENSOR_MESH:
        widths = np.meshgrid(*domain.cell_widths(), indexing='ij')
        return np.prod([axis.ravel() for axis in widths], axis=0)
    return domain.mesh.areas() if domain.dimensions == 2 else domain.mesh.volumes()


def _layer_labels(domain):
    return np.where(_cell_centres(domain)[:, 1] < _INTERFACE, 1, 2)


def _moved(transfer, source, values):
    return transfer.transfer.apply(np.asarray(values, dtype=np.float64).reshape(source.materials.shape))


def _check_transfer(_results_by_name):
    from ..fem.material_transfer import material_transfer
    checks = SubChecks()
    makers = {2: {'boxes': _Boxes, 'triangles': _triangles}, 3: {'boxes': _Boxes, 'tetrahedra': _tetrahedra}}
    for dimensions, kinds in makers.items():
        domains = {(kind, size): make(_SHAPES[dimensions, size]) for kind, make in kinds.items()
                   for size in ('coarse', 'fine')}
        for (source_kind, source_size), source in domains.items():
            for (target_kind, target_size), target in domains.items():
                if source_size == target_size and source_kind != target_kind:
                    continue
                name = f'{dimensions}d_{source_size}_{source_kind}_to_{target_size}_{target_kind}'
                source_labels, target_labels = _layer_labels(source), _layer_labels(target)
                cells = np.arange(len(target_labels))
                transfer = material_transfer(source, source_labels, target, target_labels, cells)
                checks.add(f'{name}_no_cell_missing', transfer.missing.size == 0 and len(transfer.cells) == len(cells),
                           value=int(transfer.n_nearest))
                values = np.where(source_labels == 1, _UNIFORM[1], _UNIFORM[2])
                expected = np.where(target_labels == 1, _UNIFORM[1], _UNIFORM[2])
                checks.add_error(f'{name}_no_mixing', np.abs(_moved(transfer, source, values) - expected).max(), _EXACT)
                if source is target:   # a copy of the mesh: every cell takes its own value, bit for bit
                    noise = np.random.default_rng(3).uniform(-1.0, 1.0, len(cells))
                    checks.add(f'{name}_copy', bool(np.array_equal(_moved(transfer, source, noise), noise)))

    # one material, box grids: exact cell means of the source's cell values, so the integral stays
    coarse, fine = _Boxes(_SHAPES[2, 'coarse']), _Boxes(_SHAPES[2, 'fine'])
    noise = np.random.default_rng(5)
    for name, source, target in (('coarse_to_fine', coarse, fine), ('fine_to_coarse', fine, coarse)):
        count = int(np.prod(target.materials.shape))
        values = noise.uniform(-1.0, 1.0, int(np.prod(source.materials.shape)))
        transfer = material_transfer(source, np.ones(values.size), target, np.ones(count), np.arange(count))
        checks.add_error(f'integral_{name}', abs(np.dot(_moved(transfer, source, values), _measures(target))
                                                 - np.dot(values, _measures(source))), _EXACT)
    # x is linear: the mean over a cell is its centre value
    nested = _Boxes((10, 10))
    count = int(np.prod(coarse.materials.shape))
    transfer = material_transfer(nested, np.ones(100), coarse, np.ones(count), np.arange(count))
    checks.add_error('linear_field_at_coarse_centres', np.abs(
        _moved(transfer, nested, _cell_centres(nested)[:, 0]) - _cell_centres(coarse)[:, 0]).max(), _EXACT)

    # PML cells of the target repeat the window cell beside them
    padded = _Boxes((6, 6), padding=2)
    count = int(np.prod(padded.materials.shape))
    values = noise.uniform(-1.0, 1.0, 25)
    transfer = material_transfer(coarse, np.ones(25), padded, np.ones(count), np.arange(count))
    moved = _moved(transfer, coarse, values).reshape(padded.materials.shape)
    checks.add('pml_repeats_the_window_edge', bool(np.array_equal(moved, np.pad(moved[2:-2, 2:-2], 2, mode='edge'))))

    # a material without a source cell, and an island whose nearest source cell of its material lies far away
    strip = _Boxes((_FAR_CELLS, 1), size=(float(_FAR_CELLS), 1.0))
    source_labels, target_labels = np.ones(_FAR_CELLS), np.ones(_FAR_CELLS)
    source_labels[0] = 2
    target_labels[[0, 1, _FAR_CELLS - 1]] = 2   # over it, its neighbour, the island
    target_labels[10] = 3
    transfer = material_transfer(strip, source_labels, strip, target_labels, np.array([0, 1, 10, _FAR_CELLS - 1]))
    checks.add('missing_cells_named', transfer.missing.tolist() == [10, _FAR_CELLS - 1]
               and transfer.cells.tolist() == [0, 1] and transfer.n_nearest == 1, value=transfer.missing.tolist())
    checks.add_error('nearest_cell_of_own_material', np.abs(
        _moved(transfer, strip, np.arange(_FAR_CELLS) + 5.0) - 5.0).max(), _EXACT)
    return checks.result()


# ---- layered capacitor ----
def _layer_spec(electric, optical, dimensions=2, box=(0.0, _LAYER_TOP), crystal=None, side=False):
    """Two electro-optic layers between plates: electrostatics on mesh `electric`, em_fdfd_hz (3D: em_eme_3d) on
    `optical` (MeshSpec arguments; None: the mesh of the electrostatics). box: y range of the crystal; crystal: its
    Pockels properties; side: the 100 V on x_hi in place of y_hi, a field that varies along both axes."""
    size_x, size_y, size_z = _LAYER_SIZE
    kind, corners = ('box', {'z0': 0.0, 'z1': size_z}) if dimensions == 3 else ('rectangle', {})
    geometry = [GeometrySpec('layer', kind, {'x0': 0.0, 'y0': box[0], 'x1': size_x, 'y1': box[1], **corners})]
    if dimensions == 3:
        walls = {f'bc_{face}': 'pec' for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')}
        optics = PhysicsSpec(_EM, 'em_eme_3d', settings={'wavelength': _WAVELENGTH, 'n_modes': 4, **walls},
                             features=[FeatureSpec('ports', 'eme_ports', params={'n_port_modes': 1})])
    else:
        geometry.append(GeometrySpec('spot', 'point', {'x': 0.18e-6, 'y': 0.62e-6}))
        optics = PhysicsSpec(_EM, 'em_fdfd_hz', settings={'wavelength': _WAVELENGTH}, features=[
            FeatureSpec('source', 'point_source', ['spot'], {'excitation': 'magnetic_current', 'magnetic_current': 1.0,
                                                             'phase': 0.0})])
    electrostatics = PhysicsSpec(_ELECTROSTATICS, _ELECTROSTATICS, features=[
        FeatureSpec('high', 'voltage', ['x_hi' if side else 'y_hi'], {'voltage': _LAYER_VOLTAGE}),
        FeatureSpec('low', 'voltage', ['y_lo'], {'voltage': 0.0})])
    meshes = [MeshSpec(name=_ELECTRIC, mode='uniform', **electric)]
    electrostatics.mesh = optics.mesh = _ELECTRIC
    if optical is not None:
        meshes.append(MeshSpec(name=_OPTICAL, mode='uniform', **optical))
        optics.mesh = _OPTICAL
    properties = {name: {'eps_r': index ** 2, 'eps_dc': eps_dc, **pockels}
                  for name, (index, eps_dc, pockels) in _LAYERS.items()}
    if crystal is not None:
        properties['crystal'] = {'eps_r': _LAYERS['crystal'][0] ** 2, 'eps_dc': _LAYERS['crystal'][1], **crystal}
    spec = ModelSpec(
        title='Self-test: Pockels change of two layers across two meshes',
        domain=DomainSpec(size_x=size_x, size_y=size_y, size_z=size_z if dimensions == 3 else None),
        geometry=geometry,
        materials=[MaterialSpec('glass', properties=properties['glass'], selection=['all']),
                   MaterialSpec('crystal', properties=properties['crystal'], selection=['layer'])],
        physics=[electrostatics, optics],
        couplings=[CouplingSpec('pockels', POCKELS_TYPE_NAME, _ELECTROSTATICS, _EM, params={'field_component': 'y'})],
        meshes=meshes, solver_defaults=cpu_defaults(), study=StudySpec(type=STATIONARY_STUDY))
    return with_exact_cg(spec) if electric.get('kind', TENSOR_MESH) == TENSOR_MESH else spec


def _run(spec, read):
    """read(session) after one study run of spec; RuntimeError with the study's message."""
    from ..model.study import RunControl, StudyFailed, run_study
    events = []
    session = run_study(spec, events.append, RunControl(live_results=False, keep_solutions=False))
    try:
        failed = [event.message for event in events if isinstance(event, StudyFailed)]
        if failed or session is None:
            raise RuntimeError(f"study failed: {failed[-1] if failed else 'no session'}")
        return read(session)
    finally:
        if session is not None:
            session.close()


def _read_layers(session):
    """({axis: flat host permittivity}, y of the cell centres) of the optical mesh, its PML included."""
    domain = session.sim.physics[_EM].domain
    names = {'x': 'eps_xx', 'y': 'eps_yy', **({'z': 'eps_r'} if domain.dimensions == 3 else {})}
    return ({axis: np.array(getattr(domain.materials, name), dtype=np.float64).ravel()
             for axis, name in names.items()}, _cell_centres(domain)[:, 1])


def _layer_fields(interface):
    """{layer: E_y} of plates 0.8 um apart, the crystal below `interface`: D_y is the same in both layers."""
    eps = {name: eps_dc for name, (_, eps_dc, _) in _LAYERS.items()}
    crystal = -_LAYER_VOLTAGE / (interface + (_LAYER_SIZE[1] - interface) * eps['crystal'] / eps['glass'])
    return {'crystal': crystal, 'glass': crystal * eps['crystal'] / eps['glass']}


def _check_layers(_results_by_name):
    checks = SubChecks()
    boxes, fine = {'dx': _ELECTRIC_CELL}, {'dx': _OPTICAL_CELL}
    triangles = {'kind': TRIANGLE_MESH, 'dx': _ELEMENT}
    tetrahedra = {'kind': TETRAHEDRON_MESH, 'dx': _TETRAHEDRON, 'mesher': 'builtin'}
    # name -> (electric mesh, optical mesh, dimensions, interface as the electric mesh resolves it)
    runs = {'boxes_to_boxes': (boxes, fine, 2, 0.4e-6), 'boxes_to_triangles': (boxes, triangles, 2, 0.4e-6),
            'triangles_to_boxes': (triangles, fine, 2, _LAYER_TOP),
            'tetrahedra_to_boxes': (tetrahedra, {'dx': _BRICK}, 3, 0.4e-6)}
    for run, (electric, optical, dimensions, interface) in runs.items():
        permittivity, y = _run(_layer_spec(electric, optical, dimensions), _read_layers)
        rows = {'crystal': y < _LAYER_TOP, 'glass': y > _LAYER_TOP}
        for name, field in _layer_fields(interface).items():
            index, _, pockels = _LAYERS[name]
            expected = {axis: (index - 0.5 * index ** 3 * pockels[f'r_{axis * 2}'] * field) ** 2
                        for axis in permittivity}
            scale = max(abs(value - index ** 2) for value in expected.values())
            for axis, values in permittivity.items():
                checks.add_error(f'{run}_{name}_{axis}', np.abs(values[rows[name]] - expected[axis]).max() / scale,
                                 _LAYER_TOLERANCE, expected=expected[axis], cells=int(rows[name].sum()))
    return checks.result()


# ---- a copied mesh ----
def _check_copy(_results_by_name):
    """eps_xx, eps_yy and eps_xy of one mesh for both physics, and of the optics on a copy of it."""
    tensor = {'pockels_r11': 8e-12, 'pockels_r12': -5e-12, 'pockels_r21': 9e-12, 'pockels_r22': 31e-12,
              'pockels_r61': 6e-12, 'pockels_r62': 20e-12}
    cell = {'dx': _OPTICAL_CELL}

    def read(session):
        optics = session.sim.physics[_EM]
        window = optics.domain.physical_window()
        materials = optics.domain.materials
        arrays = {'eps_xx': materials.eps_xx, 'eps_yy': materials.eps_yy, 'eps_xy': optics.eps_xy()}
        return {name: np.array(values, dtype=np.float64)[window] for name, values in arrays.items()}
    one = _run(_layer_spec(cell, None, crystal=tensor, side=True), read)
    two = _run(_layer_spec(cell, cell, crystal=tensor, side=True), read)
    checks = SubChecks()
    for name, values in one.items():
        checks.add_error(name, np.abs(two[name] - values).max(), _COPY_TOLERANCE * np.abs(one['eps_xx']).max())
    checks.add_bound('shear_seen', np.abs(one['eps_xy']).max(), 1e-4, at_least=True)
    return checks.result()


# ---- phase of a guide ----
def _phase_specs():
    """The two runs of the one-mesh phase check with the electrostatics on 50 nm cells, cpu backend."""
    specs = _pockels_strip_specs()
    for spec in specs.values():
        optical = spec.meshes[0]
        spec.meshes = [optical, MeshSpec(name=_ELECTRIC, mode='uniform', dx=_STRIP_ELECTRIC_CELL)]
        spec.physics_by_name(_EM).mesh = optical.name
        spec.physics_by_name(_ELECTROSTATICS).mesh = _ELECTRIC
        spec.solver_defaults = cpu_defaults()
    return specs


def _check_phase(results_by_name):
    checks = SubChecks()
    _, _, measured = _monitor_phases(results_by_name, _BIASED)
    expected = -_CRYSTAL_LENGTH * float(_discrete_wavenumber(_INDEX + _INDEX_CHANGE['yy'])
                                        - _discrete_wavenumber(_INDEX))
    checks.add_relative('phase', measured, expected, _PHASE_TOLERANCE)
    # half-wave voltage of the first-order law, V_pi = lambda d / (n0^3 r33 L)
    checks.add_relative('v_pi', _VOLTAGE * math.pi / abs(measured),
                        _WAVELENGTH * _SIZE[1] / (_INDEX ** 3 * _R33 * _CRYSTAL_LENGTH), _V_PI_TOLERANCE)
    return checks.result()


# ---- rules ----
def _check_rules(_results_by_name):
    from ..model.validate import validate
    checks = SubChecks()

    def messages(spec, level):
        return [issue.message for issue in validate(spec)
                if issue.level == level and issue.path[:2] == ('coupling', 'pockels')]
    boxes, fine = {'dx': _ELECTRIC_CELL}, {'dx': _OPTICAL_CELL}
    tetrahedra = {'kind': TETRAHEDRON_MESH, 'dx': _TETRAHEDRON, 'mesher': 'builtin'}
    for name, spec in (('2d', _layer_spec(boxes, fine)), ('3d', _layer_spec(tetrahedra, {'dx': _BRICK}, 3))):
        found = messages(spec, 'error')
        checks.add(f'two_meshes_accepted_{name}', not found, value=found)
    # a film with one row of optical cells (centre 0.42 um) between the electrostatics centres 0.35 and 0.45 um
    film = _layer_spec(boxes, fine, box=(0.4e-6, 0.44e-6))
    found = messages(film, 'error')
    checks.add('unresolved_film_refused', len(found) == 1 and "'crystal'" in found[0], value=found)
    checks.add('film_on_a_finer_grid_accepted', not messages(_layer_spec(fine, fine, box=(0.4e-6, 0.44e-6)), 'error'))
    # overridden: the build leaves the film at its index and moves the field of the glass
    film.solver_defaults.model_check = 'warning'
    checks.add('override_is_a_warning', any("'crystal'" in text for text in messages(film, 'warning')))
    permittivity, y = _run(film, _read_layers)
    inside = np.abs(y - 0.42e-6) < 0.01e-6
    index = _LAYERS['crystal'][0]
    checks.add_error('film_keeps_its_index', np.abs(permittivity['y'][inside] - index ** 2).max(), _KEPT_TOLERANCE)
    index, _, pockels = _LAYERS['glass']
    expected = (index + 0.5 * index ** 3 * pockels['r_yy'] * _LAYER_VOLTAGE / _LAYER_SIZE[1]) ** 2
    checks.add_error('glass_still_changes', np.abs(permittivity['y'][~inside] - expected).max()
                     / (expected - index ** 2), _LAYER_TOLERANCE)
    return checks.result()


POCKELS_MESHES_CASES = (
    SelfTestCase(
        name='pockels_meshes_transfer', label='Field transfer that never mixes materials, between all mesh kinds',
        description=(
            'CPU check of fem.material_transfer on a unit square and cube (no model run): box grids, triangles and '
            f'tetrahedra, coarse and fine, neither nested nor aligned with an interface at y = {_INTERFACE:g}. A field '
            'with one value per material arrives exactly (1e-12: no value of the other material enters, also in the '
            'cells next to the interface), a mesh paired with itself returns every value bit for bit, between box '
            'grids of one material the integral is kept and a linear field gives the centre values of nested coarse '
            'cells, PML cells repeat the window edge. A material without a source cell and an island far from the '
            'source cells of its material are reported, a neighbour takes the nearest cell.'),
        specs=no_runs, check=_check_transfer, max_wall_time=60.0),
    SelfTestCase(
        name='pockels_meshes_layers', label='Pockels change of a layered capacitor on two meshes',
        description=(
            f'Plates 0.8 um apart at {_LAYER_VOLTAGE:g} V, a crystal (eps_dc 28) under glass (3.9), both '
            f'electro-optic, interface drawn at {_LAYER_TOP * 1e6:g} um. D is the same in both layers, so E_1 = V / '
            '(t_1 + t_2 eps_1 / eps_2) and E_2 = E_1 eps_1 / eps_2, 7.2 times larger; t_1 = 0.4 um on the box and '
            'tetrahedron meshes (where they resolve the interface), the drawn one on triangles. The optical cells '
            'between both interfaces take the field of their own material. Box grid 0.1 um -> 0.04 um and -> '
            'triangles, triangles -> box grid (em_fdfd_hz), builtin tetrahedra -> bricks (em_eme_3d): every cell, PML '
            'included, has eps_ii = (n0 - n0^3 r_ii E_y / 2)^2 within 1e-3 of the change (float32 permittivities; '
            'uncalibrated).'),
        specs=no_runs, check=_check_layers, max_wall_time=120.0),
    SelfTestCase(
        name='pockels_meshes_copy', label='Pockels change on a copy of the mesh = on one mesh',
        description=(
            'The two layers with the voltage between y_lo and x_hi (a field along x and y that varies over the '
            'window) and a tensor crystal: eps_xx, eps_yy and the added eps_xy of em_fdfd_hz on one mesh for both '
            f'physics and on a copy of it agree to {_COPY_TOLERANCE:g} of eps in every window cell (the same matrix '
            'solved twice; uncalibrated).'),
        specs=no_runs, check=_check_copy, max_wall_time=60.0),
    SelfTestCase(
        name='pockels_meshes_phase', label='Pockels phase and half-wave voltage, electrodes on a coarser mesh',
        description=(
            'The crystal strip of pockels_phase_index_sum (em_fdfd_hz on 20 nm cells, L = 4 um, 10 V over d = 0.2 um) '
            'with its electrostatics on 50 nm cells, which nest with the optical ones nowhere but at common multiples. '
            'dphi = -L [k_num(n0 + dn) - k_num(n0)], dn = n0^3 r33 V / (2 d), k_num(n) = (2 / dx) asin(n k0 dx / 2) '
            'within 1 % (reflections at the slab ends), and V pi / |dphi| = V_pi = lambda d / (n0^3 r33 L) within '
            '1.5 % (first order in dn, no grid dispersion).'),
        specs=_phase_specs, check=_check_phase, max_wall_time=60.0),
    SelfTestCase(
        name='pockels_meshes_rules', label='Pockels coupling on two meshes: rules',
        description=(
            'Validation accepts two box grids and tetrahedra beside bricks; refuses an electro-optic film that lies '
            'between the cell centres of the electrostatics grid, accepts it on a finer one; with model_check '
            "'warning' the run leaves the film at its index and still moves the field of the glass."),
        specs=no_runs, check=_check_rules, max_wall_time=60.0),
)
