"""Self-tests of the em_eme_3d design gradient: the exact dJ/d eps and dJ/d (outline parameters) of EMEPhysics3D with
few kept modes vs central differences of its own solves, and a two-wavelength optimization study."""
import math

import numpy as np

from ...model.schema import OPTIMIZATION_STUDY, SelfTestCase
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)
from .selftests import _WAVELENGTH
from .selftests3d import _TYPE_3D
from .selftests_adjoint import _objective_3d, _padded

# eme_3d_design_gradient: window cross-section cells of _CELL [m], z slices _Z_WIDTHS, silicon-like core in glass; per
# slice the (x, y) core cells. Slices 0-1 are one section (port + design), so is 3-4; the last two repeat 3-4 (the same
# cached modes elsewhere). In the square variant slices 3-5 are square guides in a square window: degenerate pairs.
_CELL = 60e-9
_Z_WIDTHS = (60e-9, 80e-9, 70e-9, 90e-9, 60e-9, 80e-9, 60e-9, 70e-9, 60e-9)
_EPS = (2.25, 12.25)
_LOSSY_SIGMA = 1000.0         # [S/m]: Im eps ~ -0.09 at 1.55 um
_PML_CELLS = 3
_STEP = 2.0 ** -11            # eps step (the values stay float32-exact)
_GRADIENT_TOLERANCE = 1e-4    # relative
_SQUARE = ((4, 8), (4, 8))
# (cpml variant: the core is lossy everywhere, more than the tiny gain a PML this near gives a guided mode, which would
# turn it into a backward one: slab_modes header)
# variant -> (window cells, (x faces, y faces), input face, z slices with a lossy core, kept modes tried in this order,
# objectives (quantity, mode_number, weight), core cells per slice); a cut that splits a degenerate pair is refused at
# one of two successive counts only
_VARIANTS = {
    'lossy_walls_input_lo': (
        (14, 12), ('pec', 'pmc'), 'lo', (3, 6), (6,), (('transmission_mode', 1, 1.0), ('reflection', 1, 0.5)),
        tuple((x, (4, 8)) for x in ((5, 9), (5, 9), (5, 10), (4, 10), (4, 10), (3, 11), (4, 11), (4, 10), (4, 10)))),
    'square_cpml_input_hi': (
        (12, 12), ('cpml', 'cpml'), 'hi', (0, 9), (8, 9),
        (('transmission', 1, 1.0), ('reflection_mode', 1, -0.5)),
        (((3, 9), (4, 8)), ((3, 9), (4, 8)), ((4, 9), (4, 8)), _SQUARE, _SQUARE, _SQUARE, ((4, 8), (4, 7)),
         ((3, 8), (4, 7)), ((3, 8), (4, 7)))),
}
# outline variant: a body along z, columns (z, x), between fixed ends; values (half width [m], z position [m]) of its
# middle corners
_OUTLINE_START, _OUTLINE_LOWER, _OUTLINE_UPPER = (0.213e-6, 0.317e-6), (0.11e-6, 0.25e-6), (0.31e-6, 0.41e-6)
_OUTLINE_ENDS = ((0.14e-6, 0.123e-6), (0.50e-6, 0.257e-6))   # (z, half width): the ends of slices 2-6
_OUTLINE_STEP = 1e-3          # of the 0..1 variables
_OUTLINE_TOLERANCE = 1e-3     # relative (float32 rounding of the written eps against the step: ~1e-4)


def _device(variant, n_modes):
    """(EMEPhysics3D of the variant on a cpu Domain3D, its objective monitors)."""
    from ...core.domain3d import Domain3D
    from ..em3d.boundaries3d import BoundaryConfig3D
    from .solver3d import EMEPhysics3D
    (n_x, n_y), (x_faces, y_faces), face, lossy_slices, _, terms, cores = _VARIANTS[variant]
    config = BoundaryConfig3D({'x_lo': x_faces, 'x_hi': x_faces, 'y_lo': y_faces, 'y_hi': y_faces, 'z_lo': 'pec',
                               'z_hi': 'pec'}, npml=_PML_CELLS)
    sides = config.npml_sides
    domain = Domain3D.from_widths(
        _padded((_CELL,) * n_x, sides['x_lo'], sides['x_hi']), _padded((_CELL,) * n_y, sides['y_lo'], sides['y_hi']),
        np.array(_Z_WIDTHS), sides, n_x * _CELL, n_y * _CELL, float(sum(_Z_WIDTHS)), boundary_config=config)
    domain.use_backend('cpu')
    physics = EMEPhysics3D(domain, wavelength=_WAVELENGTH, n_modes=n_modes)
    physics.set_excitation(face, 1)
    for layer in range(*lossy_slices):
        domain.materials.sigma_e[(*_core_cells(domain, cores[layer]), layer)] = _LOSSY_SIGMA
    physics.materials_changed(('sigma_e',))
    return physics, [physics.add_objective(*term) for term in terms]


def _core_cells(domain, core):
    return tuple(slice(origin + start, origin + stop) for origin, (start, stop) in zip((domain.ox, domain.oy), core))


def _base_permittivity(domain, cores):
    values = np.full(domain.grid.shape, _EPS[0])
    for layer, core in enumerate(cores):
        values[(*_core_cells(domain, core), layer)] = _EPS[1]
    return {name: values for name in ('eps_xx', 'eps_yy', 'eps_r')}


def _window_part(domain, y_cells, layers):
    """[(window slices, mask)] of the design cells: every window x cell, the y window cells and the z layers."""
    window = domain.physical_window()
    first = window[1].start
    box = (window[0], slice(first + y_cells[0], first + y_cells[1]), slice(*layers))
    return [(box, np.ones(tuple(part.stop - part.start for part in box), dtype=bool))]


def _design_gradient(variant, n_modes, rng):
    """Details of one variant: sum(dJ/d eps d) for a random integer direction d on every cross-section cell (PML and
    wall cells too) of the inner slices and all three arrays, vs the central difference of J."""
    (_, n_y), cores = _VARIANTS[variant][0], _VARIANTS[variant][-1]
    physics, objectives = _device(variant, n_modes)
    inner = (1, len(_Z_WIDTHS) - 1)
    physics.add_design_region(_window_part(physics.domain, (0, n_y), inner), *_EPS)
    base = _base_permittivity(physics.domain, cores)
    total = _objective_3d(physics, objectives, base)
    sensitivity = physics.eps_sensitivity()   # before the difference solves change the state
    gradient = physics._design_gradient       # {sections, block_solves, seconds, correction} of this solve
    direction = {name: np.zeros(values.shape) for name, values in base.items()}
    for values in direction.values():   # 0, 1 or 2 steps: a mean, so that J changes to first order
        values[:, :, slice(*inner)] = rng.integers(0, 3, values[:, :, slice(*inner)].shape)
    lower, upper = (_objective_3d(physics, objectives, {name: base[name] + sign * _STEP * direction[name]
                                                        for name in base}) for sign in (-1.0, 1.0))
    difference = (upper - lower) / (2.0 * _STEP)
    adjoint = float(sum(np.sum(sensitivity.cell_gradients[name] * direction[name]) for name in base))
    return {'n_modes': n_modes, 'objective': total, 'objective_error': abs(sensitivity.objective - total),
            'adjoint': adjoint, 'finite_difference': difference, 'sections': gradient['sections'],
            'block_solves': gradient['block_solves'], 'share_from_section_ends': gradient['correction'],
            'relative_error': abs(adjoint / difference - 1.0) if difference else math.inf}


def _outline_corners(values):
    """The outline's corners (6, 2) (z, x) [m] about the x centre and their derivatives (6, 2, 2)."""
    centre = 0.5 * _VARIANTS['lossy_walls_input_lo'][0][0] * _CELL
    half_width, middle = values
    (z_first, h_first), (z_last, h_last) = _OUTLINE_ENDS
    corners, slopes = [], np.zeros((6, 2, 2))
    for sign in (-1.0, 1.0):
        side = [(z_first, h_first), (middle, half_width), (z_last, h_last)]
        for position, (z, half) in enumerate(side if sign < 0.0 else side[::-1]):
            if position == 1:
                slopes[len(corners), 1, 0], slopes[len(corners), 0, 1] = sign, 1.0
            corners.append((z, centre + sign * half))
    return np.array(corners), slopes


def _outline_gradient():
    """Details of a shape region in the zx plane: dJ/d variables (the chain of the optimization study) vs central
    differences."""
    from ...core.shape_map import ShapeOutline
    variant = 'lossy_walls_input_lo'
    physics, objectives = _device(variant, _VARIANTS[variant][4][0])
    for name, values in _base_permittivity(physics.domain, _VARIANTS[variant][-1]).items():
        getattr(physics.domain.materials, name)[...] = values
    outline = ShapeOutline(('half_width', 'middle'), _OUTLINE_START, _OUTLINE_LOWER, _OUTLINE_UPPER, _outline_corners)
    region = physics.add_shape_region(_window_part(physics.domain, (4, 8), (2, 7)), outline, *_EPS)

    def solved(positions):
        region.set_density(positions)
        physics.materials_changed(region.array_names)
        return _objective_3d(physics, objectives, {})

    start = np.array(region.density)
    solved(start)
    sensitivity = physics.eps_sensitivity()
    adjoint = region.density_gradient(sum(region.gather(sensitivity.cell_gradients[name])
                                          for name in region.array_names))
    differences = []
    for index in range(start.size):
        values = []
        for sign in (-1.0, 1.0):
            moved = start.copy()
            moved[index] += sign * _OUTLINE_STEP
            values.append(solved(moved))
        differences.append((values[1] - values[0]) / (2.0 * _OUTLINE_STEP))
    differences = np.array(differences)
    return {'adjoint': adjoint.tolist(), 'finite_difference': differences.tolist(),
            'relative_error': float(np.max(np.abs(adjoint - differences)) / np.max(np.abs(differences)))}


def _check_gradient(results_by_name):
    """Every variant's relative error over its tolerance."""
    rng = np.random.default_rng(17)
    details, worst = {}, 0.0
    for variant, (*_, mode_counts, _, _) in _VARIANTS.items():
        for n_modes in mode_counts:
            try:
                entry = _design_gradient(variant, n_modes, rng)
            except RuntimeError as exc:   # the documented refusal of a cut through a degenerate pair
                if n_modes == mode_counts[-1] or 'lower n_modes by one' not in str(exc):
                    raise
                details[f'{variant}: refused at {n_modes} modes'] = str(exc)
                continue
            break
        details[variant] = entry
        worst = max(worst, max(entry['relative_error'], entry['objective_error']) / _GRADIENT_TOLERANCE)
    details['outline'] = _outline_gradient()
    worst = max(worst, details['outline']['relative_error'] / _OUTLINE_TOLERANCE)
    return {'measured': worst, 'expected': 0.0, 'error': worst, 'tolerance': 1.0, 'details': details}


# eme_3d_design_optimization: a 0.6 um and a 1.4 um guide (eps 4 in 2.25, 0.4 um high) along z in a pec box; the slab
# between them is the design (columns along y); one em_eme_3d physics per wavelength, the region on the first only
_BOX = (2.0e-6, 0.8e-6, 1.4e-6)
_CORE_Y = (0.2e-6, 0.6e-6)
_GUIDES = {'input_guide': (0.0, 0.3e-6, 0.6e-6), 'output_guide': (1.1e-6, 1.4e-6, 1.4e-6)}   # (z0, z1, x width)
_DESIGN_EPS = (2.25, 4.0)
_DESIGN_WAVELENGTHS = {'short': 1.5e-6, 'long': 1.6e-6}
_DESIGN_MODES = 12
_ITERATIONS = 5
_CLOSURE = 0.3            # (J_final - J0) / (1 - J0) at least (J <= 1: the mean of two power fractions)
_REGION = 'design'


def _design_spec():
    size_x, size_y, size_z = _BOX

    def box(name, z0, z1, width):
        return GeometrySpec(name, 'box', {'x0': 0.5 * (size_x - width), 'x1': 0.5 * (size_x + width), 'y0': _CORE_Y[0],
                                          'y1': _CORE_Y[1], 'z0': z0, 'z1': z1})

    physics = []
    for name, wavelength in _DESIGN_WAVELENGTHS.items():
        features = [FeatureSpec('ports', 'eme_ports'),
                    FeatureSpec('transmission', 'adjoint_objective',
                                params={'quantity': 'transmission_mode', 'mode_number': 1, 'weight': 0.5})]
        if not physics:
            features.append(FeatureSpec(_REGION, 'design_region', ['gap'], {
                'eps_min': _DESIGN_EPS[0], 'eps_max': _DESIGN_EPS[1], 'initial_density': 0.5,
                'filter_radius': 0.15e-6, 'extrude_axis': 'y'}))
        physics.append(PhysicsSpec(name, _TYPE_3D, settings={
            'wavelength': wavelength, 'n_modes': _DESIGN_MODES,
            **{f'bc_{axis}_{end}': 'pec' for axis in 'xy' for end in ('lo', 'hi')}}, features=features))
    return ModelSpec(
        title='Self-test: em_eme_3d design at two wavelengths',
        domain=DomainSpec(size_x=size_x, size_y=size_y, size_z=size_z),
        geometry=[*(box(name, *guide) for name, guide in _GUIDES.items()),
                  box('gap', _GUIDES['input_guide'][1], _GUIDES['output_guide'][0], _GUIDES['output_guide'][2])],
        materials=[MaterialSpec('cladding', properties={'eps_r': _DESIGN_EPS[0]}, selection=['all']),
                   MaterialSpec('core', properties={'eps_r': _DESIGN_EPS[1]}, selection=list(_GUIDES))],
        physics=physics, mesh=MeshSpec(mode='uniform', dx=100e-9),
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=OPTIMIZATION_STUDY, settings={'max_iterations': _ITERATIONS, 'tolerance': 1e-6,
                                                           'live_update_hz': 0.0}))


def _check_design(results_by_name):
    """Closure (J_final - J0) / (1 - J0) of the design_region history vs _CLOSURE."""
    results = results_by_name['design']
    history = results.result(next(iter(_DESIGN_WAVELENGTHS)), _REGION)
    objectives = np.asarray(history['series']['objective'], dtype=np.float64)
    closure = float((objectives[-1] - objectives[0]) / (1.0 - objectives[0])) if objectives[0] < 1.0 else math.nan
    error = max(0.0, _CLOSURE - closure) if math.isfinite(closure) else math.inf
    return {'measured': closure, 'expected': _CLOSURE, 'error': error, 'tolerance': 0.0,
            'details': {'objective_history': objectives.tolist(), 'n_variables': history['n_variables'],
                        'mask_plane': history['layout']['plane'],
                        'optimization': results.summary().get('optimization')}}


EME_DESIGN_3D_SELFTEST_CASES = (
    SelfTestCase(
        name='eme_3d_design_gradient',
        label='EME 3D: design gradient with few modes',
        description='CPU check of the exact design gradient of EMEPhysics3D (truncated_adjoint) without a model '
                    'run: 9 z slices of silicon-like guides (eps 12.25 in 2.25, 60 nm cells, 1.55 um) of changing '
                    'width, 6 to 9 kept modes from the real sparse eigensolver, design layers = every slice but '
                    'the two ports. lossy_walls_input_lo: 14 x 12 cells, pec x / pmc y walls, sigma_e in three '
                    'slices, mode 1 from lo, J = transmission_mode 1 + 0.5 reflection. square_cpml_input_hi: 12 x '
                    '12 cells in cpml faces of 3 cells, three slices of a square guide (degenerate mode pairs), '
                    'mode 1 from hi, J = transmission - 0.5 reflection_mode 1 (one more mode when the cut would '
                    'split a pair: the documented refusal). dJ/d eps_xx, eps_yy, eps_r along a random integer '
                    'direction on all cells of the design layers against the central difference of J (step 2^-11, '
                    'float32-exact), tolerance 1e-4 relative; details share_from_section_ends: the part the '
                    'reciprocity integrals alone would miss. outline: a shape_region body in the zx plane, dJ by '
                    'its two parameters against central differences, tolerance 1e-3 (float32 rounding of the '
                    'written cells). error = the largest deviation over its tolerance.',
        specs=lambda: {},
        check=_check_gradient,
        max_wall_time=300.0),
    SelfTestCase(
        name='eme_3d_design_optimization',
        label='EME 3D: two-wavelength design',
        description='Optimization study of em_eme_3d: a 0.6 um guide into a 1.4 um guide (eps 4 in 2.25, 0.4 um '
                    'high) along z in a 2 x 0.8 um pec box, 100 nm cells, 12 modes; the 0.8 um between them is a '
                    'design_region with one density per column along y (initial density 0.5, filter radius 150 '
                    'nm). J = the mean transmission into mode 1 at 1.5 and 1.6 um: one physics per wavelength, the'
                    f' region on the first only. At most {_ITERATIONS} L-BFGS-B iterations must close at least '
                    f'{_CLOSURE:g} of the gap 1 - J0. It pins the study loop (region shared by two physics, zx '
                    'mask, gradient sums), not accuracy.',
        specs=lambda: {'design': _design_spec()},
        check=_check_design,
        max_wall_time=300.0),
)
