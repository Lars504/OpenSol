"""Self-tests of em_fdfd_ez / em_fdfd_hz on triangle meshes (fem_fdfd: CPU closed forms of the eigen pencil and of the
driven point sources in a PML ring, model runs on the builtin mesher, the cuDSS LDL^T on the GPU); physics imports
inside the checks only."""
import math

import numpy as np

from ...core.constants import C0, EPS0, ETA0, MU0, TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import float_list, skip_without_cudss
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)
from .selftests_bor import _match
from .selftests_conical_fem import _cudss_comparison
from .selftests_modes_fem import _report, _sizing

_PHYSICS = 'em'
_TABLE = 'resonances'
_EIGEN_STUDY = EIGENFREQUENCY_STUDY

# ---- PEC box on triangles: 1.0 x 0.6 um; ez eps 2: k0^2 eps = kc^2 (m, n >= 1); hz eps_xx 2, eps_yy 3, mu 1: k0^2 =
# (m pi / a)^2 / eps_yy + (n pi / b)^2 / eps_xx (m, n >= 0, not both 0: pec walls are natural for H_z)
_BOX_SIZE = (1.0e-6, 0.6e-6)
_BOX_EZ_EPS = 2.0
_BOX_HZ_EPS = (2.0, 3.0)          # eps_xx, eps_yy
_BOX_TARGET = 1.0e-6              # m
_BOX_H = 50e-9
_BOX_RESONANCES = 8
_BOX_CHECKED = 5
_BOX_QUADRATIC_TOLERANCE = 1e-4   # relative k0
_BOX_LINEAR_TOLERANCE = 1e-2
_BOX_MAX_ORDER = 12
_BOX_LOSS = 0.02                  # -Im eps of the GPU case (complex symmetric pencil)

# ---- driven point sources in vacuum with a PML ring on every face: 2 x 2 um window, lambda 1 um, h = lambda / 14
_FREE_WINDOW = 2.0e-6
_FREE_WAVELENGTH = 1.0e-6
_FREE_H = 70e-9
_FREE_RING = (0.5e-6, 10)         # ring thickness [m], element layers
_FREE_RADII = (0.3e-6, 0.5e-6, 0.7e-6)
_FREE_ANGLES = (0.0, 0.9, 2.3, 4.0)   # rad
_FREE_TOLERANCE = 2e-2            # relative complex error against the Hankel closed form
_CURRENT = 1e-3                   # A (ez), V (hz magnetic current), A (hz dipole moment)

# ---- model runs: vacuum circular PEC disk (pec_domain = window box minus the circle), h = a / 10, quadratic
_DISK_RADIUS = 0.5e-6
_DISK_WINDOW = 1.1e-6
_DISK_TARGET = 0.6e-6
_DISK_RESONANCES = 4
_DISK_TOLERANCE = 2e-4            # relative k0
_DISK_MAX_ORDER = 8

# ---- model runs: vacuum / eps 6 layers across x (40 % of the period), Bloch phases on both axes, h = 30 nm, quadratic
_LAYER_CELL = (0.5e-6, 0.35e-6)
_LAYER_EPS = 6.0
_LAYER_FILL = 0.4
_LAYER_PHASES = (0.3, 0.2)        # k L / (2 pi) per axis
_LAYER_TARGET = 1.2e-6
_LAYER_TOLERANCE = 1e-4           # relative k0
# mode area where E jumps: hz, thin layer across a PEC box, eps |E|^2 largest just outside it
_SHEET_BOX = (1.0e-6, 0.5e-6)
_SHEET_THICKNESS = 60e-9
_SHEET_EPS = 12.0
_SHEET_BESIDE = 1e-9              # m from the layer: the point of the second area
_SHEET_TARGET = 1.04e-6
_SHEET_TOLERANCE = 3e-2           # relative area (node means mixing the sides of the layer: 0.59)

# ---- model runs: vacuum guide between two PEC walls (first mode only) with a lossy off-centre block: no radiation, so
# reflected + transmitted + absorbed = 1 and the ports carry the whole out-flow of its resonance
_WALLED_LENGTH = 4.2e-6
_WALLED_HEIGHT = 1.1e-6
_WALLED_LINES = {'left': 0.45e-6, 'middle': 1.3e-6, 'right': 3.7e-6}   # x of the port lines
_WALLED_BLOCK = (2.2e-6, 2.6e-6, 0.715e-6)   # x0, x1, height from the lower wall
_WALLED_MATERIAL = {'eps_r': 8.0, 'sigma_e': 300.0}
_WALLED_WAVELENGTH = 1.55e-6      # driven runs
_WALLED_TARGET = 1.433e-6         # eigen run (Q ~ 80)
_WALLED_H = 90e-9
_WALLED_POWER_TOLERANCE = 5e-3    # of the source power
_WALLED_PORT_TOLERANCE = 1e-2     # ports / out-flow
_ROUNDOFF_TOLERANCE = 1e-9


def _box_mesh():
    """Uniform triangles mesh (builtin mesher) of the empty box window."""
    from ...model.triangle_meshing import triangulate
    spec = ModelSpec(title='Self-test: FEM FDFD box', domain=DomainSpec(size_x=_BOX_SIZE[0], size_y=_BOX_SIZE[1]))
    return triangulate(spec, {}, sizing=_sizing(_BOX_H))


def _box_materials(n, polarization, loss=0.0):
    """FEMFDFDMaterials of the filled box (no PEC element)."""
    from .fem_fdfd import FEMFDFDMaterials
    if polarization == 'ez':
        eps = np.full(n, _BOX_EZ_EPS - 1j * loss, dtype=np.complex128)
    else:
        eps = np.zeros((n, 2, 2), dtype=np.complex128)
        eps[:, 0, 0], eps[:, 1, 1] = _BOX_HZ_EPS
    return FEMFDFDMaterials(eps=eps, mu=np.ones(n, dtype=np.complex128), pec=np.zeros(n, dtype=bool))


def _box_analytic(polarization):
    """Sorted exact k0 [rad/m] of the filled PEC box (module constants)."""
    (a, b), values = _BOX_SIZE, []
    for m in range(_BOX_MAX_ORDER + 1):
        for n in range(_BOX_MAX_ORDER + 1):
            if polarization == 'ez' and m and n:
                values.append(math.sqrt(((m * math.pi / a) ** 2 + (n * math.pi / b) ** 2) / _BOX_EZ_EPS))
            elif polarization == 'hz' and (m or n):
                values.append(math.sqrt((m * math.pi / a) ** 2 / _BOX_HZ_EPS[1] + (n * math.pi / b) ** 2
                                        / _BOX_HZ_EPS[0]))
    return sorted(values)


def _box_solve(mesh, polarization, degree, loss=0.0, eigen_solver=None):
    """EigenSolve of the filled PEC box (fem_fdfd directly) at the box target."""
    from .boundaries import BoundaryConfig
    from .fem_fdfd import assemble_fem_fdfd, fem_fdfd_layout, solve_fem_fdfd_resonances
    layout = fem_fdfd_layout(mesh, degree, BoundaryConfig('pec', 'pec', 'pec', 'pec'), polarization)
    system = assemble_fem_fdfd(layout, _box_materials(mesh.n_elements, polarization, loss),
                               2.0 * math.pi * C0 / _BOX_TARGET)
    return solve_fem_fdfd_resonances(system, _BOX_RESONANCES, eigen_solver=eigen_solver)


def _check_box(results_by_name):
    """ez / hz, quadratic and linear resonances of the PEC box vs the closed forms; no spurious one (quadratic)."""
    mesh = _box_mesh()
    k_target = 2.0 * math.pi / _BOX_TARGET
    normalized, details = {}, {'elements': int(mesh.n_elements)}
    for polarization in ('ez', 'hz'):
        analytic = _box_analytic(polarization)
        for degree, tolerance in ((2, _BOX_QUADRATIC_TOLERANCE), (1, _BOX_LINEAR_TOLERANCE)):
            solve = _box_solve(mesh, polarization, degree)
            computed = [resonance.omega.real / C0 for resonance in solve.resonances]
            worst, spurious = _match(computed, analytic, k_target, _BOX_CHECKED)
            key = f"{polarization} {'quadratic' if degree == 2 else 'linear'}"
            normalized[key] = worst / tolerance if not (spurious and degree == 2) else math.inf
            details[key] = {'computed_k0': float_list(sorted(computed)), 'worst_relative_error': worst,
                            'spurious': spurious, 'unknowns': solve.info['n_unknowns']}
    return _report(normalized, details)


def _check_box_cudss(results_by_name):
    """Lossy ez box: every SuperLU resonance matched by cudss / cudss_mixed; both LDL^T, cudss_mixed polished."""
    skipped = skip_without_cudss()
    if skipped is not None:
        return skipped
    mesh = _box_mesh()
    return _cudss_comparison(lambda eigen_solver=None: _box_solve(mesh, 'ez', 2, _BOX_LOSS, eigen_solver))


# ---- driven point sources ----
def _free_layout(polarization):
    """(layout, materials, omega) of the vacuum window with a PML ring on every face (pml_kappa_max 1: radiation)."""
    from ...model.triangle_meshing import triangulate
    from .boundaries import BoundaryConfig
    from .fem_fdfd import FEMFDFDMaterials, fem_fdfd_layout
    spec = ModelSpec(title='Self-test: FEM FDFD point sources',
                     domain=DomainSpec(size_x=_FREE_WINDOW, size_y=_FREE_WINDOW))
    width, layers = _FREE_RING
    mesh = triangulate(spec, {}, sizing=_sizing(_FREE_H, {face: width for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')},
                                                layers))
    config = BoundaryConfig('cpml', 'cpml', 'cpml', 'cpml')
    config.cpml_npml = layers
    config.cpml_kappa_max = 1.0
    config._validate()
    n = mesh.n_elements
    eps = np.ones(n, dtype=np.complex128) if polarization == 'ez' else np.broadcast_to(
        np.eye(2, dtype=np.complex128), (n, 2, 2)).copy()
    materials = FEMFDFDMaterials(eps=eps, mu=np.ones(n, dtype=np.complex128), pec=np.zeros(n, dtype=bool))
    return fem_fdfd_layout(mesh, 2, config, polarization), materials, 2.0 * math.pi * C0 / _FREE_WAVELENGTH


def _free_system(layout, materials, omega):
    """(system, SuperLU factor of its operator) of the driven pencil: one factor per polarization."""
    import scipy.sparse.linalg
    from .fem_fdfd import assemble_fem_fdfd
    system = assemble_fem_fdfd(layout, materials, omega)
    return system, scipy.sparse.linalg.splu(system.operator.tocsc())


def _check_point_sources(results_by_name):
    """ez line current E_z and H_y, hz magnetic line current H_z and x electric dipole H_z vs the Hankel closed forms
    (complex, relative) at several radii / angles around the window centre."""
    import scipy.special
    from .fem_fdfd import dipole_load, point_fields, point_load
    centre = 0.5 * _FREE_WINDOW
    k = 2.0 * math.pi / _FREE_WAVELENGTH
    normalized, details = {}, {}
    cases = {}
    layout, materials, omega = _free_layout('ez')
    cases['ez line current'] = (layout, _free_system(layout, materials, omega),
                                point_load(layout, (centre, centre), 1j * omega * MU0 * _CURRENT))
    layout, materials, omega = _free_layout('hz')
    hz_system = _free_system(layout, materials, omega)
    cases['hz magnetic current'] = (layout, hz_system,
                                    point_load(layout, (centre, centre), 1j * omega * EPS0 * _CURRENT))
    cases['hz x dipole'] = (layout, hz_system,
                            dipole_load(layout, materials, (centre, centre), (_CURRENT, 0.0)))
    for name, (layout, (system, factor), load) in cases.items():
        coefficients = layout.coefficients(factor.solve(np.asarray(load, dtype=np.complex128)))
        errors = []
        for radius in _FREE_RADII:
            for angle in _FREE_ANGLES:
                point = (centre + radius * math.cos(angle), centre + radius * math.sin(angle))
                fields = point_fields(system, coefficients, point)
                h0, h1 = scipy.special.hankel2(0, k * radius), scipy.special.hankel2(1, k * radius)
                if name == 'ez line current':
                    pairs = [(fields['ez'], omega * MU0 * _CURRENT / 4.0 * h0)]
                    if angle == 0.0:   # H_y = j k I H1^(2)(k r) / 4 on the +x ray
                        pairs.append((fields['hy'], 1j * k * _CURRENT * h1 / 4.0))
                elif name == 'hz magnetic current':
                    pairs = [(fields['hz'], omega * EPS0 * _CURRENT / 4.0 * h0)]
                elif abs(math.sin(angle)) > 0.2:   # (R p) . grad' G: H_z = j k M H1^(2)(k r) sin(phi) / 4
                    pairs = [(fields['hz'], 1j * k * _CURRENT * h1 * math.sin(angle) / 4.0)]
                else:                              # near the dipole axis (|H_z| small): not compared
                    pairs = []
                errors.extend(abs(measured - expected) / abs(expected) for measured, expected in pairs)
        worst = max(errors)
        normalized[name] = worst / _FREE_TOLERANCE
        details[name] = {'worst_relative_error': worst, 'unknowns': layout.n_unknowns}
    return _report(normalized, details)


# ---- model runs ----
def _disk_specs():
    """{'ez', 'hz': em_fdfd_<pol> eigenfrequency runs of the vacuum PEC disk on a triangles mesh, cpu backend}."""
    side, centre = _DISK_WINDOW, 0.5 * _DISK_WINDOW
    specs = {}
    for polarization in ('ez', 'hz'):
        settings = {'bc_x_lo': 'pec', 'bc_x_hi': 'pec', 'bc_y_lo': 'pec', 'bc_y_hi': 'pec',
                    'wavelength': _DISK_TARGET, 'discretization': 'quadratic'}
        spec = ModelSpec(
            title=f'em_fdfd_{polarization} on triangles: PEC disk cavity',
            domain=DomainSpec(size_x=side, size_y=side),
            geometry=[GeometrySpec('box', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': side, 'y1': side}),
                      GeometrySpec('disk', 'circle', {'cx': centre, 'cy': centre, 'r': _DISK_RADIUS}),
                      GeometrySpec('metal', 'difference', {'base': 'box', 'subtract': ['disk']})],
            physics=[PhysicsSpec(_PHYSICS, f'em_fdfd_{polarization}', settings=settings, features=[
                FeatureSpec(_TABLE, 'resonance_table', ['metal.disk']), FeatureSpec('wall', 'pec_domain', ['metal'])])],
            meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_DISK_RADIUS / 10.0)],
            study=StudySpec(type=_EIGEN_STUDY, settings={'n_resonances': _DISK_RESONANCES}))
        spec.solver_defaults.backend = 'cpu'
        specs[polarization] = spec
    return specs


def _disk_analytic(polarization):
    """Exact k0 [rad/m] of the vacuum PEC disk: zeros of J_n (E_z, TM) or J_n' (H_z, TE) over the radius."""
    import scipy.special
    zeros = scipy.special.jn_zeros if polarization == 'ez' else scipy.special.jnp_zeros
    return [zero / _DISK_RADIUS for order in range(_DISK_MAX_ORDER + 1) for zero in zeros(order, 4) if zero > 0.0]


def _check_disk(results_by_name):
    """Every table resonance of both runs matches a disk mode (relative k0), >= n - 1 rows, one snapshot per row;
    the selected disk holds all the energy (region_energy_fraction, the last column)."""
    normalized, details = {}, {}
    for polarization in ('ez', 'hz'):
        results = results_by_name[polarization]
        rows = results.result(_PHYSICS, _TABLE)['rows']
        computed = [2.0 * math.pi * float(row[2]) / C0 for row in rows]
        analytic = _disk_analytic(polarization)
        errors = [min(abs(value / reference - 1.0) for reference in analytic) for value in computed]
        labels = results.summary().get('snapshot_labels') or []
        for number, error in enumerate(errors, start=1):
            normalized[f'{polarization} resonance {number}'] = error / _DISK_TOLERANCE
        normalized[f'{polarization} row count'] = 0.0 if len(rows) >= _DISK_RESONANCES - 1 else math.inf
        normalized[f'{polarization} region'] = max(abs(row[-1] - 1.0) for row in rows) / 1e-9
        normalized[f'{polarization} snapshots'] = 0.0 if len(labels) == len(rows) else math.inf
        details[polarization] = {'computed_k0': float_list(computed), 'relative_errors': float_list(errors),
                                 'snapshot_labels': list(labels)}
    return _report(normalized, details)


def _layer_specs():
    """{'ez', 'hz': em_fdfd_<pol> eigenfrequency runs of the doubly periodic layer cell on a triangles mesh}."""
    size_x, size_y = _LAYER_CELL
    specs = {}
    for polarization in ('ez', 'hz'):
        settings = {f'bc_{face}': 'periodic' for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')}
        settings.update(wavelength=_LAYER_TARGET, bloch_kx=2.0 * math.pi * _LAYER_PHASES[0] / size_x,
                        bloch_ky=2.0 * math.pi * _LAYER_PHASES[1] / size_y)
        spec = ModelSpec(
            title=f'em_fdfd_{polarization} on triangles: periodic layers with Bloch phases',
            domain=DomainSpec(size_x=size_x, size_y=size_y),
            geometry=[GeometrySpec('layer', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _LAYER_FILL * size_x,
                                                          'y1': size_y})],
            materials=[MaterialSpec('high', properties={'eps_r': _LAYER_EPS}, selection=['layer'])],
            physics=[PhysicsSpec(_PHYSICS, f'em_fdfd_{polarization}', settings=settings,
                                 features=[FeatureSpec(_TABLE, 'resonance_table')])],
            meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=30e-9)],
            study=StudySpec(type=_EIGEN_STUDY, settings={'n_resonances': 4}))
        spec.solver_defaults.backend = 'cpu'
        specs[polarization] = spec
    specs['sheet'], specs['corner'] = _sheet_spec(), _corner_spec()
    return specs


def _corner_spec():
    """hz eigenfrequency run of a triangular prism in a PEC box, the mesh fine at its three corners."""
    corners = [(0.4e-6, 0.3e-6), (1.2e-6, 0.3e-6), (0.8e-6, 1.3e-6)]
    spec = ModelSpec(
        title='em_fdfd_hz on triangles: mode area with a sharp corner', domain=DomainSpec(size_x=1.6e-6, size_y=1.6e-6),
        geometry=[GeometrySpec('prism', 'polygon', {'points': corners})],
        materials=[MaterialSpec('high', properties={'eps_r': 12.0, 'sigma_e': 0.0}, selection=['prism'])],
        physics=[PhysicsSpec(_PHYSICS, 'em_fdfd_hz', settings={
            'wavelength': 1.589e-6, **{f'bc_{face}': 'pec' for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')}},
                             features=[FeatureSpec(_TABLE, 'resonance_table', params={'mode_volume': True})])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=100e-9,
                         size_points=[[x, y, 10e-9] for x, y in corners])],
        study=StudySpec(type=_EIGEN_STUDY, settings={'n_resonances': 1}))
    spec.solver_defaults.backend = 'cpu'
    return spec


def _sheet_spec():
    """hz eigenfrequency run of the thin layer in a PEC box with its mode area: table column and derived values (over
    the maximum and over the value at a point just outside the layer), and the integrals and the maximum behind it."""
    size_x, size_y = _SHEET_BOX
    settings = {f'bc_{face}': 'pec' for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')}
    energy = 'em_eps_xx*(em_ex_re**2 + em_ex_im**2) + em_eps_yy*(em_ey_re**2 + em_ey_im**2)'
    spec = ModelSpec(
        title='em_fdfd_hz on triangles: mode area of a thin layer', domain=DomainSpec(size_x=size_x, size_y=size_y),
        geometry=[GeometrySpec('layer', 'rectangle', {'x0': 0.5 * (size_x - _SHEET_THICKNESS), 'y0': 0.0,
                                                      'x1': 0.5 * (size_x + _SHEET_THICKNESS), 'y1': size_y}),
                  GeometrySpec('beside', 'point', {'x': 0.5 * (size_x - _SHEET_THICKNESS) - _SHEET_BESIDE,
                                                     'y': 0.5 * size_y})],
        materials=[MaterialSpec('high', properties={'eps_r': _SHEET_EPS}, selection=['layer'])],
        physics=[PhysicsSpec(_PHYSICS, 'em_fdfd_hz', settings=dict(settings, wavelength=_SHEET_TARGET), features=[
            FeatureSpec(_TABLE, 'resonance_table', params={'mode_volume': True})])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_SHEET_THICKNESS)],
        study=StudySpec(type=_EIGEN_STUDY, settings={'n_resonances': 1}),
        derived_values=[DerivedValueSpec('area', energy, [], 'mode_volume'),
                        DerivedValueSpec('area_beside', energy, [], 'mode_volume', point='beside'),
                        DerivedValueSpec('electric', energy, [], 'integral'),
                        DerivedValueSpec('magnetic', 'em_hz_re**2 + em_hz_im**2', [], 'integral'),
                        DerivedValueSpec('peak', energy, [], 'max'),
                        DerivedValueSpec('layer_share', energy, ['layer'], 'integral')])
    spec.solver_defaults.backend = 'cpu'
    return spec


def _sheet_areas(k0):
    """(int / max, int / value _SHEET_BESIDE outside the layer) [m^2] and (int over the layer) / int of eps |E|^2 of
    H_z = X(x) cos(pi y / b), X = cos(q x) in the layer and decaying to X' = 0 on the walls outside, at the resonance
    k0 [rad/m]."""
    size_x, size_y = _SHEET_BOX
    half, gap, k_y = 0.5 * _SHEET_THICKNESS, 0.5 * (size_x - _SHEET_THICKNESS), math.pi / size_y
    q, g = math.sqrt(_SHEET_EPS * k0 ** 2 - k_y ** 2), math.sqrt(k_y ** 2 - k0 ** 2)
    edge = math.cos(q * half)   # X at the outline
    inside, outside = math.sin(2.0 * q * half) / (4.0 * q), math.sinh(2.0 * g * gap) / (4.0 * g)
    layer = (k_y ** 2 * (0.5 * half + inside) + q ** 2 * (0.5 * half - inside)) / _SHEET_EPS
    gaps = (edge / math.cosh(g * gap)) ** 2 * (k_y ** 2 * (0.5 * gap + outside) + g ** 2 * (outside - 0.5 * gap))
    integral = size_y * (layer + gaps)
    peak = (k_y * edge) ** 2
    beside = (math.cosh(g * gap) / math.cosh(g * (gap - _SHEET_BESIDE))) ** 2
    return integral / peak, integral / peak * beside, size_y * layer / integral


def _layer_mismatch(polarization, k0, order):
    """cos(k_x L) minus the layer dispersion relation at k0 [rad/m] and k_y = (phase + order) 2 pi / L_y."""
    size_x, size_y = _LAYER_CELL
    k_y = 2.0 * math.pi * (_LAYER_PHASES[1] + order) / size_y
    q_low, q_high = (complex(eps * k0 ** 2 - k_y ** 2) ** 0.5 for eps in (1.0, _LAYER_EPS))
    ratio = q_high / q_low if polarization == 'ez' else q_high / q_low / _LAYER_EPS
    low, high = q_low * (1.0 - _LAYER_FILL) * size_x, q_high * _LAYER_FILL * size_x
    trace = np.cos(low) * np.cos(high) - 0.5 * (ratio + 1.0 / ratio) * np.sin(low) * np.sin(high)
    return math.cos(2.0 * math.pi * _LAYER_PHASES[0]) - float(trace.real)


def _check_layers(results_by_name):
    """Every table resonance brackets a zero of the layer dispersion relation within the tolerance on k0; the mode areas
    of the thin layer match the closed form at the computed k0, table column and derived value alike."""
    normalized, details = {}, {}
    for polarization in ('ez', 'hz'):
        rows = results_by_name[polarization].result(_PHYSICS, _TABLE)['rows']
        computed = [2.0 * math.pi * float(row[2]) / C0 for row in rows]
        for number, k0 in enumerate(computed, start=1):
            bracketed = any(_layer_mismatch(polarization, k0 * (1.0 - _LAYER_TOLERANCE), order)
                            * _layer_mismatch(polarization, k0 * (1.0 + _LAYER_TOLERANCE), order) < 0.0
                            for order in range(-3, 4))
            normalized[f'{polarization} resonance {number}'] = 0.0 if bracketed else math.inf
        normalized[f'{polarization} row count'] = 0.0 if len(rows) == 4 else math.inf
        details[polarization] = {'computed_k0': float_list(computed)}
    sheet = results_by_name['sheet']
    table, derived = sheet.result(_PHYSICS, _TABLE), sheet.summary()['derived']
    row = table['rows'][0]
    normalized['no corner warning on the sheet'] = math.inf if table.get('warnings') else 0.0
    warned = ' '.join(results_by_name['corner'].result(_PHYSICS, _TABLE).get('warnings', ()))
    normalized['corner warning on the prism'] = 0.0 if 'sharp corner' in warned else math.inf
    *exact, layer_share = _sheet_areas(2.0 * math.pi * float(row[2]) / C0)
    for name, reference in zip(('area', 'area_beside'), exact):
        normalized[f'mode {name}'] = abs(derived[name] / reference - 1.0) / _SHEET_TOLERANCE
    normalized['mode area of the table'] = 0.0 if float(row[-1]) == derived['area'] else math.inf
    # equal energies: int eps |E|^2 = eta_0^2 int |H|^2, times (k0 / k_setting)^2: the shown E takes the setting's
    integral = derived['magnetic'] * ETA0 ** 2 * (float(row[2]) * _SHEET_TARGET / C0) ** 2
    for name, value, reference in (('electric', derived['electric'], integral),
                                   ('peak', derived['peak'], integral / exact[0]),
                                   ('layer_share', derived['layer_share'], layer_share * integral)):
        normalized[f'{name} from the magnetic energy'] = abs(value / reference - 1.0) / _SHEET_TOLERANCE
    details['sheet'] = {**{name: derived[name] for name in ('area', 'area_beside', 'electric', 'peak', 'layer_share')},
                        'exact': float_list(exact), 'integral': integral, 'exact_share': layer_share}
    return _report(normalized, details)


def _walled_specs():
    """{'forward', 'backward': driven runs from the middle and the right line; 'eigen': loss budget run} of the walled
    guide, em_fdfd_ez on one and the same triangles mesh, cpu backend."""
    def spec_of(features, wavelength, study):
        x0, x1, height = _WALLED_BLOCK
        spec = ModelSpec(
            title='em_fdfd_ez on triangles: walled guide with a lossy block',
            domain=DomainSpec(size_x=_WALLED_LENGTH, size_y=_WALLED_HEIGHT),
            geometry=[GeometrySpec('block', 'rectangle', {'x0': x0, 'x1': x1, 'y0': 0.0, 'y1': height}),
                      *(GeometrySpec(name, 'line', {'x0': x, 'x1': x, 'y0': 0.0, 'y1': _WALLED_HEIGHT})
                        for name, x in _WALLED_LINES.items())],
            materials=[MaterialSpec('block', properties=dict(_WALLED_MATERIAL), selection=['block'])],
            physics=[PhysicsSpec(_PHYSICS, 'em_fdfd_ez', settings={
                'wavelength': wavelength, 'discretization': 'quadratic', 'bc_y_lo': 'pec', 'bc_y_hi': 'pec'},
                features=features)],
            meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_WALLED_H)],
            study=study)
        spec.solver_defaults.backend = 'cpu'
        return spec

    def monitor(line):
        return FeatureSpec(f'{line}_port', 'mode_monitor', [line])

    driven = StudySpec(type=STATIONARY_STUDY)
    return {
        'forward': spec_of([FeatureSpec('source', 'mode_source', ['middle']), monitor('left'), monitor('right')],
                           _WALLED_WAVELENGTH, driven),
        'backward': spec_of([FeatureSpec('source', 'mode_source', ['right'], params={'direction': 'negative'}),
                             monitor('middle')], _WALLED_WAVELENGTH, driven),
        'eigen': spec_of([monitor('left'), monitor('right'), FeatureSpec(_TABLE, 'resonance_table'),
                          FeatureSpec('budget', 'loss_budget')], _WALLED_TARGET,
                         StudySpec(type=_EIGEN_STUDY, settings={'n_resonances': 1}))}


def _check_walled(results_by_name):
    """Power sum, reciprocity and one-sidedness of the driven runs, the em_power_balance record, and the loss budget:
    its residual and each port rate, taken to the window edge (growth of a decaying mode along the guide: exp(kappa d /
    v_g)), against the out-flow."""
    def fraction(run, line, direction):
        series = results_by_name[run].result(_PHYSICS, f'{line}_port')['series']
        return float(series[f'fraction_{direction}'][0])

    records = [record for record in results_by_name['forward'].summary()['conservation']['checks']
               if record['check'] == 'em_power_balance']
    balance = records[0]
    transmitted, reflected = fraction('forward', 'right', 'positive'), fraction('forward', 'left', 'negative')
    absorbed = balance['terms']['absorbed_power']   # source power 1 W/m
    back = fraction('backward', 'middle', 'negative')
    table = results_by_name['eigen'].result(_PHYSICS, 'budget')
    row = dict(zip(table['columns'], table['rows'][0]))
    group_velocity = C0 * math.sqrt(1.0 - (C0 / float(row['frequency']) / (2.0 * _WALLED_HEIGHT)) ** 2)
    kappa = 2.0 * math.pi * float(row['linewidth'])
    distances = {'left': _WALLED_LINES['left'], 'right': _WALLED_LENGTH - _WALLED_LINES['right']}
    ports = sum(float(row[f'linewidth:{line}_port']) * math.exp(kappa * distance / group_velocity)
                for line, distance in distances.items())
    normalized = {
        'reflected + transmitted + absorbed': abs(transmitted + reflected + absorbed - 1.0) / _WALLED_POWER_TOLERANCE,
        'reciprocity': abs(back / transmitted - 1.0) / _ROUNDOFF_TOLERANCE,
        'wave behind the source': fraction('forward', 'left', 'positive') / _WALLED_POWER_TOLERANCE,
        'em_power_balance': balance['residual'] / _ROUNDOFF_TOLERANCE,
        'budget_residual': float(row['budget_residual']) / _ROUNDOFF_TOLERANCE,
        'ports against the out-flow': abs(ports / float(row['linewidth_out']) - 1.0) / _WALLED_PORT_TOLERANCE}
    return _report(normalized, {'transmitted': transmitted, 'reflected': reflected, 'absorbed': absorbed,
                                'transmitted_backward': back, 'q_factor': float(row['q_factor']),
                                'ports_over_out': ports / float(row['linewidth_out'])})


_DRIVEN_PROBE_OFFSET = 0.6e-6   # probe at (centre + offset, centre): the +x ray


def _driven_specs():
    """{'driven': em_fdfd_ez stationary run on triangles: a point current at the centre of a cpml-ringed vacuum window
    (pml_kappa_max 1, 12 element layers) with ez and hy probes on the +x ray, cpu backend}."""
    centre = 0.5 * _FREE_WINDOW
    probe = {'x': centre + _DRIVEN_PROBE_OFFSET, 'y': centre}
    settings = {'wavelength': _FREE_WAVELENGTH, 'pml_kappa_max': 1.0, 'pml_cells': 12, 'discretization': 'quadratic'}
    spec = ModelSpec(
        title='em_fdfd_ez on triangles: point current in vacuum',
        domain=DomainSpec(size_x=_FREE_WINDOW, size_y=_FREE_WINDOW),
        geometry=[GeometrySpec('source_point', 'point', {'x': centre, 'y': centre}),
                  GeometrySpec('probe_point', 'point', probe)],
        physics=[PhysicsSpec(_PHYSICS, 'em_fdfd_ez', settings=settings, features=[
            FeatureSpec('source', 'point_source', ['source_point'], params={'current': _CURRENT}),
            FeatureSpec('probe_ez', 'field_probe', ['probe_point'], params={'component': 'ez'}),
            FeatureSpec('probe_hy', 'field_probe', ['probe_point'], params={'component': 'hy'})])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_FREE_H)],
        study=StudySpec(type=STATIONARY_STUDY))
    spec.solver_defaults.backend = 'cpu'
    return {'driven': spec}


def _check_driven(results_by_name):
    """Probe phasors (abs, phase) of E_z and H_y at r on the +x ray vs (omega mu0 I / 4) H0^(2)(k r) and j k I
    H1^(2)(k r) / 4 (complex, relative)."""
    import scipy.special
    results = results_by_name['driven']
    k = 2.0 * math.pi / _FREE_WAVELENGTH
    omega = k * C0
    expected = {'probe_ez': omega * MU0 * _CURRENT / 4.0 * scipy.special.hankel2(0, k * _DRIVEN_PROBE_OFFSET),
                'probe_hy': 1j * k * _CURRENT / 4.0 * scipy.special.hankel2(1, k * _DRIVEN_PROBE_OFFSET)}
    normalized, details = {}, {}
    for name, reference in expected.items():
        result = results.result(_PHYSICS, name)
        measured = complex(result['series']['abs'][0] * np.exp(1j * result['series']['phase'][0]))
        error = abs(measured - reference) / abs(reference)
        normalized[name] = error / _FREE_TOLERANCE
        details[name] = {'measured': [measured.real, measured.imag], 'expected': [reference.real, reference.imag],
                         'relative_error': error}
    return _report(normalized, details)


FDFD_FEM_SELFTESTS = (
    SelfTestCase(
        name='em_fdfd_fem_pec_box',
        label='EM FDFD on triangles: PEC box resonances',
        description=(
            'CPU check of physics/em/fem_fdfd (no model run): a 1.0 x 0.6 um PEC box on a uniform '
            f'{_BOX_H * 1e9:g} nm triangles mesh (builtin mesher), shift-invert near {_BOX_TARGET * 1e6:g} um. ez: '
            f'eps {_BOX_EZ_EPS:g}, exact k0^2 eps = (m pi / a)^2 + (n pi / b)^2 (m, n >= 1, E_z = 0 on the walls); hz: '
            f'eps_xx {_BOX_HZ_EPS[0]:g}, eps_yy {_BOX_HZ_EPS[1]:g}, exact k0^2 = (m pi / a)^2 / eps_yy + (n pi / b)^2 / '
            'eps_xx (m, n >= 0 not both 0: pec walls natural for H_z). The '
            f'{_BOX_CHECKED} exact k0 nearest the target each matched within {_BOX_QUADRATIC_TOLERANCE:g} (quadratic) '
            f'/ {_BOX_LINEAR_TOLERANCE:g} (linear), no unmatched computed one in that band (quadratic). Pins the '
            'essential / natural walls per polarisation and the hz stiffness tensor eps_t / det eps_t.'),
        specs=lambda: {},
        check=_check_box,
        max_wall_time=120.0),
    SelfTestCase(
        name='em_fdfd_fem_point_sources',
        label='EM FDFD on triangles: point sources vs Hankel',
        description=(
            f'CPU check of physics/em/fem_fdfd driven loads (no model run): a {_FREE_WINDOW * 1e6:g} um vacuum window '
            f'with a {_FREE_RING[0] * 1e6:g} um PML ring of {_FREE_RING[1]} element layers on every face (kappa_max '
            f'1), quadratic, h = {_FREE_H * 1e9:g} nm, lambda = {_FREE_WAVELENGTH * 1e6:g} um, sources at the centre. '
            'Expected (complex, relative, at r = 0.3 / 0.5 / 0.7 um and four angles): ez line current E_z = (omega mu0 '
            'I / 4) H0^(2)(k r) and on the +x ray H_y = j k I H1^(2)(k r) / 4; hz magnetic current H_z = (omega eps0 '
            'K_m / 4) H0^(2)(k r); hz x-directed electric dipole H_z = j k M H1^(2)(k r) sin(phi) / 4 (angles with '
            f'|sin phi| > 0.2), each within {_FREE_TOLERANCE:g} (PML reflection). Pins the source '
            'signs and amplitudes (the Yee FDFD meanings), the in-plane recovery and the PML ring stretch.'),
        specs=lambda: {},
        check=_check_point_sources,
        max_wall_time=180.0),
    SelfTestCase(
        name='em_fdfd_fem_disk_model',
        label='EM FDFD on triangles: PEC disk model runs',
        description=(
            'Model runs of em_fdfd_ez and em_fdfd_hz on a triangles mesh (cpu backend, no gmsh): a vacuum PEC disk of '
            f'radius {_DISK_RADIUS * 1e6:g} um as the circle inside a pec_domain (window box minus the circle), h = a / '
            f'10, quadratic, eigenfrequency study ({_DISK_RESONANCES} resonances near {_DISK_TARGET * 1e6:g} um). '
            'Expected: every resonance_table row matches k0 a = a zero of J_n (ez) or J_n\' (hz), n <= '
            f'{_DISK_MAX_ORDER}, within {_DISK_TOLERANCE:g} relative, at least '
            f'{_DISK_RESONANCES - 1} rows, one snapshot per row, all energy in the selected disk. Pins create on '
            'triangles, element PEC masks (E_z = 0 on the closure, natural H_z on the curved isoparametric outline), '
            'resonance table and fem_field snapshots.'),
        specs=_disk_specs,
        check=_check_disk),
    SelfTestCase(
        name='em_fdfd_fem_bloch_cell',
        label='EM FDFD on triangles: Bloch cell of layers',
        description=(
            'Model runs of em_fdfd_ez and em_fdfd_hz on a triangles mesh (cpu backend) with all faces periodic: a '
            f'{_LAYER_CELL[0] * 1e6:g} x {_LAYER_CELL[1] * 1e6:g} um cell of vacuum and an eps {_LAYER_EPS:g} layer '
            f'({_LAYER_FILL:g} of the period along x, touching one side), Bloch phases k L / 2 pi = '
            f'{_LAYER_PHASES[0]:g} (x) and {_LAYER_PHASES[1]:g} (y), 4 resonances near {_LAYER_TARGET * 1e6:g} um. '
            'Expected: each k0 is a root of cos(k_x L) = cos a cos b - (p + 1 / p) sin a sin b / 2 (p = q2 / q1, hz: / '
            f'eps) at k_y + 2 pi n / L_y within {_LAYER_TOLERANCE:g} relative. Pins the matched mesh sides, the phases '
            'on faces and corners and the LU search of the general pencil. sheet: em_fdfd_hz in a PEC box with a '
            f'{_SHEET_THICKNESS * 1e9:g} nm layer of eps {_SHEET_EPS:g}, h = the layer thickness: operation '
            'mode_volume of eps |E|^2 (over the maximum, and over the value at a point just outside the layer: nearly '
            'the same) against the closed '
            f'form within {_SHEET_TOLERANCE:g}, equal to the mode_area of the resonance_table; the integral, the '
            'maximum and the integral over the layer against the magnetic energy, to the same tolerance. Pins the '
            'one-sided reads at an outline where E jumps. corner: the table of a prism whose largest energy density '
            'lies at a corner warns, that of the sheet does not.'),
        specs=_layer_specs,
        check=_check_layers),
    SelfTestCase(
        name='em_fdfd_fem_mode_ports',
        label='EM FDFD on triangles: mode ports and loss budget',
        description=(
            'Model runs of em_fdfd_ez on one triangles mesh (cpu backend): a vacuum guide between PEC walls '
            f'{_WALLED_HEIGHT * 1e6:g} um apart (one guided mode) with an off-centre block, eps '
            f"{_WALLED_MATERIAL['eps_r']:g} and {_WALLED_MATERIAL['sigma_e']:g} S/m, h = {_WALLED_H * 1e9:g} nm. "
            f'Driven at {_WALLED_WAVELENGTH * 1e6:g} um by a mode_source from either side: reflected + transmitted + '
            f'absorbed power = 1 within {_WALLED_POWER_TOLERANCE:g}, equal transmission both ways and '
            f'em_power_balance to {_ROUNDOFF_TOLERANCE:g}. Eigen run near {_WALLED_TARGET * 1e6:g} um with loss_budget: '
            f'budget_residual to {_ROUNDOFF_TOLERANCE:g}; nothing radiates, so the two port rates times exp(kappa d / v_g) (d = line to '
            f'window edge) are the out-flow within {_WALLED_PORT_TOLERANCE:g}. Pins the strip loads, the port '
            'normalisation, the monitor projection and the element budget.'),
        specs=_walled_specs,
        check=_check_walled),
    SelfTestCase(
        name='em_fdfd_fem_driven_model',
        label='EM FDFD on triangles: point current model run',
        description=(
            'Model run of em_fdfd_ez on a triangles mesh (cpu backend, stationary study): a 1 mA point current at the '
            f'centre of a {_FREE_WINDOW * 1e6:g} um vacuum window, cpml faces with pml_kappa_max 1 and 12 ring '
            f'layers, h = {_FREE_H * 1e9:g} nm, lambda = {_FREE_WAVELENGTH * 1e6:g} um; field probes ez and hy at '
            f'{_DRIVEN_PROBE_OFFSET * 1e6:g} um on the +x ray. Expected (abs and phase as one complex number): E_z = '
            '(omega mu0 I / 4) H0^(2)(k r), H_y = j k I H1^(2)(k r) / 4 within '
            f'{_FREE_TOLERANCE:g} relative. Pins create, the sparse_direct linear role on triangles, '
            'point_source / field_probe applies and the probe result.'),
        specs=_driven_specs,
        check=_check_driven),
    SelfTestCase(
        name='em_fdfd_fem_cudss',
        label='EM FDFD on triangles: cuDSS LDL^T factor',
        description=(
            'GPU (fem_fdfd directly): the em_fdfd_fem_pec_box ez pencil with a lossy eps (-Im = '
            f'{_BOX_LOSS:g}, complex symmetric) solved with the eigen factorization superlu, cudss and cudss_mixed: '
            'every SuperLU resonance matched to 1e-9 relative, both cuDSS factors LDL^T (D = I), '
            'cudss_mixed Rayleigh-polished; refinement steps, device bytes and the factor text recorded. Skipped '
            'without nvmath-python.'),
        specs=lambda: {},
        check=_check_box_cudss,
        backends=('gpu',)),
)
