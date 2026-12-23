"""Self-test of the implant and diffusion profiles (doping_profiles, feature doping_profile), no solve: dose and heat
equation of the closed forms, the window against its mirror images, polygons and discs, and the dose that a built model
holds on every mesh kind. The example analytic_implant_profile covers the run, the profile curves and a reused sweep
build. Registered by definition._selftest_cases."""
import math

import numpy as np

from ...model.schema import SelfTestCase
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec, SolverDefaultsSpec,
                           StudySpec)
from .selftests import _PHYSICS, _SETTINGS, DRIFT_DIFFUSION_TYPE_NAME, _silicon
from .selftests_statistics import _scaled

_NM = 1e-9
_DOSE = 1e17                                  # [1/m^2]
_RANGE, _STRAGGLE, _LATERAL, _HEAT = 100 * _NM, 30 * _NM, 20 * _NM, 30 * _NM
_SIZE, _DEPTH = (400 * _NM, 240 * _NM), 400 * _NM   # lateral sides of the test models, thickness of the silicon
_WINDOW = (80 * _NM, 200 * _NM)                     # along x (r); the 3D models also cut y at 120 nm


def _values(**changes):
    values = {'dopant': 'donors', 'process': 'implant', 'dose': _DOSE, 'surface_concentration': None,
              'projected_range': _RANGE, 'straggle': _STRAGGLE, 'lateral_straggle': _LATERAL,
              'diffusion_length': _HEAT, 'tail_fraction': 0.2, 'tail_length': 25 * _NM, 'lateral_ratio': 1.0}
    return {**values, **changes}


def _closed_forms(errors, tolerances):
    from .doping_profiles import CONSTANT_SOURCE, LIMITED_SOURCE, Placement, density, depth_profile, window_share
    from scipy.integrate import quad

    for name, values in (('implant', _values()), ('no_anneal', _values(diffusion_length=0.0)),
                         ('shallow', _values(projected_range=10 * _NM, tail_fraction=1.0)),
                         ('limited', _values(process=LIMITED_SOURCE))):
        total = quad(lambda s: float(depth_profile(s * _NM, values)) * _NM, 0.0, 1500.0, points=(100.0, 300.0),
                     epsabs=0.0, epsrel=1e-11, limit=200)[0]
        errors[f'dose_{name}'], tolerances[f'dose_{name}'] = abs(total / _DOSE - 1.0), 1e-9
    # heat equation in tau = D t = L^2 / 2: dN/dtau = d2N/ds2, and a tight surface
    depth, step = np.linspace(0.0, 300.0, 61) * _NM, 0.2 * _NM
    tau = 0.5 * _HEAT ** 2
    later, earlier = (depth_profile(depth, _values(diffusion_length=math.sqrt(2.0 * tau * factor)))
                      for factor in (1.001, 0.999))
    below, here, above = (depth_profile(np.abs(depth + shift), _values()) for shift in (-step, 0.0, step))
    curvature = (below - 2.0 * here + above) / step ** 2   # |s|: even about the surface
    rate = (later - earlier) / (0.002 * tau)
    errors['heat_equation'] = float(np.max(np.abs(rate - curvature)) / np.max(np.abs(curvature)))
    tolerances['heat_equation'] = 1e-4   # differences: 1e-6 (tau) and (step / width)^2 / 12 = 2e-6, round-off 1e-9
    # constant source: the dose per area, and circles about the window edge
    flat = Placement(1, 1, 0.0, (0,), ((0.0, 1e-6),))
    source = _values(process=CONSTANT_SOURCE, surface_concentration=1e25)
    total = quad(lambda s: float(density(flat, source, (0.0, -s * _NM))) * _NM, 0.0, 400.0, epsrel=1e-11)[0]
    errors['constant_dose'] = abs(total / (1e25 * _HEAT * math.sqrt(2.0 / math.pi)) - 1.0)
    edge = Placement(1, 1, 0.0, (0,), ((0.0, 1e-6),), np.array([[0.0, 5e-7]]))
    down, beside = (float(density(edge, source, point)) for point in ((5e-7, -4e-8), (5.4e-7, 0.0)))
    errors['constant_edge'] = abs(beside / down - 1.0)
    # the mirrored window holds its share of the region at every spread
    nodes, weights = np.polynomial.legendre.leggauss(80)
    at = 0.5 * (nodes + 1.0)
    strip = Placement(1, 1, 0.0, (0,), ((0.0, _SIZE[0]),), np.array([_WINDOW]))
    for spread in (30 * _NM, 200 * _NM, 900 * _NM, 1100 * _NM):
        mean = 0.5 * float(weights @ np.broadcast_to(window_share(strip, [at * _SIZE[0]], spread), at.shape))
        errors[f'strip_{spread / _NM:.0f}'] = abs(mean * _SIZE[0] / (_WINDOW[1] - _WINDOW[0]) - 1.0)
    # discs against the image of a fine polygon of the same area
    turns = np.linspace(0.0, 2.0 * math.pi, 1441)[:-1]
    scale = math.sqrt(2.0 * math.pi / (1440 * math.sin(2.0 * math.pi / 1440)))
    circle = 100 * _NM * scale * np.column_stack([np.cos(turns), np.sin(turns)])
    from ...core.blurred_mask import blurred_image
    radius = np.linspace(0.0, 250.0, 26) * _NM
    disc = Placement(1, 1, 0.0, (0,), ((0.0, 1e-6),), np.array([[0.0, 100 * _NM]]), axisymmetric=True)
    errors['disc'] = float(np.max(np.abs(window_share(disc, [radius], 25 * _NM)
                                         - blurred_image([circle], 25 * _NM, radius, 0.0))))
    for name in errors:
        tolerances.setdefault(name, 1e-9)
    tolerances['disc'] = 1e-5   # the polygon's corners stand 1e-6 of the radius off the circle


def _model(kind, axisymmetric=False, cell=10 * _NM):
    """p silicon with an implant through a window on its top; contact at the bottom."""
    three_d = kind.endswith('3d') or kind == 'tetrahedra'
    size = {'size_x': _SIZE[0], 'size_y': _SIZE[1] if three_d else _DEPTH, 'size_z': _DEPTH if three_d else None}
    window = {'x0': _WINDOW[0], 'x1': _WINDOW[1], 'y0': 0.0, 'y1': 120 * _NM}
    body = {'x0': 0.0, 'x1': _SIZE[0], 'y0': 0.0, 'y1': _SIZE[1]}
    if three_d:
        objects = [GeometrySpec('opening', 'box', {**window, 'z0': _DEPTH - 20 * _NM, 'z1': _DEPTH}),
                   GeometrySpec('body', 'box', {**body, 'z0': 0.0, 'z1': 20 * _NM})]
    else:
        objects = [GeometrySpec('opening', 'rectangle', {**window, 'y0': _DEPTH - 20 * _NM, 'y1': _DEPTH}),
                   GeometrySpec('body', 'rectangle', {**body, 'y1': 20 * _NM})]
    params = {name: value for name, value in _values(tail_fraction=0.0, window='opening').items() if value is not None}
    settings = {**_SETTINGS, **({'geometry': 'axisymmetric'} if axisymmetric else {})}
    mesh = MeshSpec(name='mesh', kind=kind.removesuffix('_3d'), mode='uniform', dx=cell)
    return ModelSpec(
        title=f'Self-test: implant on {kind}', domain=DomainSpec(**size), geometry=objects, materials=[_silicon(1e-6)],
        physics=[PhysicsSpec(_PHYSICS, DRIFT_DIFFUSION_TYPE_NAME, settings=settings, features=[
            FeatureSpec('implant', 'doping_profile', ['all'], params),
            FeatureSpec('contact', 'ohmic_contact', ['body'], {'voltage': 0.0})])],
        meshes=[mesh], solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type='stationary'))


def _held_dose(session, axisymmetric):
    """Donors [atoms, per metre of depth in 2D] that the built model holds."""
    solver = session.sim.physics[_PHYSICS]
    system = solver.system
    if hasattr(system, 'doping_parts'):
        return float(system.doping_parts[0] @ system.cell_area)
    mesh = solver.domain.mesh
    if mesh.points.shape[1] == 3:
        corners = mesh.points[mesh.tets]
        measure = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6.0
    else:
        measure = mesh.areas() * (2.0 * math.pi * mesh.centroids()[:, 0] if axisymmetric else 1.0)
    return float(system.element_doping[0] @ measure)


def _built_doses(errors, tolerances):
    from ...model.builder import build

    width = _WINDOW[1] - _WINDOW[0]
    ring = math.pi * (_WINDOW[1] ** 2 - _WINDOW[0] ** 2)
    cases = (('tensor', False, width, 10 * _NM, 1e-4), ('triangles', False, width, 10 * _NM, 5e-4),
             ('tensor', True, ring, 10 * _NM, 1e-4), ('triangles', True, ring, 10 * _NM, 5e-4),
             ('tensor_3d', False, width * 120 * _NM, 20 * _NM, 1e-4),
             ('tetrahedra', False, width * 120 * _NM, 20 * _NM, 1e-3))
    for kind, axisymmetric, area, cell, tolerance in cases:
        warnings = []
        session = build(_model(kind, axisymmetric, cell),
                        log=lambda level, message: warnings.append(message) if level == 'warning' else None)
        name = f"built_{kind}{'_rz' if axisymmetric else ''}"
        errors[name] = abs(_held_dose(session, axisymmetric) / (_DOSE * area) - 1.0)
        tolerances[name] = tolerance
        errors[f'{name}_warnings'] = float(sum('thick' in text for text in warnings))
        tolerances[f'{name}_warnings'] = 0.5


def _printed_square(side, blur) -> float:
    """Area where the blurred image c(x) c(y) of a square is above 1/2, c(x) = ndtr(x / blur) - ndtr((x - side) /
    blur)."""
    from scipy.integrate import quad
    from scipy.optimize import brentq
    from scipy.special import ndtr

    width = side / blur

    def cut(x):
        return float(ndtr(x) - ndtr(x - width))

    def end(level):
        return brentq(lambda x: cut(x) - level, -1.0, 0.5 * width)

    start = end(0.5 / cut(0.5 * width))   # the outline on the middle line
    quarter = quad(lambda x: 0.5 * width - end(min(0.5 / cut(x), cut(0.5 * width))), start, 0.5 * width, limit=200)[0]
    return 4.0 * quarter * blur ** 2


def _built_windows(errors, tolerances):
    """3D windows other than a box under the top face: a printed shape, and a box on a side face."""
    from ...model.builder import build
    from ...model.fab_layout import object_region
    from ...model.geometry import resolve_geometry
    from ...model.polygon_booleans import rings_area

    for name in ('printed', 'side'):
        spec = _model('tensor_3d', cell=20 * _NM)
        x, z = ((80 * _NM, 200 * _NM), (380 * _NM, 400 * _NM)) if name == 'printed' else (
            (0.0, 20 * _NM), (160 * _NM, 280 * _NM))
        spec.geometry[0] = GeometrySpec('opening', 'box', {'x0': x[0], 'x1': x[1], 'y0': 60 * _NM, 'y1': 180 * _NM,
                                                           'z0': z[0], 'z1': z[1]})
        params, area = spec.physics[0].features[0].params, (120 * _NM) ** 2
        if name == 'printed':
            spec.geometry.append(GeometrySpec('resist', 'printed', {'inputs': ['opening'], 'blur': 20 * _NM,
                                                                   'tolerance': 0.02 * _NM}))
            params['window'] = 'resist'
        else:
            params['surface'] = 'x_lo'
        session = build(spec, log=lambda level, message: None)
        if name == 'printed':
            shapes = resolve_geometry(spec, {})
            area = rings_area(object_region(shapes, 'resist', 0.1 * _NM))
            # first order in the outline tolerance: 3.6e-3 at blur / 50, 1.7e-4 at the blur / 1000 used here
            errors['printed_area'] = abs(area / _printed_square(120 * _NM, 20 * _NM) - 1.0)
            tolerances['printed_area'] = 5e-4
        errors[f'built_{name}'] = abs(_held_dose(session, False) / (_DOSE * area) - 1.0)
        tolerances[f'built_{name}'] = 1e-4


def _refusals(errors, tolerances):
    from ...model.validate import validate

    def problems(change):
        spec = _model('tensor')
        change(spec.physics[0].features[0].params)
        return [issue for issue in validate(spec) if issue.level == 'error']

    cases = {'refused_no_dose': lambda params: params.pop('dose'),
             'refused_no_straggle': lambda params: params.update(straggle=0.0, diffusion_length=0.0),
             'refused_z_surface': lambda params: params.update(surface='z_hi'),
             'refused_window': lambda params: params.update(window='nothing')}
    for name, change in cases.items():
        errors[name], tolerances[name] = float(not problems(change)), 0.5
    errors['accepted'], tolerances['accepted'] = float(bool(problems(lambda params: None))), 0.5


def _check(results_by_name):
    """See the case description."""
    errors, tolerances = {}, {}
    _closed_forms(errors, tolerances)
    _built_doses(errors, tolerances)
    _built_windows(errors, tolerances)
    _refusals(errors, tolerances)
    return _scaled(errors, tolerances)


DOPING_PROFILE_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_doping_profiles',
        label='Drift-diffusion: implanted and diffused doping profiles',
        description=('Closed forms: the depth integral of implants (with tail, without anneal, beside the surface) and '
                     'of a limited source is the dose (1e-9), an anneal obeys the heat equation (1e-4, finite '
                     'differences), a constant source holds N_s L sqrt(2 / pi); a mirrored window keeps its area at '
                     'every spread (1e-9), a blurred disc equals the image of a fine polygon (1e-5). Built models '
                     '(planar and axisymmetric tensor cells and triangles, voxels, tetrahedra; also through a '
                     'printed window, whose area is checked against the closed-form image, and a side face; no '
                     'solve) hold dose x window area within their mesh error; missing inputs and a wrong surface '
                     'or window are refused. '
                     'Largest error over its own tolerance, mapped onto 1e-9.'),
        specs=lambda: {}, check=_check),
)
