"""Model features of em_fdtd_3d for Gaussian and focused beams (gaussian_beam3d.BeamSource3D): params, apply, result,
validation (placement, mirrors, a vacuum estimate of the window truncation) and memory estimates; it holds
BEAM_FEATURES, which definition.py appends to its features."""
import math

from ...core.constants import C0, ETA0
from ...core.domain import containing_cell
from ...core.memory_estimate import FLOAT32_BYTES, MemoryEstimate
from ...core.mirror import MIRROR_SIGNS
from ...model.schema import FeatureType, Issue, Param, feature_path, refusal_issue
from ...solvers.sparse_direct import scipy_available
from ..em.definition_common import object_result, source_time_kwargs
from .boundaries3d import AXES, judged_check
from .definition_sources3d import _FLOAT32_FIELDS, domain_sizes, face_types, plane_cells, window_axes
from .gaussian_beam3d import (HOST_BYTES_PER_POINT, MAX_RAY_ANGLE_DEG, MIRROR_BEAM_CONSEQUENCE,
                              PERIODIC_BEAM_CONSEQUENCE, RAY_ANGLE_CONSEQUENCE, RIM_WARN_LEVEL,
                              beam_frame, beam_profile, beam_source_result_3d, estimated_rim_level, mirror_issue,
                              paraxial_issue, ray_angle_issue)
from .mode_ports3d import port_axes
from .tfsf3d import PLANE_WAVE_DIRECTIONS

_MAX_TILT_DEG = 85.0          # tilt_angle param maximum (the ray-angle check refuses tilt + spread >= 80 deg)
_FOCUSED_RIM_SAMPLES = 65     # coarser validation estimate of the focused beam (Debye quadrature per point)
_FOCUSED_GRID_SAMPLES = 21

# ---- params ----
_LEADING_PARAMS = (
    Param('direction', 'choice', '+z', label='Direction', choices=PLANE_WAVE_DIRECTIONS,
          choice_labels=tuple((name, f'Toward {name}') for name in PLANE_WAVE_DIRECTIONS),
          tip='Main direction in which the beam leaves its source plane. The plane is perpendicular to this axis.',
          help='Normal of the source plane and the side the beam leaves it toward (tilt_angle 0: the beam axis); '
               'periodic axes are refused unless overridden (model_check): the period images are an array of beams.'),
    Param('position', 'float', 0.0, label='Source plane position', unit='m',
          tip='Coordinate of the source plane along the direction axis, from the lower domain edge. The beam exists '
              'only downstream of it.',
          help='Plane coordinate along the direction axis: the containing cell is the first total-field layer '
               '(one-sided TFSF plane over the physical window, nothing injected in the CPML); its interface needs a '
               'scattered-field cell upstream, so not in the outermost window cell on the upstream side. Keep the '
               'layers on both sides in one uniform isotropic lossless medium where the beam is lit (the build '
               'warns otherwise; the beam is that of the medium where its axis crosses the plane).'),
    Param('focus_x', 'float', None, label='Focus x', unit='m', optional=True,
          tip='x of the focus (the waist centre). Leave empty for the middle of the domain (or the source plane when '
              'x is the direction axis).',
          help='Focus (waist centre) x [m]; empty = the domain centre across the beam, the source plane position '
               'along it. It may lie upstream of the plane (a diverging beam) or anywhere downstream.'),
    Param('focus_y', 'float', None, label='Focus y', unit='m', optional=True,
          tip='y of the focus (the waist centre). Leave empty for the middle of the domain (or the source plane when '
              'y is the direction axis).',
          help='Focus y [m]; empty as focus_x.'),
    Param('focus_z', 'float', None, label='Focus z', unit='m', optional=True,
          tip='z of the focus (the waist centre). Leave empty for the middle of the domain (or the source plane when '
              'z is the direction axis).',
          help='Focus z [m]; empty as focus_x.'),
    Param('tilt_angle', 'float', 0.0, label='Tilt angle', unit='deg', min=0.0, max=_MAX_TILT_DEG,
          tip='Angle between the beam axis and the source plane normal: 0 is straight along the direction, 8 to 15 '
              'is typical for a grating coupler.',
          help='theta between the beam axis k and the plane normal (gaussian_beam3d header); the beam axis passes '
               f'through the focus. tilt + the angular spread (gaussian 2 atan(2 / (k w0)), focused asin(NA / n)) '
               f'must stay below {MAX_RAY_ANGLE_DEG:g} deg (error unless overridden: model_check). The '
               'one-sided launch is exact for any tilt, but '
               'the Yee grid disperses oblique waves more: resolve lambda / n with >= 20 cells for tilts > 30 deg.'),
    Param('tilt_azimuth', 'float', 0.0, label='Tilt azimuth', unit='deg',
          tip='Direction in the source plane toward which the beam tilts, from the first transverse axis toward the '
              'second (for a z plane: 0 tilts toward +x, 90 toward +y).',
          help='phi in the source plane from +u toward +v, (u, v) = the cyclic transverse axes of the direction axis '
               '(x: (y, z), y: (z, x), z: (x, y)). With a mirror face across the beam, tilt within the mirror plane '
               'only.'),
    Param('polarization_angle', 'float', 0.0, label='Polarization angle', unit='deg',
          tip='Direction of the electric field around the beam axis: 0 lies in the tilt plane (p, TM), 90 '
              'perpendicular to it (s, TE). At tilt 0, 0 points E along the first transverse axis.',
          help='psi from e_p (in the plane of the normal and k) toward e_s (normal to it): pol = cos(psi) e_p + '
               'sin(psi) e_s; tilt 0: psi = 0 is E along +u, psi = 90 along +v. Linear polarization only.'),
)
_TRAILING_PARAMS = (
    Param('waveform', 'choice', 'gaussian', label='Waveform', choices=('gaussian', 'cw'),
          choice_labels=(('gaussian', 'Gaussian pulse'), ('cw', 'Continuous wave')),
          tip='Time shape of the source: a short pulse for spectra, or one steady wavelength.',
          help='gaussian (sin carrier, gaussian envelope) or cw; the complex beam profile is driven by the carrier '
               'and its cos quadrature, so no ricker.'),
    Param('wavelength', 'float', 1.55e-6, label='Wavelength', unit='m', min=0.0, min_exclusive=True,
          tip='Vacuum wavelength of the source, entered in metres (1.55e-6 for 1550 nm). The beam shape is computed '
              'at this wavelength.',
          help='Vacuum carrier wavelength C0 / f0: the beam profile (waist, focus, polarization) is exact there; the '
               'other frequencies of a pulse carry the same transverse profile, so their waist and focus drift by '
               'O(bandwidth).'),
    Param('bandwidth', 'float', 0.3, label='Relative bandwidth', unit='1', min=0.0, min_exclusive=True,
          visible_if=(('waveform', ('gaussian',)),),
          tip='Spectral width of the pulse as a fraction of the centre frequency; 0.1 to 0.3 is typical.',
          help='Spectral width / f0; above 0.6 the build warns (quadrature partner, DC part). Off f0 the launch is '
               'still one-sided only to O(bandwidth) (the profile is that of f0).'),
    Param('power', 'float', 1.0, label='Beam power', unit='W', min=0.0, min_exclusive=True,
          tip='Power the beam carries through its source plane. Fields grow with its square root, so 1 is the usual '
              'choice.',
          help='Power a flux plane just downstream in the plane medium reads at f0 (discrete Yee flux of the injected '
               'window, unfolded over transverse mirror faces; cw: time average after the ramp, gaussian: '
               'power_per_cw). Only the part inside the window is injected (see the rim level of the result).'),
)
_GAUSSIAN_PARAMS = _LEADING_PARAMS + (
    Param('waist_radius', 'float', 2e-6, label='Waist radius', unit='m', min=0.0, min_exclusive=True,
          tip='Radius of the beam at its focus, where the field falls to 37 % of its peak (1/e). A fibre mode at '
              '1550 nm is about 5e-6.',
          help='w0, the 1/e field radius at the focus (intensity 1/e^2 radius), in the plane medium (index n of the '
               'axis crossing cell): z_R = pi n w0^2 / lambda0. Paraxial field with first-order longitudinal terms '
               '(errs ~ 1 / (k w0)^2; warns below one wavelength in the medium: use the focused beam source).'),
) + _TRAILING_PARAMS
_FOCUSED_PARAMS = _LEADING_PARAMS + (
    Param('numerical_aperture', 'float', 0.5, label='Numerical aperture', unit='1', min=0.0, min_exclusive=True,
          tip='Numerical aperture of the focusing lens; it must be below the refractive index at the source plane.',
          help='NA = n sin(theta_max) in the source plane medium (index n of the axis crossing cell), strictly below '
               'n (the build refuses NA >= n). Richards-Wolf / Debye field of an aplanatic lens: a filled pupil gives '
               'an Airy focus of FWHM ~ 0.5 lambda0 / NA whose side lobes reach far across the plane (lower '
               'fill_factor, widen the domain or move the plane toward the focus).'),
    Param('fill_factor', 'float', 1.0, label='Pupil fill factor', unit='1', min=0.0, min_exclusive=True,
          tip='Beam width over the lens aperture: about 1 fills it, smaller underfills it (a softer, Gaussian-like '
              'focus that fits a smaller domain).',
          help='f0 = Gaussian waist of the beam entering the lens / pupil radius: pupil field exp(-(sin theta / (f0 '
               'sin theta_max))^2) sqrt(cos theta) (em.bor_focused_beam header). Small f0: a Gaussian focus of '
               'effective NA ~ f0 NA. Typical 0.5 to 2.'),
) + _TRAILING_PARAMS

_COMMON_TEXT = ('Injected as a one-sided total-field / scattered-field plane across the physical window (equivalent '
                'E and H surface currents at the Yee positions of the cell layer containing position, on graded '
                'meshes too): total field from that layer downstream, nothing upstream at the source wavelength. The '
                'focus (waist centre) and the tilted axis are free; the profile is evaluated once before the first '
                'step in the medium where its axis crosses the plane (metal: an error; anisotropic: an error unless '
                'overridden, then eps along the polarisation; lossy: a warning), scaled '
                'to power by the discrete flux it carries, and should fit the window: field on the window rim above '
                f'{RIM_WARN_LEVEL:g} of its peak on the plane warns (the cut beam carries the full power, but its edge '
                'diffracts; validation checks a vacuum estimate). Refused unless overridden (model_check): periodic '
                'axes (an array of beams), and a transverse mirror face without the beam axis '
                'in its plane and E along its normal (antisymmetric) or in it (symmetric). Result table (one row): '
                'plane_index, plane_impedance [Ohm], wavelength_in_medium [m], rayleigh_range [m] (NaN focused), '
                'spread_angle [deg], rim_level, focus_field [V/m] (peak |E| at the focus of the homogeneous beam at '
                'the source amplitude); extras wavelength, power, profile.')
_GAUSSIAN_TEXT = ('Gaussian beam of waist radius w0 (paraxial, with the first-order longitudinal fields; exact Gouy '
                  'phase and curvature), e.g. a fibre mode onto a grating coupler. ' + _COMMON_TEXT)
_FOCUSED_TEXT = ('Vectorial focused beam of an aplanatic lens (Richards-Wolf / Debye integrals with a Gaussian pupil: '
                 'numerical_aperture, fill_factor; scipy on the host at build), exact for any NA below the plane '
                 'index, e.g. a microscope focus on a sample. ' + _COMMON_TEXT)


# ---- apply ----
def resolved_focus(values, sizes):
    """(x, y, z) focus [m]: an empty focus_* is the domain centre across the beam, the plane position along it."""
    axis = AXES.index(values['direction'][1])
    focus = []
    for index, name in enumerate(AXES):
        value = values[f'focus_{name}']
        if value is None:
            value = values['position'] if index == axis else 0.5 * float(sizes[index])
        focus.append(float(value))
    return tuple(focus)


def _beam_kwargs(values, profile, sizes):
    kwargs = dict(profile=profile, tilt_angle=values['tilt_angle'], tilt_azimuth=values['tilt_azimuth'],
                  polarization_angle=values['polarization_angle'], power=values['power'],
                  focus=resolved_focus(values, sizes), **source_time_kwargs(values))
    if profile == 'gaussian':
        kwargs['waist_radius'] = values['waist_radius']
    else:
        kwargs.update(numerical_aperture=values['numerical_aperture'], fill_factor=values['fill_factor'])
    return kwargs


def _apply_beam(profile):
    def apply(ctx, solver, feature_spec, values, selection):
        domain = solver.domain
        # an NA >= 1 has no beam in vacuum: validation skips its ray angle, so the build reports for itself
        judged = profile == 'gaussian' or values['numerical_aperture'] < 1.0
        return solver.add_beam_source(values['direction'], values['position'],
                                      model_check=judged_check(domain) if judged else None,
                                      **_beam_kwargs(values, profile, (domain.size_x, domain.size_y, domain.size_z)))
    return apply


# ---- validation (CPU) ----
def _window_bounds(sizes, axes, axis):
    """(lo, hi) [m] of the physical window along axis: the mesh window cell edges, else [0, size]."""
    if axes is None:
        return 0.0, float(sizes[axis])
    edges, first, last = axes[axis]
    return float(edges[first]), float(edges[last + 1])


def _window_cell_width(sizes, axes, axis, side):
    """Width [m] of the window's outermost cell on `side` of axis (a 1e-3 domain fraction without a mesh)."""
    if axes is None:
        return 1e-3 * float(sizes[axis])
    edges, first, last = axes[axis]
    cell = first if side == 'lo' else last
    return float(edges[cell + 1] - edges[cell])


def _validate_beam(profile):
    def validate(vctx, physics_spec, feature_spec, values):
        return _beam_issues(vctx, physics_spec, feature_spec, values, profile)
    return validate


def _beam_issues(vctx, physics_spec, feature_spec, values, profile):
    """EMPhysics3D.add_beam_source's rules (placement, periodic axes, mirror parity) and BeamSource3D's checks on a
    vacuum plane (ray angle, paraxial waist, window truncation: the build redoes them in the actual plane medium)."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if profile == 'focused' and not scipy_available():
        issues.append(Issue('error', path, 'the focused beam evaluates its Debye integrals with scipy on the host: '
                                           'pip install scipy'))
    faces = face_types(physics_spec)
    periodic = [axis for axis in AXES if faces[f'{axis}_lo'] == 'periodic']
    if periodic:
        issues.append(refusal_issue(vctx.spec, path, f"axis {', '.join(periodic)} is periodic: a beam source needs "
                                    'open faces across and along it (the period images would make an array of beams); '
                                    'make them cpml (a grating coupler is simulated with a finite grating)',
                                    PERIODIC_BEAM_CONSEQUENCE))
    sizes = domain_sizes(vctx)
    if sizes is None:
        return issues
    axis_name, sign = values['direction'][1], (1 if values['direction'][0] == '+' else -1)
    axis = AXES.index(axis_name)
    if not 0.0 <= values['position'] <= sizes[axis]:
        issues.append(Issue('error', path, f"position {values['position']:.6g} m lies outside the domain along "
                                           f'{axis_name} [0, {sizes[axis]:.6g}] m'))
        return issues
    axes = window_axes(vctx.mesh)
    if axes is not None:
        edges, first, last = axes[axis]
        cell = containing_cell(values['position'], edges, first, last)
        if (sign > 0 and cell <= first) or (sign < 0 and cell >= last):
            issues.append(Issue('error', path, f"position {values['position']:.6g} m lies in the outermost window "
                                               f'cell on the upstream side along {axis_name}: the interface face of '
                                               f'the beam source would sit on the window edge (in the CPML or on the '
                                               f'wall); move it at least one cell inside'))
    try:
        frame = beam_frame(axis, sign, resolved_focus(values, sizes), values['tilt_angle'], values['tilt_azimuth'],
                           values['polarization_angle'])
    except ValueError as exc:
        issues.append(Issue('error', path, str(exc)))
        return issues
    open_sides = set()
    for local, transverse in zip(('u', 'v'), port_axes(axis)):
        for side in ('lo', 'hi'):
            face = f'{AXES[transverse]}_{side}'
            mirror_sign = MIRROR_SIGNS.get(faces[face])
            if mirror_sign is None:
                continue
            bounds = _window_bounds(sizes, axes, transverse)
            problem = mirror_issue(frame, face, mirror_sign, bounds[0 if side == 'lo' else 1],
                                   _window_cell_width(sizes, axes, transverse, side))
            if problem is not None:
                issues.append(refusal_issue(vctx.spec, path, f'the beam {problem}', MIRROR_BEAM_CONSEQUENCE))
            open_sides.add(f'{local}_{side}')
    omega = 2.0 * math.pi * float(C0) / float(values['wavelength'])
    try:
        beam = beam_profile(profile, frame, omega, 1.0, float(ETA0), waist=values.get('waist_radius'),
                            numerical_aperture=values.get('numerical_aperture'),
                            fill_factor=values.get('fill_factor'), label='beam source')
    except ValueError:   # NA >= 1: only an immersion medium at the plane holds it (the build checks the actual index)
        issues.append(Issue('info', path, f"numerical_aperture {values['numerical_aperture']:.4g} needs a source "
                                          'plane medium of index above it (the build refuses it otherwise); the '
                                          'vacuum truncation estimate is skipped'))
        return issues
    oblique = ray_angle_issue(beam, frame, axis, sign)
    if oblique is not None:
        issues.append(refusal_issue(vctx.spec, path, f'the beam: {oblique}', RAY_ANGLE_CONSEQUENCE))
    paraxial = paraxial_issue(beam)
    if paraxial is not None:
        issues.append(Issue('warning', path, f'in vacuum at the plane, {paraxial}'))
    if profile == 'focused' and not scipy_available():
        return issues
    plane = float(values['position'])
    bounds = tuple(_window_bounds(sizes, axes, transverse) for transverse in port_axes(axis))
    samples = {} if profile == 'gaussian' else {'rim_samples': _FOCUSED_RIM_SAMPLES,
                                                 'grid_samples': _FOCUSED_GRID_SAMPLES}
    level = estimated_rim_level(beam, axis, plane, bounds, open_sides, **samples)
    if level > RIM_WARN_LEVEL:
        issues.append(Issue('warning', path, f'in vacuum at the plane the beam field on the window rim is ~{level:.2g} '
                                             f'of its peak on the source plane (above {RIM_WARN_LEVEL:g} the cut edge '
                                             'diffracts by about that share of the field; a denser plane medium usually '
                                             'lowers it): widen the domain across the beam, move the plane toward the '
                                             'focus or narrow the beam'))
    return issues


# ---- memory ----
def _beam_memory(profile):
    def memory(values, n_selected_cells, mesh):
        """8 incident planes (re / im of 4 corrections) + 3 live coefficient planes over the window; the host field
        evaluation (and the Debye quadrature blocks of a focused beam)."""
        cells = plane_cells(mesh, AXES.index(values['direction'][1]), window=True)
        host = [('beam field evaluation (points, E, H, six kept planes; complex128)', HOST_BYTES_PER_POINT * cells)]
        if profile == 'focused':
            from ..em.bor_focused_beam import CHUNK_VALUES, QUADRATURE_BYTES_PER_VALUE
            host.append(('Debye quadrature block', CHUNK_VALUES * QUADRATURE_BYTES_PER_VALUE))
        return MemoryEstimate.from_items((('beam source planes (11 x float32)', 11 * FLOAT32_BYTES * cells),),
                                         build_extra=4 * FLOAT32_BYTES * cells, host_items=tuple(host))
    return memory


BEAM_FEATURES = (
    FeatureType('gaussian_beam_source', 'Gaussian beam', 'source', None, params=_GAUSSIAN_PARAMS, result_kind='table',
                description=_GAUSSIAN_TEXT,
                summary='Launches a Gaussian beam of a given waist, focus, tilt and polarization from a plane, e.g. a '
                        'fibre onto a grating coupler.',
                apply=_apply_beam('gaussian'), result=object_result(beam_source_result_3d),
                validate=_validate_beam('gaussian'), memory_estimate=_beam_memory('gaussian'),
                precisions=_FLOAT32_FIELDS),
    FeatureType('focused_beam_source', 'Focused beam', 'source', None, params=_FOCUSED_PARAMS, result_kind='table',
                description=_FOCUSED_TEXT,
                summary='Launches the tightly focused light of a lens of a given numerical aperture from a plane.',
                apply=_apply_beam('focused'), result=object_result(beam_source_result_3d),
                validate=_validate_beam('focused'), memory_estimate=_beam_memory('focused'),
                precisions=_FLOAT32_FIELDS),
)
