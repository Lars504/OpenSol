"""Params, exterior and validation shared by the far_field features of em_fdtd_3d and em_fdfd_3d on tetrahedra: closed
box or open planes, homogeneous or layered background, collecting cone (layered_far_field3d.FarFieldExterior)."""
import math

import numpy as np

from ...core.model_check import reported_elsewhere
from ...model.schema import Issue, Param
from .layered_far_field3d import FarFieldExterior, exterior_face_problems, layer_stack

_LAYERS_VISIBLE = (('background', ('layers',)),)
# the powers of a layered or open exterior come from the pattern grid: em_fdtd_3d shows its size only then
EXTENDED_VISIBLE = (('surface', ('planes',)), ('background', ('materials', 'layers')))

EXTERIOR_TEXT = (
    ' Layered surroundings (background materials / layers: flat layers normal to z, e.g. substrate, oxide, cladding, '
    'air): the currents radiate through the stack (reflection, refraction and standing waves in every layer, lossy '
    'ones too) into the two half spaces, each angle measured in the medium it points into; a lossy or conducting half '
    'space receives nothing. The materials must match the stack everywhere outside the surface (refused unless '
    'overridden, model_check). surface planes: only the top and bottom faces, each radiating into its own half space; '
    'for devices whose guides leave through the sides (grating couplers, phased arrays), where a closed box would '
    'radiate the guided power. The field beyond the edge of a plane is missing: make the planes wide enough that it '
    'has decayed there (a warning says when not); flat angles are not covered. ')
EXTERIOR_RESULT_TEXT = (
    'Extra results then: radiated_power_up / radiated_power_down (pattern integrals over the half spaces), '
    'radiated_power (their sum, the reference of directivity), surface_power (flux through the surface: larger by '
    'guided power and by absorption outside), cone_power and cone_half_angle [rad] with cone_na, surface, index_above, '
    'index_below (NaN: no radiation there), layer_heights, layer_eps_r_re / _im, power_balance (text).')


def exterior_params(homogeneous_label, homogeneous_help) -> tuple:
    """The Params of a far_field feature's exterior; homogeneous_*: what background 'homogeneous' means there."""
    return (
        Param('surface', 'choice', 'box', label='Radiating surface', choices=('box', 'planes'),
              choice_labels=(('box', 'Closed box'), ('planes', 'Top and bottom planes only')),
              tip='Surface whose fields make the far field.\n\n'
                  '- Closed box: all six faces, for devices that end inside the box.\n'
                  '- Top and bottom planes only: when a waveguide or a film leaves through a side, as in a grating '
                  'coupler or a phased array. The light must have faded at the edges of the planes.',
              help='box: all faces, exact for sources inside. planes: the two faces normal to z, each radiating into '
                   'its own half space (angular spectrum of a plane); needs no knowledge of the layers between the '
                   'planes and allows guides through the sides, but the field beyond the plane edges is missing: '
                   'relative amplitude error about the square root of the power share outside.'),
        Param('background', 'choice', 'homogeneous', label='Surroundings', choices=('homogeneous', 'materials',
                                                                                   'layers'),
              choice_labels=(('homogeneous', homogeneous_label), ('materials', 'Flat layers, read from the model'),
                             ('layers', 'Flat layers, given here')),
              tip='What lies outside the surface, all the way out.\n\n'
                  '- Flat layers, read from the model: takes the layers (substrate, oxide, air) at the edge of the '
                  'model.\n'
                  '- Flat layers, given here: also for layers that begin outside the model, such as air above a thick '
                  'cladding.',
              help=f'homogeneous: {homogeneous_help} materials: the stack of layers normal to z read at the edge of '
                   'the model (interfaces at cell edges or mesh faces); the outermost ones go on for ever. layers: '
                   'layer_heights, layer_indices, layer_extinctions, checked against the materials inside the model '
                   '(index within about 1 percent); interfaces outside the model are allowed, but what they reflect '
                   'back into the device is not in the solve.'),
        Param('layer_heights', 'float_list', None, label='Interface heights', unit='m', optional=True,
              visible_if=_LAYERS_VISIBLE,
              tip='Heights z of the interfaces between the layers, from bottom to top. Leave empty for one material '
                  'everywhere.',
              help='Ascending z [m] of the interfaces in model coordinates; empty: one medium.'),
        Param('layer_indices', 'float_list', None, label='Refractive indices', unit='1', optional=True, min=0.0,
              min_exclusive=True, visible_if=_LAYERS_VISIBLE,
              tip='Refractive index of every layer from bottom to top: one more than there are interfaces, for example '
                  'substrate, oxide, air.',
              help='Real refractive index n per layer, bottom to top, len(layer_heights) + 1 values, the same at every '
                   'wavelength.'),
        Param('layer_extinctions', 'float_list', None, label='Extinction coefficients', unit='1', optional=True,
              min=0.0, visible_if=_LAYERS_VISIBLE,
              tip='Absorption of every layer from bottom to top (imaginary part of its index). Leave empty for clear '
                  'layers.',
              help='k >= 0 per layer, eps_r = (n - j k)^2; empty: 0. A lossy lowest or highest layer receives no far '
                   'field.'),
        Param('cone_na', 'float', 0.0, label='Collecting aperture (NA)', unit='1', min=0.0,
              tip='Numerical aperture of a lens or fibre: the power radiated into its cone is reported. 0 switches it '
                  'off.',
              help='cone_power = pattern integral over the cone of half angle asin(cone_na / n) about cone_theta, '
                   'cone_phi in the half space (index n) it points into; geometric collection, no fibre mode overlap. '
                   '0: none.'),
        Param('cone_theta', 'float', 0.0, label='Cone tilt', unit='deg', min=0.0, max=180.0,
              tip='Angle between the axis of the collecting cone and the upward (z) direction, in the material '
                  'the light arrives in; 180 points straight down.',
              help='Polar angle of the cone axis from +z, measured in the medium of that half space.'),
        Param('cone_phi', 'float', 0.0, label='Cone azimuth', unit='deg',
              tip='Direction of the tilt around the z axis: 0 toward +x, 90 toward +y.',
              help='Azimuth of the cone axis from +x toward +y.'),
    )


def extended_values(values) -> bool:
    """FarFieldExterior.extended of resolved params, also of inconsistent ones (estimates of an invalid model)."""
    return values['surface'] != 'box' or values['background'] != 'homogeneous' or values['cone_na'] > 0.0


def exterior_from_values(values) -> FarFieldExterior:
    """FarFieldExterior of the resolved params (ValueError for inconsistent layers)."""
    layers = {name: tuple(values[name] or ()) for name in ('layer_heights', 'layer_indices', 'layer_extinctions')}
    return FarFieldExterior(surface=values['surface'], background=values['background'],
                            **(layers if values['background'] == 'layers' else {}), cone_na=float(values['cone_na']),
                            cone_theta=math.radians(values['cone_theta']), cone_phi=math.radians(values['cone_phi']))


def exterior_issues(values, path, kinds, closed_walls, homogeneous_index=None) -> tuple:
    """(FarFieldExterior or None, [Issue, ...]): the build's refusals known before the mesh and the materials are:
    inconsistent layers, faces the exterior cannot radiate through (kinds {'x_lo': type, ...}), half spaces and the
    cone of given layers (homogeneous_index: the index of background 'homogeneous' when it is fixed)."""
    try:
        exterior = exterior_from_values(values)
    except ValueError as exc:
        return None, [Issue('error', path, str(exc))]
    if not exterior.extended:
        return exterior, []
    issues = [Issue('error', path, f'the {face} face is {kind}: {text}') for face, kind, text
              in exterior_face_problems(kinds, exterior, closed_walls=closed_walls)]
    given = None
    if exterior.background == 'layers':
        given = exterior.explicit()
    elif exterior.background == 'homogeneous' and homogeneous_index is not None:
        given = np.zeros(0), np.array([homogeneous_index ** 2])
    if given is not None:
        try:
            exterior.cone_half_angle(layer_stack(*given, None, reported_elsewhere(), 'far field'))
        except ValueError as exc:
            issues.append(Issue('error', path, str(exc)))
    if exterior.background == 'materials' and exterior.surface == 'box':
        issues.append(Issue('info', path, 'the layers are read at the edge of the model when the run is built; every '
                                          'object outside the surface must be one of these flat layers'))
    return exterior, issues
