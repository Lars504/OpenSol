"""Settings and rules of generalized plane strain that solid_mechanics and nonlinear_solid share: the force and the
moments that set eps_zz = e0 + e1 x + e2 y (generalized_plane_strain.py), and the terms a symmetry plane excludes."""
from ...model.schema import Param
from .generalized_plane_strain import BENDING_CHOICES, BENDING_TERMS

GENERALIZED_PLANE_STRAIN = 'generalized_plane_strain'   # = solver.GENERALIZED_PLANE_STRAIN
_TERM_AXES = {1: 'x', 2: 'y'}   # h_1 = x - x_ref, h_2 = y - y_ref (BENDING_TERMS)

AXIAL_FORCE_PARAM = Param(
    'axial_force', 'float', 0.0, label='Axial force', unit='N',
    visible_if=(('out_of_plane', (GENERALIZED_PLANE_STRAIN,)),),
    help='Generalized plane strain: net force along +z on the drawn cross-section (integral of stress_zz over the '
         'solid cells; a mirrored model: of the drawn part). 0 = free ends; > 0 pulls. nonlinear_solid: ramped with '
         'the loads in a stationary study, constant from the start in a time_dependent one (the moments likewise).',
    tip='Total pulling force along the length of the structure, on the drawn cross-section. 0 means the ends are '
        'free.')
BENDING_PARAM = Param(
    'bending', 'choice', 'xy', label='Out-of-plane bending', choices=BENDING_CHOICES,
    choice_labels=(('xy', 'Free about both axes'), ('x', 'Only varying along x'), ('y', 'Only varying along y'),
                   ('none', 'None (uniform out-of-plane strain)')),
    visible_if=(('out_of_plane', (GENERALIZED_PLANE_STRAIN,)),),
    help='Generalized plane strain: free terms of eps_zz = e0 + e1 x + e2 y. xy: e1 and e2 (set by bending_moment_y / '
         '_x); x: e1 only; y: e2 only; none: uniform e0. A mirrored model (moments and force of the drawn part) holds '
         'the term across a mirror plane at 0: mirror on an x face: y; on a y face: x; on both: none (a symmetry face: '
         'a validation error otherwise). Each free term adds one solve per assembly (nonlinear_solid: per Newton '
         'iteration).',
    tip='Whether the long structure may bend out of the drawing. Free bending suits a long body with free ends; with '
        'a mirror plane, keep the strain from varying across that plane.')
BENDING_MOMENT_X_PARAM = Param(
    'bending_moment_x', 'float', 0.0, label='Bending moment about x', unit='N m',
    visible_if=(('out_of_plane', (GENERALIZED_PLANE_STRAIN,)),),
    help='Generalized plane strain, bending xy or y: M_x = integral of y stress_zz dA over the drawn solid cells, '
         'about the drawing origin (x = y = 0); an axial force F through (x_F, y_F) gives M_x = y_F F.',
    tip='Moment about the x axis through the origin of the drawing applied at the ends of the long structure. 0 '
        'means no bending load.')
BENDING_MOMENT_Y_PARAM = Param(
    'bending_moment_y', 'float', 0.0, label='Bending moment about y', unit='N m',
    visible_if=(('out_of_plane', (GENERALIZED_PLANE_STRAIN,)),),
    help='Generalized plane strain, bending xy or x: M_y = -(integral of x stress_zz dA) over the drawn solid cells, '
         'about the drawing origin (right-hand rule: a force F through (x_F, y_F) gives M_y = -x_F F).',
    tip='Moment about the y axis through the origin of the drawing applied at the ends of the long structure. 0 '
        'means no bending load.')


def symmetry_bending_text(settings, faces):
    """What is wrong with the setting bending for a symmetry plane on `faces` (planar solid with the resolved
    `settings`), None when nothing is."""
    if settings.get('geometry') == 'axisymmetric' or settings.get('out_of_plane') != GENERALIZED_PLANE_STRAIN:
        return None
    bending = settings.get('bending', 'xy')
    varying = [_TERM_AXES[term] for term in BENDING_TERMS.get(bending, ()) if term in _TERM_AXES]
    across = [axis for axis in varying if axis in {face[0] for face in faces}]
    if not across:
        return None
    keep = next((axis for axis in varying if axis not in across), 'none')
    return (f"generalized plane strain bending '{bending}' lets eps_zz vary along {' and '.join(across)}, across the "
            f"symmetry plane, where the unfolded body is even: set bending to '{keep}' (the moments and the axial "
            'force stay those of the drawn part)')
