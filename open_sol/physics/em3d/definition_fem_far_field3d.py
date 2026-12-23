"""Model feature 'far_field' of em_fdfd_3d on tetrahedra (fem_far_field3d.FarField3D in the frequency_domain study):
params, apply, the pattern / gain result per wavelength, validation (twins of the build refusals) and the memory
estimate; definition_fdfd3d appends FAR_FIELD_FEATURES."""
from ...core.constants import FACES_3D, TETRAHEDRON_MESH
from ...core.memory_estimate import COMPLEX128_BYTES, FLOAT64_BYTES, MemoryEstimate
from ...model.schema import (FREQUENCY_DOMAIN_STUDY, OPTIMIZATION_STUDY, FeatureType, Issue, Param, feature_path,
                             resolve_values)
from ..em.definition_common import object_result
from .boundaries3d import AXES, MIRROR_TYPES_3D
from .definition_layered_far_field3d import (EXTERIOR_RESULT_TEXT, EXTERIOR_TEXT, exterior_from_values,
                                            exterior_issues, exterior_params, extended_values)
from .fem_driven3d import SOURCES_COLUMN
from .fem_far_field3d import SURFACE_RULE_DEGREE, FarField3D, far_field_result_fem
from .layered_far_field3d import PHASE_ENTRIES
from .near_to_far3d import CUT_PLANES

FAR_FIELD = 'far_field'
_SURFACE_POINTS = {6: 12}   # points of the Dunavant rule of SURFACE_RULE_DEGREE (memory estimate)

_PARAMS = (
    Param('column', 'str', '', label='Excitation',
          tip='Which excitation the pattern belongs to: empty for the first one, "sources" for the dipole and '
              'volume-current sources, or the name of a port (with ":2" for its second mode).',
          help=f"Column of the driven solve whose field radiates: '' = column 0 (the '{SOURCES_COLUMN}' column of the "
               "volume sources when there are any, else the first port excitation), else a column label: "
               f"'{SOURCES_COLUMN}' or an excitation label (<port> / <port>:<mode>). Gain divides by the delivered "
               'source power or the power the port accepts (1 - |S_jj|^2 of 1 W), realized gain by the incident '
               'power.'),
    Param('n_theta', 'int', 37, label='Polar angles', min=3,
          tip='Number of polar angles from 0 to 180 degrees (37 gives 5-degree steps).',
          help='Polar angles theta in [0, pi] of the pattern grid (z axis = theta 0); the power integral uses the '
               'trapezoid rule in theta.'),
    Param('n_phi', 'int', 72, label='Azimuth angles', min=4,
          tip='Number of azimuth angles around the z axis (72 gives 5-degree steps).',
          help='Azimuths phi in [0, 2 pi) from +x toward +y.'),
    Param('cut_plane', 'choice', 'xz', label='Cut plane', choices=tuple(CUT_PLANES),
          choice_labels=(('xz', 'x-z plane'), ('yz', 'y-z plane'), ('xy', 'x-y plane')),
          tip='Plane through the origin in which the radiation pattern is plotted.',
          help='Angles run counter-clockwise from its first axis (+x for xz and xy, +y for yz) toward its second (+z, '
               '+z, +y), as the em_fdtd_3d far field.'),
    Param('n_angles', 'int', 360, label='Number of angles', min=1,
          tip='Number of directions over the full circle of the cut plane; 360 gives 1-degree steps.',
          help='Evenly spaced over 360 degrees in the cut plane.'),
    *exterior_params('One material everywhere', 'the material that touches the window faces (checked by the solve).'),
)

_DESCRIPTION = (
    'Far field of the driven field on a tetrahedra mesh (em_fdfd_3d, frequency_domain study) from the equivalent '
    'currents J = n x H, M = -n x E on the inner side of the PML shell (the window faces of every cpml face: mesh '
    'faces by construction), radiated into the homogeneous lossless material that touches them (the shell extrudes it; '
    'differing materials, a loss |Im| / Re above 1e-3 or conductors at the window faces are refused unless overridden '
    '(model_check), then the material of the largest area counts everywhere); mirror faces unfold by images (at '
    'most one per axis), other face types are refused. Coordinates: the model origin (phases of E_theta / E_phi refer '
    "to it). Result 'far_field' versus wavelength: cut-plane 'angles' and 'power' = radiation intensity U [W/sr] "
    '(amplitude_re / _im Cartesian r E / sqrt(2 eta)); patterns on the (theta, phi) grid: directivity, gain, '
    'realized_gain (linear, 4 pi U over the radiated / accepted / incident power), e_theta / e_phi _re / _im [V] (r E, '
    'e^{-jkr} removed), axial_ratio_db; per wavelength radiated_power (surface Poynting flux, unfolded), '
    'radiated_power_far (pattern integral: compare to judge the grid and the mesh), accepted_power, incident_power '
    '[W] (unfolded like radiated_power; NaN for an evanescent port mode), directivity_max, gain_max, '
    'realized_gain_max, radiation_efficiency; extras theta, phi, column.'
    + EXTERIOR_TEXT + EXTERIOR_RESULT_TEXT + ' The window faces are the surface (planes: the cpml faces normal to z; '
    'the other sides may then be walls, e.g. behind a wave port).')


def _apply_far_field(ctx, solver, feature_spec, values, selection):
    """FarField3D attached to the tetrahedral em_fdfd_3d solver (FEMResonancePhysics3D.add_driven_monitor)."""
    monitor = FarField3D(feature_spec.name, column=values['column'] or None, n_theta=int(values['n_theta']),
                         n_phi=int(values['n_phi']), cut_plane=values['cut_plane'], n_angles=int(values['n_angles']),
                         exterior=exterior_from_values(values))
    return solver.add_driven_monitor(monitor)


def _validate_far_field(vctx, physics_spec, feature_spec, values):
    """Study (frequency_domain only), faces (cpml or mirror, at least one cpml, one mirror per axis), the column label
    against the physics' excitations."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if vctx.spec.study.type not in (FREQUENCY_DOMAIN_STUDY, OPTIMIZATION_STUDY):   # as _driven_feature_study_issues
        issues.append(Issue('warning', path, f'{feature_spec.type} acts only in a {FREQUENCY_DOMAIN_STUDY} or '
                                             f'{OPTIMIZATION_STUDY} study '
                                             f'(driven solve); the {vctx.spec.study.type} study ignores it'))
    try:
        settings = resolve_values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings or {},
                                  vctx.parameters)
    except (ValueError, KeyError, TypeError):   # reported by the physics validate
        settings = None
    homogeneous = True   # neither layers, planes nor a cone
    if settings is not None:
        kinds = {face: settings[f'bc_{face}'] for face in FACES_3D}
        exterior, problems = exterior_issues(values, path, kinds, closed_walls=values['surface'] == 'box')
        issues += problems
        homogeneous = exterior is not None and not exterior.extended
        others = [face for face, kind in kinds.items() if kind != 'cpml' and kind not in MIRROR_TYPES_3D]
        if others and homogeneous:
            issues.append(Issue('error', path, f"the far field needs cpml or mirror faces; {', '.join(others)} "
                                               f"{'is' if len(others) == 1 else 'are'} not (radiation would reflect)"))
        radiating = FACES_3D if values['surface'] == 'box' else ('z_lo', 'z_hi')
        if not any(kinds[face] == 'cpml' for face in radiating):
            issues.append(Issue('error', path, f"the far field needs at least one cpml face among "
                                               f"{', '.join(radiating)}: its surface is the inner side of the PML "
                                               'shell'))
        for axis in AXES:
            if kinds[f'{axis}_lo'] in MIRROR_TYPES_3D and kinds[f'{axis}_hi'] in MIRROR_TYPES_3D:
                issues.append(Issue('error', path, f'mirror faces {axis}_lo and {axis}_hi: two parallel mirrors have '
                                                   'infinitely many images; make one of them cpml'))
    column = values['column']
    if column and column != SOURCES_COLUMN:
        names = {feature.name for feature in physics_spec.features if feature.enabled}
        if column.split(':')[0] not in names:
            issues.append(Issue('error', path, f"column '{column}' names no feature of this physics: use '' (the "
                                               f"first column), '{SOURCES_COLUMN}' or a wave port name (<name>:<mode> "
                                               'for later modes)'))
    if values['background'] == 'homogeneous':
        issues.append(Issue('info', path, 'the materials touching the PML window faces should be one lossless material '
                                          'without conductors (the solve checks; the shell extrudes them outward)'))
    return issues


def _memory_estimate(values, n_selected_cells, mesh):
    """Host: the surface currents (window faces ~ 2 x area / h_max^2 triangles, SURFACE_RULE_DEGREE points, E, H, J,
    M), one phase block, the patterns of one wavelength (records of every wavelength add this each)."""
    if mesh is None or mesh.kind != TETRAHEDRON_MESH:
        return MemoryEstimate.from_items(())
    extent = mesh.extent
    sides = [extent[2 * axis + 1] - extent[2 * axis] for axis in range(3)]
    area = 2.0 * (sides[0] * sides[1] + sides[1] * sides[2] + sides[2] * sides[0])
    points = int(2.0 * area / float(mesh.sizing.h_max) ** 2) * _SURFACE_POINTS.get(SURFACE_RULE_DEGREE, 12)
    directions = int(values['n_theta']) * int(values['n_phi']) + int(values['n_angles'])
    blocks = min(points * directions, 4_000_000)
    if extended_values(values):   # the phase, four stack profiles and three products per block
        blocks = 8 * min(points * directions, PHASE_ENTRIES)
    return MemoryEstimate.from_items((), host_items=(
        ('far-field surface samples (points, normals, weights, E, H, J, M)',
         points * (7 * FLOAT64_BYTES + 12 * COMPLEX128_BYTES)),
        ('far-field phase block and radiation vectors', blocks * COMPLEX128_BYTES
         + 6 * directions * COMPLEX128_BYTES),
        ('far-field patterns of one wavelength (E_theta, E_phi, U, gains, axial ratio)',
         directions * (2 * COMPLEX128_BYTES + 5 * FLOAT64_BYTES))))


FAR_FIELD_FEATURES = (
    FeatureType(FAR_FIELD, 'Far-field pattern', 'monitor', None, params=_PARAMS, result_kind='far_field',
                description=_DESCRIPTION,
                summary='Radiation pattern, directivity and gain of an antenna or scatterer at each solved '
                        'wavelength, computed from the fields just inside the absorbing layer.',
                apply=_apply_far_field, result=object_result(far_field_result_fem), validate=_validate_far_field,
                memory_estimate=_memory_estimate, grids=(TETRAHEDRON_MESH,)),
)
