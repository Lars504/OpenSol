"""Coupling type solid_superfluid_motion: the vibrations of a solid and the waves of its superfluid helium film (and of the
helium in filled holes) as joint modes of an eigenfrequency study; discovered and registered by definitions.register.

No slot carries it: the study solves the solid first and hands its modes to the film (schema.CouplingType.joint_modes,
solver_hooks.JointModeSolver); the terms are in physics/superfluid/wall_motion.py."""
from ..core.constants import AZIMUTHAL_ORDER_SETTING, TENSOR_MESH
from ..model.definition_helpers import is_axisymmetric, mesh_kind_of
from ..model.schema import EIGENFREQUENCY_STUDY, CouplingType, Issue
from .index_terms import physics_and_type

MOTION_COUPLING = 'solid_superfluid_motion'
SOLID, SOLID_3D = 'solid_mechanics', 'solid_mechanics_3d'     # = the names in physics.mechanics.definition* (not imported)
AXISYMMETRIC_FILM, SURFACE_FILM = 'superfluid_film_axisymmetric', 'superfluid_film_3d'   # = superfluid.definition_common's
_FILM_OF = {SOLID: AXISYMMETRIC_FILM, SOLID_3D: SURFACE_FILM}
# features of a film that describe it at rest, its helium or its results; every other one adds terms that take the wall as
# at rest or a wave that does not know the solid (wall_motion.py, linear.py "Moving wall")
STILL_FEATURES = ('film', 'uncoated_solid', 'filled_volume', 'hole_table', 'static_load', 'resonance_table', 'film_table',
                  'film_probe', 'film_profile', 'film_surface', 'mode_shapes')


class JointModes:
    """The runner's entry of the coupling: moves nothing itself; create tells the film which solid carries it."""
    joint_modes = True             # study: read by the eigen solve of the target, not by a transfer
    after_source_step = False

    def __init__(self, name, source, target, every):
        self.name, self.source, self.target, self.every = name, source, target, every
        self.source_fields = frozenset({(source, 'u_abs')})

    def apply(self, physics_by_name) -> None:
        raise RuntimeError(f"coupling '{self.name}': only the eigenfrequency study couples the vibrations of a solid to its "
                           'film')

    apply_now = flush = apply


def _create_motion(ctx, coupling_spec, values, every):
    ctx.sim.physics[coupling_spec.target].follow_solid(coupling_spec.source)
    return JointModes(coupling_spec.name, coupling_spec.source, coupling_spec.target, every)


# ---- validation (CPU only) ----
def _solid_issues(path, solid_spec, settings) -> list:
    """Errors for solids whose modes are not real standing vibrations of one closed body."""
    refused = {'axial_wavenumber': 'solves guided waves along an axis (axial_wavenumber)',
               'piezoelectric': 'is piezoelectric: the charges that go with its vibrations are not in the coupled system'}
    refused.update({f'periodic_{axis}': f'has periodic sides (periodic_{axis})' for axis in 'xyz'})
    refused.update({name: f'has absorbing layers ({name})' for name in settings if name.startswith('pml_')
                    and isinstance(settings[name], bool)})
    return [Issue('error', path, f"'{solid_spec.name}' {text}: such vibrations cannot be joined to the film")
            for name, text in refused.items() if settings.get(name) not in (None, False)]


def _validate_motion(vctx, coupling_spec, values):
    """Matching types on one element mesh, the same azimuthal order, both solved by an eigenfrequency study, a target above
    0, no feature of the film that takes its wall as at rest."""
    path = ('coupling', coupling_spec.name)
    solid_spec, solid_type = physics_and_type(vctx, coupling_spec.source)
    film_spec, film_type = physics_and_type(vctx, coupling_spec.target)
    if solid_type is None or film_type is None:                      # reported by the endpoint checks
        return []
    if _FILM_OF.get(solid_spec.type) != film_spec.type:
        return [Issue('error', path, f"'{solid_spec.name}' ({solid_spec.type}) and '{film_spec.name}' ({film_spec.type}) do "
                                     f'not describe the same body: {SOLID} (axisymmetric) goes with {AXISYMMETRIC_FILM}, '
                                     f'{SOLID_3D} with {SURFACE_FILM}')]
    issues = [Issue('error', path, f"'{solid_spec.name}' runs on a rectangular-cell mesh: this coupling needs one triangle or "
                                   'tetrahedron mesh for both physics')
              ] if mesh_kind_of(vctx, solid_spec) == TENSOR_MESH else []
    if vctx.study_type != EIGENFREQUENCY_STUDY:
        issues.append(Issue('error', path, f'joint vibrations are found by the {EIGENFREQUENCY_STUDY} study only (this study: '
                                           f'{vctx.study_type}): disable the coupling to run it with the solid at rest under '
                                           'the film'))
    listed = vctx.spec.study.solved_physics
    if isinstance(listed, list) and listed:
        left_out = [spec.name for spec in (solid_spec, film_spec) if spec.name not in listed]
        if left_out and vctx.study_type == EIGENFREQUENCY_STUDY:
            issues.append(Issue('error', path, f"the study must solve both physics: add {', '.join(left_out)} to "
                                               'solved_physics'))
    others = [other.name for other in vctx.spec.couplings if other.enabled and other.type == coupling_spec.type
              and other.target == coupling_spec.target and other.name != coupling_spec.name]
    if others:
        issues.append(Issue('error', path, f"'{film_spec.name}' has another {coupling_spec.type} coupling ({others[0]}): one "
                                           'solid physics must hold all bodies that vibrate under one film'))
    solid, film = (vctx.values(kind.settings, spec.settings)
                   for kind, spec in ((solid_type, solid_spec), (film_type, film_spec)))
    if solid is None or film is None:                               # reported at the physics
        return issues
    issues += _solid_issues(path, solid_spec, solid)
    if solid_spec.type == SOLID:
        if not is_axisymmetric(solid):
            issues.append(Issue('error', path, f"'{film_spec.name}' ({film_spec.type}) needs a solid with geometry "
                                               f"'axisymmetric': change it in '{solid_spec.name}'"))
        elif int(solid[AZIMUTHAL_ORDER_SETTING]) != int(film[AZIMUTHAL_ORDER_SETTING]):
            issues.append(Issue('error', path, f"azimuthal_order is {solid[AZIMUTHAL_ORDER_SETTING]} in '{solid_spec.name}' and "
                                               f"{film[AZIMUTHAL_ORDER_SETTING]} in '{film_spec.name}': only waves of the same "
                                               'order move each other'))
    if not film['target_frequency'] > 0.0:
        issues.append(Issue('error', path, f"set target_frequency of '{film_spec.name}' above 0, near the joint mode wanted "
                                           f"(for one of the solid: its frequency in '{solid_spec.name}')"))
    unknown = [feature for feature in film_spec.features if feature.enabled and feature.type not in STILL_FEATURES]
    if unknown:
        issues.append(Issue('error', path, 'not known on a vibrating solid yet: '
                            + ', '.join(f"'{feature.name}' ({feature.type})" for feature in unknown)
                            + f" of '{film_spec.name}'. Remove or disable them, or the coupling"))
    return issues


MOTION_TYPE = CouplingType(
    MOTION_COUPLING, 'Vibration under the film (solid <-> superfluid film)', (SOLID, SOLID_3D), (AXISYMMETRIC_FILM, SURFACE_FILM),
    summary='Solves the vibrations of a solid together with the waves of the superfluid helium on it: how much the helium '
            'lowers a mechanical frequency, and modes that are part film, part solid.',
    description='An eigenfrequency study solves the solid first; its modes (n_resonances around its own target_frequency) are '
                'then unknowns of the film, which returns the joint modes around the target_frequency of the film (> 0). The '
                'film is carried and stretched by the wall (surface divergence of the full displacement, tilt), its thickness '
                'change is measured from the moving wall; helium in filled holes is moved by their walls; the surface '
                'tension of the displaced surface and gravity act back. Slow vibrations carry all helium along, fast ones '
                'only what moves along the normal. Modes of the solid that the list leaves out do not bend: give it enough '
                'resonances (the shift of a mode converges with their number). resonance_table gains solid_share (energy of '
                'the solid / total), solid_mode (the strongest mode of the bare solid) and shift_from_solid; joint modes are '
                'scaled to 1 m of the larger of thickness change and wall displacement. solid_mechanics (axisymmetric, '
                'triangles, the same azimuthal_order) with superfluid_film_axisymmetric; solid_mechanics_3d (tetrahedra) with '
                'superfluid_film_3d, mirror planes even. Loss factors of the solid: the Q of the joint mode (even damping). '
                'Refused: damping, temperature, evaporation, flow, vortices and drives of the film, piezoelectric, guided, '
                'periodic or absorbing solids. Left out: pressure of the helium at rest on the solid, terms of film '
                'thickness / radius of the wall, change of the attraction by bending, sound in helium (warning above omega l '
                '/ c1 = 0.3, error above 1) and gas.',
    create=_create_motion,
    validate=_validate_motion,
    joint_modes=True)


def _selftest_cases():
    """The moving wall SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from ..physics.superfluid.selftests_wall_motion import SUPERFLUID_WALL_MOTION_CASES
    return SUPERFLUID_WALL_MOTION_CASES


def register(registry, physics):
    """The coupling type when both solid types and both film types are registered."""
    if not {SOLID, SOLID_3D, AXISYMMETRIC_FILM, SURFACE_FILM} <= set(physics.names):
        return
    registry.register_coupling(MOTION_TYPE)
    registry.register_selftests(_selftest_cases)
