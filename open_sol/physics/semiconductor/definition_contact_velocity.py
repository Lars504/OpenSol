"""Model-layer texts of the surface recombination velocities of an ohmic_contact (contact_recombination): its Params, how
they follow a sweep, and their validation; imported by definition.py."""
from ...model.schema import Issue, Param, feature_path
from .definition_circuit import validate_terminal_drive
from .magnetic_transport import HALL_FEATURE

CONTACT_VELOCITIES = ('velocity_n', 'velocity_p')

CONTACT_VELOCITY_PARAMS = (
    Param('velocity_n', 'float', None, optional=True, label='Electron recombination velocity', unit='m/s', min=0.0,
          follows_parameters=True,
          help='S_n of J_n = q S_n (n - n_eq) out of the semiconductor at the contact surface, n_eq the equilibrium '
               'density of its doping. Empty: unlimited (n = n_eq, the ideal contact). 0: no electrons pass. Set the '
               'velocity of the minority carrier (electrons in p-type): metal on bare silicon about 1e5, back surface '
               'field 0.1 to 10, passivated contact below 0.1 (10 cm/s = 0.1 m/s). On the majority carrier it is a '
               'contact resistance V_T / (q S n_eq) per area. Follows reuse_build.',
          tip='How fast electrons that reach the contact disappear there. Empty: at once, as at an ideal metal contact. '
              'Use it for the electrons of p-type material, for example the back contact of a solar cell.'),
    Param('velocity_p', 'float', None, optional=True, label='Hole recombination velocity', unit='m/s', min=0.0,
          follows_parameters=True,
          help='S_p of J_p = q S_p (p - p_eq) out of the semiconductor; as velocity_n (the minority carrier of n-type '
               'material).',
          tip='The same for holes: use it where the semiconductor at the contact is n-type.'))

CONTACT_VELOCITY_TEXT = (
    'velocity_n / velocity_p: a carrier leaves with a finite surface recombination velocity S instead, J = q S (n - '
    'n_eq), at the plane of the outermost held centres (triangles and tetrahedra: the outline of the contact); the '
    'potential there is held as before. Exact in Newton, every study, both carriers on their own. Not with hall_effect. '
    'For a contact with a barrier use schottky_contact. ')


def follow_contact_velocities(ctx, solver, feature_spec, values, region) -> None:
    """The velocities of `region` follow the parameters of a reused sweep build."""
    ctx.follow_parameters(feature_spec.params, values, CONTACT_VELOCITIES,
                          lambda velocity_n, velocity_p: solver.set_contact_recombination(region, velocity_n,
                                                                                          velocity_p), solver,
                          f"feature '{feature_spec.name}'")


def validate_ohmic_contact(vctx, physics_spec, feature_spec, values):
    """validate_terminal_drive, and no velocity beside hall_effect."""
    issues = list(validate_terminal_drive(vctx, physics_spec, feature_spec, values) or [])
    if any(values[name] is not None for name in CONTACT_VELOCITIES) and any(
            feature.enabled and feature.type == HALL_FEATURE for feature in physics_spec.features):
        issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                            'velocity_n / velocity_p do not work with hall_effect (its currents depend on all nodes of '
                            'an element): leave them empty or drop the magnetic field'))
    return issues
