"""Coupling types of conduction through a 3D contact: solid_heat_contact and solid_currents_contact (a contact_pair of
nonlinear_solid_3d as a pressure-dependent conductance between two bodies of heat / electric_currents); discovered and
registered by definitions.register. Model, signs and sources: physics/mechanics/contact_conduction.py."""
from ..model.definition_helpers import evaluates_to, merged_materials, on_tetrahedra
from ..model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, CouplingType, Issue, Param
from ..physics.mechanics.contact_conduction import (CONTACT_PARAM, CURRENTS_CONTACT, HEAT_CONTACT,
                                                    ContactConductanceLaw, contact_conduction, contact_slot)
from .definitions import CURRENTS_TYPE_NAME, HEAT_TYPE_NAME
from .index_terms import after_source_step, physics_and_type

SOLID_TYPE_NAME = 'nonlinear_solid_3d'   # = physics.mechanics.definition_nonlinear_solid3d's name (not imported)
_CONTACT_FEATURE = 'contact_pair'
_CONDUCTIVITY = {HEAT_CONTACT: 'k', CURRENTS_CONTACT: 'sigma_dc'}
# = HEAT_LINK_SCALARS / CURRENT_LINK_SCALARS of the 3D solvers (not imported: solver modules)
_HEAT_SCALARS = ('solid_contact_heat_flow', 'solid_contact_conductance')
_CURRENT_SCALARS = ('solid_contact_current', 'solid_contact_loss', 'solid_contact_conductance')


# ---- create ----
def _create(ctx, coupling_spec, values, every):
    if values['reference_conductance'] is None:
        raise ValueError('set reference_conductance (the conductance of the touching surfaces per area)')
    law = ContactConductanceLaw(values['reference_conductance'], values['reference_pressure'], values['exponent'],
                                values.get('gap_conductivity', 0.0), values.get('gap_offset', 0.0))
    if law.gap_conductivity > 0.0 and not law.gap_offset > 0.0:
        raise ValueError('gap_conductivity needs a gap_offset > 0 (the gap conductance is unbounded where the '
                         'surfaces touch)')
    return contact_conduction(ctx, coupling_spec, law, every, after_source_step(ctx, coupling_spec, every))


# ---- validate ----
def _validate(vctx, coupling_spec, values):
    path = ('coupling', coupling_spec.name)
    solid, _ = physics_and_type(vctx, coupling_spec.source)
    target, _ = physics_and_type(vctx, coupling_spec.target)
    if solid is None or target is None:   # reported at the endpoints
        return []
    issues = []
    if not (on_tetrahedra(vctx, solid) and on_tetrahedra(vctx, target)):
        issues.append(Issue('error', path, 'this coupling needs both physics on one tetrahedron mesh'))
    contacts = {feature.name: feature for feature in solid.features if feature.type == _CONTACT_FEATURE}
    contact = contacts.get(values[CONTACT_PARAM])
    if contact is None or not contact.enabled:
        problem = (f"contact pair '{contact.name}' of '{solid.name}' is switched off" if contact is not None else
                   f"'{solid.name}' has no contact pair '{values[CONTACT_PARAM]}'" if values[CONTACT_PARAM] else
                   'no contact pair chosen')
        names = ', '.join(name for name, feature in contacts.items() if feature.enabled)
        issues.append(Issue('error', path, f"{problem}; contact pairs of '{solid.name}': {names or 'none'}"))
    if values['reference_conductance'] is None:
        issues.append(Issue('error', path, 'set the reference conductance: the conductance per area of the touching '
                                           'surfaces at the reference pressure (measured, or from their roughness)'))
    if values.get('gap_conductivity', 0.0) > 0.0 and not values['gap_offset'] > 0.0:
        issues.append(Issue('error', path, 'the gap conductivity needs a gap offset > 0: without it the gas would '
                                           'conduct without bound where the surfaces touch'))
    study = vctx.spec.study.type
    if study not in (STATIONARY_STUDY, TIME_DEPENDENT_STUDY):
        issues.append(Issue('error', path, 'conduction through a contact runs in stationary and time_dependent studies '
                                           f"only, not '{study}'"))
    names = [physics.name for physics in vctx.spec.physics]
    if study == STATIONARY_STUDY and names.index(solid.name) > names.index(target.name):
        issues.append(Issue('error', path, f"list '{solid.name}' before '{target.name}': the contact pressure must be "
                                           'solved before what flows through the contact'))
    if contact is not None:
        issues.extend(_clearance_issues(vctx, coupling_spec, contact, path))
    return issues


def _clearance_issues(vctx, coupling_spec, contact, path) -> list:
    """Warning when a material selected for 'all' conducts in the target: the clearance between the bodies is painted
    with it unless a later one covers it (the first transfer looks at the elements and refuses)."""
    name = _CONDUCTIVITY[coupling_spec.type]
    return [Issue('warning', path, f"material '{material.name}' fills everything no other one covers and has {name} > "
                                   f"0: if the clearance of contact '{contact.name}' is made of it, the run stops, "
                                   'because it would conduct beside the contact. Select the bodies instead')
            for material, properties, _ in merged_materials(vctx)
            if 'all' in material.selection
            and evaluates_to((properties or {}).get(name), vctx.parameters, lambda value: value > 0.0)]


# ---- types ----
def _law_params(unit, quantity, example) -> tuple:
    return (
        Param(CONTACT_PARAM, 'str', '', label='Contact pair',
              help='Name of the contact_pair feature of the source solid whose two bodies conduct into each other.',
              tip='The contact of the mechanics through which it flows: the name of its Contact pair feature.'),
        Param('reference_conductance', 'float', None, label='Conductance', unit=unit, min=0.0, optional=True,
              help=f'{quantity} conductance per area h_ref of the touching surfaces at reference_pressure. Required: '
                   'it depends on roughness, hardness and films on the surfaces, so it has no default.',
              tip=f'How well the touching surfaces conduct per area, at the reference pressure. {example}'),
        Param('reference_pressure', 'float', 1e6, label='At pressure', unit='Pa', min=0.0, min_exclusive=True,
              help='Contact pressure p_ref at which reference_conductance holds.',
              tip='The contact pressure for which the conductance above was measured or computed.'),
        Param('exponent', 'float', 0.95, label='Pressure exponent', min=0.0,
              help='m of h = h_ref (p / p_ref)^m. 0.95: rough metal surfaces whose contact spots yield (Cooper, Mikic, '
                   'Yovanovich 1969). 0: touching surfaces conduct the same at any pressure.',
              tip='How fast the conductance rises with pressure: doubling the pressure multiplies it by 2 to this '
                  'power. 0.95 suits clean rough metals.'))


_GAP_PARAMS = (
    Param('gap_conductivity', 'float', 0.0, label='Gas conductivity', unit='W/(m K)', min=0.0,
          help='Thermal conductivity k_gap of the gas or grease between the surfaces: adds k_gap / (max(gap, 0) + '
               'gap_offset) to the conductance, touching or open, as far as the contact search sees the other body '
               '(contact_offset + the search_distance of the contact pair). 0: an open contact insulates.',
          tip='Heat conductivity of the gas or grease filling the gap, for example 0.026 for air. 0 means vacuum: '
              'no heat flows where the bodies do not touch.'),
    Param('gap_offset', 'float', 0.0, label='Gap offset', unit='m', min=0.0,
          help='Mean width g_0 of the gap between touching rough surfaces (for a thin gas film plus its temperature '
               'jump distance). > 0 required with a gap conductivity.',
          tip='The gas gap that stays between rough surfaces when they touch, a few times their roughness.'))

_SHARED_TEXT = (
    'The points, areas and pressures are those of the last mechanics solve (segment-to-segment mortar), the same for '
    'both sides, so what leaves one body enters the other exactly. Areas and conducting bodies are undeformed (the '
    'pressure is nominal too). A contact that opens stops conducting; a body then left without a fixed value or a loss '
    'is refused at the solve. The clearance drawn between the bodies must not conduct in the target (refused; '
    'model_check warning: both paths in parallel). Tetrahedra, one mesh; stationary (list the solid first) and '
    'time_dependent (the pressure at the end of the previous step; before the first step the contact counts as '
    'unloaded). One coupling per contact pair and target.')

HEAT_CONTACT_TYPE = CouplingType(
    HEAT_CONTACT, 'Heat through a contact (solid -> heat)', SOLID_TYPE_NAME, HEAT_TYPE_NAME,
    params=(*_law_params('W/(m^2 K)', 'Thermal', 'It is the inverse of the contact resistance times area.'),
            *_GAP_PARAMS),
    summary='Lets heat pass between two bodies that press on each other in the 3D mechanics: the harder they are '
            'pressed together, the better it passes.',
    description='Heat flux q = h (T_slave - T_master) through a contact_pair, h = reference_conductance (p / '
                'reference_pressure)^exponent where the contact pressure p > 0, plus gap_conductivity / (gap + '
                f'gap_offset). {_SHARED_TEXT} With heat_solid_thermal_strain back into the solid the two iterate: '
                'thermal expansion then changes the pressure and the resistance. Not included: friction heat, h of '
                'the temperature. <heat>_solid_contact_heat_flow [W] (slave to master) and '
                '<heat>_solid_contact_conductance [W/K] (int h dA) are totals over all such couplings of the target, '
                'images under mirror planes included.',
    create=_create, validate=_validate,
    writes=lambda vctx, coupling_spec: {
        contact_slot(coupling_spec.source, coupling_spec.params.get(CONTACT_PARAM, '')): ''},
    target_scalar_outputs=_HEAT_SCALARS)

CURRENTS_CONTACT_TYPE = CouplingType(
    CURRENTS_CONTACT, 'Current through a contact (solid -> electric currents)', SOLID_TYPE_NAME, CURRENTS_TYPE_NAME,
    params=_law_params('S/m^2', 'Electrical', 'It is the inverse of the contact resistance times area.'),
    summary='Lets electric current pass between two bodies that press on each other in the 3D mechanics: the harder '
            'they are pressed together, the smaller the contact resistance.',
    description='Current density J = h (V_slave - V_master) through a contact_pair, h = reference_conductance (p / '
                f'reference_pressure)^exponent where the contact pressure p > 0, else 0. {_SHARED_TEXT} The loss h '
                '(V_slave - V_master)^2 per area is part of q_joule, half in the element on each side, so '
                'currents_heat_joule carries it into heat. No voltage-dependent (film breakdown) contacts, no '
                'softening. <currents>_solid_contact_current [A] (slave to master), <currents>_solid_contact_loss [W] '
                'and <currents>_solid_contact_conductance [S] (int h dA) are totals over all such couplings of the '
                'target, images under mirror planes included.',
    create=_create, validate=_validate,
    writes=lambda vctx, coupling_spec: {
        contact_slot(coupling_spec.source, coupling_spec.params.get(CONTACT_PARAM, '')): ''},
    target_scalar_outputs=_CURRENT_SCALARS)


def _selftest_cases():
    """The contact conduction SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_contact_conduction import CONTACT_CONDUCTION_CASES
    return CONTACT_CONDUCTION_CASES


def register(registry, physics):
    """Each coupling whose endpoints are registered, then the selftest loader (which needs both)."""
    names = set(physics.names)
    if SOLID_TYPE_NAME not in names:
        return
    if HEAT_TYPE_NAME in names:
        registry.register_coupling(HEAT_CONTACT_TYPE)
    if CURRENTS_TYPE_NAME in names:
        registry.register_coupling(CURRENTS_CONTACT_TYPE)
    if {HEAT_TYPE_NAME, CURRENTS_TYPE_NAME} <= names:
        registry.register_selftests(_selftest_cases)
