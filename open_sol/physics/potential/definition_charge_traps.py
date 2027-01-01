"""Model-layer pieces of charge_traps.py and the surface compensation of electric_currents_transient: the material
properties, the setting trap_carrier, the feature surface_compensation, validation, scalar names, memory and time items.
Imports no definition module and no cupy."""
from ...core import time_estimate as te
from ...core.constants import TETRAHEDRON_MESH
from ...core.memory_estimate import FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES
from ...fem.diffusion import painted_fraction
from ...model.definition_helpers import (evaluates_to, merged_materials, held_face_issues, numpy_calls,
                                         optional_material_param, plain_number, spec_merged_materials)
from ...model.schema import FeatureType, Issue, Param, feature_path
from .charge_traps import TRAP_CARRIERS, TRAP_CONDUCTIVITY, TRAP_DENSITY, TRAP_FILLED, TRAP_TEMPERATURE
from .fields_transient import FERRO_PARAMETERS, TRANSIENT_LEAK_KEYS, TRAP_SCALARS

TRAP_CARRIER_SETTING = 'trap_carrier'
# the Newton matrix against the symmetric one of the same mesh: stored entries, counted fill (measured on built meshes:
# 2.8e4 unknowns in 2D, 5e3 in 3D; the 3D fill still grows slowly), per (dimensions, element order)
_ENTRY_RATIO = {(2, 1): 2.8, (2, 2): 4.2, (3, 1): 4.0, (3, 2): 7.5}
_FILL_RATIO = {(2, 1): 3.6, (2, 2): 6.3, (3, 1): 5.5, (3, 2): 7.5}
TRAP_NEWTON_GUESS = 3   # iterations per time step (2 in a slow decay, 5 to 20 after a jump)
SURFACE_COMPENSATION_FEATURE = 'surface_compensation'
_NEUTRAL = 'where the crystal is neutral (without trapped charge)'
_READ = ("Read by electric_currents_transient on triangle and tetrahedron meshes when its setting trap_carrier is not "
         "'none'. ")
_MODEL = (
    'One trap level with free carriers so short-lived that they follow the traps at once (band transport of '
    'photorefractive crystals, Kukhtarev and co-workers): n = (s I + beta) N_filled / (gamma N_empty) for electrons, '
    'J = e mu n E + k T mu grad n + b I N_filled / N_filled0, d rho / dt = -div J, rho = e (N_empty - N_empty0). ')
_DENSITY_HELP = (
    'Density N of the traps, filled and empty together (Fe2+ plus Fe3+ in iron-doped lithium niobate); > 0 switches '
    'the trap model on in the material. ' + _MODEL + _READ + 'Needs trap_filled_density, trap_temperature and '
    'trap_dark_conductivity or a light with photoconductivity. Constant during a run. The density that holds charge, '
    'N_filled N_empty / N, limits the field: a grating of wave number K saturates at E_q = e N_filled N_empty / (N '
    'eps0 eps_dc K). Concentration in crystals: 1 mol% of a dopant in lithium niobate is about 1.9e26 1/m^3.')
_FILLED_HELP = (
    f'Density of the traps that hold an electron {_NEUTRAL}: Fe2+ in lithium niobate, set by reduction or oxidation. '
    'Between 0 and trap_density, both exclusive. ' + _READ + 'Constant during a run.')
_CONDUCTIVITY_HELP = (
    f'Conductivity in the dark of the carriers that heat frees from the traps, {_NEUTRAL}: e mu beta N_filled / (gamma '
    'N_empty) for electrons (holes: the reverse ratio). It follows the filling, so a region whose traps are used up '
    'conducts no more. Write it as an expression of the temperature of a heat physics for a release that is thermally '
    'activated, e.g. sigma_ref * exp(W / k * (1 / T_ref - 1 / heat_T)): heating then frees the charge. sigma_dc beside '
    'it is the conductivity of other carriers (ions, protons), which compensate the trapped charge but fill no trap. '
    + _READ + 'Unset = 0: carriers by light alone.')
_TEMPERATURE_HELP = (
    'Temperature T of the diffusion current k T mu grad n in the traps\' crystal: a number, or heat_T of a heat '
    'physics. ' + _READ + 'Needed in every material with trap_density.')


def _trap_param(name, label, unit, help_text, tip):
    return optional_material_param(name, label, unit, (name,), minimum=0.0, help_text=help_text, tip=tip)


CHARGE_TRAP_MATERIAL_PROPERTIES = (
    _trap_param(TRAP_DENSITY, 'Trap density', '1/m^3', _DENSITY_HELP,
                'Number of places per volume that can hold an electron, filled and empty together: iron ions in '
                'lithium niobate, defects in an insulator. Empty means no charge trapping.'),
    _trap_param(TRAP_FILLED, 'Filled trap density', '1/m^3', _FILLED_HELP,
                'How many of the traps hold an electron while the crystal is uncharged. Must be more than none and '
                'less than all.'),
    _trap_param(TRAP_CONDUCTIVITY, 'Dark conductivity from the traps', 'S/m', _CONDUCTIVITY_HELP,
                'Conductivity without light by carriers that heat frees from the traps. Empty means that only light '
                'frees carriers.'),
    _trap_param(TRAP_TEMPERATURE, 'Temperature of the trapped carriers', 'K', _TEMPERATURE_HELP,
                'Temperature that makes the freed carriers spread from bright to dark regions. Enter a number, or the '
                'temperature of a heat physics.'))

TRAP_CARRIER_PARAM = Param(
    TRAP_CARRIER_SETTING, 'choice', TRAP_CARRIERS[0], label='Charge trapping', choices=TRAP_CARRIERS,
    choice_labels=(('none', 'Off'), ('electrons', 'On, electrons move between traps'),
                   ('holes', 'On, holes move between traps')),
    help='Charge trapping in wide-gap crystals and insulators, in the materials with trap_density. ' + _MODEL
         + "'holes': the carriers come from the empty traps, n = (s I + beta) N_empty / (gamma N_filled), and "
         'diffuse with the opposite sign. photoconductivity, photovoltaic_x / _y / _z and trap_dark_conductivity are '
         f'the values {_NEUTRAL}; the formulas give them from microscopic data, e.g. photoconductivity = e mu s '
         'N_filled0 / (gamma N_empty0). Electrodes supply and take carriers freely and keep the filling beside them '
         'neutral; every other surface blocks them. Implicit in the time step: a Newton iteration per step with a '
         'factorisation each (nonlinear_tolerance, nonlinear_max_iterations), the trapped charge conserved to '
         'rounding. Starts neutral (initial rest). Fields trap_charge, trap_filling, trap_conductivity; outputs '
         'trapped_charge and trap_used_share. The mesh has to resolve the light pattern and the screening length '
         'sqrt(eps0 eps_dc k T / (e^2 N_filled N_empty / N)) where charge layers matter; the trapped charge is linear '
         'per element, so quadratic elements cost much more and gain little. A layer that needs more charge than '
         'its traps hold keeps the rest as free carriers (a warning). Not with ferroelectrics, '
         'field-dependent materials, drude_tau or relaxation in the trap material, infinite elements in it.',
    tip='Lets light or heat move charge between defects of a crystal or insulator, as in iron-doped lithium niobate. '
        'The charge then stays for a long time and its field stops growing when the defects are used up. Needs '
        'materials with a trap density.')


# ---- surface compensation ----
def surface_compensation_feature(apply, result, grids) -> FeatureType:
    """apply(ctx, solver, feature_spec, values, selection) -> handle; result: the series table."""
    return FeatureType(
        SURFACE_COMPENSATION_FEATURE, 'Surface charge compensation', 'boundary_condition', 'boundary',
        result_kind='table',
        params=(Param('time_constant', 'float', None, label='Time constant', unit='s', min=0.0, min_exclusive=True,
                      optional=True,
                      help='tau (required): the time in which the unscreened surface charge falls to 1/e. Depends on '
                           'the surroundings (humid air, ions, vacuum); measure it or take it from a similar '
                           'experiment.',
                      tip='Time in which charge from the surroundings cancels about two thirds of the surface charge. '
                          'Short in humid or ionised air, very long in vacuum.'),),
        summary='Charge from the surroundings settles on a surface and slowly cancels its electric field, as on a '
                'heated pyroelectric crystal in air.',
        description='Charge arriving from the surroundings at a free surface: d sigma_s / dt = -(D_n jump) / tau, '
                    'where the jump of eps0 eps_dc E . n is the whole unscreened charge of the surface, the bound '
                    'charge of the polarisation (pyroelectric) included. An isolated pyroelectric plate loses its '
                    'field as exp(-t / tau); conduction in the crystal adds its rate sigma_dc / (eps0 eps_dc). '
                    'Only the normal direction: charge that creeps along a surface is a current_shell with a sheet '
                    'conductance. Electrodes on the surface keep their potential and are left out. Table: the current '
                    'into the model and the charge it has brought since the start; the charge is not taken from the '
                    'other features, and its work is part of input_energy. Not with ferroelectrics, field-dependent '
                    'materials, or dielectric relaxation in the same physics. The factorisations are those of an '
                    'unsymmetric matrix (about twice the memory).',
        apply=apply, result=result, validate=_validate_compensation, grids=grids)


def _validate_compensation(vctx, physics_spec, feature_spec, values) -> list:
    if values.get('time_constant') is None:
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      'the time constant is missing: give the time in which the surface charge decays (it depends on '
                      'the surroundings, so there is no default)')]
    return []


def compensations(physics_spec) -> list:
    return [feature for feature in physics_spec.features
            if feature.enabled and feature.type == SURFACE_COMPENSATION_FEATURE]


# ---- validation ----
def _set_names(properties, names) -> list:
    return [name for name in names if properties.get(name) is not None]


def _positive(properties, name, parameters) -> bool:
    return evaluates_to(properties.get(name), parameters, lambda value: value > 0.0)


def traps_on(settings_values) -> bool:
    return (settings_values or {}).get(TRAP_CARRIER_SETTING, TRAP_CARRIERS[0]) != TRAP_CARRIERS[0]


def trapped_materials(vctx, settings_values) -> list:
    """Names of the materials whose traps the physics solves."""
    if not traps_on(settings_values):
        return []
    return [material.name for material, properties, _ in merged_materials(vctx)
            if properties is not None and _positive(properties, TRAP_DENSITY, vctx.parameters)]


def charge_trap_issues(vctx, physics_spec, settings_values, law_materials, axis_names) -> list:
    """Errors for incomplete trap materials and what the traps refuse; warnings for what has no effect. law_materials:
    names of the materials whose field law the physics solves."""
    path, parameters = ('physics', physics_spec.name), vctx.parameters
    issues = held_face_issues(vctx, physics_spec, frozenset({'ground', 'terminal'}),
                              frozenset({SURFACE_COMPENSATION_FEATURE}), 'the potential')
    materials = [(material, properties) for material, properties, _ in merged_materials(vctx) if properties is not None]
    trapped = [(material, properties) for material, properties in materials
               if _positive(properties, TRAP_DENSITY, parameters)]
    on = traps_on(settings_values)
    if not on:
        if trapped:
            names = ', '.join(material.name for material, _ in trapped)
            issues.append(Issue('warning', path, f"{names}: {TRAP_DENSITY} is set, but the setting "
                                                 f"{TRAP_CARRIER_SETTING} is 'none': no charge is trapped. Choose "
                                                 'electrons or holes'))
        return issues
    if not trapped:
        issues.append(Issue('error', path, f"{TRAP_CARRIER_SETTING} is '{settings_values[TRAP_CARRIER_SETTING]}', but "
                                           f'no material has a {TRAP_DENSITY} > 0'))
    if settings_values.get('initial') == 'stationary':
        issues.append(Issue('error', path, "initial 'stationary' does not solve for the charge in traps: use 'rest' "
                                           '(uncharged traps) and let the run settle'))
    if any(properties.get(name) is not None for _, properties in materials for name in FERRO_PARAMETERS[:1]):
        issues.append(Issue('error', path, 'charge traps and ferroelectric hysteresis (ferro_ps) do not go together in '
                                           'one electric physics'))
    if law_materials:
        issues.append(Issue('error', path, f"{', '.join(law_materials)}: charge traps do not go together with a "
                                           'sigma_dc or eps_dc that depends on the field strength of this physics'))
    for material, properties in trapped:
        issues.extend(Issue('error', ('material', material.name), text)
                      for text in _material_errors(properties, parameters))
        if not any(_positive(properties, name, parameters) for name in (TRAP_CONDUCTIVITY, 'photoconductivity')):
            driven = [name for name in axis_names
                      if evaluates_to(properties.get(name), parameters, lambda value: value != 0.0)]
            issues.append(Issue('warning', ('material', material.name),
                                f'{TRAP_DENSITY} is set, but neither {TRAP_CONDUCTIVITY} nor photoconductivity: '
                                + ('the photovoltaic current charges the traps, and nothing lets the charge flow back'
                                   if driven else 'nothing frees a carrier, so the traps do nothing')))
    return issues


def _material_errors(properties, parameters):
    for name in (TRAP_FILLED, TRAP_TEMPERATURE):
        if not _positive(properties, name, parameters):
            yield f'{TRAP_DENSITY} needs {name} > 0'
    total, filled = (plain_number(properties.get(name), parameters) for name in (TRAP_DENSITY, TRAP_FILLED))
    if total is not None and filled is not None and filled >= total:
        yield (f'{TRAP_FILLED} {filled:g} must be below {TRAP_DENSITY} {total:g}: without an empty trap no carrier is '
               'captured')
    dispersed = _set_names(properties, ('drude_tau', 'relaxation_tau', 'debye_poles', 'lorentz_poles', 'eps_dc_loss'))
    if dispersed:
        yield f"charge traps do not go together with {', '.join(dispersed)} in the same material"


def charge_trap_scalar_names(physics_spec, settings_values) -> list:
    names = [f'{feature.name}_{key}' for feature in compensations(physics_spec) for key in TRANSIENT_LEAK_KEYS]
    return names + (list(TRAP_SCALARS) if traps_on(settings_values) else [])


SCALARS_HELP = (
    ' Per surface_compensation <name>_current [A] (into the domain) and <name>_charge [C] (since the start). With '
    'charge traps (trap_carrier) trapped_charge [C] and trap_used_share (the largest share of the filled or the empty '
    'traps in any place that the trapped charge has used up; near 1 the traps limit the field, above 1 free '
    'carriers hold the rest); joule_loss then includes the trap carriers\' sigma |E|^2, and the work of their '
    'diffusion and photovoltaic current is part of input_energy.')


# ---- estimates ----
class TrapWork:
    """Counts of the charge traps for the estimates (None-like: false without)."""

    def __init__(self, spec, settings_values, mesh, order):
        self.dimensions = 3 if mesh.kind == TETRAHEDRON_MESH else 2
        self.corners = self.dimensions + 1
        self.local = self.corners if order == 1 else self.corners * (self.corners + 1) // 2
        names = [material.name for material, properties, _ in spec_merged_materials(spec)
                 if properties is None or properties.get(TRAP_DENSITY) is not None] if traps_on(settings_values) else []
        share = painted_fraction(mesh, names) if names else 0.0
        self.elements = share * float(mesh.n_elements)
        key = (self.dimensions, order)
        self.entry_ratio = 1.0 + share * (_ENTRY_RATIO[key] - 1.0)
        self.fill_ratio = 1.0 + share * (_FILL_RATIO[key] - 1.0)

    def __bool__(self) -> bool:
        return self.elements > 0.0

    def memory_items(self, entries) -> tuple:
        """Host items: the kept element tables of charge_traps._Geometry / _Layout, the blocks of one evaluation, the
        Newton matrix with its parts."""
        n, d, c = self.local, self.dimensions, self.corners
        kept = n * n + n * d + c * d + 5 * c + 2 + 2.2 * n * c + c * d / 2 * (d + 1)
        evaluation = 4 * n * n + 3 * n * c + 4 * c * d + 2 * d * d
        return (('charge traps: element tables and one evaluation (float64 per trap element)',
                 FLOAT64_BYTES * (kept + evaluation) * self.elements),
                ('charge traps: Newton matrix and the parts it is summed from (float64 CSR)',
                 3.0 * self.entry_ratio * FLOAT64_CSR_ENTRY_BYTES * float(entries)))

    def time_item(self, entries) -> te.TimeItem:
        """Evaluations, blocks and matrix sums of the Newton iterations of a step."""
        n, d, c = self.local, self.dimensions, self.corners
        blocks = 6 * n * n + 4 * n * d * d + 6 * n * c + 10 * c * d
        return te.TimeItem('charge traps: Newton assembly and evaluations', 'step', 1.0, 'guess', (
            te.HostStream(TRAP_NEWTON_GUESS * (FLOAT64_BYTES * blocks * self.elements
                                               + 6.0 * self.entry_ratio * FLOAT64_CSR_ENTRY_BYTES * float(entries))),
            numpy_calls(120 * TRAP_NEWTON_GUESS)), per_step=True)

    def solver_work(self) -> dict:
        """context.solver_work arguments of the Newton solves: a factorisation each, flops as fill^1.5."""
        return dict(solves=float(TRAP_NEWTON_GUESS), solves_kind='guess', per_step=True,
                    factorizations=float(TRAP_NEWTON_GUESS), factorizations_kind='guess', factorizations_per_step=True,
                    factor_scale=self.fill_ratio ** 1.5, solve_scale=self.fill_ratio)
