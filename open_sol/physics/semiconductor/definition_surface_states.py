"""Model-layer features of the surfaces of drift_diffusion (surface_states): interface_charge, surface_recombination and
interface_traps, with their validation; imported by definition.py."""
from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.expressions import is_identifier
from ...model.schema import FeatureType, Issue, Param, feature_path
from .solver import SURFACE_SCALARS
from .surface_states import (AMPHOTERIC, FIXED_CHARGE, INTERFACE_TRAPS, SINGLE_LEVEL, SURFACE_RECOMBINATION,
                             TRAP_DISTRIBUTIONS, TRAP_TYPES, UNIFORM)

_GRIDS = (TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH)
_OUTER = Param('outer_faces', 'bool', False, label='Include the outer boundary',
               help='The outer boundary of the model at the selected semiconductor belongs to the surface too (a surface '
                    'to air whose air is not meshed). Mirror planes, contacts and gates never do.',
               tip='Switch on when the surface to air or oxide is the edge of the model instead of an insulator in it.')
_WHERE = ('The surface is every face between the selected semiconductor and an insulator (n_intrinsic 0); when the '
          'selection holds insulators too, only the faces to those (one oxide of several). outer_faces adds the outer '
          'boundary of the model. ')
_LEVEL_HELP = 'Energy from the intrinsic level (about mid-gap), positive towards the conduction band.'


def _apply(kind, names, followed):
    """Apply callback of a surface feature: the values `names`, `followed` of them on a reused sweep build."""
    def apply(ctx, solver, feature_spec, values, selection):
        handle = solver.add_surface(kind, feature_spec.name, ctx.domain_mask(selection.entities), values['outer_faces'],
                                    _values(kind, {name: values[name] for name in names}))
        ctx.follow_parameters(feature_spec.params, values, followed,
                              lambda *new: solver.set_surface(handle, **dict(zip(followed, new))), solver,
                              f"feature '{feature_spec.name}'")
    return apply


def _values(kind, values) -> dict:
    """The solver's values: capture coefficients [m^3/s] of the traps from cross section and thermal velocity."""
    if kind == INTERFACE_TRAPS:
        speed = values.pop('thermal_velocity')
        values['capture_n'] = values.pop('cross_section_n') * speed
        values['capture_p'] = values.pop('cross_section_p') * speed
    return values


def _validate_traps(vctx, physics_spec, feature_spec, values):
    """A trap density for the chosen distribution, lower < upper, and an attenuation length with a depth."""
    path, issues = feature_path(physics_spec, feature_spec), []
    name = 'density' if values['distribution'] == SINGLE_LEVEL else 'density_per_energy'
    if values[name] is None:
        issues.append(Issue('error', path, f"interface_traps with distribution '{values['distribution']}' needs {name}"))
    if values['distribution'] == UNIFORM and not values['lower'] < values['upper']:
        issues.append(Issue('error', path, 'interface_traps needs lower < upper (the energy range of the traps)'))
    if values['depth'] and values['attenuation_length'] is None:
        issues.append(Issue('error', path, 'interface_traps with a depth needs attenuation_length: how fast the '
                                           'capture falls with the distance from the interface'))
    return issues


def surface_scalar_names(physics_spec) -> list:
    """Scalar outputs of the enabled surface features (solver.SURFACE_SCALARS)."""
    return [f'{prefix}{feature.name}' for feature in physics_spec.features
            if feature.enabled and is_identifier(feature.name) for prefix in SURFACE_SCALARS.get(feature.type, ())]


CHARGE_FEATURE = FeatureType(
    FIXED_CHARGE, 'Fixed interface charge', 'domain_condition', 'domain',
    params=(Param('density', 'float', label='Charge density', unit='1/m^2', follows_parameters=True,
                  help='Elementary charges per area, positive for positive charge (1e15 = 1e11 cm^-2: a good thermal '
                       'oxide on silicon; deposited or unannealed oxides 1e16; aluminium oxide is negative).',
                  tip='Charge stuck at the surface, counted in elementary charges per square metre; negative for '
                      'negative charge.'),
            _OUTER),
    summary='Charge that sits at the surface of the semiconductor, for example in an oxide: it shifts the threshold '
            'voltage and bends the bands at the surface.',
    description=_WHERE + 'A sheet charge q x density in the Poisson equation, independent of the bias; it shifts the '
                         'flat-band voltage of a gate by -q density / C_ox. Tensor meshes: on the cell faces (exact), '
                         'triangles and tetrahedra: on the nodes of the interface. The output space_charge, a '
                         'charge per volume, leaves this charge per area out.',
    apply=_apply(FIXED_CHARGE, ('density',), ('density',)), grids=_GRIDS)

RECOMBINATION_FEATURE = FeatureType(
    SURFACE_RECOMBINATION, 'Surface recombination', 'domain_condition', 'domain',
    params=(Param('velocity_n', 'float', 1.0, label='Electron recombination velocity', unit='m/s', min=0.0,
                  min_exclusive=True, follows_parameters=True,
                  help='S_n = N_t sigma_n v_th. Silicon under a good thermal oxide 0.01 to 0.1 m/s, etched and '
                       'unpassivated silicon 10 to 1000 m/s, bare GaAs 1e4 m/s.',
                  tip='How fast electrons are lost at the surface; large for etched or bare surfaces.'),
            Param('velocity_p', 'float', 1.0, label='Hole recombination velocity', unit='m/s', min=0.0,
                  min_exclusive=True, follows_parameters=True, help='S_p, as velocity_n for the holes.',
                  tip='How fast holes are lost at the surface.'),
            Param('level', 'float', 0.0, label='Trap level', unit='eV', min=-3.0, max=3.0, help=_LEVEL_HELP + ' Levels '
                  'near 0 recombine fastest.', tip='Energy of the surface traps measured from the middle of the gap.'),
            _OUTER),
    summary='Carriers recombine at the surface of the semiconductor, which shortens the carrier lifetime and raises the '
            'dark current of small devices.',
    description=_WHERE + 'Shockley-Read-Hall rate per area U = (n p - n_i^2) / ((n + n_1) / S_p + (p + p_1) / S_n), n_1, '
                         'p_1 = n_i exp(+-E_t / kT), with the densities next to the surface; negative (generation) in a '
                         'depleted region. It joins the recombination in the current, heat, AC and transient balance '
                         'of the cells or nodes there, but holds no charge (interface_traps does). Tensor meshes take '
                         'the densities of the first cell: keep it thin against the depletion width. The output '
                         'recombination includes it in the first cell (tensor meshes only). Scalar output '
                         'surface_current_<feature>: q x pairs per second.',
    apply=_apply(SURFACE_RECOMBINATION, ('velocity_n', 'velocity_p', 'level'), ('velocity_n', 'velocity_p')),
    grids=_GRIDS)

_TRAP_NAMES = ('distribution', 'density', 'density_per_energy', 'level', 'lower', 'upper', 'neutral_level', 'trap_type',
               'cross_section_n', 'cross_section_p', 'thermal_velocity', 'depth', 'attenuation_length')
_SINGLE, _BAND = (('distribution', (SINGLE_LEVEL,)),), (('distribution', (UNIFORM,)),)
TRAP_FEATURE = FeatureType(
    INTERFACE_TRAPS, 'Interface traps', 'domain_condition', 'domain',
    params=(
        Param('distribution', 'choice', UNIFORM, choices=TRAP_DISTRIBUTIONS, label='Energy distribution',
              help='single_level: every trap at one energy; uniform: a constant density D_it over an energy range.',
              tip='One trap energy, or traps spread evenly over a range of energies.'),
        Param('density', 'float', None, optional=True, label='Trap density', unit='1/m^2', min=0.0,
              visible_if=_SINGLE, follows_parameters=True, help='Traps per area of the single level.',
              tip='Number of traps per square metre of surface.'),
        Param('density_per_energy', 'float', 1e14, optional=True, label='Trap density per energy', unit='1/(eV m^2)',
              min=0.0, visible_if=_BAND, follows_parameters=True,
              help='D_it: 1e14 = 1e10 eV^-1 cm^-2 (annealed thermal oxide on silicon); 1e16 without annealing or on '
                   'etched surfaces.',
              tip='Number of traps per square metre and electronvolt.'),
        Param('level', 'float', 0.0, label='Trap level', unit='eV', min=-3.0, max=3.0, visible_if=_SINGLE,
              help=_LEVEL_HELP, tip='Energy of the traps measured from the middle of the gap.'),
        Param('lower', 'float', -0.55, label='Lowest energy', unit='eV', min=-3.0, max=3.0, visible_if=_BAND,
              help=_LEVEL_HELP + ' Default: the silicon valence band edge.', tip='Lowest trap energy, from mid-gap.'),
        Param('upper', 'float', 0.55, label='Highest energy', unit='eV', min=-3.0, max=3.0, visible_if=_BAND,
              help=_LEVEL_HELP + ' Default: the silicon conduction band edge.', tip='Highest trap energy, from '
              'mid-gap.'),
        Param('trap_type', 'choice', AMPHOTERIC, choices=TRAP_TYPES, label='Charge type',
              help='acceptor: neutral when empty, negative when filled by an electron; donor: positive when empty, '
                   'neutral when filled; amphoteric: donors below neutral_level, acceptors above it.',
              tip='Which charge a trap takes when it is empty and when it holds an electron.'),
        Param('neutral_level', 'float', 0.0, label='Neutral level', unit='eV', min=-3.0, max=3.0,
              visible_if=(('trap_type', (AMPHOTERIC,)),),
              help='Fermi level at which the traps hold no net charge. ' + _LEVEL_HELP,
              tip='Energy that separates donor traps (below) from acceptor traps (above).'),
        Param('cross_section_n', 'float', 1e-20, label='Electron capture cross section', unit='m^2', min=0.0,
              min_exclusive=True, help='sigma_n; 1e-20 to 1e-19 m^2 (1e-16 to 1e-15 cm^2) for silicon / oxide.',
              tip='How easily a trap catches an electron; sets how fast the traps follow a signal.'),
        Param('cross_section_p', 'float', 1e-20, label='Hole capture cross section', unit='m^2', min=0.0,
              min_exclusive=True, help='sigma_p, as cross_section_n for the holes.',
              tip='How easily a trap catches a hole.'),
        Param('thermal_velocity', 'float', 1e5, label='Thermal velocity', unit='m/s', min=0.0, min_exclusive=True,
              help='v_th of both carriers; the capture coefficients are sigma v_th (silicon at 300 K 1e5 m/s).',
              tip='Mean thermal speed of the carriers.'),
        Param('depth', 'float', 0.0, label='Depth into the insulator', unit='m', min=0.0,
              help='0: every trap at the interface. > 0: the density is spread evenly over this depth in the insulator '
                   'and the capture of both carriers falls as exp(-z / attenuation_length); times from 1 / (c n) to '
                   'exp(depth / attenuation_length) of it give 1/f noise (device_noise) and slow drift. Costs depth / '
                   '(1.2 attenuation_length) times the entries.',
              tip='How far the traps reach into the oxide. Deeper traps are slower; together they cause the 1/f noise '
                  'of transistors.'),
        Param('attenuation_length', 'float', None, optional=True, label='Tunnelling attenuation length', unit='m',
              min=0.0, min_exclusive=True,
              help='lambda = hbar / (2 sqrt(2 m* Phi_B)) of the insulator barrier: about 1e-10 m for electrons between '
                   'silicon and its thermal oxide.',
              tip='Depth over which the capture into oxide traps falls by a factor of 2.7; used with a depth above 0.'),
        _OUTER),
    summary='Surface traps that catch and release electrons and holes: they carry charge that follows the bias, '
            "recombine carriers and answer to a signal with a delay. For traps inside a material use 'Bulk traps'.",
    description=_WHERE + 'For traps in the volume use bulk_traps. '
                         'Each energy level captures electrons at N sigma_n v_th (n (1 - f) - n_1 f) and holes at '
                         'N sigma_p v_th (p f - p_1 (1 - f)) per area, n_1, p_1 = n_i exp(+-E_t / kT) (with the Fermi-Dirac '
                         'degeneracy factors), so its occupation f follows from the densities next to the surface. '
                         'Steady state: both rates equal (Shockley-Read-Hall through the level). frequency_response: '
                         "the occupation follows with its own delay (conductance peak, capacitance steps); time_stepping "
                         "'transient' integrates N df/dt (emission transients, hysteresis) and its error joins the step "
                         'control; quasi_static keeps the traps in steady state. The charge of the traps enters the '
                         'Poisson equation at the first semiconductor cell (tensor meshes: half a cell from the '
                         'interface, an error of order q N h / 2 eps: keep that cell thin) or at the interface nodes, '
                         'also for traps with a depth. A '
                         'uniform band is summed over levels at most 1.5 kT apart. Not with quantum_correction. Scalar '
                         'outputs trapped_charge_<feature> (the only place of this charge: it is per area, so the '
                         'fields space_charge and trapped_charge leave it out) and trap_current_<feature> (q x '
                         'electrons captured per second).',
    apply=_apply(INTERFACE_TRAPS, _TRAP_NAMES, ('density', 'density_per_energy')), validate=_validate_traps,
    grids=_GRIDS)

SURFACE_FEATURES = (CHARGE_FEATURE, RECOMBINATION_FEATURE, TRAP_FEATURE)
