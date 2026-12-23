"""Model-layer pieces of the density-gradient quantum correction of drift_diffusion (setting quantum_correction,
density_gradient.py): the settings, the effective-mass material properties, their validation, the counts of the
estimates and the solve-method step; imported by definition.py."""
from ...core.constants import TENSOR_MESH
from ...core.solve_method import MethodStep
from ...model.definition_helpers import evaluates_to, merged_materials
from ...model.schema import Issue, Param
from .density_gradient import (BOTH_CARRIERS, CARRIER_CHOICES, DENSITY_GRADIENT, ELECTRONS, HARD_WALL, HOLES,
                               INTERFACE_CHOICES, NO_QUANTUM, PENETRATION, QUANTUM_CHOICES, DensityGradient,
                               QuantumModel)

_ON = (('quantum_correction', (DENSITY_GRADIENT,)),)
_PENETRATION = (('quantum_interface', (PENETRATION,)),)


def _carrier_params():
    """gamma, barrier height and barrier mass per carrier."""
    params = []
    for suffix, carrier in (('n', 'electron'), ('p', 'hole')):
        word = carrier.capitalize()
        params.append(Param(
            f'quantum_gamma_{suffix}', 'float', 1.0, label=f'{word} quantum factor gamma', unit='1', min=0.0,
            min_exclusive=True, visible_if=_ON,
            help=f'gamma of Lambda = -(gamma hbar^2 / (6 m)) lap(sqrt n) / sqrt n of the {carrier}s, m = '
                 f'quantum_mass_{suffix} m_0. 1: the high-temperature limit of a thermal carrier gas; 3: the Bohm '
                 'potential -(hbar^2 / 2 m) lap(sqrt n) / sqrt n of a single quantum state. Only gamma / mass enters '
                 'the semiconductor; often fitted to a Schroedinger-Poisson solution.',
            tip=f'Strength of the quantum correction for {carrier}s; 1 is the usual value, larger ones push the '
                f'{carrier}s farther from the insulator.'))
    for suffix, carrier in (('n', 'electron'), ('p', 'hole')):
        word = carrier.capitalize()
        params += [
            Param(f'quantum_barrier_{suffix}', 'float', None, label=f'{word} barrier height', unit='eV', min=0.0,
                  min_exclusive=True, optional=True, visible_if=_PENETRATION,
                  help=f'Phi_B of the {carrier}s at every insulator of the model (band offset semiconductor / '
                       "insulator), read by quantum_interface 'penetration' (required there, no default): decay length "
                       'x_p = hbar / sqrt(2 m_ox Phi_B).',
                  tip=f'Energy step the {carrier}s meet at the insulator; higher barriers let them penetrate less.'),
            Param(f'quantum_barrier_mass_{suffix}', 'float', None, label=f'{word} mass in the insulator', unit='1',
                  min=0.0, min_exclusive=True, optional=True, visible_if=_PENETRATION,
                  help=f"m_ox / m_0 of the {carrier}s in the insulator, read by quantum_interface 'penetration' "
                       '(required there, no default).',
                  tip=f'Effective mass of the {carrier}s inside the insulator, relative to the free electron.')]
    return tuple(params)


QUANTUM_SETTINGS = (
    Param('quantum_correction', 'choice', NO_QUANTUM, label='Quantum correction', choices=QUANTUM_CHOICES,
          choice_labels=((NO_QUANTUM, 'None (classical)'), (DENSITY_GRADIENT, 'Density gradient')),
          help="'density_gradient': quantum potentials Lambda = -(gamma hbar^2 / (6 m)) lap(sqrt n) / sqrt n (Ancona "
               'and Tiersten 1987, Ancona and Iafrate 1989) join the band edges: electrons see E_c + Lambda_n, holes '
               'E_v - Lambda_p (output fields Lambda_n, Lambda_p [eV]). The density falls to about 0 at insulators and '
               'peaks ~1 nm away: smaller gate capacitance, shifted threshold voltage, confinement in thin layers. '
               'One more unknown per cell and carrier in the coupled Newton system (stationary, small-signal, '
               'transient and circuit solves); at equilibrium no current flows. Needs quantum_mass_n / _p in every '
               'semiconductor material and cells of ~0.1 nm at the insulators (run warning). Tensor meshes; not with '
               + ', '.join(name for name in DensityGradient.REFUSED_TERMS.values())
               + '. No subbands, no tunnelling through a barrier.',
          tip='Pushes electrons and holes away from an insulator, as their wave nature does. Needed for thin layers, '
              'inversion layers and small transistors.\n\nThe mesh must resolve about 0.1 nm next to the insulator.'),
    Param('quantum_carriers', 'choice', BOTH_CARRIERS, label='Corrected carriers', choices=CARRIER_CHOICES,
          choice_labels=((BOTH_CARRIERS, 'Electrons and holes'), (ELECTRONS, 'Electrons'), (HOLES, 'Holes')),
          visible_if=_ON,
          help='Carriers with a quantum potential; the other one stays classical and saves one unknown per cell (its '
               'accumulation layer at an insulator is then the classical one).',
          tip='Which carriers feel the quantum correction. Correcting only the carrier of the channel is faster.'),
    Param('quantum_interface', 'choice', HARD_WALL, label='At insulators', choices=INTERFACE_CHOICES,
          choice_labels=((HARD_WALL, 'Hard wall'), (PENETRATION, 'Penetration into the barrier')), visible_if=_ON,
          help="Condition of sqrt n on every face to an insulator. 'hard_wall' (default: no further parameter): sqrt n "
               '= 0 on the face, the strongest confinement. '
               "'penetration': sqrt n decays as exp(-x / x_p) into the insulator, x_p = hbar / sqrt(2 m_ox Phi_B), b "
               'd(sqrt n)/dn = -(b_ox / x_p) sqrt n with b = gamma hbar^2 / (6 m): a small density at the interface '
               '(Jin, Park and Min 2004). Ohmic contacts hold the neutral density with Lambda = 0; outer edges have no '
               'gradient of sqrt n.',
          tip='Hard wall: no carrier at the insulator surface. Penetration: carriers reach slightly into the '
              'insulator; needs the barrier heights and masses.'),
) + _carrier_params()

# (property, label, text, tip) of definition._MATERIAL_PROPERTIES
QUANTUM_MASS_PROPERTIES = tuple(
    (f'quantum_mass_{suffix}', f'{carrier} confinement mass',
     f'm* / m_0 of the {carrier.lower()}s in the density-gradient correction (setting quantum_correction): Lambda ~ '
     'gamma / m*, one isotropic value (the mass normal to the interface matters most; ellipsoidal bands need a fit). '
     + ('Silicon: about 0.2 to 0.3 in the literature, 0.22 with the penetration condition of Jin, Park and Min '
        '(secondary source).' if suffix == 'n' else
        'Fitted values differ between sources: calibrate to a Schroedinger-Poisson solution.'),
     f'Effective mass of {carrier.lower()}s for the quantum correction, relative to the free electron. Lighter '
     'carriers are pushed farther from an insulator.')
    for suffix, carrier in (('n', 'Electron'), ('p', 'Hole')))


def quantum_model(values):
    """density_gradient.QuantumModel of the resolved settings, or None without the correction; ValueError for a missing
    or invalid number."""
    if values['quantum_correction'] == NO_QUANTUM:
        return None
    numbers = {name: None if values[name] is None else float(values[name])
               for name in (f'quantum_{part}_{suffix}' for part in ('gamma', 'barrier', 'barrier_mass')
                            for suffix in ('n', 'p'))}
    return QuantumModel(values['quantum_carriers'], interface=values['quantum_interface'],
                        **{name.removeprefix('quantum_'): value for name, value in numbers.items()})


def quantum_count(physics_spec) -> int:
    """Quantum potentials per cell of a physics (0, 1 or 2), from its unresolved settings (the estimates)."""
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    if settings.get('quantum_correction', NO_QUANTUM) != DENSITY_GRADIENT:
        return 0
    return 2 if settings.get('quantum_carriers', BOTH_CARRIERS) == BOTH_CARRIERS else 1


def quantum_issues(vctx, physics_spec, settings_values, path, temperature_couplings):
    """Errors of the correction: another mesh than a tensor one, a feature or coupling without a density-gradient form
    (DensityGradient raises the same), a missing number or effective mass. temperature_couplings: the enabled couplings
    that write the lattice temperature."""
    try:
        model = quantum_model(settings_values)
    except ValueError as error:
        return [Issue('error', path, f'quantum_correction: {error}')]
    if model is None:
        return []
    issues = []
    if vctx.mesh is not None and vctx.mesh.kind != TENSOR_MESH:
        issues.append(Issue('error', path, "quantum_correction 'density_gradient' works on tensor meshes only: on "
                                           'triangles and tetrahedra the interface nodes belong to both materials'))
    refused = sorted({feature.type for feature in physics_spec.features if feature.enabled}
                     & set(DensityGradient.REFUSED_TERMS.values()))
    if refused:
        issues.append(Issue('error', path, "quantum_correction 'density_gradient' does not combine "
                                           f"with {', '.join(refused)}: their rates are written for the classical band "
                                           'edges; disable them or the correction'))
    for coupling in temperature_couplings:
        issues.append(Issue('error', ('coupling', coupling.name),
                            f"'{physics_spec.name}' uses quantum_correction 'density_gradient', which takes one "
                            'uniform temperature: no coupled lattice temperature (the setting temperature and '
                            'temperature_laws work)'))
    for material, properties, _ in merged_materials(vctx):
        if properties is None or not evaluates_to(properties.get('n_intrinsic'), vctx.parameters,
                                                  lambda value: value > 0.0):
            continue
        missing = [name for name in model.required_arrays() if properties.get(name) is None]
        if missing:
            issues.append(Issue('error', ('material', material.name),
                                f"material '{material.name}' is a semiconductor but sets no {', '.join(missing)} "
                                '(effective mass / free electron mass): quantum_correction reads them in every '
                                'semiconductor cell (no default is assumed)'))
    return issues


# ---- estimates (guesses, not measured) ----
QUANTUM_COO_PER_FACE, QUANTUM_COO_PER_SITE = 8, 3   # per carrier: DensityGradient.layout
QUANTUM_HOST_ARRAYS = 14                            # float64 window arrays per carrier: conductances, terms, blocks
_QUANTUM_NUMPY_CALLS, _QUANTUM_NUMPY_CALLS_PER_CARRIER = 40, 70
EQUILIBRIUM_ITERATIONS_GUESS = 8                    # Newton steps on Poisson + profiles, each a factorisation
_PROFILE_ITERATIONS_GUESS = 3                       # profile solves per such step and carrier (a factorisation each)


def quantum_csr_entries(dimensions) -> int:
    """CSR entries per cell and carrier: the lambda row (2 d + 1) n + lambda, the lambda columns of the carrier's row
    (2 d + 1) and of the other carrier's (1)."""
    return 4 * dimensions + 4


def quantum_numpy_calls(physics_spec) -> int:
    """Extra numpy calls of a coupled Newton iteration."""
    count = quantum_count(physics_spec)
    return _QUANTUM_NUMPY_CALLS + count * _QUANTUM_NUMPY_CALLS_PER_CARRIER if count else 0


def equilibrium_entries(count, dimensions) -> tuple:
    """(COO, CSR) entries per cell of the equilibrium system (potential + `count` profiles)."""
    return (1 + count) * (4 * dimensions + 1) + 2 * count, (1 + count) * (2 * dimensions + 1) + 2 * count


def profile_iterations(count) -> int:
    """Profile solves (one unknown per cell) of a cold start."""
    return count * _PROFILE_ITERATIONS_GUESS * (EQUILIBRIUM_ITERATIONS_GUESS + 1)


def quantum_method_step(work) -> MethodStep:
    """SolveMethod step of the equilibrium with the quantum potentials; work: the run-time item labels it takes."""
    return MethodStep(
        'quantum', 'Confine the carriers at the insulators (density gradient)',
        'Where a carrier density bends sharply, its band edge is shifted by a quantum potential. Before any voltage is '
        'applied, the confined density profile and the potential are solved together. After that the quantum '
        'potential of every cell is one more unknown of the Newton steps, so currents, small signals and transients '
        'all follow it.',
        role='linear', terms=('newton',), also_work=work,
        equation=(r'\Lambda_{n} &= -\frac{\gamma_{n} h^{2}}{24 \pi^{2} m_{n}} \frac{\nabla^{2} \sqrt{n}}{\sqrt{n}}, '
                  r'\quad E_{c} \to E_{c} + \Lambda_{n}, \quad E_{v} \to E_{v} - \Lambda_{p} \\ '
                  r'\sqrt{n} &= 0 \quad \text{at a hard wall}'),
        symbols=((r'\Lambda_{n}, \Lambda_{p}', 'quantum potentials of electrons and holes; positive next to an '
                                               'insulator, where they lower the density'),
                 ('E_{c}, E_{v}', 'conduction and valence band edges'), ('n', 'electron density (holes p alike)'),
                 (r'\gamma_{n}', 'quantum factor, 1 for a thermal carrier gas'), ('h', 'Planck constant'),
                 (r'm_{n}', 'effective mass of the electrons')))
