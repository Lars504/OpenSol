"""Coupling type solid_semiconductor_stress (solid_mechanics -> drift_diffusion on one planar triangle mesh; laws and
transforms: physics/semiconductor/stress_effects.py): band edge shifts, mobility tensor and polarisation charge of a
stressed crystal; discovered and registered by definitions.register.

One-way: the stress of the solid's last solve changes the semiconductor, the carriers load nothing back (no converse
piezoelectric effect, no electronic strain). One coupling writes the three slots, each behind a switch, so they share
one crystal orientation."""
from ..core.constants import TRIANGLE_MESH
from ..core.mirror import mirror_faces
from ..model.definition_helpers import is_axisymmetric, merged_materials, mesh_kind_of, plain_number
from ..model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, CouplingType, Issue, Param
from ..physics.potential.piezoresistive import crystal_rotation
from ..physics.semiconductor.stress_effects import (BAND_EDGE_SHIFT_SLOT, DEFORMATION_ARRAYS, MOBILITY_CHANGE_SLOT,
                                                    MOBILITY_PI_ARRAYS, POLARIZATION_ARRAYS, POLARIZATION_SLOT,
                                                    STRESS_ARRAYS, STRESS_COUPLING, BandEdgeShift, MobilityChange,
                                                    Polarization, cubic_mirror, polar_mirror)
from .coupling_term import CouplingGroup, CouplingTerm
from .index_terms import after_source_step, physics_and_type

SOLID_TYPE_NAME = 'solid_mechanics'           # = the physics.mechanics type name (not imported here)
SEMICONDUCTOR_TYPE_NAME = 'drift_diffusion'   # = the physics.semiconductor type name
_EULER_PARAMS = ('euler_phi', 'euler_theta', 'euler_psi')
_EFFECTS = (('band_edges', BAND_EDGE_SHIFT_SLOT, BandEdgeShift), ('mobility', MOBILITY_CHANGE_SLOT, MobilityChange),
            ('polarization', POLARIZATION_SLOT, Polarization))   # (switch, slot, transform)
_COMPENSATED = 'compensated'
# features of drift_diffusion that need one mobility per element or edge
_SCALAR_MOBILITY_FEATURES = ('field_dependent_mobility', 'surface_mobility', 'impact_ionization')
_TUNNELING_FEATURES = ('band_to_band_tunneling', 'impact_ionization')   # coefficients of the unstrained gap


def _rotation(values):
    return crystal_rotation(*(values[name] for name in _EULER_PARAMS))


# ---- create (worker thread, run backend) ----
def _create(ctx, coupling_spec, values, every):
    """One term per switched-on effect, transferred together right after the solid solves and before a run's first
    tick."""
    rotation = _rotation(values)
    phase = after_source_step(ctx, coupling_spec, every)
    reads = tuple((coupling_spec.source, name) for name in ('stress_yy', 'stress_zz', 'stress_xy'))
    terms = [CouplingTerm(coupling_spec.source, 'stress_xx', coupling_spec.target, slot,
                          transform(coupling_spec.name, rotation), every=1, name=f'{coupling_spec.name}.{slot}',
                          also_reads=reads)
             for switch, slot, transform in _EFFECTS if values[switch]]
    if not terms:
        raise ValueError(f"coupling '{coupling_spec.name}': switch on band_edges, mobility or polarization")
    if values['polarization']:
        ctx.sim.physics[coupling_spec.target].set_compensated_polarization(
            values['polarization_surfaces'] == _COMPENSATED)
    group = CouplingGroup(terms, every=every, name=coupling_spec.name, after_source_step=phase)
    group.initial_transfer = True   # runner._initial_transfers: the carriers' start state sees the stress
    return group


def _writes(vctx, coupling_spec):
    values = vctx.values(STRESS_TYPE.params, coupling_spec.params)
    return {slot: '' for switch, slot, _ in _EFFECTS if values is None or values[switch]}


# ---- validation (CPU) ----
def _solid_issues(vctx, solid_spec, settings, path):
    """What the solid's state must be: static, linear elastic, not piezoelectric."""
    issues, study = [], vctx.spec.study
    if settings.get('piezoelectric'):
        issues.append(Issue('error', path, f"'{solid_spec.name}' is piezoelectric: it already solves the field of its "
                                           'own polarisation, which would count twice, and its stress is not C : '
                                           'strain. Use a solid without piezoelectric and the polarization_* '
                                           'constants'))
    if study.type not in (STATIONARY_STUDY, TIME_DEPENDENT_STUDY) and study.solves(solid_spec.name):
        issues.append(Issue('error', path, f"the {study.type} study solves '{solid_spec.name}', so its stress is no "
                                           'static state: list only the semiconductor in the solved physics (the solid '
                                           'is then solved once as background)'))
    return issues


def _endpoint_issues(vctx, coupling_spec, values, path):
    issues = []
    for name in (coupling_spec.source, coupling_spec.target):
        physics_spec, physics_type = physics_and_type(vctx, name)
        if physics_type is None:   # reported by the endpoint checks
            return []
        if mesh_kind_of(vctx, physics_spec) != TRIANGLE_MESH:
            issues.append(Issue('error', path, f"'{name}' does not run on triangles: the stress coupling needs both "
                                               'physics on one planar triangle mesh (stress per element)'))
        settings = vctx.values(physics_type.settings, physics_spec.settings)
        if settings is None:   # reported at that physics
            continue
        if is_axisymmetric(settings):
            issues.append(Issue('error', path, f"'{name}' is axisymmetric: the crystal axes do not turn with the angle "
                                               'around the axis; use a planar model'))
        if name == coupling_spec.source:
            issues.extend(_solid_issues(vctx, physics_spec, settings, path))
            continue
        features = {feature.type for feature in physics_spec.features if feature.enabled}
        scalar = sorted(features.intersection(_SCALAR_MOBILITY_FEATURES))
        if values['mobility'] and scalar:
            issues.append(Issue('error', path, f"mobility gives '{name}' a direction-dependent mobility, which "
                                               f"{', '.join(scalar)} cannot use: drop the feature or switch mobility "
                                               'off'))
        rates = sorted(features.intersection(_TUNNELING_FEATURES))
        if values['band_edges'] and rates:
            issues.append(Issue('warning', path, f"{', '.join(rates)}: the coefficients stay those of the unstrained "
                                                 'band gap (n_i and the band edges do follow the strain)'))
    return issues


def _material_issues(vctx, values, path):
    """Missing constants (an unset one is an error where its effect is on), and an effect no material takes part in."""
    issues, parameters, polar = [], vctx.parameters, False
    for material, properties, _ in merged_materials(vctx):
        if properties is None:   # reported at the material: may set them
            polar = True
            continue
        if not material.selection:
            continue
        intrinsic = properties.get('n_intrinsic')
        semiconductor = intrinsic is not None and plain_number(intrinsic, parameters) != 0.0
        needed = []
        if semiconductor and values['band_edges']:
            needed += DEFORMATION_ARRAYS
        if semiconductor and values['mobility']:
            needed += MOBILITY_PI_ARRAYS
        if values['polarization'] and any(properties.get(name) is not None for name in POLARIZATION_ARRAYS):
            polar = True
            needed += POLARIZATION_ARRAYS
        missing = [name for name in needed if properties.get(name) is None]
        if missing:
            issues.append(Issue('error', path, f"material '{material.name}' does not set {', '.join(missing)}: no "
                                               'default is assumed (0 leaves a term out)'))
    if values['polarization'] and not polar:
        issues.append(Issue('error', path, 'polarization is on but no material sets the polarization_* constants: set '
                                           'them in the polar materials or switch polarization off'))
    return issues


def _orientation_issues(vctx, values, path):
    """Mirror planes of the model must be mirror planes of the crystal; a c axis along z has no in-plane effect."""
    try:
        rotation = _rotation(values)
    except (TypeError, ValueError):   # reported at the params
        return []
    issues = []
    for axis in sorted({'xyz'.index(face[0]) for face in mirror_faces(vctx.spec)}):
        broken = [name for name, on, keeps in (
            ('band_edges / mobility (cubic axes)', values['band_edges'] or values['mobility'], cubic_mirror),
            ('polarization (c axis)', values['polarization'], polar_mirror)) if on and not keeps(rotation, axis)]
        if broken:
            issues.append(Issue('error', path, f"the model is mirrored across {'xyz'[axis]}, but the crystal is not: "
                                               f"{', '.join(broken)}. Model the whole structure or turn the crystal"))
    if values['polarization'] and abs(rotation[0, 2]) + abs(rotation[1, 2]) < 1e-9:
        issues.append(Issue('warning', path, 'the c axis points along z, out of the model plane: the spontaneous '
                                             'polarisation has no effect in 2D. For a layer grown along +y with the '
                                             'metal face up use euler_theta = 90'))
    return issues


def _validate(vctx, coupling_spec, values):
    path = ('coupling', coupling_spec.name)
    if not any(values[switch] for switch, _, _ in _EFFECTS):
        return [Issue('error', path, 'every effect is off: switch on band_edges, mobility or polarization')]
    return (_endpoint_issues(vctx, coupling_spec, values, path) + _material_issues(vctx, values, path)
            + _orientation_issues(vctx, values, path))


# ---- type ----
_ANGLE_HELP = ('Euler angle {name} [deg] of the crystal in model axes: the rows of a = Rz(psi) Rx(theta) Rz(phi) '
               '(passive) are the model x, y, z in crystal axes. Cross-section of a (001) wafer, y up along [001]: '
               '(0, 90, 0) x along [100], (45, 90, 0) x along [110]. Wurtzite, c = crystal axis 3 = [0001]: (0, 90, 0) '
               'c along +y (metal face up), (0, -90, 0) c along -y (nitrogen face up). (0, 0, 0): crystal axes along '
               'x, '
               'y, z.')
_PARAMS = (
    Param('band_edges', 'bool', True, label='Band edge shifts',
          help='Shift E_c and E_v by the deformation potentials (deformation_xi_d, _xi_u, _a_v, _b, _d of every '
               'semiconductor material).',
          tip='Strain moves the band edges, and with them the built-in voltage and the leakage current.'),
    Param('mobility', 'bool', True, label='Mobility change',
          help='Mobility tensor mu = mu0 (I + pi sigma)^-1 per carrier (pi_11_n ... pi_44_p of every semiconductor '
               'material). Not with field_dependent_mobility, surface_mobility or impact_ionization.',
          tip='Stress makes electrons and holes faster in one direction and slower in another, as in strained silicon '
              'transistors.'),
    Param('polarization', 'bool', False, label='Polarisation charge',
          help='Bound charge -div P of the spontaneous and piezoelectric polarisation of wurtzite crystals '
               '(polarization_spontaneous, _e31, _e33, _e15 of the polar materials; insulating barriers may be polar).',
          tip='Charge that the built-in and strain-made polarisation of nitrides leaves at interfaces: it creates the '
              'electron layer of gallium nitride transistors.'),
    Param('polarization_surfaces', 'choice', 'bound', label='Outer polar surfaces', choices=('bound', _COMPENSATED),
          choice_labels=(('bound', 'Keep the bound charge'), (_COMPENSATED, 'Compensated by surface charge')),
          visible_if=(('polarization', (True,)),),
          help='bound: the sheet charge P . n stays wherever a polar region ends (outer boundary, insulator, '
               'electrode). compensated: a fixed surface charge cancels it on every element edge between a polar and a '
               'non-polar element and on the outer boundary; interfaces between two polar materials keep theirs.',
          tip='A free nitride surface usually collects charge that cancels its polarisation. Keep the bound charge to '
              'see the ideal crystal, or add your own surface charge.'),
) + tuple(
    Param(name, 'float', 0.0, label=label, unit='deg', help=_ANGLE_HELP.format(name=name.split('_')[1]), tip=tip)
    for name, label, tip in (
        ('euler_phi', 'Crystal angle phi',
         'First turn of the crystal about its z axis. With theta at 90, 45 puts x along [110] of a (001) wafer.'),
        ('euler_theta', 'Crystal angle theta',
         'Tilt of the crystal. 90 for the usual cross-section with the wafer normal along +y.'),
        ('euler_psi', 'Crystal angle psi', 'Last turn of the crystal about the z axis of the model; usually 0.')))

STRESS_TYPE = CouplingType(
    STRESS_COUPLING, 'Stress effects in semiconductors (solid mechanics -> drift-diffusion)', (SOLID_TYPE_NAME,),
    (SEMICONDUCTOR_TYPE_NAME,),
    params=_PARAMS,
    summary='Lets mechanical stress change a transistor: it moves the band edges, makes the mobility depend on the '
            'direction of the current and leaves polarisation charge in nitride crystals.',
    description='After each solid solve the stress of every element gives (each behind a switch): band_edges: '
                'dE_c = -kT ln mean_a exp(-(Xi_d tr e + Xi_u e_aa) / kT) over the <100> valleys and dE_v = kT ln mean '
                'exp((a_v tr e +- split) / kT) over heavy and light holes (Bir-Pikus b, d), which enter the carrier '
                'statistics, so n_i, recombination, contacts and transport follow and a strained device carries no '
                'current at zero bias; mobility: mu = mu0 (I + pi : sigma)^-1 per carrier (cubic pi_11, pi_12, '
                'pi_44), a '
                'full in-plane tensor; polarization: P = P_sp c + e : strain of a wurtzite crystal, D = eps E + P. The '
                'sheet charge between two layers is (P_below - P_above) . n, n upwards; charge_density holds the free '
                'charge only, gate charges are the D flux. Strain: the elastic strain C^-1 sigma, '
                'so a misfit strain given as initial_stress_* (-C : misfit, set per film material, the element '
                'relaxation included) counts and free thermal expansion does not. Crystal axes: three Euler angles, '
                'one '
                'orientation per coupling. LIMITS: linear laws (warning above strain 0.01 and |Delta rho / rho0| 0.2; '
                "refused above 0.05 and 0.5 unless model_check is 'warning'); Boltzmann average over the split edges "
                'with equal heavy and light hole masses, no split-off band, no change of the masses, of saturation '
                'velocity or of tunnelling coefficients; kT of the setting temperature; valleys along <111> not '
                'covered; one-way. Planar triangle meshes, both physics on the same one; not axisymmetric, not in 3D, '
                'not with a piezoelectric solid. frequency_response: the solid as background physics (static strain, '
                "constant small-signal coefficients). time_dependent: a changing stress with time_stepping "
                "'quasi_static'; 'transient' needs a constant one.",
    create=_create,
    validate=_validate,
    writes=_writes,
    mesh_transfer=None,
    target_material_arrays=STRESS_ARRAYS)


def register(registry, physics):
    """solid_semiconductor_stress when both physics types are registered (physics: definitions.RegisteredPhysics), with
    its self-tests."""
    if not {SOLID_TYPE_NAME, SEMICONDUCTOR_TYPE_NAME} <= physics.names:
        return
    registry.register_coupling(STRESS_TYPE)
    registry.register_selftests(_selftest_cases)


def _selftest_cases():
    """The stress SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_semiconductor_stress import SEMICONDUCTOR_STRESS_CASES
    return SEMICONDUCTOR_STRESS_CASES
