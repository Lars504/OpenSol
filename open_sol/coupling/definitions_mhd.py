"""Magnetohydrodynamic coupling types in the inductionless (low magnetic Reynolds number) approximation between
laminar_flow and a tensor-grid electric_currents (flow_currents_motional_emf, currents_flow_lorentz_force); B uniform
(coupling params) and / or from a planar magnetostatics on the same mesh; discovered and registered by
definitions.register.

Model (solver side and the 2D z circuit: physics/potential/mhd.py):
    J = sigma (-grad V + u x B),  div J = 0,  f = J x B into the flow;  B is not changed by J (Rm = mu0 sigma U L << 1).
2D planar flows (u_z = 0): an out-of-plane B_z gives an in-plane EMF B_z (u_y, -u_x) and in-plane currents (the
potential solve), an in-plane B the EMF (u x B)_z and the out-of-plane current J_z = sigma ((u x B)_z + E_z), E_z one
constant per window: 'open' (zero net J_z, insulating end plates: the classic Hartmann problem; Hartmann walls = the
faces normal to B, their conductivity = the wall material's sigma_dc) or 'shorted' (E_z = 0). Both at once (B_z with
an in-plane B, or applied in-plane currents across an in-plane B) give an out-of-plane force the planar flow cannot
take: a validation error, and the currents solver raises when the dropped force exceeds 1e-3 of the in-plane one.

Staggered scheme (one per study, both the runner's coupling order): flow -> flow_currents_motional_emf (right after the
flow steps) -> electric_currents solve -> currents_flow_lorentz_force (right after it) -> the next flow step / march.
Stationary study: the Gauss-Seidel fixed point of steady flow marches and potential solves; the force is a loop-back
(relaxed / Anderson-mixed). Its Picard map amplifies the magnetic braking by ~ (2 Ha / pi)^2: above Ha ~ 1 it diverges
at relaxation 1, so use anderson_depth (> 0; a linear map: a few sweeps) or the time-dependent study. Time-dependent
study (laminar_flow time_mode 'transient'): explicit, the force lags the velocity by up to two coupling intervals;
stable while 2 every dt_lbm sigma B^2 / rho < 1 (MotionalDrive raises above, warns above 0.25: the steady state does
not depend on the lag). Non-finite currents / forces raise in the currents solver."""
import math

from ..core.constants import DTYPE, TENSOR_MESH
from ..model.definition_helpers import is_axisymmetric, mesh_kind_of, plain_number
from ..model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, CouplingType, Issue, Param
from ..physics.fluid.definition import fluid_materials
from ..physics.potential.mhd import (EMF_COUPLING, FORCE_COUPLING, FORCE_FIELDS, MHD_SCALARS, MOTIONAL_DRIVE_ROWS,
                                     MOTIONAL_DRIVE_SLOT, OUT_OF_PLANE_CIRCUITS)
from .coupling_term import CouplingGroup, CouplingTerm
from .definitions import CURRENTS_TYPE_NAME
from .definitions_fluid import FLUID_TYPE_NAME
from .index_terms import after_source_step, physics_and_type

MAGNETOSTATICS_TYPE_NAME = 'magnetostatics'   # = physics.magnetic.definition_magnetostatics (not imported)
MAGNETIC_PARAM = 'magnetic_physics'
FLOW_FORCE_SLOTS = ('body_force_x', 'body_force_y')
_FLUX_COMPONENTS = ('B_x', 'B_y', 'B_z')
_GEOMETRY_SETTING = 'geometry'
_TIME_MODE_SETTING = 'time_mode'   # laminar_flow: 'transient' steps in a time-dependent study
_CONDUCTIVITY = 'sigma_dc'
CHECK_TRANSFERS = 100      # MotionalDrive re-checks the explicit-step bound every this many transfers (one host read)
STABILITY_LIMIT = 1.0      # 2 every dt_lbm sigma B^2 / rho above which the explicit lagged force diverges (raise)
STABILITY_WARNING = 0.25   # ... above which the transient is distorted by the lag (warning)
PICARD_GAIN_WARNING = 1.0  # (2 Ha / pi)^2 at or above which the stationary loop needs Anderson mixing


# ---- transform (worker thread, run backend) ----
class MotionalDrive:
    """CouplingTerm transform (u_x, flow, currents) -> the float32 (6, nx, ny) motional_drive value in one kept buffer:
    rows 0-2 u x B [V/m] with u = (u_x, u_y, 0), rows 3-5 B [T] = the uniform (B_x, B_y, B_z) plus, with `magnetic`
    (a planar magnetostatics solver on the same mesh), its B_x / B_y. On the first transfer and every CHECK_TRANSFERS
    after, a transient flow's explicit-step bound 2 every dt_lbm max(sigma B^2 / rho) is checked (raise above
    STABILITY_LIMIT, one warning above STABILITY_WARNING into the currents' runtime_warnings)."""

    def __init__(self, name, uniform, magnetic, every):
        self.name = name
        self.uniform = tuple(DTYPE(value) for value in uniform)
        self.magnetic = magnetic
        self.every = int(every) if every else 1
        self.buffer = None
        self.transfers = 0
        self.warned = False

    def __call__(self, u_x, flow, currents):
        xp = currents.xp
        u_y = flow.state()['u_y']
        shape = (MOTIONAL_DRIVE_ROWS, *u_x.shape)
        if tuple(currents.domain.materials.shape) != tuple(u_x.shape):
            raise ValueError(f"coupling '{self.name}': the flow velocity of shape {tuple(u_x.shape)} is not on the "
                             f'currents grid {tuple(currents.domain.materials.shape)} (one mesh for both)')
        drive = self.buffer
        first = drive is None or tuple(drive.shape) != shape
        if first:
            drive = self.buffer = xp.zeros(shape, dtype=DTYPE)
            for row, value in zip((3, 4, 5), self.uniform):
                drive[row].fill(value)
        if self.magnetic is not None:   # B of the latest magnetostatics solve (+ the uniform part)
            magnetic_state = self.magnetic.state()
            for row, component, value in ((3, 'B_x', self.uniform[0]), (4, 'B_y', self.uniform[1])):
                field = magnetic_state[component]
                if tuple(field.shape) != tuple(u_x.shape):
                    raise ValueError(f"coupling '{self.name}': B of '{self.magnetic.name}' has shape "
                                     f'{tuple(field.shape)}, the flow {tuple(u_x.shape)} (one mesh for all three)')
                xp.add(field, value, out=drive[row])
        flux_x, flux_y, flux_z = drive[3], drive[4], drive[5]
        xp.multiply(u_y, flux_z, out=drive[0])        # (u x B)_x = u_y B_z
        xp.multiply(u_x, flux_z, out=drive[1])        # (u x B)_y = -u_x B_z
        xp.negative(drive[1], out=drive[1])
        xp.multiply(u_x, flux_y, out=drive[2])        # (u x B)_z = u_x B_y - u_y B_x
        drive[2] -= u_y * flux_x
        self.transfers += 1
        if self.transfers == 1 or self.transfers % CHECK_TRANSFERS == 0:
            self._check_step(flow, currents, drive)
        return drive

    def _check_step(self, flow, currents, drive):
        if getattr(flow, 'time_mode', 'stationary') != 'transient' or not flow.dt_lbm:
            return
        xp = currents.xp
        window = currents.system.window
        materials = currents.domain.materials
        rho = materials.rho[window]
        fluid = (materials.viscosity[window] > 0) & (rho > 0)
        sigma = xp.maximum(materials.sigma_dc_xx[window], materials.sigma_dc_zz[window])
        squared = drive[3][window] ** 2 + drive[4][window] ** 2 + drive[5][window] ** 2
        rate = float(xp.max(xp.where(fluid, sigma * squared / xp.where(fluid, rho, DTYPE(1.0)), DTYPE(0.0))))
        bound = 2.0 * self.every * float(flow.dt_lbm) * rate
        if not math.isfinite(bound):
            raise FloatingPointError(f"coupling '{self.name}': the magnetic braking rate sigma B^2 / rho is not finite")
        if bound > STABILITY_LIMIT:
            raise ValueError(f"coupling '{self.name}': the explicit Lorentz force is unstable: 2 every dt_lbm sigma "
                             f'B^2 / rho = {bound:.3g} > {STABILITY_LIMIT:g} (dt_lbm {flow.dt_lbm:.3g} s, every '
                             f'{self.every}): lower relaxation_time or the mesh size, set every 1, or use a '
                             'stationary study')
        if bound > STABILITY_WARNING and not self.warned:
            self.warned = True
            currents.runtime_warnings.append(
                f"coupling '{self.name}': 2 every dt_lbm sigma B^2 / rho = {bound:.3g} > {STABILITY_WARNING:g}: the "
                'lagged Lorentz force distorts the transient (the steady state is unaffected)')


def _create_emf(ctx, coupling_spec, values, every):
    """Enable the currents' motional drive (z circuit, Hartmann length, the flow's velocity arrays for Rm), then one
    overwriting term of motional_drive right after the flow steps (also reading u_y and the magnetostatics B)."""
    flow = ctx.sim.physics[coupling_spec.source]
    currents = ctx.sim.physics[coupling_spec.target]
    magnetic_name = values.get(MAGNETIC_PARAM) or ''
    magnetic = ctx.sim.physics[magnetic_name] if magnetic_name else None
    velocity = flow.state()
    currents.enable_motional_emf(values['out_of_plane_circuit'], values['length_scale'],
                                 (velocity['u_x'], velocity['u_y']))
    reads = ((coupling_spec.source, 'u_y'),) + (((magnetic_name, 'B_x'), (magnetic_name, 'B_y')) if magnetic else ())
    uniform = tuple(float(values[name]) for name in _FLUX_COMPONENTS)
    return CouplingTerm(coupling_spec.source, 'u_x', coupling_spec.target, MOTIONAL_DRIVE_SLOT,
                        MotionalDrive(coupling_spec.name, uniform, magnetic, every), every=every,
                        name=coupling_spec.name, after_source_step=after_source_step(ctx, coupling_spec, every),
                        also_reads=reads)


def _create_force(ctx, coupling_spec, values, every):
    """One 'sum' term per flow force slot, copying the currents' lorentz_force_x / _y right after they solve."""
    follow = after_source_step(ctx, coupling_spec, every)
    terms = [CouplingTerm(coupling_spec.source, field, coupling_spec.target, slot, None, every=every,
                          name=coupling_spec.name, after_source_step=follow, contribution='sum')
             for field, slot in zip(FORCE_FIELDS, FLOW_FORCE_SLOTS)]
    return CouplingGroup(terms, every=every, name=coupling_spec.name, after_source_step=follow)


def _writes_emf(vctx, coupling_spec):
    return {MOTIONAL_DRIVE_SLOT: ''}


def _writes_force(vctx, coupling_spec):
    return dict.fromkeys(FLOW_FORCE_SLOTS, 'sum')


# ---- validation (CPU) ----
def _settings(vctx, physics_spec, physics_type):
    return vctx.values(physics_type.settings, physics_spec.settings if isinstance(physics_spec.settings, dict) else {})


def _planar_tensor_issues(vctx, path, physics_spec, physics_type, mesh_name):
    """Errors: not on a tensor mesh, not on the flow's mesh, axisymmetric."""
    issues = []
    if mesh_kind_of(vctx, physics_spec) not in (None, TENSOR_MESH):
        issues.append(Issue('error', path, f"'{physics_spec.name}' runs on a {mesh_kind_of(vctx, physics_spec)} mesh: "
                                           'the MHD couplings need the flow\'s tensor mesh for every partner'))
    mesh = vctx.spec.find_mesh(physics_spec)
    if mesh is not None and mesh_name is not None and mesh.name != mesh_name:
        issues.append(Issue('error', path, f"'{physics_spec.name}' runs on mesh '{mesh.name}', the flow on "
                                           f"'{mesh_name}': the MHD couplings need one mesh for the flow, the currents "
                                           'and the magnetostatics (no grid transfer)'))
    if any(param.name == _GEOMETRY_SETTING for param in physics_type.settings):
        settings = _settings(vctx, physics_spec, physics_type)
        if settings is not None and is_axisymmetric(settings):
            issues.append(Issue('error', path, f"'{physics_spec.name}' is axisymmetric, but the flow is planar: set "
                                               'its geometry to planar'))
    return issues


def _flux_numbers(values):
    """(B_x, B_y, B_z) of the params as floats (0 for a value that is not a plain number: reported by the params)."""
    return tuple(float(values.get(name, 0.0)) if isinstance(values.get(name, 0.0), (int, float)) else 0.0
                 for name in _FLUX_COMPONENTS)


def _hartmann_issues(vctx, path, values, flux, magnetic_name, flow_spec, flow_type):
    """Info: Ha = |B| L sqrt(sigma / mu) of each fluid material with plain sigma_dc and viscosity (uniform B only);
    warnings: a fluid material without sigma_dc > 0, the stationary Picard gain (2 Ha / pi)^2 >= 1 without
    anderson_depth."""
    issues = []
    fluids = fluid_materials(vctx)
    for name, properties in fluids:
        sigma = plain_number(properties.get(_CONDUCTIVITY), vctx.parameters)
        if sigma is not None and sigma <= 0.0 or properties.get(_CONDUCTIVITY) is None:
            issues.append(Issue('warning', path, f"fluid material '{name}' has no sigma_dc > 0: no current is induced "
                                                 'in it (set the conductivity of the electrically conducting fluid)'))
    if magnetic_name:   # B is solved: Ha reported by the run (hartmann_number scalar)
        return issues
    magnitude = math.sqrt(sum(value * value for value in flux))
    length = float(values.get('length_scale') or 0.0) if isinstance(values.get('length_scale'), (int, float)) else 0.0
    if not length:
        sizes = [plain_number(size, vctx.parameters) for size in (vctx.spec.domain.size_x, vctx.spec.domain.size_y)]
        length = 0.5 * min(sizes) if all(size for size in sizes) else 0.0
    largest = 0.0
    for name, properties in fluids:
        sigma = plain_number(properties.get(_CONDUCTIVITY), vctx.parameters)
        viscosity = plain_number(properties.get('viscosity'), vctx.parameters)
        if not (magnitude and length and sigma and viscosity and sigma > 0.0 and viscosity > 0.0):
            continue
        hartmann = magnitude * length * math.sqrt(sigma / viscosity)
        largest = max(largest, hartmann)
        issues.append(Issue('info', path, f"Hartmann number of '{name}': Ha = |B| L sqrt(sigma / mu) = {hartmann:.4g} "
                                          f'(|B| = {magnitude:.4g} T, L = {length:.4g} m, sigma = {sigma:.4g} S/m, '
                                          f'mu = {viscosity:.4g} Pa s); Hartmann layers ~ L / Ha thick: resolve them '
                                          'with a few cells'))
    gain = (2.0 * largest / math.pi) ** 2
    study = vctx.spec.study
    depth = (study.settings or {}).get('anderson_depth', 0) if isinstance(study.settings, dict) else 0
    if vctx.study_type == STATIONARY_STUDY and gain >= PICARD_GAIN_WARNING and not depth:
        issues.append(Issue('warning', path, f'the stationary coupling loop brakes the flow explicitly: its gain ~ '
                                             f'(2 Ha / pi)^2 = {gain:.3g} >= 1 diverges without mixing: set the '
                                             'study anderson_depth (e.g. 5) or use a time-dependent study with a '
                                             'transient flow'))
    if vctx.study_type == TIME_DEPENDENT_STUDY and flow_spec is not None:
        settings = _settings(vctx, flow_spec, flow_type)
        if settings is not None and settings.get(_TIME_MODE_SETTING) != 'transient' and largest:
            issues.append(Issue('info', path, f"'{flow_spec.name}' marches to a steady state at every step: each "
                                              'coupling interval is a stationary Picard sweep (see the stationary '
                                              "study); time_mode 'transient' steps flow and force together"))
    return issues


def _validate_emf(vctx, coupling_spec, values):
    """Errors: not a 2D Cartesian model, a partner off the flow's tensor mesh or axisymmetric, an unknown / non-
    magnetostatics magnetic_physics, B_z together with an in-plane B; warning without any B; _hartmann_issues."""
    path = ('coupling', coupling_spec.name)
    issues = []
    if vctx.spec.dimensions != 2:
        issues.append(Issue('error', path, 'the MHD couplings run in 2D models only (3D: electric_currents runs on '
                                           'tetrahedra, fluid_flow_3d on the tensor grid, and these couplings do not '
                                           'transfer between the two yet)'))
    if vctx.spec.domain.coordinates != 'cartesian':
        issues.append(Issue('error', path, f'the MHD couplings need Cartesian coordinates (the domain is '
                                           f'{vctx.spec.domain.coordinates})'))
    flow_spec, flow_type = physics_and_type(vctx, coupling_spec.source)
    currents_spec, currents_type = physics_and_type(vctx, coupling_spec.target)
    if flow_spec is None or currents_spec is None:   # reported by the endpoint checks
        return issues
    flow_mesh = vctx.spec.find_mesh(flow_spec)
    mesh_name = None if flow_mesh is None else flow_mesh.name
    issues.extend(_planar_tensor_issues(vctx, path, currents_spec, currents_type, mesh_name))
    values = values or {}
    magnetic_name = values.get(MAGNETIC_PARAM) or ''
    if magnetic_name:
        magnetic_spec, magnetic_type = physics_and_type(vctx, magnetic_name)
        if magnetic_spec is None:
            issues.append(Issue('error', path, f"{MAGNETIC_PARAM} '{magnetic_name}' is no physics of the model"))
        elif magnetic_type.name != MAGNETOSTATICS_TYPE_NAME:
            issues.append(Issue('error', path, f"{MAGNETIC_PARAM} '{magnetic_name}' is a {magnetic_type.name}: B comes "
                                               f'from a {MAGNETOSTATICS_TYPE_NAME} physics (or leave it empty for the '
                                               'uniform B_x, B_y, B_z)'))
        else:
            issues.extend(_planar_tensor_issues(vctx, path, magnetic_spec, magnetic_type, mesh_name))
    flux = _flux_numbers(values)
    in_plane = bool(flux[0] or flux[1] or magnetic_name)
    if flux[2] and in_plane:
        issues.append(Issue('error', path, 'B_z together with an in-plane B: the in-plane current B_z drives crosses '
                                           'the in-plane B into an out-of-plane force the planar flow cannot take; '
                                           'use one orientation'))
    if not any(flux) and not magnetic_name:
        issues.append(Issue('warning', path, 'B is 0 (no magnetic physics, B_x = B_y = B_z = 0): no current is '
                                             'induced'))
    issues.extend(_hartmann_issues(vctx, path, values, flux, magnetic_name, flow_spec, flow_type))
    return issues


def _validate_force(vctx, coupling_spec, values):
    """Error without an enabled flow_currents_motional_emf from this flow to these currents (it enables the
    lorentz_force fields and holds B)."""
    path = ('coupling', coupling_spec.name)
    paired = any(coupling.enabled and coupling.type == EMF_COUPLING and coupling.source == coupling_spec.target
                 and coupling.target == coupling_spec.source for coupling in vctx.spec.couplings)
    if paired:
        return []
    return [Issue('error', path, f"{FORCE_COUPLING} needs an enabled {EMF_COUPLING} from '{coupling_spec.target}' "
                                 f"to '{coupling_spec.source}': it carries B and enables the Lorentz force fields")]


# ---- types ----
def _flux_param(axis):
    return Param(f'B_{axis}', 'float', 0.0, label=f'Flux density {axis}', unit='T',
                 help=f'{axis} component of a uniform applied flux density B (added to the B of magnetic_physics when '
                      'set). 2D planar flows: B_z (out of plane) drives in-plane currents through the potential, '
                      'B_x / B_y (in plane) the out-of-plane current J_z; not both.',
                 tip=f'Applied magnetic flux density along {axis}, the same everywhere.')


MHD_EMF_PARAMS = (
    _flux_param('x'), _flux_param('y'), _flux_param('z'),
    Param(MAGNETIC_PARAM, 'ref', None, label='Field from magnetostatics', ref_kind='physics', optional=True,
          help='A planar magnetostatics physics on the same tensor mesh whose solved B_x / B_y is the applied field '
               '(plus the uniform B_x, B_y); empty: the uniform B only. B is never changed by the induced currents '
               '(inductionless: Rm << 1).',
          tip='Magnetostatics physics whose field the flow moves through; empty uses the uniform field.'),
    Param('out_of_plane_circuit', 'choice', 'open', label='Out-of-plane circuit', choices=OUT_OF_PLANE_CIRCUITS,
          choice_labels=(('open', 'Open: no net current (insulating ends)'),
                         ('shorted', 'Shorted: no axial field (conducting ends)')),
          help='How the out-of-plane current J_z = sigma ((u x B)_z + E_z) of an in-plane B closes along z (E_z one '
               "constant: z invariance): 'open' = zero net current over the conducting window cells (insulating end "
               "plates far along z: the Hartmann channel, its walls' conductivity the wall material's sigma_dc), "
               "'shorted' = E_z 0 (ideally conducting end plates). Unused with B_z only.",
          tip='Whether the current across the plane can return outside the model (shorted) or must return inside '
              'it (open).'),
    Param('length_scale', 'float', 0.0, label='Hartmann length', unit='m', min=0.0,
          help='Length L of the Hartmann number Ha = B L sqrt(sigma / mu) (the hartmann_number scalar and the '
               'validation note): the half-width of the channel across B; 0 = half the smaller window side.',
          tip='Half-width of the channel across the field; zero uses half the smaller side of the window.'),
)

_COMMON_TEXT = (
    ' Inductionless MHD (B never changed by J: Rm = mu0 sigma U L << 1, a runtime warning above 0.1 at the largest '
    'flow speed and the window size), 2D planar laminar_flow and electric_currents (and the magnetostatics) on one '
    'tensor mesh, Cartesian; not in 3D (electric_currents runs on tetrahedra there). Stationary study: Gauss-Seidel '
    'fixed point of the steady flow and the potential with the force a loop-back; its gain ~ (2 Ha / pi)^2 needs '
    'anderson_depth above Ha ~ 1 (validation warns). Time-dependent study (time_mode transient): explicit, the force '
    'lags the velocity by up to two coupling intervals, stable while 2 every dt_lbm sigma B^2 / rho < 1 (raises '
    'above, warns above 0.25). Walls: their conductivity is the sigma_dc of the wall material (0 = insulating), '
    'electrodes the voltage features of electric_currents (hold one potential when only J_z flows).')

MHD_EMF_TYPE = CouplingType(
    EMF_COUPLING, 'Motional EMF (flow -> electric currents, MHD)', FLUID_TYPE_NAME, CURRENTS_TYPE_NAME,
    params=MHD_EMF_PARAMS,
    summary='Lets a conducting fluid moving through a magnetic field drive electric currents (magnetohydrodynamics).',
    description='u x B of the flow and B into the motional_drive slot of electric_currents at each transfer (right '
                'after the flow steps; B uniform from B_x / B_y / B_z, plus the solved B_x / B_y of magnetic_physics). '
                'The currents solve -div(sigma grad V) = -div(sigma u x B) for the in-plane EMF (B_z) and publish J = '
                'sigma (E + u x B), J_z = sigma ((u x B)_z + E_z) for an in-plane B (out_of_plane_circuit: open = no '
                'net J_z, shorted = E_z 0), q_joule = |J|^2 / sigma, lorentz_force_x / _y = (J x B)_x / _y and the '
                'scalars joule_loss [W/m] (window integral of q_joule), hartmann_number (|B| L sqrt(sigma / mu), '
                'maxima over the fluid cells, L = length_scale) and magnetic_reynolds_number (mu0 sigma max|u| L, L = '
                'the larger window side): derived values <currents>_hartmann_number, ... Pair it with '
                f'{FORCE_COUPLING} for the force on the flow. B_z together with an in-plane B is refused (an '
                'out-of-plane force); with an in-plane B the only current must be J_z (one held potential, no '
                'electrode drive: the solver raises otherwise).' + _COMMON_TEXT,
    create=_create_emf,
    validate=_validate_emf,
    writes=_writes_emf,
    mesh_transfer=None,
    target_scalar_outputs=MHD_SCALARS)

MHD_FORCE_TYPE = CouplingType(
    FORCE_COUPLING, 'Lorentz force (electric currents -> flow, MHD)', CURRENTS_TYPE_NAME, FLUID_TYPE_NAME,
    summary='Pushes the flow with the magnetic force on the induced currents (magnetohydrodynamic braking or '
            'pumping).',
    description='The Lorentz force density J x B [N/m^3] of the currents (their lorentz_force_x / _y fields, B from '
                f'{EMF_COUPLING}) into the flow\'s body_force_x / _y as a \'sum\' contribution (other body-force '
                'contributors add; an overwriting one, heat_flow_buoyancy, cannot share the slots), right after each '
                f'currents solve. Needs {EMF_COUPLING} on the same pair (validation error).' + _COMMON_TEXT,
    create=_create_force,
    validate=_validate_force,
    writes=_writes_force,
    mesh_transfer=None)


def register(registry, physics):
    """flow_currents_motional_emf and currents_flow_lorentz_force when laminar_flow and electric_currents are registered
    (physics: definitions.RegisteredPhysics)."""
    if not {FLUID_TYPE_NAME, CURRENTS_TYPE_NAME} <= physics.names:
        return
    registry.register_coupling(MHD_EMF_TYPE)
    registry.register_coupling(MHD_FORCE_TYPE)
    registry.register_selftests(_selftest_cases)


def _selftest_cases():
    """The MHD SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_mhd import MHD_CASES
    return MHD_CASES
