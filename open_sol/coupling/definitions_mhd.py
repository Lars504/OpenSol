"""Magnetohydrodynamic coupling types in the inductionless (low magnetic Reynolds number) approximation between a
flow (laminar_flow in 2D, fluid_flow_3d in 3D) and electric_currents (flow_currents_motional_emf,
currents_flow_lorentz_force); B uniform (coupling params) and / or from a magnetostatics on the currents' mesh;
discovered and registered by definitions.register.

Model (solver side, the 2D z circuit and the 3D element drive: physics/potential/mhd.py):
    J = sigma (-grad V + u x B),  div J = 0,  f = J x B into the flow;  B is not changed by J (Rm = mu0 sigma U L << 1).
2D planar flows (u_z = 0), laminar_flow on a tensor mesh, electric_currents (and the magnetostatics) on the same tensor
mesh or on one triangle mesh: an out-of-plane B_z gives an in-plane EMF B_z (u_y, -u_x) and in-plane currents (the
potential solve), an in-plane B the EMF (u x B)_z and the out-of-plane current J_z = sigma ((u x B)_z + E_z), E_z one
constant per window: 'open' (zero net J_z, insulating end plates: the classic Hartmann problem; Hartmann walls = the
faces normal to B, their conductivity = the wall material's sigma_dc) or 'shorted' (E_z = 0). Both at once (B_z with an
in-plane B, or applied in-plane currents across an in-plane B) give an out-of-plane force the planar flow cannot take:
a validation error, and the currents solver raises when the dropped force exceeds 1e-3 of the in-plane one. Currents on
triangles: the EMF coupling runs there ('field': u_x / u_y interpolated at the element centroids, the flow's viscosity
painted by partner_materials) and writes the (6, n_elements) drive (u x B zeroed outside the fluid elements); the force
coupling moves lorentz_force_x / _y conservatively onto the flow grid ('value'); no mirror planes. No axisymmetric
(r, z) model: laminar_flow is planar (an (r, z) flow under an azimuthal B is not modelled).
3D: fluid_flow_3d on its tensor grid, electric_currents (and a magnetostatics_3d giving B) on one tetrahedron mesh. The
EMF coupling runs on the tetrahedra ('field': u_x / u_y / u_z interpolated at the element centroids, the flow's
viscosity painted there by partner_materials) and writes the (6, n_elements) drive, u x B zeroed outside the fluid
elements; the force coupling moves lorentz_force_x / _y / _z conservatively ('value': totals kept) onto the flow grid.
Walls: insulating = sigma_dc 0 or an insulated outer face, conducting = their sigma_dc, electrodes / end plates =
voltage features (floating ones read the open-circuit EMF); no z circuit, no mirror planes (validation errors).

Staggered scheme (one per study, both the runner's coupling order): flow -> flow_currents_motional_emf (right after the
flow steps) -> electric_currents solve -> currents_flow_lorentz_force (right after it) -> the next flow step / march.
Stationary study: the Gauss-Seidel fixed point of steady flow marches and potential solves; the force is a loop-back
(relaxed / Anderson-mixed). Its Picard map amplifies the magnetic braking by ~ (2 Ha / pi)^2: above Ha ~ 1 it diverges
at relaxation 1, so use anderson_depth (> 0; a linear map: a few sweeps) or the time-dependent study. Time-dependent
study (time_mode 'transient'): explicit, the force lags the velocity by up to two coupling intervals; stable while 2
every dt_lbm sigma B^2 / rho < 1 (MotionalDrive: refused above unless model_check overrides it, warns above 0.25: the
steady state does not depend on the lag). Non-finite currents / forces raise in the currents solver."""
import math

from ..core.constants import DTYPE, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..core.mirror import mirror_faces
from ..core.model_check import model_check_of
from ..model.definition_helpers import is_axisymmetric, mesh_kind_of, plain_number
from ..model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, CouplingType, Issue, Param
from ..model.varied_values import stays_idle
from ..physics.fluid.definition import fluid_materials
from ..physics.potential.mhd import (EMF_COUPLING, FORCE_COUPLING, FORCE_FIELDS, FORCE_FIELDS_3D, MHD_SCALARS,
                                     MOTIONAL_DRIVE_ROWS, MOTIONAL_DRIVE_SLOT, OUT_OF_PLANE_CIRCUITS)
from .coupling_term import CouplingGroup, CouplingTerm
from .definitions import CURRENTS_TYPE_NAME
from .definitions_fluid import FLUID_TYPE_NAME
from .definitions_heat_fluid import FLUID_3D_TYPE_NAME
from .index_terms import after_source_step, physics_and_type

MAGNETOSTATICS_TYPE_NAME = 'magnetostatics'   # = physics.magnetic.definition_magnetostatics (not imported)
MAGNETOSTATICS_3D_TYPE_NAME = 'magnetostatics_3d'   # = physics.magnetic.definition3d (not imported)
MAGNETIC_PARAM = 'magnetic_physics'
FLOW_FORCE_SLOTS = ('body_force_x', 'body_force_y')
FLOW_FORCE_SLOTS_3D = FLOW_FORCE_SLOTS + ('body_force_z',)   # fluid_flow_3d
_FLUX_COMPONENTS = ('B_x', 'B_y', 'B_z')
_VELOCITY_COMPONENTS = ('u_x', 'u_y', 'u_z')
_GEOMETRY_SETTING = 'geometry'
_TIME_MODE_SETTING = 'time_mode'   # laminar_flow: 'transient' steps in a time-dependent study
_CONDUCTIVITY = 'sigma_dc'
CHECK_TRANSFERS = 100      # MotionalDrive re-checks the explicit-step bound every this many transfers (one host read)
STABILITY_LIMIT = 1.0      # 2 every dt_lbm sigma B^2 / rho above which the explicit lagged force diverges (refusal)
STABILITY_WARNING = 0.25   # ... above which the transient is distorted by the lag (warning)
PICARD_GAIN_WARNING = 1.0  # (2 Ha / pi)^2 at or above which the stationary loop needs Anderson mixing


# ---- transform (worker thread, run backend) ----
class MotionalDrive:
    """CouplingTerm transform (u_x, flow, currents) -> the float32 (6, nx, ny) motional_drive value in one kept buffer:
    rows 0-2 u x B [V/m] with u = (u_x, u_y, 0), rows 3-5 B [T] = the uniform (B_x, B_y, B_z) plus, with `magnetic`
    (a planar magnetostatics solver on the same mesh), its B_x / B_y. On the first transfer and every CHECK_TRANSFERS
    after, a transient flow's explicit-step bound 2 every dt_lbm max(sigma B^2 / rho) is checked (above
    STABILITY_LIMIT refused: core.model_check; one warning above STABILITY_WARNING into the currents'
    runtime_warnings)."""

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

    def _braking_rate(self, currents, drive) -> float:
        """Largest sigma B^2 / rho [1/s] over the fluid window cells (one host read)."""
        xp = currents.xp
        window = currents.system.window
        materials = currents.domain.materials
        sigma = xp.maximum(materials.sigma_dc_xx[window], materials.sigma_dc_zz[window])
        squared = drive[3][window] ** 2 + drive[4][window] ** 2 + drive[5][window] ** 2
        return _largest_rate(xp, materials.rho[window], materials.viscosity[window], sigma, squared)

    def _check_step(self, flow, currents, drive):
        if getattr(flow, 'time_mode', 'stationary') != 'transient' or not flow.dt_lbm:
            return
        rate = self._braking_rate(currents, drive)
        bound = 2.0 * self.every * float(flow.dt_lbm) * rate
        if not math.isfinite(bound):
            raise FloatingPointError(f"coupling '{self.name}': the magnetic braking rate sigma B^2 / rho is not finite")
        if bound > STABILITY_LIMIT:
            model_check_of(currents.domain).refuse(
                f"coupling '{self.name}': the explicit Lorentz force is unstable: 2 every dt_lbm sigma B^2 / rho = "
                f'{bound:.3g} > {STABILITY_LIMIT:g} (dt_lbm {flow.dt_lbm:.3g} s, every {self.every}): lower '
                'relaxation_time or the mesh size, set every 1, or use a stationary study',
                'the force still lags the velocity by a coupling interval, so the flow may oscillate from interval to '
                'interval or grow until it is no longer finite; the transient is unreliable',
                key=(self.name, 'explicit Lorentz force'))
            return
        if bound > STABILITY_WARNING and not self.warned:
            self.warned = True
            currents.runtime_warnings.append(
                f"coupling '{self.name}': 2 every dt_lbm sigma B^2 / rho = {bound:.3g} > {STABILITY_WARNING:g}: the "
                'lagged Lorentz force distorts the transient (the steady state is unaffected)')


class MotionalDrive3D(MotionalDrive):
    """CouplingTerm transform (u_x, flow, currents) on a tetrahedron-mesh electric_currents -> the float32 (6,
    n_elements) motional_drive value in one kept buffer: rows 0-2 u x B [V/m] with u = (u_x, u_y, u_z) of the flow
    seen on the tetrahedra (a TransferredPhysics: the velocity interpolated at the element centroids, its viscosity
    painted on the elements), 0 outside the fluid elements (viscosity 0: the interpolation reaches walls next to the
    fluid); rows 3-5 B [T] = the uniform (B_x, B_y, B_z) plus, with `magnetic` (a magnetostatics_3d on the same
    tetrahedra), its element-mean B_x / B_y / B_z. The explicit-step check as MotionalDrive, over the fluid
    elements. MotionalDriveTriangles: the planar form on triangles."""

    planar = False             # True: u_z = 0, B_x / B_y of a planar magnetostatics (MotionalDriveTriangles)
    mesh_text = 'tetrahedra'

    def __call__(self, u_x, flow, currents):
        xp = currents.xp
        state = flow.state()
        u_y = state['u_y']
        u_z = None if self.planar else state['u_z']
        count = int(currents.domain.mesh.n_elements)
        if tuple(u_x.shape) != (count,):
            raise ValueError(f"coupling '{self.name}': the flow velocity of shape {tuple(u_x.shape)} is not per "
                             f'element of the currents {self.mesh_text} ({count})')
        drive = self.buffer
        if drive is None or tuple(drive.shape) != (MOTIONAL_DRIVE_ROWS, count):
            drive = self.buffer = xp.zeros((MOTIONAL_DRIVE_ROWS, count), dtype=DTYPE)
            for row, value in zip((3, 4, 5), self.uniform):
                drive[row].fill(value)
        if self.magnetic is not None:   # B of the latest magnetostatics(_3d) solve (+ the uniform part)
            magnetic_state = self.magnetic.state()
            components = _FLUX_COMPONENTS[:2] if self.planar else _FLUX_COMPONENTS
            for row, component, value in zip((3, 4, 5), components, self.uniform):
                field = magnetic_state[component]
                if tuple(field.shape) != (count,):
                    raise ValueError(f"coupling '{self.name}': B of '{self.magnetic.name}' has shape "
                                     f'{tuple(field.shape)}, not one value per element of the currents '
                                     f'{self.mesh_text} ({count}): one {self.mesh_text} mesh for both')
                xp.add(field, value, out=drive[row])
        flux_x, flux_y, flux_z = drive[3], drive[4], drive[5]
        if self.planar:   # u_z = 0
            xp.multiply(u_y, flux_z, out=drive[0])    # (u x B)_x = u_y B_z
            xp.multiply(u_x, flux_z, out=drive[1])    # (u x B)_y = -u_x B_z
            xp.negative(drive[1], out=drive[1])
        else:
            xp.multiply(u_y, flux_z, out=drive[0])    # (u x B)_x = u_y B_z - u_z B_y
            drive[0] -= u_z * flux_y
            xp.multiply(u_z, flux_x, out=drive[1])    # (u x B)_y = u_z B_x - u_x B_z
            drive[1] -= u_x * flux_z
        xp.multiply(u_x, flux_y, out=drive[2])        # (u x B)_z = u_x B_y - u_y B_x
        drive[2] -= u_y * flux_x
        drive[:3] *= currents.domain.materials.viscosity > 0   # fluid elements only
        self.transfers += 1
        if self.transfers == 1 or self.transfers % CHECK_TRANSFERS == 0:
            self._check_step(flow, currents, drive)
        return drive

    def _braking_rate(self, currents, drive) -> float:
        """Largest sigma B^2 / rho [1/s] over the fluid elements (one host read)."""
        xp = currents.xp
        materials = currents.domain.materials
        sigma = xp.maximum(xp.maximum(materials.sigma_dc_xx, materials.sigma_dc_yy), materials.sigma_dc_zz)
        squared = drive[3] ** 2 + drive[4] ** 2 + drive[5] ** 2
        return _largest_rate(xp, materials.rho, materials.viscosity, sigma, squared)


class MotionalDriveTriangles(MotionalDrive3D):
    """MotionalDrive3D on a triangle-mesh planar electric_currents: u = (u_x, u_y, 0) of the flow seen on the triangles
    (interpolated at the element centroids, its viscosity painted there), u x B 0 outside the fluid elements; B = the
    uniform (B_x, B_y, B_z) plus, with `magnetic` (a planar magnetostatics on the same triangles), its element-mean
    B_x / B_y."""

    planar = True
    mesh_text = 'triangles'


def _largest_rate(xp, rho, viscosity, sigma, squared) -> float:
    """max of sigma |B|^2 / rho over the cells / elements with viscosity > 0 and rho > 0 (0 without any)."""
    fluid = (viscosity > 0) & (rho > 0)
    return float(xp.max(xp.where(fluid, sigma * squared / xp.where(fluid, rho, DTYPE(1.0)), DTYPE(0.0))))


def _create_emf(ctx, coupling_spec, values, every):
    """Enable the currents' motional drive (z circuit, Hartmann length, the flow's velocity arrays for Rm), then one
    overwriting term of motional_drive right after the flow steps (also reading u_y (3D: u_z) and the magnetostatics
    B). Currents on triangles / tetrahedra: the create runs on the currents' mesh (ctx), the transform sees the flow
    there as a TransferredPhysics (builder)."""
    flow = ctx.sim.physics[coupling_spec.source]
    currents = ctx.sim.physics[coupling_spec.target]
    magnetic_name = values.get(MAGNETIC_PARAM) or ''
    magnetic = ctx.sim.physics[magnetic_name] if magnetic_name else None
    velocity = flow.state()
    three_d = ctx.spec.is_3d
    components = _VELOCITY_COMPONENTS if three_d else _VELOCITY_COMPONENTS[:2]
    fluxes = _FLUX_COMPONENTS if three_d else _FLUX_COMPONENTS[:2]
    currents.enable_motional_emf(values['out_of_plane_circuit'], values['length_scale'],
                                 tuple(velocity[name] for name in components))
    reads = (tuple((coupling_spec.source, name) for name in components[1:])
             + (tuple((magnetic_name, name) for name in fluxes) if magnetic else ()))
    uniform = tuple(float(values[name]) for name in _FLUX_COMPONENTS)
    if three_d:
        transform_class = MotionalDrive3D
    elif ctx.domain.grid_kind == TRIANGLE_MESH:   # the create runs on the currents' mesh ('field')
        transform_class = MotionalDriveTriangles
    else:
        transform_class = MotionalDrive
    transform = transform_class(coupling_spec.name, uniform, magnetic, every)
    return CouplingTerm(coupling_spec.source, 'u_x', coupling_spec.target, MOTIONAL_DRIVE_SLOT, transform,
                        every=every, name=coupling_spec.name,
                        after_source_step=after_source_step(ctx, coupling_spec, every), also_reads=reads)


def _create_force(ctx, coupling_spec, values, every):
    """One 'sum' term per flow force slot (2D: x, y; 3D: x, y, z), copying the currents' lorentz_force_* right after
    they solve (currents on triangles / tetrahedra: moved conservatively onto the flow grid by the builder's value
    transfer)."""
    follow = after_source_step(ctx, coupling_spec, every)
    fields, slots = (FORCE_FIELDS_3D, FLOW_FORCE_SLOTS_3D) if ctx.spec.is_3d else (FORCE_FIELDS, FLOW_FORCE_SLOTS)
    terms = [CouplingTerm(coupling_spec.source, field, coupling_spec.target, slot, None, every=every,
                          name=coupling_spec.name, after_source_step=follow, contribution='sum', initial_transfer=True)
             for field, slot in zip(fields, slots)]
    return CouplingGroup(terms, every=every, name=coupling_spec.name, after_source_step=follow)


def _writes_emf(vctx, coupling_spec):
    return {MOTIONAL_DRIVE_SLOT: ''}


def _writes_force(vctx, coupling_spec):
    """The flow's body_force_x / _y (fluid_flow_3d: also _z) as 'sum' contributions."""
    _, flow_type = physics_and_type(vctx, coupling_spec.target)
    three_d = flow_type is not None and flow_type.name == FLUID_3D_TYPE_NAME
    return dict.fromkeys(FLOW_FORCE_SLOTS_3D if three_d else FLOW_FORCE_SLOTS, 'sum')


# ---- validation (CPU) ----
def _settings(vctx, physics_spec, physics_type):
    return vctx.values(physics_type.settings, physics_spec.settings if isinstance(physics_spec.settings, dict) else {})


def _axisymmetric_issues(vctx, path, physics_spec, physics_type):
    """Error: an axisymmetric (r, z) partner (the MHD couplings are planar: laminar_flow has no (r, z) form)."""
    if not any(param.name == _GEOMETRY_SETTING for param in physics_type.settings):
        return []
    settings = _settings(vctx, physics_spec, physics_type)
    if settings is None or not is_axisymmetric(settings):
        return []
    return [Issue('error', path, f"'{physics_spec.name}' is axisymmetric: the 2D MHD couplings are planar only "
                                 '(laminar_flow has no axisymmetric (r, z) form, so a swirl-free (r, z) flow under an '
                                 'azimuthal B is not modelled); set its geometry to planar')]


def _planar_tensor_issues(vctx, path, physics_spec, physics_type, mesh_name):
    """Errors (currents on the flow's tensor mesh): not on a tensor mesh, not on the flow's mesh, axisymmetric."""
    issues = []
    if mesh_kind_of(vctx, physics_spec) not in (None, TENSOR_MESH):
        issues.append(Issue('error', path, f"'{physics_spec.name}' runs on a {mesh_kind_of(vctx, physics_spec)} mesh: "
                                           'with the currents on the flow\'s tensor mesh the MHD couplings need every '
                                           'partner there (or put the currents and the magnetostatics on one triangle '
                                           'mesh)'))
    mesh = vctx.spec.find_mesh(physics_spec)
    if mesh is not None and mesh_name is not None and mesh.name != mesh_name:
        issues.append(Issue('error', path, f"'{physics_spec.name}' runs on mesh '{mesh.name}', the flow on "
                                           f"'{mesh_name}': on tensor meshes the MHD couplings need one mesh for the "
                                           'flow, the currents and the magnetostatics (no grid transfer between tensor '
                                           'meshes; electric_currents on a triangle mesh takes the flow by '
                                           'interpolation)'))
    issues.extend(_axisymmetric_issues(vctx, path, physics_spec, physics_type))
    return issues


def _currents_mesh_issues(vctx, path, magnetic_spec, currents_spec, magnetic_type, mesh_text):
    """Error: the magnetostatics not on the currents' element mesh (B is read per element)."""
    mesh, currents_mesh = vctx.spec.find_mesh(magnetic_spec), vctx.spec.find_mesh(currents_spec)
    if mesh is None or currents_mesh is None or mesh.name == currents_mesh.name:
        return []
    return [Issue('error', path, f"'{magnetic_spec.name}' runs on mesh '{mesh.name}', the currents on "
                                 f"'{currents_mesh.name}': B is read per element, so the {magnetic_type} needs the "
                                 f"currents' {mesh_text} mesh")]


def _triangle_issues(vctx, path, currents_spec, currents_type, magnetic_name):
    """2D errors with electric_currents on triangles (the flow on its tensor mesh): axisymmetric currents, mirror planes
    in the model, a magnetic_physics not a planar magnetostatics on the currents' triangles."""
    issues = _axisymmetric_issues(vctx, path, currents_spec, currents_type)
    faces = mirror_faces(vctx.spec)
    if faces:
        issues.append(Issue('error', path, f"the model has mirror planes ({', '.join(sorted(faces))}): with the "
                                           'currents on triangles the MHD couplings do not map the motional EMF '
                                           'through them; model the whole section'))
    if magnetic_name:
        issues.extend(_magnetic_issues(
            vctx, path, magnetic_name, MAGNETOSTATICS_TYPE_NAME,
            lambda magnetic_spec, magnetic_type: (
                _currents_mesh_issues(vctx, path, magnetic_spec, currents_spec, MAGNETOSTATICS_TYPE_NAME, 'triangle')
                + _axisymmetric_issues(vctx, path, magnetic_spec, magnetic_type))))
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
        if ((sigma is not None and sigma <= 0.0 or properties.get(_CONDUCTIVITY) is None)
                and stays_idle(vctx, properties, (_CONDUCTIVITY,))):
            issues.append(Issue('warning', path, f"fluid material '{name}' has no sigma_dc > 0: no current is induced "
                                                 'in it (set the conductivity of the electrically conducting fluid)'))
    if magnetic_name:   # B is solved: Ha reported by the run (hartmann_number scalar)
        return issues
    magnitude = math.sqrt(sum(value * value for value in flux))
    length = float(values.get('length_scale') or 0.0) if isinstance(values.get('length_scale'), (int, float)) else 0.0
    if not length:
        domain = vctx.spec.domain
        sides = (domain.size_x, domain.size_y) + ((domain.size_z,) if vctx.spec.is_3d else ())
        sizes = [plain_number(size, vctx.parameters) for size in sides]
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


def _magnetic_issues(vctx, path, magnetic_name, expected_type, check):
    """Errors: magnetic_physics not a physics of the model or not of expected_type; else check(spec, type) -> issues
    (its mesh)."""
    magnetic_spec, magnetic_type = physics_and_type(vctx, magnetic_name)
    if magnetic_spec is None:
        return [Issue('error', path, f"{MAGNETIC_PARAM} '{magnetic_name}' is no physics of the model")]
    if magnetic_type.name != expected_type:
        return [Issue('error', path, f"{MAGNETIC_PARAM} '{magnetic_name}' is a {magnetic_type.name}: B comes from a "
                                     f'{expected_type} physics here (or leave it empty for the uniform B_x, B_y, '
                                     'B_z)')]
    return check(magnetic_spec, magnetic_type)


def _three_d_issues(vctx, path, flow_spec, flow_type, currents_spec, values, magnetic_name):
    """3D errors: the flow not fluid_flow_3d, the currents not on tetrahedra, out_of_plane_circuit 'shorted' (the 2D
    z circuit), mirror planes in the model, a magnetic_physics not a magnetostatics_3d on the currents' mesh."""
    issues = []
    if flow_type.name != FLUID_3D_TYPE_NAME:
        issues.append(Issue('error', path, f"'{flow_spec.name}' is a {flow_type.name}: 3D MHD couples a "
                                           f'{FLUID_3D_TYPE_NAME}'))
    kind = mesh_kind_of(vctx, currents_spec)
    if kind not in (None, TETRAHEDRON_MESH):
        issues.append(Issue('error', path, f"'{currents_spec.name}' runs on a {kind} mesh: in 3D the MHD couplings "
                                           'need electric_currents on a tetrahedra mesh'))
    if values.get('out_of_plane_circuit', 'open') != 'open':
        issues.append(Issue('error', path, "out_of_plane_circuit 'shorted' is the 2D z circuit: in 3D the current "
                                           'closes inside the modelled volume; draw the end plates (voltage features '
                                           "or a conducting material) and keep 'open'"))
    faces = mirror_faces(vctx.spec)
    if faces:
        issues.append(Issue('error', path, f"the model has mirror planes ({', '.join(sorted(faces))}): the 3D MHD "
                                           'couplings do not map the motional EMF through them; model the whole '
                                           'volume'))
    if magnetic_name:
        issues.extend(_magnetic_issues(
            vctx, path, magnetic_name, MAGNETOSTATICS_3D_TYPE_NAME,
            lambda magnetic_spec, _: _currents_mesh_issues(vctx, path, magnetic_spec, currents_spec,
                                                           MAGNETOSTATICS_3D_TYPE_NAME, 'tetrahedra')))
    return issues


def _validate_emf(vctx, coupling_spec, values):
    """Errors: a 1D or non-Cartesian model; 2D: currents on triangles: _triangle_issues, else a partner off the flow's
    tensor mesh or axisymmetric, a magnetic_physics not a magnetostatics there; B_z together with an in-plane B; 3D:
    _three_d_issues; warning without any B; _hartmann_issues."""
    path = ('coupling', coupling_spec.name)
    issues = []
    three_d = vctx.spec.dimensions == 3
    if vctx.spec.dimensions not in (2, 3):
        issues.append(Issue('error', path, 'the MHD couplings run in 2D (planar) and 3D models, not in 1D'))
    if vctx.spec.domain.coordinates != 'cartesian':
        issues.append(Issue('error', path, f'the MHD couplings need Cartesian coordinates (the domain is '
                                           f'{vctx.spec.domain.coordinates})'))
    flow_spec, flow_type = physics_and_type(vctx, coupling_spec.source)
    currents_spec, currents_type = physics_and_type(vctx, coupling_spec.target)
    if flow_spec is None or currents_spec is None:   # reported by the endpoint checks
        return issues
    values = values or {}
    magnetic_name = values.get(MAGNETIC_PARAM) or ''
    flux = _flux_numbers(values)
    if three_d:
        issues.extend(_three_d_issues(vctx, path, flow_spec, flow_type, currents_spec, values, magnetic_name))
    elif mesh_kind_of(vctx, currents_spec) == TRIANGLE_MESH:   # the flow's velocity interpolated onto the triangles
        issues.extend(_triangle_issues(vctx, path, currents_spec, currents_type, magnetic_name))
    else:
        flow_mesh = vctx.spec.find_mesh(flow_spec)
        mesh_name = None if flow_mesh is None else flow_mesh.name
        issues.extend(_planar_tensor_issues(vctx, path, currents_spec, currents_type, mesh_name))
        if magnetic_name:
            issues.extend(_magnetic_issues(
                vctx, path, magnetic_name, MAGNETOSTATICS_TYPE_NAME,
                lambda magnetic_spec, magnetic_type: _planar_tensor_issues(vctx, path, magnetic_spec, magnetic_type,
                                                                           mesh_name)))
    if not three_d:
        in_plane = bool(flux[0] or flux[1] or magnetic_name)
        if flux[2] and in_plane:
            issues.append(Issue('error', path, 'B_z together with an in-plane B: the in-plane current B_z drives '
                                               'crosses the in-plane B into an out-of-plane force the planar flow '
                                               'cannot take; use one orientation'))
    if not any(flux) and not magnetic_name and stays_idle(vctx, coupling_spec.params, _FLUX_COMPONENTS):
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
                      'B_x / B_y (in plane) the out-of-plane current J_z; not both. 3D: any direction.',
                 tip=f'Applied magnetic flux density along {axis}, the same everywhere.')


MHD_EMF_PARAMS = (
    _flux_param('x'), _flux_param('y'), _flux_param('z'),
    Param(MAGNETIC_PARAM, 'ref', None, label='Field from magnetostatics', ref_kind='physics', optional=True,
          help='The magnetostatics whose solved B is the applied field (plus the uniform B_x, B_y, B_z): 2D a planar '
               'magnetostatics on the currents\' mesh (the flow\'s tensor mesh, or the currents\' triangles: its '
               'element-mean B_x / B_y), 3D a magnetostatics_3d on the currents\' tetrahedra (its element-mean B_x / '
               'B_y / B_z); empty: the uniform B only. B is never changed by the induced currents (inductionless: Rm '
               '<< 1).',
          tip='Magnetostatics physics whose field the flow moves through; empty uses the uniform field.'),
    Param('out_of_plane_circuit', 'choice', 'open', label='Out-of-plane circuit', choices=OUT_OF_PLANE_CIRCUITS,
          choice_labels=(('open', 'Open: no net current (insulating ends)'),
                         ('shorted', 'Shorted: no axial field (conducting ends)')),
          help='2D only (tensor mesh or triangles): how the out-of-plane current J_z = sigma ((u x B)_z + E_z) of an '
               "in-plane B closes along z (E_z one constant: z invariance): 'open' = zero net current over the "
               "conducting window cells / elements "
               "(insulating end plates far along z: the Hartmann channel, its walls' conductivity the wall material's "
               "sigma_dc), 'shorted' = E_z 0 (ideally conducting end plates). Unused with B_z only. 3D: 'open' only "
               "(the current closes inside the modelled volume: draw end plates as voltage features; 'shorted' is a "
               'validation error).',
          tip='Flat models only: whether the current across the plane can return outside the model (shorted) or '
              'must return inside it (open).'),
    Param('length_scale', 'float', 0.0, label='Hartmann length', unit='m', min=0.0,
          help='Length L of the Hartmann number Ha = B L sqrt(sigma / mu) (the hartmann_number scalar and the '
               'validation note): the half-width of the channel across B; 0 = half the smallest window side.',
          tip='Half-width of the channel across the field; zero uses half the smallest side of the window.'),
)

_COMMON_TEXT = (
    ' Inductionless MHD (B never changed by J: Rm = mu0 sigma U L << 1, a runtime warning above 0.1 at the largest '
    'flow speed and the window size), Cartesian. 2D: planar laminar_flow on a tensor mesh, electric_currents (and the '
    'magnetostatics) on the same tensor mesh or on one triangle mesh (then the velocity is interpolated at the element '
    'centroids and the force moved conservatively onto the flow grid; no mirror planes, no axisymmetric (r, z) '
    'model). 3D: fluid_flow_3d on its tensor grid, electric_currents (and a '
    'magnetostatics_3d) on one tetrahedra mesh; the velocity is interpolated at the element centroids, the force '
    'moved conservatively onto the flow grid (totals kept); no mirror planes. Stationary study: Gauss-Seidel fixed '
    'point of the steady flow and the potential with the force a loop-back; its gain ~ (2 Ha / pi)^2 needs '
    'anderson_depth above Ha ~ 1 (validation warns). Time-dependent study (time_mode transient): explicit, the force '
    'lags the velocity by up to two coupling intervals, stable while 2 every dt_lbm sigma B^2 / rho < 1 '
    "(refused above unless model_check is 'warning', warns above 0.25). Walls: their conductivity is the sigma_dc of "
    'the wall material (0 = insulating; '
    'insulated outer faces), electrodes the voltage features of electric_currents (2D: hold one potential when only '
    'J_z flows; 3D: held, floating or current-driven, e.g. end plates or a voltmeter).')


def _endpoint(names):
    return names if len(names) > 1 else names[0]


def _emf_type(flows):
    """flow_currents_motional_emf from the registered flow types (laminar_flow, fluid_flow_3d)."""
    return CouplingType(
        EMF_COUPLING, 'Motional EMF (flow -> electric currents, MHD)', _endpoint(flows), CURRENTS_TYPE_NAME,
        params=MHD_EMF_PARAMS,
        summary='Lets a conducting fluid moving through a magnetic field drive electric currents '
                '(magnetohydrodynamics).',
        description='u x B of the flow and B into the motional_drive slot of electric_currents at each transfer '
                    '(right after the flow steps; B uniform from B_x / B_y / B_z, plus the solved B of '
                    'magnetic_physics). 2D: the currents solve -div(sigma grad V) = -div(sigma u x B) for the '
                    'in-plane EMF (B_z) and publish J = sigma (E + u x B), J_z = sigma ((u x B)_z + E_z) for an '
                    'in-plane B (out_of_plane_circuit: open = no net J_z, shorted = E_z 0), q_joule = |J|^2 / sigma, '
                    'lorentz_force_x / _y = (J x B)_x / _y and the scalars joule_loss [W/m] (window integral of '
                    'q_joule), hartmann_number (|B| L sqrt(sigma / mu), maxima over the fluid cells, L = '
                    'length_scale) and magnetic_reynolds_number (mu0 sigma max|u| L, L = the larger window side): '
                    'derived values <currents>_hartmann_number, ... B_z together with an in-plane B is refused (an '
                    'out-of-plane force); with an in-plane B the only current must be J_z (one held potential, no '
                    'electrode drive: the solver raises otherwise). Currents on triangles: the drive is (6, '
                    'n_elements), u x B per element of the interpolated velocity (0 outside the fluid elements), the '
                    'in-plane EMF the load int sigma (u x B) . grad v, J_z and the circuit as on the tensor mesh, the '
                    'fields and scalars per element. 3D (fluid_flow_3d -> electric_currents on '
                    'tetrahedra): the drive is (6, n_elements), u x B per element of the interpolated velocity (0 '
                    'outside the fluid elements), the currents add the load int sigma (u x B) . grad v and publish J '
                    '= sigma (E + u x B), q_joule = |J|^2 / sigma, lorentz_force_x / _y / _z per element and the same '
                    'scalars (joule_loss in W, L = the largest window side for Rm). Pair it with '
                    f'{FORCE_COUPLING} for the force on the flow.' + _COMMON_TEXT,
        create=_create_emf,
        validate=_validate_emf,
        writes=_writes_emf,
        # currents on triangles / tetrahedra (2D tensor currents: one mesh, _planar_tensor_issues): the flow's u
        # interpolated onto the currents' elements, its viscosity painted there (the fluid elements of the drive and
        # the checks)
        mesh_transfer='field', partner_materials=True, tetrahedron_transfer=True,
        target_scalar_outputs=MHD_SCALARS)


def _force_type(flows):
    """currents_flow_lorentz_force into the registered flow types."""
    return CouplingType(
        FORCE_COUPLING, 'Lorentz force (electric currents -> flow, MHD)', CURRENTS_TYPE_NAME, _endpoint(flows),
        summary='Pushes the flow with the magnetic force on the induced currents (magnetohydrodynamic braking or '
                'pumping).',
        description='The Lorentz force density J x B [N/m^3] of the currents (their lorentz_force_x / _y fields, 3D '
                    f'also _z; B from {EMF_COUPLING}) into the flow\'s body_force_x / _y (3D also _z) as a \'sum\' '
                    'contribution (other body-force contributors add; an overwriting one, heat_flow_buoyancy, cannot '
                    'share the slots), right after each currents solve; currents on triangles / tetrahedra: moved '
                    f'conservatively onto the flow grid. Needs {EMF_COUPLING} on the same pair (validation error).'
                    + _COMMON_TEXT,
        create=_create_force,
        validate=_validate_force,
        writes=_writes_force,
        mesh_transfer='value', value_kind='conservative', tetrahedron_transfer=True)   # element currents, as the EMF


def register(registry, physics):
    """flow_currents_motional_emf and currents_flow_lorentz_force when electric_currents and laminar_flow (and / or
    fluid_flow_3d) are registered (physics: definitions.RegisteredPhysics)."""
    flows = tuple(name for name in (FLUID_TYPE_NAME, FLUID_3D_TYPE_NAME) if name in physics.names)
    if CURRENTS_TYPE_NAME not in physics.names or not flows:
        return
    registry.register_coupling(_emf_type(flows))
    registry.register_coupling(_force_type(flows))
    registry.register_selftests(_selftest_cases)


def _selftest_cases():
    """The MHD SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_mhd import MHD_CASES
    return MHD_CASES
