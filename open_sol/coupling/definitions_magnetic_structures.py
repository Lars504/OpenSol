"""Magnetic force couplings into the thin structures drawn in plan (plate, shell, membrane; 2D models):
currents_sheet_lorentz_force (the in-plane current of a conducting film times a magnetic flux density) and
magnetic_shell_maxwell_force (the in-plane magnetic force of a z-invariant field on a flat sheet). Discovered and
registered by definitions.register.

The model plane is the plane of the structure: x, y in the sheet, z its normal (right-handed). A 2D model holds there:
- electric_currents(_transient): J_x, J_y per element, z-invariant through the film of thickness h_c, so the sheet
  current is K = h_c J [A/m]. Force per area (Lorentz, integrated through the film) f = K x B:
      f_z = h_c (J_x B_y - J_y B_x),  f_x = h_c J_y B_z,  f_y = -h_c J_x B_z.
  B is the field of everything but the film. Its own field is antisymmetric across it in the tangential components, so
  the mean over the thickness, which is what loads a flat sheet, has no normal force; its own normal field (an
  in-plane pinch of order mu0 K^2 per area) is neglected. The tractions act on the mid-surface: a film off the
  mid-surface would add moments f_xy x offset, neglected.
- the planar vector potential types: B in the plane, J_z along z, both z-invariant (the field of long conductors and
  magnets seen by a lamination between its neighbours). The Maxwell stress of it has no traction on the faces z =
  const that could bend the sheet; its divergence is an in-plane body force, h f [Pa] per area, the total magnetic
  force (J_z x B included), from the kernel of magnetic_solid_maxwell_force.
The two act on different current components (J_xy, J_z), so they add on one shell without counting a force twice.
Cylinder: the film is the unrolled mesh (an isometry: the currents of the plane problem are the ones on the cylinder);
K_global = h_c dX/d(x, y) (J_x, J_y) with the facet Jacobian, per area of the drawn mesh, so the total is the line
integral of I dl x B exactly. A sphere or a height field is not isometric to the plane: refused.
Not possible in one model: 3D magnetic fields (the structures are 2D types). Not covered: the pressure of a field a
sheet screens (B^2 / 2 mu0: needs the field on both faces), sheets seen edge-on (type frame), AC phasors."""
import math

import numpy as np

from ..core.constants import DTYPE, FACES, TRIANGLE_MESH
from ..core.mirror import physics_mirror_faces
from ..model.definition_helpers import is_axisymmetric, mesh_kind_of
from ..model.geometry import expand_entities
from ..model.schema import (EIGENFREQUENCY_STUDY, LINEAR_BUCKLING_STUDY, TIME_DEPENDENT_STUDY, CouplingType, Issue,
                            Param)
from ..model.varied_values import stays_idle
from ..physics.magnetic.magnetoelastic import make_maxwell_force_transforms
from .coupling_term import CouplingGroup, CouplingTerm, state_revisions
from .index_terms import after_source_step, physics_and_type

# = the type names of the partner physics (not imported)
CURRENTS_TYPE_NAMES = ('electric_currents', 'electric_currents_transient')
MAGNETIC_TYPE_NAMES = ('magnetostatics', 'magnetic_fields_ac', 'magnetic_fields_transient')
MAGNETOSTATICS_TYPE_NAME = 'magnetostatics'
SHELL_TYPE_NAME, PLATE_TYPE_NAME, MEMBRANE_TYPE_NAME = 'shell', 'plate', 'membrane'
STRUCTURE_TYPE_NAMES = (SHELL_TYPE_NAME, PLATE_TYPE_NAME, MEMBRANE_TYPE_NAME)
EMF_COUPLING_NAME = 'flow_currents_motional_emf'   # = physics.potential.mhd.EMF_COUPLING (not imported)
SHEET_LORENTZ_NAME = 'currents_sheet_lorentz_force'      # = selftests_magnetic_structures.SHEET_LORENTZ
SHELL_MAXWELL_NAME = 'magnetic_shell_maxwell_force'      # = selftests_magnetic_structures.SHELL_MAXWELL
MAGNETIC_PARAM = 'magnetic_physics'
THICKNESS_PARAM = 'conductor_thickness'
SHELL_SLOTS = ('coupled_load_x', 'coupled_load_y', 'coupled_load_z')   # physics.mechanics.shell.COUPLED_LOAD_SLOTS
PRESSURE_SLOT = 'coupled_pressure'   # plate.COUPLED_LOAD_SLOTS, membrane.materials.COUPLED_PRESSURE_SLOT
FORCE_SCALARS = ('coupled_force_x', 'coupled_force_y', 'coupled_force_z')
_FLUX_COMPONENTS = ('B_x', 'B_y', 'B_z')
_FLAT, _CYLINDER = 'flat', 'cylinder'
_HOLDING_FEATURES = frozenset({'voltage', 'terminal', 'ground'})   # constant potential along the face
_CURRENT_SHELL_FEATURE = 'current_shell'
_PATCH_FEATURE = 'patch'   # physics.mechanics.definition_shell_structure.PATCH_FEATURE
# studies whose solve of the structure takes no load: the coupling changes nothing there (a shell's modes: unless they
# are those of its loaded state, _LOADED_STATE_SETTINGS)
_LOAD_FREE_STUDIES = {SHELL_TYPE_NAME: (EIGENFREQUENCY_STUDY,), MEMBRANE_TYPE_NAME: (EIGENFREQUENCY_STUDY,),
                      PLATE_TYPE_NAME: (EIGENFREQUENCY_STUDY, LINEAR_BUCKLING_STUDY)}
_LOADED_STATE_SETTINGS = {SHELL_TYPE_NAME: ('prestressed_modes', 'large_deflection')}


# ---- transforms (worker thread, run backend) ----
class SheetLorentzForce:
    """K x B [Pa] per area of the drawn mesh of a triangle-mesh electric currents physics (module header): float32
    arrays (n_elements,) of the global components asked for, computed once per solve of the read physics and shared by
    the terms of the slots. uniform: (B_x, B_y, B_z) [T]; magnetic: a planar magnetostatics on the currents' mesh whose
    B_x / B_y add to it, or None; radius: of a cylinder shell, None for a flat sheet."""

    def __init__(self, name, uniform, magnetic, thickness, axes, radius=None):
        self.name = name
        self.uniform = tuple(float(value) for value in uniform)
        self.magnetic = magnetic
        self.thickness = float(thickness)
        self.axes = tuple(axes)
        self.radius = radius
        self.values = None
        self._jacobian = None
        self._revision = None

    def component(self, axis):
        """CouplingTerm transform giving global component `axis` (0 x, 1 y, 2 z)."""
        def force(current_density, currents, structure):
            self._update(currents)
            return self.values[axis]
        return force

    def _update(self, currents):
        physics = {currents.name: currents}
        if self.magnetic is not None:
            physics[self.magnetic.name] = self.magnetic
        revision = state_revisions(physics, tuple(physics))
        if self.values is not None and revision is not None and revision == self._revision:
            return
        if getattr(currents, 'motional', None) is not None:
            raise ValueError(f"coupling '{self.name}': '{currents.name}' carries a motional EMF ({EMF_COUPLING_NAME}), "
                             'whose current J_z along the normal this coupling does not take')
        state = currents.state()
        count = int(currents.domain.mesh.n_elements)
        density = tuple(self._per_element(state[component], count, component, currents.name)
                        for component in ('J_x', 'J_y'))
        flux = list(self.uniform)
        if self.magnetic is not None:
            magnetic_state = self.magnetic.state()
            for axis, component in enumerate(_FLUX_COMPONENTS[:2]):
                flux[axis] = self._per_element(magnetic_state[component], count, component,
                                               self.magnetic.name) + flux[axis]
        sheet = self._sheet_current(currents, density)
        xp = currents.xp
        self.values = {}
        for axis in self.axes:
            j, k = (axis + 1) % 3, (axis + 2) % 3
            self.values[axis] = xp.asarray(sheet[j] * flux[k] - sheet[k] * flux[j], dtype=DTYPE)
        self._revision = revision

    def _per_element(self, field, count, component, physics_name):
        if tuple(field.shape) != (count,):
            raise ValueError(f"coupling '{self.name}': {component} of '{physics_name}' has shape {tuple(field.shape)}, "
                             f'not one value per triangle of the currents mesh ({count})')
        return field

    def _sheet_current(self, currents, density) -> tuple:
        """(K_X, K_Y, K_Z) [A/m] per element, per area of the drawn mesh."""
        if self.radius is None:
            return self.thickness * density[0], self.thickness * density[1], 0.0
        if self._jacobian is None:
            self._jacobian = currents.xp.asarray(self.thickness * _facet_jacobian(currents.domain.mesh, self.radius),
                                                 dtype=DTYPE)
        jacobian = self._jacobian
        return tuple(jacobian[:, axis, 0] * density[0] + jacobian[:, axis, 1] * density[1] for axis in range(3))


def _facet_jacobian(mesh, radius) -> np.ndarray:
    """dX/d(x, y) (n_elements, 3, 2) of the flat facets of the cylinder shell on the drawn triangles (shell.py)."""
    from ..physics.mechanics.shell import surface_points
    points = np.asarray(mesh.points, dtype=np.float64)
    corners = np.asarray(mesh.triangles)[:, :3].astype(np.int64)
    drawn, mapped = points[corners], surface_points(_CYLINDER, radius, points)[corners]
    drawn_edges = np.swapaxes(drawn[:, 1:] - drawn[:, :1], 1, 2)
    return np.swapaxes(mapped[:, 1:] - mapped[:, :1], 1, 2) @ np.linalg.inv(drawn_edges)


def _scaled(transform, factor):
    """transform x factor (one kept float32 buffer)."""
    buffer = None

    def scaled(field, source, target):
        nonlocal buffer
        value = transform(field, source, target)
        if buffer is None or buffer.shape != value.shape:
            buffer = value.copy()
        buffer[...] = value
        buffer *= DTYPE(factor)
        return buffer
    return scaled


# ---- create callbacks (worker thread) ----
def _structure_type(spec, coupling_spec) -> str:
    """Type name of the target physics."""
    return spec.physics_by_name(coupling_spec.target).type


def _force_group(ctx, coupling_spec, every, source_field, transforms, also_reads=()):
    """CouplingGroup of one 'sum' term per {slot: transform}."""
    terms = [CouplingTerm(coupling_spec.source, source_field, coupling_spec.target, slot, transform, every=1,
                          name=f'{coupling_spec.name}.{slot}', contribution='sum', also_reads=also_reads,
                          initial_transfer=True)
             for slot, transform in transforms.items()]
    return CouplingGroup(terms, every=every, name=coupling_spec.name,
                         after_source_step=after_source_step(ctx, coupling_spec, every))


def _refuse_axisymmetric(ctx, coupling_spec, *names):
    for name in names:
        if getattr(ctx.sim.physics[name], 'axisymmetric', False):
            raise ValueError(f"coupling '{coupling_spec.name}': '{name}' is axisymmetric: the plane of the structure "
                             'is the x, y plane of a planar model')


def _create_sheet_lorentz(ctx, coupling_spec, values, every):
    """f = K x B into the pressure slot of a plate / membrane or the three load slots of a shell."""
    thickness = values[THICKNESS_PARAM]
    if thickness is None:
        raise ValueError(f"coupling '{coupling_spec.name}': set {THICKNESS_PARAM}, the conducting film's thickness")
    magnetic_name = values.get(MAGNETIC_PARAM) or ''
    _refuse_axisymmetric(ctx, coupling_spec, coupling_spec.source, *([magnetic_name] if magnetic_name else []))
    magnetic = ctx.sim.physics[magnetic_name] if magnetic_name else None
    radius = None
    if _structure_type(ctx.spec, coupling_spec) == SHELL_TYPE_NAME:
        shell = ctx.sim.physics[coupling_spec.target]
        _refuse_placed(coupling_spec, shell)
        if shell.surface not in (_FLAT, _CYLINDER) or (shell.surface == _CYLINDER and magnetic is not None):
            raise ValueError(f"coupling '{coupling_spec.name}': shell surface '{shell.surface}' "
                             + (f'with {MAGNETIC_PARAM} ' if magnetic is not None else '') + 'is not covered')
        radius = shell.radius if shell.surface == _CYLINDER else None
        slots = dict(enumerate(SHELL_SLOTS))
    else:
        slots = {2: PRESSURE_SLOT}
    force = SheetLorentzForce(coupling_spec.name, tuple(values[name] for name in _FLUX_COMPONENTS), magnetic,
                              thickness, slots, radius)
    reads = ((coupling_spec.source, 'J_y'),
             *((magnetic_name, component) for component in (_FLUX_COMPONENTS[:2] if magnetic_name else ())))
    return _force_group(ctx, coupling_spec, every, 'J_x', {slot: force.component(axis) for axis, slot in slots.items()},
                        reads)


def _create_shell_maxwell(ctx, coupling_spec, values, every):
    """h (f_x, f_y) of the Maxwell stress into a flat shell's in-plane load slots."""
    shell = ctx.sim.physics[coupling_spec.target]
    _refuse_placed(coupling_spec, shell)
    if shell.surface != _FLAT:
        raise ValueError(f"coupling '{coupling_spec.name}': shell surface '{shell.surface}' is not flat: the field "
                         'lies in the model plane')
    _refuse_axisymmetric(ctx, coupling_spec, coupling_spec.source)
    transforms = make_maxwell_force_transforms(2)
    return _force_group(ctx, coupling_spec, every, 'B_abs',
                        {slot: _scaled(transform, shell.thickness) for slot, transform in zip(SHELL_SLOTS, transforms)})


def _writes_sheet_lorentz(vctx, coupling_spec):
    _, structure_type = physics_and_type(vctx, coupling_spec.target)
    if structure_type is None:
        return {}
    return dict.fromkeys(SHELL_SLOTS if structure_type.name == SHELL_TYPE_NAME else (PRESSURE_SLOT,), 'sum')


def _writes_shell_maxwell(vctx, coupling_spec):
    return dict.fromkeys(SHELL_SLOTS[:2], 'sum')


# ---- validation (CPU only) ----
def _settings(vctx, physics_spec, physics_type) -> dict:
    return vctx.values(physics_type.settings, physics_spec.settings) or {}   # bad settings: the param checks report


def _planar_issues(vctx, path, physics_spec, settings) -> list:
    if not is_axisymmetric(settings):
        return []
    return [Issue('error', path, f"'{physics_spec.name}' is axisymmetric: its (r, z) plane is no plan of a sheet; set "
                                 'its geometry to planar')]


def _load_free_issues(vctx, path, structure_spec, structure_settings) -> list:
    if vctx.study_type not in _LOAD_FREE_STUDIES[structure_spec.type]:
        return []
    loaded = _LOADED_STATE_SETTINGS.get(structure_spec.type, ()) if vctx.study_type == EIGENFREQUENCY_STUDY else ()
    if any(structure_settings.get(name) for name in loaded):
        return []
    return [Issue('warning', path, f"the {vctx.study_type} study of '{structure_spec.name}' ({structure_spec.type}) "
                                   'takes no load, so this force changes nothing'
                                   + (f" (tick {' or '.join(loaded)} for the modes of the loaded structure)"
                                      if loaded else ''))]


def _faces(vctx, feature) -> set:
    """Outer faces a feature selects (a bad selection: reported by the selection checks)."""
    try:
        return set(expand_entities(vctx.spec, feature.selection)) & set(FACES)
    except (ValueError, KeyError, TypeError):
        return set()


def _mirror_normal(vctx, face, surface, radius) -> int:
    """Global axis (0 X, 1 Y, 2 Z) normal to a mirror plane of the structure on an outer face."""
    if surface != _CYLINDER or face[0] == 'y':
        return 'xy'.index(face[0])
    size = vctx.domain_size
    angle = size[0] / radius if face == 'x_hi' and size is not None else 0.0   # the tangent (cos, 0, -sin) at the face
    return 0 if abs(math.cos(angle)) > abs(math.sin(angle)) else 2


def _mirror_issues(vctx, path, structure_spec, currents_spec, magnetic_spec, flux, surface, radius) -> list:
    """Errors where a symmetry / antisymmetry face of the structure is no mirror of the force. A current crossing the
    plane normally (its potential held on that face) or running along it (insulated) mirrors with opposite signs, so
    the flux density must lie in the plane in one case and along its normal in the other (antisymmetry: swapped). With
    a contact drawn as an object, which may hold a part of the face, a warning in place of the errors."""
    contacts = [feature for feature in currents_spec.features if feature.enabled and feature.type in _HOLDING_FEATURES]
    held = {face for feature in contacts for face in _faces(vctx, feature)}
    drawn = [feature.name for feature in contacts if set(feature.selection) - set(FACES)]
    field_mirrors = {} if magnetic_spec is None else physics_mirror_faces(vctx.spec, magnetic_spec)
    read = (0, 1, 2) if structure_spec.type == SHELL_TYPE_NAME else (0, 1)   # B_z gives no force along z
    issues = []
    for feature in structure_spec.features:
        if not feature.enabled or feature.type not in ('symmetry', 'antisymmetry'):
            continue
        for face in sorted(_faces(vctx, feature)):
            if drawn and face not in held:
                issues.append(Issue('warning', path, f"'{structure_spec.name}' has the mirror plane '{feature.name}' "
                                                     f"on {face}: whether the force is mirrored there is not checked, "
                                                     f"as {', '.join(drawn)} may touch that face. A current along the "
                                                     'plane needs B normal to it, a current across it B in the plane '
                                                     '(antisymmetry: the other way round)'))
                continue
            normal = _mirror_normal(vctx, face, surface, radius)
            along_normal = (face not in held) == (feature.type == 'symmetry')
            wrong = [axis for axis in read if (axis != normal) == along_normal and flux[axis]]
            if wrong:
                issues.append(Issue('error', path, f"'{structure_spec.name}' has the mirror plane '{feature.name}' on "
                                                   f"{face}, but {', '.join(_FLUX_COMPONENTS[axis] for axis in wrong)} "
                                                   'with these currents gives a force that is not mirrored there; '
                                                   'model the whole sheet, or turn the field'))
            if magnetic_spec is not None and (field_mirrors.get(face) == 1) != along_normal:
                wanted = ('the symmetry feature (field normal to the plane)' if along_normal else
                          'magnetic insulation (field in the plane)')
                issues.append(Issue('error', path, f"'{structure_spec.name}' has the mirror plane '{feature.name}' on "
                                                   f"{face}: with these currents '{magnetic_spec.name}' needs {wanted} "
                                                   'there for a mirrored force'))
    return issues


def _magnetic_partner(vctx, path, values, currents_spec):
    """(PhysicsSpec of magnetic_physics or None, issues): a planar magnetostatics on the currents' mesh."""
    name = values.get(MAGNETIC_PARAM) or ''
    if not name:
        return None, []
    magnetic_spec, magnetic_type = physics_and_type(vctx, name)
    if magnetic_spec is None:
        return None, [Issue('error', path, f"{MAGNETIC_PARAM} '{name}' is no physics of the model")]
    if magnetic_type.name != MAGNETOSTATICS_TYPE_NAME:
        return None, [Issue('error', path, f"{MAGNETIC_PARAM} '{name}' is a {magnetic_type.name}: the field comes from "
                                           f'a {MAGNETOSTATICS_TYPE_NAME} physics (or empty for the uniform B)')]
    issues = _planar_issues(vctx, path, magnetic_spec, _settings(vctx, magnetic_spec, magnetic_type))
    mesh, currents_mesh = vctx.spec.find_mesh(magnetic_spec), vctx.spec.find_mesh(currents_spec)
    if mesh is not None and currents_mesh is not None and mesh.name != currents_mesh.name:
        issues.append(Issue('error', path, f"'{name}' runs on mesh '{mesh.name}', the currents on "
                                           f"'{currents_mesh.name}': B is read per element, so both need one mesh"))
    return magnetic_spec, issues


def _placed_issues(path, shell_spec) -> list:
    """Error for a shell whose pieces are placed in space (shell_patches): the field and the currents lie in the
    drawing."""
    if not any(feature.enabled and feature.type == _PATCH_FEATURE for feature in shell_spec.features):
        return []
    return [Issue('error', path, f"shell '{shell_spec.name}' has pieces placed in space (patch features): the magnetic "
                                 'force is computed in the drawn plane, where they do not lie')]


def _refuse_placed(coupling_spec, shell) -> None:
    if shell.structure is not None and shell.structure.patches:
        raise ValueError(f"coupling '{coupling_spec.name}': the shell has pieces placed in space (patch features)")


def _shell_surface_issues(path, structure_spec, settings, magnetic_name) -> list:
    surface = settings.get('surface', _FLAT)
    if surface not in (_FLAT, _CYLINDER):
        return [Issue('error', path, f"shell '{structure_spec.name}' is a {surface} surface: the currents are solved "
                                     'on the drawn plane, which only a flat sheet and a cylinder unroll to without '
                                     'stretching')]
    issues = _placed_issues(path, structure_spec)
    if surface == _CYLINDER and magnetic_name:
        issues.append(Issue('error', path, f"{MAGNETIC_PARAM} lies in the model plane, not on the cylinder of shell "
                                           f"'{structure_spec.name}': use the uniform B_x, B_y, B_z (global axes)"))
    if surface == _CYLINDER and settings.get('closed_seam'):
        issues.append(Issue('info', path, f"the seam of shell '{structure_spec.name}' is closed, the film of the "
                                          'currents is not: no current crosses x_lo / x_hi (unless periodic)'))
    return issues


def _validate_sheet_lorentz(vctx, coupling_spec, values):
    """Errors: a 1D model, currents off triangles / axisymmetric / with a motional EMF, no film thickness, a shell that
    does not unroll, a bad magnetic_physics, a mirror plane the force does not have; warnings: no field, an in-plane
    part a plate / membrane drops, a study without loads, another depth of the transient currents, line currents, a
    static start of the membrane."""
    path = ('coupling', coupling_spec.name)
    currents_spec, currents_type = physics_and_type(vctx, coupling_spec.source)
    structure_spec, structure_type = physics_and_type(vctx, coupling_spec.target)
    if currents_spec is None or structure_spec is None:   # reported by the endpoint checks
        return []
    if vctx.spec.dimensions != 2:
        return [Issue('error', path, 'the sheet force needs a 2D model: x, y are the plane of the sheet')]
    issues = []
    kind = mesh_kind_of(vctx, currents_spec)
    if kind not in (None, TRIANGLE_MESH):
        issues.append(Issue('error', path, f"'{currents_spec.name}' runs on a {kind} mesh: the sheet force is computed "
                                           'per triangle; put the currents on a triangle mesh'))
    currents_settings = _settings(vctx, currents_spec, currents_type)
    structure_settings = _settings(vctx, structure_spec, structure_type)
    issues.extend(_planar_issues(vctx, path, currents_spec, currents_settings))
    if any(other.enabled and other.type == EMF_COUPLING_NAME and other.target == currents_spec.name
           for other in vctx.spec.couplings):
        issues.append(Issue('error', path, f"'{currents_spec.name}' carries a motional EMF ({EMF_COUPLING_NAME}), "
                                           'whose current J_z along the normal this coupling does not take'))
    thickness = values.get(THICKNESS_PARAM)
    if thickness is None:
        issues.append(Issue('error', path, f'set {THICKNESS_PARAM}: the thickness of the conducting film turns the '
                                           'current density into the current per width'))
    depth = currents_settings.get('thickness')   # electric_currents_transient: terminal currents in A of this depth
    if thickness is not None and depth is not None and not math.isclose(depth, thickness, rel_tol=1e-6):
        issues.append(Issue('warning', path, f"{THICKNESS_PARAM} {thickness:.4g} m differs from the thickness "
                                             f"{depth:.4g} m of '{currents_spec.name}', used by its terminal currents"))
    if any(feature.enabled and feature.type == _CURRENT_SHELL_FEATURE for feature in currents_spec.features):
        issues.append(Issue('warning', path, f"'{currents_spec.name}' carries current in a {_CURRENT_SHELL_FEATURE} "
                                             'line, which is no part of J: the force on it is missing'))
    magnetic_spec, magnetic_issues = _magnetic_partner(vctx, path, values, currents_spec)
    issues.extend(magnetic_issues)
    flux = [float(values.get(name) or 0.0) for name in _FLUX_COMPONENTS]
    surface = _FLAT
    if structure_spec.type == SHELL_TYPE_NAME:
        surface = structure_settings.get('surface', _FLAT)
        issues.extend(_shell_surface_issues(path, structure_spec, structure_settings, magnetic_spec is not None))
    elif flux[2]:
        issues.append(Issue('warning', path, f"B_z pushes the film in its plane, which '{structure_spec.name}' "
                                             f'({structure_spec.type}) cannot take: that part is dropped (use a shell, '
                                             'or a plane stress solid whose stress solid_membrane_tension hands to the '
                                             'membrane)'))
    if (magnetic_spec is None and not magnetic_issues and not any(flux)
            and stays_idle(vctx, coupling_spec.params, _FLUX_COMPONENTS)):
        issues.append(Issue('warning', path, f'no magnetic field ({MAGNETIC_PARAM} empty, B_x = B_y = B_z = 0): the '
                                             'force is zero'))
    if (structure_spec.type == MEMBRANE_TYPE_NAME and vctx.study_type == TIME_DEPENDENT_STUDY
            and structure_settings.get('initial_state') == 'static_equilibrium'
            and currents_spec.type == CURRENTS_TYPE_NAMES[1]):
        issues.append(Issue('warning', path, f"'{structure_spec.name}' starts from its static equilibrium, but the "
                                             'current of a transient currents physics arrives after the first step and '
                                             'sets the membrane ringing'))
    load_free = _load_free_issues(vctx, path, structure_spec, structure_settings)
    issues.extend(load_free)
    if not load_free and surface in (_FLAT, _CYLINDER):
        issues.extend(_mirror_issues(vctx, path, structure_spec, currents_spec, magnetic_spec, flux, surface,
                                     structure_settings.get('radius') or 1.0))
    return issues


def _validate_shell_maxwell(vctx, coupling_spec, values):
    """Errors: an axisymmetric field, a shell that is not flat; warning: a study without loads."""
    path = ('coupling', coupling_spec.name)
    magnetic_spec, magnetic_type = physics_and_type(vctx, coupling_spec.source)
    shell_spec, shell_type = physics_and_type(vctx, coupling_spec.target)
    if magnetic_spec is None or shell_spec is None:
        return []
    issues = _planar_issues(vctx, path, magnetic_spec, _settings(vctx, magnetic_spec, magnetic_type))
    shell_settings = _settings(vctx, shell_spec, shell_type)
    surface = shell_settings.get('surface', _FLAT)
    if surface != _FLAT:
        issues.append(Issue('error', path, f"shell '{shell_spec.name}' is a {surface} surface: the field lies in the "
                                           'model plane, so only a flat shell is in it'))
    issues.extend(_placed_issues(path, shell_spec))
    return issues + _load_free_issues(vctx, path, shell_spec, shell_settings)


# ---- types ----
def _flux_param(axis):
    normal = axis == 'z'
    return Param(f'B_{axis}', 'float', 0.0, label=f'Flux density {axis}', unit='T',
                 help=f'Global {axis.upper()} component of a uniform applied flux density'
                      + (', normal to a flat sheet: it pushes the film in its plane, which only the shell takes '
                         '(plate, membrane: dropped with a warning).' if normal else
                         f' (added to the B_{axis} of {MAGNETIC_PARAM} when set): in the plane of a flat sheet it '
                         'pushes the film along its normal.'),
                 tip=(f'Applied magnetic flux density along {axis}, the same everywhere.'
                      + (' It points out of the sheet and pushes the film sideways.' if normal else
                         ' It lies in the sheet and pushes the film up or down.')))


_SHEET_LORENTZ_PARAMS = (
    _flux_param('x'), _flux_param('y'), _flux_param('z'),
    Param(MAGNETIC_PARAM, 'ref', None, label='Field from magnetostatics', ref_kind='physics', optional=True,
          help="A planar magnetostatics on the currents' triangle mesh whose element-mean B_x / B_y add to the uniform "
               'field (the in-plane field of long conductors or magnets that cross the sheet); flat shell, plate and '
               'membrane only. Empty: the uniform B alone. The field of the film current is not included in either.',
          tip='Magnetostatics physics whose field acts on the film; empty uses the uniform field.'),
    Param(THICKNESS_PARAM, 'float', None, label='Conducting film thickness', unit='m', min=0.0, min_exclusive=True,
          optional=True,
          help='h_c: the current density J [A/m^2] of the currents physics times h_c is the current per width K [A/m]. '
               'Required (validation error when empty). The film may be thinner than the structure that carries it; '
               'its offset from the mid-surface is neglected.',
          tip='Thickness of the metal film that carries the current. The structure under it may be thicker.'),
)
_FORCE_SCALARS_TEXT = (
    'The structure reports the total of its coupled loads at its last solve as the scalars coupled_force_x / _y / _z '
    '[N] (plate, membrane: _z only); in a static plate or shell the support reactions are minus the sum of all loads.')
_SHELL_STATE_TEXT = (
    'The linear_buckling and load_path studies of a shell scale the force and its frequency_response takes it as an '
    'amplitude (phase 0) of the drive; its setting constant_coupled_loads keeps the force constant in all three. An '
    'eigenfrequency study of a shell feels it with prestressed_modes or large_deflection. ')
_TIMING_TEXT = (
    'One-way: the deformation changes neither field nor force. Stationary study: the source is solved first. '
    'time_dependent: transfers after each source step, so the load a structure step sees is one coupling interval old; '
    'the first step has the force at the start time (none from a transient source that starts without a field).')

CURRENTS_SHEET_LORENTZ_FORCE = CouplingType(
    SHEET_LORENTZ_NAME, 'Lorentz force on a film (electric currents -> shell, plate, membrane)',
    CURRENTS_TYPE_NAMES, STRUCTURE_TYPE_NAMES,
    params=_SHEET_LORENTZ_PARAMS,
    summary='Pushes a thin structure with the magnetic force on the current in its conducting film, as in a '
            'Lorentz-driven membrane or a current-carrying plate in a magnet.',
    description='The model plane is the plane of the sheet, z its normal. Force per area K x B of the in-plane sheet '
                'current K = conductor_thickness (J_x, J_y) of electric_currents / electric_currents_transient on a '
                'triangle mesh: f_z = K_x B_y - K_y B_x, f_x = K_y B_z, f_y = -K_x B_z [Pa], B = the uniform (B_x, '
                f'B_y, B_z) plus the B_x / B_y of {MAGNETIC_PARAM}. The field of the film itself is left out: across a '
                'flat film its in-plane part averages to zero, its normal part (an in-plane pinch of order mu0 K^2 per '
                'area) is neglected; so are moments of a film off the mid-surface. Plate and membrane take f_z as '
                'coupled_pressure (an in-plane part is dropped with a warning); a flat shell takes all three '
                'components as coupled_load_x / _y / _z, a cylinder shell too with the uniform field in global axes, '
                'its film being the unrolled mesh (the total is the line integral of I dl x B). Slots are additive. '
                'Refused: spherical and explicit shells (they do not unroll), axisymmetric or 1D models, tensor-mesh '
                'currents, currents with a motional EMF, mirror planes of the structure the force does not have. '
                'frequency_response of a membrane or plate: the currents run as a stationary background, and the '
                'pressure is the real amplitude (phase 0) of a drive current of that peak value at every frequency (a '
                'resistive film: no skin effect, no eddy currents); no effect in their eigenfrequency study, nor in '
                'the linear_buckling study of a plate. '
                + _SHELL_STATE_TEXT + _FORCE_SCALARS_TEXT + ' ' + _TIMING_TEXT,
    create=_create_sheet_lorentz,
    validate=_validate_sheet_lorentz,
    writes=_writes_sheet_lorentz,
    mesh_transfer='value',
    target_scalar_outputs=FORCE_SCALARS)

MAGNETIC_SHELL_MAXWELL_FORCE = CouplingType(
    SHELL_MAXWELL_NAME, 'In-plane magnetic force (Maxwell stress; magnetic fields -> flat shell)',
    MAGNETIC_TYPE_NAMES, SHELL_TYPE_NAME,
    summary='Applies the full in-plane magnetic force (on currents, iron and magnets) to a flat shell, for example a '
            'lamination of a machine that may buckle under it.',
    description='The body force density of magnetic_solid_maxwell_force (divergence of the Maxwell stress: J_z x B in '
                'conductors and the force on permeable and magnetised material, interface forces in the first elements '
                'of the body) times the shell thickness, as coupled_load_x / _y [Pa] of a flat shell in the same x, y '
                'plane. The field is uniform along z: the sheet is one lamination or a slice of a long body, not a '
                'sheet in free space, so there is no force along the normal and none of the fringing field of its '
                'faces. magnetic_fields_ac: the time average (the 2 omega part dropped); magnetic_fields_transient: '
                'the latest step. Elements off the shell (no youngs_modulus) drop their force. A plate and a membrane '
                'have no in-plane displacement and are no targets. Refused: axisymmetric fields, curved shells. '
                + _SHELL_STATE_TEXT + _FORCE_SCALARS_TEXT + ' ' + _TIMING_TEXT,
    create=_create_shell_maxwell,
    validate=_validate_shell_maxwell,
    writes=_writes_shell_maxwell,
    mesh_transfer='value',
    target_scalar_outputs=FORCE_SCALARS[:2])


def _selftest_cases():
    """The thin-structure SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_magnetic_structures import MAGNETIC_STRUCTURES_CASES
    return MAGNETIC_STRUCTURES_CASES


def register(registry, physics):
    """The two couplings when a source and a target type of theirs are registered (physics:
    definitions.RegisteredPhysics); the selftest loader when every type its cases run is."""
    names = physics.names
    if set(CURRENTS_TYPE_NAMES) & names and set(STRUCTURE_TYPE_NAMES) & names:
        registry.register_coupling(CURRENTS_SHEET_LORENTZ_FORCE)
    if set(MAGNETIC_TYPE_NAMES) & names and SHELL_TYPE_NAME in names:
        registry.register_coupling(MAGNETIC_SHELL_MAXWELL_FORCE)
    if {CURRENTS_TYPE_NAMES[0], MAGNETOSTATICS_TYPE_NAME, *STRUCTURE_TYPE_NAMES} <= names:
        registry.register_selftests(_selftest_cases)
