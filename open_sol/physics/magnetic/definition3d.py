"""Model-layer definition of the 'magnetostatics_3d' physics type (fields of
permeable and saturating materials, permanent magnets, ideal iron, a uniform applied field and stranded coils by the
reduced scalar potential; settings, features, material vocabulary, validation, memory estimate, scalars) plus its
template and selftests; registered through definition.py. On a 'tetrahedra' mesh the create builds MagneticFEMPhysics3D
(solver_fem3d.py). Imports no cupy at module level (the solver inside create)."""
import math
from dataclasses import replace

from .definition_homogenization import inductance_matrix_feature
from ...core.body_totals import FORCE_SUFFIXES
from ...core.constants import FACES_3D, MU0, TENSOR_MESH, TETRAHEDRON_MESH
from ...core.mirror import mirror_faces
from ...core.memory_estimate import (BOOL_BYTES, FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate, combine,
                                     diffusion_system_estimate, solver_item)
from ...core import time_estimate as te
from ...core.time_estimate import HeldValues, diffusion_time_estimate
from ...fem.diffusion import DiffusionWords, cudss_back_end, cudss_diffusion_estimate, pcg_linear_solver
from ...fem.diffusion import lagrange_entries_per_dof
from ...fem.diffusion3d import fem_diffusion_estimate_3d
from ...model.definition_helpers import (CG_DIFFUSION_LINEAR_ROLE, DISCRETIZATION_PARAM, cg_solver_issues,
                                         element_order, enabled_feature_entities, evaluates_to, face_conflicts,
                                         held_object_conflicts, linear_solver_direct, linear_solver_mixed,
                                         linear_solver_multigrid, linear_solver_precision, mirror_feature_issues,
                                         on_tetrahedra, point_cells,
                                         reports_model_checks, single_precision_contrast_issues,
                                         validate_points_inside, window_factor_entries)
from ...model.definition_force import force_scalars_help, with_force_scalars
from ...model.definition_infinite import has_infinite_elements
from ...model.definition_periodic import closed_axes, periodic_faces, spec_window
from ...model.geometry import bounding_box, expand_entities, z_extent
from ...model.schema import (STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType,
                             feature_path, resolve_values)
from ...solvers.roles import resolved_precision
from .coils_general3d import coil_path, coil_path_params
from .definition_curie import CURIE_PARAMS, curie_issues
from .definition_magnets import MAGNET_PARAMS, magnet_material_issues, magnet_refusal_issues
from .definition_magnetostatics import (ANDERSON_STATE_ARRAYS, BH_CURVE_PARAM, CURVE_ENERGY_ARRAYS,
                                        CURVE_PROPOSAL_ARRAYS, KEPT_PRECONDITIONER_ITEM, MU_DC_TIP, SATURATION_SETTINGS,
                                        USE_LIBRARY_CURVE, bh_curve_material_count, bh_curve_rows, coil_count,
                                        curve_material_issues, external_field_mirror_issues, inductance_matrix_solves,
                                        kept_preconditioner_bytes, magnetic_property, magnetostatics_coil_result,
                                        magnetostatics_scalar_outputs, magnetostatics_solve_method,
                                        matrix_feature_count, mirror_plane_issues, nonlinear_method_misfit,
                                        potential_face_setter, saturation_iterations, selected_material_properties,
                                        validate_whole_window, with_solve_method)
from .fields import MAGNETIC_3D_CURRENT_NAMES, MAGNETIC_3D_FIELD_NAMES, MAGNETIC_3D_PROBE_COMPONENTS
from .magnet_law import MAGNET_COERCIVITY
from .materials import (BH_CURVE_PROPERTY, MAGNETIC_3D_PROPERTY_ARRAYS, MAGNETIC_3D_SCHEMA,
                        OPTIONAL_MAGNETIC_3D_SCHEMA, REMANENCE_3D_ARRAYS, SATURATION_ARRAY)
from .bem_exterior import BEM_EXTERIOR_3D, enabled_exterior, exterior_build_time, exterior_solve_text
from .body_force import MAGNETOSTATICS_3D_FORCE_FEATURE
from .infinite_elements import INFINITE_ELEMENTS_3D
from .periodic import apply_periodic_conditions, periodic_feature_type, periodic_mesh_axes
from .renderer import MAGNETIC_3D_FIELD_INFOS
from .saturation import TENSOR_NONLINEAR_METHODS
from .selftests_3d import NEEDLE_3D_DESCRIPTION, NEEDLE_3D_LABEL, needle_3d_spec

MAGNETOSTATICS_3D_TYPE_NAME = 'magnetostatics_3d'   # = selftests_3d.MAGNETOSTATICS_3D_TYPE_NAME (not imported)
_FACE_FEATURES = frozenset({'magnetic_insulation', 'symmetry'})


def _without_newton(param):
    """The 2D nonlinear_method Param without 'newton' (triangles only; 3D runs on tensor and tetrahedron meshes, where
    Automatic is 'anderson'); other Params unchanged."""
    if param.name != 'nonlinear_method':
        return param
    return replace(param, choices=tuple(choice for choice in param.choices if choice != 'newton'),
                   choice_labels=tuple(entry for entry in param.choice_labels if entry[0] != 'newton'),
                   help=param.help + ' magnetostatics_3d with a nonlinear magnet (magnet_coercivity, tetrahedra): '
                                     'always Newton on the convex co-energy, the saturating materials included; '
                                     'nonlinear_tolerance and nonlinear_max_iterations hold for it, this setting and '
                                     'nonlinear_relaxation are unused.',
                   tip='How the saturation iteration is driven.\n\nKeep Automatic: repeated solves sped up by '
                       'Anderson acceleration.')


_SETTINGS = (*(_without_newton(param) for param in SATURATION_SETTINGS), DISCRETIZATION_PARAM)
_GRIDS = (TENSOR_MESH, TETRAHEDRON_MESH)   # PhysicsType / FeatureType grids: MagneticPhysics3D, MagneticFEMPhysics3D


# ---- material vocabulary (the 2D Params' kind / unit / bounds / flags; expands_to and texts of 3D) ----
def _material_property(name, label, unit, help_text, tip, positive=False):
    """The 2D magnetic material Param with the magnetostatics_3d property -> array map."""
    return magnetic_property(name, label, unit, help_text, tip, positive, arrays=MAGNETIC_3D_PROPERTY_ARRAYS)


_MU_DC_HELP = (
    'Sets mu_dc_xx, _yy and _zz (component entries override it); unset = 1 (vacuum). NOT the optical mu_r of the '
    'wave physics. Typical: air, copper, aluminium 1; ferrite 1e3 - 1e4; electrical steel 4e3; Metglas 1e4 - 1e5; '
    'mu-metal 5e4. A large contrast is exact; pcg multigrid needs a few hundred iterations at 1e5. With '
    'saturation_polarization: the initial permeability of the B-H curve.')
_MU_COMPONENT_TIP = ("Static relative permeability along {axis} of a material that magnetises differently along x, y "
                     "and z. Replaces 'Static relative permeability' for this direction.")
_REMANENCE_HELP = (
    'Remanent flux density B_r along the axis in its name, of a permanent magnet: B = mu0 mu_dc H + B_r, entered '
    'as face drives B_r / mu_dc (exact for a uniformly magnetised region). Typical: NdFeB 1.2 - 1.4 T with mu_dc '
    '1.05, SmCo 1.0 T, ferrite 0.4 T with mu_dc 1.1. Unset = 0. With magnet_coercivity: the remanence and easy axis '
    'of the nonlinear magnet law.')
_REMANENCE_TIP = ('Built-in magnetisation of a permanent magnet along {axis}, as a flux density.\n\n'
                  'Typical: neodymium magnets about 1.3.')
_SATURATION_HELP = (
    'Saturation polarisation J_s of an anhysteretic B-H curve: Frohlich-Kennelly B = mu0 H + J_s a H / (1 + a H), a = '
    'mu0 (mu_dc - 1) / J_s (initial permeability mu_dc, B -> mu0 H + J_s), no hysteresis. Isotropic: mu_dc_xx, _yy, '
    '_zz must be equal (validation error). A fixed point on ln of the secant permeability mu = B(|H|) / (mu0 |H|) at '
    'the cell-centre |H| (settings nonlinear_*); energy and coil inductances are then secant values. Unset = linear; '
    'mu_dc <= 1 stays linear. Not with a remanence or a bh_curve in the same material (validation error); '
    'magnetic_fields_ac_3d reads it only with its setting ac_nonlinearity. Typical: iron 2.15, electrical steel '
    '2.0, Metglas 0.6 - 1.6, Mn-Zn ferrite 0.4 - 0.5, NiFe (mu-metal) 0.8.')
_MATERIAL_PROPERTIES = (
    _material_property('mu_dc', 'Static relative permeability', '1', _MU_DC_HELP, MU_DC_TIP, positive=True),
    *(_material_property(f'mu_dc_{axis}{axis}', f'Static relative permeability along {axis}', '1',
                         'Overrides mu_dc for this axis.',
                         _MU_COMPONENT_TIP.format(axis=axis), positive=True) for axis in 'xyz'),
    *(_material_property(name, f'Remanence along {axis}', 'T', _REMANENCE_HELP.format(axis=axis),
                         _REMANENCE_TIP.format(axis=axis)) for name, axis in zip(REMANENCE_3D_ARRAYS, 'xyz')),
    _material_property(SATURATION_ARRAY, 'Saturation polarisation', 'T', _SATURATION_HELP,
                       'Flux density the magnetisation of the material approaches in strong fields; empty means a '
                       'linear material.\n\nTypical: iron 2.1, electrical steel 2.0, Metglas 0.6 to 1.6, ferrite 0.4.',
                       positive=True),
    BH_CURVE_PARAM,   # the 2D Param (rows [H, B]); isotropic, mu_dc ignored in its cells
    USE_LIBRARY_CURVE,
    *MAGNET_PARAMS,   # the nonlinear magnet law (definition_magnets; tetrahedra only)
    *CURIE_PARAMS,   # the Curie law (definition_curie; with the heat_magnetic_curie coupling)
)
MAGNETOSTATICS_3D_MATERIAL_PROPERTIES = _MATERIAL_PROPERTIES   # public name: magnetic_fields_ac_3d reuses the Params


# ---- feature texts ----
_INSULATION_DESCRIPTION = (
    'B.n = 0 on the selected outer faces (z_lo / z_hi included; the default of every face no feature sets): field '
    'lines run along the face (Neumann on phi_m); the mirror plane of a field parallel to it, or a distant boundary, '
    'but never a model mirror plane itself (on another physics\' mirror plane the fields unfold with phi_m even). '
    'Does not anchor: without a symmetry face, external field or ideal iron the window corner cell is held at phi_m = '
    '0 (it reads B = 0; tetrahedra: the window node nearest the lower corner). Beside a bem_exterior the face is an '
    'infinite insulating plane, imaged outside too.')
_SYMMETRY_DESCRIPTION = (
    'phi_m = 0 (Dirichlet) on the selected outer faces, which become model mirror planes: no tangential H, field lines '
    'cross at right angles; the mirror plane of a field normal to it (midway between a magnet and its mirror image, '
    'the midplane of a coil normal to its axis). Fields unfold across the face (phi_m and B, H along it odd, B normal '
    'to it even; Results.field(unfold=True)), derived values reaching it add the signed image (even fields integrate '
    'x 2, odd ones to 0; max / min include the image), the energy scalar counts the image (x 2 per mirror plane) and a coil whose winding reaches the face joins '
    'its image in series (flux linkage and inductance x 2 per plane reached, result extra mirror_factor). So no longer '
    'the plain face next to ideal iron (use ideal_iron). An external_field beside it must be normal to it. Errors: '
    'another magnetic face feature on the face, another physics with mirror bc settings not mirroring the face, '
    'parity sectors. The reverse of '
    '2D magnetostatics (this type solves for the scalar potential). Anchors the solve.')
_EXTERNAL_FIELD_DESCRIPTION = (
    "Uniform applied flux density (B_x, B_y, B_z), selection 'all' only, one per physics: the outermost window cells "
    '(all six faces) are held at phi_m = -B . r / mu0 (r from the window corner), exact for a uniform field on any '
    'cell widths. Keep objects several object sizes from the window edges (error ~ (object size / distance)^3 of a '
    'dipole). The ring cells leave the solve (B, H read 0 there) and face features under it do nothing. Tetrahedra: '
    'phi_m held on the window faces, no ring (every element stays free; wins over face features). Anchors the solve. '
    'Typical: the Earth field ~5e-5 T, a Helmholtz coil 1e-4 - 1e-2 T. Model mirror planes keep their own face '
    'condition (no ring there) and the field must fit each: normal to a symmetry plane (phi_m = 0: only the component '
    "along its normal), along an insulation plane (another physics' mirror plane with this physics' default "
    'insulation: normal component 0); r is then measured from a reference point on every symmetry plane (else the '
    'window corner), so a 1/8 model in a uniform field is the full model cut. Two symmetry planes on one axis with a '
    'field normal to them are an error (phi_m cannot vanish on both). With an infinite_elements layer (tetrahedra) the '
    'field is applied at infinity instead (see that feature), as with a bem_exterior.')
_IDEAL_IRON_DESCRIPTION = (
    'Ideal iron (mu -> infinity): phi_m held on the selected cells for the whole run, H = 0 inside, B normal to its '
    'surface; the cells leave the solve (B, H read 0). Two regions at different potentials drive flux between them '
    'like yoke poles. The reverse of the 2D fixed vector potential (a flux excluder). Anchors the solve. With a '
    'bem_exterior the potentials count from phi_m = 0 at infinity.')
_COIL_DESCRIPTION = (
    'Stranded coil around the axis (param axis) on the selected winding objects, e.g. a circle prism minus a smaller '
    'one: every window slice normal to the axis through winding cells must close around a hole inside the window, '
    'else the build fails. Drive: the coil field T along the axis (H = T - grad phi_m), T = turns current / h in the '
    "hole (h the winding's axial length), ramping to 0 across the winding (uniform J in a circular ring), 0 outside; "
    "J = curl T in fields J_x / J_y / J_z. Result 'table': one row [feature, current, turns, flux_linkage, inductance] "
    'of the latest solve (also scalars <feature>_flux_linkage / _inductance): flux_linkage = integral of T . B / '
    "current over the coil's support (the flux through each turn, summed), inductance = flux_linkage / current (nan "
    "at zero current); with several coils a coil's value includes the mutual flux. W = flux_linkage current / 2 "
    'exactly for one coil with no held cells (ring, ideal iron, symmetry face). A core of mu_dc above ~1e3 in the hole '
    "needs pcg precision 'double' or 'mixed' (T - grad phi_m cancels; validation warns for 'single'). Tetrahedra: T as "
    'lowest-order edge integrals, so the coil current is exactly turns current and J is constant per element; the '
    'winding must be one piece along the axis, h its element extent.')
_THIN_LAYER_DESCRIPTION = (
    'Tetrahedron mesh only. A thin magnetic sheet (thickness d, relative_permeability mu_r) on the interface faces of '
    'the selected domain objects inside the window (outer faces carry none), not meshed: it carries the tangential '
    'flux mu0 mu_r d H_t, adding the surface term integral of mu_r d grad_s u . grad_s v dA to the operator (the '
    'potential is continuous through the sheet; B_n jumps by the divergence of the sheet flux). Valid while the sheet '
    'is thin against its radius of curvature (a spherical shell: centre field 1 / (1 + 2 mu_r d / (3 R)) of the '
    'applied one) and mu_r d is large against the drawn material times d; the material drawn on either side is not '
    'reduced. Its energy joins the energy scalar. A coil winding may not touch it. This type has no thin air gap (the '
    'scalar potential would have to jump there): mesh the gap, or use the thin_gap feature of magnetic_fields_ac_3d '
    '(at a low frequency for a static field) or magnetic_fields_transient_3d, whose vector potential carries one.')
_PROBE_DESCRIPTION = ('Value in the cell containing the point (z unset: mid-height; tetrahedra: at the point), one '
                      'sample per re-solve plus one at the end of the run (stationary: all at t = 0).')
_SCALARS_HELP = (
    'Totals of the model unfolded over its mirror planes (a symmetry face: x 2 per plane; coils reaching a plane join '
    'their image). energy [J]: field energy of the free cells, the sum over faces of B_n^2 / (2 mu0 mu_face) times '
    'the face volume (held cells and the external-field ring excluded, held-free faces count their free half cell; '
    'with remanence the energy of B alone; saturating: the secant value; tetrahedra: exact integrals of the element '
    'fields, nonlinear magnets int H . dB from their remanent state; with infinite_elements or a bem_exterior the '
    'open space outside included); <coil>_flux_linkage [Wb] and '
    '<coil>_inductance [H] of every enabled coil, as its table result; '
    '<coil>_force_x / _y / _z [N] and <coil>_torque_x / _y / _z [N m]: the Lorentz force int J x B dV on the coil '
    'current (its own J, the total B; no magnetisation force) and its moment int r x (J x B) dV about the model origin '
    '(about a point p: torque - p x force); tensor mesh from the cell-centre J and B, tetrahedra by exact quadrature. '
    'The coupling magnetic_solid_lorentz_force_3d hands the density J x B to solid_mechanics_3d.')
_PHYSICS_DESCRIPTION = (
    '3D magnetostatics by the reduced scalar potential, finite volumes (7-point stencil): H = T - grad phi_m (T the '
    'coil fields), B = mu0 mu_dc H + B_r, div B = 0, solved for u = mu0 phi_m with per-axis mu_dc (no cross terms) '
    'and face drive w = mu0 T + B_r / mu_dc, so the face flux is B (accurate also in high-mu cores); B averaged from '
    'the face fluxes to the cell centres, H = (B - B_r) / (mu0 mu_dc) per axis, w_mag = sum of B^2 / (2 mu0 mu_dc) '
    'per axis (not B . H / 2 in magnets; saturating cells / elements: the curve energy int_0^B H dB), J = curl T. '
    'Outer faces default to magnetic insulation. Saturating materials (isotropic) run a fixed point on ln of the secant permeability, one assembly and warm-started solve per iteration '
    "(settings nonlinear_*; no 'newton'); field mu_eff shows the assembled permeability. Lorentz force on the coils: "
    'scalars <coil>_force_* / _torque_*, density J x B into solid_mechanics_3d (magnetic_solid_lorentz_force_3d). No '
    'eddy currents. Linear solver pcg (Automatic: multigrid). A time-dependent study re-solves only when mu_dc, a '
    'saturation or a remanence changed. Fields are edge-extended into an EM PML shell. Tetrahedron mesh (3D '
    'Cartesian): phi_m elements (setting discretization) on affine tetrahedra, sparse direct solver (Automatic: cuDSS '
    'on the gpu backend with nvmath-python, else host SuperLU; one factorisation per saturation iteration); open '
    'space without an air mesh by the feature bem_exterior (boundary elements on the outer faces), or with a drawn '
    'layer by infinite_elements; B, H, '
    'w_mag, J and mu_eff are element means; field derived values are not available there yet (use probes and the coil '
    'table). Permanent magnets with magnet_coercivity (tetrahedra only; the tensor mesh refuses them) follow the '
    'nonlinear law with a knee and irreversible demagnetisation: Newton on the convex co-energy (one factorisation per '
    'step, saturating materials included), the demagnetisation kept over the re-solves of a time-dependent study and '
    'virgin at every sweep value; w_mag there is H . B - int_0^H B dH.')
_PHYSICS_SUMMARY = ('Static magnetic fields of coils, permanent magnets, magnetic (also saturating) materials and an '
                    'applied field in 3D, by the magnetic scalar potential. Gives the flux density, the field energy '
                    'and coil inductances.')


def _scalar_outputs_3d(settings_values, physics_spec):
    """energy, then per enabled coil <coil>_flux_linkage / _inductance and the Lorentz totals <coil>_force_x / _y /
    _z, _torque_x / _y / _z (core.body_totals.FORCE_SUFFIXES)."""
    names = list(magnetostatics_scalar_outputs(settings_values, physics_spec))
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'coil':
            names.extend(f'{feature.name}_{suffix}' for suffix in FORCE_SUFFIXES)
    return tuple(names)


# ---- feature apply / result callbacks (worker thread, GPU) ----
_apply_insulation, _apply_symmetry = potential_face_setter('neumann'), potential_face_setter('dirichlet')


def _validate_symmetry(vctx, physics_spec, feature_spec, values):
    """symmetry: a model mirror plane (core.mirror.MIRROR_FEATURES, sign -1): the shared mirror-feature rules."""
    return mirror_feature_issues(vctx, physics_spec, feature_spec, _SETTINGS)


def _apply_external_field(ctx, solver, feature_spec, values, selection):
    solver.set_external_field(values['B_x'], values['B_y'], values['B_z'])
    return None


def _apply_ideal_iron(ctx, solver, feature_spec, values, selection):
    solver.add_ideal_iron(ctx.domain_mask(selection.entities), values['potential'])
    return None


def _apply_coil(ctx, solver, feature_spec, values, selection):
    """Stranded coil; its current follows a reused sweep build (set_coil_current: both mesh kinds are RerunSolvers)."""
    coil = solver.add_coil(feature_spec.name, ctx.domain_mask(selection.entities), values['axis'], values['turns'],
                           values['current'], path=coil_path(values))
    ctx.follow_parameters(feature_spec.params, values, ('current',),
                          lambda current: solver.set_coil_current(coil, current), solver,
                          f"feature '{feature_spec.name}'")
    return coil


def _validate_coil_path(vctx, physics_spec, feature_spec, values):
    """A computed current path needs tetrahedra (error on the tensor grid); a 'window_face' one the terminal rules
    (computed_coil_terminal_issues: an insulation side) and a side the external field leaves free (without infinite
    elements or a BEM exterior it holds phi_m on every window side that is no model mirror plane:
    solver_fem3d._check_coil_terminals; terminals on an exterior face: bem_exterior's own check)."""
    path = feature_path(physics_spec, feature_spec)
    if values.get('path') == 'computed' and vctx.mesh is not None and vctx.mesh.kind == TENSOR_MESH:
        return [Issue('error', path,
                      "path 'computed' (a winding of any shape) needs a tetrahedron mesh; the tensor grid winds "
                      "around the coil axis only (path 'axis')")]
    issues = computed_coil_terminal_issues(
        vctx, physics_spec, feature_spec, values, frozenset({'magnetic_insulation', 'symmetry'}),
        frozenset({'magnetic_insulation'}), 'magnetic insulation (a symmetry face would force the tangential H, the '
                                            "coil field's part included, to 0)")
    side = values.get('terminal_face')
    if (values.get('path') == 'computed' and values.get('terminal') == 'window_face' and not issues
            and any(feature.enabled and feature.type == 'external_field' for feature in physics_spec.features)
            and not has_infinite_elements(physics_spec) and not enabled_exterior(physics_spec)
            and side not in mirror_faces(vctx.spec, physics_spec.name)):
        issues.append(Issue('error', path, f"terminal 'window_face' on {side}, where the external_field holds the "
                                           'magnetic potential (on every window side that is no model mirror plane), '
                                           'but the coil field crosses that side: drop the external field or add an '
                                           'infinite_elements layer or a bem_exterior on the other sides'))
    return issues


def computed_coil_terminal_issues(vctx, physics_spec, feature_spec, values, face_features, terminal_kinds,
                                  terminal_text) -> list:
    """The spec-level form of the build's coil terminal checks (nedelec_common3d / solver_fem3d
    `_check_coil_terminals`, kept as the backstop) for a 'window_face' computed coil path of a 3D type: errors when
    terminal_face is set by a whole-side face feature (of face_features, the last one wins; unset =
    magnetic_insulation) outside terminal_kinds (the coil field T is free and nonzero on the side, so it must be
    insulation: terminal_text says which), is a periodic / sector cut of the physics (T stays off a cut), or lies
    beyond the bounding box of every selected winding object (no winding end can lie on it). Partial face selections
    and what the mesh decides stay with the build. [] for other paths."""
    if values.get('path') != 'computed' or values.get('terminal') != 'window_face':
        return []
    side = values.get('terminal_face')
    if side not in FACES_3D:
        return []   # the choice check reports it
    path = feature_path(physics_spec, feature_spec)
    issues = []
    kind = 'magnetic_insulation'
    for feature, entities in enabled_feature_entities(vctx, physics_spec, face_features):
        if side in entities:
            kind = feature.type
    if kind not in terminal_kinds:
        issues.append(Issue('error', path, f"terminal 'window_face' on {side}, which the {kind} feature sets: the coil "
                                           f'field crosses that side, so it must be {terminal_text}'))
    if side in periodic_faces(vctx, physics_spec):
        issues.append(Issue('error', path, f"terminal 'window_face' on {side}, a periodic / sector cut of the physics: "
                                           'the coil field must stay off a cut; put the terminals on another side'))
    if not winding_may_reach(vctx, feature_spec, side):
        issues.append(Issue('error', path, f"terminal 'window_face' on {side}, but no selected winding object reaches "
                                           'that window side (bounding boxes): both winding ends must lie on it'))
    return issues


def winding_may_reach(vctx, feature_spec, side) -> bool:
    """False only when the bounding box of every selected object stays clear of the window side (True when it cannot
    be judged: 'all', an unresolved selection, domain size or object)."""
    window = spec_window(vctx)
    try:
        names = expand_entities(vctx.spec, feature_spec.selection)
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return True
    if window is None or len(window) != 6 or not names or 'all' in names:
        return True
    axis = 'xyz'.index(side[0])
    lo, hi = window[axis], window[axis + 3]
    tolerance = 1e-9 * max(window[3:])
    for name in names:
        try:
            x0, y0, x1, y1 = bounding_box(name, vctx.shapes)
            z0, z1 = z_extent(name, vctx.shapes)
        except (KeyError, ValueError, TypeError):   # unresolved object: the geometry checks report it
            return True
        low, high = ((x0, x1), (y0, y1), (z0, z1))[axis]
        if math.isnan(low) or math.isnan(high):
            return True
        if (high >= hi - tolerance) if side.endswith('_hi') else (low <= lo + tolerance):
            return True
    return False


_LATTICE_POINT_BYTES = 80   # coil lattice per point: points, element, reference, flags, ramp (uncalibrated)
_LOCATE_POINT_BYTES = 400   # PointLocator3D candidates and distances per located point (24 nearest)


def _coil_memory(values, n_selected_cells, mesh):
    """The coil's float64 window T per ampere, kept on the HOST (solver3d.CoilRegion3D: uploaded per assembly and
    scalars read, inside the drive and scalar transients), with the winding mask and ramp of add_coil; build extra:
    the device window mask. Tetrahedra: the host float64 edge dofs of T per ampere and the winding lattice at its cap
    with one point-location chunk (coils3d: numpy / scipy, no device bytes)."""
    if mesh.kind == TETRAHEDRON_MESH:
        from .coils3d import LATTICE_MAX_POINTS, LOCATE_CHUNK   # lazy: coils3d imports scipy
        return MemoryEstimate.from_items(host_items=(
            ('coil T per ampere (float64 edge integrals, host)', FLOAT64_BYTES * int(mesh.n_edges)),
            ('coil winding lattice and point location (host, transient; the lattice at its cap)',
             LATTICE_MAX_POINTS * _LATTICE_POINT_BYTES + LOCATE_CHUNK * _LOCATE_POINT_BYTES)))
    window_cells = math.prod(mesh.window_axis_cells)
    return MemoryEstimate.from_items(
        build_extra=BOOL_BYTES * window_cells,
        host_items=(('coil T per ampere (float64 window, host)', FLOAT64_BYTES * window_cells),
                    ('coil winding mask and ramp (host, add_coil)', (BOOL_BYTES + FLOAT64_BYTES) * window_cells)))


def _apply_thin_layer(ctx, solver, feature_spec, values, selection):
    """Tetrahedra: the sheet term on the selected objects' interface faces (MagneticFEMPhysics3D)."""
    solver.add_thin_layer(feature_spec.name, ctx.boundary_faces(selection.entities), values['thickness'],
                          values['relative_permeability'])
    return None


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if ctx.domain.grid_kind == TETRAHEDRON_MESH:   # evaluated at the point
        if len(selection.objects) != 1:
            raise ValueError(f"magnetic probe '{feature_spec.name}' needs exactly one point object, got "
                             f'{len(selection.objects)}')
        return solver.add_probe_at(ctx.point_position(selection.objects[0]), values['component'])
    cells = point_cells(ctx, feature_spec, selection)
    if len(cells) != 1:
        raise ValueError(f"magnetic probe '{feature_spec.name}' needs exactly one point object, got {len(cells)}")
    return solver.add_probe(*cells[0], values['component'])


def _probe_result(session, solver, probe, feature_spec, options):
    from ...core.monitors import probe_result   # lazy: core.monitors imports cupy
    return probe_result(probe, unit=MAGNETIC_3D_FIELD_INFOS[probe.field_component].unit)


# ---- validation (CPU only) ----
_CANCELLATION_PERMEABILITY = 1e3   # decision 7: above it T - grad phi_m in a coil's core loses float32 digits
_PERMEABILITY_NAMES = ('mu_dc', 'mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz')


def _table_peak_permeability(raw_rows, parameters):
    """Largest secant B / (mu0 H) over the bh_curve rows, 0 when they do not resolve (reported at the material)."""
    rows = bh_curve_rows(raw_rows, parameters)
    return max((flux / (MU0 * field) for field, flux in rows or () if field > 0.0), default=0.0)


def _high_permeability_materials(vctx):
    """Names of the selected materials with mu_dc or a component (or not known at validation), or a bh_curve secant,
    above _CANCELLATION_PERMEABILITY."""
    names = []
    for material, properties in selected_material_properties(vctx.spec):
        raw_rows = properties.get(BH_CURVE_PROPERTY)
        if any(evaluates_to(properties.get(name), vctx.parameters, lambda value: value > _CANCELLATION_PERMEABILITY)
               for name in _PERMEABILITY_NAMES) or (
                raw_rows is not None
                and _table_peak_permeability(raw_rows, vctx.parameters) > _CANCELLATION_PERMEABILITY):
            names.append(material.name)
    return names


def _saturation_issues(vctx, physics_spec, settings_values):
    """nonlinear_method 'newton' (error); once per model, per selected material: a saturation (saturation_polarization
    or bh_curve) with a remanence, both saturations, J_s with mu_dc differing between axes, a bh_curve the curve rules
    reject (errors), mu_dc beside a bh_curve (warning: ignored)."""
    issues = []
    misfit = nonlinear_method_misfit(settings_values, triangles=False)
    if misfit is not None:
        issues.append(Issue('error', ('physics', physics_spec.name),
                            f"nonlinear_method '{misfit}' is not available in {physics_spec.type} (tensor and "
                            f"tetrahedron meshes): use 'auto' or one of {', '.join(TENSOR_NONLINEAR_METHODS)}"))
    if not reports_model_checks(vctx, physics_spec, MAGNETOSTATICS_3D_TYPE_NAME):
        return issues
    parameters = vctx.parameters
    for material, properties in selected_material_properties(vctx.spec):
        # remanence / curve issues first; the isotropy check fires only without a bh_curve, where those are at most
        # the remanence error
        issues.extend(curve_material_issues(material, properties, parameters, REMANENCE_3D_ARRAYS,
                                            _PERMEABILITY_NAMES))
        components = [properties.get(name, properties.get('mu_dc')) for name in _PERMEABILITY_NAMES[1:]]
        if (properties.get(BH_CURVE_PROPERTY) is None
                and evaluates_to(properties.get(SATURATION_ARRAY), parameters, lambda value: value > 0.0)
                and (components[1] != components[0] or components[2] != components[0])):
            issues.append(Issue('error', ('material', material.name), f"material '{material.name}' sets "
                                f'{SATURATION_ARRAY} with different mu_dc_xx / mu_dc_yy / mu_dc_zz: the saturating '
                                'curve is isotropic; give one mu_dc'))
        issues.extend(magnet_material_issues(material, properties, parameters, REMANENCE_3D_ARRAYS,
                                             _PERMEABILITY_NAMES[1:]))
    return issues


def _magnet_issues(vctx, physics_spec, settings_values):
    """Selected materials with magnet_coercivity > 0: refused on a tensor mesh (as 2D magnetostatics); tetrahedra: a
    warning for an explicit nonlinear_method (Newton runs)."""
    materials = selected_material_properties(vctx.spec)
    if not on_tetrahedra(vctx, physics_spec):
        if not reports_model_checks(vctx, physics_spec, MAGNETOSTATICS_3D_TYPE_NAME):
            return []
        return magnet_refusal_issues(materials, vctx.parameters, 'magnetostatics_3d on a tensor mesh',
                                     'the finite-volume solver has no stateful magnet')
    method = (settings_values or {}).get('nonlinear_method', 'auto')
    names = [material.name for material, properties in materials
             if evaluates_to(properties.get(MAGNET_COERCIVITY), vctx.parameters, lambda value: value > 0.0)]
    if method not in TENSOR_NONLINEAR_METHODS or not names:
        return []
    return [Issue('warning', ('physics', physics_spec.name),
                  f"nonlinear_method '{method}' is unused: the nonlinear magnet(s) {', '.join(names)} "
                  f"({MAGNET_COERCIVITY}) run Newton; use 'auto'")]


def _single_precision_coil_issues(vctx, physics_spec, path):
    """Decision 7 warning: a coil with a pcg 'single' linear solver and a material of mu_dc > 1e3 (a core in a coil's
    hole cancels T - grad phi_m to a few digits)."""
    if not any(feature.enabled and feature.type == 'coil' for feature in physics_spec.features):
        return []
    resolved = (vctx.solvers(physics_spec) or {}).get('linear')
    if resolved is None or resolved_precision(resolved.solver_type, resolved.values) != 'single':
        return []
    names = _high_permeability_materials(vctx)
    if not names:
        return []
    return [Issue('warning', path, f"coil with material(s) {', '.join(names)} of mu_dc > "
                                   f"{_CANCELLATION_PERMEABILITY:g} on a 'single' precision linear solver: inside a "
                                   "core the coil field and the potential gradient cancel to a few digits; use "
                                   "precision 'double' or 'mixed'")]


def _validate_external_field(vctx, physics_spec, feature_spec, values):
    """Selection 'all' only; the applied field fitting every model mirror plane (external_field_mirror_issues,
    potential 'scalar_3d': normal to a symmetry plane (phi_m = 0), along an insulation plane)."""
    return (validate_whole_window(vctx, physics_spec, feature_spec, values)
            + external_field_mirror_issues(vctx, physics_spec, feature_spec, values, 'scalar_3d', 'xyz'))


def _validate_magnetostatics_3d(vctx, physics_spec, settings_values):
    """At most one external field, the magnet-law rules; CG limit / direct size, face, mirror-plane
    (mirror_plane_issues) and held-object conflicts, the coil precision warning (else the single-precision mu contrast
    warning), the saturation rules."""
    path = ('physics', physics_spec.name)
    issues = curie_issues(vctx, physics_spec)
    n_external = sum(1 for feature in physics_spec.features if feature.enabled and feature.type == 'external_field')
    if n_external > 1:
        issues.append(Issue('error', path, f'{n_external} external_field features: at most one per physics (each '
                                           'holds the same outer ring)'))
    issues.extend(cg_solver_issues(vctx, physics_spec, path))
    issues.extend(face_conflicts(vctx, physics_spec, _FACE_FEATURES, path))
    issues.extend(mirror_plane_issues(vctx, physics_spec, _FACE_FEATURES))
    issues.extend(held_object_conflicts(vctx, physics_spec, frozenset({'ideal_iron'}), frozenset({'coil'}), path))
    coil_issues = _single_precision_coil_issues(vctx, physics_spec, path)
    issues.extend(coil_issues or single_precision_contrast_issues(vctx, physics_spec, path, _PERMEABILITY_NAMES,
                                                                  'mu_dc'))
    issues.extend(_saturation_issues(vctx, physics_spec, settings_values))
    issues.extend(_magnet_issues(vctx, physics_spec, settings_values))
    return issues


# ---- physics factory and memory estimate ----
def _create(ctx, physics_spec, values):
    """MagneticPhysics3D (tensor) or MagneticFEMPhysics3D (tetrahedra, the discretization order) on ctx.domain with
    the build's 'linear' solver (every face insulated until features apply) plus one add_bh_curve per material region
    with a bh_curve."""
    nonlinear = {name: values[name] for name in ('nonlinear_tolerance', 'nonlinear_max_iterations',
                                                 'nonlinear_relaxation', 'nonlinear_method')}
    linear_solver = ctx.solvers(physics_spec.name)['linear']
    tetrahedra = ctx.domain.grid_kind == TETRAHEDRON_MESH
    if tetrahedra:
        from .solver_fem3d import MagneticFEMPhysics3D   # lazy: the solver imports cupy
        solver = MagneticFEMPhysics3D(ctx.domain, order=element_order(values), linear_solver=linear_solver,
                                      **nonlinear)
    else:
        from .solver3d import MagneticPhysics3D   # lazy: the solver imports cupy
        solver = MagneticPhysics3D(ctx.domain, linear_solver=linear_solver, **nonlinear)
    solver.set_mirror_faces(mirror_faces(ctx.spec, physics_spec.name))   # before the coils: their image factors
    if tetrahedra:   # periodic / sector ties and copy factor: before the coils too
        apply_periodic_conditions(ctx, physics_spec, solver)
    for region in ctx.material_regions:
        raw_rows = region.properties.get(BH_CURVE_PROPERTY)
        if raw_rows is not None:
            rows = resolve_values((BH_CURVE_PARAM,), {BH_CURVE_PROPERTY: raw_rows}, ctx.parameters)[BH_CURVE_PROPERTY]
            # tetrahedra: the region's element mask; tensor: a fresh full-grid mask, cropped by the solver
            solver.add_bh_curve(region.mask if tetrahedra else ctx.region_mask(region), rows)
    return solver


# solve-dtype window temporaries of one field update, axis by axis (solver3d._update_fields): the |B|^2 and energy
# accumulators beside one component's face flows and its centre means / B / mu0 c / H / square
_POST_PROCESSING_ARRAYS = 6
_COIL_UPDATE_ARRAYS = 5   # float64 window temporaries of the J update (T, its gradient, the face gradient, 2 sums)
# window temporaries of the energy / linkage, axis by axis (solver3d._flow_totals): one axis' face flows, the face
# conductance and the flow^2 / conductance products, or the uploaded coil T, its half-cell integrals and the product
# (float64 bound)
_SCALAR_ARRAYS = 5
_SATURATION_ARRAYS = 7    # float64 window: loop state, J_s, proposal, update, |B| and mu_r of one proposal, mu_dc copy
_SATURATION_VALUE_ARRAYS = 5   # solve-dtype window: exp(state), the three assembled-c inputs, the kept |B|
_SATURATION_MASKS = 3     # bool window: the saturating cells, the J_s > 0 cells, the table cells


# where the scalar potential is held, for the Jacobi-PCG condition estimate: symmetry faces (u = 0), ideal iron, the
# external-field ring on the window edge; insulation faces are natural, so with none of these the corner anchor
_HELD_POTENTIAL = HeldValues(feature_types=frozenset({'symmetry', 'ideal_iron'}),
                             edge_types=frozenset({'external_field'}))


def _time_estimate(settings_values, mesh, context):
    """The 3D DiffusionSystem recipe on the window voxels, times the saturation loop; tetrahedra: the recipe at the
    Lagrange unknowns with their CSR entries per row (fem.diffusion3d, uncalibrated), Newton steps and the start solve
    with nonlinear magnets, plus n + 1 solves per inductance_matrix result on the kept factor (nonlinear magnets: a
    factorisation of the frozen operator too)."""
    magnets = mesh.kind == TETRAHEDRON_MESH and context.material_sets(MAGNET_COERCIVITY)
    iterations = saturation_iterations(settings_values, context, magnets)
    if mesh.kind == TETRAHEDRON_MESH:
        order = element_order(settings_values)
        unknowns = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
        entries = lagrange_entries_per_dof(mesh, order)
        estimate = diffusion_time_estimate(context, unknowns, 3, iterations=iterations, every_step=False,
                                           held=_HELD_POTENTIAL, entries_per_row=entries)
        matrices, coils = matrix_feature_count(context.physics_spec), coil_count(context.physics_spec)
        if not (matrices and coils):
            return estimate
        return te.combine((estimate, inductance_matrix_solves(context, unknowns, entries, matrices * (coils + 1),
                                                               matrices if magnets else 0,
                                                               dimensions=3, held=_HELD_POTENTIAL)))
    return diffusion_time_estimate(context, math.prod(mesh.window_axis_cells), 3, iterations=iterations,
                                   every_step=False, held=_HELD_POTENTIAL)


# MagneticFEMPhysics3D host arrays (uncalibrated): per element float64 results (8 fields + B_rms + J (3)), mu_dc /
# assembled mu / B_r (9), the Nedelec-1 element dofs (6 int64); per element of one post-processing block the (m, q, .)
# rule temporaries (P2 gradients (q, 10, 3), T, B, H at 4 points)
_FEM_ELEMENT_FLOATS = 12 + 9 + 6
_FEM_BLOCK_BYTES = 2048
# MagnetRegion / CurveRegion of magnet_newton3d per element (an upper figure, all elements): float64 per rule point (H,
# its step, T, J (3 each), dJ/dH (9), weight, H_par and evaluation temporaries); the tangent term's element blocks (n^2)
# and its CSR (at most the operator's entries, FLOAT64 value + int32 column)
_NEWTON_POINT_VALUES = 3 * 4 + 9 + 2 + 20
_NEWTON_RULE_POINTS = 4
_CSR_ENTRY_BYTES = FLOAT64_BYTES + 4


def _tetrahedra_memory_estimate(settings_values, mesh, context):
    """MagneticFEMPhysics3D: fem_diffusion_estimate_3d (float32 element state, nodal values, operator / factor) plus
    the host element arrays, one post-processing block and the saturation loop or (nonlinear magnets) the Newton
    regions over at most every element."""
    from .solver_fem3d import COIL_FIELD_CACHE_BYTES, POST_CHUNK   # lazy: the solver imports cupy
    elements = int(mesh.n_elements)
    features = [feature for feature in context.physics_spec.features if feature.enabled]
    coils = any(feature.type == 'coil' for feature in features)
    saturation = context.material_sets(SATURATION_ARRAY) or bh_curve_material_count(context.spec) > 0
    magnets = bool(context.material_sets(MAGNET_COERCIVITY))
    n_fields = len(MAGNETIC_3D_FIELD_NAMES) + len(MAGNETIC_3D_CURRENT_NAMES) * int(coils) + int(saturation)
    system = fem_diffusion_estimate_3d(mesh, element_order(settings_values), element_fields=n_fields,
                                       direct=linear_solver_direct(context), multigrid=linear_solver_multigrid(context),
                                       cudss=cudss_back_end(context.solvers), refactorizes=bool(saturation or magnets),
                                       precision=linear_solver_precision(context), mixed=linear_solver_mixed(context),
                                       periodic=closed_axes(context.physics_spec, 3))
    loop_arrays = int(saturation) * (_SATURATION_ARRAYS + (
        ANDERSON_STATE_ARRAYS if settings_values.get('nonlinear_method') in ('auto', 'anderson') else 0))
    # (saturating: the curve energy at the 4 rule points per block element and the int64 row lookup per element)
    post_item = ('post-processing block (rule-point temporaries)',
                 (_FEM_BLOCK_BYTES + int(saturation) * CURVE_ENERGY_ARRAYS * 4 * FLOAT64_BYTES)
                 * min(elements, POST_CHUNK) + int(saturation) * 8 * elements)
    loop_items = (('saturation state, proposal and Anderson history (host, per element)',
                   loop_arrays * FLOAT64_BYTES * elements),
                  # total T at 4 rule points x 3 components per element, kept across the saturation iterations up to
                  # the cap
                  ('coil T rule values (saturation cache, host)',
                   int(coils and (saturation or magnets)) * min(4 * 3 * FLOAT64_BYTES * elements,
                                                                COIL_FIELD_CACHE_BYTES)))
    order = element_order(settings_values)
    unknowns = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    row_entries = lagrange_entries_per_dof(mesh, order)
    if magnets:
        local = 10 if order == 2 else 4
        loop_items += (('nonlinear magnet law, tangent blocks and tangent term (host, all elements counted)',
                        FLOAT64_BYTES * (_NEWTON_POINT_VALUES * _NEWTON_RULE_POINTS + local * local) * elements
                        + int(_CSR_ENTRY_BYTES * row_entries * unknowns)),)
    own = MemoryEstimate.from_items(host_items=(
        ('element results, materials and edge dofs (host)', _FEM_ELEMENT_FLOATS * FLOAT64_BYTES * elements),
        post_item) + loop_items)
    estimate = combine((own, system))
    return with_solve_method(estimate, magnetostatics_solve_method(
        estimate, settings_values, context,
        words=replace(_WORDS_3D, solution=_WORDS_3D.solution + exterior_solve_text(context.physics_spec)),
        unknowns=unknowns,
        unknowns_text='one number on each mesh node' + (' and edge' if order == 2 else ''),
        row_entries=row_entries, newton=magnets,
        loop=tuple(label for label, _ in loop_items), fields=(post_item[0],), fem_order=order, dimensions=3,
        magnets=magnets))


# what the magnetostatics_3d solve method says (reduced scalar potential; coils through their source field T)
_WORDS_3D = DiffusionWords(
    field='the magnetic scalar potential', equations='The magnetic flux balance of each cell, with its permeability',
    sources_title='Add the coils, magnets and applied field',
    sources='The source field of the coils, magnet remanence and the applied field become the right-hand side.',
    solution='One solve gives the scalar potential everywhere; H follows from its gradient.',
    fields='H, B and the energy density follow from the potential on the mesh; the coil flux linkages, inductances '
           'and Lorentz forces and torques are summed.',
    equation=(r'\nabla \cdot \mathbf{B} &= 0, \quad \mathbf{B} = \mu_{r} \left( \mathbf{w} - \nabla u \right) \\ '
              r'u &= \mu_{0} \Omega, \quad \mathbf{w} = \mu_{0} \mathbf{T} + \frac{\mathbf{B}_{r}}{\mu_{r}}, \quad '
              r'\nabla \times \mathbf{T} = \mathbf{J}'),
    symbols=(('u', 'the unknown: the reduced magnetic scalar potential times the vacuum permeability'),
             (r'\Omega', 'reduced magnetic scalar potential: H = T - grad Omega'),
             (r'\mu_{r}', 'relative permeability per axis; for a saturating material it follows the local field'),
             (r'\mu_{0}', 'vacuum permeability'), (r'\mathbf{B}', 'magnetic flux density'),
             (r'\mathbf{T}', 'source field of the coils, whose curl is their current density J; 0 outside the '
                             'windings and their holes'),
             (r'\mathbf{B}_{r}', 'remanent flux density of a permanent magnet (0 elsewhere)')),
    unknown='u', unknown_text='scalar potential', coefficient=r'\mu',
    coefficient_text='relative permeability', source='d',
    source_text='drive: what the coils, magnets and the applied field push through the faces, per volume',
    flux_text='',
    fields_equation=(r'\mathbf{H} = \mathbf{T} - \nabla \Omega, \quad w = \sum_{c = x, y, z} \frac{B_{c}^{2}}{2 '
                     r'\mu_{0} \mu_{r, c}}, \quad \mathbf{F} = \int \mathbf{J} \times \mathbf{B} \, dV'),
    fields_symbols=((r'\mathbf{H}', 'magnetic field'),
                    ('w', 'magnetic energy density, per axis with that axis\' permeability; summed over the cells '
                          'it gives the field energy. Exact for linear materials, only an approximation with a magnet '
                          '(the energy of B alone, not the magnet co-energy); a saturating cell shows the area under '
                          'its B-H curve up to B instead (the field energy total stays the secant value there)'),
                    (r'\mathbf{F}', 'Lorentz force on a coil current (with its moment about the origin; the density J '
                                    'x B is what a coupled solid_mechanics_3d receives)')))


def _memory_estimate(settings_values, mesh, context):
    """MagneticFields3D (float32 full grid; J with a coil, mu_eff when saturating) + the 3D window DiffusionSystem +
    one bool window mask per bh_curve material; build extra: the external ring values / mask, the mu_dc check masks
    and the J update; run items: the face drives and rhs (coils or remanence; dropped before each assembly, booked
    through the run), the saturation loop (state, proposal, Anderson history; one state component); transient: the
    field-update and scalar temporaries (axis by axis), a multigrid setup inside the saturation loop (beside the run
    items); a cuDSS 'linear' factor (fem.diffusion.cudss_diffusion_estimate). Tetrahedra:
    _tetrahedra_memory_estimate."""
    if mesh.kind == TETRAHEDRON_MESH:
        return _tetrahedra_memory_estimate(settings_values, mesh, context)
    window_cells = math.prod(mesh.window_axis_cells)
    precision = linear_solver_precision(context)
    value_bytes = FLOAT64_BYTES if precision == 'float64' else FLOAT32_BYTES
    features = [feature for feature in context.physics_spec.features if feature.enabled]
    coils = any(feature.type == 'coil' for feature in features)
    driven = coils or any(context.material_sets(name) for name in REMANENCE_3D_ARRAYS)
    external = any(feature.type == 'external_field' for feature in features)
    n_curves = bh_curve_material_count(context.spec)
    saturation = context.material_sets(SATURATION_ARRAY) or n_curves > 0
    saturation_bytes = int(saturation) * window_cells * (
        FLOAT64_BYTES * (_SATURATION_ARRAYS + (CURVE_PROPOSAL_ARRAYS if n_curves else 0)
                         + (ANDERSON_STATE_ARRAYS if settings_values.get('nonlinear_method') in ('auto', 'anderson')
                            else 0))
        + value_bytes * _SATURATION_VALUE_ARRAYS + BOOL_BYTES * _SATURATION_MASKS)
    n_fields = len(MAGNETIC_3D_FIELD_NAMES) + len(MAGNETIC_3D_CURRENT_NAMES) * int(coils) + int(saturation)
    kept_bytes = kept_preconditioner_bytes(window_cells, 7, value_bytes, context, saturation)
    loop_setup = 0
    if saturation and linear_solver_multigrid(context):
        # each loop's first assembly (and a spread past KEPT_SPREAD_LIMIT) sets up afresh beside the loop state, the
        # kept hierarchy and the previous operator already dropped (KeptPreconditionerSolver.release_operator)
        from ...solvers.multigrid import setup_extra_bytes
        loop_setup = max(setup_extra_bytes(window_cells, value_bytes, 7) - kept_bytes, 0)
    drive_item = ('coil and remanence face drives and rhs (window)', 4 * value_bytes * window_cells * int(driven))
    loop_item = ('saturation state, J_s, proposal and Anderson history (window)', saturation_bytes)
    own = MemoryEstimate.from_items(
        ((f'fields ({n_fields} x float32)', n_fields * FLOAT32_BYTES * int(mesh.n_cells)),
         ('B-H curve masks (bool window)', BOOL_BYTES * window_cells * n_curves)),
        build_extra=((value_bytes + BOOL_BYTES) * window_cells * int(external) + 2 * BOOL_BYTES * window_cells
                     + _COIL_UPDATE_ARRAYS * FLOAT64_BYTES * window_cells * int(coils)
                     + BOOL_BYTES * int(mesh.n_cells) * int(n_curves > 0)),
        run_items=(drive_item, loop_item, (KEPT_PRECONDITIONER_ITEM, kept_bytes)),
        transient_items=(('field update', 'field update temporaries (window, axis by axis)',
                          _POST_PROCESSING_ARRAYS * value_bytes * window_cells),
                         ('field update', 'curve energy of the saturating cells (float64, compact: window bound)',
                          CURVE_ENERGY_ARRAYS * FLOAT64_BYTES * window_cells * int(saturation)),
                         ('energy and flux linkage', 'energy and flux linkage temporaries (window, axis by axis)',
                          _SCALAR_ARRAYS * FLOAT64_BYTES * window_cells),
                         ('saturation loop setup', solver_item('linear', 'multigrid setup of a saturation-loop '
                                                               'assembly (beside the loop state)'), loop_setup)))
    from ...model.schema import solver_backend   # where a multigrid setup aggregates
    parts = [own, diffusion_system_estimate(window_cells, precision, dimensions=3, mixed=linear_solver_mixed(context),
                                            factor_entries=window_factor_entries(context, mesh),
                                            multigrid=linear_solver_multigrid(context),
                                            direct=linear_solver_direct(context),
                                            pcg=pcg_linear_solver(context.solvers),
                                            backend=solver_backend(context.spec))]
    cudss = cudss_back_end(context.solvers)
    if cudss:   # DiffusionDirectSolver on the kept A_solve, refactorised per saturation iteration
        parts.append(cudss_diffusion_estimate(window_cells, 7 * window_cells, 3, cudss, input_copy=False,
                                              refactorizes=bool(saturation), symmetric_known=True))
    estimate = combine(parts)
    return with_solve_method(estimate, magnetostatics_solve_method(
        estimate, settings_values, context, words=_WORDS_3D, unknowns=window_cells,
        unknowns_text='one number in each window cell', row_entries=7, newton=False, sources=(drive_item[0],),
        loop=(loop_item[0],), dimensions=3))


# ---- type ----
_FEATURES = (
    FeatureType('magnetic_insulation', 'Magnetic insulation', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Makes the magnetic field run along the selected domain faces, as on a far boundary. Every '
                        'face without another condition has it.',
                description=_INSULATION_DESCRIPTION, apply=_apply_insulation, grids=_GRIDS),
    FeatureType('symmetry', 'Symmetry (field normal)', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Mirror plane: the model continues as its mirror image beyond the selected domain faces, '
                        'where the magnetic field crosses at right angles, as on the midplane between a magnet and '
                        'its mirror image. Only the half on one side needs to be drawn; totals count both halves.',
                description=_SYMMETRY_DESCRIPTION, apply=_apply_symmetry, validate=_validate_symmetry,
                grids=_GRIDS),
    FeatureType('external_field', 'External magnetic field', 'domain_condition', 'domain', max_entities=1,
                params=(Param('B_x', 'float', 0.0, label='Applied flux density x', unit='T',
                              help='Component of the uniform applied flux density.',
                              tip='Strength of the applied field along x.'),
                        Param('B_y', 'float', 0.0, label='Applied flux density y', unit='T',
                              help='Component of the uniform applied flux density.',
                              tip='Strength of the applied field along y.'),
                        Param('B_z', 'float', 1e-4, label='Applied flux density z', unit='T',
                              help='Component of the uniform applied flux density.',
                              tip='Strength of the applied field along z.\n\nThe Earth field is about 0.00005.')),
                summary='Applies a uniform magnetic field, held at the domain faces, around the objects inside.',
                description=_EXTERNAL_FIELD_DESCRIPTION, apply=_apply_external_field,
                validate=_validate_external_field, grids=_GRIDS),
    FeatureType('ideal_iron', 'Ideal iron (fixed magnetic potential)', 'domain_condition', 'domain',
                params=(Param('potential', 'float', 0.0, label='Magnetic scalar potential', unit='A',
                              help='Magnetomotive force against phi_m = 0; 0 for a single iron region.',
                              tip='Magnetic potential the selected domains are held at; the difference between two '
                                  'such regions drives the flux between them.'),),
                summary='Treats the selected domains as ideal iron: no field inside, flux enters and leaves at right '
                        'angles.',
                description=_IDEAL_IRON_DESCRIPTION, apply=_apply_ideal_iron, grids=_GRIDS),
    FeatureType('coil', 'Coil', 'domain_condition', 'domain', result_kind='table',
                params=(Param('axis', 'choice', 'z', label='Coil axis', choices=('x', 'y', 'z'),
                              help='Axis the winding circles.',
                              tip='Direction of the coil axis: the winding goes around it.'),
                        Param('current', 'float', 1.0, label='Current', unit='A', follows_parameters=True,
                              help='Per turn, > 0 counter-clockwise seen from +axis (B along +axis inside); a reused '
                                   'sweep build (reuse_build) follows it.',
                              tip='Current in each turn of the coil; the sign sets the direction.'),
                        Param('turns', 'int', 1, label='Turns', unit='1', min=1,
                              help='Spread over the winding.',
                              tip='Number of wire turns in the winding.'),
                        *coil_path_params()),
                summary='A winding of many thin turns around an axis: drives the current through the selected ring '
                        'and reports its flux linkage and inductance.',
                description=_COIL_DESCRIPTION, apply=_apply_coil, result=magnetostatics_coil_result,
                memory_estimate=_coil_memory,
                validate=_validate_coil_path, grids=_GRIDS),
    FeatureType('thin_layer', 'Thin magnetic layer', 'boundary_condition', 'boundary', allow_outer_faces=False,
                params=(Param('thickness', 'float', 1e-4, label='Layer thickness', unit='m', min=0.0,
                              min_exclusive=True,
                              help='Sheet thickness d, small against its radius of curvature.',
                              tip='Thickness of the sheet; it is not meshed.'),
                        Param('relative_permeability', 'float', 1000.0, label='Relative permeability', unit='1',
                              min=0.0, min_exclusive=True,
                              help='mu_r of the sheet; the sheet matters where mu_r d is large against the size.',
                              tip='Relative permeability of the sheet material, e.g. mu-metal about 20000.')),
                summary='A magnetic foil or shield too thin to mesh on the surfaces of the selected objects: guides '
                        'the flux along it.',
                description=_THIN_LAYER_DESCRIPTION, apply=_apply_thin_layer, grids=(TETRAHEDRON_MESH,)),
    FeatureType('probe', 'Magnetic probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'B_abs', label='Quantity', choices=MAGNETIC_3D_PROBE_COMPONENTS,
                              choice_labels=tuple((name, MAGNETIC_3D_FIELD_INFOS[name].label)
                                                  for name in MAGNETIC_3D_PROBE_COMPONENTS),
                              help='Field sampled at the point.',
                              tip='Quantity recorded at the point.'),),
                result_kind='timeseries',
                summary='Records the magnetic flux density magnitude or the scalar potential at a point after every '
                        'solve.',
                description=_PROBE_DESCRIPTION, apply=_apply_probe, result=_probe_result,
                validate=validate_points_inside, grids=_GRIDS),
    INFINITE_ELEMENTS_3D,
    BEM_EXTERIOR_3D,
    inductance_matrix_feature((TETRAHEDRON_MESH,)),   # MagneticFEMPhysics3D.inductance_matrix
    periodic_feature_type(three_d=True),
    MAGNETOSTATICS_3D_FORCE_FEATURE,
)

_FIELD_INFOS = tuple(MAGNETIC_3D_FIELD_INFOS.values())


MAGNETOSTATICS_3D = PhysicsType(
    name=MAGNETOSTATICS_3D_TYPE_NAME,
    label='Magnetostatics (3D)',
    default_instance_name='magnetic',
    family='',
    group='electrical',
    dimensions=(3,),
    description=_PHYSICS_DESCRIPTION,
    summary=_PHYSICS_SUMMARY,
    settings=_SETTINGS,   # the 2D Param objects (decision 10) but 'newton'
    features=_FEATURES,
    grids=_GRIDS,   # tetrahedra: MagneticFEMPhysics3D (solver_fem3d.py)
    material_properties=_MATERIAL_PROPERTIES,
    material_schema=dict(MAGNETIC_3D_SCHEMA),
    optional_material_schema=dict(OPTIONAL_MAGNETIC_3D_SCHEMA),
    state_fields=_FIELD_INFOS,
    output_fields=_FIELD_INFOS,
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY),
    default_study={'type': STATIONARY_STUDY},
    uses_dispersion=False,
    solver_roles={'linear': CG_DIFFUSION_LINEAR_ROLE},
    create=_create,
    validate=_validate_magnetostatics_3d,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    build_time_estimate=exterior_build_time,
    scalar_outputs=with_force_scalars(_scalar_outputs_3d, 3),
    scalar_outputs_help=_SCALARS_HELP + force_scalars_help(3),
    backends=('gpu', 'cpu'),   # MagneticPhysics3D on the Domain's xp; DiffusionSystem 3D runs on both (FEM: host)
    mesh_periodic_axes=periodic_mesh_axes,
)


def _selftest_cases():
    """The 3D (tensor and tetrahedra) magnetostatics SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_3d import SELFTEST_CASES_3D
    from .selftests_body_force import BODY_FORCE_3D_SELFTEST_CASES
    from .selftests_coils3d import COILS_3D_SELFTEST_CASES
    from .selftests_fem3d import FEM_3D_SELFTEST_CASES
    from .selftests_infinite import INFINITE_3D_CASES
    from .selftests_magnet_materials import MAGNETOSTATICS_3D_MAGNET_CASES
    from .selftests_thin_layers import THIN_LAYER_3D_CASES
    return (*SELFTEST_CASES_3D, *FEM_3D_SELFTEST_CASES, *INFINITE_3D_CASES, *THIN_LAYER_3D_CASES,
            *COILS_3D_SELFTEST_CASES, *BODY_FORCE_3D_SELFTEST_CASES, *MAGNETOSTATICS_3D_MAGNET_CASES)


def register(registry):
    """The magnetostatics_3d type, the 'needle_3d' template, then the 3D (tensor and tetrahedra) selftest loader."""
    registry.register_physics(MAGNETOSTATICS_3D)
    registry.register_template(
        'needle_3d', NEEDLE_3D_LABEL, NEEDLE_3D_DESCRIPTION, needle_3d_spec,
        summary='A thin, highly permeable needle in a uniform magnetic field concentrates the flux at its tip, in 3D; '
                'the gain below the tip is compared with the estimate for a long thin ellipsoid. Steady.')
    registry.register_selftests(_selftest_cases)
