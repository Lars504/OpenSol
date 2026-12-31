"""Model-layer definition of the 'magnetostatics' physics type (settings, features, material vocabulary, validation,
memory estimate, scalars) plus its templates and selftests; registered through definition.py. Its face / held-region
features, material Params and validate_magnetic_common are shared with definition_ac. On a 'triangles' mesh the
create builds MagneticFEMPhysics (stage 5, solver_fem.py). Imports no cupy at module level."""
from dataclasses import replace

from ...core.constants import TENSOR_MESH, TRIANGLE_MESH
from ...core.memory_estimate import (BOOL_BYTES, FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate, combine,
                                     diffusion_system_estimate, solver_item, window_cell_count)
from ...core.mirror import feature_mirror_faces, mirror_faces
from ...core.solve_method import HeldObject, MethodStep
from ...core import time_estimate as te
from ...core.time_estimate import HeldValues, diffusion_probe_count, diffusion_time_estimate
from ...fem.diffusion import (DiffusionWords, cudss_back_end, cudss_diffusion_estimate, diffusion_solve_method,
                              fem_diffusion_estimate, fem_time_system, lagrange_entries_per_dof, pcg_linear_solver)
from ...fem.magnetostatics import PLANAR_DEGREES
from ...fem.quadrature import triangle_rule
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, CG_DIFFUSION_LINEAR_ROLE, DISCRETIZATION_PARAM,
                                         DISCRETIZATION_SETTING, axisymmetric_issues, cg_solver_issues, element_order,
                                         enabled_feature_entities, evaluates_to, face_conflicts, geometry_param,
                                         held_object_conflicts,
                                         is_axisymmetric, linear_solver_direct, linear_solver_mixed,
                                         linear_solver_multigrid, linear_solver_precision, make_point_probe,
                                         mirror_feature_issues, on_triangles, own_mirror_face_conflicts,
                                         reports_model_checks, selected_material_data,
                                         single_precision_contrast_issues, validate_points_inside)
from ...model.geometry import expand_entities
from ...model.definition_force import force_scalars_help, with_force_scalars
from ...model.definition_periodic import closed_axes
from ...model.schema import (STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType,
                             feature_path, resolve_values)
from .definition_curie import CURIE_PARAMS, curie_issues
from .definition_homogenization import inductance_matrix_feature
from .definition_magnets import MAGNET_PARAMS, library_curve_note, magnet_material_issues, magnet_refusal_issues
from .materials import (BH_CURVE_PROPERTY, MAGNETIC_PROPERTY_ARRAYS, MAGNETIC_SCHEMA, OPTIONAL_MAGNETIC_SCHEMA,
                        REMANENCE_ARRAYS, SATURATION_ARRAY, USE_LIBRARY_CURVE_PROPERTY)
from .body_force import MAGNETOSTATICS_FORCE_FEATURE
from .bem_exterior import BEM_EXTERIOR_2D, exterior_build_time, exterior_solve_text
from .infinite_elements import INFINITE_ELEMENTS_2D
from .periodic import (PERIODIC_FEATURE, apply_periodic_conditions, periodic_faces, periodic_feature_type,
                       periodic_mesh_axes)
from .renderer import MAGNETIC_FIELD_INFOS
from .saturation import (ANDERSON_DEPTH, NONLINEAR_METHODS, TENSOR_NONLINEAR_METHODS, TRIANGLE_NONLINEAR_METHODS,
                         bh_curve)
from .selftests import FLUX_CONCENTRATOR_DESCRIPTION, FLUX_CONCENTRATOR_LABEL, flux_concentrator_needle_spec
from .selftests_fem import IRON_C_CORE_DESCRIPTION, IRON_C_CORE_LABEL, iron_c_core_spec

MAGNETOSTATICS_TYPE_NAME = 'magnetostatics'   # = selftests.MAGNETOSTATICS_TYPE_NAME (selftests never import this)
_OUTER_FACES = ('x_lo', 'x_hi', 'y_lo', 'y_hi')
_FACE_FEATURES = frozenset({'magnetic_insulation', 'symmetry'})
_ANCHOR_FEATURES = frozenset({'external_field', 'fixed_potential'})
BOTH_2D_GRIDS = (TENSOR_MESH, TRIANGLE_MESH)   # FeatureType.grids of the features MagneticFEMPhysics applies too


# ---- settings ----
A_TYPE_GEOMETRY_PARAM = geometry_param(
    'A_z of currents along z, totals per m of depth (J/m, Wb/m, H/m)',
    'currents J_phi circle the axis; solved for psi = r A_phi with coefficients nu / r (2 pi psi = the flux through '
    'the circle of radius r), field A reports A_phi, totals are whole rings (J, Wb, H)',
    'currents flow out of the drawing and results are per metre of depth.',
    'Currents circle the axis.',
    axis_text='psi = 0, exact half-cell axis conductance; a face feature on x_lo is a validation error')
_SATURATION_TEXT = 'materials with saturation_polarization > 0 or a bh_curve'
SATURATION_SETTINGS = (   # loop of saturating materials (core.damped_iteration)
    Param('nonlinear_tolerance', 'float', 1e-6, label='Saturation iteration tolerance', unit='1', min=0.0,
          min_exclusive=True,
          help=f'Saturation loop stop ({_SATURATION_TEXT}; ignored without one). Tensor mesh: converged when a '
               'proposal changes ln of the secant reluctivity nu = H / B of every cell by <= this value; keep it above '
               'the CG accuracy (one warm-started CG solve per iteration); at single precision a loop that stops '
               'improving ends unconverged after 20 iterations (iron B off by up to percents). Triangle mesh '
               '(Newton): converged when the step changes A by <= this fraction of max |A| and the largest free '
               'residual is <= this fraction of the largest load or internal force.',
          tip='How accurately the saturation of magnetic materials is converged, as a relative change.\n\nKeep '
              '1e-6. Only used when a material has a saturation polarisation or a B-H curve.'),
    Param('nonlinear_max_iterations', 'int', 100, label='Saturation iteration limit', min=1,
          help='Per solve (tensor: fixed-point proposals, triangles: Newton steps); an unconverged loop keeps its last '
               'iterate and logs a warning. Ignored without a saturating material.',
          tip='Largest number of saturation iterations; each one is a full solve.\n\n'
              'A loop that reaches the limit keeps its unfinished result and logs a warning.'),
    Param('nonlinear_method', 'choice', 'auto', label='Saturation iteration method', choices=NONLINEAR_METHODS,
          choice_labels=(('auto', 'Automatic'), ('anderson', 'Accelerated fixed point (Anderson)'),
                         ('picard', 'Damped fixed point (Picard)'), ('newton', 'Newton (triangle mesh)')),
          help=f"Solver of {_SATURATION_TEXT}. 'auto': 'anderson' on a tensor mesh, 'newton' on triangles; 'newton' "
               "on tensor and 'anderson' / 'picard' on triangles are validation errors. Tensor mesh, fixed point on "
               f"ln nu: 'anderson' mixes the last {ANDERSON_DEPTH} iterates (fixed relaxation), converging also where "
               "plain Picard oscillates (currents imposing H on iron past the knee); 'picard' damps with automatic "
               "halving. Triangles: 'newton' minimises the convex magnetic energy (exact tangent, energy line search), "
               'globally convergent, quadratic near the solution (bh_curve tables: superlinear); one factorisation '
               'per step.',
          tip="How the saturation iteration is driven.\n\nKeep Automatic: Newton's method on triangles, otherwise "
              'repeated solves sped up by Anderson acceleration.'),
    Param('nonlinear_relaxation', 'float', 0.5, label='Saturation iteration damping', unit='1', min=1.0 / 64.0,
          max=1.0,
          help="Fraction of each proposed change of ln nu applied (tensor mesh only). 'picard': halves automatically "
               '(down to 1/64) while the change grows, recovering up to this value; no damping is needed where the '
               'flux is imposed (air gap, applied field), but where the current imposes H on iron past the knee it '
               "needs < 2 / (1 + d ln nu / d ln B) (about 0.5 at B ~ 0.7 J_s; 0.2 deep in saturation). 'anderson': "
               'the fixed mixing factor (0.5 - 1).',
          tip='Fraction of each correction that is applied, between 0 and 1.\n\nKeep 0.5; lower it if the '
              'iteration does not settle. Not used on a triangle mesh.'),
)
_METHOD_LABELS = dict(next(param for param in SATURATION_SETTINGS if param.name == 'nonlinear_method').choice_labels)
_SETTINGS = (
    A_TYPE_GEOMETRY_PARAM,
    DISCRETIZATION_PARAM,
    *SATURATION_SETTINGS,
)


# ---- material vocabulary ----
def magnetic_property(name, label, unit, help_text, tip, positive=False, arrays=MAGNETIC_PROPERTY_ARRAYS):
    """Magnetic material property Param (default None: unset properties are never written); arrays = the property ->
    MaterialGrid arrays map (2D, or magnetostatics_3d's)."""
    return Param(name, 'float', None, label=label, unit=unit, min=0.0 if positive else None,
                 min_exclusive=positive, help=help_text, tip=tip, optional=True, field_dependent=True,
                 state_dependent=True, expands_to=arrays[name])


_MU_DC_HELP = (
    'Sets mu_dc_xx and mu_dc_yy (component entries override it); unset = 1 (vacuum). NOT the optical mu_r of the '
    'wave physics. Typical: air, copper, aluminium 1; ferrite 1e3 - 1e4; electrical steel 4e3; Metglas 1e4 - 1e5; '
    'mu-metal 5e4. A large contrast is exact but slows Jacobi-PCG: tighten the tolerance (1e-10). With '
    'saturation_polarization: the initial permeability of the B-H curve.')
MU_DC_TIP = ('How strongly the material concentrates magnetic flux; empty means vacuum, 1.\n\n'
             'Typical: air and copper 1, ferrite 1000 to 10000, Metglas up to 100000.')
_MU_COMPONENT_TIP = ("Static relative permeability along {axis} of a material that magnetises differently along x and "
                     "y. Replaces 'Static relative permeability' for this direction.")
_REMANENCE_HELP = (
    'Remanent flux density B_r along {axis} of a permanent magnet: H = (B - B_r) / (mu0 mu_dc), entered as face '
    'sources at the magnet boundary (exact for a uniformly magnetised region). Typical: NdFeB 1.2 - 1.4 T with mu_dc '
    '1.05, SmCo 1.0 T, ferrite 0.4 T with mu_dc 1.1. Unset = 0.{extra}')
_SATURATION_HELP = (
    'Saturation polarisation J_s of an anhysteretic B-H curve (magnetostatics; magnetic_fields_transient has its '
    'own help): Frohlich-Kennelly B = mu0 H + '
    'J_s a H / (1 + a H), a = mu0 (mu_dc - 1) / J_s (initial permeability mu_dc, B -> mu0 H + J_s), no hysteresis. '
    'Tensor mesh: per axis with mu_dc_xx / mu_dc_yy at the cell-centre |B|, a fixed point on ln of the secant '
    'reluctivity nu = H(|B|) / |B| (settings nonlinear_*); energy and coil inductances are then secant values. '
    'Triangle mesh: isotropic (mu_dc_xx must equal mu_dc_yy: validation error), H = nu(|B|) B per quadrature point, '
    'Newton. Unset = linear; mu_dc <= 1 stays linear. Not with a remanence in the same material (validation error); '
    'magnetic_fields_ac / _ac_3d read it only with their setting ac_nonlinearity. Typical: iron 2.15, electrical '
    'steel 2.0, Metglas 0.6 - 1.6, Mn-Zn ferrite 0.4 - 0.5, NiFe (mu-metal) 0.8.')
_BH_CURVE_HELP = (
    'Tabulated anhysteretic B-H curve (magnetostatics types; magnetic_fields_ac / _ac_3d with ac_nonlinearity): H, '
    'B > 0 except an optional first row [0, 0] (the curve starts at the origin), e.g. [[100, 0.5], [300, 1.0], '
    '[1000, 1.4], [5000, 1.7]]. H(B) is linear between rows; beyond the last row B = B_n + mu0 (H - H_n), so end the table well into saturation. Isotropic secant '
    'reluctivity nu = |H| / B(|H|) (the mu_dc entries are ignored there), solved like saturation_polarization '
    "(settings nonlinear_*; first iterate the first segment's slope); tensor mesh: energy and inductances are secant "
    'values; triangle mesh: Newton with the segment slope as tangent, exact energy. Not with saturation_polarization '
    'or a remanence in the same material (validation error). A constant table per '
    'material (entries may be parameter expressions; no x, y or field dependence). A library material with a B-H '
    f'table fills it when left unset (a set value replaces the library curve; {USE_LIBRARY_CURVE_PROPERTY} = false '
    'drops it: the material is then linear at mu_dc or follows another law).')
BH_CURVE_PARAM = Param(BH_CURVE_PROPERTY, 'table', None, label='B-H curve', min=0.0, optional=True, increasing=True,
                       columns=(('H', 'A/m'), ('B', 'T')), help=_BH_CURVE_HELP,
                       tip='Measured magnetisation curve of a soft magnetic material: one pair of field strength H and '
                           'flux density B per line, both increasing.\n\nThe curve starts at zero; above the last pair '
                           'the material is treated as fully saturated. Replaces the static relative permeability.\n\n'
                           'Empty: the library curve, if the library material has one.')
# A merge directive, not a value: read by materials.effective_material_data, never written to an array (a 'bool'
# material property carries no expands_to) and never present in merged properties.
USE_LIBRARY_CURVE = Param(
    USE_LIBRARY_CURVE_PROPERTY, 'bool', True, label='Use the library B-H curve', optional=True,
    help=f"Whether this material takes the B-H table of its library entry as its {BH_CURVE_PROPERTY} (unset = true). "
         'false drops the library curve in this model: the material is linear at mu_dc (the library initial '
         'permeability unless set) or follows the law you give it (saturation_polarization, ja_ms, a remanence or '
         f'magnet law, your own {BH_CURVE_PROPERTY}, which replaces the library curve anyway). No effect without a '
         'library B-H table (validation warning). Every magnetic type that reads the curve declares it.',
    tip='Unchecked: ignore the measured B-H curve of the library material, so the material is linear (or follows '
        'the saturation or hysteresis values you set).\n\nOnly matters for library materials with a B-H curve.')
MAGNETOSTATICS_MATERIAL_PROPERTIES = (
    magnetic_property('mu_dc', 'Static relative permeability', '1', _MU_DC_HELP, MU_DC_TIP, positive=True),
    magnetic_property('mu_dc_xx', 'Static relative permeability along x', '1',
                      'Overrides mu_dc along x (axisymmetric: r).',
                      _MU_COMPONENT_TIP.format(axis='x'), positive=True),
    magnetic_property('mu_dc_yy', 'Static relative permeability along y', '1',
                      'Overrides mu_dc along y (axisymmetric: z).',
                      _MU_COMPONENT_TIP.format(axis='y'), positive=True),
    magnetic_property('remanence_x', 'Remanence along x', 'T',
                      _REMANENCE_HELP.format(axis='x', extra=' Axisymmetric on a tensor mesh: validation error '
                                                             '(magnetise along z with remanence_y); triangles allow '
                                                             'it.'),
                      'Built-in magnetisation of a permanent magnet along x, as a flux density.\n\n'
                      'Typical: neodymium magnets about 1.3. Not available in axisymmetric models.'),
    magnetic_property('remanence_y', 'Remanence along y', 'T',
                      _REMANENCE_HELP.format(axis='y (axisymmetric: along the axis z)', extra=''),
                      'Built-in magnetisation of a permanent magnet along y (along the axis in axisymmetric models), '
                      'as a flux density.\n\nTypical: neodymium magnets about 1.3.'),
    magnetic_property(SATURATION_ARRAY, 'Saturation polarisation', 'T', _SATURATION_HELP,
                      'Flux density the magnetisation of the material approaches in strong fields; empty means a '
                      'linear material.\n\nTypical: iron 2.1, electrical steel 2.0, Metglas 0.6 to 1.6, ferrite 0.4.',
                      positive=True),
    BH_CURVE_PARAM,
    USE_LIBRARY_CURVE,
    *MAGNET_PARAMS,   # the nonlinear magnet law (definition_magnets; triangles only)
    *CURIE_PARAMS,    # the Curie law (definition_curie; with the heat_magnetic_curie coupling)
)


# ---- feature texts ----
_INSULATION_DESCRIPTION = (
    'A = 0 on the selected outer faces (the default of every face no feature sets): no normal flux, field lines run '
    'along the face. The mirror of an ODD current distribution (J_z changes sign across the plane, e.g. midway between '
    'a conductor and its return) or a distant boundary, but never a model mirror plane itself (double totals by hand '
    'for the odd half model; on another physics\' mirror plane the magnetic fields unfold odd). Axisymmetric: psi = '
    '0, so no net flux crosses an x_hi face (the return flux lies inside it); x_lo (the axis) is a validation error. '
    'Anchors the solve. Beside a bem_exterior the face is an infinite plane, beyond which the odd '
    'image of the drawing lies.')
_SYMMETRY_DESCRIPTION = (
    'dA/dn = 0 (Neumann) on the selected outer faces, which become model mirror planes: no tangential flux, field '
    'lines cross at right angles; the mirror of an EVEN current distribution (J_z equal on both sides, e.g. the '
    'midplane z = 0 of a solenoid). Fields unfold across the face (A, J and B normal to it even, B along it odd; '
    'Results.field(unfold=True)), derived values reaching it add the signed image (even fields integrate x 2, odd '
    'ones to 0; max / min include the image), the totals count the image (energy, eddy_loss, magnetic_loss x 2 per mirror plane; a coil or conductor reaching the '
    'face joins its image: see coil), so no longer the plain face of a half model next to ideal iron. Both y faces '
    '(a 1D slice) count x 4. An external_field beside it must be normal to it (see external_field). Errors: another '
    'magnetic face feature on the face, another physics with mirror bc settings not mirroring the face, non-Cartesian '
    'domains, parity sectors. Does not anchor: with '
    'symmetry on all four faces add an external_field or fixed_potential. Axisymmetric: refused on x_lo (the axis) '
    'and x_hi (the cylinder r = r_max has no mirror image: beside a bem_exterior that face is always open). Beside a '
    'bem_exterior '
    'the outside is imaged too, and A counts from infinity without another anchor.')
_EXTERNAL_FIELD_DESCRIPTION = (
    "Uniform applied flux density (B_x, B_y), selection 'all' only, one per physics: the outermost window cells are "
    'held at the external potential (planar A = B_x y - B_y x; axisymmetric psi = B_y r^2 / 2; both exact for a '
    'uniform field on any cell widths). Keep objects several object sizes from '
    'the edges (the ring holds the undisturbed field). The ring cells leave the solve: B and H read 0 there and '
    'outer-face features do nothing. Triangle mesh: A held on the window-edge nodes, no ring (the whole window is '
    'free). Anchors the solve. Typical: the Earth field ~5e-5 T, a Helmholtz coil 1e-4 - 1e-2 T. Model mirror planes '
    'keep their own face condition (no ring there) and the field must fit each: normal to a symmetry plane (dA/dn = '
    '0: only the component along the plane normal), along a plane where A is odd (magnetic insulation on another '
    "physics' mirror plane: normal component 0); A = B_x (y - c_y) - B_y (x - c_x) with the reference point c on "
    'every odd plane (else the window corner), so a half or quarter model in a uniform field is the full model cut; '
    'two odd planes on one axis with a field along them are an error (a uniform field cannot vanish on both). A 1D '
    'slice (symmetry on both y faces) takes B_y only. With an infinite_elements layer (triangles) the field is '
    'applied at infinity instead (no held edge; see that feature), as with a bem_exterior.')
_FIXED_POTENTIAL_DESCRIPTION = (
    'Holds the vector potential on the selected cells for the whole run (they leave the solve; B and H read 0 there). '
    'One held value excludes all flux (a perfect diamagnet or superconductor); regions held at A_1 and A_2 carry the '
    'flux (A_1 - A_2) per m of depth between them (planar). Triangle mesh: held on the element nodes (axisymmetric as '
    'psi / r). Anchors the solve. With a bem_exterior the held value sets the level of A (else counted from infinity; '
    'planar magnetic_fields_ac: from return_distance, always).')
_CURRENT_SOURCE_DESCRIPTION = (
    'Applied current density on the selected cells, added to field J_applied (sources and coils add; the coupled slot '
    'current_density, field J_coupled, is separate): planar J_z (> 0 along +z: B circles counter-clockwise), '
    'axisymmetric J_phi (> 0 counter-clockwise seen from +z: B_z > 0 inside).')
_COIL_DESCRIPTION = (
    'Stranded coil: J = turns current / area uniform over the selected cells (area = their cross-section; no skin or '
    'proximity effects: use the solid conductors of magnetic_fields_ac). A planar coil without a return is a net '
    'current per m of depth returning through the insulation faces (with a bem_exterior at infinity: flux linkage and '
    'inductance then count the flux out to 1 m distance): model a go / return pair as two coils with '
    "opposite currents. Result 'table': one row [feature, current, turns, flux_linkage, inductance] of the latest "
    'solve (plus mirror_factor; also scalars <feature>_flux_linkage / _inductance): flux_linkage = mirror_factor * '
    'turns / area * integral of A over the coil (axisymmetric 2 pi psi: the flux through each turn), Wb/m planar or '
    'Wb; inductance = flux_linkage / current, H/m or H (nan at zero current). Series coils at +I / -I: their '
    "inductances add to the loop inductance 2 W / I^2 (W the energy scalar); with several currents a coil's value "
    'includes the mutual flux. A coil whose cells reach a mirror plane of the model joins its image in series '
    "(mirror_factor 2 per plane reached; turns and current stay the drawn cross-section's); a coil off the planes has "
    'image coils of its own, not included.')
_THIN_GAP_DESCRIPTION = (
    'Triangle mesh only. A thin air gap or low-permeability layer of the given thickness d and relative_permeability '
    'mu_r on the selected line objects (they must lie inside the window, across the flux path), without meshing it: '
    'the normal flux density B_n crosses it unchanged while the tangential H jumps by B_n d / (mu0 mu_r), adding the '
    'reluctance d / (mu0 mu_r) per area crossed and its energy B_n^2 d / (2 mu0 mu_r) (joins the energy scalar). The '
    "material drawn around the line is not reduced by d (keep d small against the core). Mesh the line's edges like "
    'the rest of the flux path; a gap end inside iron leaves the fringing of the real gap ends out. '
    'magnetic_fields_ac: the same term with the complex nu; magnetic_fields_transient: the same constant term (its '
    'energy joins magnetic_energy; the periodic_steady_state study adds it to every harmonic); not on a thin_layer '
    'edge nor on the outline of an impedance_boundary conductor (a gap needs solved elements on both sides).')
_PROBE_DESCRIPTION = ('A (planar A_z, axisymmetric A_phi) [T m] of the cell containing the point, one sample per '
                      're-solve plus one at the end (stationary: per fixed-point iteration, all at t = 0); triangle '
                      'mesh: at the mesh node of the point, once per solve.')
_SLOT_DOCS = ('A/m^2', 'J_z (axisymmetric J_phi; field J_coupled), added to the current_source and coil features '
                       '(field J_applied); each transfer replaces it.')
_SCALARS_HELP = (
    'Totals of the model unfolded over its mirror planes (a symmetry face: x 2 per plane; coils reaching a plane join '
    'their image). energy: field energy of the free cells, (1/2) A^T K A = integral of B^2 / (2 mu0 mu_dc) (J/m '
    'planar, J axisymmetric; with remanence the energy of B alone, not the co-energy; held cells and the '
    'external-field ring excluded, held-free faces count their free half cell; saturating: the secant value at the '
    'converged nu, W = I Lambda / 2, not the integral of w_mag, which is int H dB there; triangle mesh: the integral '
    'of H dB over the elements outside fixed_potential regions; with a bem_exterior plus the energy outside the '
    'window: of the scattered field with an external_field, planar out to 1 m distance with a net current); '
    '<coil>_flux_linkage (Wb/m, Wb) and <coil>_inductance (H/m, H) of every enabled coil, as its table result.')
_PHYSICS_DESCRIPTION = (
    '2D magnetostatics, finite volumes (Jacobi-PCG): -div(nu grad A) = J, nu = 1 / (mu0 mu_dc); planar A_z of '
    'currents J_z (c_xx = nu_yy, c_yy = nu_xx: B_y = -dA/dx sees mu_yy), axisymmetric psi = r A_phi (setting '
    'geometry). B = curl A (planar B_x = dA/dy, B_y = -dA/dx; axisymmetric B_r = -(1/r) dpsi/dz, B_z = (1/r) dpsi/dr) '
    'and H = nu (B - B_r) from the face fluxes averaged to the cell centres; w_mag = (nu_xx B_x^2 + nu_yy B_y^2) / 2, '
    'in saturating cells / elements (every mesh kind) the curve energy int_0^B H dB (per-axis J_s curves weighted by '
    'B_x^2, B_y^2 / |B|^2). '
    'Outer faces default to magnetic insulation; open space beyond them: bem_exterior (triangle meshes, no air '
    'mesh) or infinite_elements. mu_dc may depend on x, y and state fields (a stationary study '
    'iterates); saturation_polarization or bh_curve materials follow an anhysteretic B-H curve (settings nonlinear_*; '
    'study summary nonlinear_iterations; an unconverged loop warns). A time-dependent study re-solves only when mu_dc, '
    'remanence, a source or a held value changed. Fields are edge-extended into an EM PML ring. Triangle mesh: '
    'elements (setting discretization) for planar A_z or axisymmetric A_phi itself (not psi): B = curl A at quadrature '
    'points, H = diag(nu) (B - B_r) (no xx / yy swap), saturating materials isotropic by Newton; state fields per '
    'element (A at the centroid, B / H / w_mag element means; plots average B, H to the nodes).')
_PHYSICS_SUMMARY = ('Static magnetic fields of coils, currents and permanent magnets in magnetic materials, planar or '
                    'rotationally symmetric. Gives the flux density, the field energy and coil inductances.')


# ---- feature apply / result callbacks (worker thread, GPU) ----
def potential_face_setter(kind):
    """Apply callback of a face feature: Dirichlet ('dirichlet', 0) or Neumann ('neumann') on the selected outer
    faces (2D A: insulation is Dirichlet, axisymmetric x_lo a validation error; 3D phi_m: symmetry is Dirichlet)."""
    def apply_faces(ctx, solver, feature_spec, values, selection):
        from ...core.fv_diffusion import BCSide   # lazy: keeps cupy out of this module's import
        for face in selection.outer_faces:
            solver.set_face_bc(face, BCSide(kind, value=0.0))
    return apply_faces


_apply_insulation, _apply_symmetry = potential_face_setter('dirichlet'), potential_face_setter('neumann')


def _apply_external_field(ctx, solver, feature_spec, values, selection):
    solver.set_external_field(values['B_x'], values['B_y'])
    return None


def _apply_fixed_potential(ctx, solver, feature_spec, values, selection):
    solver.add_fixed_potential(ctx.domain_mask(selection.entities), values['potential'])
    return None


def apply_current_source(ctx, solver, feature_spec, values, selection):
    """J added to J_applied on the selected cells; a parameter-only density follows a reused sweep build by the
    difference to the applied value (every mesh kind: the solvers are RerunSolvers)."""
    source_mask = ctx.domain_mask(selection.entities)
    density = values['density']
    solver.add_source(source_mask, ctx.eval_field(density, mask=source_mask))
    applied = [density]   # a parameter-only number when it follows a reused sweep build

    def set_density(value):
        if value != applied[0]:
            solver.add_source(source_mask, value - applied[0])
            applied[0] = value

    ctx.follow_parameters(feature_spec.params, values, ('density',), set_density, solver,
                          f"feature '{feature_spec.name}'")
    return None


def _apply_coil(ctx, solver, feature_spec, values, selection):
    """Stranded coil; its current follows a reused sweep build (set_coil_current, every mesh kind)."""
    coil = solver.add_coil(feature_spec.name, ctx.domain_mask(selection.entities), values['turns'], values['current'])
    ctx.follow_parameters(feature_spec.params, values, ('current',),
                          lambda current: solver.set_coil_current(coil, current), solver,
                          f"feature '{feature_spec.name}'")
    return coil


def _apply_thin_gap(ctx, solver, feature_spec, values, selection):
    """Triangle mesh: the gap term on the selected lines' mesh edges (MagneticFEMPhysics / MagneticACFEMPhysics)."""
    return solver.add_thin_gap(feature_spec.name, ctx.boundary_edges(selection.entities), values['thickness'],
                               values['relative_permeability'])


def magnetostatics_coil_result(session, solver, coil, feature_spec, options):
    """One table row [feature, current, turns, flux_linkage, inductance] of the latest solve (per m of depth on a
    planar 2D solver; whole values axisymmetric and in 3D, whose solvers have no axisymmetric attribute)."""
    result = solver.coil_results(coil)
    linkage_unit, inductance_unit = ('Wb', 'H') if getattr(solver, 'axisymmetric', True) else ('Wb/m', 'H/m')
    return {'kind': 'table', 'columns': ['feature', 'current', 'turns', 'flux_linkage', 'inductance'],
            'units': ['', 'A', '1', linkage_unit, inductance_unit],
            'rows': [[coil.name, result['current'], result['turns'], result['flux_linkage'], result['inductance']]],
            **result}


def _coil_memory(values, n_selected_cells, mesh):
    """The coil's window bool mask (kept for its flux linkage; triangles: a host bool per element)."""
    if mesh.kind == TRIANGLE_MESH:
        return MemoryEstimate.from_items(host_items=(('coil element mask (host bool)', BOOL_BYTES * mesh.n_elements),))
    return MemoryEstimate.from_items((('coil mask (bool window)', BOOL_BYTES * window_cell_count(mesh)),))


_apply_probe, _probe_result = make_point_probe('vector potential', 'T m')


# ---- validation (CPU only) ----
def _selection_entities(vctx, feature):
    try:
        return expand_entities(vctx.spec, feature.selection)
    except (ValueError, KeyError, TypeError):   # bad selection: reported by the selection checks
        return []


def validate_whole_window(vctx, physics_spec, feature_spec, values):
    """Selection 'all' only (external_field of the 2D and 3D types)."""
    entities = _selection_entities(vctx, feature_spec)
    if entities and entities != ['all']:
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      "external_field holds the outer ring of the whole window: select 'all' only")]
    return []


def _type_settings(vctx, physics_spec):
    """Settings Params of the physics' own type (magnetostatics or magnetic_fields_ac share the face / domain
    features)."""
    return vctx.registry.physics_type(physics_spec.type).settings


def external_field_mirror_issues(vctx, physics_spec, feature_spec, values, potential, axes='xy'):
    """Errors of an external_field beside the model mirror planes (every magnetic type; mirror_fields): the applied
    field (B_<axis> values of `axes`) must be normal to a plane where B crosses it and along a plane where it runs along
    it (the plane's sign is this physics' own: core.mirror.mirror_faces(spec, physics)), and no two odd planes on one
    axis may enclose a potential that changes between them. Non-numeric values (reported elsewhere) are skipped."""
    from .mirror_fields import external_field_mirror_problems   # numpy-only module
    faces = mirror_faces(vctx.spec, physics_spec.name)
    field = [values.get(f'B_{axis}', 0.0) for axis in axes]
    if not faces or not all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in field):
        return []
    path = feature_path(physics_spec, feature_spec)
    return [Issue('error', path, f'{problem}. Turn the applied field to fit the plane, or model the full window')
            for problem in external_field_mirror_problems(faces, [float(value) for value in field], potential)]


def _validate_external_field(vctx, physics_spec, feature_spec, values):
    """Selection 'all' only; axisymmetric: B_x = 0; the mirror-plane parity (external_field_mirror_issues)."""
    path = feature_path(physics_spec, feature_spec)
    issues = validate_whole_window(vctx, physics_spec, feature_spec, values)
    if (is_axisymmetric(vctx.values(_type_settings(vctx, physics_spec), physics_spec.settings))
            and values.get('B_x', 0.0) != 0.0):
        issues.append(Issue('error', path, 'an axisymmetric external field is axial only: set B_x (= B_r) to 0 and '
                                           'the axial field in B_y'))
    issues.extend(external_field_mirror_issues(vctx, physics_spec, feature_spec, values, 'vector_2d'))
    return issues


def _validate_symmetry(vctx, physics_spec, feature_spec, values):
    """symmetry: a model mirror plane (core.mirror.MIRROR_FEATURES): the shared mirror-feature rules
    (definition_helpers.mirror_feature_issues; the axisymmetric x_lo is also refused by the type's axis rule)."""
    return mirror_feature_issues(vctx, physics_spec, feature_spec, _type_settings(vctx, physics_spec),
                                 axis_rule=False)


_CHOOSE_PARITY = 'Set a magnetic_insulation or symmetry feature there to choose the image parity explicitly'


def mirror_plane_issues(vctx, physics_spec, face_feature_types, axisymmetric=False,
                        mirror_feature_types=frozenset({'symmetry'}), refused_face_types=frozenset(),
                        choose_text=_CHOOSE_PARITY):
    """Model mirror planes (core.mirror.mirror_faces) seen by a magnetic physics (2D and 3D): no other face feature on
    its own mirror-feature faces (mirror_feature_types; error), no refused_face_types feature (no mirror condition,
    e.g. an applied magnetic_field) on any other mirror plane (error), never another physics' mirror on the
    axisymmetric axis x_lo or the r_max cylinder x_hi (error), and a warning per mirror plane of another physics on a
    face no magnetic face feature sets (the default insulation then fixes the image parity; choose_text: the type's
    sentence on choosing it). An external_field beside the planes is the feature's own check
    (external_field_mirror_issues: its applied field must fit each plane's parity)."""
    path = ('physics', physics_spec.name)
    own_mirrors = feature_mirror_faces(vctx.spec, physics_spec)
    issues = own_mirror_face_conflicts(vctx, physics_spec, face_feature_types - mirror_feature_types, own_mirrors)
    faces = mirror_faces(vctx.spec)
    if not faces:
        return issues
    for feature, entities in enabled_feature_entities(vctx, physics_spec, refused_face_types):
        on_plane = [face for face in sorted(faces) if face in entities and face not in own_mirrors]
        if on_plane:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"{', '.join(on_plane)} {'is a' if len(on_plane) == 1 else 'are'} model mirror "
                                f"plane{'' if len(on_plane) == 1 else 's'}, but a {feature.type} feature is no mirror "
                                'condition (its applied field has no image of either parity): remove it from the '
                                'plane, or model the full window'))
    other_faces = [face for face in sorted(faces) if face not in own_mirrors]
    if axisymmetric and 'x_lo' in other_faces:
        issues.append(Issue('error', path, f"x_lo is the rotation axis (r = 0) of axisymmetric '{physics_spec.name}', "
                                           'but another physics makes it a model mirror plane: the ring weights '
                                           'already count the whole revolution, so its totals would double. Remove '
                                           'that mirror (an EM bc_x_lo or a symmetry feature on x_lo)'))
        other_faces.remove('x_lo')
    if axisymmetric and 'x_hi' in other_faces:
        issues.append(Issue('error', path, f"x_hi is the cylinder r = r_max of axisymmetric '{physics_spec.name}', but "
                                           'another physics makes it a model mirror plane: a body of revolution has '
                                           'no mirror image across it (the ring weights and the 1 / r of the psi form '
                                           'are not symmetric about it). Remove that mirror (an EM bc_x_hi or a '
                                           'symmetry feature on x_hi)'))
        other_faces.remove('x_hi')
    set_faces = {face for _, entities in enabled_feature_entities(vctx, physics_spec, face_feature_types)
                 for face in entities}
    unset = [face for face in other_faces if face not in set_faces]
    if unset:
        issues.append(Issue('warning', path, f"{', '.join(unset)} {'is a' if len(unset) == 1 else 'are'} model mirror "
                                             f"plane{'' if len(unset) == 1 else 's'} of another physics, where "
                                             f"'{physics_spec.name}' keeps its default magnetic insulation: its "
                                             'fields unfold as the image of that face kind and its totals count the '
                                             f'image. {choose_text}'))
    return issues


def _face_kinds(vctx, physics_spec):
    """Outer face -> feature type that sets it last (unset faces: magnetic_insulation, the default)."""
    kinds = dict.fromkeys(_OUTER_FACES, 'magnetic_insulation')
    for feature in physics_spec.features:
        if feature.enabled and feature.type in _FACE_FEATURES:
            for face in _selection_entities(vctx, feature):
                if face in kinds:
                    kinds[face] = feature.type
    for face in periodic_faces(vctx, physics_spec):   # tied to its image: no insulation default
        if face in kinds:
            kinds[face] = PERIODIC_FEATURE
    return kinds


def _remanence_x_materials(vctx):
    """Names of the selected spec materials (library merged) that may set a non-zero remanence_x."""
    return [material.name for material, properties, _ in selected_material_data(vctx.spec)
            if evaluates_to(properties.get('remanence_x'), vctx.parameters, lambda value: value != 0.0)]


def _axisymmetric_issues(vctx, physics_spec, path, type_text):
    """Shared (r, z) rules (a feature on x_lo, the axis with psi = 0, is an error; planar partners warn) plus, for
    magnetostatics, no radial remanence."""
    issues = axisymmetric_issues(vctx, physics_spec, path, type_text, axis_severity='error',
                                 axis_consequence='psi = r A_phi = 0 is fixed there; remove x_lo from the selection')
    if (physics_spec.type == MAGNETOSTATICS_TYPE_NAME and not on_triangles(vctx, physics_spec)   # FEM: B_r load
            and reports_model_checks(vctx, physics_spec, MAGNETOSTATICS_TYPE_NAME)):
        for material_name in _remanence_x_materials(vctx):
            issues.append(Issue('error', ('material', material_name),
                                f"material '{material_name}' sets remanence_x, which axisymmetric magnetostatics "
                                f"'{physics_spec.name}' does not support (radial magnetisation): magnetise along z "
                                '(remanence_y) or remove it'))
    return issues


def bh_curve_rows(raw_rows, parameters):
    """Resolved bh_curve rows [(H, B), ...], None when the value fails the table checks (reported at the material)."""
    try:
        return resolve_values((BH_CURVE_PARAM,), {BH_CURVE_PROPERTY: raw_rows}, parameters)[BH_CURVE_PROPERTY]
    except (ValueError, TypeError, ArithmeticError):
        return None


def curve_material_issues(material, properties, parameters, remanence_names, permeability_names):
    """One selected material's B-H curve issues (2D and 3D): a saturation (saturation_polarization or bh_curve) with
    a remanence of remanence_names, both saturations, a bh_curve the curve rules reject (errors); one of
    permeability_names the user set beside a bh_curve (warning: ignored; a library entry's own mu_dc beside its B-H
    table is the initial permeability of the linear types, so it is not reported)."""
    path = ('material', material.name)
    issues = []
    saturates = evaluates_to(properties.get(SATURATION_ARRAY), parameters, lambda value: value > 0.0)
    raw_rows = properties.get(BH_CURVE_PROPERTY)
    tabulated = raw_rows is not None
    if (saturates or tabulated) and any(evaluates_to(properties.get(name), parameters, lambda value: value != 0.0)
                                        for name in remanence_names):
        issues.append(Issue('error', path, f"material '{material.name}' sets "
                                           f"{BH_CURVE_PROPERTY if tabulated else SATURATION_ARRAY} and a "
                                           'remanence, which only the nonlinear magnet law combines: replace it by '
                                           'magnet_coercivity and magnet_saturation (triangle and tetrahedron meshes), '
                                           'or remove one'
                                           f'{library_curve_note(material, properties)}'))
    if not tabulated:
        return issues
    if saturates:
        issues.append(Issue('error', path, f"material '{material.name}' sets both {SATURATION_ARRAY} and "
                                           f'{BH_CURVE_PROPERTY}: give one B-H curve (remove one)'
                                           f'{library_curve_note(material, properties)}'))
    user_set = material.properties if isinstance(material.properties, dict) else {}
    set_names = [name for name in permeability_names if user_set.get(name) is not None]
    if set_names:
        issues.append(Issue('warning', path, f"material '{material.name}': {', '.join(set_names)} "
                                             f'{"is" if len(set_names) == 1 else "are"} ignored in its '
                                             f'cells, where {BH_CURVE_PROPERTY} sets the permeability'))
    rows = bh_curve_rows(raw_rows, parameters)
    if rows is not None:
        try:
            bh_curve(rows)
        except ValueError as exc:
            issues.append(Issue('error', path, f"property '{BH_CURVE_PROPERTY}': {exc}"))
    return issues


def _saturation_issues(vctx, physics_spec):
    """Once per model, per selected material: curve_material_issues, the magnet-law rules (a tensor mesh refuses
    magnet_coercivity)."""
    if not reports_model_checks(vctx, physics_spec, MAGNETOSTATICS_TYPE_NAME):
        return []
    issues = []
    data = selected_material_data(vctx.spec)
    for material, properties, _ in data:
        issues.extend(curve_material_issues(material, properties, vctx.parameters, REMANENCE_ARRAYS,
                                            ('mu_dc', 'mu_dc_xx', 'mu_dc_yy')))
        issues.extend(magnet_material_issues(material, properties, vctx.parameters, REMANENCE_ARRAYS,
                                             ('mu_dc_xx', 'mu_dc_yy')))
    if not on_triangles(vctx, physics_spec):
        issues.extend(magnet_refusal_issues([(material, properties) for material, properties, _ in data],
                                            vctx.parameters, 'magnetostatics on a tensor mesh',
                                            'the cell-centred solver has no stateful magnet'))
    return issues


def _validate_magnetostatics(vctx, physics_spec, settings_values):
    """validate_magnetic_common plus the saturation material rule, the mesh-kind rules of nonlinear_method and the
    single-precision mu contrast warning."""
    return (validate_magnetic_common(vctx, physics_spec, settings_values, 'magnetostatics')
            + _saturation_issues(vctx, physics_spec) + _mesh_kind_issues(vctx, physics_spec, settings_values)
            + single_precision_contrast_issues(vctx, physics_spec, ('physics', physics_spec.name),
                                               ('mu_dc', 'mu_dc_xx', 'mu_dc_yy'), 'mu_dc'))


def selected_material_properties(spec):
    """(material, properties) of the selected materials, library merged (failures are reported at the material)."""
    return [(material, properties) for material, properties, _ in selected_material_data(spec)]


def _saturating_materials(spec, parameters):
    """(material, properties) of the selected materials (library merged) with saturation_polarization > 0 or a
    bh_curve."""
    return [(material, properties) for material, properties in selected_material_properties(spec)
            if properties.get(BH_CURVE_PROPERTY) is not None
            or evaluates_to(properties.get(SATURATION_ARRAY), parameters, lambda value: value > 0.0)]


def nonlinear_method_misfit(settings_values, triangles):
    """The nonlinear_method set for the other mesh kind ('newton' runs on triangles only, 'anderson' / 'picard' on
    tensor meshes only), else None."""
    method = (settings_values or {}).get('nonlinear_method', 'auto')
    allowed = TRIANGLE_NONLINEAR_METHODS if triangles else TENSOR_NONLINEAR_METHODS
    return method if method != 'auto' and method not in allowed else None


def anisotropic_saturation(saturating, parameters):
    """Names of the saturating materials with saturation_polarization > 0 and mu_dc_xx != mu_dc_yy (the triangle-mesh
    curve is isotropic)."""
    names = []
    for material, properties in saturating:
        if not evaluates_to(properties.get(SATURATION_ARRAY), parameters, lambda value: value > 0.0):
            continue
        components = [properties.get(name, properties.get('mu_dc')) for name in ('mu_dc_xx', 'mu_dc_yy')]
        if components[0] != components[1]:
            names.append(material.name)
    return names


def _mesh_kind_issues(vctx, physics_spec, settings_values):
    """nonlinear_method per mesh kind (nonlinear_method_misfit); on triangles an isotropic mu_dc in every saturating
    material (once per model)."""
    triangles = on_triangles(vctx, physics_spec)
    allowed = TRIANGLE_NONLINEAR_METHODS if triangles else TENSOR_NONLINEAR_METHODS
    issues = []
    misfit = nonlinear_method_misfit(settings_values, triangles)
    if misfit is not None:
        issues.append(Issue('error', ('physics', physics_spec.name),
                            f"nonlinear_method '{misfit}' runs on {'tensor meshes' if triangles else 'triangle meshes'} "
                            f"only: use 'auto' or one of {', '.join(allowed)} on this "
                            f"{'triangle' if triangles else 'tensor'} mesh"))
    if not triangles or not reports_model_checks(vctx, physics_spec, MAGNETOSTATICS_TYPE_NAME):
        return issues
    for name in anisotropic_saturation(_saturating_materials(vctx.spec, vctx.parameters), vctx.parameters):
        issues.append(Issue('error', ('material', name),
                            f"material '{name}' sets {SATURATION_ARRAY} with mu_dc_xx != mu_dc_yy: on a triangle mesh "
                            'the saturating curve is isotropic (one energy of |B|); give one mu_dc'))
    return issues


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    """GUI text of the discretisation and saturation method on mesh_kind, plus what that method cannot run here (the
    _mesh_kind_issues rules; on tensor meshes Picard with a saturating material as a caution)."""
    triangles = mesh_kind == TRIANGLE_MESH
    order = 'quadratic' if element_order(settings_values) == 2 else 'linear'
    text = (f'Finite elements on triangles ({order} elements).' if triangles
            else 'Finite volumes on rectangular cells.')
    saturating = _saturating_materials(spec, parameters)
    method = (settings_values or {}).get('nonlinear_method', 'auto')
    if not saturating:
        text += ' No material saturates, so this is one linear solve and the saturation iteration settings are unused.'
    else:
        names = ', '.join(material.name for material, _ in saturating)
        iteration = ("Newton's method, each step checked to lower the magnetic energy" if triangles
                     else 'repeated solves with damped permeability updates (Picard)' if method == 'picard'
                     else 'repeated solves with accelerated permeability updates (Anderson)')
        text += f' Saturation of {names} is solved by {iteration}.'
    problems = []
    misfit = nonlinear_method_misfit(settings_values, triangles)
    if misfit is not None:
        problems.append(f"Saturation iteration method '{_METHOD_LABELS.get(misfit, misfit)}' runs only on "
                        f"{'rectangular cells' if triangles else 'triangle meshes'}: choose Automatic.")
    if triangles:
        problems.extend(f'Material {name} saturates with different permeabilities along x and y, but on triangles '
                        'the saturation curve is the same in every direction: give it one permeability.'
                        for name in anisotropic_saturation(saturating, parameters))
    elif saturating and method == 'picard':
        problems.append('The damped fixed point can oscillate where currents drive iron past the knee of its curve; '
                        'Automatic (Anderson) converges there.')
    return text, problems


def validate_magnetic_common(vctx, physics_spec, settings_values, type_text):
    """Anchor (planar: not every face symmetry without a held region), one external field, precision / CG limit (when
    the type has them), face / held-object conflicts, axisymmetric rules; shared with magnetic_fields_ac."""
    path = ('physics', physics_spec.name)
    issues = curie_issues(vctx, physics_spec)
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    n_external = sum(1 for feature in enabled if feature.type == 'external_field')
    if n_external > 1:
        issues.append(Issue('error', path, f'{n_external} external_field features: at most one per physics (each '
                                           'holds the same outer ring)'))
    axisymmetric = is_axisymmetric(settings_values)
    anchored = (axisymmetric or any(feature.type in _ANCHOR_FEATURES for feature in enabled)
                or 'magnetic_insulation' in _face_kinds(vctx, physics_spec).values()
                or 'antiperiodic' in periodic_faces(vctx, physics_spec).values())   # A = -A ties fix the constant
    if not anchored:
        issues.append(Issue('error', path, 'every outer face is a symmetry face and nothing holds the potential, so A '
                                           'is undetermined (singular system): keep magnetic insulation on one face, '
                                           'or add an external_field or fixed_potential'))
    issues.extend(cg_solver_issues(vctx, physics_spec, path))
    issues.extend(face_conflicts(vctx, physics_spec, _FACE_FEATURES, path))
    issues.extend(mirror_plane_issues(vctx, physics_spec, _FACE_FEATURES, axisymmetric))
    issues.extend(held_object_conflicts(vctx, physics_spec, frozenset({'fixed_potential'}),
                                        frozenset({'current_source', 'coil'}), path))
    if axisymmetric:
        issues.extend(_axisymmetric_issues(vctx, physics_spec, path, type_text))
    return issues


# ---- physics factory callbacks ----
def _create(ctx, physics_spec, values):
    """MagneticPhysics (tensor) or MagneticFEMPhysics (triangles, the discretization order) with the model mirror
    faces (core.mirror.mirror_faces, this physics' signs) plus one add_bh_curve per material region with a bh_curve
    (2D regions keep their masks until the build releases its caches)."""
    nonlinear = {'nonlinear_tolerance': values['nonlinear_tolerance'],
                 'nonlinear_max_iterations': values['nonlinear_max_iterations'],
                 'nonlinear_method': values['nonlinear_method']}
    linear_solver = ctx.solvers(physics_spec.name)['linear']
    if ctx.domain.grid_kind == TRIANGLE_MESH:
        from .solver_fem import MagneticFEMPhysics   # lazy: the solver imports cupy
        solver = MagneticFEMPhysics(ctx.domain, axisymmetric=is_axisymmetric(values),
                                    discretization=values[DISCRETIZATION_SETTING], linear_solver=linear_solver,
                                    **nonlinear)
    else:
        from .solver import MagneticPhysics   # lazy: the solver imports cupy
        solver = MagneticPhysics(ctx.domain, axisymmetric=is_axisymmetric(values), linear_solver=linear_solver,
                                 nonlinear_relaxation=values['nonlinear_relaxation'], **nonlinear)
    solver.set_mirror_faces(mirror_faces(ctx.spec, physics_spec.name))   # before the coils: their image factors
    if ctx.domain.grid_kind == TRIANGLE_MESH:   # periodic / sector ties and copy factor: before the coils too
        apply_periodic_conditions(ctx, physics_spec, solver)
    for region in ctx.material_regions:
        raw_rows = region.properties.get(BH_CURVE_PROPERTY)
        if raw_rows is not None:
            rows = resolve_values((BH_CURVE_PARAM,), {BH_CURVE_PROPERTY: raw_rows}, ctx.parameters)[BH_CURVE_PROPERTY]
            solver.add_bh_curve(region.mask, rows)
    return solver


_N_FIELDS = 9   # A, B_x, B_y, B_abs, H_x, H_y, w_mag, J_coupled, J_applied
# loop state (2), J_s, proposal (2), update (2), |B| and mu copies of one proposal; the state, J_s and the Anderson
# history are compact on the saturating cells (solver._nonlinear_flat): the window is their upper bound here
_SATURATION_WINDOW_ARRAYS = 9
# Anderson history per state component (2 per window cell): dX, dF (depth each), weighted (depth + 1), x, f previous
ANDERSON_STATE_ARRAYS = 3 * ANDERSON_DEPTH + 3
CURVE_PROPOSAL_ARRAYS = 4   # float64 window temporaries of one table proposal (|H|, B(|H|), its extension, nu)
# float64 temporaries of the saturating cells' curve energy (saturation.curve_energy_density: |B|, mu, shares, the J_s
# curve terms, a table's terms; compact: the window is their upper bound), one field update after the loop
CURVE_ENERGY_ARRAYS = 14


def bh_curve_material_count(spec):
    """Selected materials (library merged) setting a bh_curve: one window mask each in the build."""
    return sum(1 for _, properties in selected_material_properties(spec)
               if properties.get(BH_CURVE_PROPERTY) is not None)


def coil_count(physics_spec) -> int:
    """Enabled coil features of a magnetic physics spec."""
    return sum(1 for feature in physics_spec.features if feature.enabled and feature.type == 'coil')


def matrix_feature_count(physics_spec) -> int:
    """Enabled inductance_matrix features of a magnetic physics spec (each computes its matrix per result)."""
    return sum(1 for feature in physics_spec.features if feature.enabled and feature.type == 'inductance_matrix')


def _inductance_matrix_memory(values, n_selected_cells, mesh, context):
    """Host items of MagneticFEMPhysics.inductance_matrix while a result is computed: per coil the unit load and its
    response (float64 window dofs) and the density (float64 per element), the n x n matrix; saturating: the point
    state of the frozen operator's assembly (its factor replaces the Newton factor, already the physics' item)."""
    coils = coil_count(context.physics_spec)
    settings = context.physics_spec.settings if isinstance(context.physics_spec.settings, dict) else None
    order = element_order(settings)
    dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    elements = int(mesh.n_elements)
    items = [('inductance matrix: unit loads, responses and densities (float64, transient)',
              FLOAT64_BYTES * (coils * (2 * dofs + elements) + coils * coils))]
    if context.material_sets(SATURATION_ARRAY) or bh_curve_material_count(context.spec) > 0:
        points = triangle_rule(PLANAR_DEGREES[order] + int(is_axisymmetric(settings))).weights.size
        items.append(('inductance matrix: frozen operator point state (float64, transient)',
                      _FEM_POINT_STATE * points * FLOAT64_BYTES * elements))
    return MemoryEstimate.from_items(host_items=tuple(items))


def _memory_estimate(settings_values, mesh, context):
    """MagneticFields2D (float32 full grid) + the window DiffusionSystem (its flux post-processing phase: the field
    update and the loop's |B| read flux_at_centres; the in-place field update stays within it) + the assembled nu of
    the saturating cells (kept only while saturating, mu_dc as views: MagneticPhysics._coefficients) + one bool window
    mask per bh_curve material; run items: the remanence face terms and rhs when a material sets remanence, the
    saturation loop state, J_s, proposal temporaries and the Anderson history when one sets saturation_polarization or
    a bh_curve; transient: a multigrid setup inside the saturation loop (beside those run items); a cuDSS 'linear'
    factor (fem.diffusion.cudss_diffusion_estimate). Triangles: _triangle_memory_estimate."""
    if mesh.kind == TRIANGLE_MESH:
        return _triangle_memory_estimate(settings_values, mesh, context)
    window_cells = window_cell_count(mesh)
    precision = linear_solver_precision(context)
    value_bytes = FLOAT64_BYTES if precision == 'float64' else FLOAT32_BYTES
    remanence = any(context.material_sets(name) for name in REMANENCE_ARRAYS)
    n_curves = bh_curve_material_count(context.spec)
    saturation = context.material_sets(SATURATION_ARRAY) or n_curves > 0
    saturation_arrays = _SATURATION_WINDOW_ARRAYS + (
        2 * ANDERSON_STATE_ARRAYS if settings_values.get('nonlinear_method') in ('auto', 'anderson') else 0) + (
        CURVE_PROPOSAL_ARRAYS if n_curves else 0)
    kept_bytes = kept_preconditioner_bytes(window_cells, 5, value_bytes, context, saturation)
    loop_setup = 0
    if saturation and linear_solver_multigrid(context):
        # each loop's first assembly (and a spread past KEPT_SPREAD_LIMIT) sets up afresh beside the loop state, the
        # kept hierarchy and the previous operator already dropped (KeptPreconditionerSolver.release_operator)
        from ...solvers.multigrid import setup_extra_bytes
        loop_setup = max(setup_extra_bytes(window_cells, value_bytes, 5) - kept_bytes, 0)
    remanence_item = ('remanence face terms and rhs (window)', 3 * value_bytes * window_cells * int(remanence))
    loop_item = ('saturation state, J_s, proposal and Anderson history (float64 window)',
                 saturation_arrays * FLOAT64_BYTES * window_cells * int(saturation))
    own = MemoryEstimate.from_items(
        ((f'fields ({_N_FIELDS} x float32)', _N_FIELDS * FLOAT32_BYTES * int(mesh.n_cells)),
         ('assembled reluctivities of the saturating cells (2 x solve dtype, compact: window bound)',
          2 * value_bytes * window_cells * int(saturation)),
         ('B-H curve masks (bool window)', BOOL_BYTES * window_cells * n_curves)),
        run_items=(remanence_item, loop_item, (KEPT_PRECONDITIONER_ITEM, kept_bytes)),
        transient_items=(('saturation loop setup', solver_item('linear', 'multigrid setup of a saturation-loop '
                                                               'assembly (beside the loop state)'), loop_setup),
                         ('field update', 'curve energy of the saturating cells (float64, compact: window bound)',
                          CURVE_ENERGY_ARRAYS * FLOAT64_BYTES * window_cells * int(saturation))))
    from ...model.schema import solver_backend   # where a multigrid setup aggregates
    # caller_arrays: c_xx, c_yy = nu / r of MagneticPhysics._assemble live through assemble and its solver setup,
    # beside the system's own copies
    parts = [own, diffusion_system_estimate(window_cells, precision, flux=True, mixed=linear_solver_mixed(context),
                                            multigrid=linear_solver_multigrid(context),
                                            direct=linear_solver_direct(context),
                                            pcg=pcg_linear_solver(context.solvers),
                                            backend=solver_backend(context.spec), caller_arrays=2)]
    cudss = cudss_back_end(context.solvers)
    if cudss:   # DiffusionDirectSolver on the kept A_solve, refactorised per saturation iteration
        parts.append(cudss_diffusion_estimate(window_cells, 5 * window_cells, 2, cudss, input_copy=False,
                                              refactorizes=bool(saturation), symmetric_known=True))
    estimate = combine(parts)
    axisymmetric = is_axisymmetric(settings_values)
    return with_solve_method(estimate, magnetostatics_solve_method(
        estimate, settings_values, context, words=_words_2d(axisymmetric), unknowns=window_cells,
        unknowns_text='one number in each window cell', row_entries=5, newton=False,
        sources=(remanence_item[0],), loop=(loop_item[0],)))


# the kept preconditioner of a tensor saturation loop: the 'linear' job's (shared by magnetostatics_3d)
KEPT_PRECONDITIONER_ITEM = solver_item('linear', 'kept preconditioner of the saturation loop')


def _words_2d(axisymmetric, triangles=False) -> DiffusionWords:
    """DiffusionWords of the 2D magnetostatics solve (A_z planar, r A_phi on the tensor window / A_phi on triangles
    axisymmetric) with its teaching fields: the planar operator of A_z, or of psi = r A_phi with c = nu / r."""
    potential = 'the magnetic vector potential' + (' around the axis' if axisymmetric else '')
    common = ((r'\nu', 'reluctivity, one over the permeability: 1 / (vacuum permeability times relative '
                       'permeability); for a saturating material it follows the local flux density'),
              (r'\mathbf{B}_{r}', 'remanent flux density of a permanent magnet (0 elsewhere)'),
              (r'\mathbf{B}', 'magnetic flux density'))
    if not axisymmetric:
        equation = (r'-\nabla \cdot \left( \nu \nabla A \right) &= J + \left( \nabla \times \nu \mathbf{B}_{r} '
                    r'\right)_{z} \\ \mathbf{B} &= \nabla \times \left( A \, \hat{\mathbf{z}} \right)')
        symbols = (('A', 'the z component of the magnetic vector potential: its contour lines are the field lines'),
                   ('J', 'current density along z (coils, current sources)')) + common
        teach = dict(unknown='A', unknown_text='vector potential', coefficient=r'\nu',
                     coefficient_text='reluctivity')
    elif triangles:
        equation = (r'\nabla \times \left( \nu \nabla \times \mathbf{A} \right) &= \mathbf{J} + \nabla \times \nu '
                    r'\mathbf{B}_{r} \\ \mathbf{A} &= A_{\varphi} \hat{\varphi}, \quad \mathbf{B} = \nabla \times '
                    r'\mathbf{A}')
        symbols = ((r'A_{\varphi}', 'the vector potential around the axis, solved on the drawn (r, z) half-plane'),
                   (r'\mathbf{J}', 'current density around the axis (coils, current sources)')) + common
        teach = dict(unknown='A', unknown_text='vector potential', coefficient=r'\nu',
                     coefficient_text='reluctivity', ring_curl=True)
    else:
        equation = (r'-\nabla \cdot \left( \frac{\nu}{r} \nabla \psi \right) &= J_{\varphi} + \left( \nabla \times '
                    r'\nu \mathbf{B}_{r} \right)_{\varphi} \\ \psi &= r A_{\varphi}')
        symbols = ((r'\psi', 'flux function: the radius times the vector potential around the axis; its contour '
                             'lines are the field lines'),
                   (r'A_{\varphi}', 'the vector potential around the axis'), ('r', 'distance from the axis'),
                   (r'J_{\varphi}', 'current density around the axis (coils, current sources)')) + common
        teach = dict(unknown=r'\psi', unknown_text='flux function', coefficient='c',
                     coefficient_text='reluctivity over the radius of the cell, nu / r',
                     depth=' in the drawn (r, z) plane: the radius is already in c = nu / r, so the cells are '
                           'flat (per radian around the axis)')
    return DiffusionWords(
        field=potential, equations="Ampere's law with the permeability of each cell",
        sources_title='Add the currents and magnets',
        sources='Coil currents, current densities, magnet remanence and the applied field become the right-hand side.',
        solution='One solve gives the vector potential everywhere: its field lines are the lines of B.',
        fields='B, H and the energy density follow from the potential on the mesh; the coil flux linkages and '
               'inductances are summed.',
        equation=equation, symbols=symbols, source=r'J', source_text='current density of the coils and sources',
        flux_text='', **teach,
        fields_equation=(r'\mathbf{H} = \nu \left( \mathbf{B} - \mathbf{B}_{r} \right), \quad w = \frac{1}{2} \nu '
                         r'\left| \mathbf{B} \right|^{2}'),
        fields_symbols=((r'\mathbf{H}', 'magnetic field'),
                        ('w', 'magnetic energy density'
                         + (' (a B-H curve: the area under the curve up to B, not the formula; with a magnet the '
                            'energy of B alone, not the magnet co-energy)' if triangles else
                            ', computed as written with the present reluctivity: exact for linear materials, only an '
                            'approximation with a magnet (B includes the remanence; not the magnet co-energy); in a '
                            'saturating cell the area under its B-H curve up to B instead of the formula (the field '
                            'energy total stays the secant value there)'))))


def with_solve_method(estimate, method) -> MemoryEstimate:
    """`estimate` carrying `method` as well (None: unchanged); like from_items, its steps keep only the labels the
    estimate books (combine has already dropped the zero-byte items)."""
    return estimate if method is None else estimate.with_methods((method,))


def magnetostatics_solve_method(estimate, settings_values, context, *, words, unknowns, unknowns_text, row_entries,
                                newton, sources=(), loop=(), fields=(), fem_order=0, dimensions=2, magnets=False):
    """SolveMethod of a magnetostatics / magnetostatics_3d solve (fem.diffusion.diffusion_solve_method over the
    estimate) with the saturation loop when a material saturates: tensor / tetrahedra a fixed point on ln nu (3D: ln
    mu; saturation.run_saturation_loop, Anderson or damped Picard), triangles and (magnets=True) tetrahedra with
    nonlinear magnets (magnet_newton3d) Newton (newton=True); each round
    assembles, prepares the solver and solves again, the fields once after it. sources / loop / fields: labels of the
    estimate's own items the drive, the loop and the post-processing create (diffusion_item_groups places them by kind
    only); fem_order / dimensions: as diffusion_solve_method (0: finite-volume cells)."""
    from ...model.schema import solver_backend
    iterations = saturation_iterations(settings_values, context, magnets)
    axisymmetric = dimensions == 2 and is_axisymmetric(settings_values)
    method = diffusion_solve_method(
        estimate, words=words, linear=context.solvers.get('linear'), backend=solver_backend(context.spec),
        unknowns=unknowns, unknowns_text=unknowns_text, row_entries=row_entries, refactorizes=iterations is not None,
        probes=diffusion_probe_count(context.physics_spec), fem_order=fem_order, dimensions=dimensions,
        axisymmetric=axisymmetric)
    if method is None:
        return None
    moved = {label: key for key, labels in (('sources', sources), ('saturate', loop), ('fields', fields))
             for label in labels}
    steps = []
    for step in method.steps:
        kept = tuple(held for held in step.creates if held.label not in moved)
        steps.append(replace(step, creates=kept + tuple(HeldObject(label) for label, key in moved.items()
                                                        if key == step.key)))
    if iterations is not None:
        guess, limit = iterations
        tolerance = float(settings_values['nonlinear_tolerance'])
        kept = '' if newton or fem_order else kept_preconditioner_kind(context)
        if kept:
            steps = [_kept_step(step, kept, dimensions) for step in steps]
        if newton:
            title = 'Correct the permeabilities and solve again (Newton)'
            text = (f'Each Newton step assembles the matrix of the latest field, with how the permeabilities change '
                    f'with it, and solves for a correction: at most {limit} steps, about {guess} expected, until the '
                    f'correction is below {tolerance:g}.')
            terms = ('newton',)
            teaching = dict(
                equation=(r'\mathbf{K}_{t}\left( \mathbf{a}_{m} \right) \delta \mathbf{a} &= \mathbf{f} - '
                          r'\mathbf{r}\left( \mathbf{a}_{m} \right) \\ \mathbf{a}_{m+1} &= \mathbf{a}_{m} + s \, '
                          r'\delta \mathbf{a}'),
                symbols=((r'\mathbf{a}_{m}', 'the potential at every node after step m'),
                         (r'\mathbf{r}\left( \mathbf{a}_{m} \right)', 'what the field of that potential carries back '
                                                                      'at each node, with the saturated reluctivities'),
                         (r'\mathbf{f}', 'the coil currents and magnets (right-hand side)'),
                         (r'\mathbf{K}_{t}', 'tangent matrix: the reluctivity plus how it changes with the flux '
                                             'density (the slope of the B-H curve)'),
                         ('s', 'step length: shortened until the magnetic energy falls (line search)')),
                diagram='newton')
            if dimensions == 3:   # the scalar potential of magnetostatics_3d
                title = 'Correct the magnet operating points and solve again (Newton)'
                text = (f'Each Newton step assembles the matrix with the slope of the magnet (and iron) curves at the '
                        f'latest field and solves for a correction: at most {limit - 1} steps, about {guess - 1} '
                        f'expected, until the correction is below {tolerance:g}. Afterwards a magnet driven past its '
                        'knee keeps the lost magnetisation.')
                teaching = dict(
                    equation=(r'\mathbf{K}_{t}\left( \mathbf{u}_{m} \right) \delta \mathbf{u} &= \mathbf{f} - '
                              r'\mathbf{r}\left( \mathbf{u}_{m} \right) \\ \mathbf{u}_{m+1} &= \mathbf{u}_{m} + s '
                              r'\, \delta \mathbf{u}'),
                    symbols=((r'\mathbf{u}_{m}', 'the scalar potential at every node after step m'),
                             (r'\mathbf{r}\left( \mathbf{u}_{m} \right)', 'the flux that potential drives out of each '
                                                                          'node, with the magnet and iron curves'),
                             (r'\mathbf{f}', 'the coils, linear magnets and applied field (right-hand side)'),
                             (r'\mathbf{K}_{t}', 'tangent matrix: the slope dB/dH of the curves at the latest field'),
                             ('s', 'step length: shortened until the magnetic co-energy falls (line search)')),
                    diagram='newton')
        else:
            anderson = settings_values.get('nonlinear_method') in ('auto', 'anderson')
            title = ('Update the permeabilities and solve again '
                     + ('(Anderson mixing)' if anderson else '(damped fixed point)'))
            text = (f'The flux density of the saturating cells gives new permeabilities from their curves; the matrix '
                    f'is assembled and solved again, at most {limit} times (about {guess} expected), until no '
                    f'permeability changes by more than {tolerance:g}.'
                    + (' Each round solves on the kept solver set-up while it still serves (above).' if kept else ''))
            terms = ('anderson',) if anderson else ('damped_fixed_point',)
            log = r'\mathrm{ln} \, \mu' if dimensions == 3 else r'\mathrm{ln} \, \nu'
            update = (r'x_{m+1} &= \sum_{i} \alpha_{i} \left[ x_{m-i} + \beta \left( G\left( x_{m-i} \right) - '
                      r'x_{m-i} \right) \right]' if anderson else
                      r'x_{m+1} &= x_{m} + \beta \left( G\left( x_{m} \right) - x_{m} \right)')
            teaching = dict(
                equation=rf'x &= {log} \\ {update}',
                symbols=(('x', 'log of the ' + ('permeability' if dimensions == 3 else 'reluctivity')
                               + ' of every saturating cell'),
                         (r'G\left( x \right)', 'one round: assemble with x, solve, read the flux density of each cell '
                                                'and look its value up on the material curve'),
                         (r'\beta', 'damping: the share of the proposed change taken'))
                + (((r'\alpha_{i}', 'mixing weights of the last rounds (they sum to 1), chosen so the mixed change '
                                    'is smallest'),) if anderson else ()),
                diagram='iteration')
        saturate = MethodStep('saturate', title, text + ' The fields are written once, after the last round.',
                              terms=terms, creates=tuple(HeldObject(label) for label, key in moved.items()
                                                         if key == 'saturate'), **teaching)
        steps.insert([step.key for step in steps].index('fields'), saturate)
    return replace(method, steps=tuple(steps))


def kept_preconditioner_kind(context) -> str:
    """'multigrid' / 'direct' when a tensor saturation loop's 'linear' job keeps its set-up across the rounds
    (kept_preconditioner.kept_preconditioner_solver: a double / single precision multigrid pcg, a host direct factor;
    a cuDSS factor is never kept), else ''."""
    if linear_solver_multigrid(context) and not linear_solver_mixed(context):
        return 'multigrid'
    return 'direct' if linear_solver_direct(context) else ''


def _kept_step(step, kind, dimensions):
    """The prepare / solve step of a tensor saturation loop on a KeptPreconditionerSolver of `kind` (the hierarchy or
    factor of an earlier round kept while the coefficients moved by at most KEPT_SPREAD_LIMIT since it was built, each
    new matrix solved by PCG on it, a missed solve rebuilt and repeated); other steps unchanged."""
    from .kept_preconditioner import KEPT_DIRECT_MAX_ITERATIONS, KEPT_DIRECT_TOLERANCE, KEPT_SPREAD_LIMIT
    values = 'permeabilities' if dimensions == 3 else 'reluctivities'
    limit = KEPT_SPREAD_LIMIT[kind]
    built = 'hierarchy' if kind == 'multigrid' else 'factorisation'
    if step.key == 'prepare':
        title = step.title.replace('for every new matrix', f'once, again only when the {values} move far')
        if title == step.title:
            raise ValueError(f'magnetostatics: the prepare step title changed ({step.title!r})')
        return replace(step, title=title, text=step.text + (
            f' In the saturation loop the {built} of the first round is kept while no {values[:-3]}y has changed by '
            f'more than a factor {limit:g} since it was built; a larger change, or a solve that misses its limit, '
            f'builds it again.'))
    if step.key != 'solve':
        return step
    if kind == 'multigrid':
        return replace(step, text=step.text + ' On a kept hierarchy each new matrix is solved by the same conjugate '
                                              'gradients with the multigrid cycle of the older matrix.')
    return replace(step, title='Solve on the kept factors (conjugate gradients)',
                   text=('A new matrix is solved by conjugate gradients with the kept factors as the preconditioner, '
                         f'to {KEPT_DIRECT_TOLERANCE:g} of the sources in at most {KEPT_DIRECT_MAX_ITERATIONS} rounds; '
                         'the matrix the factors belong to is solved exactly. ' + step.text),
                   terms=tuple(step.terms) + ('cg',))


def kept_preconditioner_bytes(window_cells, entries_per_row, value_bytes, context, saturation) -> int:
    """Run bytes of a tensor saturation loop's kept preconditioner (kept_preconditioner.py): the fine operator values
    the kept multigrid hierarchy holds, or the PCG vectors of the kept-factor solves of a host direct factor; shared by
    magnetostatics_3d."""
    if not saturation:
        return 0
    if linear_solver_multigrid(context):
        return entries_per_row * value_bytes * window_cells
    if linear_solver_direct(context):
        return 4 * FLOAT64_BYTES * window_cells
    return 0


SATURATION_ITERATIONS_GUESS = 15   # run-time estimate: saturation loop solves (calibrate from the physics counters)


def saturation_iterations(settings_values, context, magnets=False):
    """(guess, limit) of the saturation loop's solves when a material saturates (saturation_polarization or a
    bh_curve), else None (one linear solve); shared by magnetostatics_3d, whose nonlinear magnets (magnets True:
    magnet_coercivity set on tetrahedra) run Newton steps and a start solve instead."""
    limit = int(settings_values['nonlinear_max_iterations'])
    if magnets:
        return min(NEWTON_ITERATIONS_GUESS, limit) + 1, limit + 1
    if not (context.material_sets(SATURATION_ARRAY) or bh_curve_material_count(context.spec) > 0):
        return None
    return min(SATURATION_ITERATIONS_GUESS, limit), limit


NEWTON_ITERATIONS_GUESS = 10   # triangles: Newton steps per saturating solve (uncalibrated; the selftests saw 7-10)
# where A_z / psi is held, for the Jacobi-PCG condition estimate: every outer face (insulation) unless a symmetry
# face frees it, the external-field ring on the window edge, fixed_potential regions
_HELD_POTENTIAL = HeldValues(feature_types=frozenset({'magnetic_insulation', 'fixed_potential'}),
                             edge_types=frozenset({'external_field'}), outer_faces_held=True,
                             free_types=frozenset({'symmetry'}))


def _time_estimate(settings_values, mesh, context):
    """The DiffusionSystem recipe on the window (A_z / psi), times the saturation loop; triangles: at the Lagrange
    unknowns with their CSR entries per row (fem.diffusion.fem_time_system), Newton steps + the B = 0 start solve
    (uncalibrated)."""
    iterations = saturation_iterations(settings_values, context)
    if mesh.kind == TRIANGLE_MESH:
        saturating = iterations is not None
        if saturating:
            iterations = (min(NEWTON_ITERATIONS_GUESS, iterations[1]) + 1, iterations[1] + 1)
        unknowns, entries = fem_time_system(mesh, element_order(settings_values))
        estimate = diffusion_time_estimate(context, unknowns, iterations=iterations, every_step=False,
                                           held=_HELD_POTENTIAL, entries_per_row=entries)
        matrices = matrix_feature_count(context.physics_spec)
        coils = coil_count(context.physics_spec)
        if not (matrices and coils):
            return estimate
        return te.combine((estimate, inductance_matrix_solves(context, unknowns, entries, matrices * coils,
                                                               matrices if saturating else 0)))
    return diffusion_time_estimate(context, context.window_cells(), iterations=iterations, every_step=False,
                                   held=_HELD_POTENTIAL)


def inductance_matrix_solves(context, unknowns, entries, solves, factorizations, dimensions=2,
                             held=_HELD_POTENTIAL):
    """The 'linear' work of the inductance_matrix results (after the run, once per result; shared by
    magnetostatics_3d): `solves` cold solves on the kept factor (linear) or the frozen operator, `factorizations` of it
    (2D saturating: one per result), priced on the element operator (unknowns, entries per row) over the 5 / 7-point
    stencil the solver curves assume."""
    linear = context.solvers.get('linear')
    precision = linear.values.get('precision', 'double') if linear is not None else 'double'
    condition, modes = context.jacobi_conditioning(held)
    scale = float(entries) / (7.0 if dimensions == 3 else 5.0)
    return context.solver_work('linear', unknowns=float(unknowns), nnz=float(entries) * float(unknowns),
                               value_bytes=4 if precision == 'single' else 8, dimensions=dimensions,
                               solves=float(solves),
                               solves_kind='exact', factorizations=float(factorizations), per_step=False,
                               longest_axis=context.longest_axis(), jacobi_condition=condition,
                               distinct_modes=modes, factor_scale=scale, solve_scale=scale)


_FEM_NODAL_FIELDS = 5   # A and the B_x, B_y, H_x, H_y display averages (full-mesh float64)
_FEM_POINT_STATE = 9    # float64 per quadrature point of one evaluation: B (2), D (4), H (2), w


def _triangle_memory_estimate(settings_values, mesh, context):
    """MagneticFEMPhysics: per-element float32 fields, nodal values and the operator / factor of fem_diffusion_estimate
    (refactorised per Newton step when a material saturates), plus the host curl quadrature cache (operator Q, weights,
    points per rule point: 2 n + 3 float64) and the point state of one Newton evaluation."""
    order = element_order(settings_values)
    points = triangle_rule(PLANAR_DEGREES[order] + int(is_axisymmetric(settings_values))).weights.size
    local = 6 if order == 2 else 3
    elements = int(mesh.n_elements)
    saturation = context.material_sets(SATURATION_ARRAY) or bh_curve_material_count(context.spec) > 0
    # MagneticFEMSystem is its own system class: none of FEMDiffusionSystem's kept terms / slot maps
    system = fem_diffusion_estimate(mesh, order, element_fields=_N_FIELDS, nodal_fields=_FEM_NODAL_FIELDS,
                                    direct=linear_solver_direct(context), multigrid=linear_solver_multigrid(context),
                                    cudss=cudss_back_end(context.solvers), refactorizes=bool(saturation),
                                    kept_terms=False, precision=linear_solver_precision(context),
                                    mixed=linear_solver_mixed(context), symmetric_known=False,
                                    periodic=closed_axes(context.physics_spec, 2))
    point_state = ('quadrature point state of one evaluation (float64)',
                   _FEM_POINT_STATE * points * FLOAT64_BYTES * elements)
    own = MemoryEstimate.from_items(host_items=(
        ('curl quadrature cache (float64)', (2 * local + 3) * points * FLOAT64_BYTES * elements), point_state))
    estimate = combine((own, system))
    dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    words = _words_2d(is_axisymmetric(settings_values), triangles=True)
    words = replace(words, solution=words.solution + exterior_solve_text(context.physics_spec))
    return with_solve_method(estimate, magnetostatics_solve_method(
        estimate, settings_values, context, words=words, unknowns=dofs,
        unknowns_text='one number on each mesh node' + (' and edge' if order == 2 else ''),
        row_entries=lagrange_entries_per_dof(mesh, order), newton=True,
        loop=(point_state[0],) if saturation else (), fields=() if saturation else (point_state[0],),
        fem_order=order))


def magnetostatics_scalar_outputs(settings_values, physics_spec):
    """energy, then <coil>_flux_linkage / <coil>_inductance per enabled coil feature."""
    names = ['energy']
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'coil':
            names.extend((f'{feature.name}_flux_linkage', f'{feature.name}_inductance'))
    return tuple(names)


# ---- type ----
MAGNETOSTATICS_FEATURES = (
    FeatureType('magnetic_insulation', 'Magnetic insulation', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Makes the magnetic field run along the selected domain edges, as on a far boundary or the '
                        'midplane between a current and its return. Every edge without another condition has it.',
                description=_INSULATION_DESCRIPTION, apply=_apply_insulation, grids=BOTH_2D_GRIDS),
    FeatureType('symmetry', 'Symmetry (field normal)', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Mirror plane: the model continues as its mirror image beyond the selected domain edges, '
                        'where the magnetic field crosses at right angles, as on the midplane of two equal currents. '
                        'Only the half on one side needs to be drawn; totals count both halves.',
                description=_SYMMETRY_DESCRIPTION, apply=_apply_symmetry, validate=_validate_symmetry,
                grids=BOTH_2D_GRIDS),
    FeatureType('external_field', 'External magnetic field', 'domain_condition', 'domain', max_entities=1,
                params=(Param('B_x', 'float', 0.0, label='Applied flux density x', unit='T',
                              help='Axisymmetric: must be 0 (B_r).',
                              tip='Strength of the applied field along x.\n\nMust be 0 in axisymmetric models.'),
                        Param('B_y', 'float', 1e-4, label='Applied flux density y', unit='T',
                              help='Axisymmetric: the axial B_z.',
                              tip='Strength of the applied field along y (along the axis in axisymmetric '
                                  'models).\n\nThe Earth field is about 0.00005.')),
                summary='Applies a uniform magnetic field, held at the domain edges, around the objects inside.',
                description=_EXTERNAL_FIELD_DESCRIPTION, apply=_apply_external_field,
                validate=_validate_external_field, grids=BOTH_2D_GRIDS),
    FeatureType('fixed_potential', 'Fixed vector potential', 'domain_condition', 'domain',
                params=(Param('potential', 'float', 0.0, label='Vector potential', unit='T m',
                              space_units=(('axisymmetric', 'T m^2'),),
                              help='Planar A_z; axisymmetric the flux function psi = r A_phi (2 pi psi = the flux '
                                   'through the circle of radius r).',
                              tip='Value the selected domains are held at; 0 keeps all magnetic flux out of them, '
                                  'like a superconductor.'),),
                summary='Holds the magnetic potential in the selected domains, so no flux enters them.',
                description=_FIXED_POTENTIAL_DESCRIPTION, apply=_apply_fixed_potential, grids=BOTH_2D_GRIDS),
    FeatureType('current_source', 'Current density', 'domain_condition', 'domain',
                params=(Param('density', 'float', 1e6, label='Current density', unit='A/m^2', field_dependent=True,
                              follows_parameters=True,
                              help='Must be finite on the selected cells; a reused sweep build (reuse_build) follows '
                                   'a parameters-only value.',
                              tip='Current per area flowing out of the drawing (in axisymmetric models: around the '
                                  'axis).'),),
                summary='Drives a given current per area through the selected domains.',
                description=_CURRENT_SOURCE_DESCRIPTION, apply=apply_current_source, grids=BOTH_2D_GRIDS),
    FeatureType('coil', 'Coil', 'domain_condition', 'domain', result_kind='table',
                params=(Param('current', 'float', 1.0, label='Current', unit='A', follows_parameters=True,
                              help='Per turn, > 0 along +z (axisymmetric: counter-clockwise seen from +z); a reused '
                                   'sweep build (reuse_build) follows it.',
                              tip='Current in each turn of the coil; the sign sets the direction.'),
                        Param('turns', 'int', 1, label='Turns', unit='1', min=1,
                              help='Spread over the selected cross-section.',
                              tip='Number of wire turns in the selected cross-section.')),
                summary='A winding of many thin turns: drives the current through the selected domains and reports '
                        'its flux linkage and inductance.',
                description=_COIL_DESCRIPTION, apply=_apply_coil, result=magnetostatics_coil_result,
                memory_estimate=_coil_memory, grids=BOTH_2D_GRIDS),
    FeatureType('thin_gap', 'Thin air gap', 'boundary_condition', 'line', object_kinds=('line',),
                params=(Param('thickness', 'float', 1e-4, label='Gap thickness', unit='m', min=0.0,
                              min_exclusive=True,
                              help='Width d of the gap across the line; small against the core around it.',
                              tip='Width of the air gap or spacer layer drawn as the line.'),
                        Param('relative_permeability', 'float', 1.0, label='Relative permeability', unit='1',
                              min=0.0, min_exclusive=True,
                              help='mu_r of the gap material (1: air).',
                              tip='Relative permeability of the gap material; 1 for air.')),
                summary='An air gap or spacer too thin to mesh, drawn as a line across the flux path: adds its '
                        'magnetic resistance without meshing it.',
                description=_THIN_GAP_DESCRIPTION, apply=_apply_thin_gap, grids=(TRIANGLE_MESH,)),
    FeatureType('probe', 'Vector potential probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                result_kind='timeseries',
                summary='Records the magnetic vector potential at a point after every solve.',
                description=_PROBE_DESCRIPTION, apply=_apply_probe, result=_probe_result,
                validate=validate_points_inside, grids=BOTH_2D_GRIDS),
    INFINITE_ELEMENTS_2D,
    BEM_EXTERIOR_2D,
    periodic_feature_type(three_d=False),
    MAGNETOSTATICS_FORCE_FEATURE,
    inductance_matrix_feature((TRIANGLE_MESH,), planar=True,
                              memory_estimate=_inductance_matrix_memory),   # MagneticFEMPhysics.inductance_matrix
)

_FIELD_INFOS = tuple(MAGNETIC_FIELD_INFOS.values())

MAGNETOSTATICS = PhysicsType(
    name=MAGNETOSTATICS_TYPE_NAME,
    label='Magnetostatics (2D)',
    default_instance_name='magnetic',
    family='',
    group='electrical',
    spaces_2d=('planar', 'axisymmetric'),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    description=_PHYSICS_DESCRIPTION,
    summary=_PHYSICS_SUMMARY,
    settings=_SETTINGS,
    features=MAGNETOSTATICS_FEATURES,
    material_properties=MAGNETOSTATICS_MATERIAL_PROPERTIES,
    material_schema=dict(MAGNETIC_SCHEMA),
    optional_material_schema=dict(OPTIONAL_MAGNETIC_SCHEMA),
    state_fields=_FIELD_INFOS,
    output_fields=_FIELD_INFOS,
    source_slots={'current_density': _SLOT_DOCS},
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY),
    default_study={'type': STATIONARY_STUDY},
    uses_dispersion=False,
    solver_roles={'linear': CG_DIFFUSION_LINEAR_ROLE},
    create=_create,
    validate=_validate_magnetostatics,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    build_time_estimate=exterior_build_time,
    scalar_outputs=with_force_scalars(magnetostatics_scalar_outputs, 2),
    scalar_outputs_help=_SCALARS_HELP + force_scalars_help(2),
    dimensions=(2,),
    backends=('gpu', 'cpu'),   # MagneticPhysics on the Domain's xp; FEM: host + run backend
    grids=(TENSOR_MESH, TRIANGLE_MESH),   # triangles: MagneticFEMPhysics (solver_fem.py)
    mesh_method=_mesh_method,
    mesh_periodic_axes=periodic_mesh_axes,
)


def _selftest_cases():
    """The magnetostatics SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests import SELFTEST_CASES
    from .selftests_backend import BACKEND_SELFTEST_CASES
    from .selftests_body_force import BODY_FORCE_SELFTEST_CASES, BODY_FORCE_THIN_GAP_SELFTEST_CASES
    from .selftests_fem import FEM_SELFTEST_CASES
    from .selftests_inductance_matrix import INDUCTANCE_MATRIX_CASES
    from .selftests_infinite import INFINITE_2D_CASES
    from .selftests_library_curves import LIBRARY_CURVE_CASES
    from .selftests_magnet_materials import MAGNETOSTATICS_MAGNET_CASES
    from .selftests_mirror_fields import MIRROR_FIELD_CASES
    from .selftests_periodic_symmetry import PERIODIC_SYMMETRY_SELFTEST_CASES
    from .selftests_thin_layers import THIN_GAP_CASES
    return (SELFTEST_CASES + BACKEND_SELFTEST_CASES + FEM_SELFTEST_CASES + MIRROR_FIELD_CASES + INFINITE_2D_CASES
            + THIN_GAP_CASES + MAGNETOSTATICS_MAGNET_CASES + PERIODIC_SYMMETRY_SELFTEST_CASES
            + BODY_FORCE_SELFTEST_CASES + BODY_FORCE_THIN_GAP_SELFTEST_CASES + LIBRARY_CURVE_CASES
            + INDUCTANCE_MATRIX_CASES)


def register(registry):
    """The magnetostatics type, the 'flux_concentrator_needle' and 'iron_c_core_saturation' templates, then the
    selftest loader."""
    registry.register_physics(MAGNETOSTATICS)
    registry.register_template(
        'flux_concentrator_needle', FLUX_CONCENTRATOR_LABEL, FLUX_CONCENTRATOR_DESCRIPTION,
        flux_concentrator_needle_spec,
        summary='A thin, highly permeable needle in a uniform magnetic field gathers the flux and concentrates it at '
                'its tip; the gain below the tip is swept over the distance from the tip. Axisymmetric, steady.')
    registry.register_template(
        'iron_c_core_saturation', IRON_C_CORE_LABEL, IRON_C_CORE_DESCRIPTION, iron_c_core_spec,
        summary='An iron C-core with an air gap, driven by a coil whose current is swept until the iron saturates; '
                'the flux density in the gap against the current shows the knee. Triangle mesh, steady.')
    registry.register_selftests(_selftest_cases)
