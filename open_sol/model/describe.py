"""API reference generated from the registry, the spec dataclasses, the expression vocabulary and the material
library: describe() gives markdown text or a JSON-able dict (CPU only, deterministic, ASCII)."""
import json
import math
import numbers
import re
import subprocess
import types
from dataclasses import MISSING, asdict, fields, is_dataclass

from .. import __version__
from ..core.constants import FACE_LABELS, FREE_MESH_KINDS, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..core.renderer import primary_field_info
from ..materials import REGISTRY as MATERIAL_LIBRARY
from ..materials import library_order
from ..materials.crystal_tensors import CRYSTALS
from ..viz.mode_player import MODE_FIGURE_KEYS
from ..viz.page_common import FIGURE_CHOICES, FIGURE_COLORS, FIGURE_RANGES
from .expressions import (BUILTIN_CONSTANTS, CONSTANT_DESCRIPTIONS, COORDINATE_NAMES, FUNCTION_ARITY,
                          FUNCTION_DESCRIPTIONS, MAX_EXPRESSION_LENGTH, RESERVED_NAMES)
from .analytic import (CURVE_FUNCTION_DESCRIPTIONS, CURVE_RESULT_KINDS, DERIVED_RESULT_KINDS, FIT_QUANTITIES,
                       MAX_FIT_DEGREE, PEAK_FIT_QUANTITIES)
from .app_layout import LAYOUT_HELP
from .describe_circuits import TOPIC as CIRCUITS_TOPIC
from .describe_circuits import circuits_blocks, circuits_section, component_blocks, component_names
from .describe_goals import goal_problems, goals_blocks, goals_section
from .describe_solvers import role_solver_types
from .geometry import GEOMETRY_KINDS
from .layout_rules import RULES as LAYOUT_RULES
from .meshing import MAX_AXIS_CELLS, MAX_MESH_CELLS
from .peak_search import PEAK_KINDS, PEAK_START_VALUES
from .schema import (DERIVED_OPERATIONS, FIELD_DERIVED_OPERATIONS, GMSH_SIZES_TEXT, INTERFACE_OPERATIONS,
                     INTERFACE_PROJECTIONS, INTERFACE_VARIABLES, ISSUE_LEVELS, MESH_KIND_DEFAULTS, MESH_KINDS,
                     MESH_PARAMS, PARAM_KINDS, RESULT_KIND_DOCS, RESULT_KINDS, SELECTION_KINDS, SOLVER_ROLES,
                     get_registry, node_label, restricted_feature_precisions)
from .spec import _NESTED_FIELDS, OUTER_FACES, RESERVED_ENTITY_NAMES, SPEC_VERSION, MeshSpec, ModelSpec
from .structure_index import CONVENTIONS_PATH

REGENERATE_COMMAND = 'python -m open_sol describe --update-reference'   # also in api's selftest messages
_MADE_FROM = 'Made from open_sol'     # start of the line of a written copy that tells its source (same_reference)
REFERENCE_FILE = 'api_reference.md'   # the file --update-reference writes (not in git)
_CONTENTS_SPLIT_LINES = 400   # a '## ' section longer than this also lists its '### ' subsections in the contents
# MeshSpec fields of some mesh kinds only, where no visible_if of MESH_PARAMS says so (validation refuses the others)
_MESH_FIELD_KINDS = {'outer_dx': (TENSOR_MESH, TETRAHEDRON_MESH), 'outer_ratio': (TENSOR_MESH, TETRAHEDRON_MESH),
                     'axes': (TENSOR_MESH, TETRAHEDRON_MESH), 'size_points': FREE_MESH_KINDS,
                     'boundary_layers': FREE_MESH_KINDS, 'face_sizes': (TETRAHEDRON_MESH,)}
_LEADING_TOPICS = ('goals', 'spec', 'expressions', 'geometry', 'materials', 'mesh', 'solvers')
SELFTEST_ABOUT = ('selftest checks the program itself, not a model of yours. To check a model: '
                  'python -m open_sol check MODEL')   # the first line of its help and output
_SELFTESTS_TOPIC = 'selftests'   # topic only: the selftest cases (the 'results' section only points to it)
SHORT_VIEW_CHARS = 20000   # the command shows a topic, or a part of one, with a longer text in its short view
_LISTED_TEXT_CHARS = 400       # a description or help text longer than this is shown as a list, one item per sentence,
_LISTED_SENTENCE_CHARS = 250   # and a sentence longer than this as its parts between semicolons (_listed_text)
ABBREVIATIONS = ('al cf eq incl resp vs Ref Acoust Am Appl Chem Compos Conf Electron Eng Int J Lett Mater Nat Opt Phys '
                 'Pol Proc Rep Rev Sci Ser Soc Struct Syst Technol Vac Vib').split()   # their dot ends no sentence
_REPEATED_HELP_MIN_CHARS = 60   # a param help this long is printed once per list
_SHARED_TEXT_MIN_CHARS = 150   # full reference: a physics / coupling / study text this long seen twice is shared
_PARAM_LEGEND = (   # spec notes 'Param lines'; every topic view with param lines starts with _LEGEND_LINE
    'Param lines read "- `name` [unit] (facts) - Label", the help indented below ([1] = dimensionless). '
    'Facts: the kind unless float (a choice lists its choices a | b); default <value>, or required; the '
    'range (> a, >= a, <= b, [a, b], (a, b]); nullable = null allowed; may use x, y / fields / t = names an '
    'expression may use beyond parameters (expressions: Names available where); parameters in {...} = each number of '
    'the text may be an expression in braces; visible when ... = used and checked only then; writes = the '
    'material arrays set. Material properties may use x, y and physics fields and write the array of their own name '
    'unless marked "no x, y", "no fields" or "writes ...". Consecutive params '
    'differing only in name and label share one line; "Help: as `x`" = the help text printed at x above.')
_LEGEND_LINE = ('Param lines: `name` [unit] (kind unless float; default or required; range; marks) - Label. Marks: '
                'describe spec.param_lines.')
_PARAM_SECTIONS = ('geometry', 'materials', 'mesh', 'solvers', 'shared_features', 'physics_types', 'coupling_types',
                   'study_types', CIRCUITS_TOPIC)
_SPEC_CLASS_PLACES = {'list': 'items of {owner}.{field}', 'one': '{owner}.{field}',
                      'optional': '{owner}.{field} (or null)'}   # _NESTED_FIELDS arity -> where the class sits


def _per_line_names(operation):
    """Fitted quantity names of a peak fit as help text: '<name>_<k>' per line, then the shared ones."""
    per_line, shared = PEAK_FIT_QUANTITIES[operation]
    return [f'{name}_<k>' for name in per_line] + list(shared)


# Param kind -> what a spec value of that kind looks like (_table_problems compares the keys with PARAM_KINDS)
_PARAM_KIND_HELP = {
    'float': 'a number or an expression string (see expressions)',
    'int': 'a whole number, or an expression of parameters that evaluates to one',
    'bool': 'true or false',
    'choice': 'one of the listed choices (text)',
    'str': 'text',
    'expression': 'expression text kept as written and evaluated at run time (its help names the allowed names)',
    'ref': 'the name of a model node of the given kind (material, geometry object, physics or parameter); null or '
           '"" = none where optional',
    'float_list': 'a list of numbers or parameter expressions',
    'points': 'a list of [x, y] pairs of numbers or parameter expressions, in m',
    'names': 'a list of node names (of the given kind)',
    'table': 'a list of rows, each a list of one number or parameter expression per column, in the column order and '
             'units listed with the param (range bounds apply to every entry)',
    'definitions': "text 'name = expression; name = expression', evaluated in this order",
}

# 'SpecClass.field' -> one-line help of every spec dataclass field except the MeshSpec fields of MESH_PARAMS
# (help derived from those Params); _table_problems compares the keys
_SPEC_FIELD_HELP = {
    'ModelSpec.title': 'Free-text name of the model, shown in reports and the GUI.',
    'ModelSpec.description': 'Free text (may span lines) on what the model shows and how to read its results; '
                             'shown in the GUI (model node, Examples menu tooltip), never used by build or run.',
    'ModelSpec.version': f'Spec format version {SPEC_VERSION}; version 1 files (2D only, no size_z / geometry z '
                         'params) load unchanged and are saved as version 2; other versions are rejected on load.',
    'ModelSpec.parameters': 'Named scalar parameters (ParameterSpec); every numeric value may be an expression of '
                            'them.',
    'ModelSpec.domain': 'Size of the physical domain (DomainSpec), whose lower-left corner is the origin, and its '
                        'in-plane grid (Cartesian, or polar / spherical about the origin).',
    'ModelSpec.geometry': 'Geometry objects (GeometrySpec): domain objects, points and lines, in m.',
    'ModelSpec.selections': 'Named entity lists (SelectionSpec), usable wherever entities are selected.',
    'ModelSpec.materials': 'Material assignments (MaterialSpec); list order and background materials decide '
                           'overlapping cells (see materials).',
    'ModelSpec.physics': 'Physics instances (PhysicsSpec) of registered physics types, each with its features.',
    'ModelSpec.couplings': 'Couplings (CouplingSpec) that feed a field of one physics into a source slot of '
                           'another.',
    'ModelSpec.meshes': 'Named meshes (MeshSpec, at least one, unique names; the first is the default): tensor '
                        '(uniform, nonuniform or auto cells plus refinements), triangles (2D) or tetrahedra (3D). Each '
                        'physics runs on one '
                        '(PhysicsSpec.mesh); see mesh. A legacy "mesh" object (one MeshSpec) loads as [that mesh]; '
                        'ModelSpec(mesh=...) and spec.mesh in scripts mean meshes[0].',
    'ModelSpec.solvers': 'Solver nodes (SolverSpec), each a solver type with its settings, used by the physics roles '
                         'that name it in PhysicsSpec.solvers; [] = every physics on Automatic (the default solver of '
                         'each role). A node no physics uses is a warning.',
    'ModelSpec.solver_defaults': 'Model-wide solver choices (SolverDefaultsSpec).',
    'SolverSpec.name': 'Identifier, unique among solvers; PhysicsSpec.solvers refers to it.',
    'SolverSpec.type': 'Registered solver type: pcg, line_block, sparse_direct, arpack_shift_invert, block_eigen, '
                       'explicit_kernels (see solvers: roles, settings and which physics use them).',
    'SolverSpec.settings': 'Values of the solver type settings by name (see solvers); missing keys take the defaults.',
    'SolverDefaultsSpec.backend': (
        'auto (default) | gpu | cpu: where the run computes (api check / run backend=, CLI --backend override it); '
        'auto = gpu when cupy is installed, else cpu. cpu needs every physics type to list it in its backends (else '
        'a validation error per physics) and every solver to fit it (explicit_kernels and sparse_direct cusolver_qr '
        'do not); on cpu the device memory estimate counts against the host RAM.'),
    'SolverDefaultsSpec.precision': (
        "auto (default) | single | double | mixed | half_storage: model-wide solver precision. auto = each solver's "
        'own default (pcg double, explicit_kernels single, ...). Otherwise every role solver whose type and role '
        'offer it takes it, unless its solver node sets its own precision; the others keep their default (a '
        'validation info names them), e.g. double makes pcg and the time steppers double (sparse_direct / '
        'arpack_shift_invert / banded are double anyway); mixed reaches only pcg nodes, Automatic pcg of heat, '
        'electric_currents, electrostatics and magnetostatics, and line_block / block_eigen nodes. A pcg node with '
        'preconditioner multigrid and no own precision fails with mixed. check.json / summary.json solvers record '
        'the precision each role resolved to.'),
    'SolverDefaultsSpec.memory_check': (
        'error (default) | warning: what a memory estimate over the budget does (the GPU estimate at its peak, cuDSS '
        'factors included, against the GPU budget; the host estimate against the available RAM; also per sweep value '
        'and refinement level). error refuses the model before the build; on triangle / tetrahedron meshes the estimate '
        'only warns until the mesh is built, then the built element count decides (refused before meshing only when '
        'the mesh itself cannot fit in the available RAM); warning builds '
        'and runs it with a validation warning, for a model whose estimate is known to be high (cuDSS fill can only '
        'be modelled). During the run the direct solvers check their own estimate before they factorise. MUMPS and '
        'PARDISO: against 80 % of the available RAM; error refuses, warning warns and goes on, and the computer may '
        'then swap to disk or the system may stop the program. cuDSS: against 80 % of the free GPU memory; warning '
        'goes on up to all of it, more is refused either way, because it could only fail. A refused factor of an '
        "Automatic solver falls back to SuperLU, one of a chosen solver raises. The GPU pool limit always raises "
        'OutOfMemoryError. A model or run stopped by nothing but too little free memory raises a NotEnoughMemoryError '
        "(section 'Python API'; the command line ends with exit code 3)."),
    'SolverDefaultsSpec.model_check': (
        'error (default) | warning: what a refusal of a model that could still be computed does. The message of every '
        'such refusal ends with this override; one that does not mention it cannot be overridden. Examples: negative '
        'or non-passive circuit elements, a law outside its range of validity, an explicit coupling step beyond its '
        'stability limit, a cubic crystal in an axisymmetric model, a force on a body that crosses a periodic cut (the '
        'force of one period, torque NaN), physics that disagree on a mirror plane or azimuthal order, a measured '
        'curve beyond the model curve it is fitted to, an applied field of the H formulation that no face or periodic '
        'cut can carry as drawn. error stops at the check, the build or the read; warning runs the model and reports, '
        "once per run (of a sweep too) in the log and summary()['warnings'], what is computed instead and what may be "
        'wrong with the result. '
        "A param listed with 'refused unless ... with model_check' has such a soft range inside its limits. "
        'Everything else validation refuses, such as a missing reference or a value beyond its limits, stays an '
        'error.'),
    'SolverDefaultsSpec.subpixel_smoothing': (
        'false (default) | true: anisotropic permittivity averaging at material interfaces (Kottke / Farjadpour): in '
        'cells two materials share, E_z and the component along the interface see the mean eps, the component '
        'across it the harmonic mean, from fill fraction and normal sampled once at build (64 x 4 and 4 x 64 per '
        'cell); reapplied after every eps change, so thermo-optic and other eps couplings keep working. Honoured by '
        'em_fdtd_ez / _hz, em_fdfd_ez / _hz (polar grids too, where a dented rim, or a circle whose radius falls '
        'inside a cell, is a staircase without it), em_modes and em_fdtd_3d outside an optimization study (mode ports '
        'included); every other physics ignores it (validation info). em_fdtd_3d: exact for vertical walls of z '
        'prisms, tapers and spheres smoothed per layer (staircased along z), prism tops / bottoms sampled at 16 '
        'heights per half cell; the face eps cost 2 bytes per cell; its setting interface_tensor adds the '
        'off-diagonal part of the average on oblique and curved interfaces. Averaged is the background eps, in the '
        'frequency-domain types with the chi(omega) of undamped poles (gamma 0: the library *_dispersive entries); '
        'sigma_e, mu_r and other Drude / Lorentz poles keep their cell membership, and expression-defined eps jumps '
        'inside one material stay staircased. Second order on curved E_z interfaces; on slanted H_z interfaces '
        'better than staircasing, not second order.'),
    'SolverDefaultsSpec.conformal_boundaries': (
        'false (default) | true: curved walls at their drawn position instead of staircased (located once at build). '
        'em_fdtd_ez / _hz pec_domain: E_z = 0 at the exact wall distance along each link into a PEC cell; H_z '
        '(Dey-Mittra) from the free face lengths and area of each cut cell, only faces wholly in the metal PEC; each '
        'corrected cell is limited to stay stable at the unchanged time step (a very small cut is then partly '
        'staircased). Their Drude / Lorentz poles: each pole current is weighted by the share of its control area '
        'inside the drawn material instead of 0 / 1 (the Courant check uses the shares); the background eps keeps '
        'the cell mask (subpixel_smoothing averages it). em_fdfd_ez / _hz pec_domain: the same wall distances and '
        'free lengths / area (fractions >= 0.02), the operator stays reciprocal; mode ports, sources and FDFD poles '
        'keep the cell mask. laminar_flow: linear interpolated (Bouzidi) bounce-back at the drawn solid wall (a '
        'material is solid when most of its cells have viscosity 0); outer faces keep their face rules. heat, '
        'electric_currents, electrostatics (cut cells): held values on object perimeters (temperature / voltage, '
        'fixed_temperature_domain, terminal) sit on the drawn outline (Shortley-Weller, t >= 0.02); walls of '
        'non-conducting materials (most cells conduct neither) get fractional face apertures and merged cut cells '
        '(>= 0.02), re-located when the conducting cells change (k(T), sigma(T)); perimeter heat_flux / '
        'current_density / surface_charge feed value x outline chord into the owning cell, convection loses h L / '
        '(1 + h delta / k_n). em_modes pec_domain: Dey-Mittra on the projected Yee cell (fractions >= 0.02). '
        'em_fdtd_3d pec_domain (3D): Dey-Mittra H faces from the free lengths of their four E edges over their free '
        'area, floored for stability at the time step. Otherwise 2D Cartesian only; heat / potential also (r, z) and '
        'polar / spherical domains (links across an angle_wrap seam stay staircased); every other physics ignores it '
        '(validation info). Features thinner than 1/16 of a cell face, or that no cell centre sees, stay invisible.'),
    'ModelSpec.study': 'What to compute (StudySpec): study type, its settings, stored fields and an optional sweep.',
    'ModelSpec.derived_values': 'Numbers computed from the results (DerivedValueSpec), reported in summary.json '
                                'derived at the end of the run (with derived_reference / derived_error when they have '
                                'a reference). Not only the final state: every one without a source is also evaluated '
                                'at every output time or wavelength, as curves in summary.json derived_series, and '
                                'with over_time its largest or smallest value over every time step, or the time it '
                                'reaches a level, is kept.',
    'ModelSpec.analytic_curves': 'Analytic curves (AnalyticCurveSpec) the GUI draws dashed over a simulated curve '
                                 '(a feature result, the sweep plot or a line profile); figures=True draws them '
                                 'into the feature result figures and adds figures/curve_<name>.png per line curve '
                                 'and figures/<key>_vs_<x_column or row>.png per table target. They do not change '
                                 'the run.',
    'ModelSpec.derived_curves': 'Curves (DerivedCurveSpec) computed after the run from 1D feature results, e.g. '
                                'several spectra on one plot, a sum or ratio of results or a result scaled to '
                                'physical units; shown in the GUI Derived curves tab, in summary.json derived_curves '
                                'and with figures=True in figures/derived_<plot>.png. They do not change the run.',
    'ModelSpec.app': 'Optional app over the model (AppSpec; null = none): an interactive page with menus, '
                     'sliders and number inputs for the parameters a user sets, and the values, field images and '
                     'curves shown back. python -m open_sol app <model> runs it headless '
                     '(--set, --html for a self-contained page over an input grid). It does not change the run.',
    'ParameterSpec.name': 'Identifier; not a reserved expression name (function, constant, x, y, z, t, value) '
                          'nor a physics field name.',
    'ParameterSpec.expression': 'Number or expression of other parameters and constants, e.g. "550*nm"; it must '
                                'evaluate to a finite number.',
    'ParameterSpec.description': 'Free text, e.g. the meaning and unit.',
    'DomainSpec.size_x': 'Width of the physical domain in m (> 0), x from 0 to size_x. A uniform mesh has ceil(size_x '
                         '/ dx) cells, so the meshed window (Domain.physical_extent) can be one cell wider; EM PML '
                         'cells lie outside. Polar / spherical: the radial depth in m, r from radius_min to '
                         'radius_min + size_x (exact: dr = size_x / ceil(size_x / dx)).',
    'DomainSpec.size_y': 'Height of the physical domain in m (> 0), y from 0 to size_y (window rounding as size_x). '
                         'Polar / spherical: the angle span in rad (polar <= 2 pi; spherical angle_min + size_y <= '
                         'pi). null = a 1D model, invariant in both other directions: cartesian = a '
                         'slab along x (totals per m^2), polar = a cylinder, r from radius_min (per m of length; '
                         'geometry planar), spherical = a sphere (whole shells; geometry axisymmetric); size_z, '
                         'angle_min and angle_wrap stay unset; only types whose dimensions include 1 (heat, '
                         'electric_currents, electrostatics, membrane, beam, ...). Drawn on the x axis (y = 0): objects select the cells '
                         'whose centres (x, 0) they hold, so the interval from a to b is a rectangle from x0 = a to '
                         'x1 = b whose y range holds 0 (y0 = -1, y1 = 1; its height means nothing), points sit and '
                         'line curves run on y = 0; outer faces x_lo / x_hi only (x_lo at r = 0: no area). Mesh: uniform at dx, or graded by a mesh axis x entry '
                         '(no axis y, object refinements or auto mode). Fields are (nx, 1); the Automatic linear '
                         'solver is banded.',
    'DomainSpec.coordinates': (
        "cartesian (default) | polar | spherical: the in-plane grid of a 2D model. polar = (r, phi) cells, x = r cos "
        "phi, y = r sin phi about the origin (planar per unit z, every physics with geometry 'planar'); spherical = "
        '(r, theta) cells of the meridional half plane, x = r sin theta the distance to the rotation axis y, y = r '
        "cos theta (every physics with geometry 'axisymmetric', whole shells). Circles about the origin, annuli, "
        'spheres, shells and cones (theta = const) are conformal; other shapes staircase on the cell centres '
        '(em_fdfd_ez / _hz: their permittivity is averaged with solver_defaults.subpixel_smoothing). Outer '
        'faces: x_lo / x_hi = the inner / outer arc (r = 0: no area), y_lo / y_hi = the rays at angle_min / '
        'angle_min + size_y (spherical theta = 0 / pi: the axis, no area); insulated by default (a full 2 pi disk '
        'keeps a cut unless angle_wrap joins them). Only types whose coordinate_grids include polar (heat, '
        'electric_currents, electrostatics; polar only: em_fdfd_ez / _hz; 3D: heat); k_xx / k_yy (sigma_dc_*, '
        'eps_dc_*) are the radial / angular components and *_xy is refused; object perimeter flux '
        'features (heat_flux, convection, current_density, surface_charge) weight each exposed face by its metric '
        'area (2D; refused in 3D sectors and 1D); '
        'conformal_boundaries applies on 2D grids too (heat, potential). Mesh: uniform at dx radially and along the '
        "outer arc (angle cells = ceil(size_y r_max / dx)); nonuniform: mesh axis 'x' bands / edges / segments (in r "
        "- radius_min) grade the radius, axis 'y' edges / segments (rad) the angle; object refinements and mode 'auto' "
        'are refused. em_fdfd_ez / _hz: bc_x_hi cpml adds the absorbing ring outside r_max, bc_x_lo pec / pmc (pmc at '
        'radius_min 0), the rays pec / pmc / symmetric / antisymmetric, or periodic with angle_wrap periodic: then one '
        'sector 2 pi / N with bloch_ky = the azimuthal order m carries exp(-j m 2 pi / N) per sector; point_source, '
        "field_probe, pec_domain and resonance_table work there, every other feature is refused. Fields come as a "
        "containing-cell image over the sector's box (NaN outside), _x / _y "
        'components radial / angular; derived values integrate over the exact sector areas / shell volumes. With '
        'size_y null: a 1D slab / cylinder / sphere (see size_y). polar with size_z set = a 3D cylindrical (r, phi, '
        'z) sector (symmetry 2.21; heat only): z along the axis (uniform at dx, or graded by a mesh axis z entry), '
        'z_lo / z_hi the end faces, geometry z params as in Cartesian 3D (masks on the drawing-plane centres per '
        'cross-section), k_zz axial; fields are z cuts only (plane x / y, stored x / y cuts and 3D segment line '
        'curves refused), derived values integrate over r_c dr dphi dz; Session.volume gives (r, phi, z) centres.'),
    'DomainSpec.radius_min': 'Polar / spherical: r of the x_lo face in m (>= 0; 0 = the origin is in the domain, a '
                             'face without area). Ignored (warning) on a Cartesian grid.',
    'DomainSpec.angle_min': 'Polar: phi of the y_lo face in rad (from +x toward +y); spherical: theta of the y_lo face '
                            'from the +y rotation axis (>= 0). Ignored (warning) on a Cartesian grid.',
    'DomainSpec.angle_wrap': (
        'Polar only: none (default) | periodic | antiperiodic. periodic joins the y_hi ray to the y_lo ray: a full 2 '
        'pi annulus or disk without a cut, or one C_N sector of size_y = 2 pi / N whose sources and conditions share '
        'the symmetry (warning when 2 pi / size_y is not whole). antiperiodic = u changes sign across the wrap (Bloch '
        'phase pi; needs an even N = 2 pi / size_y, else an error): sources alternating in sign between sectors. heat, '
        'electric_currents and electrostatics have these two phases only. em_fdfd_ez / _hz take any whole number of '
        'waves around the ring: angle_wrap periodic, bc_y_lo / bc_y_hi periodic and bloch_ky = the azimuthal order m '
        'give the phase exp(-j m size_y) from sector to sector (antiperiodic is refused there: use bloch_ky). '
        'y_lo / y_hi are then no boundary (features selecting them: error). Exact in the finite-volume operator; '
        'anchoring counts loops through the wrap (an antiperiodic loop anchors on its own).'),
    'DomainSpec.size_z': 'null (default) = a 2D model; a length in m (> 0) makes it 3D, z from 0 to size_z: the xy '
                         "layout is extruded over each object's z0..z1 (layer stack), the outer faces gain z_lo / "
                         'z_hi and only physics types whose dimensions include 3 are allowed. z cells: uniform at dx, '
                         "or graded by the refinements' z extents (see mesh mode).",
    'GeometrySpec.name': 'Identifier, unique among geometry objects and selections (one namespace); not '
                         f"{', '.join(RESERVED_ENTITY_NAMES)}.",
    'GeometrySpec.kind': f"Geometry kind: {', '.join(GEOMETRY_KINDS)} (see geometry).",
    'GeometrySpec.params': 'Values of the kind params by name (numbers or parameter expressions, lengths in m); '
                           'missing keys take the defaults.',
    'SelectionSpec.name': 'Identifier in the namespace shared with geometry objects.',
    'SelectionSpec.kind': f"Entity kind of the selection: {' | '.join(SELECTION_KINDS)}.",
    'SelectionSpec.entities': 'Entity names: geometry objects, other selections of the same kind, outer faces '
                              '(boundary) or all (domain). interface: domain objects (their outlines; composites: '
                              'the outline of the result).',
    'SelectionSpec.side': "Kind 'interface' only: 'inside' | 'outside' = the side of the outline its fields are read "
                          "from; '' for the other kinds. An interface selection (2D models incl. polar / spherical; "
                          'not 3D) is the outline of each listed object, sampled every half finest cell (parts on '
                          'the window edge skipped); each sample reads its side 1.5 and 2.5 local cells deep along '
                          'the outward normal from least-squares planes through 4 x 4 blocks of side cells (no '
                          'average mixes materials), extrapolated linearly onto the outline: exact for fields linear '
                          'on the side, error ~1.9 (k_n h)^2 for a wave of normal wavenumber k_n; a side thinner than '
                          '~4 cells gives no samples (a polar block does not cross an angle_wrap seam). Derived values '
                          'reduce the samples (DerivedValueSpec.selection), line curves read them '
                          '(AnalyticCurveSpec.interface): normal components one-sided (E_n jumps by eps_2 / eps_1), '
                          'tangential ones continuous.',
    'MaterialSpec.name': 'Identifier, unique among materials.',
    'MaterialSpec.library': 'Library material name (see materials), or null / "" for none.',
    'MaterialSpec.properties': 'Material properties of the present physics types {name: number or expression}, '
                               'overriding the library values (see materials).',
    'MaterialSpec.dispersion': 'EM dispersion poles [{"model": "drude" | "lorentz" | "nk_fit", ...}], plus at most '
                               'one {"model": "crystal", ...} entry (elastic / piezoelectric crystal data, not a '
                               'pole); a drude / lorentz pole with "axis": "x" | "y" | "z" acts on that permittivity '
                               'entry alone; null, [] and a list: see materials.',
    'MaterialSpec.selection': 'Domain entities the material covers (all = a background material, PML included: see '
                              'materials); an empty list assigns it nowhere (warning).',
    'PhysicsSpec.name': 'Instance name (identifier) used in field names <name>_<field>, stored fields '
                        '<name>.<component> and couplings; usually the default instance name of the type.',
    'PhysicsSpec.type': 'Registered physics type name (see the physics type sections).',
    'PhysicsSpec.settings': 'Values of the physics type settings by name; missing keys take the defaults.',
    'PhysicsSpec.features': 'Features (FeatureSpec) of this physics: sources, probes, monitors, boundary and '
                            'domain conditions.',
    'PhysicsSpec.every': 'Stride in runner ticks (int >= 1): the physics steps on every n-th tick over n * '
                         'dt_sync, dt_sync being the smallest dt_limit of all physics (EM: its Courant step). EM must '
                         'use 1; heat coupled to EM typically a few hundred.',
    'PhysicsSpec.solvers': 'Solver role (stepper, linear, shifted, eigen) -> SolverSpec name; a missing role = '
                           'Automatic. The roles of each physics type and their Automatic types: see solvers. A misfit '
                           '(role, operator, precision) is an error; a role the study does not use is a warning.',
    'PhysicsSpec.mesh': 'Name of the MeshSpec this physics runs on; "" = the first mesh (ModelSpec.meshes[0]). '
                        'Physics on different meshes exchange data only through couplings whose type transfers across '
                        'meshes (see mesh).',
    'FeatureSpec.name': 'Identifier, unique within its physics; its result key is <physics>.<feature>.',
    'FeatureSpec.type': 'Feature type of the physics type (see its Feature sections).',
    'FeatureSpec.selection': 'Entities of the selection kind of the feature type (domain, boundary, point or line '
                             'entities).',
    'FeatureSpec.params': 'Values of the feature type params by name; missing keys take the defaults.',
    'FeatureSpec.enabled': 'false leaves the feature out of validation and build; it stays in the model.',
    'CouplingSpec.name': 'Identifier, unique among couplings.',
    'CouplingSpec.type': 'Registered coupling type name (see the coupling type sections).',
    'CouplingSpec.source': 'Name of the physics instance whose field is read.',
    'CouplingSpec.target': 'Name of the physics instance whose source slot is written; two enabled couplings '
                           'writing the same target slot are an error.',
    'CouplingSpec.every': 'Transfer stride in runner ticks (int >= 1); null = the larger every of the source and '
                          'target physics.',
    'CouplingSpec.params': 'Values of the coupling type params by name; missing keys take the defaults.',
    'CouplingSpec.enabled': 'false leaves the coupling out of validation and build.',
    'MeshSpec.name': 'Identifier, unique among meshes; PhysicsSpec.mesh names it; issues of the mesh sit at node '
                     '["mesh", name].',
    'MeshSpec.refinements': 'Local refinements (RefinementSpec), used in nonuniform and auto modes (triangles / gmsh '
                            'tetrahedra: maximum element sizes in / along / at the object, gmsh tetrahedra also '
                            "along its edges or at its surface only (where); builtin tetrahedra: tensor bands, "
                            'per-axis sizes included).',
    'RefinementSpec.object': 'Geometry object whose region is refined (domain object, line or point; an input of a '
                             'composite by its own name or as <composite>.<part>, which in an array means every copy).',
    'RefinementSpec.dx': 'Target cell size in m in that region; it applies only when finer than the base size.',
    'RefinementSpec.margin': 'Distance in m around the object that is refined too (3D: along z as well); null = 3 '
                             '* the axis cell size.',
    'RefinementSpec.dx_x': 'Cell size in m along x only (anisotropic refinement); null = dx. A value >= the base '
                           'size leaves x unrefined, e.g. for a waveguide crossing the domain along x.',
    'RefinementSpec.dx_y': 'Cell size in m along y only; null = dx (see dx_x).',
    'RefinementSpec.dx_z': 'Cell size in m along z only (3D models); null = dx (see dx_x). dx_x / dx_y / dx_z: '
                           'tensor meshes and builtin tetrahedra only.',
    'RefinementSpec.automatic': 'true = filled in from the auto-mode sizes (the GUI writes it when a mesh leaves '
                                'auto mode, with dx = the auto base size); auto mode ignores such refinements and '
                                'computes its own, so switching back to auto recalculates them. Default false.',
    'RefinementSpec.where': "Where dx applies: 'inside' (default) = in the object; 'edges' = along the edges of its "
                            'primitives (box 12 edges, z cylinder 2 rims, composite: every input, hole rims '
                            "included; the physics' edge sizes path); 'surface' = at its surface only, dx + (max_ratio "
                            '- 1) x |distance to the surface| on both sides (composites: the composite surface, a '
                            "hole's inside stays coarse). 'edges' / 'surface': tetrahedron meshes with mesher gmsh "
                            f'only (validation error elsewhere). There {GMSH_SIZES_TEXT}; validation warns.',
    'MeshSpec.axes': 'Per-axis options (MeshAxisSpec, at most one per axis), used in nonuniform and auto modes '
                     '(tensor meshes and builtin tetrahedra).',
    'MeshSpec.size_points': 'Element-size sources in m: [x, y, h] on triangles, [x, y, z, h] on tetrahedra (h > 0, '
                            'mesher gmsh only: refused with builtin tetrahedra), each growing by max_ratio with the '
                            'distance like an object size. Every value is a number or an expression of the '
                            "parameters, e.g. ['R_disk', 'z_disk', '30*nm'], so the points move with the drawing; "
                            'a point may lie anywhere. Adaptive mesh refinement appends numbers to an adapted '
                            'triangle mesh (convergence report adapted_meshes). [] = none.',
    'MeshSpec.face_sizes': 'Tetrahedra only: element sizes near plane faces (MeshFaceSizeSpec), every mode; gmsh: a '
                           'size field over the face rectangle; builtin: a band [c - distance, c + distance] across '
                           'the whole face plane (the plane an element face). [] = none.',
    'MeshFaceSizeSpec.entity': "Outer face ('x_lo' ... 'z_hi') or a domain object (its bounding-box faces, clipped to "
                               'the window).',
    'MeshFaceSizeSpec.size': 'Element size in m at the face (> 0; not below a set h_min); applies only below dx.',
    'MeshFaceSizeSpec.face': "Objects: one bounding-box face ('x_lo' ... 'z_hi'), '' = all six; outer faces: ''.",
    'MeshFaceSizeSpec.distance': 'Half-thickness in m (>= 0) of the band held at size; beyond it the size grows by '
                                 'max_ratio up to dx.',
    'MeshSpec.boundary_layers': "Triangles and tetrahedra with sweep_axis 'z' (in the triangle footprint, so along "
                                'vertical side walls over the whole height), mesher builtin: graded layers of '
                                'stretched elements along chosen sides (MeshBoundaryLayerSpec), for skin layers and '
                                'boundary layers of thin regions. The layer rows are fixed nodes the Delaunay '
                                'refinement leaves alone; choose first, growth and layers so the last layer is about '
                                'the element size along the side (else the elements above it stay flat). Layered '
                                'sides keep the node spacing of the size field along them. Fails loudly (model '
                                'error) when layers fold over (a concave side tighter than their thickness), overlap, '
                                'cover other geometry or are crossed by a side. Open chain ends follow a side that '
                                'leaves the end towards the layers within 60 deg of the normal (that side is split at '
                                'the layer heights); corners inside a chain turn by at most 120 deg. Mirror meshes '
                                '(mirror_x / mirror_y) layer symmetrically: an object entry also layers its mirror '
                                'image, outer faces of a mirror axis need equal entries on lo and hi. Refined levels '
                                '(mesh refinement studies) scale first with the sizes. [] = none.',
    'MeshBoundaryLayerSpec.entity': "Outer face ('x_lo' ... 'y_hi'; layers into the window) or a domain object (its "
                                    'boundary: every side, or the sides on one bounding-box face).',
    'MeshBoundaryLayerSpec.first': 'Thickness in m (> 0) of the layer on the side; e.g. a tenth of the skin depth.',
    'MeshBoundaryLayerSpec.growth': 'Thickness ratio of consecutive layers, in [1, 3] (1 = equal layers).',
    'MeshBoundaryLayerSpec.layers': 'Number of layers, 1 .. 60; total thickness first (growth^layers - 1) / '
                                    '(growth - 1).',
    'MeshBoundaryLayerSpec.side': "Objects: 'inside' (into the object, e.g. a conductor's skin) or 'outside'; outer "
                                  "faces: 'inside'.",
    'MeshBoundaryLayerSpec.face': "Objects: one bounding-box face ('x_lo' ... 'y_hi': the object's sides lying on it, "
                                  "e.g. the long sides of a strip), '' = every side; outer faces: ''.",
    'MeshAxisSpec.axis': "'x', 'y' or 'z' (z only in 3D models).",
    'MeshAxisSpec.max_ratio': 'Maximum growth ratio of this axis (> 1; also its PML ramp); null = the mesh '
                              'max_ratio.',
    'MeshAxisSpec.bands': 'Coordinate bands (MeshBandSpec) refined along this axis only, without a geometry object.',
    'MeshAxisSpec.edges': 'Custom cell edges in m (numbers or parameter expressions), increasing within [0, size]; 0 '
                          'and the size are added when missing. They replace the graded cells of this axis '
                          '(refinements and bands are then ignored along it); give edges or segments, not both.',
    'MeshAxisSpec.segments': 'Custom cells as consecutive pieces (MeshSegmentSpec) from 0 to the axis size; they '
                             'replace the graded cells of this axis like edges.',
    'MeshBandSpec.lo': 'Band start in m along the axis.',
    'MeshBandSpec.hi': 'Band end in m (> lo).',
    'MeshBandSpec.dx': 'Cell size in m inside the band; applies only when finer than the base size (graded ramps '
                       'outside, as for refinements).',
    'MeshSegmentSpec.cells': 'Number of cells of the piece (whole number >= 1).',
    'MeshSegmentSpec.end': 'End of the piece in m (it starts at the previous end, the first at 0); null = the axis '
                           'end (last piece only).',
    'MeshSegmentSpec.profile': "'uniform' (equal cells), 'geometric' (constant growth from the start, last / first "
                               "cell = ratio; < 1 shrinks toward the end) or 'tanh' (two-sided clustering toward "
                               'both ends of a gap, centre / end cell = ratio >= 1).',
    'MeshSegmentSpec.ratio': 'Size ratio of the profile (see profile); 1 = uniform.',
    'StudySpec.type': 'Registered study type name (see the study type sections).',
    'StudySpec.settings': 'Values of the study type params by name; missing keys take the defaults.',
    'StudySpec.solved_physics': "Physics the study solves itself, e.g. ['membrane']; the others run first as "
                                'stationary background physics (couplings from them into the listed ones allowed). [] '
                                "= every physics whose solver has the study's solve. frequency_domain, mode_analysis, "
                                'eigenfrequency, frequency_response, optomechanics and quantum_noise only.',
    'StudySpec.stored_fields': "Output fields stored in snapshots, as 'physics.component' (e.g. 'em.ez'); [] "
                               '(default) = every output field (primary first) but the ones derived on request '
                               '(principal stresses, ...: name them to store them); snapshots past 1 GB keep only the '
                               'final state.',
    'StudySpec.sweep': 'Optional parameter sweep (SweepSpec): one build and run per value of one parameter; null = no '
                       "sweep. A number or curve over its points (slope, threshold, fit): derived values with the source "
                       "'sweep', derived curves with 'sweep:NAME' inputs. "
                       'For more than one parameter, or named cases, use parameter_study. run --jobs auto runs '
                       'the values in parallel on the CPU.',
    'StudySpec.parameter_study': 'Optional parameter study (ParameterStudySpec): one build and run per set of several '
                                 'parameters (named cases, a grid or a list of values, random samples of their '
                                 'tolerances); reports every run, the spread of every derived value and which runs '
                                 'pass its limits (summary parameter_study). null = one run. Any study type but '
                                 'optimization; no adaptation or estimation; parity_sectors run every '
                                 'sector per set. With study.sweep too every set runs the whole sweep, and the '
                                 "table has the derived values with the source 'sweep' (a threshold voltage per gate "
                                 'length). run --jobs auto runs the sets in parallel on the CPU.',
    'ParameterStudySpec.parameters': 'Varied parameters (VariedParameterSpec, >= 1), every one that a case sets; for '
                                     'named cases [{"name": "t_ins"}, ...] is enough. A run sets them as numbers; '
                                     'parameters depending on them follow. Nominal = the value in the model.',
    'ParameterStudySpec.method': "'monte_carlo' (independent random samples), 'latin_hypercube' (random samples, one "
                                 'in each of n intervals of equal probability per parameter: means converge faster), '
                                 "'corners' (named cases: one run per entry of corners; with corner_sigma also every "
                                 "combination of +-k sigma), 'grid' (every combination of the parameters' values, the "
                                 'last parameter fastest: list geometry parameters first, runs with one geometry '
                                 "share its element mesh) or 'list' (run k takes value k of every parameter).",
    'ParameterStudySpec.samples': 'monte_carlo / latin_hypercube: random runs (integer >= 2; a correlated '
                                  'latin_hypercube at least the number of parameters + 2). A yield of 100 runs '
                                  'is known to about +-10 %, of 1000 to +-3 %.',
    'ParameterStudySpec.seed': 'Seed (integer >= 0) of the samples: the same seed gives the same samples; with '
                               'monte_carlo more samples extend the first ones. Every sample is stored in the results.',
    'ParameterStudySpec.correlations': "[[parameter, parameter, coefficient in [-1, 1]], ...] of the random samples; "
                                       'pairs not listed are independent. The coefficient is that of the normal '
                                       'variables behind the parameters (Gaussian copula): of the values themselves '
                                       'for two normal parameters, close to it for the others. latin_hypercube '
                                       'reaches it approximately (rank reordering keeps the intervals). '
                                       'Contradicting coefficients (no positive semidefinite matrix) are refused.',
    'ParameterStudySpec.corners': "Method 'corners': named cases (CornerSpec), each a name and the values of several "
                                  'parameters: designs or variants to compare, operating points, worst cases and '
                                  'process corners. E.g. {"name": "foam_20mm", "values": {"t_ins": "20*mm", "k_ins": '
                                  '0.04}}.',
    'ParameterStudySpec.corner_sigma': "method 'corners': k > 0 also runs all 2^n combinations of +-k sigma of the n "
                                       'parameters (labels such as "w- t+"); more than 8 parameters are refused '
                                       '(model_check). null = the named corners only.',
    'ParameterStudySpec.limits': 'Pass or fail: limits of derived values (ResultLimitSpec), e.g. {"result": '
                                 '"heat_loss", "upper": 10}. The report says per run whether it is within all of '
                                 'them (within_limits) and the share of the runs within each and all (the yield).',
    'ParameterStudySpec.nominal_run': 'true (default): samples and corners first run the nominal values (label '
                                      "'nominal'; in no statistic; if it fails the study stops). grid / list: unused.",
    'ParameterStudySpec.reuse_build': 'true: build once and run every set on that build, as SweepSpec.reuse_build '
                                      'and with its rules for every varied parameter. false (default): one build per '
                                      'set (sets with the same geometry keep the element mesh).',
    'ParameterStudySpec.keep_fields': 'true (default): every run keeps its stored snapshots, so that the run page, the '
                                      'GUI and Results.run_results(name) show each design with its own geometry and '
                                      'mesh. Of more than 40 runs only 40 evenly chosen ones do, the first and last '
                                      'included (the log names it; parameter_study kept_fields lists them); past 1 GB '
                                      "in total only each run's final snapshot (a warning). false: the last run only.",
    'VariedParameterSpec.name': 'Model parameter name (ParameterSpec.name).',
    'VariedParameterSpec.distribution': "'normal' (spread = standard deviation), 'uniform' (nominal +- spread), "
                                        "'truncated_normal' (normal cut at lower / upper) or 'lognormal' (always "
                                        'positive; nominal = median, spread = standard deviation of the value).',
    'VariedParameterSpec.spread': 'Width of the distribution (> 0; number or expression): sigma, uniform: half width. '
                                  "Needed by the random methods and by 'k sigma' corners.",
    'VariedParameterSpec.relative': 'true: spread is a fraction of |nominal| (0.02 = 2 %). false (default): in the '
                                    "parameter's unit.",
    'VariedParameterSpec.lower': "truncated_normal: lowest value (number or expression) or '-3 sigma' (that many "
                                 'spreads from the nominal value); null = not cut there.',
    'VariedParameterSpec.upper': "truncated_normal: highest value or '3 sigma'; null = not cut there.",
    'VariedParameterSpec.values': "methods 'grid' / 'list': the values (numbers or expressions).",
    'CornerSpec.name': "Label of the run (unique, not 'nominal').",
    'CornerSpec.values': "{parameter: number, expression or 'k sigma'}: 'k sigma' = the value that k standard "
                         'deviations of a normal variable correspond to in probability (nominal + k spread for a '
                         'normal, inside the interval for a uniform or cut one); parameters left out stay '
                         'nominal, so {} is the model as it is.',
    'ResultLimitSpec.result': 'Derived value (DerivedValueSpec.name).',
    'ResultLimitSpec.lower': 'Smallest accepted value (number or expression of the base parameters); null = no limit.',
    'ResultLimitSpec.upper': 'Largest accepted value; null = no limit.',
    'StudySpec.stored_cuts': "3D models only: extra cut planes [axis 'x' | 'y' | 'z', position in m (number or "
                             'parameter expression)] each snapshot stores besides the mid-height z cut (window cell '
                             'containing the position; same fields and 1 GB limit), e.g. [["y", 1e-6]] for an xz cut. '
                             'Read with Results.snapshot_field(index, name, plane=(axis, position) or the cut index); '
                             'summary.json stored_cuts lists them. The figures, web pages and the summary show the '
                             'field on these planes; [] = none: on a z plane through the structure. A window one '
                             'cell thick along x or y always stores the cut of that layer too.',
    'StudySpec.cut_samples': '3D tetrahedron meshes only: points along the longest window side of the pictures of cut '
                             'planes (whole number above 96; null = the 96 every cut has). Pictures only: '
                             'FieldData.display of stored fields, web pages, figures, the GUI; field values keep '
                             'the 96, line curves and derived values read the solution, so no result changes. Cost '
                             'per cut grows as its square (400: about 1 s and 0.6 MB per field of a vector element '
                             'mesh); a plane too large for the memory is stored without its picture, with a warning.',
    'StudySpec.adaptation': 'Optional mesh refinement levels (AdaptationSpec): the study reruns on refined meshes '
                            'until a derived value converges; null = none. Only study types that support it; no sweep '
                            'or parity sectors.',
    'AdaptationSpec.target': 'Derived value name whose relative change between levels stops the refinement '
                             "(required unless delta_s is set; '' = delta_s alone).",
    'AdaptationSpec.method': "'adaptive' (error indicator marks where to refine: triangles and gmsh tetrahedra "
                             'locally, tensor meshes and builtin tetrahedra by bands along each axis, swept prisms '
                             'not at all; an element mesh needs a physics with an indicator of its own, e.g. heat, '
                             'heat_fluid, electric_currents, electrostatics, the solids, plate, shell, em_fdfd_3d) or '
                             "'uniform' (every mesh size x growth^(-1 / dimensions) per level).",
    'AdaptationSpec.delta_s': 'HFSS-style stop for physics with S matrices (em_fdfd_3d ports, frequency_domain): '
                              'converged when the largest |S_ij(level k) - S_ij(level k-1)| over every solved '
                              'frequency is <= delta_s (with a target: both must converge); null = off. Typical 0.01 '
                              '- 0.02; convergence rows report delta_s.',
    'AdaptationSpec.tolerance': 'Converged when |v_k - v_k-1| <= tolerance |v_k| (> 0).',
    'AdaptationSpec.max_levels': 'Levels after the model meshes (integer >= 1); reaching it unconverged warns.',
    'AdaptationSpec.growth': 'Cell / element count growth per level (> 1).',
    'AdaptationSpec.meshes': 'Mesh names refined ([] = every mesh the physics use).',
    'AdaptationSpec.max_cells': 'Stop before a level above this cell / element count (null = no cap; the memory '
                                'budget always applies).',
    'AdaptationSpec.anisotropic': 'Tensor meshes: refine x and y bands separately by the dominant indicator part '
                                  '(true) or both axes alike.',
    'AdaptationSpec.keep_levels': 'true: keep every level\'s snapshots, not only the last level\'s.',
    'StudySpec.estimation': 'Optional parameter estimation (EstimationSpec): the study reruns with the estimated '
                            'parameters until the weighted misfit of measured derived values and curves is least, then '
                            'once at the best point (summary estimation). null = one run. Any study type; no sweep or '
                            'adaptation; parity_sectors run every sector per evaluation. A geometry parameter remeshes '
                            'per evaluation (finite-difference noise): keep diff_step large or use nelder_mead.',
    'EstimationSpec.parameters': 'Estimated parameters (EstimatedParameterSpec, >= 1), set as numbers per evaluation; '
                                 'dependent parameters follow.',
    'EstimationSpec.targets': 'Measured derived values (EstimationTargetSpec); residual (model - value) / sigma.',
    'EstimationSpec.curves': 'Measured curves (EstimationCurveSpec); residual per point (model interpolated onto x - '
                             'y) / sigma.',
    'EstimationSpec.method': "'least_squares' (scipy TRF within the bounds, finite-difference Jacobian: n + 1 runs "
                             "per step; standard errors from J^T J) or 'nelder_mead' (bounded simplex for noisy "
                             'misfits; no standard errors).',
    'EstimationSpec.max_evaluations': 'Study runs of the search (integer >= 1; the final run at the best point is '
                                      'extra); reaching it ends the search at the best point so far.',
    'EstimationSpec.diff_step': 'least_squares: finite-difference step relative to each parameter scale (> 0; '
                                'default 1e-2: far above solver / mesh noise).',
    'EstimationSpec.tolerance': 'Stop when the cost and the step change by less than this (> 0; relative, nelder_mead: '
                                'absolute in the scaled parameters and the cost).',
    'EstimatedParameterSpec.name': 'Model parameter name (ParameterSpec.name).',
    'EstimatedParameterSpec.initial': "Start value (number or expression of the base parameters); null = the "
                                      "parameter's own value. Strictly between lower and upper; |initial| (else upper "
                                      '- lower, else 1) is the search scale.',
    'EstimatedParameterSpec.lower': 'Lower bound (number or expression); null = unbounded.',
    'EstimatedParameterSpec.upper': 'Upper bound (number or expression); null = unbounded.',
    'EstimationTargetSpec.derived': 'Derived value (DerivedValueSpec.name) compared with the measured value (parity '
                                    'sectors: the combined value).',
    'EstimationTargetSpec.value': 'Measured value (number or expression of the base parameters).',
    'EstimationTargetSpec.sigma': 'Measurement uncertainty (> 0, same unit); null = |value| (relative; 1 when value is '
                                  '0). Standard errors are absolute only when every target and curve gives sigma, else '
                                  'scaled by the reduced chi-square.',
    'EstimationCurveSpec.source': "Model curve: 'physics.feature:sample' of a 1D feature result (as a derived curve "
                                  'input) or a derived curve name.',
    'EstimationCurveSpec.x': "Measured abscissa values (source abscissa unit), inside the model curve's range (the "
                             'run fails otherwise).',
    'EstimationCurveSpec.y': 'Measured values, one per x.',
    'EstimationCurveSpec.sigma': 'Uncertainty: one number or expression (> 0), a list with one value per point, or '
                                 'null = the RMS of y.',
    'SweepSpec.parameter': 'Name of the parameter that takes each value.',
    'SweepSpec.values': "spacing 'list': numbers (or parameter expressions) the parameter takes, run in list order "
                        '(kept but unused for the other spacings).',
    'SweepSpec.spacing': "'list' (default: the values), 'linear' (count evenly spaced points from lower to upper) or "
                         "'log' (count geometrically spaced points; lower and upper non-zero, same sign).",
    'SweepSpec.lower': "spacing 'linear' / 'log': first value (number or parameter expression); may exceed upper "
                       '(a descending sweep).',
    'SweepSpec.upper': "spacing 'linear' / 'log': last value (number or parameter expression).",
    'SweepSpec.count': "spacing 'linear' / 'log': number of values including both end points (1 = lower only).",
    'SweepSpec.keep_fields': 'true (default): every sweep value keeps its snapshots (summary sweep snapshot_times / '
                             'snapshot_labels, results.npz sweep_snapshot/..., Results.sweep_field); past 1 GB in '
                             "total only each value's final snapshot (a warning). false: only the last value keeps "
                             'snapshots, earlier ones their derived values and results.',
    'SweepSpec.reuse_build': 'true: build once and run every value on that build. The swept parameter (and its '
                             'dependants) may then reach, with parameters only (no x / y / z / t), only: feature '
                             'values and physics settings whose help says so (loads, held values, voltages, doping, '
                             'wavelength of the frequency-domain EM types and of a harmonic_channel, bloch_k of '
                             'elastic solids and membranes, ...), material values (repainted; not on 3D tensor meshes, '
                             'not read by an FDTD, EME or em_fdfd_nonlinear type; of a frequency-domain EM type not '
                             'with poles in the material, a coupling on the physics or a feature writing its '
                             'permittivity), derived values, curves and study settings; any other use (geometry, mesh '
                             '(an auto mesh sized by the wavelength: give it wavelength_min), other '
                             'materials, dispersion, physics / solver / coupling settings, stored cuts), '
                             'time_dependent, optimization and parity_sectors are validation errors, as is a material '
                             'value an enabled coupling reads once and keeps (Curie law, Villari, magneto-elastic '
                             "law; with solver_defaults.model_check 'warning' every value is built). Each value reruns "
                             'from the previous state (nonlinear solids start Newton from it; summary sweep builds = '
                             '1); followed material values are range-checked per value, followed feature values and '
                             'settings only where their setter checks them. A physics that cannot rerun, or a loop of '
                             'couplings through a frequency-domain EM type, rebuilds per value (info). false '
                             '(default): one build per value.',
    'SweepSpec.continue_previous': 'true: hysteresis. Every value starts from the converged state of the value before '
                                   'it, with its displacement, plastic and creep strain, contact, friction and '
                                   'interface damage, and moves the loads, held values, temperatures and obstacle '
                                   'displacements from those of that value to its own in load_steps increments (never '
                                   'from the undeformed body, nothing extrapolated). The values run in list order and '
                                   'may turn back and repeat: [60, 80, 100, 80, 60] gives both branches of a snap '
                                   'disc. Where the equilibrium ends between two values the solid moves on to the '
                                   'state a slow, strongly damped body reaches, and a warning tells the value, the '
                                   'direction and the size of the jump. A value that fails breaks the branch: it and '
                                   'every later value are recorded as failed. Curves over the parameter keep the '
                                   'order of the sweep (sweep table: continued true). Needs a stationary study of '
                                   'nonlinear_solid / nonlinear_solid_3d; other physics in the model are solved anew '
                                   'per value. Refused: a parameter that reaches the geometry, a mesh, the domain or '
                                   'a material, warm_start, reuse_build, parity_sectors, adaptation. false (default): '
                                   'no value depends on another. To speed up an ordinary sweep use warm_start.',
    'SweepSpec.peak_value': "Name of a derived value whose extremum is searched ('' = off, default). After the sweep "
                            'values the sweep goes on by itself: each further value is placed where it tells most, '
                            'between the smallest and the largest sweep value, until the peak is known. The swept '
                            'parameter may be any one (wavelength, frequency, gap, angle). summary sweep peak: '
                            '{value_name, position and height (extremum of the curve), center, fwhm, q = |center| / '
                            'fwhm (a quality factor only for a wavelength or frequency), last_change (between the last '
                            'two fits), misfit (largest, share of the line height), line (numbers of the fitted line), '
                            'kind, shape, runs} or {value_name, error}: no peak in the range, one at its edge, two '
                            'lines that overlap or too few runs give status partial. With reuse_build each value costs '
                            'a solve. Python: find_peak.',
    'SweepSpec.peak_kind': f"peak_value: {' | '.join(map(repr, PEAK_KINDS))} (default 'max'; 'min' for a dip, such as "
                           'the transmission of a ring at resonance).',
    'SweepSpec.peak_shape': "peak_value: 'line' (default): one Lorentzian or Fano line on a straight background, "
                            'fitted by least squares (derived value operation fano_fit); it finds a line much narrower '
                            'than the steps of the sweep as long as its tails show in the values; at least '
                            f"{PEAK_START_VALUES['line']} sweep values. 'smooth': any single hump (parabolas around the "
                            'extremum); fwhm where the curve falls to half the maximum (null for a minimum or outside '
                            f"the range); at least {PEAK_START_VALUES['smooth']} sweep values, and no end may be the "
                            'extremum.',
    'SweepSpec.peak_tolerance': 'peak_value: the search ends when position, centre and width change by less than this '
                                'share of the width between two fits (0 .. 1, default 0.01).',
    'SweepSpec.peak_runs': 'peak_value: runs after the sweep values at most (default 20; a line usually takes 3 to 8).',
    'DerivedValueSpec.name': 'Identifier, unique among derived values; its key in summary.json derived.',
    'DerivedValueSpec.expression': 'source null: expression of parameters, x, y (3D: z), t and output fields '
                                   '(<physics>_<field>, or <field> when one physics alone provides it); over an '
                                   f"interface selection also {', '.join(INTERFACE_VARIABLES)} (outward unit normal "
                                   'of the outline, tangent = the normal turned +90 deg; polar / spherical: radial / '
                                   'angular components; they shadow parameters), e.g. "em_ex_re*normal_x + '
                                   'em_ey_re*normal_y". Operation \'expression\': one number of parameters, scalar '
                                   'outputs and t (no fields, x, y, z or selection), e.g. c_eff = "sqrt(N_int / '
                                   'rho_int)". With a source: an expression of the result sample names and '
                                   'parameters per sample, e.g. "power" or "1 - fraction_positive" (see Derived '
                                   'values). A weighted average: T*w(x, y) and w(x, y), e.g. '
                                   'exp(-(x**2 + y**2)/w0**2), each with operation integral, then their ratio with '
                                   'operation expression; also at every output time (derived_series). '
                                   'All may use the derived values listed before this one (evaluated in '
                                   'float64 in list order; NaN when they failed). Examples: stored electric energy '
                                   'W_E = integral of eps0_const*em_eps_r*em_e_intensity/4 (J/m in 2D); V = '
                                   'mode_volume of em_eps_r*em_e_intensity; Purcell F = 3/(4*pi**2)*(lam/n)**3*Q/V '
                                   'in 3D, (Q/(pi**2*V))*(lam/n)**2 for an E_z line emitter in 2D (twice that for '
                                   'H_z), lam and Q from a resonance_table source (operation at, at = the row); '
                                   'small-inclusion shift d_omega/omega = -alpha*E2_at/(2*eps0_const*eps_int) with '
                                   'E2_at = |E|^2 at the point (operation at), eps_int = integral of eps_r*|E|^2 and '
                                   'alpha [F m^2; 2D: F] = 4*pi*eps0_const*eps_b*a**3*(eps_s - eps_b)/(eps_s + '
                                   '2*eps_b) (sphere), eps0_const*(eps_s - eps_b)*area (2D rod, E_z), '
                                   '2*eps0_const*eps_b*area*(eps_s - eps_b)/(eps_s + eps_b) (2D rod, in-plane E).',
    'DerivedValueSpec.selection': 'Domain entities to reduce over; [] = the whole physical window; or exactly one '
                                  "'interface' selection: its one-sided outline samples (see SelectionSpec.side; "
                                  f"operations {', '.join(INTERFACE_OPERATIONS)}: mean / integral weighted by outline "
                                  'length, integral per unit z length, axisymmetric times 2 pi r). Must be [] with a '
                                  "source and for operation 'expression'.",
    'DerivedValueSpec.point': "Field operations only: point object of 'at' (required: the value in the window cell "
                              "containing it) and of 'mode_volume' (integral / the value there; '' = integral / "
                              'maximum over the selection). On triangles a point on a material outline where an EM '
                              'or magnetic field jumps takes the side of larger magnitude, with a warning.',
    'DerivedValueSpec.operation': f"{' | '.join(DERIVED_OPERATIONS)}. Over fields ("
                                  f"{', '.join(FIELD_DERIVED_OPERATIONS)}): mean is area-weighted, integral = sum of "
                                  'value * cell area (per unit z length; geometry axisymmetric: ring volume 2 pi r * '
                                  'cell area), mode_volume = integral / (maximum over the selection, or the value at '
                                  'point) [m^3; 2D: m^2] (a maximum at a sharp corner has no bound: help of '
                                  'resonance_table.mode_volume), at = the value in the cell containing point. On '
                                  'triangles '
                                  'a field that jumps at a material outline (E in the plane, B and H of magnetics) '
                                  'keeps its two sides apart. Every '
                                  'operation but at covers the unfolded structure: a selection reaching mirror faces '
                                  'adds its images, each field with its mirror sign and x, y, z reflected (an odd '
                                  'field integrates to 0; mean = unfolded integral / unfolded measure). '
                                  'expression: see expression. exceeded_level = the smallest level that the '
                                  'expression exceeds over at most exceeded_size (or exceeded_fraction) of the '
                                  'selection, to about one cell: unlike max it does not grow with the mesh at a sharp '
                                  'edge (the lowest values: of -expression). '
                                  'Over a source (the finite samples inside window): '
                                  'mean, max, min, integral = trapezoid over the abscissa (window edges '
                                  'interpolated), argmax = abscissa of the maximum (parabola through it and its '
                                  'neighbours), fwhm = full width at half the largest peak (linear crossings; '
                                  'baseline 0: subtract one in the expression), the fits = the quantity fit (see '
                                  'fit), last = the last sample (the final time of a timeseries), at = linear '
                                  'interpolation at the abscissa value at, at_max / at_min = the expression in the '
                                  'sample (table row) where the expression by is largest / smallest (one row, nothing '
                                  'interpolated), rises_to / falls_to = the abscissa where the samples first reach '
                                  'level, e.g. the time a probe takes to reach a temperature (see level). '
                                  'far_field angles wrap (at, window, a peak '
                                  'at 0 rad; argmax in [0, 2 pi) without a window).',
    'DerivedValueSpec.source': "null = fields over the selection (operation 'expression': no fields, the other values); "
                               "'physics.feature' = the 1D result of that enabled "
                               f"feature (kinds {', '.join(DERIVED_RESULT_KINDS)}), reduced over its samples; the "
                               'name of a derived curve = that curve (sample names: the curve name and x), e.g. a '
                               'reduction or fit of a gradient / cumtrapz of results. Evaluated with the other '
                               'derived values at the end of each run, so a sweep reports it per value. '
                               "'sweep' = all points of the finished parameter sweep: one number of the whole sweep, "
                               'computed once after it. Sample names: x (the swept parameter), the derived values '
                               'that every point has (of a result: add one with operation last) and the parameters '
                               'that follow the swept one. Every source operation works (rises_to, at, max, '
                               'polyfit, ...). Threshold voltage, where the current rises to a level (log10: '
                               'interpolated on the decades): {"name": "V_th", "expression": "log10(I_drain)", '
                               '"operation": "rises_to", "level": -7, "source": "sweep"}. A curve with "sweep:NAME" '
                               'inputs (DerivedCurveSpec.inputs) gives slopes; a value with that curve as its source, '
                               "or with operation 'expression' over such values, is one of the whole sweep too. They "
                               'are in summary.json across_sweep (not in derived, which has the values of the last '
                               'point), and no value of a point can read them. A point that failed or did not converge '
                               'is left out, with a warning. With study.parameter_study every run does the sweep and '
                               'the table of the runs has these values, e.g. V_th for every gate length.',
    'DerivedValueSpec.window': 'Source only: [lo, hi] (numbers or parameter expressions in the abscissa unit, e.g. '
                               '["1540*nm", "1560*nm"]) limiting the samples every operation but last / at reduces; '
                               '[] = every sample. No finite sample inside gives NaN plus a warning. far_field: '
                               'angles in rad, a window may cross 0 (e.g. [-0.3, 0.3]), at most 2 pi wide.',
    'DerivedValueSpec.wavelength': 'far_field sources only: wavelength [m] (number or parameter expression) of the '
                                   'pattern reduced, the recorded one nearest to it; null = the first. Derived curve '
                                   'inputs of a far_field result use the first.',
    'DerivedValueSpec.fit': "Fit operations only: the fitted quantity. polyfit: 'c0' .. 'c<degree>' (coefficient of "
                            'x**k, in the abscissa unit); exp_fit (y = amplitude exp(rate x), log-linear least '
                            'squares weighted by |y|, samples of one sign): '
                            f"{', '.join(FIT_QUANTITIES['exp_fit'])} (decay = -1 / rate, the e-folding length or "
                            'time); lorentz_fit (y = offset + amplitude / (1 + (2 (x - center) / fwhm)**2), least '
                            'squares, a peak or a dip; window it around one line): '
                            f"{', '.join(FIT_QUANTITIES['lorentz_fit'])} (q = |center| / fwhm, the quality factor "
                            'of a line versus frequency or wavelength); fano_fit (y = offset + slope (x - center) + '
                            '(amplitude + skew s) / (1 + s**2), s = 2 (x - center) / fwhm: a resonance of any phase '
                            'over a straight background, at least 7 samples): '
                            f"{', '.join(FIT_QUANTITIES['fano_fit'])} (peak / dip: where the line is largest / "
                            'smallest, nan when it is not); two_exp_fit (y = amplitude_start exp(-kappa '
                            '(x - x_first)) + amplitude_end exp(kappa (x - x_last)), kappa > 0, amplitudes at the '
                            'outermost samples; an evanescent field between two ends): '
                            f"{', '.join(FIT_QUANTITIES['two_exp_fit'])} (decay_length = 1 / kappa); two_wave_fit "
                            "(complex y = A_f exp(-j beta x) + A_b exp(+j beta x), beta > 0; the expression is one bare "
                            "'<name>_re' series, paired at run time with '<name>_im' of the same result and x samples; "
                            'A_f travels toward +x in the exp(+j omega t) convention, phases at x = 0): '
                            f"{', '.join(FIT_QUANTITIES['two_wave_fit'])} (reflection_abs = |A_b| / |A_f|); "
                            'richardson (y = extrapolated + coefficient x**order, x > 0: a step size or cell count; '
                            'samples that are not monotone warn): '
                            f"{', '.join(FIT_QUANTITIES['richardson'])} (order > 0 converges as x -> 0, order < 0 as "
                            'x -> infinity; error_estimate = |y - extrapolated| of the sample nearest the limit). '
                            'Peak fits (degree = number of lines K, quantities generated per line k = 1 .. K numbered '
                            'by ascending position, then the shared ones; spacing = least-squares slope of the line '
                            'positions vs k, degree >= 2 only): multi_lorentz_fit (y = offset + sum_k amplitude_k / '
                            '(1 + (2 (x - center_k) / fwhm_k)**2), joint least squares seeded from the K most '
                            'prominent maxima, or minima for dips): '
                            f"{', '.join(_per_line_names('multi_lorentz_fit'))} (q_k = |center_k| / fwhm_k); pole_fit "
                            '(complex y = sum_k r_k / (x - nu_k) + d0 + d1 x, vector fitting by pole relocation; the '
                            "expression is one bare '<name>_re' series as for two_wave_fit; x is usually frequency, "
                            'a nearby line outside the window is absorbed by d0 + d1 x only roughly: window around the '
                            'K lines): '
                            f"{', '.join(_per_line_names('pole_fit'))} (frequency_k = Re nu_k, fwhm_k = 2 |Im nu_k|, "
                            'q_k = |Re nu_k| / (2 |Im nu_k|), residue_abs_k = |r_k|; either sign convention of Im nu). '
                            'A fitted line outside the samples is an error (lower the degree or move the window).',
    'DerivedValueSpec.degree': f"Operation 'polyfit': polynomial degree 0 .. {MAX_FIT_DEGREE} (default 1); "
                               f"multi_lorentz_fit / pole_fit: number of lines (peaks / poles) 1 .. {MAX_FIT_DEGREE}.",
    'DerivedValueSpec.at': "Operation 'at' over a source only (fields: point): abscissa value of the source result, "
                           'number or parameter '
                           'expression in the abscissa unit (wavelength in m for a flux_spectrum, t in s for a '
                           'timeseries, x in the x unit of an xy result, the 0-based row of a table, or followed_row: '
                           'the row of the resonance that follow_resonance of an eigenfrequency study follows); '
                           'outside the sampled range the value is NaN plus a warning.',
    'DerivedValueSpec.over_time': "'' (default) = the value of the final state; 'max' | 'min' = the largest / smallest "
                                  'value over the whole run of a time_dependent study, evaluated after every time step '
                                  '(also after the shorter steps an adaptive or circuit-coupled physics takes between) '
                                  'and not only at the output times. Any operation without a source: with operation '
                                  'max the peak in space and time, with mean the largest mean, with expression any '
                                  'combination. summary.json derived then holds the extreme, derived_extremes also its '
                                  'time and, for max and min, its position; at an output time derived_series holds the '
                                  'extreme so far, and so do the derived values that read it. Every step costs one '
                                  'evaluation: a reduction on the device with one number read back on tensor meshes, '
                                  'the quadrature points of the selection on triangles and tetrahedra (on the host). '
                                  "'rises_to' | 'falls_to' = the time [s] at which the value first reaches level "
                                  '(see there). '
                                  'Of a source result take operation max, min, rises_to or falls_to over its samples.',
    'DerivedValueSpec.exceeded_size': "Operation 'exceeded_level': the largest part of the selection that may lie "
                                      'above the level [m^2; 3D and axisymmetric m^3; over an interface m, '
                                      'axisymmetric m^2], mirror images included; number or parameter expression, e.g. '
                                      '"(10*nm)**2". Give this or exceeded_fraction. A part of fewer than 4 mesh cells '
                                      'warns: the level then still follows the mesh.',
    'DerivedValueSpec.exceeded_fraction': "Operation 'exceeded_level': the same as a fraction of the selection "
                                          '(0 .. 1), e.g. 0.01 = the level that 1 % of it exceeds.',
    'DerivedValueSpec.level': "Of 'rises_to' (reached from below) and 'falls_to' (from above), as operation over a "
                              'source or as over_time of a value over fields: the value to reach, number or parameter '
                              'expression in the unit of the expression. The derived value is then where that first '
                              'happens: the time [s] of a history, the abscissa of any other curve, linear between '
                              'two samples or time steps; the run goes on after it. Never reached: NaN plus a '
                              'warning that tells how close it came and until when. Already reached at the '
                              'first sample: that position plus a warning.',
    'DerivedValueSpec.by': "Operations 'at_max' / 'at_min' over a source: expression of the sample names (table "
                           'columns) and parameters that chooses the row, e.g. {"expression": "frequency", '
                           '"operation": "at_max", "by": "abs(g0)"} = the frequency of the vibration of largest |g0|. '
                           'Rows where it is no number are skipped, the first of equal ones is taken; it reads only '
                           'the rows inside window. To read several columns of that row, use the same by in each '
                           'derived value.',
    'DerivedValueSpec.reference': 'Optional analytic value (number or expression of parameters only, in the unit '
                                  'of the derived value); summary.json derived_reference and derived_error = '
                                  '|value - reference| / |reference| (|value - reference| for a zero reference); '
                                  'the GUI shows both beside the value and dashes it over the sweep plot. Where it, '
                                  'or a parameter that only references read, has no value (acos(1.2)), a warning '
                                  'says so and the value is not compared.',
    'DerivedValueSpec.tolerance': 'Optional number >= 0 or null: largest accepted derived_error (relative, absolute '
                                  'for a zero reference; a sweep or parameter study: at every value). A run that '
                                  'misses it, or has no value to compare, warns (log, summary.json warnings); '
                                  'selftest --examples fails the example. null = the error is reported, never judged.',
    'DerivedValueSpec.unit': "Unit of the value, a short text such as 'W/m', shown beside it in tables, curves and the "
                             "summary; nothing is converted. '' (default) = the unit of the field, result or derived "
                             'curve when expression and operation leave its values as they are (T, mean), of '
                             "'rises_to' / 'falls_to' that of the time or x axis, else "
                             'unknown. Curves of one unit share a plot, a value of unknown unit gets its own.',
    'AnalyticCurveSpec.name': 'Identifier, unique among analytic curves.',
    'AnalyticCurveSpec.target': "Simulated curve to draw over: 'physics.feature' of an enabled feature with a "
                                f"{', '.join(CURVE_RESULT_KINDS)} result, 'sweep' (the Sweep tab: versus the swept "
                                "parameter) or 'line' (a profile of field along line).",
    'AnalyticCurveSpec.expression': 'Expression of parameters and the target variable: wavelength [m] '
                                    '(flux_spectrum, xy versus wavelength), t [s] (timeseries; iteration = the '
                                    '1-based sample index when every sample shares one t, e.g. stationary '
                                    "iterations), frequency [Hz] (timeseries with series 'fft'), x (xy, in its x "
                                    'unit; table: the x_column value in its unit, or the 0-based row), angle [rad '
                                    'from +x] and wavelength [m] of the shown frequency (far_field, normalised to its '
                                    'peak like the simulated pattern), the swept parameter (sweep: every parameter is '
                                    're-evaluated per point), x, y [m], z [m, the cut height or the 3D segment '
                                    'point; 3D models only] and s [m from the line start] (line). '
                                    'Variables shadow parameters of the same name.',
    'AnalyticCurveSpec.series': "Simulated quantity the curve belongs to (drawn in its colour): an xy series or table "
                                "column name, 'ratio' (Spectra ratio-to-reference plot of a flux_spectrum / "
                                "wavelength xy target), 'fft' (probe FFT of a timeseries: |FFT| * dt, value unit "
                                "times s); for sweep the derived value name, 'physics.feature' of a timeseries (its "
                                "final value) or '<column>_<k>' of a per-value table (band k by its number, "
                                "or the k-th smallest value, as Results.sweep_xy); '' = every quantity of the target.",
    'AnalyticCurveSpec.line': "Target 'line' only: [x0, y0, x1, y1] in m (numbers or parameter expressions), two "
                              'distinct points (the Line profile tab plots field along it). 3D models also take a 3D '
                              'segment [x0, y0, z0, x1, y1, z1] in any direction, sampled from the whole volume (see '
                              'sampling; no mirror unfolding; plane stays null). Every snapshot stores its profile, on '
                              'triangles and tetrahedra that of every line, so saved runs show the same curve. '
                              "Triangles and tetrahedra: the solution itself (each element's shape functions) at the "
                              'sample points, 1/192 of the longest window side apart or closer: at least two points '
                              'per element along the line, at most 4000. A point on an element edge or a material '
                              'boundary reads the upper side (larger x, then y, then z), a point outside the window '
                              'or the mesh gives NaN. Runs saved before triangles had this read their stored picture, '
                              'as the title of the figure says: compute again.',
    'AnalyticCurveSpec.sampling': "Target 'line' with a 3D segment only: 'nearest' (default: the containing cell, "
                                  "curve_error at those cell centres) or 'trilinear' (between the 8 surrounding cell "
                                  'centres, constant in the outer half cells; curve_error at the sample points, so an '
                                  "oblique segment shows no staircase). Other lines: 'nearest' only (validation "
                                  'error). On tetrahedra it changes nothing (see line).',
    'AnalyticCurveSpec.field': "Target 'line' only: output field 'physics.component' (e.g. 'heat.T') sampled along the "
                               'line from the final state (or the snapshot) in the containing cells (on a cell edge: '
                               'the upper cell); on triangles and tetrahedra at the points themselves (see line).',
    'AnalyticCurveSpec.x_column': "'table' targets only: numeric column used as the abscissa x of the curve and the "
                                  "plot (rows sorted by it); '' = the 0-based row index. series names the plotted "
                                  'column.',
    'AnalyticCurveSpec.plane': "Target 'line' in 3D models only: height z [m] (number or parameter expression) of "
                               'the horizontal cut the line [x0, y0, x1, y1] lies in; null = the GUI cut-plane choice '
                               '(when a z cut), headless the mid-height cut. Not with a 3D segment (side planes: give '
                               'one), with snapshot only for a field on tetrahedra (elsewhere snapshots hold the '
                               'mid-height cut). Tetrahedra: exactly this height, else the cell containing it.',
    'AnalyticCurveSpec.snapshot': "Target 'line' only: sample field from a stored snapshot instead of the final "
                                  'state: an index into Results.snapshots() (negative from the end) or a snapshot '
                                  "label, whole or its text before ':' (e.g. 'mode 2', 'resonance 1', 'lambda = 1550 "
                                  "nm'), also without its mirror parity tag ('mode 2' for 'mode 2 [x_lo symmetric]'); "
                                  'it must match one snapshot; null = the final state. field must be stored (a 3D '
                                  'segment, or triangles and tetrahedra: any field).',
    'AnalyticCurveSpec.tolerance': 'Optional number >= 0 or null: largest accepted summary.json curve_error max '
                                   '(max |simulated - analytic| / ptp(analytic) at the simulated samples: an absolute '
                                   'temperature is judged against its rise; target sweep: relative per swept value; a '
                                   'feature target in a sweep: at every value). A run that misses it, or whose curve '
                                   'cannot be compared, warns (log, summary.json warnings); selftest --examples fails '
                                   'the example. null = the error is reported, never judged.',
    'AnalyticCurveSpec.interface': "Target 'line' in 2D models only: name of an 'interface' selection; '' = the "
                                   'containing cells. Each line sample (two per finest cell) then reads the side '
                                   'along the outward normal of the nearest outline sample and extrapolates onto '
                                   'itself (see SelectionSpec.side); draw the line along the outline (e.g. a '
                                   'slot-waveguide sidewall). field is one component, or with projection the x '
                                   'component of an in-plane vector. Polar / spherical: live Results read the (r, '
                                   'angle) cells, saved ones and snapshots the image over the sector box (first order '
                                   'at the outline). Triangles: the solution in the elements of that side at the '
                                   'points of the line (see line), NaN at a point that lies on the other side.',
    'AnalyticCurveSpec.projection': f"With interface only: '' (field as it is) | {' | '.join(INTERFACE_PROJECTIONS)}: "
                                    'field names the x component of an in-plane vector (e.g. em.ex_re; its y partner '
                                    'em.ey_re by x -> y), both read one-sided and projected on the nearest outline '
                                    'normal or the tangent = normal turned +90 deg (polar / spherical: radial / '
                                    'angular components). A snapshot curve needs both stored.',
    'DerivedCurveSpec.name': 'Identifier, unique among derived curves; its key in summary.json derived_curves.',
    'DerivedCurveSpec.expression': 'Expression of the input aliases (arrays on the curve abscissa, or numbers for '
                                   'scalar samples), x (the abscissa, in its unit) and parameters, evaluated per '
                                   'abscissa point, e.g. "eta*S*P_top/(h_const*c_const/lambda0)". Aliases shadow '
                                   'parameters of the same name. Besides the expression functions it may call (here '
                                   'only): ' + '; '.join(CURVE_FUNCTION_DESCRIPTIONS.values()) + '.',
    'DerivedCurveSpec.inputs': "{alias: 'physics.feature:sample'}, or {alias: 'sweep:NAME'} in every input for a curve "
                               'over the points of the parameter sweep, drawn once after it: NAME = a derived value '
                               'that every point has or a parameter that follows the swept one, x in the expression = '
                               'the swept parameter. Ideality factor of a diode: inputs {"l": "sweep:ln_I"}, '
                               'expression "1/(V_T*gradient(l))"; transconductance: {"I": "sweep:I_drain"}, '
                               '"gradient(I)". Of results: an identifier (not a reserved name) per input, '
                               'the sample a sample name of that enabled 1D feature result as for derived values '
                               '(xy series, table column, timeseries values, flux power, or a numeric scalar such as '
                               'variance). The first array input sets the abscissa (sorted); later ones are '
                               'interpolated linearly onto it (NaN outside their range) and must share its abscissa '
                               'label and unit.',
    'DerivedCurveSpec.plot': "Plot the curve is drawn in, shared with the other curves naming it (an identifier; "
                             "'' = a plot of its own named after the curve); figures/derived_<plot>.png. Curves of "
                             'different unit go to separate panels of the plot.',
    'DerivedCurveSpec.label': "Legend text; '' (or a label already used in the plot) = the curve name.",
    'DerivedCurveSpec.unit': "Unit of the values, free text ('' = none); panels group by it.",
    'DerivedCurveSpec.log_x': 'Logarithmic abscissa; the first drawn curve of a plot sets it for the plot.',
    'DerivedCurveSpec.log_y': 'Logarithmic value axis; the first drawn curve of a plot sets it for the plot.',
    'DerivedCurveSpec.reference': 'Optional analytic curve: number or expression of x (the curve abscissa) and '
                                  "parameters, drawn as series '<series> reference' in the plot; summary.json "
                                  'derived_curves <name> curve_error {max, rms, n_points} = |curve - reference| / '
                                  'ptp(reference) on the curve abscissa (as AnalyticCurveSpec.tolerance) and '
                                  'y_reference.',
    'DerivedCurveSpec.tolerance': 'Optional number >= 0 or null: largest accepted curve_error max against the '
                                  'reference. A run that misses it, or whose curve fails, warns (log, summary.json '
                                  'warnings); selftest --examples fails the example. null = the error is reported, '
                                  'never judged.',
    'AppSpec.title': "Window / page title; '' = the model title.",
    'AppSpec.description': 'Free text shown above the inputs.',
    'AppSpec.inputs': 'AppInputSpecs: the parameters the app user sets, at most one per parameter. A run replaces '
                      'each by its number (other parameters depending on it follow) and drops the study sweep.',
    'AppSpec.outputs': 'AppOutputSpecs shown after each run, in order: derived values, field images and curve plots.',
    'AppSpec.layout': 'Optional arrangement of the app (null = the flat app as before): a list of layout items, '
                      'each an object with one kind key: input / output (by parameter / output name), text, '
                      'markdown, group (titled box), section (collapsible), tabs, row, column, grid (output grid '
                      'with columns and per-item span). Inputs and outputs it does not place go to a default area at '
                      'the end. Grammar and rules: spec notes "App layout".',
    'AppInputSpec.parameter': 'Name of a model parameter; its evaluated expression is the default value.',
    'AppInputSpec.label': "Text shown next to the input; '' = the parameter name.",
    'AppInputSpec.min': 'Smallest accepted value (a number; null = unbounded). Values out of [min, max] are refused '
                        '(CLI exit code 2). The HTML page needs both min and max (its slider grid).',
    'AppInputSpec.max': 'Largest accepted value (a number > min; null = unbounded).',
    'AppInputSpec.step': 'Step of a slider (a number > 0; a slider needs it: (max - min) / step is a whole number). '
                         'The HTML page steps through its --points grid instead.',
    'AppInputSpec.unit': "Unit shown with the value, free text ('' = none).",
    'AppInputSpec.description': 'Tooltip text of the input.',
    'AppInputSpec.widget': "Control of the input: 'number', 'slider' (needs min, max and step, (max - "
                           "min) / step a whole number), 'combo' (a menu of the choices), 'checkbox' (the value 0 or "
                           "1); '' = automatic: 'combo' with choices, else 'number'. The HTML page draws number and "
                           'slider inputs as sliders over its --points grid. Rules: spec notes "App layout".',
    'AppInputSpec.choices': 'Values a combo input offers (finite numbers, distinct, within [min, max]); the '
                            'default (the parameter value) must be one of them and a run refuses any other value. '
                            'The HTML page runs every choice. [] = no combo.',
    'AppInputSpec.choice_labels': "Text shown per choice (as many as choices; [] or '' = the number).",
    'AppOutputSpec.name': 'Identifier, unique among the app outputs; its key in app_result.json and the stem of its '
                          'image (<name>.png).',
    'AppOutputSpec.kind': "'value': a derived value (its number); 'field': the image of an output field; 'curve': "
                          'the plot of a feature result or of a derived curve (with its reference).',
    'AppOutputSpec.source': "kind value: a DerivedValueSpec name; field: 'physics.component' of an output field; "
                            "curve: 'physics.feature' of an enabled feature with a result, or a DerivedCurveSpec "
                            'name.',
    'AppOutputSpec.label': "Text shown with the output; '' = the name (a value) or the default figure title.",
    'AppOutputSpec.unit': "Unit shown with a value output, free text ('' = none); unused by images.",
}

_EXPRESSION_SYNTAX = (
    'Arithmetic: + - * / // % ** and unary + -; ** is the power, the same as pow (^ is not allowed): real operands '
    'give the real power whatever they are (numbers, parameters, fields), so a negative base to a fractional power '
    'is nan like sqrt ((-8)**(1/3) = nan, (-2)**2 = 4); the principal complex power needs a complex operand, '
    '(a + 0j)**b.',
    'Comparisons < <= > >= == != give 1 or 0, e.g. "(x > 1*um) * 2"; chained comparisons, and / or / not and if / '
    'else are not allowed: use where, min and max.',
    'Integer literals become floats (1/2 = 0.5); imaginary literals (1j, 2.5j) are complex. Only numbers, names and '
    'positional calls of the functions below (no attributes, indexing, strings or keywords). A function name without '
    '"(" is an ordinary name, which only a result sample name can supply (see Derived values).',
    f'At most {MAX_EXPRESSION_LENGTH} characters. Results must be real: a complex result (e.g. (-8 + 0j)**(1/3), or '
    '1j*w without re / im / abs / arg) is an error; a value outside a function domain (log(-1), (-8)**(1/3)) gives '
    'nan, which fails where a finite number is needed.',
    'Complex intermediates (e.g. analytic references with complex moduli: re(-6*pi*a*G*X*(1 + lam*a)) with G and '
    'lam written out inline, G -> (G0*(1 + 1j*eta) + 1j*w*mu) and lam -> (1j*w*sqrt(rho/G)), since a complex '
    'parameter is refused): arithmetic, ** / pow, sqrt, exp, log, log10, abs, the trigonometric and hyperbolic '
    'functions and where(c, a, b) take complex values (principal branch); re, im, conj, arg and the complex Bessel '
    'functions besselj, bessely, besseli, besselk, spherical_jn, spherical_yn are listed below. Real inputs give '
    'exactly the real results (sqrt(-4), log(-1) and (-8)**(1/3) stay nan; sqrt(-4 + 0j) = 2j); a complex value '
    'comes only from a 1j literal or a complex function. Comparisons, atan2, floor, ceil, sign, min, max, hypot and '
    'the real '
    'special functions (j0 ... erfc) refuse complex values (an error, never a silent ordering). Parameters and every '
    'final value stay real. The complex Bessel functions run on the CPU (scipy): parameters, references and analytic '
    'curves always do; a field expression of a gpu run calling one is an error.',
    'With numbers and parameters only an expression gives one float; with x, y, z or fields it is evaluated per '
    'cell.',
)
_NAME_AVAILABILITY = (
    'ParameterSpec.expression: numbers, constants and other parameters in any order (unknown names and cycles are '
    'errors).',
    'Domain size, geometry params, mesh values, refinement dx / margin, sweep values, dispersion pole values and '
    'every param not marked "may use x, y": parameters only. The radius r of a polar_curve: also its angle phi '
    '[rad], which there stands for the angle even where a parameter is named phi. Objects under a varied_array: also '
    'the copy indices i, j, k and the names of its define.',
    'Settings, feature params and material properties that may use x, y: also x and y, the cell centres in m (EM '
    'PML cells take the nearest window centre), and in 3D models z [m] (z in a 2D model is a validation error). 3D '
    'materials using z are written one z cell plane at a time, feature values using z cover the bounding box of '
    'their selection.',
    'Material properties that may use fields: also the state fields of the physics in the model as '
    '<physics>_<field>, or <field> when one physics alone provides it (e.g. T); such a property is rewritten right '
    'after each step of the physics it reads (the one with the largest every), so physics stepping on later ticks '
    'see it, but only when one of them solved or stepped since the last rewrite (a quasi-static physics that did not '
    're-solve rewrites nothing), and once more after the final solves of a time-dependent run (a stationary study '
    'iterates it; frequency_domain allows only fields of its background physics). They may also use t [s] (with or '
    'without fields and x, y): rewritten at the start of every runner step (t = the step start time; t = 0 in every '
    'other study).',
    'Feature params that may use t: also the time t [s] with parameters only (no x, y, z), re-evaluated at the start '
    'of every runner step of the physics (an implicit step, e.g. transient heat, sees the start value, a '
    'first-order lag); t = 0 at the build and in every other study.',
    'Coupling params of kind expression (field_transfer expression): value (the source field), x, y (3D: z) and '
    'parameters; no other field names and no t.',
    'Derived values: parameters, x, y (3D: z), t (the final time), the output fields as <physics>_<field> or a unique '
    '<field> and the scalar outputs of a physics (e.g. em_modes n_eff_1) as <physics>_<name> only (a name the solver '
    'did not report gives NaN plus a warning); with a source the sample names of that result instead (a derived '
    'curve source: the curve name and x; see Derived values). Derived value at / reference / window / wavelength: '
    'parameters only.',
    'Analytic curves: parameters and the variables of their target (AnalyticCurveSpec.expression).',
    'Derived curves: parameters, their input aliases and x, plus gradient / cumtrapz (DerivedCurveSpec.expression); '
    'reference: parameters and x.',
    'A parameter may not have the name of a physics state or output field or scalar output (validation error).',
)
_TEXT_PARAMETERS = (
    'Parameters in a waveform or a netlist (params of kind str marked "parameters in {...}": SIN, PWL, PULSE, PWM, '
    'harmonics, circuit netlists): each number may be an expression of parameters and units in braces, e.g. '
    'PWL(0 0 {t_rev} 1 {t_rev + 2*ms} -1). Sweeps, parameter studies and design runs put the values of each run in.',
    'The braces hold one whole value between blanks, commas or parentheses. Outside them SPICE suffixes hold '
    '(1m = 1e-3, 1meg = 1e6); inside there are none: write 2*ms. The value is a number, so the time t cannot enter.',
    'In a netlist {name} of a parameter of its own (.param, .subckt) stays that parameter; an expression in braces '
    'takes parameters of the model only.',
)
_GEOMETRY_NOTES = (
    'Coordinates are physical, in m, with the origin at the lower-left corner of the physical domain: x from 0 to '
    'size_x (to the right), y from 0 to size_y (up); EM PML cells lie outside.',
    'Masks test cell centres: rectangles, polygons, splines and r(phi) curves (their sampled polygon) and boxes are '
    'half-open ([x0, x1) x [y0, y1), corners in any order: a centre on x0 / y0 is inside, on x1 / '
    'y1 outside), circles, ellipses and spheres closed; rounded '
    'rectangles are half-open along their straight sides, closed on their corner arcs; a point or line end exactly '
    'on a cell edge goes to the upper cell.',
    "Validation's material preview uses float64 cell centres while the build tests float32 centres clamped into the "
    'window, so cells exactly on a boundary can differ: avoid material edges exactly on cell centres.',
    'Composite inputs (union, intersection, difference, array, varied_array; composites included) are consumed: they may '
    'feed only '
    "one composite, and entity lists and refinements name them '<composite>.<part>', e.g. 'plate.hole': the composite "
    'that is no input itself, then any object in it at any depth. A part stands for its region as drawn, as an object '
    'drawn a second time over it would: also where the composite cuts it away (the hole of a difference, to fill it), '
    'whole where a union or a difference trims it, and in every copy of an array. Its material competes by list order '
    'with that of the composite: list it later to win. It adds nothing to the mesh. No parts: shapes on the mask of a '
    'printed object, and features that need one kind of object (rectangle, box). Params that name one object (a window, '
    'read_at) take its own name, consumed or not.',
    'An array repeats its base object on an nx x ny (x nz) grid of copies moved by multiples of pitch_x / pitch_y / '
    'pitch_z, the base being the first copy: one GeometrySpec for thousands of holes or pillars. It acts as one '
    'domain object (a union of its copies) in selections, materials, features and refinements; meshes follow every '
    "copy's outline. Copies are internal shapes named '<array>[i,j]' (never selectable); overlapping copies get a "
    'validation warning.',
    'An array of varying copies (kind varied_array) evaluates its base once per copy: every setting of the base, and of '
    'the objects it is made of, may use i, j, k (0, 1, 2, ... along x, y, z; count_from centre: counted from the '
    'middle) and the names in define. pitch_x is the length of the cell each copy stands in the middle of, so '
    'neighbours are the mean of their two cell lengths apart. A row of holes that grow from h0 to h1 over 8 cells and '
    "then repeat: {base: 'hole', nx: 13, pitch_x: 'a0 + (a1 - a0)*s', define: 's = min(i/8, 1)**2'} with the ellipse "
    "hole {cx: 0, cy: 0, a: 'w/2', b: '(h0 + (h1 - h0)*s)/2'}. A ring of n holes: pitch 0 and a base at "
    "{cx: 'x0 + R*cos(2*pi*i/n)', cy: 'y0 + R*sin(2*pi*i/n)'}. A missing hole: leave_out. The copies are ordinary "
    "shapes named as those of an array, '<array>[i,j]', selected together; for one copy with a material or boundary "
    'of its own leave it out and draw it as an object. Sweeps and studies of the parameters in these expressions '
    'rebuild the copies.',
    'A printed object (kind printed) is what lithography makes of its inputs, the shapes drawn on the mask: their '
    'union (1 inside, 0 outside) convolved with a 2D Gaussian of standard deviation blur, cut at threshold, every edge '
    'then moved outward by bias. At threshold 0.5 straight edges of wide shapes stay in place, corners retreat by 0.77 '
    'blur along the diagonal, line ends pull back and lines narrower than 1.35 blur vanish; shapes closer than that '
    "merge. The inputs are drawings, no part of the device: only the resulting polygons ('<name>[1]' ..., never "
    'selectable) reach meshes and materials. A shape that ends at the domain edge is rounded there: draw it 3 blur '
    'lengths past. 3D: upright inputs with vertical walls and the same z0, z1.',
    "3D extrusion of the 2D domain kinds (params z0, z1, axis, sidewall_angle; 3D models only: in 2D they must stay "
    "null / 'z' / 0): the shape is extruded along axis between z0 and z1, centres with min(z0, z1) <= coordinate < "
    "max(z0, z1) inside. axis 'x' / 'y': the shape's (x, y) are the model's (y, z) / (x, z), the ellipse angle turns "
    'from the first toward the second, and z0 / z1 (both required, beyond the domain to run into the PML) are its '
    "ends along x / y: a circle with axis 'x' is a cylinder along x. Faces parallel to the mesh axes become snap "
    'nodes on refined meshes; curved faces are staircased. sidewall_angle (deg, -90 < angle < 90, needs z0 and '
    'z1): the shape as given sits at min(z0, z1) and is offset inward by (s - min(z0, z1)) tan(angle) toward the '
    'other end (positive narrows: etched ridges, tapers; negative widens: undercuts, V-grooves as a widening hole); '
    'rectangles shrink on every side, circles become cones, ellipses frusta (both semi-axes by the same offset), '
    'polygons, splines and r(phi) curves (their sampled polygon) are offset per vertex (mitred; simple polygons '
    'only), the arc of a rounded polygon corner keeping its angle while its radius shrinks by the offset (an '
    'inside corner: '
    'grows) and has to stay above 0; a '
    'collapsing or self-intersecting offset is an error. Slanted walls are staircased per z cell; along x / y each '
    'cross-section is sampled in 256 steps.',
)
_MATERIAL_NOTES = (
    'Variants of a library material (another process, product, wavelength range or doping) are entries of their own '
    'and stand below it in the list, named after it (silicon_nitride_annealed). They hold what the plain entry leaves '
    'out: most plain optical entries are lossless, and a variant with absorption gives it as sigma_e from a stated '
    'measurement (absorption only: scattering at rough walls is not in it).',
    'Nonlinear data of a library entry (chi2: crystal class and d_il in m/V in crystal axes; chi3: n2 in m^2/W, '
    'tpa_beta in m/W; each at one stated wavelength, with uncertainty and source) act only where a medium asks for '
    "them: crystal_class 'material' (chi2_medium), strength 'material' and raman 'material' (chi3_medium), kerr_data "
    "'material' (nonlinear_medium). They are no material property and are not rescaled to the wavelength of the run "
    '(validation warns; em_fdfd_nonlinear: miller_scaling).',
    'Strength data of a library entry (yield / tensile / compressive strength in Pa, each for the stated process, '
    'specimen and temperature, with uncertainty and source) are no material property either: they are read only by a '
    "safety_factor feature whose strength is 'material' (solid_mechanics, solid_mechanics_3d, nonlinear_solid, "
    'nonlinear_solid_3d).',
    'MaterialSpec.library takes a library material name below; properties override its values (a null property '
    'keeps the library value); dispersion null inherits the library poles, [] removes them, a list replaces them.',
    'Materials apply in list order, later materials winning overlapping (whole) cells. A material whose selection '
    'contains all is a background material: it fills only the cells no other material covers, wherever it sits in '
    'the list (of several, the later wins). Cells under no material keep the type defaults: vacuum for EM, k = 0 '
    'for heat, sigma_dc = 0 for electric_currents, eps_dc = 1 for electrostatics.',
    'A value a physics reads and neither the material, its library entry nor a feature sets is reported by validation '
    'where its default changes the result: a permittivity that counts as vacuum, a missing absorption, loss, '
    'conductivity, stiffness .. (one message per physics and value, naming the materials). An explicit value, 0 '
    'included, says that it is meant and ends the message.',
    'Only the properties of the physics types present, and only those the merged material sets, are written. A '
    'table property (e.g. magnetostatics bh_curve) is one constant table per material region, written to no array.',
    'A library material may carry tabulated curves ("tables": kind -> axes, units, interpolation, extrapolation, '
    'source); each feeds one table property as its rows (the "B-H" table: bh_curve, listed under properties). A set '
    'property replaces the library table; a null one keeps it; the bool property use_library_curve = false drops the '
    'library B-H table in this model (a merge directive: the material is then linear at mu_dc or follows the other '
    'law it sets). A type '
    'that ignores a curve the merged material has says so in validation (magnetic_fields_ac with ac_nonlinearity '
    '"none", magnetostrictive_vibration, magnetostrictive_vibration_3d).',
    'eps_r is isotropic; eps_xx, eps_yy, eps_zz are components written after it (a component wins): the E_z types '
    '(em_fdtd_ez, em_fdfd_ez) see eps_zz (their eps_r array), the H_z types (em_fdtd_hz, em_fdfd_hz) eps_xx and '
    'eps_yy, em_modes all three.',
    'Library optical values (eps_r, sigma_e) are for 1.55 um; without dispersion poles the index is the same at '
    'every wavelength, so group index, ring free spectral range and broadband spectra miss the material dispersion: '
    'use a library entry *_dispersive (lossless poles: silicon, silica, silicon nitride and, with both indices of the '
    'crystal, lithium_niobate_x_cut / _z_cut / _z_cut_cross_section, lithium_tantalate_x_cut / _z_cut, '
    'aluminum_nitride_z_cut, kdp_z_cut, zinc_germanium_phosphide_z_cut, gallium_selenide_z_cut) or an nk_fit entry. A run at the pump and harmonic of a frequency conversion needs them '
    'too; validation warns where a one-wavelength library index is more than 0.3 % off at the wavelength of a run. Thermal data use the model property names (cp = specific heat). sigma_dc / eps_dc '
    'are static values for electric_currents / electrostatics, distinct from the optical sigma_e / eps_r.',
    'Dispersion poles are dicts {"model": "drude" | "lorentz", ...} with the params below (EM only); for a Drude '
    'material that sets no permittivity property for an array (eps_r or that component) the first Drude eps_inf is '
    'the background permittivity of that array. A Sellmeier formula n^2 = A + sum B lambda^2 / (lambda^2 - C) [um] is '
    'eps_r = A and one {"model": "lorentz", "delta_eps": B, "omega_0": 1.8836516e15 / sqrt(C) in rad/s, "gamma": 0} '
    'per term. A birefringent crystal takes one set per axis ("axis": "x" | "y" | "z", model axes), e.g. n_e of x-cut '
    'lithium niobate: {"model": "lorentz", "delta_eps": 2.9804, "omega_0": 1.3165e16, "gamma": 0, "axis": "x"} and its '
    'further terms.',
    'An {"model": "nk_fit", ...} entry (one per material; library materials with tabulated n, k only: their '
    'description names the data set) is replaced by eps_inf (>= 1) + an optional Drude pole + Lorentz poles fitted '
    'to the table over [wavelength_start, wavelength_stop] (passive: all pole values >= 0); the library optical '
    'values are then dropped, eps_inf is the Drude eps_inf or, without a Drude pole, eps_r. Validation reports the '
    'fit error (max |eps error| / |eps|, loss error / (|Im eps| + 0.03 |eps|)) as info, a warning above 2 % / 10 % '
    'or when the study band leaves the fit range. FDTD steps the fitted poles; FDFD, em_modes and slab-mode ports '
    'use their exact chi(omega).',
    'A {"model": "crystal", "crystal": <name>, "euler_deg": [phi, theta, psi], "plane": "sagittal"} entry (one per '
    f"material; crystals {', '.join(sorted(CRYSTALS))}) is no pole: it is removed from the list and sets the rotated "
    'crystal data in model axes: c11, c12, c22, c66 (c16 / c26 when non-zero), rho, piezo_e11 .. piezo_e26 and the '
    'clamped eps_dc_xx / _yy / _xy; with optical data (not every crystal) also photoelastic_p11 / _p12 (+ '
    'photoelastic_p16 .. _p66 for elastic_waves when the cut is not isotropic in them; row 6 = xy, the eps_xy of '
    'em_fdfd_hz) and the clamped Pockels pockels_r11 .. _r62 when non-zero (precedence: library < crystal < '
    'explicit properties, also beside nk_fit). The optical index is not set. euler_deg in degrees, SAW convention: '
    "passive Rz(psi) Rx(theta) Rz(phi), rows X1' = propagation, X3' = surface normal (YZ = 0, 90, 90); sagittal = "
    "model (x, y, z) = (X1', X3', -X2'). The anti-plane couplings and the off-diagonal photoelastic / Pockels index "
    'change are dropped (validation reports the sagittal values as info and warns when not negligible; the '
    'acousto-optic and Pockels couplings warn). A 3D model needs "plane": "full" (2D: \'sagittal\', the default; '
    "else validation errors): model (x, y, z) = (X1', X2', X3'), the surface normal along z; it sets all 21 c11 .. "
    'c66 (Voigt 1 xx, 2 yy, 3 zz, 4 yz, 5 xz, 6 xy), the 18 piezo_e11 .. piezo_e36, eps_dc_xx / _yy / _zz / _yz / '
    '_xz / _xy, rho and, when non-zero, the clamped Pockels pockels_r11 .. _r33 (no photoelastic entries). With the '
    'optional "refractive_index": [n_o, n_e] (optic axis = crystal Z) or [n_X, n_Y, n_Z] at the model wavelength it '
    'also sets the rotated optical eps_xx / _yy / _zz and the non-zero eps_xy / _xz / _yz (read by em_fdtd_3d and by '
    'em_fdfd_3d on a tetrahedra mesh; "full" only).',
)
def _figure_choices(key) -> str:
    """The choices of a field-viewer Plot setting as help text ('a' | 'b')."""
    return ' | '.join(repr(choice) for choice in (FIGURE_CHOICES[key] if key in FIGURE_CHOICES
                                                  else (*FIGURE_COLORS[key], '#rrggbb')))


def _figure_range(key) -> str:
    """The range of a numeric field-viewer Plot setting as help text (low - high)."""
    low, high = FIGURE_RANGES[key]
    return f'{low:g} - {high:g}'


_RESULTS_NOTES = (
    ('Command line', (
        'Run the commands from the folder that contains the open_sol package (python -m open_sol ...).',
        'describe [topic] [--brief | --full] [--search] [--out FILE | --update-reference | --update-index] [--json]: '
        f'this reference, or one topic, on stdout or into FILE. A text over {SHORT_VIEW_CHARS // 1000} kB is shown in '
        'its short view, one line per part, whose first line names the ways to the rest: --full, or describe '
        'TOPIC.NAME for one part (describe results.summary_json); FILE and --json always get the whole. Without the '
        'exact topic: a name inside the topics (describe flux_monitor, describe heat.convection.h) shows that entry, '
        'or lists the topics that '
        'have it; several names (describe heat superfluid_film.trap_table: every word a name, one of them with a _ or '
        'a dot) show each, --search looks for their words instead; words (describe vortex trap light, no quotes '
        'needed) search every name, label, help text, result column and example model, best hits '
        'first; what is not found exits with 2 and names the closest. example(s) among the words '
        '(describe examples superfluid) searches the example models only; --brief then lists all that have the words; '
        'describe examples alone names models to start from and counts all per folder. --brief: the short view of any '
        'topic, without a topic one line per topic (as describe alone); --update-reference writes the full text into '
        f'{REFERENCE_FILE} in the package folder (no topic, no --json); --update-index, in a '
        'repository checkout: only the module index structure_index.md, within seconds.',
        'check MODEL.json [--out DIR] [--set NAME=EXPR ...] [--backend auto|gpu|cpu] [--max-wall-time S] [--json]: '
        'CPU-only validation, mesh, memory and run-time estimates, time step and step count -> check.json; '
        '--max-wall-time S warns when the estimated run time exceeds S seconds. A photonic circuit file is checked too, '
        'its variation included (api.check_circuit; no estimates, no --set).',
        'profile [--backend gpu|cpu] [--quick]: measure this machine for the run-time estimates (~30 s, --quick ~5 s '
        'with coarser curves) -> time_profiles/time_profile_<backend>.json next to the package (OPEN_SOL_PROFILE_DIR '
        'overrides the folder); default every available backend (cpu, and gpu when a CUDA device answers); prints '
        'each task\'s wall time and the stored profile\'s.',
        'run MODEL.json [--out DIR] [--figures] [--html [FILE]] [--max-wall-time S] [--no-arrays] '
        '[--timing basic|split|functions] [--jobs N|auto] '
        '[--set NAME=EXPR ...] [--backend auto|gpu|cpu] [--no-history] [--json]: build and run on the model\'s backend (GPU or CPU) -> summary.json, log.txt, '
        'results.npz (not with --no-arrays), model.json (the model as given) and '
        'figures/*.png (with --figures: <key>.png per saved field and feature result, <key>_<axis>_<position>.png per '
        'further cut plane of a 3D field, derived_<plot>.png per '
        'derived curve plot, <result>_vs_<column or row>.png per table x_column of its curves, curve_<name>.png per '
        'line curve, scene_3d.png for a 3D model: perspective picture of the objects with the first saved field on '
        'the x, y and z cut planes through the window middle); --html writes one self-contained web page of the '
        'whole run (default <out>/<model stem>_page.html), also of a failed one: title and description, errors and '
        'warnings; a picture to turn, colour and animate: a helium film, '
        'else the animated mode shapes of an eigenfrequency study (solid_mechanics_3d on tetrahedra, beam, frame, '
        'plate, shell; a mode_shapes feature is added when the model has none), else the first stored field, 3D with '
        'its volume views, of a sweep with a choice of the swept values; every curve and table, derived values over '
        'the sweep first; the derived values of every case with reference, error and limits met or missed (details: '
        'describe results, export_html what = None); '
        'exit 1 when no page was written; without --html the last line printed is the command that gives the page; '
        '--max-wall-time stops cleanly with status timeout and '
        'partial results; --timing: what summary run_times measures: basic (default: seconds per step of the solve '
        'flow), split (exact on the GPU too, slower) or functions (a table of program functions per step, slower). '
        '--jobs: run the cases of a parameter study or sweep in parallel on the CPU, each case in a process of its own: a '
        'number, or auto = as many as the processor cores and the free memory allow (counted for each case once its mesh '
        'is built; 10 % of the memory stays free). Results, files and log are as one after another, but for rounding in '
        'the last digits where the number of threads matters: the cores are shared among the cases. One after another '
        'stays the default (one case then uses all cores); the log says when auto would save more than a minute. It serves from '
        '3 cases of a few seconds on. One after another all the same, with the reason in the log: on the GPU, and where '
        'a case needs the one before (continue_previous, warm_start, reuse_build, peak_value, a followed mode or '
        'resonance, estimation, refinement levels, a sweep with parity sectors). A case that fails or is ended by the '
        'system for its memory is a failed row; the others go on. '
        'The run joins the run history (times --history) unless --no-history.',
        'run --module NAME [--max-wall-time S (default 600)] [--timing ...] [--backend ...] [--out DIR] [--yes] [--reset] '
        "[--json]: every example of a module once (a folder of examples/, 'all', or a pattern as 'heat/slab*'), each in "
        'its own process, to renew its times in the run history; nothing passes or fails; prints how many and how long '
        'first (a long series starts only with --yes) and the history of the module last -> DIR (default '
        './<module>_run_out) with a results folder per example and series.json. The same command goes on where it was '
        'stopped: what is done with the same model and program is not run again unless --reset. Exit 1 when one did not '
        'complete.',
        'compare --module NAME --step KIND [--choices NAME ...] [--backends ...] [--precision ...] [--refine F ...] '
        '[--repeat N] [--timeout S] [--checkout FOLDER] [--list] [--yes] [--reset] [--out DIR] [--json]: the same for every '
        'example of a module that has the step (KIND: physics type and role as heat:linear, or the role alone; without '
        '--step the kinds and their choices are listed) -> a comparison folder per example, and series.json, series.csv, '
        'series.html in DIR (default ./<module>_compare_out): per method in how many examples it ran, gave the same '
        'results and was the fastest, and its speed-up. Goes on where it was stopped, as run --module.',
        'compare MODEL.json [--step KEY] [--list] [--choices NAME ...] [--backends cpu|gpu ...] [--precision P ...] '
        '[--refine F ... | --scan NAME=V1,V2,...] [--all-sizes] [--repeat N] [--timeout S] [--against RUN_DIR] [--checkout FOLDER] '
        '[--set NAME=EXPR ...] [--yes] [--out DIR] [--json]: runs the model once per solver choice of one step (KEY as '
        'solver:heat:linear), each in its own process, and compares time, memory and results with the model as '
        'written -> compare.json, compare.csv, compare.html in DIR (default <model dir>/<model stem>_compare). '
        'Without --step it lists the steps that have choices; --list prints the choices of a step, also those that '
        'do not fit or are not installed, with the reason; --refine divides every cell size by F, --scan steps a '
        'parameter (three or more sizes give the growth of time and memory); a choice that failed, did not converge '
        'or was much slower on one mesh is not run on the finer ones, unless --all-sizes; --against shows a stored run beside the '
        'cases and, without --step, takes its longest step; --checkout compares another open_sol folder; a long '
        'series starts only with --yes. Results that differ by more than 1e-3 or did not converge are never called '
        'the fastest. Every case joins the run history of the model as a solver of its own.',
        'app MODEL.json [--out DIR] [--set NAME=EXPR ...] [--html [FILE]] [--points N] [--max-wall-time S] '
        '[--backend auto|gpu|cpu] [--list] [--json]: the app of a model with an app section (ModelSpec.app; exit 2 '
        'without one). One run at the --set input values (here NAME is an app input, the value within its range, '
        'else exit 2; the others at their defaults; the sweep is dropped) -> DIR (default <model dir>/<model '
        'stem>_app) with the run files, app/<output>.png and app_result.json (api.run_app); --html [FILE] instead '
        'runs --points values (default 5) per slider / number input over [min, max] and every value of a combo / '
        'checkbox input (at most 64 runs, in DIR/runs/run_<k>) and writes one self-contained page with a control per '
        'input, laid out by AppSpec.layout when given (default DIR/<model stem>_app.html; api.app_page); '
        '--list prints the inputs and outputs only. Exit 1 when a run did not complete or an output failed.',
        'show PATH [--out DIR] [--figures] [--series NAME] [--vectors streamlines|arrows] [--run NAME] [--html [FILE]] '
        '[--what NAME] [--fields LIST] '
        '[--samples N] [--no-geometry] [--times csv|json] '
        '[--set NAME=EXPR ...] '
        '[--backend '
        'auto|gpu|cpu] [--json]: '
        'outline and check counts of a model file, or the summary of a results directory (--figures re-renders its '
        'figures into <out>/figures/*.png, by default the run directory\'s figures/, a sweep also its sweep_*.png '
        'overlays; --series NAME draws only that series of xy results and sweep overlays; --vectors draws '
        'streamlines or arrows of the in-plane vector over every 2D field figure that has one; a 3D run directory '
        'draws '
        'scene_3d.png with the planes of its figures: the stored cuts, else the z plane through the structure) -> '
        'show.json. A 3D model file with --figures gets <out>/figures/scene_3d.png, the objects only (CPU, no run; '
        'api.scene_figure). --html [FILE] (results directory) writes the self-contained web page of the whole '
        'run (as run --html) to <out>/<model stem>_page.html, with --what NAME of one thing '
        '(Results.export_html: a field, a dft_fields, mode_shapes or film_view result, or a result of curves or a '
        'table) to <out>/<model stem>_<what>.html (_modes.html for mode shapes; a field '
        'carries the model objects, '
        'shown or hidden on the page, unless --no-geometry; a mode page takes the kept stress / strain, --fields '
        'stress,strain | stress | strain | none choosing them; --samples N (3D field on tetrahedra) refuses unless the '
        'saved cuts have N points along the longest window side: a saved run is never interpolated, study cut_samples '
        'stores finer ones); --run NAME (a parameter study): --figures, into <out>/figures/<NAME>/, and --html --what '
        'FIELD show that run, by its name or number; --times (results directory) prints the '
        'measured times of the run and writes run_times.csv / run_times.json into <out>; exit 1 when there is nothing '
        'to show.',
        'circuit CIRCUIT.json [--analysis spectrum|link] [--out DIR] [--html [PATH]] [--figures] [--json]: run a '
        'photonic circuit file (api.run_circuit; the file: describe circuits) on the CPU -> circuit_result.json '
        '(issues and numbers), circuit_result.npz (arrays) and for a spectrum circuit.sNp (Touchstone); default DIR '
        '<circuit dir>/<circuit stem>_out; exit 1 when the circuit cannot run, with every problem in circuit_result.json. '
        '--html writes a self-contained page (default <circuit stem>_page.html in the output folder): eye diagram of '
        'every receiver, error rate over the sampling time, spectra, drives and received signals, numbers, warnings; '
        'with --variation the measures over the parameters with their limits, or their distributions. --figures: the '
        'same as PNG files in figures/. '
        '--variation [--samples N] [--seed K]: the grid, list, corners or random chips of the \'variation\' of the '
        'file (api.run_circuit_variation) -> circuit_variation.json (statistics, yield, table), circuit_variation.npz; '
        'prints one line per run with its values and the limits it misses (random chips: the statistics).',
        '--set NAME=EXPR (repeatable) replaces the expression of the model parameter NAME for this command only (the '
        'file is not changed; run records it in model.json), e.g. --set P_in=2e3 --set "w=450*nm"; an unknown NAME '
        'is a model error at the parameters node. --backend (check, run, show) overrides the model\'s '
        'solver_defaults.backend for this command only (run records it in model.json).',
        'mesh-study [PART ...] [--out DIR] [--case CASE ...] [--fine] [--force | --retry-failed] [--max-cells N] '
        '[--max-wall-time S]: the mesh study (parts per_physics, audit, prototypes (CPU), accuracy, pcg, line_block '
        '(GPU), analyse; default all, in this order) -> DIR (default ./mesh_study_out) records/, runs/, tables/, '
        'figures/ and mesh_study_report.json; recorded variants are skipped unless --force (all) or --retry-failed '
        '(those that did not complete); --max-cells skips larger variants (default 2e7); exit 1 when a part '
        'raised.',
        'export MODEL.json FILE [--layers material|object] [--z Z] [--thickness T] [--unit M] [--tolerance M] '
        '[--background] [--no-unfold] [--clip] [--layer NAME=N[/D] ...] [--design RUN_DIR] [--cell NAME] '
        '[--set NAME=EXPR ...] [--json]: '
        'CPU-only fabrication file of the model geometry (api.export_layout) by the FILE suffix: .gds (GDSII), .dxf '
        '(DXF R12), .svg, .gbr (Gerber RS-274X, one file per layer: FILE_<layer>.gbr when there are several) or .stl '
        '(binary STL, one file per layer likewise); prints per layer its item count (GDS: its layer / datatype) and '
        'file, then the notes (objects skipped or exported as drawn); --design adds the finished designs of a saved '
        'optimization run as layers PHYSICS.FEATURE; exit 1 when the model or an option does not '
        'fit (e.g. a 3D model without --z for a plane format).',
        'import-layout FILE ... --out MODEL.json [--model BASE.json] [--material LAYER=NAME ...] [--stack LAYER=Z0:Z1 '
        '...] [--sidewall LAYER=DEG ...] [--process-stack STACK.json [--unlisted warn|ignore|error]] '
        '[--offset DX,DY[,DZ]] [--margin M] [--slices N] [--unit M] [--cell NAME] [--tolerance M] [--title TEXT] '
        '[--json]: CPU-only model geometry from fabrication files (api.import_layout): .gds (layers LAYER/DATATYPE), '
        '.dxf, .svg (top-level groups), .gbr / .ger (Gerber, one layer per file), .stl (one solid per file); each '
        'layer becomes polygon objects painted by one material (LAYER= leaves a layer out), added to --model or to a '
        'new model sized around the layout; --process-stack builds the 3D model from a reusable stack file alone '
        '(material, height, thickness, sidewall angle per layer: no --material, --stack, --sidewall, --slices); prints '
        'per layer its material, object count and file, then the notes; '
        'exit 1 when a file or an option does not fit (e.g. a plane layer without --stack in a 3D model).',
        'check-layout FILE ... --rule RULE:LAYER[,OTHER]=MINIMUM ... [--rules RULES.json] [--slack M] [--unit M] '
        '[--cell NAME] [--tolerance M] [--out FILE] [--json]: CPU-only design-rule check of layout files '
        '(api.check_layout) -> <first file stem>_layout_check.json beside the file; prints each rule with its '
        'violations (at most 10, the report has all) and the layers without a rule; exit 0 when every rule holds, 1 '
        'when one is broken or cannot be checked (e.g. a layer without shapes).',
        f'selftest [NAME ...] [--heavy | --all] [--out DIR] [--reset] [--timing basic|split|functions] '
        f'[--all-examples] [--json] [--list]: {SELFTEST_ABOUT}. It runs the '
        'built-in checks, then the '
        'registered analytic cases (the named ones, heavy or not; else the non-heavy ones, with --heavy only the '
        'heavy ones, with --all every one) -> selftest_report_light.json, selftest_report_heavy.json (--all: both) '
        'or selftest_report_named.json (names given), plus one <case>/<run>/ run directory per run; a run '
        'rewrites only its own report files. A case is heavy when it took >= 5 s (--list marks them). --all (no '
        'NAMEs) runs everything: every case with its gpu runs and variants (with a usable GPU), then the --examples '
        'run (each example once, on its own backend) -> also selftest_report_analytic.json and examples/ run '
        'directories; exit 1 unless the cases and the examples passed. --all-examples (with --all or --examples) then '
        'runs the examples without a reference too, for their times (status no_reference: neither passed nor failed, '
        'never reused); their number and the sum of their estimates are printed first.',
        'Times: every run adds one line with where its time went to <out>/selftest_times.jsonl as soon as its test ends '
        '(--timing as for run); a reused case keeps the line of the day it ran, so --reset times everything again.',
        'times [FOLDER] [--against FOLDER] [--only selftests|examples] [--min-run S] [--top N] [--out DIR] [--json]: '
        'where the time of the runs of a self-test went (FOLDER: its report folder, default ./selftest_out; of any '
        'other folder every results folder in it) -> times.json, times.csv, times.html; prints the sums by solver '
        'method and step, the largest steps, those slower than their peers, unusual iterations, how far the prices of '
        'the machine profile are off, the changes since the measurement before (--against: of another report '
        'folder), and the compare / run commands that look closer. Runs under --min-run seconds (default 1) count as '
        'one sum.',
        'times --history [MODEL] [--module NAME] [--new-first] [--top N] [--out DIR] [--json]: the first, the previous and '
        'the current run, per solver, of a model (a model file, an example as heat/slab.json, a self-test as case/run), of '
        'a module (the examples of the folder, the self-tests and own models of its physics) or, without either, of '
        'everything -> history.json, history.csv, history.html (default ./history_out). Every run of a model file by run, '
        'compare, api.run, Compute in the GUI and every timed run of selftest is in it, also failed and stopped ones (not '
        'those ended with Ctrl-C). Kept: the first run and the newest 6 of a model with its solver choices; --new-first '
        'makes the last ones the first. A change counts when it is beyond the scatter of equal runs; runs on another '
        'machine, mesh or timing level, the first run of a program with a later one, and a self-test with a plain run get '
        'no verdict (of the last pair the solver steps are compared); a changed model starts anew. It lives in '
        'local_data/run_history beside the package, not in git (variable OPEN_SOL_RUN_HISTORY: another file, or off).',
        'Reuse: <out>/selftest_cache.json keeps per case / example its last passing record (example: also '
        'no_tolerance), the hashes of the package code units that run depended on (each top-level function and '
        'class with methods, and each file\'s module-level code incl. data classes, compared without comments and '
        'docstrings: the units that ran, those they name, and the module-level code of every file touched) and the '
        'environment (Python, numpy, scipy, cupy, backends, device); an unnamed case or example whose units, model '
        'file and environment are unchanged is not rerun: '
        'its stored record enters the report with reused true, reused_from [time], and is not printed. --reset '
        'reruns every selected one; named ones always rerun. Under a debugger or coverage tool with sys.settrace nothing is '
        'traced and nothing new is cached. The cache also keeps the last run time of every case / example.',
        'Output: per phase (the cases, each examples run) one line with the number to run and the number cached; per '
        'run test a start line "i/n  ~T left  name  (last T)" (i over every phase of the call, T left = the summed '
        'last run times of it and every later test, "+ k untimed" for those never timed) and a result line (PASS / '
        'FAIL / ERROR / NOTOL, error and tolerance or worst error / tolerance, wall seconds), plus the message of a '
        'test that did not pass.',
        'selftest --examples [NAME ...] [--out DIR] [--reset] [--json]: instead of the cases, run every examples/**/*.json '
        'of a repository checkout that has a derived value with a reference or an analytic curve on its own backend '
        '(NAMEs: only these, relative path with or without .json, or stem), two lines per example (Output) -> '
        'selftest_report_analytic.json plus one examples/<path>/ run directory each (no arrays, no figures); exit 1 '
        'when an example fails a tolerance or does not complete.',
        'check, run, show and selftest write their report files in every case, also when a build or run fails; '
        '--json also prints the report on stdout.',
        "Default --out: check and run '<model dir>/<model stem>_out/'; show of a model file the same, of a results "
        "directory that directory; selftest './selftest_out'. Directories are created as needed; files are "
        'overwritten.',
    )),
    ('Exit codes', (
        '0: success (check without errors, run completed, every selftest passed, describe / show done).',
        '1: model errors (check), a run status other than completed, a failed or erroring selftest, an incomplete '
        'documentation table (describe), a model or option an export cannot take, a file or option a layout import '
        'cannot take.',
        '2: usage errors: bad arguments, a missing model file, an unknown describe topic or selftest name.',
        '3 (check, run, app): too little free memory at that moment is the only reason (summary.json memory_shortage): '
        'a later try can pass.',
    )),
    ('JSON files', (
        'UTF-8 with ASCII escapes, indent 2. Non-finite floats are the strings "nan", "inf" and "-inf"; tuples '
        'become lists; node paths are lists of strings.',
        'Issue record: {level (error | warning | info), path [...], node (the path label, e.g. "feature '
        'em/source"), message, memory_shortage (as in summary.json; only where too little free memory is the '
        'reason)}.',
    )),
    ('check.json', (
        '{open_sol_version, status (ok | warnings | errors), model {title, file (null for a spec not read from a '
        'file)}, n_errors, n_warnings, n_infos, issues [issue records], mesh, mesh_error, meshes, transfers, study, '
        'memory_estimate, time_estimate, solvers}.',
        'time_estimate: the run-time estimate on this machine\'s stored profile (CLI profile; seconds_low / '
        'seconds_guess / seconds_high, its items; guessed_meshes: the meshes not built yet, whose number of elements '
        'and with it the time is a guess), also given as an info issue at ("study",); null without a profile '
        'or an estimate (the info says why). Its build: the same keys for building every run (build stages, upload, '
        'triangle and tetrahedron meshing: a mesh that does not change between sweep values is made once), null when '
        'it fails; the build log line "Build estimate" compares it with the measured stage times.',
        'meshes [{name, kind, mode, shape ([nx, ny] or [nx, ny, nz], null for triangles or without an estimate), '
        'elements (triangles: estimated count, else null), cells, dx_min, dx_max, max_ratio (resolved), physics (names '
        'on it), used, gpu_bytes, host_bytes (its share of memory_estimate, null without one), error (its estimate '
        'failure or null)}] per MeshSpec; transfers [{coupling, source_mesh, target_mesh, kind (interpolate | '
        'conservative), nnz, bytes}] of the couplings across meshes.',
        'solvers {physics: {role: {type, solver (the solver node, null = Automatic), backend, precision, settings}} '
        'of the roles the study uses, or null when they do not resolve (see the issues)}, or null when the model does not '
        'load.',
        'mesh = the first used mesh: {nx, ny, nz (1 in 2D), name, kind, n_cells, dx_min, dx_max, dt, npml_sides, '
        'uniform, note, wavelength_min, wavelength_source, auto_rule, custom_axes, line_blocks, line_block_hint} '
        '(triangles: nx / ny null plus n_elements, n_nodes, n_edges, pml_widths; counts include the PML cells; auto '
        'mode: auto_rule wavelength / physics / uniform_flow, the resolved wavelength_min in m and its source, "mesh" '
        'for the setting or the physics name, else null and ""; '
        'custom_axes = the axes whose cells come from MeshSpec.axes edges / segments; line_blocks {block axis: '
        '[n_blocks, block_size]} of the window cells for the line_block solver, a block along x = one grid row, and '
        'line_block_hint its cost n_blocks * block_size^3 per block axis with the cheaper one; both empty in 3D), or '
        'null with mesh_error giving the reason.',
        'study {type, dt_estimate (s or null: the smallest of the mesh Courant dt and the time_step of every '
        'time-stepping physics), n_steps (round(duration / dt_estimate) when the study has a duration, else null), '
        'n_sweep_values (1 without a sweep), n_parameter_runs (runs of a parameter study, 1 without), total_steps '
        '(n_steps * n_sweep_values * n_parameter_runs, or null), n_wavelengths '
        '(frequency_domain: the number of wavelengths solved per sweep value, else null)}.',
        'memory_estimate {gpu_steady (bytes of GPU pool memory the build keeps), gpu_build_peak (bytes at the build '
        'high-water mark), gpu_run (bytes the study adds while it runs: run_items kept once allocated, e.g. harmonic '
        'FDTD accumulators, growing point traces, plus largest_phase: the transient_items of one phase, e.g. one '
        'solve or one adjoint, freed when it ends; phases never overlap), gpu_peak (max of gpu_build_peak and '
        'gpu_steady + gpu_run), gpu_external (cuDSS direct-solver factors alive through the run, outside the pool: a '
        'fill-in rule), external_transient_items [{phase, label, bytes}] (factors alive only in that transient phase, '
        'a factor once per phase it lives in), external_extra (the largest factorisation peak on top), external_peak '
        '(gpu_external + the largest phase of external_transient_items + external_extra), device_peak (max of '
        'gpu_build_peak and gpu_steady + run_items + the largest phase of its transient_items plus the factors alive '
        'in it, + gpu_external + external_extra: checked against the GPU budget), host_search (the share of host only '
        'an eigen search holds; of several physics the largest counts), host (bytes of CPU factorisations '
        'and analyses: a fill-in heuristic), items / host_items / run_items / external_items [{label, bytes}] and '
        'transient_items [{phase, label, bytes}] largest first, largest_phase {phase, bytes} or null, room_sized '
        '[{label, unit_bytes, max_units}] (items a solver sizes to the free memory at run time, line-block chunks and '
        'wavelength batches: booked at their smallest size, which is what must fit; a run may take up to max_units), '
        'budget (the '
        'check memory_budget argument in bytes, or null), host_budget (the check host_budget argument: available host '
        'RAM in bytes, or null)}, or null when the mesh or the estimate fails. CPU estimates counted per physics and '
        'feature type (approximate; summary.json compares gpu_steady and gpu_build_peak with the measured build); '
        'validation errors when device_peak exceeds a known GPU budget or host exceeds the available host RAM (a run: '
        'both always; CLI check: the host RAM), warns above 80 % of either; without a host budget it warns above 8 GiB '
        'of host memory.',
    )),
    ('summary.json', (
        'open_sol_version, status (completed | partial | timeout | cancelled | failed), message, model {title, file, '
        'study_type}, wall_time (s: reading the model, build and study; the start of the program and what follows the '
        'study, i.e. reading the results, figures and files, are not in it; the CLI run prints the total too).',
        'build {nx, ny, nz (1 in 2D), n_cells, dt, dx_min, dx_max, npml_sides, build_seconds, gpu_bytes, '
        'session_gpu_bytes, '
        'gpu_breakdown [[build stage, bytes]] (pool use added by each stage; "build temporaries freed" is negative), '
        'stage_seconds [[build stage, wall s]] (validation + estimates first; also the "Build time by stage" log '
        'line), '
        'gpu_peak_bytes (build high-water mark of the pool), gpu_budget, gpu_estimate}, or null when no build '
        'succeeded. gpu_estimate is null or {gpu_steady, gpu_build_peak, gpu_run, gpu_run_at_budget (gpu_run with the '
        'room_sized items as large as the run sizes them in this build\'s budget), gpu_external, external_extra, '
        'external_peak, host, items / run_items / external_items [[label, bytes]], transient_items / '
        'external_transient_items [[phase, label, bytes]], '
        'host_range_bytes (cpu backend: the host items, else 0; the estimate is then the range from gpu_steady / '
        'gpu_build_peak to that + host_range_bytes, since which host items the build holds is not estimated), '
        'steady_deviation, peak_deviation (measured / estimated - 1, 0 inside that range), '
        'peak_unseen_bytes (free pool blocks stranded before the build by arrays of open Results: build '
        'temporaries placed there do not raise the pool mark, so '
        'an estimate up to this far above gpu_peak_bytes has deviation 0)}; a deviation above 25 % is also a warning.',
        'build_seconds_total (s: every build of the study summed: sweep values, refinement levels, parity sectors; '
        'one build: build.build_seconds) or null; study_seconds (s: the study runs on the built sessions, without '
        'build and post-processing; summed over sweep values, refinement levels and parity sectors) or null; '
        'results_seconds (s: derived values and sweep feature results right after each study run, e.g. resonance '
        'fits; summed like study_seconds; part of wall_time, not of study_seconds) or null; '
        'run_times {version, level (basic | split | functions), backend, wall_seconds, not_covered_seconds, parts '
        '{build | study | output: {seconds, not_covered_seconds}}, steps {box of the solve flow, e.g. '
        'solver:heat:linear: {seconds, phases {name: {calls, seconds, build_seconds, clock (exact | synced | queued: '
        'the time to start work on the graphics card, not to do it)}}}}, passes [{label, runs, seconds, reused_build, '
        'steps {box: seconds}}] of a repeated study, memory, machine, first_call, functions, parallel (null, or '
        'with --jobs {processes, threads, cases, seconds, peak_bytes} of the cases in other processes: their times are '
        'in passes, not in steps), repeats}: where the wall '
        'time went, also of a failed run; no time is counted twice, so the steps and not_covered_seconds add up to '
        'wall_seconds; null when the run never started; '
        'time_check (null without a machine profile) the run-time estimate against the runs, merged over sweep values '
        '/ levels / sectors with item labels "<run>: <item>" (an item of a solver has role, unknowns and entries of its '
        'system; dearest_price: the price that makes up most of it) and runs [{label, study_seconds, seconds_at_build, '
        'groups}] each run\'s own (several runs only); solvers {physics: {roles {role: {type, solver (the solver node, null = Automatic), backend, '
        'precision, settings (the resolved solver settings), counters}}, counters}} of the last run, how each result '
        'was computed: role counters pcg {solves, '
        'cg_iterations, unconverged_solves} (linear: heat, electric_currents, electrostatics, magnetostatics, '
        'solid_mechanics, solid_mechanics_3d), sparse_direct {back_end, factorizations, factor_seconds, '
        'recycled_solves, gmres_iterations} (linear: em_fdfd_*, em_fdfd_nonlinear, drift_diffusion, '
        'magnetic_fields_ac; shifted: heat in a thermal_noise study), line_block {batches, shifts, refinement_sweeps, '
        'rejected_shifts (re-solved by SuperLU), kept_factors, factor_solves, rejected_factor_solves, '
        'batched_operators, worst_accepted_residual} (shifted: heat thermal noise, em_fdfd_bor, em_modes; linear: '
        'em_fdfd_ez / _hz), arpack_shift_invert '
        '{eigen_solves, eigen_factorizations, operator_applications (group-index solves included), eigen_unconverged, '
        'eigen_seconds} (eigen: em_modes, em_fdfd_* in an eigenfrequency study), block_eigen {eigen_solves, '
        'eigen_iterations, eigen_single_iterations, eigen_double_iterations, operator_applications, mass_applications, '
        'preconditioner_applications, eigen_seconds, eigen_unconverged, eigen_dense_solves, eigen_block_size, '
        'eigen_last_residual} (eigen: solid_mechanics_3d on brick meshes, opt-in), explicit_kernels {} (stepper); the '
        'physics\' own counters (loops and solves outside a role) em_fdfd_* {solves}; em_fdfd_nonlinear {channels, '
        'sweeps, solves}; magnetic_fields_ac {solves}; em_modes {solves, modes_found, solve_seconds, '
        'line_block_fallbacks with a line_block shifted node}; '
        'drift_diffusion {newton_iterations, chord_steps (Newton iterations solved on the last factorised Jacobian), '
        'continuation_steps, cold_starts, rejected_predictions (continuation '
        'steps whose secant prediction did not converge), solve_seconds; frequency_response: small_signal_frequencies, '
        'small_signal_seconds}; laminar_flow '
        '{lattice_steps, solves}; a damped nonlinear loop (electric_currents / electrostatics nonlinear electrolyte, '
        'magnetostatics saturation) {nonlinear_runs, nonlinear_iterations, nonlinear_unconverged; the electrolyte also '
        'diagonal_refreshes; the tensor saturation loop also kept_preconditioner_solves (solves on a kept multigrid '
        'hierarchy or direct factor), kept_preconditioner_fallbacks (of those, rebuilt and repeated) and with a direct '
        'factor kept_factor_cg_iterations} once it ran; physics with neither are left out (ticks counts the steps of '
        'time-stepped ones).',
        'ticks and tick_unit, what one tick is (time_dependent: runner ticks, step; stationary and optimization: '
        'iterations, iteration; frequency_domain: wavelengths solved, wavelength; mode_analysis: mode snapshots, '
        'mode; eigenfrequency, optomechanics and quantum_noise: resonance snapshots, resonance; thermal_noise: '
        'factorisations, '
        'factorisation; nonlinear_frequency_domain: channel snapshots, channel; frequency_response: frequencies '
        'solved, frequency), t_end (s; 0 in studies without time '
        'steps), warnings [text], errors [text], issues [issue records of a failed build], traceback (text).',
        'memory {pool_used, pool_reserved, device_free, device_total, budget, other, host_available (available host '
        'RAM, null when unknown), build_gpu_bytes, session_gpu_bytes} in bytes, or null: pool_used and gpu_bytes are process-wide, session_gpu_bytes is the '
        'share of this build. failed_build_memory: null, or of the last failed build {breakdown [[build stage, '
        'bytes]], total_bytes, peak_bytes, budget, failed_owner (the stage that raised), estimate}.',
        'derived {name: value} at the end of the run (along it: derived_series, below; the largest or smallest over '
        'every step: derived_extremes); derived_units {name: unit} of those whose unit is known '
        '(DerivedValueSpec.unit); derived_reference {name: reference} and derived_error '
        '{name: relative error} of the derived values with a reference; sweep null or {parameter, values, derived '
        '{name: [value per sweep value]}, '
        'reference {name: [reference per sweep value]} and error {name: [relative error per sweep value]} (derived '
        'values with a reference; a failed value keeps its reference), results [{"physics.feature": digest} per '
        'sweep value], failed [{index, value, message, memory_shortage} per value whose build or run failed], '
        'converged [true | false '
        '| null per sweep value: fixed_point.converged and nonlinear_solve converged, null for a failed value or '
        'without such an iteration], curve_error '
        '{name: [curve_error record per sweep value]} of the analytic curves on a feature result, derived_series '
        '[derived_series record or null per sweep value], derived_extremes [record or null per sweep value], '
        'builds (model builds of the sweep: 1 with '
        'SweepSpec.reuse_build, else one per value), with SweepSpec.keep_fields also snapshot_times [[s] per '
        'value] and snapshot_labels [[text or null] per value] of the kept snapshots (results.npz sweep_snapshot); '
        'with SweepSpec.continue_previous continued true (rows in run order, values may repeat), with '
        'SweepSpec.peak_value peak (its record; the values the search added follow the listed ones)}.',
        'derived_series null or {kind xy, x [time s or wavelength m per stored snapshot, in record order], x_label '
        'Time | Wavelength, x_unit, y_label, series {name: [value per point]}, series_units}: every derived value '
        'without a source evaluated on the live state at each snapshot of a time_dependent or frequency_domain run '
        '(also once the 1 GB snapshot limit stops storing fields; NaN and one warning where it fails), null below 2 '
        'points; parity-sector runs give null. Python: results.summary()[\'derived_series\'].',
        'derived_extremes {name: {value, time [s], position [x, y(, z)] [m] or null}} of the derived values with '
        'over_time in a time_dependent run: the largest or smallest value over every step (rises_to / falls_to: the '
        'time the level was reached), when it was, and for the '
        'operations max and min where (in the drawn part of a mirrored model); {} without.',
        'wavelength_fixed_points (frequency_domain coupled wavelength scan only) [{wavelength, converged, '
        'iterations, relative_change, tolerance} per solved wavelength with a fixed-point loop]; fixed_point then '
        'holds converged = all of them, the largest iterations and relative_change.',
        'run_memory null or {measured_bytes (pool high-water mark of the run since its build), estimated_bytes '
        '(gpu_steady + gpu_run_at_budget of the estimate), unseen_bytes (as peak_unseen_bytes of the build), deviation '
        '(measured / estimated - 1)}; external_memory null or the '
        'same record of the cuDSS factors outside the pool (measured_bytes: high-water mark of the live factors since '
        'the build started, a plan counting its peak estimate; estimated_bytes: the estimate\'s external_peak; null '
        'when neither side has any); phase_memory {physics: {run phase (as the memory estimate names it, e.g. eigen '
        'solve, select resonance): {measured_bytes (the pool\'s reserved growth during the phase), unseen_bytes (free '
        'pool blocks at its start it may have reused), reported_external_bytes (cuDSS plan figures of the factors '
        'planned in it), entries}}} of the phases the study measures (gpu runs; each the largest over its entries), '
        'else {}; parameters {name: value} '
        'of the built session (a sweep: the value the run ended on) or null; sweep_index (0-based) of the sweep value '
        'that top-level derived, fields and results belong to, or null.',
        'Study-specific keys, present only when that study ran: optimization {iterations, evaluations, design_cells, '
        'objective_initial, objective_final, continuation_stages, robust, scenario_objectives, eta_sensitivities, '
        'message; with a shape_region edge_sensitivities and at_bounds {parameter: lower | upper} (ended on that '
        'bound), with several starts of it best_start, start_seed and starts [{start, status (completed | failed | '
        'cancelled), initial, final {parameter: value}, objective_initial, objective, iterations, evaluations, '
        'stopped, at_bounds}], where objective_initial is that of start 1 and iterations, evaluations count all; with '
        'a minimum width / gap length_scale; with retune '
        'scenario_wavelengths and scenario_linewidths {scenario: {physics: m}}; with q_limit q_limit {limit, '
        'objective_with_loss, objective_without_loss}: see that study} (optimization); noise_frequencies [Hz] '
        '(thermal_noise; quantum_noise: the analysis frequencies; empty unless completed); quantum {features '
        '[{feature, kind, physics}], optical [{physics, mode, ...}], mechanical [{physics, ...}], ...} (quantum_noise; '
        'its quantum stages add entries); n_modes (mode_analysis: mode snapshots); n_resonances '
        '(eigenfrequency, optomechanics, quantum_noise: resonance snapshots); '
        'response_frequencies [Hz] (frequency_response: the '
        'solved ones in solve order) and frequency_sweep {method, physics: {name: reduced-model info}} '
        '(frequency_response with sweep_method adaptive / modal; see that setting); resonance_window {physics, mode, '
        'frequency, linewidth [Hz], q_factor, loss_from, frequency_start, frequency_stop [Hz], shape_share (of the '
        'shape followed so far), others [mode numbers in the window], response_peak [Hz], response_share, driven_lines '
        '[[Hz, Hz]]} (frequency_response, quantum_noise with frequency_range resonance; a sweep has one per value in '
        'its column of that name); wavelength_sweep {physics: {method, '
        'tolerance, max_basis, exact_solves, reduced_solves, rejected_tries, restarts, deflated, basis_size, '
        'worst_accepted_residual, acceptance}} (frequency_domain with sweep_method reduced); n_channels (channel snapshots), nonlinear_solve {physics: {mode, order, '
        'channel_solves, sweeps, converged, residual, tolerance, residual_history, continuation_steps, method, '
        'gmres_iterations, backtracks, stop_reason, power_sweep (with a power_sweep feature)}} and feedback '
        '(solution-feedback record or absent) (nonlinear_frequency_domain).',
        'convergence (StudySpec.adaptation; also convergence.json, Results.convergence()) {target, method, tolerance, '
        'max_levels, growth, max_cells, anisotropic, meshes [refined], levels [{level, cells {mesh: cells incl. '
        'padding}, window_cells {mesh: n}, n_cells, refined_cells (window cells of the refined meshes), value (target), '
        'relative_change, derived {name: value}, study_seconds, gpu_steady (estimate, bytes), status}], richardson null '
        'or {cells, values, levels, order_cells q, order (q x dimensions), dimensions, extrapolated, error_estimate, '
        'relative_error_estimate, coefficient C} of v = v_inf + C N^-q over the last three levels, richardson_note, '
        'converged, stop_reason (converged | max_levels | max_cells | memory | no_refinement | not_finite | cancelled | '
        'failed), message, adapted_meshes [MeshSpec objects of the last level]}; fields, results and derived are the '
        "last computed level's, ticks and study_seconds sum the levels; StudySpec.adaptation keep_levels adds the "
        "earlier levels' snapshots labelled 'level k: ...'.",
        'estimation (StudySpec.estimation) {method, parameters [names], initial / lower / upper (null = unbounded) / '
        'fitted {name: value}, standard_errors {name: value} or null, correlation [[...]] or null, own_shares {name: '
        '0 .. 1} or null (the part of the effect of a parameter on the compared values that no combination of the '
        'others can copy: 1 / sqrt(cov_ii (J^T J)_ii); two parameters of correlation 0.999: 0.045, and below that a '
        'warning), trade_offs [[names that such a fit does not tell apart]], rank, '
        'reduced_chi_square, statistics_note, absolute_sigma, cost (0.5 sum r^2 at the best point), cost_initial, '
        'best_evaluation, evaluations, max_evaluations, targets [{derived, measured, sigma, model, residual}], curves '
        '[{source, n_points, rms_residual, max_abs_residual}], history {evaluation [k], cost [per evaluation], '
        'parameters {name: [value per evaluation]}}, live_is_best, converged, stop_reason (converged | '
        'max_evaluations | not_finite | failed | cancelled), message}; fields, results and derived are those of the '
        'best-point run (a cancelled search: the last run), ticks = evaluations (tick_unit evaluation), study_seconds '
        'sums every run.',
        'parameter_study (StudySpec.parameter_study; the runs also as parameter_study.csv; Results.parameter_study()) '
        '{method, seed (null without random samples), names, nominal {name: value}, planned_runs (without the nominal '
        'one), distributions {name: {distribution, spread (absolute), lower, upper}}, correlations, builds, run_index '
        '(0-based run that top-level derived, fields and results belong to; past the table: a cancelled run), partial '
        '(true: stopped early, statistics of the finished runs), counts {runs, completed, not_converged, failed}, '
        'statistics {derived name: {n, min, max, left_out, random samples also mean, std (n - 1), standard_error (of '
        'the mean; latin_hypercube: an upper estimate), percentiles {"5", "50", "95"}}}, yield null or {confidence, '
        'interval_method (wilson | null), results {name: {lower, upper, passed, runs, fraction, interval [low, high] '
        'or null, computed {runs, fraction, interval}}}, all (the same record of all limits together)}, sensitivity null '
        'or {derived name: {coefficients {parameter: {standardised, standard_error, slope}} or null, r_squared, note}} '
        '(least-squares line through the samples: a low r_squared = the result is not linear over the spread), table '
        '{label, kind (nominal | sample | corner | grid | list), status (completed | not_converged | failed), message, '
        'memory_shortage [null or as in summary.json], '
        'parameters {name: [value per run]}, derived, reference, error {name: [value per run]}, within_limits}, '
        'kept_fields [runs whose stored snapshots are kept: Results.run_results], with study.sweep too also sweeps [{run, '
        'parameter, values, derived, failed, converged}] (the sweep table of the runs, of at most 40 evenly chosen '
        'ones), message}. Failed and not converged runs are in no statistic; fraction counts them as outside the limits, '
        'computed leaves them out; the nominal run is in the table only.',
        'parity_sectors null or (study setting parity_sectors) {faces [mirror faces], labels [sector label per run, '
        "the model's own signs last], status [per sector], combined (derived holds the quadratic-total combination), "
        'derived {name: [value per sector]}, results [{"physics.feature": digest} per sector], combined_results '
        '{"physics.feature": digest} (Results.sector_result(..., combined=True)), snapshot_sectors '
        '[sector label per snapshot, "" for a combined one]}; derived, fields and results of the summary are then the '
        'combination (derived) and the last sector (fields, results); ticks and study_seconds sum the sectors. With a '
        'parameter sweep: this block is the last value\'s, sweep derived holds the combined values per sweep value, '
        'sweep results the last sector\'s results per value and sweep sector_derived [{name: [value per sector]} per '
        'sweep value].',
        'curve_error {name: {max, rms, n_points}} of every analytic curve, evaluated at the simulated samples (a '
        'feature result: its t / iteration, wavelength, angle (far field: every wavelength, both normalised to their '
        'peak), x or table x_column; a line: the containing-cell profile points, the analytic at the sampled cell '
        'centres (tetrahedra: the solution and the analytic at the sample points); sweep: the swept values '
        'against its series quantity) on the finite points: max = max |simulated - '
        'analytic| / ptp(analytic) (the analytic range: an absolute temperature against its rise; max |analytic| for a '
        'flat curve, absolute when that is 0), rms likewise; target sweep: |simulated - analytic| / |analytic| per '
        'swept value (curves spanning decades). A curve that cannot be compared (series fft or ratio, series "" '
        'with several candidates, no result) has max and rms NaN, n_points 0 and a note; with unavailable true its '
        'reference has no value at these parameters, which misses no tolerance.',
        'derived_curves {name: {plot, label, unit, x_label, x_unit, x [abscissa values], y [values], with a '
        'reference also y_reference and curve_error {max, rms, n_points (, note)}} or {plot, error}} of every derived '
        'curve over the final results (a sweep: its last value) or, with "sweep:NAME" inputs, over the sweep.',
        'across_sweep (derived values across a parameter sweep, source "sweep"; only with such values or curves; '
        'Results.across_sweep()) {parameter, derived {name: value}, reference {name: value}, error {name: relative '
        'error}, left_out [{index, value, reason}] (points that failed or did not converge)}; in a parameter study '
        'they are the columns of its table instead.',
        'iteration_history [stream] (core.iteration_log, also the GUI\'s live Iterations tab): one record per '
        'recorded iterative loop of the run (CG / GMRES / LOBPCG residuals per solver role, nonlinear updates, the '
        'coupled fixed point, feedback rounds, harmonic pulse decay, optimization objective, estimation cost; not '
        'ARPACK or direct solves) = {key, physics ("" = the study), task, method, quantity, tolerance (null: none), '
        'log_y, x_kind iteration | step | time, x_label, solve_label, version, solves (solves of the loop in the '
        'run), current {solve, x, y} (the last solve\'s curve), previous {solve, x, y} or null, per_solve {solve, '
        'last_x, final} (one row per solve)}, each curve thinned to at most 400 points (first and last kept); [] '
        'when no iterative loop ran; absent when the study did not finish (the GUI tab still shows that run).',
        'fixed_point {converged, iterations, relative_change, tolerance} of the coupled stationary loop (stationary; '
        'frequency_domain: the background solve, a coupled wavelength scan: over all wavelengths), or null (time_dependent, or no physics loop: a single pass). A run '
        'that did not converge keeps status completed (partial for a sweep with failed values) and says so in '
        'message; its derived values and results are those of the last iteration.',
        'conservation (null when the run did not finish) {status ok | warning | failed | none (nothing checked) | '
        'error (the checks raised: error text; or one record is broken: skipped says why), '
        'checks [{check, physics, source (feature, "solver" or "terminals"), '
        'label, residual (relative, >= 0), warn_above, fail_above (null: never fails), status ok | warning | failed, '
        'terms {name: value}, note}], skipped [{check, physics, source, reason}]}: cheap balances of every run '
        '(model.conservation CHECKS): em_power_balance (em_fdfd_ez / _hz, worst driven solve: source power '
        'from the rhs = power out of the window (into the absorbing layers) + absorbed + magnetic loss), s_reciprocity '
        'and s_passivity (eme_ports S-matrix), mode_fraction_passivity (normalised mode monitor fractions <= 1), '
        'terminal_current_sum (stationary electric_currents / electrostatics terminals and voltages without '
        'injections, drift_diffusion ohmic and Schottky contacts; no mirror planes), heat_balance (heat on tensor '
        'meshes, last solve: heat input + boundary inflow = losses + stored rate), acoustic_energy_balance '
        '(pressure_acoustics_transient: the discrete energy change since t = 0 = load + held-value work - impedance '
        'losses), ray_energy_balance (ray_acoustics: emitted = absorbed + escaped + leaked + remaining + dropped ray '
        'energy), resonance_q_positive (resonance tables of a '
        'physics without gain media: max -1/Q; the log says it once per run, in its own line), '
        'resonance_loss_budget (loss_budget tables: max budget_residual and '
        'ports over-counting the out-flow; warning only), quantum_uncertainty (quantum_noise xy results with an '
        'uncertainty_margin: 2 x max(0, 1/2 - least symplectic eigenvalue) of the steady covariance; warning above '
        '1e-6, failed above 1e-3), quantum_commutator (the same results: the larger of commutator_residual and '
        'output_commutator_error, skipped without either; warning above 1e-8, failed above 1e-4). Above warn_above '
        'a warning line; above fail_above an error '
        'line and status failed (completed / partial runs; message names the check). Results of every sweep value are '
        'checked, solver balances only on the last build.',
        'stored_fields ["physics.component"], field_meshes {"physics.component": name of the mesh the field lives on}, '
        'meshes [{name, kind (tensor | triangles), shape (cells incl. padding, null on triangles), elements (triangles, '
        'else null), cells, window_cells, dx_min, dx_max (m: physical cell lengths, element edges), physics [names], '
        'ledger [[build stage, bytes] of the build memory ledger lines of this mesh]} per built mesh], stored_cuts '
        '[[axis, cell-centre position m] of the 3D stored cut '
        'planes every snapshot holds], arrays (one line: how to read the curves and fields of this run as arrays; null '
        'without any), fields {key: field digest}, results {"physics.feature": result digest: of a curve '
        'only min / max, no arrays, or {kind, error: the result '
        'failed}}, results_not_applicable {"physics.feature": {kind, filled_by [study types], effect}} (features '
        'whose result this study type does not fill: no error, no warning; effect: one sentence on what the feature '
        'still does in this study, e.g. a port in an eigenfrequency study, "" when nothing), snapshot_times '
        '[s], snapshot_labels [text or null per '
        'snapshot: "lambda = <nm> nm" for frequency_domain, "mode <k>: n_eff = <value>" for mode_analysis, '
        '"resonance <k>: lambda = <nm> nm, Q = '
        '<value>" for eigenfrequency (solid mechanics: "resonance <k>: f = <value> Hz"; optomechanics and '
        'quantum_noise: "mechanical mode <k>: f = <value> Hz, g0 / 2 pi = <value> Hz", quantum_noise without a '
        'mechanical physics: one "quantum noise"; mirror faces add the parity: "mode <k> [x_lo symmetric]: '
        '..."), "iteration <k>: J = '
        '<value>" per accepted iteration and "final: J = <value>" for optimization, the mode labels then "thermal '
        'noise" for thermal_noise, "channel <name>: lambda = <nm> nm" for nonlinear_frequency_domain, "f = <value> '
        'Hz" for frequency_response, null for time '
        'snapshots; parity sectors: "<label> [<sector>]" and the combined ones], live_snapshot (index of the snapshot '
        'holding the state Results.field reads when that is not the last: resonance 1 of eigenfrequency / '
        'optomechanics / quantum_noise, '
        'mode_index of mode_analysis; else null), snapshot_solutions (per snapshot the physics whose '
        'every field and 3D cut the live GUI session renders from a kept solution; empty lists headless), wavelengths '
        '[m] (frequency_domain only: the solved list in '
        'solve order, one snapshot each: shorter than requested after a cancel or timeout), harmonic_pulse '
        '(frequency_domain only: null without an em_fdtd_* physics, else {steps, simulated_time [s], stop_reason '
        'decayed | max_duration | cancelled, final_energy_ratio (window field energy / its peak at the end), '
        'source_end [s]} of the harmonic FDTD pulse), files {summary, log, arrays (results.npz or null), meshes '
        '(meshes.npz or null), model (model.json or null), figures ["figures/<name>.png"], pages [web pages of run '
        '--html], exports [file names written '
        'from feature results, e.g. the Touchstone <feature>.sNp of an sparameters feature or of an em_fdfd_3d '
        'touchstone feature, the SPICE <feature>.sub of a matrix feature; <physics>.<feature>.<ext> when another '
        'physics of the run has a feature of the same name, so no file overwrites another (the .sub\'s subckt then '
        '<physics>_<feature>); the result\'s export_file names the written file]}.',
        'status failed: see message (an out-of-GPU-memory failure says so and names the budget and the remedies), '
        'issues, errors (list of texts, each different error once, with the sweep values or parameter-study runs it '
        "cost behind it: '<error> (sweep P = 1, 2: the results are NaN)') "
        'and traceback; memory_shortage: null, or {where host | gpu, needed_bytes (at least), available_bytes, '
        'total_bytes '
        '(of the machine; each null when not known)} when only too little memory free at that moment stopped the run '
        '(or '
        'every lost value of a partial one): the model can be good and a later try can pass while needed_bytes is '
        'below total_bytes; the command line then ends with exit code 3, also of check and app; timeout: '
        'max_wall_time was reached and the results are partial; partial: '
        'a sweep finished but some values failed (message "k/n sweep values failed ...", sweep.failed; their derived '
        'values are NaN and their results empty).',
        'A digest that cannot be computed is {error: "Type: message"}. A result that may be wrong adds its warnings '
        '[text] to its digest; the summary warnings hold them as "<physics>.<feature>: <text>", each text once. '
        'A result that the study does not solve for '
        '(support reactions in an eigenfrequency run) has no entry in results, the log says so. A partial sweep whose '
        'last value failed keeps the sweep table but has empty fields and results.',
        'When writing the report itself fails, the status is failed (exit 1) and summary.json holds only '
        'open_sol_version, status, message ("post-run failure: Type: message; the study ended <its status>"), '
        'errors, traceback, memory_shortage and files; when even that cannot be written, Results.summary() holds it '
        'with files null '
        'and the reason in errors.',
    )),
    ('show.json', (
        '{open_sol_version, kind (model | results), path, outline, check, summary}: outline (model: title, '
        'description, parameters with their evaluated value, domain, geometry, selections, materials, physics with features, '
        'couplings, mesh, solvers, solver_defaults, study, derived_values, analytic_curves, derived_curves) or null, '
        'check {n_errors, '
        'n_warnings, n_infos} (model) or null, '
        'summary (results: the summary.json content, or {error: "Type: message"} with exit code 1 when the '
        'directory cannot be loaded) or null.',
    )),
    ('selftest_report_<subset>.json', (
        '{open_sol_version, passed (bool), n_cases, n_passed, n_failed, n_error (cases with status error, not in '
        'n_failed), subset (light | heavy | named: which '
        'registered cases the file holds), n_skipped (registered cases not in it), n_reused, reused [case names whose '
        'stored record was reused, counted as passed], wall_time, device {device_id, name, '
        'kind (gpu | cpu), device_total, device_free, budget} [bytes] or null, warnings [text], cases [{name, label, '
        'description, status '
        '(passed | failed | error), measured, expected, error, tolerance, details, message, wall_time, '
        'vram_deviation, vram_part, vram_verdict, vram_max_bytes, count_deviation, count_item, runs {run name: {status, wall_time, message, out_dir, timing, '
        'vram, counts}}, variants (cases with '
        'variants only) {variant name: '
        '{status (passed | failed | error | skipped), backend, precision, measured, expected, error, tolerance, '
        'details, message, wall_time, runs}}}]}.',
        'A variant repeats the case\'s runs on another backend and / or solver precision (run directories '
        '<case>/variant_<name>/<run>/) and judges the same check against its own tolerance; a failed or erroring '
        'variant fails the case, a gpu variant without a usable GPU is skipped.',
        'timing {build_seconds (summary build_seconds_total), study_seconds, output_seconds (run() after the study: '
        'summary, host copies, files; plus summary results_seconds: derived values and sweep feature results), '
        'n_cells, ticks, cell_ticks_per_second (time_dependent: n_cells * '
        'ticks / study_seconds, else null), solvers} from the run summary, or null when the run raised: a '
        'performance baseline, comparable only between reports of one machine (the first run of an engine in a '
        'process also loads its compiled kernels); the solvers counters are machine-independent.',
        'vram (gpu runs with a memory estimate, else null) {kept, build_peak, run, external: {measured_bytes, '
        'estimated_bytes, deviation (measured / estimated - 1), verdict, beyond_floor (differ by more than 100 MiB)} or '
        'null, deviation, part, verdict, beyond_floor}: kept / '
        'build_peak from the summary build ledger, run = summary run_memory, external = summary external_memory. The '
        'estimate counts the big arrays held at the same time, so it sits just below the measured bytes: verdict over '
        '(it books more than was held: the estimator misreads the solver), unaccounted (more than 25 % held beyond '
        'it: an array no item lists, or memory the code could free) or empty; deviation / part / verdict = the worst '
        'part (one with a verdict first, then one beyond the floor, then the largest |deviation|). counts (null without a run-time estimate or counted items) {deviation, item}: the time_check '
        'item (predicted count with a summary counter, e.g. CG iterations) whose measured / predicted - 1 is the '
        'largest, signed, and its label (0 and null when none is off by more than one). vram_deviation, vram_part, '
        'vram_verdict, count_deviation / count_item (case and example records) = the worst / largest over its runs '
        '(null without one), vram_max_bytes the largest measured_bytes of any vram part over its runs: the memory '
        'estimators / time recipes to update (CLI: "vram -40% max 1200 MB  counts +200% (item)" '
        'after the time split; - = the estimate books too much, + = more held than estimated).',
        'A case passes when its error is finite and error <= tolerance; a run that does not complete fails its '
        'case, and an exception in the comparison makes it an error. The message of a failed case names its failed '
        'checks with value and limit (at most five; all of them in its details).',
        'An interrupted selftest writes the cases already run (passed false, a warning says so); a failing progress '
        'callback is dropped with a warning.',
        'Built-in cases, run first: examples_validate (every examples/**/*.json of a repository checkout loads and '
        'validates without errors; it fails where there is no examples folder), '
        'api_reference_current (the full reference passes its documentation checks, and describe finds a few names, '
        f'misspelt names and words; a written copy, {REFERENCE_FILE}, that is out of date is named and does not '
        'fail), '
        'describe_topics (describe answers every topic it lists), '
        'import_contracts (every package import keeps the layering rules of model/import_contracts.py) and '
        'structure_index_current (the repository module index equals the text generated from the module '
        'docstrings); they run in the light, heavy and all subsets and appear in each of their report files; a '
        'named run (names) runs only the built-ins it names.',
        'A selftest --all run writes the light and the heavy file from one run (wall_time, device and warnings are '
        'the whole run\'s), then the examples file; api.selftest returns the combined dict with subset all, '
        'report_files [names] and examples {passed, n_examples, n_passed, n_failed, n_error, n_no_tolerance, '
        'n_no_reference, n_skipped_backend, n_reused, wall_time, warnings}; its passed also needs the examples run.',
        'Before a report file (this one or an examples file) is overwritten, its timing summary goes to '
        '<file stem>_prev.json {source, written (file time), open_sol_version, subset, passed, counts, '
        'n_reused, wall_time, device, cases {case name or example path: {status, wall_time, reused}}}: the previous '
        'run to compare run times with (a reused case keeps its stored wall_time; compare --reset runs).',
    )),
    ('selftest_times.jsonl', (
        'One JSON object per line, appended as the tests end; kind session {session (name = start time), format, '
        'version, commit, uncommitted, machine {cpu, gpu, threads}, environment, subset, timing, profiles}, run {session, '
        'key, group (selftest | example), name, variant, run, measured, position (runs this process did before), status, '
        'test_status, folder, model (file), record}, test {session, name, group, status, seconds, run_seconds}, end '
        '{session, reused, messages}. The last five measurements of a run stay.',
        'record: {level, backend, study, wall_seconds, not_covered_seconds, parts {build, study, output: s}, first_call '
        '{imports_seconds, graph_captures}, dimensions, cells, elements, ticks, tick_unit, passes, physics {name: {type, '
        'mesh, cells, elements}}, memory {baseline_bytes, peak_bytes, method, device_peak_bytes}, steps {box of the '
        'solve flow: {seconds, phases {name: {calls, seconds, clock, build_seconds}}, device_peak_bytes}}, solvers {box: '
        '{type, backend, precision, assigned, settings, counters}}, estimate {profile, study_seconds, predicted_seconds, '
        'not_estimated, groups [{step (null: the rest of the study), timer, unknowns, entries, runs, measured_seconds, '
        'estimated_seconds (at the measured counts), items [{label, unit, count_kind, predicted_count, measured_count, '
        'estimated_seconds, dearest_price}]}]} or null without a machine profile}: summary.json run_times, solvers and '
        'time_check in short, without what is 0; phases under 0.2 % of the run are summed as "small phases".',
    )),
    ('times.json', (
        '{format, version, created, source, only, min_run_seconds, sessions [{session, version, commit, uncommitted, '
        'machine, subset, timing, profiles, runs}], overview {groups {selftest | example | run: {runs, seconds}}, runs, '
        'seconds (what the tables hold), short_runs, short_seconds, not_completed, first_imports_seconds, '
        'not_covered_seconds, check_seconds (references and checks of the self-tests)}, tables {name: {title, note (what '
        'its numbers mean and their limits), columns, units {column: unit}, rows [{column: value or null}]}}, curves '
        '[{what, dimensions, phase, unit, size_kind, sizes, seconds_per_unit, runs}], commands [{run, step, seconds, why, '
        'command, get_model (writes the model file again when it is gone, else null)}], notes}. No time holds the first '
        'imports of the program.',
        'tables: solvers {method, seconds, share, runs, worst_run, worst_seconds, factorise, solve, clock, used_by}, steps '
        '{step, ...}, phases {step, phase, ..., clock}, largest, slower_than_peers {run, step, what, phase, unit, count, '
        'size, size_kind, seconds, expected_seconds, ratio, gain_seconds, peers} (most to gain first), scaling {what, '
        'dimensions, phase, unit, size_kind, points, smallest, largest, exponent (null: too few sizes), scatter, '
        'seconds_at_largest, seconds, memory_exponent, bytes_per_size}, prices (by work item) and price_kinds (by price of '
        'the machine profile) {..., ratio (measured / estimated, median), ratio_low, ratio_high (8 of 10 runs), '
        'within_band, band_needed, band_when_corrected, farthest_run, farthest_ratio}, iterations {run, step, what, '
        'finding, value, typical, seconds}, changes {run, step, what, seconds_before, seconds, difference, ratio, '
        'verdict, iterations_before, iterations} with compared_runs, only_now, noise_ratio, overall_ratio, against, '
        'differences (other machine, timing level or packages), functions (runs of --timing functions).',
        'times.csv: one row per run, step and phase of every completed or failed run, the short ones too: run, group, '
        'measured, session, position, status, study, backend, dimensions, wall_seconds, step, title, method, phase, '
        'calls, seconds, clock, size, size_kind (unknowns | cells), iterations. times.html: the tables and the curves of '
        'time against size.',
    )),
    ('history.json', (
        '{format, version, created, scope {kind (model | module | models | all), name}, models, summary {models, verdicts '
        '{verdict: number of models as written}, against_previous, against_first {models, seconds_before, seconds (sums over '
        'what can be compared)}}, notes}: open_sol.times_report.history.query().',
        'models [{model, group (example | selftest | file), name, title, file (null in a written file), modules, types, '
        'problem (digest of what is computed), as_file (the model file as it is; false: other parameters or another mesh), '
        'changed (null, or that the file was changed since), earlier [{problem, runs, last, seconds, as_file}], series '
        '[{choice, solver (what the model asks for), as_written, backend, runs, noise_ratio, noise_from, first, previous, '
        'current, against_previous, against_first}]}].',
        'first, previous, current: null or {id, measured, status, seconds (without the first imports), steps {box of the '
        'solve flow: {title, method, seconds, iterations, size, size_kind}}, iterations, memory_bytes, device_bytes, '
        'unconverged, cells, ran {solver box: method}, via (run | gui | compare | selftest), warm (not the first run of '
        'its program), timing, version, commit, uncommitted, machine {cpu, gpu, threads}, libraries}. against_...: '
        '{verdict (slower | faster | same | not comparable | not completed | no earlier run), ratio (current / earlier), '
        'difference_seconds, differs [{what, text, blocks}], steps [{step, title, seconds_before, seconds, ratio, verdict, '
        'iterations_before, iterations}] (those that changed; of a self-test and a plain run: only solver steps)}.',
    )),
    ('selftest_report_analytic.json', (
        'Only examples with a derived value with a reference or an analytic curve are selftest examples (the others '
        'are not run or listed; naming one is a usage error); each runs once, on its own backend '
        '(solver_defaults.backend).',
        '{open_sol_version, passed (no failed or erroring example), '
        'n_examples, n_passed, n_failed, n_error, n_no_tolerance, n_no_reference, without_reference [the examples run only '
        'for their times, --all-examples: the same records, status no_reference], n_skipped_backend, skipped_backend [example paths setting backend gpu, not run without a usable '
        'GPU], n_reused, reused [example paths whose stored record was reused], wall_time, device, '
        'warnings, ranking '
        '[{example, kind (derived | curve), name, error, tolerance, ratio, flags}] of the entries with a tolerance by '
        'ratio = error / tolerance (non-finite first, then descending), without_tolerance [the same rows] by error, '
        'examples [...], report_files [its own file name; [] without out_dir]}.',
        'Example: {example (path under examples/), title, status (passed | failed | error | no_tolerance), '
        'run_status, message, wall_time, out_dir, worst_ratio, flags, backend (the run\'s; null when the file did not '
        'load), timing, vram, counts, vram_deviation, vram_part, vram_verdict, vram_max_bytes, count_deviation, count_item (as a selftest run / case), derived '
        '[{kind, name, value, reference, error, '
        'tolerance, ratio, flags (+ per_value_error in a sweep, unavailable [indices of the values whose reference '
        'has no value, left out of error])}], curves [{kind, name, target, series, error (the '
        'curve_error max; a sweep: the worst value), rms, n_points, tolerance, ratio, flags, note (+ '
        'per_value_error, unavailable)}]}. A sweep derived value: value / reference lists per value, error the worst value.',
        'Flags: over_tolerance, nonfinite, not_compared (curve without simulated counterpart), '
        'reference_unavailable (the reference has no value at the parameters of the run), suspicious_exact '
        '(error < 1e-9 for a simulated quantity with a non-zero reference: the reference likely reads the result), '
        'sweep_not_converging (the sweep changes the mesh dx, auto mode points_per_wavelength, and the error at the '
        'finest mesh is not below the one at the coarsest; not when every error is below 1e-9). An entry with a '
        'tolerance fails on over_tolerance, '
        'nonfinite, not_compared or reference_unavailable; error: the run did not complete (failed, '
        'partial, timeout) or raised.',
    )),
    ('Digests', (
        'field: {physics, component, label, unit, shape [nx, ny], min, max, mean (area-weighted over the cell '
        'areas), abs_max, abs_max_at [x, y] (cell centre of the largest |value|, m), n_nonfinite, time, '
        'time_label}; statistics over the finite cells, null when none is finite. normalised (only of a field '
        'that shows a solved mode: resonance, waveguide or buckling mode): what it is scaled to, as "peak |u| = 1 m"; '
        'unit and the numbers are those of that scale, no amplitude of a real motion. 3D models: of the cut `plane` '
        '[axis, position] (the mid-height z cut; where that one has no value of the field the first picture, and '
        'stored_plane is the cut Results.field returns); pictures [{plane, outside (true: the cut lies beside the '
        'field and gets no figure; null = not known)}] the cuts the figures and web pages show: the study '
        'stored_cuts, without one that meets the field a z plane through the structure, else through the largest '
        '|value| (a run saved before this has none); region {min, max, '
        'abs_max, abs_max_at [x, y, z], where (element nodes, element centres or cells), cut_outside (true / false; '
        'null = not known)} is the range over the whole field in the drawn part of the domain: read that one. 2D: '
        'region only for a field that part of a triangle mesh holds.',
        'timeseries: {kind, component, unit, n_samples, t_start, t_stop, min, max, final}.',
        'flux_spectrum: {kind, unit (of power: a.u., W/m or W), n_wavelengths, wavelength_min, wavelength_max, '
        'power_min, power_max, wavelength_at_max}; power statistics over the finite values.',
        'dft_fields: {kind, quantity, shape, n_wavelengths, wavelengths, intensity_max [max per wavelength of the '
        'intensity of the monitor quantity (|E_z|^2 or |E_x|^2 + |E_y|^2)] or null}.',
        'far_field: {kind, quantity, unit, n_wavelengths, n_angles, wavelengths, power_max [per wavelength: the '
        'largest finite power], angle_at_max_deg [per wavelength]}.',
        'xy: {kind, x_label, x_unit, n_points, x_min, x_max, series {name: {unit, min, max, x_at_max}}}; statistics '
        'over the finite values only (NaN marks a value that could not be computed).',
        'table: {kind, columns, units, n_rows, rows [the first 50 rows]}.',
        'mode_shapes: {kind, n_nodes, n_triangles, n_resonances, frequencies [Hz per mode, resonance order], bloch_k '
        '[rad/m per axis]}.',
        'Values that cannot be computed (empty arrays, no finite value) are null.',
    )),
    ('results.npz', (
        'np.savez archive, read with np.load(path, allow_pickle=False); written unless run --no-arrays '
        '(save_arrays=False).',
        'field/<physics>.<component>/values (float32 (nx, ny) window cells), .../x_edges and .../y_edges (float64 '
        'cell edges, m). Fields that are the same everywhere (values, display, cells, node_values) are saved as one '
        'number, an array of shape (1, 1) (node_values: (1,)), their shape in metadata shapes. Polar / '
        'spherical domains: field/<physics>.<component>/cells (float32 (nr, n_angle)) in place of values and edges, '
        "on the grid mapped_grid/<grid>/x_edges (r - radius_min, m), y_edges (angle - angle_min, rad), ... (<grid> = "
        'metadata fields[key].mapped.grid); snapshots alike. Results.field and snapshot_field draw the image or, with '
        'native=True, give the cells. On a triangle mesh values is an image over the window; the '
        'values on the mesh are '
        'field/<physics>.<component>/node_values (float32 (n,)) at triangulation/<table>/nodes (float64 (n, 2) m) with '
        'triangulation/<table>/triangles (int32 (k, 3)), <table> = metadata fields[key].triangulation (null: a field '
        'constant per element). Shorter: Results.field(key).triangulation. The triangles include walls and holes of the '
        'physics: active_triangles/<mask> (bool (k,), or one True for all), <mask> = metadata '
        'fields[key].active_triangles (null or missing: not known), is True where the field is '
        '(Results.field(key).active_triangles). At a material outline a node value is the '
        'mean of both sides where the field jumps; values keeps the sides apart. Per element of the window that holds '
        'the field: field/<physics>.<component>/element_values (float32 (m,), its mean there; (1,) where all are '
        'equal) at elements/<set>/centroids (float64 (m, 2) m) with elements/<set>/areas (m^2), <set> = metadata '
        'fields[key].elements (null or missing: no triangle mesh, or an older save); shorter: '
        'Results.field(key).elements. Snapshots alike.',
        'result/<physics>.<feature>/<key> for every numeric array value of >= 1 dimension, and '
        'result/<physics>.<feature>/<key>/<name> for every such array inside a dict value (one level, e.g. the xy '
        'series/<name>; loading rebuilds the dict, whose other entries stay in the metadata); a dft_fields result '
        'adds intensity_all, float64 (n_f, mx, my) = the intensity of the monitor quantity (|E_z|^2 or |E_x|^2 + '
        '|E_y|^2) at every wavelength.',
        'sweep/<index>/<physics>.<feature>/<key> (and .../<key>/<name>) per sweep value, sector/<index>/... alike '
        'per parity sector; sweep_snapshot/<value index>/<snapshot index>/... as snapshot/<index>/... per kept '
        'snapshot of a keep_fields sweep or parameter study (metadata sweep_snapshots [[snapshot entry] per value or '
        'run]); '
        'snapshot/<index>/<physics>.<component>/values per snapshot (snapshots are saved only here), plus '
        '.../x_centers and .../y_centers (float64 cell centres, m) when the values sit on the native window cells '
        '(native polar / spherical cells also .../mapped_x and .../mapped_y, the float64 drawing-plane centres); '
        'without them the values are nearest-cell resampled on uniform pixels over extent; 3D models add '
        'snapshot/<index>/cut<c>/<physics>.<component>/... per stored cut and snapshot/<index>/segment/<curve '
        'name>/distance, values, centre_x, centre_y, centre_z (float64) per 3D-segment line curve (triangles, '
        'without centre_z, and tetrahedra: per line curve).',
        "metadata: 0-d unicode JSON string (json.loads(str(npz['metadata']))) {format (open_sol.results), version "
        '(2; 1 in older files, which hold images of polar / spherical fields), fields {key: '
        '{physics, component, info {name, label, unit, signed, cmap, primary}, time, time_label, '
        'plane, mesh, triangulation, active_triangles, elements, shapes, mapped {grid, max_pixels, display (reduction '
        'mode)}}}, '
        'mapped_grids {<grid>: the domain (kind, size_x, size_y, radius_min, angle_min, angle_wrap, line)}, '
        'results {key: non-array entries (table rows included)}, sweep_results [...], '
        'sector_results [...], sector_combined_results {key: ...} (arrays under sector_combined/<key>/), '
        'snapshots [{time, label, fields {key: {extent, info, time_label, native_shape ([nx, ny] window cells when '
        'resampled, else null), plane, axes (names of the value axes), unfolded (already mirrored over the mirror '
        'faces: parity-sector '
        'snapshots), mesh, reduction ({mode, per_pixel, unit, exact} when a pixel stands for several cells / nodes, '
        'else null), display ({reduction} of the display image saved as the array <prefix><key>/display: uniform '
        'pixels over the same extent, the peak of the cells per pixel; null when the values are shown as they are, '
        'and in older saves)}}, cuts [fields per stored cut], segments {curve name: {physics, component, start, end, '
        'info, time_label}}}]}; plane ["z", cut height in m] of a 3D model, else null; mesh = the name of the mesh '
        'the field lives on (fields of a triangle mesh are saved as their raster over the window); tuples come back '
        'as lists, non-finite floats outside arrays as "nan", "inf", "-inf".',
    )),
    ('meshes.npz', (
        'The meshes the fields live on, written with results.npz: <mesh>/x_edges, <mesh>/y_edges (3D: + z_edges) = '
        'float64 window cell edges of a tensor mesh in Domain coordinates (m; polar / spherical windows: logical r - '
        'radius_min [m] and angle - angle_min [rad]), or <mesh>/points (float64 (n, 2) m), <mesh>/triangles (int32 '
        '(k, 3)) and <mesh>/pml_faces (uint8 per element, bits x_lo 1, x_hi 2, y_lo 4, y_hi 8; 0 inside the window) '
        'of a triangle mesh, or <mesh>/points (float64 (n, 3) m) and <mesh>/tets (int32 (k, 4)) of a tetrahedron '
        "mesh; metadata {format (open_sol.meshes), version (1), meshes {name: {kind}}}.",
    )),
    ('running.json', (
        'Only while a run is under way, and after one that ended without a report (out of memory, the system '
        'stops a program): status running, model {title, file}, process {id, computer, started}, started, '
        'updated (local time of the last write), stage and stage_percent, available_host_bytes and memory_estimate '
        '{host_bytes, gpu_bytes, gpu_budget_bytes} (null before the build has one), max_wall_time, log (last lines), '
        'memory_shortage (as in '
        'summary.json, only with status ended without a report). '
        'Written at the start and at each new stage, deleted once summary.json is there. A summary.json beside it is '
        'that of an EARLIER run. python -m open_sol show FOLDER tells whether the run still goes on (exit 0) or in '
        'which stage it ended (exit 1 without earlier results).',
    )),
    ('log.txt', (
        "One line per event, '[<elapsed s>] [<level>] <message>': log events, the build (Built, or BuildFailed with "
        'its issues and traceback), sweep steps, the end of the study (finished or failed), the time-out and GPU '
        "memory leak warnings; warnings at Results.close() are appended. An error line that quotes the error before "
        "it says 'the error above'. Results.log is the same as a list of str, one per line; the warning and error "
        "texts alone are summary()['warnings'] and summary()['errors'].",
    )),
    ('Python API (open_sol.api, re-exported by open_sol)', (
        "describe(topic=None, as_dict=False, brief=False, search=False) -> this reference as text, or as a "
        "dict; brief: a short text, None: only where the whole "
        'is a long one (as the command does); search: names are words to search for too; load(path) -> ModelSpec; '
        'save(spec, path).',
        "describe of what is no topic looks it up, as the command does: a name ('flux_monitor') or words ('vortex trap "
        "light', 'examples superfluid' for models only); as_dict gives {query, answer ('entry' one thing has the name, "
        "'names' several have it, 'topics' each word names something, 'search' words), note, n_hits, hits [{topic, "
        "also (topics of the same name and label), kind, label, text (the sentence that matches)}], entry (answer "
        "'entry': its dict; 'topics': {word: dict})}. Nothing found: UnknownTopicError, its "
        "record the same dict with answer 'unknown' and the closest as hits (CLI --json prints it, "
        "exit 2).",
        'spec arguments may be a ModelSpec (copied), a dict (ModelSpec.from_dict) or a model file path; invalid '
        'content is a model error, an unreadable file raises OSError.',
        'parameters={name: expression string or number} (check and run) overrides parameter expressions of the spec '
        'copy (numbers stored as repr(float); run records them in model.json); an unknown name is an error issue at '
        '("parameters",) (run without out_dir: KeyError listing the known names).',
        'check(spec, out_dir=None, parameters=None, memory_budget=None, host_budget=None, backend=None, '
        'max_wall_time=None) -> the check.json dict (also written with out_dir); memory_budget [bytes] (e.g. a run '
        'summary build.gpu_budget) adds the GPU memory check, host_budget [bytes] (e.g. '
        'open_sol.core.host_memory.available_bytes()) the host RAM check (a budget or direct-solver size limit '
        'exceeded on size-based element counts: check builds the triangle / tetrahedron meshes first and reports on '
        'their counts, as a build judges); backend (\'auto\' | \'gpu\' | \'cpu\') '
        'overrides solver_defaults.backend; max_wall_time [s] adds a warning when the estimated run time '
        'exceeds it.',
        'profile_machine(backend=None, quick=False, progress=print) -> {key, date, quick, text, path}: measures and '
        'stores the machine profile of the run-time estimates (CLI profile; backend None = the default backend).',
        'scene_figure(spec, path, parameters=None, highlight=(), z_stretch=1.0, view=None) -> path: CPU-only '
        'perspective picture of a 3D model (.png / .pdf / .svg by the suffix; ValueError in 2D) as the GUI 3D preview '
        'draws it: translucent objects in their material colours, points / lines as markers, highlight = entity names '
        'drawn in the highlight colour, z_stretch scales the box height only (thin layers), view = (elevation, '
        'azimuth) in degrees; objects that do not resolve are left out with a RuntimeWarning.',
        "export_layout(spec, path, parameters=None, layers='material', z=None, thickness=None, unit=None, "
        "tolerance=None, background=False, unfold=True, clip=False, layer_numbers=None, database_unit=1e-9, "
        "cell='TOP', design=None) -> {files, layers: [{layer, file, items, gds_layer}], notes}: CPU-only fabrication "
        'file of the model geometry by the suffix of path: .gds (GDSII: polygons without holes, holes joined by '
        'keyhole bridges, at most 8190 vertices each, larger ones halved; integer coordinates on database_unit [m], '
        'user unit = unit; '
        'layer_numbers {layer: number or (number, datatype)}, others 1, 2, ... in layer order; one structure cell), '
        '.dxf (DXF R12: closed POLYLINEs, outer loops and holes, one DXF layer per layer, $INSUNITS from unit), .svg '
        '(one group per layer, even-odd fill, y up, width / height in mm), .gbr (Gerber RS-274X with X2 attributes, '
        'millimetres, G36 regions with keyhole holes; one file per layer, <stem>_<layer>.gbr when there are several) '
        "or .stl (binary, closed outward-wound shells; one file per layer likewise). layers 'material': each "
        "material's painted region (a later material wins where they overlap, as in the run; the background material, "
        "selection 'all' = the simulated window, only with background=True); 'object': each top-level domain object as "
        'drawn. Composites (union, intersection, difference, array) are exact polygon booleans of the outlines, '
        'curves sampled with a chord error <= tolerance [m] (default: database_unit for .gds, 1e-6 for .gbr, unit / '
        '1000 otherwise; unit [m] = one file length unit, default 1e-6, Gerber fixed to mm). Plane formats: a 2D '
        "model's plane, a 3D model's cut at height z [m] (required). STL: a 2D model extruded from 0 to thickness [m] "
        '(required); a 3D model in z slices between the ends of its z-extruded objects (untapered z prisms, boxes, '
        'cylinder_z: exact, paint order applied, identical neighbouring slices joined), spheres, tapered and x / y '
        'extruded prisms as drawn closed shells (unions of them: their shells together; an intersection or difference '
        'of them: ValueError, a 3D boolean). unfold: on Cartesian mirror planes (symmetric / antisymmetric faces, '
        'symmetry features) the run\'s half is cut at the plane and joined with its mirror image (both faces of one '
        'axis: ValueError); clip: layers cut to the simulated window (STL of a 3D model: also 0 <= z <= size_z). '
        'design (plane formats): a Results or saved run directory of an optimization study of the model; the finished '
        "solid part of every design_region and the final polygon of every shape_region (cut to the region) becomes the "
        "layer '<physics>.<feature>' and the material layers leave its region out (one GDS number for both joins "
        "them); a poling_design adds the layer of its + domains over the crystal, whose material layer stays. "
        'cad_solid objects are skipped with a note; notes also list empty layers, drawn shells and polygons that '
        'collapse on the GDS / Gerber grid. A drawn shell on a mirror plane gains a mirrored copy when it lies on the '
        "run's side, none when symmetric about the plane, ValueError when it crosses it otherwise. ValueError for a "
        '1D model, a missing or stray z / thickness, layer_numbers naming no layer, an unsupported suffix or option.',
        "import_layout(files, model=None, out=None, materials=None, stack=None, unit=None, cell=None, offset=None, "
        "margin=None, slices=None, tolerance=None, title='Imported layout', layout=None, sidewalls=None, "
        "process_stack=None, unlisted='warn') -> {model, layers: [{layer, "
        'material, objects, file}], notes, file}: CPU-only model geometry from fabrication files (one path or a list; layers of '
        "one name merged): .gds / .gdsii (each layer / datatype pair a layer named 'L/D': the union of its "
        'boundaries, boxes and paths (path types 0, 1, 2, 4), cell references and arrays flattened from the top cell, '
        'default the one no other references; units from the file), .dxf (ASCII; each DXF layer the even-odd region '
        'of its closed polylines (bulge arcs), circles, full ellipses and solids, blocks inserted; unit from $INSUNITS '
        'or unit; paper space left out), .svg (each top-level group a layer (inkscape:label, title or id), the union of '
        'its filled paths, '
        'rects, circles, ellipses, polygons and polylines, each by its fill-rule (presentation attributes, <style> rules '
        'with simple selectors, style attributes), transforms applied, y flipped; unit '
        'from width / viewBox or unit), .gbr / .ger (RS-274X: regions, flashes of C / R / O / P apertures, draws with '
        'circular apertures, arcs after G75, dark / clear polarity, step and repeat; the layer named by '
        '%TF.FileFunction% or the file) '
        'and .stl (binary or ASCII, one solid layer; unit from an open_sol header or unit). Every plane layer becomes '
        'polygon objects (an outer loop with holes: a difference of polygons) selected by one material (materials '
        '{layer: name, or None to leave it out}; default the layer name as an identifier, a material of that name in '
        'model extended), z-extruded over stack {layer: (z0, z1) [m]} in a 3D model (each plane layer needs one '
        'there). An STL solid is cut into z slices of polygon prisms: exactly between its vertex heights when every '
        'face is horizontal or vertical (as solid exports write), else in slices equal steps (required then); '
        'identical neighbouring slices joined. sidewalls {layer: angle [deg]} tilts the walls of plane layers in 3D '
        '(0 = vertical, positive = narrower toward the top, drawn size at the bottom; ValueError where walls would '
        'close a detail). process_stack (a ProcessStack, dict or .json file of read_process_stack) replaces materials, '
        'stack, sidewalls and slices: it builds the 3D model alone, unlisted = what happens to layout layers it does '
        "not name ('warn': a note, 'ignore', 'error'). "
        'model (ModelSpec, dict or file) receives the objects at their file '
        'coordinates plus offset (dx, dy[, dz]) [m], its materials first (the new ones paint after them; a note when '
        'shapes leave its domain); without it a new model (title) is sized around the layout with margin [m] on '
        'every side (default a tenth of the largest extent) and the layout moved to it, 3D when stack is given or a '
        'layer is a solid. tolerance [m] = chord error of curves (default: the GDS database unit, 1e-6 for Gerber, '
        '1e-3 file units for DXF / SVG). layout: the (Layout, sources) io.fab_import.read_layout already returned for '
        'the files, used instead of reading them again (unit, cell, tolerance then None). Notes list what was not '
        'imported (text, open lines, unfilled shapes, strokes). out: the model is also saved there. ValueError for a file a reader cannot read correctly (e.g. '
        'an aperture macro, several GDS top cells without cell, a DXF or STL without unit) or an option that does '
        'not fit.',
        'check_layout(layout, rules, unit=None, cell=None, tolerance=None, slack=None) -> {passed, n_violations, '
        'slack, rules: [{rule, layer, other, minimum, unit, passed, n_violations, smallest}], violations: [{index, '
        'rule, layer, other, minimum, measured, unit, kind, points, box}], unchecked_layers, notes}: CPU-only '
        'design-rule check on the exact outlines of a layout: a file or list of files as for import_layout, a '
        'gdsfactory / kfactory / klayout.db cell, or a Layout. rules: a list of {rule, layer, minimum, other '
        '(separation, enclosure only)} or a JSON file with it, SI units. '
        + '; '.join(f'{name} [{unit}]: {text}' for name, (_, unit, text) in LAYOUT_RULES.items()) + '. '
        'One violation is one place: the smallest value there, the two points it lies between, the box around all of '
        'it. slack [m]: a length passes down to minimum - slack (default 1e-12: equal passes; about 1.5 grid steps '
        'also let slanted and curved outlines pass whose points were rounded to the grid). ValueError for a layer '
        'without shapes. It does not replace the check with the rule deck of the foundry.',
        "read_process_stack(path) -> ProcessStack; write_process_stack(stack, path) -> path: a reusable process stack "
        "file for import_layout. JSON object {format: 'process_stack', version: 1, length_unit: 'm' | 'mm' | 'um' | "
        "'nm' (of every length), layers: [...], title, materials {name: {library, properties, dispersion}} (as in a "
        "model file), background (material of what the layers leave free, new models), margin (number or [x, y] around "
        'the used shapes; negative cuts the layout, so waveguides run out through the window), z_window [bottom, top] '
        '(stack heights; null = all layers), ignore_layers [layout layers known and not built]}; unknown keys are '
        'errors. layers entry {name (identifier), mask, material (a name of materials or a library material), z '
        "(bottom), thickness, sidewall_angle (deg from the vertical, positive = narrower toward the top), width_at "
        "('bottom' | 'middle' | 'top': the height of the drawn size), bias (every edge moved outward), steps (null = "
        'smooth tilted walls; N = a staircase of N vertical steps, for details that close on the way), blur (0 = as '
        'drawn; else the Gaussian blur length of the lithography: round corners, pulled-back line ends, before the '
        'bias) and threshold (0.5 keeps straight edges in place)}. mask = layout '
        "layers joined with and / or / not and brackets ('1/0 and not 2/0' = 1/0 etched where 2/0 is drawn), names "
        "with spaces in quotes; null = a film over the window, 'not 3/0' = a film opened by 3/0. Entries are painted "
        'in list order, a later one wins: films before what is buried in them. In memory: '
        'model.process_stack.process_stack_model(layout, stack, base=None, offset=None, margin=None).',
        "layout_cell_model(cell, stack, ports=None, port_type='optical', port_layer=None, top_cell=None, "
        '**options) -> CellModel: the em_fdtd_3d port_sweep model of a layout cell with a mode port at every '
        'layout port (CPU, nothing run). cell: a gdsfactory Component, a kfactory cell, a klayout.db Cell or '
        'Layout (in memory; needs klayout), or a fab file path. ports: None = the ports of the cell of kind '
        'port_type; port names = those, the guides of the others running out absorbed; or a table [{name, '
        'position (x, y) [m], direction [deg] pointing out of the device: 0 / 90 / 180 / 270, width [m], '
        "layer 'L/D'}] for a cell without ports. port_layer: the layer the port guides are drawn on when the "
        'ports sit on another. stack: a ProcessStack, dict or stack file. options: wavelength (shortest, '
        'longest) or one [m], n_wavelengths, modes (per port, a number or {port: number}), margin [m] (one '
        'number, (x, y) or (x, y, z)), window_layers (the layers the window is fitted around), mesh (None: '
        'automatic, points_per_wavelength; a number: uniform cells [m]; a MeshSpec), port_distance and '
        'port_margin [m], subpixel_smoothing, auto_shutoff, max_duration, pml_cells, unlisted, backend, '
        'title. CellModel: spec (check(spec) gives memory and time estimates), ports, layers, notes, origin, '
        'sparameters(results of run(spec)). The guides are drawn on straight from every port through the '
        'window edge. ValueError for a port not on a drawn shape, an oblique port, a shape in front of a '
        'port, a layer the stack lacks.',
        'simulate_cell(cell, stack=None, out_dir=None, backend=None, progress=None, max_wall_time=None, '
        '**options) -> core.sparameters.SParameters: layout_cell_model (or a CellModel given as cell) run, '
        'one 3D FDTD pulse per port and mode: s (f, n, n) complex over frequency [Hz], ports named as in the '
        'layout, power-normalised, phases referred to the port positions of the layout in exp(+j omega t) (a '
        'guide of length L: S21 = exp(-j beta L)). model.layout_cell.port_pairs(sp, conjugate=False) gives '
        '{(port out, port in): complex array} for circuit scripts; conjugate=True for tools in exp(-i omega '
        't). core.sparameters.write_sparameters(path, sp) writes Touchstone.',
        'layout_lines_model(layout, stack, start, end, ground, unit=None, cell=None, tolerance=None, out=None, '
        '**options) -> LayoutLines: resistance, inductance, conductance and capacitance per length of the metal lines '
        'a layout shows along a vertical cut from start to end (x, y) [m], perpendicular to the lines: the 2D '
        'electric_currents_ac model with a line_parameters feature (CPU, nothing run). layout: a fab file or list of '
        'files (unit, cell, tolerance as import_layout) or a Layout; stack: a ProcessStack, dict or stack file with '
        'sigma_dc of the metals (from 1e5 S/m on: conductors) and eps_dc of the insulators. Metal pieces that touch in '
        'the cut are one conductor, named after the stack entry of the largest piece (numbered along the cut where '
        'several share it). ground: the return conductor, of conductors, stack layers or window sides (y_lo: a '
        'perfect conductor); options: floating (conductors without a connection), margin [m] (height added where the '
        'stack has no z_window), mesh (element size in the metal [m] or a MeshSpec), unlisted, title and the '
        'parameters of line_parameters (frequency_start, frequency_stop, line_length, export, ...). LayoutLines: spec '
        '(check, save, run; result currents.line_parameters), conductors [{name, role, layers, objects, x0, x1, y0, '
        'y1}], layers, notes. ValueError for a cut without a line or a name that is no conductor.',
        'load_circuit(path) / save_circuit(circuit, path): a photonic circuit file <-> photonic_circuit.CircuitSpec. '
        'JSON: {format: open_sol.photonic_circuit, version: 1, title, description, parameters [{name, expression, '
        'description}], instances [{name, type, parameters {name: value or expression of the parameters}, x, y}], '
        'connections [{first, second}] (each <instance>.<port>), external_ports [{name, port, x, y}], analysis {type: '
        'spectrum | link, common {}, spectrum {}, link {}}, thermal_resistances (optional) [{first, second, resistance '
        '[K/W]}], thermal_network (optional) {file, parts [{component, temperature, heat}]}, variation (optional: '
        'run_circuit_variation)}; whatever '
        'is left out has its default. Units SI, exp(+j '
        'omega t), one mode and one polarisation per port. ValueError for a file that is no circuit; one that cannot '
        'run loads. Every function below takes a CircuitSpec, a dict of this form or a path; relative names of '
        'S-parameter and thermal network files start at the folder of the circuit file.',
        'photonic_component_catalogue() -> {groups, components [{name, label, group, summary, ports [{name, label, '
        'side, kind optical | electrical, direction, tip}], ports_from_file, params [{name, kind, default, label, '
        'unit, min, max, min_exclusive, optional, tip, choices, columns, visible_if, is_file, instance_type}]}], '
        'analyses [{name, label, summary, params}], common_settings}: every component type and analysis setting.',
        'check_circuit(circuit, analysis=None, with_variation=False) -> {ok, analysis, issues [{level, path, place, '
        'message}], ports '
        '{instance: [port]}, parameters}: every problem at once, nothing solved. path: [instances, name(, '
        'parameter)], [connections, index], [external_ports, name], [parameters, name], [analysis(, group, setting)].',
        'run_circuit(circuit, analysis=None, light=None) -> photonic_circuit.SpectrumResult or LinkResult, on the CPU. '
        'spectrum: S matrix between the external ports, lasers and receivers with all reflections (.sparameters, '
        '.transmission(output, source)). link: bit patterns through the circuit, light in both directions, every '
        'reflection between the parts, one period of a repeating pattern: .receivers[name] (signal, noise, estimate, '
        'count, eye), .lasers[name] (returned_power, feedback), .leaving / .arriving {instance.port: envelope}. Both: '
        '.issues, .arrays(), .to_dict() (plain values and real arrays). light: {laser: envelope [sqrt(W)]} instead of '
        'its steady light. CircuitError (a ValueError, .issues) when the circuit cannot run. '
        'A laser with returning_light: "acts" (default "reported") obeys rate equations with the light that comes back '
        '(relaxation_frequency, damping_factor, linewidth_enhancement, photon_lifetime, carrier_lifetime, output_share): '
        'link: .lasers[name].reaction (frequency_shift, power_ratio, power_deviation, settled: False when it is '
        'unstable or the setting laser_run_in too short, estimate); spectrum: .lasers[name] (level [dB], phase, delay, '
        'strength C, states, safe_level, critical_level). '
        'Temperature: T_i = chip_temperature + thermal_resistance_i heat_power_i + sum_j R_ij heat_power_j (steady). '
        'R_ii and R_ij [K/W] from thermal_network: file is the .sub export of the heat monitors '
        'thermal_resistance_matrix / thermal_impedance, temperature and heat name its pins (regions of the heat model: '
        'the core of the guide, a heat source with Q = 0, and its heater; heat is left out for a part without one); '
        'or R_ij from thermal_resistances (one entry per pair, both ways) or, with the setting thermal_crosstalk: '
        '"substrate", from the distance of the instances\' chip_position [x, y] [m]: a point source on a substrate of '
        'substrate_conductivity and substrate_thickness, 1 / (2 pi k d) nearby. Values are given at '
        'reference_temperature and follow index_per_kelvin (waveguide, rings: d lambda / dT = lambda (dn/dT) / n_g), '
        'phase_per_kelvin (phase_shifter, phase_modulator), wavelength_per_kelvin and power_per_kelvin (laser), '
        'responsivity_per_kelvin (receiver); all 0 by default. .temperature: None, or .parts[name] (temperature, heat, '
        'phase, two_pi_power, values {name: (given, used)}, absorbed), .heat, and .self_heating where light warms rings '
        '(absorbed_share): .states [temperature {ring: K}, absorbed {ring: W}, stable, used], .scan_error; the setting '
        'thermal_start: cold | hot chooses the state. A heater voltage: "heat_power": "V**2/R". '
        'save_circuit_result(result, out_dir) writes the files of the circuit command; write_circuit_page(circuit, '
        'result, path, title=None) its page, of any result of run_circuit or run_circuit_variation (or of a '
        'CircuitError: the problems); save_circuit_figures(result, folder) the eye diagrams and plots as PNG files.',
        'tune_circuit_heaters(circuit, targets {component: target}) -> copy of the circuit with the heat_power of '
        'these components that reaches the targets at its chip_temperature, heat between the parts included: phase '
        '[rad] added to the given values, up to whole turns (0: restore them), for phase_shifter, waveguide and '
        'phase_modulator, resonance wavelength [m] for rings (any of its resonances). Powers >= 0, lowest in total. '
        'ValueError for a component without a change per kelvin or thermal_resistance.',
        'run_circuit_variation(circuit, analysis=None, samples=None, seed=None, progress=None) -> '
        'photonic_circuit.VariationResult: the circuit over a grid or list of values, corners or random chips. In the '
        'file: variation {method: monte_carlo | latin_hypercube | corners | grid | list, samples, seed, parameters '
        '[{name, values [value or expression] (grid: every combination, list: row by row; no spread), spread, '
        'spatial_spread, '
        'correlation_length [m], local_spread, relative, distribution, lower, upper}], correlation: gaussian | '
        'exponential, measures [{name, type, output, source, wavelength | start, stop [m], lower, upper (limits)}], '
        'corners [{name, values {name: value or \'k sigma\'}}], corner_sigma}. A parameter name is <component>.<value> '
        '(one value, spread only) or a parameter of the circuit that component values use in expressions '
        '("effective_index": "2.35 + 1.8e6*dw"): each component then has nominal + shared (spread: alike on a chip) + '
        'field(x, y) (spatial_spread: correlated by exp(-d^2 / (2 l^2)) or exp(-d / l) over the distance of the '
        'instances\' chip_position [x, y] in m) + local (local_spread: independent). The setting chip_temperature may '
        'use one with a spread only ("300 + dT"). Interference depends on the '
        'differences between parts, so the split matters: arms varied alike keep their phase difference. Measures of '
        'the spectrum: transmission, lowest_transmission, highest_transmission, extinction [dB], peak_wavelength, '
        'dip_wavelength, peak_width [m]; of the link (one full run per chip): log10_bit_error_rate, received_power '
        '[W], eye_extinction [dB], eye_amplitude [W], laser_feedback [dB], eye_inverted (1 or 0). .report: names, nominal, statistics, yield '
        'with its 95 % interval, sensitivity, failures, table, in the form of a parameter study (columns <name> and '
        '<name>@<component>) and, where light warms rings, self_heating {states, stable (numbers per run), temperature '
        '{ring: [K]}}, not with random samples; .envelope(output, source): percentiles of the power transmission; .circuit(run): one '
        'run as a CircuitSpec. A run with a value outside the range of its component is counted as failed and named, '
        'never cut. progress(done, total). check_circuit(circuit, with_variation=True) checks without a run.',
        'run(spec, out_dir=None, max_wall_time=None, progress=None, figures=False, save_arrays=True, '
        "parameters=None, backend=None, snapshots=True, html=False, raise_on_failure=None, timing='basic', "
        'timing_runs=1, history=True, jobs=None) -> Results: '
        'spec: a ModelSpec, a dict in the form of the model file or the path of one, as for check; '
        'blocking, runs on the calling thread on the model\'s backend (backend \'auto\' | \'gpu\' | \'cpu\' overrides '
        'solver_defaults.backend, kept in model.json); snapshots=False stores only the final state (time_dependent: '
        'output_interval 0, n_snapshots 1; model.json keeps the model\'s values); html=True writes the web '
        'page of the whole run (Results.export_html() without what) into out_dir, also of a failed one (an '
        'eigenfrequency run gets a mode_shapes feature when the model has none, kept in model.json), a path to that '
        'file; listed in summary files.pages, a warning when it could not be written; progress=True prints a short '
        'line per event; progress(event) receives every event except live frames, str(event) is its line. '
        "timing is the level of summary run_times: 'basic', 'split' (waits for the graphics card at every timed part: "
        "slower) or 'functions' (a table of Python functions per step: slower); the results are the same. "
        "jobs: how many cases of a parameter study or sweep run in parallel on the CPU, a number or 'auto' (run --jobs; "
        'a script needs no __main__ guard for it); None: one after another. '
        'timing_runs > 1 runs the model so often in a row (run_times repeats). history: a run of a model file (its path as '
        'spec, or as history for a ModelSpec) joins the run history of this machine (times --history); False: not. '
        'With out_dir it always writes summary.json and log.txt (before them running.json, which stays when the system '
        'kills the run: show tells). A run that fails completely (invalid model, failed '
        "build, failed study: status 'failed') then raises RunError with .errors and the closed .results; 'partial' "
        "(failed sweep values), 'timeout' and 'cancelled' return: look at Results.status and Results.warnings first. "
        "raise_on_failure=True raises for 'partial' too, False never for a failed study: its Results "
        "come back with status 'failed', summary()['message'] and what was computed until then, with and without "
        'out_dir. An invalid model or a failed build returns its report so only with out_dir; without, it raises its '
        'own exception (ModelError with .issues), whatever raise_on_failure is. The text of a RunError ends with the '
        'warnings before the failure. Every failure whose only reason is too little free memory (host or GPU, refused '
        'by an estimate or run out) is also an open_sol.NotEnoughMemoryError (ModelMemoryError, RunMemoryError; a '
        "Python MemoryError too) with where ('host' | 'gpu'), needed_bytes (at least), available_bytes and total_bytes "
        '(None when not known). It does not say that the design is bad: a script that runs several at once can catch '
        'this type and run that one again when others have ended, but only while needed_bytes is below total_bytes. '
        'progress=True prints to stdout '
        'through ProgressPrinter(stream=None, period=2.0) (the CLI printer: build, log and sweep lines, Progress '
        "lines at most every period s, and seldom 'about 12 min left (measured from the first 3 of 41 "
        "frequencies)' once "
        'the sweep values, frequencies, wavelengths, runs or time steps done take about the same time). '
        'Events, in open_sol.api: LogEvent(level, message), SweepStep(index (0-based), '
        'count, parameter, value, searching (True: a peak search adds values)), '
        'Built(summary: BuildSummary with nx, ny, n_cells, dt, build_seconds, ...), '
        'BuildFailed(message, traceback, issues, out_of_memory, build_memory, memory_shortage), StudyStarted(), '
        'Progress(fraction, t, '
        "t_end [s], tick, wall_elapsed, ticks_per_second, message, tick_unit 'step' | 'iteration' | 'wavelength' | "
        "'mode solve' | 'eigen solve' | 'factorisation' | 'channel solve', "
        'stages (stage names of the run in order, e.g. Background solve, Wavelength solves), stage_index (0-based), '
        'stage_fraction, stage_elapsed [s], building (True for a build\'s progress, also under an outer stage name), '
        'counted ((done, total, noun) of equal '
        'pieces of the whole run, else ()); '
        'fraction and wall_elapsed cover the whole run, each stage an equal share; '
        'wall_elapsed, stage_elapsed and ticks_per_second count running time, a pause excluded), '
        'SweepValueDone(index, count, parameter, value, sweep: a copy of the study sweep table so far, after each '
        'computed or failed sweep value), '
        'StudyFinished(summary dict), StudyFailed(message, traceback, out_of_memory, session_live, build_memory, '
        'run_times, memory_shortage). '
        'build_memory: the build ledger record (summary.json failed_build_memory layout) or null.',
        'Names of Results, what each returns; a method is called with (), a property is read without: '
        "results.summary()['derived'], results.warnings[0].",
        '  - Properties: status (text) | warnings [text] | log [line] | is_live (bool) | spec (ModelSpec) | '
        'out_dir (Path, None) | session (live only) | build_summary',
        "  - summary() {the content of summary.json}: ['derived'] {name: value at the end} | ['warnings'] | "
        "['errors'] | ['sweep']",
        "  - summary()['derived_series'] {x [s; m], series {name: [per output time; wavelength]}}: the derived "
        'values along the run',
        "  - summary()['derived_extremes'] {name: {value, time, position}}: largest / smallest over every step "
        '(over_time)',
        "  - field_names() ['physics.field'] | field(name) FieldData of the final state | volume(name) VolumeData "
        '(3D, live)',
        '  - snapshots() [(time, label, keys)] of the stored times | snapshot_field(index, name) FieldData of one',
        "  - result_names() ['physics.feature'] | result(key) dict with the arrays (a curve: ['x'], "
        "['series'][name])",
        '  - rows(key) [dict per row] of a table | derived_curves() [(plot, xy result, errors)] | '
        'mode_fields(mode) of a mode',
        '  - sparameters(physics, feature) SParameters | network(physics, feature) {frequency, s, references, ...}',
        '  - sweep() {parameter, values, derived {name: [per value]}, derived_series, derived_extremes, ...}',
        '  - sweep_result(key) [dict per value] | sweep_rows(key) [dict per row] | sweep_xy(key) xy | '
        'sweep_gaps(key) [dict per gap]',
        '  - sweep_richardson(name) fit dict | sweep_field(index, name) FieldData | sweep_value_results(index) '
        'Results',
        '  - of a parameter study: run_results(run) Results | run_field(run, name) FieldData of a run by name or number',
        '  - sector_result(key) [dict per parity sector] | convergence(), parameter_study() report dicts | '
        'surrogate() Surrogate',
        '  - Files: figure(what, path) | scene_figure(path) | sweep_figure(quantity, path) | export_html(path) | '
        'export_volume(name, path)',
        '  - save_light(path) | save(path) | Results.load(path) Results of a saved run | close() frees the solvers',
        'Results: status, spec, out_dir, session (live only), build_summary, is_live; log is a list attribute (the '
        "lines of log.txt), warnings a list attribute too, summary() a method -> the summary.json dict; "
        'field_names(), result_names() (the results result() gives: those this study does not solve for are left out); '
        'after a run that failed or was stopped, field(), result() and the other readers raise with its first error, '
        'also (ResultNotSolved) for a physics it had not solved, whose state is only the starting value; what an '
        'unfinished solve left is returned with one RuntimeWarning; '
        'convergence() -> copy of the mesh refinement report of a '
        'StudySpec.adaptation run (KeyError without one); across_sweep() -> copy of summary.json across_sweep, the '
        'derived values with the source sweep (KeyError without one); parameter_study() -> copy of the report of a '
        'StudySpec.parameter_study run (KeyError without one); surrogate(results=None, **options) -> '
        'Surrogate fitted to its runs (see fit_surrogate); sparameters(physics, feature) -> '
        'core.sparameters.SParameters (frequency [Hz], s (f, n, n) complex, ports, modes, reference_planes, normalization power | power_wave, '
        'measured columns; merge_columns joins a port sweep) of an sparameters feature (mode-port EM types, em_eme / '
        'em_eme_3d) or an em_fdfd_3d touchstone feature; network(physics, feature) -> {frequency [Hz], s (f, n, n) '
        'complex, references [ohm], labels, normalization, port_modes, reference_planes, measured_ports; touchstone: '
        'z [ohm], y [S]} of the same results (viz.network_figures s_parameter_figure / smith_chart_figure draw it); '
        'save(path, save_arrays=True); close(copy_to_host=True); '
        'Results.load(path).',
        "Results.parameter_study() -> dict, the report of a run with StudySpec.parameter_study: table {label, kind, "
        'status, message, parameters {name: [value per run]}, derived {name: [value per run]}, reference, error, '
        'within_limits} with one entry per run in every list; counts {runs, completed, not_converged, failed}; '
        'statistics {derived name: {n, min, max, mean, std, percentiles {"5", "50", "95"}}} (mean and std of random '
        'samples only); yield null or {results {name: {passed, runs, fraction, interval}}, all}; sensitivity null or '
        '{derived name: {coefficients {parameter: {standardised, slope}}, r_squared}}; names, nominal, method, seed. '
        'Every key with its meaning: describe results.summary_json.parameter_study.',
        "Results.warnings -> list of str, the warnings of the run (summary()['warnings']), also of a closed or loaded "
        'Results: read them before the numbers.',
        "Results.rows(physics, feature=None, **options) -> a table result as a list of dicts, one per row: "
        "rows('film.splitting')[0]['frequency'], units: rows('film.splitting').units['frequency']; "
        "rows('parameter_study'): the runs of a parameter study. A curve has no rows: "
        "result(key)['x'] and result(key)['series'][NAME].",
        "Results.sweep_rows(physics, feature=None) -> the rows of a table of every sweep value in one list, each dict "
        'with the swept parameter first; a failed value has none.',
        'Results.field(name, physics=None, plane=None, unfold=False, native=False, samples=None) -> FieldData: values '
        'float32 (nx, ny) on the native window cells, x_centers / y_centers float64 in m, extent, info, time, plane, '
        "axes. unfold=True mirrors over the model's x / y mirror faces (ValueError for a field without a parity). 3D: "
        "plane=(axis, position [m]) picks the cut normal to axis 'x' | 'y' | 'z' (values along axes ('y', 'z') / "
        "('x', 'z') / ('x', 'y')), live only; default and saved fields the mid-height z cut; "
        'samples=N (tetrahedra, live only): N points along the longest window side instead of 96. Triangle meshes, '
        'native '
        'or not: values is an image over the window (NaN outside the mesh). The numbers per element, live and saved, '
        'are .elements: values (m,), centroids (m, 2) m, areas (m,) m^2 of the elements that hold the field, '
        'integrate(w) and mean(w) with a weight w(x, y), e.g. field.elements.mean(lambda x, y: '
        'np.exp(-(x**2 + y**2) / w0**2)); the same at every output time is a derived value with that weight '
        '(describe derived_values). At the nodes: '
        "nodes, triangles, node_values = Results.load(DIR).field('heat.T').triangulation ((n, 2) m, (k, 3), (n,); None "
        "for a field constant per element); integrate only the triangles of .active_triangles (bool (k,): False in walls "
        "and holes of the physics, None not known). Polar / spherical domains: a containing-cell image over the "
        "sector's box, NaN outside, native_shape set; native=True (live and saved) gives the window cells "
        "instead: axes ('r', 'phi' | 'theta'), x_centers = r in m, y_centers = the "
        'angle in rad, extent (r_min, r_max, angle_min, angle_max), mapped_centres = the drawing-plane (x, y) '
        'centres in m, float64 (nx, ny) each.',
        'Results.volume(name, physics=None, max_bytes=2**30) -> VolumeData of a 3D field (values float32 (wx, wy, '
        'wz) on the window cells, centres (x, y, z) float64 in m, info, time; live only, ValueError above '
        'max_bytes); export_volume(name, path, physics=None, max_bytes=2**30) -> its .npz (values, x_centers, '
        'y_centers, z_centers, metadata kind volume).',
        "Results.result(physics, feature, **options) or result('physics.feature', **options) -> result dict "
        "(dft_fields: freq_index=i adds freq_index and intensity); figure(what, path, title='', freq_index=None, "
        'series=None, vectors=None) -> PNG path of a field (physics.component or a unique component) or a feature '
        "result (physics.feature; series: only that series of an xy result; vectors 'streamlines' / 'arrows': the "
        "field's in-plane vector drawn over a 2D Cartesian map, the components <base>_x / _y of its own base or of "
        'the vector the web page flow follows, ValueError when it has none); derived_curves() -> [(plot, xy result or '
        'None, {curve name: error text})] of the derived curves over the final results.',
        'Results.scene_figure(path, field=None, physics=None, planes=None, z_stretch=1.0, view=None) -> path of a 3D '
        'run: the api scene_figure picture of its model (built parameters) with field on cut planes in one colour '
        "scale, the objects then as edges only (live: planes [(axis, position [m])], default an x, y and z cut "
        'through the structure as export_html; closed / loaded: the saved mid-height z cut plus the stored cuts of '
        'a last snapshot at the same time).',
        'Results.sweep_value_results(index) -> CPU-only Results of one value of a keep_fields sweep: its stored '
        'fields and snapshots, the model at that value. It has no feature results: the tables and curves of every '
        "sweep value come from sweep_result('physics.feature')[index] of the whole run, with or without keep_fields.",
        'Results.run_results(run) -> CPU-only Results of one run of a parameter study with keep_fields, run = its name '
        "(the corner's name, 'nominal', 'sample 3', 'set 2', 'point 4') or 0-based number: its stored fields and "
        'snapshots, the model at its parameter values (figure, field, export_html). run_field(run, name, snapshot=-1, '
        'physics=None, plane=None, native=False) -> FieldData, as sweep_field; run_index(run) -> its number. An unknown '
        'name or a run that kept no fields: ValueError naming those there are. Feature results are kept of the last run.',
        "Results.export_html(path, what=None, physics=None, title=None, geometry=True, planes=None, figure=None, "
        'fields=None, max_bytes=None, sweep_index=None, samples=None, run=None) -> the written .html path: a self-contained web '
        'page (no network, WebGL2; PNG and video export), live, closed or loaded alike; other result kinds raise '
        "ValueError. sweep_index: a stored field of a keep_fields sweep shows that value's kept snapshots and geometry "
        "instead of the last value's; a curve or table result only that value's. run: a stored field of that run of a parameter study, by name "
        'or number.',
        "  - what = a field ('physics.component' or a unique component; physics narrows it): every stored snapshot holding "
        "it is a frame (time snapshots play, labelled ones get a slider; a '<base>_re' / '_im' pair is animated "
        'over one period, Re / Im[A exp(j wt)]), else the current / saved state. 2D: a map (2D Cartesian flow / '
        'current / potential / magnetostatic / heat pages can add arrows (the default) or moving particles of the '
        'in-plane vector; 2D solid_mechanics / membrane fields drawn on the deformed body; a map of an axisymmetric '
        '(r, z) physics or a spherical (r, theta) domain opens revolved about its rotation axis: a 3D view inside '
        'see-through surfaces of revolution of the domain and the objects, the far half its mirror image across the '
        'axis where core.mirror.unfold_faces gives one). 3D: cut planes (live: the '
        'study stored_cuts and, on every other axis, a cut at a mirror plane of its physics, else through the objects '
        'that do not span the window, else the window middle; snapshots and closed / loaded runs: the mid-height z cut '
        'and stored_cuts, without those beside the field); planes [(axis, '
        'position m)]: the live state on exactly those planes, a snapshot its held cut nearest each, ValueError in '
        '2D or for an axis no snapshot holds when not live; samples=N (tetrahedra): cuts with N points along the '
        'longest window side, sampled from the live or a kept solution, ValueError where only a coarser stored cut is '
        'left (study cut_samples stores finer ones); live Cartesian 3D Results also put the whole field on '
        'the page, up to 60 kept GUI snapshots.',
        "  - what = a dft_fields result 'physics.feature': its intensity map per frequency.",
        "  - what = a result of curves or numbers (kinds xy, table, timeseries, flux_spectrum, far_field, "
        "line_profile): its curves as figure() draws them (values at the pointer, curves on / off, linear or log axes, "
        'zoom, PNG; a table: the columns to draw, S-parameters in dB and as phase) over the table of values, sortable, '
        'with CSV in the units of the result. Of a sweep every swept value together, a curve each. Whole-run curves go '
        "by the names of their figures: 'sweep_derived', 'sweep_series_<name>', 'derived_series', 'derived_<plot>', "
        "'spread_<name>', 'study_<name>_vs_<parameter>' (a grid, a line per value of the other parameters; the sweeps in "
        "the runs of a study, a line per run), 'parameter_study'. A field of a 1D model or "
        'of a model one cell wide is drawn as a curve per stored state; a 3D model one cell thick as the map of that layer. More than '
        '20,000 rows of a table (or 2 million numbers a page) keep every k-th row, long curves their extremes: the '
        "page says so. figure keys of these pages: font_size, title_size, title, x_min, x_max, y_min, y_max (in the "
        'units of the result), background, export_scale.',
        "  - what = a film_view result: the helium film in 3D; figure = {'view': {...}} opens it on a view, e.g. "
        "{'show': 'signal'}: coloured by how far one vortex at each place splits a pair of waves (planar films with a "
        "vortex_splitting feature, the field vortex_signal), under the paths of the vortices; 'wave' picks the pair.",
        '  - what = None: the page of the whole run, <model stem>_page.html of run --html and show --html: title and '
        'description, errors and warnings; the film_view results, else the mode_shapes results, else the first stored '
        'field, of a sweep or parameter study with a choice of the values or runs whose fields were kept (keep_fields), '
        'each named parameter = value or by the name of the run, with its own geometry; corners, and a grid or list of '
        'several parameters, as named points against their limits; every curve and table of the run, derived values '
        'over the sweep or the one studied parameter first; the derived values, a row per case, with reference, '
        'relative error, limits met or missed, and the unit where the program knows it (an app output that states one, '
        'DerivedValueSpec.unit, or the unchanged value of a field, result or derived curve). geometry, planes, figure, fields and samples go '
        'to its picture, max_bytes (default 50 MB) limits the pictures of all cases together: above it each case is '
        'thinned, then fewer cases are shown, evenly chosen; the page and a warning say so. What cannot be drawn is '
        'named on the page instead. physics / sweep_index / run without what: ValueError.',
        '  - what = a mode_shapes result: the complex mode shapes animated on the solid surface (beam, frame, plate, '
        'shell: on the drawn members / slabs) beside the mode frequencies or the band diagram (a sweep: every '
        'successful value, abscissa k a / 2 pi of the Bloch wavenumber, '
        'else the swept parameter), coloured by displacement or, with the kept stress / strain, stress, strain and '
        "energy measures; fields = a list of 'stress' / 'strain' (None = every kept one, ValueError for one not "
        'kept); max_bytes: viz.mode_player.ModePageTooLarge (a ValueError with .sizes per group) when the mode '
        'data would pass it, nothing written; fields / max_bytes on another page: ValueError. A model with mirror '
        'planes shows the whole body, with the images of the displacement, stress and strain (a Mirror button shows '
        'the simulated part alone).',
        '  - geometry (field and 2D dft_fields pages): the model objects at the built parameters (ValueError '
        'without the model spec: pass geometry=False); mirror planes add the mirror images. Large data is thinned '
        '(named in the page subtitle).',
        "  - figure: {setting: value} the page's Plot settings panel opens with (its Copy settings gives this dict; "
        'None / missing = automatic; ValueError for an unknown key, a value outside its choices / range or min >= '
        f"max). A mode_shapes page takes only {', '.join(MODE_FIGURE_KEYS)} (its colour values are normalised to the "
        'largest of the mode, so color_min / color_max / contour_step are fractions of it). Settings: font_size (px, '
        f"{_figure_range('font_size')}, default 11), title_size (px, {_figure_range('title_size')}, default 26), "
        f"title {_figure_choices('title')}, color_min / "
        'color_max (field unit; a signed field with one of them stays symmetric about 0), x_min / x_max / y_min / '
        'y_max / z_min / z_max (axis limits in m; not along the normal of a single plane), colorbar '
        f"{_figure_choices('colorbar')}, colorbar_length (fraction of the view side, "
        f"{_figure_range('colorbar_length')}), horizontal_axis {_figure_choices('horizontal_axis')}, vertical_axis "
        f"{_figure_choices('vertical_axis')}, scale_bar {_figure_choices('scale_bar')} (default 'on': a "
        'true-length bar on a face-on map in place of the axes), scale_bar_length (m, > 0; default a round length '
        f"near a fifth of the view), scale_bar_color {_figure_choices('scale_bar_color')}, legend_color "
        f"{_figure_choices('legend_color')}, background {_figure_choices('background')}, export_scale "
        f"{_figure_choices('export_scale')} (PNG pixels per screen pixel), contour_step (field unit, > 0: the "
        'interval between contour lines on a linear colour scale, as 25 m on a map; default about 12 levels over the '
        "range, the Contours density), contour_label_every "
        f"{_figure_choices('contour_label_every')} (contour lines per labelled, bolder one, as every 4th for 100 m "
        "labels on 25 m lines; 'auto': the labelled interval nearest the colour bar's tick step), contour_labels "
        f"{_figure_choices('contour_labels')} (default 'on': the value written into a gap of the labelled lines, "
        f"upright and spaced along them; none while the field animates), contour_color "
        f"{_figure_choices('contour_color')} (one colour for every contour line and label; 'auto': black over a colour map whose middle is "
        f"light, else white), contour_width (CSS px, {_figure_range('contour_width')}, default 1.6: the ordinary "
        f"lines; labelled ones 1.7 x as wide), materials {{material name: {{'color': "
        "'#rrggbb', 'alpha': 0 .. 1}} (each key optional; colour of its outlines, edges, see-through surfaces and "
        'legend swatch; alpha the opacity of its surfaces (Glass faces, 3D bodies of revolution; default see-through), 1 draws '
        'them solid, 0 hides the material; '
        'ValueError for a name not drawn on the page), temperature_unit \'K\' | \'C\' (field pages, pages of curves and '
        'the page of the run; default \'K\', then the one the browser remembers: absolute temperatures shown in degrees C, '
        'display only; color_min / color_max and contour_step stay in K here, and so do data, CSV and differences '
        'such as a rise).',
        'Stored states (live, closed and loaded alike): snapshots() -> [(time, label, [physics.component keys])] '
        '(frequency_domain: one per wavelength, field() holds only the last); snapshot_field(index, name, '
        'physics=None, plane=None, native=False) -> FieldData of one snapshot, float32 on the native window '
        'cells (x_centers / '
        'y_centers set, graded meshes included) up to 250,000 window cells, else the cell under each pixel centre '
        'of a uniform grid over extent (x_centers None, native_shape set, reduction mode "nearest"; its display '
        'image, the peak per pixel, in FieldData.display: see Snapshots); triangle meshes: an image, the numbers in '
        '.elements and .triangulation as in Results.field; 3D: plane None = the mid-height z cut, '
        '(axis, position '
        "[m]) = the StudySpec.stored_cuts plane on that axis nearest position, an int = that stored cut; "
        "native=True: the (r, angle) cells of a polar / spherical domain as in Results.field, up to 1,000,000 cells "
        "(more: the final state only, field(native=True)); "
        'sweep_result(physics, feature) or '
        "sweep_result('physics.feature') -> [result dict (a table, spectrum, ... of that value), or None for a failed "
        "value] in summary()['sweep']['values'] order (the fields of a value: sweep_field or sweep_value_results); "
        "sweep_xy(physics, feature=None, column='frequency', sort=True) -> 'xy' result of a "
        "per-value 'table' result vs the swept parameter, series '<column>_<k>' = the k-th smallest value of that "
        'column per sweep value (sort=False: the k-th row), NaN where missing (e.g. the bands of a '
        "resonance_monitor over a Bloch k sweep); where the tables number their bands (column band of a solid's "
        'modes), k is the band number; '
        "sweep_gaps(physics, feature=None) -> [{below_band, from, to, relative_width}] [Hz], the complete gaps of such "
        'bands within the swept values solved (also a line of the log); '
        "sweep() -> copy of the sweep table {parameter, values, derived, "
        'reference, error, converged, failed, derived_series}; sweep_field(index, name, snapshot=-1, physics=None, '
        'plane=None, native=False) -> FieldData of a kept snapshot of sweep value index (keep_fields; the others as '
        "snapshot_field); sweep_figure(quantity, path, series=None, title='') -> PNG of a sweep: quantity "
        "'physics.feature' = one curve of that result per swept value (legend '<parameter> = <value>'; series picks "
        "an xy series or a flux_spectrum power / power_per_cw; far fields in dB at their first wavelength), "
        "'derived' = every derived value vs the swept parameter, 'derived_series:<name>' = that derived value along "
        'the study axis per swept value (run --figures writes figures/sweep_derived.png, sweep_<key>.png and '
        'sweep_series_<name>.png of a sweep, derived_series.png of a run with a derived series); '
        "sector_result(physics, feature) -> [result dict or None per parity "
        "sector] in summary()['parity_sectors']['labels'] order (combine quadratic totals, e.g. flux power, with "
        'open_sol.core.mirror.combine_sector_totals, far-field patterns per angle with '
        'open_sol.core.mirror.combine_sector_far_fields: the mean of the complex amplitude_re / amplitude_im of the '
        'far_field results, power = |mean|^2; a sweep: the last value\'s sectors); sector_result(physics, feature, '
        'combined=True) -> the stored result of the drawn source alone (driven studies where every sector ran: '
        'far_field combined per angle, flux_spectrum power / power_per_cw as quadratic totals when its line / plane / '
        "box reaches every mirror plane, i.e. mirror_factor = 2^k; entry combined_sectors = 2^k), KeyError otherwise.",
        'Non-finite numbers in summary() derived, derived_reference, derived_error, sweep derived / reference / error, '
        'curve_error max / rms (sweep too) and fixed_point relative_change, in table rows and in the scalar entries '
        'of result dicts (e.g. resonance_monitor start_time) are floats in every state (Results.load converts the '
        'JSON strings back); digest statistics stay "nan" / "inf" strings.',
        'export_field(field_data, path) and export_result(result, path) (open_sol, from open_sol.io) write a '
        'FieldData / result dict as .npz or .csv (field metadata: plane of a 3D cut, axes, resampled / '
        'native_shape / reduction; a native polar / spherical field adds x_mapped / y_mapped arrays (.npz) or x / y columns after '
        'r and the angle (.csv)); export_volume(volume_data, path) a VolumeData as .npz only.',
        'A live Results holds the GPU session: close() (or a with block) copies the stored fields and feature '
        'results to host memory and frees the GPU (copy_to_host=False skips the host copy); a closed or loaded '
        'Results is CPU-only (saved fields and results only; result() options other than freq_index raise '
        'ValueError). Close it before the next run: r = run(...) in a loop keeps the old session on the GPU while '
        'the next one builds (run warns while earlier Results are live); use "with run(spec) as r:" instead.',
        'selftest(out_dir=None, names=None, progress=None, heavy=False, reset=False, timing="basic", '
        'all_examples=False) -> the selftest report dict (+ times_file, '
        'report_files: the files written to out_dir); heavy False runs the light registered cases, True the heavy '
        'ones (>= 5 s each), None everything (all cases, then selftest_examples with backend cpu and gpu; progress '
        'also gets the example records); names overrides it. With out_dir, unchanged passing cases are reused from '
        'out_dir/selftest_cache.json (CLI selftest Reuse); reset=True reruns them. progress(dict) gets events and '
        'records: {event: begin, phase, n_run, n_reused, n_total} per phase, {event: start, index, n_total, name, '
        'last_wall_time (s or None), remaining (s, summed last run times of it and every later test), n_untimed, '
        'time_estimate ({seconds_low, seconds_guess, seconds_high (build + study + output), phases {build, study, '
        'output: the same keys}, n_runs, n_estimated, message, not_estimated} of its runs on the stored machine '
        'profile, or None)} before each test, then its case / example record (time_estimate: {before, '
        'n_checked_runs, split {total, build, study, output, other: {seconds, estimate}, study_work_at_build}}: '
        'study estimated at the runs\' measured counts, its counter-timed work done at build (e.g. a factorisation '
        'in finalize; study_work_at_build s) moved from build to study seconds, build / output the guesses before, '
        'other (checks, run set-up) never estimated; '
        '{event: skipped, name, message} for a case this machine cannot run).',
        'selftest_examples(out_dir=None, names=None, progress=None, reset=False, timing="basic", all_examples=False) '
        '(open_sol.api) -> the '
        'selftest_report_analytic.json dict (written with out_dir; each example once, on its own backend, examples/ '
        'run directories); progress gets the events of selftest and each example record; reuse and reset as '
        'selftest.',
        'save_session_run(directory, spec, session, build_summary, study_summary, log_entries, model_file=None, '
        'save_arrays=True) -> directory: writes the run directory run(out_dir=) would of a live session its caller '
        'built and ran (the GUI worker); the session stays open; log_entries = [(clock text, level, message)].',
        'export_session_html(path, what, spec, session, build_summary, study_summary, log_entries, model_file=None, '
        'physics=None, geometry=True, planes=None, figure=None, fields=None, max_bytes=None, sweep_index=None, run=None) -> '
        'the written path: '
        'Results.export_html of such a '
        'live session '
        '(the GUI Show in viewer buttons, canvas and Results Field tab: planes = the shown 3D cut); the session '
        'stays open.',
        'run_app(model, out_dir, values=None, progress=None, backend=None, max_wall_time=None) -> app record: one run '
        'of the model app (ModelSpec.app) at values {parameter: number or expression} over the input defaults '
        '(ValueError for a name that is no input or a value outside [min, max]; the sweep is dropped); writes the run '
        "directory (no arrays), app/<output>.png and app_result.json = the record {'title', 'status', 'message', "
        "'inputs', 'values': {name: {label, unit, value, reference}}, 'images': {name: {label, path}}, 'errors': "
        "{output or 'run': text}, 'memory_shortage' (as in summary.json), 'out_dir'}.",
        "fit_surrogate(parameters, outputs, marginals=None, correlations=(), limits=None, kernel='matern52', "
        "trend='linear', noise='fit', log=(), starts=5, seed=0, ...) -> Surrogate: Gaussian process regression of "
        'runs at parameters {name: values} with outputs {result: real values, NaN = failed run}, one per result, on '
        'the CPU (seconds up to some hundred runs; at most 2000). Of a parameter study: '
        'Results.surrogate(results=None, **options), which takes over its distributions, correlations and limits. '
        "About 10 runs per parameter are a usual start (latin_hypercube). kernel 'matern52' | 'squared_exponential' "
        "(very smooth results only); trend 'linear' | 'constant'; noise 'fit' | 'none'; log: names of results > 0 "
        'whose logarithm is modelled; marginals {name: (distribution, nominal, spread)}. A Q^2 below 0.9 warns; below'
        " 0.5 yield and sensitivity are refused (model_check=ModelCheck('warning') of core.model_check overrides).",
        'Surrogate: quality() -> {result: {q2 (leave-one-out: 1 = exact, 0 = no better than the mean), rms_error, '
        'standardised_rms (about 1 = the predicted uncertainty is right, larger = it is too small), within_95, '
        'noise_std, length_scales, samples, left_out (failed runs), ...}}; leave_one_out(result); predict({name: '
        'number or array}) -> {result: {mean, std, extrapolated (outside the range of the runs)}}; '
        'gradient(parameters, result); yield_estimate(limits=None, marginals=None, correlations=None, points=100000) '
        '-> {results {name: {fraction, interval (95 %, the uncertainty of the surrogate and of the sampling), '
        'model_interval}}, all, outside_samples, q2}; sensitivity(results=None, marginals=None) -> Sobol indices '
        '{result: {parameters {name: {first, first_error, total, total_error}}, variance, q2}} for independent '
        "parameters; optimum(result, goal='minimize', limits=None, bounds=None) -> {parameters, results, feasible} of"
        ' the predicted mean (run the model there). save_surrogate(surrogate, path) / load_surrogate(path): JSON, '
        'nothing fitted again.',
        "find_peak(spec, parameter, value, start, kind='max', shape='line', tolerance=0.01, max_runs=20, "
        'reuse_build=None, out_dir=None, backend=None, progress=None) -> record: where the derived value is largest '
        "(kind 'min': smallest) over one parameter (a wavelength, a gap) inside start = (lower, upper) or a list of "
        'start values, with the linewidth and Q of the line, usually in 8 to 12 runs: a sweep with '
        'SweepSpec.peak_value, on one build where the parameter allows it. record: position, height, center, fwhm, q, '
        'last_change, misfit, line, runs, samples, builds. PeakError (open_sol.api) when there is no peak inside the '
        'range, it lies at the edge, two lines overlap or it does not settle. find_function_peak(function, start, '
        "kind='max', shape='line', tolerance=0.01, max_runs=20): the same for any function(x).",
        "optimize_parameters(spec, bounds, result, out_dir, goal='minimize', limits=None, evaluations=40, "
        "initial=None, batch=1, tolerance=0.001, kernel='matern52', log=(), start=None, seed=0, reuse_build=False, "
        'backend=None, progress=None, jobs=None) -> record: Bayesian optimisation of the derived value result over bounds '
        '{parameter: (lower, upper)} with at most evaluations full runs, for a few parameters (up to about 10) and no'
        ' gradient; limits {derived value: (lower or None, upper or None)} are kept in probability while searching '
        'and exactly for best. After an initial Latin hypercube each run is where a surrogate expects the largest '
        'gain; it stops when two steps in a row expect less than tolerance x the spread of the runs. jobs (as for run): '
        'the runs of the first design, and with batch > 1 those of a step, in parallel on the CPU. start: a '
        'Results.parameter_study() report or an earlier record whose runs count as done. Writes out_dir/step_<k> run '
        "directories (result and limits with the source 'sweep': every run does the sweep of the model), "
        'search.json (the record: table, best {run, parameters, values}, evaluations, converged, '
        'stop_reason, expected_gain) after every step and surrogate.json. Density or outline optimisation with '
        'gradients: the optimization study.',
        "optimize_function(function, bounds, out_dir, result='objective', goal='minimize', limits=None, "
        "evaluations=40, "
        "initial=None, batch=1, tolerance=0.001, kernel='matern52', log=(), start=None, seed=0) -> record: the same "
        'search for a figure of merit that one model does not give: function({parameter: value}) runs what it likes '
        '(several models with open_sol.api.run, other programs) and returns {name: number} with result and every '
        'limited '
        'name, or one number. An exception makes a failed run that the search avoids; search.json is rewritten after '
        'every '
        'call, and start=<that file> with the same arguments goes on after an interruption.',
        "SurrogateSearch(bounds, result, goal='minimize', limits=None, initial=None, tolerance=0.001, "
        "kernel='matern52', "
        'log=(), seed=0): the proposals alone, for a loop of your own (runs in parallel, on other machines): rows = '
        'ask(count) (array, one row per run, one column per entry of names), compute there, tell(rows, {result: '
        'values, '
        'NaN = failed}), until finished or the runs are used up; best(), expected_gain, surrogate(). Example: search = '
        "SurrogateSearch({'x': (0, 1)}, 'loss'); rows = search.ask(4); search.tell(rows, {'loss': [f(x) for x, in "
        "rows]}).",
        'DesignLoop(spec, parameters=None, backend=None, physics=None, log=None): density designs (and shape or poling '
        'designs) of one em_fdfd_ez / em_fdfd_hz / em_fdfd_nonlinear physics for an optimiser of your own; a context '
        'manager. channels (names; a linear physics is one channel, named like the physics), densities (float64, 0 to '
        '1), set_densities(x), solve(wavelength=None, retune_range=0.0) -> input wavelength [m] (retune_range > 0: at '
        'the peak of the summed objectives), objectives() -> {channel: J}, gradient(channel=None) -> dJ / d densities '
        '(None: of the sum), field(channel) -> {ez, hx, hy | hz, ex, ey: complex arrays over positions()}, '
        "cell_areas(), material_shares(), channel_wavelength(channel), add_objective(channel, function, unit='', "
        "label='own objective') with function(field) -> (J, {field name: dJ/dfield}), dJ = Re sum(derivative dfield). "
        'Study settings do not act. Example: examples/em/shg_custom_design_loop.py.',
        'app_page(model, path, points=5, out_dir=None, progress=None, backend=None, max_wall_time=None) -> {path, '
        'runs, n_failed}: run_app over the grid of points values per slider / number input over [min, max] (each '
        'needs both) and every value of a combo / checkbox input (at most 64 runs; run directories out_dir/run_<k>, '
        'default <page stem>_runs) and one self-contained HTML page with a control per input showing each run\'s '
        'values and images (base64 PNG), laid out by AppSpec.layout when given; ValueError before any run for an '
        'invalid layout or input control.',
        'Never mix api.run with the GUI worker in one process.',
    )),
    ('GPU memory', (
        'Runs use a GPU memory budget (cupy pool limit), recomputed at the start of every run, of at most 90% of '
        'the device memory and at most the free memory plus the blocks already cached by the cupy pool, minus 512 '
        'MiB headroom; when that leaves nothing the run fails before building (an error at model). Running out of '
        'it fails '
        'the run cleanly: status failed, with a message naming the budget and the remedies (fewer cells, smaller '
        'DFT / far-field boxes or fewer n_wavelengths, closing other GPU programs).',
        'A derived value that runs out of GPU memory becomes NaN plus a warning.',
    )),
    ('A copy of this reference in files', (
        f'{REGENERATE_COMMAND} writes {REFERENCE_FILE} (over 4 MB: read slices by its Contents) into the package '
        'folder, for reading or searching without this command. It is not in the repository and nothing reads it: '
        'after a change of the package describe is current, the copy only when written again. Its third line names the '
        'version and commit it was made from.',
    )),
)


# ---- public API ----
class UnknownTopicError(LookupError):
    """describe() of what is neither a topic nor a name nor words of the texts; the message lists the closest, record
    (describe_search.look_up) holds them."""

    def __init__(self, message, record=None):
        super().__init__(message)
        self.record = record


def describe(topic=None, as_dict=False, registry=None, brief=False, search=False):
    """Reference markdown text (ASCII, one final newline; the full text = REFERENCE_FILE) or JSON-able dict of every
    topic or one (describe_topics()). Any other text is looked up (describe_search.look_up): a name inside the topics
    ('flux_monitor', 'heat.convection.h'), several names ('heat superfluid_film.trap_table') or words ('vortex trap
    light'); as_dict then gives the record {'query', 'answer', 'note', 'n_hits', 'hits', 'entry', 'tools'}. The Python
    tools for scripts are found too, by name ('KerrResonator') or words. UnknownTopicError when nothing fits, then the
    documentation checks. brief: a short view as text, of a topic one line per part, without
    one every topic in one line; None: that only where the whole text is longer than SHORT_VIEW_CHARS (the command).
    search: names are looked for as words too."""
    if brief and as_dict:
        raise ValueError('describe: brief is a text view; as_dict gives the whole structure (choose one)')
    registry = get_registry() if registry is None else registry
    if topic is not None and not (isinstance(topic, str) and topic.strip()):
        raise UnknownTopicError(f'describe: a topic, a name or words are needed, not {topic!r}')
    if topic is not None and (search or topic not in describe_topics(registry)):
        from .describe_search import look_up   # it renders with this module
        record, text = look_up(topic, registry, brief, search=search)
        return record if as_dict else text
    from .describe_brief import brief_text, overview_text   # they render with this module
    if topic is None and not as_dict and brief is not False:
        return overview_text(registry)
    reference = _checked_reference(registry, None if topic is None else _topic_sections(registry, topic))
    view = reference if topic is None else _topic_view(reference, topic)
    if as_dict:
        return view
    if topic is None:
        return _reference_file_text(reference, registry)
    text = _markdown(_view_blocks(view, legend=True))
    if brief or (brief is None and len(text) > SHORT_VIEW_CHARS):
        return brief_text(topic, view, len(text))
    return text


def topic_failures(registry=None) -> dict:
    """{topic: error text} of the describe topics whose view cannot be made from the sections describe(topic) builds, or
    whose short view is a long one too (selftest describe_topics; the sections are built once, for all topics)."""
    from .describe_brief import brief_text   # it renders with this module
    registry = get_registry() if registry is None else registry
    reference = _checked_reference(registry)
    failures = {}
    for topic in describe_topics(registry):
        sections = _topic_sections(registry, topic)
        try:
            view = _topic_view({key: reference[key] for key in reference if key in sections}, topic)
            text = _markdown(_view_blocks(view, legend=True))
            if not text.strip():
                failures[topic] = 'empty text'
            elif len(text) > SHORT_VIEW_CHARS and len(short := brief_text(topic, view, len(text))) > SHORT_VIEW_CHARS:
                failures[topic] = f'the short view has {len(short)} characters, more than {SHORT_VIEW_CHARS}'
        except Exception as exc:   # every failing topic is listed, not the first one only
            failures[topic] = f'{type(exc).__name__}: {exc}'
    return failures


def reference_files(registry=None, source='') -> dict:
    """{REFERENCE_FILE: describe()}: what --update-reference writes, source (package_source()) in the line that tells
    what the copy was made from."""
    registry = get_registry() if registry is None else registry
    return {REFERENCE_FILE: _reference_file_text(_checked_reference(registry), registry, source)}


def package_source() -> str:
    """', commit 1a2b3c4 of 2026-01-31' of the checkout the package stands in, '' outside one or without git."""
    if not (CONVENTIONS_PATH.is_file() and (CONVENTIONS_PATH.parent / '.git').exists()):   # .git: not one further up
        return ''

    def git(*arguments):
        return subprocess.run(['git', '-C', str(CONVENTIONS_PATH.parent), *arguments], capture_output=True, text=True,
                              check=True).stdout.strip()
    try:
        commit = git('log', '-1', '--format=%h of %cs')
        changed = git('status', '--porcelain', '--untracked-files=no', '--', 'open_sol')
    except (OSError, subprocess.CalledProcessError):
        return ''
    return f', commit {commit}' + (' with later changes' if changed else '')


def same_reference(written, generated) -> bool:
    """Whether a written copy has the text generated now, apart from the line that tells its source."""
    def lines(text):
        return [line for line in text.rstrip().splitlines() if not line.startswith(_MADE_FROM)]
    return lines(written) == lines(generated)


def describe_topics(registry=None) -> list:
    """Valid topics in reference order: model sections, 'mesh.<kind>', physics types, '<physics>.<feature>', coupling
    and study types (each sorted by name), circuits, 'circuits.<component>', results, selftests; a name shared with
    a physics type resolves to the physics."""
    registry = get_registry() if registry is None else registry
    return list(dict.fromkeys(topic for _, names in _topic_groups(registry) for topic in names))


def _topic_groups(registry):
    """[(header rule text, topic names)] in reference order: a fixed topic names itself, a registry group gets a
    rule (the header prints the rules, so a new group appears there without an edit)."""
    physics_types = _sorted_by_name(registry.physics_types())
    shared_names = [feature.name for feature in registry.shared_features()]
    return [
        *[(topic, [topic]) for topic in _LEADING_TOPICS],
        ('`mesh.<kind>` of each mesh kind', [f'mesh.{kind}' for kind in MESH_KINDS]),
        *[(name, [name]) for name in shared_names],
        ('each physics type name', [physics_type.name for physics_type in physics_types]),
        ('`<physics>.<feature>`', [f'{physics_type.name}.{feature.name}' for physics_type in physics_types
                                   for feature in (*physics_type.features, *physics_type.automatic_results)
                                   if feature.name not in shared_names]),
        ('each coupling type name', [coupling_type.name
                                     for coupling_type in _sorted_by_name(registry.coupling_types())]),
        ('each study type name', [study_type.name for study_type in _sorted_by_name(registry.study_types())]),
        (CIRCUITS_TOPIC, [CIRCUITS_TOPIC]),
        ('`circuits.<component>` of each circuit component',
         [f'{CIRCUITS_TOPIC}.{name}' for name in component_names()]),
        *[(topic, [topic]) for topic in ('results', _SELFTESTS_TOPIC)],
    ]


# ---- checks ----
def _checked_reference(registry, sections=None):
    """Reference dict (sections None: all; else _reference's subset) after the documentation checks: RuntimeError
    listing missing / extra keys of the hand-written tables (result kinds, functions, constants, param kinds, spec
    fields) and names in the goal tables that nothing has, then non-ASCII texts of the sections built."""
    problems = _table_problems()
    if sections is None or 'goals' in sections:
        problems += goal_problems(registry)
    reference = None
    if not problems:
        reference = _reference(registry, sections)
        problems = _non_ascii_problems(reference, 'describe()')
    if problems:
        raise RuntimeError('API documentation check failed:\n' + '\n'.join(f'- {problem}' for problem in problems))
    return reference


def _table_problems():
    """Missing / extra keys of each documentation table against the keys it documents."""
    spec_field_keys = [f'{spec_class.__name__}.{spec_field.name}'
                       for spec_class, _ in _spec_classes() for spec_field in fields(spec_class)
                       if _mesh_param(spec_class, spec_field.name) is None]
    return (_key_problems('RESULT_KIND_DOCS (model/schema.py)', RESULT_KIND_DOCS, RESULT_KINDS)
            + _key_problems('FUNCTION_DESCRIPTIONS (model/expressions.py)', FUNCTION_DESCRIPTIONS, FUNCTION_ARITY)
            + _key_problems('CONSTANT_DESCRIPTIONS (model/expressions.py)', CONSTANT_DESCRIPTIONS, BUILTIN_CONSTANTS)
            + _key_problems('_PARAM_KIND_HELP (model/describe.py)', _PARAM_KIND_HELP, PARAM_KINDS)
            + _key_problems('_SPEC_FIELD_HELP (model/describe.py)', _SPEC_FIELD_HELP, spec_field_keys)
            + [f'_MESH_FIELD_KINDS (model/describe.py) has {name}, which MeshSpec has not'
               for name in _MESH_FIELD_KINDS if name not in {spec_field.name for spec_field in fields(MeshSpec)}])


def _key_problems(table_name, table, documented_keys):
    """'<table> misses a, b' and '<table> has extra keys c' for one documentation table."""
    documented = list(documented_keys)
    missing = [str(key) for key in documented if key not in table]
    extra = sorted(str(key) for key in table if key not in documented)
    problems = []
    if missing:
        problems.append(f"{table_name} misses {', '.join(missing)}")
    if extra:
        problems.append(f"{table_name} has extra keys {', '.join(extra)}")
    return problems


def _non_ascii_problems(value, path):
    """'non-ASCII text at <path>: <escaped excerpt>' for every non-ASCII string or key of a plain reference value."""
    if isinstance(value, str):
        if value.isascii():
            return []
        first = next(index for index, character in enumerate(value) if not character.isascii())
        return [f'non-ASCII text at {path}: {ascii(value[max(0, first - 30):first + 30])}']
    problems = []
    if isinstance(value, dict):
        for key, item in value.items():
            key_text = key if key.isascii() else ascii(key)
            problems += _non_ascii_problems(key, f'{path} (key {key_text})')
            problems += _non_ascii_problems(item, f'{path}.{key_text}')
    elif isinstance(value, list):
        for index, item in enumerate(value):
            problems += _non_ascii_problems(item, f'{path}[{index}]')
    return problems


# ---- reference dict ----
def _reference(registry, sections=None):
    """JSON-able reference: top-level keys in topic order, registry types sorted by name; sections None = all,
    else the set of top-level keys to build ('results' without its selftests list unless 'selftests' is in it: that
    list imports every selftests module)."""
    physics_types = _sorted_by_name(registry.physics_types())
    shared_features = registry.shared_features()   # those of every physics type: documented once
    builders = {
        'goals': lambda: goals_section(registry),
        'spec': _spec_section,
        'expressions': lambda: _expressions_section(physics_types),
        'geometry': _geometry_section,
        'materials': lambda: _materials_section(registry),
        'mesh': lambda: _mesh_section(physics_types),
        'solvers': lambda: _solvers_section(registry, physics_types),
        'shared_features': lambda: {feature.name: _feature_entry(feature) for feature in shared_features},
        'physics_types': lambda: {physics_type.name: _physics_entry(physics_type, shared_features)
                                  for physics_type in physics_types},
        'coupling_types': lambda: {coupling_type.name: _coupling_entry(coupling_type)
                                   for coupling_type in _sorted_by_name(registry.coupling_types())},
        'study_types': lambda: {study_type.name: _study_entry(study_type)
                                for study_type in _sorted_by_name(registry.study_types())},
        CIRCUITS_TOPIC: circuits_section,
        'results': lambda: _results_section(registry, physics_types, shared_features,
                                            with_selftests=sections is None or _SELFTESTS_TOPIC in sections),
    }
    return {key: build() for key, build in builders.items() if sections is None or key in sections}


def _topic_sections(registry, topic) -> set:
    """Top-level reference keys (plus _SELFTESTS_TOPIC for the selftests list) a valid topic's view needs."""
    if topic in _LEADING_TOPICS:
        return {topic}
    if topic in ('results', _SELFTESTS_TOPIC):
        return {'results', _SELFTESTS_TOPIC}
    if topic.startswith('mesh.'):
        return {'mesh'}
    if topic.partition('.')[0] == CIRCUITS_TOPIC:
        return {CIRCUITS_TOPIC}
    if any(feature.name == topic for feature in registry.shared_features()):
        return {'shared_features', 'results'}
    if any(physics_type.name == topic for physics_type in registry.physics_types()):
        return {'physics_types'}   # a coupling / study type of the same name yields to the physics (describe_topics)
    if '.' in topic:   # '<physics>.<feature>': the feature entry and its result kind's keys
        return {'physics_types', 'results'}
    return {'coupling_types', 'study_types'}


def _topic_view(reference, topic):
    """The part of the reference one topic covers, under its top-level key (a feature topic as
    {'physics_types': {physics: {'features': {feature: ...}}}}, its result kind's keys inlined as 'result_keys');
    'selftests' as {'selftests': the results section's case list}. reference needs only the topic's _topic_sections;
    KeyError for a topic none of them holds."""
    if topic in _LEADING_TOPICS or topic in (CIRCUITS_TOPIC, 'results'):
        return {topic: reference[topic]}
    if topic == _SELFTESTS_TOPIC:
        return {_SELFTESTS_TOPIC: reference['results']['selftests']}
    if topic.startswith('mesh.'):
        return {'mesh': reference['mesh']['kinds'][topic.removeprefix('mesh.')]}
    if topic.startswith(f'{CIRCUITS_TOPIC}.'):
        return {CIRCUITS_TOPIC: reference[CIRCUITS_TOPIC]['components'][topic.removeprefix(f'{CIRCUITS_TOPIC}.')]}
    if topic in reference.get('shared_features', {}):
        return {'shared_features': {topic: _with_result_keys(reference['shared_features'][topic], reference)}}
    physics_types = reference.get('physics_types', {})   # absent for a coupling / study topic (_topic_sections)
    if topic in physics_types:
        return {'physics_types': {topic: physics_types[topic]}}
    physics_name, _, feature_name = topic.partition('.')
    features = physics_types[physics_name]['features'] if physics_name in physics_types else {}
    if feature_name in features:
        feature_entry = _with_result_keys(features[feature_name], reference)
        return {'physics_types': {physics_name: {'features': {feature_name: feature_entry}}}}
    for key in ('coupling_types', 'study_types'):
        if topic in reference[key]:
            return {key: {topic: reference[key][topic]}}
    raise KeyError(topic)


def _with_result_keys(feature_entry, reference):
    """Copy of a feature entry with its result kind's keys inlined as 'result_keys' (a feature topic)."""
    result_kind = feature_entry['result_kind']
    if result_kind is None:
        return dict(feature_entry)
    return {**feature_entry, 'result_keys': reference['results']['result_kinds'][result_kind]['keys']}


def _spec_classes():
    """[(spec dataclass, where it sits)] reachable from ModelSpec, depth first in field order."""
    found, seen = [(ModelSpec, 'the model file (root object)')], {ModelSpec}

    def visit(spec_class):
        nested = _NESTED_FIELDS.get(spec_class, {})
        for spec_field in fields(spec_class):
            if spec_field.name not in nested:
                continue
            child_class, arity = nested[spec_field.name]
            if child_class in seen:
                continue
            seen.add(child_class)
            place = _SPEC_CLASS_PLACES[arity].format(owner=spec_class.__name__, field=spec_field.name)
            found.append((child_class, place))
            visit(child_class)

    visit(ModelSpec)
    return found


# what a dataclass is for, where one looks for it by other words than its name (the search ranks these first)
_SPEC_ABOUT = {
    'ParameterStudySpec':
        'Several parameters at once: named cases, grids, tolerance analysis. Method corners compares named cases '
        '(designs, variants, worst cases), each with its own values of several parameters; grid and list run tables of '
        'values; monte_carlo and latin_hypercube draw random samples of the fabrication tolerances (process variation, '
        'the spread of dimensions, materials or settings). limits on derived values say which runs pass or fail. The '
        'report has every run, and for random samples the mean, standard deviation and percentiles, the yield within '
        'the limits and the sensitivity to each parameter: Results.parameter_study(). '
        'Results.surrogate() makes a fast approximate model of its runs.'}


def _spec_section():
    return {
        'about': 'A model is one JSON object (ModelSpec.to_dict(); api.save / api.load) made of the dataclasses '
                 'below. Unknown keys, missing required keys, a wrong list / dict / text type and another version '
                 'fail on load; everything else is reported by validation (check) as issues at node paths.',
        'dataclasses': [{'name': spec_class.__name__, 'where': place, 'about': _SPEC_ABOUT.get(spec_class.__name__, ''),
                         'fields': [_spec_field_entry(spec_class, spec_field) for spec_field in fields(spec_class)]}
                        for spec_class, place in _spec_classes()],
        'param_kinds': {kind: _PARAM_KIND_HELP[kind] for kind in PARAM_KINDS},
        'notes': _spec_notes(),
    }


def _spec_field_entry(spec_class, spec_field):
    """{'name', 'type', 'required', 'default', 'help'} of one spec dataclass field (a factory as its value)."""
    if spec_field.default is not MISSING:
        required, default = False, _plain(spec_field.default)
    elif spec_field.default_factory is not MISSING:
        produced = spec_field.default_factory()
        if isinstance(produced, list):   # ModelSpec.meshes: [MeshSpec()]
            produced = [asdict(item) if is_dataclass(item) else item for item in produced]
        required, default = False, _plain(asdict(produced) if is_dataclass(produced) else produced)
    else:
        required, default = True, None
    mesh_param = _mesh_param(spec_class, spec_field.name)
    help_text = (_SPEC_FIELD_HELP[f'{spec_class.__name__}.{spec_field.name}'] if mesh_param is None
                 else f'{mesh_param.label} (see mesh: Mesh settings).')
    return {'name': spec_field.name, 'type': _type_name(spec_field.type), 'required': required, 'default': default,
            'help': help_text}


def _mesh_param(spec_class, field_name):
    """The MESH_PARAMS Param documenting a MeshSpec field (its help lives there), else None."""
    if spec_class is not MeshSpec:
        return None
    return next((param for param in MESH_PARAMS if param.name == field_name), None)


def _type_name(annotation):
    """'float | int | str', 'SweepSpec | None', 'list' ... of a field annotation."""
    if isinstance(annotation, types.UnionType):
        return ' | '.join(_type_name(member) for member in annotation.__args__)
    if annotation is type(None):
        return 'None'
    return getattr(annotation, '__name__', str(annotation))


def _spec_notes():
    """Heading -> rule lines of the spec section (names, entities, values, physics, derived, issues)."""
    face_texts = ', '.join(f"{face} ({FACE_LABELS[face].lower().removesuffix(' edge')})" for face in OUTER_FACES)
    label_examples = ', '.join(f'{json.dumps(list(path))} -> {node_label(path)}'
                               for path in ((), ('mesh',), ('feature', 'em', 'source')))
    return {
        'Param lines': [_PARAM_LEGEND],
        'Names': [
            'Node names (parameters, geometry objects, selections, materials, physics, features, couplings, meshes, '
            'derived values, analytic and derived curves) are Python identifiers, unique within their kind (features: '
            'within their physics).',
            'Geometry objects and selections share one namespace and may not use the reserved entity names '
            f"{', '.join(RESERVED_ENTITY_NAMES)}.",
            'Parameter names may not be reserved expression names (functions, constants, x, y, z, t, value) or '
            'physics field names (see expressions).',
        ],
        'Entities and selections': [
            f"Selection kinds: {' | '.join(SELECTION_KINDS)}. An entity list (MaterialSpec.selection, "
            'FeatureSpec.selection, DerivedValueSpec.selection, SelectionSpec.entities) holds geometry object '
            'names, named selections of the same kind (expanded recursively) and reserved entity names.',
            'Domain entities: domain objects and all (the whole domain; build masks include the PML ring). Boundary '
            f'entities: the outer faces {face_texts} and domain objects = their perimeter cells inside the '
            'object (the window edge is no perimeter). Point and line entities: point and line objects.',
            '3D models (DomainSpec.size_z set) add the outer faces z_lo and z_hi; the 2D domain kinds become prisms '
            'over z0 / z1 (null = full height), points and lines sit at their z (null = mid-height), and box, '
            'cylinder_z, sphere, cad_solid and sheet are 3D-only (cad_solid and sheet: tetrahedron meshes only, '
            'a cad_solid with mesher gmsh; a sheet is no domain object and no selection entity). Fields are cut '
            'planes (the '
            'mid-height z cut unless an x / y / z plane is chosen).',
            "Inputs of a composite (union, intersection, difference, array) are named '<composite>.<part>' (their whole "
            'drawn region, see geometry), never by their own name alone.',
        ],
        'Values': [
            'Numeric fields and float / int params take a number or an expression string of parameters, e.g. '
            '"2*r_disk + 50*nm" (see expressions).',
            'Settings and params dicts (PhysicsSpec.settings, FeatureSpec.params, CouplingSpec.params, '
            'StudySpec.settings, GeometrySpec.params) hold values by param name: a missing key takes the default, an '
            'unknown key is an error.',
            'A param is checked only while visible (visible when ...); an invisible param whose value fails keeps its '
            'default.',
            'Validation range-checks values that evaluate over the parameters. Material properties using x, y, z are '
            'range-checked on their cells at build time; those using physics fields at every update (FDTD / transient '
            'fields: at update 1, 2, 4, 8, ... and every 100th, so a run fails late and a range left after the last '
            'check is not reported), naming material, property and range. Other expressions of x, y, z are checked '
            'for finite values only.',
        ],
        'Physics, couplings and study': [
            'Snapshots (StudySpec.stored_fields): time_dependent at the output interval plus the final state, '
            'stationary the final state, frequency_domain one per wavelength ("lambda = <nm> nm"), mode_analysis one '
            'per mode ("mode <k>: n_eff = <value>"), eigenfrequency one per resonance ("resonance <k>: lambda = <nm> '
            'nm, Q = <value>"). A snapshot holds the native window cells (x_centers / y_centers set) up to 250,000 '
            'cells; a larger window holds cell samples: the cell under each pixel centre of square pixels of '
            'max(finest cell, sqrt(window area / 250,000)) (native_shape set, x_centers None, FieldData.reduction '
            '{mode "nearest", per_pixel, unit, exact}), the values profiles, curve errors and exports read, which can '
            'skip features finer than a pixel; FieldData.display holds the image the GUI shows: uniform pixels (per '
            'axis one per finest cell, both axes shrunk by one factor to 250,000 pixels), each the peak of the cells '
            'it overlaps (the maximum; a signed field the value of largest magnitude with its sign), so a one-cell '
            'feature survives. Session.display_field (live frames) gives such images, its reduction= also "mean" '
            '(area mean) or "nearest". Triangle meshes: the raster of FE values at the pixel centres, displayed '
            'with the display nodes inside each pixel reduced into it. Polar / spherical windows: the cell under '
            'each pixel centre, displayed with the cells centred in each pixel reduced into it, both drawn from the '
            'stored cells when they are read (above 1,000,000 cells only the two images are stored). '
            '3D: the mid-height z '
            'cut plus each StudySpec.stored_cuts plane.',
            'A physics type lists the studies it supports; a study with a background study (e.g. frequency_domain: '
            'stationary) also accepts the physics that support only that one and solves them first as background '
            'physics. Heat is solved as a steady state in every study except time_dependent.',
            "A 2D type's geometry setting axisymmetric solves a body of revolution about the x_lo window edge (x = r "
            '>= 0, y = z; x_lo is the axis, r = 0 a symmetry): field derived values of the whole model are then '
            "ring-weighted by 2 pi r dx dy ('integral' a whole-body total, 'mean' a volume mean), and a coupled planar "
            'physics (no geometry setting, e.g. EM, or set to planar) solves a planar cut per unit z length whose '
            'fields are applied per cell as rings (validation warns).',
            'StudySpec.sweep {"parameter": name, "values": [...]} builds and runs the model once per value '
            '({"spacing": "linear" | "log", "lower", "upper", "count"} for a range); summary.json sweep holds the '
            'derived values and feature result digests per value.',
            'Physics type entries: the default study is the one the GUI applies when the physics is the first; '
            'backends = SolverDefaultsSpec.backend values it runs on, mesh kinds = MeshSpec.kind values, refinement '
            'indicator fields = what StudySpec.adaptation reads when its solver has no error indicator of its own, '
            'dispersion poles = whether MaterialSpec.dispersion is read; each feature is also a topic '
            '`<physics>.<feature>`. State fields are the solver state: expressions name them <physics>_<field>, or '
            '<field> when one physics alone provides it; field_transfer source_field. Output fields are what '
            'Results.field, study stored_fields (<physics>.<field>) and derived values read; [] stored_fields stores '
            'all but those derived on request. Scalar outputs are numbers after a run; derived-value expressions name '
            'them <physics>_<name>.',
            'Source slots (physics type entries) are the coupling targets (CouplingSpec.target; field_transfer '
            'target_slot), with unit and meaning; a slot takes one overwriting coupling, or several additive ones '
            'whose contributions are summed (see the coupling types).',
            'Feature entries (params in FeatureSpec.params): "result kind `<kind>`" = Results.result(physics name, '
            'feature name) returns a dict with the keys under Result kinds (topic results; a feature topic lists them '
            'inline); "requires a uniform mesh" = nonuniform and auto modes fall back to a uniform grid at the finest '
            'target (see mesh); "stepper precisions ... only" = another resolved stepper precision is a validation '
            'error at the feature.',
            'Coupling entries: "across meshes" = what happens when source and target run on different meshes.',
            'Study entries: "solution feedback" = couplings from a physics the study solves into background physics '
            'are allowed (feedback rounds); "coupled points" = couplings and material properties may read a physics '
            'the study solves, each point of the study axis then a stationary fixed point of every physics; '
            '"StudySpec.adaptation allowed" = mesh refinement levels are supported.',
        ],
        'Derived values': [
            'Values along the run, not only at its end: every derived value without a source is evaluated at every '
            "output time of a time_dependent run (every wavelength of a frequency_domain one): summary.json "
            "derived_series, results.summary()['derived_series']['series'][NAME] over ['x'], the plot of the Derived "
            'values tab and figures/derived_series.png. The output times are those of output_interval / n_snapshots / '
            'stages. The peak between two outputs: over_time.',
            'Peak over time: {"name": "T_peak", "expression": "heat_T", "selection": ["chip"], "operation": "max", '
            '"over_time": "max"} is the largest temperature of the chip over every time step; the log and summary.json '
            'derived_extremes give its time and place.',
            'Time until a value is reached (how long until a part is too hot), from a probe: {"name": "time_to_limit", '
            '"expression": "values - 273.15", "source": "heat.PROBE", "operation": "rises_to", "level": 120}; of the '
            'hottest point, without a probe: {"name": "time_to_limit", "expression": "heat_T - 273.15", "selection": '
            '["chip"], "operation": "max", "over_time": "rises_to", "level": 120}. Seconds, interpolated between time '
            'steps; falls_to for cooling down. The run does not stop there: give it a duration that is surely long '
            'enough; not reached by its end gives NaN and a warning. To change a load at that moment: a '
            'threshold_switch.',
            'Change over the last cycle (period P, run of length T_end) of an average: "e1" = the solid_average with '
            'operation last, "e0" = the same source, expression "values", operation at, at "T_end - P", then '
            '"per_cycle" = "e1 - e0" with operation expression.',
            'Bow (warpage) of an edge: u_y at three points of it (operation at), then "u_mid - (u_left + u_right)/2" '
            'with operation expression; over the run in derived_series.',
            "Across a parameter sweep, one number of the whole sweep: source 'sweep' (threshold voltage, ideality "
            'factor, subthreshold slope, open-circuit voltage, fill factor: spec.DerivedValueSpec.source). Fill factor '
            'of a solar cell swept over V, with J the derived current density of each point, positive when it delivers: '
            '"J_sc" = J, operation at, at 0; "V_oc" = J, operation falls_to, level 0; "P_max" = V*J, operation max; all '
            'with source "sweep"; then "FF" = "P_max/(J_sc*V_oc)" with operation expression.',
            'Peak fields at sharp edges: the maximum there grows with every finer mesh. {"name": "E_hot", '
            '"expression": "em_e_abs", "selection": ["oxide"], "operation": "exceeded_level", "exceeded_size": '
            '"(10*nm)**2"} is the field that 100 nm^2 of the oxide exceed at most, which settles with the mesh.',
            'A derived value that fails for any reason, including running out of GPU memory, becomes NaN plus a '
            'warning (summary.json warnings); the run itself is not failed by it.',
            f"DerivedValueSpec.source 'physics.feature' reduces a 1D result ({', '.join(DERIVED_RESULT_KINDS)}) "
            'instead of fields. Its sample names (they shadow parameters): every numeric scalar and every numeric '
            'array with one entry per sample of the result dict by key (timeseries t, values; flux_spectrum '
            'wavelength, frequency, power, power_per_cw (FDTD only); xy x and extras such as wavelength, n_eff), '
            'plus the xy series by name and the numeric table columns by name (one sample per row, abscissa row = '
            '0, 1, ...). xy series and table column names are known only at run time: a missing one gives NaN plus '
            'a warning. far_field: the pattern at one wavelength (DerivedValueSpec.wavelength): angle [rad], power, '
            'power_norm (power over its peak), power_per_cw (when the result has it), and that wavelength and '
            'frequency as numbers.',
            'Far-field examples: beam direction {"name": "theta_peak", "source": "em.ff", "expression": "power", '
            '"operation": "argmax"}, beam width {"name": "theta_fwhm", "source": "em.ff", "expression": "power", '
            '"operation": "fwhm"}, value at an angle {"name": "p_up", "source": "em.ff", "expression": "power_norm", '
            '"operation": "at", "at": "pi/2"}; a line width {"name": "Q_line", "source": "em.trans", "expression": '
            '"power", "operation": "lorentz_fit", "fit": "q", "window": ["1545*nm", "1555*nm"]}.',
            'A sample name may equal an expression function name (e.g. the xy series abs of an FDFD probe): written '
            'without "(" it is the sample ("abs**2"), with "(" the function ("abs(phase)"); one expression may not '
            'use the same name both ways. Analytic curve series match series names as plain text, so any name '
            'works there.',
            'Example: {"name": "T_1550", "source": "em.trans", "expression": "power", "operation": "at", "at": '
            '"1550*nm", "reference": "T_film"}.',
        ],
        'App layout': list(LAYOUT_HELP),
        'Analytic curves': [
            'ModelSpec.analytic_curves never change the run: they are drawn over the results and compared with them '
            '(summary.json curve_error; with a tolerance, a run that misses it warns). The GUI '
            'evaluates them with numpy on its own thread over the '
            'parameters of the last built session (a sweep: its last value) on 501 points spanning the sampled '
            'range (timeseries: the own sample times when there are 501 to 20000, else 501 or 20000 points, so a '
            'ring-down does not alias; fft: the FFT frequency bins; sweep: 201 points over the swept values) and '
            'draws them dashed in the colour of the simulated curve they belong to; a failing curve is reported in '
            'the Results panel message line.',
            'Sweep tab: each numeric column of a per-value table result is offered as bands vs the swept parameter '
            "('<column>_<k>', by band number or sorted per value as Results.sweep_xy); the per-value result overlays "
            'also draw the curves targeting that result, evaluated at each swept value. Curves & tables: a table '
            'result is also plotted versus a chosen numeric column (x_column of its curves). Headless figures '
            '(figures=True) draw '
            "feature curves except series 'ratio' and 'fft' (no FFT figure; a flux spectrum only series '' and "
            "'power', its one panel), a table's curves into "
            'figures/<key>_vs_<x_column or row>.png and line curves into figures/curve_<name>.png.',
            'Examples: {"name": "T_fp", "target": "em.trans", "expression": "1 / (1 + F*sin(2*pi*n_f*d_f/'
            'wavelength)**2)", "series": "ratio"}; {"name": "T_line", "target": "line", "expression": "T0 + '
            'q*s*(L - s)/(2*k_s)", "line": [0, "H/2", "L", "H/2"], "field": "heat.T"}; {"name": "R_sweep", '
            '"target": "sweep", "expression": "R0*(1 + alpha*w)", "series": "R"}; {"name": "ring", "target": '
            '"em.probe", "expression": "A*exp(-pi*f0*t/Q)*cos(2*pi*f0*t)"}; {"name": "ring_fft", "target": '
            '"em.probe", "expression": "A/(2*sqrt((2*pi*(frequency - f0))**2 + (pi*f0/Q)**2))", "series": "fft"}; '
            '{"name": "band_2", "target": "sweep", "expression": "c0*k_b/(2*pi*n_eff)", "series": "frequency_2"}; '
            '{"name": "Q_fit", "target": "em.res", "expression": "Q0", "x_column": "frequency", "series": "Q"}; '
            '{"name": "mode_2", "target": "line", "expression": "A*sin(2*pi*s/L)", "line": [0, "H/2", "L", "H/2"], '
            '"field": "em.ez", "snapshot": "resonance 2"}; {"name": "T_top", "target": "line", "expression": "T0", '
            '"line": [0, 0, "L", 0], "field": "heat.T", "plane": "h_top"}.',
        ],
        'Derived curves': [
            'ModelSpec.derived_curves are evaluated with numpy after the run (GUI: on its own thread, re-evaluated '
            'when edited, no rerun) over the final feature results and the parameters of the last built session (a '
            'sweep: its last value). A failing curve (missing result or sample, other abscissa, expression error) '
            'is left out of its plot and reported: GUI message line, summary.json derived_curves {name: {plot, '
            'error}}.',
            'Example (heterodyne signal over shot noise, P_LO cancels: eta S / (h nu), S scaled from 1 V/m to a '
            'beam power): {"name": "snr_trn", "inputs": {"S": "heat.top_x:psd"}, "expression": '
            '"eta*S*E0sq/(h_const*c_const/lambda0)", "plot": "snr", "label": "TRN", "unit": "1", "log_x": true, '
            '"log_y": true} with E0sq a parameter.',
            'Calculus example (a capacitance dQ/dV from an xy result whose x is a voltage and whose series Q is a '
            'charge, against a constant): {"name": "C_V", "inputs": {"Q": "<physics>.<feature>:Q"}, "expression": '
            '"gradient(Q)", "unit": "F/m", "reference": "eps_ox*eps0_const/t_ox", "tolerance": 0.05}; a derived '
            'value with source "C_V" (expression "C_V") then reduces or fits the curve like a 1D result.',
        ],
        'Validation issues': [
            f"Levels: {', '.join(ISSUE_LEVELS)}; errors block build and run. A build error becomes one issue at the "
            'node path of the failing build step.',
            'Node paths: ["parameters"] (each message names the parameter), ["geometry", name] (the domain size at '
            '["geometry"]), ["selection", name], ["material", name], ["physics", name], ["feature", physics, '
            'feature], ["coupling", name], ["mesh"], ["study"], ["derived", name], ["curve", name], ["model"] '
            '(invalid file content '
            'and failures not tied to one node).',
            f'Reports add node, the label of the path: {label_examples}.',
        ],
    }


def _expressions_section(physics_types):
    return {
        'about': 'Numeric values are numbers or expression strings, evaluated by a safe evaluator. Which names an '
                 'expression may use depends on where it sits (Names available where).',
        'syntax': list(_EXPRESSION_SYNTAX),
        'functions': [{'name': name, 'min_args': FUNCTION_ARITY[name][0], 'max_args': FUNCTION_ARITY[name][1],
                       'description': FUNCTION_DESCRIPTIONS[name]} for name in sorted(FUNCTION_ARITY)],
        'constants': [{'name': name, 'value': _plain(value), 'description': CONSTANT_DESCRIPTIONS[name]}
                      for name, value in BUILTIN_CONSTANTS.items()],
        'reserved_names': sorted(RESERVED_NAMES),
        'coordinate_names': sorted(COORDINATE_NAMES),
        'availability': list(_NAME_AVAILABILITY),
        'text_parameters': list(_TEXT_PARAMETERS),
        'physics_fields': {physics_type.name: {'state': [info.name for info in physics_type.state_fields],
                                               'output': [info.name for info in physics_type.output_fields]}
                           for physics_type in physics_types},
    }


def _geometry_section():
    entity_kinds = {}
    for kind in GEOMETRY_KINDS.values():
        entity_kinds.setdefault(kind.entity_kind, []).append(kind.name)
    kind_listing = '; '.join(f"{entity_kind}: {', '.join(names)}" for entity_kind, names in entity_kinds.items())
    return {
        'about': 'ModelSpec.geometry objects are named shapes in m (Params: GeometrySpec.params); selections, '
                 'materials, features and mesh refinements refer to them by name.',
        'notes': [f'Geometry kinds by entity kind: {kind_listing}.', *_GEOMETRY_NOTES],
        'kinds': {name: {'name': kind.name, 'label': kind.label, 'entity_kind': kind.entity_kind,
                         'composite': kind.composite, 'description': kind.description,
                         'params': [_param_entry(param) for param in kind.params]}
                  for name, kind in GEOMETRY_KINDS.items()},
    }


def _materials_section(registry):
    from ..physics.em.definition import DISPERSION_POLE_PARAMS   # lazy: physics.em imports open_sol.materials
    vocabulary = {}   # each type's own properties and the arrays they write there (eps_r differs between EM types)
    for physics_type in _sorted_by_name(registry.physics_types()):
        if physics_type.material_properties:
            vocabulary[physics_type.name] = {param.name: list(param.expands_to)
                                             for param in physics_type.material_properties}
    return {
        'about': 'Materials assign properties to domain entities: a library material, explicit properties of the '
                 'present physics types and EM dispersion poles.',
        'notes': list(_MATERIAL_NOTES),
        'library': {name: {'name': name, 'description': MATERIAL_LIBRARY[name].description,
                           'properties': _plain(MATERIAL_LIBRARY[name].model_properties()),
                           'tables': {kind: _library_table_entry(table)
                                      for kind, table in (MATERIAL_LIBRARY[name].tables or {}).items()},
                           'nonlinear': _nonlinear_entry(MATERIAL_LIBRARY[name].nonlinear),
                           'strength': _strength_entry(MATERIAL_LIBRARY[name].strength),
                           'dispersion': _plain(MATERIAL_LIBRARY[name].dispersion_models()),
                           'variant_of': MATERIAL_LIBRARY[name].variant_of,   # '' and '' for no variant
                           'variant': MATERIAL_LIBRARY[name].variant}
                    for name in library_order()},
        'property_vocabulary': vocabulary,
        'dispersion_models': {model: [_param_entry(param) for param in params]
                              for model, params in DISPERSION_POLE_PARAMS.items()},
    }


def _nonlinear_entry(data):
    """describe() entry of a library NonlinearData: {'chi2' | 'chi3' | 'raman': fields}, {} without data."""
    if data is None:
        return {}
    entry = {order: _plain(vars(part)) for order, part in (('chi2', data.chi2), ('chi3', data.chi3))
             if part is not None}
    if data.raman is not None:   # one of two forms: the other's fields are None
        entry['raman'] = {name: _plain(value) for name, value in vars(data.raman).items() if value is not None}
    return entry


def _strength_entry(data):
    """describe() entry of a library StrengthData: its set fields, {} without data."""
    return {} if data is None else {name: _plain(value) for name, value in vars(data).items() if value is not None}


def _library_table_entry(table):
    """describe() entry of a library MaterialTable: axes, rules, row count and source (the rows are the property)."""
    return {'x': [table.x_name, table.x_unit], 'y': [table.y_name, table.y_unit], 'rows': len(table.x),
            'interpolation': table.interpolation, 'extrapolation': table.extrapolation, 'reference': table.reference}


def _mesh_section(physics_types):
    uniform_features = [f'{physics_type.name}.{feature.name}' for physics_type in physics_types
                        for feature in physics_type.features if feature.requires_uniform_mesh]
    on_triangles, on_tetrahedra = ([physics_type.name for physics_type in physics_types if kind in physics_type.grids]
                                   for kind in (TRIANGLE_MESH, TETRAHEDRON_MESH))
    notes = [   # (the mesh kinds a note is about, its text)
        (MESH_KINDS,
         'Per-physics meshes: every mesh spans the same domain; its padding (PML, mirror ghosts) and auto sizes '
         'come from the physics on it only. One mesh is required for all EM physics, physics joined by a coupling '
         'whose type does not transfer across meshes, a feature naming another physics, and every physics of a '
         'thermal_noise, optomechanics, quantum_noise or nonlinear_frequency_domain study (validation errors), '
         'except a physics a feature reads by point location (optomechanical_coupling naming em_fdfd_3d: the '
         'optics may run on a tensor grid beside the solid\'s tetrahedra).'
         ' Cross-mesh '
         'couplings interpolate fields (linear between cell centres, edge-extended into padding) and move '
         'densities conservatively (window totals kept); a state-dependent material property reads fields of '
         'another mesh interpolated. A mesh no physics uses is a warning and is not built. Fields and feature '
         "results live on their physics' own mesh (FieldData / saved fields name it); a derived value is "
         'evaluated on the mesh of the first physics (model order) its expression names, the other fields '
         'interpolated onto it (validate lists them as info).'),
        ((TRIANGLE_MESH,),
         'Mesh kind triangles (2D Cartesian models): free triangles following curved boundaries, for the types '
         f"that declare them ({', '.join(on_triangles) or 'none registered'}; some only in one study, validation "
         'names the limits). dx = maximum element size, max_ratio = growth rate (null: 1.3), refinements = '
         'maximum sizes in / along / at their objects, h_min (null: dx / 100, lower with a '
         'finer refinement or size point), curvature_factor along circle '
         'and ellipse edges; auto: the wavelength rule with points_per_wavelength (null: 5), else the '
         'physics-controlled rule; the absorbing ring has pml_layers structured layers (null: as many '
         'as it needs).'),
        ((TETRAHEDRON_MESH,),
         'Mesh kind tetrahedra (3D Cartesian models): for '
         f"{', '.join(on_tetrahedra) or 'none registered'} (em_fdfd_3d: its eigenfrequency study, Nedelec edge "
         'elements by the discretization setting). Sizes as triangles with mesher gmsh, as a tensor mesh with '
         'builtin; see mesher and sweep_axis. The PML is a '
         'shell of pml_cells x dx outside every cpml face meshed like the window. Fields are sampled on a uniform '
         'lattice over the window (cut planes, volumes), line curves at their own points; derived values of fields '
         'reduce degree-4 '
         'quadrature points of the window (or selected) elements and their mirror images (not yet: interface '
         'selections, fields of physics on other meshes).'),
        ((TENSOR_MESH,),
         'No physics boundary configuration -> no PML. EM CPML cells (pml_cells per cpml face; dx wide on a '
         'uniform grid, on a graded one growing by max_ratio from the window edge cell up to the base size, never '
         'below the edge cell) are added outside the domain, so the physical domain keeps its size and the grid '
         'grows.'),
        (MESH_KINDS,
         'Several physics may define the boundary configuration when they agree (equal face types, CPML and Bloch '
         'settings), else a validation error.'),
        ((TENSOR_MESH,),
         'E_z and H_z pec / pmc walls are half a cell apart (E_z pec at the outermost cell centre, H_z pec on its '
         'inner face); symmetric / antisymmetric mirror planes coincide.'),
        ((TENSOR_MESH,),
         'A uniform mesh has ceil(size / dx) cells per axis, so the meshed window (Domain.physical_extent) can be '
         'one cell larger than size_x / size_y.'),
        ((TENSOR_MESH,),
         'nonuniform and auto fall back to a uniform grid when no refinement is finer than the base size, or at '
         'the finest target when an enabled feature requires a uniform mesh '
         f"({', '.join(uniform_features) or 'none registered'}); the note in check.json mesh says why."),
        ((TENSOR_MESH,),
         'Refinements apply in nonuniform and auto modes only: each refines the columns and rows spanned by its '
         'object plus margin to its dx; rectangle edges inside the domain become cell edges (no staircase), so a '
         'gap between two such edges narrower than dx (but >= 0.25 dx) gets cells of its width, which can set the '
         'time step; auto mode adds one refinement per material object by its refractive index. MeshSpec.axes '
         'adds a per-axis max_ratio, coordinate bands and custom edges or uniform / geometric / tanh segments '
         '(replacing that axis, PML padding as usual); outer_dx grows the cells beyond the refined core. The '
         'RefinementSpec and MeshAxisSpec fields are listed under spec.'),
        ((TENSOR_MESH,),
         'Time step with EM: dt = courant_factor * dx / (c * sqrt(2)) on a uniform mesh (3D: c * sqrt(3); graded: '
         'the limit of the finest cells); the merged courant factor is the smallest declared (default 0.99). '
         'check.json study shows dt_estimate and n_steps.'),
    ]
    return {
        'about': 'ModelSpec.meshes sets the cell sizes, one MeshSpec per mesh; each physics runs on one '
                 '(PhysicsSpec.mesh, "" = the first). check.json reports the resulting grids (cells, dx range, dt, '
                 'PML cells) before any GPU work.',
        'notes': [text for _, text in notes],
        'limits': {'max_cells': MAX_MESH_CELLS, 'max_cells_per_axis': MAX_AXIS_CELLS},
        'params': [_param_entry(param) for param in MESH_PARAMS],
        'kinds': {kind: {'kind': kind, 'label': label,
                         'physics_types': [physics_type.name for physics_type in physics_types
                                           if kind in physics_type.grids],
                         'null_defaults': dict(MESH_KIND_DEFAULTS[kind]),
                         'notes': [text for kinds, text in notes if kind in kinds],
                         'params': [_param_entry(param) for param in _mesh_params_of(kind)],
                         'fields': [_spec_field_entry(MeshSpec, spec_field) for spec_field in fields(MeshSpec)
                                    if _mesh_param(MeshSpec, spec_field.name) is None
                                    and kind in _MESH_FIELD_KINDS.get(spec_field.name, MESH_KINDS)]}
                  for kind, label in _mesh_param(MeshSpec, 'kind').choice_labels},
    }


def _mesh_params_of(kind):
    """The MESH_PARAMS a mesh of this kind uses: those whose visible_if can hold on it, without the ones that
    _MESH_FIELD_KINDS gives to others."""
    params = {param.name: param for param in MESH_PARAMS}

    def applies(param):
        return not param.visible_if or any(kind in accepted if controller == 'kind' else applies(params[controller])
                                           for controller, accepted in param.visible_if)

    return [param for param in MESH_PARAMS if applies(param) and kind in _MESH_FIELD_KINDS.get(param.name, MESH_KINDS)]


def _solvers_section(registry, physics_types):
    from ..solvers import arpack_shift_invert, host_direct, sparse_direct   # numpy only at module level
    return {
        'about': 'A physics hands its numerical jobs (roles) to solvers: ModelSpec.solvers holds solver nodes '
                 '(SolverSpec: name, type, settings), PhysicsSpec.solvers {role: node name} assigns them; a role left '
                 "out is Automatic (the role's default type at its default settings, precision per "
                 'SolverDefaultsSpec.precision). check.json solvers shows what every role resolves to, summary.json '
                 'solvers what ran (type, node, backend, precision, settings, counters): Automatic depends on the '
                 'machine, so that record is the reference for comparing runs. describe <physics type>.solvers shows '
                 'the '
                 'roles of one type: what Automatic picks and what it takes.',
        'notes': [
            'Roles: ' + '; '.join(f'{role} ({text})' for role, text in SOLVER_ROLES.items()) + '. A role is used only '
            'in the studies listed for it (else all); an assignment in another study is a warning and ignored.',
            'Validation: an unknown node or role is an error at the physics; a node of the wrong role, operator '
            'class, backend, grid kind or precision (solver_misfit) is an error naming the fitting choices; an '
            'unused node is a warning; node settings are checked like physics settings.',
            'Feature precisions: a feature listing "stepper precisions ... only" (e.g. resonance_monitor, the '
            'em_fdtd_3d plane wave and mode ports) needs the stepper role of its physics to resolve to one of them '
            '(else a validation error at the enabled feature, e.g. with half_storage).',
            'Solver knobs are never physics settings: e.g. the CG precision / tolerance / max_iterations of heat, '
            'electric_currents, electrostatics, magnetostatics, solid_mechanics and solid_mechanics_3d are the '
            'settings of a pcg node assigned as their linear solver ({"name": "cg", "type": "pcg", "settings": '
            '{"tolerance": 1e-12}} in solvers, {"linear": "cg"} in the physics solvers).',
            'One node may serve several physics; the build creates one runtime per (physics, role).',
            'Opt-in: line_block fills the linear role of em_fdfd_ez / em_fdfd_hz only (shifted role: heat thermal '
            'noise, em_fdfd_bor, em_modes); as the linear solver of any other physics it is a misfit.',
            "sparse_direct back_end / arpack_shift_invert factorization auto: a role's auto_back_end_by_grid (its "
            'line under Roles by physics type) applies on the gpu backend when nvmath-python is installed, for '
            'Automatic and for nodes leaving it auto; else auto is host SuperLU, or on the cpu backend with '
            f'pydiso PARDISO, else with python-mumps MUMPS: for linear solves {sparse_direct.auto_limits_text()}, for '
            f'eigen searches {arpack_shift_invert.auto_limits_text()}.'
            # of this installation: Ubuntu links MUMPS to the reference BLAS until OpenBLAS is there
            + (f' {host_direct.slow_blas_text()}.' if host_direct.slow_blas_text() else ''),
            'sparse_direct back_end / arpack_shift_invert factorization '
            f"{', '.join(host_direct.HOST_DIRECT_BACK_ENDS)}: the optional multicore host solvers MUMPS "
            '(python-mumps) and Intel MKL PARDISO (pydiso, x86-64 only) on both backends, opt-in (only roles whose '
            'line under Roles by physics type lists them, else a misfit; auto takes their double precision '
            'ones, as above; without the package a validation error). '
            'SuperLU\'s size limits do not apply to them: each factor checks its own estimate '
            f'against {round(100 * host_direct.HOST_FRACTION)} % of the available RAM, a refusal of a chosen '
            "one raises (no fallback; memory_check 'warning': it warns and goes on).",
        ],
        'types': {solver_type.name: {
            'name': solver_type.name, 'label': solver_type.label, 'description': solver_type.description,
            'roles': list(solver_type.roles), 'operators': list(solver_type.operators),
            'backends': list(solver_type.backends), 'precisions': list(solver_type.precisions),
            'grids': list(solver_type.grids), 'params': [_param_entry(param) for param in solver_type.params]}
            for solver_type in _sorted_by_name(registry.solver_types())},
        'physics_roles': {physics_type.name: {role: {
            'operator': solver_role.operator, 'automatic': solver_role.default_type,
            'automatic_settings': _plain(solver_role.default_settings), 'studies': list(solver_role.studies),
            'automatic_by_backend': {backend: {'type': type_name, 'settings': _plain(settings)}
                                     for backend, (type_name, settings) in solver_role.backend_defaults.items()},
            'automatic_by_grid': {grid: {'type': type_name, 'settings': _plain(settings)}
                                  for grid, (type_name, settings) in solver_role.grid_defaults.items()},
            'automatic_by_study': {f"{study} study, {grid} mesh{backends}": {'type': type_name,
                                                                              'settings': _plain(settings)}
                                   for backends in [''.join(f', {name} backend'
                                                            for name in solver_role.study_default_backends)]
                                   for (study, grid), (type_name, settings) in solver_role.study_defaults.items()},
            'auto_back_end_by_grid': dict(solver_role.auto_back_ends),
            'precisions': list(solver_role.precisions),
            'setting_choices': {name: list(values) for name, values in solver_role.setting_choices.items()},
            'solver_types': role_solver_types(registry, physics_type, role)}
            for role, solver_role in physics_type.solver_roles.items()}
            for physics_type in physics_types if physics_type.solver_roles},
    }


def _physics_entry(physics_type, shared_features):
    primary = primary_field_info(physics_type.output_fields)
    shared_names = [feature.name for feature in shared_features]
    return {
        'name': physics_type.name, 'label': physics_type.label, 'description': physics_type.description,
        'default_instance_name': physics_type.default_instance_name,
        'supported_studies': list(physics_type.supported_studies),
        'solved_once_studies': list(physics_type.solved_once_studies),
        'default_study': _plain(physics_type.default_study),
        'backends': list(physics_type.backends),
        'grids': list(physics_type.grids),
        'indicator_fields': list(physics_type.indicator_fields) or ([primary.name] if primary is not None else []),
        'uses_dispersion': physics_type.uses_dispersion,
        'settings': [_param_entry(param) for param in physics_type.settings],
        'material_properties': [_param_entry(param) for param in physics_type.material_properties],
        'state_fields': [_field_entry(info) for info in physics_type.state_fields],
        'output_fields': [_field_entry(info) for info in physics_type.output_fields],
        'primary_field': None if primary is None else primary.name,
        'scalar_outputs': physics_type.scalar_outputs_help or None,
        'source_slots': [{'name': slot, 'unit': unit, 'meaning': meaning}
                         for slot, (unit, meaning) in physics_type.source_slots.items()],
        'features': {**{feature.name: _feature_entry(feature) for feature in physics_type.features
                        if feature.name not in shared_names},
                     **{result.name: {**_feature_entry(result), 'automatic': True}
                        for result in physics_type.automatic_results}},
    }


def _field_entry(info):
    return {'name': info.name, 'label': info.label, 'unit': info.unit,
            'requires_study': ' / '.join(info.required_studies)}


def _feature_entry(feature):
    return {
        'name': feature.name, 'label': feature.label, 'category': feature.category,
        'selection_kind': feature.selection_kind, 'object_kinds': list(feature.object_kinds),
        'min_entities': feature.min_entities, 'max_entities': feature.max_entities,
        'allow_outer_faces': feature.allow_outer_faces, 'allow_interior': feature.allow_interior,
        'surface_kinds': list(feature.surface_kinds),
        'requires_uniform_mesh': feature.requires_uniform_mesh, 'result_kind': feature.result_kind,
        'precisions': list(restricted_feature_precisions(feature)) or None,   # None = every stepper precision
        'grids': list(feature.grids),
        'description': feature.description, 'params': [_param_entry(param) for param in feature.params],
    }


def _coupling_entry(coupling_type):
    return {'name': coupling_type.name, 'label': coupling_type.label,
            'source_type': _plain(coupling_type.source_type), 'target_type': _plain(coupling_type.target_type),
            'mesh_transfer': coupling_type.mesh_transfer, 'value_kind': coupling_type.value_kind,
            'description': coupling_type.description,
            'params': [_param_entry(param) for param in coupling_type.params]}


def _study_entry(study_type):
    return {'name': study_type.name, 'label': study_type.label, 'description': study_type.description,
            'requires_time_stepping': study_type.requires_time_stepping,
            'background_study': study_type.background_study,
            'solution_feedback': study_type.solution_feedback,
            'coupled_points': study_type.coupled_points,
            'supports_adaptation': study_type.supports_adaptation,
            'params': [_param_entry(param) for param in study_type.params]}


def _results_section(registry, physics_types, shared_features, with_selftests=True):
    producers = {kind: [f'<any physics>.{feature.name}' for feature in shared_features if feature.result_kind == kind]
                 for kind in RESULT_KINDS}
    shared_names = [feature.name for feature in shared_features]
    for physics_type in physics_types:
        for feature in physics_type.features:
            if feature.result_kind in producers and feature.name not in shared_names:
                producers[feature.result_kind].append(f'{physics_type.name}.{feature.name}')
        for feature in physics_type.automatic_results:
            producers[feature.result_kind].append(f"{physics_type.name}.{feature.name} ("
                                                  f"{'by itself' if feature.listed else 'always'}, no feature needed)")
    return {
        'about': 'The user runs the commands; every command writes report files, which agents read instead of '
                 'terminal output: check.json, summary.json, log.txt and figures/*.png. summary.json has the rows of '
                 "tables but only min / max of curves and fields; the arrays: open_sol.Results.load(DIR).result("
                 "'<physics>.<feature>') (Results.field for fields), or results.npz (its names: "
                 'describe results.results_npz).',

        'notes': {heading: list(lines) for heading, lines in _RESULTS_NOTES},
        'result_kinds': {kind: {'produced_by': producers[kind],
                                'keys': [{'key': key, 'meaning': meaning} for key, meaning in RESULT_KIND_DOCS[kind]]}
                         for kind in RESULT_KINDS},
        'selftests': [{'name': case.name, 'label': case.label, 'description': case.description,
                       'max_wall_time': _plain(case.max_wall_time), 'heavy': case.heavy,
                       'variants': [{'name': variant.name, 'backend': variant.backend, 'precision': variant.precision,
                                     'roles': list(variant.roles), 'runs': list(variant.runs),
                                     'tolerance': _plain(variant.tolerance)}
                                    for variant in case.variants]}
                      for case in (_sorted_by_name(registry.selftests()) if with_selftests else [])],
    }


def _param_entry(param):
    """Param -> dict of its documented attributes (values JSON-able); the soft range only where one is declared."""
    soft = ({'soft_min': _plain(param.soft_min), 'soft_max': _plain(param.soft_max),
             'soft_consequence': param.soft_consequence} if param.has_soft_range else {})
    return {'name': param.name, 'kind': param.kind, 'label': param.label, 'unit': param.unit,
            'default': _plain(param.default), 'min': _plain(param.min), 'max': _plain(param.max),
            'min_exclusive': param.min_exclusive, 'choices': _plain(param.choices), 'optional': param.optional,
            'help': param.help, 'field_dependent': param.field_dependent, 'state_dependent': param.state_dependent,
            'time_dependent': param.time_dependent,
            'visible_if': [[controller, _plain(accepted)] for controller, accepted in param.visible_if],
            'expands_to': [str(name) for name in param.expands_to], 'ref_kind': param.ref_kind,
            'columns': [[name, unit] for name, unit in param.columns], 'increasing': param.increasing,
            'space_units': [[space, unit] for space, unit in param.space_units], **soft,
            **({'parameter_text': param.parameter_text} if param.parameter_text else {})}


def _plain(value):
    """JSON-able copy of a documented value: tuples -> lists, numbers -> int / float, non-finite floats -> 'nan',
    'inf', '-inf' (as in the report files); TypeError for anything else."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        if math.isfinite(number):
            return number
        return 'nan' if math.isnan(number) else ('inf' if number > 0 else '-inf')
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    raise TypeError(f'describe: a value of type {type(value).__name__} cannot be documented')


def _sorted_by_name(items):
    return sorted(items, key=lambda item: item.name)


# ---- markdown ----
def _markdown(blocks):
    """Blocks of lines separated by one blank line; every line ends with a newline, the text with exactly one."""
    lines = []
    for block in blocks:
        if not block:
            continue
        if lines:
            lines.append('')
        lines.extend(block)
    return '\n'.join(lines) + '\n'


def _shared_texts(reference):
    """{text: key} of the physics / coupling / study texts (descriptions, param help of each _param_groups entry) of
    >= _SHARED_TEXT_MIN_CHARS chars occurring >= 2 times; key = first owner path in file order, made unique."""
    owners = {}   # text -> owner paths in file order

    def add(path, text):
        if text and len(text) >= _SHARED_TEXT_MIN_CHARS:
            owners.setdefault(text, []).append(path)

    def add_params(owner, params, material=False):
        for group in _param_groups(params, material):
            add(f"{owner}.{group[0]['name']}", group[0]['help'])

    for name, entry in reference['physics_types'].items():
        add(name, entry['description'])
        add_params(name, entry['settings'])
        add_params(name, entry['material_properties'], material=True)
        for feature in entry['features'].values():
            feature_path = f"{name}.{feature['name']}"
            add(feature_path, feature['description'])
            add_params(feature_path, feature['params'])
    for section in ('coupling_types', 'study_types'):
        for name, entry in reference[section].items():
            add(name, entry['description'])
            add_params(name, entry['params'])
    shared, used_keys = {}, set()
    for text, paths in owners.items():
        if len(paths) < 2:
            continue
        key, suffix = paths[0], 2
        while key in used_keys:   # e.g. a setting named like a feature of the same physics
            key, suffix = f'{paths[0]}#{suffix}', suffix + 1
        used_keys.add(key)
        shared[text] = key
    return shared


def _source_line(source):
    return (f'{_MADE_FROM} {__version__}{source}. As a file ({REFERENCE_FILE}) it is a local copy, out of '
            'date once the package changes: python -m open_sol describe is always current, '
            f'{REGENERATE_COMMAND} writes the copy again.')


def _reference_file_text(reference, registry, source=''):
    """REFERENCE_FILE text: header, Contents, Shared help texts and the body."""
    shared = _shared_texts(reference)
    body = _view_blocks(reference, shared)
    header = _header_blocks(_topic_groups(registry), source)
    return _markdown(header + _contents_blocks(header, body, bool(shared)) + body)


def _header_blocks(topic_groups, source=''):
    rules = ', '.join(text for text, names in topic_groups if names)
    return [
        ['# open_sol API reference'],
        [_source_line(source)],
        ['Generated by describe() from the registry, the model spec, the expression vocabulary and the material '
         'library.'],
        ['Workflow: copy the closest example, a model JSON file of examples/<physics area>/ beside the package (python '
         '-m open_sol describe examples WORDS finds it, describe examples lists some to start from, examples/README.md '
         'all of them; many have an analytic reference) to model.json, edit it, run python -m open_sol check '
         'model.json (check.json), then python -m open_sol run '
         'model.json --figures (summary.json, log.txt, figures/) or --html (a self-contained interactive web page '
         'of the whole run: description, warnings, fields of every sweep value, curves, values and limits); '
         '--set NAME=EXPR changes a parameter for one check / run. Units are SI unless a unit says otherwise; '
         'every wavelength is a vacuum wavelength.'],
        [f'Topics (describe(topic) or python -m open_sol describe <topic>): {rules}. Any other '
         'name or words are looked up: describe flux_monitor, describe heat.convection.h, describe vortex trap light; '
         f'--brief gives a short view, which the command also prints of a text over {SHORT_VIEW_CHARS // 1000} kB '
         '(--full: the whole text).'],
    ]


def _contents_blocks(header, body, has_shared_texts):
    """'## Contents': file line range of every '## ' section of header + contents + body (and of the '### '
    subsections of sections over _CONTENTS_SPLIT_LINES lines), for offset / limit reads of REFERENCE_FILE."""
    shared_rule = (' "Help: shared `<key>`" (a line, or the end of a param line) stands for the text under "#### '
                   '`<key>`" in Shared help texts (Grep it); every occurrence of a repeated long text points there.'
                   if has_shared_texts else '')
    body_lines = _markdown(body).split('\n')[:-1]
    headings = [(index, line.split(' ', 1)[0], line.lstrip('#').strip()) for index, line in enumerate(body_lines)
                if line.startswith(('## ', '### '))]
    entries, section_is_long = [], False
    for position, (start, level, title) in enumerate(headings):
        end = next((later for later, later_level, _ in headings[position + 1:] if len(later_level) <= len(level)),
                   len(body_lines) + 1) - 2   # last line before the blank line that precedes the next heading
        if level == '##':
            section_is_long = end - start + 1 > _CONTENTS_SPLIT_LINES
            entries.append(('', start, end, title))
        elif section_is_long:
            entries.append(('  ', start, end, title))

    def contents(line_offset):
        return [['## Contents'],
                [f"Line ranges in {REFERENCE_FILE} (Read with offset / limit; Grep '^## ' lists the same headings). "
                 f'Sections over {_CONTENTS_SPLIT_LINES} lines also list their subsections.{shared_rule}'],
                [f'{indent}- lines {start + line_offset}-{end + line_offset}: {title}'
                 for indent, start, end, title in entries]]

    # body line k (0-based) sits at 1-based line n + 2 + k after the n prefix lines and one blank line
    prefix_line_count = len(_markdown(header + contents(0)).split('\n')) - 1
    return contents(prefix_line_count + 2)


def _view_blocks(view, shared=None, legend=False):
    """Markdown blocks of a reference view (the whole reference or one topic), sections in topic order; shared
    ({text: key}, full reference only) prints those texts once in '## Shared help texts' before the physics;
    legend (topic views) starts a view with param lines with _LEGEND_LINE (the full reference has the legend in the spec
    notes)."""
    shared = shared or {}
    blocks = []
    if legend and any(key in view for key in _PARAM_SECTIONS):
        blocks.append([_LEGEND_LINE + (' Material properties may use x, y and fields unless marked.' if any(
            'material_properties' in entry for entry in view.get('physics_types', {}).values()) else '')])
    for key, render in (('goals', goals_blocks), ('spec', _spec_blocks), ('expressions', _expressions_blocks),
                        ('geometry', _geometry_blocks), ('materials', _materials_blocks), ('mesh', _mesh_blocks),
                        ('solvers', _solvers_blocks)):
        if key in view:
            blocks += render(view[key])
    if shared:
        blocks += [['## Shared help texts'],
                   ['Long texts (param help, feature and type descriptions) occurring more than once in the '
                    'physics, coupling and study sections below; key = the first owner: <physics>.<param>, '
                    '<physics>.<feature>, <physics>.<feature>.<param>, <coupling or study type>.<param> or a type '
                    'name.']]
        for text, key in shared.items():
            blocks += [[f'#### `{key}`'], _listed_text(text)]
    if 'shared_features' in view:
        blocks += [['## Features of every physics type'],
                   ['They read results of the run and nothing of the physics that holds them: add them to any one '
                    'physics of the model (FeatureSpec without a selection).']]
        for feature in view['shared_features'].values():
            blocks += _feature_blocks('<any physics>', feature, shared)
    for physics_name, entry in view.get('physics_types', {}).items():
        if 'name' in entry:
            blocks += _physics_blocks(entry, shared)
        else:   # feature topic: {'features': {feature name: entry}}
            for feature in entry['features'].values():
                blocks += _feature_blocks(physics_name, feature, shared)
    for entry in view.get('coupling_types', {}).values():
        blocks += _coupling_blocks(entry, shared)
    for entry in view.get('study_types', {}).values():
        blocks += _study_blocks(entry, shared)
    if CIRCUITS_TOPIC in view:
        blocks += circuits_blocks(view[CIRCUITS_TOPIC])
        for entry in view[CIRCUITS_TOPIC].get('components', {}).values() if not legend else ():
            blocks += component_blocks(entry, level='###')
    if 'results' in view:
        blocks += _results_blocks(view['results'])
    if _SELFTESTS_TOPIC in view:
        blocks += _selftests_blocks(view[_SELFTESTS_TOPIC])
    return blocks


def _spec_blocks(section):
    blocks = [['## Model spec'], [section['about']], ['### Spec dataclasses']]
    for entry in section['dataclasses']:
        blocks.append([f"#### `{entry['name']}` - {entry['where']}"])
        if entry['about']:
            blocks.append([entry['about']])
        blocks.append([line for field_entry in entry['fields'] for line in _spec_field_lines(field_entry)])
    blocks.append(['### Param kinds'])
    blocks.append([f'- `{kind}`: {text}' for kind, text in section['param_kinds'].items()])
    return blocks + _notes_blocks(section['notes'])


def _expressions_blocks(section):
    listed = {entry['name'] for entry in section['functions'] + section['constants']}
    blocks = [['## Expressions'], [section['about']], ['### Syntax'], _bullets(section['syntax']),
              ['### Functions'],
              [f"- {entry['description']}" for entry in section['functions']],
              ['### Constants'],
              [f"- `{entry['name']}` = {_value_text(entry['value'])}: {entry['description']}"
               for entry in section['constants']],
              ['### Reserved names'],
              [f"Not usable as parameter names: every function and constant above and "
               f"{', '.join(name for name in section['reserved_names'] if name not in listed) or 'nothing else'} "
               f"({', '.join(section['coordinate_names'])}: time and coordinates; value: the source field in coupling "
               'expressions).'],
              ['### Names available where'], _bullets(section['availability']),
              ['### Parameters in waveforms'], _bullets(section['text_parameters']),
              ['### Physics field names by physics type']]
    blocks.append([f"- `{name}`: {_field_names_text(names['state'], names['output'])}"
                   for name, names in section['physics_fields'].items()] or ['none'])
    return blocks


def _field_names_text(state, output):
    """'state fields a, b; output fields: the state fields except b, plus c' (both lists when they share none)."""
    if not any(name in output for name in state):
        return f'state fields {_names_text(state)}; output fields {_names_text(output)}'
    missing = [name for name in state if name not in output]
    extra = [name for name in output if name not in state]
    return (f"state fields {_names_text(state)}; output fields: the state fields"
            + (f" except {', '.join(missing)}" if missing else '') + (f", plus {', '.join(extra)}" if extra else ''))


def _geometry_blocks(section):
    blocks = [['## Geometry'], [section['about']], _bullets(section['notes'])]
    for entry in section['kinds'].values():
        blocks += [[f"### Geometry kind `{entry['name']}` - {entry['label']}"], _paragraph(entry['description']),
                   [f"- Entity kind {entry['entity_kind']}{'; composite' if entry['composite'] else ''}"],
                   _params_block('Params:', entry['params'])]
    return blocks


def _materials_blocks(section):
    blocks = [['## Materials'], [section['about']], _bullets(section['notes']), ['### Library materials']]
    for entry in section['library'].values():
        dispersion = _value_text(entry['dispersion']) if entry['dispersion'] else 'none'
        blocks += [[f"#### Library material `{entry['name']}`"], _paragraph(entry['description']),
                   *([[f"- Variant of `{entry['variant_of']}`: {entry['variant']}"]] if entry['variant_of'] else []),
                   [f"- Properties: {_value_text(entry['properties'])}; dispersion poles: {dispersion}"]]
        blocks += [[f"- Table {kind}: {table['y'][0]} [{table['y'][1]}] of {table['x'][0]} [{table['x'][1]}], "
                    f"{table['rows']} rows, {table['interpolation']} interpolation, {table['extrapolation']} "
                    f"extrapolation; source: {table['reference']}" for kind, table in entry['tables'].items()]
                   ] if entry['tables'] else []
        blocks += [[f'- Nonlinear data {order} (on request): {_value_text(data)}'
                    for order, data in entry['nonlinear'].items()]] if entry['nonlinear'] else []
        blocks += [[f"- Strength data (on request): {_value_text(entry['strength'])}"]] if entry['strength'] else []
    blocks.append(['### Material property names by physics type (arrays written, when not the own name)'])
    blocks.append([f'- `{type_name}`: ' + ', '.join(
        name if arrays == [name] else f"{name} ({', '.join(arrays) or 'table, no array'})"
        for name, arrays in properties.items())
                   for type_name, properties in section['property_vocabulary'].items()] or ['none'])
    blocks.append(['### Dispersion pole models (MaterialSpec.dispersion items)'])
    for model, params in section['dispersion_models'].items():
        blocks += [[f'#### Pole model `{model}`'], _params_lines(params)]
    return blocks


def _mesh_blocks(section):
    if 'kind' in section:   # topic mesh.<kind>
        return [*_mesh_kind_head(section), _bullets(section['notes']), ['### Mesh settings (MeshSpec fields)'],
                _params_lines(section['params']), ['### Lists (MeshSpec fields)'],
                [line for entry in section['fields'] for line in _spec_field_lines(entry)]]
    limits = section['limits']
    limit_line = (f"Limits: {limits['max_cells']:,} cells and {limits['max_cells_per_axis']:,} cells per axis, PML "
                  'cells included; a larger mesh fails before any meshing.')
    return [['## Mesh'], [section['about']], _bullets(section['notes'] + [limit_line]),
            ['### Mesh settings (MeshSpec fields)'], _params_lines(section['params'])]


def _mesh_kind_head(section):
    defaults = ', '.join(f'{name} {value:g}' for name, value in section['null_defaults'].items())
    return [[f"## Mesh kind `{section['kind']}` - {section['label']}"],
            [f"The settings and notes that apply to it; all kinds: describe mesh. Null stands for {defaults}. Physics "
             f"types that run on it: {_names_text(section['physics_types'])}."]]


def _solvers_blocks(section):
    blocks = [['## Solvers'], [section['about']], _bullets(section['notes']), ['### Solver types']]
    for entry in section['types'].values():
        blocks += [[f"#### Solver type `{entry['name']}` - {entry['label']}"], _paragraph(entry['description']),
                   [f"- Roles {_names_text(entry['roles'])}; operators {_names_text(entry['operators'])}; backends "
                    f"{_names_text(entry['backends'])}; precisions {_names_text(entry['precisions'])}; grids "
                    f"{_names_text(entry['grids'])}"],
                   _params_block('Params (SolverSpec.settings):', entry['params'])]
    blocks.append(['### Roles by physics type (Automatic = the default type at its default settings; studies '
                   'listed only where the role is restricted to them)'])
    lines = []
    for physics_name, roles in section['physics_roles'].items():
        for role, entry in roles.items():
            studies = f", studies {_names_text(entry['studies'])}" if entry['studies'] else ''
            restricted = ''.join(f"; {name} {_names_text(values)} only"
                                 for name, values in entry['setting_choices'].items())
            by_study = ''.join(f"; Automatic `{choice['type']}` in a {key}"
                               for key, choice in entry['automatic_by_study'].items())
            by_grid = ', '.join(f'{grid} {_names_text([name])}'
                                for grid, name in entry['auto_back_end_by_grid'].items())
            by_grid = f'; auto on the gpu with nvmath-python: {by_grid}' if by_grid else ''
            lines.append(f"- `{physics_name}` {role}: operator {entry['operator']}, Automatic `{entry['automatic']}`"
                         f"{studies}, precisions {_names_text(entry['precisions'])}{restricted}{by_study}{by_grid}")
    blocks.append(lines or ['none'])
    return blocks


def _physics_blocks(entry, shared):
    """Physics type entry (the lead-ins of its fields, slots and outputs are explained once in the spec notes)."""
    name = entry['name']
    automatic = [key for key, feature in entry['features'].items() if feature.get('automatic')]
    own = [key for key in entry['features'] if key not in automatic]
    blocks = [[f"## Physics type `{name}` - {entry['label']}"], _text_lines(entry['description'], shared),
              [f"- Default instance name `{entry['default_instance_name']}`; studies "
               f"{_names_text(entry['supported_studies'])} (default {_value_text(entry['default_study'])})"
               + (f"; solved once at the start of {_names_text(entry['solved_once_studies'])}"
                  if entry['solved_once_studies'] else ''),
               f"- Backends {_names_text(entry['backends'])}; mesh kinds {_names_text(entry['grids'])}; refinement "
               f"indicator fields {_names_text(entry['indicator_fields'])}; dispersion poles "
               f"{'used' if entry['uses_dispersion'] else 'not used'}",
               f"- Features: {_names_text(own)}, and the features of every physics type"
               + (f"; results without a feature: {_names_text(automatic)}" if automatic else '')],
              ['### Settings (PhysicsSpec.settings)'], _params_lines(entry['settings'], shared),
              ['### Material properties (MaterialSpec.properties)'],
              _params_lines(entry['material_properties'], shared, material=True),
              ['### Fields'], _fields_lines(entry)]
    if entry['scalar_outputs']:
        blocks.append(_listed_text(f"Scalar outputs: {entry['scalar_outputs']}"))
    blocks += [['### Source slots'],
               [f"- `{slot['name']}` ({slot['unit']}): {slot['meaning']}" for slot in entry['source_slots']]
               or ['- none']]
    for feature in entry['features'].values():
        blocks += _feature_blocks(name, feature, shared)
    return blocks


def _feature_blocks(physics_name, entry, shared):
    facts = (['Comes by itself, never a feature of the model'] if entry.get('automatic') else
             [f"Category {entry['category']}", f'selection {_selection_text(entry)}'])
    if entry['requires_uniform_mesh']:
        facts.append('requires a uniform mesh (see mesh)')
    if entry['grids'] != [TENSOR_MESH]:
        facts.append(f"mesh kinds {_names_text(entry['grids'])}")
    if entry['precisions']:
        facts.append(f"stepper precisions {_names_text(entry['precisions'])} only (see solvers)")
    facts.append('result none' if entry['result_kind'] is None else f"result kind `{entry['result_kind']}`")
    lines = [f"- {'; '.join(facts)}"]
    if entry['result_kind'] is not None and 'result_keys' in entry:   # feature topic: the keys inline
        names = {kind: f'; the names of its {parts}: description above, or summary.json of a run'
                 for kind, parts in (('xy', 'series'), ('table', 'columns'))}
        if entry['result_kind'] == 'table':
            lines.append("- As a list of dicts, one per row: Results.load(DIR).rows('<physics name>.<feature name>'), "
                         'with .units {column: unit}')
        lines.append("- Keys of the result, Results.load(DIR).result('<physics name>.<feature name>')"
                     f"{names.get(entry['result_kind'], '')}:")
        lines += [f"  - `{item['key']}`: {item['meaning']}" for item in entry['result_keys']]
    return [[f"### Feature `{physics_name}.{entry['name']}` - {entry['label']}"],
            _text_lines(entry['description'], shared), lines, _params_block('Params:', entry['params'], shared)]


def _coupling_blocks(entry, shared):
    return [[f"## Coupling type `{entry['name']}` - {entry['label']}"], _text_lines(entry['description'], shared),
            [f"- Source physics type {_types_text(entry['source_type'])}; target physics type "
             f"{_types_text(entry['target_type'])}; across meshes: "
             + ('not allowed (one mesh)' if entry['mesh_transfer'] is None
                else 'the source field is interpolated onto the target mesh' if entry['mesh_transfer'] == 'field'
                else f"its result moves to the target mesh ({entry['value_kind']})")],
            _params_block('Params (CouplingSpec.params):', entry['params'], shared)]


def _study_blocks(entry, shared):
    """Study type entry (what its flags mean is explained once in the spec notes)."""
    facts = [f"Needs a physics that steps in time: {_yes_no(entry['requires_time_stepping'])}"]
    if entry['background_study']:
        facts.append(f"background study {entry['background_study']}")
    facts += [text for key, text in (('solution_feedback', 'solution feedback'), ('coupled_points', 'coupled points'),
                                     ('supports_adaptation', 'StudySpec.adaptation allowed')) if entry[key]]
    return [[f"## Study type `{entry['name']}` - {entry['label']}"], _text_lines(entry['description'], shared),
            [f"- {'; '.join(facts)}"], _params_block('Params (StudySpec.settings):', entry['params'], shared)]


def _model_uses(model):
    """'physics a (x, y), b; couplings c; solvers s; study t' of a plain model dict: each physics type with its
    feature types in parentheses (empty groups left out)."""
    features = {}   # physics type -> its feature types, first use order
    for item in model.get('physics', []):
        features.setdefault(item['type'], []).extend(feature['type'] for feature in item.get('features', []))
    groups = (('physics', [f"{name} ({', '.join(dict.fromkeys(types))})" if types else name
                           for name, types in features.items()]),
              ('couplings', [item['type'] for item in model.get('couplings', [])]),
              ('solvers', [item['type'] for item in model.get('solvers', [])]))
    parts = [f"{label} {', '.join(dict.fromkeys(names))}" for label, names in groups if names]
    return '; '.join(parts + [f"study {model['study']['type']}"])


def _results_blocks(section):
    blocks = [['## Results, reports and files'], [section['about']],
              ['Registered selftest cases (of the program, not of your model) are not listed here: '
               f"describe('{_SELFTESTS_TOPIC}') (python -m open_sol "
               f'describe {_SELFTESTS_TOPIC}) gives each name, label and what it checks, python -m open_sol selftest '
               '--list the names.']] + _notes_blocks(section['notes'])
    blocks.append(['### Result kinds (Results.result and Session.feature_result dicts)'])
    for kind, entry in section['result_kinds'].items():
        blocks += [[f'#### Result kind `{kind}`'], [f"Produced by: {_names_text(entry['produced_by'])}"],
                   [f"- `{item['key']}`: {item['meaning']}" for item in entry['keys']]]
    return blocks


def _selftests_blocks(cases):
    """Topic 'selftests': every registered case with its full description."""
    return [['## Registered selftest cases'], [f'{SELFTEST_ABOUT}.'],
            [f"- `{case['name']}` - {case['label']}: {case['description']} (at most "
             f"{_value_text(case['max_wall_time'])} s per run{'; heavy' if case['heavy'] else ''}"
             f"{_variants_text(case['variants'])})" for case in cases]
            or ['none']]


def _variants_text(variants):
    """'; variants name (backend, precision on roles, tolerance), ...' of a selftest entry, '' without variants."""
    parts = []
    for variant in variants:
        moves = [f"backend {variant['backend']}"] if variant['backend'] else []
        if variant['precision']:
            roles = _names_text(variant['roles']) if variant['roles'] else 'every role with a precision setting'
            moves.append(f"precision {variant['precision']} on {roles}")
        parts.append(f"{variant['name']} ({', '.join(moves)}, tolerance {_value_text(variant['tolerance'])})")
    return f"; variants {', '.join(parts)}" if parts else ''


def _notes_blocks(notes):
    """'### heading' + bullet list per (heading, lines) entry."""
    blocks = []
    for heading, lines in notes.items():
        blocks += [[f'### {heading}'], _bullets(lines)]
    return blocks


def _params_lines(params, shared=None, material=False):
    """Lines of a param list ('none' when empty); consecutive params with help that differ only in name and label
    share one entry (e.g. the four bc_* faces); a long help shown before becomes 'Help: as `<first name>`', one in
    shared ({text: key}) a pointer to it. material: material properties (x, y and fields implied, own-name array not
    printed; _PARAM_LEGEND)."""
    lines, told = [], {}   # help text -> the param that shows it: further ones (d11, d14, ...) refer to that one
    for group in _param_groups(params, material):
        help_text = group[0]['help']
        lines += _param_lines(group, shared or {}, material, told.get(help_text))
        if len(help_text) >= _REPEATED_HELP_MIN_CHARS:
            told.setdefault(help_text, group[0]['name'])
    return lines or ['none']


def _params_block(lead, params, shared=None):
    """lead + its param lines, or 'lead none' on one line when there are no params."""
    return [lead] + _params_lines(params, shared) if params else [f'{lead} none']


def _param_groups(params, material=False):
    """Param dicts grouped into runs of consecutive params with help that share every fact but name and label
    (material: an own-name array, which the line leaves unsaid, counts as the same fact)."""
    groups = []
    for entry in params:
        if groups and entry['help'] and _shared_facts(groups[-1][0], material) == _shared_facts(entry, material):
            groups[-1].append(entry)
        else:
            groups.append([entry])
    return groups


def _shared_facts(entry, material=False):
    """A param dict without its name and label (what params merged into one entry must share); material: an
    expands_to of just the own name becomes 'own'."""
    facts = {key: value for key, value in entry.items() if key not in ('name', 'label')}
    if material and entry['expands_to'] == [entry['name']]:
        facts['expands_to'] = 'own'
    return facts


_DEPENDENCE_NAMES = (('field_dependent', 'x, y'), ('state_dependent', 'fields'), ('time_dependent', 't'))
_MATERIAL_IMPLIED = ('field_dependent', 'state_dependent')   # flags every material property line leaves unsaid


def _param_lines(group, shared, material=False, told_by=None):
    """'- `name`, ... [unit] (facts) - Label / ...' and the indented help line of params sharing every fact but name
    and label (notation: _PARAM_LEGEND); a shared help becomes '. Help: shared `<key>`' on the param line, one that
    the param told_by of the same list shows '. Help: as `<told_by>`'."""
    entry = group[0]
    kind = _kind_text(entry['kind'], entry['ref_kind'])
    facts = [] if kind == 'float' or (kind == 'choice' and entry['choices']) else [kind]
    if entry['columns']:
        facts.append('columns ' + ', '.join(f'{name} [{unit}]' if unit else name for name, unit in entry['columns']))
    if entry['increasing']:
        facts.append('>= 2 rows, every column strictly increasing')
    if entry['default'] is not None:
        facts.append(f"default {_value_text(entry['default'])}")
    elif not entry['optional']:
        facts.append('required')
    if entry['min'] is not None or entry['max'] is not None:
        facts.append(_range_text(entry))
    if 'soft_consequence' in entry:
        bounds = ' and '.join(f'{sign} {_value_text(bound)}' for sign, bound in (('>=', entry['soft_min']),
                                                                                 ('<=', entry['soft_max']))
                              if bound is not None)
        facts.append(f"refused unless {bounds}, with model_check 'warning' {entry['soft_consequence'].rstrip('. ')}")
    choices = [_choice_text(choice) for choice in entry['choices'] or ()]
    if choices:
        facts.append(' | '.join(choices) if len(choices) > 1 else f'choice {choices[0]} only')
    if entry['optional']:
        facts.append('nullable')
    implied = _MATERIAL_IMPLIED if material else ()
    uses = [text for key, text in _DEPENDENCE_NAMES if entry[key] and key not in implied]
    if uses:
        facts.append(f"may use {', '.join(uses)}")
    facts += [f'no {text}' for key, text in _DEPENDENCE_NAMES if key in implied and not entry[key]]
    if 'parameter_text' in entry:
        facts.append('an expression' if entry['parameter_text'] == 'expression' else 'parameters in {...}')
    if entry['visible_if']:
        facts.append(f"visible when {_visible_text(entry['visible_if'])}")
    if entry['expands_to'] != ([entry['name']] if material else []):
        facts.append(f"writes {', '.join(entry['expands_to']) or 'no array'}")
    names = ', '.join(f"`{item['name']}`" for item in group)
    line = f'- {names}'
    if entry['unit']:
        line += f" [{entry['unit']}" + ''.join(f', {unit} {space}' for space, unit in entry['space_units']) + ']'
    if facts:
        line += f" ({'; '.join(facts)})"
    labels = [item['label'] for item in group if item['label']]
    if labels:
        line += f" - {' / '.join(labels)}"
    key = shared.get(entry['help']) if entry['help'] else None
    if key is not None:
        return [f'{line}. Help: shared `{key}`']
    if told_by is not None:
        return [f'{line}. Help: as `{told_by}`']
    return [line] + _text_lines(entry['help'], shared, '  ')


def _visible_text(visible_if):
    """'a in (x) or any of b, c in (y)': controllers accepting the same values are listed once."""
    groups = []
    for controller, accepted in visible_if:
        group = next((group for group in groups if group[1] == accepted), None)
        if group is None:
            groups.append(([controller], accepted))
        else:
            group[0].append(controller)
    return ' or '.join(f"{'any of ' if len(controllers) > 1 else ''}{', '.join(controllers)} in "
                       f"({', '.join(_choice_text(value) for value in accepted)})" for controllers, accepted in groups)


def _kind_text(kind, ref_kind):
    """Param kind, with the node kind of a typed 'ref' / 'names' param."""
    if ref_kind and kind in ('ref', 'names'):
        return f"{kind}: {ref_kind} name{'s' if kind == 'names' else ''}"
    return kind


def _range_text(entry):
    """'> min', '>= min', '<= max', '[min, max]' or '(min, max]' of a param dict (min_exclusive -> open lower bound)."""
    low, high = entry['min'], entry['max']
    if high is None:
        return f"{'>' if entry['min_exclusive'] else '>='} {_value_text(low)}"
    if low is None:
        return f'<= {_value_text(high)}'
    return f"{'(' if entry['min_exclusive'] else '['}{_value_text(low)}, {_value_text(high)}]"


def _spec_field_lines(entry):
    status = 'required' if entry['required'] else f"default {_value_text(entry['default'])}"
    first, *further = _listed_text(entry['help']) or ['']
    return [f"- `{entry['name']}` ({entry['type']}; {status}): {first}", *(f'  {line}' for line in further)]


def _field_line(entry, mark=''):
    unit = f" ({entry['unit']})" if entry['unit'] else ''
    study = f" [{entry['requires_study']} study only]" if entry['requires_study'] else ''
    return f"- `{entry['name']}` - {entry['label']}{unit}{study}{mark}"


def _fields_lines(entry):
    """Output fields, '[state]' on those that are also a state field, then the state fields that are no output
    field (a same-named state field with another label / unit counts as one of those)."""
    outputs, states = entry['output_fields'], entry['state_fields']
    lines = [f"Output fields (primary {entry['primary_field'] or 'none'}; [state] = also a state field):"]
    lines += [_field_line(field, ' [state]' if field in states else '') for field in outputs] or ['- none']
    state_only = [field for field in states if field not in outputs]
    if state_only:
        lines += ['State fields that are no output field:'] + [_field_line(field) for field in state_only]
    return lines


def _selection_text(entry):
    """Selection kind, allowed object kinds, entity count and (boundary) faces / perimeters of a feature dict."""
    kind = entry['selection_kind']
    if kind is None:
        return 'none (a selection is ignored with a warning)'
    parts = [f'{kind} entities']
    if entry['object_kinds']:
        parts.append(f"object kinds {' / '.join(entry['object_kinds'])}")
    low, high = entry['min_entities'], entry['max_entities']
    parts.append(f'at least {low}' if high is None else f'exactly {low}' if low == high else f'{low} to {high}')
    if kind == 'boundary':
        outer, interior = entry['allow_outer_faces'], entry['allow_interior']
        parts.append('outer faces and object perimeters' if outer and interior else 'outer faces only' if outer
                     else 'object perimeters only' if interior else 'neither outer faces nor object perimeters')
        if entry['surface_kinds']:
            parts.append('on triangles a line object, on tetrahedra a sheet object (part of a face, or a thin film)')
    return ', '.join(parts)


def _value_text(value):
    """One-line text of a plain value: JSON literals with floats as %.6g (deterministic)."""
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f'{value:.6g}'
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return '[' + ', '.join(_value_text(item) for item in value) + ']'
    return '{' + ', '.join(f'{json.dumps(key)}: {_value_text(item)}' for key, item in value.items()) + '}'


def _choice_text(value):
    """A choice / visible_if value: text as is, anything else as _value_text."""
    return value if isinstance(value, str) else _value_text(value)


def _names_text(names):
    return ', '.join(names) or 'none'


def _types_text(accepted):
    """Physics types a coupling role accepts (plain value): None -> 'any', a name as is, a list joined with ' or '."""
    if accepted is None:
        return 'any'
    return accepted if isinstance(accepted, str) else ' or '.join(accepted)


def _bullets(lines):
    """'- line' per line; a line already starting with '  - ' is a sub-bullet of the one before and stays as is."""
    return [line if line.startswith('  - ') else f'- {line}' for line in lines]


def _split_text(text, mark):
    """text cut after each mark ('.' or ';') outside brackets that white space follows: a full stop of an
    abbreviation, of initials or of '..' is none. ' '.join of the parts is the text."""
    parts, start, depth = [], 0, 0
    for found in re.finditer(rf'[(\[{{]|[)\]}}]|(?<=[^\s.]){re.escape(mark)} +(?=\S)', text):
        if found.group(0) in '([{':
            depth += 1
        elif found.group(0) in ')]}':
            depth = max(depth - 1, 0)
        elif depth == 0:
            word = re.split(r'[\s(]', text[start:found.start()])[-1]
            initial = len(word) == 1 and word.isupper() and re.match(r'[A-Z]\.', text[found.end():])
            if mark == '.' and (word in ABBREVIATIONS or initial or re.fullmatch(r'[a-z]\.[a-z]', word)):
                continue
            parts.append(text[start:found.start() + 1])
            start = found.end()
    return parts + [text[start:]]


def _listed_text(text, indent=''):
    """Lines of a description or help text: itself, or when long its first sentence and one list item per further
    sentence, a long sentence with a sub-item per part between semicolons. The words and their order stay."""
    if len(text) <= _LISTED_TEXT_CHARS:
        return [f'{indent}{text}']
    lines = []
    for sentence in _split_text(text, '.'):
        first, *parts = _split_text(sentence, ';') if len(sentence) > _LISTED_SENTENCE_CHARS else [sentence]
        lines.append(f"{indent}{'- ' if lines else ''}{first}")
        lines += [f"{indent}{'  ' if len(lines) > 1 else ''}- {part}" for part in parts]
    return lines


def _paragraph(text):
    return _listed_text(text) if text else []


def _text_lines(text, shared, indent=''):
    """_listed_text of text, or the 'Help: shared `<key>`' pointer line when shared ({text: key}) has it; [] if
    empty."""
    if not text:
        return []
    key = shared.get(text)
    return [f'{indent}Help: shared `{key}`'] if key is not None else _listed_text(text, indent)


def _yes_no(flag):
    return 'yes' if flag else 'no'
