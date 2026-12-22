"""Physics-neutral parts of the 'bem_exterior' feature (open space beyond selected window faces by the FEM-BEM exterior
of fem.bem_coupling) of the element-mesh types: its name, grids and max_boundary_dofs Param, the window faces and
selection helpers, the validation rules every type shares, the memory and build-time items and the solve-method
sentence. A type's own module (physics/potential/definition_bem_exterior.py, physics/magnetic/bem_exterior.py) builds
the FeatureType with its texts, medium, apply and face rules. Imports like model.definition_helpers."""
import math

from ..core import time_estimate as te
from ..core.constants import FACES, FACES_3D, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ..fem.bem_coupling import (MAX_BOUNDARY_DOFS, exterior_bytes, exterior_flops, exterior_pair_bytes,
                                exterior_ring_functions, factor_fill_bytes)
from ..fem.bem_laplace import CHUNK_VALUES
from .definition_helpers import numpy_calls
from .definition_infinite import INFINITE_ELEMENTS_FEATURE
from .definition_periodic import PERIODIC_FEATURE
from .geometry import expand_entities
from .schema import Issue, Param

BEM_EXTERIOR_FEATURE = 'bem_exterior'
BEM_EXTERIOR_LABEL = 'Open exterior (boundary elements)'
BEM_EXTERIOR_SUMMARY = (
    'Makes the selected outer faces open to an unbounded homogeneous medium, exactly, by boundary elements: the field '
    'leaves the drawn window as if the space continued forever.')
_DOF_LIMIT = 50_000
_FACE_AREA = math.sqrt(3.0) / 4.0   # x h^2: an equilateral face of edge h
_COMPLEX_CSR_BYTES = 40              # B per block entry above float64: the five kept CSR copies' values as complex128
# axisymmetric ring panels: a complete elliptic integral (scipy ellipkm1 / ellipe) as this share of a te.BesselFunctions
# argument (the 'bessel' curve evaluates the four cephes functions J0, J1, Y0, Y1 per argument; K and E are cephes
# polynomial / logarithm forms of similar cost each; uncalibrated)
_ELLIPTIC_PER_BESSEL = 0.25
_AXIS_FACE = 'x_lo'   # axisymmetric (r, z): the axis r = 0, no surface (neither an exterior face nor an image plane)

MAX_BOUNDARY_PARAM = Param(
    'max_boundary_dofs', 'int', MAX_BOUNDARY_DOFS, label='Boundary dof limit', min=1, max=_DOF_LIMIT,
    help='Refuse a build with more FEM dofs on the exterior faces (the block is dense: 8 n^2 bytes, 72 MB at 3,000, '
         'plus its fill in the factorisation, ~n^3 / 3 flops; the boundary elements under it ~2 n panels with a dense '
         'n_p x n_p Cholesky). Raise it knowingly; the build also refuses a block larger than the free host memory.',
    tip='Largest number of mesh values on the exterior faces the build accepts.')


# ---- faces and selection ----
def selected_entities(spec, selection) -> set:
    try:
        return set(expand_entities(spec, selection))
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return set()


def surface_faces(three_d, axisymmetric=False) -> tuple:
    """The window faces that are surfaces: FACES_3D / FACES, axisymmetric without the axis x_lo."""
    window = FACES_3D if three_d else FACES
    return tuple(face for face in window if not (axisymmetric and face == _AXIS_FACE))


def enabled_exterior(physics_spec) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == BEM_EXTERIOR_FEATURE]


# ---- shared validation ----
def one_open_boundary_issues(physics_spec, feature_spec, path) -> list:
    """One bem_exterior per physics; no infinite elements or periodic condition beside it."""
    issues = []
    features = enabled_exterior(physics_spec)
    if features and features[0] is not feature_spec:
        issues.append(Issue('error', path, f"one {BEM_EXTERIOR_FEATURE} per physics: '{features[0].name}' already "
                                           'sets it (select all its faces in one feature)'))
    for feature in physics_spec.features:
        if feature.enabled and feature.type in (INFINITE_ELEMENTS_FEATURE, PERIODIC_FEATURE):
            issues.append(Issue('error', path, f"{feature.type} '{feature.name}' beside a BEM exterior: keep one open "
                                               'boundary (the exterior images the other window faces as infinite '
                                               'planes, which a periodic cell has not)'))
    return issues


def opposite_plane_issues(planes, path) -> list:
    """The window faces outside the exterior (`planes`, imaged as infinite planes): at most one per axis."""
    axes = [face[0] for face in planes]
    doubled = sorted({axis for axis in axes if axes.count(axis) > 1})
    if not doubled:
        return []
    return [Issue('error', path, f"both {', '.join(doubled)} faces lie outside the exterior faces: two opposite "
                                 'infinite planes would need infinitely many images; put one of each pair in the '
                                 'exterior')]


# ---- estimates ----
def _surface(faces, extent, three_d) -> float:
    """Area (3D) / length (2D) of the window faces `faces` of a mesh extent (x0, x1, y0, y1[, z0, z1])."""
    axes = 'xyz' if three_d else 'xy'
    sizes = {axis: float(extent[2 * index + 1] - extent[2 * index]) for index, axis in enumerate(axes)}
    total = 0.0
    for face in faces:
        others = [size for axis, size in sizes.items() if axis != face[0]]
        total += math.prod(others)
    return total


def exterior_sizes(faces, planes, mesh, order) -> tuple:
    """(panels, trace dofs, image sets) guessed for exterior faces on a mesh estimate: facets at the largest element
    size (meshes coarsen outward), P2 split 2x (2D, rings too) / 4x (3D); trace dofs ~ panels (2D) / panels / 2 (3D);
    2^planes sets."""
    three_d = getattr(mesh, 'kind', TRIANGLE_MESH) == TETRAHEDRON_MESH
    extent = getattr(mesh, 'extent', None)
    spacing = float(getattr(mesh, 'dx_max', 0.0) or 0.0)
    if not extent or not spacing > 0.0:
        return 0.0, 0.0, 1
    size = _surface(faces, extent, three_d)
    n_sets = 2 ** len(planes)
    if three_d:
        panels = size / (_FACE_AREA * spacing * spacing) * (4.0 if order == 2 else 1.0)
        return panels, 0.5 * panels, n_sets
    panels = size / spacing * (2.0 if order == 2 else 1.0)
    return panels, panels, n_sets


def exterior_memory(faces, planes, mesh, order=2, complex_operator=False) -> MemoryEstimate:
    """Host: the build peak (dense single layer, double layer / Schur rows, the hypersingular block, its transient
    Z^T Z), the kept unit block, and the block in the FEM operator (CSR terms, slot maps, factor fill); sizes guessed
    from the window extent and the largest element size (exterior_sizes). complex_operator: the real block sits in a
    complex128 matrix and factor (time-harmonic types; uncalibrated)."""
    panels, dofs, _ = exterior_sizes(faces, planes, mesh, order)
    operator = factor_fill_bytes(dofs)
    if complex_operator:   # the values of the copies and of the n^2 / 2 factor entries double
        operator += int((_COMPLEX_CSR_BYTES + 0.5 * FLOAT64_BYTES) * dofs * dofs)
    return MemoryEstimate.from_items(host_items=(
        ('BEM exterior build peak (single layer, Schur rows, hypersingular block; float64)',
         exterior_bytes(panels, dofs)),
        ('BEM exterior unit Steklov block (float64 n^2)', int(FLOAT64_BYTES * dofs * dofs)),
        ('BEM exterior block in the operator (CSR terms, slot maps, factor fill)', operator)))


def elliptic_parts(functions) -> tuple:
    """() for no ring kernel values, else the te.BesselFunctions part of `functions` complete elliptic integrals
    (_ELLIPTIC_PER_BESSEL; one numpy call per CHUNK_VALUES)."""
    if not functions > 0.0:
        return ()
    return (te.BesselFunctions(_ELLIPTIC_PER_BESSEL * functions, launches=max(1, math.ceil(functions / CHUNK_VALUES))),)


def exterior_time(faces, planes, mesh, order, ring=False, complex_operator=False):
    """TimeEstimate of the build: the pair integrals (single / double layer, curl products over every image set), the
    dense Cholesky and Schur products, and the block's fill in the first factorisation (n^3 / 3); sizes guessed as
    exterior_memory. ring: axisymmetric ring panels, their complete elliptic integrals
    (bem_coupling.exterior_ring_functions, elliptic_parts) and the second Galerkin pass.
    complex_operator: the block's fill factorised in complex128 (4 x the real flops)."""
    panels, dofs, n_sets = exterior_sizes(faces, planes, mesh, order)
    if not panels:
        return te.TimeEstimate(not_estimated=('BEM exterior (no window extent or element size)',))
    flops = exterior_flops(panels, dofs, n_sets) + (4.0 if complex_operator else 1.0) * dofs ** 3 / 3.0
    elliptic = elliptic_parts(exterior_ring_functions(panels, n_sets)) if ring else ()
    return te.TimeEstimate((te.TimeItem('BEM exterior: pair integrals, dense Cholesky and Schur block', 'build', 1.0,
                                        'exact', (te.HostStream(exterior_pair_bytes(panels, n_sets, ring)),
                                                  te.DenseFlops(flops, host=True),
                                                  numpy_calls((120 if ring else 80) * n_sets), *elliptic)),))


def exterior_solve_text(physics_spec) -> str:
    """The solve-method sentence of an enabled bem_exterior ('' without)."""
    if not enabled_exterior(physics_spec):
        return ''
    return (' Boundary elements on the exterior faces replace the open space beyond them by one dense block on '
            'their mesh values (the exact far field of a homogeneous medium), added to the matrix before it is '
            'factorised.')
