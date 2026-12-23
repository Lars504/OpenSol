"""Self-test case list of the fem package (registered by model.study.register); later FEM stages append theirs."""
from .selftests_builtin_tetrahedra import BUILTIN_TETRAHEDRA_SELFTEST_CASES
from .selftests_curved3d import CURVED_3D_SELFTEST_CASES
from .selftests_curved_surfaces3d import CURVED_SURFACES_3D_SELFTEST_CASES
from .selftests_diffusion import DIFFUSION_SELFTEST_CASES
from .selftests_diffusion3d import DIFFUSION_3D_SELFTEST_CASES
from .selftests_display import DISPLAY_SELFTEST_CASES
from .selftests_elastic_drives import ELASTIC_DRIVES_SELFTEST_CASES
from .selftests_elasticity3d import ELASTICITY_3D_SELFTEST_CASES
from .selftests_elements import ELEMENT_SELFTEST_CASES
from .selftests_gmsh_shapes3d import GMSH_SHAPES_3D_SELFTEST_CASES
from .selftests_harmonic import HARMONIC_SELFTEST_CASES
from .selftests_infinite_elements import INFINITE_ELEMENTS_SELFTEST_CASES
from .selftests_interface_layers import INTERFACE_LAYERS_SELFTEST_CASES
from .selftests_line_fem import LINE_FEM_SELFTEST_CASES
from .selftests_mesh_sizes3d import MESH_SIZES_3D_SELFTEST_CASES
from .selftests_mesh_symmetry import MESH_SYMMETRY_SELFTEST_CASES
from .selftests_mesher import MESHER_SELFTEST_CASES
from .selftests_nedelec_faces3d import NEDELEC_FACES_3D_SELFTEST_CASES
from .selftests_periodic_constraints import PERIODIC_CONSTRAINTS_SELFTEST_CASES
from .selftests_periodic_mesh import PERIODIC_MESH_SELFTEST_CASES
from .selftests_prestress import PRESTRESS_SELFTEST_CASES
from .selftests_quality_measures import QUALITY_MEASURES_SELFTEST_CASES
from .selftests_reduced_harmonic import REDUCED_HARMONIC_SELFTEST_CASES
from .selftests_refinement_places import REFINEMENT_PLACES_SELFTEST_CASES
from .selftests_resonance_search import RESONANCE_SEARCH_SELFTEST_CASES
from .selftests_rounded_rectangle import ROUNDED_RECTANGLE_SELFTEST_CASES
from .selftests_swept_prisms import SWEPT_PRISMS_SELFTEST_CASES
from .selftests_tangent_assembler import TANGENT_ASSEMBLER_SELFTEST_CASES
from .selftests_tetrahedra import TETRAHEDRA_SELFTEST_CASES
from .selftests_voronoi3d import VORONOI_3D_SELFTEST_CASES

FEM_SELFTEST_CASES = (MESHER_SELFTEST_CASES + ELEMENT_SELFTEST_CASES + DIFFUSION_SELFTEST_CASES
                      + DISPLAY_SELFTEST_CASES + TETRAHEDRA_SELFTEST_CASES + DIFFUSION_3D_SELFTEST_CASES
                      + ELASTICITY_3D_SELFTEST_CASES + HARMONIC_SELFTEST_CASES + LINE_FEM_SELFTEST_CASES
                      + PRESTRESS_SELFTEST_CASES + MESH_SYMMETRY_SELFTEST_CASES + MESH_SIZES_3D_SELFTEST_CASES
                      + PERIODIC_MESH_SELFTEST_CASES + ROUNDED_RECTANGLE_SELFTEST_CASES
                      + BUILTIN_TETRAHEDRA_SELFTEST_CASES + REDUCED_HARMONIC_SELFTEST_CASES
                      + TANGENT_ASSEMBLER_SELFTEST_CASES + RESONANCE_SEARCH_SELFTEST_CASES
                      + REFINEMENT_PLACES_SELFTEST_CASES + SWEPT_PRISMS_SELFTEST_CASES
                      + ELASTIC_DRIVES_SELFTEST_CASES + NEDELEC_FACES_3D_SELFTEST_CASES
                      + GMSH_SHAPES_3D_SELFTEST_CASES + CURVED_3D_SELFTEST_CASES + QUALITY_MEASURES_SELFTEST_CASES
                      + VORONOI_3D_SELFTEST_CASES + PERIODIC_CONSTRAINTS_SELFTEST_CASES
                      + INFINITE_ELEMENTS_SELFTEST_CASES + INTERFACE_LAYERS_SELFTEST_CASES
                      + CURVED_SURFACES_3D_SELFTEST_CASES)
