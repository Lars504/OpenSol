"""Physical constants (C0, EPS0, MU0, ETA0, PLANCK, HBAR, K_B, ELEMENTARY_CHARGE, N_A, FARADAY, GAS_CONSTANT,
STEFAN_BOLTZMANN, ELECTRON_MASS, PROTON_MASS, ATOMIC_MASS_UNIT), the float32 DTYPE, the domain face names FACES /
FACES_3D with their GUI labels, the mesh kinds, sheet kinds and the setting names core reads."""
import numpy as np

DTYPE = np.float32
C0   = 299792458.0
EPS0 = 8.8541878128e-12
MU0  = 1.2566370614e-6
ETA0 = np.sqrt(MU0 / EPS0)
PLANCK = 6.62607015e-34  # Planck constant h [J s]
HBAR = 1.054571817e-34   # reduced Planck constant [J s]
K_B = 1.380649e-23       # Boltzmann constant [J/K]
ELEMENTARY_CHARGE = 1.602176634e-19   # elementary charge [C] (also 1 eV in J)
N_A = 6.02214076e23      # Avogadro constant [1/mol]
FARADAY = ELEMENTARY_CHARGE * N_A     # Faraday constant [C/mol]
GAS_CONSTANT = K_B * N_A              # molar gas constant [J/(mol K)]
STEFAN_BOLTZMANN = 5.670374419e-8   # Stefan-Boltzmann constant [W/(m^2 K^4)]
ELECTRON_MASS = 9.1093837015e-31      # electron rest mass [kg] (CODATA 2018)
PROTON_MASS = 1.67262192369e-27       # proton rest mass [kg]
ATOMIC_MASS_UNIT = 1.66053906660e-27  # unified atomic mass unit u [kg]

# Outer faces of the rectangular domain (PML padding, boundary conditions, selections), in this order.
FACES = ('x_lo', 'x_hi', 'y_lo', 'y_hi')
FACE_LABELS = dict(zip(FACES, ('Left edge', 'Right edge', 'Bottom edge', 'Top edge')))   # GUI / Param labels
# 3D domains (spec v2 with size_z) add the two z faces; FACES stays the 2D tuple every 2D module iterates.
Z_FACES = ('z_lo', 'z_hi')
FACES_3D = FACES + Z_FACES
FACE_LABELS.update(zip(Z_FACES, ('Lower z face', 'Upper z face')))
# GUI labels of the six faces of a 3D model (FACE_LABELS names x / y faces as the edges of a 2D drawing)
FACE_LABELS_3D = dict(zip(FACES_3D, ('Lower x face', 'Upper x face', 'Lower y face', 'Upper y face', 'Lower z face',
                                     'Upper z face')))
# mesh kinds (MeshSpec.kind, Domain.grid_kind): code names them by these constants, never by their strings
TENSOR_MESH = 'tensor'             # rectilinear (graded) cell grid
TRIANGLE_MESH = 'triangles'        # fem TriangleDomain
TETRAHEDRON_MESH = 'tetrahedra'    # fem TetrahedronDomain (3D Cartesian only)
# element (finite element) mesh kinds; code testing "not tensor" tests membership here, never == TRIANGLE_MESH
FREE_MESH_KINDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
# physics setting names core reads from a PhysicsSpec (core.mirror); model.definition_helpers builds their Params
GEOMETRY_SETTING = 'geometry'                 # 'planar' or AXISYMMETRIC (r, z)
AXISYMMETRIC = 'axisymmetric'
AZIMUTHAL_ORDER_SETTING = 'azimuthal_order'   # cos(m phi) order of an axisymmetric DiffusionSystem type
# zero-thickness sheet kinds (geometry kind 'sheet', fem.sheets3d, TetrahedronMesh.sheets): code names them by these
# constants; 'pec' fixes the tangential electric field on the sheet (em_fdfd_3d on tetrahedra), 'resistive' and
# 'lumped_port' are plain conforming faces until a feature (sheet_impedance, lumped_port) acts on them
PEC_SHEET = 'pec'
RESISTIVE_SHEET = 'resistive'
LUMPED_PORT_SHEET = 'lumped_port'
SHEET_KINDS = (PEC_SHEET, RESISTIVE_SHEET, LUMPED_PORT_SHEET)
