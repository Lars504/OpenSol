"""Re-export of fem.surface_triangles (flat sub-triangles of tetrahedron-mesh faces) for the acoustics boundary-element
and ray modules, which import it under this name."""
from ...fem.surface_triangles import MAX_LEVEL, SurfaceTriangles, lattice, surface_triangles

__all__ = ('MAX_LEVEL', 'SurfaceTriangles', 'lattice', 'surface_triangles')
