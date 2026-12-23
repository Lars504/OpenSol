"""Coupling type magnetic_currents_hall (magnetostatics -> electric_currents on one element mesh): the flux density of
the magnetic physics' last solve becomes the B of the hall_effect features (law: physics/potential/hall.py); discovered
and registered by definitions.register.

One-way: the field of the currents themselves is not fed back (small in Hall sensors). Axisymmetric magnetostatics on
triangles (B_r, B_z; B_phi = 0) or magnetostatics_3d on tetrahedra; planar magnetostatics has its B in the plane, which
gives no in-plane Hall field, so it is refused."""
from ..core.constants import DTYPE, TENSOR_MESH, TETRAHEDRON_MESH
from ..core.backend import array_module_of
from ..model.definition_helpers import is_axisymmetric, mesh_kind_of
from ..model.schema import CouplingType, Issue
from ..physics.potential.definition_hall import enabled_hall
from ..physics.potential.hall import FLUX_DENSITY_SLOT, HALL_COUPLING, HALL_FEATURE
from .coupling_term import CouplingTerm
from .definitions import CURRENTS_TYPE_NAME
from .index_terms import after_source_step, physics_and_type

# = the physics.magnetic type names (not imported here)
MAGNETIC_TYPE_NAMES = ('magnetostatics', 'magnetostatics_3d')
_GEOMETRY_SETTING = 'geometry'


class FluxDensity:
    """CouplingTerm transform (B_x, magnetostatics, electric_currents) -> B per element in the axes of hall.py, float32
    (3, n_elements) on the run backend (kept buffer; axisymmetric: B_r, B_z, 0)."""

    def __init__(self, name, three_d):
        self.name = name
        self.components = ('B_x', 'B_y', 'B_z') if three_d else ('B_x', 'B_y')
        self.buffer = None

    def __call__(self, flux_density_x, magnetic, currents):
        n_elements = int(currents.domain.mesh.n_elements)
        if tuple(flux_density_x.shape) != (n_elements,):
            raise ValueError(f"coupling '{self.name}': the flux density has shape {tuple(flux_density_x.shape)}, "
                             f'expected ({n_elements},): both physics must share one triangle / tetrahedron mesh')
        xp = currents.xp
        if self.buffer is None or self.buffer.shape[1] != n_elements or array_module_of(self.buffer) is not xp:
            self.buffer = xp.zeros((3, n_elements), dtype=DTYPE)
        state = magnetic.state()
        for row, component in enumerate(self.components):
            self.buffer[row] = xp.asarray(state[component]).reshape(-1)
        return self.buffer


def _create(ctx, coupling_spec, values, every):
    """Overwriting term of electric_currents' flux_density slot, right after the magnetic physics solves."""
    transform = FluxDensity(coupling_spec.name, ctx.domain.grid_kind == TETRAHEDRON_MESH)
    return CouplingTerm(coupling_spec.source, 'B_x', coupling_spec.target, FLUX_DENSITY_SLOT, transform, every=every,
                        name=coupling_spec.name, after_source_step=after_source_step(ctx, coupling_spec, every),
                        also_reads=tuple((coupling_spec.source, name) for name in transform.components[1:]))


def _writes(vctx, coupling_spec):
    return {FLUX_DENSITY_SLOT: ''}


def _validate(vctx, coupling_spec, values):
    """Errors: a tensor mesh, planar magnetostatics, a planar / axisymmetric mismatch; warning without a hall_effect."""
    path, issues, flags = ('coupling', coupling_spec.name), [], []
    for name in (coupling_spec.source, coupling_spec.target):
        physics_spec, physics_type = physics_and_type(vctx, name)
        if physics_type is None:   # reported by the endpoint checks
            return issues
        if mesh_kind_of(vctx, physics_spec) == TENSOR_MESH:
            issues.append(Issue('error', path, f"'{name}' runs on rectangular cells: {HALL_COUPLING} needs one "
                                               'triangle or tetrahedron mesh for both physics'))
        has_geometry = any(param.name == _GEOMETRY_SETTING for param in physics_type.settings)
        settings = vctx.values(physics_type.settings, physics_spec.settings) if has_geometry else {}
        if settings is None:   # reported at that physics
            return issues
        flags.append(is_axisymmetric(settings))
        if name == coupling_spec.target and not enabled_hall(physics_spec):
            issues.append(Issue('warning', path, f"'{name}' has no {HALL_FEATURE} feature: the flux density has no "
                                                 'effect on its currents'))
    if flags[0] != flags[1]:
        issues.append(Issue('error', path, f"exactly one of '{coupling_spec.source}' and '{coupling_spec.target}' is "
                                           'axisymmetric: give both physics the same geometry'))
    elif not vctx.spec.is_3d and not flags[0]:
        issues.append(Issue('error', path, 'planar magnetostatics has its flux density in the drawing plane, which '
                                           'gives no Hall field in that plane: give B_z in the hall_effect feature, '
                                           'or use an axisymmetric or 3D model'))
    return issues


HALL_TYPE = CouplingType(
    HALL_COUPLING, 'Hall effect (magnetostatics -> electric currents)', MAGNETIC_TYPE_NAMES, CURRENTS_TYPE_NAME,
    summary='Gives the magnetic field of a magnet or coil to the Hall effect of the electric currents, as in a Hall '
            'sensor under a magnet.',
    description='After each solve of the magnetic physics its flux density per element (B_x, B_y, B_z; axisymmetric '
                f'B_r, B_z) is written into the {FLUX_DENSITY_SLOT} slot and added to the applied B of the '
                f'{HALL_FEATURE} features (domains without one ignore it); electric_currents then re-assembles and '
                're-factorises. One-way: the field of the solved currents is not fed back. Both physics on one '
                'triangle (axisymmetric) or tetrahedron mesh, not across meshes; planar magnetostatics is refused '
                '(its B lies in the plane). Each coupling writes the slot alone: one per electric_currents physics.',
    create=_create, validate=_validate, writes=_writes, mesh_transfer=None)


def register(registry, physics):
    """magnetic_currents_hall when electric_currents and a magnetostatics type are registered (physics:
    definitions.RegisteredPhysics)."""
    if CURRENTS_TYPE_NAME in physics.names and set(MAGNETIC_TYPE_NAMES) & physics.names:
        registry.register_coupling(HALL_TYPE)
