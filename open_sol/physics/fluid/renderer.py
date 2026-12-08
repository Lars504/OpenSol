"""FluidRenderer: window-shaped velocity, pressure, vorticity, body-force and viscosity fields of the laminar_flow
FluidPhysics (lattice Boltzmann); FluidRenderer3D: the (wx, wy, wz) fields of the fluid_flow_3d FluidPhysics3D."""
from ...core.renderer import FieldInfo, PhysicsRenderer


class FluidRenderer(PhysicsRenderer):
    """Window-shaped float32 fields of a FluidPhysics: velocity (u = flow velocity here, displacement in solid_mechanics)
    and its magnitude, pressure, vorticity, coupled body forces, viscosity, the effective viscosity the lattice relaxed
    with (solver_models: molecular + eddy, or the shear-dependent one; else the materials'), the phase of a two-fluid
    model (1 on the fluid cells of one fluid; render-only); parities of the even (free-slip) mirror on every model
    mirror plane (core.mirror: the flow's own symmetry faces and the other physics' planes, sign +1 for laminar_flow):
    velocity / force polar, pressure even, vorticity axial_z (odd on x and y planes)."""

    name = 'fluid'
    field_infos = {
        'u_abs': FieldInfo('u_abs', 'Flow speed |u|', unit='m/s', cmap='viridis', primary=True),
        'u_x': FieldInfo('u_x', 'Velocity x', unit='m/s', signed=True, cmap='RdBu_r', parity='polar_x'),
        'u_y': FieldInfo('u_y', 'Velocity y', unit='m/s', signed=True, cmap='RdBu_r', parity='polar_y'),
        'pressure': FieldInfo('pressure', 'Pressure', unit='Pa', signed=True, cmap='RdBu_r', parity='even'),
        'vorticity': FieldInfo('vorticity', 'Vorticity', unit='1/s', signed=True, cmap='RdBu_r', parity='axial_z'),
        'body_force_x': FieldInfo('body_force_x', 'Coupled body force x', unit='N/m^3', signed=True, cmap='RdBu_r',
                                  parity='polar_x'),
        'body_force_y': FieldInfo('body_force_y', 'Coupled body force y', unit='N/m^3', signed=True, cmap='RdBu_r',
                                  parity='polar_y'),
        'viscosity': FieldInfo('viscosity', 'Dynamic viscosity', unit='Pa s', cmap='cividis'),
        'phase': FieldInfo('phase', 'Phase (1 = material fluid)', unit='1', cmap='cividis', parity='even'),
        'effective_viscosity': FieldInfo('effective_viscosity', 'Effective viscosity', unit='Pa s', cmap='cividis'),
    }

    def __init__(self, physics):
        self.physics = physics

    def device_field(self, component: str):
        self.field_info(component)
        physics = self.physics
        if component == 'vorticity':
            return physics.vorticity_window()
        if component == 'phase':
            return physics.phase_window()
        if component == 'viscosity':
            return physics.domain.materials.viscosity[physics.window]
        if component == 'effective_viscosity':
            return physics.effective_viscosity_window()
        return getattr(physics.fields, component)[physics.window]

    def time_label(self):
        return f'lattice step {self.physics.total_steps}'


class FluidRenderer3D(PhysicsRenderer):
    """Window-shaped (wx, wy, wz) float32 fields of a FluidPhysics3D (fluid_flow_3d; Session cuts the plane): velocity
    and its magnitude, pressure, coupled body forces, the dynamic viscosity of the materials and the effective one the
    lattice relaxed with (molecular + eddy viscosity of a turbulence closure, or interpolated in the phase), the phase
    of a phase field and k / epsilon of k_epsilon (render-only: computed on demand, zeros without); parities of the
    even (free-slip) mirror."""

    name = 'fluid'
    field_infos = {
        'u_abs': FieldInfo('u_abs', 'Flow speed |u|', unit='m/s', cmap='viridis', primary=True),
        'u_x': FieldInfo('u_x', 'Velocity x', unit='m/s', signed=True, cmap='RdBu_r', parity='polar_x'),
        'u_y': FieldInfo('u_y', 'Velocity y', unit='m/s', signed=True, cmap='RdBu_r', parity='polar_y'),
        'u_z': FieldInfo('u_z', 'Velocity z', unit='m/s', signed=True, cmap='RdBu_r', parity='polar_z'),
        'pressure': FieldInfo('pressure', 'Pressure', unit='Pa', signed=True, cmap='RdBu_r', parity='even'),
        'body_force_x': FieldInfo('body_force_x', 'Coupled body force x', unit='N/m^3', signed=True, cmap='RdBu_r',
                                  parity='polar_x'),
        'body_force_y': FieldInfo('body_force_y', 'Coupled body force y', unit='N/m^3', signed=True, cmap='RdBu_r',
                                  parity='polar_y'),
        'body_force_z': FieldInfo('body_force_z', 'Coupled body force z', unit='N/m^3', signed=True, cmap='RdBu_r',
                                  parity='polar_z'),
        'viscosity': FieldInfo('viscosity', 'Dynamic viscosity', unit='Pa s', cmap='cividis'),
        'effective_viscosity': FieldInfo('effective_viscosity', 'Effective viscosity', unit='Pa s', cmap='cividis'),
        'phase': FieldInfo('phase', 'Phase (1 = material fluid)', unit='1', cmap='cividis', parity='even'),
        'turbulent_kinetic_energy': FieldInfo('turbulent_kinetic_energy', 'Turbulent kinetic energy k',
                                              unit='m^2/s^2', cmap='magma', parity='even'),
        'turbulent_dissipation': FieldInfo('turbulent_dissipation', 'Turbulent dissipation rate epsilon',
                                           unit='m^2/s^3', cmap='magma', parity='even'),
    }

    def __init__(self, physics):
        self.physics = physics

    def device_field(self, component: str):
        self.field_info(component)
        physics = self.physics
        if component == 'viscosity':
            return physics.domain.materials.viscosity[physics.window]
        if component == 'effective_viscosity':
            return physics.effective_viscosity_window()
        if component == 'phase':
            return physics.phase_window()
        if component == 'turbulent_kinetic_energy':
            return physics.turbulence_window('k')
        if component == 'turbulent_dissipation':
            return physics.turbulence_window('epsilon')
        return getattr(physics.fields, component)[physics.window]

    def time_label(self):
        return f'lattice step {self.physics.total_steps}'
