"""Thermal strain of the line types beam and frame: the temperature change of every element (load features and the
temperature_rise source slot of heat_beam_thermal_strain) as the axial force and bending moments that would hold it, the
element end vectors they give, and the solve on the final temperature of a quasi-static run."""
# Temperature over the section of an element, constant along it: T(y, z) = dT + g_y y + g_z z about the centroid, y and
# z the local axes (beam: y transverse in the plane). Free strain alpha T: the axial strain eps_0 = alpha dT and the
# curvatures dtheta_z/dx = -alpha g_y (the hotter side is longer: it bows towards that side), dtheta_y/dx = +alpha g_z
# (right-hand rule: theta_y = -dw/dx). Resultants of the held element: N_th = E A alpha dT, M_z,th = -E I_z alpha
# g_y, M_y,th = E I_y alpha g_z, so N = E A u' - N_th, M_z = E I_z theta_z' - M_z,th, M_y = E I_y theta_y' - M_y,th.
# Virtual work gives the element vector -N_th, +N_th (axial), -M_th, +M_th (the end rotations about that axis): exact
# for both beam theories (constant curvature needs no shear) and without a bubble between the nodes, since an element
# held at both ends stays straight. The state stays linear: the temperature changes loads only, never a stiffness.
import numpy as np

from ...core.backend import to_host

TEMPERATURE_SLOT = 'temperature_rise'   # source slot [K], written by heat_beam_thermal_strain (definition_line_thermal)
EXPANSION_ARRAYS = ('alpha_xx', 'alpha_yy', 'alpha_zz')   # of the MaterialGrid, allocated when a material sets alpha


class LineTemperature:
    """The temperature changes of the m elements of one line solver: terms (dT (m,), g_y (m,), g_z (m,), factor(t)) and
    the injected dT (m,); bind() gives the expansion and rigidities of an assembly. `changed`: injected since the last
    resultants()."""

    def __init__(self):
        self.terms = []
        self.injected = None
        self.changed = False
        self._rigidity = None

    def __bool__(self):
        return bool(self.terms) or self.injected is not None

    def inject(self, label, values) -> None:
        """The temperature change of the source slot, one value [K] per element (each call replaces it)."""
        values = np.array(to_host(values), dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{label}: source '{TEMPERATURE_SLOT}' is not finite on every element")
        if self.injected is not None and np.array_equal(self.injected, values):
            return
        self.injected, self.changed = values, True

    def bind(self, expansion, axial_stiffness, bending_stiffness_y, bending_stiffness_z) -> None:
        """alpha along the element axis [1/K], E A, E I_y, E I_z per element (m,) of an assembly."""
        shape = np.shape(axial_stiffness)
        self._rigidity = np.stack([np.broadcast_to(rigidity * expansion, shape) for rigidity in
                                   (axial_stiffness, bending_stiffness_y, -bending_stiffness_z)], axis=1)

    def resultants(self, t):
        """(m, 3) N_th [N], M_y,th, M_z,th [N m] at time t; None without any temperature."""
        self.changed = False
        if not self:
            return None
        temperature = np.zeros((len(self._rigidity), 3))   # dT, g_z, g_y: the order of _rigidity
        if self.injected is not None:
            if self.injected.size != len(temperature):
                raise ValueError(f"source '{TEMPERATURE_SLOT}': {self.injected.size} values for {len(temperature)} "
                                 'elements')
            temperature[:, 0] += self.injected
        for change, gradient_y, gradient_z, factor in self.terms:
            scale = float(factor(t))
            temperature[:, 0] += scale * change
            temperature[:, 1] += scale * gradient_z
            temperature[:, 2] += scale * gradient_y
        return temperature * self._rigidity


class FinalTemperature:
    """Mixin of BeamPhysics and FramePhysics, called by heat_beam_thermal_strain at the end of a run."""

    def solve_final_temperature(self) -> None:
        """quasi_static: solve the last step again when the temperature has changed since (a step takes the temperature
        at its start) and replace its probe samples. Nothing in the steps with inertia: a static solve would drop their
        motion."""
        if not (self.stepping and self._solved and self.temperature.changed) or self.dynamic:
            return
        self._static_solve(self.time)
        self._record_probes(self.time, True)


def end_vectors(resultants) -> tuple:
    """(columns, values (m, 6)) of the element vectors on the space-frame local dofs (12 per element): axial, theta_y,
    theta_z at the start (-) and the end (+)."""
    return (0, 4, 5, 6, 10, 11), np.concatenate([-resultants, resultants], axis=1)


def material_cells(domain, name, key):
    """Float64 host values of a MaterialGrid array at an index key, 0 when no material sets it (not allocated)."""
    materials = domain.materials
    if name not in materials.property_names():
        return np.zeros(1)
    return np.asarray(to_host(getattr(materials, name)[key]), dtype=np.float64)
