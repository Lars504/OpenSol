"""Renderer of em_fdfd_3d on a 'tetrahedra' mesh: the FDFDRenderer3D field names sampled at points
(sample(component, points): Re / Im / modulus of E and H, e_abs, e_intensity, h_abs, w_e, eps_r and absorbed_power
per element; NaN outside the mesh), the Session's tetrahedron reads; device_field = the values at the element
centroids; the inverse design fields design_density / eps_sensitivity (DESIGN_FIELD_INFOS) per element."""
import re
from dataclasses import replace

import numpy as np

from ...core.backend import to_host
from ...core.constants import EPS0
from ...core.renderer import FieldInfo, PhysicsRenderer
from ...model.schema import FREQUENCY_DOMAIN_STUDY, OPTIMIZATION_STUDY
from .mode_ports3d import axis_permittivity
from .renderer_fdfd3d import FDFDRenderer3D

_COMPONENT_INDEX = {'x': 0, 'y': 1, 'z': 2}
# inverse design on tetrahedra (fem_solver3d.add_design_region / solve_design), per element: rho_bar of the design
# regions (0 elsewhere), and dJ/d eps_r per element volume of the last design solve (J in the objectives' unit: W for
# port power, so W/m^3; a field_intensity objective gives V^2/m^2 per m^3). Only the tetrahedral renderer reads them
# (the Yee path solves no driven or optimization study); definition_fdfd3d lists them as output fields
DESIGN_FIELD_INFOS = {
    'design_density': FieldInfo('design_density', 'Design density', unit='1', cmap='YlOrBr',
                                requires_study=(FREQUENCY_DOMAIN_STUDY, OPTIMIZATION_STUDY)),
    'eps_sensitivity': FieldInfo('eps_sensitivity', 'Objective sensitivity dJ/d eps_r', unit='W/m^3', signed=True,
                                 cmap='RdBu_r', parity='even', requires_study=OPTIMIZATION_STUDY),
}


class FEMRenderer3D(PhysicsRenderer):
    """Point samples of a FEMResonancePhysics3D's shown field (selected resonance or driven column; zeros before a
    solve) and its eps_r."""

    name = 'em'
    field_infos = {name: replace(info, label=re.sub(r' \(\+[^)]*\)', '', info.label), staggered='')
                   for name, info in FDFDRenderer3D.field_infos.items()} | DESIGN_FIELD_INFOS

    def __init__(self, physics):
        self.em = physics
        self.domain = physics.domain

    def device_field(self, component):
        """float32 run-backend (n_elements,) values at the element centroids (not a window image)."""
        values = self.sample(component, self.domain.host_centroids(clamp_to_physical=False))
        return self.domain.xp.asarray(values, dtype=np.float32)

    def sample(self, component, points) -> np.ndarray:
        """Host float64 (p,) values of `component` at points (p, 3) [m]; NaN outside the mesh."""
        self.field_info(component)
        elements, reference = self.domain.locate(points)   # remembered per point set by the domain
        inside = elements >= 0
        element = np.maximum(elements, 0)
        if component == 'eps_r':
            return np.where(inside, self._host('eps_r')[element], np.nan)
        if component == 'absorbed_power':   # element-exact density of the shown driven column (fem_absorption3d)
            density = self.em.shown_absorbed
            if density is None:
                return np.where(inside, 0.0, np.nan)
            return np.where(inside, density[element].astype(np.float64), np.nan)
        if component == 'design_density':
            return np.where(inside, self.em.design_density()[element].astype(np.float64), np.nan)
        if component == 'eps_sensitivity':
            density = np.asarray(to_host(self.em.eps_sensitivity().density), dtype=np.float64)
            return np.where(inside, density[element], np.nan)
        if not self.em.has_shown_field:
            return np.where(inside, 0.0, np.nan)
        fields = self.em.fem.fields_located(elements, reference)
        if component in ('e_abs', 'e_intensity', 'h_abs'):
            intensity = np.sum(np.abs(fields['h' if component == 'h_abs' else 'e']) ** 2, axis=1)
            return intensity if component == 'e_intensity' else np.sqrt(intensity)
        if component == 'w_e':
            materials = self.domain.materials
            eps = np.stack([to_host(axis_permittivity(materials, axis))[element].astype(np.float64)
                            for axis in range(3)], axis=1)
            energy = np.sum(eps * np.abs(fields['e']) ** 2, axis=1)
            tensors = self.em.fem.element_tensors(self.em.fem.omega)
            if tensors is not None:   # Re(E^H T E) of the off-diagonal terms (fem_tensor3d header)
                energy = energy + tensors.quadratic(element, fields['e'])
            return np.where(inside, 0.25 * EPS0 * energy, np.nan)
        name, _, part = component.rpartition('_')
        values = fields[name[0]][:, _COMPONENT_INDEX[name[1]]]
        return {'re': values.real, 'im': values.imag, 'abs': np.abs(values)}[part].astype(np.float64)

    def _host(self, name):
        return np.asarray(to_host(getattr(self.domain.materials, name)), dtype=np.float64)
