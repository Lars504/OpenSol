"""Current shells of the potential types on element meshes (solver side; the feature is definition_shells.py): a thin
conducting / dielectric shell of thickness d on mesh facets (2D edges, 3D faces; outer or interior) carrying current
along itself, the tangential term int_S h grad_t V . grad_t v dS of the traces beside it (fem.surface_stiffness). h is
a sheet coefficient (the film's thickness integrated): electric_currents the sheet conductance G_s = sum d_i sigma_i
[S], electrostatics C_s = eps0 sum d_i eps_i [F], electric_currents_ac G_s + j omega C_s, electric_currents_transient
G_s in the conduction and C_s in the capacitance operator. A contact layer (contact_layers.py) is the normal-direction
film (a jump across the facets), a shell the tangential one; both may lie on the same facets (the shell then acts on
the two doubled traces as a film whose potential is linear across its thickness: fem.surface_stiffness). Here: the
runtime CurrentShell, coefficient and facet checks, the DC mixin (FEMPotentialMixin) and ShellHost (the shared part
of PotentialACFEMPhysics and PotentialTransientFEMPhysics). Host numpy; imports no model layer."""
# Conventions:
# - Loss / energy: the shell's quadratic form u^H K u per facet (fem.surface_stiffness.shell_facet_power), whole device
#   (DC: per metre planar, whole rings axisymmetric, x the mirror factor of its nodes; AC / transient: x scale).
# - Heat: the conductance part of the loss is put into q_joule of the elements beside the shell (half to each side of
#   an interior facet; density = facet power / element measure), so every heat coupling reading q_joule (or the
#   transient loss window) carries it and the integral of q_joule stays the joule_loss total. DC 2D: the elements
#   under a shell on an insulator are carriers (fem.diffusion: in the map, no term of their own), their measure kept.
# - A shell on a model mirror plane (DC) or touching an infinite-element layer: refused (its image is itself / the
#   stretch does not map it).
from dataclasses import dataclass

import numpy as np

from ...fem.surface_stiffness import (facet_sides, facet_stiffness_blocks, shell_element_power, shell_facet_power,
                                      shell_matrix, shell_traces)
from .contact_layers import facet_nodes

# scalar prefixes of the DC types: <prefix><feature>
DC_SHELL_SCALAR_PREFIXES = {'currents': 'shell_loss_', 'electrostatics': 'shell_energy_'}
SHELL_SCALAR_KEYS = ('loss', 'energy')   # AC / transient: <feature>_<key>
SHELL_SCALAR_UNITS = ('W', 'J')


@dataclass(eq=False)
class CurrentShell:
    """Runtime of a current_shell feature: sorted int64 mesh facets (2D edges, 3D faces), its sheet conductance G_s
    [S] and capacitance C_s [F] (a number or one per mesh facet, real >= 0; the DC kinds read one: G_s for
    electric_currents, C_s for electrostatics) and, DC, the fem.diffusion add_shell handle."""
    name: str
    facets: np.ndarray
    conductance: object = 0.0
    capacitance: object = 0.0
    handle: int | None = None

    @property
    def n_facets(self) -> int:
        return int(self.facets.size)


def checked_sheet_coefficient(value, label):
    """A sheet coefficient checked: a number (float) or one per mesh facet (float64 array), real, finite and >= 0
    (ValueError otherwise; callables are not taken: the feature gives numbers)."""
    if callable(value):
        raise ValueError(f'{label}: a shell coefficient is a number or one value per mesh facet')
    array = np.asarray(value)
    if (np.iscomplexobj(array) or not np.issubdtype(array.dtype, np.number)
            or not (np.isfinite(array).all() and (array >= 0.0).all())):
        raise ValueError(f'{label}: a shell coefficient must be real, finite and >= 0')
    return float(array) if array.ndim == 0 else array.astype(np.float64)


def is_zero(coefficient) -> bool:
    return not np.asarray(coefficient).any()


def make_current_shell(mesh, name, facets, window, conductance, capacitance, label) -> CurrentShell:
    """CurrentShell on unique mesh facets with checked coefficients; ValueError for no facet, a facet with no window
    element beside it, or both coefficients 0."""
    facets = np.unique(np.asarray(facets, dtype=np.int64).reshape(-1))
    if not facets.size:
        raise ValueError(f'{label}: the selection holds no mesh facet (select object outlines / outer faces)')
    pairs = facet_sides(mesh, facets)
    beside = ((pairs >= 0) & np.asarray(window, dtype=bool)[np.maximum(pairs, 0)]).any(axis=1)
    if not beside.all():
        raise ValueError(f'{label}: {int((~beside).sum())} shell facet(s) have no window element beside them (outside '
                         'the modelled region)')
    conductance = checked_sheet_coefficient(conductance, f'{label} conductance')
    capacitance = checked_sheet_coefficient(capacitance, f'{label} capacitance')
    if is_zero(conductance) and is_zero(capacitance):
        raise ValueError(f'{label}: a shell needs a sheet conductance or capacitance > 0')
    return CurrentShell(name, facets, conductance, capacitance)


def refuse_shell_layer(shells, mesh, mapping, label) -> None:
    """ValueError when a shell's facet touches the infinite-element layer or the elements beyond it."""
    off = mapping.layer | mapping.outside
    for shell in shells:
        pairs = facet_sides(mesh, shell.facets)
        if off[pairs[pairs >= 0]].any():
            raise ValueError(f"{label}: current shell '{shell.name}' touches the infinite-element layer (the stretch "
                             'does not map shells): keep shells inside the modelled region')


# ---- DC (FEMPotentialMixin) ----
class DCShellMixin:
    """Current shells of FEMPotentialMixin (fem.diffusion add_shell on its system). The host gives kind, spec, name,
    domain, system, axisymmetric, mirror_faces, _axes, _plane_tolerance, _film_map(), _ring_scale(),
    _mirror_factor_of(points) and initialises current_shells = [] (_init_potential)."""

    def add_current_shell(self, name, facets, conductance=0.0, capacitance=0.0) -> CurrentShell:
        """A thin shell on mesh facets (2D edges, 3D faces; outer or interior): the tangential term h grad_t V .
        grad_t v with h = conductance G_s [S] (electric_currents, > 0) or capacitance C_s [F] (electrostatics, > 0),
        the other one 0 (a number or one per mesh facet). Over an insulator (unsolved elements) the shell carries the
        current alone (fem.diffusion carriers). A shell lying on a model mirror plane: ValueError. Returns the
        CurrentShell (its loss / energy: current_shell_value)."""
        label = f"{self.spec.label} '{self.name}' current shell '{name}'"
        if any(shell.name == name for shell in self.current_shells):
            raise ValueError(f'{label}: a current shell of that name exists')
        used, unused, unused_name = ((conductance, capacitance, 'capacitance') if self.kind == 'currents'
                                     else (capacitance, conductance, 'conductance'))
        if callable(unused) or np.asarray(unused).any():
            raise ValueError(f'{label}: {self.spec.label} reads one coefficient; the {unused_name} must be 0')
        system = self.system
        shell = make_current_shell(self.domain.mesh, name, facets, system.window_elements,
                                   used if self.kind == 'currents' else 0.0,
                                   used if self.kind != 'currents' else 0.0, label)
        coefficient = self._shell_coefficient(shell)
        if not (np.asarray(coefficient) > 0.0).all():
            raise ValueError(f'{label}: the sheet coefficient must be > 0')
        self._refuse_mirror_shell(shell, label)
        shell.handle = system.add_shell(shell.facets, coefficient)
        self.current_shells.append(shell)
        self._source_dirty = True
        return shell

    def current_shell(self, name) -> CurrentShell:
        for shell in self.current_shells:
            if shell.name == name:
                return shell
        raise KeyError(f"{self.spec.label} '{self.name}' has no current shell '{name}'")

    def _shell_coefficient(self, shell):
        return shell.conductance if self.kind == 'currents' else shell.capacitance

    def _refuse_mirror_shell(self, shell, label) -> None:
        """ValueError when a shell facet lies in a model mirror plane (its image would be itself)."""
        if not self.mirror_faces:
            return
        mesh = self.domain.mesh
        points = mesh.points[facet_nodes(mesh, shell.facets)]   # (k, corners, d)
        window = mesh.window
        dimensions = len(self._axes)
        low, high = window[:dimensions], window[dimensions:]
        tolerance = self._plane_tolerance * max(hi - lo for lo, hi in zip(low, high))
        for mirror in self.mirror_faces:
            axis = self._axes.index(mirror[0])
            plane = low[axis] if mirror.endswith('lo') else high[axis]
            if (np.abs(points[..., axis] - plane) <= tolerance).all(axis=1).any():
                raise ValueError(f"{label}: lies in the model mirror plane '{mirror}' (its image is itself): model the "
                                 'full shell without the mirror, or move it off the plane')

    def _shell_facet_powers(self, shell) -> tuple:
        """(ShellTraces, (k,) float64 V^T K V per facet) of a shell at the last solve (fem.surface_stiffness.
        shell_facet_power)."""
        traces, blocks = self.system.shell_parts(shell.handle)
        _, values = self._film_map()
        return traces, shell_facet_power(traces, blocks, values)

    def current_shell_value(self, shell) -> float:
        """Loss int G_s |grad_t V|^2 dS [W/m planar, W axisymmetric / 3D] (electric_currents) or stored energy int C_s
        |grad_t V|^2 / 2 dS [J/m | J] (electrostatics) of a shell at the last solve; whole rings when axisymmetric, x
        the mirror factor of its nodes (the unfolded shell)."""
        if self.system.n_solves == 0:
            raise RuntimeError(f"{self.spec.label} '{self.name}': current shell '{shell.name}' needs a solve first")
        _, power = self._shell_facet_powers(shell)
        mesh = self.domain.mesh
        factor = self._ring_scale() * self._mirror_factor_of(mesh.points[facet_nodes(mesh, shell.facets).ravel()])
        return factor * float(power.sum()) * (1.0 if self.kind == 'currents' else 0.5)

    def _shell_scalars(self) -> dict:
        prefix = DC_SHELL_SCALAR_PREFIXES[self.kind]
        return {f'{prefix}{shell.name}': self.current_shell_value(shell) for shell in self.current_shells}

    def _shell_heat(self, measure) -> np.ndarray | None:
        """(n_elements,) loss density [W/m^3] of the shells put into the elements beside them (module header), measure
        the element measures of q_joule (element_integrals; 3D elements no conduction solves: their volumes); None
        without shells or for electrostatics."""
        if self.kind != 'currents' or not self.current_shells:
            return None
        n_elements = self.domain.mesh.n_elements
        power = np.zeros(n_elements)
        for shell in self.current_shells:
            traces, facet_power = self._shell_facet_powers(shell)
            power += shell_element_power(traces, facet_power, n_elements)
        heated = power != 0.0
        measure = np.asarray(measure, dtype=np.float64)
        missing = heated & ~(measure > 0.0)
        if missing.any():
            if self.domain.mesh.points.shape[1] != 3:
                raise RuntimeError(f"{self.spec.label} '{self.name}': a shell heats an element outside the solved map")
            measure = measure.copy()
            measure[missing] = self.domain.mesh.volumes(np.flatnonzero(missing))
        return np.where(heated, power / np.where(heated, measure, 1.0), 0.0)


# ---- AC / transient (ShellHost) ----
class ShellHost:
    """Current shells of PotentialACFEMPhysics / PotentialTransientFEMPhysics. The host gives domain, dofs (the
    full, possibly film-split map), window, dimensions, axisymmetric, _post_degree, _host_dirty, _label() and
    _infinite (OpenBoundaryHost); it calls _init_shells in prepare and _shell_matrices in its host build. Shells do not
    renumber: they may be added any time (the host is rebuilt)."""

    def _init_shells(self) -> None:
        self.current_shells = []
        self._shells_kept = None   # (dofs, parts [(traces, G blocks | None, C blocks | None)], (K_G, K_C), measure)

    def add_current_shell(self, name, facets, conductance=0.0, capacitance=0.0) -> CurrentShell:
        """A thin shell on mesh facets (2D edges, 3D faces; outer or interior) with the sheet conductance G_s [S] and
        capacitance C_s [F] (numbers or one per mesh facet, real >= 0, not both 0): the tangential term (G_s + j omega
        C_s) (AC) / G_s and C_s (transient). Returns the CurrentShell."""
        label = f"{self._label()} current shell '{name}'"
        if any(shell.name == name for shell in self.current_shells):
            raise ValueError(f'{label}: a current shell of that name exists')
        shell = make_current_shell(self.domain.mesh, name, facets, self.window, conductance, capacitance, label)
        self.current_shells.append(shell)
        self._shells_kept = None
        self._host_dirty = True
        return shell

    def current_shell(self, name) -> CurrentShell:
        for shell in self.current_shells:
            if shell.name == name:
                return shell
        raise KeyError(f"{self._label()} has no current shell '{name}'")

    def _shell_parts(self):
        """The kept shell terms on the current map (rebuilt when the map object changes: a contact-layer split); None
        without shells."""
        if not self.current_shells:
            return None
        dofs = self.dofs
        kept = self._shells_kept
        if kept is not None and kept[0] is dofs:
            return kept
        from ...fem.assembly import pattern_sum
        infinite = getattr(self, '_infinite', None)
        if infinite is not None:
            refuse_shell_layer(self.current_shells, self.domain.mesh, infinite, self._label())
        parts, conduction, capacitance = [], [], []
        for shell in self.current_shells:
            traces = shell_traces(dofs, shell.facets, self.window, self.window)
            blocks = [None if is_zero(coefficient) else
                      facet_stiffness_blocks(dofs, shell.facets, coefficient, axisymmetric=self.axisymmetric)
                      for coefficient in (shell.conductance, shell.capacitance)]
            parts.append((traces, *blocks))
            zero = next(block for block in blocks if block is not None) * 0.0   # explicit zeros: one pattern
            conduction.append(shell_matrix(dofs, traces, zero if blocks[0] is None else blocks[0]))
            capacitance.append(shell_matrix(dofs, traces, zero if blocks[1] is None else blocks[1]))
        elements = np.unique(np.concatenate([traces.elements[traces.elements >= 0] for traces, _, _ in parts]))
        measure = np.zeros(self.domain.mesh.n_elements)
        from .solver_ac_fem import element_rule_values
        _, weights = element_rule_values(dofs, (np.zeros(dofs.n_dofs),), elements, self._post_degree,
                                         self.dimensions, self.axisymmetric)
        measure[elements] = weights.sum(axis=1)
        self._shells_kept = (dofs, parts, (pattern_sum(conduction), pattern_sum(capacitance)), measure)
        return self._shells_kept

    def _shell_matrices(self):
        """(K_G, K_C) real CSRs (n_dofs, n_dofs) of every shell's tangential term (one pattern), None without
        shells."""
        kept = self._shell_parts()
        return None if kept is None else kept[2]

    def _shell_powers(self, shell_index, values) -> tuple:
        """(traces, facet power of G_s (k,) | None, of C_s | None) of a shell at the dof values `values`."""
        traces, conduction, capacitance = self._shell_parts()[1][shell_index]
        return traces, *(None if blocks is None else shell_facet_power(traces, blocks, values)
                         for blocks in (conduction, capacitance))

    def current_shell_values(self, shell, values, mean_square=1.0) -> tuple:
        """(loss [W] int G_s |grad_t V|^2 dS, stored energy [J] int C_s |grad_t V|^2 / 2 dS) x mean_square (AC: the
        time average of peak phasors 1 / 2) of a shell at the dof values `values`; whole device (x scale)."""
        _, conduction, capacitance = self._shell_powers(self.current_shells.index(shell), values)
        factor = self.scale * mean_square
        return (0.0 if conduction is None else factor * float(conduction.sum()),
                0.0 if capacitance is None else 0.5 * factor * float(capacitance.sum()))

    def current_shell_results(self, shell) -> tuple:
        """current_shell_values at the last solve / accepted state (AC: time averages of the peak phasors)."""
        mean_square = self._mean_square() if hasattr(self, '_mean_square') else 1.0
        return self.current_shell_values(shell, self.values, mean_square)

    def _shell_scalars(self, values, mean_square=1.0) -> dict:
        result = {}
        for shell in self.current_shells:
            result.update({f'{shell.name}_{key}': value for key, value in
                           zip(SHELL_SCALAR_KEYS, self.current_shell_values(shell, values, mean_square))})
        return result

    def _shell_heat(self, values, mean_square=1.0) -> np.ndarray | None:
        """(n_elements,) loss density [W/m^3] of the shells' G_s at `values` put into the elements beside them (module
        header) x mean_square; None without a conducting shell."""
        kept = self._shell_parts()
        if kept is None:
            return None
        n_elements = self.domain.mesh.n_elements
        power = np.zeros(n_elements)
        conducting = False
        for index in range(len(self.current_shells)):
            traces, conduction, _ = self._shell_powers(index, values)
            if conduction is not None:
                conducting = True
                power += shell_element_power(traces, conduction, n_elements)
        if not conducting:
            return None
        measure = kept[3]
        heated = power != 0.0
        return mean_square * np.where(heated, power / np.where(heated & (measure > 0.0), measure, 1.0), 0.0)


__all__ = ('CurrentShell', 'DCShellMixin', 'DC_SHELL_SCALAR_PREFIXES', 'SHELL_SCALAR_KEYS', 'SHELL_SCALAR_UNITS',
           'ShellHost', 'checked_sheet_coefficient', 'make_current_shell', 'refuse_shell_layer')
