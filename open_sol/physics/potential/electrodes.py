"""Floating / charge / current-driven held regions on element meshes (FEMPotentialPhysics on triangles,
FEMPotentialPhysics3D on tetrahedra): each region is one equipotential electrode whose dofs are tied (+1) to a root
dof (system.add_periodic_pairs; a dof of two electrodes raises through fem.periodic_constraints.electrode_pairs), so
the factorised operator carries one unknown for it and one solve is exact (no unit solves, unlike the superposition
of solver.py on tensor meshes). Its flux target (drawn half: terminal_network.mirror_drawn by the region's mirror
factor; per radian on (r, z); floating 0) is a load on one free member of its class (P^T sums the class), its
potential the value of that member, its flux the applied load plus the class residual of the last solve. Host numpy."""
import math
from dataclasses import dataclass

import numpy as np

from ...fem.diffusion import robin_assembled
from ...fem.periodic_constraints import electrode_pairs
from .solver import HELD_DRIVES
from .terminal_network import mirror_drawn


def check_drive_region(region, kind, label) -> None:
    """ValueError unless `region` (FEMHeldRegion / FEMHeldRegion3D) is a valid non-voltage drive of `kind`: a drive of
    HELD_DRIVES[kind] other than 'voltage', a finite target (floating: 0), no Stern layer and no held outline / element
    condition of its own (its dofs are tied, not held)."""
    drives = HELD_DRIVES[kind][1:]
    name = region.name
    if region.drive not in drives:
        raise ValueError(f"{label}: region '{name}' needs a drive of {drives} here, got {region.drive!r} (voltage "
                         'regions: add_held_region)')
    target = float(region.target)
    if not math.isfinite(target):
        raise ValueError(f"{label}: region '{name}': target must be finite, got {region.target!r}")
    if region.drive == 'floating' and target != 0.0:
        raise ValueError(f"{label}: region '{name}': a floating region has target 0 (use drive charge / current for "
                         f'{target!r})')
    region.target = target
    if region.stern_capacitance > 0.0:
        raise ValueError(f"{label}: region '{name}': drive {region.drive} takes no Stern layer (its potential is "
                         'solved, not set)')
    if region.outline is not None or region.hold is not None:
        raise ValueError(f"{label}: region '{name}': a floating / charge / current-driven region holds no outline or "
                         'element condition (its dofs are tied by add_drive_region)')


def has_voltage_reference(system, outline_conditions) -> bool:
    """True when something fixes the potential level besides the tied electrodes: a held element region or fixed dof
    (voltage terminals, the infinite-element surface), a Dirichlet or Robin outer face / outline / interface (drive
    faces are Neumann 0), a volumetric loss (a linear electrolyte), an antiperiodic tie or an anchoring BEM exterior
    (3D: ground at infinity; fem.bem_coupling)."""
    if system.held or any(len(entry[0]) for entry in system.fixed_dofs) or system.loss_coefficient.any():
        return True
    if system.exterior is not None and system.exterior.anchors:
        return True
    if system.periodic is not None and system.periodic.antiperiodic:
        return True
    conditions = [condition for condition, _ in system.face_conditions.values()]
    conditions += [entry[1] for entry in outline_conditions]
    return any(condition.kind == 'dirichlet' or robin_assembled(condition) for condition in conditions)


def _members(sorted_ids, ids) -> np.ndarray:
    """Bool per id of `ids`: present in the ascending int64 `sorted_ids`."""
    if not sorted_ids.size:
        return np.zeros(ids.shape, dtype=bool)
    position = np.minimum(np.searchsorted(sorted_ids, ids), sorted_ids.size - 1)
    return sorted_ids[position] == ids


@dataclass(eq=False)
class _Electrode:
    region: object
    dofs: np.ndarray      # sorted int64 full-mesh dofs of the electrode (tied to one root)
    conditions: dict      # outer face -> the EdgeCondition the drive set there (no other condition may replace it)
    load_dof: int = -1    # full id of the free member carrying the load (per assembly, place)
    column: int = -1      # reduced column of its class (per assembly)
    sign: float = 1.0     # sign of load_dof relative to its class root
    factor: float = 1.0   # mirror factor of the region (place)
    applied: float = 0.0  # drawn-half load of the last solve [flux_unit; per radian on (r, z)]


class ElectrodeTies:
    """The tied electrodes of one FEM potential solver: add (ties at build), place (after every assembly: the class
    column and load member, refusals), load (the extra load of a solve), flux / potential of a region."""

    def __init__(self, label):
        self.label = label     # callable -> the solver label of messages
        self.entries = []

    def __bool__(self) -> bool:
        return bool(self.entries)

    def entry(self, region) -> _Electrode:
        for entry in self.entries:
            if entry.region is region:
                return entry
        raise ValueError(f"{self.label()}: region '{region.name}' was not added with add_drive_region")

    def add(self, system, region, dofs, surface, conditions) -> None:
        """Tie the full-mesh `dofs` of `region` (+1, system.add_periodic_pairs) to a root on its `surface` dofs (outer
        faces, outlines, interfaces, or the element set's boundary; any dof without one): a surface dof touches the
        surrounding medium, so the root stays active (3D raises for an inactive root). ValueError when a dof belongs to
        an earlier electrode (electrode_pairs) or the region has none."""
        dofs = np.unique(np.asarray(dofs, dtype=np.int64))
        electrode_pairs([entry.dofs for entry in self.entries] + [dofs],
                        names=[entry.region.name for entry in self.entries] + [region.name], label=self.label)
        surface = np.asarray(surface, dtype=np.int64)
        surface = surface[_members(dofs, surface)]
        root = int((surface if surface.size else dofs).min())
        others = dofs[dofs != root]
        if others.size:
            system.add_periodic_pairs(others, np.full(others.size, root, dtype=np.int64), 1.0)
        self.entries.append(_Electrode(region, dofs, dict(conditions)))

    def place(self, system, mirror_factor) -> None:
        """After an assembly: per electrode the reduced column of its class, a free member for the load and the
        region's mirror factor. ValueError when an electrode is fixed (shares a dof with a held condition, or a zero
        class of an antiperiodic cut), has no active dof, or shares its class with another electrode (periodic
        images)."""
        label = self.label()
        free, fixed = system.free_ids(), system.fixed_ids()
        reduction = system.reduction
        owners = {}
        for entry in self.entries:
            region = entry.region
            what = f"{label}: region '{region.name}' (drive {region.drive})"
            if _members(fixed, entry.dofs).any():
                periodic = system.periodic
                tied = _members(periodic.tied, entry.dofs) if periodic is not None else None
                if tied is not None and tied.any() and periodic.zero_of[
                        np.searchsorted(periodic.tied, entry.dofs[tied])].any():
                    raise ValueError(f'{what} lies on an antiperiodic cut: its image is minus itself, so its potential '
                                     'is forced to 0 V. Use drive voltage there, or move it off the cut')
                raise ValueError(f'{what} shares a mesh dof with a held condition (a voltage / terminal feature, a '
                                 'Dirichlet face or the infinite-element surface): touching conductors are one, so it '
                                 'would be shorted to it. Separate them, or make it a voltage drive')
            member = _members(free, entry.dofs)
            if not member.any():
                raise ValueError(f'{what} has no dof in a conducting window element')
            ids = entry.dofs[member]
            position = np.searchsorted(free, ids)
            columns = position if reduction is None else reduction.column[position]
            column = int(columns[0])
            if (columns != column).any():
                raise RuntimeError(f'{what}: its dofs are not one tie class (the electrode ties were lost)')
            if column in owners:
                raise ValueError(f"{what} and region '{owners[column]}' are one conductor (tied through a periodic "
                                 'condition): select them as one feature')
            owners[column] = region.name
            entry.load_dof, entry.column = int(ids[0]), column
            entry.sign = 1.0 if reduction is None else float(reduction.sign[position[0]])
            entry.factor = float(mirror_factor(region))

    def load(self, system, per_radian) -> object:
        """Full-numbering extra load of the next solve (None when every target is 0): each region's drawn-half target
        / per_radian (ring_angle on (r, z), else 1) on its load member; records it for flux. ValueError when a later
        feature re-set an outer face of an electrode."""
        extra = None
        for entry in self.entries:
            region = entry.region
            if entry.load_dof < 0:
                raise RuntimeError(f"{self.label()}: region '{region.name}' needs an assembly first")
            for face, condition in entry.conditions.items():
                if system.face_conditions[face][0] is not condition:
                    raise ValueError(f"{self.label()}: outer face {face} of region '{region.name}' (drive "
                                     f'{region.drive}) was re-set by a later feature: an electrode face takes no other '
                                     'condition (remove it from the other selection)')
            entry.applied = float(mirror_drawn([region.target], [entry.factor])[0]) / per_radian
            if entry.applied != 0.0:
                if extra is None:
                    extra = np.zeros(system.values.size)
                extra[entry.load_dof] += entry.applied
        return extra

    def unit_load(self, system, region, per_radian) -> np.ndarray:
        """Full-numbering extra load of a unit drawn-half flux [flux_unit; whole ring on (r, z)] into `region` alone,
        placed as load() places a target (on its load member, / per_radian): terminal_matrix's tied columns. Its
        conjugate potential is potential(system, region)."""
        entry = self.entry(region)
        if entry.load_dof < 0:
            raise RuntimeError(f"{self.label()}: region '{region.name}' needs an assembly first")
        extra = np.zeros(system.values.size)
        extra[entry.load_dof] = 1.0 / per_radian
        return extra

    def flux(self, system, region) -> float:
        """Drawn-half flux [flux_unit; per radian on (r, z)] the region sends into the domain in the last solve: the
        applied load + the signed class residual (the target to the solver tolerance)."""
        entry = self.entry(region)
        return entry.sign * system.class_reaction(entry.column) + entry.applied

    def potential(self, system, region) -> float:
        """The region's solved unknown (field - reference value) of the last solve."""
        entry = self.entry(region)
        if entry.load_dof < 0:
            raise RuntimeError(f"{self.label()}: the voltage of '{region.name}' needs a solve first")
        return float(system.values[entry.load_dof])
