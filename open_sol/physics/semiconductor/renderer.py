"""SemiconductorRenderer (3D: SemiconductorRenderer3D, + the z components): window-shaped potential, carrier density, current, quasi-Fermi, doping and rate fields of a
DriftDiffusionPhysics."""
from dataclasses import replace

from ...core.renderer import FieldInfo, PhysicsRenderer
from .bulk_traps import SHOWN_FEATURES, trap_field_names

# parities: the insulating (even) mirror of a model's EM mirror faces (core.mirror); vectors are centre face means
SEMICONDUCTOR_FIELD_INFOS = {
    'V': FieldInfo('V', 'Electric potential', unit='V', signed=True, cmap='RdBu_r', primary=True,
                   parity='scalar'),
    'N': FieldInfo('N', 'Electron density', unit='1/m^3', cmap='viridis'),
    'P': FieldInfo('P', 'Hole density', unit='1/m^3', cmap='viridis'),
    'E_x': FieldInfo('E_x', 'Electric field x', unit='V/m', signed=True, cmap='RdBu_r', parity='polar_x'),
    'E_y': FieldInfo('E_y', 'Electric field y', unit='V/m', signed=True, cmap='RdBu_r', parity='polar_y'),
    'J_x': FieldInfo('J_x', 'Current density x', unit='A/m^2', signed=True, cmap='RdBu_r', parity='polar_x'),
    'J_y': FieldInfo('J_y', 'Current density y', unit='A/m^2', signed=True, cmap='RdBu_r', parity='polar_y'),
    'Jn_x': FieldInfo('Jn_x', 'Electron current density x', unit='A/m^2', signed=True, cmap='RdBu_r',
                      parity='polar_x'),
    'Jn_y': FieldInfo('Jn_y', 'Electron current density y', unit='A/m^2', signed=True, cmap='RdBu_r',
                      parity='polar_y'),
    'Jp_x': FieldInfo('Jp_x', 'Hole current density x', unit='A/m^2', signed=True, cmap='RdBu_r', parity='polar_x'),
    'Jp_y': FieldInfo('Jp_y', 'Hole current density y', unit='A/m^2', signed=True, cmap='RdBu_r', parity='polar_y'),
    'phi_n': FieldInfo('phi_n', 'Electron quasi-Fermi potential', unit='V', signed=True, cmap='RdBu_r',
                       parity='scalar'),
    'phi_p': FieldInfo('phi_p', 'Hole quasi-Fermi potential', unit='V', signed=True, cmap='RdBu_r',
                       parity='scalar'),
    'E_c': FieldInfo('E_c', 'Conduction band edge', unit='eV', signed=True, cmap='RdBu_r', parity='scalar'),
    'E_v': FieldInfo('E_v', 'Valence band edge', unit='eV', signed=True, cmap='RdBu_r', parity='scalar'),
    'net_doping': FieldInfo('net_doping', 'Net doping', unit='1/m^3', signed=True, cmap='RdBu_r', parity='even'),
    'space_charge': FieldInfo('space_charge', 'Space charge density', unit='C/m^3', signed=True, cmap='RdBu_r',
                              parity='scalar'),
    'recombination': FieldInfo('recombination', 'Net recombination rate', unit='1/(m^3 s)', signed=True,
                               cmap='RdBu_r', parity='even'),
    'generation': FieldInfo('generation', 'Coupled generation rate', unit='1/(m^3 s)', cmap='magma'),
    'generation_ext': FieldInfo('generation_ext', 'Applied generation rate', unit='1/(m^3 s)', cmap='magma'),
}


class SemiconductorRenderer(PhysicsRenderer):
    """Window-shaped float32 fields of a DriftDiffusionPhysics (its `fields` dict)."""

    name = 'semiconductor'
    field_infos = SEMICONDUCTOR_FIELD_INFOS

    def __init__(self, physics):
        self.physics = physics
        if physics.quantum_model is not None:
            self.field_infos = {**self.field_infos, **QUANTUM_FIELD_INFOS}
        if physics.system.geiger is not None:
            self.field_infos = {**self.field_infos, **TRIGGER_FIELD_INFOS}
        self.field_infos = {**self.field_infos, **bulk_trap_field_infos(physics.system.bulk_trap_features)}

    def device_field(self, component: str):
        self.field_info(component)
        return self.physics.fields[component][self.physics.window]

    def time_label(self):
        return f"solve {self.physics.n_solves}"


# z components of a 3D model (DriftDiffusionSystem3D; state and output fields only there)
SEMICONDUCTOR_3D_FIELD_INFOS = {
    'E_z': FieldInfo('E_z', 'Electric field z', unit='V/m', signed=True, cmap='RdBu_r', parity='polar_z'),
    'J_z': FieldInfo('J_z', 'Current density z', unit='A/m^2', signed=True, cmap='RdBu_r', parity='polar_z'),
    'Jn_z': FieldInfo('Jn_z', 'Electron current density z', unit='A/m^2', signed=True, cmap='RdBu_r',
                      parity='polar_z'),
    'Jp_z': FieldInfo('Jp_z', 'Hole current density z', unit='A/m^2', signed=True, cmap='RdBu_r', parity='polar_z'),
}


# quantum potentials of the density-gradient correction (output fields only of a physics with quantum_correction)
QUANTUM_FIELD_INFOS = {
    'Lambda_n': FieldInfo('Lambda_n', 'Electron quantum potential', unit='eV', signed=True, cmap='RdBu_r',
                          parity='scalar'),
    'Lambda_p': FieldInfo('Lambda_p', 'Hole quantum potential', unit='eV', signed=True, cmap='RdBu_r',
                          parity='scalar'),
}


# avalanche trigger probabilities (output fields only of a physics with geiger_mode)
TRIGGER_FIELD_INFOS = {
    'trigger_n': FieldInfo('trigger_n', 'Avalanche probability of an electron', unit='1', cmap='viridis',
                           parity='scalar'),
    'trigger_p': FieldInfo('trigger_p', 'Avalanche probability of a hole', unit='1', cmap='viridis', parity='scalar'),
    'trigger_pair': FieldInfo('trigger_pair', 'Avalanche probability of an electron-hole pair', unit='1',
                              cmap='viridis', parity='scalar'),
}


# charge and filling of the bulk_traps features (output fields only of a physics with them; numbered in tree order)
BULK_TRAP_FIELD_INFOS = {
    name: FieldInfo(name, {'trapped_charge': 'Trapped charge density', 'trap_filling': 'Filled share of the traps'}[
        name.rstrip('_0123456789')] + (f' of bulk traps {name[-1]}' if name[-1].isdigit() else ''),
                    unit='C/m^3' if name.startswith('trapped') else '1', signed=name.startswith('trapped'),
                    cmap='RdBu_r' if name.startswith('trapped') else 'viridis', parity='scalar')
    for name in trap_field_names(SHOWN_FEATURES)
}


def bulk_trap_field_infos(features) -> dict:
    """BULK_TRAP_FIELD_INFOS of a physics with the bulk_traps `features`, labelled with their names."""
    infos = {name: BULK_TRAP_FIELD_INFOS[name] for name in trap_field_names(len(features))}
    for name, info in infos.items():
        if name[-1].isdigit():
            owner = features[int(name[-1]) - 1].name
            infos[name] = replace(info, label=f'{info.label.partition(" of bulk")[0]} ({owner})')
    return infos


class SemiconductorRenderer3D(SemiconductorRenderer):
    """(wx, wy, wz) window fields of a 3D DriftDiffusionPhysics: the 2D vocabulary plus the z components."""

    field_infos = {**SEMICONDUCTOR_FIELD_INFOS, **SEMICONDUCTOR_3D_FIELD_INFOS}
