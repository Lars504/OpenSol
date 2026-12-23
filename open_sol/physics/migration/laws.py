"""Material laws of electromigration: material vocabulary (MIGRATION_SCHEMA), atomic mobility and driving gradient.

Model: M. A. Korhonen, P. Borgesen, K. N. Tu, C.-Y. Li, J. Appl. Phys. 73, 3790 (1993), doi 10.1063/1.354073: atoms
that arrive in or leave a confined metal change its hydrostatic stress sigma (tension > 0) by -B per relative change of
the number of atoms, B the effective modulus of the metal in its surroundings (not the bulk modulus of the metal).

Signs. The force on an atom is

    f = Omega grad sigma - e Z* E - (Q* / T) grad T,

Omega the atomic volume. Z* > 0: the electron wind pushes atoms against the field E (along the electron flow, against
the current density j = E / rho). Q* > 0: atoms move from hot to cold. Atoms always move towards tension. With the
mobility D / (k T), D = D_0 exp(-E_a / (k T)), and 1 / Omega atoms per volume, the atom flux [1/(m^2 s)] is

    J = (m / Omega) (grad sigma - F),   F = e Z* E / Omega + Q* grad T / (Omega T),   m = D Omega / (k T).

F is the stress gradient at which the atoms stand still: tension at the end the current flows to (the cathode end, where
the electrons enter the metal) and at the hot end. In a blocked line of length L with one E, sigma differs by e Z* rho
j L / Omega between the ends (I. A. Blech, J. Appl. Phys. 47, 1203 (1976): below a critical product j L nothing is
lost).

Host numpy only, energies in eV. No material constants are built in: published values of D_0, E_a, Z*, Q* and B of
copper and aluminium scatter widely with the path the atoms take (grain boundary, cap interface, bulk) and the
surroundings."""
import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, K_B

DIFFUSIVITY, DIFFUSION_ENERGY = 'atom_diffusivity', 'atom_diffusion_energy'
ATOMIC_VOLUME, MODULUS = 'atomic_volume', 'migration_modulus'
EFFECTIVE_CHARGE, HEAT_OF_TRANSPORT = 'effective_charge_number', 'heat_of_transport'
# MaterialGrid arrays; diffusivity, atomic volume and modulus 0 = no migration in the material (a blocking wall)
MIGRATION_SCHEMA = {DIFFUSIVITY: 0.0, DIFFUSION_ENERGY: 0.0, ATOMIC_VOLUME: 0.0, MODULUS: 0.0, EFFECTIVE_CHARGE: 0.0,
                    HEAT_OF_TRANSPORT: 0.0}
REQUIRED = (DIFFUSIVITY, ATOMIC_VOLUME, MODULUS)   # all of them or none
SIGNED = (EFFECTIVE_CHARGE, HEAT_OF_TRANSPORT)


def mobility(prefactor, energy, atomic_volume, temperature):
    """m = D_0 exp(-E_a / (k T)) Omega / (k T) [m^2/(s Pa)]; the stress diffusivity is kappa = B m."""
    thermal = K_B * temperature
    return prefactor * np.exp(-energy * ELEMENTARY_CHARGE / thermal) * atomic_volume / thermal


def driving_gradient(laws, moves, field, temperature, temperature_gradient):
    """F [Pa/m] (n, d) of the module header on the elements `moves` (0 elsewhere), or None without any drive: laws the
    per-element material arrays, field E [V/m] and temperature_gradient [K/m] (n, d) or None, temperature [K]."""
    if field is None and temperature_gradient is None:
        return None
    volume = np.where(moves, laws[ATOMIC_VOLUME], 1.0)
    drive = 0.0
    if field is not None:
        drive = (laws[EFFECTIVE_CHARGE] * ELEMENTARY_CHARGE / volume)[:, None] * field
    if temperature_gradient is not None:
        drive = drive + (laws[HEAT_OF_TRANSPORT] * ELEMENTARY_CHARGE / (volume * temperature))[
            :, None] * temperature_gradient
    return np.where(moves[:, None], drive, 0.0)
