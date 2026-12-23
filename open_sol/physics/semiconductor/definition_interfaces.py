"""Model-layer feature of the heterointerface transport of drift_diffusion (tensor meshes): thermionic_emission
(Richardson-velocity flux across a band edge step instead of the graded-band Scharfetter-Gummel term); imported by
definition.py."""
from ...core.constants import TENSOR_MESH
from ...model.schema import FeatureType, Param

THERMIONIC_FEATURE_TYPE = 'thermionic_emission'
SILICON_RICHARDSON = (1.12e6, 3.2e5)   # A*_n, A*_p [A/(m^2 K^2)]: 112 and 32 A/(cm^2 K^2)


def _apply_thermionic(ctx, solver, feature_spec, values, selection):
    solver.set_thermionic_emission(ctx.domain_mask(selection.entities), values['richardson_n'],
                                   values['richardson_p'])


THERMIONIC_FEATURE = FeatureType(
    THERMIONIC_FEATURE_TYPE, 'Thermionic emission', 'domain_condition', 'domain',
    params=(Param('richardson_n', 'float', SILICON_RICHARDSON[0], label='Electron Richardson constant',
                  unit='A/(m^2 K^2)', min=0.0, min_exclusive=True,
                  help='A*_n = 4 pi q m_n k^2 / h^3 = 1.2017e6 x m_n / m_0; silicon 1.12e6 (112 A/(cm^2 K^2)), GaAs '
                       '8e4. Taken on the barrier side of each interface.',
                  tip='Richardson constant of the electrons; sets how fast they cross the barrier.'),
            Param('richardson_p', 'float', SILICON_RICHARDSON[1], label='Hole Richardson constant',
                  unit='A/(m^2 K^2)', min=0.0, min_exclusive=True,
                  help='A*_p; silicon 3.2e5 (32 A/(cm^2 K^2)), GaAs 7.4e5.',
                  tip='Richardson constant of the holes.')),
    summary='Carriers cross an abrupt heterojunction by thermionic emission over the band offset instead of drifting '
            'through a graded band (HBTs, HEMTs, barrier layers).',
    description='On every face between two free semiconductor cells of the selection whose band edge steps (another '
                'material: chi, E_g; per carrier), the Scharfetter-Gummel face current is replaced by the thermionic '
                'emission flux F = v (n_1 exp(-dE / kT) - n_2) from the low side 1 over the barrier side 2 (dE the '
                'energy step between the two cell centres: band offset plus the potential difference), v = A* T^2 / '
                '(q N_c) the Richardson velocity of the barrier side (holes: A*_p, N_v); zero at a flat quasi-Fermi '
                'level, with the exact Jacobian (Fermi-Dirac degeneracy included). The face resistance V_T / (q v n_2) '
                'replaces the drift-diffusion of the two half cells next to the face, so those cells should be thin '
                'against the bulk resistance (D / h >> v). Faces touching an ohmic contact keep Scharfetter-Gummel. '
                'A coupled lattice temperature (heat): the flux of each direction at the temperature of the side it '
                'leaves; the 300 K band edges decide which faces are interfaces. '
                "Needs band_model 'band_edges' (validation error otherwise); tensor meshes (2D and 3D) only: on "
                'triangles a node sits on the interface (no face across it). No tunnelling through the barrier.',
    apply=_apply_thermionic, grids=(TENSOR_MESH,))
