"""Published constants of the inelastic laws of the nonlinear solids for named alloys (INELASTIC_DATA: InelasticData
records), as the setting library_law of definition_material_laws offers them: solders SAC305 / SnAgCu and Sn63Pb37."""
# A record holds only published numbers with their source (converted to SI, the conversion written out); what is not
# known about the fit is said in `conditions`, not guessed. The numbers of all records were taken from search
# excerpts of the named papers, not from the papers themselves: check them there before relying on them. The constants
# go by the Param names of definition_material_laws (LAW_CONSTANT_PARAMS), temperature factors as expressions of T [K].
# Elastic constants and thermal expansion are not part of a record: they stay material properties. Copper (Voce /
# Chaboche fits exist: You and Miskiewicz, J. Nucl. Mater. 373 (2008) 269) has no record because no source with its
# numbers could be read; Au80Sn20 has none because the creep constants in circulation name no original paper.
from dataclasses import dataclass
from types import MappingProxyType

from .constitutive import INELASTIC

MPA = 1e6
_NO_RANGE = ('no temperature or strain-rate range of the fit was found and the numbers were taken from excerpts, not '
             'checked against the full paper: compare the stress with your own data before trusting it')


@dataclass(frozen=True)
class InelasticData:
    """Constants of one constitutive law for one alloy: law (a constitutive.LAWS name), constants ({Param name: number,
    or expression of T for a temperature factor}), what is known about the tests behind the fit, and its source."""

    name: str
    label: str        # GUI drop-down text
    alloy: str
    law: str
    constants: MappingProxyType
    conditions: str
    reference: str

    def __post_init__(self):
        if self.law not in INELASTIC:
            raise ValueError(f"InelasticData '{self.name}': unknown inelastic law {self.law!r}")
        if not (self.constants and self.alloy and self.conditions and self.reference):
            raise ValueError(f"InelasticData '{self.name}' needs constants, alloy, conditions and reference")


def _anand(s0, q_over_r, rate, xi, m, h0, s_hat, n, a) -> MappingProxyType:
    """Anand's nine constants in the order of the published tables; s0, h0, s_hat in MPa, rate (A) in 1/s."""
    return MappingProxyType({
        'anand_s0': s0 * MPA, 'anand_q_over_r': q_over_r, 'anand_rate': rate, 'anand_xi': xi, 'anand_m': m,
        'anand_h0': h0 * MPA, 'anand_s_hat': s_hat * MPA, 'anand_n': n, 'anand_a': a})


def _garofalo(coefficient, multiplier, exponent, factor) -> MappingProxyType:
    """rate = coefficient [1/s] x sinh(multiplier [1/MPa] x q)^exponent x factor(T)."""
    return MappingProxyType({'creep_coefficient': coefficient, 'creep_exponent': exponent,
                             'creep_reference_stress': MPA / multiplier, 'creep_rate_factor': factor})


INELASTIC_DATA = MappingProxyType({record.name: record for record in (
    InelasticData(
        'sac305_anand', 'Solder SAC305, Anand', 'Sn96.5Ag3.0Cu0.5', 'anand',
        _anand(45.9, 7460.0, 5.87e6, 2.0, 0.0942, 9350.0, 58.3, 0.015, 1.5),
        f'published sets for this alloy differ by large factors (casting, cooling, ageing); {_NO_RANGE}',
        'Table 3 of "Thermal stress behavior and optimization of solder joints in CSP-LED packages", Results in '
        'Engineering (2025), S2590123025007893, which compiles it from earlier work'),
    InelasticData(
        'sn63pb37_anand', 'Solder Sn63Pb37, Anand', 'Sn63Pb37', 'anand',
        _anand(12.41, 9400.0, 4.0e6, 1.5, 0.303, 1378.95, 13.79, 0.07, 1.3),
        f'reported to be a fit to Sn62Pb36Ag2 used for eutectic tin-lead too; {_NO_RANGE}',
        'Tian et al., Micromachines 16 (2025) 212, Table 4; s0, Q/R and A also in a thesis (Auburn University) that '
        'takes them from Darveaux (2000)'),
    InelasticData(
        'snagcu_garofalo', 'Solder SnAgCu, Garofalo creep', 'Sn-Ag-Cu near the eutectic (Sn3.8Ag0.7Cu, SAC305)',
        'garofalo_creep', _garofalo(277984.0, 0.02447, 6.41, 'exp(-6500/T)'),
        f'one fit over data of several near-eutectic SnAgCu alloys; {_NO_RANGE}',
        'Schubert et al., Proc. 53rd ECTC (2003) 603, as quoted by several later papers (rate = 277984 sinh(0.02447 '
        'q/MPa)^6.41 exp(-6500/T) 1/s)'),
    InelasticData(
        'sn63pb37_garofalo', 'Solder Sn63Pb37, Garofalo creep', 'Sn63Pb37', 'garofalo_creep',
        _garofalo(96200.0, 0.087, 3.3, 'exp(-67390/(8.314*T))'), f'{_NO_RANGE}',
        'J. Eng. Sci. Technol. 9 (2014) 47, Table 4 (96200 1/s, 0.086956 1/MPa, 3.3, 67390 J/mol); the first three '
        'also in US patent 6246011 (8.70e-8 1/Pa)'),
)})
