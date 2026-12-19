"""Library material PZT_FERROELECTRIC: a PZT-like (lead zirconate titanate) ferroelectric ceramic for the hysteresis
model of electric_currents_transient (ferro_* electric Jiles-Atherton parameters beside the background permittivity);
typical values, not a fit of a measured loop."""
from ._base import Material


PZT_FERROELECTRIC = Material(
    name='pzt_ferroelectric',
    # eps_dc: the background (lattice) permittivity beside the hysteresis; the reversible JA part adds about
    # ferro_c ferro_ps / (3 ferro_a eps0) ~ 1650 at small fields (initial eps_r ~ 2000 in all)
    electrical=dict(eps_dc=300.0, ferro_ps=0.35, ferro_a=4e5, ferro_k=1e6, ferro_c=0.05, ferro_alpha=1e5),
    description='Generic PZT-like ferroelectric ceramic for electric_currents_transient (the only type that models '
                'ferroelectric hysteresis; the other electric types refuse a material with ferro_ps): saturation '
                'polarisation, coercive field of about 1 MV/m and small-signal permittivity of the order reported for '
                'soft to medium-hard PZT ceramics; typical values chosen to give such a loop, NOT a fit of a measured '
                'loop of any composition, and unverified (for a real part fit ferro_* to its measured P-E loop, e.g. '
                'R. C. Smith and C. L. Hom, J. Intell. Mater. Syst. Struct. 10, 195 (1999) for the model). The same '
                "parameters serve the component-wise model (default: along the model axes, poling along one axis) and "
                "the isotropic vector model (physics setting ferroelectric_model 'vector', rotating fields); no "
                'piezoelectric, elastic, thermal or conductivity data (sigma_dc unset: an ideal insulator).',
    summary='Typical lead zirconate titanate ferroelectric ceramic for polarisation hysteresis loops in time: switches '
            'near 1 megavolt per metre, saturates near 0.35 coulomb per square metre.\n\nTypical values, unverified; '
            'transient electric currents only.',
)
