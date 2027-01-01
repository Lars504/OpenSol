"""Material library: REGISTRY of the library Materials, get, effective_material_data (library merge incl. tables and
their opt-outs, 'crystal' entry, 'nk_fit' pole expansion), library_properties, fitted_library_poles, the families of
variants (base_entry, library_order, variants_with),
INDEX_FORMULAS (the formulas behind library optical values) and DISPERSIVE_FORMULAS (behind the dispersive entries)."""
import functools

import numpy as np

from ._base import (ABSORPTION_WAVELENGTH_TOLERANCE, BH_TABLE, TABLE_KINDS, Material, MaterialTable, NkTable,
                    NonlinearData, RamanData, SecondOrderData, StrengthData, ThirdOrderData, absorption_range_text)
from .gold import GOLD
from .silver import SILVER
from .aluminum import ALUMINUM
from .silicon import SILICON
from .silica import SILICA, SILICA_THERMAL_OXIDE
from .silicon_nitride import SILICON_NITRIDE, SILICON_NITRIDE_ANNEALED, SILICON_NITRIDE_PARTIALLY_ANNEALED
from .dispersive import (ALUMINUM_NITRIDE_Z_CUT_DISPERSIVE, DISPERSIVE_FORMULAS, GALLIUM_SELENIDE_Z_CUT_DISPERSIVE,
                         KDP_Z_CUT_DISPERSIVE, LITHIUM_NIOBATE_X_CUT_DISPERSIVE,
                         LITHIUM_NIOBATE_Z_CUT_CROSS_SECTION_DISPERSIVE, LITHIUM_NIOBATE_Z_CUT_DISPERSIVE,
                         LITHIUM_TANTALATE_X_CUT_DISPERSIVE, LITHIUM_TANTALATE_Z_CUT_DISPERSIVE, ONE_WAVELENGTH_NAME,
                         SILICA_DISPERSIVE, SILICON_DISPERSIVE, SILICON_NITRIDE_DISPERSIVE,
                         ZINC_GERMANIUM_PHOSPHIDE_Z_CUT_DISPERSIVE)
from .lithium_niobate import (LITHIUM_NIOBATE_EXTRAORDINARY_INDEX, LITHIUM_NIOBATE_ORDINARY_INDEX,
                              LITHIUM_NIOBATE_X_CUT, LITHIUM_NIOBATE_X_CUT_ANNEALED, LITHIUM_NIOBATE_X_CUT_AS_SLICED,
                              LITHIUM_NIOBATE_Z_CUT, LITHIUM_NIOBATE_Z_CUT_CROSS_SECTION)
from .lithium_tantalate import (LITHIUM_TANTALATE_EXTRAORDINARY_INDEX, LITHIUM_TANTALATE_ORDINARY_INDEX,
                                LITHIUM_TANTALATE_X_CUT, LITHIUM_TANTALATE_Z_CUT)
from .air import AIR
from .water import WATER
from .heavy_water import HEAVY_WATER
from .helium_4 import HELIUM_4
from .water_532nm import WATER_532NM
from .water_microwave import WATER_MICROWAVE
from .gst import GST_225_AMORPHOUS, GST_225_CRYSTALLINE
from .ce_yig import CE_YIG
from .n_bk7 import N_BK7, N_BK7_INDEX
from .calcium_fluoride import CALCIUM_FLUORIDE, CALCIUM_FLUORIDE_INDEX
from .barium_fluoride import BARIUM_FLUORIDE, BARIUM_FLUORIDE_INDEX
from .magnesium_fluoride import (MAGNESIUM_FLUORIDE_Z_CUT, MAGNESIUM_FLUORIDE_ORDINARY_INDEX,
                                 MAGNESIUM_FLUORIDE_EXTRAORDINARY_INDEX)
from .sapphire import SAPPHIRE_Z_CUT, SAPPHIRE_ORDINARY_INDEX, SAPPHIRE_EXTRAORDINARY_INDEX
from .rutile import RUTILE_Z_CUT, RUTILE_ORDINARY_INDEX, RUTILE_EXTRAORDINARY_INDEX
from .aluminum_nitride import (ALUMINUM_NITRIDE_Z_CUT, ALUMINUM_NITRIDE_ORDINARY_INDEX,
                               ALUMINUM_NITRIDE_EXTRAORDINARY_INDEX)
from .gallium_nitride import GALLIUM_NITRIDE, GALLIUM_NITRIDE_ORDINARY_INDEX
from .gallium_arsenide import GALLIUM_ARSENIDE, GALLIUM_ARSENIDE_INDEX
from .algaas import AL30_GA70_AS, AL30_GA70_AS_INDEX
from .indium_phosphide import INDIUM_PHOSPHIDE, INDIUM_PHOSPHIDE_633NM, INDIUM_PHOSPHIDE_INDEX
from .in53_ga47_as import IN53_GA47_AS
from .ingaasp import INGAASP_GAP_1100NM, INGAASP_GAP_1100NM_INDEX, INGAASP_GAP_1300NM, INGAASP_GAP_1300NM_INDEX
from .germanium import GERMANIUM, GERMANIUM_4UM, GERMANIUM_INDEX, GERMANIUM_WAVELENGTH
from .kdp import KDP_WAVELENGTH, KDP_Z_CUT_1064NM, KDP_EXTRAORDINARY_INDEX, KDP_ORDINARY_INDEX
from .zinc_germanium_phosphide import (ZINC_GERMANIUM_PHOSPHIDE_Z_CUT_4UM, ZINC_GERMANIUM_PHOSPHIDE_WAVELENGTH,
                                       ZINC_GERMANIUM_PHOSPHIDE_ORDINARY_INDEX,
                                       ZINC_GERMANIUM_PHOSPHIDE_EXTRAORDINARY_INDEX)
from .gallium_selenide import (GALLIUM_SELENIDE_Z_CUT, GALLIUM_SELENIDE_ORDINARY_INDEX,
                               GALLIUM_SELENIDE_EXTRAORDINARY_INDEX)
from .pmma import PMMA, PMMA_INDEX, PMMA_MITSUBISHI
from .indium_tin_oxide import INDIUM_TIN_OXIDE
from .electrical_steel_m270_35a import ELECTRICAL_STEEL_M270_35A
from .electrical_steel_m400_50a import ELECTRICAL_STEEL_M400_50A
from .electrical_steel_m111_30p_rd import ELECTRICAL_STEEL_M111_30P_RD
from .pure_iron import PURE_IRON
from .steel_1010 import STEEL_1010
from .mnzn_ferrite import MNZN_FERRITE
from .nizn_ferrite import NIZN_FERRITE
from .cobalt_iron_49 import COBALT_IRON_49
from .soft_magnetic_composite import SOFT_MAGNETIC_COMPOSITE
from .ndfeb_n42 import NDFEB_N42
from .smco_2_17 import SMCO_2_17
from .copper import COPPER
from .bismuth_telluride import BISMUTH_TELLURIDE_N, BISMUTH_TELLURIDE_P
from .constantan import CONSTANTAN
from .silicon_doped import SILICON_N_DOPED, SILICON_P_DOPED
from .pzt_ferroelectric import PZT_FERROELECTRIC
from .aluminum_1350 import ALUMINUM_1350
from .brass import BRASS
from .stainless_steel_304 import STAINLESS_STEEL_304
from .structural_metals import CHROMIUM, MOLYBDENUM, NICKEL, TITANIUM, TUNGSTEN
from .solders import SOLDER_AU80SN20, SOLDER_SAC305, SOLDER_SN63PB37
from .package_polymers import BCB, MOLD_COMPOUND, POLYIMIDE, SU8, UNDERFILL_CAPILLARY
from .fr4 import FR4_BOARD_Y, FR4_BOARD_Z
from .polysilicon import POLYSILICON
from .silicon_carbide import SILICON_CARBIDE_4H
from .silica import SILICA_INDEX
from .index_formulas import REFERENCE_WAVELENGTH, IndexFormula


REGISTRY = {
    m.name: m for m in (GOLD, SILVER, ALUMINUM, SILICON, SILICA, SILICON_NITRIDE, SILICON_DISPERSIVE,
                        SILICA_DISPERSIVE, SILICON_NITRIDE_DISPERSIVE, LITHIUM_NIOBATE_Z_CUT,
                        LITHIUM_NIOBATE_X_CUT, LITHIUM_TANTALATE_Z_CUT, LITHIUM_TANTALATE_X_CUT,
                        AIR, WATER, HEAVY_WATER, WATER_532NM, WATER_MICROWAVE,
                        GST_225_AMORPHOUS, GST_225_CRYSTALLINE, CE_YIG, N_BK7, CALCIUM_FLUORIDE, BARIUM_FLUORIDE,
                        MAGNESIUM_FLUORIDE_Z_CUT, SAPPHIRE_Z_CUT, RUTILE_Z_CUT, ALUMINUM_NITRIDE_Z_CUT,
                        GALLIUM_NITRIDE, GALLIUM_ARSENIDE, AL30_GA70_AS, INDIUM_PHOSPHIDE, INDIUM_PHOSPHIDE_633NM,
                        IN53_GA47_AS, INGAASP_GAP_1100NM, INGAASP_GAP_1300NM, GERMANIUM, GERMANIUM_4UM, PMMA,
                        INDIUM_TIN_OXIDE,
                        # crystals for frequency conversion (nonlinear data)
                        KDP_Z_CUT_1064NM, ZINC_GERMANIUM_PHOSPHIDE_Z_CUT_4UM, GALLIUM_SELENIDE_Z_CUT,
                        # soft magnetic materials (B-H tables) and conductors
                        ELECTRICAL_STEEL_M270_35A, ELECTRICAL_STEEL_M400_50A, ELECTRICAL_STEEL_M111_30P_RD, PURE_IRON,
                        STEEL_1010, MNZN_FERRITE, NIZN_FERRITE, COBALT_IRON_49, SOFT_MAGNETIC_COMPOSITE, COPPER,
                        ALUMINUM_1350, BRASS, STAINLESS_STEEL_304,
                        # permanent magnets (no remanence: its direction is the model's)
                        NDFEB_N42, SMCO_2_17,
                        # thermoelectric materials (seebeck)
                        BISMUTH_TELLURIDE_N, BISMUTH_TELLURIDE_P, CONSTANTAN,
                        # piezoresistive materials (pi_11 / pi_12 / pi_44)
                        SILICON_P_DOPED, SILICON_N_DOPED,
                        # ferroelectric hysteresis (ferro_*: electric_currents_transient)
                        PZT_FERROELECTRIC,
                        # package and MEMS materials (elastic, thermal and strength data)
                        TUNGSTEN, MOLYBDENUM, TITANIUM, NICKEL, CHROMIUM, POLYSILICON, SILICON_CARBIDE_4H,
                        SOLDER_SAC305, SOLDER_SN63PB37, SOLDER_AU80SN20, UNDERFILL_CAPILLARY, MOLD_COMPOUND, POLYIMIDE,
                        BCB, SU8, FR4_BOARD_Z, FR4_BOARD_Y,
                        # liquid helium (superfluid films, bulk first sound)
                        HELIUM_4,
                        # variants with the absorption of one process or product (function variant)
                        SILICON_NITRIDE_ANNEALED, SILICON_NITRIDE_PARTIALLY_ANNEALED, SILICA_THERMAL_OXIDE,
                        PMMA_MITSUBISHI, LITHIUM_NIOBATE_X_CUT_ANNEALED, LITHIUM_NIOBATE_X_CUT_AS_SLICED,
                        LITHIUM_NIOBATE_Z_CUT_CROSS_SECTION,   # the optic axis along y
                        # uniaxial crystals with their dispersion, poles per axis
                        LITHIUM_NIOBATE_X_CUT_DISPERSIVE, LITHIUM_NIOBATE_Z_CUT_DISPERSIVE,
                        LITHIUM_NIOBATE_Z_CUT_CROSS_SECTION_DISPERSIVE, LITHIUM_TANTALATE_X_CUT_DISPERSIVE,
                        LITHIUM_TANTALATE_Z_CUT_DISPERSIVE, ALUMINUM_NITRIDE_Z_CUT_DISPERSIVE, KDP_Z_CUT_DISPERSIVE,
                        ZINC_GERMANIUM_PHOSPHIDE_Z_CUT_DISPERSIVE, GALLIUM_SELENIDE_Z_CUT_DISPERSIVE)
}
for _entry in REGISTRY.values():   # one level: a variant's parent is an entry and no variant itself
    if _entry.variant_of and (_entry.variant_of not in REGISTRY or REGISTRY[_entry.variant_of].variant_of):
        raise ValueError(f"library material '{_entry.name}': variant_of '{_entry.variant_of}' is "
                         + ('a variant itself' if _entry.variant_of in REGISTRY else 'no library material'))

# library material -> (wavelength [m] of its optical dict, {optical property: IndexFormula it was evaluated from});
# silica's rounded eps_r predates its formula. The self-test em_library_index_formulas checks every entry against its
# formulas and its nk_table (when it has one) against the 'eps_r' formula.
INDEX_FORMULAS = {
    'silica': (REFERENCE_WAVELENGTH, {'eps_r': SILICA_INDEX}),
    'n_bk7': (REFERENCE_WAVELENGTH, {'eps_r': N_BK7_INDEX}),
    'calcium_fluoride': (REFERENCE_WAVELENGTH, {'eps_r': CALCIUM_FLUORIDE_INDEX}),
    'barium_fluoride': (REFERENCE_WAVELENGTH, {'eps_r': BARIUM_FLUORIDE_INDEX}),
    'magnesium_fluoride_z_cut': (REFERENCE_WAVELENGTH, {'eps_r': MAGNESIUM_FLUORIDE_ORDINARY_INDEX,
                                                        'eps_zz': MAGNESIUM_FLUORIDE_EXTRAORDINARY_INDEX}),
    'sapphire_z_cut': (REFERENCE_WAVELENGTH, {'eps_r': SAPPHIRE_ORDINARY_INDEX,
                                              'eps_zz': SAPPHIRE_EXTRAORDINARY_INDEX}),
    'rutile_z_cut': (REFERENCE_WAVELENGTH, {'eps_r': RUTILE_ORDINARY_INDEX, 'eps_zz': RUTILE_EXTRAORDINARY_INDEX}),
    # the plain lithium niobate entries hold rounded 1.55 um values that predate these formulas
    'lithium_niobate_z_cut_cross_section': (REFERENCE_WAVELENGTH, {'eps_r': LITHIUM_NIOBATE_ORDINARY_INDEX,
                                                                   'eps_yy': LITHIUM_NIOBATE_EXTRAORDINARY_INDEX}),
    'lithium_tantalate_z_cut': (REFERENCE_WAVELENGTH, {'eps_r': LITHIUM_TANTALATE_ORDINARY_INDEX,
                                                       'eps_zz': LITHIUM_TANTALATE_EXTRAORDINARY_INDEX}),
    'lithium_tantalate_x_cut': (REFERENCE_WAVELENGTH, {'eps_r': LITHIUM_TANTALATE_ORDINARY_INDEX,
                                                       'eps_xx': LITHIUM_TANTALATE_EXTRAORDINARY_INDEX}),
    'aluminum_nitride_z_cut': (REFERENCE_WAVELENGTH, {'eps_r': ALUMINUM_NITRIDE_ORDINARY_INDEX,
                                                      'eps_zz': ALUMINUM_NITRIDE_EXTRAORDINARY_INDEX}),
    'gallium_nitride': (REFERENCE_WAVELENGTH, {'eps_r': GALLIUM_NITRIDE_ORDINARY_INDEX}),
    'gallium_arsenide': (REFERENCE_WAVELENGTH, {'eps_r': GALLIUM_ARSENIDE_INDEX}),
    'al30_ga70_as': (REFERENCE_WAVELENGTH, {'eps_r': AL30_GA70_AS_INDEX}),
    'indium_phosphide': (REFERENCE_WAVELENGTH, {'eps_r': INDIUM_PHOSPHIDE_INDEX}),
    'ingaasp_gap_1100nm': (REFERENCE_WAVELENGTH, {'eps_r': INGAASP_GAP_1100NM_INDEX}),
    'ingaasp_gap_1300nm': (REFERENCE_WAVELENGTH, {'eps_r': INGAASP_GAP_1300NM_INDEX}),
    'germanium_4um': (GERMANIUM_WAVELENGTH, {'eps_r': GERMANIUM_INDEX}),
    'pmma': (REFERENCE_WAVELENGTH, {'eps_r': PMMA_INDEX}),
    'kdp_z_cut_1064nm': (KDP_WAVELENGTH, {'eps_r': KDP_ORDINARY_INDEX, 'eps_zz': KDP_EXTRAORDINARY_INDEX}),
    'zinc_germanium_phosphide_z_cut_4um': (ZINC_GERMANIUM_PHOSPHIDE_WAVELENGTH,
                                           {'eps_r': ZINC_GERMANIUM_PHOSPHIDE_ORDINARY_INDEX,
                                            'eps_zz': ZINC_GERMANIUM_PHOSPHIDE_EXTRAORDINARY_INDEX}),
    'gallium_selenide_z_cut': (REFERENCE_WAVELENGTH, {'eps_r': GALLIUM_SELENIDE_ORDINARY_INDEX,
                                                      'eps_zz': GALLIUM_SELENIDE_EXTRAORDINARY_INDEX}),
}


def base_entry(library):
    """The entry a library name belongs to: the parent of a variant, any other value unchanged. For code that asks
    whether a material is 'air' or 'helium_4', so that a variant of it counts too."""
    entry = REGISTRY.get(library) if isinstance(library, str) else None
    return entry.variant_of or library if entry is not None else library


def dispersive_entry(library) -> str:
    """The *_dispersive entry of a library entry's crystal cut or glass (an entry with DISPERSIVE_FORMULAS), the entry
    itself included; '' without one."""
    for name in (library, *(f"{ONE_WAVELENGTH_NAME.sub('', entry)}_dispersive"
                            for entry in (library, base_entry(library)))):
        if name in DISPERSIVE_FORMULAS:
            return name
    return ''


def permittivity_source(library, prop):
    """(function: vacuum wavelength [m] -> permittivity, shortest, longest wavelength [m]) of the source of an entry's
    eps_r / eps_xx / eps_yy / eps_zz, i.e. its formula in INDEX_FORMULAS (or that of the parent with the same value),
    the one of its dispersive entry, or its nk_table. None when the library has only the one value; the function raises
    ValueError outside the range."""
    def of_formula(formula):
        return formula.permittivity, formula.wavelength_min_um * 1e-6, formula.wavelength_max_um * 1e-6
    material, parent = REGISTRY[library], REGISTRY[base_entry(library)]
    same = material.optical.get(prop) == (parent.optical or {}).get(prop)
    for name in (library, *((parent.name,) if same else ())):
        formula = INDEX_FORMULAS.get(name, (None, {}))[1].get(prop)
        if formula is not None:
            return of_formula(formula)
    formula = DISPERSIVE_FORMULAS.get(dispersive_entry(library)) if same else None
    if isinstance(formula, dict):   # eps_r is what the axes without a value of their own see
        formula = formula[prop[-1]] if prop != 'eps_r' else next(
            formula[axis] for axis in 'xyz' if f'eps_{axis}{axis}' not in material.optical)
    if formula is not None:
        return of_formula(formula)
    table = material.nk_table
    if table is not None:
        return lambda wavelength: table.optical(wavelength)['eps_r'], table.wavelengths[0], table.wavelengths[-1]
    return None


def library_order() -> list:
    """The library names in the order of every list: by name, each entry followed by its variants."""
    return sorted(REGISTRY, key=lambda name: (base_entry(name), bool(REGISTRY[name].variant_of), name))


def variants_with(library, name) -> list:
    """The other entries of `library`'s family (its parent and their variants, list order) that hold the model property
    `name` (e.g. 'sigma_e'), to name a remedy where a material leaves it unset; [] for no library name."""
    parent = base_entry(library)
    return [entry for entry in library_order() if entry != library and base_entry(entry) == parent
            and name in REGISTRY[entry].model_properties()]


def get(name: str) -> Material:
    if name not in REGISTRY:
        raise KeyError(f"unknown material '{name}'")
    return REGISTRY[name]


# Table opt-outs: merge directives among the material properties (bool, None = True), {name: model property of the
# library table that False drops}; never in a merged dict (consumers see only the table's absence).
TABLE_OPT_OUTS = {spec.opt_out_property: spec.model_property for spec in TABLE_KINDS.values()}


def dropped_library_tables(properties) -> frozenset:
    """Model properties of the library tables `properties` opts out of (a TABLE_OPT_OUTS name set to False);
    ValueError for an opt-out value that is not a bool or None."""
    dropped = set()
    for name, model_property in TABLE_OPT_OUTS.items():
        flag = properties.get(name)
        if flag is not None and not isinstance(flag, bool):
            raise ValueError(f'material property {name} must be true or false, got {flag!r}')
        if flag is False:
            dropped.add(model_property)
    return frozenset(dropped)


def library_properties(material, properties) -> dict:
    """material.model_properties() without the tables `properties` opts out of (dropped_library_tables)."""
    dropped = dropped_library_tables(properties)
    return {name: value for name, value in material.model_properties().items() if name not in dropped}


def effective_material_data(library, properties, dispersion):
    """Merged (properties, dispersion): library model_properties() (its tables as 'table' properties, e.g. a 'B-H'
    table as bh_curve rows, minus the tables an opt-out of TABLE_OPT_OUTS set to False drops), then the properties
    of a 'crystal' entry (crystal_tensors.crystal_properties: sagittal or full by its plane; removed from the poles),
    then the non-None `properties` but the opt-outs; dispersion None -> library poles;
    library None / '' = none; an 'nk_fit' entry is expanded (_expand_nk_fit). ValueError: unknown library, wrong
    property/dispersion types, a non-bool opt-out, a malformed crystal entry, a failed nk_fit."""
    if not isinstance(properties, dict):
        raise ValueError(f'properties must be a dict, got {type(properties).__name__}')
    if dispersion is not None and not isinstance(dispersion, (list, tuple)):
        raise ValueError(f'dispersion must be a list of pole dicts or None, got {type(dispersion).__name__}')
    dropped = dropped_library_tables(properties)
    merged_properties, poles = {}, []
    if library not in (None, ''):
        if not isinstance(library, str) or library not in REGISTRY:
            raise ValueError(f'unknown library material {library!r}; known: {sorted(REGISTRY)}')
        merged_properties.update((name, value) for name, value in REGISTRY[library].model_properties().items()
                                 if name not in dropped)
        poles = REGISTRY[library].dispersion_models()
    if dispersion is not None:
        poles = list(dispersion)
    entries = crystal_entries(poles)
    if len(entries) > 1:
        raise ValueError(f'only one crystal entry per material, got {len(entries)}')
    overrides = {}
    if entries:
        from .crystal_tensors import crystal_properties   # lazy: only crystal models load the tensor data
        conflict = crystal_axis_conflict(poles)
        if conflict:
            raise ValueError(conflict)
        poles = [pole for pole in poles if not _is_crystal_entry(pole)]
        overrides.update(crystal_properties(entries[0]))
    overrides.update({name: value for name, value in properties.items()
                      if value is not None and name not in TABLE_OPT_OUTS})
    if any(_is_nk_fit(pole) for pole in poles):
        return _expand_nk_fit(library, overrides, poles, dropped)
    merged_properties.update(overrides)
    return merged_properties, poles


def crystal_entry(dispersion):
    """The 'crystal' dict of a MaterialSpec.dispersion list, None without one (or when dispersion is no list)."""
    entries = crystal_entries(dispersion)
    return entries[0] if entries else None


def crystal_axis_conflict(dispersion) -> str:
    """Error text of a dispersion list holding a crystal entry beside poles of one axis, '' otherwise."""
    if not crystal_entries(dispersion) or not any(
            isinstance(pole, dict) and pole.get('axis') is not None for pole in dispersion):
        return ''
    return ("a crystal entry and poles with an 'axis' cannot stand in one material: the entry sets the permittivity of "
            'every axis, at one wavelength and turned by its angles, and the poles would add to it; keep the crystal '
            'entry or the poles')


def crystal_entries(dispersion):
    """Every 'crystal' dict of a dispersion list ([] when dispersion is no list)."""
    return [pole for pole in dispersion if _is_crystal_entry(pole)] if isinstance(dispersion, (list, tuple)) else []


def _is_crystal_entry(pole):
    """crystal_tensors.is_crystal_entry without calling into it: every build runs this, and running crystal_tensors
    code would make every selftest depend on that file (model/selftest_cache)."""
    return isinstance(pole, dict) and pole.get('model') == 'crystal'   # = crystal_tensors.CRYSTAL_MODEL


def _is_nk_fit(pole):
    """True for an 'nk_fit' dispersion dict."""
    from ..physics.em.material_fit import NK_FIT_MODEL
    return isinstance(pole, dict) and pole.get('model') == NK_FIT_MODEL


def table_without_absorption(material) -> bool:
    """Whether the n, k table of a Material comes from an index formula (k = 0 throughout) while its optical dict holds
    the measured absorption as sigma_e: whoever reads the table adds that sigma_e."""
    return material.nk_table is not None and 'sigma_e' in (material.optical or {}) and not any(material.nk_table.k)


def absorption_gap_text(name, wavelengths, table=False) -> str:
    """What the absorption data of library material `name` lack at the vacuum wavelengths [m], '' when nothing: none at
    all (no sigma_e, no damped pole, no k in its table) or a sigma_e measured elsewhere; air needs none.
    table: its n, k table is read, not its optical dict and poles. For the solvers that take a library name."""
    material = REGISTRY[name]
    if base_entry(name) == 'air' or (material.nk_table is not None and any(material.nk_table.k) if table else
                any(pole.get('gamma') for pole in material.dispersion_models())):
        return ''
    if 'sigma_e' not in (material.optical or {}):
        return 'the library holds no measured absorption of it'
    reach = absorption_range_text(material, wavelengths)
    return f'its absorption was {reach}' if reach else ''


def _expand_nk_fit(library, properties, poles, dropped):
    """effective_material_data with the one nk_fit entry replaced by its fitted poles (placed first): the library
    optical dict is dropped (the table replaces it, but a sigma_e beside a formula table, k = 0 throughout), so are the
    library tables in `dropped`, and eps_inf becomes eps_r when the fit keeps no Drude pole; `properties` (non-None
    overrides) win last."""
    from ..physics.em.material_fit import nk_fit_settings
    fit_entries = [pole for pole in poles if _is_nk_fit(pole)]
    if len(fit_entries) > 1:
        raise ValueError(f'only one nk_fit dispersion entry per material, got {len(fit_entries)}')
    material = REGISTRY.get(library) if isinstance(library, str) else None
    if material is not None and material.nk_table is None and REGISTRY.get(material.variant_of, material).nk_table:
        loss = (material.optical or {}).get('sigma_e')
        remedy = '' if loss is None else f' and set sigma_e = {loss:g} S/m for the absorption of this variant'
        raise ValueError(f"library material '{library}' has no n, k table of its own: use library "
                         f"'{material.variant_of}'{remedy}")
    if material is None or material.nk_table is None:
        tabulated = ', '.join(sorted(name for name, entry in REGISTRY.items() if entry.nk_table is not None))
        raise ValueError(f'nk_fit needs a library material with tabulated n, k ({tabulated}), got library '
                         f'{library!r}')
    fit = fitted_library_poles(material.name, *nk_fit_settings(fit_entries[0]))
    merged_properties = {name: value for name, value in material.model_properties().items()
                         if name not in (material.optical or {}) and name not in dropped}
    if fit.drude is None:
        merged_properties['eps_r'] = fit.eps_inf
    if table_without_absorption(material):
        merged_properties['sigma_e'] = float(material.optical['sigma_e'])
    merged_properties.update({name: value for name, value in properties.items() if value is not None})
    return merged_properties, fit.pole_dicts() + [pole for pole in poles if not _is_nk_fit(pole)]


@functools.lru_cache(maxsize=64)
def fitted_library_poles(name, n_lorentz, wavelength_start, wavelength_stop):
    """material_fit.PoleFit of library material `name`'s nk_table over [start, stop] [m] (cached; CPU only)."""
    from ..physics.em.material_fit import fit_drude_lorentz, table_samples
    table = REGISTRY[name].nk_table
    wavelengths, permittivity = table_samples(table.wavelengths, table.n, table.k, wavelength_start, wavelength_stop)
    try:
        return fit_drude_lorentz(wavelengths, permittivity, n_lorentz)
    except (ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"nk_fit of '{name}' failed: {exc}") from None


__all__ = [
    'Material', 'NkTable', 'MaterialTable', 'TABLE_KINDS', 'BH_TABLE', 'fitted_library_poles', 'NonlinearData',
    'RamanData', 'SecondOrderData', 'StrengthData', 'ThirdOrderData', 'KDP_Z_CUT_1064NM',
    'ZINC_GERMANIUM_PHOSPHIDE_Z_CUT_4UM', 'GALLIUM_SELENIDE_Z_CUT',
    'GOLD', 'SILVER', 'ALUMINUM', 'SILICON', 'SILICA', 'SILICON_NITRIDE', 'LITHIUM_NIOBATE_Z_CUT',
    'LITHIUM_NIOBATE_X_CUT', 'LITHIUM_TANTALATE_Z_CUT', 'LITHIUM_TANTALATE_X_CUT', 'AIR', 'WATER', 'HEAVY_WATER',
    'HELIUM_4', 'WATER_532NM', 'GST_225_AMORPHOUS',
    'GST_225_CRYSTALLINE', 'CE_YIG', 'N_BK7', 'CALCIUM_FLUORIDE', 'BARIUM_FLUORIDE', 'MAGNESIUM_FLUORIDE_Z_CUT',
    'SAPPHIRE_Z_CUT', 'RUTILE_Z_CUT', 'ALUMINUM_NITRIDE_Z_CUT', 'GALLIUM_NITRIDE', 'GALLIUM_ARSENIDE', 'AL30_GA70_AS',
    'INDIUM_PHOSPHIDE', 'INDIUM_PHOSPHIDE_633NM', 'IN53_GA47_AS', 'INGAASP_GAP_1100NM', 'INGAASP_GAP_1300NM',
    'GERMANIUM', 'GERMANIUM_4UM', 'PMMA', 'INDIUM_TIN_OXIDE', 'IndexFormula', 'INDEX_FORMULAS', 'DISPERSIVE_FORMULAS',
    'SILICON_DISPERSIVE', 'SILICA_DISPERSIVE', 'SILICON_NITRIDE_DISPERSIVE',
    'ELECTRICAL_STEEL_M270_35A', 'ELECTRICAL_STEEL_M400_50A', 'ELECTRICAL_STEEL_M111_30P_RD', 'PURE_IRON',
    'STEEL_1010', 'MNZN_FERRITE', 'NIZN_FERRITE', 'COBALT_IRON_49', 'SOFT_MAGNETIC_COMPOSITE', 'COPPER',
    'ALUMINUM_1350', 'BRASS', 'STAINLESS_STEEL_304', 'SILICON_P_DOPED', 'SILICON_N_DOPED', 'NDFEB_N42', 'SMCO_2_17',
    'TUNGSTEN', 'MOLYBDENUM', 'TITANIUM', 'NICKEL', 'CHROMIUM', 'POLYSILICON', 'SILICON_CARBIDE_4H', 'SOLDER_SAC305',
    'SOLDER_SN63PB37', 'SOLDER_AU80SN20', 'UNDERFILL_CAPILLARY', 'MOLD_COMPOUND', 'POLYIMIDE', 'BCB', 'SU8',
    'FR4_BOARD_Z', 'FR4_BOARD_Y', 'SILICON_NITRIDE_ANNEALED', 'SILICON_NITRIDE_PARTIALLY_ANNEALED',
    'SILICA_THERMAL_OXIDE', 'PMMA_MITSUBISHI', 'LITHIUM_NIOBATE_X_CUT_ANNEALED', 'LITHIUM_NIOBATE_X_CUT_AS_SLICED',
    'LITHIUM_NIOBATE_Z_CUT_CROSS_SECTION', 'LITHIUM_NIOBATE_X_CUT_DISPERSIVE', 'LITHIUM_NIOBATE_Z_CUT_DISPERSIVE',
    'LITHIUM_NIOBATE_Z_CUT_CROSS_SECTION_DISPERSIVE', 'LITHIUM_TANTALATE_X_CUT_DISPERSIVE',
    'LITHIUM_TANTALATE_Z_CUT_DISPERSIVE', 'ALUMINUM_NITRIDE_Z_CUT_DISPERSIVE', 'KDP_Z_CUT_DISPERSIVE',
    'ZINC_GERMANIUM_PHOSPHIDE_Z_CUT_DISPERSIVE', 'GALLIUM_SELENIDE_Z_CUT_DISPERSIVE',
    'REGISTRY', 'get', 'effective_material_data', 'crystal_entry', 'crystal_entries', 'TABLE_OPT_OUTS',
    'dropped_library_tables', 'library_properties', 'base_entry', 'library_order', 'variants_with',
    'dispersive_entry', 'permittivity_source',
    'table_without_absorption', 'absorption_gap_text', 'absorption_range_text', 'ABSORPTION_WAVELENGTH_TOLERANCE',
]
