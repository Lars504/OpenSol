"""Free carriers of em_fdfd_nonlinear whose density another physics computes (coupling semiconductor_em_free_carriers):
an index decrease and an absorption coefficient per cell at one reference wavelength, scaled to every channel's own."""
# Two carrier-only media (chi(3) tensor 0: no mixing term) on the semiconductor cells carry the two maps through the
# FreeCarriers path of a lifetime model: media.CarrierModel.permittivity_factor(omega) x n0 x density is
#   -s 2 n0 dn_ref        with density = dn_ref   and fcd_coefficient 1, fca_cross_section 0,
#   -s j c n0 a_ref / w   with density = a_ref    and fcd_coefficient 0, fca_cross_section 1; s = (omega_ref / omega)^2,
# so the picard operator term, the Newton tangent, the adjoint (carriers held), the absorbed power density and the
# scalar free_carrier_absorption count them like the medium's own carriers. FreeCarriers reads `density` instead of
# lifetime x generation; it does not depend on the fields during one nonlinear solve (the loop is the study's feedback).
from dataclasses import dataclass

import numpy as np

from .media import CarrierModel, mask_bounding_box

COUPLED_CARRIERS_NEED = ("needs coupling_mode 'pump_depleted' and an enabled chi3_medium (the free-carrier terms "
                         'belong to its self-consistent solve)')


@dataclass(frozen=True, eq=False)
class CoupledCarrierModel(CarrierModel):
    """CarrierModel whose density is written from outside (never lifetime x generation)."""
    density: object = None      # xp float64 box array, rewritten in place by CoupledCarriers.update


class CoupledCarriers:
    """The two carrier-only media of one coupling on a finalised NonlinearHarmonicPhysics: bool full-grid `mask` (run
    backend) = the semiconductor cells, reference_omega = where update()'s values hold. ValueError outside
    pump_depleted, without a Kerr term, beside carriers a medium generates itself (they would be counted twice) or
    beside a second coupling of this kind."""

    def __init__(self, nonlinear_physics, name, mask, reference_omega):
        nl = nonlinear_physics
        if nl.coupling_mode != 'pump_depleted':
            raise ValueError(f"coupling '{name}': {nl.name} {COUPLED_CARRIERS_NEED}")
        others = [medium.name for medium in nl.media if medium.carriers is not None]
        if others:
            raise ValueError(f"coupling '{name}': {', '.join(others)} of {nl.name} already hold(s) free carriers: they "
                             'would be counted twice; turn free_carriers of the chi3 medium off')
        box = mask_bounding_box(mask)
        if box is None:
            raise ValueError(f"coupling '{name}': no semiconductor cell (n_intrinsic > 0) on the mesh of {nl.name}")
        shape = tuple(part.stop - part.start for part in box)
        index_squared = nl.background_index_squared(reference_omega)
        self._nl = nl
        self.box = box
        self._maps = []
        for part, index_weight, absorption_weight in (('index', 1.0, 0.0), ('absorption', 0.0, 1.0)):
            density = nl.xp.zeros(shape, dtype=nl.xp.float64)
            model = CoupledCarrierModel(lifetime=0.0, fcd_coefficient=index_weight,
                                        fca_cross_section=absorption_weight, reference_omega=float(reference_omega),
                                        density=density)
            nl.add_bulk_medium(f'{name}.{part}', 3, np.zeros((3,) * 4), mask, carriers=model,
                               carrier_index_squared=index_squared)
            self._maps.append(density)
        nl._build_mixing()   # finalize built the table before the couplings: the run log reads its terms
        if nl.free_carriers is None:
            raise ValueError(f"coupling '{name}': {nl.name} {COUPLED_CARRIERS_NEED}")

    def update(self, index_decrease, absorption):
        """Set -dn [1] and alpha [1/m] at the reference wavelength (box arrays, >= 0); the next solve_nonlinear starts
        from the stored fields with everything computed from the old carriers dropped."""
        xp = self._nl.xp
        for density, values in zip(self._maps, (index_decrease, absorption)):
            xp.copyto(density, values)
        self._nl.store.touch()
        self._nl._dirty = True
