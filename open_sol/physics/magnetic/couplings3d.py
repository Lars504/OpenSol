"""Transforms of the 3D Lorentz coupling (coupling/definitions_magnetic3d.py): J x B of a 3D magnetic solver into
solid_mechanics_3d body_force_x / _y / _z ('sum' contributors). The density comes only through the solver's
lorentz_force_density() (model.solver_hooks.LorentzForceSolver: full-grid cells on a tensor mesh, element means on
tetrahedra), recomputed once per magnetic solve and shared by the three terms."""
from ...model.solver_hooks import LorentzForceSolver

FORCE_SLOTS_3D = ('body_force_x', 'body_force_y', 'body_force_z')


class LorentzForceDensity3D:
    """The (f_x, f_y, f_z) of the last magnetic solve (skipped while magnetic.n_solves is unchanged); TypeError for a
    source without the LorentzForceSolver hook."""

    def __init__(self):
        self.values = None
        self._revision = None

    def update(self, magnetic):
        if not isinstance(magnetic, LorentzForceSolver):
            raise TypeError(f"magnetic physics '{magnetic.name}' ({type(magnetic).__name__}) has no "
                            'lorentz_force_density(): it cannot drive the 3D Lorentz coupling')
        revision = magnetic.n_solves
        if self.values is not None and revision == self._revision:
            return
        values = tuple(magnetic.lorentz_force_density())
        if len(values) != 3:
            raise ValueError(f"magnetic physics '{magnetic.name}': lorentz_force_density() must return three arrays, "
                             f'got {len(values)}')
        self.values = values
        self._revision = revision


def make_lorentz_force_3d_transforms():
    """(transform_x, transform_y, transform_z) of the three CouplingTerms into body_force_x / _y / _z, sharing one
    LorentzForceDensity3D."""
    density = LorentzForceDensity3D()

    def component(axis):
        def force(B_abs, magnetic, solid):
            density.update(magnetic)
            return density.values[axis]
        return force
    return tuple(component(axis) for axis in range(3))
