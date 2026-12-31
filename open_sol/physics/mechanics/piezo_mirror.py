"""Mirror planes of a piezoelectric solid: which class the crystals give the electric potential on a plane (even or
odd), the electrodes and circuits of the unfolded structure and the mixin that hands the planes to the solvers of
solid_mechanics and solid_mechanics_3d; host numpy. Validation: definition_piezo_mirror.py."""
# A Symmetry face of a solid keeps the displacement even about the plane (normal n): u_n = 0. The reflection M turns the
# coupled equations into those of the mirrored crystal, so with constants in the model frame it is a symmetry when
#     c -> c, eps -> eps  (no entry with an odd number of indices along n), and either
#     e -> e   EVEN: no e_iJ with an odd number of indices along n. phi is even like u: D_n = 0, the natural condition.
#     e -> -e  ODD: only those e_iJ. u even then comes with phi odd, since reversing every e is the same as phi -> -phi:
#              phi = 0 on the whole plane. E and D take their images from it: tangential odd, normal even.
# The pyroelectric p is a vector like the rows of e and must share the class. All materials share one class per plane;
# those without e and p (metals, oxides, air) take either, and with none at all the class is EVEN. A crystal with
# neither is refused: its mirror image is another crystal cut, as for any plane at another angle to the crystal.
# Electrodes. The image of an electrode at V is one at V (EVEN) or -V (ODD), likewise charges. An electrode off the
# plane and its image are two electrodes, each with its own connection; one that reaches the plane is a single electrode
# cut in two. As for the terminals of the potential solvers a feature speaks of the whole electrode it draws: charge
# given and reported and load_resistance are those of the whole, 2 x the drawn charge per EVEN plane reached (its half
# drains through 2 R). On an ODD plane it must be at 0 V, and its net charge is 0 (the image carries the opposite one).
# One circuit on an electrode (coupling to a resonator or line, reduced model) needs more: what it does to the images,
# else it breaks the symmetry. EVEN: every image is connected with it in parallel. ODD: the images at -V are its other
# terminal, so the electrode and its odd image are in series and the circuit sees U = 2 V. With N = 2^planes copies, N
# of them at +V without an odd plane and N / 2 with one:
#     terminal charge q = N (N / 2) x drawn, voltage u = 1 (2) x V, so C = q / u = N (N / 4) x drawn, mass N x drawn,
#     C_m = (q theta)^2 / (N m w^2) = q^2 / N x drawn, which is C's factor: k_eff^2 and the frequency need none.
# Two planes normal to one axis repeat the structure without end: no circuit there.
# Missing: displacements odd about the plane (the solid has no antisymmetry feature), for which each class changes over
# (phi odd with e -> e). They are other modes of the full structure: draw it to find them.
from dataclasses import replace

import numpy as np

from ...core.mirror import plane_signs_text

EVEN, ODD = 1, -1       # sign of the potential's image
CLASS_NAMES = {EVEN: 'even', ODD: 'odd'}
PYROELECTRIC_PROPERTIES = {'pyroelectric_x': 0, 'pyroelectric_y': 1, 'pyroelectric_z': 2}
_REMEDY = 'turn the crystal onto a mirror plane of its class or draw the full structure'


# ---- the class of a plane ----
def class_violations(values, axis) -> dict:
    """{EVEN: (relative size, name), ODD: ...} of the worst entry of `values` (c_IJ, piezo_e*, eps_dc_*, pyroelectric_*:
    name -> number) that forbids the class on a plane normal to axis (0 x, 1 y, 2 z); (0.0, '') = allowed."""
    from ...materials.crystal_tensors import mirror_violation   # lazy: physics -> materials stays out of import time
    violations = {}
    for sign in (EVEN, ODD):
        worst = mirror_violation(values, axis, piezo_sign=sign)
        size = max((abs(float(values[name])) for name in PYROELECTRIC_PROPERTIES if values.get(name)), default=0.0)
        for name, along in PYROELECTRIC_PROPERTIES.items():
            if size and values.get(name) and (along == axis) == (sign == EVEN):
                worst = max(worst, (abs(float(values[name])) / size, name))
        violations[sign] = worst
    return violations


def shared_class(materials, axis) -> tuple:
    """(EVEN | ODD | None, problem text) of a plane normal to axis for [(text, values)] materials (class_violations):
    the class every material allows (EVEN when all allow both)."""
    letter = 'xyz'[axis]
    held = {}   # class -> (the material that allows it alone, why not the other)
    for text, values in materials:
        violations = class_violations(values, axis)
        allowed = [sign for sign, (_, name) in violations.items() if not name]
        if not allowed:
            (even_size, even_name), (odd_size, odd_name) = violations[EVEN], violations[ODD]
            reason = (f'{even_name} changes sign ({even_size:.3g} of the largest entry of its tensor)'
                      if even_name == odd_name else
                      f'{even_name} changes sign ({even_size:.3g} of the largest entry of its tensor) and {odd_name} '
                      f'({odd_size:.3g}) does not')
            return None, (f'{text} has no mirror plane normal to {letter}: under {letter} -> -{letter} {reason}, so '
                          f'its mirror image is another crystal cut; {_REMEDY}')
        if len(allowed) == 1:
            held.setdefault(allowed[0], (text, violations[-allowed[0]][1]))
    if len(held) == 2:
        (even_text, even_name), (odd_text, odd_name) = held[EVEN], held[ODD]
        return None, (f'the materials disagree on a mirror plane normal to {letter}: {even_text} needs an even '
                      f'potential ({even_name}), {odd_text} an odd one ({odd_name}); draw the full structure')
    return (ODD if ODD in held else EVEN), ''


# ---- electrodes and circuits on planes ----
class PotentialPlanes:
    """The planes of one coupled system: planes [(face, EVEN | ODD, its potential dofs, coupled numbering)]. odd_dofs:
    where phi is held at 0; reached {electrode name: [(face, class)]}. ValueError for an electrode an ODD plane does not
    allow."""

    def __init__(self, planes, electrodes, label):
        self.signs = {face: sign for face, sign, _ in planes}
        self._label = label
        odd = [np.asarray(dofs, dtype=np.int64) for _, sign, dofs in planes if sign == ODD]
        self.odd_dofs = np.unique(np.concatenate(odd)) if odd else np.zeros(0, dtype=np.int64)
        self.reached = {}
        for electrode in electrodes:
            self.reached[electrode.name] = [(face, sign) for face, sign, dofs in planes
                                            if np.isin(electrode.dofs, dofs).any()]
            self.check_drive(electrode)
            faces = [face for face, _ in self.reached[electrode.name]]
            if electrode.connection == 'resistive_load' and len({face[0] for face in faces}) < len(faces):
                raise ValueError(f"{label()}: electrode '{electrode.name}' reaches both mirror planes of one axis, so "
                                 'it has no end and no resistance to ground')

    def check_drive(self, electrode) -> None:
        """ValueError for an electrode on an ODD plane that is not held at 0 V."""
        odd = [face for face, sign in self.reached.get(electrode.name, ()) if sign == ODD]
        if odd and (electrode.connection != 'voltage' or float(electrode.voltage) != 0.0):
            raise ValueError(f"{self._label()}: electrode '{electrode.name}' ({electrode.connection}"
                             f"{f', {electrode.voltage:g} V' if electrode.connection == 'voltage' else ''}) reaches "
                             f"the mirror plane {', '.join(odd)}, where the potential is odd (the crystal reverses its "
                             'piezoelectric constants there): it must have connection voltage at 0 V; else draw '
                             'the full structure')

    def whole_electrode(self, name) -> float:
        """Net charge of the whole electrode / that of its drawn part: 2 per EVEN plane it reaches, 0 on an ODD one."""
        factor = 1.0
        for _, sign in self.reached.get(name, ()):
            factor *= 2.0 if sign == EVEN else 0.0
        return factor

    def circuit(self, name) -> tuple:
        """(copies N, terminal charge / drawn charge q, terminal voltage / drawn voltage u, text) of one circuit on the
        electrode and its images (module header); ValueError where it has none."""
        if not self.signs:
            return 1.0, 1.0, 1.0, ''
        axes = [face[0] for face in self.signs]
        if len(set(axes)) < len(axes):
            raise ValueError(f"{self._label()}: mirror planes on both faces of one axis ("
                             f"{', '.join(sorted(self.signs))}) repeat the structure without end: the circuit of "
                             f"electrode '{name}' has no finite charge")
        if any(sign == ODD for _, sign in self.reached.get(name, ())):
            raise ValueError(f"{self._label()}: electrode '{name}' lies on a mirror plane with an odd potential, which "
                             'keeps it at 0 V: connect the circuit to an electrode off the plane')
        copies = float(2 ** len(self.signs))
        if ODD not in self.signs.values():
            return copies, copies, 1.0, (f"values of the full structure: electrode '{name}' and its images across the "
                                         f'mirror planes are connected in parallel (the drawn part x {copies:g})')
        return copies, copies / 2.0, 2.0, (
            f"values of the full structure: electrode '{name}' and its image across the plane with the odd potential "
            f"({', '.join(sorted(face for face, sign in self.signs.items() if sign == ODD))}) are the two terminals of "
            'the circuit (balanced, in series), images across the other planes in parallel; charge per terminal, '
            'voltage between them')


# ---- solver side ----
class PotentialMirrors:
    """Mirror planes of a piezoelectric solver (set_mirror_planes at create): the class of each from the painted
    material arrays. The solver gives _plane_potential_dofs(face): the potential dofs (coupled numbering) on the
    plane, absorbing layers of other axes included."""

    mirror_planes = ()      # faces of its symmetry features
    _plane_classes = None   # {face: EVEN | ODD} of the last look at the materials

    def set_mirror_planes(self, faces) -> None:
        self.mirror_planes, self._plane_classes = tuple(sorted(faces)), None

    def _find_plane_classes(self) -> dict:
        """The classes from the present arrays; ValueError without one, or where a reused build changes it."""
        materials = self.domain.materials
        names = [name for name in materials.property_names()
                 if name.startswith(('piezo_e', 'eps_dc_')) or name in PYROELECTRIC_PROPERTIES]
        xp = self.domain.xp
        values = {name: float(xp.abs(xp.asarray(getattr(materials, name))).max()) for name in names}
        classes = {}
        for face in self.mirror_planes:
            sign, problem = shared_class([(f"the materials of the solid '{getattr(self, 'name', 'solid')}'", values)],
                                         'xyz'.index(face[0]))
            if problem:
                raise ValueError(f'mirror plane {face}: {problem}')
            classes[face] = sign
        if self._plane_classes not in (None, classes):
            raise ValueError(f"the potential on the mirror planes was {plane_signs_text(self._plane_classes)} and is "
                             f'now {plane_signs_text(classes)} (1 even, -1 odd): the crystal of this reused build '
                             'changed its symmetry class; switch reuse_build off')
        self._plane_classes = classes
        return classes

    def potential_planes(self) -> list:
        """[(face, class, potential dofs)] for piezo.PiezoSystem, from the present materials."""
        if not self.mirror_planes:
            return []
        return [(face, sign, self._plane_potential_dofs(face)) for face, sign in self._find_plane_classes().items()]

    def potential_infos(self, infos) -> dict:
        """field_infos with the image signs of the electric fields on planes with an odd potential."""
        if not self.mirror_planes:
            return infos
        classes = self._plane_classes or self._find_plane_classes()
        if ODD not in classes.values():
            return infos
        text = plane_signs_text(classes)
        return {name: replace(info, plane_signs=text) if name.startswith('electric_') else info
                for name, info in infos.items()}
