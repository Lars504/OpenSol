"""Vibrations of a loaded beam or frame (setting prestressed_modes): the stiffness K + K_sigma of the static axial
forces, refused at and past the buckling load."""
# K_sigma = sum N_e K_G1,e with N_e the axial force at the element middle of the linear static state (tension > 0), the
# matrix linear_buckling uses: a pinned column under N has omega_n = omega_0n sqrt(1 + N / (n^2 N_cr)). The pivot signs
# of the LDL^T of the free block count the negative stiffnesses (Sylvester): with one the straight state is unstable and
# omega^2 < 0, so no vibration about it exists.
from ...fem.line_fem import _equilibration, _scaled, pattern_sum, restrict


def prestressed_stiffness(label, stiffness, geometric, free, sources):
    """CSR K + K_sigma over every dof; ValueError when its free block (index array free) is not positive definite.
    sources: what makes the axial forces, for the message."""
    from ...solvers.sparse_direct import superlu_counting_inertia
    total = pattern_sum([stiffness, geometric]).tocsr()
    block = restrict(total, free)
    try:
        inertia = superlu_counting_inertia(_scaled(block, _equilibration(block)))
    except RuntimeError:   # exactly singular
        inertia = None
    if inertia is None:   # a zero pivot: at the critical load to round-off
        raise ValueError(f'{label}: the static axial forces of {sources} lie at a buckling load: reduce them')
    if inertia[1]:
        raise ValueError(f'{label}: the static axial forces of {sources} exceed the buckling load ({inertia[1]} '
                         'motion(s) with a negative stiffness), so vibrations about this state do not exist: reduce '
                         'them (linear_buckling gives the critical load)')
    return total
