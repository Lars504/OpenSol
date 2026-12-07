"""Solve method (core.solve_method) of em_fdfd_nonlinear's nonlinear solve: the channel matrices and factors, the
cascade or the pump-depleted iteration (Picard with Anderson mixing, or Newton-Krylov), the nonlinear sources, the
fields and the cascade adjoint, built by its memory estimator over the labels of the items it books; the run-time item
labels of its recipe. Pure Python (GUI-thread safe)."""
from ...core.solve_method import MethodStep, SolveMethod
from ...solvers.direct_estimates import time_item_labels
from ...solvers.solve_steps import direct_solve_steps

# run-time item labels of definition._time_estimate (the steps name them)
CHANNEL_ASSEMBLY_ITEM = 'channel assemblies'
CHANNEL_SOLVES_ITEM = 'channel solves (rhs, q_abs, store capture)'
DENSITIES_ITEM = 'nonlinear polarisation densities'
NEWTON_PRODUCTS_ITEM = 'Newton-Krylov Jacobian products'
ANDERSON_SWEEPS_ITEM = 'Anderson mixing sweeps'
KERR_REFACTORED_ITEM = 'Kerr re-solves (reassembly, refactorisation)'
KERR_RECYCLED_ITEM = 'Kerr re-solves (reassembly, recycled GMRES)'
RECYCLED_ITERATIONS_ITEM = 'recycled GMRES iterations'
ADJOINT_GRADIENTS_ITEM = 'adjoint gradients'
DEPLETED_ADJOINT_ITEM = 'pump-depleted adjoint sweeps'

# ---- teaching fields (TeX subset: core.solve_method module docstring); sources, mixing, iteration, adjoint headers
_NL_SOURCE = (r'P_{k} &= \varepsilon_{0} \sum_{n} 2^{1-n} \sum \chi^{(n)} E_{m_{1}} \cdots E_{m_{n}}, \qquad '
              r'\omega_{m_{1}} + \ldots + \omega_{m_{n}} = \omega_{k}, \qquad E_{-m} = \bar{E}_{m}')
_CHANNEL_EQUATION = (r'\nabla \cdot \left( \frac{1}{\mu} \nabla E_{k} \right) + \frac{\omega_{k}^{2}}{c_{0}^{2}} '
                     r'\varepsilon(\omega_{k}) E_{k} &= -\omega_{k}^{2} \mu_{0} P_{k} \quad \text{(E}_{z}\text{ '
                     r'channels)} \\ ' + _NL_SOURCE)
_CHANNEL_SYMBOLS = (
    (r'E_{k}', 'complex field of channel k, one frequency omega_k (the inputs and every harmonic or mixing product)'),
    (r'P_{k}', "nonlinear polarisation at omega_k: products of the other channels' fields that add up to its "
               'frequency'),
    (r'\chi^{(n)}', 'nonlinear susceptibility of order n (chi2: frequency doubling, chi3: third harmonic, Kerr, '
                    'four-wave mixing)'),
    (r'\bar{E}_{m}', 'complex conjugate: a channel taken at minus its frequency (difference frequencies)'),
    (r'j', 'imaginary unit; the fields vary as e^(j omega t)'))
_CHANNEL_MATRIX = r'A_{k} \mathbf{u}_{k} &= \mathbf{b}_{k} - \omega_{k}^{2} \mu_{0} \mathbf{P}_{k}'
_CHANNEL_MATRIX_SYMBOLS = (
    (r'A_{k}', 'the five-point matrix of channel k (as em_fdfd), with the materials at its wavelength'),
    (r'\mathbf{b}_{k}', 'the linear sources of channel k (the pump, a seed)'),
    (r'\mathbf{P}_{k}', 'its nonlinear source, from the stored fields of the channels it is made of'))
_POWER_EQUATION = (r'W_{k} &= \frac{\omega_{k}}{2} \sum_{c} A_{c} \, \mathrm{Im}\left( \bar{E}_{k} \cdot P_{k} '
                   r'\right), \qquad \sum_{k} W_{k} = 0 \quad \text{(lossless, symmetric chi)}')
_POWER_SYMBOLS = (
    (r'W_{k}', 'power the nonlinear polarisation hands to channel k [W/m]; negative: the channel gives power away'),
    (r'A_{c}', 'area of cell c'))
_PICARD_EQUATION = (r'\mathbf{f} &= G(\mathbf{x}) - \mathbf{x}, \qquad \gamma \text{ makes } | \mathbf{f} - \Delta F '
                    r'\gamma | \text{ smallest} \\ \mathbf{x} &\leftarrow \mathbf{x} + \beta \mathbf{f} - \left( '
                    r'\Delta X + \beta \Delta F \right) \gamma')
_RELAXED_EQUATION = r'\mathbf{x} &\leftarrow \mathbf{x} + \beta \left( G(\mathbf{x}) - \mathbf{x} \right)'
_PICARD_SYMBOLS = (
    (r'\mathbf{x}', 'all stored channel fields together'),
    (r'G', 'one pass: every channel solved once from the newest stored fields'),
    (r'\beta', 'relaxation factor'))
_ANDERSON_SYMBOLS = ((r'\Delta X, \Delta F', 'the changes of x and of f over the last few passes (Anderson mixing)'),)
_NEWTON_EQUATION = (r'F(\mathbf{x}) &= \mathbf{x} - G(\mathbf{x}) = 0 \\ J \, \delta \mathbf{x} &= -F(\mathbf{x}), '
                    r'\qquad J = I - \frac{\partial G}{\partial \mathbf{x}}, \qquad \mathbf{x} \leftarrow \mathbf{x} + '
                    r'\alpha \, \delta \mathbf{x}')
_NEWTON_SYMBOLS = (
    (r'\mathbf{x}', 'all stored channel fields together'),
    (r'G', 'every channel solved once from the same stored fields'),
    (r'J', 'the Jacobian, never stored: GMRES only needs J times a vector, one tangent solve per channel'),
    (r'\alpha', 'step length, shortened while |F| does not fall'))
_NL_ADJOINT = (r'A_{k}^{T} \lambda_{k} &= \mathbf{g}_{k}, \qquad \frac{dF}{d \varepsilon} = -2 \, \mathrm{Re} '
               r'\sum_{k} \lambda_{k}^{T} \frac{\partial A_{k}}{\partial \varepsilon} \mathbf{u}_{k}')
_NL_ADJOINT_SYMBOLS = (
    (r'\mathbf{g}_{k}', 'how the objective depends on channel k, plus what the channels made from k pass back to it '
                        '(the channels are taken in reverse order)'),
    (r'\lambda_{k}', 'adjoint field of channel k'))


def nonlinear_method(*, channels, order, n_cells, back_end, symmetric, settings, optimization, kerr, recycles,
                     labels) -> SolveMethod:
    """SolveMethod of NonlinearHarmonicPhysics.solve_nonlinear (iteration.solve_undepleted / solve_pump_depleted /
    solve_newton_krylov): channels = (name, vacuum wavelength [m]) in declared order, order = names in solve order,
    n_cells per channel, the 'linear' back_end (symmetric: an LDL^T where the library has one), the physics' resolved
    settings, optimization = an optimization study (factors per design, the adjoint priced), kerr = picard Kerr /
    carrier channels whose matrix changes per sweep (recycles: GMRES on the old factor, else a refactorisation);
    labels = the memory items each step creates: 'assembled', 'factor', 'solve' (channel solve vectors, solutions),
    'sources', 'iterate', 'fields', 'adjoint' (None: no adjoint objective)."""
    pump_depleted = settings['coupling_mode'] == 'pump_depleted'
    newton = pump_depleted and settings['iteration_method'] == 'newton'
    count = len(channels)
    listed = ', '.join(f'{name} {wavelength * 1e9:.6g} nm' for name, wavelength in channels)
    sequence = ', '.join(order)
    steps = [MethodStep(
        'assemble', 'Turn the equations into one matrix',
        f"Maxwell's equations link each of the {int(n_cells):,} cells to its neighbours. Each of the {count} channels "
        f'gets its own large, mostly empty matrix (about 5 entries per row) with the materials at its wavelength '
        f'({listed}).',
        creates=tuple(labels['assembled']), work=(CHANNEL_ASSEMBLY_ITEM,), equation=_CHANNEL_MATRIX,
        symbols=_CHANNEL_MATRIX_SYMBOLS, diagram='fd_grid')]
    if pump_depleted:
        solution = (f'One pass solves every channel once from the newest stored fields, in the order {sequence}; each '
                    "solve gives that channel's field in every cell.")
    else:
        solution = (f'The channels are solved once each, in the order {sequence}: the inputs first, then each harmonic '
                    "after the channels it is made of. Each solve gives that channel's field in every cell.")
    steps += direct_solve_steps(
        'linear', back_end, symmetric=symmetric, solution=solution, factor=labels['factor'], solve=labels['solve'],
        factorised='of each channel at every design iteration' if optimization else 'of each channel once',
        solve_work=(time_item_labels(back_end)['solves'], CHANNEL_SOLVES_ITEM))
    steps.append(MethodStep(
        'sources', 'Turn the stored fields into nonlinear sources',
        "After each solve the channel's field is stored. Before a generated channel is solved, the media and sheets "
        'turn the stored fields of the channels it is made of into its nonlinear polarisation: its source.',
        creates=tuple(labels['sources']), work=(DENSITIES_ITEM,), equation=_NL_SOURCE,
        symbols=_CHANNEL_SYMBOLS[1:4]))
    tolerance, limit = float(settings['tolerance']), int(settings['max_iterations'])
    ramp = int(settings['continuation_steps'])
    ramped = f', for each of {ramp} steps that raise the sources gradually' if ramp > 1 else ''
    if newton:
        steps.append(MethodStep(
            'iterate', 'Correct all channels together (Newton-Krylov)',
            'The pump also feels the conversion, so all stored fields are corrected at once: each Newton step takes a '
            'few GMRES rounds, each solving the nonlinear channels once more on their own factors. It stops when the '
            f'fields change by less than {tolerance:.3g} (at most {limit} steps{ramped}).',
            terms=('newton', 'newton_krylov'), creates=tuple(labels['iterate']),
            work=(NEWTON_PRODUCTS_ITEM,), equation=_NEWTON_EQUATION, symbols=_NEWTON_SYMBOLS, diagram='newton'))
    elif pump_depleted:
        depth = int(settings['anderson_depth'])
        mixing = (f'each new guess mixes the last {depth} passes' if depth else
                  f"each new guess moves {float(settings['relaxation']):g} of the way to the latest pass")
        text = (f'The pump also feels the conversion, so the passes repeat; {mixing}. It stops when no channel changes '
                f'by more than {tolerance:.3g} (at most {limit} passes{ramped}).')
        kerr_work = ()
        if kerr:
            text += (' A Kerr channel changes its matrix every pass: '
                     + ('a few GMRES rounds on its old factors solve it.' if recycles else 'it is factorised again.'))
            kerr_work = (KERR_RECYCLED_ITEM, RECYCLED_ITERATIONS_ITEM) if recycles else (KERR_REFACTORED_ITEM,)
        steps.append(MethodStep(
            'iterate', 'Repeat the passes until the channels agree' + (' (Anderson mixing)' if depth else ''), text,
            terms=(('anderson',) if depth else ()) + (('gmres',) if kerr and recycles else ()),
            creates=tuple(labels['iterate']), work=(ANDERSON_SWEEPS_ITEM,), also_work=kerr_work,
            equation=_PICARD_EQUATION if depth else _RELAXED_EQUATION,
            symbols=_PICARD_SYMBOLS + (_ANDERSON_SYMBOLS if depth else ()), diagram='iteration'))
    steps.append(MethodStep(
        'fields', 'Write the fields back to the mesh',
        'Every channel keeps its field on the mesh; each snapshot shows one channel. The absorbed power and the power '
        'each mixing process exchanges are summed from them.',
        creates=tuple(labels['fields']), equation=_POWER_EQUATION, symbols=_POWER_SYMBOLS))
    if labels['adjoint'] is not None:
        steps.append(MethodStep(
            'adjoint', 'Solve the adjoint problem (adjoint method)',
            'For the gradient of the objective, each channel is solved once more with its transposed matrix on its '
            'factors' + (', repeated until the coupled channels agree.' if pump_depleted else '.'),
            role='linear', terms=('adjoint',), creates=tuple(labels['adjoint']), equation=_NL_ADJOINT,
            symbols=_NL_ADJOINT_SYMBOLS,
            work=((ADJOINT_GRADIENTS_ITEM,) + ((DEPLETED_ADJOINT_ITEM,) if pump_depleted else ())
                  if optimization else ())))
    names = ', '.join(name for name, _ in channels)
    set_up = (f'Each of the {count} channels ({names}) is one number per cell at its own wavelength: {int(n_cells):,} '
              'unknowns each. The table of the mixing processes between them is built here; no matrix yet: the study '
              'assembles each channel at its first solve.')
    return SolveMethod(tuple(steps), set_up=set_up, equation=_CHANNEL_EQUATION, symbols=_CHANNEL_SYMBOLS,
                       diagram=f'harmonic_channels:count={count}')
