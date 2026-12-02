"""Solve methods: the steps a physics' solve runs through in a study (MethodStep), the memory items each step creates
with how long they are held (HeldObject), and the glossary of method names the step texts use (TERMS). Declared by a
memory estimator next to the items it books (MemoryEstimate.methods) and drawn by the solve flow. Pure Python."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Term:
    """A method name as the literature writes it and what it means, in one or two short sentences for a user who
    has not met it."""
    name: str
    text: str


# key -> Term: one explanation per name, shared by every step text (a step lists the keys it uses). Keep them short:
# what it does to the model's matrix or fields, never how the code does it
TERMS = {
    'curl_curl': Term('Curl-curl operator', "The matrix form of Maxwell's equations for the electric field alone."),
    'eigenvector': Term('Eigenvector, eigenvalue',
                        'A field the matrix only rescales, and the factor it is rescaled by. Here: a resonance and '
                        'its frequency.'),
    'shift_invert': Term('Shift-invert',
                         'The solver works with the inverse of the matrix shifted to the target. The eigenvalues '
                         'nearest the target become the largest ones, which iterative solvers find first.'),
    'squared_cayley': Term('Squared Cayley map',
                           'A variant of shift-invert with two solves per round. It sends the static (zero-frequency) '
                           'solutions to zero, so they do not compete with the resonances.'),
    'nested_dissection': Term('Nested dissection',
                              'An ordering of the unknowns that cuts the mesh into pieces by thin layers, again and '
                              'again. It keeps the factors small.'),
    'lu': Term('LU factorisation',
               'The matrix written as a product of two triangular matrices. A solve is then two quick substitutions.'),
    'ldlt': Term('LDL^T factorisation',
                 'The matrix written as a product of triangular matrices, for a symmetric matrix: one triangle is '
                 'stored instead of two. A solve is then two quick substitutions.'),
    'mixed_precision': Term('Mixed precision',
                            'The factors are stored in single precision, half the memory. Each solve is corrected '
                            'with the double-precision matrix.'),
    'krylov_schur': Term('Krylov-Schur iteration',
                         'The standard iteration for a few eigenvalues of a large matrix. It keeps a limited set of '
                         'fields (the basis); when that is full it keeps the best candidates and continues.'),
    'arnoldi': Term('Arnoldi iteration (ARPACK)',
                    'The standard iteration for a few eigenvalues of a large matrix, from the ARPACK library. It '
                    'keeps a limited set of fields (the basis) and restarts when that is full.'),
    'rayleigh_quotient': Term('Rayleigh quotient',
                              'The eigenvalue computed from a field and the matrix. It is far more accurate than the '
                              'field it is computed from.'),
    'pml': Term('Perfectly matched layer',
                'The absorbing layer around the model that lets outgoing waves leave without reflection.'),
}


@dataclass(frozen=True)
class HeldObject:
    """A memory item a step creates: its label as the memory estimator books it (before the owner prefixes of
    MemoryEstimate.labelled, a solver_item tag included), the key of the last step it is held through ('' = beyond
    the last step) and, when the code allocates it earlier than the step that uses it, the key of that earlier step."""
    label: str
    until: str = ''
    since: str = ''


@dataclass(frozen=True)
class MethodStep:
    """One step of a solve: key (unique in its method), title (what happens, in the user's words; a method's name in
    brackets), text (one or two short sentences on what happens to the model, with its numbers: no theory, the names
    are explained by terms), the solver job doing it (role; '' = the physics itself), the TERMS keys of the names it
    uses, the memory items it creates (HeldObject, or a bare label held beyond the last step) and the labels of the
    run-time items that price its work (as the recipe names them, without prefixes)."""
    key: str
    title: str
    text: str
    role: str = ''
    terms: tuple = ()
    creates: tuple = ()
    work: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, 'terms', tuple(self.terms))
        object.__setattr__(self, 'work', tuple(str(label) for label in self.work))
        object.__setattr__(self, 'creates', tuple(held if isinstance(held, HeldObject) else HeldObject(str(held))
                                                  for held in self.creates))
        unknown = [name for name in self.terms if name not in TERMS]
        if unknown:
            raise ValueError(f"method step '{self.key}': unknown term(s) {', '.join(unknown)} (core.solve_method.TERMS)")


@dataclass(frozen=True)
class SolveMethod:
    """The steps of one physics' solve in the study, in run order. owner: the label prefix of the memory items its
    steps name (set by MemoryEstimate.labelled; '' as the estimator returns it). resolved ((role, setting name, text)):
    what a solver setting left on automatic becomes in this model, shown beside the setting. set_up: one or two
    short sentences on what the build already fixes or computes for this solve (shown in the physics' set-up box)."""
    steps: tuple
    owner: str = ''
    resolved: tuple = ()
    set_up: str = ''

    def __post_init__(self):
        object.__setattr__(self, 'steps', tuple(self.steps))
        object.__setattr__(self, 'resolved', tuple(tuple(entry) for entry in self.resolved))
        keys = [step.key for step in self.steps]
        if len(set(keys)) != len(keys):
            raise ValueError(f'solve method: duplicate step keys in {keys}')
        seen = set()
        for index, step in enumerate(self.steps):
            for held in step.creates:
                if held.label in seen:
                    raise ValueError(f"solve method: memory item '{held.label}' is created by two steps")
                seen.add(held.label)
                if held.until and (held.until not in keys or keys.index(held.until) < index):
                    raise ValueError(f"solve method: step '{step.key}' holds '{held.label}' until '{held.until}', "
                                     'which is no step at or after it')
                if held.since and (held.since not in keys or keys.index(held.since) > index):
                    raise ValueError(f"solve method: step '{step.key}' holds '{held.label}' since '{held.since}', "
                                     'which is no step at or before it')

    def labels(self) -> tuple:
        """Labels of every memory item its steps create."""
        return tuple(held.label for step in self.steps for held in step.creates)

    def labelled(self, prefix):
        """Copy whose owner carries '<prefix>' in front (as MemoryEstimate.labelled prefixes the item labels)."""
        return replace(self, owner=f'{prefix}: {self.owner}' if self.owner else str(prefix))

    def with_items(self, labels):
        """Copy without the created items whose label is not in `labels` (zero-byte items an estimate drops)."""
        labels = set(labels)
        return replace(self, steps=tuple(replace(step, creates=tuple(held for held in step.creates
                                                                     if held.label in labels))
                                         for step in self.steps))
