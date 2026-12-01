"""Terms at numbers: the exact value of `prob`, `probability_mass_function` or `expectation`
of a program at given arguments.

A `pylea.pp.ir.Term` is the normalised semantics of its program at its arguments.  Where
the arguments are numbers, `at_arguments` gives the program of the term with its inputs
set to them, a PP without inputs, and `exact_value` computes the term's value from it, by
elimination of the parameters it draws (`pylea.pp.eliminate`) and the exact engine of DPPs.
Elimination replaces a term whose arguments are numbers by this value, and the oracle of
`pylea.pp.reference` computes terms this way.

    >>> from pylea.pp.ir import SCALAR, Flip, PPBodyBuilder, PPProgram, Term
    >>> b = PPBodyBuilder()
    >>> p = b.fresh(SCALAR)                 # a real input, the coin's probability
    >>> (x,) = b.emit(Flip(), (p,))
    >>> coin = PPProgram((b.finish((p,), (x,)),), 0)
    >>> exact_value(coin, Term("prob", 0, (0, 1), (0.0, 1.0)), [0.25])
    0.25
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pylea.ir.prim import Prim
from pylea.pp.ir import (Constant, PPBodyBuilder, PPProgram, Rows, Scalar, Simplex, Term,
                         kinds_of)


def at_arguments(prog: PPProgram, term: Term, args: Sequence) -> PPProgram:
    """The program of `term`, whose bodies are those of `prog`, with its inputs set to
    `args`: a float for a real input, a sequence of floats for a point of a simplex, a
    sequence of such points for a table, and 0 or 1 for a one-bit input."""
    bodies = list(prog.bodies)
    builder = PPBodyBuilder(bodies)
    callee = bodies[term.body]
    kinds = kinds_of(callee)
    wires = []
    for w, value in zip(callee.inputs, args, strict=True):
        kind = kinds[w]
        if isinstance(kind, Scalar):
            (x,) = builder.emit(Constant(float(value)), ())
        elif isinstance(kind, Simplex):
            (x,) = builder.emit(Constant(tuple(float(v) for v in value)), ())
        elif isinstance(kind, Rows):
            (x,) = builder.emit(Constant(tuple(tuple(float(v) for v in row)
                                               for row in value)), ())
        else:
            assert kind == 1, kind
            (x,) = builder.emit(Prim.const(int(value), 1), ())
        wires.append(x)
    outputs = builder.emit(term.body, wires)
    bodies.append(builder.finish((), outputs))
    return PPProgram(tuple(bodies), len(bodies) - 1)


def exact_table(prog: PPProgram, describe=None) -> np.ndarray:
    """The semantics of `prog`, a PP without inputs, as a column over its output patterns,
    up to a positive factor: its parameters eliminated, then the exact engine of DPPs.
    `describe` says what a message of elimination calls a step, as for
    `pylea.pp.eliminate.eliminated_program`.

    Raises what elimination and the exact engine raise for a program they refuse.
    """
    from pylea.compile.planner import plan_compilation
    from pylea.eval.interp import evaluate_certified
    from pylea.pp.eliminate import eliminated_program
    from pylea.syntax.compiled import DEFAULT_KAPPA

    program = eliminated_program(prog) if describe is None else eliminated_program(
        prog, describe)
    compiled = plan_compilation(program, kappa=DEFAULT_KAPPA, simplify=True)
    return evaluate_certified(compiled.plans, compiled.root).array


def exact_value(prog: PPProgram, term: Term, args: Sequence, describe=None
                ) -> float | tuple[float, ...] | None:
    """The value of `term` at `args`, whose bodies are those of `prog`: a float, or a tuple
    of floats for a probability mass function; `None` where the program's total
    probability at `args` is 0, which leaves the value undefined.  `describe` says what a
    message calls a step of a body of `prog`."""
    values, zero = term.normalised(exact_table(at_arguments(prog, term, args),
                                               _described(describe, len(prog.bodies))))
    if zero[0]:
        return None
    if term.kind == "probability_mass_function":
        return tuple(float(v) for v in values[:, 0])
    return float(values[0])


def _described(describe, size: int):
    """`describe` for the bodies of a program of `size` bodies, the body `at_arguments`
    adds called by what it does; `None` for `None`."""
    if describe is None:
        return None

    def described(body: int, j: int) -> str:
        return describe(body, j) if body < size else "the arguments of the term"
    return described
