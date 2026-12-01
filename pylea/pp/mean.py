"""The exact mean of a continuous output of a PP, where its value is a number plus a
combination, with numbers as coefficients, of terms whose programs observe nothing.

Let `f` return ``c_0 + sum_k c_k x_k``, each ``x_k`` the value ``pi_k(a_k)`` of a term,
`prob` or `expectation`, or a component of a `probability_mass_function`, of a program
`g_k` at arguments ``a_k``.  The mean of the output under the semantics of `f`, its
observations included, is ``c_0 + sum_k c_k E[pi_k(a_k)]``.  Where `g_k` observes nothing,
its total probability is 1 at every argument, so ``pi_k(a_k)`` is the probability, or the
mean, that a call ``g_k(a_k)`` gives; a fresh call, made beside everything else `f` does,
leaves the semantics of `f` unchanged.  So ``E[pi_k(a_k)]`` is the query, `prob` or
`expectation`, of the PP `f` with that call added and returned: one that elimination
computes exactly where it applies.

`called` builds that PP's program, and `exact_mean` computes the mean this way, or gives
`None` where the output is not of this form, a term's program observes, or elimination
refuses one of the PPs.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from pylea.compile.lower import ExactInferenceInfeasible
from pylea.ir.prim import Prim
from pylea.pp.ir import (Apply, Component, Constant, Operation, PPBody, PPBodyBuilder,
                         PPProgram, Term, Given, kinds_of)


type Found = tuple[float, list[tuple[float, int, int | None]]] | None


def affine_in_terms(program: PPProgram, wire: int) -> Found:
    """The wire `wire` of the main body of `program` as ``c_0 + sum_k c_k x_k``: `c_0` and
    the triples ``(c_k, op, component)``, `op` the position of the term and `component`
    the element's index for a component of a probability mass function, `None` otherwise;
    `None` where the wire is not of this form within the main body."""
    body = program.main
    producer = {w: j for j, op in enumerate(body.ops) for w in op.outs}

    def walk(w: int) -> Found:
        j = producer.get(w)
        if j is None:
            return None
        op = body.ops[j]
        callee = op.callee
        if isinstance(callee, Constant) and not isinstance(callee.value, tuple):
            return float(callee.value), []
        if isinstance(callee, Term) and callee.kind != "probability_mass_function":
            found: list[tuple[float, int, int | None]] = [(1.0, j, None)]
            return 0.0, found
        if isinstance(callee, Component):
            source = producer.get(op.args[0])
            if source is not None and isinstance(body.ops[source].callee, Term):
                component: list[tuple[float, int, int | None]] = [(1.0, source,
                                                                    callee.index)]
                return 0.0, component
            return None
        if not isinstance(callee, Apply):
            return None
        walked = [walk(a) for a in op.args]
        parts = [p for p in walked if p is not None]
        if len(parts) < len(walked):
            return None
        operation = callee.operation
        if operation is Operation.NEG:
            ((c0, terms),) = parts
            return -c0, [(-c, k, e) for c, k, e in terms]
        if operation in (Operation.ADD, Operation.SUB):
            (a0, at), (b0, bt) = parts
            sign = 1.0 if operation is Operation.ADD else -1.0
            return a0 + sign * b0, at + [(sign * c, k, e) for c, k, e in bt]
        if operation is Operation.DIV:
            (a0, at), (b0, bt) = parts
            if bt or b0 == 0:
                return None
            return a0 / b0, [(c / b0, k, e) for c, k, e in at]
        if operation is Operation.MUL:
            (a0, at), (b0, bt) = parts
            if at and bt:
                return None
            scale, c0, terms = (b0, a0, at) if not bt else (a0, b0, bt)
            return scale * c0, [(scale * c, k, e) for c, k, e in terms]
        return None

    return walk(wire)


def observes_nothing(program: PPProgram, root: int) -> bool:
    """Whether the program whose main body is `root` conditions on nothing: every
    primitive it reaches, through calls and terms, sums to 1 in each column."""
    seen: set[int] = set()
    pending = [root]
    while pending:
        index = pending.pop()
        if index in seen:
            continue
        seen.add(index)
        for op in program.bodies[index].ops:
            callee = op.callee
            if isinstance(callee, Prim) and not callee.is_discardable or isinstance(
                    callee, Given):
                return False
            if isinstance(callee, int):
                pending.append(callee)
            elif isinstance(callee, Term):
                pending.append(callee.body)
    return True


def called(program: PPProgram, j: int) -> PPProgram:
    """`program` with one more call, at the end of its main body, of the program of the
    term at position `j`, with the term's arguments, the call's outputs being the main
    body's outputs instead of its own."""
    body = program.main
    assert isinstance(body, PPBody)
    term = body.ops[j].callee
    assert isinstance(term, Term)
    builder = PPBodyBuilder(program.bodies)
    builder.kinds = list(kinds_of(body))
    builder.ops = list(body.ops)
    outputs = builder.emit(term.body, body.ops[j].args)
    bodies = list(program.bodies)
    bodies[program.root] = builder.finish(body.inputs, outputs)
    return PPProgram(tuple(bodies), program.root)


def _without_outputs(program: PPProgram) -> PPProgram:
    """`program` with its main body returning nothing."""
    body = program.main
    assert isinstance(body, PPBody)
    bodies = list(program.bodies)
    bodies[program.root] = PPBody(body.kinds, body.inputs, (), body.ops)
    return PPProgram(tuple(bodies), program.root)


def exact_mean(program: PPProgram, describe: Callable[[int, int], str],
               distribution_of: Callable[[PPProgram, int], np.ndarray]) -> float | None:
    """The mean of the one continuous output of `program`, a PP without inputs, computed
    as the module docstring says, or `None` where that does not apply.
    ``distribution_of(program, bits)`` gives the normalised distribution over the output
    patterns of a PP program with `bits` one-bit outputs, raising
    `pylea.compile.lower.ExactInferenceInfeasible` where elimination or the exact engine
    refuses it, and `ZeroDivisionError` where its total probability is 0, which
    `exact_mean` passes on."""
    root = program.main
    found = affine_in_terms(program, root.outputs[0])
    if found is None:
        return None
    c0, terms = found
    if not terms:
        # A number, where the PP has positive total probability; otherwise undefined, and
        # `ZeroDivisionError` as for a DPP.
        try:
            distribution_of(_without_outputs(program), 0)
        except ExactInferenceInfeasible:
            return None
        return c0
    mean = c0
    for c, j, component in terms:
        term = root.ops[j].callee
        assert isinstance(term, Term)
        if not observes_nothing(program, term.body):
            return None
        bits = len(program.bodies[term.body].outputs)       # one-bit wires
        try:
            distribution = distribution_of(called(program, j), bits)
        except ExactInferenceInfeasible:
            return None
        if term.kind != "prob" and np.delete(distribution, list(term.patterns)).any():
            raise ValueError(f"{describe(program.root, j)}: the program puts probability on "
                             "a bit pattern that encodes no value of its output")
        if term.kind == "prob":
            value = float(distribution[1])
        elif component is not None:
            value = float(distribution[term.patterns[component]])
        else:
            value = float(np.asarray(term.values) @ distribution[list(term.patterns)])
        mean += c * value
    return mean
