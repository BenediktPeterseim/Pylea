"""The semantics of a small PP at given values of its parameters, as a test oracle.

Fixing every draw of a PP to a number leaves a DPP: each coin flip and categorical draw
reading a parameter becomes one with the probabilities its argument has at those numbers.
`fixed` builds that DPP as a `pylea.ir.program.Program`, with every call of a PP body
spliced in, so that each call draws its own parameters, and every call of a DPP body kept;
a term (`pylea.pp.ir.Term`) becomes its value at the numbers it reads
(`pylea.pp.terms.exact_value`), its program's own draws being integrated;
records observed by `pylea.pp.ir.Given` become one call of their program each, as many
times as each is counted, with the observations of its outputs; `semantics_at` enumerates
it with `pylea.ir.reference.semantics`.  `parameters` lists the
priors of the draws in the order `fixed` takes their values: the order in which a walk of
the main body meets them, entering each call of a PP body where it stands.

    >>> from pylea.ir.prim import Prim
    >>> from pylea.pp.ir import Draw, Flip, PPBodyBuilder, PPProgram
    >>> from pylea.pp.priors import Beta
    >>> b = PPBodyBuilder()
    >>> (theta,) = b.emit(Draw(Beta(2, 98)), ())
    >>> (x,) = b.emit(Flip(), (theta,))
    >>> (y,) = b.emit(Flip(), (theta,))
    >>> (both,) = b.emit(Prim.and_(), (x, y))
    >>> prog = PPProgram((b.finish(inputs=(), outputs=(both,)),), root=0)
    >>> parameters(prog)
    [Beta(a=2.0, b=98.0)]
    >>> semantics_at(prog, [0.5]).ravel().tolist()
    [0.75, 0.25]

Without its draws fixed, the semantics is the integral of this over the priors, which the
tests compute from closed-form moments where the PP's semantics is a polynomial in its
parameters.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from pylea.ir.body import Body, BodyBuilder, Op
from pylea.ir.prim import Prim
from pylea.ir.program import Program
from pylea.ir.reference import semantics
from pylea.ir.prim import Tag
from pylea.pp.ir import (Apply, Categorical, Compare, Component, Constant, Draw, Flip,
                         Given, Map, PPBody, PPProgram, Row, Rows, Scalar, Simplex, Term,
                         kinds_of)
from pylea.pp.priors import Dirichlet, DirichletRows, Prior
from pylea.pp.terms import exact_value


def parameters(prog: PPProgram) -> list[Prior]:
    """The prior of each draw of `prog`, in the order `fixed` takes their values."""
    found: list[Prior] = []

    def walk(i: int) -> None:
        body = prog.bodies[i]
        if not isinstance(body, PPBody):
            return
        for op in body.ops:
            if isinstance(op.callee, Draw):
                found.append(op.callee.prior)
            elif isinstance(op.callee, int):
                walk(op.callee)
            elif isinstance(op.callee, Given):
                for _ in range(sum(op.callee.counts)):
                    walk(op.callee.body)

    walk(prog.root)
    return found


def fixed(prog: PPProgram, values: Sequence) -> Program:
    """The DPP `prog` is with the draws fixed to `values`, one per entry of
    `parameters(prog)`: a number for a real parameter, a sequence of numbers for a point of
    a simplex, and a sequence of such points, one per row, for a table.

    Raises `ValueError` for a wrong number of values, a value outside its prior's support,
    a probability outside ``[0, 1]`` read by a coin flip, a value that is not a real number
    (a division by 0, the logarithm of 0, or a `map` value its type cannot hold), and a
    main body with a continuous input, which would need a value too.
    """
    # The DPP bodies keep their calls among themselves; the flat main body comes last.
    dpp_index = {i: k for k, i in enumerate(
        i for i, b in enumerate(prog.bodies) if isinstance(b, Body))}
    table: list[Body] = []
    for i, k in dpp_index.items():
        b = prog.bodies[i]
        assert isinstance(b, Body)
        table.append(Body(b.bits, b.inputs, b.outputs, tuple(
            op if isinstance(op.callee, Prim) else Op(dpp_index[op.callee], op.args, op.outs)
            for op in b.ops)))
    builder = BodyBuilder(table)
    given: Iterator = iter(values)
    known: dict[int, int] = {}                  # the wires holding a constant bit
    count = len(parameters(prog))
    if len(values) != count:
        raise ValueError(f"fixed: the PP has {count} draws; got {len(values)} values")

    def run(i: int, env: dict[int, Any]) -> list[Any]:
        """The outputs of body `i`, given its inputs in `env`: for a discrete wire the
        wire of the flat body holding it, for a continuous one its value."""
        body = prog.bodies[i]
        if isinstance(body, Body):
            outs = builder.emit(dpp_index[i], tuple(env[w] for w in body.inputs))
            return list(outs)
        kinds = kinds_of(body)
        for op in body.ops:
            args: list[Any] = [env[w] for w in op.args]
            callee = op.callee
            if isinstance(callee, Prim):
                results: Sequence[Any] = builder.emit(callee, args)
                if callee.tag is Tag.CONST:
                    value, n = callee.params
                    known.update((w, (value >> (n - 1 - i)) & 1)
                                 for i, w in enumerate(results))
            elif isinstance(callee, Term):
                raws = []
                for w, a in zip(op.args, args):
                    if isinstance(kinds[w], int):
                        if a not in known:
                            raise ValueError("fixed: a term whose discrete argument is not "
                                             "a constant")
                        raws.append(known[a])
                    else:
                        raws.append(a.tolist() if isinstance(a, np.ndarray) else float(a))
                value = exact_value(prog, callee, raws)
                if value is None:               # the run has weight 0
                    (one,) = builder.emit(Prim.const(1, 1), ())
                    builder.emit(Prim.from_matrix(np.array([[0.0, 0.0]])), (one,))
                    value = (tuple(1.0 / len(callee.patterns) for _ in callee.patterns)
                             if callee.kind == "probability_mass_function"
                             else min(callee.values))
                results = [np.array(value) if isinstance(value, tuple) else value]
            elif isinstance(callee, int):
                callee_body = prog.bodies[callee]
                results = run(callee, dict(zip(callee_body.inputs, args)))
            elif isinstance(callee, Given):
                results = []
                target = prog.bodies[callee.body]
                target_kinds = kinds_of(target)
                for (inputs, observed), count in zip(callee.records, callee.counts):
                    for _ in range(count):
                        free = iter(args)
                        values: list[Any] = []
                        for w, value in zip(target.inputs, inputs):
                            if value is None:
                                values.append(next(free))
                            elif isinstance(target_kinds[w], int):
                                (bit,) = builder.emit(Prim.const(int(value), 1), ())
                                known[bit] = int(value)
                                values.append(bit)
                            else:
                                values.append(float(value))
                        outs = run(callee.body, dict(zip(target.inputs, values)))
                        for out, bit in zip(outs, observed):
                            if bit is not None:
                                row = np.zeros((1, 2))
                                row[0, bit] = 1.0
                                builder.emit(Prim.from_matrix(row), (out,))
            elif isinstance(callee, Draw):
                results = [_checked(next(given), callee.prior)]
            elif isinstance(callee, Constant):
                value = callee.value
                results = [np.array(value) if isinstance(value, tuple) else value]
            elif isinstance(callee, Row):
                results = [np.asarray(args[0])[callee.index]]
            elif isinstance(callee, Apply):
                results = [callee.operation.evaluate(*args)]
            elif isinstance(callee, Component):
                results = [float(args[0][callee.index])]
            elif isinstance(callee, Compare):
                bit = int(callee.evaluate(float(args[0]), float(args[1])))
                results = builder.emit(Prim.const(bit, 1), ())
            elif isinstance(callee, Map):
                raws = [tuple(float(v) for v in a) if isinstance(a, np.ndarray) else float(a)
                        for a in args]
                value = callee.function(*raws)
                kind = callee.gives[0]
                if isinstance(kind, int):
                    assert isinstance(value, int)
                    results = builder.emit(Prim.const(value, len(callee.gives)), ())
                else:
                    results = [np.array(value) if isinstance(kind, Simplex) else value]
            elif isinstance(callee, Flip):
                p = float(args[0])
                if not 0.0 <= p <= 1.0:
                    raise ValueError(f"fixed: a coin flip reads the probability {p}")
                results = builder.emit(Prim.flip(p), ())
            else:
                assert isinstance(callee, Categorical)
                if callee.row_of:
                    # A table over the parents' bits: the column of each pattern is its row.
                    table = np.asarray(args[0])
                    matrix = np.zeros((2 ** callee.out_bits, len(callee.row_of)))
                    for q, r in enumerate(callee.row_of):
                        matrix[list(callee.patterns), q] = table[r]
                    results = builder.emit(Prim.from_matrix(matrix), args[1:])
                else:
                    column = np.zeros((2 ** callee.out_bits, 1))
                    for pattern, w in zip(callee.patterns, args[0]):
                        column[pattern, 0] = w
                    results = builder.emit(Prim.from_matrix(column), ())
            env.update(zip(op.outs, results))
        return [env[w] for w in body.outputs]

    root = prog.main
    widths = [kinds_of(root)[w] for w in root.inputs]
    if any(isinstance(kind, (Scalar, Simplex, Rows)) for kind in widths):
        raise ValueError("fixed: the main body has a continuous input")
    inputs = [builder.fresh(kind) for kind in widths if isinstance(kind, int)]
    outputs = run(prog.root, dict(zip(root.inputs, inputs)))
    table.append(builder.finish(inputs, outputs))
    return Program(tuple(table), len(table) - 1)


def _checked(value, prior: Prior):
    """`value` as a float or an array of floats, or `ValueError` unless it is a value
    `prior` can draw."""
    if isinstance(prior, DirichletRows):
        table = np.asarray(value, dtype=float)
        allowed = np.array(prior.rows) > 0
        if (table.shape != allowed.shape or np.any(table < 0) or np.any(table[~allowed] > 0)
                or not np.allclose(table.sum(axis=1), 1.0)):
            raise ValueError(f"fixed: {value!r} is not a table of {prior.count} points of "
                             f"the simplex over {prior.size} elements, each 0 where its row "
                             "allows no value")
        return table
    if isinstance(prior, Dirichlet):
        point = np.asarray(value, dtype=float)
        zero = [c == 0 for c in prior.concentrations]
        if (point.shape != (prior.size,) or np.any(point < 0) or np.any(point[zero] > 0)
                or not np.isclose(point.sum(), 1.0)):
            raise ValueError(f"fixed: {value!r} is not a point of the simplex over "
                             f"{prior.size} elements")
        return point
    number = float(value)
    low, high = prior.support
    if not low <= number <= high:
        raise ValueError(f"fixed: {value!r} is outside the support [{low}, {high}] of "
                         f"{prior}")
    return number


def semantics_at(prog: PPProgram, values: Sequence) -> np.ndarray:
    """The semantics of `prog` with its draws fixed to `values`, by enumeration."""
    return semantics(fixed(prog, values))
