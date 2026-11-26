"""Rewriting a program at some of its variables.

A variable of a program is located by a `Target`: a path, the position of one call op in
each body on the way from the root, and the variable's wires in the body the path
reaches.  Three rewrites act at targets, each changing only the bodies on their paths:

    expose   the wires become new outputs of their body, and each call on the path passes
             them up, to new outputs of the root;
    open     every read of the wires, by an op or as an output, reads a new input of their
             body instead, which each call on the path passes down from a new input of the
             root; the op defining the wires stays, and simplification removes it where
             nothing else reads it;
    fix      every read of the wires reads a constant instead, recorded just after the op
             defining them; no interface changes.

A body on a path is copied before it is changed, and the call on the path is pointed at
the copy, so that other calls of the same body are unchanged.  New inputs and outputs
follow the existing ones, in the order of the targets.

The wires and op positions of a body stay as they were, apart from those `fix` adds: its
constants are inserted among the ops, which moves the ops after them.  `Moved` records
how a rewrite moved positions and wires, so that a variable located before the rewrite can
be located after it, and so that labels kept per body and op position can follow.

    >>> from pylea import DPP, Bool, flip
    >>> from pylea.ir.reference import semantics
    >>> @DPP
    ... def either() -> Bool:
    ...     a = flip(0.25)
    ...     b = flip(0.5)
    ...     return a | b
    >>> fixed, moved = rewritten(either.program(), [Target((), (0,))], "fix", [(1,)])
    >>> semantics(fixed).ravel().tolist()
    [0.0, 1.0]
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NamedTuple, Sequence

from pylea.ir.body import Body, Op
from pylea.ir.prim import Prim
from pylea.ir.program import Program, intern_with_remap

type Kind = Literal["expose", "open", "fix"]


class Target(NamedTuple):
    """A variable of a program: the position of the call op in each body on the way from
    the root, and the variable's wires in the body that reaches."""

    path: tuple[int, ...]
    wires: tuple[int, ...]


@dataclass(frozen=True)
class Moved:
    """How a rewrite moved what a `Target` locates.

    `positions` gives, for each body in which `fix` inserted constants, keyed by its path
    before the rewrite, the new position of each of its ops.  `wires` gives, for each wire
    `open` or `fix` replaced, keyed by the path of its body and the wire, the wire now
    carrying its value.  `origins` gives, for each body of the result, the body of the
    program rewritten it stands for, and its path where it is a copy made on a path.
    """

    positions: dict[tuple[int, ...], tuple[int, ...]]
    wires: dict[tuple[tuple[int, ...], int], int]
    origins: dict[int, tuple[int, tuple[int, ...] | None]]

    def located(self, target: Target) -> Target:
        """Where `target`, located in the program rewritten, is in the result."""
        path = []
        for depth, j in enumerate(target.path):
            moved = self.positions.get(target.path[:depth])
            path.append(moved[j] if moved else j)
        return Target(tuple(path),
                      tuple(self.wires.get((target.path, w), w) for w in target.wires))


class _Request(NamedTuple):
    """One target, as `rewritten` walks down its path: the target's position in the list,
    what is left of its path, its wires and, for `fix`, the value of each wire."""

    order: int
    rest: tuple[int, ...]
    wires: tuple[int, ...]
    values: tuple[int, ...]


def rewritten(program: Program, targets: Sequence[Target], kind: Kind,
              values: Sequence[tuple[int, ...]] = ()) -> tuple[Program, Moved]:
    """`program` rewritten by `kind` at each of `targets`, as the module docstring says,
    and how the rewrite moved them.

    For ``"fix"``, `values` holds one tuple per target, the value of each of its wires as
    an unsigned integer of the wire's width.  The result is interned.  Raises `ValueError`
    where a position on a path is not a call.
    """
    if kind == "fix" and len(values) != len(targets):
        raise ValueError(f"fix needs one value per target; got {len(values)} for "
                         f"{len(targets)}")
    bodies = list(program.bodies)
    copies: dict[int, tuple[int, tuple[int, ...]]] = {}
    positions: dict[tuple[int, ...], tuple[int, ...]] = {}
    replaced: dict[tuple[tuple[int, ...], int], int] = {}

    def visit(index: int, requests: list[_Request],
              path: tuple[int, ...]) -> tuple[int, dict[int, list[int]], dict[int, list[int]]]:
        """The index of the copy of body `index` rewritten for `requests`, and the widths
        of its new inputs and outputs, per target."""
        body = bodies[index]
        bits = list(body.bits)
        ops = list(body.ops)
        outputs = list(body.outputs)
        new_inputs: dict[int, list[int]] = {}
        new_outputs: dict[int, list[int]] = {}

        def fresh(width: int) -> int:
            bits.append(width)
            return len(bits) - 1

        def read_instead(old: int, new: int) -> None:
            for j, op in enumerate(ops):
                if old in op.args:
                    ops[j] = Op(op.callee, tuple(new if w == old else w for w in op.args),
                                op.outs)
            outputs[:] = [new if w == old else w for w in outputs]

        here = [r for r in requests if not r.rest]
        below: dict[int, list[_Request]] = {}
        for r in requests:
            if r.rest:
                below.setdefault(r.rest[0], []).append(r)
        for j in sorted(below):
            op = ops[j]
            if not op.is_call:
                raise ValueError(f"position {j} of the body at path {path} is not a call")
            assert isinstance(op.callee, int)
            child, child_inputs, child_outputs = visit(
                op.callee, [r._replace(rest=r.rest[1:]) for r in below[j]], path + (j,))
            args, outs = list(op.args), list(op.outs)
            for order in sorted(child_inputs):
                for width in child_inputs[order]:
                    w = fresh(width)
                    args.append(w)
                    new_inputs.setdefault(order, []).append(w)
            for order in sorted(child_outputs):
                for width in child_outputs[order]:
                    w = fresh(width)
                    outs.append(w)
                    new_outputs.setdefault(order, []).append(w)
            ops[j] = Op(child, tuple(args), tuple(outs))

        producer = {w: j for j, op in enumerate(ops) for w in op.outs}
        inserted: list[tuple[int, int, Op]] = []        # before which op, order, the op
        for r in here:
            if kind == "expose":
                new_outputs.setdefault(r.order, []).extend(r.wires)
                continue
            for k, w in enumerate(r.wires):
                new = fresh(bits[w])
                read_instead(w, new)
                replaced[(path, w)] = new
                if kind == "open":
                    new_inputs.setdefault(r.order, []).append(new)
                else:
                    inserted.append((producer.get(w, -1) + 1, len(inserted),
                                     Op(Prim.const(r.values[k], bits[w]), (), (new,))))

        if inserted:
            inserted.sort()
            placed: list[Op] = []
            moved_to: list[int] = []
            pending = iter(inserted)
            next_one = next(pending, None)
            for j, op in enumerate(ops + [None]):
                while next_one is not None and next_one[0] == j:
                    placed.append(next_one[2])
                    next_one = next(pending, None)
                if op is not None:
                    moved_to.append(len(placed))
                    placed.append(op)
            ops = placed
            positions[path] = tuple(moved_to)

        inputs = list(body.inputs) + [w for order in sorted(new_inputs)
                                      for w in new_inputs[order]]
        outputs += [w for order in sorted(new_outputs) for w in new_outputs[order]]
        bodies.append(Body(tuple(bits), tuple(inputs), tuple(outputs), tuple(ops)))
        copies[len(bodies) - 1] = (index, path)
        return (len(bodies) - 1,
                {order: [bits[w] for w in ws] for order, ws in new_inputs.items()},
                {order: [bits[w] for w in ws] for order, ws in new_outputs.items()})

    requests = [_Request(i, t.path, tuple(t.wires),
                         tuple(values[i]) if kind == "fix" else ())
                for i, t in enumerate(targets)]
    root, _, _ = visit(program.root, requests, ())
    result, remap = intern_with_remap(Program(tuple(bodies), root))
    origins: dict[int, tuple[int, tuple[int, ...] | None]] = {}
    for before, after in remap.items():
        origin, path = copies.get(before, (before, None))
        origins.setdefault(after, (origin, path))
    return result, Moved(positions, replaced, origins)
