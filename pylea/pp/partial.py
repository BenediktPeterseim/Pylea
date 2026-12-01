"""What the observations of one call of a PP body fix, given what its caller knows.

Elimination (`pylea.pp.eliminate`) analyses each call of a PP body for what its caller knows
about it: the constant bits of its inputs, and for each discrete output its *context*,
whether the caller reads it (`READ`), does not read it (`UNREAD`), or observes it to the
bit 0 or 1.  `facts` finds, for one such call:

* *known bits*: the constants, the inputs the caller knows, the results of comparisons
  and maps of numbers, and the results of each deterministic primitive that its known
  arguments fix;
* the *effective arguments* of each step: its arguments not known on which its results
  depend, given the known ones, so that a `match` whose selector is known reads only the
  value it chooses;
* *weight-only* steps: observations, and steps whose results only weight-only steps read or
  the caller observes or does not read;
* *cones*: the results of some steps, the groups, with the weight-only steps reachable from
  them.  Groups whose cones share a step, or whose cone reads another's results, form one
  cone.  Its weight, a table over the groups' wires, is the contraction of its steps'
  tables, an output the caller observes counting as an observation of its value, and each
  DPP it calls as the table of that DPP, which the exact engine computes once
  (`DppTables`).  Where the table is a constant `c` times the indicator of one value on
  some wires, and does not depend on the others, the cone *pins* those wires to their
  values.

A cone may also read *choosing* wires, which the caller names: variables computed from no
parameter, such as a variable choosing between structures.  It then pins for each value of
them: its table at each value is a constant times an indicator, as above, the constant and
the pinned values depending on the value.  Such a cone pins nothing for substitution; rule
2 updates its parameters for each value of the choosing wires.

On every run of positive weight a pinned wire holds its value.  So every step outside the
pinning cone may read the value instead of the wire, which the known bits then include
(substitution), and the passes repeat until nothing more is pinned; a coin flip of a
parameter whose result is pinned is an observation that rule 2 can absorb; and a call whose
results a cone of its own results pins can pass that observation to the callee, as a
context.

    >>> from pylea.ir.prim import Prim
    >>> from pylea.pp.ir import PPBodyBuilder, PPProgram
    >>> b = PPBodyBuilder()
    >>> (x,) = b.emit(Prim.flip(0.3), ())
    >>> (y,) = b.emit(Prim.flip(0.6), ())
    >>> (both,) = b.emit(Prim.and_(), (x, y))
    >>> _ = b.emit(Prim.observe(), (both,))
    >>> (z,) = b.emit(Prim.and_(), (x, y))
    >>> program = PPProgram((b.finish(inputs=(), outputs=(z,)),), root=0)
    >>> found = facts(program, 0, (), (READ,))
    >>> sorted(found.pins.items())
    [(0, (1, 0)), (1, (1, 0))]
    >>> found.seen(4, x), found.seen(2, x)
    (1, None)

The observation pins both coin flips to true; the second `&`, outside its cone, reads them
as constants, while the first, inside it, reads the coin flips.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from pylea.ir.body import Body
from pylea.ir.prim import Prim, Tag
from pylea.ir.program import Program
from pylea.pp.ir import (Apply, Compare, Component, Constant, Map, PPBody, PPProgram, Row,
                         kinds_of)

READ = None
UNREAD = -1

# The most columns of a primitive's matrix, over its arguments not known, read to find on
# which of them its results depend; beyond, every argument not known counts as effective.
_EFFECTIVE_COLUMNS = 1 << 12

# The most bits a cone's table spans, the bound of a dense table of `pylea.syntax.enum`.
_CONE_BITS = 20


@dataclass(frozen=True, slots=True)
class Cone:
    """One cone: its weight-only steps `ops`, the steps whose results are its groups,
    `producers` (an input wire `w` stands as ``-1 - w``), the wires it pins with their
    values, the logarithm of the constant its weight has at them, and the outputs whose
    observation by the caller its weight includes."""

    ops: frozenset[int]
    producers: frozenset[int]
    pinned: dict[int, int]
    log_constant: float
    observed: frozenset[int]
    # The choosing wires it reads, and for each of their patterns, the first the most
    # significant, the wires pinned and the logarithm of the constant (-inf for 0).
    choices: tuple[int, ...] = ()
    by_choice: tuple[tuple[dict[int, int], float], ...] = ()


class Facts:
    """What `facts` finds in one call of a PP body."""

    __slots__ = ("bits", "effective", "cones", "pins", "readers")

    def __init__(self) -> None:
        # The bits every step knows: constants, known inputs, and results they fix.
        self.bits: dict[int, int] = {}
        # Per step, its effective arguments.
        self.effective: list[tuple[int, ...]] = []
        self.cones: list[Cone] = []
        # Per pinned wire, its bit and the index of the cone pinning it.
        self.pins: dict[int, tuple[int, int]] = {}
        # Per wire, the steps reading it effectively.
        self.readers: dict[int, list[int]] = {}

    def seen(self, j: int, w: int) -> int | None:
        """The bit step `j` knows wire `w` to hold, or `None`: a known bit, or the value
        of a pinned wire, for a step outside the cone pinning it."""
        bit = self.bits.get(w)
        if bit is not None:
            return bit
        pin = self.pins.get(w)
        if pin is not None and j not in self.cones[pin[1]].ops:
            return pin[0]
        return None


class DppTables:
    """The matrix of each DPP body of a PP program, computed once by the exact engine
    where its inputs and outputs span at most ``2**20`` entries, for the cones that call
    it."""

    def __init__(self, program: PPProgram) -> None:
        self._index = {i: k for k, i in enumerate(
            i for i, b in enumerate(program.bodies) if isinstance(b, Body))}
        self._table = tuple(b.with_callees(self._index.__getitem__)
                            for b in program.bodies if isinstance(b, Body))
        self._matrices: dict[int, Prim | None] = {}

    def prim(self, body: int) -> Prim | None:
        """The matrix of the DPP body `body` of the program, as a primitive, or `None`
        where it would exceed the bound."""
        if body not in self._matrices:
            from pylea.compile.lower import compile_program
            from pylea.eval.interp import evaluate

            k = self._index[body]
            b = self._table[k]
            bits = sum(b.bits[w] for w in b.inputs + b.outputs)
            if bits > _CONE_BITS:
                self._matrices[body] = None
            else:
                array, log_scale = evaluate(*compile_program(Program(self._table, k)))
                matrix = np.asarray(array, dtype=float) * math.exp(log_scale)
                self._matrices[body] = Prim.from_matrix(matrix.reshape(
                    1 << sum(b.bits[w] for w in b.outputs),
                    1 << sum(b.bits[w] for w in b.inputs)))
        return self._matrices[body]


def facts(program: PPProgram, index: int, known: tuple[int | None, ...],
          contexts: tuple[int | None, ...], tables: DppTables | None = None,
          numbers: Mapping[int, object] | None = None,
          choosing: frozenset[int] = frozenset()) -> Facts:
    """The known bits, effective arguments, cones and pins of a call of body `index` of
    `program` with the bits `known` of its inputs (`None` where not known), the values
    `numbers` of its continuous inputs that are numbers, and the `contexts` of its
    outputs.  `tables` holds the matrices of the DPP bodies, for the cones that call
    them; `choosing` the choosing wires."""
    body = program.bodies[index]
    assert isinstance(body, PPBody)
    tables = tables if tables is not None else DppTables(program)
    found = Facts()
    fixed = _constant_bits(body, numbers or {})
    while True:
        _known_bits(program, body, known, fixed, found)
        cones = _cones(program, body, contexts, found, tables, choosing)
        for cone in cones:
            k = len(found.cones)
            found.cones.append(cone)
            for w, bit in cone.pinned.items():
                found.pins[w] = (bit, k)
        # Another round finds more only where a pinned value changes what a primitive or
        # a DPP outside its cone depends on; a draw's parents read it through `seen`.
        if not any(k not in cone.ops and _coneable(program, body.ops[k].callee)
                   for cone in cones for w in cone.pinned
                   for k in found.readers.get(w, [])):
            return found


def _constant_bits(body: PPBody, numbers: Mapping[int, object]) -> dict[int, int]:
    """The bits of the results of comparisons and maps into discrete values whose
    arguments are numbers: constants, inputs in `numbers`, and what arithmetic, components
    and rows compute from them.  A value that is not a real number, which computing it
    raises for, is left out; elimination names it."""
    values: dict[int, object] = dict(numbers)
    bits: dict[int, int] = {}
    for op in body.ops:
        callee = op.callee
        if not all(w in values for w in op.args):
            if isinstance(callee, Constant):
                values[op.outs[0]] = callee.value
            continue
        args = [values[w] for w in op.args]
        try:
            if isinstance(callee, Constant):
                values[op.outs[0]] = callee.value
            elif isinstance(callee, Apply):
                numbers_of = (float(a) for a in args)  # type: ignore[arg-type]
                values[op.outs[0]] = callee.operation.evaluate(*numbers_of)
            elif isinstance(callee, (Component, Row)):
                values[op.outs[0]] = args[0][callee.index]  # type: ignore[index]
            elif isinstance(callee, Compare):
                x, y = (float(a) for a in args)  # type: ignore[arg-type]
                bits[op.outs[0]] = int(callee.evaluate(x, y))
            elif isinstance(callee, Map):
                result = callee.function(*args)
                if isinstance(callee.gives[0], int):
                    n = len(op.outs)
                    bits.update((w, (int(result) >> (n - 1 - i)) & 1)  # type: ignore[arg-type]
                                for i, w in enumerate(op.outs))
                else:
                    values[op.outs[0]] = result
        except ValueError:
            continue
    return bits


def _known_bits(program: PPProgram, body: PPBody, known, fixed: dict[int, int],
                found: Facts) -> None:
    """Nothing, having filled the known bits, effective arguments and readers of `found`
    for its pins so far; `fixed` holds the bits comparisons and maps of numbers give."""
    kinds = kinds_of(body)
    found.bits = {w: b for w, b in zip(body.inputs, known) if b is not None}
    found.bits.update(fixed)
    found.effective = []
    for j, op in enumerate(body.ops):
        callee = op.callee
        args = [found.seen(j, w) for w in op.args]
        if isinstance(callee, Prim):
            effective, result = _prim_facts(callee, args)
            found.effective.append(tuple(op.args[i] for i in effective))
            if result is not None:
                n = len(op.outs)
                found.bits.update((w, (result >> (n - 1 - i)) & 1)
                                  for i, w in enumerate(op.outs))
        else:
            found.effective.append(tuple(
                w for w, a in zip(op.args, args)
                if isinstance(kinds[w], int) and a is None))
    found.readers = {}
    for j, ws in enumerate(found.effective):
        for w in ws:
            found.readers.setdefault(w, []).append(j)


# The facts of each primitive at each pattern of known arguments found so far.
_PRIM_FACTS: dict[tuple, tuple[list[int], int | None]] = {}


def _prim_facts(prim: Prim, args: list[int | None]) -> tuple[list[int], int | None]:
    """The positions of the arguments of `prim` its results depend on, given the known
    bits `args` (`None` where not known), and its result where they fix it; computed once
    for each primitive and pattern of known arguments."""
    key = (prim, tuple(args))
    found = _PRIM_FACTS.get(key)
    if found is None:
        found = _PRIM_FACTS[key] = _computed_prim_facts(prim, args)
    return found


def _computed_prim_facts(prim: Prim, args: list[int | None]
                         ) -> tuple[list[int], int | None]:
    unknown = [i for i, a in enumerate(args) if a is None]
    if prim.tag is Tag.DATA or (1 << len(unknown)) > _EFFECTIVE_COLUMNS:
        return unknown, None
    n = prim.in_bits
    base = sum(a << (n - 1 - i) for i, a in enumerate(args) if a is not None)
    u = len(unknown)
    columns = np.full(1 << u, base, dtype=np.int64)
    for k, i in enumerate(unknown):
        columns |= ((np.arange(1 << u) >> (u - 1 - k)) & 1) << (n - 1 - i)
    sub = prim.matrix[:, columns]
    effective = []
    positions = np.arange(1 << u)
    for k, i in enumerate(unknown):
        flipped = positions ^ (1 << (u - 1 - k))
        if not np.array_equal(sub, sub[:, flipped]):
            effective.append(i)
    result = None
    if not effective and prim.out_bits and prim.is_deterministic:
        column = sub[:, 0]
        nonzero = np.flatnonzero(column)
        if len(nonzero) == 1 and column[nonzero[0]] == 1.0:
            result = int(nonzero[0])
    return effective, result


def _coneable(program: PPProgram, callee) -> bool:
    """Whether a step can be part of a cone: a primitive or a call of a DPP body."""
    return isinstance(callee, Prim) or (
        isinstance(callee, int) and isinstance(program.bodies[callee], Body))


def _cones(program: PPProgram, body: PPBody, contexts, found: Facts,
           tables: DppTables, choosing: frozenset[int] = frozenset()) -> list[Cone]:
    """The cones that pin wires not pinned yet, from the known bits, effective arguments
    and pins of `found`."""
    kinds = kinds_of(body)
    ops = body.ops
    out_context = {w: contexts[i] for i, w in enumerate(body.outputs)}
    readers = found.readers

    # Weight-only steps, from the last to the first.
    weight_only = [False] * len(ops)
    for j in range(len(ops) - 1, -1, -1):
        op = ops[j]
        if not _coneable(program, op.callee):
            continue
        if not op.outs:
            weight_only[j] = True
            continue
        sinks = False
        for w in op.outs:
            context = out_context.get(w, UNREAD)
            if w in out_context and context is READ:
                break
            if context not in (READ, UNREAD):
                sinks = True
            ks = readers.get(w, [])
            if not all(weight_only[k] for k in ks):
                break
            sinks = sinks or bool(ks)
        else:
            weight_only[j] = sinks

    # The producer of each discrete wire: a step, or -1 - w for an input.
    producer: dict[int, int] = {}
    for w in body.inputs:
        if isinstance(kinds[w], int):
            producer[w] = -1 - w
    for j, op in enumerate(ops):
        for w in op.outs:
            if isinstance(kinds[w], int):
                producer[w] = j

    def wires_of(p: int) -> tuple[int, ...]:
        if p < 0:
            return (-1 - p,)
        return tuple(w for w in ops[p].outs if isinstance(kinds[w], int))

    def free(w: int) -> bool:
        return w not in found.bits and w not in found.pins

    # Candidates: steps that are not weight-only, whose free results reach a weight-only
    # step or an output the caller observes.
    candidates = []
    for p in sorted(set(producer.values())):
        if p >= 0 and weight_only[p]:
            continue
        if all(w in choosing for w in wires_of(p)):
            continue                            # read by cones as a choice, never joined
        ws = [w for w in wires_of(p) if free(w)]
        if any(any(weight_only[k] for k in readers.get(w, [])) or
               out_context.get(w, UNREAD) not in (READ, UNREAD) for w in ws):
            candidates.append(p)
    if not candidates:
        return []

    # The weight-only steps each candidate reaches, and the producers they read besides.
    reach: dict[int, set[int]] = {}
    reads: dict[int, set[int]] = {}
    chooses: dict[int, set[int]] = {}
    for p in candidates:
        own = set(wires_of(p))
        cone: set[int] = set()
        frontier = [w for w in own]
        while frontier:
            w = frontier.pop()
            for k in readers.get(w, []):
                if weight_only[k] and k not in cone:
                    cone.add(k)
                    frontier.extend(ops[k].outs)
        reach[p] = cone
        inside = own | {w for k in cone for w in ops[k].outs}
        reads[p] = {a for k in cone for a in found.effective[k]
                    if a not in inside and a in producer}
        chooses[p] = {a for a in reads[p] if a in choosing}
        reads[p] -= chooses[p]

    # Union-find of candidates sharing a step or reading each other's results.
    parent = {p: p for p in candidates}

    def root(p: int) -> int:
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    owner: dict[int, int] = {}
    for p in candidates:
        for k in reach[p]:
            if k in owner:
                parent[root(p)] = root(owner[k])
            else:
                owner[k] = p
    blocked: set[int] = set()
    for p in candidates:
        for a in reads[p]:
            # The result of a candidate joins it; the result of a weight-only step joins
            # the candidate whose cone holds that step.
            q = producer[a]
            if q in parent:
                parent[root(p)] = root(q)
            elif q >= 0 and q in owner:
                parent[root(p)] = root(owner[q])
            else:
                blocked.add(p)                  # reads a result that cannot join
    components: dict[int, list[int]] = {}
    for p in candidates:
        components.setdefault(root(p), []).append(p)

    found_cones = []
    for r, members in components.items():
        if any(q in blocked for q in members):
            continue
        cone_ops = set().union(*(reach[p] for p in members))
        wires = [w for p in members for w in wires_of(p)]
        if any(not free(w) for w in wires) or len(wires) > _CONE_BITS:
            continue
        read_choices = sorted(set().union(*(chooses[p] for p in members)) - set(wires))
        if len(wires) + len(read_choices) > _CONE_BITS:
            continue
        table = _weight(body, sorted(cone_ops), wires + read_choices, out_context, found,
                        tables)
        if table is None:
            continue
        reached = set(wires) | {w for k in cone_ops for w in ops[k].outs}
        observed = frozenset(w for w in reached
                             if out_context.get(w, UNREAD) not in (READ, UNREAD))
        if not read_choices:
            pinned = _pinned(table, len(wires))
            if pinned is None:
                continue
            values, constant = pinned
            found_cones.append(Cone(frozenset(cone_ops), frozenset(members),
                                    {wires[i]: b for i, b in values.items()},
                                    math.log(constant), observed))
            continue
        # The table at each pattern of the choosing wires, the last axes.
        slices = table.reshape(1 << len(wires), 1 << len(read_choices)).T
        by_choice = []
        for column in slices:
            if not column.any():
                by_choice.append(({}, -math.inf))
                continue
            pinned = _pinned(column, len(wires), allow_none=True)
            if pinned is None:
                break
            values, constant = pinned
            by_choice.append(({wires[i]: b for i, b in values.items()}, math.log(constant)))
        else:
            found_cones.append(Cone(frozenset(cone_ops), frozenset(members), {}, 0.0,
                                    observed, tuple(read_choices), tuple(by_choice)))
    return found_cones


def _weight(body: PPBody, cone_ops: list[int], wires: list[int], out_context: dict,
            found: Facts, tables: DppTables) -> np.ndarray | None:
    """The weight of the steps `cone_ops` and of the observations the caller makes of
    their results, as a table over the bits of `wires`, the first the most significant:
    the contraction of their matrices, each a tensor of one axis per wire, over the wires
    the cone computes.  `None` where a DPP the cone calls is beyond the bound of
    `DppTables`."""
    import cotengra

    labels: dict[int, int] = {w: i for i, w in enumerate(wires)}
    computed = {w for k in cone_ops for w in body.ops[k].outs}
    arrays: list[np.ndarray] = []
    inputs: list[tuple[int, ...]] = []

    def fresh() -> int:
        return len(labels) + len(arrays) + 1_000_000

    def label(w: int) -> int:
        if w not in labels:
            labels[w] = len(labels)
        return labels[w]

    def fixed(bit: int) -> int:
        """A label read as the constant `bit`."""
        at = fresh()
        arrays.append(np.array([1.0 - bit, float(bit)]))
        inputs.append((at,))
        return at

    for k in cone_ops:
        op = body.ops[k]
        callee = op.callee
        prim = callee if isinstance(callee, Prim) else tables.prim(callee)  # type: ignore[arg-type]
        if prim is None:
            return None
        args = []
        for w in op.args:
            if w in labels or w in computed:
                args.append(label(w))
            else:
                bit = found.seen(k, w)
                args.append(fixed(bit if bit is not None else 0))
        arrays.append(prim.matrix.reshape((2,) * (prim.out_bits + prim.in_bits)))
        inputs.append(tuple(label(w) for w in op.outs) + tuple(args))
    for w, context in out_context.items():
        if context not in (READ, UNREAD) and (w in labels or w in computed):
            arrays.append(np.array([1.0 - context, float(context)]))
            inputs.append((label(w),))
    read = {i for ins in inputs for i in ins}
    for i in range(len(wires)):
        if i not in read:
            arrays.append(np.ones(2))
            inputs.append((i,))
    table = cotengra.array_contract(arrays, inputs, tuple(range(len(wires))),
                                    optimize="greedy")
    return np.asarray(table, dtype=float).ravel()


def _pinned(table: np.ndarray, n: int, allow_none: bool = False
            ) -> tuple[dict[int, int], float] | None:
    """The bit of each wire the table pins, by position, and the constant, where the
    table is a constant times the indicator of one value on those positions and does not
    depend on the others; `None` otherwise, or where every entry is 0.  With
    `allow_none`, a table that depends on no wire pins none, its constant the entry.

        >>> _pinned(np.array([0.0, 0.0, 0.3, 0.3]), 2)
        ({0: 1}, 0.3)
        >>> _pinned(np.array([0.0, 0.2, 0.3, 0.0]), 2) is None
        True
    """
    if n == 0:
        return None
    shaped = table.reshape((2,) * n)
    if not shaped.any():
        return None
    free = [i for i in range(n) if np.array_equal(shaped, np.flip(shaped, axis=i))]
    nonzero = np.argwhere(shaped)
    values: dict[int, int] = {}
    for i in range(n):
        if i in free:
            continue
        seen = set(nonzero[:, i].tolist())
        if len(seen) != 1:
            return None
        values[i] = seen.pop()
    if (not values and not allow_none) or len(nonzero) != 1 << len(free):
        return None
    entries = shaped[tuple(nonzero.T)]
    constant = float(entries[0])
    if not np.all(entries == constant):
        return None
    return values, constant
