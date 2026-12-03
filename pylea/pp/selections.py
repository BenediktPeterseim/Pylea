"""Selections: continuous values that depend on discrete ones, rewritten into the steps that
read them.

A prior takes numbers, so no draw depends on a discrete variable; a continuous value does
only through a deterministic function of discrete and continuous values.  Such a value is a
*selection*: the value, among several that do not depend on the discrete values, that
their bit pattern chooses.  A `pylea.pp.ir.Select` is one; a `pylea.pp.ir.Map` with
discrete arguments is the selection, by their patterns, among maps of its continuous
arguments alone; a `pylea.pp.ir.Term` with discrete arguments the selection among the
terms at each pattern of them.

A step reading a selection equals the selection of that step applied to each value: a
kernel applied to the selected value is the selected kernel applied to each, the results
not selected marginalising out, as for the branches of a `match` of discrete values.  A
term whose program observes something is a kernel of total mass 0 where that program has
total probability 0, and the copies not selected do not marginalise out: the weight of
each copy applies only where the selector holds its pattern, as its value does
(`Rewritten.guards`).
`rewritten` applies this until no step reads a continuous value through a selection: each
such step is repeated once per bit pattern of the selector, and its results are selected
by the pattern, a discrete result by a `match` of discrete values (if-then-else
primitives), a continuous one as a selection again.  Selections by the same selector
bits combine into one; by different ones into the selection by all of their bits.  A
selection crossing a call is passed as its selector bits and its values: the callee gets
a version whose interface carries them, and so does a callee returning one.  The program
that results has the semantics of the given one and no continuous value depending on a
discrete one, so elimination and the batched evaluation compute it as they compute any
other PP:

    >>> from pylea import PP, Bool, Probability, flip
    >>> @PP
    ... def chosen() -> Bool:
    ...     s = flip(0.3)
    ...     p = s.match({True: Probability.beta(2, 1), False: Probability.beta(1, 2)})
    ...     return flip(p)
    >>> program = rewritten(chosen.program(), chosen._describe, ValueError).program
    >>> [type(op.callee).__name__ for op in program.main.ops]
    ['Prim', 'Draw', 'Draw', 'Flip', 'Flip', 'Prim']

The coin flip reading the selection became one coin flip of each value and an
if-then-else by `s`, which elimination covers.

A coin flip of a `prob` term whose program observes nothing is a call of that program at
the term's arguments: both are true with the probability that the program returns true.
`rewritten` makes it one, so that no term is computed for it, and drops a term no step
reads any more, which such a program, of total probability 1, allows; `with_calls` does
this alone, for particles (`pylea.pp.particles`), which compute each selection at each
particle instead of rewriting it.

A continuous output of the main body that is a selection becomes its selector bits and
its values, which `Rewritten.outputs` records, for the batched evaluation to read as a
mixture at each sample.  A selection by more than `MAX_SELECTOR_BITS` bits raises the
given error, as does a continuous output of a term's program that is a selection.
"""
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import NamedTuple

from pylea.ir.body import Body
from pylea.ir.prim import Prim, Tag
from pylea.pp.ir import (Flip, Given, Map, PPBody, PPBodyBuilder, PPOp, PPProgram,
                         Select, Term, kinds_of)

# The most selector bits a selection may have: the steps reading it are repeated once per
# bit pattern.  Chosen from measurements: with 10 bits, one coin flip reading a map of one
# draw by engine 2 takes about two minutes, most of it calling the map's function once per
# pattern and sample.
MAX_SELECTOR_BITS = 10


@dataclass(frozen=True)
class _Selected:
    """A selection in the body being written: its selector's one-bit wires, most
    significant first, and one wire per bit pattern of them holding the value it
    chooses."""

    selector: tuple[int, ...]
    values: tuple[int, ...]

    def at(self, bits: dict[int, int]) -> int:
        pattern = 0
        for w in self.selector:
            pattern = (pattern << 1) | bits[w]
        return self.values[pattern]


def needs_rewriting(program: PPProgram) -> bool:
    """Whether a body of `program` has a continuous value that depends on a discrete one,
    or a coin flip of a `prob` term whose program observes nothing."""
    for body in program.bodies:
        if not isinstance(body, PPBody):
            continue
        constant = {w for op in body.ops if isinstance(op.callee, Prim)
                    and op.callee.tag is Tag.CONST for w in op.outs}
        terms = {op.outs[0]: op.callee for op in body.ops if isinstance(op.callee, Term)}
        kinds = kinds_of(body)
        for op in body.ops:
            callee = op.callee
            if isinstance(callee, Select) or isinstance(callee, Map) and any(
                    isinstance(k, int) for k in callee.takes):
                return True
            if isinstance(callee, Term) and any(
                    isinstance(kinds[w], int) and w not in constant for w in op.args):
                return True
            if isinstance(callee, Flip) and _a_call(program, terms.get(op.args[0])):
                return True
    return False


def _observes_nothing(program: PPProgram, body: int) -> bool:
    """Whether the program whose main body is `body` observes nothing."""
    from pylea.pp.mean import observes_nothing

    return observes_nothing(program, body)


def _a_call(program: PPProgram, term) -> bool:
    """Whether a coin flip of `term`, a term or `None`, is a call of its program: a `prob`
    term of a program that observes nothing."""
    from pylea.pp.mean import observes_nothing

    return (isinstance(term, Term) and term.kind == "prob"
            and observes_nothing(program, term.body))


def with_calls(program: PPProgram, describe: Callable[[int, int], str]
               ) -> tuple[PPProgram, Callable[[int, int], str]]:
    """`program` with each coin flip of a `prob` term whose program observes nothing made a
    call of that program at the term's arguments, and each such term no step reads any
    more removed, as `rewritten` does among the rest; with `describe` for the program
    returned.  Selections are left as they are.

        >>> from pylea import PP, Bool, Probability, flip, prob
        >>> @PP
        ... def coin(p: Probability) -> Bool:
        ...     return flip(p)
        >>> @PP
        ... def flipped() -> Bool:
        ...     return flip(prob(coin, Probability.beta(2, 8)))
        >>> new, _ = with_calls(flipped.program(), flipped._describe)
        >>> [type(op.callee).__name__ for op in new.main.ops]
        ['Draw', 'int']
    """
    bodies = list(program.bodies)
    origins: dict[int, list[int]] = {}
    for i, body in enumerate(program.bodies):
        if not isinstance(body, PPBody):
            continue
        calls = {op.outs[0]: op for op in body.ops
                 if isinstance(op.callee, Term) and _a_call(program, op.callee)}
        if not any(isinstance(op.callee, Flip) and op.args[0] in calls for op in body.ops):
            continue
        ops: list[PPOp] = []
        for op in body.ops:
            if isinstance(op.callee, Flip) and op.args[0] in calls:
                term = calls[op.args[0]]
                assert isinstance(term.callee, Term)
                op = PPOp(term.callee.body, term.args, op.outs)
            ops.append(op)
        read = {w for op in ops for w in op.args} | set(body.outputs)
        kept = [j for j, op in enumerate(ops)
                if not (op.outs and op.outs[0] in calls and op.outs[0] not in read)]
        bodies[i] = PPBody(body.kinds, body.inputs, body.outputs, tuple(ops[j] for j in kept))
        origins[i] = kept
    if not origins:
        return program, describe

    def described(body: int, j: int) -> str:
        found = origins.get(body)
        return describe(body, found[j] if found is not None and 0 <= j < len(found) else j)
    return PPProgram(tuple(bodies), program.root), described


class Group(NamedTuple):
    """A step with discrete results read through a selection, as the rewrite leaves it, by
    op positions in its body: the selector bits, the copies of the step, one per bit pattern
    of them in order, the if-then-else steps choosing among their results, and the wires of
    the results chosen.  The batched evaluation makes such a group one data table over the
    sample index and the selector bits, where every copy is a data table."""

    bits: tuple[int, ...]
    copies: tuple[int, ...]
    choosers: tuple[int, ...]
    outputs: tuple[int, ...]


class Rewritten(NamedTuple):
    """A program rewritten by `rewritten`: the program, `describe` for it, for each output
    of the main body of the program given the number of selector bits it became where it is
    a selection, `None` otherwise, the `Group`s of each body rewritten, and its *guards*: by
    body and op position, the selector bits and the bit pattern of each copy of a term
    whose program observes something.  Such a term weighs a run 0 where its program has
    total probability 0, and the copy's weight applies only where the selector holds the
    copy's pattern, as its value does."""

    program: PPProgram
    describe: Callable[[int, int], str]
    outputs: tuple[int | None, ...]
    groups: dict[int, list[Group]]
    guards: dict[int, dict[int, tuple[tuple[int, ...], int]]]


def rewritten(program: PPProgram, describe: Callable[[int, int], str],
              refused: type[Exception], selected_outputs: bool = False) -> Rewritten:
    """`program` with every step reading a selection rewritten into its values, as the
    module docstring says, with `describe` for the program returned: what a message calls
    the step at a body and an op position, the step of `program` it came from.  `program`
    itself where nothing depends on a discrete value.

    Raises `refused` for a selection by more than `MAX_SELECTOR_BITS` bits, for a
    continuous output of a term's program that is a selection, and, unless
    `selected_outputs`, for such an output of the main body.
    """
    plain = (None,) * len(program.main.outputs)
    if not needs_rewriting(program):
        return Rewritten(program, describe, plain, {}, {})
    writer = _Rewriter(program, describe, refused)
    root, shape = writer.version(program.root, (None,) * len(program.main.inputs))
    assert root == program.root
    if any(s is not None for s in shape) and not selected_outputs:
        raise refused("a continuous output of the PP depends on a discrete variable, which "
                      "elimination does not compute")
    origin_body, origin_ops = writer.origin_body, writer.origin_ops

    def described(body: int, j: int) -> str:
        ops = origin_ops.get(body)
        return describe(origin_body[body], ops[j] if ops is not None and 0 <= j < len(ops)
                        else j)
    return Rewritten(PPProgram(tuple(writer.bodies), program.root), described, shape,
                     writer.groups, writer.guards)


class _Rewriter:
    """The rewriting of one program: a version of each PP body for each pattern of which
    of its continuous inputs arrive as selections, and by how many bits."""

    def __init__(self, program: PPProgram, describe: Callable[[int, int], str],
                 refused: type[Exception]) -> None:
        self.program = program
        self.describe = describe
        self.refused = refused
        self.bodies: list[PPBody | Body] = list(program.bodies)
        # The body of `program` each body stands for, and for a rewritten one the op of it
        # each op comes from.
        self.origin_body: list[int] = list(range(len(program.bodies)))
        self.origin_ops: dict[int, list[int]] = {}
        self.groups: dict[int, list[Group]] = {}
        self.guards: dict[int, dict[int, tuple[tuple[int, ...], int]]] = {}
        # Each version written: by body and shape of its inputs, its index and the shape of
        # its outputs.  A shape holds, per input or output, the bits of its selector, or
        # `None` for a value that is not a selection.
        self._versions: dict[tuple[int, tuple], tuple[int, tuple]] = {}

    def version(self, index: int, shape: tuple) -> tuple[int, tuple]:
        """The index of the version of body `index` whose inputs have `shape`, written now
        if new, and the shape of its outputs."""
        key = (index, shape)
        found = self._versions.get(key)
        if found is not None:
            return found
        old = self.program.bodies[index]
        if not isinstance(old, PPBody):
            self._versions[key] = (index, (None,) * len(old.outputs))
            return self._versions[key]
        plain = all(s is None for s in shape)
        builder = PPBodyBuilder(self.bodies)
        body = _Body(self, index, builder)
        inputs = body.inputs(old, shape)
        for j, op in enumerate(old.ops):
            body.op(j, op)
        outputs, out_shape = body.outputs(old)
        if plain and not body.changed:
            self._versions[key] = (index, out_shape)
            return self._versions[key]
        new = builder.finish(inputs, outputs)
        if plain:
            at = index
            self.bodies[at] = new
        else:
            at = len(self.bodies)
            self.bodies.append(new)
            self.origin_body.append(index)
        self.origin_ops[at] = body.origins
        if body.groups:
            self.groups[at] = body.groups
        if body.guards:
            self.guards[at] = body.guards
        self._versions[key] = (at, out_shape)
        return self._versions[key]


class _Body:
    """The writing of one version of a body: the wire of the new body standing for each
    wire of the old one that is not a selection, and the `_Selected` of each that is."""

    def __init__(self, writer: _Rewriter, index: int, builder: PPBodyBuilder) -> None:
        self.w = writer
        self.index = index
        self.b = builder
        self.wire: dict[int, int] = {}
        self.selected: dict[int, _Selected] = {}
        self.constant: dict[int, int] = {}          # new wires holding a constant bit
        self._constants: dict[int, int] = {}        # a wire holding each bit, emitted once
        self.origins: list[int] = []
        self.changed = False
        self._j = -1
        self.kinds = kinds_of(writer.program.bodies[index])
        # The term and arguments of each result of a term a coin flip of which is a call.
        self._calls: dict[int, tuple[Term, tuple[int, ...]]] = {}
        # Each group as its ops, until the body's ops are final, then by position.
        self._groups: list[tuple[tuple[int, ...], list, list, tuple[int, ...]]] = []
        self.groups: list[Group] = []
        # Each copy of a term whose program observes something, with its selector bits and
        # pattern, until the body's ops are final, then by position.
        self._guards: list[tuple[PPOp, tuple[int, ...], int]] = []
        self.guards: dict[int, tuple[tuple[int, ...], int]] = {}

    # -- the interface ------------------------------------------------------------------

    def inputs(self, old: PPBody, shape: tuple) -> list[int]:
        kinds = kinds_of(old)
        new: list[int] = []
        for w, bits in zip(old.inputs, shape):
            if bits is None:
                self.wire[w] = self.b.fresh(kinds[w])
                new.append(self.wire[w])
            else:
                selector = tuple(self.b.fresh(1) for _ in range(bits))
                values = tuple(self.b.fresh(kinds[w]) for _ in range(1 << bits))
                self.selected[w] = _Selected(selector, values)
                new.extend(selector + values)
        return new

    def outputs(self, old: PPBody) -> tuple[list[int], tuple]:
        new: list[int] = []
        shape: list[int | None] = []
        self._drop_unread_terms([self.wire.get(w) for w in old.outputs]
                                + [v for w in old.outputs if w in self.selected
                                   for v in self.selected[w].selector + self.selected[w].values])
        position = {id(op): k for k, op in enumerate(self.b.ops)}
        self.groups = [Group(bits, tuple(position[id(op)] for op in copies),
                             tuple(position[id(op)] for op in choosers), outputs)
                       for bits, copies, choosers, outputs in self._groups]
        self.guards = {position[id(op)]: (bits, pattern)
                       for op, bits, pattern in self._guards if id(op) in position}
        for w in old.outputs:
            s = self.selected.get(w)
            if s is None:
                new.append(self.wire[w])
                shape.append(None)
            else:
                new.extend(s.selector + s.values)
                shape.append(len(s.selector))
                self.changed = True
        return new, tuple(shape)

    # -- the steps ----------------------------------------------------------------------

    def emit(self, callee, args) -> tuple[int, ...]:
        args = tuple(args)
        if isinstance(callee, Flip) and args[0] in self._calls:
            term, term_args = self._calls[args[0]]
            self.changed = True
            callee, args = term.body, term_args
        outs = self.b.emit(callee, args)
        self.origins.append(self._j)
        if isinstance(callee, Term) and _a_call(self.w.program, callee):
            self._calls[outs[0]] = (callee, args)
        if isinstance(callee, Prim) and callee.tag is Tag.CONST:
            value, n = callee.params
            self.constant.update((w, (value >> (n - 1 - i)) & 1) for i, w in enumerate(outs))
        return outs

    def _drop_unread_terms(self, kept) -> None:
        """Nothing, having removed every term of a program that observes nothing whose
        result no step reads and the body does not return."""
        read = {w for op in self.b.ops for w in op.args} | {w for w in kept if w is not None}
        ops, origins = [], []
        for op, j in zip(self.b.ops, self.origins):
            if isinstance(op.callee, Term) and op.outs[0] in self._calls and op.outs[0] not in read:
                self.changed = True
                continue
            ops.append(op)
            origins.append(j)
        self.b.ops[:] = ops
        self.origins[:] = origins

    def bit(self, value: int) -> int:
        """A wire holding the constant bit `value`."""
        if value not in self._constants:
            (self._constants[value],) = self.emit(Prim.const(value, 1), ())
        return self._constants[value]

    def op(self, j: int, op) -> None:
        self._j = j
        callee = op.callee
        if isinstance(callee, Prim):
            outs = self.emit(callee, [self.wire[a] for a in op.args])
            self.wire.update(zip(op.outs, outs))
        elif isinstance(callee, int):
            self._call(op)
        elif isinstance(callee, Given):
            self._given(op)
        elif isinstance(callee, Select):
            self._select(op)
        else:
            self._continuous(op)

    def _call(self, op) -> None:
        if isinstance(self.w.program.bodies[op.callee], Body):
            outs = self.emit(op.callee, [self.wire[a] for a in op.args])
            self.wire.update(zip(op.outs, outs))
            return
        shape = tuple(len(self.selected[a].selector) if a in self.selected else None
                      for a in op.args)
        callee, out_shape = self.w.version(op.callee, shape)
        outs = self.emit(callee, self._passed(op.args))
        if callee != op.callee or any(s is not None for s in shape + out_shape):
            self.changed = True
        self._received(op.outs, outs, out_shape)

    def _given(self, op) -> None:
        given: Given = op.callee
        target = self.w.program.bodies[given.body]
        free = iter(op.args)
        shape: list[int | None] = []
        for v in given.records[0][0] if given.records else ():
            if v is None:
                a = next(free)
                shape.append(len(self.selected[a].selector) if a in self.selected else None)
            else:
                shape.append(None)
        if not given.records:
            shape = [None] * len(target.inputs)
        callee, out_shape = self.w.version(given.body, tuple(shape))
        if callee == given.body and all(s is None for s in shape + list(out_shape)):
            self.emit(given, [self.wire[a] for a in op.args])
            return
        self.changed = True

        def widened(values: tuple, shapes) -> tuple:
            out: list = []
            for v, bits in zip(values, shapes):
                out.extend([v] if bits is None else [None] * (bits + (1 << bits)))
            return tuple(out)
        records = tuple((widened(inputs, shape), widened(observed, out_shape))
                        for inputs, observed in given.records)
        self.emit(replace(given, body=callee, records=records), self._passed(op.args))

    def _passed(self, args) -> list[int]:
        """The wires passing `args` to a call: a selection as its selector and values."""
        out: list[int] = []
        for a in args:
            s = self.selected.get(a)
            out.extend([self.wire[a]] if s is None else s.selector + s.values)
        return out

    def _received(self, olds, news, shape) -> None:
        at = 0
        for w, bits in zip(olds, shape):
            if bits is None:
                self.wire[w] = news[at]
                at += 1
            else:
                n = 1 << bits
                self.selected[w] = _Selected(tuple(news[at:at + bits]),
                                             tuple(news[at + bits:at + bits + n]))
                at += bits + n

    def _selector(self, wires) -> tuple[list[int], dict[int, int]]:
        """The wires of `wires` that are not constants, and the constant bit of the
        others, by their position."""
        free, fixed = [], {}
        for i, w in enumerate(wires):
            if w in self.constant:
                fixed[i] = self.constant[w]
            else:
                free.append(w)
        return free, fixed

    def _combined(self, free: list[int], args) -> list[int]:
        """The selector bits of a step: `free`, then those of each selection among `args`
        not among them yet."""
        bits = list(dict.fromkeys(free))
        for a in args:
            s = self.selected.get(a)
            if s is not None:
                bits.extend(w for w in s.selector if w not in bits)
        if len(bits) > MAX_SELECTOR_BITS:
            raise self.w.refused(
                f"{self.w.describe(self.index, self._j)} reads a value that depends on "
                f"{len(bits)} bits of discrete variables, more than the "
                f"{MAX_SELECTOR_BITS} whose patterns the rewrite of selections spells out")
        return bits

    @staticmethod
    def _patterns(bits: list[int]):
        k = len(bits)
        for p in range(1 << k):
            yield {w: (p >> (k - 1 - i)) & 1 for i, w in enumerate(bits)}

    def _select(self, op) -> None:
        """A `Select`: no step, its result the selection of its values."""
        self.changed = True
        select: Select = op.callee
        chooser = [self.wire[a] for a in op.args[:select.bits]]
        values = op.args[select.bits:]
        free, fixed = self._selector(chooser)
        bits = self._combined(free, values)
        chosen: list[int] = []
        for at in self._patterns(bits):
            pattern = 0
            for i, w in enumerate(chooser):
                pattern = (pattern << 1) | (fixed[i] if i in fixed else at[w])
            a = values[pattern]
            s = self.selected.get(a)
            chosen.append(self.wire[a] if s is None else s.at(at))
        self._result_selected(op.outs[0], bits, chosen)

    def _result_selected(self, w: int, bits: list[int], values: list[int]) -> None:
        if bits:
            self.selected[w] = _Selected(tuple(bits), tuple(values))
        else:
            self.wire[w] = values[0]

    def _continuous(self, op) -> None:
        """Any other continuous step: repeated once per pattern of the selector bits of
        the selections it reads and of its discrete arguments that a `map` or a term turns
        into numbers, its results selected by them."""
        callee = op.callee
        kinds = self.kinds
        if isinstance(callee, Term):
            program = self.w.program.bodies[callee.body]
            _, out_shape = self.w.version(callee.body, (None,) * len(program.inputs))
            if any(s is not None for s in out_shape):
                raise self.w.refused(
                    f"{self.w.describe(self.index, self._j)} is a term of a program whose "
                    "continuous output depends on a discrete variable, which neither "
                    "elimination nor the batched evaluation computes")
        lifted = isinstance(callee, Map) and any(isinstance(k, int) for k in callee.takes) \
            or isinstance(callee, Term)
        discrete = [a for a in op.args if isinstance(kinds[a], int)] if lifted else []
        free, _ = self._selector([self.wire[a] for a in discrete])
        if not free and not any(a in self.selected for a in op.args) and not (
                isinstance(callee, Map) and discrete):
            outs = self.emit(callee, [self.wire[a] for a in op.args])
            self.wire.update(zip(op.outs, outs))
            return
        self.changed = True
        bits = self._combined(free, op.args)
        per: list[tuple[int, ...]] = []
        copies: list = []
        guarded = isinstance(callee, Term) and not _observes_nothing(self.w.program,
                                                                       callee.body)
        for pattern, at in enumerate(self._patterns(bits)):
            def value(a: int) -> int:
                s = self.selected.get(a)
                return s.at(at) if s is not None else self.wire[a]

            def bit_of(a: int) -> int:
                w = self.wire[a]
                return self.constant[w] if w in self.constant else at[w]
            if isinstance(callee, Map) and discrete:
                fixed = {i: bit_of(a) for i, a in enumerate(op.args)
                         if isinstance(kinds[a], int)}
                step = _bound(callee, fixed)
                args = [value(a) for i, a in enumerate(op.args) if i not in fixed]
            elif isinstance(callee, Term):
                step = callee
                args = [self.bit(bit_of(a)) if isinstance(kinds[a], int) else value(a)
                        for a in op.args]
            else:
                step = callee
                args = [value(a) if not isinstance(kinds[a], int) else self.wire[a]
                        for a in op.args]
            per.append(self.emit(step, args))
            copies.append(self.b.ops[-1])
            if guarded and bits:
                self._guards.append((self.b.ops[-1], tuple(bits), pattern))
        out_kinds = [kinds[w] for w in op.outs]
        if len(op.outs) == 1 and not isinstance(out_kinds[0], int):
            self._result_selected(op.outs[0], bits, [outs[0] for outs in per])
        else:
            first = len(self.b.ops)
            chosen = self._chosen(bits, per)
            self.wire.update(zip(op.outs, chosen))
            if bits:
                self._groups.append((tuple(bits), copies, self.b.ops[first:], chosen))

    def _chosen(self, bits: list[int], groups: list[tuple[int, ...]]) -> tuple[int, ...]:
        """The discrete results the pattern of `bits` chooses among `groups`, one group
        per pattern, by if-then-else primitives on the bits, the first most significant."""
        if not bits:
            return groups[0]
        half = len(groups) // 2
        zero = self._chosen(bits[1:], groups[:half])
        one = self._chosen(bits[1:], groups[half:])
        return self.emit(Prim.ite(len(groups[0])), (bits[0], *one, *zero))


def _bound(callee: Map, fixed: dict[int, int]) -> Map:
    """`callee` with its one-bit arguments at the positions in `fixed` held at those bits:
    a map of its other arguments."""
    function = callee.function
    n = len(callee.takes)

    def bound(*raws):
        given = iter(raws)
        return function(*(fixed[i] if i in fixed else next(given) for i in range(n)))
    takes = tuple(k for i, k in enumerate(callee.takes) if i not in fixed)
    return Map(bound, takes, callee.gives, callee.label)
