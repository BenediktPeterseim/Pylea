"""The intermediate representation of PPs: the DPP IR with continuous wires and operations.

A `PPBody` is a `pylea.ir.body.Body` whose wires each have a kind: a width in bits, as in
a `Body`, `SCALAR`, a real number, `Simplex(k)`, a point of the probability simplex over
`k` elements, or `Rows(r, k)`, a table of `r` such points, one per row.  Its ops call a
`pylea.ir.prim.Prim`, which reads and writes one-bit wires as in a `Body`, another body
by index, or one of the continuous operations:

    Draw(prior)                     ()            -> (x,)        a draw from a prior
    Constant(value)                 ()            -> (x,)        a number
    Apply(operation)                (x, ...)      -> (y,)        +, -, *, /, negation, exp,
                                                                 log, Phi, minimum, maximum
    Component(index, size)          (w,)          -> (x,)        one component of a point
                                                                 of a simplex
    Row(index, rows, size)          (t,)          -> (w,)        one row of a table
    Compare(relation)               (x, y)        -> (b,)        x < y, x <= y, x > y or
                                                                 x >= y
    Map(function, ...)              (x, ...)      -> (y, ...)    any function of
                                                                 continuous and discrete
                                                                 arguments, into a
                                                                 continuous or a discrete
                                                                 kind
    Select(bits, kind, keys)        (s, x, ...)   -> (y,)        the value the selector's
                                                                 bits s choose among
                                                                 x_0, ..., x_(2**bits - 1)
    Flip()                          (p,)          -> (b,)        a coin flip of probability p
    Categorical(patterns, out_bits) (w,)          -> (b, ...)    a draw of element i with
                                                                 probability w[i]
    Categorical(..., row_of, rows)  (t, a, ...)   -> (b, ...)    the same with the row of
                                                                 the table t that the
                                                                 parents' bits a choose
    Term(kind, body, ...)           (x, ...)      -> (y,)        prob, probability mass
                                                                 function or expectation of
                                                                 the program `body` at x
    Given(body, records, counts)    (x, ...)      -> ()          the program `body`
                                                                 observed on records

`Flip` and `Categorical` are the discrete primitives whose probabilities are continuous
arguments: they turn a parameter into discrete variables.  `Compare` and a `Map` into
discrete wires are functions from continuous values to discrete ones; a `Map` with
discrete arguments and a `Select` are continuous values that depend on discrete ones.  A `Term` names
the body of its program as a call does, so `PPBody.callees` and `PPBody.with_callees`
include it, but it is not a call: its value is the normalised semantics of that program,
a deterministic function of the arguments, and no names enter it.  A `PPProgram` holds PP bodies
and, for the DPPs a PP calls, their `Body`s unchanged; a `Body` calls only `Body`s.
Elimination (`pylea.pp.eliminate`) turns a `PPProgram` into a
`pylea.ir.program.Program`, so that the DPP pipeline never sees a PP body.

    >>> from pylea.pp.priors import Beta
    >>> b = PPBodyBuilder()
    >>> (theta,) = b.emit(Draw(Beta(2, 98)), ())
    >>> (x,) = b.emit(Flip(), (theta,))
    >>> (y,) = b.emit(Flip(), (theta,))
    >>> (z,) = b.emit(Prim.and_(), (x, y))
    >>> body = b.finish(inputs=(), outputs=(z,))
    >>> body.kinds
    (Scalar(), 1, 1, 1)

The builder checks the kind of every argument, as `pylea.ir.body.BodyBuilder` checks
widths:

    >>> b.emit(Prim.not_(), (theta,))
    Traceback (most recent call last):
      ...
    pylea.ir.body.ArityError: NOT: argument 0 is a real number, expected 1 bit
"""
from __future__ import annotations

import math
import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import Enum

from pylea.ir.body import ArityError, Body
from pylea.ir.prim import Prim
from pylea.ir.program import _check_acyclic, reachable
from pylea.pp.priors import DirichletRows, Prior


@dataclass(frozen=True, slots=True)
class Scalar:
    """The kind of a wire holding a real number."""


@dataclass(frozen=True, slots=True)
class Simplex:
    """The kind of a wire holding a point of the probability simplex over `size`
    elements."""

    size: int


@dataclass(frozen=True, slots=True)
class Rows:
    """The kind of a wire holding a table of `count` points of the probability simplex
    over `size` elements, one per row."""

    count: int
    size: int


SCALAR = Scalar()

type Kind = int | Scalar | Simplex | Rows


def described(kind: Kind) -> str:
    """`kind` in words, for a message.

        >>> described(SCALAR), described(Simplex(3)), described(2)
        ('a real number', 'a point of a simplex over 3 elements', '2 bits')
        >>> described(Rows(4, 3))
        'a table of 4 points of a simplex over 3 elements'
    """
    if isinstance(kind, Scalar):
        return "a real number"
    if isinstance(kind, Simplex):
        return f"a point of a simplex over {kind.size} elements"
    if isinstance(kind, Rows):
        return f"a table of {kind.count} points of a simplex over {kind.size} elements"
    return f"{kind} bit{'' if kind == 1 else 's'}"


class Operation(Enum):
    """A deterministic function of real numbers, valued by its symbol and arity."""

    ADD = ("+", 2)
    SUB = ("-", 2)
    MUL = ("*", 2)
    DIV = ("/", 2)
    NEG = ("neg", 1)
    EXP = ("exp", 1)
    LOG = ("log", 1)
    PHI = ("Phi", 1)
    MIN = ("minimum", 2)
    MAX = ("maximum", 2)

    @property
    def arity(self) -> int:
        """The number of arguments."""
        return self.value[1]

    def evaluate(self, *xs: float) -> float:
        """The value at the numbers `xs`.

            >>> Operation.SUB.evaluate(1.0, 0.25), Operation.EXP.evaluate(0.0)
            (0.75, 1.0)
            >>> Operation.PHI.evaluate(0.0), Operation.MAX.evaluate(0.5, 2.0)
            (0.5, 2.0)

        Raises `ValueError` where the value is not a real number: a division by 0, and the
        logarithm of a number that is not positive.
        """
        match self:
            case Operation.ADD:
                return xs[0] + xs[1]
            case Operation.SUB:
                return xs[0] - xs[1]
            case Operation.MUL:
                return xs[0] * xs[1]
            case Operation.DIV:
                if xs[1] == 0:
                    raise ValueError(f"{xs[0]!r} / 0 is not a real number")
                return xs[0] / xs[1]
            case Operation.NEG:
                return -xs[0]
            case Operation.EXP:
                return math.exp(xs[0])
            case Operation.LOG:
                if not xs[0] > 0:
                    raise ValueError(f"log({xs[0]!r}) is not a real number")
                return math.log(xs[0])
            case Operation.PHI:
                return phi(xs[0])
            case Operation.MIN:
                return min(xs[0], xs[1])
            case Operation.MAX:
                return max(xs[0], xs[1])
        raise AssertionError(self)


def phi(x: float) -> float:
    """The distribution function of the standard normal distribution at `x`.

        >>> round(phi(1.6448536269514722), 12)
        0.95
    """
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


@dataclass(frozen=True, slots=True)
class Draw:
    """A draw from `prior`: no argument, one continuous result."""

    prior: Prior

    def written(self, args: list[str], label: str | None) -> str:
        """The right-hand side of the listing's line for this op, given the names of its
        arguments and the name it was recorded under; likewise for every continuous op."""
        return label or repr(self.prior)


@dataclass(frozen=True, slots=True)
class Constant:
    """The number `value`, the point `value` of a simplex where it is a tuple of numbers,
    or the table `value` where it is a tuple of such points: no argument, one continuous
    result."""

    value: float | tuple[float, ...] | tuple[tuple[float, ...], ...]

    @property
    def gives(self) -> Kind:
        """The kind of its result."""
        value = self.value
        if not isinstance(value, tuple):
            return SCALAR
        if value and isinstance(value[0], tuple):
            return Rows(len(value), len(value[0]))
        return Simplex(len(value))

    def written(self, args: list[str], label: str | None) -> str:
        return label or repr(self.value)


@dataclass(frozen=True, slots=True)
class Apply:
    """`operation` of its real arguments, one real result."""

    operation: Operation

    def written(self, args: list[str], label: str | None) -> str:
        symbol = self.operation.value[0]
        if self.operation is Operation.NEG:
            return f"-{args[0]}"
        if self.operation.arity == 1 or self.operation in (Operation.MIN, Operation.MAX):
            return f"{symbol}({', '.join(args)})"
        return f"{args[0]} {symbol} {args[1]}"


@dataclass(frozen=True, slots=True)
class Component:
    """Component `index` of a point of the simplex over `size` elements."""

    index: int
    size: int

    def written(self, args: list[str], label: str | None) -> str:
        return f"{args[0]}[{label if label is not None else self.index}]"


@dataclass(frozen=True, slots=True)
class Row:
    """Row `index` of a table of `rows` points of the simplex over `size` elements."""

    index: int
    rows: int
    size: int

    def written(self, args: list[str], label: str | None) -> str:
        return f"{args[0]}[{label if label is not None else self.index}]"


@dataclass(frozen=True, slots=True)
class Compare:
    """Whether its first real argument stands in `relation` to its second: one of ``"<"``,
    ``"<="``, ``">"`` and ``">="``.

        >>> Compare("<=").evaluate(0.25, 0.25)
        True
    """

    relation: str

    def __post_init__(self) -> None:
        if self.relation not in _RELATIONS:
            raise ValueError(f"Compare: the relation must be one of {sorted(_RELATIONS)}; "
                             f"got {self.relation!r}")

    def evaluate(self, x: float, y: float) -> bool:
        """The relation at the numbers `x` and `y`."""
        return _RELATIONS[self.relation](x, y)

    def written(self, args: list[str], label: str | None) -> str:
        return f"{args[0]} {self.relation} {args[1]}"


_RELATIONS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}


@dataclass(frozen=True, slots=True)
class Select:
    """The value its selector chooses: its arguments are the selector's `bits` one-bit
    wires, read most significant first, then one value of `kind` per bit pattern, the
    value at position `p` being the one pattern `p` chooses.  `keys` are how a listing
    writes the patterns that encode a value of the selector's type, in order.

        >>> Select(1, SCALAR, ("False", "True")).written(["s", "x", "y"], None)
        's.match({False: x, True: y})'
    """

    bits: int
    kind: Kind
    keys: tuple[str, ...]

    def written(self, args: list[str], label: str | None) -> str:
        values = args[len(args) - (1 << self.bits):]
        selector = args[:len(args) - (1 << self.bits)]
        shown = selector[0] if len(selector) == 1 else f"({', '.join(selector)})"
        cases = ", ".join(f"{k}: {v}" for k, v in zip(self.keys, values))
        return f"{shown}.match({{{cases}}})"


@dataclass(frozen=True, slots=True)
class Map:
    """``function`` of its arguments, of the kinds `takes`, with results of the kinds
    `gives`.  `function` takes a float for a real argument and a tuple of floats for a
    point of a simplex, and returns a float for one real result, a tuple of floats for a
    point of a simplex, and the bit pattern, an integer read most significant bit first,
    for one-bit results; it raises `ValueError` for a value its result cannot hold.
    `label` is how a listing writes it."""

    function: Callable[..., float | tuple[float, ...] | int]
    takes: tuple[Kind, ...]
    gives: tuple[Kind, ...]
    label: str

    def written(self, args: list[str], label: str | None) -> str:
        return f"map({self.label}, {', '.join(args)})"


@dataclass(frozen=True, slots=True)
class Flip:
    """A coin flip whose probability of true is its real argument, a value in ``[0, 1]``."""

    def written(self, args: list[str], label: str | None) -> str:
        return f"flip({args[0]})"


@dataclass(frozen=True, slots=True)
class Categorical:
    """A draw of element `i` with the probability given by component `i` of its argument, a
    point of the simplex over ``len(patterns)`` elements, written as the bit pattern
    ``patterns[i]`` on `out_bits` one-bit wires, most significant first.

    With `row_of` given, its arguments are a table of `rows` such points and the one-bit
    wires of its parents, and the point is the row ``row_of[p]`` for the parents' bit
    pattern `p`, read most significant first: a draw from a conditional probability table
    whose rows are parameters.
    """

    patterns: tuple[int, ...]
    out_bits: int
    row_of: tuple[int, ...] = ()
    rows: int = 1

    def __post_init__(self) -> None:
        if self.row_of:
            n = len(self.row_of)
            if n & (n - 1) or any(not 0 <= r < self.rows for r in self.row_of):
                raise ValueError("Categorical: row_of needs one row, of fewer than `rows`, "
                                 "per bit pattern of the parents")

    @property
    def parent_bits(self) -> int:
        """The number of one-bit wires of the parents."""
        return len(self.row_of).bit_length() - 1 if self.row_of else 0

    def written(self, args: list[str], label: str | None) -> str:
        # A draw from a table is the call of what `cpt` of the table returns.
        if self.row_of or (label or "").endswith(".cpt"):
            return f"{label or 'cpt'}({args[0]})({', '.join(args[1:])})"
        return f"{label or 'categorical'}({args[0]})"


@dataclass(frozen=True, slots=True)
class Term:
    """The normalised semantics of the program whose main body is `body`, at its arguments:
    for `kind` ``"prob"`` the probability of the output pattern 1, for
    ``"probability_mass_function"`` the point of the simplex whose component `i` is the
    probability of the output pattern ``patterns[i]``, and for ``"expectation"`` the mean
    of ``values[i]`` over the output patterns ``patterns[i]``.  Probability on a pattern
    outside `patterns` makes the value undefined.

        >>> import numpy as np
        >>> Term("expectation", 0, (0, 1, 2), (1.0, 2.0, 4.0)).normalised(
        ...     np.array([[1.0], [1.0], [2.0], [0.0]]))
        (array([2.75]), array([False]))
    """

    kind: str
    body: int
    patterns: tuple[int, ...]
    values: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in ("prob", "probability_mass_function", "expectation"):
            raise ValueError(f"Term: unknown kind {self.kind!r}")
        if self.kind == "expectation" and len(self.values) != len(self.patterns):
            raise ValueError("Term: an expectation needs one value per pattern")

    @property
    def gives(self) -> Kind:
        """The kind of its result."""
        if self.kind == "probability_mass_function":
            return Simplex(len(self.patterns))
        return SCALAR

    def normalised(self, table) -> tuple:
        """The value of the term for each column of `table`, the program's unnormalised
        semantics at one argument per column, over its output patterns, and whether the
        column's total is 0, which leaves the value undefined: values as an array of one
        entry per column, of one row per element for a probability mass function.  Raises
        `ValueError` where a column puts probability on a pattern outside `patterns`."""
        import numpy as np

        table = np.asarray(table, dtype=float)
        total = table.sum(axis=0)
        zero = total == 0
        safe = np.where(zero, 1.0, total)
        if self.kind == "prob":
            return table[1] / safe, zero
        stray = np.delete(table, list(self.patterns), axis=0)
        if stray.size and (stray > 0).any():
            raise ValueError(f"{self.kind}: the program puts probability on a bit pattern "
                             "that encodes no value of its output")
        rows = table[list(self.patterns)] / safe
        if self.kind == "probability_mass_function":
            return rows, zero
        return np.asarray(self.values) @ rows, zero

    def written(self, args: list[str], label: str | None) -> str:
        return f"{self.kind}({', '.join([label or f'body#{self.body}'] + args)})"


@dataclass(frozen=True, slots=True)
class Given:
    """The program whose main body is `body` called once per record and its outputs
    observed: ``records[r]`` holds the value of each input wire of `body` in record `r`,
    a bit, a number for a continuous wire, or `None` for a wire without a column, which
    takes the op's arguments in order; and the bit each output wire is observed to hold,
    `None` where it is not observed.  ``counts[r]`` is the number of records equal to
    `r`.  Its weight is the product over the records of the probability of the
    observations, each to the power of its count.  `label` names the program in a
    listing.

        >>> g = Given(0, (((None, 1), (1,)), ((None, 0), (None,))), (3, 2), "coin")
        >>> g.free, g.written(["p"], None)
        ((0,), 'given(coin, p, 5 records, 2 distinct)')
    """

    body: int
    records: tuple[tuple[tuple[int | float | None, ...], tuple[int | None, ...]], ...]
    counts: tuple[int, ...]
    label: str = ""

    def __post_init__(self) -> None:
        if len(self.records) != len(self.counts) or any(c < 1 for c in self.counts):
            raise ValueError("Given: one positive count per record")
        free = {tuple(i for i, v in enumerate(inputs) if v is None)
                for inputs, _ in self.records}
        if len(free) > 1:
            raise ValueError("Given: every record leaves the same inputs to the arguments")

    @property
    def free(self) -> tuple[int, ...]:
        """The positions of the inputs of `body` the op's arguments give."""
        if not self.records:
            return ()
        inputs, _ = self.records[0]
        return tuple(i for i, v in enumerate(inputs) if v is None)

    def written(self, args: list[str], label: str | None) -> str:
        shown = ", ".join([label or self.label or f"body#{self.body}"] + args)
        return (f"given({shown}, {sum(self.counts)} records, "
                f"{len(self.records)} distinct)")


type Continuous = (Draw | Constant | Apply | Component | Row | Compare | Map | Select
                   | Flip | Categorical | Term | Given)
_CONTINUOUS = (Draw, Constant, Apply, Component, Row, Compare, Map, Select, Flip,
               Categorical, Term, Given)


@dataclass(frozen=True, slots=True)
class PPOp:
    """``outs = callee(args)``, where `callee` is a `Prim`, an index into
    `PPProgram.bodies` or a continuous operation."""

    callee: Prim | int | Continuous
    args: tuple[int, ...]
    outs: tuple[int, ...]

    @property
    def is_call(self) -> bool:
        """Whether `callee` is a body."""
        return isinstance(self.callee, int)


@dataclass(frozen=True, slots=True)
class PPBody:
    """Straight-line ops over wires of the given kinds, with the wires forming its input
    and output interface; the invariants of `pylea.ir.body.Body` hold."""

    kinds: tuple[Kind, ...]
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    ops: tuple[PPOp, ...]

    @property
    def n_wires(self) -> int:
        """The number of wires, ``len(kinds)``."""
        return len(self.kinds)

    def callees(self) -> tuple[int, ...]:
        """The body indices this body calls, in order, one entry per call site, a `Term`
        or a `Given` counting as a site of the body of its program."""
        return tuple(op.callee if isinstance(op.callee, int) else op.callee.body
                     for op in self.ops if isinstance(op.callee, (int, Term, Given)))

    def with_callees(self, f) -> PPBody:
        """This body with each call of body `c`, and each `Term` of it, naming body ``f(c)``
        instead, as when a table of bodies is renumbered."""
        def moved(op: PPOp) -> PPOp:
            if isinstance(op.callee, int):
                return PPOp(f(op.callee), op.args, op.outs)
            if isinstance(op.callee, (Term, Given)):
                return PPOp(replace(op.callee, body=f(op.callee.body)), op.args, op.outs)
            return op
        return PPBody(self.kinds, self.inputs, self.outputs, tuple(map(moved, self.ops)))


def kinds_of(body: PPBody | Body) -> tuple[Kind, ...]:
    """The kind of each wire of `body`, its width where it is a `Body`."""
    return body.kinds if isinstance(body, PPBody) else body.bits


def signature(callee: Prim | int | Continuous,
              bodies: Sequence[PPBody | Body]) -> tuple[tuple[Kind, ...], tuple[Kind, ...]]:
    """The kinds of the arguments and results of `callee`.

        >>> from pylea.pp.priors import Dirichlet
        >>> signature(Draw(Dirichlet((1.0, 2.0, 3.0))), ())
        ((), (Simplex(size=3),))
        >>> signature(Categorical((0, 1, 2), 2), ())
        ((Simplex(size=3),), (1, 1))
    """
    match callee:
        case Prim():
            return (1,) * callee.in_bits, (1,) * callee.out_bits
        case int():
            b = bodies[callee]
            kinds = kinds_of(b)
            return tuple(kinds[w] for w in b.inputs), tuple(kinds[w] for w in b.outputs)
        case Draw(prior):
            if isinstance(prior, DirichletRows):
                return (), (Rows(prior.count, prior.size),)
            return (), (SCALAR if prior.size == 0 else Simplex(prior.size),)
        case Constant():
            return (), (callee.gives,)
        case Apply(operation):
            return (SCALAR,) * operation.arity, (SCALAR,)
        case Component(_, size):
            return (Simplex(size),), (SCALAR,)
        case Row(_, rows, size):
            return (Rows(rows, size),), (Simplex(size),)
        case Compare():
            return (SCALAR, SCALAR), (1,)
        case Map(_, takes, gives, _):
            return takes, gives
        case Select(bits, kind, _):
            return (1,) * bits + (kind,) * (1 << bits), (kind,)
        case Flip():
            return (SCALAR,), (1,)
        case Categorical(patterns, out_bits, row_of, rows):
            if row_of:
                return ((Rows(rows, len(patterns)),) + (1,) * callee.parent_bits,
                        (1,) * out_bits)
            return (Simplex(len(patterns)),), (1,) * out_bits
        case Term(_, body, _, _):
            b = bodies[body]
            kinds = kinds_of(b)
            return tuple(kinds[w] for w in b.inputs), (callee.gives,)
        case Given(body, _, _, _):
            b = bodies[body]
            kinds = kinds_of(b)
            return tuple(kinds[b.inputs[i]] for i in callee.free), ()
    raise ArityError(f"{callee!r} is not a primitive, a body or a continuous operation")


def _name(callee) -> str:
    if isinstance(callee, Prim):
        return callee.tag.name
    if isinstance(callee, int):
        return f"body#{callee}"
    return type(callee).__name__


class PPBodyBuilder:
    """Incremental construction of a `PPBody`, with the methods of
    `pylea.ir.body.BodyBuilder`: `fresh` allocates a wire of a kind, `emit` records an op
    and returns its result wires, and `finish` produces the body.  Kinds are checked as ops
    are emitted.  `bodies` is the table calls are resolved against."""

    __slots__ = ("kinds", "ops", "_bodies")

    def __init__(self, bodies: Sequence[PPBody | Body] = ()) -> None:
        self.kinds: list[Kind] = []
        self.ops: list[PPOp] = []
        self._bodies = bodies

    def fresh(self, kind: Kind = 1) -> int:
        """An unused wire of `kind`, now allocated."""
        if isinstance(kind, int) and kind < 0:
            raise ValueError(f"wire width must be non-negative; got {kind}")
        self.kinds.append(kind)
        return len(self.kinds) - 1

    def emit(self, callee: Prim | int | Continuous, args) -> tuple[int, ...]:
        """Fresh wires for the results of ``callee(args)``, which is now recorded.

        Raises `pylea.ir.body.ArityError` if `args` does not match the kinds `callee`
        takes.
        """
        args = tuple(args)
        body = callee.body if isinstance(callee, (Term, Given)) else callee
        if isinstance(body, int) and not 0 <= body < len(self._bodies):
            raise ArityError(f"body {body} does not exist; {len(self._bodies)} are "
                             "recorded")
        takes, gives = signature(callee, self._bodies)
        if len(args) != len(takes):
            raise ArityError(f"{_name(callee)} takes {len(takes)} argument(s); got "
                             f"{len(args)}")
        for i, (w, want) in enumerate(zip(args, takes)):
            if not 0 <= w < len(self.kinds):
                raise ArityError(f"{_name(callee)}: argument {i} is not a wire of this body")
            if self.kinds[w] != want:
                raise ArityError(f"{_name(callee)}: argument {i} is "
                                 f"{described(self.kinds[w])}, expected {described(want)}")
        outs = tuple(self.fresh(kind) for kind in gives)
        self.ops.append(PPOp(callee, args, outs))
        return outs

    def finish(self, inputs, outputs) -> PPBody:
        """The `PPBody` of the ops emitted so far, with the given interface wires, checked
        as `pylea.ir.body.BodyBuilder.finish` checks a body."""
        inputs, outputs = tuple(inputs), tuple(outputs)
        for label, ws in (("input", inputs), ("output", outputs)):
            for w in ws:
                if not 0 <= w < len(self.kinds):
                    raise ArityError(f"{label} {w} is not a wire of this body")
        produced = {w for op in self.ops for w in op.outs}
        for w in inputs:
            if w in produced:
                raise ArityError(f"input wire {w} is also produced by an op")
        for w in {w for op in self.ops for w in op.args} | set(outputs):
            if w not in produced and w not in inputs:
                raise ArityError(f"wire {w} is read but neither an input nor produced")
        if len(set(inputs)) != len(inputs):
            raise ArityError(f"input wire repeated in {inputs}; use an EQUATE op instead")
        return PPBody(tuple(self.kinds), inputs, outputs, tuple(self.ops))


@dataclass(frozen=True, slots=True)
class PPProgram:
    """A PP: a table of bodies, PP bodies and the bodies of the DPPs they call, and the
    index of the main function."""

    bodies: tuple[PPBody | Body, ...]
    root: int

    @property
    def main(self) -> PPBody | Body:
        """The root body, the main function of the PP."""
        return self.bodies[self.root]


def intern_with_remap(prog: PPProgram) -> tuple[PPProgram, dict[int, int]]:
    """An equivalent PP with equal bodies merged and unreachable ones dropped, and the map
    from old body index to new, as `pylea.ir.program.intern_with_remap` gives for a DPP."""
    remap: dict[int, int] = {}
    canon: dict[PPBody | Body, int] = {}
    bodies: list[PPBody | Body] = []
    for i in reachable(prog):                       # callees first
        b = prog.bodies[i]
        rewritten = b.with_callees(remap.__getitem__)
        j = canon.get(rewritten)
        if j is None:
            j = canon[rewritten] = len(bodies)
            bodies.append(rewritten)
        remap[i] = j
    return PPProgram(tuple(bodies), remap[prog.root]), remap


def intern(prog: PPProgram) -> PPProgram:
    """`prog` with equal bodies merged and unreachable ones dropped."""
    return intern_with_remap(prog)[0]


def validate(prog: PPProgram) -> None:
    """Nothing, or `ValueError` if `prog` violates the invariants `PPBodyBuilder`
    maintains, or a `Body` in it calls a `PPBody`, or a body calls itself, directly or
    through others."""
    n = len(prog.bodies)
    if not 0 <= prog.root < n:
        raise ValueError(f"root {prog.root} is not a body index")
    for i, b in enumerate(prog.bodies):
        kinds = kinds_of(b)
        for w in b.inputs + b.outputs:
            if not 0 <= w < len(kinds):
                raise ValueError(f"body {i}: interface wire {w} is not a wire of this body")
        if len(set(b.inputs)) != len(b.inputs):
            raise ValueError(f"body {i}: input wire repeated in {b.inputs}")
        available = set(b.inputs)
        for op in b.ops:
            callee = op.callee
            if isinstance(callee, int):
                if not 0 <= callee < n:
                    raise ValueError(f"body {i}: call to unknown body {callee}")
                if isinstance(b, Body) and isinstance(prog.bodies[callee], PPBody):
                    raise ValueError(f"body {i} is a DPP body calling the PP body {callee}")
            elif not isinstance(callee, Prim) and (
                    isinstance(b, Body) or not isinstance(callee, _CONTINUOUS)):
                raise ValueError(f"body {i}: {callee!r} is not an operation of this body")
            elif isinstance(callee, (Term, Given)) and not 0 <= callee.body < n:
                raise ValueError(f"body {i}: a term or given of unknown body {callee.body}")
            takes, gives = signature(callee, prog.bodies)
            if len(op.args) != len(takes) or len(op.outs) != len(gives):
                raise ValueError(f"body {i}: arity mismatch in {op}")
            for w, want in zip(op.args + op.outs, takes + gives):
                if not 0 <= w < len(kinds):
                    raise ValueError(f"body {i}: wire {w} of {op} is not a wire of this body")
                if kinds[w] != want:
                    raise ValueError(f"body {i}: {op} wire {w} is {described(kinds[w])}, "
                                     f"expected {described(want)}")
            for w in op.args:
                if w not in available:
                    raise ValueError(f"body {i}: {op} reads wire {w} before any op "
                                     "produces it")
            for w in op.outs:
                if w in available:
                    raise ValueError(f"body {i}: wire {w} produced twice (not SSA)")
                available.add(w)
        for w in b.outputs:
            if w not in available:
                raise ValueError(f"body {i}: output wire {w} is neither an input nor "
                                 "produced")
    _check_acyclic(prog)
