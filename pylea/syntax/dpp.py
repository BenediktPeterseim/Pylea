"""Discrete probabilistic programs.

The `@DPP` decorator runs its function once, at definition time, over symbolic arguments.
Each parameter becomes a typed input `Variable`, each call to a `ProbabilisticCallable`
records one assignment, and the variables returned are the outputs of the definition.
Together with the DPPs it calls, this gives the `pylea.ir.program.Program` that
`DPP.program` returns.  Tracing does no arithmetic and no compilation, and its time grows
with the length of the definition traced, not with what the DPPs it calls contain, so
defining a DPP is cheap.

    >>> from pylea import flip, observe, prob
    >>> @DPP
    ... def burglary_given_alarm() -> Bool:
    ...     burglary = flip(0.001)
    ...     earthquake = flip(0.002)
    ...     observe(burglary | earthquake)
    ...     return burglary
    >>> round(prob(burglary_given_alarm), 6)
    0.333556

Three kinds of thing are callable inside a definition.  Another `DPP` composes by ordinary
function call.  The caller keeps the DPPs it calls, and its program, made the first time
it is asked for, holds the definitions of all of them with equal ones merged, so a helper
called many times is stored once.  A `Primitive` records a single assignment, carrying
either a matrix or a `source` DPP whose circuit is kept because its matrix would be
exponentially large.  A `pylea.semantics.likelihood_table.LikelihoodTable` is the third.

`Bool` is the variable of one bit; every other `pylea.syntax.variable.Variable` is made of
`Bool`s, one per bit.  `DPP.evaluated` gives the semantics as a table and `DPP.compiled`
the DPP compiled for the exact engine.  `DPP.diagram` draws the traced definition,
`DPP.dependency_graph` the variables of its interface rather than its assignments, and
`DPP.simplified` returns the result of simplification as a DPP in its own right.  Printing a
DPP lists its main definition, one line per assignment, and its `repr` gives its signature.

The part of tracing that does not depend on the IR, reading the signature of the function,
holding the definition being traced, checking what the function returns and reading the
names of its variables, is `pylea.syntax.traced.Traced`, which `DPP` extends.

Tracing also records the name each call was made through: that of every DPP, table and
other matrix called, and the value of every constant.  A diagram labels its boxes with these, and the
listing writes them.  They are held here rather than on `pylea.ir.program.Program`
because a name is no part of the semantics and no compilation step carries one.

A variable has names too, described in `pylea.syntax.names`: the identifiers it is bound
to when the function returns.  The listing labels a variable with the first of its names,
and an input with its parameter, as diagrams of the interface do.

A variable may be of any width.  A constant or a uniform draw wider than 8 bits is
recorded one bit at a time, since one assignment of ``w`` bits is a tensor of ``2**w``
entries that every contraction through it carries, and a table of any size can be called.
A primitive that would need a matrix of more than ``2**20`` entries and has no form in
narrower primitives is refused when it is recorded.
"""
from __future__ import annotations
from typing import Any, Callable, Iterable, Literal, NamedTuple, Self, TypeVar, overload
from abc import ABC, abstractmethod
from collections.abc import Iterable as _IterableABC
import numbers
import sys
from pylea.syntax.variable import DataType, Variable, as_variable, is_bool
from pylea.syntax.traced import Traced, active_definition
from pylea.syntax.compiled import Compiled, DEFAULT_KAPPA, check_compile_options
from pylea.syntax.encoding import BitEncoded, Encoding
from pylea.ir.body import Body, BodyBuilder, Op
from pylea.ir.prim import Prim as _Prim, Tag as _Tag
from pylea.ir.transform import Moved, Target, rewritten as _rewritten
from pylea.ir.program import (Program, intern_with_remap as _intern_with_remap,
                              reachable as _reachable)

_T = TypeVar('_T', bound=Variable)

# Above this, a primitive other than a constant or a uniform draw is recorded as several
# narrower ones where it has such a form, and refused where it has none: an if-then-else
# over 7 bits would be a 128 x 32768 matrix.  A `MATRIX` is never refused, its array
# already existing.
_MAX_FACTOR_ENTRIES = 1 << 20

# A constant or a uniform draw wider than this is recorded one bit at a time.  Decided
# empirically: a dense constant of `w` bits is a tensor of ``2**w`` entries that every
# contraction through it carries, and from 11 bits on it made compilation and evaluation
# take seconds, where per bit they stayed below a second up to 16 bits.  At 8 bits or
# fewer the primitive stays one assignment, so an `Enum` constant of up to 256 elements
# is one box in a diagram.
_MAX_CONSTANT_BITS = 8


def _is_variable_type(value) -> bool:
    """Whether `value` is a `Variable` subclass."""
    return isinstance(value, type) and issubclass(value, Variable)


def _shown(f: ProbabilisticCallable) -> str:
    """What a message calls `f`: what it is written as, where that differs from its name."""
    return getattr(f, "label", None) or f.name()


class _Assembly(NamedTuple):
    """A DPP's program and what a diagram labels it with, each table keyed by body index.

    `body_names` names a called body, `op_names` the ops of a body by position,
    `op_groups` the ops one call recorded where it recorded several, and `wire_groups` the
    wires of each variable of more than one bit.
    """

    program: Program
    body_names: dict[int, str]
    op_names: dict[int, dict[int, str]]
    op_groups: dict[int, tuple[tuple[int, ...], ...]]
    wire_groups: dict[int, tuple[tuple[int, ...], ...]]


def _carried(table: dict, remap: dict[int, int]) -> dict:
    """`table`, keyed by body index, moved onto the indices `remap` gives.

    `remap` runs callees before callers, so where several bodies merged into one the entry
    of the first of them survives.
    """
    moved: dict = {}
    for old, new in remap.items():
        if old in table:
            moved.setdefault(new, table[old])
    return moved


def _overridden(supplied: dict, given: dict) -> dict:
    """`supplied` with every argument of `given` taking precedence, the labels by position
    merged, so that a caller naming one position keeps the labels of the others.

        >>> _overridden({"title": "f", "output_names": {0: "a", 1: "b"}},
        ...             {"title": "g", "output_names": {1: "c"}})
        {'title': 'g', 'output_names': {0: 'a', 1: 'c'}}
    """
    merged = {**supplied, **given}
    for key in ("input_names", "output_names"):
        if key in supplied and key in given:
            merged[key] = {**supplied[key], **given[key]}
    return merged


def _interface_labels(names, variables) -> dict[int, str]:
    """A label for each position of `variables`, taken from the matching name in `names`.

    Keyed by position among the variables, a variable of several bits being one position.
    A position whose name is missing or empty is left out.
    """
    return {i: name for i, (name, _) in enumerate(zip(names, variables)) if name}


def _variable_labels(names, variables) -> dict[int, str]:
    """A label for every position of `variables`: its name in `names`, or else its type.

    Unlike `_interface_labels`, which leaves an unnamed position to be drawn without a
    label, every position gets one here, a node of a dependency graph being nothing but
    its label.  A DPP declaring its input types through the `types` argument has one
    parameter for any number of inputs, so it offers no name for any of them.
    """
    names = tuple(names)[:len(variables)]
    names += (None,) * (len(variables) - len(names))
    return {i: name or type(x).__name__
            for i, (name, x) in enumerate(zip(names, variables))}


class _VariableNames:
    """How `DPP.__str__` writes the variables of one body.

    An input is written by its parameter name where it has one, another variable by its
    label, and a variable without either as ``w`` and its first wire.  A variable of
    several bits is a group of wires, taken from the inputs, then from the variables with
    labels, the wider first, and then from `groups`, the first group holding a wire
    keeping it; a run of wires equal to a group is written as one name, and a single wire
    of it as the name and its position.  A label already written for other wires is not
    used again.
    """

    def __init__(self, groups, inputs, input_labels: dict[int, str],
                 labels: dict[tuple[int, ...], str]) -> None:
        self._group_of: dict[int, tuple[int, ...]] = {}
        self._name: dict[tuple[int, ...], str] = {}
        self._bit: dict[int, str] = {}
        self._used: set[str] = set()
        for i, x in enumerate(inputs):
            self._add(tuple(b.wire for b in x.bits()), input_labels.get(i))
        for wires, label in sorted(labels.items(), key=lambda item: -len(item[0])):
            self._add(wires, label)
        for g in groups:
            self._add(tuple(g), None)

    def _add(self, wires: tuple[int, ...], name: str | None) -> None:
        if (not wires or len(set(wires)) != len(wires)
                or any(w in self._group_of or w in self._bit for w in wires)):
            return
        if name in self._used:
            name = None
        name = name or f"w{wires[0]}"
        self._used.add(name)
        if len(wires) == 1:
            self._bit[wires[0]] = name
            return
        self._name[wires] = name
        for k, w in enumerate(wires):
            self._group_of[w] = wires
            self._bit[w] = f"{name}[{k}]"

    def written(self, wires) -> list[str]:
        """`wires` as names, a run equal to a group being one name."""
        out: list[str] = []
        wires = tuple(wires)
        i = 0
        while i < len(wires):
            g = self._group_of.get(wires[i])
            if g is not None and wires[i:i + len(g)] == g:
                out.append(self._name[g])
                i += len(g)
                continue
            out.append(self._bit.get(wires[i], f"w{wires[i]}"))
            i += 1
        return out


def _assignment_text(op: Op, named: _VariableNames, op_name: str | None,
                     body_name: str | None, callees: tuple) -> str:
    """The right-hand side of the line `DPP.__str__` writes for `op`.

    `op_name` is the name the call was recorded under, `body_name` that of a called body,
    and `callees` the primitives of every op the line stands for, where it stands for
    several constants or uniform draws recorded one bit at a time.
    """
    args = named.written(op.args)
    bits = [named.written((w,))[0] for w in op.args]      # one name per wire
    callee = op.callee
    if not isinstance(callee, _Prim):
        name = op_name or body_name or f"f{callee}"
        return f"{name.strip('_') or name}({', '.join(args)})"
    tag = callee.tag
    if tag is _Tag.AND:
        return f"{bits[0]} & {bits[1]}"
    if tag is _Tag.OR:
        return f"{bits[0]} | {bits[1]}"
    if tag is _Tag.NOT:
        return f"~{bits[0]}"
    if tag is _Tag.FLIP:
        return f"flip({callee.params[0]!r})"
    if tag is _Tag.OBSERVE:
        return f"observe({bits[0]})"
    if tag is _Tag.CONST:
        if op_name is not None:
            return op_name
        value = 0
        for c in callees:                   # the first is the most significant
            bit_value, bits = c.params
            value = (value << bits) | bit_value
        return str(value)
    if tag is _Tag.UNIFORM:
        return "uniform_bits()"
    if tag is _Tag.ITE:
        m = callee.params[0]
        then_, else_ = (named.written(op.args[1:1 + m]),
                        named.written(op.args[1 + m:]))
        shown = [", ".join(part) if len(part) == 1 else f"({', '.join(part)})"
                 for part in (then_, else_)]
        return f"{shown[0]} if {bits[0]} else {shown[1]}"
    if tag is _Tag.MATRIX:
        name = op_name or "table"
        return f"{name.strip('_') or name}({', '.join(args)})"
    return f"{tag.name.lower()}({', '.join(args)})"


class UnconvertibleCallee(TypeError):
    """Raised for a callee that is neither a `DPP` nor carries `prim` or `source`."""


class ProbabilisticCallable[**P, Q: tuple[Variable, ...] | Variable | None](ABC):
    """Something callable inside a `DPP` definition.

    Calling an instance inside an active definition records the call as one assignment
    of the enclosing definition and returns fresh output `Variable`s.  The concrete kinds
    are `DPP`, `Primitive` and `pylea.semantics.likelihood_table.LikelihoodTable`.
    """

    @abstractmethod
    def input_types(self) -> tuple[DataType, ...]:
        """The type of each input, in order."""

    @abstractmethod
    def output_types(self) -> tuple[DataType, ...]:
        """The type of each output, in order."""

    @abstractmethod
    def compiled(self) -> Compiled | Primitive:
        """The form a query or a call uses: a `Compiled` for a `DPP`, a `Primitive`
        otherwise."""

    @property
    @abstractmethod
    def is_deterministic(self) -> bool:
        """Whether this callable draws no randomness: no coin flip, no uniform draw and no
        table other than a function of its inputs."""

    @property
    @abstractmethod
    def is_discardable(self) -> bool:
        """Whether this callable conditions on nothing: no `observe`, and every table it
        calls sums to 1 in each column, so that a call whose outputs are never read
        changes nothing."""

    def name(self: ProbabilisticCallable) -> str:
        """What messages and diagrams call this callable."""
        return f"f_{id(self)}"

    def parameter_names(self) -> tuple[str, ...]:
        """The name of each input, in order, where the inputs have names; `()` otherwise.

        A `DPP` traced from annotated parameters has them; a `DPP` declaring its inputs
        through `types`, a `Primitive` and a table do not.
        """
        return ()

    def n_inputs(self) -> int:
        """The number of inputs."""
        return len(self.input_types())

    def n_outputs(self) -> int:
        """The number of outputs."""
        return len(self.output_types())

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> Q:
        """The output variables of this call, which is now recorded as an assignment.

        Each argument must be a variable of the declared input type, or a value of that
        type, which becomes a constant.  Keyword arguments bind to the parameter names, as
        in Python:

            >>> from pylea import flip, prob
            >>> @DPP
            ... def first_only(a: Bool, b: Bool) -> Bool:
            ...     return a & ~b
            >>> @DPP
            ... def called() -> Bool:
            ...     return first_only(b=False, a=flip(0.25))
            >>> prob(called)
            0.25

        Raises `TypeError` for a wrong number of arguments, a keyword that names no
        parameter, a keyword given to a callable without parameter names, and a variable
        of another type; `RuntimeError` outside a DPP definition.
        """
        bound = self._bound(args, kwargs) if kwargs else args
        return DPP._call(self, *bound)  # type: ignore

    def _bound(self, args: tuple, kwargs: dict) -> tuple:
        """`args` followed by the keyword arguments `kwargs`, in parameter order."""
        shown = _shown(self)
        names = self.parameter_names()
        if not names:
            if self.n_inputs() == 0:
                raise TypeError(f"{shown} takes no arguments; got keyword argument(s) "
                                f"{', '.join(map(repr, kwargs))}")
            raise TypeError(f"{shown} takes positional arguments only; got keyword "
                            f"argument(s) {', '.join(map(repr, kwargs))}")
        for name in kwargs:
            if name not in names:
                raise TypeError(f"{shown}() got an unexpected keyword argument {name!r}")
            if names.index(name) < len(args):
                raise TypeError(f"{shown}() got multiple values for argument {name!r}")
        missing = [name for name in names[len(args):] if name not in kwargs]
        if missing:
            raise TypeError(f"{shown}() missing required argument(s) "
                            f"{', '.join(map(repr, missing))}")
        return tuple(args) + tuple(kwargs[name] for name in names[len(args):])


class DPP[**P, Q: tuple[Variable, ...] | Variable | None](Traced,
                                                          ProbabilisticCallable[P, Q]):
    """A discrete probabilistic program.

    Normally built by applying the `@DPP` decorator to a Python function whose parameters
    are annotated with `Variable` subclasses, or whose types come from a `types` keyword
    argument.  Running the decorated function records each of its `ProbabilisticCallable`
    calls as one assignment of its definition, giving the `pylea.ir.program.Program` that
    `compiled` compiles for the exact engine.

    A DPP with inputs is a conditional distribution and composes as a function:

        >>> from pylea import flip, prob
        >>> @DPP
        ... def noisy(x: Bool) -> Bool:
        ...     return x & flip(0.9) | ~x & flip(0.1)
        >>> @DPP
        ... def relayed() -> Bool:
        ...     return noisy(noisy(flip(0.5)))
        >>> prob(relayed)
        0.5
    """

    def __init__(
            self,
            defining_function: Callable[..., Any],
            name: str | None = None,
        ):
        """The DPP traced from `defining_function`, called `name`.

        `name` defaults to the function's own, which is what the `@DPP` decorator gives.
        It is what a diagram labels a call to this DPP with, so a DPP built inside a
        helper, where the function's name is an implementation detail, passes one.

        Input types come from the annotation on each parameter, one input per parameter:

            >>> from pylea import flip, prob
            >>> @DPP
            ... def both(a: Bool, b: Bool) -> Bool:
            ...     return a & b
            >>> [t.__name__ for t in both.input_types()]
            ['Bool', 'Bool']

        A DPP over a number of inputs fixed at definition time instead declares their
        types in a `types` keyword argument with a tuple as its default, beside one other
        parameter.  A plain parameter receives the inputs as one tuple, and a
        variable-length parameter receives them one by one:

            >>> @DPP
            ... def all_of(xs, types=(Bool,) * 3) -> Bool:
            ...     return xs[0] & xs[1] & xs[2]
            >>> @DPP
            ... def any_of(*xs, types=(Bool,) * 3) -> Bool:
            ...     return xs[0] | xs[1] | xs[2]
            >>> len(all_of.input_types()), len(any_of.input_types())
            (3, 3)

        An annotation written as text, as under ``from __future__ import annotations``, is
        looked up in the module of `defining_function` and in the local variables of the
        place the decorator is applied, so a type defined in the same function as the DPP
        can be named.

        A return annotation that names variable types is checked against what the
        function returns: one type, ``tuple[T1, T2]``, ``tuple[T, ...]`` or `None`,
        each returned variable being of the type at its position.  Any other return
        annotation, such as `Any`, a bare `tuple` or one that cannot be looked up, is not
        checked.

        Raises `ValueError` where neither form is used or the `types` form is malformed.
        Raises `TypeError` where an annotation cannot be looked up or is not a `Variable`
        subclass, where a parameter is keyword-only or variable-length in the annotated
        form, and where the function returns something other than `Variable`s or
        variables that disagree with its return annotation.

        A definition nested inside another is allowed, as happens inside a factory such as
        `pylea.syntax.enum.Enum.uniform`: the outer definition is suspended for the duration
        and restored afterwards.  The inner DPP may not use variables belonging to the outer
        one, which is checked here for the outputs and in `DPP._call` for every argument.
        """
        # The local variables of the place the decorator is applied, for annotations left
        # as text.
        caller = sys._getframe(1)
        try:
            self._trace(defining_function, name, caller.f_locals)
        finally:
            del caller
        self.__traced = True
        self.__assembly: _Assembly | None = None
        # The label of each output, for a DPP made from a program; a traced DPP takes its
        # labels from its names.
        self.__output_names: tuple[str | None, ...] = ()
        # Each variable's wires with its label, and the step producing each wire, made the
        # first time they are asked for.
        self.__labels: dict[tuple[int, ...], str] | None = None
        self.__producers: dict[int, int] | None = None
        self.__compiled: dict = {}
        self.__simplified: DPP | None = None
        self.__is_discardable: bool | None = None
        # This DPP with its inputs fixed, per tuple of values, made by `_at`.
        self.__at: dict = {}
        # For a DPP made by a transformation, how each transformation since the DPP traced
        # from a function moved its variables, in order.
        self.__moves: tuple[Moved, ...] = ()

    _accepted_types = "a subclass of Variable"

    @classmethod
    def _accepts(cls, t: object) -> bool:
        """Whether `t` is a `Variable` subclass, the type of every variable of a DPP."""
        return _is_variable_type(t)

    def _begin_tracing(self, input_types: tuple[DataType, ...]) -> tuple[Variable, ...]:
        """The input variables, one wire per bit, made with the state that recording the
        steps of the definition needs."""
        # Tracing builds the IR body directly: every `Bool` names a wire and every recorded
        # call is an `Op`.  A call of a DPP names a slot of `callee_index`, one per distinct
        # callee, whose root body is all the builder reads; `_assemble` puts the program
        # together from the callees when it is first asked for.
        self.__root: Body | None = None
        self.__slot_bodies: list[Body] = []
        self.__builder = BodyBuilder(self.__slot_bodies)
        self.__callee_index: dict[DPP, int] = {}
        # What a diagram labels a box with.  Names are not part of the semantics and no
        # pass carries them, so they are held here rather than on `Program`.
        self.__slot_names: dict[int, str] = {}
        self.__own_op_names: dict[int, str] = {}
        # The ops each call recorded, where it recorded several, which a diagram may draw
        # as one box.
        self.__own_op_groups: list[tuple[int, ...]] = []
        # The wires of each variable of more than one bit, which a diagram draws as one
        # dot.  Like the names, no part of the semantics.
        self.__own_groups: list[tuple[int, ...]] = []
        # The steps that call another DPP, as opposed to an operation of the language
        # computed by a circuit, which is recorded as a call of that circuit's body too.
        # A name continues after `/` into the first kind only.
        self.__program_calls: set[int] = set()
        # The wires of every variable a step returned, and of every input: the variables
        # with a definition of their own, which a transformation can set or open.
        self.__made: set[tuple[int, ...]] = set()

        inputs = tuple(
            t.make(*(
                Bool(self, wire=self.__builder.fresh(1))  # type: ignore[arg-type]
                for _ in range(t.nbits())
            ))
            for t in input_types
        )
        self.__input_wires = tuple(b.wire for v in inputs for b in v.bits())
        self.__made.update(tuple(b.wire for b in v.bits()) for v in inputs)
        for v in inputs:
            self._group(v)
        return inputs

    def _end_tracing(self) -> None:
        """Nothing, having finished the body with the output variables and dropped the
        state that only tracing needs."""
        for v in self.output_variables():
            self._group(v)
        output_wires = tuple(b.wire for v in self.output_variables() for b in v.bits())
        self.__root = self.__builder.finish(self.__input_wires, output_wires)
        # The callee of each slot, in the order of their first calls.
        self.__callees: tuple[DPP, ...] = tuple(self.__callee_index)
        self.__op_groups = tuple(self.__own_op_groups)
        self.__wire_groups = tuple(dict.fromkeys(self.__own_groups))
        del (self.__builder, self.__slot_bodies, self.__callee_index,
             self.__own_op_groups, self.__own_groups, self.__input_wires)

    @classmethod
    def _from_program(cls, program: Program, input_types: tuple[DataType, ...],
                      output_types: tuple[DataType, ...], name: str,
                      parameter_names: tuple[str, ...] = (),
                      output_names: tuple[str | None, ...] = ()) -> Self:
        """A `DPP` standing for `program`, with the given interface and name.

        For a `Program` that was not traced from a function, which is what `simplified`
        and the transformations of `pylea.syntax.traced.Traced` return.  The root body must
        carry one wire per bit the types declare, and `ValueError` says so where it does
        not.  `output_names` labels the outputs, by position; its variables have no names,
        unless a transformation gives it those of the DPP it was made from.

        The variables are made between `_declare` and `_complete`, since `Bool` refuses a
        definition that is complete.  None of the state tracing needs is set up: a DPP
        built this way is already finished, so it can be called and compiled but not
        traced into.  Its program is `program` as given, and a DPP calling it takes in all
        of `program`.
        """
        body = program.main
        for label, types, wires in (("input", input_types, body.inputs),
                                    ("output", output_types, body.outputs)):
            declared = sum(t.nbits() for t in types)
            if declared != len(wires):
                raise ValueError(f"{name}: the types declare {declared} {label} bits, but "
                                 f"the main definition of the program has {len(wires)}")

        self = cls.__new__(cls)
        self._declare(name, parameter_names)

        def variables(types, wires):
            at, made = 0, []
            for t in types:
                made.append(t.make(*(Bool(self, wire=w)
                                     for w in wires[at:at + t.nbits()])))
                at += t.nbits()
            return tuple(made)

        self._complete(variables(input_types, body.inputs),
                       variables(output_types, body.outputs))

        self.__root = body
        self.__callees = ()
        self.__program_calls = set()
        self.__made = set()
        self.__traced = False
        self.__assembly = _Assembly(program, {}, {}, {}, {program.root: tuple(
            tuple(b.wire for b in x.bits())
            for x in self.input_variables() + self.output_variables()
            if len(x.bits()) > 1)})
        self.__output_names = output_names
        self.__labels = {}
        self.__producers = {}
        self.__compiled = {}
        self.__simplified = None
        self.__is_discardable = None
        self.__at = {}
        self.__moves = ()
        return self

    def program(self: DPP) -> Program:
        """The `pylea.ir.program.Program` traced from this DPP, whose main function is
        this DPP's definition.

        It holds this DPP's definition and the definition of each DPP it calls, directly or
        through others, structurally equal ones merged, so a helper called twice is stored
        once:

            >>> from pylea import flip
            >>> @DPP
            ... def coin() -> Bool:
            ...     return flip(0.5)
            >>> @DPP
            ... def both() -> Bool:
            ...     return coin() & coin()
            >>> len(both.program().bodies)
            2

        The program is made the first time it is asked for, and kept.  That takes time in
        proportion to its size, which counts each distinct definition reached once.  In a
        chain of DPPs each calling the one before, every DPP's program holds all those
        below it, so asking each of ``n`` of them for its program takes time growing as
        ``n**2``, where defining them takes time growing as ``n``.

        Definitions are numbered callees first, in the order of their calls.  Where two
        calls lead to equal definitions, the one kept is labelled in a diagram with the name
        of the call reached first in that order.
        """
        return self._assembled().program

    def _callees(self: DPP) -> tuple[DPP, ...]:
        """The DPPs this definition calls directly, in the order of their first calls; `()`
        for a DPP made from a program, whose callees are part of that program."""
        return self.__callees

    def _call_producing(self: DPP, x: Variable) -> tuple[int, DPP] | None:
        """The position in the main definition of the call of another DPP computing every
        bit of `x`, and that DPP; `None` where no one call of a DPP computes them all, as
        for an input or a variable an operation of the language computes.  A `Primitive`
        is an operation even where a circuit of its own computes it, as for ``==``, ``+``
        and `at_least`."""
        root = self.__root
        assert root is not None
        if self.__producers is None:
            self.__producers = {w: j for j, op in enumerate(root.ops) for w in op.outs}
        steps = {self.__producers.get(b.wire) for b in x.bits()}
        if len(steps) != 1:
            return None
        (j,) = steps
        if j not in self.__program_calls:
            return None
        callee = root.ops[j].callee
        assert not isinstance(callee, _Prim)
        return j, self.__callees[callee]

    def _assembled(self: DPP) -> _Assembly:
        """This DPP's program and labels, made by `_assemble` on first use.

        Two threads asking at once may both make it; the results are equal.
        """
        if self.__assembly is None:
            self.__assembly = self._assemble()
        return self.__assembly

    def _assemble(self: DPP) -> _Assembly:
        """The program and labels of this DPP, put together from its callees.

        Visits each distinct DPP reachable from this one once, without recursion, callees
        before callers in the order of their first calls, and appends its root body with
        each call redirected from the caller's slot to the callee's body.  A DPP made by
        `_from_program` contributes its whole program.  Interning the table then merges
        equal bodies and numbers them as `pylea.ir.program.reachable` lists them.

        The name of a body is that of the call through which the visit first reached its
        DPP; where several bodies merge, the first of them that has a name keeps it, which
        is `_carried`'s rule for every table.
        """
        bodies: list[Body] = []
        index: dict[DPP, int] = {}          # the position of each DPP's root body
        named: dict[DPP, str] = {}
        body_names: dict[int, str] = {}
        op_names: dict[int, dict[int, str]] = {}
        op_groups: dict[int, tuple[tuple[int, ...], ...]] = {}
        wire_groups: dict[int, tuple[tuple[int, ...], ...]] = {}

        stack = [(self, iter(enumerate(self.__callees)))]
        while stack:
            d, pending = stack[-1]
            step = next(pending, None)
            if step is None:
                stack.pop()
                at = index[d] = len(bodies)
                slots, root = d.__callees, d.__root
                assert root is not None
                bodies.append(Body(root.bits, root.inputs, root.outputs, tuple(
                    op if isinstance(op.callee, _Prim)
                    else Op(index[slots[op.callee]], op.args, op.outs)
                    for op in root.ops)))
                op_names[at] = d.__own_op_names
                op_groups[at] = d.__op_groups
                wire_groups[at] = d.__wire_groups
                continue
            slot, g = step
            named.setdefault(g, d.__slot_names[slot])
            if g in index:
                continue
            if g.__traced:
                stack.append((g, iter(enumerate(g.__callees))))
                continue
            given = g._assembled()
            offset = len(bodies)
            bodies.extend(Body(b.bits, b.inputs, b.outputs, tuple(
                op if isinstance(op.callee, _Prim)
                else Op(op.callee + offset, op.args, op.outs)
                for op in b.ops)) for b in given.program.bodies)
            index[g] = offset + given.program.root
            body_names.update((offset + i, e) for i, e in given.body_names.items())
            op_names.update((offset + i, e) for i, e in given.op_names.items())
            op_groups.update((offset + i, e) for i, e in given.op_groups.items())
            wire_groups.update((offset + i, e) for i, e in given.wire_groups.items())

        body_names.update((index[g], name) for g, name in named.items())
        program, remap = _intern_with_remap(Program(tuple(bodies), index[self]))
        return _Assembly(program, _carried(body_names, remap), _carried(op_names, remap),
                         _carried(op_groups, remap), _carried(wire_groups, remap))

    # -- tracing into the IR ----------------------------------------------------

    def _resolve(self: DPP, f: ProbabilisticCallable) -> _Prim | int:
        """`f` as a primitive, or as a slot of this DPP's table of callees.

        The name of `f` is recorded against the slot it resolves to, so that a diagram can
        label the call.  It is the name of the callable at the call site rather than the
        one the body was traced under, which is what makes a retyped comparison show as
        `_EQ_Colour_` rather than as the `_eq` circuit beneath it.

        Raises `UnconvertibleCallee` for a callee with neither form.
        """
        if isinstance(f, DPP):
            return self._named(self._slot(f), f.name())
        prim = getattr(f, "prim", None)
        if prim is not None:
            return prim
        source = getattr(f, "source", None)
        if source is not None:
            return self._named(self._slot(source), f.name())
        raise UnconvertibleCallee(
            f"{type(f).__name__} {f.name()!r} has no IR form: it is neither a DPP nor a "
            f"primitive.  Give its construction site a `prim=` (if its matrix is small) "
            f"or a `source=` (if it is a merged view of a DPP)."
        )

    def _named(self: DPP, slot: int, name: str) -> int:
        """`slot`, with `name` recorded for it unless it is named already."""
        self.__slot_names.setdefault(slot, name)
        return slot

    def _group(self: DPP, x: Variable) -> None:
        """The wires of `x` recorded as one variable of this body, where it has several.

        What `DPP.diagram` draws as a single dot; the semantics is the same without it.
        """
        if len(x.bits()) > 1:
            self.__own_groups.append(tuple(b.wire for b in x.bits()))

    def _slot(self: DPP, g: DPP) -> int:
        """The slot of `g` in this DPP's table of callees, added on its first call.

        The slot holds `g`'s root body, whose interface is all the builder reads; its
        callees are reached through `g` when the program is assembled.  Raises
        `ValueError` where `g` is a DPP whose definition is still being traced, which is a
        DPP calling itself, directly or from a DPP defined inside it.
        """
        # Keyed on the callee object, never on `id(g)`.  A DPP built inside a helper becomes
        # unreachable as soon as the call returns and its address may then be reused, at
        # which point an id-keyed entry would answer for an unrelated callee.  A dict keyed
        # by the object holds a reference, so the address cannot be recycled.
        slot = self.__callee_index.get(g)
        if slot is not None:
            return slot
        root = g.__root
        if root is None:
            raise ValueError(f"{g.name()!r} is called inside its own definition; a DPP "
                             "cannot call itself, directly or from a DPP defined inside it")
        slot = self.__callee_index[g] = len(self.__slot_bodies)
        self.__slot_bodies.append(root)
        return slot

    def _emit(self: DPP, callee: _Prim | int, args: tuple[int, ...]) -> tuple[int, ...]:
        """The result wires of one call, which is now recorded.

        A constant or a uniform draw of more than `_MAX_CONSTANT_BITS` bits is recorded as
        one of each bit, most significant first, which keeps a type of any width able to
        hold a constant.  An if-then-else whose matrix would be larger than
        `_MAX_FACTOR_ENTRIES` is recorded as one per bit, sharing the condition.  A
        `MATRIX` is recorded as it is, whatever its size.  Any other primitive above that
        bound raises `UnconvertibleCallee`, having no form in narrower primitives.
        """
        if isinstance(callee, _Prim):
            if callee.tag is _Tag.CONST and callee.out_bits > _MAX_CONSTANT_BITS:
                value, n = callee.params
                return tuple(self.__builder.emit(_Prim.const((value >> (n - 1 - i)) & 1, 1),
                                                 ())[0]
                             for i in range(n))
            if callee.tag is _Tag.UNIFORM and callee.out_bits > _MAX_CONSTANT_BITS:
                one = _Prim.uniform(1)
                return tuple(self.__builder.emit(one, ())[0] for _ in range(callee.out_bits))
            too_wide = _MAX_FACTOR_ENTRIES.bit_length() - 1
            if callee.tag is not _Tag.MATRIX and callee.in_bits + callee.out_bits > too_wide:
                if callee.tag is _Tag.ITE:
                    # An m-bit if-then-else is m one-bit ones sharing the condition, far
                    # smaller than its ``2**m x 2**(2m + 1)`` matrix.
                    m = callee.params[0]
                    cond, then_, else_ = args[0], args[1:1 + m], args[1 + m:]
                    one = _Prim.ite(1)
                    return tuple(self.__builder.emit(one, (cond, t, e))[0]
                                 for t, e in zip(then_, else_))
                n = callee.in_bits + callee.out_bits
                raise UnconvertibleCallee(
                    f"the {callee.tag.name} primitive over {n} bits would need a matrix of "
                    f"2**{n} entries, more than 2**{too_wide}, and has no form in narrower "
                    "primitives")
        return self.__builder.emit(callee, args)

    @property
    def is_deterministic(self) -> bool:
        """Whether this DPP draws no randomness: it calls no `flip`, draws nothing
        uniformly and calls no table other than a function of its inputs.

            >>> from pylea import flip
            >>> @DPP
            ... def gate(a: Bool, b: Bool) -> Bool:
            ...     return a & b
            >>> @DPP
            ... def coin() -> Bool:
            ...     return flip(0.5)
            >>> gate.is_deterministic, coin.is_deterministic
            (True, False)
        """
        program = self.program()
        return all(op.callee.is_deterministic
                   for i in _reachable(program)
                   for op in program.bodies[i].ops
                   if isinstance(op.callee, _Prim))

    @property
    def is_discardable(self) -> bool:
        """Whether this DPP conditions on nothing: it calls no `observe`, and every table
        it calls sums to 1 in each column.  A call of such a DPP whose outputs are never
        read changes nothing.  A comparison such as ``x == y`` conditions on nothing.

            >>> from pylea import flip, observe
            >>> @DPP
            ... def conditioned() -> Bool:
            ...     x = flip(0.5)
            ...     observe(x)
            ...     return x
            >>> @DPP
            ... def compared() -> Bool:
            ...     return flip(0.5) == flip(0.5)
            >>> conditioned.is_discardable, compared.is_discardable
            (False, True)
        """
        if self.__is_discardable is None:
            program = self.program()
            self.__is_discardable = all(
                op.callee.is_discardable
                for i in _reachable(program)
                for op in program.bodies[i].ops
                if isinstance(op.callee, _Prim))
        return self.__is_discardable

    def __repr__(self: DPP) -> str:
        """The name of this DPP and its signature, as the definition would be written.

            >>> from pylea import flip
            >>> @DPP
            ... def test(has_it: Bool) -> tuple[Bool, Bool]:
            ...     return has_it & flip(0.99), ~has_it & flip(0.05)
            >>> test
            <DPP test(has_it: Bool) -> tuple[Bool, Bool]>

        An input declared through the `types` argument has no parameter name, and is shown
        by its type alone.
        """
        return f"<DPP {self.name()}{self._signature()}>"

    def _signature(self: DPP) -> str:
        """``(parameters) -> outputs``, each parameter with its type."""
        labels = self._input_labels()
        parameters = ", ".join(f"{labels[i]}: {t.__name__}" if i in labels else t.__name__
                               for i, t in enumerate(self.input_types()))
        outputs = [t.__name__ for t in self.output_types()]
        returned = ("None" if not outputs else outputs[0] if len(outputs) == 1
                    else f"tuple[{', '.join(outputs)}]")
        return f"({parameters}) -> {returned}"

    def __str__(self: DPP) -> str:
        """The main definition of this DPP as a listing, one line per assignment.

        An input is written by its parameter name, a variable with a name by the first of
        its names (`pylea.syntax.traced.Traced.names`), and any other variable as ``w``
        followed by a number.  A call of another DPP or of a table is written with the
        name it was called by, and a constant by its value.  A variable of several bits is
        one name, and a single bit of it is written with its position, as in ``w4[0]``.

            >>> from pylea import flip, observe
            >>> @DPP
            ... def test(has_it: Bool) -> Bool:
            ...     return has_it & flip(0.99)
            >>> @DPP
            ... def screened() -> Bool:
            ...     ill = flip(0.01)
            ...     observe(test(ill))
            ...     return ill
            >>> print(test)
            @DPP
            def test(has_it: Bool) -> Bool:
                w1 = flip(0.99)
                w2 = has_it & w1
                return w2
            >>> print(screened)
            @DPP
            def screened() -> Bool:
                ill = flip(0.01)
                w1 = test(ill)
                observe(w1)
                return ill

        The listing is of the definition as it was traced; `simplified` gives the DPP
        that simplification makes of it, which prints the same way.
        """
        assembly = self._assembled()
        program = assembly.program
        body = program.main
        op_names = assembly.op_names.get(program.root, {})
        named = _VariableNames(assembly.wire_groups.get(program.root, ()),
                               self.input_variables(), self._input_labels(),
                               self._labels())

        # Constants and uniform draws recorded one bit at a time are one line.
        joined: dict[int, tuple[int, ...]] = {}
        for ops in assembly.op_groups.get(program.root, ()):
            tags = {c.tag if isinstance(c, _Prim) and c.in_bits == 0 else None
                    for c in (body.ops[j].callee for j in ops)}
            if (len(ops) > 1 and len(tags) == 1 and tags <= {_Tag.CONST, _Tag.UNIFORM}
                    and not any(j in joined for j in ops)):
                for j in ops:
                    joined[j] = ops

        lines = ["@DPP", f"def {self.name()}{self._signature()}:"]
        for j, op in enumerate(body.ops):
            ops = joined.get(j, (j,))
            if j != ops[0]:
                continue
            outs = named.written(tuple(w for k in ops for w in body.ops[k].outs))
            rhs = _assignment_text(op, named, op_names.get(j),
                                   assembly.body_names.get(op.callee)
                                   if not isinstance(op.callee, _Prim) else None,
                                   tuple(body.ops[k].callee for k in ops))
            lines.append(f"    {', '.join(outs)} = {rhs}" if outs else f"    {rhs}")
        if body.outputs:
            lines.append(f"    return {', '.join(named.written(body.outputs))}")
        elif not body.ops:
            lines.append("    pass")
        return "\n".join(lines)

    @staticmethod
    def _call(
            f: ProbabilisticCallable,
            *args: Variable,
        ) -> tuple[Variable, ...] | Variable | None:
        """The output variables of a call to `f`, which is now recorded as an `Op`.

        A single `Variable` where `f` has one output, a tuple where it has several, and
        `None` where it has none.  Each argument goes through
        `pylea.syntax.variable.as_variable`: a variable of the declared type is used as it
        is, a value of that type becomes a constant, a variable of another type raises
        `TypeError` and a value the type cannot hold `ValueError`, each naming `f` and
        the position.  Raises `RuntimeError` outside a DPP definition,
        `TypeError` if the argument count is wrong, and `ValueError` if an argument
        belongs to a different definition or `f` is a DPP still being defined, which a
        DPP calling itself would be.
        """
        shown = _shown(f)
        active = active_definition()
        if active is None:
            raise RuntimeError(
                f"{shown} was called outside a DPP definition: flip, observe, operations "
                "on variables and calls of DPPs work only inside a function decorated "
                "with @DPP.")
        assert isinstance(active, DPP)          # every definition traced is a DPP
        declared = f.input_types()
        if len(args) != len(declared):
            raise TypeError(f"{shown} takes {len(declared)} "
                            f"argument{'' if len(declared) == 1 else 's'}; got {len(args)}")
        names = f.parameter_names()
        args = tuple(
            as_variable(arg, t, f"{shown}: argument {i + 1}"
                        + (f" ({names[i]})" if i < len(names) else ""))
            for i, (arg, t) in enumerate(zip(args, declared)))
        for i, arg in enumerate(args):
            owner = arg.to_be_used_within()
            if owner is not active:
                raise ValueError(
                    f"{shown}: argument {i + 1} is a variable of the DPP {owner.name()!r}, "
                    f"used in the definition of {active.name()!r}; a variable can be used "
                    "only in the definition that made it.")

        callee = active._resolve(f)
        first = len(active.__builder.ops)
        wires = active._emit(callee, tuple(b.wire for x in args for b in x.bits()))
        if isinstance(f, DPP):
            active.__program_calls.add(first)
        if not isinstance(callee, _Prim) or callee.tag in (_Tag.MATRIX, _Tag.CONST):
            # A matrix is opaque, and a constant holds the bit pattern rather than the value
            # of the type it belongs to.  A called body may be shared by callables of other
            # names, since equal bodies merge, so the name at the call site is the one to
            # show.  One call can emit several ops, which is why the range is taken.
            written = getattr(f, "label", None) or f.name()
            for op in range(first, len(active.__builder.ops)):
                active.__own_op_names[op] = written
        if len(active.__builder.ops) - first > 1:
            active.__own_op_groups.append(tuple(range(first, len(active.__builder.ops))))
        outputs: tuple[Variable, ...] = ()
        at = 0
        for t in f.output_types():
            outputs += (t.make(*(Bool(active, wire=w)
                                 for w in wires[at:at + t.nbits()])),)
            at += t.nbits()
        if at != len(wires):
            raise ValueError(
                f"{f.name()} declares {at} output bits but produced {len(wires)}")
        for x in outputs:
            active._group(x)
            active.__made.add(tuple(b.wire for b in x.bits()))

        if len(outputs) > 1:
            return outputs
        elif len(outputs) == 1:
            return outputs[0]

    def compiled(self: DPP, order_finder=None, kappa: int | None = DEFAULT_KAPPA,
                 recompile: bool = False, simplify: bool | Literal["always"] = True,
                 device: str | None = None) -> Compiled:
        """This DPP compiled for the exact engine: a tensor network per definition, with a
        contraction tree for each.

        `order_finder` chooses the contraction tree; by default compilation tries several
        contraction tree finders, each where its own cost is likely to pay
        (`pylea.compile.planner`).  `kappa` is the size limit slicing aims for,
        ``2**kappa`` entries per intermediate tensor; compiling raises
        `pylea.compile.lower.ExactInferenceTooLarge` above ``max(2**29, 2**kappa)``
        entries.  `simplify` applies the rewrite rules
        to the DPP first, wherever that is likely to pay against one evaluation;
        ``"always"`` applies them regardless, which is what a caller who will evaluate
        many times wants.  `device` names where to evaluate, such as ``"numpy"`` or
        ``"mps"``; left unset, the size of the contraction decides.

        An option of the wrong type raises `TypeError` and one out of range `ValueError`,
        such as a negative `kappa` or a finder given by its name rather than as an object.

        The result is cached per ``(order_finder, kappa, simplify, device)``, and
        `recompile` discards that cache, so repeated queries of one DPP compile once:

            >>> from pylea import flip
            >>> @DPP
            ... def coin() -> Bool:
            ...     return flip(0.25)
            >>> coin.compiled() is coin.compiled()
            True
            >>> coin.compiled() is coin.compiled(recompile=True)
            False
        """
        kappa, recompile, simplify = check_compile_options(order_finder, kappa, recompile,
                                                           simplify, device)
        # Keyed on the finder object rather than on `id(...)`, for the reason given in
        # `_slot`.
        key = (order_finder, kappa, simplify, device)
        if recompile:
            self.__compiled.clear()
        hit = self.__compiled.get(key)
        if hit is None:
            hit = self.__compiled[key] = Compiled(self, order_finder, kappa, simplify,
                                                  device)
        return hit

    def evaluated(self: DPP, *, rel_err: float | None = None,
                  floor: float | None = None, confidence: float | None = None,
                  max_time: float | None = None, method: str | None = None,
                  seed: int | None = None, strict: bool = False, **kwargs):
        """The semantics of this DPP, as a typed
        `pylea.semantics.likelihood_table.LikelihoodTable`.

        The table holds unnormalised likelihoods, and its `probabilities` view is
        P(output | input).  A table may itself be called inside another ``@DPP``
        definition, so a DPP evaluated once can be reused as one assignment of its matrix.
        Keyword arguments go to `compiled`, whose result is cached, so a second call does
        not compile again; it does evaluate again.

            >>> from pylea import flip
            >>> @DPP
            ... def biased() -> Bool:
            ...     return flip(0.25)
            >>> print(biased.evaluated())
               | False | True
            -----------------
            () |  0.75 | 0.25

        `method`, `rel_err`, `confidence`, `max_time`, `seed` and `strict` behave as on
        `pylea.syntax.prob.prob`.  A sampled table is an
        `pylea.sample.estimate.EstimatedLikelihoodTable`, whose matrix is the point
        estimate and whose entrywise bounds hold jointly at `confidence`: each entry is
        estimated to relative error `rel_err` or certified below `floor` on the
        normalised scale, the default floor being ``min(rel_err, 1 / (4 n))`` for `n`
        entries.  Certifying every entry separately prices a wide table by its entry
        count, so sampling requires at most 20 output bits and a DPP with no inputs;
        with inputs, each of the ``2**in_bits`` columns would cost a full run of its
        own, and ``method="smc"`` raises.  ``method="auto"`` runs the exact engine here;
        `pylea.syntax.pmf.probability_mass_function` chooses between the engines for a
        distribution.
        """
        from pylea.syntax.method import resolve

        contract = resolve(method, rel_err, kwargs, floor=floor, confidence=confidence,
                           max_time=max_time, seed=seed, strict=strict, what="evaluated")
        if contract.method == "smc":
            if self.input_types() != tuple():
                columns = 1 << sum(t.nbits() for t in self.input_types())
                raise ValueError(
                    f"a sampled table needs a zero-input DPP: this one has {columns} "
                    "input columns, and each would cost a full certified run; evaluate "
                    "exactly, or give the inputs you care about to a query, as in "
                    f"probability_mass_function({self.name()}, *values)")
            from pylea.sample.estimate import EstimatedLikelihoodTable
            from pylea.sample.query import certified_table
            from pylea.syntax.method import report_missed_target

            outcome = certified_table(
                self, rel_err=contract.rel_err, confidence=contract.confidence,
                floor=contract.floor, max_time=contract.max_time, seed=contract.seed,
                normalised_contract=False, what="evaluated")
            table = EstimatedLikelihoodTable.from_outcome(
                self.input_types(), self.output_types(), outcome,
                confidence=contract.confidence)
            report_missed_target(table, contract, "evaluated", outcome.target_met,
                                 "an interval for each entry")
            return table
        if contract.max_time is not None:
            from pylea.sample.exact_lane import exact_table_within

            return exact_table_within(self, contract.max_time, kwargs)
        return self.compiled(**kwargs).evaluated()

    def matrix(self: DPP, **kwargs):
        """The ``(2**out_bits, 2**in_bits)`` matrix of this DPP, and its log magnitude.

        The true value is ``array * exp(log_scale)``.  This is what `evaluated` cannot
        return when the magnitude does not fit a float64, which is the case for a DPP
        conditioned on a conjunction of rare events:

            >>> from pylea import flip, observe
            >>> @DPP
            ... def all_twenty_hold() -> Bool:
            ...     coins = [flip(1e-30) for _ in range(20)]
            ...     for coin in coins:
            ...         observe(coin)
            ...     return coins[0]
            >>> array, log_scale = all_twenty_hold.matrix()
            >>> array.tolist(), round(log_scale, 2)
            ([[0.0], [1.0]], -1381.55)

        The acceptance probability here is ``e**-1381.55``, far below the smallest float, so
        folding the scale back in would turn it into zero and `evaluated` refuses:

            >>> all_twenty_hold.evaluated()
            Traceback (most recent call last):
              ...
            ValueError: the matrix's magnitude (e**-1381.6) does not fit float64 to full precision; use matrix(), which returns the array and its log scale apart.
        """
        return self.compiled(**kwargs).matrix()

    def simplified(self: DPP) -> DPP:
        """This DPP with `pylea.simplify` applied to it, as a DPP in its own right.

        The two mean the same thing and have the same interface, so one stands in for the
        other anywhere: in a query, in a later definition, or in a diagram.  Simplification
        preserves the interface of the root because dead code elimination holds every
        output of the root live and no rewrite rule narrows an input, so an input nothing
        reads survives.

            >>> from pylea import flip, prob
            >>> from pylea.ir.program import op_count
            >>> @DPP
            ... def redundant() -> Bool:
            ...     x = flip(0.3)
            ...     return (x & x) | (x & x)
            >>> op_count(redundant.program()), op_count(redundant.simplified().program())
            (4, 1)
            >>> prob(redundant), prob(redundant.simplified())
            (0.3, 0.3)

        This applies the rules until none applies, where `compiled` decides whether they
        are worth their own cost against one evaluation and bounds them by wall clock, so
        the two need not agree on the DPP they compile.

        The result carries this DPP's name and the names of its parameters, and no other
        names: the rules merge, inline and delete definitions, so a name recorded while
        tracing need not describe any definition afterwards.  A diagram of it therefore
        labels a call by its index.
        """
        if self.__simplified is None:
            from pylea.simplify import simplify

            self.__simplified = DPP._from_program(
                simplify(self.program()), self.input_types(), self.output_types(),
                self.name(), self.parameter_names(), self._output_names())
        return self.__simplified

    def _made_by_a_step(self, x: Variable) -> bool:
        return tuple(b.wire for b in x.bits()) in self.__made

    def _input_wires(self) -> set[int]:
        return set(self.program().main.inputs)

    def _moved(self, found):
        target = Target(found.path, found.wires)
        for moved in self.__moves:
            target = moved.located(target)
        return found._replace(path=target.path, wires=target.wires)

    def _transformed(self, kind, found, names, values=None) -> Self:
        program, moved = _rewritten(self.program(), [Target(f.path, f.wires) for f in found],
                                    kind, values or ())
        added = tuple(type(f.variable) for f in found)
        input_types, output_types = self.input_types(), self.output_types()
        parameter_names, output_names = self.parameter_names(), self._output_names()
        if kind == "open":
            input_types += added
            if parameter_names or not self.input_types():
                parameter_names += names
        elif kind == "expose":
            output_types += added
            output_names += names
        made = type(self)._from_program(program, input_types, output_types, self.name(),
                                        parameter_names, output_names)
        made.__moves = self.__moves + (moved,)
        made._carry_names_of(self)
        made.__labels = None
        made.__assembly = self._carried(made._assembled(), moved)
        return made

    def _carried(self: DPP, made: _Assembly, moved: Moved) -> _Assembly:
        """`made`, the assembly of a DPP this one was rewritten into, with the labels of this
        one's program carried to the bodies standing for them, op positions moved where
        constants were inserted."""
        old = self._assembled()
        body_names: dict[int, str] = {}
        op_names: dict[int, dict[int, str]] = {}
        op_groups: dict[int, tuple[tuple[int, ...], ...]] = {}
        wire_groups: dict[int, tuple[tuple[int, ...], ...]] = {}
        for new, (original, path) in moved.origins.items():
            shift = moved.positions.get(path) if path is not None else None

            def at(j: int, shift=shift) -> int:
                return shift[j] if shift else j

            if original in old.body_names:
                body_names[new] = old.body_names[original]
            if original in old.op_names:
                op_names[new] = {at(j): name for j, name in old.op_names[original].items()}
            if original in old.op_groups:
                op_groups[new] = tuple(tuple(at(j) for j in group)
                                       for group in old.op_groups[original])
            if original in old.wire_groups:
                wire_groups[new] = old.wire_groups[original]
        root = made.program.root
        wire_groups[root] = tuple(dict.fromkeys(wire_groups.get(root, ())
                                                + made.wire_groups.get(root, ())))
        return _Assembly(made.program, body_names, op_names, op_groups, wire_groups)

    def _at(self: DPP, values: tuple) -> DPP:
        """This DPP with its inputs fixed to `values`, as a DPP without inputs calling it
        with them, made once per tuple of bit patterns the values encode to.

        A value its input does not accept, such as ``1`` for a `Bool`, encodes to no bit
        pattern, so it is never taken for an accepted one queried before, and raises
        `ValueError` or `TypeError` as an argument of a call does.
        """
        try:
            key: tuple | None = tuple(t.encoding()(v).to_bits()
                                      for t, v in zip(self.input_types(), values))
        except (TypeError, ValueError):
            key = None                          # refused below, by the call
        hit = None if key is None else self.__at.get(key)
        if hit is None:
            def fixed():
                return self(*values)

            hit = DPP(fixed, name=f"{self.name()}({', '.join(map(repr, values))})")
            if key is not None:
                self.__at[key] = hit
        return hit

    def diagram(self: DPP, **kwargs):
        """The diagram of this DPP's main definition, as a `pylea.draw.Diagram`.

        Every variable is a dot and every assignment is a box, read bottom to top from
        the inputs to the outputs.  A variable of several bits is one dot wherever its
        bits appear only together, and separate dots where an assignment reads or produces
        one of them alone, as the selections of a `match` do.  A call is one box carrying
        the name of the DPP it calls; there is no nesting, so a called DPP is drawn by
        asking it for its own diagram.  Keyword arguments go to `pylea.draw.diagram_of`.

            >>> from pylea import flip, observe
            >>> @DPP
            ... def test(carrier: Bool) -> Bool:
            ...     return carrier & flip(0.99)
            >>> @DPP
            ... def screened() -> Bool:
            ...     ill = flip(0.01)
            ...     observe(test(ill))
            ...     return ill
            >>> print(screened.diagram())
            <Diagram screened: 6 nodes, ... x ...>

        The boxes are labelled with what was called, the inputs with the parameters they
        stand for, and every other variable with a name by the first of its names, beside
        its dot:

            >>> "test" in screened.diagram().svg()
            True
            >>> "carrier" in test.diagram().svg()
            True
            >>> @DPP
            ... def alarm() -> Bool:
            ...     burglary = flip(0.01)
            ...     return burglary | flip(0.02)
            >>> ">burglary<" in alarm.diagram().svg()
            True
        """
        from pylea.draw import diagram_of

        assembly = self._assembled()
        root = assembly.program.root
        supplied = dict(body_names=assembly.body_names,
                        op_names=assembly.op_names.get(root, {}),
                        input_names=self._input_labels(),
                        output_names=self._output_labels(),
                        input_widths=tuple(t.nbits() for t in self.input_types()),
                        output_widths=tuple(t.nbits() for t in self.output_types()),
                        wire_groups=assembly.wire_groups.get(root, ()),
                        op_groups=assembly.op_groups.get(root, ()),
                        wire_names=self._labels(),
                        title=self.name())
        return diagram_of(assembly.program, **_overridden(supplied, kwargs))

    def dependency_graph(self: DPP, **kwargs):
        """This DPP as a `pylea.draw.Diagram` of the dependencies between its variables.

        One box per variable the DPP takes in or returns, and an arrow from a variable
        to each variable computed from it, the picture reading from the top down.  A
        variable the DPP is given carries a second outline inside the first.  Where the
        outputs are the variables of a network, this is the network:

            >>> from pylea.examples.sprinkler import sprinkler_network
            >>> print(sprinkler_network.dependency_graph())
            <Diagram sprinkler_network: 4 nodes, ... x ...>
            >>> svg = sprinkler_network.dependency_graph().svg()
            >>> all(f">{name}<" in svg
            ...     for name in ("cloudiness", "sprinkler_state", "rain", "grass_wetness"))
            True

        A box carries the name the DPP returned the variable as, or took it in as, and
        the name of its type where the source offers neither.  Keyword arguments go to
        `pylea.draw.dependency_graph_of`.

        What is drawn is what each variable is computed from.  An `observe` computes no
        variable of the interface and so adds no arrow, and two outputs sharing an internal
        variable the DPP does not return are correlated but are drawn apart.  See
        `pylea.draw.dependency`.
        """
        from pylea.draw import dependency_graph_of

        supplied = dict(
            input_names=_variable_labels(self.parameter_names(), self.input_variables()),
            output_names=_variable_labels(self._output_names(), self.output_variables()),
            input_widths=tuple(t.nbits() for t in self.input_types()),
            output_widths=tuple(t.nbits() for t in self.output_types()),
            title=self.name())
        return dependency_graph_of(self.program(), **_overridden(supplied, kwargs))

    def _labels(self: DPP) -> dict[tuple[int, ...], str]:
        """The label of each variable of the main definition with a name, keyed by its
        wires: the first of its names, in the order `pylea.syntax.traced.Traced.names`
        lists them.  Empty for a DPP made from a program; for one made by a
        transformation, those of the DPP it was made from, where the variables moved."""
        if self.__labels is None:
            labels: dict[tuple[int, ...], str] = {}
            origin = self._origin()
            if self.__traced:
                for name, x in self._named_variables().items():
                    labels.setdefault(tuple(b.wire for b in x.bits()), name)
            elif isinstance(origin, DPP):
                for wires, label in origin._labels().items():
                    target = Target((), wires)
                    for moved in self.__moves:
                        target = moved.located(target)
                    labels.setdefault(target.wires, label)
            self.__labels = labels
        return self.__labels

    def _output_names(self: DPP) -> tuple[str | None, ...]:
        """The label of each output, by position, or `None` for an output without one."""
        if not self.__traced:
            return self.__output_names
        labels = self._labels()
        return tuple(labels.get(tuple(b.wire for b in x.bits()))
                     for x in self.output_variables())

    def _output_labels(self: DPP) -> dict[int, str]:
        """A label for each output position, where the variable returned there has a
        name.

        Keyed by position among the output variables, a value of several bits being one
        position.  An output returning the same variable twice is two positions and so
        two labels.
        """
        return _interface_labels(self._output_names(), self.output_variables())

    def _input_labels(self: DPP) -> dict[int, str]:
        """A name for each input position, taken from the parameter whose value it
        carries.

        Keyed by position among the parameters, a parameter of several bits being one
        position.  A DPP declaring its input types through the `types` argument has no
        parameter names to take, so it labels nothing.
        """
        return _interface_labels(self.parameter_names(), self.input_variables())

    def distribution(self: DPP, **kwargs):
        """The normalised distribution over this DPP's outputs, as a flat array.

        The DPP must take no inputs.  Index `i` is the outputs read as one bit pattern, the
        first output variable most significant.

            >>> from pylea import flip
            >>> @DPP
            ... def two() -> tuple[Bool, Bool]:
            ...     return flip(0.5), flip(0.25)
            >>> two.distribution().round(4).tolist()
            [0.375, 0.125, 0.375, 0.125]
        """
        return self.compiled(**kwargs).distribution()


class Primitive(ProbabilisticCallable):
    """A callable standing for one primitive, or for a `DPP` with its interface retyped.

        >>> from pylea.ir.prim import Prim as _P
        >>> biased = Primitive(input_types=(), output_types=(Bool,),
        ...                    name="_BIASED_", prim=_P.from_matrix([[0.75], [0.25]]))
        >>> from pylea import prob
        >>> @DPP
        ... def draw() -> Bool:
        ...     return biased()
        >>> prob(draw)
        0.25

    Exactly one of `prim` and `source` is given, and `ValueError` is raised otherwise.
    `prim` is the matrix this callable stands for.  `source` is a DPP whose circuit is kept
    where its matrix would be large, with its interface retyped, as for the comparators of
    `pylea.syntax.comparison`, the adder of `pylea.syntax.integer.UInt` and `at_least`.
    Either way the callable is one operation of the language: a name does not continue
    into it (`pylea.syntax.names`).  `label` is what a diagram writes in the box, where the
    name is not what a reader wants to see.
    """

    def __init__(
            self,
            input_types: tuple[DataType, ...],
            output_types: tuple[DataType, ...],
            name: str,
            prim: _Prim | None = None,
            source: DPP | None = None,
            label: str | None = None,
        ) -> None:
        if (prim is None) == (source is None):
            raise ValueError(f"{name}: give exactly one of `prim` and `source`")
        if prim is not None:
            declared_in = sum(t.nbits() for t in input_types)
            declared_out = sum(t.nbits() for t in output_types)
            if (declared_in, declared_out) != (prim.in_bits, prim.out_bits):
                raise ValueError(
                    f"{name}: types declare {declared_in} in / {declared_out} out bits, "
                    f"but the primitive has {prim.in_bits} / {prim.out_bits}")
        self.__input_types = input_types
        self.__output_types = output_types
        self.__name = name
        self.__label = label
        self.__prim = prim
        self.__source = source

    @property
    def label(self) -> str | None:
        """What a diagram writes in the box for this callable, where its name will not do.

        A constant is the case: the primitive carries the bit pattern it produces, which for
        a type whose values are not the integers 0, 1, 2 is not the value the caller wrote.
        """
        return self.__label

    @property
    def prim(self) -> _Prim | None:
        """The primitive this callable stands for, or `None` where it has a `source`."""
        return self.__prim

    @property
    def source(self) -> DPP | None:
        """The DPP this callable retypes, or `None` where it has a `prim`."""
        return self.__source

    def input_types(self) -> tuple[DataType, ...]:
        return self.__input_types

    def output_types(self) -> tuple[DataType, ...]:
        return self.__output_types

    def name(self) -> str:
        return self.__name

    @property
    def is_deterministic(self) -> bool:
        if self.__prim is not None:
            return self.__prim.is_deterministic
        assert self.__source is not None
        return self.__source.is_deterministic

    @property
    def is_discardable(self) -> bool:
        if self.__prim is not None:
            return self.__prim.is_discardable
        assert self.__source is not None
        return self.__source.is_discardable

    def compiled(self) -> Primitive:
        return self

    def __str__(self) -> str:
        return f"<Primitive '{self.name()}'>"


class EncodedBool(BitEncoded):
    """The one-bit encoding of Python's built-in `bool`, which `Bool` is built from.

    `True` and `False` are its values, and so are numpy's; the integers 0 and 1 are not,
    being more often a mistake than meant as truth values:

        >>> import numpy as np
        >>> EncodedBool(np.True_).to_bits()
        (True,)
        >>> EncodedBool(1)
        Traceback (most recent call last):
          ...
        ValueError: a Bool holds True or False; got 1 (int)
    """

    def __init__(self, x: bool) -> None:
        if not is_bool(x):
            raise ValueError(f"a Bool holds True or False; got {x!r} ({type(x).__name__})")
        self._value = bool(x)

    @property
    def value(self) -> bool:
        return self._value

    @classmethod
    def nbits(cls) -> int:
        return 1

    @classmethod
    def base_type(cls) -> type:
        return bool

    @classmethod
    def decoded(cls) -> dict[int, object]:
        return {0: False, 1: True}

    @classmethod
    def from_bits(cls, *bits: bool) -> EncodedBool:
        if len(bits) == 1:
            return EncodedBool(bits[0])
        else:
            raise ValueError(f"Expected single bit; got {bits}.")

    def to_bits(self: EncodedBool) -> tuple[bool, ...]:
        return (self._value,)


class Bool(Variable):
    """A Boolean random variable: a variable of one bit of the enclosing definition.

    The primitive `Variable` type, from which every other one is built.  `&`, `|`, `~` and
    `^` record the corresponding gates inside an active `DPP` definition.

        >>> from pylea import flip, prob
        >>> @DPP
        ... def either() -> Bool:
        ...     return flip(0.5) | flip(0.5)
        >>> prob(either)
        0.75
    """

    def __init__(
            self,
            to_be_used_within: DPP,
            name: str | None = None,
            wire: int = -1,
        ) -> None:

        if not isinstance(to_be_used_within, DPP):
            raise ValueError(f"Expected DPP; got {type(to_be_used_within)}")
        if to_be_used_within._is_complete():
            raise ValueError(
                "Cannot create Boolean variable to be used within "
                f"DPP \"{to_be_used_within.name()}\": definition is already complete."
            )
        self.__to_be_used_within: DPP = to_be_used_within
        self.name = name
        # A `Bool` is the only variable naming a wire; every other one is a view over `Bool`s.
        self.wire = wire

    @classmethod
    def make(cls: DataType, *xs: Bool, name: str | None = None) -> Bool:
        if len(xs) != 1:
            raise ValueError(f"Expected single Boolean; got {len(xs)}.")
        xs[0].name = name
        return xs[0]

    @classmethod
    def encoding(cls) -> Encoding:
        return EncodedBool

    def to_be_used_within(self) -> DPP:
        return self.__to_be_used_within

    def bits(self) -> tuple[Bool, ...]:
        return (self,)

    def __and__(self: Bool, other: Bool | bool) -> Bool:
        return _AND_(self, self._coerced(other))

    def __or__(self, other: Bool | bool) -> Bool:
        return _OR_(self, self._coerced(other))

    def __invert__(self: Bool) -> Bool:
        return _NOT_(self)

    def __xor__(self: Bool, other: Bool | bool) -> Bool:
        other = self._coerced(other)
        return (self & ~other) | (~self & other)

    # A plain Python `bool` does not know how to combine with a `Bool`, so `True & x`
    # reaches here through Python's reflected-operator fallback; `&`, `|` and `^` are all
    # commutative, so the reflected form is the same operation with the operands swapped
    # back.
    __rand__ = __and__
    __ror__ = __or__
    __rxor__ = __xor__

    @staticmethod
    def any(xs: Iterable[Bool]) -> Bool:
        """The event that at least one of `xs` holds, as a chain of ORs.

        `False` where `xs` is empty, the identity element of disjunction.  Must be called
        inside an active DPP definition.

            >>> from pylea import DPP, Bool, flip, prob
            >>> @DPP
            ... def one_or_more() -> Bool:
            ...     return Bool.any(flip(0.1) for _ in range(5))
            >>> round(prob(one_or_more), 6)
            0.40951
        """
        result = Bool.const(False)
        for x in xs:
            result = result | x
        return result

    @staticmethod
    def all(xs: Iterable[Bool]) -> Bool:
        """The event that every one of `xs` holds, as a chain of ANDs.

        `True` where `xs` is empty, the identity element of conjunction.  Must be called
        inside an active DPP definition.

            >>> from pylea import DPP, Bool, flip, prob
            >>> @DPP
            ... def every_one() -> Bool:
            ...     return Bool.all(flip(0.9) for _ in range(5))
            >>> round(prob(every_one), 6)
            0.59049
        """
        result = Bool.const(True)
        for x in xs:
            result = result & x
        return result

    @overload
    def match(self, match_dict: dict[bool, _T], data_type: None = None) -> _T: ...
    @overload
    def match(self, match_dict: dict, data_type: type[_T]) -> _T: ...
    def match(self, match_dict: dict[bool, Variable],
              data_type: type[Variable] | None = None) -> Variable:
        """The value `match_dict` gives for this `Bool`, selected inside the DPP.

        `match_dict` has exactly the keys `True` and `False`, each mapping to the variable
        to select in that case or to a value of the output type, which becomes a constant.
        The output type is `data_type` where that is given, and otherwise the type of the
        first variable among the values.

            >>> from pylea import flip, prob
            >>> @DPP
            ... def noisy() -> Bool:
            ...     c = flip(0.25)
            ...     return c.match({True: flip(0.9), False: flip(0.1)})
            >>> round(prob(noisy), 6)
            0.3

        Raises `ValueError` for a missing or other key, where the output type cannot be
        determined, and for a value the output type cannot hold; `TypeError` where
        `data_type` is not a `Variable` subclass or a value is a variable of another type.

        Where both values are plain constants the selection is wired rather than
        recorded as an assignment: each output bit is a constant where the two constants
        agree there, and this `Bool` or its negation where they differ.  A long chain of
        such selections, as a sum of amounts each contributed or not, therefore stays a
        circuit of the width of one amount.
        """
        if data_type is not None and not _is_variable_type(data_type):
            raise TypeError(f"match: data_type must be a subclass of Variable, such as "
                            f"Bool; got {data_type!r}")
        others = [key for key in match_dict if not is_bool(key)]
        if others:
            raise ValueError(f"match on a Bool takes the keys True and False only; got "
                             f"{', '.join(map(repr, others))}")
        if True not in match_dict or False not in match_dict:
            raise ValueError("match_dict must contain both True and False keys.")

        then_val = match_dict[True]
        else_val = match_dict[False]

        output_type = data_type
        if output_type is None:
            for v in [then_val, else_val]:
                if isinstance(v, Variable):
                    output_type = type(v)
                    break
        if output_type is None:
            raise ValueError(
                "Cannot infer output type from match values; "
                "please provide data_type explicitly."
            )

        if not isinstance(then_val, Variable) and not isinstance(else_val, Variable):
            def encoded(key, value):
                try:
                    return output_type.encoding()(value).to_bits()
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"match value for {key!r}: {exc}") from None

            then_bits = encoded(True, then_val)
            else_bits = encoded(False, else_val)
            wired = tuple(
                Bool.const(t) if t == e else (self if t else ~self)
                for t, e in zip(then_bits, else_bits))
            return output_type.make(*wired)

        then_var = as_variable(then_val, output_type, "match value for True")
        else_var = as_variable(else_val, output_type, "match value for False")
        m = output_type.nbits()

        # An m-bit if-then-else is m independent one-bit ones sharing a condition, and
        # `DPP._emit` expands it that way rather than building the wide matrix.
        ite = Primitive(
            input_types=(Bool, output_type, output_type),
            output_types=(output_type,),
            name=f"_ITE_{output_type.__name__}_",
            prim=_Prim.ite(m),
            label="match",
        )
        return ite(self, then_var, else_var)  # type: ignore[return-value]

    def __bool__(self) -> bool:
        raise TypeError(
            "a Bool is a random variable and has no value True or False while a DPP is "
            "defined.  Python asks for one in 'if', 'while', 'and', 'or', 'not', in "
            "membership tests such as 'x in [a, b]' and in chained comparisons such as "
            "'a <= x <= b'.  Write '&', '|', '~' and 'match' instead, "
            "'Bool.any(x == v for v in values)' for membership and "
            "'(a <= x) & (x <= b)' for a chained comparison.")


def at_least(k: int, *xs: Bool | bool | Iterable[Bool | bool]) -> Bool:
    """The event that at least `k` of the events are true, as a voting gate.

    The events are given as one iterable, as to `Bool.any`, or as separate arguments; a
    Python `True` or `False` among them is a constant:

        >>> from pylea import flip, prob
        >>> @DPP
        ... def two_of_three() -> Bool:
        ...     return at_least(2, [flip(0.5), flip(0.5), flip(0.5)])
        >>> @DPP
        ... def two_of_two_and_true() -> Bool:
        ...     return at_least(2, flip(0.5), flip(0.5), True)
        >>> prob(two_of_three), prob(two_of_two_and_true)
        (0.5, 0.75)

    Built as a carry-ripple counter with one Boolean per threshold level, which takes
    ``O(n * k)`` binary operations where writing the disjunction of all k-subsets out
    would take ``C(n, k)`` terms.  `k` must be an integer; `TypeError` otherwise.  Must be
    called inside an active `DPP` definition.

    Each call builds the gate as a DPP of its own, called as one operation, as ``==`` and
    ``+`` are, so that a name stops at its result (`pylea.syntax.names`).  Structurally
    equal gates merge in the program of the enclosing DPP, so repeated calls do not grow
    it.
    """
    if not isinstance(k, numbers.Integral) or is_bool(k):
        raise TypeError(f"at_least: k must be an integer; got {k!r}")
    k = int(k)
    if (len(xs) == 1 and not isinstance(xs[0], Variable) and not is_bool(xs[0])
            and isinstance(xs[0], _IterableABC)):
        xs = tuple(xs[0])
    n = len(xs)

    def _gate(args, types=(Bool,) * n):
        if k <= 0:
            return Bool.const(True)         # every input already meets the threshold
        if k > n:
            return Bool.const(False)        # no input ever can

        # `cs[j]` is the event that at least `j + 1` of the inputs seen so far are true,
        # so all of them start false.  Each input raises every level it can reach.
        cs = [Bool.const(False) for _ in range(k)]
        for x in args:
            new_cs = [cs[0] | x]
            for j in range(1, k):
                new_cs.append(cs[j] | (x & cs[j - 1]))
            cs = new_cs
        return cs[k - 1]

    gate = DPP(_gate, name=f"at_least({k})")
    return Primitive(input_types=(Bool,) * n, output_types=(Bool,), name=gate.name(),
                     source=gate)(*xs)  # type: ignore[return-value]


_AND_ = Primitive(
    input_types=(Bool, Bool),
    output_types=(Bool,),
    name="_AND_",
    label="&",
    prim=_Prim.and_(),
)

_OR_ = Primitive(
    input_types=(Bool, Bool),
    output_types=(Bool,),
    name="_OR_",
    label="|",
    prim=_Prim.or_(),
)

_NOT_ = Primitive(
    input_types=(Bool,),
    output_types=(Bool,),
    name="_NOT_",
    label="~",
    prim=_Prim.not_(),
)
