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

Tracing itself, reading the signature of the function, holding the definition being traced,
recording each step, checking what the function returns and reading the names of its
variables, is `pylea.syntax.traced.Traced`, which `DPP` extends: a DPP records its steps
into a `pylea.ir.body.BodyBuilder` and assembles its program from the bodies of the DPPs
it calls.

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
from typing import TYPE_CHECKING, Any, Callable, Iterable, Literal, TypeVar, overload
from abc import ABC, abstractmethod
from collections.abc import Iterable as _IterableABC, Mapping, Sequence
import numbers
import sys
from fractions import Fraction
from pylea.syntax.variable import (Continuous, DataType, Variable, as_variable, is_bool,
                                   selects_continuous)
from pylea.syntax.traced import Traced, _overridden, _shown
from pylea.syntax.compiled import Compiled, DEFAULT_KAPPA, check_compile_options
from pylea.syntax.encoding import BitEncoded, Encoding
from pylea.ir.body import BodyBuilder
from pylea.ir.prim import Prim as _Prim
from pylea.ir.transform import Moved, rewritten as _rewritten
from pylea.ir.program import (Program, intern_with_remap as _intern_with_remap,
                              reachable as _reachable)

if TYPE_CHECKING:
    from pylea.syntax.continuous import Probabilities

_T = TypeVar('_T', bound=Variable)
_C = TypeVar('_C', bound=Continuous)

def _is_variable_type(value) -> bool:
    """Whether `value` is a `Variable` subclass."""
    return isinstance(value, type) and issubclass(value, Variable)


def _variable_labels(names, variables) -> dict[int, str]:
    """A label for every position of `variables`: its name in `names`, or else its type.

    Unlike the labels of an interface, which leave an unnamed position to be drawn
    without a label, every position gets one here, a node of a dependency graph being
    nothing but its label.  A DPP declaring its input types through the `types` argument has one
    parameter for any number of inputs, so it offers no name for any of them.
    """
    names = tuple(names)[:len(variables)]
    names += (None,) * (len(variables) - len(names))
    return {i: name or type(x).__name__
            for i, (name, x) in enumerate(zip(names, variables))}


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
        of another type; `RuntimeError` outside a definition.
        """
        bound = self._bound(args, kwargs) if kwargs else args
        return Traced._record_call(self, *bound)  # type: ignore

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
        self._new_caches()

    def _new_caches(self) -> None:
        """Nothing, having set the caches of a new DPP: its compiled forms, its simplified
        form and whether it is discardable."""
        self.__compiled: dict = {}
        self.__simplified: DPP | None = None
        self.__is_discardable: bool | None = None

    _accepted_types = "a subclass of Variable"

    @classmethod
    def _accepts(cls, t: object) -> bool:
        """Whether `t` is a `Variable` subclass, the type of every variable of a DPP."""
        return _is_variable_type(t)

    def _builder(self, slot_bodies: list) -> BodyBuilder:
        """An empty `pylea.ir.body.BodyBuilder`: a DPP's steps are ops of the DPP IR, and a
        call of another DPP is an op on a slot whose root body is all the builder reads;
        `_assemble` puts the program together from the callees when it is first asked
        for."""
        return BodyBuilder(slot_bodies)

    def _variable(self, t: Any, wires: tuple[int, ...]) -> Variable:
        """A variable of type `t` of this DPP, one `Bool` per wire."""
        return t.make(*(Bool(self, wire=w) for w in wires))

    def _check_callee(self, g: Traced) -> None:
        """Nothing, where `g` is a DPP; `TypeError` otherwise, since a DPP calls only DPPs.

            >>> from pylea import PP, flip
            >>> @PP
            ... def coin() -> Bool:
            ...     return flip(0.5)
            >>> @DPP
            ... def both() -> Bool:
            ...     return coin() & coin()
            Traceback (most recent call last):
              ...
            TypeError: 'both' is a DPP and calls the PP 'coin'; a DPP calls only DPPs.  Call coin.eliminated(), the DPP with the same semantics, or define 'both' with @PP.
        """
        if not isinstance(g, DPP):
            raise TypeError(
                f"{self.name()!r} is a DPP and calls the {type(g).__name__} {g.name()!r}; "
                f"a DPP calls only DPPs.  Call {g.name()}.eliminated(), the DPP with the "
                f"same semantics, or define {self.name()!r} with @PP.")

    def _visits(self, g: Traced) -> bool:
        """Whether `g` is a DPP traced from a function, whose bodies assembly takes in one
        by one; a DPP made from a program contributes its whole program."""
        return isinstance(g, DPP) and g._is_traced()

    def _interned(self, bodies: list, root: int) -> tuple[Program, dict[int, int]]:
        """The `Program` of `bodies` with root `root`, interned."""
        return _intern_with_remap(Program(tuple(bodies), root))

    def _rewritten(self, program, targets, kind, constants) -> tuple[Program, Moved]:
        """`program` rewritten by `pylea.ir.transform.rewritten`."""
        return _rewritten(program, targets, kind, constants)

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
                self.name(), self.parameter_names(), self._output_names(),
                self._parameter_shapes(), self._output_shapes())
        return self.__simplified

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
            input_names=_variable_labels(self._input_names(), self.input_variables()),
            output_names=_variable_labels(self._output_names(), self.output_variables()),
            input_widths=tuple(t.nbits() for t in self.input_types()),
            output_widths=tuple(t.nbits() for t in self.output_types()),
            title=self.name())
        return dependency_graph_of(self.program(), **_overridden(supplied, kwargs))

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
            to_be_used_within: Traced,
            name: str | None = None,
            wire: int = -1,
        ) -> None:

        if not isinstance(to_be_used_within, Traced):
            raise ValueError(f"Expected a definition; got {type(to_be_used_within)}")
        if to_be_used_within._is_complete():
            raise ValueError(
                "Cannot create Boolean variable to be used within "
                f"DPP \"{to_be_used_within.name()}\": definition is already complete."
            )
        self.__to_be_used_within: Traced = to_be_used_within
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

    def to_be_used_within(self) -> Traced:
        return self.__to_be_used_within

    def bits(self) -> tuple[Bool, ...]:
        return (self,)

    def _wires(self) -> tuple[int, ...]:
        return (self.wire,)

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
    def map(self, f, *others, data_type: None = None) -> Bool: ...
    @overload
    def map(self, f, *others, data_type: type[_T]) -> _T: ...
    @overload
    def map(self, f, *others, data_type: type[_C]) -> _C: ...
    def map(self, f, *others, data_type=None):
        """`f` applied to this variable, and to `others` alongside it, as
        `pylea.syntax.enum.Enum.map` does: `f` receives `True` or `False` for a `Bool`, and
        the result is a `Bool` unless `data_type` says otherwise.

            >>> from pylea import Enum, flip, prob
            >>> class Die(Enum):
            ...     elements = [1, 2, 3, 4, 5, 6]
            >>> @DPP
            ... def lucky() -> Bool:
            ...     doubled = flip(0.5)
            ...     return doubled.map(lambda d, x: (2 * x if d else x) >= 6, Die.uniform())
            >>> round(prob(lucky), 6)
            0.416667
        """
        from pylea.syntax.enum import _mapped_values
        return _mapped_values(f, (self,) + others, data_type, Bool, "map")

    @overload
    def match(self, match_dict: dict[bool, _T], data_type: None = None) -> _T: ...
    @overload
    def match(self, match_dict: dict, data_type: type[_T]) -> _T: ...
    @overload
    def match(self, match_dict: dict[bool, _C | float], data_type: None = None) -> _C: ...
    @overload
    def match(self, match_dict: dict, data_type: type[_C]) -> _C: ...
    def match(self, match_dict: dict,
              data_type: type[Variable] | type[Continuous] | None = None
              ) -> Variable | Continuous:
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

        Inside a PP the values may be continuous variables, with numbers among them; the
        result is then a continuous variable, the value chosen, of `data_type` or of the
        narrowest class holding the values (`pylea.syntax.continuous.selected`):

            >>> from pylea import PP, Real
            >>> @PP
            ... def mixture() -> Bool:
            ...     wide = flip(0.3)
            ...     x = wide.match({True: Real.normal(0.0, 3.0), False: Real.normal(0.0, 1.0)})
            ...     return x > 2.0
            >>> print(mixture)
            @PP
            def mixture() -> Bool:
                wide = flip(0.3)
                w1 = Real.normal(0, 3)
                w2 = Real.normal(0, 1)
                x = wide.match({False: w2, True: w1})
                w4 = 2
                w5 = x > w4
                return w5

        Raises `ValueError` for a missing or other key, where the output type cannot be
        determined, and for a value the output type cannot hold; `TypeError` where
        `data_type` is not a `Variable` subclass or a value is a variable of another type.

        Where both values are plain constants the selection is wired rather than
        recorded as an assignment: each output bit is a constant where the two constants
        agree there, and this `Bool` or its negation where they differ.  A long chain of
        such selections, as a sum of amounts each contributed or not, therefore stays a
        circuit of the width of one amount.
        """
        others = [key for key in match_dict if not is_bool(key)]
        if others:
            raise ValueError(f"match on a Bool takes the keys True and False only; got "
                             f"{', '.join(map(repr, others))}")
        if True not in match_dict or False not in match_dict:
            raise ValueError("match_dict must contain both True and False keys.")

        then_val = match_dict[True]
        else_val = match_dict[False]
        if selects_continuous((then_val, else_val), data_type):
            from pylea.syntax.continuous import selected
            return selected(self, [else_val, then_val], ("False", "True"), data_type,
                            "match")
        if data_type is not None and not (isinstance(data_type, type)
                                          and issubclass(data_type, Variable)):
            raise TypeError(f"match: data_type must be a subclass of Variable, such as "
                            f"Bool; got {data_type!r}")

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

    @overload
    @classmethod
    def cpt(cls, parent_types: Sequence[DataType],
            rows: Mapping[tuple, float | Fraction]) -> Primitive: ...
    @overload
    @classmethod
    def cpt(cls, parent_types: Probabilities, rows: None = None) -> Callable[..., Bool]: ...
    @classmethod
    def cpt(cls, parent_types: Sequence[DataType] | Probabilities,
            rows: Mapping[tuple, float | Fraction] | None = None
            ) -> Primitive | Callable[..., Bool]:
        """A conditional probability table of a `Bool` as a single dense matrix: each row
        is the probability of true, as `pylea.syntax.flip.flip` takes it.

        `parent_types` and the keys of `rows` are as for `pylea.syntax.enum.Enum.cpt`:

            >>> from pylea import Enum, prob
            >>> class Weather(Enum):
            ...     elements = ["dry", "wet"]
            >>> damp_given_weather = Bool.cpt([Weather], {("dry",): 0.1, ("wet",): 0.9})
            >>> @DPP
            ... def damp() -> Bool:
            ...     return damp_given_weather(Weather.random({"dry": 0.8, "wet": 0.2}))
            >>> round(prob(damp), 6)
            0.26

        Raises as `pylea.syntax.enum.Enum.cpt` does, and as `flip` does for a row that is
        not a probability.  Given a table of parameters, ``Bool.cpt(t)`` draws from it as
        `pylea.syntax.enum.Enum.cpt` does.
        """
        import numpy as np
        from pylea.syntax.variable import Continuous

        if isinstance(parent_types, Continuous):
            from pylea.syntax.continuous import cpt_of
            if rows is not None:
                raise TypeError("Bool.cpt: a table of parameters takes no rows")
            return cpt_of(Bool, parent_types)
        if rows is None:
            raise TypeError("Bool.cpt: give the rows of the table, or a table of parameters "
                            "drawn by cpt_prior")
        from pylea.syntax.enum import _parent_rows, _require_table_fits
        from pylea.syntax.flip import checked_probability

        where = "Bool.cpt"
        parents, row_of_column, found = _parent_rows(where, parent_types, rows)
        _require_table_fits(where, parents, 1)
        R = np.zeros((2, len(found)))
        for row, key, spec in found:
            p = checked_probability(spec, f"{where}: row {key!r}")
            R[:, row] = (1.0 - p, p)
        return Primitive(input_types=parents, output_types=(Bool,), name="_CPT_Bool_",
                         prim=_Prim.from_matrix(R[:, row_of_column]))

    @classmethod
    def cpt_prior(cls, parent_types: Sequence[DataType],
                  concentration: float | Sequence[float] | Mapping[bool, float],
                  allowed: Callable[..., Iterable] | None = None) -> Probabilities:
        """A table of parameters: one row of probabilities of false and true per
        combination of values of the parents, each drawn from a Beta distribution, a
        Dirichlet distribution over ``(False, True)``, as
        `pylea.syntax.enum.Enum.cpt_prior` draws its rows.  Must be called inside a
        `pylea.syntax.pp.PP`."""
        from pylea.syntax.continuous import cpt_prior_of
        return cpt_prior_of(Bool, parent_types, concentration, allowed)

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
