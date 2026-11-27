"""The base class of definitions made by running a Python function once.

Tracing a definition runs its function once, over one variable per input, and records each
step the function takes.  `Traced` holds the part of this that does not depend on what the
steps are recorded into: reading the input types from the signature of the function,
making the definition the active one while the function runs, reading the names of its
variables when it returns (`pylea.syntax.names`), and checking what it returns against its
return annotation.  `pylea.syntax.dpp.DPP` is the subclass that records the steps into
the intermediate representation of `pylea.ir`, through four methods: `Traced._accepts`
says which types its variables may have, `Traced._begin_tracing` makes the input variables
before the function runs, `Traced._end_tracing` completes the record once it has returned,
and `Traced._call_producing` says which call of another definition computes a variable,
which is where a name continues after ``/``.

`Traced.make_output`, `Traced.make_input` and `Traced.do` make a new definition from this
one at variables given by name, through `Traced._transformed`, which rewrites the
subclass's form (`pylea.ir.transform` for a DPP).  The new definition has the names of
the definition traced from a function behind it, so that transformations compose, and
`Traced._moved` locates a variable of that definition in the new one's form.

The definition being traced is kept per thread and per asyncio task, and
`active_definition` returns it.  A definition traced while another one is, such as a helper
made inside a definition, suspends the outer one until it is complete.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from collections.abc import Mapping
from inspect import Parameter
from typing import (Any, Callable, ClassVar, Literal, NamedTuple, Self, get_args,
                    get_origin)
import contextvars
import inspect
import sys

from pylea.syntax import names as _names
from pylea.syntax.variable import DataType, Variable, reads_as


if sys.version_info >= (3, 14):
    import annotationlib as _annotationlib

    def _signature_and_annotations(function) -> tuple[inspect.Signature, dict]:
        """The signature of `function` and its annotations, without evaluating a name that
        is not defined: such an annotation comes back as a `ForwardRef`."""
        form = _annotationlib.Format.FORWARDREF
        return (inspect.signature(function, annotation_format=form),
                _annotationlib.get_annotations(function, format=form))

    def _annotation_text(annotation) -> str | None:
        """The source text of an annotation left unevaluated, or `None` for a value."""
        if isinstance(annotation, str):
            return annotation
        if isinstance(annotation, _annotationlib.ForwardRef):
            return annotation.__forward_arg__
        return None
else:
    def _signature_and_annotations(function) -> tuple[inspect.Signature, dict]:
        """The signature of `function` and its annotations, those written under
        ``from __future__ import annotations`` left as strings."""
        return inspect.signature(function), inspect.get_annotations(function)

    def _annotation_text(annotation) -> str | None:
        """The source text of an annotation left unevaluated, or `None` for a value."""
        return annotation if isinstance(annotation, str) else None


class _Unresolved:
    """An annotation that names something not visible where it is evaluated."""

    def __init__(self, text: str, error: Exception) -> None:
        self.text = text
        self.error = error


def _resolved(annotation, function, scope) -> object:
    """`annotation` evaluated, or an `_Unresolved` where it names something not visible.

    An annotation left as text is evaluated in the globals of `function` and the local
    variables `scope` of the place the decorator was applied, which is where a type
    defined inside a function, under ``from __future__ import annotations``, is visible.
    """
    text = _annotation_text(annotation)
    if text is None:
        return annotation
    try:
        return eval(text, function.__globals__, scope)
    except Exception as exc:                    # noqa: BLE001, reported to the caller
        return _Unresolved(text, exc)


def _written(annotation) -> str:
    """`annotation` as it would be written in the source, for a message.

        >>> from pylea import Bool
        >>> _written(int), _written(tuple[Bool, Bool]), _written(list[Bool])
        ('int', 'tuple[Bool, Bool]', 'list[Bool]')
    """
    origin = get_origin(annotation)
    if origin is not None and get_args(annotation):
        return (f"{_written(origin)}["
                f"{', '.join(_written(a) for a in get_args(annotation))}]")
    if annotation is Ellipsis:
        return "..."
    return getattr(annotation, "__name__", None) or repr(annotation)


def _described(types) -> str:
    """`types` in words, for a message: one type by name, several as a tuple."""
    if len(types) == 2 and types[1] is Ellipsis:
        return f"any number of {types[0].__name__}"
    if not types:
        return "nothing"
    if len(types) == 1:
        return types[0].__name__
    return "(" + ", ".join(t.__name__ for t in types) + ")"


# How a message describes a parameter that cannot be an input.
_KINDS = {Parameter.VAR_POSITIONAL: "variable-length",
          Parameter.KEYWORD_ONLY: "keyword-only",
          Parameter.VAR_KEYWORD: "a collection of keyword arguments"}
_STARS = {Parameter.VAR_POSITIONAL: "*", Parameter.VAR_KEYWORD: "**"}


# The definition being traced in the current thread or task.  A `ContextVar` keeps
# definitions in separate threads, and in separate asyncio tasks, apart, and `reset`
# restores the outer definition exactly for nested ones.  The class-level caches of types
# and primitives may build an equal object twice when filled from several threads at once,
# which is harmless.
_ACTIVE: contextvars.ContextVar[Traced | None] = contextvars.ContextVar(
    "pylea_active_definition", default=None)


def active_definition() -> Traced | None:
    """The definition being traced in the current thread or task, or `None`.

        >>> from pylea import DPP, Bool, flip
        >>> active_definition() is None
        True
        >>> @DPP
        ... def inside() -> Bool:
        ...     assert active_definition() is not None
        ...     return flip(0.5)
    """
    return _ACTIVE.get()


class Traced(ABC):
    """A definition made by running a Python function once, with its name, its parameters
    and its input and output variables.

    `_trace` makes one from a function.  A definition made otherwise, from steps already
    recorded, is given its interface by `_declare` and then `_complete`, its variables
    being made between the two.
    """

    # How a message names the types `_accepts` accepts.
    _accepted_types: ClassVar[str]

    @classmethod
    @abstractmethod
    def _accepts(cls, t: object) -> bool:
        """Whether `t` is a type that an input or an output of such a definition may have."""

    @abstractmethod
    def _begin_tracing(self, input_types: tuple[DataType, ...]) -> tuple[Variable, ...]:
        """The input variables, one of each of `input_types`, made before the function
        runs."""

    @abstractmethod
    def _end_tracing(self) -> None:
        """Nothing, having completed the record of the steps once the function has returned
        and the output variables are set."""

    @abstractmethod
    def _made_by_a_step(self, x: Variable) -> bool:
        """Whether `x`, a variable of this definition, is one a step returned or an input,
        rather than one assembled from other variables without a step of its own, as
        `pylea.syntax.tuple.Tuple.of` assembles one, or as one bit of a wider variable is."""

    @abstractmethod
    def _input_wires(self) -> set[int]:
        """The wires of the inputs of this definition's main body, in its program."""

    @abstractmethod
    def _moved(self, found: _Located) -> _Located:
        """`found`, located in the program of the definition this one was transformed from,
        located in this definition's program."""

    @abstractmethod
    def _transformed(self, kind: Literal["expose", "open", "fix"], found: list[_Located],
                     names: tuple[str, ...],
                     values: list[tuple[int, ...]] | None = None) -> Self:
        """This definition rewritten by `kind`, one of ``"expose"``, ``"open"`` and
        ``"fix"`` (`pylea.ir.transform`), at the variables `found` that `names` name, with
        `values` the bits of the value of each for ``"fix"``."""

    @abstractmethod
    def _call_producing(self, x: Variable) -> tuple[int, Traced] | None:
        """The position of the step of this definition that calls another definition and
        computes `x`, and the definition it calls; `None` where `x` is an input or an
        operation of the language computes it, whatever computes the operation."""

    def _trace(self, function: Callable[..., Any], name: str | None,
               scope: Mapping[str, Any]) -> None:
        """Nothing, having made this definition, called `name`, by running `function`.

        `name` defaults to the name of `function`.  `scope` holds the local variables of
        the place the definition is made, in which an annotation written as text is looked
        up besides the module of `function`.  The definition is the active one while
        `function` runs; the one active before is active again afterwards, also where
        tracing raises.

        Raises `ValueError` where neither form of declaring the input types is used or the
        `types` form is malformed; `TypeError` where an annotation cannot be looked up or
        is not a type `_accepts` accepts, where a parameter is keyword-only or
        variable-length in the annotated form, and where the function returns something
        other than variables or variables that disagree with its return annotation;
        `ValueError` where it returns a variable of another definition.
        """
        self._declare(function.__name__ if name is None else name)
        token = _ACTIVE.set(self)
        try:
            sig, annotations = _signature_and_annotations(function)
            params = sig.parameters
            if "types" in params:
                input_types, unpacked = self._types_form(params)
            else:
                input_types = self._annotated_form(params, annotations, function, scope)
                unpacked = True
            returned = _resolved(annotations.get("return", Parameter.empty), function,
                                 scope)
            self.__parameter_names = () if "types" in params else tuple(params)
            # Set before the function runs: a call of this definition inside its own body
            # reads its input types before the call is refused.
            inputs = self.__input_variables = self._begin_tracing(input_types)
            result, values = _names.call_reading(function, inputs if unpacked else (inputs,))
            self.__names = {} if values is None else _names.table(values, self._owns)
            outputs = self._outputs_of(result)
            self._check_returned(outputs, returned)
            self.__output_variables = outputs
            self._end_tracing()
        finally:
            _ACTIVE.reset(token)

    def _declare(self, name: str, parameter_names: tuple[str, ...] = ()) -> None:
        """Nothing, having given this definition `name` and `parameter_names`, and no
        variables yet."""
        self.__name = name
        self.__parameter_names = parameter_names
        self.__input_variables: tuple[Variable, ...] = ()
        self.__output_variables: tuple[Variable, ...] | None = None
        # Every name of a variable of this definition, read when its function returned;
        # `None` for a definition not traced from a function.
        self.__names: dict[str, Variable] | None = None
        # For a definition made by a transformation, the one traced from a function whose
        # names it has.
        self.__origin: Traced | None = None

    def _complete(self, inputs: tuple[Variable, ...], outputs: tuple[Variable, ...]) -> None:
        """Nothing, having set the input and output variables; no variable of the definition
        can be made afterwards."""
        self.__input_variables = inputs
        self.__output_variables = outputs

    def _is_complete(self) -> bool:
        """Whether the output variables are set, after which no variable of the definition
        can be made."""
        return self.__output_variables is not None

    def _types_form(self, params) -> tuple[tuple[DataType, ...], bool]:
        """The input types a `types` keyword argument declares, and whether the other
        parameter receives the inputs one by one rather than as a tuple."""
        types_param = params["types"]
        if types_param.kind not in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY):
            raise ValueError(f"{self.__name}: 'types' must be a keyword argument whose "
                             "default is the tuple of input types")
        types = types_param.default
        if types is Parameter.empty:
            raise ValueError(f"{self.__name}: no default value provided for argument "
                             "'types', which must be the tuple of input types")
        if not isinstance(types, tuple):
            raise ValueError(f"{self.__name}: the default value of 'types' must be a "
                             f"tuple of input types; got {types!r}")
        others = [p for p in params.values() if p.name != "types"]
        if len(others) != 1 or others[0].kind not in (Parameter.POSITIONAL_OR_KEYWORD,
                                                      Parameter.VAR_POSITIONAL):
            raise ValueError(
                f"{self.__name}: with 'types', the function takes one other parameter, "
                "either plain, receiving the inputs as a tuple, or variable-length, "
                "receiving them one by one; got "
                f"{', '.join(repr(str(p)) for p in others) or 'none'}")
        for i, t in enumerate(types):
            if not self._accepts(t):
                raise TypeError(f"{self.__name}: input type {i + 1} in 'types' is "
                                f"{_written(t)}, which is not {self._accepted_types}")
        return types, others[0].kind is Parameter.VAR_POSITIONAL

    def _annotated_form(self, params, annotations: dict, function,
                        scope) -> tuple[DataType, ...]:
        """The input types the annotations of `params` declare, one per parameter."""
        types: list[Any] = []
        for name, param in params.items():
            if param.kind in (Parameter.VAR_POSITIONAL, Parameter.KEYWORD_ONLY,
                              Parameter.VAR_KEYWORD):
                raise TypeError(
                    f"{self.__name}: parameter "
                    f"{_STARS.get(param.kind, '') + name!r} is "
                    f"{_KINDS[param.kind]}, but each input of a {type(self).__name__} is "
                    "one plain parameter; a number of inputs fixed at definition time is "
                    "declared with a 'types' keyword argument")
            if name not in annotations:
                raise ValueError(
                    f"{self.__name}: parameter {name!r} has no type annotation.  "
                    "Annotate every parameter with a variable type, such as 'x: Bool', or "
                    "declare the input types with a 'types' keyword argument.")
            t = _resolved(annotations[name], function, scope)
            if isinstance(t, _Unresolved):
                raise TypeError(
                    f"{self.__name}: the annotation {t.text!r} of parameter {name!r} "
                    f"cannot be looked up ({t.error}).  An annotation written as text is "
                    "looked up in the module and where the decorator is applied; define "
                    "the type there, or declare the input types with a 'types' keyword "
                    "argument.")
            if not self._accepts(t):
                hint = ("; a parameter stands for one variable, and a number of inputs "
                        "fixed at definition time is declared with a 'types' keyword "
                        "argument" if get_origin(t) is not None else "")
                raise TypeError(f"{self.__name}: parameter {name!r} is annotated "
                                f"{_written(t)}, which is not "
                                f"{self._accepted_types}{hint}")
            types.append(t)
        return tuple(types)

    def _owns(self, x) -> bool:
        """Whether `x` is a variable of this definition."""
        return self._accepts(type(x)) and x.to_be_used_within() is self

    def _outputs_of(self, result) -> tuple[Variable, ...]:
        """The output variables of `result`, what the function returned: a tuple of
        variables, one variable, or `None` for none.

        Raises `TypeError` for anything else, and `ValueError` for a variable of another
        definition, such as one enclosing this one.
        """
        kind = type(self).__name__
        if isinstance(result, tuple):
            for i, x in enumerate(result):
                if not self._accepts(type(x)):
                    raise TypeError(
                        f"{self.__name} returned a {type(x).__name__} at position "
                        f"{i + 1}; a {kind} returns variables, one variable or None.")
            outputs: tuple[Variable, ...] = result
        elif self._accepts(type(result)):
            outputs = (result,)
        elif result is None:
            outputs = ()
        else:
            raise TypeError(
                f"{self.__name} returned a {type(result).__name__}; a {kind} returns a "
                "tuple of variables, one variable or None.")
        for i, x in enumerate(outputs):
            owner = x.to_be_used_within()
            if owner is not self:
                raise ValueError(
                    f"Output variable at position {i} belongs to {type(owner).__name__} "
                    f"'{owner.name()}', not '{self.__name}'. "
                    f"Returning variables from an enclosing {kind} is not allowed."
                )
        return outputs

    @classmethod
    def _declared_outputs(cls, annotation) -> tuple | None:
        """The output types a return annotation declares, or `None` for a form that names
        no types `_accepts` accepts, which is not checked.

        ``tuple[T, ...]`` gives ``(T, Ellipsis)``, any number of outputs of type `T`.

            >>> from pylea import DPP, Bool
            >>> DPP._declared_outputs(Bool), DPP._declared_outputs(None)
            ((<class 'pylea.syntax.dpp.Bool'>,), ())
            >>> DPP._declared_outputs(tuple[()]), DPP._declared_outputs(tuple[Bool, ...])
            ((), (<class 'pylea.syntax.dpp.Bool'>, Ellipsis))
            >>> DPP._declared_outputs(int) is None, DPP._declared_outputs(tuple) is None
            (True, True)
        """
        if annotation is None or annotation is type(None):
            return ()
        if cls._accepts(annotation):
            return (annotation,)
        if get_origin(annotation) is tuple:
            args = get_args(annotation)
            if len(args) == 2 and args[1] is Ellipsis:
                return (args[0], Ellipsis) if cls._accepts(args[0]) else None
            if all(cls._accepts(t) for t in args):
                return args
        return None

    def _check_returned(self, outputs: tuple[Variable, ...], annotation) -> None:
        """Nothing, where `outputs` agree with the return annotation `annotation` or it
        names no types `_accepts` accepts; `TypeError` otherwise."""
        declared = self._declared_outputs(annotation)
        if declared is None:
            return
        found = tuple(type(x) for x in outputs)
        if len(declared) == 2 and declared[1] is Ellipsis:
            agrees = all(reads_as(t, declared[0]) for t in found)
        else:
            agrees = (len(found) == len(declared)
                      and all(reads_as(t, d) for t, d in zip(found, declared)))
        if not agrees:
            raise TypeError(f"{self.__name} returns {_described(found)}, but its return "
                            f"annotation says {_described(declared)}")

    def name(self) -> str:
        """The name of this definition: that of the decorated function, unless another was
        given.

        Diagrams, listings and messages call the definition by it.

            >>> from pylea import DPP, Bool, flip
            >>> @DPP
            ... def test(has_it: Bool) -> tuple[Bool, Bool]:
            ...     return has_it & flip(0.99), ~has_it & flip(0.05)
            >>> test.name(), test.parameter_names()
            ('test', ('has_it',))
            >>> [t.__name__ for t in test.input_types()], [t.__name__ for t in test.output_types()]
            (['Bool'], ['Bool', 'Bool'])
            >>> len(test.input_variables()), len(test.output_variables())
            (1, 2)
        """
        return self.__name

    def parameter_names(self) -> tuple[str, ...]:
        """The name of each input, in order; `()` for a definition declaring its inputs
        through the `types` argument."""
        return self.__parameter_names

    def input_variables(self) -> tuple[Variable, ...]:
        """The variables the definition was traced with, one per input.

        They belong to this definition, so they can be used in no other one.
        """
        return self.__input_variables

    def output_variables(self) -> tuple[Variable, ...]:
        """The variables the definition returned, one per output, in order.

        They belong to this definition, so they can be used in no other one.  Raises
        `ValueError` while the function is still running, before it has returned them.
        """
        if self.__output_variables is None:
            raise ValueError(f"{self.__name} has no output variables yet: they are known "
                             "once its function has returned")
        return self.__output_variables

    def input_types(self) -> tuple[DataType, ...]:
        """The type of each input, in order."""
        return tuple(type(x) for x in self.input_variables())

    def output_types(self) -> tuple[DataType, ...]:
        """The type of each output, in order."""
        return tuple(type(x) for x in self.output_variables())

    def names(self, inside: str | None = None) -> dict[str, DataType]:
        """Every name of a variable of this definition, with the type of the variable; or,
        given the name `inside` of a variable a call computes, every name inside that call.

        The names are those `pylea.syntax.names` describes, in the order of the
        identifiers of the function and of the elements within each.  The names inside a
        call are listed only when asked for, one call at a time, since a definition calling
        others that call others again has a number of such names growing exponentially
        with the depth of the calls:

            >>> from pylea import DPP, Bool, flip
            >>> @DPP
            ... def pump() -> Bool:
            ...     motor = flip(0.01)
            ...     seal = flip(0.002)
            ...     return motor | seal
            >>> @DPP
            ... def cooling() -> Bool:
            ...     pumps = [pump(), pump()]
            ...     return pumps[0] & pumps[1]
            >>> list(cooling.names())
            ['pumps[0]', 'pumps[1]']
            >>> list(cooling.names("pumps[1]"))
            ['pumps[1]/motor', 'pumps[1]/seal']

        A definition made by `make_output`, `make_input` or `do` has the names of the one it
        was made from.  Raises `ValueError` where `inside` names no variable, or one that no
        call of another definition computes, such as one an operation of the language
        computes: a call of `pylea.syntax.dpp.at_least`, or ``x == y``, has no names
        inside.  Raises `ValueError` for a definition made from a program rather than
        traced from a function, such as the result of `pylea.syntax.dpp.DPP.simplified`,
        whose variables have no names.
        """
        if inside is None:
            return {name: type(x) for name, x in self._named_variables().items()}
        found = self._locate(inside)
        call = found.definition._call_producing(found.variable)
        prefix = "/".join(_names.parsed(inside))
        if call is None:
            raise ValueError(_not_a_call(prefix, self.__name, f"{prefix}/..."))
        return {f"{prefix}/{name}": type(x)
                for name, x in call[1]._named_variables().items()}

    def make_output(self, *names: str) -> Self:
        """This definition, also returning each variable one of `names` names, after its own
        outputs and in the order given.

        Every call on the way to the variable passes it up, and other calls of the same
        definitions are unchanged.  Discarding the new outputs gives this definition
        again.  The diagnosis of a cooling system that has failed:

            >>> from pylea import DPP, Bool, at_least, flip, observe, prob
            >>> @DPP
            ... def cooling_fails() -> Bool:
            ...     power = flip(0.001)
            ...     pump_a = power | flip(0.01)
            ...     pump_b = power | flip(0.01)
            ...     sensors = [flip(0.02) for _ in range(3)]
            ...     return (pump_a & pump_b) | at_least(2, *sensors)
            >>> cooling_fails.make_output("power")
            <DPP cooling_fails() -> tuple[Bool, Bool]>
            >>> @DPP
            ... def power_given_failure() -> Bool:
            ...     fails, power = cooling_fails.make_output("power")()
            ...     observe(fails)
            ...     return power
            >>> round(prob(power_given_failure), 3)
            0.438

        Raises `ValueError` for a name that names no variable, as `names` does, and
        `TypeError` where no name is given.
        """
        return self._transformed("expose", self._targets(names, "make_output"), names)

    def make_input(self, *names: str) -> Self:
        """This definition with each variable one of `names` names replaced by a new input,
        after its own inputs and in the order given.

        Every read of the variable reads the new input instead, which every call on the way
        to the variable passes down, and other calls of the same definitions are
        unchanged.  Where the variable is defined by a coin flip, or by anything else that
        reads no other variable, this definition is the new one with the input drawn as
        the variable was: its semantics is the new one's averaged over the variable's
        values.  So are its probabilities where no observation reads the variable, a query
        dividing by the probability that the observations hold, which then depends on the
        value:

            >>> from pylea import DPP, Bool, at_least, flip, prob
            >>> @DPP
            ... def cooling_fails() -> Bool:
            ...     power = flip(0.001)
            ...     pump_a = power | flip(0.01)
            ...     pump_b = power | flip(0.01)
            ...     sensors = [flip(0.02) for _ in range(3)]
            ...     return (pump_a & pump_b) | at_least(2, *sensors)
            >>> opened = cooling_fails.make_input("power")
            >>> opened
            <DPP cooling_fails(power: Bool) -> Bool>
            >>> averaged = 0.001 * prob(opened, True) + 0.999 * prob(opened, False)
            >>> round(averaged, 9) == round(prob(cooling_fails), 9)
            True

        Where the variable reads other variables, the new definition no longer depends on
        them through it, which is the intervention of `do`.  An observation of the variable
        reads the new input, and so constrains it.  Raises `ValueError` for a name that
        names no variable, for an input of this definition, and where two names name the
        same variable; `TypeError` where no name is given.
        """
        return self._transformed("open", self._targets(names, "make_input", settable=True),
                                 names)

    def do(self, settings: dict[str, object] | None = None, /, **more: object) -> Self:
        """This definition with each variable named in `settings` or `more` set to the value
        given for it: the intervention ``do(x = v)`` of causal inference [1].

        It is `make_input` with the new inputs fixed to the values.  Setting a variable
        differs from conditioning on it where it shares a cause with the outputs: pump A of
        a cooling system out for maintenance says nothing about the power supply both
        pumps depend on, where a failure of pump A observed makes a failure of the power
        supply more probable.

            >>> from pylea import DPP, Bool, at_least, flip, observe, prob
            >>> @DPP
            ... def cooling_fails() -> Bool:
            ...     power = flip(0.001)
            ...     pump_a = power | flip(0.01)
            ...     pump_b = power | flip(0.01)
            ...     sensors = [flip(0.02) for _ in range(3)]
            ...     return (pump_a & pump_b) | at_least(2, *sensors)
            >>> round(prob(cooling_fails.do(pump_a=True)), 6)
            0.012161
            >>> @DPP
            ... def given_pump_a_failed() -> Bool:
            ...     fails, pump_a = cooling_fails.make_output("pump_a")()
            ...     observe(pump_a)
            ...     return fails
            >>> round(prob(given_pump_a_failed), 6)
            0.101147

        A name that is not an identifier, such as one through a call, is given as a key of
        `settings`: ``f.do({"plant/pump_a": True})``.  Each value is checked as a constant
        of the variable's type is, raising `ValueError` for a value the type does not hold
        and `TypeError` for a variable or a value of the wrong kind.  Raises `ValueError`
        for a name that names no variable, for an input of this definition, and where two
        names name the same variable; `TypeError` where no setting is given.

        [1] J. Pearl.  *Causality: Models, Reasoning, and Inference*, 2nd edition.
        Cambridge University Press, 2009.
        """
        given = dict(settings or {})
        both = sorted(set(given) & set(more))
        if both:
            raise TypeError(f"do: {', '.join(map(repr, both))} given both in the dict and "
                            "as a keyword")
        given.update(more)
        names = tuple(given)
        found = self._targets(names, "do", settable=True)
        values = []
        for name, f in zip(names, found):
            value, t = given[name], type(f.variable)
            if isinstance(value, Variable):
                raise TypeError(f"do: {name!r} is set to a variable; give a value of type "
                                f"{t.__name__}")
            try:
                bits = t.encoding()(value).to_bits()
            except (TypeError, ValueError) as exc:
                raise type(exc)(f"do: {name!r}: {exc}") from None
            values.append(tuple(int(b) for b in bits))
        return self._transformed("fix", found, names, values)

    def _targets(self, names: tuple, what: str, *, settable: bool = False) -> list[_Located]:
        """The variable each of `names` names, for the transformation `what`.

        With `settable`, an input of this definition, a variable assembled from others
        without a step of its own, and two names whose variables share bits are refused:
        none can be replaced by a new input or a value without replacing others too.
        """
        if not names:
            raise TypeError(f"{what} needs at least one name of a variable")
        for name in names:
            if not isinstance(name, str):
                raise TypeError(f"{what}: a name is a str; got {name!r}")
        found = [self._locate(name) for name in names]
        if settable:
            inputs = self._input_wires()
            for name, f in zip(names, found):
                if not f.path and set(f.wires) <= inputs:
                    raise ValueError(f"{what}: {name!r} is an input of {self.__name}; give "
                                     f"its value as an argument, as in prob({self.__name}, "
                                     "...)")
                if not f.definition._made_by_a_step(f.variable):
                    raise ValueError(
                        f"{what}: {name!r} is assembled from other variables without a "
                        "step of its own, as Tuple.of assembles one, so it cannot be set "
                        "or replaced apart from them; name the variables it is made of")
            for i in range(len(names)):
                for j in range(i):
                    if (found[i].path == found[j].path
                            and set(found[i].wires) & set(found[j].wires)):
                        raise ValueError(f"{what}: {names[j]!r} and {names[i]!r} name the "
                                         "same variable, or variables sharing bits")
        return found

    def _origin(self) -> Traced | None:
        """The definition traced from a function whose names this one has, for one made by
        a transformation; `None` otherwise."""
        return self.__origin

    def _carry_names_of(self, definition: Traced) -> None:
        """Nothing, having given this definition, made from `definition` by a
        transformation, the names of the definition traced from a function behind it."""
        self.__origin = (definition if definition.__origin is None
                         else definition.__origin)

    def _named_variables(self) -> dict[str, Variable]:
        """Every name of a variable of this definition, not through calls, with the
        variable; `ValueError` for a definition made from a program rather than traced
        from a function or transformed from one."""
        if self.__origin is not None:
            return self.__origin._named_variables()
        if self.__names is None:
            raise ValueError(f"{self.__name} was made from a program rather than traced "
                             "from a function, so its variables have no names")
        return self.__names

    def _locate(self, name: str) -> _Located:
        """The variable `name` names, and where it is in this definition's program.

        Raises `ValueError` where `name` is not a name, names no variable, or enters a call
        through a variable that no call of another definition computes, and for a
        definition on the way made from a program rather than traced from a function.
        """
        return self._located(_names.parsed(name), 0, self.__name)

    def _located(self, segments: tuple[str, ...], i: int, top: str) -> _Located:
        """The variable ``segments[i:]`` names in this definition, reached from `top` by
        ``segments[:i]``, and where it is in this definition's program."""
        if self.__origin is not None:
            return self._moved(self.__origin._located(segments, i, top))
        known = self._named_variables()
        segment = segments[i]
        x = known.get(segment)
        if x is None:
            where = (self.__name if i == 0 else f"{self.__name}, called as "
                     f"{'/'.join(segments[:i])!r} in {top}")
            raise _names.unknown(segment, where, known)
        if i == len(segments) - 1:
            return _Located(self, x, (), tuple(b.wire for b in x.bits()))
        call = self._call_producing(x)
        if call is None:
            raise ValueError(_not_a_call("/".join(segments[:i + 1]), top,
                                         "/".join(segments)))
        position, callee = call
        inner = callee._located(segments, i + 1, top)
        return inner._replace(path=(position,) + inner.path)


def _not_a_call(prefix: str, where: str, name: str) -> str:
    """The message for a name `name` entering `prefix` in `where`, which no call of another
    definition computes."""
    return (f"{prefix!r} in {where} is not computed by a call of another definition, so "
            f"{name!r} names nothing inside one; an input, or a variable an operation of "
            "the language computes, such as &, == or at_least, has no names inside")


class _Located(NamedTuple):
    """The variable a name names, in the definition traced from a function that has it, and
    where it is in the program of the definition the name was looked up in: the position
    of the call in each body on the way from the main one, and the variable's wires in
    the body that reaches."""

    definition: Traced
    variable: Variable
    path: tuple[int, ...]
    wires: tuple[int, ...]
