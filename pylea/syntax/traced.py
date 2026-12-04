"""The base class of definitions made by running a Python function once.

Tracing a definition runs its function once, over one variable per input, and records each
step the function takes.  `Traced` holds what every kind of definition shares: reading the
input types from the signature of the function, making the definition the active one while
the function runs, recording each step into the body of the definition, reading the names
of its variables when it returns (`pylea.syntax.names`), and checking what it returns
against its return annotation.

A step is a call of a primitive, such as a gate or a coin flip, or of another definition.
`Traced._record` records it: a primitive as itself, another definition as a slot of the
definition's table of callees, whose body the program of the definition later takes in.
What is recorded into depends on the subclass: `pylea.syntax.dpp.DPP` gives a
`pylea.ir.body.BodyBuilder` through `Traced._builder`, and says through `Traced._accepts`
which types its variables may have.  Once the function has returned, the record is kept as
a `_Recording`: the body, the definitions called, and what a diagram or a name needs and
the semantics does not, such as the name each call was made through.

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
from typing import (Any, Callable, ClassVar, ForwardRef, Literal, NamedTuple, Self,
                    get_args, get_origin)
import contextvars
import inspect
import sys
import weakref

from pylea.ir.prim import Prim as _Prim, Tag as _Tag
from pylea.ir.transform import Target as _Target
from pylea.syntax import names as _names
from pylea.syntax.listing import VariableNames, assignment_text
from pylea.syntax.variable import Continuous, DataType, Variable, as_variable, reads_as


if sys.version_info >= (3, 14):
    import annotationlib as _annotationlib

    def _signature_and_annotations(function) -> tuple[inspect.Signature, dict]:
        """The signature of `function` and its annotations, without evaluating a name that
        is not defined: such an annotation comes back as a `ForwardRef`."""
        form = _annotationlib.Format.FORWARDREF
        return (inspect.signature(function, annotation_format=form),
                _annotationlib.get_annotations(function, format=form))

    def _class_annotations(cls: type) -> dict:
        """The annotations of `cls`, a name that is not defined left unevaluated."""
        return _annotationlib.get_annotations(cls, format=_annotationlib.Format.FORWARDREF)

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

    def _class_annotations(cls: type) -> dict:
        """The annotations of `cls`, those written under ``from __future__ import
        annotations`` left as strings."""
        return inspect.get_annotations(cls)

    def _annotation_text(annotation) -> str | None:
        """The source text of an annotation left unevaluated, or `None` for a value.  A
        `typing.NamedTuple` keeps such an annotation of a field as a `typing.ForwardRef`."""
        if isinstance(annotation, str):
            return annotation
        if isinstance(annotation, ForwardRef):
            return annotation.__forward_arg__
        return None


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
    return _resolved_in(annotation, function.__globals__, scope)


def _resolved_in(annotation, globals_: dict, scope) -> object:
    """`annotation` evaluated in `globals_` and `scope`, or an `_Unresolved` where it names
    something not visible there."""
    text = _annotation_text(annotation)
    if text is None:
        return annotation
    try:
        return eval(text, globals_, scope)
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


class UnconvertibleCallee(TypeError):
    """Raised for a callee that is neither a definition nor carries `prim` or `source`."""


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


def _value_key(t, value) -> object:
    """What tells `value`, given for an input of type `t`, from other values: the bit
    pattern it encodes to for a discrete type, the number or the point for a continuous
    one.  Raises `TypeError` or `ValueError` for a value the type does not hold."""
    if isinstance(t, type) and issubclass(t, Continuous):
        if isinstance(value, dict):
            return tuple(sorted((repr(k), float(v)) for k, v in value.items()))
        if isinstance(value, (list, tuple)):
            return tuple(float(v) for v in value)
        return float(value)
    return t.encoding()(value).to_bits()


def _within_ranges(f, args: tuple, shown: str) -> None:
    """Nothing, or `ValueError` where a real argument's range does not lie within the range
    of the input of `f` it is given for, which may be narrower than its type's, as for an
    input `Traced.make_input` made of a variable."""
    for i, (arg, x) in enumerate(zip(args, f.input_variables())):
        bounds = getattr(x, "range", None)
        given = getattr(arg, "range", None)
        if bounds is not None and given is not None and not (
                bounds[0] <= given[0] <= given[1] <= bounds[1]):
            raise ValueError(f"{shown}: argument {i + 1} must lie within "
                             f"[{bounds[0]}, {bounds[1]}], the range of the input; got "
                             f"[{given[0]}, {given[1]}]")


def _accepted(value, t, what: str):
    """`value` where a variable of type `t` is expected: by `as_variable` for a discrete
    type, by the type itself for a continuous one."""
    if isinstance(t, type) and issubclass(t, Continuous):
        return t._accepted(value, what)
    return as_variable(value, t, what)


def _is_continuous(t) -> bool:
    """Whether `t` is a continuous type."""
    return isinstance(t, type) and issubclass(t, Continuous)


def _shown(f) -> str:
    """What a message calls `f`: what it is written as, where that differs from its name."""
    return getattr(f, "label", None) or f.name()


class _Recording(NamedTuple):
    """The steps of one definition as tracing recorded them, kept once it is complete.

    `root` is the body of the definition's own steps, in which a call of another
    definition names a slot: `callees` holds the definition called through each slot and
    `slot_names` the name it was called by.  The rest is no part of the semantics:
    `op_names` holds, by position, the name of each step calling a table, another
    definition or a constant; `op_groups` the positions of the steps one call recorded,
    where it recorded several; `wire_groups` the wires of each variable of several bits;
    `program_calls` the positions of the steps calling another definition, as opposed to
    an operation of the language computed by a circuit of its own; `made` the wires of
    each input and of each variable a step returned; and `records` each record that
    entered or left the body, as an input, an argument or result of a call or a value
    returned, with its name and the wires of each of its fields.
    """

    root: Any
    callees: tuple[Traced, ...]
    slot_names: Mapping[int, str]
    op_names: Mapping[int, str]
    op_groups: tuple[tuple[int, ...], ...]
    wire_groups: tuple[tuple[int, ...], ...]
    program_calls: frozenset[int]
    made: frozenset[tuple[int, ...]]
    records: tuple[tuple[str, tuple[tuple[int, ...], ...]], ...] = ()


class _Recorder:
    """What recording the steps of a definition needs while its function runs, from which
    `_Recording` is made once it has returned."""

    __slots__ = ("builder", "slot_bodies", "callee_index", "slot_names", "op_names",
                 "op_groups", "groups", "program_calls", "made", "input_wires", "records")

    def __init__(self, builder, slot_bodies: list) -> None:
        self.builder = builder
        # The root body of each callee, by slot, which is all the builder reads of it.
        self.slot_bodies = slot_bodies
        # Keyed on the callee object, never on `id(g)`.  A definition built inside a helper
        # becomes unreachable as soon as the call returns and its address may then be
        # reused, at which point an id-keyed entry would answer for an unrelated callee.  A
        # dict keyed by the object holds a reference, so the address cannot be recycled.
        self.callee_index: dict[Traced, int] = {}
        self.slot_names: dict[int, str] = {}
        self.op_names: dict[int, str] = {}
        self.op_groups: list[tuple[int, ...]] = []
        self.groups: list[tuple[int, ...]] = []
        self.program_calls: set[int] = set()
        self.made: set[tuple[int, ...]] = set()
        self.input_wires: tuple[int, ...] = ()
        self.records: list[tuple[str, tuple[tuple[int, ...], ...]]] = []


class _Assembly(NamedTuple):
    """A definition's program and what a diagram labels it with, each table keyed by body
    index.

    `body_names` names a called body, `op_names` the ops of a body by position,
    `op_groups` the ops one call recorded where it recorded several, `wire_groups` the
    wires of each variable of more than one bit, and `record_groups` the records that
    entered or left a body, as `_Recording.records` holds them.
    """

    program: Any
    body_names: dict[int, str]
    op_names: dict[int, dict[int, str]]
    op_groups: dict[int, tuple[tuple[int, ...], ...]]
    wire_groups: dict[int, tuple[tuple[int, ...], ...]]
    record_groups: dict[int, tuple[tuple[str, tuple[tuple[int, ...], ...]], ...]]


def _carried_table(table: dict, remap: dict[int, int]) -> dict:
    """`table`, keyed by body index, moved onto the indices `remap` gives.

    `remap` runs callees before callers, so where several bodies merged into one the entry
    of the first of them survives.
    """
    moved: dict = {}
    for old, new in remap.items():
        if old in table:
            moved.setdefault(new, table[old])
    return moved


def _interface_labels(names, variables) -> dict[int, str]:
    """A label for each position of `variables`, taken from the matching name in `names`.

    Keyed by position among the variables, a variable of several bits being one position.
    A position whose name is missing or empty is left out.
    """
    return {i: name for i, (name, _) in enumerate(zip(names, variables)) if name}


# The fields of each record class met, with their types, once looked up.
_RECORDS: weakref.WeakKeyDictionary[type, tuple[tuple[str, Any], ...]] = (
    weakref.WeakKeyDictionary())


def _is_record_class(t) -> bool:
    """Whether `t` is a `typing.NamedTuple` class, the form of a record class."""
    return isinstance(t, type) and issubclass(t, tuple) and hasattr(t, "_fields")


def _record_fields(t, scope=None) -> tuple[tuple[str, Any], ...] | None:
    """The fields of the record class `t`, each with its type, or `None` where `t` is not a
    record class.

    A record class is a `typing.NamedTuple` class; a parameter or a return annotation
    naming one stands for one input or output per field, in the order of the fields.  A
    field's annotation left as text is looked up in the module of `t` and in `scope`, the
    local variables of the place a definition using `t` is made, as the annotation of a
    parameter is; the result is kept per class.  Raises `TypeError` for an annotation that
    cannot be looked up.
    """
    if not _is_record_class(t):
        return None
    fields = _RECORDS.get(t)
    if fields is None:
        module = sys.modules.get(t.__module__)
        globals_ = vars(module) if module is not None else {}
        annotations = _class_annotations(t)
        found = []
        for field in getattr(t, "_fields"):
            resolved = _resolved_in(annotations.get(field), globals_, scope)
            if isinstance(resolved, _Unresolved):
                raise TypeError(
                    f"the annotation {resolved.text!r} of field {field!r} of the record "
                    f"{t.__name__} cannot be looked up ({resolved.error}); define the "
                    "type in the module of the record or where the definition is made")
            found.append((field, resolved))
        fields = _RECORDS[t] = tuple(found)
        for _, field_type in fields:
            _record_fields(field_type, scope)
    return fields


def _records_in(value, scope) -> None:
    """Nothing, having looked up the fields of every record class among `value`, a value a
    function returned, and the tuples and records it holds, in `scope`."""
    if _is_record_class(type(value)):
        _record_fields(type(value), scope)
    if isinstance(value, tuple):
        for x in value:
            _records_in(x, scope)


def _flat_types(shape) -> tuple:
    """The types of the inputs or outputs `shape` stands for: `shape` itself, or the fields
    of a record class, in order, records within it flattened in turn."""
    fields = _record_fields(shape)
    if fields is None:
        return (shape,)
    return tuple(t for _, t in fields for t in _flat_types(t))


def _flat_names(name: str, shape) -> tuple[str, ...]:
    """The name of each input or output `shape` stands for, under the parameter `name`:
    ``name.field`` for a field of a record."""
    fields = _record_fields(shape)
    if fields is None:
        return (name,)
    return tuple(n for field, t in fields for n in _flat_names(f"{name}.{field}", t))


def _flat_values(value, shape, what: str) -> tuple:
    """The values of the inputs `value`, given where `shape` is expected, stands for: the
    fields of an instance of a record class, in order; `value` itself otherwise.  Raises
    `TypeError`, starting with `what`, for a value of a record parameter that is not an
    instance of the record class."""
    fields = _record_fields(shape)
    if fields is None:
        return (value,)
    if not isinstance(value, shape):
        raise TypeError(f"{what} must be a {shape.__name__}, the record of its fields; "
                        f"got {type(value).__name__}")
    return tuple(v for (field, t), x in zip(fields, value)
                 for v in _flat_values(x, t, f"{what}, field {field!r}"))


def _shaped(values, shape):
    """The value `shape` stands for, made of the next values of the iterator `values`."""
    fields = _record_fields(shape)
    if fields is None:
        return next(values)
    return shape(*(_shaped(values, t) for _, t in fields))


def _record_spans(names, shapes) -> list[tuple[str, int, int]]:
    """Per record of more than one field among `shapes`, parameters or values returned,
    ``(name, first, n)``: its name in `names` where it has one, its class's otherwise; the
    position of its first input or output among those `shapes` stand for; and their
    number."""
    spans, at = [], 0
    for i, shape in enumerate(shapes):
        n = len(_flat_names("", shape))
        if _is_record_class(shape) and n > 1:
            spans.append((names[i] if i < len(names) and names[i] else shape.__name__,
                          at, n))
        at += n
    return spans


def _record_wires(names, shapes, variables) -> list[tuple[str, tuple[tuple[int, ...], ...]]]:
    """Each record among `shapes`, as `_record_spans` finds them, with the wires of each of
    its fields, `variables` holding one variable per input or output."""
    return [(name, tuple(v._wires() for v in variables[first:first + n]))
            for name, first, n in _record_spans(names, shapes)]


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
    def _builder(self, slot_bodies: list) -> Any:
        """An empty builder of the body of this definition's own steps, with the methods
        `fresh`, `emit` and `finish` of `pylea.ir.body.BodyBuilder`, which resolves a call
        of slot `i` against ``slot_bodies[i]``, the root body of the definition called."""

    @abstractmethod
    def _variable(self, t: Any, wires: tuple[int, ...]) -> Any:
        """A variable of type `t` of this definition, held on `wires` of its body: a
        `Variable` for a discrete type, a continuous variable for a continuous one."""

    @abstractmethod
    def _visits(self, g: Traced) -> bool:
        """Whether assembling this definition's program takes in the callee `g` body by
        body, as for a definition of the same kind traced from a function, rather than
        taking in `g`'s whole program."""

    @abstractmethod
    def _interned(self, bodies: list, root: int) -> tuple[Any, dict[int, int]]:
        """The program of `bodies` with root `root`, equal bodies merged and unreachable
        ones dropped, and the map from old body index to new."""

    @abstractmethod
    def _rewritten(self, program, targets: list, kind: Literal["expose", "open", "fix"],
                   constants) -> tuple[Any, Any]:
        """`program` rewritten by `kind` at `targets`, and how it moved its variables, as
        `pylea.ir.transform.rewritten` gives for a DPP."""

    def _check_callee(self, g: Traced) -> None:
        """Nothing, where this definition may call `g`; a subclass raises `TypeError`
        where it may not."""

    def _new_caches(self) -> None:
        """Nothing, having set what a subclass keeps of a new definition; nothing here."""

    def _made_by_a_step(self, x: Variable) -> bool:
        """Whether `x`, a variable of this definition, is one a step returned or an input,
        rather than one assembled from other variables without a step of its own, as
        `pylea.syntax.tuple.Tuple.of` assembles one, or as one bit of a wider variable is."""
        assert self.__recording is not None
        return x._wires() in self.__recording.made

    def _call_producing(self, x: Variable) -> tuple[int, Traced] | None:
        """The position of the step of this definition that calls another definition and
        computes every bit of `x`, and the definition it calls; `None` where no one such
        step computes them all, as for an input or a variable an operation of the language
        computes.  A `pylea.syntax.dpp.Primitive` is an operation even where a circuit of
        its own computes it, as for ``==``, ``+`` and `at_least`."""
        recording = self.__recording
        assert recording is not None
        if self.__producers is None:
            self.__producers = {w: j for j, op in enumerate(recording.root.ops)
                                for w in op.outs}
        steps = {self.__producers.get(w) for w in x._wires()}
        if len(steps) != 1:
            return None
        (j,) = steps
        if j not in recording.program_calls:
            return None
        return j, recording.callees[recording.root.ops[j].callee]

    def _recording(self) -> _Recording:
        """The steps of this definition as recorded, once it is complete."""
        assert self.__recording is not None
        return self.__recording

    def _callees(self) -> tuple[Traced, ...]:
        """The definitions this one calls directly, in the order of their first calls; `()`
        for a definition made from steps already recorded, as a DPP made from a program
        is, whose callees are part of those steps."""
        return self._recording().callees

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
        self.__traced = True
        token = _ACTIVE.set(self)
        try:
            sig, annotations = _signature_and_annotations(function)
            params = sig.parameters
            for annotation in annotations.values():
                _record_fields(_resolved(annotation, function, scope), scope)
            if "types" in params:
                for t in params["types"].default if isinstance(params["types"].default,
                                                               tuple) else ():
                    _record_fields(t, scope)
                shapes, unpacked = self._types_form(params)
            else:
                shapes = self._annotated_form(params, annotations, function, scope)
                unpacked = True
            returned = _resolved(annotations.get("return", Parameter.empty), function,
                                 scope)
            self.__parameter_names = () if "types" in params else tuple(params)
            self.__parameter_shapes = shapes
            input_types = tuple(t for shape in shapes for t in _flat_types(shape))
            # Set before the function runs: a call of this definition inside its own body
            # reads its input types before the call is refused.
            inputs = self.__input_variables = self._begin_tracing(input_types)
            if self._has_record_parameters():
                self.__recorder.records += _record_wires(self.__parameter_names, shapes,
                                                         inputs)
            flat = iter(inputs)
            arguments = tuple(_shaped(flat, shape) for shape in shapes)
            result, values = _names.call_reading(function,
                                                 arguments if unpacked else (arguments,))
            self.__names = {} if values is None else _names.table(values, self._owns)
            _records_in(result, scope)
            outputs = self._outputs_of(result)
            self._check_returned(self.__output_shapes, returned)
            self.__output_variables = outputs
            self._end_tracing()
        finally:
            _ACTIVE.reset(token)

    def _declare(self, name: str, parameter_names: tuple[str, ...] = ()) -> None:
        """Nothing, having given this definition `name` and `parameter_names`, and no
        variables yet."""
        self.__name = name
        self.__parameter_names = parameter_names
        # The type or record class of each parameter and of each output, where they were
        # read from a function; `None` stands for the types of the inputs and outputs.
        self.__parameter_shapes: tuple | None = None
        self.__output_shapes: tuple | None = None
        # Whether a parameter is a record, and whether an output is, each made when first
        # asked for.
        self.__record_parameters: bool | None = None
        self.__record_outputs: bool | None = None
        self.__input_variables: tuple[Variable, ...] = ()
        self.__output_variables: tuple[Variable, ...] | None = None
        # Every name of a variable of this definition, read when its function returned;
        # `None` for a definition not traced from a function.
        self.__names: dict[str, Variable] | None = None
        # For a definition made by a transformation, the one traced from a function whose
        # names it has.
        self.__origin: Traced | None = None
        # The steps as recorded, set once the definition is complete.
        self.__recording: _Recording | None = None
        # The step producing each wire of the root body, made when first asked for.
        self.__producers: dict[int, int] | None = None
        # Whether the definition was traced from a function, rather than made from a
        # program.
        self.__traced = False
        # The program and its labels, made by `_assemble` on first use.
        self.__assembly: _Assembly | None = None
        # The label of each output, for a definition made from a program; a traced one
        # takes its labels from its names.
        self.__output_names: tuple[str | None, ...] = ()
        # Each variable's wires with its label, made the first time they are asked for.
        self.__labels: dict[tuple[int, ...], str] | None = None
        # For a definition made by a transformation, how each transformation since the
        # definition traced from a function moved its variables, in order.
        self.__moves: tuple = ()
        # This definition with its inputs fixed, per tuple of values, made by `_at`.
        self.__at: dict = {}

    def _complete(self, inputs: tuple[Variable, ...], outputs: tuple[Variable, ...],
                  recording: _Recording) -> None:
        """Nothing, having set the input and output variables and the steps recorded; no
        variable of the definition can be made afterwards."""
        self.__input_variables = inputs
        self.__output_variables = outputs
        self.__recording = recording

    def _is_complete(self) -> bool:
        """Whether the output variables are set, after which no variable of the definition
        can be made."""
        return self.__output_variables is not None

    # -- recording the steps ---------------------------------------------------------

    def _begin_tracing(self, input_types: tuple[DataType, ...]) -> tuple[Variable, ...]:
        """The input variables, one of each of `input_types`, made before the function
        runs, together with the state that recording its steps needs."""
        slot_bodies: list = []
        recorder = self.__recorder = _Recorder(self._builder(slot_bodies), slot_bodies)
        inputs = tuple(self._fresh(t) for t in input_types)
        recorder.input_wires = tuple(w for v in inputs for w in v._wires())
        recorder.made.update(v._wires() for v in inputs)
        for v in inputs:
            self._group(v)
        return inputs

    def _fresh(self, t: DataType) -> Variable:
        """A variable of type `t` of this definition on fresh wires, one per bit."""
        builder = self.__recorder.builder
        return self._variable(t, tuple(builder.fresh(k) for k in t._wire_kinds()))

    def _end_tracing(self) -> None:
        """Nothing, having finished the body with the output variables, kept what was
        recorded and dropped the state that only tracing needs."""
        recorder = self.__recorder
        for v in self.output_variables():
            self._group(v)
        if self._has_record_outputs():
            recorder.records += _record_wires((), self._output_shapes(),
                                              self.output_variables())
        output_wires = tuple(w for v in self.output_variables() for w in v._wires())
        self.__recording = _Recording(
            recorder.builder.finish(recorder.input_wires, output_wires),
            tuple(recorder.callee_index), recorder.slot_names, recorder.op_names,
            tuple(recorder.op_groups), tuple(dict.fromkeys(recorder.groups)),
            frozenset(recorder.program_calls), frozenset(recorder.made),
            tuple(dict.fromkeys(recorder.records)))
        del self.__recorder

    @staticmethod
    def _record_call(f, *args) -> tuple[Variable, ...] | Variable | None:
        """The output variables of a call of `f` with `args`, recorded as a step of the
        active definition by `_record`.  Raises `RuntimeError` where no definition is
        active."""
        definition = active_definition()
        if definition is None:
            raise RuntimeError(
                f"{_shown(f)} was called outside a definition: flip, observe, operations "
                "on variables and calls of DPPs work only inside a function decorated "
                "with @DPP or @PP.")
        if isinstance(f, Traced):
            return f._shaped_outputs(definition._record(
                f, f._flat_arguments(args, _shown(f)), calls_a_definition=True))
        return definition._record(f, args, calls_a_definition=False)

    def _record(self, f, args: tuple, calls_a_definition: bool, ranges_of: Traced | None = None
                ) -> tuple[Variable, ...] | Variable | None:
        """The output variables of a call of `f`, which is now recorded as a step of this
        definition.  `calls_a_definition` says whether `f` is a definition, as opposed to a
        primitive or a table.  `ranges_of` is a definition whose inputs the arguments must
        lie within, as those of a call of a definition must; a term gives its program.

        A single variable where `f` has one output, a tuple where it has several, and
        `None` where it has none.  Each argument goes through
        `pylea.syntax.variable.as_variable`: a variable of the declared type is used as it
        is, a value of that type becomes a constant, a variable of another type raises
        `TypeError` and a value the type cannot hold `ValueError`, each naming `f` and
        the position.  Raises `TypeError` if the argument count is wrong, and
        `ValueError` if an argument belongs to a different definition or `f` is a
        definition still being traced, which a definition calling itself would be.
        """
        shown = _shown(f)
        recorder = self.__recorder
        declared = f.input_types()
        if len(args) != len(declared):
            raise TypeError(f"{shown} takes {len(declared)} "
                            f"argument{'' if len(declared) == 1 else 's'}; got {len(args)}")
        names = f._input_names() if calls_a_definition else f.parameter_names()
        args = tuple(
            _accepted(arg, t, f"{shown}: argument {i + 1}"
                      + (f" ({names[i]})" if i < len(names) else ""))
            for i, (arg, t) in enumerate(zip(args, declared)))
        if calls_a_definition or ranges_of is not None:
            _within_ranges(f if ranges_of is None else ranges_of, args, shown)
        for i, arg in enumerate(args):
            owner = arg.to_be_used_within()
            if owner is not self:
                raise ValueError(
                    f"{shown}: argument {i + 1} is a variable of the "
                    f"{type(owner).__name__} {owner.name()!r}, used in the definition of "
                    f"{self.name()!r}; a variable can be used only in the definition that "
                    "made it.")

        callee = self._resolve(f, calls_a_definition)
        ops = recorder.builder.ops
        first = len(ops)
        wires = self._emit(callee, tuple(w for x in args for w in x._wires()))
        if calls_a_definition:
            recorder.program_calls.add(first)
        if not isinstance(callee, _Prim) or callee.tag in (_Tag.MATRIX, _Tag.CONST):
            # A matrix is opaque, and a constant holds the bit pattern rather than the value
            # of the type it belongs to.  A called body may be shared by callables of other
            # names, since equal bodies merge, so the name at the call site is the one to
            # show.  One call can emit several ops, which is why the range is taken.
            written = getattr(f, "label", None) or f.name()
            for op in range(first, len(ops)):
                recorder.op_names[op] = written
        if len(ops) - first > 1:
            recorder.op_groups.append(tuple(range(first, len(ops))))
        outputs: tuple[Variable, ...] = ()
        at = 0
        for t in f.output_types():
            n = t._n_wires()
            outputs += (self._variable(t, wires[at:at + n]),)
            at += n
        if at != len(wires):
            raise ValueError(
                f"{f.name()} declares {at} output bits but produced {len(wires)}")
        for x in outputs:
            self._group(x)
            recorder.made.add(x._wires())
        if calls_a_definition and f._has_record_parameters():
            recorder.records += _record_wires(f.parameter_names(), f._parameter_shapes(), args)
        if calls_a_definition and f._has_record_outputs():
            recorder.records += _record_wires((), f._output_shapes(), outputs)

        if len(outputs) > 1:
            return outputs
        elif len(outputs) == 1:
            return outputs[0]
        return None

    def _record_term(self, f: Traced, args: tuple, operation_at: Callable[[int], Any]):
        """The result of a term of the program `f` at `args`, which is now recorded as a step
        of this definition: `f` gets a slot of the table of callees, as a call of it does,
        and ``operation_at(slot)`` is the operation recorded, which names that slot.  The
        arguments are checked as those of a call of `f` are; names do not enter the step,
        which is no call."""
        self._check_callee(f)
        slot = self._named(self._slot(f), f.name())
        flat = f._flat_arguments(args, _shown(f))
        return self._record(operation_at(slot), flat, calls_a_definition=False, ranges_of=f)

    def _resolve(self, f, calls_a_definition: bool) -> _Prim | int:
        """`f` as a primitive, or as a slot of this definition's table of callees.

        The name of `f` is recorded against the slot it resolves to, so that a diagram can
        label the call.  It is the name of the callable at the call site rather than the
        one the body was traced under, which is what makes a retyped comparison show as
        `_EQ_Colour_` rather than as the `_eq` circuit beneath it.

        Raises `UnconvertibleCallee` for a callee with neither form.
        """
        if calls_a_definition:
            self._check_callee(f)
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

    def _named(self, slot: int, name: str) -> int:
        """`slot`, with `name` recorded for it unless it is named already."""
        self.__recorder.slot_names.setdefault(slot, name)
        return slot

    def _group(self, x: Variable) -> None:
        """The wires of `x` recorded as one variable of this body, where it has several.

        What a diagram draws as a single dot; the semantics is the same without it.
        """
        if len(x._wires()) > 1:
            self.__recorder.groups.append(x._wires())

    def _slot(self, g: Traced) -> int:
        """The slot of `g` in this definition's table of callees, added on its first call.

        The slot holds `g`'s root body, whose interface is all the builder reads; its
        callees are reached through `g` when the program is assembled.  Raises
        `ValueError` where `g` is a definition still being traced, which is a definition
        calling itself, directly or from a definition made inside it.
        """
        recorder = self.__recorder
        slot = recorder.callee_index.get(g)
        if slot is not None:
            return slot
        if g.__recording is None:
            raise ValueError(f"{g.name()!r} is called inside its own definition; a "
                             f"{type(g).__name__} cannot call itself, directly or from a "
                             f"{type(g).__name__} defined inside it")
        slot = recorder.callee_index[g] = len(recorder.slot_bodies)
        recorder.slot_bodies.append(g.__recording.root)
        return slot

    def _emit(self, callee: _Prim | int, args: tuple[int, ...]) -> tuple[int, ...]:
        """The result wires of one call, which is now recorded.

        A constant or a uniform draw of more than `_MAX_CONSTANT_BITS` bits is recorded as
        one of each bit, most significant first, which keeps a type of any width able to
        hold a constant.  An if-then-else whose matrix would be larger than
        `_MAX_FACTOR_ENTRIES` is recorded as one per bit, sharing the condition.  A
        `MATRIX` is recorded as it is, whatever its size.  Any other primitive above that
        bound raises `UnconvertibleCallee`, having no form in narrower primitives.
        """
        builder = self.__recorder.builder
        if isinstance(callee, _Prim):
            if callee.tag is _Tag.CONST and callee.out_bits > _MAX_CONSTANT_BITS:
                value, n = callee.params
                return tuple(builder.emit(_Prim.const((value >> (n - 1 - i)) & 1, 1), ())[0]
                             for i in range(n))
            if callee.tag is _Tag.UNIFORM and callee.out_bits > _MAX_CONSTANT_BITS:
                one = _Prim.uniform(1)
                return tuple(builder.emit(one, ())[0] for _ in range(callee.out_bits))
            too_wide = _MAX_FACTOR_ENTRIES.bit_length() - 1
            if callee.tag is not _Tag.MATRIX and callee.in_bits + callee.out_bits > too_wide:
                if callee.tag is _Tag.ITE:
                    # An m-bit if-then-else is m one-bit ones sharing the condition, far
                    # smaller than its ``2**m x 2**(2m + 1)`` matrix.
                    m = callee.params[0]
                    cond, then_, else_ = args[0], args[1:1 + m], args[1 + m:]
                    one = _Prim.ite(1)
                    return tuple(builder.emit(one, (cond, t, e))[0]
                                 for t, e in zip(then_, else_))
                n = callee.in_bits + callee.out_bits
                raise UnconvertibleCallee(
                    f"the {callee.tag.name} primitive over {n} bits would need a matrix of "
                    f"2**{n} entries, more than 2**{too_wide}, and has no form in narrower "
                    "primitives")
        return builder.emit(callee, args)

    # -- the program, its labels and its listing ------------------------------------

    def _at(self, values: tuple) -> Self:
        """This definition with its inputs fixed to `values`, one per parameter, as one of
        the same kind without inputs calling it with them, made once per tuple of values:
        the bit patterns a discrete value encodes to, and a continuous value itself.

        A value its input does not accept, such as ``1`` for a `Bool`, encodes to no bit
        pattern, so it is never taken for an accepted one queried before, and raises
        `ValueError` or `TypeError` as an argument of a call does.
        """
        try:
            flat = self._flat_arguments(values, self.name())
            key: tuple | None = tuple(_value_key(t, v)
                                      for t, v in zip(self.input_types(), flat))
        except (TypeError, ValueError):
            key = None                          # refused below, by the call
        hit = None if key is None else self.__at.get(key)
        if hit is None:
            # A subclass, DPP or PP, is callable and made from a function.
            called: Any = self
            kind: Any = type(self)

            def fixed():
                return called(*values)

            hit = kind(fixed, name=f"{self.name()}({', '.join(map(repr, values))})")
            if key is not None:
                self.__at[key] = hit
        return hit

    def diagram(self, **kwargs):
        """The diagram of the main definition, as a `pylea.draw.Diagram`.

        Every variable is a dot and every assignment is a box, read bottom to top from
        the inputs to the outputs.  A variable of several bits is one dot wherever its
        bits appear only together, and separate dots where an assignment reads or produces
        one of them alone, as the selections of a `match` do.  A record is one dot for its
        fields that no assignment reads or produces on its own, labelled with the record's
        name, wherever the whole record is taken in, passed to a call or returned; a field
        read or produced on its own is a dot of its own.  A call is one box carrying
        the name of the definition it calls; there is no nesting, so a called one is drawn
        by asking it for its own diagram.  In a PP, a continuous variable is an open dot.  Keyword arguments go to `pylea.draw.diagram_of`.

            >>> from pylea import DPP, Bool, flip, observe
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
                        input_widths=tuple(t._n_wires() for t in self.input_types()),
                        output_widths=tuple(t._n_wires() for t in self.output_types()),
                        wire_groups=assembly.wire_groups.get(root, ()),
                        record_groups=self._record_labels(
                            assembly.record_groups.get(root, ())),
                        op_groups=assembly.op_groups.get(root, ()),
                        wire_names=self._labels(),
                        title=self.name())
        return diagram_of(assembly.program, **_overridden(supplied, kwargs))

    def _record_labels(self, records) -> tuple[tuple[str, tuple[tuple[int, ...], ...]], ...]:
        """`records`, as `_Recording.records` holds them, each labelled by the name its
        fields share in this definition, ``e`` where they are ``e.a``, ``e.b``, ..., and by
        the name recorded with it otherwise."""
        labels = self._labels()
        out = []
        for name, fields in records:
            heads = {labels[f].split(".")[0] if "." in labels.get(f, "") else None
                     for f in fields}
            shared = next(iter(heads)) if len(heads) == 1 else None
            out.append((shared or name, fields))
        return tuple(out)

    def _is_traced(self) -> bool:
        """Whether this definition was traced from a function, rather than made from a
        program."""
        return self.__traced

    @classmethod
    def _from_program(cls, program, input_types: tuple[DataType, ...],
                      output_types: tuple[DataType, ...], name: str,
                      parameter_names: tuple[str, ...] = (),
                      output_names: tuple[str | None, ...] = (),
                      parameter_shapes: tuple | None = None,
                      output_shapes: tuple | None = None,
                      labels_from: Traced | None = None) -> Self:
        """A definition of this kind standing for `program`, with the given interface and
        name.

        `parameter_shapes` and `output_shapes` give the type or record class of each
        parameter and of each value returned, where records group the inputs or outputs;
        by default each input and output stands alone.

        For a program that was not traced from a function, which is what
        `pylea.syntax.dpp.DPP.simplified` and the transformations return.  The root body
        must carry one wire per bit the types declare, and `ValueError` says so where it
        does not.  `output_names` labels the outputs, by position; its variables have no
        names, unless a transformation gives it those of the definition it was made from.
        `labels_from`, a definition whose program's bodies are the first of `program`'s, at
        the same positions, gives those bodies its labels, its main body its name.

        The variables are made between `_declare` and `_complete`, since `Bool` refuses a
        definition that is complete.  None of the state tracing needs is set up: a
        definition built this way is already finished, so it can be called but not traced
        into.  Its program is `program` as given, and a definition calling it takes in all
        of `program`.
        """
        body = program.main
        for label, types, wires in (("input", input_types, body.inputs),
                                    ("output", output_types, body.outputs)):
            declared = sum(t._n_wires() for t in types)
            if declared != len(wires):
                raise ValueError(f"{name}: the types declare {declared} {label} bits, but "
                                 f"the main definition of the program has {len(wires)}")

        self = cls.__new__(cls)
        self._declare(name, parameter_names)
        self.__parameter_shapes = parameter_shapes
        self.__output_shapes = output_shapes

        def variables(types, wires):
            at, made = 0, []
            for t in types:
                made.append(self._variable(t, tuple(wires[at:at + t._n_wires()])))
                at += t._n_wires()
            return tuple(made)

        self._complete(variables(input_types, body.inputs),
                       variables(output_types, body.outputs),
                       _Recording(body, (), {}, {}, (), (), frozenset(), frozenset()))
        groups = {program.root: tuple(x._wires()
                                      for x in self.input_variables() + self.output_variables()
                                      if len(x._wires()) > 1)}
        records = {program.root: tuple(
            _record_wires(self.parameter_names(), self._parameter_shapes(),
                          self.input_variables())
            + _record_wires((), self._output_shapes(), self.output_variables()))}
        if labels_from is None:
            self.__assembly = _Assembly(program, {}, {}, {}, groups, records)
        else:
            old = labels_from._assembled()
            self.__assembly = _Assembly(
                program, {old.program.root: labels_from.name(), **old.body_names},
                dict(old.op_names), dict(old.op_groups), {**old.wire_groups, **groups},
                {**old.record_groups, **records})
        self.__output_names = output_names
        self.__labels = {}
        self._new_caches()
        return self

    def _assembled(self) -> _Assembly:
        """This definition's program and labels, made by `_assemble` on first use.

        Two threads asking at once may both make it; the results are equal.
        """
        if self.__assembly is None:
            self.__assembly = self._assemble()
        return self.__assembly

    def _assemble(self) -> _Assembly:
        """The program and labels of this definition, put together from its callees.

        Visits each distinct definition reachable from this one that `_visits` accepts
        once, without recursion, callees before callers in the order of their first calls,
        and appends its root body with each call redirected from the caller's slot to the
        callee's body.  Any other callee, such as a definition made by `_from_program` or,
        for a PP, a DPP, contributes its whole program.  Interning the table then merges
        equal bodies and numbers them as `pylea.ir.program.reachable` lists them.

        The name of a body is that of the call through which the visit first reached its
        definition; where several bodies merge, the first of them that has a name keeps
        it, which is `_carried_table`'s rule for every table.
        """
        bodies: list = []
        index: dict[Traced, int] = {}       # the position of each root body
        named: dict[Traced, str] = {}
        body_names: dict[int, str] = {}
        op_names: dict[int, dict[int, str]] = {}
        op_groups: dict[int, tuple[tuple[int, ...], ...]] = {}
        wire_groups: dict[int, tuple[tuple[int, ...], ...]] = {}
        record_groups: dict[int, tuple] = {}

        stack: list[tuple[Traced, Any]] = [(self, iter(enumerate(self._recording().callees)))]
        while stack:
            d, pending = stack[-1]
            step = next(pending, None)
            if step is None:
                stack.pop()
                at = index[d] = len(bodies)
                recording = d._recording()
                slots = recording.callees
                bodies.append(recording.root.with_callees(lambda c: index[slots[c]]))
                op_names[at] = dict(recording.op_names)
                op_groups[at] = recording.op_groups
                wire_groups[at] = recording.wire_groups
                record_groups[at] = recording.records
                continue
            slot, g = step
            named.setdefault(g, d._recording().slot_names[slot])
            if g in index:
                continue
            if self._visits(g):
                stack.append((g, iter(enumerate(g._recording().callees))))
                continue
            given = g._assembled()
            offset = len(bodies)
            bodies.extend(b.with_callees(lambda c: c + offset)
                          for b in given.program.bodies)
            index[g] = offset + given.program.root
            body_names.update((offset + i, e) for i, e in given.body_names.items())
            op_names.update((offset + i, e) for i, e in given.op_names.items())
            op_groups.update((offset + i, e) for i, e in given.op_groups.items())
            wire_groups.update((offset + i, e) for i, e in given.wire_groups.items())
            record_groups.update((offset + i, e) for i, e in given.record_groups.items())

        body_names.update((index[g], name) for g, name in named.items())
        program, remap = self._interned(bodies, index[self])
        return _Assembly(program, _carried_table(body_names, remap),
                         _carried_table(op_names, remap), _carried_table(op_groups, remap),
                         _carried_table(wire_groups, remap),
                         _carried_table(record_groups, remap))

    def __repr__(self) -> str:
        """The name of this definition and its signature, as the definition would be written.

            >>> from pylea import DPP, Bool, flip
            >>> @DPP
            ... def test(has_it: Bool) -> tuple[Bool, Bool]:
            ...     return has_it & flip(0.99), ~has_it & flip(0.05)
            >>> test
            <DPP test(has_it: Bool) -> tuple[Bool, Bool]>

        An input declared through the `types` argument has no parameter name, and is shown
        by its type alone.
        """
        return f"<{type(self).__name__} {self.name()}{self._signature()}>"

    def _signature(self) -> str:
        """``(parameters) -> outputs``, each parameter with its type or record class."""
        names = self.parameter_names()
        parameters = ", ".join(f"{names[i]}: {t.__name__}" if i < len(names) and names[i]
                               else t.__name__
                               for i, t in enumerate(self._parameter_shapes()))
        outputs = [t.__name__ for t in self._output_shapes()]
        returned = ("None" if not outputs else outputs[0] if len(outputs) == 1
                    else f"tuple[{', '.join(outputs)}]")
        return f"({parameters}) -> {returned}"

    def __str__(self) -> str:
        """The main definition as a listing, one line per assignment.

        An input is written by its parameter name, a variable with a name by the first of
        its names (`pylea.syntax.traced.Traced.names`), and any other variable as ``w``
        followed by a number.  A call of another DPP or of a table is written with the
        name it was called by, and a constant by its value.  A variable of several bits is
        one name, and a single bit of it is written with its position, as in ``w4[0]``.

            >>> from pylea import DPP, Bool, flip, observe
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

        The listing is of the definition as it was traced; for a DPP, `simplified` gives
        the DPP that simplification makes of it, which prints the same way.
        """
        assembly = self._assembled()
        program = assembly.program
        body = program.main
        op_names = assembly.op_names.get(program.root, {})
        named = VariableNames(assembly.wire_groups.get(program.root, ()),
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

        lines = [f"@{type(self).__name__}", f"def {self.name()}{self._signature()}:"]
        for j, op in enumerate(body.ops):
            ops = joined.get(j, (j,))
            if j != ops[0]:
                continue
            outs = named.written(tuple(w for k in ops for w in body.ops[k].outs))
            rhs = assignment_text(op, named, op_names.get(j),
                                  assembly.body_names.get(op.callee)
                                  if isinstance(op.callee, int) else None,
                                  tuple(body.ops[k].callee for k in ops))
            lines.append(f"    {', '.join(outs)} = {rhs}" if outs else f"    {rhs}")
        if body.outputs:
            lines.append(f"    return {', '.join(named.written(body.outputs))}")
        elif not body.ops:
            lines.append("    pass")
        return "\n".join(lines)

    def _input_wires(self) -> set[int]:
        """The wires of the inputs of this definition's main body, in its program."""
        return set(self._assembled().program.main.inputs)

    def _moved(self, found: _Located) -> _Located:
        """`found`, located in the program of the definition this one was transformed from,
        located in this definition's program."""
        target = _Target(found.path, found.wires)
        for moved in self.__moves:
            target = moved.located(target)
        return found._replace(path=target.path, wires=target.wires)

    def _transformed(self, kind: Literal["expose", "open", "fix"], found: list[_Located],
                     names: tuple[str, ...],
                     constants: list[tuple] | None = None) -> Self:
        """This definition rewritten by `kind`, one of ``"expose"``, ``"open"`` and
        ``"fix"`` (`pylea.ir.transform`), at the variables `found` that `names` name, with
        `constants` the ops computing the value of each wire of each for ``"fix"``."""
        program, moved = self._rewritten(self._assembled().program,
                                         [_Target(f.path, f.wires) for f in found],
                                         kind, constants or ())
        added = tuple(type(f.variable) for f in found)
        input_types, output_types = self.input_types(), self.output_types()
        shapes, output_shapes = self._parameter_shapes(), self._output_shapes()
        parameter_names, output_names = self.parameter_names(), self._output_names()
        if kind == "open":
            input_types += added
            shapes += added
            if parameter_names or not self.input_types():
                parameter_names += names
        elif kind == "expose":
            output_types += added
            output_shapes += added
            output_names += names
        made = type(self)._from_program(program, input_types, output_types, self.name(),
                                        parameter_names, output_names, shapes,
                                        output_shapes)
        if kind == "open":
            # A new input keeps the range of the variable it stands for, which the
            # steps reading it rely on.
            for f, x in zip(found, made.input_variables()[-len(found):]):
                bounds = getattr(f.variable, "range", None)
                narrow = getattr(x, "_narrow", None)
                if bounds is not None and narrow is not None:
                    narrow(*bounds)
        made.__moves = self.__moves + (moved,)
        made._carry_names_of(self)
        made.__labels = None
        made.__assembly = self._carried(made._assembled(), moved)
        return made

    def _carried(self, made: _Assembly, moved) -> _Assembly:
        """`made`, the assembly of a definition this one was rewritten into, with the labels of this
        one's program carried to the bodies standing for them, op positions moved where
        constants were inserted."""
        old = self._assembled()
        body_names: dict[int, str] = {}
        op_names: dict[int, dict[int, str]] = {}
        op_groups: dict[int, tuple[tuple[int, ...], ...]] = {}
        wire_groups: dict[int, tuple[tuple[int, ...], ...]] = {}
        record_groups: dict[int, tuple] = {}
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
            if original in old.record_groups:
                record_groups[new] = old.record_groups[original]
        root = made.program.root
        wire_groups[root] = tuple(dict.fromkeys(wire_groups.get(root, ())
                                                + made.wire_groups.get(root, ())))
        record_groups[root] = tuple(dict.fromkeys(record_groups.get(root, ())
                                                  + made.record_groups.get(root, ())))
        return _Assembly(made.program, body_names, op_names, op_groups, wire_groups,
                         record_groups)

    def _labels(self) -> dict[tuple[int, ...], str]:
        """The label of each variable of the main definition with a name, keyed by its
        wires: the first of its names, in the order `pylea.syntax.traced.Traced.names`
        lists them.  Empty for a definition made from a program; for one made by a
        transformation, those of the definition it was made from, where the variables
        moved."""
        if self.__labels is None:
            labels: dict[tuple[int, ...], str] = {}
            origin = self._origin()
            if self.__traced:
                for name, x in self._named_variables().items():
                    labels.setdefault(x._wires(), name)
            elif origin is not None:
                for wires, label in origin._labels().items():
                    target = _Target((), wires)
                    for moved in self.__moves:
                        target = moved.located(target)
                    labels.setdefault(target.wires, label)
            self.__labels = labels
        return self.__labels

    def _output_names(self) -> tuple[str | None, ...]:
        """The label of each output, by position, or `None` for an output without one."""
        if not self.__traced:
            return self.__output_names
        labels = self._labels()
        return tuple(labels.get(x._wires())
                     for x in self.output_variables())

    def _output_labels(self) -> dict[int, str]:
        """A label for each output position, where the variable returned there has a
        name.

        Keyed by position among the output variables, a value of several bits being one
        position.  An output returning the same variable twice is two positions and so
        two labels.
        """
        return _interface_labels(self._output_names(), self.output_variables())

    def _input_labels(self) -> dict[int, str]:
        """A name for each input position, taken from the parameter whose value it
        carries.

        Keyed by position among the parameters, a parameter of several bits being one
        position.  A definition declaring its input types through the `types` argument has no
        parameter names to take, so it labels nothing.
        """
        return _interface_labels(self._input_names(), self.input_variables())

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
            if not self._accepts_shape(t):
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
            if not self._accepts_shape(t):
                hint = ("; a parameter stands for one variable, and a number of inputs "
                        "fixed at definition time is declared with a 'types' keyword "
                        "argument" if get_origin(t) is not None else "")
                raise TypeError(f"{self.__name}: parameter {name!r} is annotated "
                                f"{_written(t)}, which is not "
                                f"{self._accepted_types}{hint}")
            types.append(t)
        return tuple(types)

    @classmethod
    def _accepts_shape(cls, t: object) -> bool:
        """Whether `t` is a type `_accepts` accepts, or a record class whose fields are
        such types or records."""
        fields = _record_fields(t)
        if fields is None:
            return cls._accepts(t)
        return all(cls._accepts_shape(field) for _, field in fields)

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
        if _record_fields(type(result)) is not None or self._accepts(type(result)):
            parts: tuple = (result,)
        elif isinstance(result, tuple):
            parts = result
        elif result is None:
            parts = ()
        else:
            raise TypeError(
                f"{self.__name} returned a {type(result).__name__}; a {kind} returns a "
                "tuple of variables, one variable or None.")
        for i, x in enumerate(parts):
            if not self._accepts_shape(type(x)):
                raise TypeError(
                    f"{self.__name} returned a {type(x).__name__} at position "
                    f"{i + 1}; a {kind} returns variables, one variable or None.")
        self.__output_shapes = tuple(type(x) for x in parts)
        outputs: tuple[Variable, ...] = tuple(
            v for x in parts
            for v in _flat_values(x, type(x), f"{self.__name}: the returned record"))
        for i, x in enumerate(outputs):
            if not self._accepts(type(x)):
                raise TypeError(
                    f"{self.__name} returned a record holding a {type(x).__name__}; a "
                    f"{kind} returns variables, one variable or None.")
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
        if cls._accepts_shape(annotation):
            return (annotation,)
        if get_origin(annotation) is tuple:
            args = get_args(annotation)
            if len(args) == 2 and args[1] is Ellipsis:
                return (args[0], Ellipsis) if cls._accepts_shape(args[0]) else None
            if all(cls._accepts_shape(t) for t in args):
                return args
        return None

    def _check_returned(self, found: tuple | None, annotation) -> None:
        """Nothing, where `found`, the type or record class of each value returned, agrees
        with the return annotation `annotation` or it names no types `_accepts_shape`
        accepts; `TypeError` otherwise."""
        declared = self._declared_outputs(annotation)
        if declared is None or found is None:
            return

        def agree(t, d) -> bool:
            if _record_fields(t) is not None or _record_fields(d) is not None:
                return t is d
            if _is_continuous(t) or _is_continuous(d):
                # A real variable agrees with a declared real type whose bounds hold those
                # of its class, as a Rate returned where a Real is declared.
                found_bounds = getattr(t, "_bounds", None)
                declared_bounds = getattr(d, "_bounds", None)
                if found_bounds is None or declared_bounds is None:
                    return t is d
                return declared_bounds[0] <= found_bounds[0] <= found_bounds[1] \
                    <= declared_bounds[1]
            return reads_as(t, d)

        if len(declared) == 2 and declared[1] is Ellipsis:
            agrees = all(agree(t, declared[0]) for t in found)
        else:
            agrees = (len(found) == len(declared)
                      and all(agree(t, d) for t, d in zip(found, declared)))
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
        """The name of each parameter, in order; `()` for a definition declaring its inputs
        through the `types` argument.  A parameter is one input, or one per field where it
        is a record."""
        return self.__parameter_names

    def _parameter_shapes(self) -> tuple:
        """The type or record class of each parameter, in order."""
        if self.__parameter_shapes is None:
            return self.input_types()
        return self.__parameter_shapes

    def _output_shapes(self) -> tuple:
        """The type or record class of each value returned, in order."""
        if self.__output_shapes is None:
            return self.output_types()
        return self.__output_shapes

    def _input_names(self) -> tuple[str, ...]:
        """The name of each input, in order: its parameter's, or ``parameter.field`` for a
        field of a record; `()` where the parameters have no names."""
        if not self._has_record_parameters():
            return self.parameter_names()
        return tuple(n for name, shape in zip(self.parameter_names(),
                                              self._parameter_shapes())
                     for n in _flat_names(name, shape))

    def _flat_arguments(self, args: tuple, what: str) -> tuple:
        """`args`, one value per parameter, as one value per input: each record given for
        a record parameter replaced by its fields.  Raises `TypeError`, starting with
        `what`, for a wrong number of values or a record parameter given anything but an
        instance of its class."""
        if not self._has_record_parameters():
            return args                         # `_record` checks the number of values
        shapes = self._parameter_shapes()
        if len(args) != len(shapes):
            raise TypeError(f"{what} takes {len(shapes)} "
                            f"argument{'' if len(shapes) == 1 else 's'}; got {len(args)}")
        names = self.parameter_names()
        return tuple(v for i, (arg, shape) in enumerate(zip(args, shapes))
                     for v in _flat_values(arg, shape, f"{what}: argument {i + 1}"
                                           + (f" ({names[i]})" if i < len(names) else "")))

    def _has_record_parameters(self) -> bool:
        """Whether a parameter is a record."""
        if self.__record_parameters is None:
            self.__record_parameters = any(_is_record_class(t)
                                           for t in self._parameter_shapes())
        return self.__record_parameters

    def _has_record_outputs(self) -> bool:
        """Whether a value returned is a record."""
        if self.__record_outputs is None:
            self.__record_outputs = any(_is_record_class(t) for t in self._output_shapes())
        return self.__record_outputs

    def _shaped_outputs(self, outputs):
        """`outputs`, the result of a call recorded input by input, with each record this
        definition returns put together again."""
        if not self._has_record_outputs():
            return outputs
        shapes = self._output_shapes()
        flat = iter(outputs if isinstance(outputs, tuple) else (outputs,))
        shaped = tuple(_shaped(flat, shape) for shape in shapes)
        return shaped[0] if len(shaped) == 1 else shaped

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

    def given(self, records, count: str | None = None):
        """This definition observed on `records`: called once per record, with the
        record's values for the inputs that have a column, its outputs observed to the
        record's values (`pylea.syntax.given`).  The result's inputs are those without a
        column, and it returns nothing.  `count` names a column of the number of times
        each record occurs."""
        from pylea.syntax.given import given
        return given(self, records, count)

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
        constants = []
        for name, f in zip(names, found):
            value, t = given[name], type(f.variable)
            if isinstance(value, (Variable, Continuous)):
                raise TypeError(f"do: {name!r} is set to a variable; give a value of type "
                                f"{t.__name__}")
            constants.append(f.variable._constants(value, f"do: {name!r}"))
        return self._transformed("fix", found, names, constants)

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
            return _Located(self, x, (), x._wires())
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
