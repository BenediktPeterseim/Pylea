"""Names: how a variable of a definition is referred to from outside it.

A variable has a name if, when the function of its definition returns, it is bound to an
identifier of that function, directly or as an element of a list, tuple or dict bound to
one.  A name reaches into elements, fields and calls:

    a ::= v  |  a[k]  |  a.field  |  a/v

`v` is an identifier of the function, bound to its last value.  ``a[k]`` is an element of
a list, tuple or dict, `k` being a position, or a key written as a Python literal.
``a.field`` is a field of a named tuple, which has its position as a name too.  ``a/v`` is
the variable `v` of the definition called to compute `a`: a function written with
`@DPP`.  An operation of the language, such as ``&``, ``==``, ``+`` or
`pylea.syntax.dpp.at_least`, is not such a call and has no names inside, whether a matrix
or a circuit of its own computes it.  A value that exists only inside an expression has no
name, and a variable bound to two identifiers has two names.  An input has the name of its
parameter, unless the function binds the parameter to another value.  Examples:

    power    sensors[1]    be['AFW-MDP-FR-B']    pumps.a    hpi_a/fts    plant/ac_a/dg

Names are no part of the semantics: two DPPs with the same semantics may be built from
different variables.  They say which variable of a DPP a transformation of the DPP acts
on, and they label variables in listings and diagrams.  A definition called many times
holds the variables of its function once per call, and a name through calls says which
call is meant, as ``pumps[0]/motor`` and ``pumps[1]/motor`` do.  Each definition keeps
the names of its own variables only, once, and a name through calls is looked up one
definition per segment, so neither grows with the number of calls.

The values of the identifiers are read when the function returns, through
`sys.monitoring`, the interface for tools that observe execution, with an event set on the
code of the function alone, so that no other code is observed.  Pylea uses tool id 4, or
3 where another tool holds 4.  Where other tools hold both, a profiling hook set with
`sys.setprofile` for the duration of each definition reads the same values, observing
every call made while the function runs; the hook set before, if any, still receives
every event.
"""
from __future__ import annotations
import ast
import difflib
import inspect
import sys
import threading
from types import CodeType
from typing import Any, Callable

_monitoring = sys.monitoring

# Ids 0, 1, 2 and 5 are those PEP 669 assigns to debuggers, coverage tools, profilers and
# optimisers; 3 and 4 are left to other tools.
_TOOL_IDS = (4, 3)
_TOOL_NAME = "pylea names"


class _Read:
    """One call of a function whose identifiers are read when it returns.

    `caller` is the frame making the call, `own` the identifiers the function binds, and
    `values` their values once it has returned.
    """

    __slots__ = ("code", "caller", "own", "values")

    def __init__(self, code: CodeType, caller, own: frozenset[str]) -> None:
        self.code = code
        self.caller = caller
        self.own = own
        self.values: dict[str, Any] | None = None


# The reads in progress, per code object, in every thread.  Replaced rather than changed,
# under `_lock`, so that the callback reads a tuple no other thread changes.
_reads: dict[CodeType, tuple[_Read, ...]] = {}
_lock = threading.Lock()
_tool: int | None = None


def _claimed_tool() -> int | None:
    """The `sys.monitoring` tool id Pylea holds, claimed on first use; `None` where other
    tools hold every id in `_TOOL_IDS`.  Called under `_lock`."""
    global _tool
    if _tool is not None and _monitoring.get_tool(_tool) != _TOOL_NAME:
        _tool = None                        # freed by someone else since
    if _tool is None:
        for tool in _TOOL_IDS:
            if _monitoring.get_tool(tool) is not None:
                continue
            try:
                _monitoring.use_tool_id(tool, _TOOL_NAME)
            except ValueError:              # claimed by another thread since
                continue
            _monitoring.register_callback(tool, _monitoring.events.PY_RETURN, _on_return)
            _tool = tool
            break
    return _tool


def _owner(frame, reads) -> _Read | None:
    """The read among `reads` that the return of `frame` completes, or `None`.

    It is the read whose caller is reached first going outwards from `frame`, without
    passing another frame of the same code: such a frame would make `frame` a call of the
    function by itself, rather than the call the read made.  Frames of other code in
    between are wrappers of the function, such as those of decorators.
    """
    g = frame.f_back
    while g is not None:
        for read in reads:
            if read.caller is g:
                return read if read.values is None else None
        if g.f_code is frame.f_code:
            return None
        g = g.f_back
    return None


def _own_values(frame, own: frozenset[str]) -> dict[str, Any]:
    """The values of the identifiers `own` in `frame`, in the order of its locals.

    The locals of a frame also hold the variables of enclosing functions the function
    reads, which it does not bind and which `own` leaves out.
    """
    return {k: v for k, v in frame.f_locals.items() if k in own}


def _on_return(code: CodeType, offset: int, value: object) -> None:
    """Nothing, having stored the values of the identifiers of the returning frame in the
    read it completes, if any."""
    reads = _reads.get(code)
    if reads:
        frame = sys._getframe(1)
        read = _owner(frame, reads)
        if read is not None:
            read.values = _own_values(frame, read.own)


def _profiled_call(call: Callable[..., Any], args: tuple, read: _Read) -> Any:
    """`call(*args)`, with the identifiers read through a profiling hook, which passes
    every event on to the hook set before, and is replaced by that hook afterwards."""
    previous = sys.getprofile()

    def hook(frame, event, arg):
        if (event == "return" and frame.f_code is read.code
                and _owner(frame, (read,)) is read):
            read.values = _own_values(frame, read.own)
        if previous is not None:
            previous(frame, event, arg)

    sys.setprofile(hook)
    try:
        return call(*args)
    finally:
        sys.setprofile(previous)


def _code_of(function) -> CodeType | None:
    """The code of `function`, unwrapped from decorators made with `functools.wraps`, or
    `None` for a callable without one, such as a `functools.partial`."""
    try:
        function = inspect.unwrap(function)
    except ValueError:                      # a cycle of `__wrapped__`
        pass
    code = getattr(function, "__code__", None)
    return code if isinstance(code, CodeType) else None


def call_reading(function: Callable[..., Any], args: tuple) -> tuple[Any, dict | None]:
    """What `function(*args)` returns, and the values of the identifiers the function binds
    when it returns, in the order of its locals.

    The values are `None` where `function` has no code to read them from.  A call of the
    function made by the function itself, directly or through other code, is told apart
    from this one, and so is a call in another thread, or a definition made inside the
    function from the same function.

        >>> def body(a):
        ...     b = [a, a + 1]
        ...     return b[1]
        >>> call_reading(body, (1,))
        (2, {'a': 1, 'b': [1, 2]})
    """
    code = _code_of(function)
    if code is None:
        return function(*args), None
    read = _Read(code, sys._getframe(), frozenset(code.co_varnames + code.co_cellvars))
    with _lock:
        tool = _claimed_tool()
        if tool is not None:
            reads = _reads.get(code, ())
            if not reads:
                _monitoring.set_local_events(tool, code, _monitoring.events.PY_RETURN)
            _reads[code] = reads + (read,)
    try:
        if tool is None:
            result = _profiled_call(function, args, read)
        else:
            result = function(*args)
    finally:
        if tool is not None:
            with _lock:
                rest = tuple(r for r in _reads[code] if r is not read)
                if rest:
                    _reads[code] = rest
                else:
                    del _reads[code]
                    if _monitoring.get_tool(tool) == _TOOL_NAME:
                        _monitoring.set_local_events(tool, code, 0)
        read.caller = None
    return result, read.values


def _is_literal(key) -> bool:
    """Whether `key` is written by its `repr` as a Python literal that reads back as it.

        >>> _is_literal("pump"), _is_literal(3), _is_literal((1, "a")), _is_literal(object())
        (True, True, True, False)
    """
    if type(key) in (str, int, bool):
        return True
    try:
        back = ast.literal_eval(repr(key))
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return False
    return type(back) is type(key) and back == key


def _elements(name: str, value) -> list[tuple[str, Any]]:
    """The elements of the list, tuple or dict `value`, each with its name below `name`.

    A named tuple's elements are named by field first, and then by position.  A dict entry
    whose key is not a literal has no name.
    """
    if isinstance(value, dict):
        return [(f"{name}[{k!r}]", v) for k, v in value.items() if _is_literal(k)]
    found = []
    fields = getattr(type(value), "_fields", None) if isinstance(value, tuple) else None
    if (isinstance(fields, tuple) and len(fields) == len(value)
            and all(isinstance(f, str) and f.isidentifier() for f in fields)):
        found.extend((f"{name}.{f}", v) for f, v in zip(fields, value))
    found.extend((f"{name}[{i}]", v) for i, v in enumerate(value))
    return found


def table(values: dict[str, Any], owns: Callable[[Any], bool]) -> dict[str, Any]:
    """Every name of a variable of a definition, with the variable, in the order of
    `values` and of the elements within each.

    `values` are the values of the identifiers of the function when it returned, and `owns`
    says whether a value is a variable of the definition.  A list, tuple or dict inside
    itself is entered once on each path.

        >>> table({"a": 1, "xs": [2, {"k": 3}], "s": "no"}, lambda v: isinstance(v, int))
        {'a': 1, 'xs[0]': 2, "xs[1]['k']": 3}
    """
    found: dict[str, Any] = {}
    stack: list[tuple[str, Any, tuple]] = [(name, value, ())
                                           for name, value in reversed(values.items())]
    while stack:
        name, value, inside = stack.pop()
        if owns(value):
            found[name] = value
        elif isinstance(value, (list, tuple, dict)):
            if any(value is c for c in inside):
                continue
            inside = inside + (value,)
            stack.extend((n, v, inside) for n, v in reversed(_elements(name, value)))
    return found


def parsed(name: str) -> tuple[str, ...]:
    """The segments of `name`, split at ``/``, each written as `table` writes names.

    A name is read as a Python expression, ``/`` being the operator that divides, so a
    key may hold any character.  Raises `ValueError` for anything else, such as a call or
    a slice.

        >>> parsed("plant / ac_a/pumps['A/B'].fts[0]")
        ('plant', 'ac_a', "pumps['A/B'].fts[0]")
    """
    try:
        node = ast.parse(name.strip(), mode="eval").body
    except SyntaxError:
        raise ValueError(f"{name!r} is not a name: a name is an identifier, followed by "
                         "[key] and .field parts, with / entering a call") from None
    segments = []
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        segments.append(node.right)
        node = node.left
    segments.append(node)
    return tuple(_segment(name, s) for s in reversed(segments))


def _segment(name: str, node: ast.expr) -> str:
    """The segment `node` of `name` as `table` writes it."""
    parts = []
    while not isinstance(node, ast.Name):
        if isinstance(node, ast.Subscript):
            key: object = None
            try:
                key = ast.literal_eval(node.slice)
                literal = _is_literal(key)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                literal = False
            if not literal:
                raise ValueError(f"{name!r} is not a name: the key "
                                 f"{ast.unparse(node.slice)!r} is not a Python literal")
            parts.append(f"[{key!r}]")
        elif isinstance(node, ast.Attribute):
            parts.append(f".{node.attr}")
        else:
            raise ValueError(f"{name!r} is not a name: {ast.unparse(node)!r} is not an "
                             "identifier followed by [key] and .field parts")
        node = node.value
    parts.append(node.id)
    return "".join(reversed(parts))


def unknown(segment: str, where: str, known) -> ValueError:
    """The error for a `segment` that names no variable of the definition `where`, with
    the names in `known` closest to it."""
    close = difflib.get_close_matches(segment, list(known), n=3, cutoff=0.6)
    hint = f"; closest: {', '.join(close)}" if close else ""
    return ValueError(f"{where} has no variable named {segment!r}{hint}")
