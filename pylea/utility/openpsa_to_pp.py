"""Models in the Open-PSA model exchange format, written as Pylea source.

`openpsa_to_python` reads a model, an XML file with the files it includes, and returns
the source of a module of DPPs and PPs with the model's meaning [1].  The module is also a
command-line tool, described by its `--help`.

## What a model means

* A **basic event** is one coin flip, with the probability its expression gives, made once
  for the model: every gate reading it reads the same coin flip.  A **house event** is a
  Boolean value, `false` unless defined otherwise.  A basic event without an expression has
  no probability and is refused.
* A **gate** is the Boolean function of its formula: `and`, `or`, `not`, `xor`, `iff`,
  `nand`, `nor`, `imply`, ``atleast`` (at least `min` of its arguments), `cardinality` (at
  least `min` and at most `max`), a single argument without a connective, and the
  constants `true` and `false`.  Formulas may be nested.  Gates that depend on each other
  in a loop are refused.
* A **parameter** is the value of its expression, computed once and read by every
  expression naming it.  Expressions are numbers, parameters, the mission time
  (`system-mission-time`, the argument `mission_time`, required where the model reads
  it), the numerical, Boolean and conditional operations of the format, and the built-ins
  `exponential` (``1 - exp(-lambda t)``), `GLM` and `Weibull`.  `periodic-test`, whose
  definition the format calls tentative, and `extern-function` are refused.  The `unit`
  of a parameter is documentation: the format converts none, nor does the reader.
* A **random deviate** has two readings in the format: its mean in "a regular context",
  and a draw in a Monte Carlo analysis.  The argument `deviates` chooses: ``"mean"``
  writes each deviate as its mean, ``"drawn"`` as a draw; it is required where the model
  has deviates, since the two give different answers wherever a parameter is read by two
  basic events.
* An expression read as a probability must lie within ``[0, 1]``; one that does not is
  refused, naming the basic event.

## Names

The format's rules: an element is public unless declared private or declared in a
private container, and is referred to by its name (where public, or inside the container
declaring it), by its full path of containers (``FT.A.G1``), or by its path from a
container enclosing the reference (``A.G1`` inside `FT`).  Events (gates, basic events and
house events) share one namespace, parameters have another.  A name defined twice in one
namespace keeps its last definition, with a warning, as the format says.

## What is generated

One module:

* a `typing.NamedTuple` of the model's basic events, `BasicEvents`, and one of its house
  events, `HouseEvents`, where it has any;
* a **drawing subroutine** per container declaring basic events, returning them, and
  `basic_events`, which calls each and returns the `BasicEvents`;
* a **logic subroutine** per fault tree and component, nested as the file nests them:
  each takes the basic events, the house events and the gates of other containers it
  reads, and returns its gates that are read from outside it;
* a **top event** program per gate that no gate reads, named after its path with the
  prefix ``top_``, which draws the basic events, sets the house events to their values
  and returns the gate.

The logic and the drawing are separate programs, so that a fault tree is evaluated
under several values of the house events on the same basic events, and so that a study
replaces the drawing by its own program and keeps the logic.  Containers whose gates read
each other in a cycle are written as one subroutine.  Each name becomes a Python
identifier as `pylea.utility._codegen.Names` makes it; a comment at the top of the
module lists every name written differently.

    >>> print(openpsa_to_python_text('''
    ...     <opsa-mef>
    ...       <define-fault-tree name="cooling">
    ...         <define-gate name="fails">
    ...           <or> <gate name="pumps"/> <basic-event name="power"/> </or>
    ...         </define-gate>
    ...         <define-gate name="pumps">
    ...           <and> <basic-event name="pump-a"/> <basic-event name="pump-b"/> </and>
    ...         </define-gate>
    ...       </define-fault-tree>
    ...       <model-data>
    ...         <define-basic-event name="power"> <float value="0.001"/> </define-basic-event>
    ...         <define-basic-event name="pump-a"> <float value="0.01"/> </define-basic-event>
    ...         <define-basic-event name="pump-b"> <float value="0.01"/> </define-basic-event>
    ...       </model-data>
    ...     </opsa-mef>'''))
    # Names in the file written differently here:
    #     "pump-a" -> pump_a
    #     "pump-b" -> pump_b
    from typing import NamedTuple
    <BLANKLINE>
    from pylea.syntax.dpp import DPP, Bool, at_least
    from pylea.syntax.flip import flip
    <BLANKLINE>
    <BLANKLINE>
    class BasicEvents(NamedTuple):
        power: Bool
        pump_a: Bool
        pump_b: Bool
    <BLANKLINE>
    <BLANKLINE>
    @DPP
    def model_data_events() -> tuple[Bool, Bool, Bool]:
        power = flip(0.001)
        pump_a = flip(0.01)
        pump_b = flip(0.01)
        return power, pump_a, pump_b
    <BLANKLINE>
    <BLANKLINE>
    @DPP
    def basic_events() -> BasicEvents:
        power, pump_a, pump_b = model_data_events()
        return BasicEvents(power, pump_a, pump_b)
    <BLANKLINE>
    <BLANKLINE>
    @DPP
    def cooling(e: BasicEvents) -> Bool:
        pumps = e.pump_a & e.pump_b
        fails = pumps | e.power
        return fails
    <BLANKLINE>
    <BLANKLINE>
    @DPP
    def top_cooling_fails() -> Bool:
        e = basic_events()
        cooling_fails = cooling(e)
        return cooling_fails

[1] The Open-PSA model exchange format.  https://open-psa.github.io/mef/
"""
from __future__ import annotations

import math
import warnings
import xml.etree.ElementTree as ET
from xml.parsers import expat
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pylea.utility._codegen import Names, topological_order

__all__ = ["openpsa_to_python", "openpsa_to_python_text"]

# Identifiers the generated module uses at its top level.
_RESERVED = ("DPP", "PP", "Bool", "at_least", "flip", "NamedTuple", "BasicEvents",
             "HouseEvents", "basic_events", "Probability", "Rate", "Real", "exp", "log")
_EVENTS = ("gate", "basic-event", "house-event")
_CONNECTIVES = ("and", "or", "not", "xor", "iff", "nand", "nor", "imply", "atleast",
                "cardinality")


# -- reading the XML ----------------------------------------------------------------------

class _Source:
    """The elements of a model's files, with the file and line of each."""

    def __init__(self) -> None:
        self.where: dict[ET.Element, tuple[Path | None, int]] = {}

    def parse(self, text: str, path: Path | None) -> ET.Element:
        """The root of `text`, every element's line recorded, `include` directives
        replaced by the elements of the files they name."""
        builder = ET.TreeBuilder()
        parser = expat.ParserCreate()

        def start(tag: str, attributes: dict[str, str]) -> None:
            self.where[builder.start(tag, attributes)] = (path, parser.CurrentLineNumber)

        parser.StartElementHandler = start
        parser.EndElementHandler = builder.end
        parser.CharacterDataHandler = builder.data
        try:
            parser.Parse(text, True)
        except expat.ExpatError as exc:
            raise ValueError(f"{path or 'the model'}: not well-formed XML: {exc}") from None
        root = builder.close()
        self._include(root, path)
        return root

    def _include(self, element: ET.Element, path: Path | None) -> None:
        for i, child in enumerate(list(element)):
            if child.tag == "include":
                name = child.get("file")
                if name is None:
                    raise ValueError(f"{self.at(child)}: include names no file")
                if path is None:
                    raise ValueError(f"{self.at(child)}: include needs the model read from a "
                                     "file, so that the path is known")
                target = (path.parent / name).resolve()
                try:
                    text = target.read_text(encoding="utf-8")
                except OSError as exc:
                    raise ValueError(f"{self.at(child)}: cannot read {target}: {exc}") from None
                included = self.parse(text, target)
                element.remove(child)
                for j, grandchild in enumerate(list(included)):
                    element.insert(i + j, grandchild)
            else:
                self._include(child, path)

    def at(self, element: ET.Element) -> str:
        """Where `element` is, for a message: its file, where known, and line."""
        path, line = self.where.get(element, (None, 0))
        return f"{path.name}, line {line}" if path is not None else f"line {line}"


# -- the model ------------------------------------------------------------------------------

class _Container:
    """A model, fault tree, component or model-data: its path of names and what it
    declares."""

    def __init__(self, kind: str, name: str | None, parent: _Container | None,
                 public: bool, node: ET.Element | None) -> None:
        self.kind = kind
        self.name = name
        self.parent = parent
        self.public = public
        self.node = node
        self.path: tuple[str, ...] = (parent.path + (name,) if parent is not None and name
                                      else parent.path if parent is not None else ())
        self.children: list[_Container] = []
        self.elements: list[_Element] = []

    def shown(self) -> str:
        return ".".join(self.path) if self.path else "the model"

    def within(self, other: _Container) -> bool:
        """Whether this container is `other` or declared inside it."""
        c: _Container | None = self
        while c is not None:
            if c is other:
                return True
            c = c.parent
        return False


class _Element:
    """A gate, basic event, house event or parameter, as declared."""

    def __init__(self, kind: str, name: str, container: _Container, public: bool,
                 node: ET.Element) -> None:
        self.kind = kind
        self.name = name
        self.container = container
        self.public = public
        self.node = node
        self.label = node.findtext("label")

    @property
    def group(self) -> str:
        return "parameter" if self.kind == "parameter" else "event"

    @property
    def path(self) -> tuple[str, ...]:
        return self.container.path + (self.name,)

    def shown(self) -> str:
        return f"{self.kind} {'.'.join(self.path)!r}"


class _Model:
    """The containers and elements of a model, and the format's rules for naming them."""

    def __init__(self, root: ET.Element, source: _Source) -> None:
        self.source = source
        if root.tag != "opsa-mef":
            raise ValueError(f"{source.at(root)}: the root element is {root.tag!r}, not "
                             "'opsa-mef'")
        self.root = _Container("model", None, None, True, root)
        self.declared: dict[tuple[tuple[str, ...], str, str], _Element] = {}
        self.public: dict[tuple[str, str], _Element] = {}
        self.containers: list[_Container] = [self.root]
        for node in root:
            if node.tag == "define-fault-tree":
                self._container("fault-tree", node, self.root)
            elif node.tag == "model-data":
                self._declarations(node, self.root, holder="model-data")
            elif node.tag in ("define-event-tree", "define-initiating-event",
                              "define-initiating-event-group", "define-consequence",
                              "define-consequence-group", "define-rule", "define-alignment"):
                self._refuse(node, "event trees and their constructs")
            elif node.tag in ("define-CCF-group", "define-substitution"):
                self._refuse(node, "common cause groups and substitutions")
            elif node.tag in ("define-parameter", "define-basic-event",
                              "define-house-event", "define-gate"):
                raise ValueError(f"{source.at(node)}: {node.tag} at the top of the model; "
                                 "the format declares it in a fault tree, a component or "
                                 "model-data")
            elif node.tag in ("label", "attributes"):
                continue
            else:
                raise ValueError(f"{source.at(node)}: {node.tag!r} is not an element of a "
                                 "model in the format")

    def _refuse(self, node: ET.Element, what: str) -> None:
        raise ValueError(f"{self.source.at(node)}: {node.tag!r}: {what} are not read yet")

    def _container(self, kind: str, node: ET.Element, parent: _Container) -> None:
        name = node.get("name")
        if not name:
            raise ValueError(f"{self.source.at(node)}: {node.tag} without a name")
        role = node.get("role")
        public = parent.public if role is None else role == "public"
        container = _Container(kind, name, parent, public, node)
        parent.children.append(container)
        self.containers.append(container)
        self._declarations(node, container)

    def _declarations(self, node: ET.Element, container: _Container,
                      holder: str | None = None) -> None:
        for child in node:
            if child.tag == "define-component" and holder is None:
                self._container("component", child, container)
            elif child.tag in ("define-gate", "define-basic-event", "define-house-event",
                               "define-parameter"):
                if holder == "model-data" and child.tag == "define-gate":
                    raise ValueError(f"{self.source.at(child)}: model-data declares no gates")
                self._declare(child, container)
            elif child.tag in ("define-CCF-group", "define-substitution"):
                self._refuse(child, "common cause groups and substitutions")
            elif child.tag in ("label", "attributes"):
                continue
            else:
                raise ValueError(f"{self.source.at(child)}: {child.tag!r} is not a declaration "
                                 f"of {container.shown()}")

    def _declare(self, node: ET.Element, container: _Container) -> None:
        kind = node.tag[len("define-"):]
        name = node.get("name")
        if not name:
            raise ValueError(f"{self.source.at(node)}: {node.tag} without a name")
        role = node.get("role")
        if role not in (None, "public", "private"):
            raise ValueError(f"{self.source.at(node)}: role {role!r} is neither public nor "
                             "private")
        public = container.public if role is None else role == "public"
        element = _Element(kind, name, container, public, node)
        key = (container.path, element.group, name)
        earlier = self.declared.get(key)
        if earlier is not None:
            warnings.warn(f"{self.source.at(node)}: {name!r} is defined again in "
                          f"{container.shown()}; the last definition is kept, as the format "
                          f"says (the first is at {self.source.at(earlier.node)})",
                          stacklevel=4)
            container.elements.remove(earlier)
        self.declared[key] = element
        container.elements.append(element)
        if public:
            other = self.public.get((element.group, name))
            if other is not None and other is not earlier:
                warnings.warn(f"{self.source.at(node)}: the public name {name!r} is defined "
                              f"again; the last definition is kept, as the format says (the "
                              f"first is at {self.source.at(other.node)})", stacklevel=4)
                other.container.elements.remove(other)
                del self.declared[(other.container.path, other.group, name)]
            self.public[(element.group, name)] = element

    def resolve(self, reference: str, group: str, inside: _Container,
                node: ET.Element) -> _Element:
        """The element `reference` names from inside `inside`, by the format's rules."""
        parts = tuple(reference.split("."))
        # A name declared in `inside` or a container enclosing it, and a path from one of
        # them (a full path being a path from the model), is visible whatever its role.
        c: _Container | None = inside
        while c is not None:
            found = self.declared.get((c.path + parts[:-1], group, parts[-1]))
            if found is not None:
                return found
            c = c.parent
        if len(parts) == 1:
            found = self.public.get((group, reference))
            if found is not None:
                return found
        what = "parameter" if group == "parameter" else "event"
        raise ValueError(f"{self.source.at(node)}: no {what} named {reference!r} is visible "
                         f"from {inside.shown()}")

    def elements(self, kind: str) -> list[_Element]:
        return [e for c in self.containers for e in c.elements if e.kind == kind]


# -- expressions ---------------------------------------------------------------------------

class _Expressions:
    """The values of the model's expressions, as numbers, with each deviate read as
    `deviates` says."""

    def __init__(self, model: _Model, deviates: str | None, mission_time: float | None):
        self.model = model
        self.deviates = deviates
        self.mission_time = mission_time
        self.parameters: dict[_Element, Any] = {}
        self._pending: list[_Element] = []

    def parameter(self, element: _Element) -> Any:
        if element in self.parameters:
            return self.parameters[element]
        if element in self._pending:
            cycle = self._pending[self._pending.index(element):] + [element]
            raise ValueError(f"{self.model.source.at(element.node)}: the parameters "
                             + " -> ".join(repr(".".join(p.path)) for p in cycle)
                             + " are defined in terms of each other")
        self._pending.append(element)
        try:
            value = self.value(_single_expression(element.node, self.model.source),
                               element.container)
        finally:
            self._pending.pop()
        self.parameters[element] = value
        return value

    def value(self, node: ET.Element, inside: _Container) -> Any:
        """The value of the expression `node`, read from inside `inside`."""
        tag = node.tag
        at = self.model.source.at(node)
        args = [self.value(c, inside) for c in node if c.tag not in ("label", "attributes")] \
            if tag not in ("parameter", "switch", "if", "histogram", "case") else []
        if tag in ("float", "int"):
            text = node.get("value")
            try:
                value = float(text) if tag == "float" else int(text)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                raise ValueError(f"{at}: {tag} value {text!r} is not a number") from None
            if not math.isfinite(value):
                raise ValueError(f"{at}: {tag} value {text!r} is not finite")
            return value
        if tag == "bool":
            text = node.get("value")
            if text not in ("true", "false"):
                raise ValueError(f"{at}: bool value {text!r} is neither true nor false")
            return text == "true"
        if tag == "parameter":
            return self.parameter(self.model.resolve(node.get("name", ""), "parameter",
                                                     inside, node))
        if tag == "system-mission-time":
            if self.mission_time is None:
                raise ValueError(f"{at}: the model reads the mission time; pass "
                                 "mission_time")
            return self.mission_time
        if tag in _NUMERICAL:
            arity, function = _NUMERICAL[tag]
            _arity(tag, args, arity, at)
            try:
                return function(*args)
            except (ValueError, ZeroDivisionError, OverflowError) as exc:
                raise ValueError(f"{at}: {tag} of {args}: {exc}") from None
        if tag in _BOOLEAN:
            arity, function = _BOOLEAN[tag]
            _arity(tag, args, arity, at)
            return function(*args)
        if tag == "if":
            parts = [c for c in node if c.tag not in ("label", "attributes")]
            if len(parts) != 3:
                raise ValueError(f"{at}: if takes a condition, a value and another value")
            return self.value(parts[1] if self.value(parts[0], inside) else parts[2], inside)
        if tag == "switch":
            parts = [c for c in node if c.tag not in ("label", "attributes")]
            if not parts or parts[-1].tag == "case":
                raise ValueError(f"{at}: switch ends with the value of no case")
            for case in parts[:-1]:
                pair = [c for c in case if c.tag not in ("label", "attributes")]
                if case.tag != "case" or len(pair) != 2:
                    raise ValueError(f"{self.model.source.at(case)}: a case of switch holds "
                                     "a condition and a value")
                if self.value(pair[0], inside):
                    return self.value(pair[1], inside)
            return self.value(parts[-1], inside)
        if tag == "exponential":
            _arity(tag, args, (2, 2), at)
            rate, t = args
            return -math.expm1(-rate * t)
        if tag == "GLM":
            _arity(tag, args, (4, 4), at)
            gamma, rate, mu, t = args
            total = rate + mu
            if total == 0:
                return gamma
            return rate / total - (rate - gamma * total) / total * math.exp(-total * t)
        if tag == "Weibull":
            _arity(tag, args, (4, 4), at)
            alpha, beta, t0, t = args
            if t <= t0:
                return 0.0
            return -math.expm1(-(((t - t0) / alpha) ** beta))
        if tag == "periodic-test":
            raise ValueError(f"{at}: periodic-test is not read: the format calls its "
                             "definition tentative")
        if tag == "extern-function":
            raise ValueError(f"{at}: extern-function calls code outside the model, which is "
                             "not read")
        if tag in _DEVIATES or tag == "histogram":
            return self._deviate(node, inside)
        if tag in ("test-initiating-event", "test-functional-event"):
            raise ValueError(f"{at}: {tag} is meaningful only in an event tree")
        raise ValueError(f"{at}: {tag!r} is not an expression of the format")

    def _deviate(self, node: ET.Element, inside: _Container) -> Any:
        at = self.model.source.at(node)
        if self.deviates is None:
            raise ValueError(f"{at}: the model has random deviates; pass deviates='mean' for "
                             "their means, the format's regular context, or deviates='drawn' "
                             "for draws")
        if self.deviates == "drawn":
            raise ValueError(f"{at}: drawn deviates are not read yet")
        if node.tag == "histogram":
            parts = [c for c in node if c.tag not in ("label", "attributes")]
            if len(parts) < 2:
                raise ValueError(f"{at}: a histogram has a lower bound and at least one bin")
            low = self.value(parts[0], inside)
            total, edges = 0.0, low
            for b in parts[1:]:
                pair = [c for c in b if c.tag not in ("label", "attributes")]
                if b.tag != "bin" or len(pair) != 2:
                    raise ValueError(f"{self.model.source.at(b)}: a bin holds an upper bound "
                                     "and a value")
                upper, value = self.value(pair[0], inside), self.value(pair[1], inside)
                if upper <= edges:
                    raise ValueError(f"{self.model.source.at(b)}: the bins' upper bounds must "
                                     "increase")
                total += (upper - edges) * value
                edges = upper
            return total / (edges - low)
        args = [self.value(c, inside) for c in node if c.tag not in ("label", "attributes")]
        arity, mean = _DEVIATES[node.tag]
        if len(args) not in arity:
            raise ValueError(f"{at}: {node.tag} takes {' or '.join(map(str, arity))} "
                             f"arguments; got {len(args)}")
        return mean(*args)


def _single_expression(node: ET.Element, source: _Source) -> ET.Element:
    """The one expression a definition holds."""
    parts = [c for c in node if c.tag not in ("label", "attributes")]
    if len(parts) != 1:
        raise ValueError(f"{source.at(node)}: {node.tag} {node.get('name')!r} holds "
                         f"{len(parts)} expressions; expected one")
    return parts[0]


def _arity(tag: str, args: list, arity, at: str) -> None:
    low, high = arity
    if len(args) < low or (high is not None and len(args) > high):
        wanted = str(low) if low == high else (f"at least {low}" if high is None
                                               else f"{low} to {high}")
        raise ValueError(f"{at}: {tag} takes {wanted} arguments; got {len(args)}")


def _lognormal_mean(*args: float) -> float:
    """The mean of a lognormal deviate given by its mean, error factor and level, or by the
    mean and standard deviation of its logarithm."""
    if len(args) == 2:
        mu, sigma = args
        return math.exp(mu + sigma * sigma / 2)
    return args[0]


_NUMERICAL: dict[str, tuple[tuple[int, int | None], Callable[..., Any]]] = {
    "neg": ((1, 1), lambda x: -x),
    "add": ((2, None), lambda *x: sum(x)),
    "sub": ((2, None), lambda x, *y: x - sum(y)),
    "mul": ((2, None), lambda *x: math.prod(x)),
    "div": ((2, None), lambda x, *y: x / math.prod(y)),
    "pi": ((0, 0), lambda: math.pi),
    "abs": ((1, 1), abs),
    "acos": ((1, 1), math.acos), "asin": ((1, 1), math.asin), "atan": ((1, 1), math.atan),
    "cos": ((1, 1), math.cos), "cosh": ((1, 1), math.cosh), "exp": ((1, 1), math.exp),
    "log": ((1, 1), math.log), "log10": ((1, 1), math.log10), "mod": ((2, 2), math.fmod),
    "pow": ((2, 2), math.pow), "sin": ((1, 1), math.sin), "sinh": ((1, 1), math.sinh),
    "tan": ((1, 1), math.tan), "tanh": ((1, 1), math.tanh), "sqrt": ((1, 1), math.sqrt),
    "ceil": ((1, 1), math.ceil), "floor": ((1, 1), math.floor),
    "min": ((2, None), min), "max": ((2, None), max),
    "mean": ((2, None), lambda *x: sum(x) / len(x)),
}
_BOOLEAN: dict[str, tuple[tuple[int, int | None], Callable[..., Any]]] = {
    "and": ((2, None), lambda *x: all(x)), "or": ((2, None), lambda *x: any(x)),
    "not": ((1, 1), lambda x: not x), "eq": ((2, 2), lambda x, y: x == y),
    "df": ((2, 2), lambda x, y: x != y), "lt": ((2, 2), lambda x, y: x < y),
    "gt": ((2, 2), lambda x, y: x > y), "leq": ((2, 2), lambda x, y: x <= y),
    "geq": ((2, 2), lambda x, y: x >= y),
}
# Per deviate, the numbers of arguments it takes and its mean.
_DEVIATES: dict[str, tuple[tuple[int, ...], Callable[..., float]]] = {
    "uniform-deviate": ((2,), lambda a, b: (a + b) / 2),
    "normal-deviate": ((2,), lambda m, s: m),
    "lognormal-deviate": ((2, 3), _lognormal_mean),
    "gamma-deviate": ((2,), lambda k, theta: k * theta),
    "beta-deviate": ((2,), lambda a, b: a / (a + b)),
}


# -- gates and containers ---------------------------------------------------------------------

class _Logic:
    """The gates of a model, what each reads, and the subroutines that compute them."""

    def __init__(self, model: _Model) -> None:
        self.model = model
        self.gates = model.elements("gate")
        # per gate, the events its formula reads, resolved
        self.reads: dict[_Element, list[_Element]] = {}
        for g in self.gates:
            formula = _single_formula(g.node, model.source)
            found: list[_Element] = []
            self._collect(formula, g.container, found)
            self.reads[g] = found
        self._check_loops()
        self.readers: dict[_Element, list[_Element]] = {g: [] for g in self.gates}
        for g, read in self.reads.items():
            for r in read:
                if r.kind == "gate":
                    self.readers[r].append(g)
        self.tops = [g for g in self.gates if not self.readers[g]]

    def _collect(self, node: ET.Element, inside: _Container, found: list[_Element]) -> None:
        source = self.model.source
        tag = node.tag
        if tag in _EVENTS or tag == "event":
            element = self.model.resolve(node.get("name", ""), "event", inside, node)
            if tag != "event" and element.kind != tag:
                raise ValueError(f"{source.at(node)}: {node.get('name')!r} names a "
                                 f"{element.kind}, not a {tag}")
            found.append(element)
        elif tag in _CONNECTIVES:
            for child in node:
                if child.tag not in ("label", "attributes"):
                    self._collect(child, inside, found)
        elif tag == "constant":
            if node.get("value") not in ("true", "false"):
                raise ValueError(f"{source.at(node)}: constant {node.get('value')!r} is "
                                 "neither true nor false")
        else:
            raise ValueError(f"{source.at(node)}: {tag!r} is not part of a formula")

    def _check_loops(self) -> None:
        loop = _cycle_among(self.gates, {g: [r for r in self.reads[g] if r.kind == "gate"]
                                         for g in self.gates})
        if loop is not None:
            raise ValueError("these gates depend on each other in a loop: "
                             + " -> ".join(repr(".".join(g.path)) for g in loop))


def _cycle_among(nodes: list, parents: dict) -> list | None:
    """The elements of one cycle of the graph from each of `nodes` to its `parents`, in
    the order of their dependencies, or None where there is none."""
    state: dict[Any, int] = {}          # 1 while on the path, 2 when done
    for start in nodes:
        if start in state:
            continue
        path, stack = [start], [iter(parents.get(start, ()))]
        state[start] = 1
        while stack:
            child = next(stack[-1], None)
            if child is None:
                state[path.pop()] = 2
                stack.pop()
            elif state.get(child) == 1:
                return path[path.index(child):]
            elif child not in state:
                state[child] = 1
                path.append(child)
                stack.append(iter(parents.get(child, ())))
    return None


def _single_formula(node: ET.Element, source: _Source) -> ET.Element:
    parts = [c for c in node if c.tag not in ("label", "attributes")]
    if len(parts) != 1:
        raise ValueError(f"{source.at(node)}: gate {node.get('name')!r} holds {len(parts)} "
                         "formulas; expected one")
    return parts[0]


class _Unit:
    """A part of a container's subroutine: one of its own gates, or a call of the
    subroutine of a container declared inside it."""

    def __init__(self, gate: _Element | None = None, container: _Container | None = None):
        self.gate = gate
        self.container = container


class _Writer:
    """The source of the module of a model."""

    def __init__(self, model: _Model, expressions: _Expressions) -> None:
        self.model = model
        self.expressions = expressions
        self.logic = _Logic(model)
        self.names = Names(reserved=_RESERVED)
        self.basic = model.elements("basic-event")
        self.house = model.elements("house-event")
        self.fields: dict[_Element, str] = {}
        for e, ident in zip(self.basic + self.house,
                            self.names.claim_all(_qualified(e) for e in
                                                 self.basic + self.house)):
            self.fields[e] = ident
        self.lines: list[str] = []
        # Containers written as one subroutine with their parent, where their gates and
        # the parent's read each other in a cycle.
        self.inlined: set[_Container] = set()
        self.outputs: dict[_Container, list[_Element]] = {}
        self.inputs: dict[_Container, list[_Element]] = {}
        # per container, the names of its logic and its drawing subroutines
        self.subroutine: dict[_Container, str] = {}
        self.drawing: dict[_Container, str] = {}

    # structure -----------------------------------------------------------------------------

    def _owner(self, gate: _Element) -> _Container:
        """The container whose subroutine computes `gate`."""
        c = gate.container
        while c in self.inlined:
            assert c.parent is not None
            c = c.parent
        return c

    def _logic_containers(self) -> list[_Container]:
        """The containers with a logic subroutine of their own: the fault trees and
        components holding a gate at any depth, not written with their parent, and the
        model where fault trees reading each other in a cycle are written with it."""
        holding = {self._owner(g) for g in self.logic.gates}
        return [c for c in self.model.containers
                if c not in self.inlined and c.kind in ("model", "fault-tree", "component")
                and (c.kind != "model" or c in holding)
                and any(h.within(c) for h in holding)]

    def _units(self, c: _Container) -> list[_Unit]:
        units = [_Unit(gate=g) for g in self.logic.gates if self._owner(g) is c]
        for child in c.children:
            if child not in self.inlined and any(self._owner(g).within(child)
                                                 for g in self.logic.gates):
                units.append(_Unit(container=child))
        return units

    def _unit_of(self, gate: _Element, c: _Container) -> _Unit | None:
        """The unit of `c` computing `gate`: the gate itself or the call of the child
        container holding it; None where `gate` is computed outside `c`."""
        owner = self._owner(gate)
        if owner is c:
            return _Unit(gate=gate)
        child = owner
        while child.parent is not None and child.parent is not c:
            child = child.parent
        if child.parent is c and owner.within(c):
            return _Unit(container=child)
        return None

    def _plan(self) -> None:
        """Containers inlined where needed, and every subroutine's inputs and outputs."""
        while True:
            cycle = self._cycle()
            if cycle is None:
                break
            self.inlined.update(cycle)
        for c in self._logic_containers():
            inside = [g for g in self.logic.gates if self._owner(g).within(c)]
            self.inputs[c] = list(dict.fromkeys(
                r for g in inside for r in self.logic.reads[g]
                if r.kind == "gate" and not self._owner(r).within(c)))
            self.outputs[c] = [g for g in inside
                               if not self.logic.readers[g]
                               or any(not self._owner(r).within(c)
                                      for r in self.logic.readers[g])]

    def _dependencies(self, c: _Container) -> tuple[list[_Unit], dict[str, list[str]]]:
        """The units of `c` and, by their keys, the units each reads."""
        units = self._units(c)
        parents: dict[str, list[str]] = {}
        for u in units:
            k = _unit_key(u)
            inside = ([u.gate] if u.gate is not None else
                      [g for g in self.logic.gates if u.container is not None
                       and self._owner(g).within(u.container)])
            deps = []
            for g in inside:
                for r in self.logic.reads[g]:
                    if r.kind == "gate":
                        v = self._unit_of(r, c)
                        if v is not None and _unit_key(v) != k:
                            deps.append(_unit_key(v))
            parents[k] = list(dict.fromkeys(deps))
        return units, parents

    def _cycle(self) -> set[_Container] | None:
        """The child containers of one container whose units read each other in a cycle,
        or None where there is none.  A cycle among gates alone is a loop, refused
        before."""
        for c in [self.model.root] + [c for c in self.model.containers
                                      if c.kind in ("fault-tree", "component")
                                      and c not in self.inlined]:
            units, parents = self._dependencies(c)
            by_key = {_unit_key(u): u for u in units}
            cycle = _cycle_among(list(by_key), parents)
            if cycle is not None:
                return {by_key[k].container for k in cycle   # type: ignore[misc]
                        if by_key[k].container is not None}
        return None

    # writing ------------------------------------------------------------------------------

    def write(self) -> str:
        self._plan()
        drawing = [c for c in self.model.containers
                   if any(e.kind == "basic-event" for e in c.elements)]
        logic = self._logic_containers()
        for c in drawing:
            self.drawing[c] = self.names.claim(_container_name(c) + "_events")
        for c in logic:
            self.subroutine[c] = self.names.claim(_container_name(c) if c.path else "model")
        tops = {g: self.names.claim("top_" + "_".join(g.path)) for g in self.logic.tops}

        body: list[str] = []
        body += self._records()
        for c in drawing:
            body += self._drawing(c)
        body += self._basic_events(drawing)
        for c in sorted(logic, key=lambda c: -len(c.path)):
            body += self._logic(c)
        for g, name in tops.items():
            body += self._top(g, name)

        head: list[str] = []
        renamed = self.names.renamed()
        if renamed:
            head.append("# Names in the file written differently here:")
            head += [f"#     {_quoted(original)} -> {ident}" for original, ident in renamed]
        head += ["from typing import NamedTuple", "",
                 "from pylea.syntax.dpp import DPP, Bool, at_least",
                 "from pylea.syntax.flip import flip"]
        return "\n".join(head + body)

    def _records(self) -> list[str]:
        out: list[str] = []
        for name, elements in (("BasicEvents", self.basic), ("HouseEvents", self.house)):
            if not elements:
                continue
            out += ["", "", f"class {name}(NamedTuple):"]
            for e in elements:
                comment = f"  # {e.label}" if e.label else ""
                out.append(f"    {self.fields[e]}: Bool{comment}")
        return out

    def _drawing(self, c: _Container) -> list[str]:
        events = [e for e in c.elements if e.kind == "basic-event"]
        local = Names(reserved=_RESERVED)
        idents = local.claim_all(self.fields[e] for e in events)
        out = ["", "", "@DPP", f"def {self.drawing[c]}() -> {_tuple(len(events))}:"]
        for e, ident in zip(events, idents):
            p = self._probability(e)
            comment = f"  # {e.label}" if e.label else ""
            out.append(f"    {ident} = flip({p!r}){comment}")
        out.append(f"    return {', '.join(idents)}")
        return out

    def _probability(self, e: _Element) -> float:
        source = self.model.source
        parts = [c for c in e.node if c.tag not in ("label", "attributes")]
        if not parts:
            raise ValueError(f"{source.at(e.node)}: basic event {e.name!r} has no expression, "
                             "so no probability")
        value = self.expressions.value(_single_expression(e.node, source), e.container)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{source.at(e.node)}: basic event {e.name!r} has the value "
                             f"{value!r}, which is not a number")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{source.at(e.node)}: basic event {e.name!r} has the "
                             f"probability {value!r}, outside [0, 1]; the format's min and "
                             "max bound an expression")
        return float(value)

    def _basic_events(self, drawing: list[_Container]) -> list[str]:
        if not self.basic:
            return []
        out = ["", "", "@DPP", "def basic_events() -> BasicEvents:"]
        for c in drawing:
            events = [e for e in c.elements if e.kind == "basic-event"]
            out.append(f"    {', '.join(self.fields[e] for e in events)} = "
                       f"{self.drawing[c]}()")
        out.append(f"    return BasicEvents({', '.join(self.fields[e] for e in self.basic)})")
        return out

    def _arguments(self) -> list[str]:
        out = []
        if self.basic:
            out.append("e: BasicEvents")
        if self.house:
            out.append("h: HouseEvents")
        return out

    def _logic(self, c: _Container) -> list[str]:
        local = Names(reserved=_RESERVED + ("e", "h"))
        ident: dict[_Element, str] = {}
        for g in self.inputs[c]:
            ident[g] = local.claim(_gate_name(g, c))
        units, parents = self._dependencies(c)
        keys = [_unit_key(u) for u in units]
        by_key = dict(zip(keys, units))
        statements: list[str] = []
        for k in topological_order(keys, parents):
            u = by_key[k]
            if u.gate is not None:
                g = u.gate
                ident[g] = local.claim(_gate_name(g, c))
                comment = f"  # {g.label}" if g.label else ""
                statements.append(f"    {ident[g]} = {self._formula(g, ident)}{comment}")
            else:
                child = u.container
                assert child is not None
                for g in self.outputs[child]:
                    ident[g] = local.claim(_gate_name(g, c))
                args = [a.split(":")[0] for a in self._arguments()]
                args += [ident[g] for g in self.inputs[child]]
                targets = ", ".join(ident[g] for g in self.outputs[child])
                statements.append(f"    {targets} = {self.subroutine[child]}({', '.join(args)})")
        params = self._arguments() + [f"{ident[g]}: Bool" for g in self.inputs[c]]
        outs = self.outputs[c]
        out = ["", "", "@DPP",
               f"def {self.subroutine[c]}({', '.join(params)}) -> {_tuple(len(outs))}:"]
        out += statements
        out.append(f"    return {', '.join(ident[g] for g in outs)}")
        return out

    def _formula(self, g: _Element, ident: dict[_Element, str]) -> str:
        return self._expression(_single_formula(g.node, self.model.source), g.container,
                                ident, top=True)

    def _expression(self, node: ET.Element, inside: _Container,
                    ident: dict[_Element, str], top: bool = False) -> str:
        """The Python expression of the formula `node`, read from inside `inside`; a
        compound one is parenthesised unless it is the whole formula, `top`."""
        tag = node.tag
        if tag in _EVENTS or tag == "event":
            element = self.model.resolve(node.get("name", ""), "event", inside, node)
            if element.kind == "gate":
                return ident[element]
            prefix = "e" if element.kind == "basic-event" else "h"
            return f"{prefix}.{self.fields[element]}"
        if tag == "constant":
            return "Bool.const(True)" if node.get("value") == "true" else "Bool.const(False)"
        args = [self._expression(c, inside, ident) for c in node
                if c.tag not in ("label", "attributes")]
        at = self.model.source.at(node)

        def compound(text: str) -> str:
            return text if top else f"({text})"

        if tag == "not":
            _arity(tag, args, (1, 1), at)
            return f"~{args[0]}"
        if tag in ("and", "or", "xor", "nand", "nor"):
            _arity(tag, args, (1 if tag in ("and", "or") else 2, None), at)
            if len(args) == 1:
                return args[0]
            operator = {"and": " & ", "nand": " & ", "or": " | ", "nor": " | "}.get(tag, " ^ ")
            joined = operator.join(args)
            return f"~({joined})" if tag in ("nand", "nor") else compound(joined)
        if tag == "iff":
            _arity(tag, args, (2, 2), at)
            return f"~({args[0]} ^ {args[1]})"
        if tag == "imply":
            _arity(tag, args, (2, 2), at)
            return compound(f"~{args[0]} | {args[1]}")
        if tag == "atleast":
            k = _integer(node, "min", at)
            if not 1 <= k <= len(args):
                raise ValueError(f"{at}: atleast min={k} with {len(args)} arguments")
            return f"at_least({k}, [{', '.join(args)}])"
        if tag == "cardinality":
            low, high = _integer(node, "min", at), _integer(node, "max", at)
            if not 0 <= low <= high:
                raise ValueError(f"{at}: cardinality min={low} max={high}")
            listed = f"[{', '.join(args)}]"
            parts = []
            if low > 0:
                parts.append(f"at_least({low}, {listed})")
            if high < len(args):
                parts.append(f"~at_least({high + 1}, {listed})")
            if not parts:
                return "Bool.const(True)"
            return parts[0] if len(parts) == 1 else compound(" & ".join(parts))
        raise ValueError(f"{at}: {tag!r} is not part of a formula")

    def _top(self, g: _Element, name: str) -> list[str]:
        out = ["", "", "@DPP", f"def {name}() -> Bool:"]
        if self.basic:
            out.append("    e = basic_events()")
        if self.house:
            values = ", ".join(f"Bool.const({_house_value(h, self.model.source)})"
                               for h in self.house)
            out.append(f"    h = HouseEvents({values})")
        local = Names(reserved=_RESERVED + ("e", "h"))
        ident: dict[_Element, str] = {}
        out += self._evaluate([g], local, ident)
        out.append(f"    return {ident[g]}")
        return out

    def _evaluate(self, wanted: list[_Element], local: Names,
                  ident: dict[_Element, str]) -> list[str]:
        """Statements calling the subroutines of the fault trees that compute `wanted`,
        and those they read, in order, binding the gates they return in `ident`."""
        needed: list[_Container] = []
        pending = [self._top_container(g) for g in wanted]
        while pending:
            c = pending.pop()
            if c in needed:
                continue
            needed.append(c)
            pending += [self._top_container(g) for g in self.inputs[c]]
        keys = [".".join(c.path) for c in needed]
        parents = {".".join(c.path): [".".join(self._top_container(g).path)
                                      for g in self.inputs[c]] for c in needed}
        by_key = dict(zip(keys, needed))
        out = []
        for k in topological_order(keys, parents):
            c = by_key[k]
            for g in self.outputs[c]:
                if g not in ident:
                    ident[g] = local.claim("_".join(g.path))
            args = [a.split(":")[0] for a in self._arguments()] + [ident[g] for g in
                                                                     self.inputs[c]]
            out.append(f"    {', '.join(ident[g] for g in self.outputs[c])} = "
                       f"{self.subroutine[c]}({', '.join(args)})")
        return out

    def _top_container(self, g: _Element) -> _Container:
        """The fault tree whose subroutine returns `g` to the model, or the model where
        it computes `g` itself."""
        c = self._owner(g)
        while c.parent is not None and c.parent is not self.model.root:
            c = c.parent
        return c


def _unit_key(u: _Unit) -> str:
    if u.gate is not None:
        return "gate " + ".".join(u.gate.path)
    assert u.container is not None
    return "container " + ".".join(u.container.path)


def _container_name(c: _Container) -> str:
    """The name of `c`'s subroutines: its path, ``model_data`` for model-data's drawing,
    ``model`` for the gates of fault trees written together."""
    return "_".join(c.path) if c.path else "model_data"


def _gate_name(g: _Element, c: _Container) -> str:
    """The identifier of `g` in the subroutine of `c`: its path from `c` where it is
    declared inside `c`, its full path otherwise."""
    if g.container.within(c):
        return "_".join(g.path[len(c.path):])
    return "_".join(g.path)


def _qualified(e: _Element) -> str:
    """A basic or house event's name for its field: its name where public, its path
    where private."""
    return e.name if e.public else ".".join(e.path)


def _quoted(text: str) -> str:
    return f'"{text}"'


def _tuple(n: int) -> str:
    return "Bool" if n == 1 else f"tuple[{', '.join(['Bool'] * n)}]"


def _integer(node: ET.Element, attribute: str, at: str) -> int:
    text = node.get(attribute)
    try:
        return int(text)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"{at}: {node.tag} needs an integer {attribute}; got "
                         f"{text!r}") from None


def _house_value(h: _Element, source: _Source) -> bool:
    parts = [c for c in h.node if c.tag not in ("label", "attributes")]
    if not parts:
        return False
    if len(parts) != 1 or parts[0].tag not in ("constant", "bool") or \
            parts[0].get("value") not in ("true", "false"):
        raise ValueError(f"{source.at(h.node)}: house event {h.name!r} holds no constant "
                         "true or false")
    return parts[0].get("value") == "true"


# -- entry points -------------------------------------------------------------------------------

def _check_arguments(deviates: str | None, mission_time: float | None) -> None:
    if deviates not in (None, "mean", "drawn"):
        raise ValueError(f"deviates must be 'mean' or 'drawn'; got {deviates!r}")
    if mission_time is not None and not (math.isfinite(mission_time) and mission_time >= 0):
        raise ValueError(f"mission_time must be finite and not negative; got {mission_time!r}")


def openpsa_to_python_text(text: str, *, deviates: str | None = None,
                           mission_time: float | None = None) -> str:
    """The source of the module for the model `text`, the content of one file; a model
    that includes other files is read by `openpsa_to_python`.  `deviates` and
    `mission_time` are those of `openpsa_to_python`."""
    _check_arguments(deviates, mission_time)
    source = _Source()
    model = _Model(source.parse(text, None), source)
    return _Writer(model, _Expressions(model, deviates, mission_time)).write()


def openpsa_to_python(path: str | Path, *, deviates: str | None = None,
                      mission_time: float | None = None) -> str:
    """The source of the module for the model in the file `path`, with the files it
    includes.

    `deviates` is ``"mean"`` or ``"drawn"``, required where the model has random deviates;
    `mission_time` is the value of `system-mission-time`, in the unit of the model's rates,
    required where the model reads it.  Raises `ValueError`, naming the file and line,
    for what the module docstring lists as refused.
    """
    _check_arguments(deviates, mission_time)
    path = Path(path)
    source = _Source()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from None
    model = _Model(source.parse(text, path), source)
    return _Writer(model, _Expressions(model, deviates, mission_time)).write()


def _main(argv: list[str] | None = None) -> int:
    """The exit status of the command line run with the arguments `argv`."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m pylea.utility.openpsa_to_pp",
        description="Write a model in the Open-PSA model exchange format as a Pylea "
                    "module, printed.")
    parser.add_argument("path", help="the model's XML file")
    parser.add_argument("--deviates", choices=("mean", "drawn"),
                        help="read random deviates as their means or as draws; required "
                             "where the model has any")
    parser.add_argument("--mission-time", type=float,
                        help="the value of system-mission-time; required where the model "
                             "reads it")
    args = parser.parse_args(argv)
    try:
        print(openpsa_to_python(args.path, deviates=args.deviates,
                                mission_time=args.mission_time))
    except ValueError as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
