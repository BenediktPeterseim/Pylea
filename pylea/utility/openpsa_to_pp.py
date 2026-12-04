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
  basic events.  Drawn, `beta-deviate` is `pylea.syntax.continuous.Probability.beta`,
  ``gamma-deviate(k, theta)`` is ``Rate.gamma(k, 1 / theta)``, `uniform-deviate` and
  `normal-deviate` are `Real.uniform` and `Real.normal`, `lognormal-deviate` (its mean,
  error factor and level, or the mean and standard deviation of its logarithm) is
  `Rate.lognormal`, and a `histogram` is a choice among its bins, weighted by their widths.
  A deviate whose arguments are drawn values is written by its location and scale where
  it has them (``a + (b - a) U``, ``m + s N``, the scale of a gamma deviate, the
  logarithm of a lognormal one); a beta deviate, or a gamma deviate whose shape, is drawn
  is a prior with variable arguments, which the language does not have, and is refused.
  An operation on drawn values that the language does not have, such as `sqrt` or
  `cos`, is a `map` of the Python function, which the batched evaluation samples.
* A **common cause group** declares its members, basic events, and draws them by one call
  of the function of `pylea.common_cause` for its model: `alpha-factor`, the format's
  non-staggered model, `MGL`, `beta-factor` and `phi-factor`, its distribution and factors
  being expressions.  A member defined again is refused.
* A **substitution** without a source is, in the format's words, the global constraint
  that its hypothesis, a formula over basic events, implies its target, basic events or
  a constant, and "each top event (or event tree sequence) is rewritten as top and C":
  every top event is the conjunction with the constraints, not conditioned on them.  A
  substitution with a source removes events from minimal cut sets, which the format says
  cannot be interpreted with a Boolean logic, and is refused.
* An **event tree** is walked path by path, from its initial state through its forks
  (with any number of paths, a bypass collecting nothing), named branches, and its
  sequences, a sequence linking to another tree continuing there.  A sequence is the OR,
  over the paths reaching it, of the AND of what each collects: a formula, read on the
  house events in force there, or an expression, a coin flip with its value.  The format
  does not require sequences to exclude each other, and a program returns one `Bool` per
  sequence.  Instructions are resolved on each path as they are met: `block`, `rule`,
  and `if` on a condition that the initiating event (`test-initiating-event`) and the
  states of the functional events on the path (`test-functional-event`) decide; a
  condition on drawn values splits the path in two, one where it holds and one where it
  fails.  The settings `set-house-event`, `set-gate`, `set-basic-event` and
  `set-parameter` apply, in the directions `forward`, `backward` and `both`, to what the
  path collects after them, before them, or both, the last applying one deciding.  A
  formula is read with the gates set as set, and a basic event set, or computed from a
  parameter set, is a coin flip of its own with its new probability, which is the
  format's probability of each sequence; the format defines no joint distribution of
  the sequences of different settings.  A member of a common cause group cannot be set.
* An **alignment** draws its phase with the time fractions, which sum to 1, as
  probabilities, and each phase's settings apply to every path: a program in it gives
  the probability at a time drawn uniformly from the mission.
* An **initiating event** gives the program of its event tree, or of its group's, its
  `test-initiating-event` holding for its name and its groups'.  A basic event or gate it
  collects is ANDed into every sequence; consequences or consequence groups it stands
  for, the sequences of another tree, likewise, on the same basic events.  A
  **consequence group** is, for each initiating event among its consequences, the OR of
  their sequences.
* An expression read as a probability must lie within ``[0, 1]``, its range computed by
  interval arithmetic as Pylea computes it; one that does not is refused, naming the basic
  event and the format's own bound, ``min(..., 1)``.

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
* where parameters are drawn, a `typing.NamedTuple` `Parameters` and a PP `parameters`
  drawing each once, in the order of what they read;
* a **drawing subroutine** per container declaring basic events, returning them, and
  `basic_events`, which calls each and returns the `BasicEvents`; those reading drawn
  parameters take the `Parameters`;
* a **logic subroutine** per fault tree and component, nested as the file nests them:
  each takes the basic events, the house events and the gates of other containers it
  reads, and returns its gates that are read from outside it;
* where two containers compute equal gates, a `typing.NamedTuple` `SharedGates` and a
  subroutine `shared_gates` computing those gates, and the gates they read, once, from
  the basic and house events; a logic subroutine reading them takes the record as `s`.
  Two gates are equal where their formulas are, read with the names resolved: the same
  connective, over the same basic events, house events and constants, or equal gates,
  whatever the order of the arguments of a connective symmetric in them, a gate naming
  one gate being that gate (and computing nothing).  Equal gates of one container are
  computed once in its subroutine, and those on a path that sets gates once there, so
  that each function of the basic events is computed once;
* `constraints`, the conjunction of the substitutions' constraints, where there are any;
* for each initiating event with an event tree, and each event tree no initiating event
  has, a record of its sequences (``Sequences_`` and the tree's name), a subroutine
  taking the basic events and returning the record (its name with ``_sequences``), and a
  program named after the initiating event or tree, which draws the basic events and calls
  it; a sequence's probability is the query of a program returning its field;
* a program per consequence group and initiating event, named ``group_initiating``;
* per alignment, a program per initiating event or tree and per top event, named with the
  alignment's name added, and an `Enum` of its phases;
* per initiating event collecting a parameter, its frequency, ``frequency_`` and its
  name, a PP returning a `Real`;
* a **top event** program per gate that no gate reads, named after its path with the
  prefix ``top_``, which draws the basic events, sets the house events to their values
  and returns the gate, and the constraints.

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
from statistics import NormalDist
from typing import Any

from pylea.utility._codegen import Names, topological_order

__all__ = ["openpsa_to_python", "openpsa_to_python_text"]

# Identifiers the generated module uses at its top level.
_RESERVED = ("DPP", "PP", "Bool", "at_least", "flip", "NamedTuple", "BasicEvents",
             "HouseEvents", "basic_events", "Probability", "Rate", "Real", "exp", "log",
             "minimum", "maximum", "Enum", "math", "glm", "weibull", "alpha_factor",
             "mgl", "beta_factor", "phi_factor", "constraints", "SharedGates",
             "shared_gates")
_EVENTS = ("gate", "basic-event", "house-event")
_CONNECTIVES = ("and", "or", "not", "xor", "iff", "nand", "nor", "imply", "atleast",
                "cardinality")
# the connectives whose value does not change with the order of their arguments
_SYMMETRIC = ("and", "or", "xor", "iff", "nand", "nor", "atleast", "cardinality")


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
        # the common cause group drawing it, for a basic event that is a member of one
        self.ccf: _Group | None = None

    @property
    def group(self) -> str:
        return "parameter" if self.kind == "parameter" else "event"

    @property
    def path(self) -> tuple[str, ...]:
        return self.container.path + (self.name,)

    def shown(self) -> str:
        return f"{self.kind} {'.'.join(self.path)!r}"


class _Group:
    """A common cause group: its model, members, distribution and factors by level."""

    def __init__(self, name: str, model: str, container: _Container, node: ET.Element,
                 members: list[_Element], distribution: ET.Element,
                 factors: list[ET.Element]) -> None:
        self.name = name
        self.model = model
        self.container = container
        self.node = node
        self.members = members
        self.distribution = distribution
        self.factors = factors


class _Tree:
    """An event tree: its functional events, sequences and branches by name, and its
    initial state."""

    def __init__(self, name: str, node: ET.Element) -> None:
        self.name = name
        self.node = node
        self.functional: set[str] = set()
        self.sequences: dict[str, ET.Element] = {}
        self.branches: dict[str, ET.Element] = {}
        self.initial: ET.Element | None = None


class _Substitution:
    """A substitution without a source: the global constraint that its hypothesis implies
    its target, a list of basic events or a constant."""

    def __init__(self, container: _Container, node: ET.Element, hypothesis: ET.Element,
                 target: list[ET.Element] | bool) -> None:
        self.container = container
        self.node = node
        self.hypothesis = hypothesis
        self.target = target


# The first level of the factors of each model of common cause failure, and the function
# of `pylea.common_cause` computing it.
_CCF_MODELS = {"alpha-factor": (1, "alpha_factor"), "MGL": (2, "mgl"),
               "beta-factor": (None, "beta_factor"), "phi-factor": (1, "phi_factor")}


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
        self.groups: list[_Group] = []
        self.substitutions: list[_Substitution] = []
        self.trees: dict[str, _Tree] = {}
        # initiating events, their groups, consequences, their groups and rules, by name
        self.named: dict[str, dict[str, ET.Element]] = {
            "define-initiating-event": {}, "define-initiating-event-group": {},
            "define-consequence": {}, "define-consequence-group": {}, "define-rule": {},
            "define-alignment": {}}
        for node in root:
            if node.tag == "define-fault-tree":
                self._container("fault-tree", node, self.root)
            elif node.tag == "model-data":
                self._declarations(node, self.root, holder="model-data")
            elif node.tag == "define-event-tree":
                self._tree(node)
            elif node.tag in ("define-initiating-event", "define-initiating-event-group",
                              "define-consequence", "define-consequence-group",
                              "define-rule"):
                self._named(node)
            elif node.tag == "define-alignment":
                self._named(node)
            elif node.tag == "define-CCF-group":
                self._group(node, self.root)
            elif node.tag == "define-substitution":
                self._substitution(node, self.root)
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
            elif child.tag == "define-CCF-group" and holder is None:
                self._group(child, container)
            elif child.tag == "define-substitution" and holder is None:
                self._substitution(child, container)
            elif child.tag in ("label", "attributes"):
                continue
            else:
                raise ValueError(f"{self.source.at(child)}: {child.tag!r} is not a declaration "
                                 f"of {container.shown()}")

    def _tree(self, node: ET.Element) -> None:
        at = self.source.at(node)
        name = node.get("name")
        if not name:
            raise ValueError(f"{at}: define-event-tree without a name")
        if name in self.trees:
            raise ValueError(f"{at}: the event tree {name!r} is defined twice")
        tree = _Tree(name, node)
        for child in _parts(node):
            if child.tag == "define-functional-event":
                tree.functional.add(child.get("name", ""))
            elif child.tag in ("define-sequence", "define-branch"):
                table = tree.sequences if child.tag == "define-sequence" else tree.branches
                key = child.get("name")
                if not key or key in table:
                    raise ValueError(f"{self.source.at(child)}: {child.tag} without a name, "
                                     "or with a name given twice")
                table[key] = child
            elif child.tag == "initial-state":
                tree.initial = child
            else:
                raise ValueError(f"{self.source.at(child)}: {child.tag!r} is not part of an "
                                 "event tree")
        if tree.initial is None:
            raise ValueError(f"{at}: event tree {name!r} has no initial-state")
        self.trees[name] = tree

    def _named(self, node: ET.Element) -> None:
        name = node.get("name")
        table = self.named[node.tag]
        if not name or name in table:
            raise ValueError(f"{self.source.at(node)}: {node.tag} without a name, or with a "
                             "name given twice")
        table[name] = node

    def _group(self, node: ET.Element, container: _Container) -> None:
        at = self.source.at(node)
        name, model = node.get("name"), node.get("model")
        if not name:
            raise ValueError(f"{at}: define-CCF-group without a name")
        if model not in _CCF_MODELS:
            raise ValueError(f"{at}: the model {model!r} of a common cause group is none of "
                             + ", ".join(_CCF_MODELS))
        members_node = node.find("members")
        distribution = node.find("distribution")
        factors_node = node.find("factors")
        single = node.find("factor")
        if members_node is None or distribution is None or (factors_node is None
                                                              and single is None):
            raise ValueError(f"{at}: a common cause group holds members, a distribution "
                             "and factors")
        factors = list(factors_node) if factors_node is not None else []
        if single is not None and factors_node is None:
            factors = [single]
        members = []
        for ref in members_node:
            if ref.tag != "basic-event" or not ref.get("name"):
                raise ValueError(f"{self.source.at(ref)}: a member of a common cause group is "
                                 "a basic event")
            members.append(ref)
        if len({r.get("name") for r in members}) != len(members):
            raise ValueError(f"{at}: a member of common cause group {name!r} is listed twice")
        if len(members) < 2:
            raise ValueError(f"{at}: common cause group {name!r} has fewer than 2 members")
        elements = []
        for ref in members:
            element = _Element("basic-event", ref.get("name", ""), container,
                               container.public, ref)
            key = (container.path, "event", element.name)
            if key in self.declared or (element.public and
                                        ("event", element.name) in self.public):
                raise ValueError(f"{self.source.at(ref)}: {element.name!r} is a member of "
                                 f"common cause group {name!r} and defined again; the group "
                                 "defines its members")
            self.declared[key] = element
            container.elements.append(element)
            if element.public:
                self.public[("event", element.name)] = element
            elements.append(element)
        group = _Group(name, model, container, node, elements, distribution, factors)
        for element in elements:
            element.ccf = group
        self.groups.append(group)

    def _substitution(self, node: ET.Element, container: _Container) -> None:
        at = self.source.at(node)
        if node.find("source") is not None:
            raise ValueError(f"{at}: a substitution with a source removes events from minimal "
                             "cut sets, which, in the format's words, cannot be interpreted "
                             "with a Boolean logic; it is not read")
        hypothesis, target = node.find("hypothesis"), node.find("target")
        if hypothesis is None or target is None or len(_parts(hypothesis)) != 1:
            raise ValueError(f"{at}: a substitution holds a hypothesis, one formula, and a "
                             "target")
        parts = _parts(target)
        if len(parts) == 1 and parts[0].tag in ("constant", "bool"):
            value = parts[0].get("value")
            if value not in ("true", "false"):
                raise ValueError(f"{at}: the target constant {value!r} is neither true nor "
                                 "false")
            goal: list[ET.Element] | bool = value == "true"
        elif parts and all(p.tag == "basic-event" for p in parts):
            goal = parts
        else:
            raise ValueError(f"{at}: a substitution's target is basic events or a constant")
        self.substitutions.append(_Substitution(container, node, _parts(hypothesis)[0], goal))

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
        if earlier is not None and earlier.ccf is not None:
            raise ValueError(f"{self.source.at(node)}: {name!r} is a member of common cause "
                             f"group {earlier.ccf.name!r} and defined again; the group "
                             "defines its members")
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
            if other is not None and other.ccf is not None:
                raise ValueError(f"{self.source.at(node)}: {name!r} is a member of common "
                                 f"cause group {other.ccf.name!r} and defined again; the "
                                 "group defines its members")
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

class _Variable:
    """A value of the generated PP that depends on draws: the source text of a Python
    expression, whether it needs parentheses as an operand, and an interval holding every
    value, by interval arithmetic as Pylea computes ranges; `boolean` for a `Bool`."""

    __slots__ = ("text", "compound", "low", "high", "boolean")

    def __init__(self, text: str, low: float = -math.inf, high: float = math.inf,
                 compound: bool = False, boolean: bool = False) -> None:
        self.text = text
        self.compound = compound
        self.low = low
        self.high = high
        self.boolean = boolean

    def operand(self) -> str:
        return f"({self.text})" if self.compound else self.text


def _operand(x: Any) -> str:
    """The source text of `x`, a number or a `_Variable`, as an operand."""
    if isinstance(x, _Variable):
        return x.operand()
    if isinstance(x, bool):
        return repr(x)
    text = repr(x) if isinstance(x, int) else repr(float(x))
    return f"({text})" if text.startswith("-") else text


def _argument(x: Any) -> str:
    """The source text of `x`, a number or a `_Variable`, as an argument of a call."""
    if isinstance(x, _Variable):
        return x.text
    return repr(x) if isinstance(x, (bool, int)) else repr(float(x))


def _bounds(x: Any) -> tuple[float, float]:
    if isinstance(x, _Variable):
        return x.low, x.high
    return float(x), float(x)


def _add(a: float, b: float) -> float:
    """`a + b`, an infinite operand winning over a finite one."""
    if math.isinf(a) or math.isinf(b):
        return a if math.isinf(a) else b
    return a + b


def _times(a: float, b: float) -> float:
    """`a * b`, with 0 times an infinity being 0, as for bounds of products."""
    return 0.0 if a == 0.0 or b == 0.0 else a * b


def _sum_range(xs: list) -> tuple[float, float]:
    low = high = 0.0
    for x in xs:
        lo, hi = _bounds(x)
        low, high = _add(low, lo), _add(high, hi)
    return low, high


def _product_range(xs: list) -> tuple[float, float]:
    low = high = 1.0
    for x in xs:
        lo, hi = _bounds(x)
        corners = [_times(a, b) for a in (low, high) for b in (lo, hi)]
        low, high = min(corners), max(corners)
    return low, high


def _data_type(low: float, high: float) -> str:
    """The narrowest continuous type holding ``[low, high]``."""
    if low >= 0.0 and high <= 1.0:
        return "Probability"
    return "Rate" if low >= 0.0 else "Real"


# The image of each function of the format that a `map` computes on a variable, from the
# interval of its argument.
_IMAGES: dict[str, Callable[[float, float], tuple[float, float]]] = {
    "abs": lambda lo, hi: (0.0 if lo <= 0.0 <= hi else min(abs(lo), abs(hi)),
                           max(abs(lo), abs(hi))),
    "acos": lambda lo, hi: (0.0, math.pi), "asin": lambda lo, hi: (-math.pi / 2, math.pi / 2),
    "atan": lambda lo, hi: (-math.pi / 2, math.pi / 2), "cos": lambda lo, hi: (-1.0, 1.0),
    "sin": lambda lo, hi: (-1.0, 1.0), "tanh": lambda lo, hi: (-1.0, 1.0),
    "cosh": lambda lo, hi: (1.0, math.inf), "sinh": lambda lo, hi: (-math.inf, math.inf),
    "tan": lambda lo, hi: (-math.inf, math.inf),
    "log10": lambda lo, hi: (-math.inf, math.log10(hi) if 0 < hi < math.inf else math.inf),
    "sqrt": lambda lo, hi: (0.0, math.sqrt(hi) if hi < math.inf else math.inf),
    "ceil": lambda lo, hi: (math.ceil(lo) if lo > -math.inf else lo,
                            math.ceil(hi) if hi < math.inf else hi),
    "floor": lambda lo, hi: (math.floor(lo) if lo > -math.inf else lo,
                             math.floor(hi) if hi < math.inf else hi),
}
_Z95 = NormalDist().inv_cdf(0.95)


class _Scope:
    """One drawing subroutine being written: its statements, its identifiers, and the
    value in it of each parameter whose value is a variable."""

    def __init__(self, reserved: tuple[str, ...]) -> None:
        self.names = Names(reserved=reserved)
        self.statements: list[str] = []
        self.parameters: dict[_Element, Any] = {}
        self.varies = False          # whether it computes a variable
        # the parameters read from the record `Parameters`, and whether one was read
        self.prefilled: set[_Element] = set()
        self.reads = False
        self._hints: dict[str, int] = {}

    def fresh(self, hint: str) -> str:
        """An identifier from `hint` that this scope has not given before."""
        n = self._hints.get(hint, 0) + 1
        self._hints[hint] = n
        return self.names.claim(hint if n == 1 else f"{hint}_{n}", "variable")

    def bind(self, hint: str, value: _Variable) -> _Variable:
        """`value` computed once, as a statement binding it to an identifier from
        `hint`, and that identifier."""
        self.varies = True
        ident = self.fresh(hint)
        self.statements.append(f"    {ident} = {value.text}")
        return _Variable(ident, value.low, value.high, boolean=value.boolean)


class _Expressions:
    """The values of the model's expressions: numbers, and, where deviates are drawn,
    variables of the generated PP, written into the `_Scope` of the drawing subroutine
    being written."""

    def __init__(self, model: _Model, deviates: str | None, mission_time: float | None):
        self.model = model
        self.deviates = deviates
        self.mission_time = mission_time
        # parameters whose value is a number
        self.numbers: dict[_Element, Any] = {}
        self.scope: _Scope | None = None
        self.uses: set[str] = set()         # what the generated module imports
        self.classes: list[str] = []        # classes of bins of drawn histograms
        self.namer: Names | None = None     # the identifiers of the generated module
        # while a path of an event tree is walked: the names of its initiating event and the
        # groups holding it, and the states of the functional events so far
        self.path: tuple[set[str], dict[str, str]] | None = None
        self._pending: list[_Element] = []
        self._varies: dict[_Element, bool] = {}
        self._closures: dict[_Element, set[_Element]] = {}

    # which values are variables ---------------------------------------------------------

    def varies(self, element: _Element) -> bool:
        """Whether the value of the parameter or basic event `element` depends on a
        draw."""
        if element not in self._varies:
            if element in self._pending:
                self._cycle(element)
            self._pending.append(element)
            try:
                node = _single_expression(element.node, self.model.source)
                self._varies[element] = self.depends(node, element.container)
            finally:
                self._pending.pop()
        return self._varies[element]

    def depends(self, node: ET.Element, inside: _Container) -> bool:
        if node.tag in _DEVIATES or node.tag == "histogram":
            return self.deviates == "drawn"
        if node.tag == "parameter":
            return self.varies(self.model.resolve(node.get("name", ""), "parameter",
                                                  inside, node))
        return any(self.depends(c, inside) for c in node
                   if c.tag not in ("label", "attributes"))

    def reads(self, element: _Element) -> list[_Element]:
        """The parameters whose values are variables that the expression of `element`
        names."""
        return self.reads_in([_single_expression(element.node, self.model.source)],
                             element.container)

    def reads_in(self, nodes: list[ET.Element], inside: _Container) -> list[_Element]:
        """The parameters whose values are variables that the expressions `nodes`, read
        from inside `inside`, name."""
        found: list[_Element] = []

        def walk(node: ET.Element) -> None:
            if node.tag == "parameter":
                p = self.model.resolve(node.get("name", ""), "parameter", inside, node)
                if self.varies(p) and p not in found:
                    found.append(p)
            for c in node:
                walk(c)
        for node in nodes:
            walk(node)
        return found

    def closure(self, element: _Element) -> set[_Element]:
        """Every parameter the expression of `element` reads, at any depth."""
        if element not in self._closures:
            self._closures[element] = set()     # cycles are refused when values are read
            self._closures[element] = self.closure_in(
                [_single_expression(element.node, self.model.source)], element.container)
        return self._closures[element]

    def closure_in(self, nodes: list[ET.Element], inside: _Container) -> set[_Element]:
        """Every parameter the expressions `nodes`, read from inside `inside`, read, at any
        depth."""
        found: set[_Element] = set()
        for node in nodes:
            for reference in node.iter("parameter"):
                q = self.model.resolve(reference.get("name", ""), "parameter", inside,
                                       reference)
                found.add(q)
                found |= self.closure(q)
        return found

    def _cycle(self, element: _Element) -> None:
        cycle = self._pending[self._pending.index(element):] + [element]
        raise ValueError(f"{self.model.source.at(element.node)}: the parameters "
                         + " -> ".join(repr(".".join(p.path)) for p in cycle)
                         + " are defined in terms of each other")

    # values -------------------------------------------------------------------------------

    def parameter(self, element: _Element) -> Any:
        """The value of the parameter `element`: its value in the scope being written,
        where it has one (read from the record `Parameters`, or set on a path); otherwise
        a number, or the variable computing it in that scope."""
        if self.scope is not None and element in self.scope.parameters:
            if element in self.scope.prefilled:
                self.scope.reads = True
            return self.scope.parameters[element]
        if not self.varies(element):
            if element not in self.numbers:
                if element in self._pending:
                    self._cycle(element)
                self._pending.append(element)
                try:
                    self.numbers[element] = self.value(
                        _single_expression(element.node, self.model.source),
                        element.container, element.name)
                finally:
                    self._pending.pop()
            return self.numbers[element]
        assert self.scope is not None
        if element not in self.scope.parameters:
            # a parameter of this scope's own container, computed here once
            value = self.value(_single_expression(element.node, self.model.source),
                               element.container, element.name)
            if not isinstance(value, _Variable):
                raise AssertionError(element.shown())
            # a draw is bound already, to an identifier named after the parameter
            bound = not value.compound and value.text in self.scope.names.identifiers()
            self.scope.parameters[element] = (value if bound else
                                              self.scope.bind(element.name, value))
        return self.scope.parameters[element]

    def value(self, node: ET.Element, inside: _Container, hint: str) -> Any:
        """The value of the expression `node`, read from inside `inside`: a number, or a
        `_Variable` whose draws are bound to identifiers named after `hint`."""
        tag = node.tag
        at = self.model.source.at(node)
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
        if tag == "if":
            parts = _parts(node)
            if len(parts) != 3:
                raise ValueError(f"{at}: if takes a condition, a value and another value")
            condition = self.value(parts[0], inside, hint)
            if not isinstance(condition, _Variable):
                return self.value(parts[1] if condition else parts[2], inside, hint)
            return self._selected(condition, self.value(parts[1], inside, hint),
                                  self.value(parts[2], inside, hint))
        if tag == "switch":
            parts = _parts(node)
            if not parts or parts[-1].tag == "case":
                raise ValueError(f"{at}: switch ends with the value of no case")
            result = self.value(parts[-1], inside, hint)
            for case in reversed(parts[:-1]):
                pair = _parts(case)
                if case.tag != "case" or len(pair) != 2:
                    raise ValueError(f"{self.model.source.at(case)}: a case of switch holds "
                                     "a condition and a value")
                condition = self.value(pair[0], inside, hint)
                if isinstance(condition, _Variable):
                    result = self._selected(condition, self.value(pair[1], inside, hint),
                                            result)
                elif condition:
                    result = self.value(pair[1], inside, hint)
            return result
        if tag in _DEVIATES or tag == "histogram":
            return self._deviate(node, inside, hint)
        if tag == "periodic-test":
            raise ValueError(f"{at}: periodic-test is not read: the format calls its "
                             "definition tentative")
        if tag == "extern-function":
            raise ValueError(f"{at}: extern-function calls code outside the model, which is "
                             "not read")
        if tag in ("test-initiating-event", "test-functional-event"):
            if self.path is None:
                raise ValueError(f"{at}: {tag} is meaningful only in an event tree")
            initiating, states = self.path
            name = node.get("name", "")
            if tag == "test-initiating-event":
                return name in initiating
            return states.get(name) == node.get("state")
        args = [self.value(c, inside, hint) for c in _parts(node)]
        if tag in _NUMERICAL:
            arity, function = _NUMERICAL[tag]
            _arity(tag, args, arity, at)
            if not any(isinstance(a, _Variable) for a in args):
                try:
                    return function(*args)
                except (ValueError, ZeroDivisionError, OverflowError) as exc:
                    raise ValueError(f"{at}: {tag} of {args}: {exc}") from None
            return self._numerical(tag, args, at)
        if tag in _BOOLEAN:
            arity, function = _BOOLEAN[tag]
            _arity(tag, args, arity, at)
            if not any(isinstance(a, _Variable) for a in args):
                return function(*args)
            return self._boolean(tag, args)
        if tag == "exponential":
            _arity(tag, args, (2, 2), at)
            rate, t = args
            if not any(isinstance(a, _Variable) for a in args):
                return -math.expm1(-rate * t)
            self.uses.add("exp")
            return _Variable(f"1 - exp(-{_operand(self._numerical('mul', [rate, t], at))})",
                             0.0, 1.0, compound=True)
        if tag == "GLM":
            _arity(tag, args, (4, 4), at)
            if not any(isinstance(a, _Variable) for a in args):
                return _glm(*args)
            self.uses.update(("glm", "math"))
            return self._map(tag, "glm", args, at, low=0.0, high=1.0)
        if tag == "Weibull":
            _arity(tag, args, (4, 4), at)
            if not any(isinstance(a, _Variable) for a in args):
                return _weibull(*args)
            self.uses.update(("weibull", "math"))
            return self._map(tag, "weibull", args, at, low=0.0, high=1.0)
        raise ValueError(f"{at}: {tag!r} is not an expression of the format")

    # operations on variables -------------------------------------------------------------

    def _numerical(self, tag: str, args: list, at: str) -> _Variable:
        texts = [_operand(a) for a in args]
        if tag == "neg":
            low, high = _bounds(args[0])
            return _Variable(f"-{texts[0]}", -high, -low)
        if tag == "add":
            return _Variable(" + ".join(texts), *_sum_range(args), compound=True)
        if tag == "sub":
            low, high = _bounds(args[0])
            for a in args[1:]:
                lo, hi = _bounds(a)
                low, high = _add(low, -hi), _add(high, -lo)
            return _Variable(" - ".join(texts), low, high, compound=True)
        if tag == "mul":
            return _Variable(" * ".join(texts), *_product_range(args), compound=True)
        if tag == "div":
            low, high = _product_range(args[1:])
            if low <= 0.0 <= high:
                return _Variable(" / ".join(texts), compound=True)
            corners = [_times(a, 1 / b) for a in _bounds(args[0]) for b in (low, high)]
            return _Variable(" / ".join(texts), min(corners), max(corners), compound=True)
        if tag == "mean":
            low, high = _sum_range(args)
            n = len(args)
            return _Variable(f"({' + '.join(texts)}) / {n}", low / n, high / n,
                             compound=True)
        if tag in ("exp", "log"):
            self.uses.add(tag)
            low, high = _bounds(args[0])
            if tag == "exp":
                return _Variable(f"exp({_argument(args[0])})",
                                 math.exp(low) if low > -math.inf else 0.0,
                                 math.exp(high) if high < math.inf else math.inf)
            if low <= 0.0:
                raise ValueError(f"{at}: log of a value that can be {low}, not positive")
            return _Variable(f"log({_argument(args[0])})", math.log(low),
                             math.log(high) if high < math.inf else math.inf)
        if tag in ("min", "max"):
            self.uses.add("minimum" if tag == "min" else "maximum")
            function = "minimum" if tag == "min" else "maximum"
            text = texts[0]
            for t in texts[1:]:
                text = f"{function}({text}, {t})"
            bounds = [_bounds(a) for a in args]
            pick = min if tag == "min" else max
            return _Variable(text, pick(b[0] for b in bounds), pick(b[1] for b in bounds))
        if tag == "pow":
            base, exponent = args
            if (not isinstance(exponent, _Variable) and float(exponent).is_integer()
                    and 1 <= exponent <= 8):
                return self._numerical("mul", [base] * int(exponent), at)
            low, high = _bounds(base)
            return self._map(tag, "math.pow", args, at,
                             low=0.0 if low >= 0.0 else -math.inf, high=math.inf)
        if tag == "mod":
            divisor = max(abs(b) for b in _bounds(args[1]))
            return self._map(tag, "math.fmod", args, at, low=-divisor, high=divisor)
        if tag == "pi":
            return _Variable(repr(math.pi), math.pi, math.pi)
        image = _IMAGES[tag](*_bounds(args[0]))
        return self._map(tag, f"math.{tag}", args, at, low=image[0], high=image[1])

    def _map(self, tag: str, function: str, args: list, at: str, low: float,
             high: float) -> _Variable:
        """The function named `function` of `args`, at least one a variable, as a `map`
        recorded in the PP, of the type that ``[low, high]`` gives: the variables are
        passed to it in their positions, the numbers written in place."""
        variables = [a for a in args if isinstance(a, _Variable)]
        if any(v.boolean for v in variables):
            raise ValueError(f"{at}: {tag} of a condition")
        if function.startswith("math."):
            self.uses.add("math")
        if len(variables) == len(args):
            body = function
        else:
            names = iter(f"x{i}" for i in range(len(variables)))
            call = ", ".join(next(names) if isinstance(a, _Variable) else _argument(a)
                             for a in args)
            body = (f"lambda {', '.join(f'x{i}' for i in range(len(variables)))}: "
                    f"{function}({call})")
        others = "".join(f", {v.text}" for v in variables[1:])
        kind = _data_type(low, high)
        self.uses.add(kind)
        return _Variable(f"{variables[0].operand()}.map({body}{others}, data_type={kind})",
                         low, high)

    def _boolean(self, tag: str, args: list) -> _Variable:
        texts = [_operand(a) for a in args]
        if tag in ("and", "or", "not"):
            if not all(isinstance(a, _Variable) and a.boolean or isinstance(a, bool)
                       for a in args):
                raise ValueError(f"{tag} of a number that is not a truth value")
            if tag == "not":
                return _Variable(f"~{texts[0]}", boolean=True)
            joined = (" & " if tag == "and" else " | ").join(texts)
            return _Variable(joined, compound=True, boolean=True)
        a, b = args
        if tag in ("eq", "df"):
            self.uses.add("Bool")
            left = a if isinstance(a, _Variable) else b
            right = b if left is a else a
            operator = "==" if tag == "eq" else "!="
            text = (f"{left.operand()}.map(lambda x, y: x {operator} y, {_operand(right)}, "
                    "data_type=Bool)")
            return _Variable(text, boolean=True)
        # comparisons with the variable on the left, the only side Pylea compares on
        if isinstance(a, _Variable):
            text = {"lt": f"{texts[0]} < {texts[1]}", "gt": f"{texts[0]} > {texts[1]}",
                    "leq": f"{texts[0]} <= {texts[1]}",
                    "geq": f"~({texts[0]} < {texts[1]})"}[tag]
        else:
            text = {"lt": f"{texts[1]} > {texts[0]}", "gt": f"{texts[1]} < {texts[0]}",
                    "leq": f"~({texts[1]} < {texts[0]})",
                    "geq": f"{texts[1]} <= {texts[0]}"}[tag]
        return _Variable(text, compound=True, boolean=True)

    def _selected(self, condition: _Variable, yes: Any, no: Any) -> _Variable:
        """The value `yes` where `condition` holds and `no` otherwise."""
        if not condition.boolean:
            raise ValueError("if or switch on a value that is not a truth value")
        self.uses.add("Real")
        values = [v.text if isinstance(v, _Variable) else f"Real.const({_operand(v)})"
                  for v in (yes, no)]
        low = min(_bounds(yes)[0], _bounds(no)[0])
        high = max(_bounds(yes)[1], _bounds(no)[1])
        return _Variable(f"{condition.operand()}.match({{True: {values[0]}, "
                         f"False: {values[1]}}})", low, high)

    # deviates -------------------------------------------------------------------------------

    def _deviate(self, node: ET.Element, inside: _Container, hint: str) -> Any:
        at = self.model.source.at(node)
        if self.deviates is None:
            raise ValueError(f"{at}: the model has random deviates; pass deviates='mean' for "
                             "their means, the format's regular context, or deviates='drawn' "
                             "for draws")
        if node.tag == "histogram":
            return self._histogram(node, inside, hint)
        args = [self.value(c, inside, hint) for c in _parts(node)]
        arity, mean = _DEVIATES[node.tag]
        if len(args) not in arity:
            raise ValueError(f"{at}: {node.tag} takes {' or '.join(map(str, arity))} "
                             f"arguments; got {len(args)}")
        if self.deviates == "mean":
            if any(isinstance(a, _Variable) for a in args):
                raise AssertionError(at)     # every value is a number under "mean"
            return mean(*args)
        assert self.scope is not None
        numbers = not any(isinstance(a, _Variable) for a in args)
        tag = node.tag
        if tag == "beta-deviate":
            if not numbers:
                raise ValueError(f"{at}: a beta deviate whose shapes are variables is a prior "
                                 "with variable arguments, which the language does not have")
            a, b = args
            self.uses.add("Probability")
            return self.scope.bind(hint, _Variable(
                f"Probability.beta({_operand(a)}, {_operand(b)})", 0.0, 1.0))
        if tag == "gamma-deviate":
            k, theta = args
            if isinstance(k, _Variable):
                raise ValueError(f"{at}: a gamma deviate whose shape is a variable is a prior "
                                 "with variable arguments, which the language does not have")
            self.uses.add("Rate")
            if not isinstance(theta, _Variable):
                return self.scope.bind(hint, _Variable(
                    f"Rate.gamma({_operand(k)}, {_operand(1 / theta)})", 0.0, math.inf))
            unit = self.scope.bind(hint, _Variable(f"Rate.gamma({_operand(k)}, 1.0)",
                                                   0.0, math.inf))
            return self._numerical("mul", [theta, unit], at)
        if tag == "uniform-deviate":
            low, high = args
            self.uses.add("Real")
            if numbers:
                return self.scope.bind(hint, _Variable(
                    f"Real.uniform({_operand(low)}, {_operand(high)})", float(low),
                    float(high)))
            unit = self.scope.bind(hint, _Variable("Real.uniform(0.0, 1.0)", 0.0, 1.0))
            width = self._numerical("sub", [high, low], at)
            return self._numerical("add", [low, self._numerical("mul", [width, unit], at)],
                                   at)
        if tag == "normal-deviate":
            m, s = args
            self.uses.add("Real")
            if numbers:
                return self.scope.bind(hint, _Variable(
                    f"Real.normal({_operand(m)}, {_operand(s)})"))
            unit = self.scope.bind(hint, _Variable("Real.normal(0.0, 1.0)"))
            return self._numerical("add", [m, self._numerical("mul", [s, unit], at)], at)
        # lognormal: by its mean, error factor and level, or by mu and sigma of its logarithm
        if len(args) == 2:
            mu, sigma = args
        else:
            mean_value, factor, level = args
            if isinstance(level, _Variable):
                raise ValueError(f"{at}: the level of a lognormal deviate must be a number")
            z = NormalDist().inv_cdf(float(level))
            if not isinstance(mean_value, _Variable) and not isinstance(factor, _Variable):
                if not factor > 1:
                    raise ValueError(f"{at}: a lognormal deviate's error factor must be above "
                                     "1")
                sigma = math.log(factor) / z
                self.uses.add("Rate")
                return self.scope.bind(hint, _Variable(
                    f"Rate.lognormal({_operand(mean_value * math.exp(-sigma * sigma / 2))}, "
                    f"{_operand(factor ** (_Z95 / z))})", 0.0, math.inf))
            if isinstance(factor, _Variable):
                self.uses.add("log")
                sigma = self._numerical("div", [_Variable(f"log({factor.operand()})"), z],
                                        at)
            else:
                sigma = math.log(factor) / z
            if isinstance(mean_value, _Variable) or isinstance(sigma, _Variable):
                half = self._numerical("mul", [sigma, sigma, 0.5], at) \
                    if isinstance(sigma, _Variable) else sigma * sigma / 2
                logged = (self._numerical("log", [mean_value], at)
                          if isinstance(mean_value, _Variable) else math.log(mean_value))
                mu = self._numerical("sub", [logged, half], at) \
                    if isinstance(logged, _Variable) or isinstance(half, _Variable) \
                    else logged - half
            else:
                mu = math.log(mean_value) - sigma * sigma / 2
        self.uses.add("Rate")
        if not isinstance(mu, _Variable) and not isinstance(sigma, _Variable):
            if not sigma > 0:
                raise ValueError(f"{at}: a lognormal deviate with no spread")
            return self.scope.bind(hint, _Variable(
                f"Rate.lognormal({_operand(math.exp(mu))}, {_operand(math.exp(_Z95 * sigma))})",
                0.0, math.inf))
        self.uses.update(("Real", "exp"))
        unit = self.scope.bind(hint, _Variable("Real.normal(0.0, 1.0)"))
        exponent = self._numerical("add", [mu, self._numerical("mul", [sigma, unit], at)], at)
        return self._numerical("exp", [exponent], at)

    def _histogram(self, node: ET.Element, inside: _Container, hint: str) -> Any:
        at = self.model.source.at(node)
        parts = _parts(node)
        if len(parts) < 2:
            raise ValueError(f"{at}: a histogram has a lower bound and at least one bin")
        edges = [self.value(parts[0], inside, hint)]
        values = []
        for b in parts[1:]:
            pair = _parts(b)
            if b.tag != "bin" or len(pair) != 2:
                raise ValueError(f"{self.model.source.at(b)}: a bin holds an upper bound and "
                                 "a value")
            edges.append(self.value(pair[0], inside, hint))
            values.append(self.value(pair[1], inside, hint))
        if any(isinstance(e, _Variable) for e in edges):
            raise ValueError(f"{at}: the bounds of a histogram's bins must be numbers")
        widths = [b - a for a, b in zip(edges, edges[1:])]
        if any(w <= 0 for w in widths):
            raise ValueError(f"{at}: the upper bounds of a histogram's bins must increase")
        total = edges[-1] - edges[0]
        if self.deviates == "mean":
            return sum(w * v for w, v in zip(widths, values)) / total
        assert self.scope is not None
        assert self.namer is not None
        name = self.namer.claim("Bins", "class")
        self.classes += ["", "", f"class {name}(Enum):",
                         f"    elements = tuple(range({len(values)}))"]
        self.uses.update(("Enum", "Real"))
        chosen = self.scope.bind(hint + "_bin", _Variable(
            f"{name}.random([{', '.join(_operand(w / total) for w in widths)}])"))
        cases = ", ".join(f"{i}: {v.text if isinstance(v, _Variable) else f'Real.const({_operand(v)})'}"
                          for i, v in enumerate(values))
        low = min(_bounds(v)[0] for v in values)
        high = max(_bounds(v)[1] for v in values)
        return self.scope.bind(hint, _Variable(f"{chosen.text}.match({{{cases}}})", low,
                                               high))


def _parts(node: ET.Element) -> list[ET.Element]:
    """The children of `node` that are not its label or attributes."""
    return [c for c in node if c.tag not in ("label", "attributes")]


def _glm(gamma: float, rate: float, mu: float, t: float) -> float:
    """The format's `GLM`: failure on demand `gamma`, failure rate `rate`, repair rate
    `mu`, at time `t`."""
    total = rate + mu
    if total == 0:
        return gamma
    return rate / total - (rate - gamma * total) / total * math.exp(-total * t)


def _weibull(alpha: float, beta: float, t0: float, t: float) -> float:
    """The format's `Weibull`: scale `alpha`, shape `beta`, time shift `t0`, at time
    `t`."""
    if t <= t0:
        return 0.0
    return -math.expm1(-(((t - t0) / alpha) ** beta))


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
        events = model.elements("basic-event") + model.elements("house-event")
        self.position = {e: i for i, e in enumerate(events)}
        # the gates, each after those it reads; per gate, the class of the gates equal to
        # it; per class, its gates and the gate whose formula computes it
        self.order = self.ordered(self.gates, lambda g: [r for r in self.reads[g]
                                                         if r.kind == "gate"])
        self.equal, self.first, self.naming = self.classes(self.order, lambda g: (
            _single_formula(g.node, model.source), g.container))
        self.members: dict[int, list[_Element]] = {}
        for g in self.order:
            self.members.setdefault(self.equal[g], []).append(g)

    @staticmethod
    def ordered(gates: list[_Element], reads: Callable[[_Element], list[_Element]]
                ) -> list[_Element]:
        """`gates`, each after the gates of `gates` it `reads`."""
        keys = {g: ".".join(g.path) for g in gates}
        by_key = {k: g for g, k in keys.items()}
        return [by_key[k] for k in topological_order(
            list(by_key), {keys[g]: [keys[r] for r in reads(g)] for g in gates})]

    def classes(self, order: list[_Element],
                formula: Callable[[_Element], tuple[ET.Element, _Container]]
                ) -> tuple[dict[_Element, int], dict[int, _Element], set[_Element]]:
        """Per gate of `order`, which lists each after the gates it reads, the class of
        the gates equal to it, its formula and the container it is read from given by
        `formula`; per class the first gate whose formula computes it; and the gates whose
        formulas only name another gate.

        Two gates are equal where their formulas are, read with the names resolved: the
        same connective, with the same ``min`` and ``max``, over the same basic events,
        house events, constants and equal gates, whatever the order of the arguments of a
        connective that is symmetric in them; ``and`` or ``or`` of one argument, and a
        reference to one gate, being that argument."""
        interned: dict[tuple, int] = {}
        equal: dict[_Element, int] = {}
        first: dict[int, _Element] = {}
        naming: set[_Element] = set()
        for g in order:
            key = self.canonical(*formula(g), lambda r: ("gate", equal[r]))
            if key[0] == "gate":
                equal[g] = key[1]
                naming.add(g)
            else:
                equal[g] = interned.setdefault(key, len(interned))
                first.setdefault(equal[g], g)
        return equal, first, naming

    def canonical(self, node: ET.Element, inside: _Container,
                  gate: Callable[[_Element], tuple]) -> tuple:
        """The formula `node`, read from inside `inside`, as a value that equal formulas
        share (`classes` says which are equal), each gate it reads given by `gate`."""
        tag = node.tag
        if tag in _EVENTS or tag == "event":
            element = self.model.resolve(node.get("name", ""), "event", inside, node)
            if element.kind == "gate":
                return gate(element)
            return (element.kind, self.position[element])
        if tag == "constant":
            return ("constant", node.get("value", ""))
        args = [self.canonical(c, inside, gate) for c in _parts(node)]
        if tag in ("and", "or") and len(args) == 1:
            return args[0]
        if tag in _SYMMETRIC:
            args.sort()
        return (tag, node.get("min", ""), node.get("max", ""), tuple(args))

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
        # the fields of the records, a namespace of their own
        self.field_names = Names(reserved=("count", "index"))
        self.fields: dict[_Element, str] = dict(zip(
            self.basic + self.house,
            self.field_names.claim_all(_qualified(e) for e in self.basic + self.house)))
        # Containers written as one subroutine with their parent, where their gates and
        # the parent's read each other in a cycle.
        self.inlined: set[_Container] = set()
        self.outputs: dict[_Container, list[_Element]] = {}
        self.inputs: dict[_Container, list[_Element]] = {}
        # per container, the names of its logic and its drawing subroutines
        self.subroutine: dict[_Container, str] = {}
        self.drawing: dict[_Container, str] = {}
        self.constrained = False
        # gates read by event trees, which their fault trees return
        self.external: set[_Element] = set()
        # The classes of equal gates that `shared_gates` computes, each after those it
        # reads, and their fields in `SharedGates`: the classes with gates computing them
        # (not only naming another gate) declared in two or more containers, and those
        # the gates computing them read.
        logic = self.logic
        pending = [k for k, members in logic.members.items()
                   if len({g.container for g in members if g not in logic.naming}) > 1]
        shared: set[int] = set()
        while pending:
            k = pending.pop()
            if k not in shared:
                shared.add(k)
                pending += [logic.equal[r] for r in logic.reads[logic.first[k]]
                            if r.kind == "gate"]
        order = [logic.equal[g] for g in logic.order
                 if logic.equal[g] in shared and logic.first[logic.equal[g]] is g]
        names = Names(reserved=("count", "index"))
        self.shared = dict(zip(order, names.claim_all(
            "_".join(logic.first[k].path) for k in order)))
        # per container, whether its subroutine reads `SharedGates`
        self.reads_shared: dict[_Container, bool] = {}

    # structure -----------------------------------------------------------------------------

    def _is_shared(self, gate: _Element) -> bool:
        """Whether `shared_gates` computes `gate`."""
        return self.logic.equal[gate] in self.shared

    def _needs(self, gate: _Element) -> list[_Element]:
        """The gates a container's subroutine computes `gate` from: none where it is
        shared; the gate computing its class where that is another one; otherwise those
        its formula reads that are not shared."""
        if self._is_shared(gate):
            return []
        if not self._computes(gate):
            return [self.logic.first[self.logic.equal[gate]]]
        return [r for r in self.logic.reads[gate]
                if r.kind == "gate" and not self._is_shared(r)]

    def _computes(self, gate: _Element) -> bool:
        """Whether `gate`'s formula computes its class of equal gates."""
        return self.logic.first[self.logic.equal[gate]] is gate

    def _computed(self) -> list[_Element]:
        """The gates the containers' subroutines compute: those not shared."""
        return [g for g in self.logic.gates if not self._is_shared(g)]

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
        holding = {self._owner(g) for g in self._computed()}
        return [c for c in self.model.containers
                if c not in self.inlined and c.kind in ("model", "fault-tree", "component")
                and (c.kind != "model" or c in holding)
                and any(h.within(c) for h in holding)]

    def _units(self, c: _Container) -> list[_Unit]:
        computed = self._computed()
        units = [_Unit(gate=g) for g in computed if self._owner(g) is c]
        for child in c.children:
            if child not in self.inlined and any(self._owner(g).within(child)
                                                 for g in computed):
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
        needed_by: dict[_Element, list[_Element]] = {g: [] for g in self.logic.gates}
        for g in self._computed():
            for r in self._needs(g):
                needed_by[r].append(g)
        for c in self._logic_containers():
            inside = [g for g in self._computed() if self._owner(g).within(c)]
            self.inputs[c] = list(dict.fromkeys(
                r for g in inside for r in self._needs(g) if not self._owner(r).within(c)))
            self.outputs[c] = [g for g in inside
                               if not self.logic.readers[g] or g in self.external
                               or any(not self._owner(r).within(c) for r in needed_by[g])]
            self.reads_shared[c] = any(
                self._is_shared(r) for g in inside if self._computes(g)
                for r in self.logic.reads[g] if r.kind == "gate")

    def _dependencies(self, c: _Container) -> tuple[list[_Unit], dict[str, list[str]]]:
        """The units of `c` and, by their keys, the units each reads."""
        units = self._units(c)
        computed = self._computed()
        parents: dict[str, list[str]] = {}
        for u in units:
            k = _unit_key(u)
            inside = ([u.gate] if u.gate is not None else
                      [g for g in computed if u.container is not None
                       and self._owner(g).within(u.container)])
            deps = []
            for g in inside:
                for r in self._needs(g):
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
        self.trees = _EventTrees(self)
        self.trees.plan()
        self._plan()
        self._plan_drawing()
        logic = self._logic_containers()
        for c in self.homes:
            self.drawing[c] = self.names.claim(_container_name(c) + "_events")
        for c in logic:
            self.subroutine[c] = self.names.claim(_container_name(c) if c.path else "model")
        tops = {g: self.names.claim("top_" + "_".join(g.path)) for g in self.logic.tops}
        self.trees.name()
        self.expressions.namer = self.names

        body: list[str] = []
        body += self._records()
        body += self._parameters()
        for c in self.homes:
            body += self._drawing(c)
        body += self._basic_events()
        body += self._shared()
        for c in sorted(logic, key=lambda c: -len(c.path)):
            body += self._logic(c)
        body += self._constraints()
        body += self.trees.classes()
        for g, name in tops.items():
            body += self._top(g, name)
            body += self.trees.aligned_top(g, name)
        body += self.trees.write()

        head: list[str] = []
        renamed = self.field_names.renamed() + self.names.renamed()
        if renamed:
            head.append("# Names in the file written differently here:")
            head += [f"#     {_quoted(original)} -> {ident}" for original, ident in renamed]
        uses = self.expressions.uses
        if "math" in uses:
            head.append("import math")
        head.append("from typing import NamedTuple")
        head.append("")
        continuous = [n for n in ("Probability", "Rate", "Real", "exp", "log", "maximum",
                                  "minimum") if n in uses]
        if continuous:
            head.append(f"from pylea.syntax.continuous import {', '.join(continuous)}")
        head.append("from pylea.syntax.dpp import DPP, Bool, at_least")
        if "Enum" in uses:
            head.append("from pylea.syntax.enum import Enum")
        head.append("from pylea.syntax.flip import flip")
        if self.pp:
            head.append("from pylea.syntax.pp import PP")
        library = [f for _, f in _CCF_MODELS.values() if f in uses]
        if library:
            head.insert(head.index("from typing import NamedTuple") + 2,
                        f"from pylea.common_cause import {', '.join(sorted(library))}")
        for helper in ("glm", "weibull"):
            if helper in uses:
                head += ["", ""] + _HELPERS[helper].splitlines()
        return "\n".join(head + self.expressions.classes + body)

    def _records(self) -> list[str]:
        out: list[str] = []
        for name, elements in (("BasicEvents", self.basic), ("HouseEvents", self.house)):
            if not elements:
                continue
            out += ["", "", f"class {name}(NamedTuple):"]
            for e in elements:
                comment = f"  # {_one_line(e.label)}" if e.label else ""
                out.append(f"    {self.fields[e]}: Bool{comment}")
        return out

    # the drawing of the basic events -------------------------------------------------------

    def _plan_drawing(self) -> None:
        """The drawn parameters that anything reads, which `parameters` draws once, and
        the containers whose drawing subroutines draw the basic events they declare."""
        ex = self.expressions
        for e in self.basic:
            if e.ccf is None and not _parts(e.node):
                raise ValueError(f"{self.model.source.at(e.node)}: basic event {e.name!r} "
                                 "has no expression, so no probability")
        pending = [p for e in self.basic for p in self._reads(e)] + self.trees.reads()
        needed: list[_Element] = []
        while pending:
            p = pending.pop(0)
            if p not in needed:
                needed.append(p)
                pending += ex.reads(p)
        self.needed = needed
        self.parameter_names = Names(reserved=("count", "index"))
        self.parameter_fields = dict(zip(needed, self.parameter_names.claim_all(
            _qualified(p) for p in needed)))
        self.homes = [c for c in self.model.containers
                      if any(e.kind == "basic-event" for e in c.elements)]
        self.reads_parameters = {c: any(self._reads(e) for e in c.elements
                                        if e.kind == "basic-event") for c in self.homes}
        self.ranges: dict[_Element, tuple[float, float]] = {}
        self.kinds: dict[_Container, str] = {}
        self.pp = bool(needed)

    def _parameters(self) -> list[str]:
        """The record `Parameters` and the program `parameters` drawing every drawn
        parameter once, in the order of what they read; nothing where there are none."""
        if not self.needed:
            return []
        ex = self.expressions
        scope = _Scope(_RESERVED + tuple(self.names.identifiers()))
        ex.scope = scope
        values = []
        for p in self.needed:
            value = ex.parameter(p)
            assert isinstance(value, _Variable)
            self.ranges[p] = (value.low, value.high)
            values.append(value.text)
        ex.scope = None
        fields = [f"    {self.parameter_fields[p]}: {_data_type(*self.ranges[p])}"
                  for p in self.needed]
        ex.uses.update(_data_type(*self.ranges[p]) for p in self.needed)
        return (["", "", "class Parameters(NamedTuple):"] + fields
                + ["", "", "@PP", "def parameters() -> Parameters:"] + scope.statements
                + [f"    return Parameters({', '.join(values)})"])

    def prefill(self, scope: _Scope, record: str = "p") -> None:
        """`scope` reading every drawn parameter from the record `record`."""
        for q in self.needed:
            low, high = self.ranges[q]
            scope.parameters[q] = _Variable(f"{record}.{self.parameter_fields[q]}", low, high)
            scope.prefilled.add(q)

    def _group_call(self, group: _Group, scope: _Scope, suffix: str = ""
                    ) -> dict[_Element, str]:
        """Each member of `group` and its identifier, bound by the call of the library's
        function of the group's model, written into `scope`; `suffix` tells apart the
        members of several calls in one body."""
        ex = self.expressions
        source = self.model.source
        start, function = _CCF_MODELS[group.model]
        m = len(group.members)
        hint = group.name
        total = ex.value(_single_expression(group.distribution, source), group.container,
                         hint + "_total")
        values = []
        for i, factor in enumerate(group.factors):
            at = source.at(factor)
            if factor.tag != "factor":
                raise ValueError(f"{at}: the factors of a common cause group are factor "
                                 "elements")
            level = factor.get("level")
            expected = m if start is None else start + i
            if level is not None and _integer(factor, "level", at) != expected:
                raise ValueError(f"{at}: the factor at position {i + 1} of common cause "
                                 f"group {group.name!r} ({group.model}) is of level "
                                 f"{expected}, not {level}")
            values.append(ex.value(_single_expression(factor, source), group.container,
                                   f"{hint}_factor_{expected}"))
        for value, what in [(total, "distribution")] + [(v, "factor") for v in values]:
            low, high = _bounds(value)
            if not (0.0 <= low and high <= 1.0) or (isinstance(value, _Variable)
                                                    and value.boolean):
                raise ValueError(f"{source.at(group.node)}: the {what} of common cause "
                                 f"group {group.name!r} has the range [{low}, {high}], not "
                                 "within [0, 1]")
        if start is None and len(values) != 1:
            raise ValueError(f"{source.at(group.node)}: a beta-factor group has one factor")
        ex.uses.add(function)
        names = scope.names.claim_all(self.fields[e] + suffix for e in group.members)
        members = "[" + ", ".join(repr(e.name) for e in group.members) + "]"
        arguments = [members, _argument(total)]
        arguments.append(_argument(values[0]) if start is None else
                         "[" + ", ".join(_argument(v) for v in values) + "]")
        if group.model == "alpha-factor":
            arguments.append('testing="non-staggered"')
        scope.statements.append(f"    {', '.join(names)} = {function}({', '.join(arguments)})"
                                f"  # common cause group {group.name}")
        if any(isinstance(v, _Variable) for v in [total] + values):
            scope.varies = True
        return dict(zip(group.members, names))

    def _reads(self, e: _Element) -> list[_Element]:
        """The drawn parameters that the drawing of `e` reads: those of its expression, or
        of its common cause group's distribution and factors."""
        if e.ccf is None:
            return self.expressions.reads(e)
        nodes = [_single_expression(n, self.model.source)
                 for n in [e.ccf.distribution] + e.ccf.factors]
        return self.expressions.reads_in(nodes, e.ccf.container)

    def _drawing(self, c: _Container) -> list[str]:
        ex = self.expressions
        scope = _Scope(_RESERVED + ("p",) + tuple(self.names.identifiers()))
        self.prefill(scope)
        ex.scope = scope
        flips = []
        varies = self.reads_parameters[c]
        members: dict[_Element, str] = {}
        for e in [e for e in self.basic if e.container is c]:
            if e.ccf is not None:
                if e not in members:
                    members.update(self._group_call(e.ccf, scope))
                flips.append(members[e])
                continue
            value = ex.value(_single_expression(e.node, self.model.source), e.container,
                             self.fields[e] + "_draw")
            ident = scope.names.claim(self.fields[e])
            comment = f"  # {_one_line(e.label)}" if e.label else ""
            scope.statements.append(f"    {ident} = flip({self._probability(e, value)})"
                                    f"{comment}")
            varies = varies or isinstance(value, _Variable)
            flips.append(ident)
        varies = varies or scope.varies
        self.kinds[c] = "PP" if varies else "DPP"
        self.pp = self.pp or varies
        ex.scope = None
        argument = "p: Parameters" if self.reads_parameters[c] else ""
        out = ["", "", f"@{self.kinds[c]}",
               f"def {self.drawing[c]}({argument}) -> {_tuple(len(flips))}:"]
        out += scope.statements
        out.append(f"    return {', '.join(flips)}")
        return out

    def _probability(self, e: _Element, value: Any) -> str:
        """The source text of the probability `value` of the basic event `e`, checked to
        lie within ``[0, 1]``."""
        at = self.model.source.at(e.node)
        if isinstance(value, _Variable):
            if value.boolean or not (value.low >= 0.0 and value.high <= 1.0):
                raise ValueError(
                    f"{at}: the probability of basic event {e.name!r} has the range "
                    f"[{value.low}, {value.high}], not within [0, 1]; the format bounds an "
                    "expression with min and max, as min(..., 1)")
            return value.text
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{at}: basic event {e.name!r} has the value {value!r}, which is "
                             "not a number")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{at}: basic event {e.name!r} has the probability {value!r}, "
                             "outside [0, 1]; the format bounds an expression with min and "
                             "max")
        return repr(float(value))

    def _basic_events(self) -> list[str]:
        if not self.basic:
            return []
        reads = any(self.reads_parameters.values())
        kind = "PP" if self.pp else "DPP"
        out = ["", "", f"@{kind}",
               f"def basic_events({'p: Parameters' if reads else ''}) -> BasicEvents:"]
        local = Names(reserved=_RESERVED + ("p",) + tuple(self.names.identifiers()))
        held = {e: local.claim(self.fields[e]) for e in self.basic}
        for c in self.homes:
            targets = ", ".join(held[e] for e in self.basic if e.container is c)
            out.append(f"    {targets} = {self.drawing[c]}"
                       f"({'p' if self.reads_parameters[c] else ''})")
        out.append(f"    return BasicEvents({', '.join(held[e] for e in self.basic)})")
        return out

    def draws(self) -> list[str]:
        """The statements of a program drawing the parameters and the basic events, as
        `p` and `e`."""
        out = []
        if self.needed:
            out.append("    p = parameters()")
        if self.basic:
            reads = any(self.reads_parameters.values())
            out.append(f"    e = basic_events({'p' if reads else ''})")
        return out

    def _arguments(self) -> list[str]:
        out = []
        if self.basic:
            out.append("e: BasicEvents")
        if self.house:
            out.append("h: HouseEvents")
        return out

    def _logic(self, c: _Container) -> list[str]:
        local = Names(reserved=_RESERVED + ("e", "h", "s"))
        ident: dict[_Element, str] = {}
        if self.reads_shared[c]:
            for g in self._computed():
                if self._owner(g).within(c) and self._computes(g):
                    for r in self.logic.reads[g]:
                        if r.kind == "gate" and self._is_shared(r):
                            ident[r] = f"s.{self.shared[self.logic.equal[r]]}"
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
                if not self._computes(g):       # equal to a gate computed before it
                    ident[g] = ident[self.logic.first[self.logic.equal[g]]]
                    continue
                ident[g] = local.claim(_gate_name(g, c))
                comment = f"  # {g.label}" if g.label else ""
                statements.append(f"    {ident[g]} = {self._formula(g, ident)}{comment}")
            else:
                child = u.container
                assert child is not None
                for g in self.outputs[child]:
                    ident[g] = local.claim(_gate_name(g, c))
                args = [a.split(":")[0] for a in self._arguments()]
                args += ["s"] if self.reads_shared[child] else []
                args += [ident[g] for g in self.inputs[child]]
                targets = ", ".join(ident[g] for g in self.outputs[child])
                statements.append(f"    {targets} = {self.subroutine[child]}({', '.join(args)})")
        params = self._arguments() + (["s: SharedGates"] if self.reads_shared[c] else [])
        params += [f"{ident[g]}: Bool" for g in self.inputs[c]]
        outs = self.outputs[c]
        out = ["", "", "@DPP",
               f"def {self.subroutine[c]}({', '.join(params)}) -> {_tuple(len(outs))}:"]
        out += statements
        out.append(f"    return {', '.join(ident[g] for g in outs)}")
        return out

    def _shared(self) -> list[str]:
        """The record `SharedGates` and the subroutine `shared_gates` computing it, or
        nothing where no gates are shared."""
        if not self.shared:
            return []
        local = Names(reserved=_RESERVED + ("e", "h"))
        ident: dict[_Element, str] = {}
        fields, statements = [], []
        for k, field in self.shared.items():
            g = self.logic.first[k]
            name = local.claim(field)
            comment = f"  # {_one_line(g.label)}" if g.label else ""
            statements.append(f"    {name} = {self._formula(g, ident)}{comment}")
            for member in self.logic.members[k]:
                ident[member] = name
            fields.append(f"    {field}: Bool{comment}")
        values = ", ".join(ident[self.logic.first[k]] for k in self.shared)
        return (["", "", "class SharedGates(NamedTuple):"] + fields
                + ["", "", "@DPP", f"def shared_gates({', '.join(self._arguments())}) "
                   "-> SharedGates:"]
                + statements + [f"    return SharedGates({values})"])

    def _formula(self, g: _Element, ident: dict[_Element, str]) -> str:
        return self._expression(_single_formula(g.node, self.model.source), g.container,
                                ident, top=True)

    def _expression(self, node: ET.Element, inside: _Container,
                    ident: dict[_Element, str], top: bool = False, events: str = "e",
                    house: str = "h") -> str:
        """The Python expression of the formula `node`, read from inside `inside`, the
        gates it reads named by `ident`, the basic events fields of the record `events` and
        the house events fields of the record `house`; a compound one is parenthesised
        unless it is the whole formula, `top`."""
        tag = node.tag
        if tag in _EVENTS or tag == "event":
            element = self.model.resolve(node.get("name", ""), "event", inside, node)
            if tag != "event" and element.kind != tag:
                raise ValueError(f"{self.model.source.at(node)}: {node.get('name')!r} names "
                                 f"a {element.kind}, not a {tag}")
            if element.kind == "gate":
                if element not in ident:
                    raise ValueError(f"{self.model.source.at(node)}: {element.shown()} is "
                                     "read where only basic events are read")
                return ident[element]
            prefix = events if element.kind == "basic-event" else house
            return f"{prefix}.{self.fields[element]}"
        if tag == "constant":
            return "Bool.const(True)" if node.get("value") == "true" else "Bool.const(False)"
        args = [self._expression(c, inside, ident, events=events, house=house)
                for c in node if c.tag not in ("label", "attributes")]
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
        out = ["", "", "@PP" if self.pp else "@DPP", f"def {name}() -> Bool:"]
        out += self.draws()
        if self.house:
            values = ", ".join(f"Bool.const({_house_value(h, self.model.source)})"
                               for h in self.house)
            out.append(f"    h = HouseEvents({values})")
        local = Names(reserved=_RESERVED + ("e", "h"))
        ident: dict[_Element, str] = {}
        out += self._evaluate([g], local, ident)
        if self.constrained:
            out.append(f"    return {ident[g]} & constraints(e)")
        else:
            out.append(f"    return {ident[g]}")
        return out

    def _constraints(self) -> list[str]:
        """The program `constraints`, the conjunction of the constraints of the model's
        substitutions, or nothing where it has none that constrains."""
        source = self.model.source
        local = Names(reserved=_RESERVED + ("e",))
        statements = []
        for i, sub in enumerate(self.model.substitutions):
            self._over_basic_events(sub.hypothesis, sub.container)
            if sub.target is True:
                continue                    # H implies true: no constraint
            hypothesis = self._expression(sub.hypothesis, sub.container, {}, top=True)
            if sub.target is False:
                text = f"~{_parenthesised(hypothesis)}"
            else:
                targets = []
                for t in sub.target:
                    element = self.model.resolve(t.get("name", ""), "event", sub.container, t)
                    if element.kind != "basic-event":
                        raise ValueError(f"{source.at(t)}: a substitution's target is basic "
                                         "events")
                    targets.append(f"e.{self.fields[element]}")
                text = f"~{_parenthesised(hypothesis)} | {_parenthesised(' & '.join(targets))}"
            name = local.claim(sub.node.get("name") or f"substitution_{i + 1}", "variable")
            kind = sub.node.get("type")
            comment = f"  # {kind}" if kind else ""
            statements.append(f"    {name} = {text}{comment}")
        self.constrained = bool(statements)
        if not statements:
            return []
        names = [line.split(" = ", 1)[0].strip() for line in statements]
        return (["", "", "@DPP", "def constraints(e: BasicEvents) -> Bool:"] + statements
                + [f"    return {' & '.join(names)}"])

    def _over_basic_events(self, node: ET.Element, inside: _Container) -> None:
        """Nothing where the formula `node` reads basic events only, as a substitution's
        hypothesis does; `ValueError` otherwise."""
        if node.tag in _EVENTS or node.tag == "event":
            element = self.model.resolve(node.get("name", ""), "event", inside, node)
            if element.kind != "basic-event":
                raise ValueError(f"{self.model.source.at(node)}: a substitution's hypothesis "
                                 f"is a formula over basic events; {element.shown()} is not "
                                 "one")
        for child in _parts(node):
            self._over_basic_events(child, inside)

    def _evaluate(self, wanted: list[_Element], local: Names, ident: dict[_Element, str],
                  events: str = "e", house: str = "h", suffix: str = "") -> list[str]:
        """Statements calling `shared_gates`, where it computes gates wanted or read, and
        the subroutines of the fault trees that compute `wanted`, and those they read, in
        order, on the records `events` and `house`, binding the gates in `ident` to
        identifiers named after their paths and `suffix`, which tells apart the gates of
        several evaluations in one body."""
        needed: list[_Container] = []
        pending = [self._top_container(g) for g in wanted if not self._is_shared(g)]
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
        records = {"e": events, "h": house}
        arguments = [records[a.split(":")[0]] for a in self._arguments()]
        shared = ""
        if (any(self._is_shared(g) for g in wanted)
                or any(self.reads_shared[c] for c in needed)):
            shared = local.claim("s" + suffix, "variable")
            out.append(f"    {shared} = shared_gates({', '.join(arguments)})")
            for g in wanted:
                if self._is_shared(g) and g not in ident:
                    ident[g] = local.claim("_".join(g.path) + suffix)
                    out.append(f"    {ident[g]} = {shared}."
                               f"{self.shared[self.logic.equal[g]]}")
        for k in topological_order(keys, parents):
            c = by_key[k]
            for g in self.outputs[c]:
                if g not in ident:
                    ident[g] = local.claim("_".join(g.path) + suffix)
            args = arguments + ([shared] if self.reads_shared[c] else [])
            args += [ident[g] for g in self.inputs[c]]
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


# -- event trees -------------------------------------------------------------------------------

class _Item:
    """One thing a path collects, `position` counting the items before it: a formula
    (`node`); a number (`value`), a coin flip with that probability; an expression of
    drawn values (`node`), likewise; or a guard, a condition on drawn values (`node`)
    that holds on the path where `holds` is true and fails where it is false."""

    __slots__ = ("position", "kind", "node", "value", "holds")

    def __init__(self, position: int, kind: str, node: ET.Element | None = None,
                 value: float | None = None, holds: bool = True) -> None:
        self.position = position
        self.kind = kind
        self.node = node
        self.value = value
        self.holds = holds


class _Setting:
    """A setting on a path, at `position`, in `direction`: of a house event to a constant,
    of a gate to a formula, or of a basic event or a parameter to an expression."""

    __slots__ = ("position", "kind", "target", "value", "direction")

    def __init__(self, position: int, kind: str, target: _Element, value: Any,
                 direction: str) -> None:
        self.position = position
        self.kind = kind
        self.target = target
        self.value = value
        self.direction = direction


# The settings in force at an item: (kind, target, value) per target, sorted.
type _Key = tuple[tuple[str, _Element, Any], ...]


class _Path:
    """A path being walked: the states of the functional events so far, what it has
    collected, its settings; and, once it ends, its sequence."""

    def __init__(self) -> None:
        self.states: dict[str, str] = {}
        self.items: list[_Item] = []
        self.settings: list[_Setting] = []
        self.sequence: str | None = None

    def copy(self) -> _Path:
        other = _Path()
        other.states = dict(self.states)
        other.items = list(self.items)
        other.settings = list(self.settings)
        return other

    def environment(self, position: int) -> _Key:
        """The settings in force at the item at `position`: a setting applies forwards to
        the items collected after it, backwards to those before it, or both, the last
        applying setting on the path deciding."""
        values: dict[tuple[str, _Element], Any] = {}
        for s in self.settings:
            forwards = s.direction in ("forward", "both") and s.position <= position
            backwards = s.direction in ("backward", "both") and s.position > position
            if forwards or backwards:
                values[s.kind, s.target] = s.value
        return tuple(sorted(((kind, target, value) for (kind, target), value in
                             values.items()), key=lambda t: (t[0], t[1].path)))


def _settings_of(key: _Key, kind: str) -> dict[_Element, Any]:
    return {target: value for k, target, value in key if k == kind}


class _Program:
    """The program of an event tree for one initiating event, or for none, in one phase
    of an alignment, or in none."""

    def __init__(self, tree: _Tree, initiating: str | None,
                 phase: tuple[str, float, ET.Element] | None = None) -> None:
        self.tree = tree
        self.initiating = initiating
        self.phase = phase
        self.paths: list[_Path] = []
        self.name = ""
        self.logic = ""
        # whether its subroutine reads the drawn parameters, and is a PP
        self.reads = False
        self.pp = False


class _EventTrees:
    """The programs of a model's event trees: walking their paths, and writing them."""

    def __init__(self, writer: _Writer) -> None:
        self.writer = writer
        self.model = writer.model
        self.source = writer.model.source
        self.programs: list[_Program] = []
        self.phased: dict[str, list[_Program]] = {}      # per alignment, its programs
        self.records: dict[str, tuple[str, list[str], dict[str, str]]] = {}
        self.phases: dict[str, tuple[str, list[tuple[str, float, ET.Element]]]] = {}
        self._active: list[tuple[str, str]] = []
        # the expressions met on paths, computed in the subroutines of the sequences, and
        # where they are read from
        self.expressions: list[tuple[ET.Element, _Container]] = []

    def reads(self) -> list[_Element]:
        """The drawn parameters that the expressions met on the paths read, and those the
        initiating events collect."""
        found: list[_Element] = []
        ex = self.writer.expressions
        for node, inside in self.expressions:
            for q in ex.reads_in([node], inside):
                if q not in found:
                    found.append(q)
        return found

    # initiating events and alignments ---------------------------------------------------------

    def _groups_of(self, name: str) -> set[str]:
        """`name` and every initiating event group holding it, at any depth."""
        found = {name}
        changed = True
        while changed:
            changed = False
            for group, node in self.model.named["define-initiating-event-group"].items():
                if group in found:
                    continue
                members = {m.get("name") for m in _parts(node)}
                if members & found:
                    found.add(group)
                    changed = True
        return found

    def _tree_of(self, initiating: str) -> _Tree | None:
        """The event tree of the initiating event `initiating`: its own, or its group's."""
        named = self.model.named
        for name in [initiating] + sorted(self._groups_of(initiating) - {initiating}):
            node = named["define-initiating-event"].get(name)
            if node is None:        # an element without children is false, so no `or`
                node = named["define-initiating-event-group"].get(name)
            if node is None:
                continue
            tree = node.get("event-tree")
            if tree is not None:
                if tree not in self.model.trees:
                    raise ValueError(f"{self.source.at(node)}: no event tree named {tree!r}")
                return self.model.trees[tree]
        return None

    def _alignments(self) -> None:
        """The phases of each alignment, with time fractions summing to 1."""
        for name, node in self.model.named["define-alignment"].items():
            phases = []
            for phase in _parts(node):
                at = self.source.at(phase)
                if phase.tag != "define-phase" or not phase.get("name"):
                    raise ValueError(f"{at}: an alignment holds named phases")
                try:
                    fraction = float(phase.get("time-fraction", ""))
                except ValueError:
                    raise ValueError(f"{at}: phase {phase.get('name')!r} has no time "
                                     "fraction") from None
                if not 0.0 <= fraction <= 1.0:
                    raise ValueError(f"{at}: the time fraction {fraction!r} is not within "
                                     "[0, 1]")
                phases.append((phase.get("name", ""), fraction, phase))
            total = math.fsum(f for _, f, _ in phases)
            if not phases or abs(total - 1.0) > 1e-9:
                raise ValueError(f"{self.source.at(node)}: the time fractions of the phases "
                                 f"of alignment {name!r} sum to {total!r}, not 1")
            self.phases[name] = ("", phases)

    def plan(self) -> None:
        """Every program, its paths walked, and the gates they read marked as read from
        outside their fault trees."""
        self._alignments()
        used: set[str] = set()
        for initiating in self.model.named["define-initiating-event"]:
            tree = self._tree_of(initiating)
            if tree is not None:
                self.programs.append(_Program(tree, initiating))
                used.add(tree.name)
        for tree in self.model.trees.values():
            if tree.name not in used:
                self.programs.append(_Program(tree, None))
        for alignment, (_, phases) in self.phases.items():
            self.phased[alignment] = [_Program(p.tree, p.initiating, phase)
                                      for p in self.programs for phase in phases]
        for program in self.programs + [p for ps in self.phased.values() for p in ps]:
            program.paths = self._walk(program)
            for path in program.paths:
                for item in path.items:
                    if item.kind == "formula":
                        assert item.node is not None
                        self._mark(item.node)
                for setting in path.settings:
                    if setting.kind == "gate":
                        self._mark(setting.value)
            node = self._initiating_node(program)
            if node is not None:
                for part in _parts(node):
                    if part.tag in ("gate", "basic-event"):
                        self._mark(part)
                    elif part.tag == "parameter":
                        self.expressions.append((part, self.model.root))
        for _, phases in self.phases.values():
            for _, _, phase in phases:
                path = _Path()
                self._instructions(None, _parts(phase), [path], set(), "phase")
                for setting in path.settings:
                    if setting.kind == "gate":
                        self._mark(setting.value)

    def _initiating_node(self, program: _Program) -> ET.Element | None:
        if program.initiating is None:
            return None
        return self.model.named["define-initiating-event"][program.initiating]

    def _mark(self, formula: ET.Element) -> None:
        if formula.tag in _EVENTS or formula.tag == "event":
            element = self.model.resolve(formula.get("name", ""), "event", self.model.root,
                                         formula)
            if element.kind == "gate":
                self.writer.external.add(element)
        for child in _parts(formula):
            self._mark(child)

    # walking --------------------------------------------------------------------------------

    def _walk(self, program: _Program) -> list[_Path]:
        names = (self._groups_of(program.initiating) if program.initiating is not None
                 else set())
        start = [_Path()]
        if program.phase is not None:
            ended = self._instructions(program.tree, _parts(program.phase[2]), start, names,
                                       "phase")
            start = [path for path, _ in ended]
        assert program.tree.initial is not None
        out = []
        for path in start:
            out += self._branch(program.tree, program.tree.initial, path, names)
        return out

    def _branch(self, tree: _Tree, node: ET.Element, path: _Path,
                initiating: set[str]) -> list[_Path]:
        """The paths that end below the branch `node` of `tree`, `path` leading to it."""
        parts = _parts(node)
        if not parts or parts[-1].tag not in ("fork", "sequence", "branch"):
            raise ValueError(f"{self.source.at(node)}: a branch ends with a fork, a sequence "
                             "or a branch")
        out = []
        for walked, link in self._instructions(tree, parts[:-1], [path], initiating,
                                               "branch"):
            assert link is None
            out += self._end(tree, parts[-1], walked, initiating)
        return out

    def _end(self, tree: _Tree, end: ET.Element, path: _Path,
             initiating: set[str]) -> list[_Path]:
        at = self.source.at(end)
        if end.tag == "fork":
            event = end.get("functional-event", "")
            if event not in tree.functional:
                raise ValueError(f"{at}: event tree {tree.name!r} defines no functional "
                                 f"event {event!r}")
            out = []
            for p in _parts(end):
                if p.tag != "path":
                    raise ValueError(f"{self.source.at(p)}: a fork holds paths")
                branch = path.copy()
                branch.states[event] = p.get("state", "")
                out += self._branch(tree, p, branch, initiating)
            return out
        if end.tag == "branch":
            name = end.get("name", "")
            if name not in tree.branches:
                raise ValueError(f"{at}: event tree {tree.name!r} defines no branch {name!r}")
            return self._entered((tree.name, "branch " + name), at, lambda: self._branch(
                tree, tree.branches[name], path, initiating))
        name = end.get("name", "")
        owner = tree if name in tree.sequences else next(
            (t for t in self.model.trees.values() if name in t.sequences), None)
        if owner is None:
            raise ValueError(f"{at}: no event tree defines the sequence {name!r}")
        out = []
        for walked, link in self._instructions(owner, _parts(owner.sequences[name]), [path],
                                               initiating, "sequence"):
            if link is None:
                walked.sequence = name
                out.append(walked)
                continue
            if link not in self.model.trees:
                raise ValueError(f"{at}: sequence {name!r} links to no event tree {link!r}")
            linked = self.model.trees[link]
            assert linked.initial is not None
            begin: ET.Element = linked.initial
            out += self._entered((link, "tree"), at, lambda: self._branch(
                linked, begin, walked, initiating))
        return out

    def _entered(self, key: tuple[str, str], at: str, walk: Callable[[], Any]) -> Any:
        """`walk()`, refused where it enters `key` while walking it already."""
        if key in self._active:
            raise ValueError(f"{at}: the branches and links of the event trees reach "
                             f"{key[1]} of {key[0]!r} again on one path, which never ends")
        self._active.append(key)
        try:
            return walk()
        finally:
            self._active.pop()

    def _instructions(self, tree: _Tree | None, nodes: list[ET.Element],
                      paths: list[_Path], initiating: set[str], where: str
                      ) -> list[tuple[_Path, str | None]]:
        """The paths that `paths` become under the instructions `nodes`, each with the
        event tree a sequence links to, with which it continues, or None.  A condition on
        drawn values splits a path in two, guarded by it holding and failing.  `where` is
        ``"branch"``, ``"sequence"`` or ``"phase"``."""
        current: list[tuple[_Path, str | None]] = [(p, None) for p in paths]
        for node in nodes:
            following: list[tuple[_Path, str | None]] = []
            for path, link in current:
                if link is not None:
                    raise ValueError(f"{self.source.at(node)}: instructions follow a link to "
                                     "an event tree")
                following += self._instruction(tree, node, path, initiating, where)
            current = following
        return current

    def _instruction(self, tree: _Tree | None, node: ET.Element, path: _Path,
                     initiating: set[str], where: str) -> list[tuple[_Path, str | None]]:
        ex = self.writer.expressions
        root = self.model.root
        at = self.source.at(node)
        tag = node.tag
        if tag in ("collect-formula", "collect-expression") and where == "phase":
            raise ValueError(f"{at}: a phase sets house events, gates, basic events and "
                             "parameters; it collects nothing")
        if tag == "collect-formula":
            parts = _parts(node)
            if len(parts) != 1:
                raise ValueError(f"{at}: collect-formula holds one formula")
            path.items.append(_Item(len(path.items), "formula", node=parts[0]))
            return [(path, None)]
        if tag == "collect-expression":
            expression = _single_expression(node, self.source)
            if ex.depends(expression, root) or self._reads_settings(expression, path):
                self.expressions.append((expression, root))
                path.items.append(_Item(len(path.items), "expression", node=expression))
                return [(path, None)]
            value = self._decided(expression, path, initiating)
            if isinstance(value, bool) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{at}: the collected expression has the value {value!r}, "
                                 "not a probability")
            path.items.append(_Item(len(path.items), "value", value=float(value)))
            return [(path, None)]
        if tag in ("set-house-event", "set-gate", "set-basic-event", "set-parameter"):
            path.settings.append(self._setting(node, path))
            return [(path, None)]
        if tag == "if":
            parts = _parts(node)
            if len(parts) not in (2, 3):
                raise ValueError(f"{at}: if holds a condition and one or two instructions")
            condition = parts[0]
            if ex.depends(condition, root) or self._reads_settings(condition, path):
                self.expressions.append((condition, root))
                out = []
                for holds, chosen in ((True, parts[1]),
                                      (False, parts[2] if len(parts) == 3 else None)):
                    branch = path.copy()
                    branch.items.append(_Item(len(branch.items), "guard", node=condition,
                                              holds=holds))
                    out += (self._instructions(tree, [chosen], [branch], initiating, where)
                            if chosen is not None else [(branch, None)])
                return out
            chosen = parts[1] if self._decided(condition, path, initiating) else (
                parts[2] if len(parts) == 3 else None)
            if chosen is None:
                return [(path, None)]
            return self._instructions(tree, [chosen], [path], initiating, where)
        if tag == "block":
            return self._instructions(tree, _parts(node), [path], initiating, where)
        if tag == "rule":
            name = node.get("name", "")
            rule = self.model.named["define-rule"].get(name)
            if rule is None:
                raise ValueError(f"{at}: no rule named {name!r}")
            body = _parts(rule)
            return self._entered(("rules", name), at, lambda: self._instructions(
                tree, body, [path], initiating, where))
        if tag == "event-tree":
            if where != "sequence":
                raise ValueError(f"{at}: a link to an event tree is an instruction of a "
                                 "sequence")
            return [(path, node.get("name", ""))]
        raise ValueError(f"{at}: {tag!r} is not an instruction of the format")

    def _setting(self, node: ET.Element, path: _Path) -> _Setting:
        at = self.source.at(node)
        kind = {"set-house-event": "house", "set-gate": "gate",
                "set-basic-event": "event", "set-parameter": "parameter"}[node.tag]
        group = "parameter" if kind == "parameter" else "event"
        target = self.model.resolve(node.get("name", ""), group, self.model.root, node)
        wanted = {"house": "house-event", "gate": "gate", "event": "basic-event",
                  "parameter": "parameter"}[kind]
        if target.kind != wanted:
            raise ValueError(f"{at}: {node.tag} names {target.shown()}, not a {wanted}")
        direction = node.get("direction", "forward")
        if direction not in ("forward", "backward", "both"):
            raise ValueError(f"{at}: the direction {direction!r} is none of forward, backward "
                             "and both")
        parts = _parts(node)
        if len(parts) != 1:
            raise ValueError(f"{at}: {node.tag} holds one value")
        value: Any = parts[0]
        if kind == "house":
            if parts[0].tag not in ("constant", "bool") or parts[0].get("value") not in (
                    "true", "false"):
                raise ValueError(f"{at}: set-house-event holds the constant true or false")
            value = parts[0].get("value") == "true"
        elif kind == "event" and target.ccf is not None:
            raise ValueError(f"{at}: {target.shown()} is a member of common cause group "
                             f"{target.ccf.name!r}, whose probability the group gives")
        elif kind in ("event", "parameter"):
            self.expressions.append((parts[0], self.model.root))
        return _Setting(len(path.items), kind, target, value, direction)

    def _reads_settings(self, expression: ET.Element, path: _Path) -> bool:
        """Whether `expression` reads a parameter that a setting on `path` sets, so that
        its value is known only where the settings in force are."""
        set_here = {s.target for s in path.settings if s.kind == "parameter"}
        if not set_here:
            return False
        closure = self.writer.expressions.closure_in([expression], self.model.root)
        return bool(closure & set_here)

    def _decided(self, expression: ET.Element, path: _Path, initiating: set[str]) -> Any:
        """The value of `expression` where it reads no drawn value: a number, decided on
        the path by its initiating event and the states of its functional events."""
        ex = self.writer.expressions
        ex.path = (initiating, path.states)
        try:
            return ex.value(expression, self.model.root, "decided")
        finally:
            ex.path = None

    # writing ---------------------------------------------------------------------------------

    def name(self) -> None:
        """The names of the programs, of the records of sequences, and of the phases."""
        names = self.writer.names
        for program in self.programs:
            base = program.initiating if program.initiating is not None else program.tree.name
            program.name = names.claim(base)
            program.logic = names.claim(base + "_sequences")
        for alignment, programs in self.phased.items():
            for program in programs:
                assert program.phase is not None
                base = (program.initiating if program.initiating is not None
                        else program.tree.name)
                program.name = names.claim(f"{base}_{alignment}")
                program.logic = names.claim(f"{base}_{alignment}_{program.phase[0]}"
                                            "_sequences")
            enum = names.claim(f"Phases_{alignment}", "class")
            self.phases[alignment] = (enum, self.phases[alignment][1])
        for program in self.programs + [p for ps in self.phased.values() for p in ps]:
            tree = program.tree.name
            if tree not in self.records:
                self.records[tree] = (names.claim("Sequences_" + tree, "class"), [], {})
            _, sequences, _ = self.records[tree]
            for path in program.paths:
                assert path.sequence is not None
                if path.sequence not in sequences:
                    sequences.append(path.sequence)
        for tree, (record, sequences, fields) in self.records.items():
            local = Names(reserved=("count", "index"))
            fields.update(zip(sequences, local.claim_all(sequences)))

    def classes(self) -> list[str]:
        """The records of sequences, and the `Enum` of the phases of each alignment."""
        out: list[str] = []
        for record, sequences, fields in self.records.values():
            out += ["", "", f"class {record}(NamedTuple):"]
            out += [f"    {fields[s]}: Bool" for s in sequences]
        for enum, phases in self.phases.values():
            self.writer.expressions.uses.add("Enum")
            listed = ", ".join(repr(name) for name, _, _ in phases)
            out += ["", "", f"class {enum}(Enum):", f"    elements = ({listed},)"]
        return out

    def write(self) -> list[str]:
        out: list[str] = []
        for program in self.programs:
            out += self._logic(program)
            out += self._program(program)
        for alignment, programs in self.phased.items():
            for program in programs:
                out += self._logic(program)
            out += self._aligned(alignment, programs)
        out += self._consequences()
        out += self._frequencies()
        return out

    def _logic(self, program: _Program) -> list[str]:
        """The subroutine of `program`: its sequences, from the basic events (and the
        parameters, where its paths read drawn values)."""
        w = self.writer
        record, sequences, fields = self.records[program.tree.name]
        scope = _Scope(_RESERVED + ("e", "p") + tuple(w.names.identifiers()))
        texts: dict[tuple[int, int], str] = {}
        statements = scope.statements
        # the items of each setting in force, the gates they read, evaluated setting by
        # setting
        by_key: dict[_Key, list[tuple[int, _Item]]] = {}
        for n, path in enumerate(program.paths):
            for item in path.items:
                by_key.setdefault(path.environment(item.position), []).append((n, item))
        initiating = self._initiating_node(program)
        if initiating is not None:
            by_key.setdefault((), [])
        start: list[str] = []
        ex = w.expressions
        for index, (key, items) in enumerate(by_key.items()):
            wanted: list[_Element] = []
            for _, item in items:
                if item.kind == "formula":
                    assert item.node is not None
                    self._gates_in(item.node, wanted)
            if not key and initiating is not None:
                for part in _parts(initiating):
                    if part.tag in ("gate", "basic-event"):
                        self._gates_in(part, wanted)
            with self._environment(key, wanted, scope, index) as (events, house, gates):
                for n, item in items:
                    texts[n, item.position] = self._item(item, gates, events, house, scope)
                if not key and initiating is not None:
                    start = self._initiating(program, initiating, scope, gates)
        program.reads = scope.reads
        terms: dict[str, list[str]] = {s: [] for s in sequences}
        for n, path in enumerate(program.paths):
            factors = list(start) + [texts[n, item.position] for item in path.items]
            assert path.sequence is not None
            terms[path.sequence].append(" & ".join(factors) if factors
                                        else "Bool.const(True)")
        values = []
        for s in sequences:
            ident = scope.names.claim(fields[s], "variable")
            if not terms[s]:
                statements.append(f"    {ident} = Bool.const(False)")
            else:
                joined = " | ".join(_parenthesised(t) if len(terms[s]) > 1 else t
                                    for t in terms[s])
                if w.constrained:
                    joined = f"({joined}) & constraints(e)"
                statements.append(f"    {ident} = {joined}")
            values.append(ident)
        program.pp = program.reads or scope.varies
        parameters = [a for a in w._arguments() if a.startswith("e:")]
        if program.reads:
            parameters.append("p: Parameters")
        return (["", "", "@PP" if program.pp else "@DPP",
                 f"def {program.logic}({', '.join(parameters)}) -> {record}:"]
                + statements + [f"    return {record}({', '.join(values)})"])

    def _item(self, item: _Item, gates: dict[_Element, str], events: str, house: str,
              scope: _Scope) -> str:
        """The source text of the factor `item` contributes, under the setting in force."""
        w = self.writer
        if item.kind == "formula":
            assert item.node is not None
            return _parenthesised(w._expression(item.node, self.model.root, gates, top=True,
                                                events=events, house=house))
        if item.kind == "value":
            ident = scope.names.claim(f"collected_{len(scope.statements) + 1}", "variable")
            scope.statements.append(f"    {ident} = flip({item.value!r})")
            return ident
        assert item.node is not None
        value = w.expressions.value(item.node, self.model.root, "collected")
        at = self.source.at(item.node)
        if item.kind == "expression":
            low, high = _bounds(value)
            if (isinstance(value, _Variable) and value.boolean) or not (
                    0.0 <= low and high <= 1.0):
                raise ValueError(f"{at}: the collected expression has the range "
                                 f"[{low}, {high}], not within [0, 1]")
            ident = scope.names.claim(f"collected_{len(scope.statements) + 1}", "variable")
            scope.statements.append(f"    {ident} = flip({_argument(value)})")
            scope.varies = True
            return ident
        # a guard: the condition, or its negation
        if isinstance(value, _Variable):
            if not value.boolean:
                raise ValueError(f"{at}: a condition that is not a truth value")
            text = value.operand()
        else:
            text = "Bool.const(True)" if value else "Bool.const(False)"
        return text if item.holds else f"~{_parenthesised(text)}"

    def _environment(self, key: _Key, wanted: list[_Element], scope: _Scope, index: int):
        """A context in which `scope` holds the settings `key`: the parameters they set
        and those computed from them, the basic events they change drawn again, their house
        events, and the gates `wanted` computed under them; it gives the names of the
        records of basic and house events and of each gate."""
        return _Environment(self, key, wanted, scope, index)

    def _gates_in(self, formula: ET.Element, found: list[_Element]) -> None:
        if formula.tag in _EVENTS or formula.tag == "event":
            element = self.model.resolve(formula.get("name", ""), "event", self.model.root,
                                         formula)
            if element.kind == "gate" and element not in found:
                found.append(element)
        for child in _parts(formula):
            self._gates_in(child, found)

    def _initiating(self, program: _Program, node: ET.Element, scope: _Scope,
                    gates: dict[_Element, str]) -> list[str]:
        """The factors every sequence of `program` has from its initiating event `node`:
        its collected basic event or gate, or the consequences it stands for."""
        w = self.writer
        out = []
        for part in _parts(node):
            at = self.source.at(part)
            if part.tag in ("gate", "basic-event"):
                out.append(_parenthesised(w._expression(part, self.model.root, gates,
                                                        top=True)))
            elif part.tag in ("consequence", "consequence-group"):
                ended = []
                for initiating, sequence in self._consequences_of(part):
                    upstream = next((p for p in self.programs
                                     if p.initiating == initiating), None)
                    if upstream is None or upstream is program:
                        raise ValueError(f"{at}: the consequence's initiating event "
                                         f"{initiating!r} has no event tree of its own")
                    record = scope.names.claim(upstream.logic + "_value", "variable")
                    if not any(line.startswith(f"    {record} =")
                               for line in scope.statements):
                        arguments = ", ".join(self._inputs(upstream))
                        scope.statements.append(f"    {record} = {upstream.logic}"
                                                f"({arguments})")
                        scope.reads = scope.reads or upstream.reads
                    fields = self.records[upstream.tree.name][2]
                    ended.append(f"{record}.{fields[sequence]}")
                out.append(_parenthesised(" | ".join(ended)))
            elif part.tag == "parameter":
                continue        # a frequency, written as a program of its own
            else:
                raise ValueError(f"{at}: an initiating event collects a basic event, a gate, a "
                                 "parameter, or consequences")
        return out

    def _consequences_of(self, node: ET.Element) -> list[tuple[str, str]]:
        """The (initiating event, sequence) pairs of a consequence or consequence group."""
        named = self.model.named
        name = node.get("name", "")
        at = self.source.at(node)
        if node.tag == "consequence":
            definition = named["define-consequence"].get(name)
            if definition is None:
                raise ValueError(f"{at}: no consequence named {name!r}")
            initiating = definition.find("initiating-event")
            sequence = definition.find("sequence")
            if initiating is None or sequence is None:
                raise ValueError(f"{self.source.at(definition)}: a consequence names an "
                                 "initiating event and a sequence")
            return [(initiating.get("name", ""), sequence.get("name", ""))]
        definition = named["define-consequence-group"].get(name)
        if definition is None:
            raise ValueError(f"{at}: no consequence group named {name!r}")
        return self._entered(("consequence groups", name), at, lambda: [
            pair for member in _parts(definition) for pair in self._consequences_of(member)])

    def _inputs(self, program: _Program) -> list[str]:
        """The records the subroutine of `program` takes: the basic events, and the
        parameters where its paths read drawn values."""
        out = ["e"] if self.writer.basic else []
        if program.reads:
            out.append("p")
        return out

    def _program(self, program: _Program) -> list[str]:
        w = self.writer
        record = self.records[program.tree.name][0]
        out = ["", "", "@PP" if w.pp or program.pp else "@DPP",
               f"def {program.name}() -> {record}:"]
        out += w.draws()
        out.append(f"    return {program.logic}({', '.join(self._inputs(program))})")
        return out

    def _aligned(self, alignment: str, programs: list[_Program]) -> list[str]:
        """Per program of `alignment`'s phases' event tree and initiating event, the
        program drawing the phase with the time fractions and each sequence in it."""
        w = self.writer
        enum, phases = self.phases[alignment]
        out = []
        by_base: dict[tuple[str, str | None], list[_Program]] = {}
        for program in programs:
            by_base.setdefault((program.tree.name, program.initiating), []).append(program)
        for group in by_base.values():
            record, sequences, fields = self.records[group[0].tree.name]
            body = list(w.draws())
            fractions = ", ".join(repr(f) for _, f, _ in phases)
            body.append(f"    phase = {enum}.random([{fractions}])")
            local = Names(reserved=_RESERVED + ("e", "p", "phase"))
            held = []
            for program in group:
                ident = local.claim(f"in_{program.phase[0]}"  # type: ignore[index]
                                    , "variable")
                body.append(f"    {ident} = {program.logic}"
                            f"({', '.join(self._inputs(program))})")
                held.append((program.phase[0], ident))       # type: ignore[index]
            values = []
            for s in sequences:
                cases = ", ".join(f"{name!r}: {ident}.{fields[s]}" for name, ident in held)
                values.append(f"phase.match({{{cases}}})")
            pp = w.pp or any(p.pp for p in group)
            out += (["", "", "@PP" if pp else "@DPP",
                     f"def {group[0].name}() -> {record}:"] + body
                    + [f"    return {record}({', '.join(values)})"])
        return out

    def aligned_top(self, g: _Element, name: str) -> list[str]:
        """Per alignment, the program drawing the phase and the top event `g` in it."""
        w = self.writer
        out = []
        for alignment, (enum, phases) in self.phases.items():
            scope = _Scope(_RESERVED + ("e", "p", "phase") + tuple(w.names.identifiers()))
            body = list(w.draws())
            fractions = ", ".join(repr(f) for _, f, _ in phases)
            scope.statements.append(f"    phase = {enum}.random([{fractions}])")
            held = []
            for index, (phase, _, node) in enumerate(phases):
                path = _Path()
                self._instructions(None, _parts(node), [path], set(), "phase")
                key = path.environment(0)
                with self._environment(key, [g], scope, index + 1) as (_, _, gates):
                    held.append((phase, gates[g]))
            cases = ", ".join(f"{phase!r}: {ident}" for phase, ident in held)
            result = f"phase.match({{{cases}}})"
            if w.constrained:
                result = f"{result} & constraints(e)"
            claimed = w.names.claim(f"{name}_{alignment}")
            pp = w.pp or scope.varies
            out += (["", "", "@PP" if pp else "@DPP", f"def {claimed}() -> Bool:"] + body
                    + scope.statements + [f"    return {result}"])
        return out

    def _consequences(self) -> list[str]:
        """A program per consequence group and initiating event among its consequences,
        the OR of their sequences."""
        out = []
        w = self.writer
        for group, node in self.model.named["define-consequence-group"].items():
            pairs = self._consequences_of(_with_name(node, "consequence-group"))
            for initiating in dict.fromkeys(i for i, _ in pairs):
                program = next((p for p in self.programs if p.initiating == initiating), None)
                if program is None:
                    raise ValueError(f"{self.source.at(node)}: the initiating event "
                                     f"{initiating!r} has no event tree")
                fields = self.records[program.tree.name][2]
                name = w.names.claim(f"{group}_{initiating}")
                ends = [f"sequences.{fields[s]}" for i, s in pairs if i == initiating]
                out += ["", "", "@PP" if w.pp or program.pp else "@DPP",
                        f"def {name}() -> Bool:",
                        f"    sequences = {program.name}()",
                        f"    return {' | '.join(dict.fromkeys(ends))}"]
        return out

    def _frequencies(self) -> list[str]:
        """A program per initiating event collecting a parameter, its frequency."""
        w = self.writer
        ex = w.expressions
        out = []
        for initiating, node in self.model.named["define-initiating-event"].items():
            for part in _parts(node):
                if part.tag != "parameter":
                    continue
                element = self.model.resolve(part.get("name", ""), "parameter",
                                             self.model.root, part)
                name = w.names.claim(f"frequency_{initiating}")
                ex.uses.add("Real")
                w.pp = True
                if element in w.parameter_fields:
                    body = ["    p = parameters()",
                            f"    return p.{w.parameter_fields[element]}"]
                    kind = _data_type(*w.ranges[element])
                else:
                    value = ex.parameter(element)
                    body = [f"    return Real.const({_argument(value)})"]
                    kind = "Real"
                out += ["", "", "@PP", f"def {name}() -> {kind}:"] + body
        return out


class _Environment:
    """The context `_EventTrees._environment` gives."""

    def __init__(self, trees: _EventTrees, key: _Key, wanted: list[_Element],
                 scope: _Scope, index: int) -> None:
        self.trees = trees
        self.key = key
        self.wanted = wanted
        self.scope = scope
        self.index = index

    def __enter__(self) -> tuple[str, str, dict[_Element, str]]:
        trees, scope, key = self.trees, self.scope, self.key
        w = trees.writer
        ex = w.expressions
        suffix = "" if self.index == 0 else f"_{self.index + 1}"
        root = trees.model.root
        # parameters: the record's, those set here, and those computed from them anew
        self.saved = (ex.scope, ex.numbers, dict(scope.parameters))
        ex.scope = scope
        if not scope.parameters:
            w.prefill(scope)
        set_here = _settings_of(key, "parameter")
        if set_here:
            ex.numbers = {}
            changed = {q for q in w.model.elements("parameter")
                       if ex.closure(q) & set(set_here)} | set(set_here)
            for q in changed:
                scope.parameters.pop(q, None)
            for q, node in set_here.items():
                value = ex.value(node, root, q.name + suffix)
                if isinstance(value, _Variable) and value.compound:
                    value = scope.bind(q.name + suffix, value)
                scope.parameters[q] = value
        # basic events set here, or read through parameters set here, drawn again
        events_set = _settings_of(key, "event")
        replaced: dict[_Element, str] = {}
        for e in w.basic:
            if e in replaced:
                continue
            if e.ccf is not None:
                nodes = [_single_expression(n, trees.source)
                         for n in [e.ccf.distribution] + e.ccf.factors]
                if set_here and ex.closure_in(nodes, e.ccf.container) & set(set_here):
                    replaced.update(w._group_call(e.ccf, scope, suffix or "_set"))
                continue
            node = events_set.get(e)
            own = _single_expression(e.node, trees.source)
            if node is None and not (set_here and
                                     ex.closure_in([own], e.container) & set(set_here)):
                continue
            value = (ex.value(node, root, w.fields[e] + suffix + "_draw") if node is not None
                     else ex.value(own, e.container, w.fields[e] + suffix + "_draw"))
            ident = scope.names.claim(w.fields[e] + suffix, "variable")
            scope.statements.append(f"    {ident} = flip({w._probability(e, value)})")
            replaced[e] = ident
            scope.varies = scope.varies or isinstance(value, _Variable)
        events = "e"
        if replaced:
            events = scope.names.claim("e" + (suffix or "_set"), "variable")
            changes = ", ".join(f"{w.fields[e]}={ident}" for e, ident in replaced.items())
            scope.statements.append(f"    {events} = e._replace({changes})")
        # house events
        house = "h"
        if w.house:
            house = scope.names.claim("h" + suffix, "variable")
            overrides = _settings_of(key, "house")
            values = ", ".join(
                f"Bool.const({overrides.get(h, _house_value(h, trees.source))})"
                for h in w.house)
            scope.statements.append(f"    {house} = HouseEvents({values})")
        # gates: through the subroutines, or, where gates are set, one by one
        gates: dict[_Element, str] = {}
        set_gates = _settings_of(key, "gate")
        if set_gates:
            scope.statements.extend(self._inline(set_gates, gates, events, house, suffix))
        else:
            scope.statements.extend(w._evaluate(self.wanted, scope.names, gates,
                                                events=events, house=house, suffix=suffix))
        return events, house, gates

    def _inline(self, set_gates: dict[_Element, ET.Element], gates: dict[_Element, str],
                events: str, house: str, suffix: str) -> list[str]:
        """Statements computing the gates wanted and those they read, one by one, each set
        gate by its formula as set, read from the top of the model; gates equal under the
        settings once."""
        trees = self.trees
        w = trees.writer
        root = trees.model.root

        def formula(g: _Element) -> tuple[ET.Element, _Container]:
            if g in set_gates:
                return set_gates[g], root
            return _single_formula(g.node, trees.source), g.container

        reads: dict[_Element, list[_Element]] = {}
        pending = list(self.wanted)
        while pending:
            g = pending.pop()
            if g in reads:
                continue
            node, inside = formula(g)
            found: list[_Element] = []
            w.logic._collect(node, inside, found)
            reads[g] = [r for r in found if r.kind == "gate"]
            pending += reads[g]
        loop = _cycle_among(list(reads), reads)
        if loop is not None:
            raise ValueError("the gates set on a path depend on each other in a loop: "
                             + " -> ".join(repr(".".join(g.path)) for g in loop))
        order = w.logic.ordered(list(reads), lambda g: reads[g])
        equal, first, _ = w.logic.classes(order, formula)
        out = []
        for g in order:
            if first[equal[g]] is not g:        # equal to a gate computed before it
                gates[g] = gates[first[equal[g]]]
                continue
            gates[g] = self.scope.names.claim("_".join(g.path) + suffix, "variable")
            node, inside = formula(g)
            text = w._expression(node, inside, gates, top=True, events=events, house=house)
            out.append(f"    {gates[g]} = {text}")
        return out

    def __exit__(self, *exc: object) -> None:
        ex = self.trees.writer.expressions
        ex.scope, ex.numbers, parameters = self.saved
        self.scope.parameters.clear()
        self.scope.parameters.update(parameters)


def _with_name(node: ET.Element, tag: str) -> ET.Element:
    """A reference element `tag` naming the definition `node`."""
    return ET.Element(tag, {"name": node.get("name", "")})


# The built-ins of the format that a generated module defines where it computes them from
# variables, through `map`.
_HELPERS = {
    "glm": '''def glm(gamma, rate, mu, t):
    """The format's GLM: failure on demand `gamma`, failure rate `rate`, repair rate `mu`,
    at time `t`."""
    total = rate + mu
    if total == 0:
        return gamma
    return rate / total - (rate - gamma * total) / total * math.exp(-total * t)''',
    "weibull": '''def weibull(alpha, beta, t0, t):
    """The format's Weibull: scale `alpha`, shape `beta`, time shift `t0`, at time `t`."""
    if t <= t0:
        return 0.0
    return -math.expm1(-(((t - t0) / alpha) ** beta))''',
}


def _parenthesised(text: str) -> str:
    """`text` in parentheses unless it is an identifier, a field or a call."""
    plain = text.replace(".", "").replace("_", "")
    if plain.isalnum() or (text.endswith(")") and "(" in text
                           and text.split("(", 1)[0].replace(".", "").replace("_", "")
                           .isalnum() and _balanced(text[text.index("("):])):
        return text
    return f"({text})"


def _balanced(text: str) -> bool:
    """Whether `text`, starting with an opening parenthesis, closes it only at its end."""
    depth = 0
    for i, ch in enumerate(text):
        depth += ch == "("
        depth -= ch == ")"
        if depth == 0 and i < len(text) - 1:
            return False
    return depth == 0


def _one_line(text: str) -> str:
    """`text` on one line, for a comment."""
    return " ".join(text.split())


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
