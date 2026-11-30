"""How a definition is written as a listing, one line per assignment.

`pylea.syntax.traced.Traced.__str__` writes the main definition of a DPP or a PP: each
assignment as Python would write it, a gate with its operator, a coin flip with its
probability, a call with the name it was made through.  `VariableNames` decides how each
variable of the body is written, `assignment_text` the right-hand side of each line.
"""
from __future__ import annotations

from pylea.ir.prim import Prim as _Prim, Tag as _Tag


class VariableNames:
    """How the listing of a definition writes the variables of one body.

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


def assignment_text(op, named: VariableNames, op_name: str | None,
                     body_name: str | None, callees: tuple) -> str:
    """The right-hand side of the line the listing writes for `op`.

    `op_name` is the name the call was recorded under, `body_name` that of a called body,
    and `callees` the primitives of every op the line stands for, where it stands for
    several constants or uniform draws recorded one bit at a time.
    """
    args = named.written(op.args)
    bits = [named.written((w,))[0] for w in op.args]      # one name per wire
    callee = op.callee
    written = getattr(callee, "written", None)
    if written is not None:                 # a continuous operation of `pylea.pp.ir`
        return written(args, op_name)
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
