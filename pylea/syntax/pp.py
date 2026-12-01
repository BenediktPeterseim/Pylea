"""Probabilistic programs with continuous parameters.

The `@PP` decorator traces a function as `@DPP` does, into the intermediate representation
of `pylea.pp.ir`, which adds continuous variables to that of a DPP.  Every discrete step is
recorded as in a DPP, and a PP calls DPPs and other PPs; a DPP cannot call a PP.

    >>> from pylea import DPP, Bool, flip
    >>> @DPP
    ... def pump(power: Bool) -> Bool:
    ...     return flip(0.01) | power
    >>> @PP
    ... def cooling_fails() -> Bool:
    ...     power = flip(0.001)
    ...     return pump(power) & pump(power)
    >>> print(cooling_fails)
    @PP
    def cooling_fails() -> Bool:
        power = flip(0.001)
        w1 = pump(power)
        w2 = pump(power)
        w3 = w1 & w2
        return w3

A PP's program holds its own definition and that of every PP and DPP it calls, equal ones
merged, as a DPP's does.
"""
from __future__ import annotations

import sys
from typing import Any, Callable

from pylea.ir.prim import Prim
from pylea.pp.ir import (Categorical, Draw, Flip, Given, PPBodyBuilder, PPProgram, Term,
                         intern_with_remap as _intern_with_remap)
from pylea.syntax.dpp import DPP, Bool, ProbabilisticCallable, _is_variable_type
from pylea.ir.transform import rewritten as _rewritten
from pylea.syntax.traced import Traced
from pylea.syntax.variable import Continuous, Variable


class PP[**P, Q: tuple[Variable, ...] | Variable | None](Traced,
                                                         ProbabilisticCallable[P, Q]):
    """A probabilistic program, possibly with continuous parameters.

    Built by applying the `@PP` decorator to a Python function, as `@DPP` is applied; see
    `pylea.syntax.dpp.DPP` for how parameters, return annotations and calls are written.
    """

    def __init__(self, defining_function: Callable[..., Any], name: str | None = None):
        """The PP traced from `defining_function`, called `name`, which defaults to the
        function's own; the arguments are those of `pylea.syntax.dpp.DPP`."""
        caller = sys._getframe(1)
        try:
            self._trace(defining_function, name, caller.f_locals)
        finally:
            del caller
        self._new_caches()

    _accepted_types = "a variable type, discrete or continuous"

    @classmethod
    def _accepts(cls, t: object) -> bool:
        """Whether `t` is a type a variable of a PP may have: a discrete type, a subclass
        of `pylea.syntax.variable.Variable`, or a continuous one of
        `pylea.syntax.continuous`."""
        return _is_variable_type(t) or (isinstance(t, type) and issubclass(t, Continuous)
                                        and getattr(t, "over", True) is not None)

    def _builder(self, slot_bodies: list) -> PPBodyBuilder:
        """An empty `pylea.pp.ir.PPBodyBuilder`."""
        return PPBodyBuilder(slot_bodies)

    def _variable(self, t: Any, wires: tuple[int, ...]) -> Any:
        """A variable of type `t` of this PP: one `Bool` per wire, or, for a continuous
        type, one variable on its one wire."""
        if issubclass(t, Continuous):
            return t._on(self, wires)
        return t.make(*(Bool(self, wire=w) for w in wires))

    def _visits(self, g: Traced) -> bool:
        """Whether `g` is a PP traced from a function, whose bodies assembly takes in one by
        one; a DPP, and a PP made from a program, contribute their whole programs."""
        return isinstance(g, PP) and g._is_traced()

    def _interned(self, bodies: list, root: int) -> tuple[PPProgram, dict[int, int]]:
        """The `pylea.pp.ir.PPProgram` of `bodies` with root `root`, interned."""
        return _intern_with_remap(PPProgram(tuple(bodies), root))

    def _rewritten(self, program, targets, kind, constants):
        """`program` rewritten by `pylea.ir.transform.rewritten`, interned as a
        `pylea.pp.ir.PPProgram`."""
        return _rewritten(program, targets, kind, constants, interned=_intern_with_remap)

    def program(self) -> PPProgram:
        """The `pylea.pp.ir.PPProgram` of this PP: its definition and those of every PP
        and DPP it calls, equal ones merged.

            >>> from pylea import DPP, Bool, flip
            >>> @DPP
            ... def coin() -> Bool:
            ...     return flip(0.5)
            >>> @PP
            ... def both() -> Bool:
            ...     return coin() & coin()
            >>> [type(b).__name__ for b in both.program().bodies]
            ['Body', 'PPBody']
        """
        return self._assembled().program

    def _new_caches(self) -> None:
        """Nothing, having set the cache of a new PP: its eliminated DPP."""
        self.__eliminated: DPP | None = None

    def eliminated(self) -> DPP:
        """The DPP with the semantics of this PP, each parameter replaced by its Gauss rule
        (`pylea.pp.eliminate`): one that can be queried, drawn and called from DPPs.

            >>> from pylea import Bool, Probability, flip, at_least, prob
            >>> @PP
            ... def two_of_three() -> Bool:
            ...     theta = Probability.beta(2, 98)
            ...     return at_least(2, [flip(theta) for _ in range(3)])
            >>> round(prob(two_of_three.eliminated()), 10)
            0.0017355853

        Made the first time it is asked for, and kept.  Raises `TypeError` for a PP with a
        continuous input or output, which no DPP has, and
        `pylea.compile.lower.ExactInferenceInfeasible` for a coin flip reading a parameter
        in a way the Gauss rules do not cover, naming the draw.
        """
        if self.__eliminated is None:
            from pylea.pp.eliminate import eliminated_program

            continuous = [t.__name__ for t in self.input_types() + self.output_types()
                          if issubclass(t, Continuous)]
            if continuous:
                raise TypeError(f"{self.name()!r} has a continuous input or output "
                                f"({', '.join(continuous)}), which no DPP has; elimination "
                                "needs a PP whose inputs and outputs are discrete")
            program = eliminated_program(self.program(), self._describe)
            self.__eliminated = DPP._from_program(
                program, self.input_types(), self.output_types(), self.name(),
                self.parameter_names(), self._output_names(), self._parameter_shapes(),
                self._output_shapes())
        return self.__eliminated

    def _describe(self, body: int, op: int) -> str:
        """What a message of elimination calls the step at `op` of `body` of this PP's
        program: the name it was recorded under, and the definition it is in."""
        assembly = self._assembled()
        written = assembly.op_names.get(body, {}).get(op, "the step")
        where = assembly.body_names.get(body, self.name())
        return f"{written} at step {op + 1} of {where!r}"

    def compiled(self, **kwargs):
        """`compiled` of the eliminated DPP (`eliminated`)."""
        return self.eliminated().compiled(**kwargs)

    @property
    def is_deterministic(self) -> bool:
        """Whether this PP draws no randomness: no parameter, no coin flip, no uniform
        draw and no table other than a function of its inputs.  A term is a function of
        its arguments, whatever its program draws."""
        program = self.program()
        return all(op.callee.is_deterministic if isinstance(op.callee, Prim)
                   else isinstance(op.callee, int) or _is_function(op.callee)
                   for i in _called(program, program.root)
                   for op in program.bodies[i].ops)

    @property
    def is_discardable(self) -> bool:
        """Whether this PP conditions on nothing: no `observe`, every table it calls sums
        to 1 in each column, and the program of every term conditions on nothing, since a
        program of total probability 0 at a term's arguments gives the run weight 0."""
        program = self.program()

        def discardable(root: int) -> bool:
            return all(discardable(op.callee.body) if isinstance(op.callee, Term)
                       else False if isinstance(op.callee, Given)
                       else op.callee.is_discardable
                       for i in _called(program, root) for op in program.bodies[i].ops
                       if isinstance(op.callee, (Prim, Term, Given)))
        return discardable(program.root)


def _called(program: PPProgram, root: int) -> list[int]:
    """The bodies the body `root` of `program` reaches through calls, itself included,
    but not through terms."""
    found, pending = {root}, [root]
    while pending:
        for op in program.bodies[pending.pop()].ops:
            if isinstance(op.callee, int) and op.callee not in found:
                found.add(op.callee)
                pending.append(op.callee)
    return sorted(found)


def _is_function(callee) -> bool:
    """Whether the continuous operation `callee` is a function of its arguments, which a
    draw, a coin flip and a categorical draw are not."""
    return not isinstance(callee, (Draw, Flip, Categorical, Given))
