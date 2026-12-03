"""Particles: the sampling engine for every PP.

A particle is one run of a PP forward: each parameter drawn, each continuous value computed
from the draws, each discrete variable drawn, and each observation multiplied into the
particle's weight `w`.  Over the particles, ``E[w 1{y in A}]`` is the unnormalised mass of
an event `A` of the outputs `y`, and ``E[w]`` the total.  Each step is a kernel applied to
each particle, so the argument of `pylea.sample.sweep` for estimates unbiased for the
unnormalised semantics holds step by step, with and without resampling, and the
certificates of `pylea.sample` apply as they do to a DPP.  Particles serve every PP; where
the batched evaluation (`pylea.pp.batched`) applies, it computes exactly the discrete part
that particles sample.

**What is sampled.**  Every exact replacement that applies is made first, and the rest is
sampled (`unfolded`).  Where elimination's analysis accepts the PP (`pylea.pp.eliminate`,
every parameter sampled, a selection a value its rules do not see through), rule 2 applies:
observed coin flips of a parameter are absorbed, the parameter drawn from its prior as
they update it, and the choosing variables whose values the updates depend on drawn
together from their exact posterior (`Updated`, `JointChoices`); the constants of the
updates cancel in every answer, which is normalised.  Otherwise the PP as written is
sampled.  A call that keeps the weight of observations and whose discrete part is small is
computed exactly at each particle (`CallAt`), as `pylea.sample.collapse` replaces a DPP
body by its table: the particle is weighed by the call's total probability at its values
rather than by 0 or 1.  A term is computed exactly at each particle where its program
eliminates the parameters it draws (`TermAt`), and estimated within an interval otherwise
(`TermNested`, `ParticleProgram`); a coin flip of a `prob` term whose program observes
nothing is a call of that program (`pylea.pp.selections.with_calls`).

**The program a particle runs** is the PP with every call spliced in, written as a DPP
body in which each continuous operation is a `DATA` primitive, identified by its slot, and
each continuous value a one-bit wire standing for it.  Each call of a PP body draws its own
parameters, as the semantics says; a call of a DPP body is its exact table where
`pylea.sample.collapse` affords one, and its primitives otherwise; each record of
`pylea.pp.ir.Given` is a call per occurrence.  A continuous value that depends on a
discrete one is computed per particle from the particle's bits, so selections
(`pylea.pp.selections`) need no rewriting.  Written so, the program goes through the
rewrites the sampling engine applies to a DPP, `pylea.sample.schedule.schedule`, with
observations propagated: every other reader of an observed wire reads its observed value,
an observation of a conjunction is one of each conjunct, an observed table becomes its
observed row.  None of them reads a `DATA` primitive, and none removes one that weighs.
Then each coin flip and categorical draw whose every result observations fix to a bit
pattern draws nothing: it multiplies the weight by the probability of that pattern
(`Observed`), as `pylea.sample.schedule.push_evidence` does for a table, so that no
particle is lost to it.

`ParticleProgram` is a `pylea.sample.sweep.SweepProgram` that runs each `DATA` primitive as
its operation: `pylea.sample.run` and `pylea.sample.pilot` run it as they run a DPP, in both
modes, for queries of discrete outputs; `ParticleParts` gives independent particles in the
format of the batched evaluation's parts, for continuous outputs and for terms estimated
within intervals.  A particle holds a byte per one-bit wire, as in `pylea.sample.sweep`; a
float per real value, with its complement where an operation gives one without
cancellation, as the batched evaluation computes it, under the key ``~w`` for the wire
`w`; an array per point of a simplex or table; and the ends of a value known within an
interval under ``("lo", w)`` and ``("hi", w)``.

**Exact coin flips.**  A coin flip of probability `q` per particle compares a 53-bit integer
`K` with ``floor(q 2**53)`` and, where the two are equal, draws again against the rest of
``q 2**53``: so its probability is exactly `q` for every float `q`.  The smaller of a
probability and its complement is the one compared, so that a probability near 1 keeps its
relative precision in its rare outcome.

    >>> from pylea import PP, Bool, Probability, flip, observe
    >>> @PP
    ... def checked() -> Bool:
    ...     theta = Probability.beta(2, 8)
    ...     observe(flip(theta))
    ...     return theta <= 0.5
    >>> as_written = ParticleProgram(checked.program(), checked._describe, rule_two=False)
    >>> as_written.binary_weights, as_written.conditions
    (False, True)
    >>> batch = as_written.run(1 << 14, np.random.default_rng(0))
    >>> bool(abs(batch.counts[1] / batch.total - 0.9453) < 0.01)
    True

As written, the observation weighs each particle by its draw of `theta`; the share of the
weight on ``theta <= 0.5`` estimates ``P(theta <= 0.5)`` under ``Beta(3, 8)``, 0.9453.
With rule 2 the observation is gone, `theta` drawn from ``Beta(3, 8)`` itself:

    >>> program = ParticleProgram(checked.program(), checked._describe)
    >>> program.binary_weights, program.conditions
    (True, False)
"""
from __future__ import annotations

import math
import sys
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from pylea.ir.body import Body, BodyBuilder, Op, prune_wires
from pylea.ir.prim import Prim, Tag
from pylea.pp.batched import (NESTED_ETA, Bounded, Real, _applied, _bounded_applied,
                              _component, beta_draws)
from pylea.pp.eliminate import Opaque
from pylea.pp.ir import (Categorical, Compare, Component, Constant, Continuous, Draw, Flip,
                         Given, Kind, Map, PPBody, PPProgram, Row, Scalar, Select, Simplex,
                         Term, kinds_of, signature)
from pylea.pp.ir import Apply
from pylea.pp.priors import Beta, Dirichlet, DirichletRows, Gamma, LogNormal, Normal, Uniform
from pylea.sample.cost_model import UNFOLDED_OPS_CAP
from pylea.sample.sweep import (_AND, _COLUMN, _CONST, _FLIP, _FREE, _NOT, _OR, _UNIFORM,
                                SweepProgram, _bit_planes, _pack)

if TYPE_CHECKING:
    from pylea.pp.batched import _Choices
    from pylea.pp.eliminate import _Eliminator, _Instance

# The step kinds of continuous operations, beside those of `pylea.sample.sweep` and
# `pylea.sample.packed`.
(_DRAW, _NUMBER, _APPLY, _COMPONENT, _ROW, _COMPARE, _MAP, _SELECT, _FLIP_OF,
 _CATEGORICAL_OF, _WEIGH_FLIP, _WEIGH_CATEGORICAL, _UPDATED, _JOINT, _TERM,
 _CALL, _NESTED) = range(16, 33)

# The integers a coin flip of a probability per particle draws: ``2**53`` values, the
# precision of a float.
_SCALE = float(1 << 53)


@dataclass(frozen=True, slots=True)
class Observed:
    """A coin flip or a categorical draw whose every result observations fix to the bit
    pattern `pattern`, read most significant first: a weight by the probability of that
    pattern, with nothing drawn."""

    callee: Flip | Categorical
    pattern: int


class TermAt:
    """A term computed exactly at each particle's arguments, as the batched evaluation
    computes a term at each sample: the program of `term`, analysed on its own (`analysis`,
    the analysis `top` of its main body, from `pylea.pp.eliminate.term_analysis`), is
    lowered with an index over the particles (`pylea.pp.batched._Lowered`), its discrete
    inputs given per particle, and contracted once per batch.  The value at a particle is
    the program's normalised table there; where `observes`, a particle at which the
    program's total probability is 0 has weight 0."""

    def __init__(self, program: PPProgram, term: Term, analysis: _Eliminator,
                 top: _Instance, observes: bool) -> None:
        from pylea.pp.batched import _ruled

        self.program, self.term, self.analysis, self.top = program, term, analysis, top
        self.observes = observes
        self._lowered: dict = {}
        _ruled(analysis, top)

    def at(self, planes: list, takes: tuple[Kind, ...], n: int, rng: np.random.Generator
           ) -> tuple[Real | np.ndarray, np.ndarray]:
        """The value at each of `n` particles, whose arguments `planes` hold, a real with
        its complement or a plane for each, and whether the program's total probability is
        0 there."""
        from pylea.pp.batched import _Lowered

        bits = max(1, (n - 1).bit_length())
        size = 1 << bits
        lowered = self._lowered.get(bits)
        if lowered is None:
            lowered = self._lowered[bits] = _Lowered(self.analysis, self.top, bits,
                                                     self.top.known, varying=True)
        body = self.program.bodies[self.term.body]
        arguments: dict = {}
        varying: dict[int, np.ndarray] = {}
        for w, plane, kind in zip(body.inputs, planes, takes):
            if isinstance(kind, int):
                if w in lowered.input_slots:
                    varying[w] = _padded(np.broadcast_to(plane, (n,)), size)
                continue
            value = self.top.values[w]
            assert isinstance(value, Opaque)
            (param,) = value.params
            arguments[param] = (Real(_padded(plane[0], size), None if plane[1] is None
                                     else _padded(plane[1], size))
                                if isinstance(kind, Scalar) else _padded(plane, size))
        table = lowered.by_column(rng, arguments, varying)[:, :n]
        values, zero = self.term.normalised(table)
        values = np.asarray(values)
        if self.term.kind == "probability_mass_function":
            return values.T.copy(), zero
        if self.term.kind == "prob":
            total = table.sum(axis=0)
            return Real(values, table[0] / np.where(total > 0, total, 1.0)), zero
        return Real(values), zero


class CallAt:
    """A call computed exactly at each particle's values: its analysis, `instance` of
    elimination's analysis of the PP (`analysis`), is lowered with an index over the
    particles (`pylea.pp.batched._Lowered`), its continuous inputs, its discrete inputs and
    the bits of the choosing variables given per particle, and contracted once per batch.
    At each particle the call's total mass, the weight of the observations in it and of
    those its caller makes of its outputs, weighs the particle, divided by `log_bound`, a
    bound of the mass known before sampling; the discrete outputs its caller reads are
    drawn from the particle's column.  With `count`, a call that returns nothing and is
    repeated `count` times, as a record of `given` occurring that often, weighs by its mass
    to that power.  `cost` is the predicted contraction cost of one particle."""

    def __init__(self, analysis: _Analysis, instance: _Instance, count: int = 1) -> None:
        self.analysis, self.instance, self.count = analysis, instance, count
        self._lowered: dict = {}
        # The lowering holds a table per sample only with at least one bit of index.
        probe = self._lowered_at(1)
        self.log_bound = probe.log_mass_bound
        self.cost = probe.predicted_cost() / 2
        body = analysis.eliminator.program.bodies[instance.body]
        kinds = kinds_of(body)
        self.continuous = [i for i, w in enumerate(body.outputs)
                           if not isinstance(kinds[w], int)]

    def _lowered_at(self, bits: int):
        from pylea.pp.batched import _Lowered

        found = self._lowered.get(bits)
        if found is None:
            found = self._lowered[bits] = _Lowered(
                self.analysis.eliminator, self.instance, bits, self.instance.known,
                varying=True, choices=self.analysis.choices)
        return found

    def at(self, planes: list, takes: tuple[Kind, ...], n: int, rng: np.random.Generator
           ) -> tuple[np.ndarray, np.ndarray | None, list]:
        """At each of `n` particles, whose inputs to the call and then whose bits of the
        choosing variables `planes` hold: the weight, the pattern of the discrete outputs
        drawn, `None` where the call returns none, and the values of its continuous
        outputs."""
        from pylea.eval.interp import evaluate_certified

        bits = max(1, (n - 1).bit_length())
        size = 1 << bits
        lowered = self._lowered_at(bits)
        body = self.analysis.eliminator.program.bodies[self.instance.body]
        given: dict = {}
        varying: dict[int, np.ndarray] = {}
        for w, plane, kind in zip(body.inputs, planes, takes):
            if isinstance(kind, int):
                if w in lowered.input_slots:
                    varying[w] = _padded(np.broadcast_to(plane, (n,)), size)
            else:
                given[w] = (Real(_padded(plane[0], size), None if plane[1] is None
                                 else _padded(plane[1], size))
                            if isinstance(kind, Scalar) else _padded(plane, size))
        choice_bits = {c: _padded(np.broadcast_to(plane, (n,)), size) for c, plane in
                       zip(self.analysis.choices.bits, planes[len(body.inputs):])}
        matrices, outputs = lowered.data(rng, {}, given, varying, choice_bits)
        plans, root = lowered._plans(matrices)
        result = evaluate_certified(plans, root)
        table = result.array
        if not lowered.reads:
            table = np.repeat(table, size, axis=1)
        masses = np.minimum(table[:, :n] * math.exp(result.log_scale - self.log_bound), 1.0)
        weight = np.minimum(masses.sum(axis=0), 1.0)
        rows = None
        if masses.shape[0] > 1:
            rows = _element(masses.T, rng)
        if self.count > 1:
            weight = weight ** self.count
        continuous = []
        for i in self.continuous:
            value = outputs[i]
            if isinstance(value, Real):
                value = Real(value.value[:n].copy(), None if value.complement is None
                             else value.complement[:n].copy())
            else:
                value = np.asarray(value)[:n].copy()
            continuous.append(value)
        return weight, rows, continuous


class TermNested:
    """A term whose program draws parameters that are sampled, estimated at each particle
    by sampling them, as the batched evaluation estimates such a term at each sample
    (`pylea.pp.batched.nested_estimate`): ``2**INNER_BITS`` inner samples of each particle
    give an interval holding the term's value with probability at least ``1 - eta`` there.
    Its value is a `pylea.pp.batched.Bounded`, and the weight its run has is given at the
    point and at the lower and upper ends.  `where` says what a message calls it."""

    def __init__(self, program: PPProgram, term: Term, analysis: _Eliminator,
                 top: _Instance, observes: bool, where: str) -> None:
        from pylea.pp.batched import _ruled

        self.program, self.term, self.analysis, self.top = program, term, analysis, top
        self.observes, self.where = observes, where
        self._lowered: dict = {}
        _ruled(analysis, top)

    def at(self, planes: list, takes: tuple[Kind, ...], n: int, rng: np.random.Generator,
           eta: float):
        """The bounds of the value at each of `n` particles, whose arguments `planes`
        hold, and the weight at the point and at the two ends."""
        from pylea.pp.batched import INNER_BITS, _Lowered, nested_estimate

        bits = max(1, (n - 1).bit_length())
        size = 1 << bits
        found = self._lowered.get((bits, INNER_BITS))
        if found is None:
            found = self._lowered[(bits, INNER_BITS)] = (
                _Lowered(self.analysis, self.top, bits + INNER_BITS, self.top.known,
                         varying=True),
                _Lowered(self.analysis, self.top, bits, self.top.known, varying=True))
        inner, bound = found
        body = self.program.bodies[self.term.body]
        args: list = []
        varying: dict[int, np.ndarray] = {}
        for w, plane, kind in zip(body.inputs, planes, takes):
            if isinstance(kind, int):
                args.append(None)
                if w in bound.input_slots:
                    varying[w] = _padded(np.broadcast_to(plane, (n,)), size)
            else:
                args.append(Real(_padded(plane[0], size), None if plane[1] is None
                                 else _padded(plane[1], size))
                            if isinstance(kind, Scalar) else _padded(plane, size))
        value, weight = nested_estimate(self.term, self.observes, self.top, body.inputs,
                                        inner, bound, args, size, eta, rng,
                                        lambda: self.where, varying or None)
        point = value.point
        point = (Real(point.value[:n], None if point.complement is None
                      else point.complement[:n]) if isinstance(point, Real)
                 else np.asarray(point)[:n])
        return (Bounded(point, value.low[:n], value.high[:n]),
                tuple(w[:n] for w in weight))


def _weighs(callee) -> bool:
    """Whether the operation `callee` multiplies the weight of particles: an observed step,
    a call computed exactly at each particle, a term whose program observes something."""
    return (isinstance(callee, (Observed, CallAt))
            or isinstance(callee, (TermAt, TermNested)) and callee.observes)


def _padded(x: np.ndarray, size: int) -> np.ndarray:
    """`x` with its last entry repeated up to `size` entries along its first axis."""
    if x.shape[0] == size:
        return np.asarray(x)
    return np.concatenate([x, np.repeat(x[-1:], size - x.shape[0], axis=0)])


@dataclass(frozen=True, slots=True)
class Operation:
    """The continuous operation a `DATA` primitive of an unfolded PP stands for: `callee`,
    the kind of each wire it reads and writes, in order, and what a message calls it."""

    callee: Continuous | Observed | Updated | JointChoices | TermAt | CallAt | TermNested
    takes: tuple[Kind, ...]
    gives: tuple[Kind, ...]
    where: str


@dataclass(frozen=True, slots=True)
class Updated:
    """A draw from `prior` whose parameters `params` rule 2 has updated
    (`pylea.pp.eliminate.Param`), reading the bits of the choosing variables `choices`
    where its updates depend on them."""

    prior: object
    params: tuple
    choices: tuple


@dataclass(frozen=True, slots=True)
class JointChoices:
    """The choosing variables whose values rule 2 updated parameters for, drawn together
    from their exact posterior, ``probabilities`` over the patterns of their `bits` bits,
    as the batched evaluation draws them (`pylea.pp.batched._Choices`)."""

    probabilities: tuple[float, ...]
    bits: int


@dataclass(frozen=True)
class Unfolded:
    """A PP without inputs with every call spliced in, as a DPP body whose `DATA` primitive
    of slot `s` stands for ``operations[s]``; its outputs are those of the main body.
    `rule_two` says whether the calls are those of elimination's analysis, rule 2 applied.
    """

    body: Body
    operations: tuple[Operation, ...]
    rule_two: bool = False

    def named(self) -> list[str]:
        """The name of each step: its operation's, or its primitive's tag."""
        return [type(self.operations[op.callee.params[0]].callee).__name__
                if op.callee.tag is Tag.DATA else op.callee.tag.name
                for op in self.body.ops if isinstance(op.callee, Prim)]

    def kinds(self) -> list[Kind]:
        """The kind of each wire of the body: one bit, or the continuous value it stands
        for."""
        kinds: list[Kind] = [1] * len(self.body.bits)
        for op in self.body.ops:
            prim = op.callee
            if isinstance(prim, Prim) and prim.tag is Tag.DATA:
                for w, kind in zip(op.outs, self.operations[prim.params[0]].gives):
                    kinds[w] = kind
        return kinds


def unfolded(program: PPProgram, describe: Callable[[int, int], str],
             rule_two: bool = True, exact_calls: bool = True) -> Unfolded:
    """`program`, a PP without inputs, with every call spliced in, scheduled, and its
    observed steps made weights, as the module docstring says; `describe` says what a
    message calls the step at a body and an op position.  With `rule_two`, where
    elimination's analysis accepts the PP (`pylea.pp.eliminate`, every parameter sampled
    and every selection a value its rules do not see through), the calls are those it
    analysed: the steps rule 2 absorbed left out, each other reader of an observed value
    reading the value, each parameter drawn from its prior as rule 2 updated it, and the
    choosing variables whose values the updates depend on drawn together from their exact
    posterior, as in the batched evaluation; the constants of the updates cancel in every
    answer, which is normalised.  Otherwise the calls are those of the PP as written.  With
    rule 2 and `exact_calls`, a call that carries the weight of observations and whose
    discrete part is small is computed exactly at each particle (`CallAt`).

        >>> from pylea import PP, Bool, Probability, flip, observe
        >>> @PP
        ... def coin() -> Bool:
        ...     return flip(Probability.beta(2, 8))
        >>> @PP
        ... def both() -> Bool:
        ...     first = coin()
        ...     observe(coin())
        ...     return first
        >>> unfolded(both.program(), both._describe, rule_two=False).named()
        ['Draw', 'Observed', 'Draw', 'Flip']
        >>> unfolded(both.program(), both._describe).named()
        ['Updated', 'Flip']

    Each call draws its own parameter.  As written, the observed coin flip of the second
    call is a weight; with rule 2 its parameter, which nothing else reads, is gone with it.
    Raises `ValueError` for a main body with inputs, which a query fixes first, and for a
    program of more than `pylea.sample.cost_model.UNFOLDED_OPS_CAP` steps.
    """
    from pylea.pp.fragment import BatchedEvaluationInfeasible
    from pylea.pp.selections import with_calls

    if program.main.inputs:
        raise ValueError("particles run a PP without inputs; a query fixes them first")
    program, describe = with_calls(program, describe)
    if rule_two:
        analysis = _analysed(program, describe)
        if analysis is not None:
            try:
                return _spliced(program, describe, analysis, exact_calls)
            except (ValueError, BatchedEvaluationInfeasible):
                pass
    return _spliced(program, describe, None)


def _spliced(program: PPProgram, describe: Callable[[int, int], str],
             analysis: _Analysis | None, exact_calls: bool = False) -> Unfolded:
    """`unfolded` of `program`, as written or from `analysis`."""
    from pylea.sample.schedule import schedule

    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, 20 * len(program.bodies) + 1000))
    try:
        unfolder = _Unfolder(program, describe, analysis, exact_calls)
        size = unfolder.size(program.root)
        if size > UNFOLDED_OPS_CAP:
            raise ValueError(
                f"particles would run {size} steps per sample of this PP, more than the "
                f"sampling engine accepts ({UNFOLDED_OPS_CAP})")
        outputs = unfolder.main()
    finally:
        sys.setrecursionlimit(limit)
    body = schedule(unfolder.b.finish((), outputs), propagate=True)
    flat = _with_observed_steps(body, unfolder.operations)
    return Unfolded(flat.body, flat.operations, analysis is not None)


@dataclass(frozen=True)
class _Analysis:
    """Elimination's analysis of a PP for particles: the eliminator, the analysis of the
    main body, and the choosing variables drawn from their posterior."""

    eliminator: _Eliminator
    top: _Instance
    choices: _Choices


def _analysed(program: PPProgram, describe: Callable[[int, int], str]) -> _Analysis | None:
    """Elimination's analysis of `program` with every parameter sampled and every
    selection a value its rules do not see through, rule 2 decided; `None` where it refuses
    the PP."""
    from pylea.pp.batched import _Choices
    from pylea.pp.eliminate import _Eliminator
    from pylea.pp.fragment import BatchedEvaluationInfeasible

    try:
        eliminator = _Eliminator(program, describe, sampling=True, selections=True)
        top, outputs = eliminator.analyse(program.root, [])
        eliminator.decide(top)
        eliminator._sample(eliminator.params)
        eliminator.classify(top, outputs)
        choices = _Choices(eliminator, top)
    except (ValueError, BatchedEvaluationInfeasible):
        return None
    return _Analysis(eliminator, top, choices)


class _Unfolder:
    """The splicing of one program into one DPP body: the body and the operations written
    so far, the constant each wire holds where it holds one, and the exact table of each
    DPP body that has one; with `analysis`, the calls are its instances."""

    def __init__(self, program: PPProgram, describe: Callable[[int, int], str],
                 analysis: _Analysis | None = None, exact_calls: bool = False) -> None:
        self.program = program
        self.exact_calls = exact_calls
        self.describe = describe
        self.analysis = analysis
        self.b = BodyBuilder(())
        self.operations: list[Operation] = []
        self.known: dict[int, object] = {}
        self.tables = _dpp_tables(program)
        self.choice_wire: dict = {}
        self._exact_calls: dict = {}
        self._sizes: dict[int, int] = {}

    def emit(self, callee, args, where: str, takes: tuple[Kind, ...] | None = None,
             gives: tuple[Kind, ...] | None = None) -> list[int]:
        """The result wires of ``callee(args)``, now written: a primitive as itself, a
        continuous operation as the `DATA` primitive of a slot of its own, reading and
        writing wires of the kinds `takes` and `gives` where its signature does not say.
        The `DATA` primitive of an operation that weighs the particles (`_weighs`) is not
        discardable, so that no rewrite removes it where nothing reads its results."""
        if isinstance(callee, Prim):
            outs = list(self.b.emit(callee, tuple(args)))
            if callee.tag is Tag.CONST:
                value, n = callee.params
                self.known.update((w, (value >> (n - 1 - i)) & 1)
                                  for i, w in enumerate(outs))
            return outs
        if takes is None or gives is None:
            takes, gives = signature(callee, self.program.bodies)
        slot = len(self.operations)
        self.operations.append(Operation(callee, takes, gives, where))
        outs = list(self.b.emit(Prim.data_table(slot, len(takes), len(gives),
                                                not _weighs(callee)), tuple(args)))
        if isinstance(callee, Constant):
            self.known[outs[0]] = callee.value
        return outs

    def size(self, index: int) -> int:
        """A bound of the steps a call of body `index` writes."""
        found = self._sizes.get(index)
        if found is not None:
            return found
        body = self.program.bodies[index]
        if isinstance(body, Body):
            total = 1 if index in self.tables else sum(
                1 if isinstance(op.callee, Prim) else self.size(op.callee) for op in body.ops)
        else:
            total = 2 * len(body.outputs) + 2
            for op in body.ops:
                callee = op.callee
                if isinstance(callee, int):
                    total += self.size(callee)
                elif isinstance(callee, Given):
                    target = self.program.bodies[callee.body]
                    total += sum(callee.counts) * (len(target.inputs) + self.size(callee.body)
                                                   + len(target.outputs))
                elif isinstance(callee, Term):
                    total += 3 + self.size(callee.body)
                else:
                    total += 1
        self._sizes[index] = total
        return total

    def main(self) -> list[int]:
        """The output wires of the main body, its steps now written, after the choosing
        variables drawn from their posterior."""
        analysis = self.analysis
        if analysis is None:
            return self.body(self.program.root, [], "the main function")
        choices = analysis.choices
        if choices.bits:
            n = len(choices.bits)
            outs = self.emit(JointChoices(tuple(float(x) for x in choices._probabilities), n),
                             (), "the choosing variables", (), (1,) * n)
            self.choice_wire = dict(zip(choices.bits, outs))
        return self.body(self.program.root, [], "the main function", analysis.top)

    def body(self, index: int, inputs: list[int], where: str, instance=None) -> list[int]:
        """The output wires of a call of body `index` with the input wires `inputs`, its
        steps now written; `where` is what a message calls the call.  With `instance`, the
        call's analysis, as `pylea.pp.eliminate._Lowering.lower` lowers it: only the outputs
        the caller reads are returned, the others observed here or not read."""
        from pylea.pp.eliminate import _observed_here
        from pylea.pp.partial import READ

        body = self.program.bodies[index]
        if isinstance(body, Body):
            return self.dpp(index, inputs, where)
        kinds = kinds_of(body)
        wire: dict[int, int] = dict(zip(body.inputs, inputs))
        read = self._reader(kinds, wire, instance)
        for j, op in enumerate(body.ops):
            if instance is not None and j in instance.removed:
                continue
            here = self.describe(index, j)
            callee = op.callee
            args = [read(j, w) for w in op.args]
            if instance is not None and j in instance.sampled_choices:
                outs = [self.choice_wire[instance.choice_of[w]] for w in op.outs]
            elif isinstance(callee, int):
                inner = instance.calls.get(j) if instance is not None else None
                exact = self._exact(inner) if inner is not None else None
                returned = iter(self.body(callee, args, here, inner) if exact is None
                                else self.exact_call(exact, args, here))
                if inner is None:
                    outs = list(returned)
                else:
                    for w, context in zip(op.outs, inner.contexts):
                        if not isinstance(kinds[w], int) or context is READ:
                            wire[w] = next(returned)
                    continue
            elif isinstance(callee, Given):
                self.given(callee, args, here,
                           instance.given.get(j) if instance is not None else None)
                continue
            elif instance is not None and j in instance.constants:
                pattern, n = instance.constants[j]
                outs = self.emit(Prim.const(pattern, n), (), here)
            elif instance is not None and isinstance(callee, Draw):
                params = instance.draws[j]
                choices = tuple(dict.fromkeys(c for p in params for c in p.choices))
                outs = self.emit(Updated(callee.prior, params, choices),
                                 [self.choice_wire[c] for c in choices], here,
                                 (1,) * len(choices), signature(callee, ())[1])
            elif isinstance(callee, Term):
                outs = self.term(callee, args, here, instance, j, op.outs[0])
            else:
                outs = self.emit(callee, args, here)
            wire.update(zip(op.outs, outs))
        if instance is None:
            return [wire[w] for w in body.outputs]
        if instance.zero:
            (one,) = self.emit(Prim.const(1, 1), (), where)
            self.emit(Prim.from_matrix(np.array([[0.0, 0.0]])), (one,), where)
        for w, context in zip(body.outputs, instance.contexts):
            if isinstance(kinds[w], int) and _observed_here(instance, body, w):
                row = np.zeros((1, 2))
                row[0, context] = 1.0
                self.emit(Prim.from_matrix(row), (wire[w] if w in wire else read(None, w),),
                          where)
        return [read(None, w) for w, context in zip(body.outputs, instance.contexts)
                if not isinstance(kinds[w], int) or context is READ]

    def _term_step(self, term: Term, bits: list[int | None], where: str,
                   observes: bool) -> TermAt | TermNested:
        """The step computing `term` at each particle, its discrete inputs of the bits
        `bits` where known: its program, rooted at its body and with its selections
        rewritten (`pylea.pp.selections.rewritten`), as the batched evaluation computes a
        term, analysed on its own (`pylea.pp.eliminate.term_analysis`); exactly where it
        eliminates every parameter it draws (`TermAt`), within an interval otherwise
        (`TermNested`).  Raises `ValueError` where the rewrite refuses the program, or where
        it has a term estimated by sampling and draws parameters that are sampled itself."""
        from pylea.pp.eliminate import term_analysis
        from pylea.pp.fragment import BatchedEvaluationInfeasible
        from pylea.pp.selections import rewritten

        try:
            rewrite = rewritten(PPProgram(self.program.bodies, term.body), self.describe,
                                BatchedEvaluationInfeasible)
            sub, top, nested = term_analysis(rewrite.program, rewrite.describe, term, bits,
                                             where, groups=rewrite.groups,
                                             guards=rewrite.guards)
        except BatchedEvaluationInfeasible as exc:
            raise ValueError(f"{where}: {exc}") from None
        if nested and any(inner.nested for inner in sub._instances(top)):
            raise ValueError(f"{where} is a term whose program has a term estimated by "
                             "sampling and draws parameters that are sampled itself; "
                             "particles estimate terms by sampling at one depth only")
        if nested:
            return TermNested(rewrite.program, term, sub, top, observes, where)
        return TermAt(rewrite.program, term, sub, top, observes)

    def _exact(self, instance, count: int = 1) -> CallAt | None:
        """The call `instance` computed exactly at each particle (`CallAt`), where it carries
        the weight of observations, computes no continuous value from a discrete one and no
        term by sampling, returns at most `pylea.sample.cost_model.COLLAPSE_OUT_BITS`
        discrete outputs, and its contraction costs at most
        `pylea.sample.cost_model.COLLAPSE_COST_CAP` per particle, the limits within which
        the sampling engine replaces a DPP body by its exact table; with `count`, repeated
        that often, as one step where it returns nothing.  `None` otherwise."""
        from pylea.pp.fragment import BatchedEvaluationInfeasible
        from pylea.pp.partial import READ
        from pylea.sample.cost_model import COLLAPSE_COST_CAP, COLLAPSE_OUT_BITS

        analysis = self.analysis
        assert analysis is not None
        if not self.exact_calls:
            return None
        key = (id(instance), count)
        if key in self._exact_calls:
            return self._exact_calls[key]
        found = None
        body = self.program.bodies[instance.body]
        kinds = kinds_of(body)
        read = [w for w, context in zip(body.outputs, instance.contexts)
                if isinstance(kinds[w], int) and context is READ]
        returns = bool(read) or any(not isinstance(kinds[w], int) for w in body.outputs)
        if (len(read) <= COLLAPSE_OUT_BITS and _observes(analysis.eliminator, instance)
                and _plain(analysis.eliminator, instance)):
            try:
                found = CallAt(analysis, instance, 1 if returns else count)
            except (ValueError, BatchedEvaluationInfeasible):
                found = None
            if found is not None and found.cost > COLLAPSE_COST_CAP:
                found = None
        self._exact_calls[key] = found
        return found

    def exact_call(self, call: CallAt, args: list[int], where: str) -> list[int]:
        """The output wires of the call computed exactly at each particle: the discrete
        ones its caller reads, then the continuous ones, as the analysed call returns
        them."""
        body = self.program.bodies[call.instance.body]
        kinds = kinds_of(body)
        from pylea.pp.partial import READ

        takes = tuple(kinds[w] for w in body.inputs) + (1,) * len(self.choice_wire)
        read = [w for w, context in zip(body.outputs, call.instance.contexts)
                if isinstance(kinds[w], int) and context is READ]
        gives = (1,) * len(read) + tuple(kinds[w] for w in body.outputs
                                         if not isinstance(kinds[w], int))
        outs = self.emit(call, list(args) + list(self.choice_wire.values()), where, takes,
                         gives)
        returned: dict[int, int] = dict(zip(read, outs))
        continuous = iter(outs[len(read):])
        for w in body.outputs:
            if not isinstance(kinds[w], int):
                returned[w] = next(continuous)
        return [returned[w] for w, context in zip(body.outputs, call.instance.contexts)
                if not isinstance(kinds[w], int) or context is READ]

    def _reader(self, kinds, wire: dict[int, int], instance):
        """The wire a step reads for each of its arguments: as written, the wire itself;
        with `instance`, as `pylea.pp.eliminate._Lowering.lower` reads a discrete one: the
        value a cone pins it to, outside that cone or where rule 2 removed the step
        computing it; the wire itself; or a constant, for a wire no live step computes,
        which the step does not depend on."""
        if instance is None:
            return lambda j, w: wire[w]
        found = instance.facts
        constants: dict[int, int] = {}

        def constant(bit: int) -> int:
            if bit not in constants:
                (constants[bit],) = self.emit(Prim.const(bit, 1), (), "a constant")
            return constants[bit]

        def read(j: int | None, w: int) -> int:
            if not isinstance(kinds[w], int):
                return wire[w]
            pin = found.pins.get(w)
            if pin is not None and (w not in wire or j is None
                                    or j not in found.cones[pin[1]].ops):
                return constant(pin[0])
            if w in wire:
                return wire[w]
            bit = found.seen(j, w) if j is not None else found.bits.get(w)
            return constant(bit if bit is not None else 0)
        return read

    def dpp(self, index: int, inputs: list[int], where: str) -> list[int]:
        """The output wires of a call of the DPP body `index`: its exact table, or its
        primitives."""
        table = self.tables.get(index)
        if table is not None:
            return self.emit(table, inputs, where)
        body = self.program.bodies[index]
        assert isinstance(body, Body)
        wire = dict(zip(body.inputs, inputs))
        for op in body.ops:
            args = [wire[w] for w in op.args]
            outs = (self.emit(op.callee, args, where) if isinstance(op.callee, Prim)
                    else self.dpp(op.callee, args, where))
            wire.update(zip(op.outs, outs))
        return [wire[w] for w in body.outputs]

    def given(self, given: Given, args: list[int], where: str, records=None) -> None:
        """Nothing, having written each record of `given` as a call per occurrence, with
        constants for the inputs the record gives and the observations of its outputs;
        with `records`, the analysis of each distinct record's call and its count, as
        `pylea.pp.eliminate._Lowering._lower_given` lowers them: a record whose call keeps
        no step is left out, rule 2 having absorbed it."""
        target = self.program.bodies[given.body]
        kinds = kinds_of(target)
        for k, ((inputs, observed), count) in enumerate(zip(given.records, given.counts)):
            inner = records[k][0] if records is not None else None
            if inner is not None and len(inner.removed) == len(target.ops):
                if inner.zero:
                    (one,) = self.emit(Prim.const(1, 1), (), where)
                    self.emit(Prim.from_matrix(np.array([[0.0, 0.0]])), (one,), where)
                continue
            exact = self._exact(inner, count) if inner is not None else None
            for _ in range(1 if exact is not None and exact.count == count else count):
                free = iter(args)
                values: list[int] = []
                for w, v in zip(target.inputs, inputs):
                    if v is None:
                        values.append(next(free))
                    elif isinstance(kinds[w], int):
                        values.extend(self.emit(Prim.const(int(v), 1), (), where))
                    else:
                        values.extend(self.emit(Constant(float(v)), (), where))
                if exact is not None:
                    self.exact_call(exact, values, where)
                    continue
                if inner is not None:
                    self.body(given.body, values, where, inner)
                    continue
                outs = self.body(given.body, values, where)
                for out, bit in zip(outs, observed):
                    if bit is not None:
                        row = np.zeros((1, 2))
                        row[0, bit] = 1.0
                        self.emit(Prim.from_matrix(row), (out,), where)

    def term(self, term: Term, args: list[int], where: str, instance=None,
             j: int | None = None, out: int | None = None) -> list[int]:
        """The wire of the value of `term`, step `j` of the call `instance` where given,
        reading `args`: a number where its arguments are constants, computed exactly, or
        with `instance` as the analysis computed it; otherwise its value at each particle
        (`TermAt`).  Where its program has total probability 0 at constants, a step of
        weight 0 too, which with `instance` the instance's `zero` makes."""
        from pylea.pp.eliminate import _raw
        from pylea.pp.mean import observes_nothing
        from pylea.pp.terms import exact_value

        target = self.program.bodies[term.body]
        takes = tuple(kinds_of(target)[w] for w in target.inputs)
        gives = (term.gives,)
        observes = not observes_nothing(self.program, term.body)
        if instance is not None:
            if j in instance.terms:
                bits: list[int | None] = list(instance.terms[j][2].known)
                return self.emit(self._term_step(term, bits, where, observes), args, where,
                                 takes, gives)
            value = instance.values.get(out)
            raw = _raw(value) if value is not None else None
            assert raw is not None, where
            return self.emit(Constant(raw), (), where)
        if any(a not in self.known for a in args):
            bits = [bit if isinstance(k, int) and isinstance(bit := self.known.get(a), int)
                    else None for a, k in zip(args, takes)]
            return self.emit(self._term_step(term, bits, where, observes), args, where,
                             takes, gives)
        raws = [_raw_constant(self.known[a]) for a in args]
        value = exact_value(self.program, term, raws, self.describe)
        if value is None:
            (one,) = self.emit(Prim.const(1, 1), (), where)
            self.emit(Prim.from_matrix(np.array([[0.0, 0.0]])), (one,), where)
            value = (tuple(1.0 / len(term.patterns) for _ in term.patterns)
                     if term.kind == "probability_mass_function"
                     else min(term.values) if term.values else 0.0)
        return self.emit(Constant(value), (), where)


def _observes(eliminator, instance) -> bool:
    """Whether the call `instance` keeps the weight of an observation: a weight in it or
    in a call below it, or an observation of an output its caller made."""
    from pylea.pp.eliminate import _observed_here
    from pylea.pp.mean import observes_nothing

    program = eliminator.program
    body = program.bodies[instance.body]
    kinds = kinds_of(body)
    if instance.zero or any(isinstance(kinds[w], int) and _observed_here(instance, body, w)
                            for w in body.outputs):
        return True
    for j, op in enumerate(body.ops):
        if j in instance.removed:
            continue
        callee = op.callee
        if isinstance(callee, Prim) and (not op.outs or not callee.is_discardable):
            return True
        if isinstance(callee, int):
            inner = instance.calls.get(j)
            if (not eliminator._dpp_discardable[callee] if inner is None
                    else _observes(eliminator, inner)):
                return True
        if isinstance(callee, Given) and any(
                inner is None or len(inner.removed) < len(program.bodies[callee.body].ops)
                for inner, _ in instance.given[j]):
            return True
        if isinstance(callee, Term) and not observes_nothing(program, callee.body):
            return True
    return False


def _plain(eliminator, instance) -> bool:
    """Whether the call `instance`, and every call below it, computes no continuous value
    from a discrete one and no term by sampling: what the batched evaluation's lowering of
    a call computes at each sample."""
    body = eliminator.program.bodies[instance.body]
    if instance.nested:
        return False
    for j, op in enumerate(body.ops):
        if j in instance.removed:
            continue
        callee = op.callee
        if isinstance(callee, Select) or isinstance(callee, Map) and any(
                isinstance(k, int) for k in callee.takes):
            return False
    return all(_plain(eliminator, inner) for inner in instance.calls.values()) and all(
        inner is None or _plain(eliminator, inner)
        for records in instance.given.values() for inner, _ in records)


def _raw_constant(value):
    """A constant as `pylea.pp.terms.exact_value` takes an argument."""
    if isinstance(value, tuple):
        return value
    return int(value) if isinstance(value, int) else float(value)  # type: ignore[arg-type]


def _dpp_tables(program: PPProgram) -> dict[int, Prim]:
    """The exact table of each DPP body of `program` that `pylea.sample.collapse` affords,
    its callees' tables spliced in first."""
    from pylea.sample.collapse import exact_table, with_tables

    tables: dict[int, Prim] = {}
    done: set[int] = set()

    def visit(i: int) -> None:
        if i in done:
            return
        done.add(i)
        body = program.bodies[i]
        assert isinstance(body, Body)
        for c in body.callees():
            visit(c)
        rewritten = with_tables(body, tables)
        if any(op.is_call for op in rewritten.ops):
            return                      # an uncollapsed callee survives inside
        table = exact_table(rewritten)
        if table is not None:
            tables[i] = table

    for i, b in enumerate(program.bodies):
        if isinstance(b, Body):
            visit(i)
    return tables


def _with_observed_steps(body: Body, operations: list[Operation]) -> Unfolded:
    """`body` with each coin flip and categorical draw whose every result only observations
    read made a weight by the probability of the observed pattern (`Observed`), and those
    observations removed.  An observation is an observe of the wire, of its negation, or a
    one-row table holding 1 at one bit and 0 at the other."""
    ops = body.ops
    readers: dict[int, list[int]] = {}
    for i, op in enumerate(ops):
        for w in op.args:
            readers.setdefault(w, []).append(i)
    outputs = set(body.outputs)

    def fixed(w: int) -> tuple[int, set[int]] | None:
        """The bit the observations reading `w` fix it to, and their steps; `None` where
        something else reads it, or nothing does, or two observations disagree."""
        if w in outputs or not readers.get(w):
            return None
        bit: int | None = None
        observers: set[int] = set()
        for r in readers[w]:
            prim = ops[r].callee
            assert isinstance(prim, Prim)
            if len(ops[r].args) != 1:
                return None
            if prim.tag is Tag.OBSERVE:
                found, by = 1, {r}
            elif prim.tag is Tag.NOT and (inner := fixed(ops[r].outs[0])) is not None:
                found, by = 1 - inner[0], {r} | inner[1]
            elif prim.out_bits == 0 and (indicated := _indicated(prim)) is not None:
                found, by = indicated, {r}
            else:
                return None
            if bit is not None and found != bit:
                return None
            bit = found
            observers |= by
        assert bit is not None
        return bit, observers

    operations = list(operations)
    removed: set[int] = set()
    replaced: dict[int, Op] = {}
    for i, op in enumerate(ops):
        prim = op.callee
        assert isinstance(prim, Prim)
        if prim.tag is not Tag.DATA or i in removed:
            continue
        operation = operations[prim.params[0]]
        if not isinstance(operation.callee, (Flip, Categorical)):
            continue
        found = [fixed(w) for w in op.outs]
        if any(f is None for f in found):
            continue
        pattern = 0
        for f in found:
            assert f is not None
            pattern = (pattern << 1) | f[0]
            removed |= f[1]
        slot = len(operations)
        operations.append(Operation(Observed(operation.callee, pattern), operation.takes,
                                    (), operation.where))
        replaced[i] = Op(Prim.data_table(slot, prim.in_bits, 0, False), op.args, ())
    kept = tuple(replaced.get(i, op) for i, op in enumerate(ops) if i not in removed)
    return Unfolded(prune_wires(Body(body.bits, body.inputs, body.outputs, kept)),
                    tuple(operations))


def _indicated(prim: Prim) -> int | None:
    """The bit a one-row table over one bit admits, where it holds 1 at that bit and 0 at
    the other; `None` otherwise."""
    if prim.in_bits != 1 or prim.tag is Tag.DATA:
        return None
    row = np.asarray(prim.matrix, dtype=float).ravel()
    if row.tolist() == [1.0, 0.0]:
        return 0
    if row.tolist() == [0.0, 1.0]:
        return 1
    return None


class ParticleProgram(SweepProgram):
    """A PP without inputs prepared for particles: its unfolded body (`unfolded`) as a
    `pylea.sample.sweep.SweepProgram` whose `DATA` primitives run as the continuous
    operations they stand for.  `describe` says what a message calls the step at a body
    and an op position of `program`.  `out_bits` counts the discrete outputs, which `run`
    and `run_blocks` count; `continuous_outputs` are the wires of the others;
    `peak_planes` bounds the bytes a particle holds at once; `rule_two` and `exact_calls`
    are those of `unfolded`, and `rule_two_applied` says whether rule 2 applied.

    **Terms estimated by sampling** (`TermNested`).  A value computed from such a term is
    known at each particle within ends (`pylea.pp.batched.Bounded`), by interval
    arithmetic, and the program runs in one of three modes, `mode`: ``"point"`` reads the
    estimates; ``"low"`` draws each step reading such a value from its column at the lower
    ends of its entries, a coin flip of ``p`` in ``[l, h]`` from ``(1 - h, l)`` and a
    comparison its ends do not decide from ``(0, 0)``, weighing the particle by the
    column's mass; ``"high"`` from its column at the upper ends, ``(1 - l, h)`` and
    ``(1, 1)``, divided by a bound of the column's mass, 2 or the number of elements of a
    categorical draw, whose logarithms add up to `upper_log`.  A run in each mode is
    unbiased for the batched evaluation's table at those ends, which brackets the exact one
    wherever the terms' intervals hold, which fails at a particle with probability at most
    `eta`.  `nested` says whether the program has such a term.

    Raises what `unfolded` raises, and `ValueError` for a `map`, a term or a call computed
    exactly reading a value computed from a term estimated by sampling, which nothing
    bounds.
    """

    def __init__(self, program: PPProgram, describe: Callable[[int, int], str],
                 rule_two: bool = True, exact_calls: bool = True):
        flat = unfolded(program, describe, rule_two, exact_calls)
        self.rule_two_applied = flat.rule_two
        body = flat.body
        self._operations = flat.operations
        kinds = self._kinds = flat.kinds()
        discrete = tuple(w for w in body.outputs if isinstance(kinds[w], int))
        self.continuous_outputs = tuple(w for w in body.outputs
                                        if not isinstance(kinds[w], int))
        self.body = Body(body.bits, (), discrete, body.ops)
        self.out_bits = len(discrete)
        self.log_scale = 0.0
        self._binary = True
        self._inputs = {}
        self.unfolded_ops = len(body.ops)
        self.mode = "point"
        self.upper_log, nested = self._bounded_steps(body)
        self.nested = nested > 0
        self.eta = NESTED_ETA / nested if nested else 0.0
        self.output_kinds = tuple(kinds[w] for w in body.outputs)
        steps, self.n_stages = self._preprocess(body.ops, body.outputs, ())
        self._steps = tuple(_with_complements(steps, kinds))
        self.binary_weights = self._binary and not self.nested
        self.peak_planes = self._peak_bytes()

    def _bounded_steps(self, body: Body) -> tuple[float, int]:
        """The logarithm of the product of the bounds of the columns read at the upper ends
        in mode ``"high"``, and the number of terms estimated by sampling; `ValueError` for
        a step nothing bounds reading a value computed from one."""
        bounded: set[int] = set()
        upper_log = 0.0
        nested = 0
        for op in body.ops:
            prim = op.callee
            if not isinstance(prim, Prim) or prim.tag is not Tag.DATA:
                continue
            operation = self._operations[prim.params[0]]
            callee = operation.callee
            reads = any(w in bounded for w in op.args)
            if reads and isinstance(callee, (Map, TermAt, TermNested, CallAt)):
                kind = ("a map" if isinstance(callee, Map) else "a term"
                        if isinstance(callee, (TermAt, TermNested)) else "a call")
                raise ValueError(f"{operation.where} reads a value computed from a term "
                                 "estimated by sampling, which bounds it only within an "
                                 f"interval; nothing bounds {kind} of such a value")
            if isinstance(callee, TermNested):
                bounded.update(op.outs)
                nested += 1
            elif reads and isinstance(callee, (Apply, Component, Select)):
                bounded.update(op.outs)
            elif reads and isinstance(callee, (Flip, Compare)):
                upper_log += math.log(2.0)
            elif reads and isinstance(callee, Categorical):
                upper_log += math.log(len(callee.patterns))
        return upper_log, nested

    @cached_property
    def packed(self):
        """`None`: the packed kernel holds bits only."""
        return None

    def _movable_mass(self, op) -> float | None:
        prim = op.callee
        if prim.tag is Tag.DATA and _weighs(self._operations[prim.params[0]].callee):
            return None                 # a weight stays where it stands
        return super()._movable_mass(op)

    def _encode(self, op) -> tuple[tuple, bool]:
        prim = op.callee
        if prim.tag is not Tag.DATA:
            return super()._encode(op)
        operation = self._operations[prim.params[0]]
        callee = operation.callee
        a, o, where = op.args, op.outs, operation.where
        if isinstance(callee, Draw):
            return (_DRAW, callee.prior, o[0], where), False
        if isinstance(callee, Constant):
            return (_NUMBER, callee.value, o[0]), False
        if isinstance(callee, Apply):
            return (_APPLY, callee.operation, a, o[0], where), False
        if isinstance(callee, Component):
            return (_COMPONENT, callee.index, a[0], o[0]), False
        if isinstance(callee, Row):
            return (_ROW, callee.index, a[0], o[0]), False
        if isinstance(callee, Compare):
            return (_COMPARE, callee, a[0], a[1], o[0]), False
        if isinstance(callee, Map):
            return (_MAP, callee, a, operation.takes, o, where), False
        if isinstance(callee, Select):
            k = len(a) - (1 << callee.bits)
            return (_SELECT, a[:k], a[k:], o[0]), False
        if isinstance(callee, Flip):
            return (_FLIP_OF, a[0], o[0]), False
        if isinstance(callee, Categorical):
            return (_CATEGORICAL_OF, callee, a, o), False
        if isinstance(callee, Updated):
            return (_UPDATED, callee, a, o[0], where), False
        if isinstance(callee, JointChoices):
            return (_JOINT, np.asarray(callee.probabilities), o), False
        if isinstance(callee, CallAt):
            self._binary = False
            self.log_scale += callee.log_bound * callee.count
            return (_CALL, callee, a, operation.takes, o, where), True
        if isinstance(callee, TermAt):
            if callee.observes:
                self._binary = False
            return (_TERM, callee, a, operation.takes, o[0], where), callee.observes
        if isinstance(callee, TermNested):
            if callee.observes:
                self._binary = False
            return (_NESTED, callee, a, operation.takes, o[0], where), callee.observes
        assert isinstance(callee, Observed), callee
        self._binary = False
        if isinstance(callee.callee, Flip):
            return (_WEIGH_FLIP, a[0], callee.pattern), True
        return (_WEIGH_CATEGORICAL, callee.callee, a, callee.pattern), True

    def _extended(self, step: tuple, vals: dict, weights: np.ndarray,
                  rng: np.random.Generator, n: int) -> bool:
        kind = step[0]
        bits = self.body.bits
        if self.nested and any(("lo", w) in vals for w in _read(step)):
            return self._bounded(step, vals, weights, rng, n)
        if kind is _DRAW:
            _, prior, out, where = step
            _store(vals, out, _drawn(prior, rng, n, where))
        elif kind is _UPDATED:
            from pylea.pp.batched import sampled

            _, callee, args, out, where = step
            bits_of = {c: np.broadcast_to(vals[w], (n,)) for c, w in zip(callee.choices, args)}
            drawn = sampled(callee.prior, callee.params, rng, n, bits_of)
            _store(vals, out, _checked(drawn, callee.prior, where))
        elif kind is _TERM:
            _, callee, args, takes, out, where = step
            planes = [(vals[w], vals.get(~w)) if isinstance(k, Scalar) else vals[w]
                      for w, k in zip(args, takes)]
            try:
                value, zero = callee.at(planes, takes, n, rng)
            except ValueError as exc:
                raise ValueError(f"{where}: {exc}") from None
            _store(vals, out, value)
            if callee.observes:
                np.multiply(weights, ~zero, out=weights)
                return True
        elif kind is _CALL:
            _, callee, args, takes, outs, where = step
            planes = [(vals[w], vals.get(~w)) if isinstance(k, Scalar) else vals[w]
                      for w, k in zip(args, takes)]
            try:
                weight, rows, continuous = callee.at(planes, takes, n, rng)
            except ValueError as exc:
                raise ValueError(f"{where}: {exc}") from None
            np.multiply(weights, weight, out=weights)
            discrete = len(outs) - len(continuous)
            if rows is not None:
                for w, plane in _bit_planes(rows, outs[:discrete]):
                    vals[w] = plane
            elif discrete:
                for w in outs[:discrete]:
                    vals[w] = np.zeros(n, dtype=np.uint8)
            for w, value in zip(outs[discrete:], continuous):
                _store(vals, w, value)
            return True
        elif kind is _NESTED:
            _, callee, args, takes, out, where = step
            planes = [(vals[w], vals.get(~w)) if isinstance(k, Scalar) else vals[w]
                      for w, k in zip(args, takes)]
            try:
                value, weight = callee.at(planes, takes, n, rng, self.eta)
            except ValueError as exc:
                raise ValueError(f"{where}: {exc}") from None
            _store_bounded(vals, out, value)
            if callee.observes:
                np.multiply(weights, weight[_MODES.index(self.mode)], out=weights)
                return True
        elif kind is _JOINT:
            _, probabilities, outs = step
            joint = rng.choice(probabilities.size, n, p=probabilities)
            for w, plane in _bit_planes(joint, outs):
                vals[w] = plane
        elif kind is _NUMBER:
            _store(vals, step[2], _number(step[1], n))
        elif kind is _APPLY:
            _, operation, args, out, where = step
            xs = [_real(vals, w) for w in args]
            result = _applied(operation, xs, lambda: where)
            planes = [x.value for x in xs] + [x.complement for x in xs]
            if any(result.value is p or result.complement is p for p in planes):
                result = Real(result.value.copy(), None if result.complement is None
                              else result.complement.copy())
            _store(vals, out, result)
        elif kind is _COMPONENT:
            _, index, arg, out = step
            part = _component(vals[arg], index)
            _store(vals, out, Real(part.value.copy(), part.complement))
        elif kind is _ROW:
            _, index, arg, out = step
            vals[out] = vals[arg][:, index, :].copy()
        elif kind is _COMPARE:
            _, callee, x, y, out = step
            holds = callee.evaluate(vals[x], vals[y])
            vals[out] = np.asarray(holds, dtype=np.uint8)
        elif kind is _MAP:
            _, callee, args, takes, outs, where = step
            _mapped(callee, [vals[w] for w in args], takes, outs, vals, n, where)
        elif kind is _SELECT:
            _, selector, values, out = step
            pattern = _pack(vals, selector, bits, n)
            columns = np.arange(n)
            vals[out] = np.stack([vals[w] for w in values])[pattern, columns]
            if all(~w in vals for w in values):
                vals[~out] = np.stack([vals[~w] for w in values])[pattern, columns]
        elif kind is _FLIP_OF:
            _, p, out = step
            vals[out] = _bernoulli(rng, vals[p], vals.get(~p))
        elif kind is _CATEGORICAL_OF:
            _, callee, args, outs = step
            point = _point_of(callee, vals, args, bits, n)
            chosen = np.asarray(callee.patterns, dtype=np.int64)[_element(point, rng)]
            for w, plane in _bit_planes(chosen, outs):
                vals[w] = plane
        elif kind is _WEIGH_FLIP:
            _, p, bit = step
            value = vals[p] if bit else vals.get(~p, 1.0 - vals[p])
            np.multiply(weights, np.clip(value, 0.0, 1.0), out=weights)
            return True
        elif kind is _WEIGH_CATEGORICAL:
            _, callee, args, pattern = step
            if pattern in callee.patterns:
                point = _point_of(callee, vals, args, bits, n)
                value = np.clip(point[:, callee.patterns.index(pattern)], 0.0, 1.0)
                np.multiply(weights, value, out=weights)
            else:
                weights[:] = 0.0
            return True
        else:
            raise AssertionError(f"unknown step kind {kind}")
        return False

    def _bounded(self, step: tuple, vals: dict, weights: np.ndarray,
                 rng: np.random.Generator, n: int) -> bool:
        """A step reading a value known within ends, in the program's `mode`, as the class
        docstring says; whether it changed the weights."""
        kind = step[0]
        mode = self.mode
        if kind is _APPLY:
            _, operation, args, out, where = step
            _store_bounded(vals, out, _bounded_applied(
                operation, [_value(vals, w) for w in args], lambda: where))
            return False
        if kind is _COMPONENT:
            _, index, arg, out = step
            b = _value(vals, arg)
            assert isinstance(b, Bounded)
            part = _component(np.asarray(b.point), index)
            _store_bounded(vals, out, Bounded(part, b.low[:, index], b.high[:, index]))
            return False
        if kind is _SELECT:
            _, selector, values, out = step
            pattern = _pack(vals, selector, self.body.bits, n)
            columns = np.arange(n)
            items = [_value(vals, w) for w in values]
            points = [x.point if isinstance(x, Bounded) else x for x in items]
            ends = [_ends(x) for x in items]

            def pick(arrays) -> np.ndarray:
                return np.stack(arrays)[pattern, columns]
            if all(isinstance(x, Real) for x in points):
                complements = [x.complement for x in points]  # type: ignore[union-attr]
                point: Real | np.ndarray = Real(
                    pick([x.value for x in points]),  # type: ignore[union-attr]
                    pick(complements) if all(c is not None for c in complements) else None)
            else:
                point = pick([np.asarray(x) for x in points])
            _store_bounded(vals, out, Bounded(point, pick([e[0] for e in ends]),
                                              pick([e[1] for e in ends])))
            return False
        if kind is _COMPARE:
            _, callee, x, y, out = step
            vx, vy = _value(vals, x), _value(vals, y)
            (lx, hx), (ly, hy) = _ends(vx), _ends(vy)
            if callee.relation in ("<", "<="):
                certain = np.asarray(callee.evaluate(hx, ly), dtype=bool)
                impossible = ~np.asarray(callee.evaluate(lx, hy), dtype=bool)
            else:
                certain = np.asarray(callee.evaluate(lx, hy), dtype=bool)
                impossible = ~np.asarray(callee.evaluate(hx, ly), dtype=bool)
            undecided = ~certain & ~impossible
            if mode == "point":
                holds = np.asarray(callee.evaluate(_point_value(vx), _point_value(vy)),
                                   dtype=bool)
            elif mode == "low":
                holds = certain
                np.multiply(weights, ~undecided, out=weights)
            else:
                holds = np.where(undecided, rng.integers(0, 2, n).astype(bool), certain)
                np.multiply(weights, np.where(undecided, 1.0, 0.5), out=weights)
            vals[out] = holds.view(np.uint8)
            return mode != "point"
        if kind is _FLIP_OF:
            _, p, out = step
            b = _value(vals, p)
            low, high = (np.clip(e, 0.0, 1.0) for e in _ends(b))
            if mode == "point":
                point = b.point if isinstance(b, Bounded) else b
                assert isinstance(point, Real)
                vals[out] = _bernoulli(rng, point.value, point.complement)
                return False
            true, mass = ((low, (1.0 - high) + low) if mode == "low"
                          else (high, (1.0 - low) + high))
            q = np.where(mass > 0, true / np.where(mass > 0, mass, 1.0), 0.0)
            vals[out] = _bernoulli(rng, q, None)
            np.multiply(weights, mass if mode == "low" else mass / 2.0, out=weights)
            return True
        if kind is _CATEGORICAL_OF:
            _, callee, args, outs = step
            b = _value(vals, args[0])
            assert isinstance(b, Bounded) and not callee.row_of
            column = np.clip({"point": np.asarray(b.point), "low": b.low,
                              "high": b.high}[mode], 0.0, 1.0)
            chosen = np.asarray(callee.patterns, dtype=np.int64)[_element(column, rng)]
            for w, plane in _bit_planes(chosen, outs):
                vals[w] = plane
            if mode == "point":
                return False
            mass = column.sum(axis=1)
            np.multiply(weights, mass if mode == "low" else mass / len(callee.patterns),
                        out=weights)
            return True
        if kind is _WEIGH_FLIP:
            _, p, bit = step
            b = _value(vals, p)
            if mode == "point":
                point = b.point if isinstance(b, Bounded) else b
                assert isinstance(point, Real)
                value = point.value if bit else (point.complement if point.complement
                                                 is not None else 1.0 - point.value)
            else:
                low, high = _ends(b)
                value = ((low if bit else 1.0 - high) if mode == "low"
                         else (high if bit else 1.0 - low))
            np.multiply(weights, np.clip(value, 0.0, 1.0), out=weights)
            return True
        assert kind is _WEIGH_CATEGORICAL, kind
        _, callee, args, pattern = step
        b = _value(vals, args[0])
        assert isinstance(b, Bounded)
        if pattern in callee.patterns:
            column = {"point": np.asarray(b.point), "low": b.low, "high": b.high}[mode]
            value = np.clip(column[:, callee.patterns.index(pattern)], 0.0, 1.0)
            np.multiply(weights, value, out=weights)
        else:
            weights[:] = 0.0
        return True

    def _peak_bytes(self) -> int:
        """The most bytes per particle the planes live at once take: a byte per bit, 16 per
        real with its complement, 8 per component of a point of a simplex or a table."""
        live: dict[int, int] = {}
        peak = 0
        for step in self._steps:
            if step[0] is _FREE:
                for w in step[1]:
                    live.pop(w, None)
                continue
            for w in _produced(step):
                kind = self._kinds[w]
                live[w] = (1 if isinstance(kind, int) else 16 if isinstance(kind, Scalar)
                           else 8 * kind.size if isinstance(kind, Simplex)
                           else 8 * kind.count * kind.size)
            peak = max(peak, sum(live.values()))
        return max(peak, 1)


def _with_complements(steps: list, kinds: list[Kind]) -> list:
    """`steps` with the complement of each real wire, and the ends of each continuous wire
    known within ends, freed with it."""
    out = []
    for step in steps:
        if step[0] is _FREE:
            step = (_FREE, step[1] + tuple(~w for w in step[1]
                                           if isinstance(kinds[w], Scalar))
                    + tuple(key for w in step[1] if not isinstance(kinds[w], int)
                            for key in (("lo", w), ("hi", w))))
        out.append(step)
    return out


# The modes of a run of a program with terms estimated by sampling, in the order of the
# weights `TermNested.at` gives.
_MODES = ("point", "low", "high")


def _read(step: tuple) -> tuple[int, ...]:
    """The wires a step that may read a value known within ends reads; none for another."""
    kind = step[0]
    if kind in (_APPLY, _COMPONENT, _SELECT, _CATEGORICAL_OF, _WEIGH_CATEGORICAL):
        return tuple(step[2]) if kind is not _COMPONENT else (step[2],)
    if kind is _COMPARE:
        return (step[2], step[3])
    if kind in (_FLIP_OF, _WEIGH_FLIP):
        return (step[1],)
    return ()


def _value(vals: dict, w: int) -> Real | np.ndarray | Bounded:
    """The value of the continuous wire `w`: within its ends where it has them, else a real
    with its complement or a point of a simplex."""
    plane = vals[w]
    point: Real | np.ndarray = Real(plane, vals.get(~w)) if np.ndim(plane) == 1 else plane
    if ("lo", w) in vals:
        return Bounded(point, vals[("lo", w)], vals[("hi", w)])
    return point


def _point_value(x) -> np.ndarray:
    """The point of `x`, a value or a `Bounded`, as an array."""
    point = x.point if isinstance(x, Bounded) else x
    return point.value if isinstance(point, Real) else np.asarray(point)


def _ends(x) -> tuple[np.ndarray, np.ndarray]:
    """The ends of `x`: its bounds, or its value twice."""
    if isinstance(x, Bounded):
        return np.asarray(x.low), np.asarray(x.high)
    value = _point_value(x)
    return value, value


def _store_bounded(vals: dict, w: int, b: Bounded) -> None:
    """Nothing, having written `b` to wire `w`: its point, with its complement, and its
    ends, each a plane of its own."""
    point = b.point
    if isinstance(point, Real):
        point = Real(np.array(point.value), None if point.complement is None
                     else np.array(point.complement))
    else:
        point = np.array(point)
    _store(vals, w, point)
    vals[("lo", w)] = np.array(b.low)
    vals[("hi", w)] = np.array(b.high)


def _produced(step: tuple) -> tuple[int, ...]:
    """The wires `step` writes a plane for."""
    kind = step[0]
    if kind in (_FLIP, _NOT):
        return (step[2],)
    if kind in (_AND, _OR):
        return (step[3],)
    if kind is _UNIFORM:
        return tuple(step[1])
    if kind is _COLUMN:
        return tuple(step[4])
    if kind in (_DRAW, _NUMBER, _FLIP_OF):
        return (step[2],)
    if kind in (_APPLY, _COMPONENT, _ROW, _SELECT, _UPDATED):
        return (step[3],)
    if kind is _JOINT:
        return tuple(step[2])
    if kind is _COMPARE:
        return (step[4],)
    if kind in (_TERM, _NESTED):
        return (step[4],)
    if kind is _CALL:
        return tuple(step[4])
    if kind is _MAP:
        return tuple(step[4])
    if kind is _CATEGORICAL_OF:
        return tuple(step[3])
    return ()                           # constants, observations and weights


def _real(vals: dict, w: int) -> Real:
    """The real wire `w` with its complement, where it has one."""
    return Real(vals[w], vals.get(~w))


def _store(vals: dict, w: int, x: Real | np.ndarray) -> None:
    """Nothing, having written `x` to wire `w`, and its complement to ``~w``."""
    if isinstance(x, Real):
        vals[w] = x.value
        if x.complement is not None:
            vals[~w] = x.complement
    else:
        vals[w] = x


def _number(value, n: int) -> Real | np.ndarray:
    """The value of a constant at each of `n` particles: a real with its complement, exact
    for the number, or a point of a simplex or a table."""
    if isinstance(value, tuple):
        array = np.asarray(value, dtype=float)
        return np.tile(array, (n,) + (1,) * array.ndim)
    return Real(np.full(n, float(value)), np.full(n, float(1 - Fraction(value))))


def _drawn(prior, rng: np.random.Generator, n: int, where: str) -> Real | np.ndarray:
    """`n` draws from `prior`, with complements as the batched evaluation draws them.
    Raises `ValueError` for a draw outside the range of float64 (`_checked`)."""
    drawn: Real | np.ndarray
    if isinstance(prior, (Beta, Uniform)):
        a, b = (prior.a, prior.b) if isinstance(prior, Beta) else (1.0, 1.0)
        v, c = beta_draws(a, b, rng, n)
        if isinstance(prior, Beta):
            drawn = Real(v, c)
        else:
            span = prior.high - prior.low
            inside = 0.0 <= prior.low and prior.high <= 1.0
            drawn = Real(prior.low + span * v,
                         (1.0 - prior.high) + span * c if inside else None)
    elif isinstance(prior, Gamma):
        drawn = Real(rng.standard_gamma(prior.shape, n) / prior.rate)
    elif isinstance(prior, Normal):
        drawn = Real(prior.mean + prior.sd * rng.standard_normal(n))
    elif isinstance(prior, LogNormal):
        drawn = Real(np.exp(prior.mu + prior.sigma * rng.standard_normal(n)))
    elif isinstance(prior, Dirichlet):
        drawn = _points(prior.concentrations, rng, n)
    else:
        assert isinstance(prior, DirichletRows)
        drawn = np.stack([_points(row, rng, n) for row in prior.rows], axis=1)
    return _checked(drawn, prior, where)


def _checked(drawn: Real | np.ndarray, prior, where: str) -> Real | np.ndarray:
    """`drawn`, draws from `prior`, unless one lies outside the range of float64, in which
    particles hold their values: `ValueError` naming the draw, for a value that is not
    finite, or 0 where the prior has none, as the batched evaluation checks its draws."""
    values = ([drawn.value] + ([] if drawn.complement is None else [drawn.complement])
              if isinstance(drawn, Real) else [drawn])
    positive = not isinstance(prior, (Normal, Uniform))
    if isinstance(prior, (Dirichlet, DirichletRows)):
        rows = prior.rows if isinstance(prior, DirichletRows) else (prior.concentrations,)
        allowed = np.array([[c > 0 for c in row] for row in rows])
        values = [np.asarray(drawn).reshape(-1, *allowed.shape)[:, allowed]]
    for v in values:
        if not np.isfinite(v).all() or (positive and (v == 0).any()):
            raise ValueError(
                f"{where}: a draw lies outside the range of float64, in which particles "
                "hold their values; the prior puts probability on values below 1e-308 or "
                "above 1e308")
    return drawn


def _points(concentrations: tuple[float, ...], rng: np.random.Generator, n: int
            ) -> np.ndarray:
    """`n` points of the simplex drawn from the Dirichlet distribution of
    `concentrations`, by its sticks: the share of each element of positive concentration
    in what the elements before it leave, a Beta draw of its concentration against the sum
    of those after it; each element of concentration 0 has 0."""
    support = [i for i, c in enumerate(concentrations) if c > 0]
    out = np.zeros((n, len(concentrations)))
    rest = np.ones(n)
    for k, element in enumerate(support):
        if k + 1 < len(support):
            after = math.fsum(concentrations[j] for j in support[k + 1:])
            v, c = beta_draws(concentrations[element], after, rng, n)
            out[:, element] = rest * v
            rest = rest * c
        else:
            out[:, element] = rest
    return out


def _mapped(callee: Map, args: list, takes: tuple[Kind, ...], outs: tuple[int, ...],
            vals: dict, n: int, where: str) -> None:
    """Nothing, having written the results of `callee` at each particle: its function is
    called once per particle, with a bit for each one-bit argument, a float for a real one
    and a tuple of floats for a point of a simplex."""
    columns = []
    for a, kind in zip(args, takes):
        if isinstance(kind, int):
            columns.append([int(a)] * n if isinstance(a, int) else a.tolist())
        elif isinstance(kind, Simplex):
            columns.append([tuple(row) for row in a.tolist()])
        else:
            columns.append(a.tolist())
    try:
        results = [callee.function(*row) for row in zip(*columns)]
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from None
    if isinstance(callee.gives[0], int):
        for w, plane in _bit_planes(np.asarray(results, dtype=np.int64), outs):
            vals[w] = plane
    else:
        vals[outs[0]] = np.asarray(results, dtype=float)


def _point_of(callee: Categorical, vals: dict, args: tuple[int, ...], bits, n: int
              ) -> np.ndarray:
    """The point of the simplex a categorical draw reads at each particle: its argument,
    or the row of its table the parents' bits choose."""
    if not callee.row_of:
        return vals[args[0]]
    parents = _pack(vals, args[1:], bits, n)
    rows = np.asarray(callee.row_of, dtype=np.int64)[parents]
    return vals[args[0]][np.arange(n), rows]


def _element(point: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """An element drawn at each particle with the probabilities its row of `point` gives,
    as `pylea.sample.sweep` draws a row of a table's column."""
    cumulative = np.cumsum(np.clip(point, 0.0, 1.0), axis=1)
    u = rng.random(point.shape[0]) * cumulative[:, -1]
    chosen = (cumulative <= u[:, None]).sum(axis=1)
    return np.minimum(chosen, point.shape[1] - 1)


def _bernoulli(rng: np.random.Generator, p: np.ndarray, complement: np.ndarray | None
               ) -> np.ndarray:
    """A coin flip at each particle, true with the probability `p`, whose complement is
    `complement` where given, as a uint8 plane: exact for every float probability, as the
    module docstring says."""
    p = np.clip(p, 0.0, 1.0)
    c = np.clip(1.0 - p if complement is None else complement, 0.0, 1.0)
    rare_true = p <= c
    hit = _below(rng, np.where(rare_true, p, c))
    return (hit == rare_true).view(np.uint8)


def _below(rng: np.random.Generator, q: np.ndarray) -> np.ndarray:
    """Whether a uniform number in ``[0, 1)`` lies below `q`, drawn for each entry of `q`:
    a 53-bit integer against ``floor(q 2**53)``, and against the rest where the two are
    equal, so true with probability exactly `q`."""
    scaled = q * _SCALE
    whole = np.floor(scaled)
    k = rng.integers(0, 1 << 53, size=q.size, dtype=np.int64)
    floor = whole.astype(np.int64)
    out = k < floor
    tie = np.flatnonzero((k == floor) & (scaled > whole))
    if tie.size:
        out[tie] = _below(rng, scaled[tie] - whole[tie])
    return out


# -- queries --------------------------------------------------------------------------

class ParticleParts:
    """Particles in parts of ``2**index_bits`` independent samples, in the format of the
    batched evaluation's parts (`pylea.pp.batched.Part`), so that its certificates
    (`pylea.pp.certified`) and `pylea.syntax.distribution.distribution` serve the outputs
    particles compute: a part's table holds at each particle its weight at the pattern of
    its discrete outputs, and its outputs the continuous outputs' values at each particle.
    The weights lie in ``[0, 1]`` on the scale of `ParticleProgram.log_scale`, which every
    normalised answer cancels, so `log_mass_bound` is 0.  Where a term is estimated by
    sampling, a part also runs the program in modes ``"low"`` and ``"high"``
    (`ParticleProgram`), on particles of their own, for the tables at the lower and upper
    ends, with the outputs of those particles; the upper ones are given divided by
    `upper_scale`, and `eta` is the probability, per particle, that a term's interval
    misses its value."""

    engine = "smc"
    label = "particles"
    zero_total = False
    log_mass_bound = 0.0

    def __init__(self, program: ParticleProgram) -> None:
        from pylea.pp.batched import INNER_BITS
        from pylea.sample.cost_model import batch_size

        self.program = program
        self.index_bits = batch_size(program.unfolded_ops).bit_length() - 1
        if program.nested:
            # A part's inner samples, ``2**(index_bits + INNER_BITS)``, at most 2**20.
            self.index_bits = max(6, min(self.index_bits, 20 - INNER_BITS))
        self.eta = NESTED_ETA if program.nested else 0.0
        self.upper_scale = math.exp(program.upper_log)
        self.inner_samples = 1 << INNER_BITS if program.nested else 0

    @property
    def equal_weights(self) -> bool:
        """Whether every particle's weight is 1: the program weighs none."""
        return not self.program.conditions and not self.program.nested

    def part(self, rng: np.random.Generator):
        """One part of particles drawn from `rng`, as a `pylea.pp.batched.Part`."""
        from pylea.pp.batched import Part

        program = self.program
        n = 1 << self.index_bits
        keep = tuple(program.continuous_outputs) + tuple(
            key for w in program.continuous_outputs for key in (~w, ("lo", w), ("hi", w)))
        tables, outputs = [], []
        for mode in (_MODES if program.nested else _MODES[:1]):
            program.mode = mode
            try:
                *_, kept = program._execute(1, n, rng, resample=False, squares=False,
                                            record_stages=False, keep=keep)
            finally:
                program.mode = "point"
            assert kept is not None
            weights, pattern, planes = kept
            table = np.zeros((1 << program.out_bits, n))
            table[pattern, np.arange(n)] = weights
            tables.append(table)
            outputs.append(self._outputs(planes))
        if not program.nested:
            return Part(tables[0], 0.0, outputs[0], [])
        return Part(tables[0], 0.0, outputs[0], [], ((tables[1], 0.0), (tables[2], 0.0)),
                    (outputs[1], outputs[2]))

    def _outputs(self, planes: dict) -> list:
        """The values of the main body's outputs at each particle: `None` for a discrete
        one."""
        continuous = iter(self.program.continuous_outputs)
        outputs: list = []
        for kind in self.program.output_kinds:
            if isinstance(kind, int):
                outputs.append(None)
                continue
            w = next(continuous)
            value = np.asarray(planes[w])
            complement = planes.get(~w)
            point: Real | np.ndarray = (Real(value, None if complement is None
                                             else np.asarray(complement))
                                        if isinstance(kind, Scalar) else value)
            outputs.append(Bounded(point, planes[("lo", w)], planes[("hi", w)])
                           if ("lo", w) in planes else point)
        return outputs


def parts(pp) -> ParticleParts:
    """`pp`, a PP without inputs, prepared for particles in parts (`ParticleParts`)."""
    return ParticleParts(prepared(pp))


_PREPARED: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def prepared(pp) -> ParticleProgram:
    """The `ParticleProgram` of `pp`, a PP without inputs, made once and kept."""
    found = _PREPARED.get(pp)
    if found is None:
        found = _PREPARED[pp] = ParticleProgram(pp.program(), pp._describe)
    return found


def _trace_line(program: ParticleProgram) -> str:
    """The first line of the trace of a run of `program`."""
    how = ("elimination's analysis, rule 2 applied" if program.rule_two_applied
           else "the PP as written")
    return f"particles: {program.unfolded_ops} steps per sample, from {how}"


def piloted(pp, values: np.ndarray, *, rel_err: float, confidence: float, deadline,
            seed: int | None, origin: float = 0.0):
    """The `ParticleProgram` of `pp`, its pilot report for `values`
    (`pylea.sample.pilot.run_pilot`), and the seed sequence the certified run draws from,
    as `pylea.sample.query.piloted` gives them for a DPP."""
    from pylea.sample.pilot import run_pilot

    pilot_sequence, run_sequence = np.random.SeedSequence(seed).spawn(2)
    program = prepared(pp)
    report = run_pilot(program, values, rel_err=rel_err, confidence=confidence,
                       unfolded_ops=program.unfolded_ops, seed_sequence=pilot_sequence,
                       deadline=deadline, origin=origin)
    return program, report, run_sequence


def scalar_run(program: ParticleProgram, report, run_sequence, values: np.ndarray, *,
               rel_err: float, confidence: float, floor: float | None, deadline,
               forbidden: np.ndarray | None = None,
               affine: tuple[float, float] = (1.0, 0.0), stop=None, pp=None,
               seed: int | None = None):
    """The certified run of a scalar query after its pilot (`piloted`), as an
    `pylea.syntax.estimate.Estimate` of the engine ``"smc"``.  Where a term is estimated by
    sampling, the parts of `ParticleParts` and the certificates of the batched evaluation
    with terms estimated by sampling (`pylea.pp.certified.batched_scalar`), seeded by
    `seed`; `pp` is the PP."""
    from pylea.sample.query import origin_of, run_lane, smc_estimate

    if program.nested:
        from pylea.pp.certified import batched_scalar

        assert pp is not None
        remaining = deadline.remaining()
        return batched_scalar(pp, values, rel_err=rel_err, confidence=confidence,
                              floor=floor, max_time=None if math.isinf(remaining)
                              else remaining, seed=seed, what="particles",
                              forbidden=forbidden, affine=affine, stop=stop,
                              source=ParticleParts(program))

    outcome = run_lane(program, values, report, rel_err=rel_err, confidence=confidence,
                       floor=floor, deadline=deadline, seed_sequence=run_sequence,
                       forbidden=forbidden, stop=stop, origin=origin_of(affine))
    trace = (_trace_line(program),) + report.trace
    return smc_estimate(outcome, affine=affine, confidence=confidence, trace=trace)


def table_run(program: ParticleProgram, report, run_sequence, *, rel_err: float,
              confidence: float, floor: float, normalised_contract: bool, deadline,
              stop=None, pp=None, seed: int | None = None):
    """The certified run of a table query after its pilot (`piloted`), as a
    `pylea.sample.run.TableOutcome`; where a term is estimated by sampling, by the
    certificates of `pylea.pp.certified.batched_table`, as `scalar_run` says."""
    from pylea.sample.query import table_lane

    if program.nested:
        from pylea.pp.certified import batched_table

        assert pp is not None
        remaining = deadline.remaining()
        return batched_table(pp, rel_err=rel_err, confidence=confidence, floor=floor,
                             max_time=None if math.isinf(remaining) else remaining,
                             seed=seed, what="particles", stop=stop,
                             source=ParticleParts(program))

    return table_lane(program, report, rel_err=rel_err, confidence=confidence, floor=floor,
                      normalised_contract=normalised_contract, deadline=deadline,
                      seed_sequence=run_sequence, stop=stop,
                      prefix=(_trace_line(program),)
                      + report.trace)


def certified_scalar(pp, values: np.ndarray, *, rel_err: float, confidence: float,
                     floor: float | None, max_time: float | None, seed: int | None,
                     what: str, forbidden: np.ndarray | None = None,
                     affine: tuple[float, float] = (1.0, 0.0)):
    """One scalar query of `pp`, a PP without inputs, run to certification by particles,
    as `pylea.sample.query.certified_scalar` runs one of a DPP: `values` the vector over
    the discrete output patterns in ``[0, 1]`` whose weighted mean, as a share of the total
    weight, is certified, mapped back by `affine` as ``a x + b``; the pilot chooses the
    mode.  The result is an `pylea.syntax.estimate.Estimate` of the engine ``"smc"``.
    Raises `ValueError` where `unfolded` does."""
    from pylea.sample.query import certified, origin_of, result_cache_key
    from pylea.sample.run import Deadline

    def compute():
        deadline = Deadline.after(max_time)
        program, report, run_sequence = piloted(
            pp, values, rel_err=rel_err, confidence=confidence, deadline=deadline,
            seed=seed, origin=origin_of(affine))
        return scalar_run(program, report, run_sequence, values, rel_err=rel_err,
                          confidence=confidence, floor=floor, deadline=deadline,
                          forbidden=forbidden, affine=affine, pp=pp, seed=seed)

    key = result_cache_key(what, "smc", seed, max_time, rel_err, floor, confidence)
    return certified(pp, key, compute)


def table_floor(pp, rel_err: float, floor: float | None) -> float:
    """The floor of a table query of `pp` (`pylea.sample.query.resolved_floor`), having
    checked that its discrete outputs have at most
    ``pylea.sample.cost_model.TABLE_OUT_BITS_CAP`` bits: `ValueError` otherwise."""
    from pylea.sample.cost_model import TABLE_OUT_BITS_CAP
    from pylea.sample.query import resolved_floor

    out_bits = sum(t.nbits() for t in pp.output_types())
    if out_bits > TABLE_OUT_BITS_CAP:
        raise ValueError(
            f"a sampled table certifies each of its 2**{out_bits} output values "
            f"separately, more than the sampling engine accepts "
            f"(2**{TABLE_OUT_BITS_CAP}); use the exact engine")
    return resolved_floor(rel_err, floor, pp.output_types())


def certified_table(pp, *, rel_err: float, confidence: float, floor: float | None,
                    max_time: float | None, seed: int | None, normalised_contract: bool,
                    what: str):
    """One table query of `pp`, a PP without inputs, run to certification by particles, as
    `pylea.sample.query.certified_table` runs one of a DPP: a
    `pylea.sample.run.TableOutcome` over the discrete output patterns."""
    from pylea.sample.query import certified, result_cache_key
    from pylea.sample.run import Deadline

    floor = table_floor(pp, rel_err, floor)
    entries = 1 << sum(t.nbits() for t in pp.output_types())

    def compute():
        deadline = Deadline.after(max_time)
        program, report, run_sequence = piloted(
            pp, np.ones(entries), rel_err=rel_err, confidence=confidence,
            deadline=deadline, seed=seed)
        return table_run(program, report, run_sequence, rel_err=rel_err,
                         confidence=confidence, floor=floor,
                         normalised_contract=normalised_contract, deadline=deadline,
                         pp=pp, seed=seed)

    key = result_cache_key(what, "smc", seed, max_time, rel_err, floor, confidence)
    return certified(pp, key, compute)
