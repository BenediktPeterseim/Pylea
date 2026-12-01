"""The batched evaluation of a PP: the parameters elimination cannot remove are sampled,
and everything else is computed exactly at each sample.

The analysis of `pylea.pp.fragment` sorts the parameters into sampled ones and ones
eligible for a Gauss rule.  `Batched` prepares a PP for parts of ``N = 2**k`` samples:

1. Rule 2 has updated the priors; the eligible parameters get Gauss rules, those the
   caller asks to sample excepted; the others are sampled from their updated priors.
   Where the updates depend on a choosing variable (`pylea.pp.eliminate`), the choosing
   variables are drawn per sample first, from their exact posterior given the observations
   rule 2 absorbed, and the parameters from their priors updated for each sample's
   choice; the variables' draws are then `DATA` tables over the index.  A choosing
   variable drawn in a call standing for several calls, one that calls with a discrete
   interface share or a record that occurs several times, is not drawn per sample, since
   one draw would serve all of them: its observations stay weights, which the contraction
   sums in each call.
2. The PP is lowered to a DPP program with a hidden input, the sample index of `k`
   one-bit wires.  Each op that turns sampled values into discrete ones (a coin flip, a
   categorical draw, a comparison, a `map` into a discrete type) becomes a `DATA` table
   over the index (`pylea.ir.prim`), and each term computed per sample a table of the
   weight its run has; a parameter with a Gauss rule is an index wire, as in elimination.
3. Each part draws `N` samples of every sampled parameter, in every call that draws it,
   computes the continuous values from them, and from these the matrix of every `DATA`
   table.  A term is computed by the batched evaluation of its program, whose continuous
   inputs are its arguments' values, and normalised per sample.
4. Contracting the program gives, per sample, the table over the discrete outputs, whose
   total is the weight of the sample; the continuous outputs' values come from step 3.

A value in ``[0, 1]`` is carried with its complement where an operation gives one without
cancellation: a Beta draw as ``X / (X + Y)`` and ``Y / (X + Y)`` from two Gamma draws,
``1 - x`` by exchanging the two, a product ``x y`` with ``(1 - x) + x (1 - y)``,
``exp(z)`` with ``-expm1(z)``, ``Phi(z)`` with ``Phi(-z)``, the smaller and the larger of
two values with the larger and the smaller complement.  So a coin flip of a small failure
probability keeps its relative precision in both of its rows.

    >>> import numpy as np
    >>> from pylea import PP, Bool, Probability, flip
    >>> @PP
    ... def checked() -> Bool:
    ...     theta = Probability.beta(2, 8)
    ...     return (theta <= 0.5) & flip(theta)
    >>> batched = Batched(checked.program(), checked._describe, index_bits=3)
    >>> part = batched.part(np.random.default_rng(0))
    >>> part.table.shape, bool(np.allclose(part.table.sum(axis=0), 1.0))
    ((2, 8), True)

At each sample the table is that of the DPP with the sampled value in place of the
parameter: ``P(true) = theta`` where ``theta <= 0.5``, and 0 otherwise.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from pylea.compile.cost import contraction_cost, predicted_ms_from_cost
from pylea.compile.plan import Plan
from pylea.compile.planner import plan_compilation
from pylea.eval.interp import evaluate_by_column, evaluate_certified
from pylea.ir.body import Body, BodyBuilder
from pylea.ir.prim import Prim, Tag
from pylea.ir.program import Program, discardable, intern
from pylea.pp.eliminate import (Choice, Linear, Opaque, Param, Point, Poly, Table,
                                _Eliminator, _Instance, _beta_log_moment,
                                _Lowering, _Site, _number_of)
from pylea.pp.fragment import BatchedEvaluationInfeasible, analysis
from pylea.pp.ir import (Apply, Categorical, Compare, Component, Constant, Draw, Flip,
                         Given, Map, Operation, PPBody, PPProgram, Row, Scalar, Simplex, Term,
                         kinds_of)
from pylea.pp.priors import Beta, Dirichlet, DirichletRows, Gamma, LogNormal, Normal, Uniform

# A sample's mass may lie at most this far below the largest of its part, as a factor, for
# the common scale of the evaluated array to keep its relative precision; a term whose
# program has a sample beyond it is evaluated with a scale per sample.
_COMMON_SCALE_RANGE = 1e-280

# The part sizes `Batched.sized` chooses from, in bits of the sample index, and the time one
# part's evaluation aims at, as predicted.  Chosen, not fitted: a part of 64 samples keeps
# the work per part above the Python overhead of drawing them, one of 2**16 keeps the tables
# of a part small, and a second per part lets a certificate be checked, and a deadline met,
# often.
PART_BITS_MIN = 6
PART_BITS_MAX = 16
PART_SECONDS = 1.0

# The part size of the probe `Batched.sized` times.
_PROBE_BITS = 4


@dataclass
class Real:
    """A real number per sample, with its complement where an operation gives it without
    cancellation."""

    value: np.ndarray
    complement: np.ndarray | None = None


type Numeric = Real | np.ndarray        # a real per sample, or a point per sample (N, k)


@dataclass
class Part:
    """One part of the batched evaluation: `table`, of shape ``(2**out_bits, N)``, the
    semantics over the discrete outputs per sample divided by ``exp(log_scale)``;
    `outputs`, the value per sample of each continuous output, `None` for a discrete one;
    and `draws`, the value per sample of each draw, in the order in which a walk of the
    main body meets them, entering each call where it stands
    (`pylea.pp.reference.parameters`), `None` for a draw not sampled: one with a Gauss
    rule, or one no live step reads."""

    table: np.ndarray
    log_scale: float
    outputs: list[Numeric | None]
    draws: list[Numeric | None]


class Batched:
    """`program`, a PP without inputs, prepared for the batched evaluation in parts of
    ``2**index_bits`` samples; `describe` says what a message calls a step.  The eligible
    parameters get Gauss rules but for those whose indices are in `sampled`, which are
    sampled too.

    Raises `pylea.pp.fragment.BatchedEvaluationInfeasible` for a PP outside the parameter
    fragment.
    """

    def __init__(self, program: PPProgram, describe: Callable[[int, int], str],
                 index_bits: int, sampled: Sequence[int] = (), kappa: int | None = None):
        eliminator, top, outputs, shape = analysis(program, describe)
        _prepare(eliminator, top, sampled)
        self._program = _Lowered(eliminator, top, index_bits, None, kappa)
        self.eliminator = eliminator
        self.index_bits = index_bits
        self._log_mass_bound: float | None = None
        # The selector bits of an output that is a selection (`pylea.pp.selections`).
        self._selected = shape
        if any(s is not None for s in shape) and len(shape) != 1:
            raise BatchedEvaluationInfeasible(
                "a continuous output that depends on a discrete variable is computed for a "
                "PP with that one output")

    @classmethod
    def sized(cls, program: PPProgram, describe: Callable[[int, int], str],
              sampled: Sequence[int] = (), kappa: int | None = None,
              seconds: float = PART_SECONDS) -> Batched:
        """`program` prepared in parts whose evaluation takes about `seconds`, as predicted
        (`pylea.compile.cost.predicted_ms_from_cost`) from the plans of a probe of ``2**4``
        samples, those of the programs of its terms included, their cost taken to grow with
        the number of samples: of ``2**PART_BITS_MIN`` to
        ``2**PART_BITS_MAX`` samples, and no more than the result and the data tables of a
        part, the tensors that slicing cannot split, allow within ``2**kappa`` entries.
        The size depends on the program alone, not on the machine's load, so that a seeded
        query gives the same answer each time.
        """
        from pylea.syntax.compiled import DEFAULT_KAPPA

        kappa = DEFAULT_KAPPA if kappa is None else kappa
        probe = cls(program, describe, _PROBE_BITS, sampled, kappa)
        lowered = probe._program
        # The bits of a data table besides the sample index: its outputs, and the parents
        # of a draw from a table whose parents are not known.
        structure = lowered.structure
        widest = max([len(structure.bodies[structure.root].outputs)] + [
            prim.in_bits - _PROBE_BITS + prim.out_bits
            for b in lowered.structure.bodies for op in b.ops
            if isinstance(prim := op.callee, Prim) and prim.tag is Tag.DATA])
        ceiling = max(PART_BITS_MIN, min(PART_BITS_MAX, kappa - widest))
        if lowered.site is None:
            return cls(program, describe, ceiling, sampled, kappa)    # parts cost nothing
        cost = lowered.predicted_cost()
        bits = PART_BITS_MIN
        while bits < ceiling and predicted_ms_from_cost(
                cost * 2.0 ** (bits + 1 - _PROBE_BITS)) <= 1000.0 * seconds:
            bits += 1
        return cls(program, describe, bits, sampled, kappa)

    @property
    def log_mass_bound(self) -> float:
        """The logarithm of a bound, known before any sample is drawn, of the total mass of
        a sample, the product over the program's ops of the largest column sum of each:
        summing out the ops from the last to the first multiplies by no more.  A `DATA`
        table's columns sum to at most 1 in every part."""
        if self._log_mass_bound is None:
            self._log_mass_bound = _log_mass_bound(self._program.structure)
        return self._log_mass_bound

    @property
    def zero_total(self) -> bool:
        """Whether the total probability of the PP is known to be 0: a term at numbers has
        a program of total probability 0, or an op's every column sums to 0, which every
        run passes through."""
        return self.log_mass_bound == -math.inf or any(
            instance.zero for instance in self.eliminator._instances(self._program.top))

    @property
    def equal_weights(self) -> bool:
        """Whether every sample's table sums to 1: the program observes nothing that rule 2
        did not absorb, and has no term computed per sample, whose program can have total
        probability 0."""
        structure = self._program.structure
        return discardable(structure)[structure.root]

    def part(self, rng: np.random.Generator) -> Part:
        """One part of samples, drawn from `rng`.  Where the output is a selection, its
        value at each sample is the value at a pattern of the selector bits drawn with the
        probabilities the sample's table gives them, and its table their total: so the
        weight times an event of the value has the mean of the mixture's."""
        part = self._program.evaluate(rng, {})
        (bits,) = self._selected if len(self._selected) == 1 else (None,)
        return part if bits is None else _drawn_pattern(part, bits, rng)

    def program(self, rng: np.random.Generator) -> Program:
        """The lowered DPP program with the `DATA` tables of one part filled in."""
        return self._program.filled(self._program.data(rng, {})[0])


def _drawn_pattern(part: Part, bits: int, rng: np.random.Generator) -> Part:
    """`part`, whose table is over the `bits` selector bits of its one output and whose
    outputs are their values at each pattern, with the value at a pattern drawn per sample
    in proportion to the table, and the table summed over the patterns."""
    table = part.table
    totals = table.sum(axis=0)
    cumulative = np.cumsum(table, axis=0)
    drawn = (cumulative < rng.random(totals.size) * totals).sum(axis=0)
    drawn = np.minimum(drawn, (1 << bits) - 1)
    values = part.outputs[bits:]
    columns = np.arange(totals.size)
    if all(isinstance(v, Real) for v in values):
        value = np.stack([v.value for v in values])[drawn, columns]     # type: ignore[union-attr]
        complement = (np.stack([v.complement for v in values])[drawn, columns]  # type: ignore[union-attr]
                      if all(v.complement is not None for v in values) else None)  # type: ignore[union-attr]
        chosen: Numeric = Real(value, complement)
    else:
        chosen = np.stack([np.asarray(v) for v in values])[drawn, columns]
    return Part(totals[None, :], part.log_scale, [chosen], part.draws)


def _prepare(eliminator: _Eliminator, top: _Instance, sampled: Sequence[int]) -> None:
    """Nothing, having marked the eligible parameters in `sampled` as sampled, sorted again,
    and given every other parameter its Gauss rule."""
    chosen = [p for p in eliminator.params if p.index in set(sampled)]
    if chosen:
        eliminator._sample(chosen)
        eliminator.classify(top, [])
    _ruled(eliminator, top)


class _Choices:
    """The choosing variables whose values the updates of rule 2 depend on, which the
    batched evaluation draws per sample from their exact posterior given the observations
    rule 2 absorbed: their prior times every factor over them, of the cones absorbed for
    each of their values and of the parameters so updated.  The parameters are then drawn
    from their priors updated for each sample's values, and the factors, which the
    distribution of the choices holds, are left out.  A choosing variable's draw becomes a
    data table over the sample index (`pylea.pp.eliminate._Instance.sampled_choices`).
    Each is drawn in a call standing for one call only (`pylea.pp.eliminate.Choice.once`),
    since elimination leaves the others' observations as weights.

    Raises `BatchedEvaluationInfeasible` where they span more than ``2**20`` patterns
    together."""

    def __init__(self, eliminator: _Eliminator, top: _Instance) -> None:
        factors: list[tuple[list[Choice], np.ndarray]] = []
        for instance in eliminator._instances(top):
            for wires, logs in instance.choice_factors:
                factors.append(([instance.choice_of[w] for w in wires],
                                instance.count * np.asarray(logs, dtype=float)))
        for p in eliminator.params:
            if p.conditional:
                # The same updates for each of its copies, one per call its call stands for.
                factors.append((list(p.choices), p.count * _choice_logs(p)))
        used = {c for choices, _ in factors for c in choices}
        # The variables: each draw of choosing variables, its bits in order.
        variables: dict[tuple[int, int], tuple[_Instance, int, list[Choice]]] = {}
        for choice in used:
            assert choice.once
            origin = choice.instance
            body = eliminator.program.bodies[origin.body]
            j = next(k for k, op in enumerate(body.ops) if choice.wire in op.outs)  # type: ignore[union-attr]
            if (id(origin), j) not in variables:
                outs = body.ops[j].outs  # type: ignore[union-attr]
                variables[(id(origin), j)] = (origin, j, [origin.choice_of[w] for w in outs])
        self.bits: list[Choice] = [c for _, _, cs in variables.values() for c in cs]
        if len(self.bits) > 20:
            raise BatchedEvaluationInfeasible(
                f"the variables choosing between structures span {len(self.bits)} bits, "
                "more than the 20 whose patterns the batched evaluation draws from")
        n = len(self.bits)
        joint = np.arange(1 << n)
        position = {c: n - 1 - i for i, c in enumerate(self.bits)}
        log_posterior = np.zeros(1 << n)
        for origin, j, cs in variables.values():
            body = eliminator.program.bodies[origin.body]
            prim = body.ops[j].callee  # type: ignore[union-attr]
            assert isinstance(prim, Prim)
            column = np.asarray(prim.matrix, dtype=float)[:, 0]
            pattern = np.zeros(1 << n, dtype=np.int64)
            for c in cs:
                pattern = (pattern << 1) | ((joint >> position[c]) & 1)
            with np.errstate(divide="ignore"):
                log_posterior += np.log(column[pattern])
            origin.sampled_choices.add(j)
        for choices, logs in factors:
            pattern = np.zeros(1 << n, dtype=np.int64)
            for c in choices:
                pattern = (pattern << 1) | ((joint >> position[c]) & 1)
            log_posterior += logs[pattern]
        top_log = log_posterior.max() if n else 0.0
        if n and top_log == -math.inf:
            raise ZeroDivisionError("the records have probability 0 under every structure")
        weights = np.exp(log_posterior - top_log)
        self._probabilities = weights / weights.sum()
        self._position = position

    def drawn(self, rng: np.random.Generator, n: int) -> dict[Choice, np.ndarray]:
        """The bit of each choosing variable at each of `n` samples, drawn from their
        posterior."""
        if not self.bits:
            return {}
        joint = rng.choice(self._probabilities.size, size=n, p=self._probabilities)
        return {c: (joint >> self._position[c]) & 1 for c in self.bits}


def _choice_logs(p: Param) -> np.ndarray:
    """The logarithm of the factor of the updates of `p` at each pattern of its choices."""
    a, b = p.prior
    n = len(p.choices)
    logs = np.zeros(1 << n)
    for pattern in range(1 << n):
        bits = {c: (pattern >> (n - 1 - i)) & 1 for i, c in enumerate(p.choices)}
        true, false = p.observed_true, p.observed_false
        for assignment, t, f in p.conditional:
            if all(bits[c] == v for c, v in assignment.items()):
                true, false = true + t, false + f
        logs[pattern] = _beta_log_moment(a, b, true, false) if true or false else 0.0
    return logs


def _log_mass_bound(program: Program) -> float:
    """`Batched.log_mass_bound` of `program`."""
    from pylea.ir.program import reachable

    bound: dict[int, float] = {}
    for i in reachable(program):                    # callees first
        total = 0.0
        for op in program.bodies[i].ops:
            callee = op.callee
            if isinstance(callee, int):
                total += bound[callee]
            elif callee.tag is not Tag.DATA:
                largest = float(np.asarray(callee.matrix).sum(axis=0).max())
                total += math.log(largest) if largest > 0 else -math.inf
        bound[i] = total
    return bound[program.root]


def _ruled(eliminator: _Eliminator, top: _Instance) -> None:
    """Nothing, having given every parameter of `eliminator` that is not sampled its Gauss
    rule, and likewise in the programs of its terms computed per sample, at every depth."""
    eliminator.rules()
    for instance in eliminator._instances(top):
        for _term, sub, sub_top in instance.terms.values():
            _ruled(sub, sub_top)


class _Lowered:
    """A PP program, or the program of a term, lowered for the batched evaluation: the DPP
    program with `DATA` tables, and how a part computes the tables' matrices.  `known`
    holds the constant bits of the main body's discrete inputs, which a term's program has
    and a queried PP does not."""

    def __init__(self, eliminator: _Eliminator, top: _Instance, index_bits: int,
                 known: tuple[int | None, ...] | None, kappa: int | None = None):
        from pylea.syntax.compiled import DEFAULT_KAPPA

        self.kappa = DEFAULT_KAPPA if kappa is None else kappa
        self.e = eliminator
        self.top = top
        self.index_bits = index_bits
        self.N = 1 << index_bits
        # The choosing variables rule 2 updated parameters for, drawn per sample.
        self.choices = _Choices(eliminator, top)
        # The constant factors of rule 2 cancel in every answer, which is normalised, and
        # its factors over choosing variables are in the distribution they are drawn from.
        lowering = self._lowering = _Lowering(eliminator, index_bits, factors=False)
        self.site = _Site(top) if lowering.reads_index(top) else None
        body, _ = lowering.lower(top, [], self.site)
        table = list(lowering.table)
        lowered = table[body]
        # The main body: the sample index, then the discrete inputs a term's program has,
        # constants.
        builder = BodyBuilder(table)
        main = eliminator.program.bodies[top.body]
        kinds = kinds_of(main)
        self.reads = self.site is not None
        index = tuple(builder.fresh(1) for _ in range(index_bits if self.reads else 0))
        args = list(index)
        for w, bit in zip(main.inputs, known or ()):
            if isinstance(kinds[w], int):
                assert bit is not None
                args.extend(builder.emit(Prim.const(bit, 1), ()))
        outputs = builder.emit(body, tuple(args))
        assert len(outputs) == len(lowered.outputs)
        table.append(builder.finish(index, outputs))
        self.structure = intern(Program(tuple(table), len(table) - 1))
        self.slots = lowering.slots
        # The analysis of each term computed per sample, lowered in turn, by site and op.
        self.terms: dict[tuple[int, int], _Lowered] = {}
        self._numeric: dict[int, bool] = {}
        # The plans of the program, compiled for the first part and kept for every other.
        self._compiled: tuple[dict, int] | None = None

    # -- one part ---------------------------------------------------------------------

    def data(self, rng: np.random.Generator, arguments: dict[Param, Numeric]
             ) -> tuple[dict[int, np.ndarray], list[Numeric | None]]:
        """The matrix of every `DATA` table for one part, by slot, and the values of the
        main body's continuous outputs: samples drawn from `rng`, the parameters of kind
        ``"argument"`` given by `arguments`."""
        matrices: dict[int, np.ndarray] = {}
        self._draws: list[Numeric | None] = []
        self._choice_bits = self.choices.drawn(rng, self.N)
        top = self.top
        body = self.e.program.bodies[top.body]
        inputs: dict[int, Numeric | None] = {}
        for w, v in zip(body.inputs, (top.values.get(w) for w in body.inputs)):
            if isinstance(v, Opaque) and len(v.params) == 1 and v.params[0] in arguments:
                inputs[w] = arguments[v.params[0]]
        outputs = self._run(top, self.site, inputs, rng, matrices)
        return matrices, [outputs.get(w) for w in body.outputs]

    def evaluate(self, rng: np.random.Generator, arguments: dict[Param, Numeric]) -> Part:
        """One part: the table over the discrete outputs per sample and the continuous
        outputs' values."""
        matrices, outputs = self.data(rng, arguments)
        plans, root = self._plans(matrices)
        result = evaluate_certified(plans, root)
        table = result.array
        if not self.reads:
            table = np.repeat(table, self.N, axis=1)
        return Part(table, result.log_scale, outputs, self._draws)

    def by_column(self, rng: np.random.Generator, arguments: dict[Param, Numeric]
                  ) -> np.ndarray:
        """The table over the outputs per sample, each column to a scale of its own where
        the common scale would lose a column, for a term to be normalised per sample."""
        matrices, _ = self.data(rng, arguments)
        plans, root = self._plans(matrices)
        array = evaluate_certified(plans, root).array
        totals = array.sum(axis=0)
        if totals.min() <= _COMMON_SCALE_RANGE * totals.max():
            array, _ = evaluate_by_column(plans, root)
        if not self.reads:
            array = np.repeat(array, self.N, axis=1)
        return array

    def filled(self, matrices: dict[int, np.ndarray]) -> Program:
        """The lowered program with each `DATA` table holding its matrix."""
        def fill(callee):
            if isinstance(callee, Prim) and callee.tag is Tag.DATA:
                slot, discardable = callee.params
                return Prim.data_table(slot, callee.in_bits, callee.out_bits, discardable,
                                       matrices[slot])
            return callee
        bodies = tuple(Body(b.bits, b.inputs, b.outputs, tuple(
            type(op)(fill(op.callee), op.args, op.outs) for op in b.ops))
            for b in self.structure.bodies)
        return Program(bodies, self.structure.root)

    def placeholder_matrices(self) -> dict[int, np.ndarray]:
        """A placeholder matrix for every `DATA` table, uniform columns, which no
        compilation reads; for predictions of cost before any part is drawn."""
        def placeholder(callee: Prim) -> np.ndarray:
            rows = 1 << callee.out_bits
            return np.full((rows, 1 << callee.in_bits), 1.0 / rows)
        return {op.callee.params[0]: placeholder(op.callee)
                for b in self.structure.bodies for op in b.ops
                if isinstance(op.callee, Prim) and op.callee.tag is Tag.DATA}

    def placeholder_plans(self) -> tuple[dict, int]:
        """The plans, compiled with the placeholder matrices."""
        return self._plans(self.placeholder_matrices())

    def predicted_cost(self) -> float:
        """The contraction cost of one part (`pylea.compile.cost.contraction_cost`): that of
        the program and those of the programs of its terms computed per sample, which a
        part contracts too."""
        plans, _ = self.placeholder_plans()
        cost = float(contraction_cost(plans))
        for site, j in self.slots:
            if j in site.instance.terms:
                cost += self._term_program(site, j).predicted_cost()
        return cost

    def _term_program(self, site: _Site, j: int) -> _Lowered:
        """The program of the term at op `j` of `site`, lowered once and kept."""
        key = (id(site), j)
        lowered = self.terms.get(key)
        if lowered is None:
            _term, sub, sub_top = site.instance.terms[j]
            lowered = self.terms[key] = _Lowered(sub, sub_top, self.index_bits,
                                                 sub_top.known, self.kappa)
        return lowered

    def _plans(self, matrices: dict[int, np.ndarray]) -> tuple[dict, int]:
        """The plans of the program with its `DATA` tables holding `matrices`: compiled for
        the first part, simplification included, and for every later part the same plans
        with the matrices of their `DATA` leaves replaced.  The simplifier never reads a
        `DATA` table's matrix nor composes one with another op (`pylea.ir.prim`), so the
        plans compiled for one part are those of every part."""
        if self._compiled is None:
            compiled = plan_compilation(self.filled(matrices), kappa=self.kappa,
                                        simplify="always")
            self._compiled = compiled.plans, compiled.root
            return self._compiled
        plans, root = self._compiled
        return {i: _with_data(plan, matrices) for i, plan in plans.items()}, root

    # -- the values per sample ----------------------------------------------------------

    def _run(self, instance: _Instance, site: _Site | None, inputs: dict,
             rng: np.random.Generator, matrices: dict[int, np.ndarray]) -> dict:
        """The value per sample of every continuous wire of `instance` that has one, given
        those of its inputs, filling the matrix of each data table of `site`."""
        program = self.e.program
        body = program.bodies[instance.body]
        assert isinstance(body, PPBody)
        values: dict[int, Numeric | None] = dict(inputs)
        for w, v in instance.values.items():
            constant = _constant(v, self.N)
            if constant is not None:
                values[w] = constant
        for j, op in enumerate(body.ops):
            if j in instance.removed:
                self._draws.extend([None] * _draws_in(program, op.callee))
                continue
            callee = op.callee
            args = [values.get(w) for w in op.args]
            where = lambda: self.e.describe(instance.body, j)  # noqa: E731
            if isinstance(callee, int):
                inner = instance.calls.get(j)
                if inner is not None and not self.numeric(inner):
                    self._draws.extend([None] * _draws_in(program, callee))
                if inner is not None and self.numeric(inner):
                    below = site.children.get(j) if site is not None else None
                    inner_body = program.bodies[callee]
                    given = {w: a for w, a in zip(inner_body.inputs, args) if a is not None}
                    found = self._run(inner, below, given, rng, matrices)
                    for w, v in zip(op.outs, (found.get(w) for w in inner_body.outputs)):
                        if v is not None and w not in values:
                            values[w] = v
                continue
            if isinstance(callee, Given):
                self._records(instance, site, j, callee, args, rng, matrices)
                continue
            if j in instance.sampled_choices:
                assert site is not None
                pattern = np.zeros(self.N, dtype=np.int64)
                for w in op.outs:
                    pattern = (pattern << 1) | self._choice_bits[instance.choice_of[w]]
                matrices[site.slots[j]] = _one_hot(pattern, len(op.outs))
                continue
            if any(w in values for w in op.outs) and not (
                    j in instance.data or j in instance.terms):
                continue                        # a constant, from the analysis
            if isinstance(callee, Draw):
                drawn = self._drawn(callee, instance.draws[j], rng)
                self._draws.append(drawn)
                if drawn is not None:
                    values[op.outs[0]] = drawn
            elif isinstance(callee, Apply):
                if all(a is not None for a in args):
                    values[op.outs[0]] = _applied(callee.operation, args, where)
            elif isinstance(callee, Component):
                if args[0] is not None:
                    point = np.asarray(args[0])
                    others = np.delete(point, callee.index, axis=1).sum(axis=1)
                    values[op.outs[0]] = Real(point[:, callee.index], others)
            elif isinstance(callee, Row):
                if args[0] is not None:
                    values[op.outs[0]] = np.asarray(args[0])[:, callee.index, :]
            elif isinstance(callee, Map) and all(a is not None for a in args):
                result = _mapped(callee, args, self.N, where)
                if not isinstance(callee.gives[0], int):
                    values[op.outs[0]] = result
                elif j in instance.data:
                    assert site is not None
                    matrices[site.slots[j]] = _one_hot(np.asarray(result), len(op.outs))
            elif isinstance(callee, Term):
                assert site is not None
                values[op.outs[0]], weight = self._term(instance, site, j, args, rng)
                matrices[site.slots[j]] = weight[None, :]
            elif j in instance.data:
                assert site is not None
                matrices[site.slots[j]] = _data_matrix(callee, op, args, self.N, where,
                                                       instance.rows.get(j))
        return values

    def _records(self, instance: _Instance, site: _Site | None, j: int, given: Given,
                 args: list, rng: np.random.Generator, matrices: dict) -> None:
        """Nothing, having computed the values per sample of each call of a kept record of
        `given`, the step at `j`, in the order the lowering made them."""
        program = self.e.program
        target = program.bodies[given.body]
        sites = iter(site.records.get(j, []) if site is not None else [])
        for (inputs, _), (inner, count) in zip(given.records, instance.given[j]):
            for _ in range(count):
                if (inner is None or len(inner.removed) == len(target.ops)
                        or not self.numeric(inner)):
                    self._draws.extend([None] * _draws_in(program, given.body))
                    continue
                free = iter(args)
                values = {}
                for w, v in zip(target.inputs, inputs):
                    if v is None:
                        a = next(free)
                        if a is not None:
                            values[w] = a
                below = next(sites) if self._lowering.reads_index(inner) else None
                self._run(inner, below, values, rng, matrices)

    def numeric(self, instance: _Instance) -> bool:
        """Whether a call needs its values per sample: something in it, or below it, is
        sampled or computed per sample."""
        found = self._numeric.get(id(instance))
        if found is None:
            found = bool(instance.data or instance.terms or instance.sampled_choices) or any(
                p.sampled for params in instance.draws.values() for p in params) or any(
                self.numeric(inner) for inner in instance.calls.values()) or any(
                inner is not None and self.numeric(inner)
                for records in instance.given.values() for inner, _ in records)
            self._numeric[id(instance)] = found
        return found

    def _drawn(self, draw: Draw, params: tuple[Param, ...], rng: np.random.Generator
               ) -> Numeric | None:
        """The values per sample of a draw whose parameters are sampled, from their priors
        as rule 2 updated them; `None` where they have Gauss rules."""
        if not all(p.sampled for p in params):
            return None
        drawn = self._sampled(draw.prior, params, rng)
        values = [drawn.value] if isinstance(drawn, Real) else [drawn]
        if isinstance(drawn, Real) and drawn.complement is not None:
            values.append(drawn.complement)
        positive = not isinstance(draw.prior, (Normal, Uniform))
        if isinstance(draw.prior, (Dirichlet, DirichletRows)):
            # The components of positive concentrations are positive; the others are 0.
            rows = (draw.prior.rows if isinstance(draw.prior, DirichletRows)
                    else (draw.prior.concentrations,))
            allowed = np.array([[c > 0 for c in row] for row in rows])
            values = [np.asarray(drawn).reshape(self.N, *allowed.shape)[:, allowed]]
        for v in values:
            if not np.isfinite(v).all() or (positive and (v == 0).any()):
                raise BatchedEvaluationInfeasible(
                    f"{params[0].where}: a sample lies outside the range of float64, in which "
                    "the batched evaluation holds the values of each sample; the prior "
                    "puts probability on values below 1e-308 or above 1e308")
        return drawn

    def _sampled(self, prior, params: tuple[Param, ...], rng: np.random.Generator
                 ) -> Numeric:
        """The values per sample of a draw from `prior`, as rule 2 updated it."""
        if isinstance(prior, (Beta, Uniform)):
            (p,) = params
            v, c = _beta(p, rng, self.N, self._choice_bits)
            if isinstance(prior, Beta):
                return Real(v, c)
            span = prior.high - prior.low
            inside = 0.0 <= prior.low and prior.high <= 1.0
            return Real(prior.low + span * v,
                        (1.0 - prior.high) + span * c if inside else None)
        if isinstance(prior, Gamma):
            (p,) = params
            shape, rate = p.prior
            return Real(rng.standard_gamma(shape, self.N) / (rate + float(p.survived)))
        if isinstance(prior, Dirichlet):
            return self._point(params, prior.positive, prior.size, rng)
        if isinstance(prior, DirichletRows):
            rows = []
            at = 0
            for row in prior.rows:
                support = tuple(i for i, c in enumerate(row) if c > 0)
                n = len(support) - 1
                rows.append(self._point(params[at:at + n], support, len(row), rng))
                at += n
            return np.stack(rows, axis=1)
        if isinstance(prior, Normal):
            return Real(prior.mean + prior.sd * rng.standard_normal(self.N))
        assert isinstance(prior, LogNormal)
        return Real(np.exp(prior.mu + prior.sigma * rng.standard_normal(self.N)))

    def _point(self, sticks: tuple[Param, ...], support: tuple[int, ...], size: int,
               rng: np.random.Generator) -> np.ndarray:
        """Points of the simplex over `size` elements, one per sample, from the sticks of
        a Dirichlet draw over the elements `support`, each component outside it 0."""
        out = np.zeros((self.N, size))
        rest = np.ones(self.N)
        for k, element in enumerate(support):
            if k < len(sticks):
                v, c = _beta(sticks[k], rng, self.N, self._choice_bits)
                out[:, element] = rest * v
                rest = rest * c
            else:
                out[:, element] = rest
        return out

    def _term(self, instance: _Instance, site: _Site, j: int, args: list,
              rng: np.random.Generator) -> tuple[Numeric, np.ndarray]:
        """The value per sample of the term at op `j`, and the weight its run has: 0 where
        the term's program has total probability 0."""
        term = instance.terms[j][0]
        sub_top = instance.terms[j][2]
        lowered = self._term_program(site, j)
        program = self.e.program.bodies[term.body]
        arguments: dict = {}
        for w, a in zip(program.inputs, args):
            v = sub_top.values.get(w)
            if isinstance(v, Opaque) and v.params and v.params[0].kind == "argument":
                assert a is not None
                arguments[v.params[0]] = a
        table = lowered.by_column(rng, arguments)
        values, zero = term.normalised(table)
        weight = np.where(zero, 0.0, 1.0)
        if term.kind == "probability_mass_function":
            return np.asarray(values).T, weight
        values = np.asarray(values)
        if term.kind == "prob":
            # The complement from the table itself, without cancellation.
            total = table.sum(axis=0)
            return Real(values, table[0] / np.where(total > 0, total, 1.0)), weight
        return Real(values), weight


def _with_data(plan: Plan, matrices: dict[int, np.ndarray]) -> Plan:
    """`plan` with each `DATA` leaf holding its matrix from `matrices`."""
    def filled(leaf):
        callee = getattr(leaf, "callee", None)
        if isinstance(callee, Prim) and callee.tag is Tag.DATA:
            slot, discardable = callee.params
            return replace(leaf, callee=Prim.data_table(
                slot, callee.in_bits, callee.out_bits, discardable, matrices[slot]))
        return leaf
    return replace(plan, leaves=tuple(filled(leaf) for leaf in plan.leaves))


def _draws_in(program: PPProgram, callee) -> int:
    """The number of draws a step meets: 1 for a draw, those of a call of a PP body
    entered where they stand, those of each record of a `Given` as often as it occurs, 0
    otherwise."""
    if isinstance(callee, Draw):
        return 1
    if isinstance(callee, int) and isinstance(body := program.bodies[callee], PPBody):
        return sum(_draws_in(program, op.callee) for op in body.ops)
    if isinstance(callee, Given):
        return sum(callee.counts) * _draws_in(program, callee.body)
    return 0


def _constant(v, n: int) -> Numeric | None:
    """The value per sample of `v` where it is a constant."""
    if isinstance(v, Point):
        if v.sticks:
            return None
        return np.tile(np.array([float(x) for x in v.value]), (n, 1))
    if isinstance(v, Table):
        if v.sticks():
            return None
        rows = np.array([[float(x) for x in point.value] for point in v.points])
        return np.tile(rows, (n, 1, 1))
    number = _number_of(v) if isinstance(v, (Poly, Linear)) else None
    if number is None:
        return None
    x = float(number)
    return Real(np.full(n, x), np.full(n, float(1 - number)))


def _beta(p: Param, rng: np.random.Generator, n: int,
          choice_bits: dict[Choice, np.ndarray] | None = None
          ) -> tuple[np.ndarray, np.ndarray]:
    """`n` draws of the Beta parameter `p` from its prior as rule 2 updated it, and their
    complements, each to relative precision: ``X / (X + Y)`` and ``Y / (X + Y)`` for Gamma
    draws `X` and `Y`, in logarithms, so that a small shape does not underflow.  Where its
    updates depend on choosing variables, each sample's are those of its pattern of them,
    `choice_bits`."""
    a, b = p.prior
    if not p.conditional:
        a, b = a + p.observed_true, b + p.observed_false
        log_x, log_y = _log_gamma(a, rng, n), _log_gamma(b, rng, n)
        return _expit(log_x - log_y), _expit(log_y - log_x)
    assert choice_bits is not None
    true = np.full(n, a + p.observed_true)
    false = np.full(n, b + p.observed_false)
    for assignment, t, f in p.conditional:
        match = np.ones(n, dtype=bool)
        for choice, bit in assignment.items():
            match &= choice_bits[choice] == bit
        true += t * match
        false += f * match
    log_x, log_y = _log_gammas(true, rng), _log_gammas(false, rng)
    return _expit(log_x - log_y), _expit(log_y - log_x)


def _log_gammas(shapes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The logarithm of a draw from ``Gamma(shape, 1)`` for each of `shapes`, as
    `_log_gamma` draws them."""
    small = shapes < 1
    logs = np.log(rng.standard_gamma(np.where(small, shapes + 1, shapes)))
    if small.any():
        logs = logs + np.where(small, np.log(rng.random(shapes.size)) / shapes, 0.0)
    return logs


def _log_gamma(shape: float, rng: np.random.Generator, n: int) -> np.ndarray:
    """The logarithms of `n` draws from ``Gamma(shape, 1)``: for a shape below 1 as those of
    ``G U**(1 / shape)`` with ``G ~ Gamma(shape + 1)``, which keeps them finite."""
    if shape >= 1:
        return np.log(rng.standard_gamma(shape, n))
    return np.log(rng.standard_gamma(shape + 1, n)) + np.log(rng.random(n)) / shape


def _expit(x: np.ndarray) -> np.ndarray:
    """``1 / (1 + exp(-x))``, to relative precision."""
    from scipy.special import expit
    return expit(x)


def _applied(operation: Operation, args: list, where: Callable[[], str]) -> Real:
    """`operation` of the values per sample `args`, with the complement where it has one
    without cancellation."""
    from scipy.special import ndtr

    xs = [a.value for a in args]
    cs = [a.complement for a in args]
    match operation:
        case Operation.ADD:
            return Real(xs[0] + xs[1])
        case Operation.SUB:
            if cs[1] is not None and np.all(xs[0] == 1.0):
                return Real(cs[1], xs[1])
            return Real(xs[0] - xs[1])
        case Operation.MUL:
            product = xs[0] * xs[1]
            if cs[0] is not None and cs[1] is not None:
                return Real(product, cs[0] + xs[0] * cs[1])
            return Real(product)
        case Operation.DIV:
            if np.any(xs[1] == 0):
                raise ValueError(f"{where()}: a division by 0")
            return Real(xs[0] / xs[1])
        case Operation.NEG:
            return Real(-xs[0])
        case Operation.EXP:
            return Real(np.exp(xs[0]), -np.expm1(xs[0]))
        case Operation.LOG:
            if np.any(xs[0] <= 0):
                raise ValueError(f"{where()}: the logarithm of 0")
            return Real(np.log(xs[0]))
        case Operation.PHI:
            return Real(ndtr(xs[0]), ndtr(-xs[0]))
        case Operation.MIN:
            c0, c1 = cs
            return Real(np.minimum(xs[0], xs[1]),
                        np.maximum(c0, c1) if c0 is not None and c1 is not None else None)
        case Operation.MAX:
            c0, c1 = cs
            return Real(np.maximum(xs[0], xs[1]),
                        np.minimum(c0, c1) if c0 is not None and c1 is not None else None)
    raise AssertionError(operation)


def _raw(a: Numeric, i: int):
    """The value of `a` at sample `i`, as `pylea.pp.ir.Map` takes it."""
    if isinstance(a, Real):
        return float(a.value[i])
    return tuple(float(x) for x in a[i])


def _mapped(callee: Map, args: list, n: int, where: Callable[[], str]):
    """`callee` at every sample: a `Real` for a real result, an array of points or of bit
    patterns otherwise.  Raises `ValueError` naming the step for a value its type cannot
    hold."""
    try:
        results = [callee.function(*(_raw(a, i) for a in args)) for i in range(n)]
    except ValueError as exc:
        raise ValueError(f"{where()}: {exc}") from None
    kind = callee.gives[0]
    if isinstance(kind, Scalar):
        return Real(np.array(results, dtype=float))
    if isinstance(kind, Simplex):
        return np.array(results, dtype=float)
    return np.array(results, dtype=np.int64)


def _one_hot(patterns: np.ndarray, bits: int) -> np.ndarray:
    """The table over `bits` one-bit outputs with a 1 at each sample's pattern."""
    matrix = np.zeros((1 << bits, patterns.size))
    matrix[patterns, np.arange(patterns.size)] = 1.0
    return matrix


def _data_matrix(callee, op, args: list, n: int, where: Callable[[], str],
                 row: int | None = None) -> np.ndarray:
    """The matrix of the data table of a coin flip, a categorical draw or a comparison,
    over the samples.  A draw from a table reads the row `row` where its parents are known,
    and otherwise has a column per sample and bit pattern of the parents, the sample's
    bits most significant."""
    if isinstance(callee, Flip):
        (p,) = args
        assert isinstance(p, Real)
        value = np.clip(p.value, 0.0, 1.0)
        complement = np.clip(p.complement if p.complement is not None else 1.0 - p.value,
                             0.0, 1.0)
        return np.stack([complement, value])
    if isinstance(callee, Categorical):
        point = np.clip(np.asarray(args[0]), 0.0, 1.0)
        if callee.row_of:
            if row is not None:
                point = point[:, row, :]
            else:
                chosen = point[:, list(callee.row_of), :]          # sample, parents, element
                matrix = np.zeros((1 << callee.out_bits, n * len(callee.row_of)))
                matrix[list(callee.patterns), :] = chosen.reshape(-1, chosen.shape[2]).T
                return matrix
        matrix = np.zeros((1 << callee.out_bits, n))
        matrix[list(callee.patterns), :] = point.T
        return matrix
    assert isinstance(callee, Compare)
    x, y = args
    holds = callee.evaluate(x.value, y.value)
    return np.stack([~holds, holds]).astype(float)
