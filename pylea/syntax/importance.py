"""Importance measures of the variables of a DPP: how much its event depends on each.

For a `Bool` variable with name `a` of a DPP `f` returning one `Bool`, let ``K(v)`` be the
probability that ``f.do(a=v)`` returns true, the variable set to `v`
(`pylea.syntax.traced.Traced.do`), and `P` the probability that `f` returns true:

    Birnbaum        K(true) - K(false)
    RAW             K(true) / P              risk achievement worth
    RRW             P / K(false)             risk reduction worth
    Fussell-Vesely  1 - K(false) / P

They are defined for every `Bool` variable with a name: a coin flip, a gate, the failure of
a subsystem, a variable inside a call.  Since they set the variable rather than condition on
it, a variable sharing a cause with the event is measured by its own effect: pump A out of
service says nothing about the power supply it shares with pump B.  For a coin flip with a
fixed probability, setting and conditioning agree.  Fussell-Vesely defined by minimal cut
sets agrees with this one only where the probabilities are small.

**The exact engine computes every measure of every variable at once.**  The split program
reads each variable from a new input and returns the value it computed as a new output;
the closing program feeds each new input from a source of weight 1, calls the split
program, and constrains each computed value to equal the value read, by an `EQUATE` whose
result nothing reads.  Its semantics is that of `f`.  The environment of each `EQUATE`
(`pylea.eval.adjoint`), ``E(c, u)`` over the value computed `c` and the value read `u`,
gives ``K(v) = sum_c E(c, v)`` and ``P = sum_v E(v, v)``, all from one backward pass
through the closing program's contraction.  Simplification runs on the split program
alone, which keeps every variable asked for.  Where `f` observes something, a second pass
with the weight of either output gives the normaliser of each.

The sampling engine answers by separate queries instead, `prob(f)` and ``prob(f.do(...))``
for each name and value, and the measures follow from their intervals.
"""

import math
import time
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Iterator, NamedTuple

import numpy as np

from pylea.ir.body import BodyBuilder
from pylea.ir.prim import Prim, Tag
from pylea.ir.program import Program
from pylea.ir.transform import Target
from pylea.syntax.dpp import DPP, Bool

if TYPE_CHECKING:
    from pylea.syntax.pp import PP
from pylea.syntax.estimate import Estimate
from pylea.syntax.method import query_target, resolve


class Importance(NamedTuple):
    """The importance measures of one variable, each an `pylea.syntax.estimate.Estimate`:
    the probability of the event with the variable set to true and to false, and the four
    measures of the module docstring."""

    if_true: Estimate
    if_false: Estimate
    birnbaum: Estimate
    raw: Estimate
    rrw: Estimate
    fussell_vesely: Estimate


class ImportanceTable(Mapping[str, Importance]):
    """The importance measures of several variables, a mapping from name to `Importance`
    in the order the names were given, which prints as a table."""

    def __init__(self, rows: dict[str, Importance]) -> None:
        self._rows = dict(rows)

    def __getitem__(self, name: str) -> Importance:
        return self._rows[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._rows)

    def __len__(self) -> int:
        return len(self._rows)

    def __repr__(self) -> str:
        return f"<ImportanceTable of {len(self)} variable{'' if len(self) == 1 else 's'}>"

    def __str__(self) -> str:
        """One row per name and one column per measure, each to four significant digits."""
        header = ("name", "Birnbaum", "RAW", "RRW", "Fussell-Vesely")
        rows = [(name, *(f"{float(x):.4g}" for x in (m.birnbaum, m.raw, m.rrw,
                                                     m.fussell_vesely)))
                for name, m in self._rows.items()]
        widths = [max(len(row[k]) for row in [header, *rows]) for k in range(len(header))]

        def line(row) -> str:
            return " | ".join([row[0].ljust(widths[0])]
                              + [cell.rjust(w) for cell, w in zip(row[1:], widths[1:])])

        lines = [line(header), "-" * len(line(header))]
        return "\n".join(lines + [line(row) for row in rows])


def importance(f: "DPP | PP", *names: str, method: str | None = None,
               rel_err: float | None = None, confidence: float | None = None,
               max_time: float | None = None, seed: int | None = None,
               strict: bool = False, **kwargs) -> ImportanceTable:
    """The importance measures of the `Bool` variables `names` name in `f`, a DPP without
    inputs returning one `Bool`, as an `ImportanceTable`.

    Without names, every `Bool` variable with a name in `f`'s own definition is measured,
    in the order the definition makes them, each by the first of its names; a variable
    assembled from others without a step of its own, such as one bit of a wider variable,
    cannot be set apart from them and is left out:

        >>> from pylea import DPP, Bool, at_least, flip
        >>> @DPP
        ... def cooling_fails() -> Bool:
        ...     power = flip(0.001)
        ...     motor_a = flip(0.01)
        ...     motor_b = flip(0.01)
        ...     pump_a = power | motor_a
        ...     pump_b = power | motor_b
        ...     sensors = [flip(0.02) for _ in range(3)]
        ...     controller = at_least(2, sensors)
        ...     return (pump_a & pump_b) | controller
        >>> print(importance(cooling_fails))
        name       | Birnbaum |   RAW |   RRW | Fussell-Vesely
        ------------------------------------------------------
        power      |   0.9987 | 438.1 | 1.778 |         0.4375
        motor_a    | 0.009978 | 5.328 | 1.046 |        0.04371
        motor_b    | 0.009978 | 5.328 | 1.046 |        0.04371
        pump_a     |  0.01098 | 5.328 | 1.928 |         0.4813
        pump_b     |  0.01098 | 5.328 | 1.928 |         0.4813
        sensors[0] |  0.03916 | 17.81 | 1.522 |         0.3431
        sensors[1] |  0.03916 | 17.81 | 1.522 |         0.3431
        sensors[2] |  0.03916 | 17.81 | 1.522 |         0.3431
        controller |   0.9989 | 438.1 | 2.075 |         0.5181
        >>> round(importance(cooling_fails, "pump_a")["pump_a"].if_true, 6)
        0.012161

    The table is a mapping, so a row is read by name, and ``sorted(table, key=lambda n:
    table[n].birnbaum)`` orders the names.  A name through a call, such as
    ``"train_a/pump"``, measures that variable in that call alone.

    `method`, `rel_err`, `confidence`, `max_time`, `seed` and `strict` behave as on
    `pylea.syntax.prob.prob`, and the keyword arguments go to
    `pylea.syntax.dpp.DPP.compiled`.  The exact engine answers as the module docstring
    says; ``method="auto"`` uses it unless it refuses the DPP, and otherwise, as
    ``method="smc"`` always, the measures come from separate queries, each at confidence
    ``1 - (1 - confidence) / (2 n + 1)`` for `n` names, so that every interval holds at
    `confidence` together.

    Raises `TypeError` where `f` is not a DPP, or a name names a variable that is not a
    `Bool`; `ValueError` where `f` has inputs or does not return one `Bool`, where a name
    names no variable, where two names name the same variable or a variable assembled from
    others without a step of its own, where the event has probability 0, and where setting
    a variable to a value makes the observations of `f` impossible, naming the variable and
    the value.  The last needs the exact engine: the sampling engine cannot tell an
    impossible setting from a rare one, so its query runs, as `pylea.syntax.prob.prob`
    does for an answer out of reach, until `max_time`, or without end where none is given.
    """
    query_target(f, "importance", outputs=(Bool,), output_kind="one Bool output")
    if f.input_types():
        raise ValueError(f"importance needs a {type(f).__name__} without inputs; "
                         f"{f.name()!r} takes {len(f.input_types())}.  Measure a "
                         f"{type(f).__name__} calling it with values for them.")
    names = tuple(names) if names else _own_bool_names(f)
    if not names:
        raise ValueError(f"{f.name()} has no Bool variable with a name in its own "
                         "definition; name the variables to measure")
    found = f._targets(names, "importance", settable=True)
    for name, located in zip(names, found):
        if not isinstance(located.variable, Bool):
            raise TypeError(f"importance: {name!r} is a {type(located.variable).__name__}; "
                            "importance measures Bool variables")
    contract = resolve(method, rel_err, kwargs, confidence=confidence, max_time=max_time,
                       seed=seed, strict=strict, what="importance")
    if contract.method != "smc":
        from pylea.compile._process_tree import DeadlineExceeded
        from pylea.compile.lower import ExactInferenceInfeasible

        started = time.perf_counter()
        split = _split_program(f, [Target(x.path, x.wires) for x in found])
        try:
            if contract.max_time is None:
                parts = exact_parts(split, len(names), f.is_discardable, kwargs, f.name())
            else:
                parts = _exact_parts_within(split, len(names), f.is_discardable, kwargs,
                                            f.name(), contract.max_time)
            return _from_parts(names, parts, time.perf_counter() - started)
        except (ExactInferenceInfeasible, DeadlineExceeded):
            if contract.method == "exact":
                raise
        if contract.max_time is not None:
            contract = replace(contract, max_time=max(
                0.0, contract.max_time - (time.perf_counter() - started)))
    return _by_separate_queries(f, names, contract, kwargs)


def _own_bool_names(f: "DPP | PP") -> tuple[str, ...]:
    """The first name of each `Bool` variable with a name in `f`'s own definition that a
    step made, in the order of the steps making them."""
    main = f.program().main
    made = {w: j for j, op in enumerate(main.ops) for w in op.outs}
    first: dict[tuple[int, ...], tuple[int, str]] = {}
    for name in f.names():
        located = f._locate(name)
        if (isinstance(located.variable, Bool) and located.wires not in first
                and located.definition._made_by_a_step(located.variable)):
            first[located.wires] = (made.get(located.wires[0], -1), name)
    return tuple(name for _, name in sorted(first.values(), key=lambda pair: pair[0]))


def _split_program(f, targets: list[Target]) -> Program:
    """The program of `f` with each variable of `targets` read from a new input and the
    value it computes returned as a new output; for a PP, the DPP program it is
    eliminated into (`pylea.pp.eliminate`), whose interface is discrete."""
    opened, _ = f._rewritten(f._assembled().program, targets, "open", ())
    # Opening inserts no step, so the paths hold, and the wires it replaced, which the
    # defining steps still compute, are what is returned.
    split, _ = f._rewritten(opened, targets, "expose", ())
    if isinstance(split, Program):
        return split
    from pylea.pp.eliminate import eliminated_program
    return eliminated_program(split, f._describe)


def _closing_program(split: Program, n: int) -> Program:
    """The program feeding each of the split program's `n` new inputs from a source of
    weight 1 and constraining it to equal the value computed for it, which has the
    semantics of the program split; the `EQUATE`s are its last steps."""
    builder = BodyBuilder(split.bodies)
    source = Prim.from_matrix(np.ones((2, 1)))
    read = [builder.emit(source, ())[0] for _ in range(n)]
    returned = builder.emit(split.root, tuple(read))
    for computed, value in zip(returned[1:], read):
        builder.emit(Prim.equate(1), (computed, value))
    main = builder.finish(inputs=(), outputs=(returned[0],))
    return Program(split.bodies + (main,), len(split.bodies))


class _Parts(NamedTuple):
    """Per name, the natural logarithms of ``K(false)``, ``K(true)`` and `P`, which keep
    probabilities float64 cannot hold, NaN for a setting the observations make impossible;
    and the trace of the compilation."""

    log_k_false: list[float]
    log_k_true: list[float]
    log_p: list[float]
    trace: tuple[str, ...]


def exact_parts(split: Program, n: int, discardable: bool, compile_kwargs: dict,
                name: str | None = None) -> _Parts:
    """The exact engine's ``K(false)``, ``K(true)`` and `P` for the `n` variables `split`
    reads from new inputs and returns as new outputs.

    `discardable` says whether the DPP conditions on nothing, so that its normaliser is 1;
    otherwise a second backward pass computes it.  Compiles through
    `pylea.syntax.compiled.planned`, as a query does, the split program simplified alone,
    within the budget the planner's stage B would give.  Raises what compiling raises,
    `pylea.compile.lower.ExactInferenceInfeasible` among it.
    """
    from pylea.compile.planner import T_STAGE_B_MAX_MS
    from pylea.eval.adjoint import environments
    from pylea.sample._exact_worker import predict_program
    from pylea.simplify import simplify as simplify_program
    from pylea.syntax.compiled import DEFAULT_KAPPA, chosen_backend, planned

    kappa = compile_kwargs.get("kappa", DEFAULT_KAPPA)
    simplify = compile_kwargs.get("simplify", True)
    if simplify:
        budget = None
        if simplify != "always":
            budget = min(predict_program(_closing_program(split, n), compile_kwargs, name),
                         T_STAGE_B_MAX_MS)
        split = simplify_program(split, budget_ms=budget)
    closing = _closing_program(split, n)
    _program, plans, root, trace = planned(closing, compile_kwargs.get("order_finder"),
                                           kappa, False, name)
    leaves = [k for k, leaf in enumerate(plans[root].leaves)
              if getattr(getattr(leaf, "callee", None), "tag", None) is Tag.EQUATE][-n:]
    seeds = [np.array([0.0, 1.0])] + ([] if discardable else [np.array([1.0, 1.0])])
    backend = chosen_backend(plans, compile_kwargs.get("device"))
    found = environments(plans, root, leaves, seeds, backend)
    parts = _Parts([], [], [], trace)
    for leaf in leaves:
        E = _equated(found[0][leaf])
        k = np.logaddexp(E[0], E[1])                # summed over the computed value
        p = float(np.logaddexp(E[0, 0], E[1, 1]))
        if not discardable:
            D = _equated(found[1][leaf])
            total = np.logaddexp(D[0], D[1])
            k = np.subtract(k, total, out=np.full(2, math.nan), where=total > -math.inf)
            mass = float(np.logaddexp(D[0, 0], D[1, 1]))
            p = p - mass if mass > -math.inf else math.nan
        parts.log_k_false.append(float(k[0]))
        parts.log_k_true.append(float(k[1]))
        parts.log_p.append(p)
    return parts


def _exact_parts_within(split: Program, n: int, discardable: bool, compile_kwargs: dict,
                        name: str, max_time: float) -> _Parts:
    """`exact_parts`, computed in the exact engine's subprocess and stopped at the
    deadline, as `pylea.sample.exact_lane.exact_matrix_within` evaluates a DPP.

    Raises `pylea.compile._process_tree.DeadlineExceeded` at the deadline, the
    `pylea.compile.lower.ExactInferenceInfeasible` the exact engine raised, and
    `RuntimeError` on any other failure of the subprocess.
    """
    from pylea.compile._process_tree import DeadlineExceeded
    from pylea.sample.exact_lane import ExactLane

    started = time.perf_counter()
    lane = None
    try:
        lane = ExactLane((split, n, discardable), compile_kwargs, mode="importance",
                         name=name)
        response = lane.response(timeout=max_time - (time.perf_counter() - started))
    except DeadlineExceeded:
        raise DeadlineExceeded("the exact engine did not finish within max_time") from None
    finally:
        if lane is not None:
            lane.kill()
    if "infeasible" in response:
        raise response["infeasible"]
    if "error" in response:
        raise RuntimeError(f"the exact engine failed: {response['error']}")
    return response["parts"]


def _equated(env) -> np.ndarray:
    """The natural logarithms of the environment of an `EQUATE` over the computed and the
    read value, ``E(c, u)``: the environment of its matrix is ``E`` for either value of
    the result nothing reads."""
    return np.asarray(env.log_array, dtype=np.float64)[0]


def _from_parts(names: tuple[str, ...], parts: _Parts, elapsed: float) -> ImportanceTable:
    """The table of the exact measures in `parts`, one row per name."""
    rows = {}
    for i, name in enumerate(names):
        k0, k1, p = parts.log_k_false[i], parts.log_k_true[i], parts.log_p[i]
        for value, k in ((False, k0), (True, k1)):
            if math.isnan(k):
                raise ValueError(f"importance: setting {name!r} to {value} makes the "
                                 "observations impossible")
        if math.isnan(p) or p == -math.inf:
            raise ValueError("importance: the event has probability 0, so RAW, RRW and "
                             "Fussell-Vesely, which divide by it, are undefined")

        def exact(value: float) -> Estimate:
            return Estimate.from_exact(value, parts.trace, elapsed)

        # The ratios come from the logarithms, so that probabilities too small for float64
        # still give them.
        rows[name] = Importance(
            if_true=exact(math.exp(k1)), if_false=exact(math.exp(k0)),
            birnbaum=exact(math.exp(k1) - math.exp(k0)), raw=exact(_exp(k1 - p)),
            rrw=exact(_exp(p - k0)), fussell_vesely=exact(-math.expm1(k0 - p)))
    return ImportanceTable(rows)


def _exp(x: float) -> float:
    """``exp(x)``, infinity where it exceeds the range of float64."""
    return math.inf if x > 709.0 else math.exp(x)


def _by_separate_queries(f: "DPP | PP", names: tuple[str, ...], contract,
                         compile_kwargs: dict) -> ImportanceTable:
    """The measures from separate queries of `f` and of `f` with each variable set, each
    at the confidence that makes all intervals hold at `contract.confidence` together."""
    from pylea.syntax.prob import prob

    n_queries = 2 * len(names) + 1
    confidence = 1.0 - (1.0 - contract.confidence) / n_queries
    deadline = (None if contract.max_time is None
                else time.perf_counter() + contract.max_time)
    asked = [0]

    def query(g, what: str) -> Estimate:
        remaining = None
        if deadline is not None:
            remaining = max(0.0, deadline - time.perf_counter()) / (n_queries - asked[0])
        asked[0] += 1
        try:
            return prob(g, method=contract.method, rel_err=contract.rel_err,
                        confidence=confidence, max_time=remaining, seed=contract.seed,
                        strict=contract.strict, **compile_kwargs)
        except ZeroDivisionError:
            raise ValueError(f"importance: {what} makes the observations impossible") \
                from None

    p = query(f, "the DPP itself")
    if not p.high > 0.0:
        raise ValueError("importance: the event has probability 0, so RAW, RRW and "
                         "Fussell-Vesely, which divide by it, are undefined")
    rows = {}
    for name in names:
        k1 = query(f.do({name: True}), f"setting {name!r} to True")
        k0 = query(f.do({name: False}), f"setting {name!r} to False")
        rows[name] = Importance(
            if_true=k1, if_false=k0,
            birnbaum=_combined(float(k1) - float(k0), k1.low - k0.high,
                               k1.high - k0.low, (k1, k0, p), contract),
            raw=_combined(_ratio(k1, p), _ratio(k1.low, p.high), _ratio(k1.high, p.low),
                          (k1, k0, p), contract),
            rrw=_combined(_ratio(p, k0), _ratio(p.low, k0.high), _ratio(p.high, k0.low),
                          (k1, k0, p), contract),
            fussell_vesely=_combined(1.0 - _ratio(k0, p), 1.0 - _ratio(k0.high, p.low),
                                     1.0 - _ratio(k0.low, p.high), (k1, k0, p), contract))
    return ImportanceTable(rows)


def _ratio(a: float, b: float) -> float:
    """``a / b`` for non-negative numbers, infinity for a positive `a` over 0 and 0 for
    0 over 0, the bound an interval of ratios takes there."""
    if b > 0.0:
        return float(a) / float(b)
    return math.inf if a > 0.0 else 0.0


def _combined(value: float, low: float, high: float, estimates: tuple, contract) -> Estimate:
    """An estimate of a measure computed from `estimates`, its interval `[low, high]`
    holding wherever theirs hold."""
    low, high = min(low, value), max(high, value)
    engines = {e.engine for e in estimates}
    return Estimate(value, low=low, high=high, confidence=contract.confidence,
                    engine=engines.pop() if len(engines) == 1 else "smc",
                    n_samples=sum(e.n_samples for e in estimates),
                    elapsed=sum(e.elapsed for e in estimates),
                    target_met=all(e.target_met for e in estimates), trace=())
