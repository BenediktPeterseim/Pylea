"""The distribution of a continuous output of a PP.

`distribution(f, *values)` takes a PP with one continuous output, a `Real`, a
`Probability`, a `Rate` or ``Probabilities[E]``, and the values of its inputs, and returns
the normalised semantics of the output: its distribution given the observations of the PP.
It is computed from samples, each with the output's value and the weight of the
observations, until a band holds the distribution function within `abs_err` at every point
at once, with probability at least `confidence`: samples of the parameters by the batched
evaluation (`pylea.pp.batched`), or particles (`pylea.pp.particles`), which sample every
variable, where the batched evaluation refuses the PP or ``method="smc"`` asks for them.  Two valves of one type, whose failure probability to open on demand has the
industry prior of motor-operated valves (the `MOV-FTO` row of the 2020 data [1]), both
fail with the probability ``theta**2``, whose distribution this is:

    >>> from pylea import PP, Bool, Probability, flip, prob
    >>> @PP
    ... def both_fail(p: Probability) -> Bool:
    ...     return flip(p) & flip(p)
    >>> @PP
    ... def failure_probability() -> Probability:
    ...     return prob(both_fail, Probability.beta(2.48, 7220))
    >>> d = distribution(failure_probability, seed=0)
    >>> median = d.quantile(0.5)
    >>> bool(median.low <= 8.911e-8 <= median.high)
    True

`cdf(t)` is the probability that the output is at most `t`, and `quantile(u)` the least
`t` where `cdf` reaches `u`, each an `pylea.syntax.estimate.Estimate` whose interval holds
at `confidence` for every `t` and `u` at once.  `mean()` is
`pylea.syntax.expectation.expectation` of the same PP: exact where the output is a number
plus a combination of terms whose programs observe nothing and elimination computes the
rest (`pylea.pp.mean`), as for the mean of ``theta**2`` above, sampled where the
output's range is bounded, and refused otherwise, since no number of samples bounds the
mean of a quantity of unbounded range.  For a ``Probabilities[E]`` output, ``d[e]`` is the
distribution of the probability of the element `e`, the confidence holding for every
element together.

**The band.**  Where every sample has the same weight, which a PP observing nothing that
rule 2 of elimination does not absorb gives, the band is that of Dvoretzky, Kiefer and
Wolfowitz (`pylea.sample.certify.EqualWeightBand`).  Otherwise, two bands each with half
the failure budget, and the band where they overlap: each sample is accepted with
probability its weight, which leaves samples of the distribution itself, and the band of
the accepted samples is the same; and `GRID_POINTS` points, the weighted quantiles of
the first part, at which `pylea.sample.certify.GridBand` bounds the distribution function
from the later parts.  The first is narrower for few accepted samples, the second for
many.  A weight far below 1 at every sample, as observations of many coin flips give,
makes both wide: the half width falls like ``1 / sqrt(N E[w])`` for `N` samples of mean
weight ``E[w]``.

**Terms estimated by sampling.**  Where the output is computed from a term that each
sample estimates within an interval (`pylea.pp.batched.Bounded`), the output lies between
a lower and an upper end at each sample, except with probability ``eta``
(`pylea.pp.batched.Batched.eta`).  The distribution function of the upper ends is then at
most that of the output plus ``eta``, and that of the lower ends at least it minus
``eta``: the band of the upper ends gives the lower curve, that of the lower ends the
upper, each with half the budget and widened by ``eta`` (`_NestedBand`).  This needs every
sample's weight to be 1 at both ends; a PP whose weights depend on such a term raises
`pylea.pp.fragment.BatchedEvaluationInfeasible`.

[1] Industry-average performance for components and initiating events at U.S. commercial
nuclear power plants: 2020 update.  Idaho National Laboratory, INL/EXT-21-65055, 2021.
"""
from __future__ import annotations

import math
import time

import numpy as np

from pylea.sample.certify import (Budget, Certificate, EqualWeightBand, GridBand)
from pylea.syntax.estimate import Estimate

# The number of points of the grid band.  Chosen, not fitted: its spacing in the
# distribution function, about 1 / 257, is below the half widths queries ask for.
GRID_POINTS = 256


class _Band:
    """The band of the distribution function of one real output: of equal weights, the
    Dvoretzky-Kiefer-Wolfowitz band over all samples; otherwise the overlap of acceptance's
    and the grid's, each with half the budget, the grid's points the weighted quantiles of
    the first part, which its certificate then leaves out."""

    def __init__(self, budget: Budget, equal: bool, rng: np.random.Generator):
        self.equal = equal
        self.rng = rng
        self.accepted = EqualWeightBand(budget if equal else Budget(budget.delta / 2))
        self.grid_budget = Budget(budget.delta / 2)
        self.grid: GridBand | None = None
        self.values: list[np.ndarray] = []
        self.weights: list[np.ndarray] = []

    def add(self, values: np.ndarray, weights: np.ndarray) -> None:
        self.values.append(values)
        self.weights.append(weights)
        if self.equal:
            self.accepted.add(values)
            return
        self.accepted.add(values[self.rng.random(values.size) < weights])
        if self.grid is None:
            order = np.argsort(values)
            cumulative = np.cumsum(weights[order])
            if cumulative[-1] > 0:
                levels = cumulative[-1] * np.arange(1, GRID_POINTS + 1) / (GRID_POINTS + 1)
                points = np.unique(values[order][np.searchsorted(cumulative, levels)])
                self.grid = GridBand(points, self.grid_budget)
            return
        self.grid.add(values, weights)

    def at(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The point estimate of the distribution function at `t`, the weighted empirical
        one, and the band's two ends there."""
        values, weights = np.concatenate(self.values), np.concatenate(self.weights)
        order = np.argsort(values)
        cumulative = np.concatenate([[0.0], np.cumsum(weights[order])])
        total = cumulative[-1]
        point = (cumulative[np.searchsorted(values[order], t, side="right")] / total
                 if total > 0 else np.full(np.shape(t), 0.5))
        _, low, high = self.accepted.at(t)
        if self.grid is not None:
            grid_low, grid_high = self.grid.at(t)
            low, high = np.maximum(low, grid_low), np.minimum(high, grid_high)
        return np.clip(point, low, high), low, high

    @property
    def half_width(self) -> float:
        """The largest half width of the band over every point."""
        width = 2 * self.accepted.half_width
        if self.grid is not None:
            low, high = self.grid.ends()
            gaps = np.concatenate([[high[0]], high[1:] - low[:-1], [1 - low[-1]]])
            width = min(width, float(gaps.max()))
        return width / 2


class _NestedBand:
    """The band of the distribution function of an output known within ends at each
    sample: the lower curve from the band of the upper ends, the upper from that of the
    lower ends, each widened by `eta`, as the module docstring says."""

    def __init__(self, budget: Budget, rng: np.random.Generator, eta: float):
        self.upper_ends = _Band(Budget(budget.delta / 2), True, rng)
        self.lower_ends = _Band(Budget(budget.delta / 2), True, rng)
        self.eta = eta
        self.grid = None

    @property
    def values(self) -> list[np.ndarray]:
        return self.upper_ends.values + self.lower_ends.values

    def add(self, low: np.ndarray, high: np.ndarray, weights: np.ndarray) -> None:
        self.upper_ends.add(high, weights)
        self.lower_ends.add(low, weights)

    def at(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        point_high, low, _ = self.upper_ends.at(t)
        point_low, _, high = self.lower_ends.at(t)
        low = np.clip(low - self.eta, 0.0, 1.0)
        high = np.clip(high + self.eta, 0.0, 1.0)
        return np.clip((point_high + point_low) / 2, low, high), low, high

    def _widths(self) -> tuple[float, float]:
        """The largest width of the band over every value it has seen, and the largest gap
        between the empirical distribution functions of the lower and upper ends."""
        candidates = np.concatenate([[-np.inf], np.unique(np.concatenate(self.values))])
        _, low, high = self.at(candidates)
        point_high, _, _ = self.upper_ends.at(candidates)
        point_low, _, _ = self.lower_ends.at(candidates)
        return float((high - low).max()), float((point_low - point_high).max())

    @property
    def half_width(self) -> float:
        """The largest half width of the band over every value it has seen."""
        return self._widths()[0] / 2

    @property
    def stalled(self) -> bool:
        """Whether the rest of the band's width is within a quarter of the gap between the
        curves of the two ends, which more samples do not narrow."""
        width, gap = self._widths()
        return gap > 0 and width - gap <= gap / 4


class Distribution:
    """The distribution of a continuous output of a PP, as `distribution` computes it.

    For a real output, `cdf`, `quantile` and `mean`, each an `Estimate` whose interval
    holds at `confidence`, every `cdf` and `quantile` at once.  For a ``Probabilities[E]``
    output, ``d[e]`` is the distribution of the probability of the element `e`, and the
    three raise `TypeError`, naming it.  `n_samples`, `elapsed`, `target_met` and `trace`
    say how it was computed, as for an `Estimate`.
    """

    def __init__(self, band: _Band | None, *, bounds: tuple[float, float], confidence: float,
                 n_samples: int, elapsed: float, target_met: bool, trace: tuple[str, ...],
                 mean, components: dict | None = None, engine: str = "batched"):
        self._band = band
        self.engine = engine
        self._bounds = bounds
        self.confidence = confidence
        self.n_samples = n_samples
        self.elapsed = elapsed
        self.target_met = target_met
        self.trace = trace
        self._mean = mean
        self._components = components

    def __getitem__(self, element) -> Distribution:
        """The distribution of the probability of `element`, for a ``Probabilities[E]``
        output.  Raises `TypeError` for a real output and `KeyError` for a value that is
        not an element."""
        if self._components is None:
            raise TypeError("the output is a real number, which has no components")
        if element not in self._components:
            raise KeyError(f"{element!r} is not an element of the output's Enum")
        return self._components[element]

    def _real(self) -> _Band:
        if self._band is None:
            raise TypeError("the output is a point of a simplex; d[e] is the distribution of "
                            "the probability of the element e")
        return self._band

    def _estimate(self, value: float, low: float, high: float) -> Estimate:
        return Estimate(value, low=low, high=high, confidence=self.confidence,
                        engine=self.engine, n_samples=self.n_samples, elapsed=self.elapsed,
                        target_met=self.target_met, trace=self.trace)

    def cdf(self, t: float) -> Estimate:
        """The probability that the output is at most `t`."""
        point, low, high = self._real().at(np.array([float(t)]))
        return self._estimate(float(point[0]), float(low[0]), float(high[0]))

    def quantile(self, u: float) -> Estimate:
        """The `u`-quantile of the output, the least `t` where `cdf(t)` reaches `u`, for
        `u` in ``(0, 1)``; its interval runs from the least `t` where the band's upper end
        reaches `u` to the least `t` where its lower end does, within the output's range."""
        u = float(u)
        if not 0.0 < u < 1.0:
            raise ValueError(f"quantile: u must lie strictly between 0 and 1; got {u!r}")
        band = self._real()
        candidates = np.unique(np.concatenate(band.values))
        if band.grid is not None:
            candidates = np.unique(np.concatenate([candidates, band.grid.points]))
        point, low, high = band.at(candidates)
        lowest, highest = self._bounds

        def first(reaching: np.ndarray) -> float:
            (where,) = np.nonzero(reaching >= u)
            return float(candidates[where[0]]) if where.size else highest
        # Below every candidate the band's upper end is that at minus infinity, which may
        # reach `u` already: the quantile can then lie anywhere down to the range's end.
        _, _, below = band.at(np.array([-np.inf]))
        value = first(point)
        low_end = lowest if below[0] >= u else first(high)
        return self._estimate(value, min(low_end, value), max(first(low), value))

    def mean(self) -> Estimate:
        """The mean of the output: `pylea.syntax.expectation.expectation` of the same PP,
        with the same options."""
        self._real()
        return self._mean()



def distribution(f, *values, abs_err: float = 0.01, confidence: float | None = None,
                 max_time: float | None = None, method: str | None = None,
                 seed: int | None = None, strict: bool = False,
                 **kwargs) -> Distribution:
    """The distribution of the one continuous output of `f`, a PP, at the input values
    `values`, as the module docstring says: a `Distribution`.

    Samples are drawn until the band's half width is at most `abs_err`, in ``(0, 0.5)``,
    or `max_time` seconds have passed, which leaves `target_met` False and warns, or
    raises under `strict`, as for `pylea.syntax.prob.prob`.  `method` ``"batched"`` is the
    batched evaluation, ``"smc"`` particles (`pylea.pp.particles`), and ``"auto"`` the
    batched evaluation where it computes the PP and particles otherwise; ``"exact"``
    raises `ValueError`.
    `seed` makes the answer reproducible where no deadline stops it; keyword arguments go
    to the compilation, as for a query.

    Raises `ValueError` for a program whose output is not one continuous variable, naming
    `pylea.syntax.pmf.probability_mass_function` for a discrete one, and
    `pylea.pp.fragment.BatchedEvaluationInfeasible` for a PP the batched evaluation does
    not compute under ``"batched"``.
    """
    from pylea.pp.batched import Real as PerSample
    from pylea.syntax.continuous import _elements_of
    from pylea.syntax.method import at_values, query_target, report_missed_target, resolve
    from pylea.syntax.variable import Continuous

    query_target(f, "distribution")
    outputs = f.output_types()
    if len(outputs) != 1 or not issubclass(outputs[0], Continuous):
        raise ValueError(
            f"distribution needs a PP with one continuous output; {f.name()!r} returns "
            f"{', '.join(t.__name__ for t in outputs) or 'nothing'}.  The distribution of "
            "a discrete output is probability_mass_function.")
    if getattr(outputs[0], "parents", ()):
        raise ValueError(
            f"distribution: {f.name()!r} returns {outputs[0].__name__}, a table, whose "
            "rows have distributions of their own; return a row, t[(v_1, ..., v_k)], or "
            "a component of one.")
    abs_err = float(abs_err)
    if not 0.0 < abs_err < 0.5:
        raise ValueError(f"abs_err must lie strictly between 0 and 0.5; got {abs_err!r}")
    contract = resolve(method, None, kwargs, confidence=confidence, max_time=max_time,
                       seed=seed, strict=strict, what="distribution")
    if contract.method == "exact":
        raise ValueError("distribution of a continuous output is computed by sampling, "
                         "method='batched', 'smc' or 'auto'; got 'exact'")
    fixed = at_values(f, values, "distribution")
    output = outputs[0]
    started = time.perf_counter()
    batched = _source(fixed, contract.method)
    if batched.zero_total:
        raise ZeroDivisionError(f"distribution: {f.name()!r} has total probability 0, so the "
                                "distribution of its output is undefined")
    rng = np.random.default_rng(contract.seed)
    ledger = Certificate(contract.confidence)
    over = getattr(output, "over", None)
    elements = None if over is None else _elements_of(over)
    count = 1 if elements is None else len(elements)
    nested = batched.eta > 0
    bands: list = [_NestedBand(ledger.share(f"the band of component {k}", 1.0 / count), rng,
                               batched.eta) if nested else
                   _Band(ledger.share(f"the band of component {k}", 1.0 / count),
                         batched.equal_weights, rng) for k in range(count)]
    met = stalled = False
    while True:
        part = batched.part(rng)
        weights = np.minimum(part.table.sum(axis=0) * math.exp(
            part.log_scale - batched.log_mass_bound), 1.0)
        (y,) = part.outputs
        if nested:
            _nested_columns(bands, y, part, weights, batched, elements)
        else:
            if elements is None:
                assert isinstance(y, PerSample)
                columns = [y.value]
            else:
                columns = list(np.asarray(y).T)
            for band, column in zip(bands, columns):
                band.add(np.asarray(column, dtype=float), weights)
        met = all(band.half_width <= abs_err for band in bands)
        stalled = nested and not met and any(band.stalled for band in bands)
        if met or stalled or (contract.max_time is not None
                   and time.perf_counter() - started >= contract.max_time):
            break
    elapsed = time.perf_counter() - started
    n = sum(v.size for v in bands[0].values)
    trace = (f"{batched.label}: parts of {1 << batched.index_bits} samples, {n} "
             "samples",)
    if nested and stalled:
        trace += ("stopped: the intervals of the terms estimated by sampling limit the "
                  "width",)

    def made(band: _Band, bounds: tuple[float, float], mean) -> Distribution:
        return Distribution(band, bounds=bounds, confidence=contract.confidence,
                            n_samples=n, elapsed=elapsed, target_met=met, trace=trace,
                            mean=mean, engine=batched.engine)

    def mean_of(pp):
        return lambda: _mean(pp, contract, kwargs)

    if elements is None:
        (variable,) = fixed.output_variables()
        result = made(bands[0], getattr(variable, "range"), mean_of(fixed))
    else:
        from pylea import PP
        from pylea.syntax.continuous import Probability

        components = []
        for element in elements:
            @PP
            def component() -> Probability:
                return fixed()[element]
            components.append(made(bands[len(components)], (0.0, 1.0),
                                   mean_of(component)))
        result = Distribution(None, bounds=(0.0, 1.0), confidence=contract.confidence,
                              n_samples=n, elapsed=elapsed, target_met=met, trace=trace,
                              mean=None, components=dict(zip(elements, components)),
                              engine=batched.engine)
    report_missed_target(result, contract, "distribution", met,
                         f"a band of half width {max(b.half_width for b in bands):.3g}")
    return result


def _source(pp, method: str):
    """The parts a sampled answer about `pp`, a PP without inputs, reads: those of the
    batched evaluation (`pylea.pp.certified.prepared`) under ``"batched"``, of particles
    (`pylea.pp.particles.parts`) under ``"smc"``, and under ``"auto"`` the batched
    evaluation's where it computes the PP and particles' otherwise."""
    from pylea.pp.certified import prepared
    from pylea.pp.fragment import BatchedEvaluationInfeasible
    from pylea.pp.particles import parts

    if method == "smc":
        return parts(pp)
    if method == "batched":
        return prepared(pp)
    try:
        return prepared(pp)
    except BatchedEvaluationInfeasible:
        return parts(pp)


def _nested_columns(bands: list, y, part, weights: np.ndarray, batched, elements) -> None:
    """Nothing, having added a part's lower and upper ends of the output to `bands`, each a
    `_NestedBand`, where every sample's weight is 1 at the point and at both ends;
    `pylea.pp.fragment.BatchedEvaluationInfeasible` otherwise."""
    from pylea.pp.batched import Bounded, Real as PerSample
    from pylea.pp.fragment import BatchedEvaluationInfeasible

    totals = [weights]
    if part.bounds is not None:
        totals += [np.minimum(table.sum(axis=0) * math.exp(scale - batched.log_mass_bound),
                              1.0) for table, scale in part.bounds]
    if any(not np.all(total == 1.0) for total in totals):
        raise BatchedEvaluationInfeasible(
            "distribution: the samples' weights depend on observations or on a term "
            "estimated by sampling; the band of an output computed from such a term is "
            "computed where every weight is 1")
    if isinstance(y, Bounded):
        low, high = np.asarray(y.low, dtype=float), np.asarray(y.high, dtype=float)
    else:
        value = y.value if isinstance(y, PerSample) else np.asarray(y)
        low = high = np.asarray(value, dtype=float)
    if elements is None:
        bands[0].add(low, high, weights)
        return
    for k, band in enumerate(bands):
        band.add(low[:, k], high[:, k], weights)


def _mean(pp, contract, kwargs) -> Estimate:
    """The mean of the real output of `pp`, a PP without inputs, under `contract`: exact
    where `pylea.pp.mean` computes it, which ``"exact"`` requires, otherwise by
    `pylea.pp.certified.batched_mean`, from the parts `_source` gives."""
    from pylea.compile.lower import ExactInferenceInfeasible
    from pylea.pp.certified import batched_mean
    from pylea.pp.mean import exact_mean
    from pylea.syntax.method import report_missed_target

    started = time.perf_counter()
    if contract.method not in ("batched", "smc"):
        try:
            value = exact_mean(pp.program(), pp._describe,
                               lambda program, bits: _exact_distribution(
                                   program, bits, contract, kwargs, started))
        except TimeoutError:
            if contract.method == "exact":
                raise
            value = None
        if value is not None:
            return Estimate.from_exact(value, elapsed=time.perf_counter() - started)
        if contract.method == "exact":
            raise ExactInferenceInfeasible(
                f"expectation: the mean of the output of {pp.name()!r} is computed exactly "
                "where the output is a number plus a combination, with numbers as "
                "coefficients, of terms whose programs observe nothing, and elimination "
                "computes the PP of each term with a call of its program; this one is not")
    remaining = None if contract.max_time is None else max(
        0.0, contract.max_time - (time.perf_counter() - started))
    result = batched_mean(pp, rel_err=contract.rel_err, confidence=contract.confidence,
                          floor=contract.floor, max_time=remaining, seed=contract.seed,
                          what="expectation", source=_source(pp, contract.method))
    report_missed_target(result, contract, "expectation", result.target_met,
                         f"{float(result):.4g} in [{result.low:.4g}, {result.high:.4g}]")
    return result


def _exact_distribution(program, bits: int, contract, kwargs, started: float) -> np.ndarray:
    """The normalised distribution over the output patterns of `program`, a PP program
    with `bits` one-bit outputs, by elimination and the exact engine, within what remains
    of `contract`'s deadline."""
    from pylea import PP
    from pylea.semantics.likelihood_table import normalised_distribution
    from pylea.syntax.dpp import Bool

    pp = PP._from_program(program, (), (Bool,) * bits, "mean")
    dpp = pp.eliminated()
    if contract.max_time is None:
        array, _ = dpp.compiled(**kwargs).matrix()
    else:
        from pylea.sample.exact_lane import exact_matrix_within

        remaining = max(0.0, contract.max_time - (time.perf_counter() - started))
        array, _ = exact_matrix_within(dpp, remaining, kwargs)
    return np.asarray(normalised_distribution(array)).ravel()
