"""Terms estimated by sampling at each sample (nested terms): their intervals bracket the
exact answers, which closed forms give here."""
import numpy as np
import pytest

import pylea.pp.batched as batched
from pylea import PP, Bool, Phi, Probability, Real, distribution, flip, prob
from pylea.pp.fragment import BatchedEvaluationInfeasible


@PP
def probit(x: Probability) -> Bool:
    # True with probability 1/2 + x/2.
    return flip(Phi(Real.normal(0, 1))) | flip(x)


@PP
def threshold() -> Bool:
    return prob(probit, Probability.beta(1, 1)) <= 0.6


@PP
def spread() -> Probability:
    return prob(probit, Probability.beta(1, 1))


@pytest.fixture
def few_inner(monkeypatch):
    monkeypatch.setattr(batched, "INNER_BITS", 9)


def test_a_comparison_of_a_nested_term_is_bracketed(few_inner):
    # 1/2 + x/2 <= 0.6 for x <= 0.2.
    estimate = prob(threshold, method="batched", rel_err=0.1, seed=0, max_time=30)
    assert estimate.low <= 0.2 <= estimate.high
    assert estimate.high - estimate.low < 1.0


def test_the_distribution_of_a_nested_term_is_bracketed(few_inner):
    # 1/2 + x/2 is uniform on [1/2, 1].
    d = distribution(spread, abs_err=0.05, seed=0, max_time=30)
    for t in (0.6, 0.75, 0.9):
        estimate = d.cdf(t)
        assert estimate.low <= 2 * t - 1 <= estimate.high


def test_a_map_of_a_nested_term_is_refused_naming_the_step():
    @PP
    def mapped() -> Bool:
        t = prob(probit, Probability.beta(1, 1))
        return flip(t.map(np.sqrt, data_type=Probability))

    with pytest.raises(BatchedEvaluationInfeasible, match="reads a value computed from a term "
                                                          "estimated by sampling"):
        prob(mapped, method="batched", seed=0)


def test_a_nested_term_inside_the_program_of_a_nested_term_is_refused():
    @PP
    def inner(x: Probability) -> Bool:
        return flip(1 - prob(probit, x)) | flip(Phi(Real.normal(0, 1)))

    @PP
    def twice() -> Bool:
        return prob(inner, Probability.beta(1, 1)) <= 0.5

    with pytest.raises(BatchedEvaluationInfeasible, match="estimates terms by sampling at one "
                                                          "depth only"):
        prob(twice, method="batched", seed=0)


@pytest.mark.slow
def test_the_band_of_a_nested_term_holds_at_the_stated_rate_over_seeds(monkeypatch):
    monkeypatch.setattr(batched, "INNER_BITS", 10)
    held = 0
    for seed in range(20):
        d = distribution(spread, abs_err=0.05, seed=seed, max_time=30)
        held += all(d.cdf(t).low <= 2 * t - 1 <= d.cdf(t).high for t in (0.6, 0.75, 0.9))
    assert held >= 19
