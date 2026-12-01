"""`distribution`: the distribution of a continuous output of a PP, its band, quantiles
and mean."""
import math

import numpy as np
import pytest
from scipy import stats

from pylea import (PP, Bool, Enum, Probabilities, Probability, Real, distribution,
                   expectation, flip, observe, prob)


@PP
def both_fail(p: Probability) -> Bool:
    return flip(p) & flip(p)


@PP
def two_valves() -> Probability:
    mov_fto = Probability.beta(2.48, 7220)           # the MOV-FTO row of the 2020 data
    return prob(both_fail, mov_fto)


@PP
def parameter() -> Probability:
    return Probability.beta(2.48, 7220)


def test_the_band_holds_the_beta_distribution():
    d = distribution(parameter, abs_err=0.02, seed=0)
    truth = stats.beta(2.48, 7220)
    for t in truth.ppf(np.linspace(0.01, 0.99, 25)):
        c = d.cdf(t)
        assert c.low <= truth.cdf(t) <= c.high and c.high - c.low <= 0.04 + 1e-12


def test_a_quantile_interval_contains_the_true_quantile():
    d = distribution(two_valves, abs_err=0.02, seed=1)
    truth = stats.beta(2.48, 7220)
    for u in (0.05, 0.5, 0.95):
        q = d.quantile(u)
        assert q.low <= truth.ppf(u) ** 2 <= q.high


def test_the_mean_of_a_term_whose_program_observes_nothing_is_exact():
    m = distribution(two_valves, abs_err=0.05, seed=2).mean()
    a, b = 2.48, 7220
    assert m.engine == "exact" and math.isclose(m, a * (a + 1) / ((a + b) * (a + b + 1)),
                                                rel_tol=1e-12)


def test_the_mean_of_an_unbounded_output_raises_naming_cdf_and_quantile():
    @PP
    def lethal_dose() -> Real:                  # the LD50 of the bioassay, given beta > 0
        alpha, beta = Real.uniform(-4, 8), Real.uniform(-10, 40)
        observe(beta > 0)
        return -alpha / beta

    d = distribution(lethal_dose, abs_err=0.05, seed=3)
    with pytest.raises(ValueError, match="cdf and .quantile"):
        d.mean()


def test_distribution_of_a_discrete_output_raises_naming_probability_mass_function():
    with pytest.raises(ValueError, match="probability_mass_function"):
        distribution(both_fail, 0.5)


def test_each_component_of_a_probabilities_output_has_a_band():
    class Party(Enum):
        elements = ("con", "lab", "lib")

    @PP
    def shares() -> Probabilities[Party]:
        return Probabilities.dirichlet(Party, [2, 3, 5])

    d = distribution(shares, abs_err=0.03, seed=4)
    for e, a in zip(("con", "lab", "lib"), (2, 3, 5)):
        truth = stats.beta(a, 10 - a)
        for t in (0.1, 0.3, 0.5):
            c = d[e].cdf(t)
            assert c.low <= truth.cdf(t) <= c.high


def test_the_mean_of_another_bounded_output_is_sampled_and_holds_the_exact_value():
    @PP
    def squared() -> Real:
        theta = Probability.beta(2, 8)
        return theta * theta

    m = distribution(squared, abs_err=0.05, seed=5).mean()
    exact = 2 * 3 / (10 * 11)                                # E[theta**2]
    assert m.engine == "batched" and m.low <= exact <= m.high
    direct = expectation(squared, rel_err=0.02, seed=6)
    assert direct.low <= exact <= direct.high


def test_the_mean_of_each_component_of_a_probabilities_output():
    class Party(Enum):
        elements = ("con", "lab", "lib")

    @PP
    def shares() -> Probabilities[Party]:
        return Probabilities.dirichlet(Party, [2, 3, 5])

    d = distribution(shares, abs_err=0.05, seed=7)
    for e, a in zip(("con", "lab", "lib"), (2, 3, 5)):
        mean = d[e].mean()
        assert mean.low <= a / 10 <= mean.high
    with pytest.raises(TypeError, match=r"d\[e\] is the distribution"):
        d.mean()
    with pytest.raises(ValueError, match=r"distribution\(...\)\[e\].mean\(\) gives"):
        expectation(shares)


@pytest.mark.slow
def test_the_band_holds_the_beta_distribution_at_the_stated_rate():
    truth = stats.beta(2.48, 7220)
    ts = truth.ppf(np.linspace(0.005, 0.995, 100))
    held = 0
    for seed in range(200):
        d = distribution(parameter, abs_err=0.05, seed=seed)
        held += all(d.cdf(t).low <= truth.cdf(t) <= d.cdf(t).high for t in ts)
    assert held >= 190


@pytest.mark.slow
def test_the_band_holds_the_distribution_of_a_product_of_two_parameters():
    from scipy.integrate import quad

    @PP
    def product() -> Real:
        return Probability.beta(2, 3) * Probability.beta(3, 2)

    d = distribution(product, abs_err=0.02, seed=8)
    for t in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7):
        exact = quad(lambda x: stats.beta.cdf(min(1.0, t / x), 3, 2)
                     * stats.beta.pdf(x, 2, 3), 0, 1, limit=200)[0]
        c = d.cdf(t)
        assert c.low <= exact <= c.high


@pytest.mark.slow
def test_the_weighted_band_holds_the_bioassay_reference():
    import math

    doses, deaths = [-0.86, -0.30, -0.05, 0.73], [0, 1, 3, 5]

    def logistic(x: float) -> float:
        return 1 / (1 + math.exp(-x))

    @PP
    def lethal_dose() -> Real:
        alpha, beta = Real.uniform(-4, 8), Real.uniform(-10, 40)
        for dose, k in zip(doses, deaths):
            p = (alpha + beta * dose).map(logistic, data_type=Probability)
            for i in range(5):
                died = flip(p)
                observe(died if i < k else ~died)
        observe(beta > 0)
        return -alpha / beta

    d = distribution(lethal_dose, abs_err=0.05, seed=9)
    # integration on a grid of 4001 by 4001 points (scripts/bioassay_reference.py)
    for u, reference in ((0.025, -0.276), (0.5, -0.112), (0.975, 0.103)):
        q = d.quantile(u)
        assert q.low <= reference <= q.high


def test_the_mean_of_a_constant_output_of_a_pp_of_total_probability_zero_raises():
    @PP
    def impossible() -> Real:
        a = flip(0.5)
        observe(a & ~a)
        return Real.const(5.0)

    with pytest.raises(ZeroDivisionError):
        expectation(impossible, method="exact")
