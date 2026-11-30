"""Gauss rules against exact moments in extended precision, computed here independently
of the rules' own check."""
import itertools
import math

import mpmath as mp
import numpy as np
import pytest

from pylea.pp import gauss

INDUSTRY_BETAS = [(2.48, 7220), (50.5, 1.66e5), (0.5, 1.66e5), (1.26, 3e4), (0.5, 0.5),
                  (1.0, 1.0), (2.0, 60.0), (30.0, 2.0)]


def _rule_moment(rule: gauss.Rule, k: int, degree: int):
    """``sum_j w_j u_j**k (1 - u_j)**(degree - k)`` at 60 digits."""
    return mp.fsum(mp.exp(mp.mpf(float(w))) * mp.mpf(float(u)) ** k
                   * mp.mpf(float(c)) ** (degree - k)
                   for w, u, c in zip(rule.log_weights, rule.points, rule.complements))


def test_beta_rules_reproduce_the_bernstein_moments_of_the_industry_priors():
    with mp.workdps(60):
        for (a, b), degree in itertools.product(INDUSTRY_BETAS, (1, 2, 7, 40, 120)):
            rule = gauss.beta_rule(a, b, degree)
            assert len(rule.points) == gauss.points_for(degree)
            for k in range(degree + 1):
                exact = mp.beta(a + k, b + degree - k) / mp.beta(a, b)
                assert abs(_rule_moment(rule, k, degree) / exact - 1) < 1e-12, (a, b, k)


def test_the_uniform_prior_has_the_textbook_two_point_rule():
    rule = gauss.beta_rule(1.0, 1.0, 3)
    np.testing.assert_allclose(rule.points, [0.5 - 0.5 / math.sqrt(3),
                                             0.5 + 0.5 / math.sqrt(3)], rtol=1e-15)
    np.testing.assert_allclose(rule.weights, [0.5, 0.5], rtol=1e-15)


def test_the_one_point_rule_is_the_mean_and_its_complement():
    rule = gauss.beta_rule(2.48, 7220, 1)
    assert rule.points[0] == pytest.approx(2.48 / 7222.48, rel=1e-15)
    assert rule.complements[0] == pytest.approx(7220 / 7222.48, rel=1e-15)
    shape, rate, time = 1.26, 7.17e6, 24.0
    mean = -math.expm1(shape * math.log(rate / (rate + time)))
    assert gauss.gamma_rule(shape, rate, time, 1).points[0] == pytest.approx(mean, rel=1e-13)


def test_beta_rules_agree_with_eighty_digit_arithmetic():
    for a, b in INDUSTRY_BETAS:
        fast = gauss._beta_float64(a, b, 31)
        slow = gauss._beta_digits(a, b, 31)
        np.testing.assert_allclose(fast.points, slow.points, rtol=4e-14)
        np.testing.assert_allclose(fast.complements, slow.complements, rtol=4e-14)
        np.testing.assert_allclose(fast.log_weights, slow.log_weights, rtol=1e-12,
                                   atol=1e-12)


def test_dirichlet_sticks_give_the_moments_of_every_sequence_of_draws():
    concentrations = (2.0, 0.5, 3.0, 1.5)
    sticks = gauss.dirichlet_sticks(concentrations)
    total = sum(concentrations)
    draws = 3
    rules = [gauss.beta_rule(a, b, draws) for a, b in sticks]

    def stick_probability(element: int, v: list[float]) -> float:
        p = 1.0
        for k in range(element):
            p *= 1 - v[k]
        return p * (v[element] if element < len(v) else 1.0)

    for sequence in itertools.product(range(len(concentrations)), repeat=draws):
        by_rule = 0.0
        for js in itertools.product(*(range(len(r.points)) for r in rules)):
            v = [r.points[j] for r, j in zip(rules, js)]
            weight = math.prod(r.weights[j] for r, j in zip(rules, js))
            by_rule += weight * math.prod(stick_probability(e, v) for e in sequence)
        counts = [sequence.count(e) for e in range(len(concentrations))]
        exact = (math.prod(math.prod(c + i for i in range(n))
                           for c, n in zip(concentrations, counts))
                 / math.prod(total + i for i in range(draws)))
        assert by_rule == pytest.approx(exact, rel=1e-13), sequence


@pytest.mark.parametrize("shape, rate, time, degree", [(1.26, 7.17e6, 24.0, 20),
                                                       (0.5, 2.0, 24.0, 30),
                                                       (3.0, 1e-3, 8760.0, 9)])
def test_gamma_rules_reproduce_the_moments_of_the_failure_probability(shape, rate, time,
                                                                       degree):
    rule = gauss.gamma_rule(shape, rate, time, degree)
    with mp.workdps(400):
        laplace = [(1 + j * mp.mpf(time) / mp.mpf(rate)) ** (-mp.mpf(shape))
                   for j in range(degree + 1)]
        for k in range(degree + 1):
            exact = mp.fsum((-1) ** i * math.comb(k, i) * laplace[i + degree - k]
                            for i in range(k + 1))
            assert abs(_rule_moment(rule, k, degree) / exact - 1) < 1e-12, k


def test_a_rule_failing_its_check_is_recomputed_or_raises(monkeypatch):
    broken = gauss.Rule(np.array([0.5]), np.array([0.5]), np.array([0.0]))
    monkeypatch.setattr(gauss, "_beta_float64", lambda a, b, n: broken)
    gauss.beta_rule.cache_clear()
    rule = gauss.beta_rule(2.0, 3.0, 4)                 # from 80-digit arithmetic
    assert len(rule.points) == 3
    monkeypatch.setattr(gauss, "_beta_digits", lambda a, b, n: broken)
    gauss.beta_rule.cache_clear()
    with pytest.raises(gauss.RuleNotCertified, match="Beta"):
        gauss.beta_rule(2.0, 3.0, 4)
    gauss.beta_rule.cache_clear()
