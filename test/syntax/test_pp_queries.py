"""Queries of PPs: `prob`, `probability_mass_function`, `expectation` and `importance`,
through the DPP of the same semantics where elimination applies, and by the batched
evaluation otherwise."""
import math
from typing import NamedTuple

import pytest
from scipy import stats

from pylea import (DPP, PP, Bool, Enum, ExactInferenceInfeasible, Phi, Probabilities,
                   Probability, Rate, Real, UInt, at_least, count, exp, expectation, flip,
                   importance, observe, prob, probability_mass_function)
from pylea.pp.fragment import BatchedEvaluationInfeasible
from pylea.sample.estimate import TargetNotMet, TargetNotMetError


class Party(Enum):
    elements = ("con", "lab", "lib")


@PP
def two_of_three() -> Bool:
    theta = Probability.beta(2, 98)
    return at_least(2, [flip(theta) for _ in range(3)])


def test_prob_of_a_pp_equals_prob_of_its_eliminated_dpp():
    assert float(prob(two_of_three)) == float(prob(two_of_three.eliminated()))
    assert float(prob(two_of_three, method="exact")) == pytest.approx(0.0017355853232382,
                                                                       rel=1e-13)


def test_a_shared_parameter_raises_the_probability_above_the_plug_in_value():
    @PP
    def plug_in() -> Bool:
        return at_least(2, [flip(0.02) for _ in range(3)])

    assert float(prob(plug_in)) == pytest.approx(0.001184, rel=1e-12)
    assert float(prob(two_of_three)) > 1.46 * float(prob(plug_in))


def test_prob_at_parameter_values_equals_the_dpp_with_those_numbers():
    class Data(NamedTuple):
        fails_to_start: Probability
        fails_to_run: Rate

    @PP
    def pump(data: Data, power: Bool) -> Bool:
        return flip(data.fails_to_start) | flip(1 - exp(-24 * data.fails_to_run)) | power

    values = Data._make((0.01, 1e-3))
    expected = 1 - 0.99 * math.exp(-0.024)
    assert float(prob(pump, values, False)) == pytest.approx(expected, rel=1e-13)
    assert float(prob(pump, values, True)) == 1.0
    with pytest.raises(ValueError, match=r"argument 1 \(data.fails_to_start\) must be a "
                                         r"Probability, within \[0.0, 1.0\]; got 1.5"):
        prob(pump, Data._make((1.5, 1e-3)), False)


def test_probability_mass_function_and_expectation_of_a_pp():
    class Count(UInt):
        width = 2

    @PP
    def vote() -> Party:
        w = Probabilities.dirichlet(Party, [2.0, 1.0, 1.0])
        observe(Party.random(w) == "con")
        return Party.random(w)

    pmf = probability_mass_function(vote)
    assert pmf["con"] == pytest.approx(3 / 5, rel=1e-13)
    assert pmf["lab"] == pytest.approx(1 / 5, rel=1e-13)

    @PP
    def failures() -> Count:
        theta = Probability.beta(1, 3)
        return count([flip(theta) for _ in range(3)], data_type=Count)

    assert float(expectation(failures)) == pytest.approx(3 * 0.25, rel=1e-13)


def test_a_coin_flip_outside_the_rules_raises_under_exact_and_is_sampled_otherwise():
    @PP
    def through_exp() -> Bool:
        return flip(exp(-Probability.beta(2, 3)))

    with pytest.raises(ExactInferenceInfeasible, match="exp of a parameter"):
        prob(through_exp, method="exact")
    from scipy.special import hyp1f1

    exact = hyp1f1(2, 5, -1)                              # E[exp(-p)] = 1F1(2; 5; -1)
    for method, engine in (("auto", "batched"), ("smc", "smc")):
        p = prob(through_exp, method=method, rel_err=0.02, seed=0)
        assert p.engine == engine and p.low <= exact <= p.high


@pytest.mark.slow
def test_sampled_prob_of_a_pp_contains_the_exact_value():
    exact = float(prob(two_of_three, method="exact"))
    misses = 0
    for seed in range(20):
        p = prob(two_of_three, method="smc", rel_err=0.1, seed=seed)
        misses += not p.low <= exact <= p.high
    assert misses <= 3


def test_importance_of_a_pp_equals_separate_do_queries():
    @PP
    def cooling_fails() -> Bool:
        q = Probability.beta(2, 198)            # shared by both pumps' motors
        power = flip(0.001)
        pump_a = flip(q) | power
        pump_b = flip(q) | power
        sensors = [flip(0.02) for _ in range(3)]
        return (pump_a & pump_b) | (sensors[0] & sensors[1])

    table = importance(cooling_fails)
    assert list(table) == ["power", "pump_a", "pump_b", "sensors[0]", "sensors[1]",
                           "sensors[2]"]
    for name in table:
        k1 = float(prob(cooling_fails.do({name: True})))
        k0 = float(prob(cooling_fails.do({name: False})))
        assert table[name].if_true == pytest.approx(k1, rel=1e-12)
        assert table[name].if_false == pytest.approx(k0, rel=1e-12)
    sampled = importance(cooling_fails, "pump_a", method="smc", rel_err=0.2, seed=0)
    assert sampled["pump_a"].if_true.low <= table["pump_a"].if_true <= \
        sampled["pump_a"].if_true.high


def test_a_probabilities_input_takes_a_point_of_the_simplex():
    @PP
    def takes(w: Probabilities[Party]) -> Party:
        return Party.random(w)

    pmf = probability_mass_function(takes, [0.2, 0.3, 0.5])
    assert [pmf[e] for e in ("con", "lab", "lib")] == pytest.approx([0.2, 0.3, 0.5])
    pmf = probability_mass_function(takes, {"lab": 1.0})
    assert pmf["lab"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="sum to 1"):
        probability_mass_function(takes, [0.5, 0.5, 0.5])


def test_an_opened_variable_keeps_its_range():
    @PP
    def narrow() -> Bool:
        p = Probability.beta(2, 3)
        r = 0.5 * p
        return flip(2 * r)

    opened = narrow.make_input("r")
    assert float(prob(opened, 0.25)) == pytest.approx(0.5)
    with pytest.raises(ValueError, match=r"must lie within \[0.0, 0.5\], the range of the "
                                         r"input; got \[0.9, 0.9\]"):
        prob(opened, 0.9)


def test_equality_of_a_continuous_variable_raises_inside_a_definition():
    with pytest.raises(TypeError, match="== and != do not apply to a continuous variable"):
        @PP
        def compared() -> Bool:
            p = Probability.beta(2, 3)
            return flip(0.9) if p == 0.5 else flip(0.1)


def test_exp_beyond_the_float_range_has_an_infinite_range():
    @PP
    def large() -> Bool:
        lam = Rate.gamma(1, 1)
        big = exp(lam + 710.0)
        assert big.range == (math.inf, math.inf) or big.range[1] == math.inf
        return flip(0.5)

    assert float(prob(large)) == 0.5


# -- engine 2: the batched evaluation --------------------------------------------------------

@PP
def coin(p: Probability) -> Bool:
    return flip(p)


@PP
def compared() -> Bool:
    theta = Probability.beta(2, 8)
    return theta <= 0.3


@PP
def covered() -> Bool:
    theta = Probability.beta(2, 98)
    return at_least(2, [flip(theta) for _ in range(3)])


def test_auto_answers_by_elimination_where_it_applies_and_by_engine_two_otherwise():
    assert prob(covered).engine == "exact"
    p = prob(compared, rel_err=0.05, seed=0)
    assert p.engine == "batched" and p.target_met
    assert p.low <= stats.beta(2, 8).cdf(0.3) <= p.high


def test_observations_outside_a_term_condition_its_arguments():
    @PP
    def absorbed() -> Bool:
        theta = Probability.beta(2, 8)
        observe(flip(theta))                     # rule 2: Beta(3, 8)
        return prob(coin, theta) <= 0.3

    @PP
    def weighed() -> Bool:
        theta = Probability.beta(2, 8)
        observe(flip(theta) & flip(theta))       # no single coin flip: a weight
        return prob(coin, theta) <= 0.3

    for f, posterior in ((absorbed, stats.beta(3, 8)), (weighed, stats.beta(4, 8))):
        p = prob(f, method="batched", rel_err=0.05, seed=1)
        assert p.low <= posterior.cdf(0.3) <= p.high


def test_expectation_and_probability_mass_function_of_a_pp_by_engine_two():
    class Band(Enum):
        elements = (0, 1, 2)

    @PP
    def banded() -> Band:
        theta = Probability.beta(2, 8)
        return theta.map(lambda t: 0 if t < 0.1 else 1 if t < 0.3 else 2, data_type=Band)

    cdf = stats.beta(2, 8).cdf
    exact = [cdf(0.1), cdf(0.3) - cdf(0.1), 1 - cdf(0.3)]
    pmf = probability_mass_function(banded, method="batched", rel_err=0.1, seed=2)
    for k, e in enumerate((0, 1, 2)):
        assert pmf[e].engine == "batched" and pmf[e].low <= exact[k] <= pmf[e].high
    mean = expectation(banded, method="batched", rel_err=0.05, seed=3)
    assert mean.engine == "batched" and mean.low <= exact[1] + 2 * exact[2] <= mean.high


def test_exact_on_a_pp_elimination_refuses_raises_naming_the_parameter_and_smc_samples_it():
    with pytest.raises(ExactInferenceInfeasible,
                       match=r"reads Probability.beta\(2, 8\) at step 1 of 'compared' "
                             r"through a comparison"):
        prob(compared, method="exact")
    p = prob(compared, method="smc", rel_err=0.02, seed=0)
    assert p.engine == "smc" and p.low <= stats.beta(2, 8).cdf(0.3) <= p.high


def test_a_pp_outside_the_fragment_raises_naming_the_step():
    @PP
    def probit(x: Probability) -> Bool:
        return flip(Phi(Real.normal(0, 1))) | flip(x)

    @PP
    def computed() -> Bool:
        t = prob(probit, Probability.beta(1, 1))
        return flip(t.map(lambda v: v * v, data_type=Probability))

    with pytest.raises(BatchedEvaluationInfeasible, match="reads a value computed from a term "
                                                          "estimated by sampling"):
        prob(computed)


def test_a_missed_target_of_engine_two_warns_and_strict_raises():
    with pytest.warns(TargetNotMet):
        p = prob(compared, rel_err=1e-4, max_time=0.2, seed=4)
    assert not p.target_met and p.low <= stats.beta(2, 8).cdf(0.3) <= p.high
    with pytest.raises(TargetNotMetError):
        prob(compared, rel_err=1e-4, max_time=0.2, seed=4, strict=True)


def test_method_batched_on_a_dpp_raises():
    @DPP
    def plain() -> Bool:
        return flip(0.5)

    with pytest.raises(ValueError, match="method='batched' samples the parameters of a PP"):
        prob(plain, method="batched")


def test_a_seeded_query_of_engine_two_is_reproducible():
    first = prob(compared, rel_err=0.05, seed=5)
    second = prob(compared, rel_err=0.05, seed=5)
    assert float(first) == float(second) and first.low == second.low


@pytest.mark.slow
def test_engine_two_intervals_contain_the_exact_value_at_the_stated_rate():
    exact = stats.beta(2, 8).cdf(0.3)
    held = sum(prob(compared, rel_err=0.05, seed=seed).low <= exact
               <= prob(compared, rel_err=0.05, seed=seed).high for seed in range(40))
    assert held >= 38


# -- found by the review of phase 3 -----------------------------------------------------------

def test_a_term_that_weighs_its_run_is_refused_by_elimination_and_kept_by_engine_two():
    @PP
    def below_half(x: Probability) -> Bool:
        observe(x <= 0.5)
        return flip(0.5)

    @PP
    def unused() -> Bool:
        t = Probability.beta(1, 1)
        prob(below_half, t)                 # weight 0 where t > 0.5; nothing reads it
        return flip(t)

    with pytest.raises(ExactInferenceInfeasible, match="whose program observes something"):
        prob(unused, method="exact")
    p = prob(unused, rel_err=0.02, seed=0)                     # E[t | t <= 0.5] = 1/4
    assert p.engine == "batched" and p.low <= 0.25 <= p.high


def test_observations_weighing_a_sample_above_one_keep_their_weights():
    from pylea import Real

    @PP
    def soft() -> Bool:
        z = Real.normal(0, 1)
        observe(z <= 0, if_true=5.0, if_false=2.0)
        return z <= 0

    p = prob(soft, rel_err=0.02, seed=0)                       # 5 / 7
    assert p.low <= 5 / 7 <= p.high


def test_a_pp_known_to_have_total_probability_zero_raises():
    from pylea import Real

    @PP
    def zero_program(x: Probability) -> Bool:
        observe(x <= 0.5)
        return flip(0.5)

    @PP
    def zero_total() -> Bool:
        prob(zero_program, 0.7)             # a program of total probability 0
        return Real.normal(0, 1) <= 0

    with pytest.raises(ZeroDivisionError, match="has total probability 0"):
        prob(zero_total)
