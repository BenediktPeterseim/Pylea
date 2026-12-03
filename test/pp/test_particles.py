"""Particles (`pylea.pp.particles`): each certified interval holds the value the PP has, the
exact one where elimination computes it and a closed form otherwise, for every kind of step;
coin flips of a probability per particle are exact; observed steps weigh particles."""
import math
from typing import NamedTuple

import numpy as np
import pytest
from scipy.stats import beta, norm

from pylea import (DPP, PP, Bool, Enum, Phi, Probabilities, Probability, Rate, Real,
                   distribution, exp, expectation, flip, log, maximum, minimum, observe,
                   prob, probability_mass_function)
from pylea.pp.particles import (Observed, ParticleProgram, _below, _bernoulli,
                                certified_scalar, unfolded)
from pylea.sample.run import Deadline, run_iid, run_sweeps
from pylea.syntax.integer import UInt


class Party(Enum):
    elements = ("con", "lab", "lib")


class Tri(Enum):
    elements = ("a", "b", "c")


class Twelve(UInt):
    width = 12


def _particles(pp, values, rel_err: float = 0.02, seed: int = 0):
    return certified_scalar(pp, np.asarray(values, dtype=float), rel_err=rel_err,
                            confidence=0.999, floor=None, max_time=None, seed=seed,
                            what="test")


def _holds(pp, values, exact: float, rel_err: float = 0.02, rule_two: bool = True,
           exact_calls: bool = True) -> None:
    if rule_two and exact_calls:
        estimate = _particles(pp, values, rel_err)
        low, high, met = estimate.low, estimate.high, estimate.target_met
    else:
        program = ParticleProgram(pp.program(), pp._describe, rule_two=rule_two,
                                  exact_calls=exact_calls)
        outcome = run_iid(program, np.asarray(values, dtype=float), rel_err=rel_err,
                          confidence=0.999, batch=1 << 16,
                          seed_sequence=np.random.SeedSequence(0), deadline=Deadline.after(60))
        low, high, met = outcome.low, outcome.high, outcome.target_met
    assert met
    assert low <= exact <= high, (low, exact, high)


@PP
def shared() -> Bool:
    theta = Probability.beta(2, 8)
    first, second, third = flip(theta), flip(theta), flip(theta)
    observe(first | second)
    return third


@PP
def survives() -> Bool:
    lam = Rate.gamma(2, 3)
    fails = flip(1 - exp(-lam))
    observe(~flip(1 - exp(-2 * lam)))
    return fails


@PP
def voted() -> Party:
    w = Probabilities.dirichlet(Party, [2.0, 1.0, 1.5])
    observe(Party.random(w) == "lab")
    observe(Party.random(w) == "lib")
    return Party.random(w)


@PP
def from_table() -> Bool:
    table = Bool.cpt_prior([Tri], [2, 3])
    first = Bool.cpt(table)(Tri.random({"a": 0.2, "b": 0.5, "c": 0.3}))
    observe(first)
    return Bool.cpt(table)(Tri.random({"a": 0.2, "b": 0.5, "c": 0.3}))


@DPP
def wide_or(a: Bool, b: Bool, c: Bool, d: Bool, e: Bool, f: Bool, g: Bool, h: Bool,
            i: Bool, j: Bool, k: Bool, l: Bool, m: Bool) -> Bool:
    return a | b | c | d | e | f | g | h | i | j | k | l | m


@DPP
def noisy(x: Bool) -> Bool:
    y = flip(0.3)
    observe(x | y)
    return x & flip(0.6)


@PP
def calls_dpps() -> Bool:
    theta = Probability.beta(1, 3)
    xs = [flip(theta) for _ in range(13)]
    return noisy(wide_or(*xs))


class Tables(NamedTuple):
    chance: Probability
    colours: Probabilities[Party, Tri]


@PP
def answer(kind: Tri, t: Tables) -> tuple[Bool, Party]:
    lucky = flip(t.chance)
    drawn = Party.cpt(t.colours)(kind)
    colour = lucky.match({True: drawn, False: Party.const("con")})
    return lucky, colour


_RECORDS = [{"kind": "a", "lucky": True, "colour": "lab"},
            {"kind": "b", "lucky": None, "colour": "lib"},
            {"kind": "a", "lucky": False, "colour": None}]


@PP
def after_records() -> Party:
    t = Tables(Probability.beta(2, 3), Party.cpt_prior([Tri], [1, 2, 1]))
    answer.given(_RECORDS)(t)
    return answer("a", t)[1]


@pytest.mark.parametrize("rule_two", [True, False])
@pytest.mark.parametrize("pp, values, element, rel_err", [
    (shared, [0, 1], None, 0.02), (survives, [0, 1], None, 0.02),
    (from_table, [0, 1], None, 0.02), (calls_dpps, [0, 1], None, 0.02),
    (voted, [0, 1, 0, 0], "lab", 0.02), (after_records, [0, 1, 0, 0], "lab", 0.05)])
def test_particles_hold_the_exact_value_of_a_pp_elimination_computes(pp, values, element,
                                                                    rel_err, rule_two):
    if element is None:
        exact = float(prob(pp, method="exact"))
    else:
        exact = probability_mass_function(pp, method="exact")[element]
    _holds(pp, values, exact, rel_err, rule_two)


@PP
def wide() -> Bool:
    n = Twelve.uniform_bits()
    u = Probability.beta(1, 1)
    return flip(u.map(lambda x, k: x * k / 4095, n, data_type=Probability))


def test_a_selection_beyond_the_bits_the_rewrite_spells_out_is_computed_by_particles():
    _holds(wide, [0, 1], 0.25)


@PP
def posterior_below_half() -> Bool:
    theta = Probability.beta(2, 8)
    observe(flip(theta))
    return theta <= 0.5


@PP
def mapped_into_bool() -> Bool:
    theta = Probability.beta(2, 8)
    return theta.map(lambda x: x > 0.3, data_type=Bool)


@PP
def mixture() -> Bool:
    s = flip(0.3)
    return flip(s.match({True: Probability.beta(2, 1), False: Probability.beta(1, 2)}))


@PP
def normal_tail() -> Bool:
    z = Real.normal(0, 1)
    return (z > 1.0) | ~flip(Phi(z))


@PP
def coin_pair(p: Probability) -> Bool:
    return flip(p) | flip(p)


@PP
def term_at_a_constant() -> Bool:
    q = prob(coin_pair, 0.3)
    return flip(q) & (q > 0.5)


@PP
def assorted() -> Bool:
    u = Real.uniform(0, 2)
    ratio = log(Rate.lognormal(1e-3, 3.0) / 1e-3)
    w = Probabilities.dirichlet(Party, [1.0, 1.0, 1.0])
    return (maximum(u, 1.5) > 1.5) & flip(w["lab"]) & (minimum(ratio, 1.0) > 0.0)


@pytest.mark.parametrize("pp, exact", [
    (posterior_below_half, float(beta.cdf(0.5, 3, 8))),
    (mapped_into_bool, float(beta.sf(0.3, 2, 8))),
    (mixture, 0.3 * 2 / 3 + 0.7 / 3),
    (term_at_a_constant, 0.51),
    (assorted, 0.25 / 3 * 0.5)])
def test_particles_hold_the_value_of_each_kind_of_step(pp, exact):
    _holds(pp, [0, 1], exact)


def test_comparisons_and_phi_of_a_normal_draw_hold_their_value():
    # P(z > 1 or not flip(Phi(z))) = P(z > 1) + E[(1 - Phi(z)) 1{z <= 1}].
    zs = np.linspace(-12, 1, 200_001)
    inner = float(np.trapezoid((1 - norm.cdf(zs)) * norm.pdf(zs), zs))
    _holds(normal_tail, [0, 1], float(norm.sf(1.0)) + inner)


def test_particles_with_resampling_hold_the_exact_value():
    program = ParticleProgram(shared.program(), shared._describe)
    outcome = run_sweeps(program, np.array([0.0, 1.0]), rel_err=0.02, confidence=0.999,
                         n_particles=64, seed_sequence=np.random.SeedSequence(3))
    exact = float(prob(shared, method="exact"))
    assert outcome.target_met and outcome.low <= exact <= outcome.high


def test_an_observed_coin_flip_weighs_the_particles_and_draws_nothing():
    flat = unfolded(posterior_below_half.program(), posterior_below_half._describe,
                    rule_two=False)
    assert flat.named() == ["Draw", "Observed", "Constant", "Compare"]
    (observed,) = [o.callee for o in flat.operations if isinstance(o.callee, Observed)]
    assert observed.pattern == 1


@PP
def two_calls() -> Bool:
    first = flip(Probability.beta(2, 8))
    second = flip(Probability.beta(2, 8))
    return first & second


def test_each_call_of_a_pp_draws_its_own_parameter():
    named = unfolded(two_calls.program(), two_calls._describe).named()
    assert named.count("Updated") == 2
    _holds(two_calls, [0, 1], 0.04)


def test_a_coin_flip_of_a_prob_term_whose_program_observes_nothing_is_a_call_of_it():
    @PP
    def flipped() -> Bool:
        return flip(prob(coin_pair, Probability.beta(2, 8)))
    assert "Term" not in unfolded(flipped.program(), flipped._describe).named()
    # P = E[1 - (1 - theta)**2] = 2 E[theta] - E[theta**2] for theta ~ Beta(2, 8).
    _holds(flipped, [0, 1], 2 * 0.2 - 2 * 3 / (10 * 11))


class _Fixed:
    """A generator whose integers are given in turn."""

    def __init__(self, *draws: list[int]) -> None:
        self.draws = list(draws)

    def integers(self, low, high, size, dtype):
        return np.array(self.draws.pop(0), dtype=dtype)


def test_a_coin_flip_at_the_boundary_of_its_integers_draws_again_against_the_rest():
    q = np.array([5.5, 5.5, 5.0, 5.0]) / 2.0**53
    rng = _Fixed([5, 5, 5, 4], [2**52 - 1, 2**52])
    # The first two meet floor(q 2**53) = 5 and draw against the rest 0.5; the third meets
    # it with no rest, so is false; the fourth lies below it.
    assert _below(rng, q).tolist() == [True, False, False, True]  # type: ignore[arg-type]


def test_a_coin_flip_near_1_draws_its_rare_outcome_from_the_complement():
    p, complement = np.array([1.0]), np.array([2.0**-60])
    rng = _Fixed([0], [0])
    assert _bernoulli(rng, p, complement).tolist() == [0]  # type: ignore[arg-type]
    assert _bernoulli(_Fixed([0]), p, None).tolist() == [1]  # type: ignore[arg-type]


def test_a_main_body_with_inputs_is_refused():
    with pytest.raises(ValueError, match="without inputs"):
        unfolded(coin_pair.program(), coin_pair._describe)


def test_a_draw_below_the_smallest_float_raises_naming_it():
    @PP
    def tiny() -> Bool:
        return flip(Probability.beta(0.001, 1))
    program = ParticleProgram(tiny.program(), tiny._describe)
    with pytest.raises(ValueError, match="Probability.beta.*range of float64"):
        program.run(4096, np.random.default_rng(0))


def test_smc_and_auto_answer_a_pp_only_particles_compute_through_prob():
    for method in ("smc", "auto"):
        p = prob(wide, method=method, rel_err=0.02, seed=0)
        assert p.engine == "smc" and p.low <= 0.25 <= p.high
    assert "particles chosen" in prob(wide, rel_err=0.02, seed=0).trace


def test_auto_takes_the_batched_evaluation_where_it_is_predicted_fast():
    p = prob(posterior_below_half, rel_err=0.02, seed=0)
    assert p.engine == "batched" and p.low <= float(beta.cdf(0.5, 3, 8)) <= p.high


def test_rule_two_absorbs_the_titanic_records_under_a_choice_between_structures():
    from test.pp.test_choices import RECORDS, Parents, _closed_form, _tables, survival

    @PP
    def predictive() -> Bool:
        s = Parents.uniform()
        t = _tables()
        RECORDS(s, t)
        return survival("3rd", "Female", "Adult", s, t)

    flat = unfolded(predictive.program(), predictive._describe)
    assert flat.rule_two and flat.named()[0] == "JointChoices" and "OBSERVE" not in flat.named()
    posterior, under = _closed_form()
    _holds(predictive, [0, 1], float(np.dot(posterior, under)))


@PP
def chosen_coin(chooser: Bool, first: Probability, second: Probability) -> Bool:
    heads = chooser.match({True: flip(first), False: flip(second)})
    return heads


def test_rule_two_holds_updates_that_depend_on_a_choosing_variable():
    @PP
    def twice() -> Bool:
        chooser = flip(0.3)
        first, second = Probability.beta(2, 3), Probability.beta(1, 1)
        chosen_coin.given({"heads": [True, True, False, True, True]})(chooser, first, second)
        return flip(first) & flip(first)

    _holds(twice, [0, 1], float(prob(twice, method="exact")))


@PP
def coin_of(theta: Probability) -> Bool:
    heads = flip(theta)
    return heads


def test_rule_two_holds_observations_a_caller_makes_of_its_calls():
    @PP
    def observed_calls() -> Bool:
        theta = Probability.beta(2, 3)
        observe(coin_of(theta))
        observe(~coin_of(theta))
        return coin_of(theta) & (theta > 0.5)

    flat = unfolded(observed_calls.program(), observed_calls._describe)
    assert flat.rule_two and "OBSERVE" not in flat.named()
    # theta ~ Beta(3, 4): P(heads and theta > 0.5) = E[theta 1{theta > 0.5}].
    exact = 3 / 7 * float(beta.sf(0.5, 4, 4))
    for rule_two in (True, False):
        _holds(observed_calls, [0, 1], exact, rule_two=rule_two)


def test_a_pp_the_analysis_refuses_runs_as_written():
    @PP
    def many() -> Bool:
        a, b = Probability.beta(1, 1), Probability.beta(1, 1)
        for _ in range(21):
            c = flip(0.5)
            observe(c.match({True: flip(a), False: flip(b)}))
        return flip(a)

    assert not unfolded(many.program(), many._describe).rule_two


@PP
def top_event(a: Probability, b: Probability) -> Bool:
    top = (flip(a) & flip(b)) | flip(a)
    return top


@PP
def incomplete_records() -> Bool:
    a, b = Probability.beta(2, 8), Probability.beta(3, 7)
    for outcome in (True, False, False, True):
        top = top_event(a, b)
        observe(top if outcome else ~top)
    return flip(b)


def test_a_call_observed_only_through_its_output_is_computed_exactly_at_each_particle():
    assert unfolded(incomplete_records.program(),
                    incomplete_records._describe).named().count("CallAt") == 4
    exact = float(prob(incomplete_records, method="exact"))
    _holds(incomplete_records, [0, 1], exact)
    _holds(incomplete_records, [0, 1], exact, rel_err=0.05, exact_calls=False)


@PP
def pair_of(p: Probability) -> Bool:
    return flip(p) | flip(p)


@PP
def branch(b: Bool, p: Probability) -> Bool:
    out = b.match({True: flip(p), False: flip(1 - p)})
    return out


@PP
def either_observed(p: Probability) -> Bool:
    a, c = flip(p), flip(p)
    observe(a | c)
    return a


@PP
def term_compared() -> Bool:
    theta = Probability.beta(2, 8)
    return prob(pair_of, theta) > 0.5


@PP
def term_of_a_bit() -> Bool:
    b = flip(0.3)
    return prob(branch, b, Probability.beta(2, 8)) > 0.5


@PP
def term_observing() -> Bool:
    # P(a | a or c) = 1 / (2 - p), above 0.6 where p > 1/3.
    return prob(either_observed, Probability.beta(2, 8)) > 0.6


@pytest.mark.parametrize("rule_two", [True, False])
@pytest.mark.parametrize("pp, exact", [
    (term_compared, float(beta.sf(1 - 0.5 ** 0.5, 2, 8))),
    (term_of_a_bit, 0.3 * float(beta.sf(0.5, 2, 8)) + 0.7 * float(beta.cdf(0.5, 2, 8))),
    (term_observing, float(beta.sf(1 / 3, 2, 8)))])
def test_a_term_is_computed_exactly_at_each_particle(pp, exact, rule_two):
    assert "TermAt" in unfolded(pp.program(), pp._describe, rule_two).named()
    _holds(pp, [0, 1], exact, rule_two=rule_two)


@PP
def wide_value() -> Probability:
    n = Twelve.uniform_bits()
    u = Probability.beta(1, 1)
    return u.map(lambda x, k: x * k / 4095, n, data_type=Probability)


def test_the_distribution_and_mean_of_an_output_only_particles_compute():
    # P(U K / 4095 <= t) is the mean over K of min(1, 4095 t / K), 1 at K = 0.
    k = np.arange(1, 4096)
    exact = (1 + np.minimum(1.0, 4095 * 0.25 / k).sum()) / 4096
    d = distribution(wide_value, abs_err=0.01, seed=0)
    estimate = d.cdf(0.25)
    assert d.engine == "smc" and estimate.low <= exact <= estimate.high
    mean = expectation(wide_value, rel_err=0.02, seed=0)
    assert mean.engine == "smc" and mean.low <= 0.25 <= mean.high


@PP
def posterior_theta() -> Probability:
    theta = Probability.beta(2, 8)
    observe(flip(theta))
    return theta


def test_smc_gives_the_distribution_of_a_pp_the_batched_evaluation_computes_too():
    d = distribution(posterior_theta, abs_err=0.01, seed=0, method="smc")
    estimate = d.cdf(0.3)
    assert d.engine == "smc" and estimate.low <= float(beta.cdf(0.3, 3, 8)) <= estimate.high


def test_a_term_estimated_by_sampling_is_bracketed_by_particles(monkeypatch):
    import pylea.pp.batched as batched
    from test.pp.test_nested import spread, threshold

    monkeypatch.setattr(batched, "INNER_BITS", 9)
    assert "TermNested" in unfolded(threshold.program(), threshold._describe).named()
    # 1/2 + x/2 <= 0.6 for x <= 0.2, and 1/2 + x/2 is uniform on [1/2, 1].
    with pytest.warns(UserWarning):
        estimate = prob(threshold, method="smc", rel_err=0.1, seed=0, max_time=30)
    assert estimate.engine == "smc" and estimate.low <= 0.2 <= estimate.high < 1.0
    with pytest.warns(UserWarning):
        d = distribution(spread, method="smc", abs_err=0.05, seed=0, max_time=30)
    for t in (0.6, 0.75, 0.9):
        assert d.cdf(t).low <= 2 * t - 1 <= d.cdf(t).high


def test_particles_refuse_a_map_of_a_term_estimated_by_sampling_naming_the_step():
    from test.pp.test_nested import probit

    @PP
    def mapped() -> Bool:
        t = prob(probit, Probability.beta(1, 1))
        return flip(t.map(np.sqrt, data_type=Probability))

    with pytest.raises(ValueError, match="nothing bounds a map of such a value"):
        prob(mapped, method="smc", seed=0)


@pytest.mark.slow
def test_intervals_of_particles_hold_at_the_stated_rate_over_seeds():
    exact = float(prob(incomplete_records, method="exact"))
    for pp, value in ((incomplete_records, exact), (wide, 0.25)):
        held = 0
        for seed in range(20):
            estimate = certified_scalar(pp, np.array([0.0, 1.0]), rel_err=0.05,
                                        confidence=0.95, floor=None, max_time=None,
                                        seed=seed, what="coverage")
            held += estimate.low <= value <= estimate.high
        assert held >= 19, (pp.name(), held)


@PP
def probit_observed(x: Probability) -> Bool:
    z = Real.normal(0, 1)
    a, b = flip(Phi(z)), flip(x)
    observe(a | b)
    return b                    # prob(probit_observed, x) = 2 x / (1 + x)


def test_particles_bracket_the_mean_of_an_output_with_each_end_s_own_weights():
    @PP
    def weighed_term() -> Probability:
        x = Probability.beta(1, 1)
        t = prob(probit_observed, x)
        observe(flip(x * x))
        return t

    # E[x**2 2 x / (1 + x)] / E[x**2], x uniform.
    exact = 6 * (5 / 6 - math.log(2))
    with pytest.warns(UserWarning):
        mean = expectation(weighed_term, method="smc", rel_err=0.1, seed=0, max_time=30)
    assert mean.low <= exact <= mean.high


@PP
def selects_its_input(p: Probability) -> Bool:
    s = flip(0.5)
    x = flip(s.match({True: p, False: 1 - p}))
    observe(x)
    return s                    # true with probability p


def test_particles_compute_a_term_whose_program_has_a_selection():
    @PP
    def compared() -> Bool:
        return prob(selects_its_input, Probability.beta(2, 5)) > 0.4

    p = prob(compared, method="smc", rel_err=0.05, seed=0)
    assert p.low <= float(beta.sf(0.4, 2, 5)) <= p.high
