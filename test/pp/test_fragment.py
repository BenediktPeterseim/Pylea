"""The parameter fragment: which PPs the batched evaluation computes, and which of their
parameters it samples."""
import pytest

from pylea import (PP, Bool, Phi, Probability, Rate, Real, exp, flip, observe, prob)
from pylea.pp.fragment import BatchedEvaluationInfeasible, analysis


def sampled(f: PP) -> dict[str, bool]:
    """Each parameter of `f`, by where it is drawn, and whether it is sampled."""
    eliminator, _, _, _ = analysis(f.program(), f._describe)
    return {p.where: p.sampled for p in eliminator.params if p.kind != "argument"}


@PP
def coin(p: Probability) -> Bool:
    return flip(p)


@PP
def one_of(x: Bool) -> Bool:
    return x | flip(0.1)


def test_a_term_of_a_coin_flip_of_a_parameter_is_a_selection_among_terms_at_constants():
    # The term is 0.1 where the coin flip is false and 1 where it is true, each a number.
    @PP
    def computed() -> Bool:
        return flip(prob(one_of, flip(Probability.beta(1, 1))))

    assert prob(computed, method="exact") == pytest.approx(0.5 * 0.1 + 0.5, rel=1e-14)


def test_a_term_reading_a_variable_drawn_with_numbers_is_computed_per_sample():
    # The coin flip of 0.3 is drawn per sample, before the parameters; the term is 1 where
    # it is true and 0.1 where it is false.
    @PP
    def computed() -> Bool:
        return flip(prob(one_of, flip(0.3)))

    estimate = prob(computed, method="batched", rel_err=0.02, seed=0)
    assert estimate.low <= 0.3 + 0.7 * 0.1 <= estimate.high


def test_a_term_whose_program_draws_an_uncovered_parameter_is_outside_naming_it():
    @PP
    def probit(x: Probability) -> Bool:
        return flip(Phi(Real.normal(0, 1))) | flip(x)

    @PP
    def mixed(x: Probability) -> Bool:
        return flip(x * Probability.beta(2, 3))

    # A coin flip of the term itself would be a call of its program (pylea.pp.selections).
    for program in (probit, mixed):
        @PP
        def outer() -> Bool:
            return flip(1 - prob(program, Probability.beta(1, 1)))

        with pytest.raises(BatchedEvaluationInfeasible,
                           match=f"drawn inside the program of {program.name()} at step 2"):
            analysis(outer.program(), outer._describe)


def test_a_term_whose_program_draws_covered_parameters_is_inside():
    @PP
    def shared(x: Probability) -> Bool:
        theta = Probability.beta(2, 3)
        return flip(x) & flip(theta) & flip(theta)

    @PP
    def outer() -> Bool:
        return flip(1 - prob(shared, Probability.beta(1, 1)))

    assert sampled(outer) == {"Probability.beta(1, 1) at step 1 of 'outer'": True}


def test_a_parameter_read_through_a_comparison_is_sampled():
    @PP
    def compared() -> Bool:
        theta, rho = Probability.beta(2, 8), Probability.beta(1, 1)
        return (theta <= 0.5) & flip(rho) & flip(rho)

    assert sampled(compared) == {"Probability.beta(2, 8) at step 1 of 'compared'": True,
                                 "Probability.beta(1, 1) at step 2 of 'compared'": False}


def test_a_parameter_reaching_the_argument_of_a_term_or_an_output_is_sampled():
    @PP
    def argument() -> Bool:
        return flip(1 - prob(coin, Probability.beta(2, 8)))

    @PP
    def output() -> Real:
        return 2 * Probability.beta(2, 8)

    assert list(sampled(argument).values()) == [True]
    assert list(sampled(output).values()) == [True]


def test_a_parameter_read_only_by_covered_coin_flips_is_eligible():
    @PP
    def covered() -> Bool:
        lam = Rate.gamma(1.26, 7.17e6)
        p = Probability.beta(2.48, 7220)
        return flip(1 - exp(-24 * lam)) | flip(p) & flip(1 - p)

    assert not any(sampled(covered).values())


def test_a_coin_flip_reading_a_sampled_value_makes_its_other_parameters_sampled():
    @PP
    def linked() -> Bool:
        a, b, c = Probability.beta(1, 2), Probability.beta(2, 1), Probability.beta(1, 1)
        return (a <= 0.5) & flip(a * b) & flip(b * c) & flip(Probability.beta(3, 3))

    assert list(sampled(linked).values()) == [True, True, True, False]


def test_priors_without_a_gauss_rule_are_sampled():
    @PP
    def unruled() -> Bool:
        return flip(Phi(Real.normal(0, 1))) & flip(1 - exp(-Rate.lognormal(1e-4, 3)))

    assert list(sampled(unruled).values()) == [True, True]


def test_rule_two_updates_a_parameter_before_it_is_sampled():
    @PP
    def observed() -> Bool:
        theta = Probability.beta(2, 8)
        for seen in (True, True, False):
            x = flip(theta)
            observe(x if seen else ~x)
        return theta <= 0.5

    eliminator, top, _, _ = analysis(observed.program(), observed._describe)
    (theta,) = eliminator.params
    assert theta.sampled and (theta.observed_true, theta.observed_false) == (2, 1)
    assert not top.data or all(j not in top.removed for j in top.data)


def test_a_dirichlet_draw_is_sampled_as_a_whole():
    from pylea import Enum, Probabilities

    class Party(Enum):
        elements = ("con", "lab", "lib")

    @PP
    def first() -> Bool:
        w = Probabilities.dirichlet(Party, [1, 2, 3])
        return (w["con"] <= 0.5) & (Party.random(w) == "lab")

    assert list(sampled(first).values()) == [True, True]
