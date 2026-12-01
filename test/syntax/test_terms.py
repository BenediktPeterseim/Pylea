"""`prob`, `probability_mass_function` and `expectation` as terms inside a PP: the
normalised semantics of a program at its arguments, a continuous variable of the PP."""
import math

import numpy as np
import pytest

from pylea import (DPP, PP, Bool, Enum, ExactInferenceInfeasible, Probability, expectation,
                   flip, observe, prob, probability_mass_function)
from pylea.draw.sketch import sketch_of
from pylea.pp.reference import semantics_at


class Die(Enum):
    elements = (1, 2, 4)


@PP
def coin(p: Probability) -> Bool:
    return flip(p)


@PP
def both_given_either(p: Probability) -> Bool:
    a, b = flip(p), flip(p)
    observe(a | b)
    return a & b


@DPP
def noisy(x: Bool) -> Bool:
    return x & flip(0.9) | ~x & flip(0.2)


@DPP
def roll(loaded: Bool) -> Die:
    fair = Die.uniform()
    return loaded.match({True: Die.const(4), False: fair})


def test_prob_of_a_program_returning_flip_of_p_at_p_is_p():
    @PP
    def again() -> Bool:
        p = Probability.beta(2, 8)
        return flip(prob(coin, p))

    for p in (0.0, 0.3, 0.75, 1.0):
        np.testing.assert_allclose(semantics_at(again.program(), [p]).ravel(), [1 - p, p],
                                   rtol=1e-14)


def test_observations_inside_the_program_of_a_term_normalise_it():
    @PP
    def again() -> Bool:
        return flip(prob(both_given_either, Probability.beta(2, 8)))

    for p in (0.1, 0.5, 0.9):
        q = p * p / (1 - (1 - p) ** 2)
        np.testing.assert_allclose(semantics_at(again.program(), [p]).ravel(), [1 - q, q],
                                   rtol=1e-14)


def test_a_term_at_numbers_equals_the_query_of_its_program():
    @PP
    def terms() -> tuple[Bool, Bool, Bool]:
        r = prob(noisy, True)
        four = probability_mass_function(roll, False)[4]
        mean = expectation(roll, False)                    # 7 / 3, of range [1, 4]
        return flip(r), flip(four), flip((mean - 1) / 3)

    table = np.asarray(terms.eliminated().distribution()).ravel()
    marginals = [sum(table[i] for i in range(8) if i >> (2 - k) & 1) for k in range(3)]
    expected = [prob(noisy, True), probability_mass_function(roll, False)[4],
                (expectation(roll, False) - 1) / 3]
    np.testing.assert_allclose(marginals, expected, rtol=1e-14)


def test_a_term_of_a_call_and_of_its_bound_result_give_the_same_program():
    @PP
    def inline() -> Bool:
        return flip(prob(both_given_either, Probability.beta(2, 8)))

    @PP
    def bound() -> Bool:
        theta = Probability.beta(2, 8)
        q = prob(both_given_either, theta)
        return flip(q)

    assert inline.program() == bound.program()


def test_a_term_whose_program_has_a_zero_normaliser_gives_its_run_weight_zero():
    @PP
    def seen(p: Probability) -> Bool:
        a = flip(p)
        observe(a)
        return a

    @PP
    def outer() -> Bool:
        p = Probability.beta(1, 1)
        return flip(0.5) | flip(prob(seen, p))

    # at p = 0 the term's program accepts nothing, so no run of `outer` counts
    assert semantics_at(outer.program(), [0.0]).sum() == 0.0
    np.testing.assert_allclose(semantics_at(outer.program(), [0.5]).ravel(), [0.0, 1.0])

    @PP
    def at_zero() -> Bool:
        return flip(0.5) | flip(prob(seen, 0.0))

    assert at_zero.eliminated().compiled().evidence() == 0.0


def test_a_term_inside_a_dpp_raises_naming_pp():
    with pytest.raises(TypeError, match="exists only in a PP; define it with @PP"):
        @DPP
        def inside() -> Bool:
            return flip(prob(noisy, True))


def test_query_options_inside_a_body_raise():
    with pytest.raises(TypeError, match=r"method, rel_err configure\(s\) a query"):
        @PP
        def options() -> Bool:
            return flip(prob(noisy, True, rel_err=0.1, method="smc"))


def test_a_program_with_a_continuous_output_cannot_be_the_program_of_a_term():
    @PP
    def parameter() -> Probability:
        return Probability.beta(1, 1)

    with pytest.raises(TypeError, match="has a continuous output; the program of a term "
                                        "has discrete outputs"):
        @PP
        def nested() -> Bool:
            return flip(expectation(parameter))


def test_names_do_not_enter_a_term():
    @PP
    def named() -> Bool:
        theta = Probability.beta(2, 8)
        q = prob(both_given_either, theta)
        return flip(q)

    assert set(named.names()) >= {"theta", "q"}
    with pytest.raises(ValueError, match="is not computed by a call of another definition"):
        named.names("q")


def test_a_pp_with_a_term_lists_it_and_draws_it():
    @PP
    def named() -> Bool:
        theta = Probability.beta(2, 8)
        q = prob(both_given_either, theta)
        return flip(q)

    assert "    q = prob(both_given_either, theta)" in str(named)
    assembly = named._assembled()
    root = assembly.program.root
    sketch = sketch_of(assembly.program, op_names=assembly.op_names[root])
    labels = [n.label for n in sketch.nodes if n.op is not None]
    assert "prob(both_given_either)" in labels


def test_do_sets_a_term_to_a_number():
    @PP
    def named() -> Bool:
        theta = Probability.beta(2, 8)
        q = prob(both_given_either, theta)
        return flip(q)

    assert math.isclose(prob(named.do(q=0.25)), 0.25)
    with pytest.raises(ExactInferenceInfeasible, match="is a term whose arguments are not "
                                                       "numbers and whose program observes"):
        prob(named, method="exact")


def test_a_term_is_a_function_of_its_arguments_and_conditions_where_its_program_does():
    @PP
    def plain() -> Bool:
        return prob(noisy, Bool.const(True)) <= 0.5

    @PP
    def conditioned() -> Bool:
        return prob(both_given_either, Probability.const(0.5)) <= 0.5

    assert plain.is_deterministic and plain.is_discardable
    assert conditioned.is_deterministic and not conditioned.is_discardable


def test_a_term_at_numbers_whose_program_elimination_refuses_names_the_term():
    from pylea import Phi, Real

    @PP
    def probit(x: Probability) -> Bool:
        return flip(Phi(Real.normal(0, 1))) | flip(x)

    @PP
    def outer() -> Bool:
        return flip(1 - prob(probit, 0.5))

    with pytest.raises(ExactInferenceInfeasible,
                       match=r"probit at step 2 of 'outer' is a term at numbers whose program "
                             r"elimination refuses: .* reads Real.normal\(0, 1\) at step 1 of "
                             r"'probit'"):
        prob(outer, method="exact")
