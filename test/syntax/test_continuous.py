"""Continuous variables of a PP: priors, ranges by interval arithmetic, the class of a
result, and coin flips and categorical draws reading them."""
import math
from fractions import Fraction
from typing import NamedTuple

import pytest

from pylea import DPP, PP, Bool, Enum, Probabilities, Probability, Rate, Real, exp, flip
from pylea.pp.ir import Categorical, Draw, Flip, PPBody
from pylea.pp.priors import Beta, Dirichlet, Gamma


class Party(Enum):
    elements = ("con", "lab", "lib")


def _traced(check) -> PP:
    """A PP running `check` inside its definition and returning a coin flip."""
    @PP
    def traced() -> Bool:
        check()
        return flip(0.5)

    return traced


def test_one_minus_exp_of_a_scaled_rate_has_range_zero_to_one():
    def check():
        lam = Rate.gamma(1.26, 7.17e6)
        p = 1 - exp(-24 * lam)
        assert type(p) is Probability and p.range == (0.0, 1.0)
        flip(p)

    _traced(check)


def test_flip_of_an_expression_whose_range_leaves_zero_to_one_raises():
    def doubled():
        flip(2 * Probability.beta(1, 1))

    def rate():
        flip(Rate.gamma(1, 1))

    for check in (doubled, rate):
        with pytest.raises(ValueError, match=r"flip: the probability must lie within "
                                             r"\[0, 1\]; this variable has range"):
            _traced(check)


def test_the_class_of_a_result_is_the_narrowest_containing_its_range():
    def check():
        p, q = Probability.beta(1, 2), Probability.beta(2, 1)
        lam = Rate.gamma(1, 1)
        assert type(p * q) is Probability and (p * q).range == (0.0, 1.0)
        assert type(p + q) is Rate and (p + q).range == (0.0, 2.0)
        assert type(p - q) is Real and (p - q).range == (-1.0, 1.0)
        assert type(-p) is Real and type(p / 2) is Probability and type(2 * p) is Rate
        assert type(lam * p) is Rate and type(exp(-lam)) is Probability
        assert type(1 - p) is Probability

    _traced(check)


def test_ranges_are_rounded_outwards_only_where_a_bound_is_inexact():
    def check():
        third = Probability.beta(1, 1) / 3
        low, high = third.range
        assert low == 0.0 and Fraction(high) > Fraction(1, 3) > Fraction(float(1 / 3))
        tenth = Real.const(0.1) + Real.const(0.2)
        assert Fraction(tenth.range[0]) < Fraction(0.1) + Fraction(0.2) < \
            Fraction(tenth.range[1])
        assert (Real.const(0.5) + Real.const(0.25)).range == (0.75, 0.75)
        assert exp(Real.const(0.0)).range == (1.0, 1.0)
        e = exp(Real.const(1.0)).range
        assert e[0] < math.e < e[1]

    _traced(check)


def test_a_prior_with_invalid_arguments_raises():
    for check, message in ((lambda: Probability.beta(0, 1), "Beta: a must be finite and "
                                                            "positive; got 0"),
                           (lambda: Rate.gamma(1, -2), "Gamma: rate must be finite"),
                           (lambda: Probabilities.dirichlet(Party, [1, 2]), "has 3 elements; "
                                                                           "got 2")):
        with pytest.raises(ValueError, match=message):
            _traced(check)


def test_random_of_probabilities_over_another_enum_raises():
    class Colour(Enum):
        elements = ("r", "g", "b")

    def check():
        Colour.random(Probabilities.dirichlet(Party, [1, 1, 1]))

    with pytest.raises(TypeError, match="the probabilities are over Party, not Colour"):
        _traced(check)


def test_a_continuous_variable_in_a_dpp_raises_naming_pp():
    with pytest.raises(TypeError, match=r"Probability.beta\(1, 1\): 'coin' is a DPP, and "
                                        r"continuous variables exist only in a PP"):
        @DPP
        def coin() -> Bool:
            return flip(Probability.beta(1, 1))

    with pytest.raises(TypeError, match="parameter 'p' is annotated Probability, which is "
                                        "not a subclass of Variable"):
        @DPP
        def takes(p: Probability) -> Bool:
            return flip(0.5)


def test_a_parameter_declared_a_probability_accepts_a_variable_of_a_range_within_it():
    @PP
    def pump(fails: Probability, power: Bool) -> Bool:
        return flip(fails) | power

    @PP
    def plant() -> Bool:
        lam = Rate.gamma(1.26, 7.17e6)
        return pump(1 - exp(-24 * lam), flip(0.001)) & pump(0.01, False)

    assert pump.input_types() == (Probability, Bool)
    with pytest.raises(ValueError, match=r"argument 1 \(fails\) must be a Probability, "
                                         r"within \[0.0, 1.0\]; got a variable of range"):
        @PP
        def wrong() -> Bool:
            return pump(Rate.gamma(1, 1), True)


def test_draws_coin_flips_and_categorical_draws_are_recorded_as_ops_of_the_pp_ir():
    @PP
    def vote() -> Party:
        shares = Probabilities.dirichlet(Party, {"con": 5, "lab": 4, "lib": 1})
        turnout = Probability.beta(7, 3)
        voted = flip(turnout)
        choice = Party.random(shares)
        assert type(shares["lab"]) is Probability
        return voted.match({True: choice, False: Party.const("lib")})

    body = vote.program().main
    assert isinstance(body, PPBody)
    callees = [op.callee for op in body.ops]
    assert Draw(Dirichlet((5.0, 4.0, 1.0))) in callees and Draw(Beta(7, 3)) in callees
    assert Flip() in callees
    assert any(isinstance(c, Categorical) and c.patterns == (0, 1, 2) for c in callees)
    listing = str(vote)
    assert "shares = Probabilities.dirichlet(Party, [5, 4, 1])" in listing
    assert "choice = Party.random(shares)" in listing
    assert "voted = flip(turnout)" in listing
    assert "= shares['lab']" in listing
    assert vote.names()["turnout"] is Probability


def test_a_record_of_parameters_is_passed_and_read_by_field():
    class Data(NamedTuple):                     # fields named by their rows of the
        mov_fto: Probability                    # industry data
        aov_fc: Rate

    @PP
    def industry_data() -> Data:
        return Data(Probability.beta(2.48, 7220), Rate.gamma(1.26, 7.17e6))

    @PP
    def injection_line(data: Data) -> Bool:
        return flip(data.mov_fto) | flip(1 - exp(-24 * data.aov_fc))

    @PP
    def both() -> Bool:
        data = industry_data()
        return injection_line(data) & injection_line(data)

    assert industry_data.output_types() == (Probability, Rate)
    assert injection_line._input_names() == ("data.mov_fto", "data.aov_fc")
    draws = [op.callee for b in both.program().bodies if isinstance(b, PPBody)
             for op in b.ops if isinstance(op.callee, Draw)]
    assert draws == [Draw(Beta(2.48, 7220)), Draw(Gamma(1.26, 7.17e6))]


def test_division_by_a_variable_and_the_truth_of_a_continuous_variable_raise():
    def divided():
        _ = Probability.beta(1, 1) / Probability.beta(1, 1)

    def truth():
        if Probability.beta(1, 1):
            pass

    with pytest.raises(TypeError, match="divided by a number"):
        _traced(divided)
    with pytest.raises(TypeError, match="no truth value"):
        _traced(truth)
    assert exp(0.0) == 1.0
    with pytest.raises(RuntimeError, match="outside a definition"):
        Probability.beta(1, 1)
