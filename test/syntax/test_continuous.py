"""Continuous variables of a PP: priors, ranges by interval arithmetic, the class of a
result, comparisons, `map`, and coin flips and categorical draws reading them."""
import math
from fractions import Fraction
from typing import NamedTuple

import pytest

import numpy as np

from pylea import (DPP, PP, Bool, Enum, Phi, Probabilities, Probability, Rate, Real, exp, flip,
                   log, minimum)
from pylea.pp.ir import Categorical, Draw, Flip, Operation, PPBody, phi
from pylea.pp.priors import Beta, Dirichlet, Gamma
from pylea.pp.reference import semantics_at
from pylea.syntax.continuous import _range_of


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


def test_the_truth_of_a_continuous_variable_raises():
    def truth():
        if Probability.beta(1, 1):
            pass

    with pytest.raises(TypeError, match="no truth value"):
        _traced(truth)
    assert exp(0.0) == 1.0
    with pytest.raises(RuntimeError, match="outside a definition"):
        Probability.beta(1, 1)


def test_a_comparison_of_continuous_variables_is_a_bool():
    @PP
    def compared() -> tuple[Bool, Bool, Bool]:
        p, q = Probability.beta(2, 8), Probability.beta(8, 2)
        below = p < q
        at_most = p <= 0.5
        above = 0.5 < p                     # recorded as p > 0.5
        assert all(type(b) is Bool for b in (below, at_most, above))
        return below, at_most, above

    assert "above = p > w" in str(compared)
    # at p = 0.3, q = 0.6: True, True, False, so the pattern 0b110
    table = semantics_at(compared.program(), [0.3, 0.6]).ravel()
    assert table.tolist() == [1.0 if i == 0b110 else 0.0 for i in range(8)]

    def equal():
        _ = Probability.beta(1, 1) == 0.5

    with pytest.raises(TypeError, match="== and != do not apply"):
        _traced(equal)


def _points(low: float, high: float, rng) -> list[float]:
    """Numbers within ``[low, high]``: the finite ends and points between."""
    a = low if math.isfinite(low) else min(high, 0.0) - 1e6
    b = high if math.isfinite(high) else max(low, 0.0) + 1e6
    return [x for x in (low, high) if math.isfinite(x)] + list(rng.uniform(a, b, 20))


def test_ranges_of_log_phi_minimum_maximum_and_division_hold_every_value():
    rng = np.random.default_rng(3)
    ends = [-math.inf, -50.0, -1.0, -1e-3, 0.0, 1e-300, 0.25, 1.0, 3.0, 40.0, math.inf]

    def intervals(nonnegative=False):
        """Every interval with ends in `ends`, but a single infinite point."""
        for low in ends:
            for high in ends:
                if low <= high and not (low == high and math.isinf(low)) and (
                        low >= 0 or not nonnegative):
                    yield low, high

    assert len(list(intervals())) == 64 and len(list(intervals(nonnegative=True))) == 27

    for low, high in intervals(nonnegative=True):
        if high > 0:
            lo, hi = _range_of(Operation.LOG, [(low, high)])
            for x in _points(low, high, rng):
                if x > 0:
                    assert lo <= math.log(x) <= hi
    for low, high in intervals():
        lo, hi = _range_of(Operation.PHI, [(low, high)])
        assert 0.0 <= lo <= hi <= 1.0
        for x in _points(low, high, rng):
            assert lo <= phi(x) <= hi
    pairs = list(intervals())
    for (a, b), (c, d) in zip(pairs, reversed(pairs)):
        for operation, function in ((Operation.MIN, min), (Operation.MAX, max),
                                    (Operation.DIV, lambda x, y: x / y)):
            if operation is Operation.DIV and c <= 0 <= d:
                continue
            lo, hi = _range_of(operation, [(a, b), (c, d)])
            for x in _points(a, b, rng):
                for y in _points(c, d, rng):
                    assert lo <= function(x, y) <= hi, (operation, a, b, c, d, x, y)


def test_division_by_a_variable_whose_range_holds_zero_has_the_real_line_as_range():
    def check():
        p, q = Probability.beta(1, 1), Probability.beta(1, 1)
        assert (p / q).range == (-math.inf, math.inf) and type(p / q) is Real
        assert (1 / (q + 1)).range == (0.5, 1.0) and type(1 / (q + 1)) is Probability
        with pytest.raises(ZeroDivisionError):
            _ = p / 0

    _traced(check)


def test_log_of_a_variable_that_can_be_negative_raises():
    def negative():
        log(Real.uniform(-1, 1))

    with pytest.raises(ValueError, match=r"log: the variable must lie within \[0, inf\)"):
        _traced(negative)
    assert log(1.0) == 0.0 and Phi(0.0) == 0.5 and minimum(1, 2) == 1


def test_a_map_into_a_discrete_type_gives_a_variable_of_that_type():
    @PP
    def first_or_second() -> tuple[Party, Bool]:
        w = Probabilities.dirichlet(Party, [1, 1, 1])
        likeliest = w.map(lambda probs: max(probs, key=probs.get), data_type=Party)
        dose = Real.uniform(-1, 1)
        positive = dose.map(lambda x: x > 0, data_type=Bool)
        assert type(likeliest) is Party and type(positive) is Bool
        return likeliest, positive

    # at w = (0.2, 0.5, 0.3) and dose = 0.4: "lab", True
    table = semantics_at(first_or_second.program(), [[0.2, 0.5, 0.3], 0.4]).ravel()
    pattern = (Party._pattern(Party.encoding()("lab")) << 1) | 1
    assert table[pattern] == 1.0 and table.sum() == 1.0


def test_a_map_value_outside_its_declared_type_raises():
    @PP
    def doubled() -> Bool:
        p = Probability.beta(1, 1)
        return flip(p.map(lambda x: 2 * x, data_type=Probability))

    assert semantics_at(doubled.program(), [0.25]).ravel().tolist() == [0.5, 0.5]
    with pytest.raises(ValueError, match="returned 1.5, which a Probability cannot hold"):
        semantics_at(doubled.program(), [0.75])


def test_priors_without_a_gauss_rule_and_uniform_priors_have_their_ranges():
    def check():
        assert Real.normal(0, 1).range == (-math.inf, math.inf)
        assert Rate.lognormal(1e-4, 3).range == (0.0, math.inf)
        assert type(Real.uniform(0, 1)) is Probability
        assert type(Real.uniform(0, 2)) is Rate and type(Real.uniform(-4, 8)) is Real
        with pytest.raises(TypeError, match="draw it as Real.normal"):
            Probability.normal(0, 1)
        with pytest.raises(ValueError, match="low must be below high"):
            Real.uniform(2, 1)
        with pytest.raises(ValueError, match=r"is not within \[0.0, 1.0\]"):
            Probability.uniform(0.5, 2)
        with pytest.raises(ValueError, match="error factor must be above 1"):
            Rate.lognormal(1e-4, 1)

    _traced(check)


def test_a_pp_declared_to_return_a_real_may_return_a_variable_of_a_narrower_class():
    @PP
    def doubled() -> Real:
        return 2 * Probability.beta(2, 8)

    assert doubled.output_types() == (Rate,)
    with pytest.raises(TypeError, match="returns Rate, but its return annotation says "
                                        "Probability"):
        @PP
        def narrower() -> Probability:
            return 2 * Probability.beta(2, 8)  # pyright: ignore[reportReturnType]
