"""Continuous values that depend on discrete ones: a `match` of continuous values and a
`map` with discrete arguments, against the oracle at fixed values of the draws."""
import pytest

from pylea import (DPP, PP, Bool, Enum, ExactInferenceInfeasible, Probabilities, Probability,
                   Rate, Real, flip, prob)
from pylea.pp.fragment import BatchedEvaluationInfeasible
from pylea.pp.reference import semantics_at


class Bin(Enum):
    elements = ("low", "middle", "high")


def _p_true(pp, values) -> float:
    return float(semantics_at(pp.program(), values).ravel()[1])


@PP
def mixture() -> Bool:
    wide = flip(0.3)
    x = wide.match({True: Real.normal(0.0, 3.0), False: Real.normal(0.0, 1.0)})
    return x > 2.0


def test_a_match_of_continuous_values_selects_the_value_its_selector_chooses():
    # The draws in order: the value for True, then the value for False.
    for x_true, x_false in ((3.0, 0.0), (0.0, 3.0), (3.0, 3.0), (0.0, 0.0)):
        expected = 0.3 * (x_true > 2.0) + 0.7 * (x_false > 2.0)
        assert _p_true(mixture, [x_true, x_false]) == pytest.approx(expected, abs=1e-15)


def test_a_match_of_continuous_values_is_listed_as_a_match():
    assert "x = wide.match({False: w2, True: w1})" in str(mixture)


def test_a_match_on_an_enum_selects_per_element_and_takes_numbers_as_constants():
    @PP
    def binned() -> Bool:
        b = Bin.random([0.5, 0.3, 0.2])
        p = b.match({"low": Probability.beta(1, 1), "middle": 0.5,
                     "high": Probability.beta(2, 2)})
        return flip(p)

    assert _p_true(binned, [0.1, 0.9]) == pytest.approx(0.5 * 0.1 + 0.3 * 0.5 + 0.2 * 0.9)
    assert "{'low': w2, 'middle': w4, 'high': w3}" in str(binned)


def test_a_selection_has_the_narrowest_class_holding_its_values_and_the_hull_of_their_ranges():
    found = {}

    @PP
    def classes() -> Bool:
        s = flip(0.5)
        found["probability"] = s.match({True: Probability.beta(1, 1), False: 0.25})
        found["rate"] = s.match({True: Real.uniform(1.0, 2.0), False: Real.uniform(3.0, 4.0)})
        found["real"] = s.match({True: Real.normal(0.0, 1.0), False: 0.5})
        found["declared"] = s.match({True: 0.25, False: 0.75}, data_type=Probability)
        return s

    assert type(found["probability"]) is Probability
    assert type(found["rate"]) is Rate and found["rate"].range == (1.0, 4.0)
    assert type(found["real"]) is Real
    assert type(found["declared"]) is Probability
    assert found["declared"].range == (0.25, 0.75)


def test_a_match_of_values_of_several_types_or_kinds_raises():
    class Party(Enum):
        elements = ("con", "lab")

    def several():
        s = flip(0.5)
        s.match({True: Probability.beta(1, 1),
                 False: Probabilities.dirichlet(Party, [1.0, 1.0])})

    def mixed():
        s = flip(0.5)
        s.match({True: Probability.beta(1, 1), False: flip(0.5)})  # pyright: ignore

    def discrete_type():
        s = flip(0.5)
        s.match({True: Probability.beta(1, 1), False: 0.5}, data_type=Bool)  # pyright: ignore

    for body, message in ((several, "several types"), (mixed, "mix continuous and discrete"),
                          (discrete_type, "must be a continuous type")):
        with pytest.raises(TypeError, match=message):
            @PP
            def refused() -> Bool:
                body()
                return flip(0.5)


def test_a_map_with_a_discrete_argument_receives_its_value():
    seen = set()

    def scaled(b, v):
        seen.add(b)
        return v / 2 if b == "low" else v

    def halved(v, s):
        assert isinstance(s, bool)
        return v / 2 if s else v

    @PP
    def by_bin() -> Bool:
        b = Bin.random([0.25, 0.5, 0.25])
        u = Probability.beta(1, 1)
        return flip(b.map(scaled, u, data_type=Probability))

    @PP
    def by_flip() -> Bool:
        s = flip(0.25)
        u = Probability.beta(1, 1)
        return flip(u.map(halved, s, data_type=Probability))

    assert _p_true(by_bin, [0.8]) == pytest.approx(0.25 * 0.4 + 0.75 * 0.8)
    assert seen == {"low", "middle", "high"}
    assert _p_true(by_flip, [0.8]) == pytest.approx(0.25 * 0.4 + 0.75 * 0.8)


def test_bool_map_of_discrete_values_is_a_table_of_the_dpp():
    @DPP
    def either() -> Bool:
        a, b = flip(0.5), flip(0.25)
        return a.map(lambda x, y: x != y, b)

    assert prob(either, method="exact") == pytest.approx(0.5)


def test_a_term_whose_discrete_argument_the_pp_computes_has_its_value_at_each_pattern():
    @PP
    def reported(b: Bool) -> Bool:
        return b.match({True: flip(0.9), False: flip(0.1)})

    @PP
    def believed() -> Bool:
        both = flip(0.3) & flip(0.6)
        return flip(prob(reported, both))

    assert _p_true(believed, []) == pytest.approx(0.18 * 0.9 + 0.82 * 0.1)


def test_the_engines_refuse_a_continuous_value_computed_from_a_discrete_one_naming_it():
    with pytest.raises(ExactInferenceInfeasible, match="match at step 4 of 'mixture' is a "
                                                       "continuous value computed from a "
                                                       "discrete variable"):
        prob(mixture, method="exact")
    with pytest.raises(BatchedEvaluationInfeasible, match="match at step 4 of 'mixture'"):
        prob(mixture, method="batched", seed=0)
