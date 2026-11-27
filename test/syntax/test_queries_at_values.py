"""`prob`, `probability_mass_function` and `expectation` of a DPP with inputs, at values
given for them."""
import itertools

import numpy as np
import pytest

from pylea import (DPP, Bool, Enum, expectation, flip, observe, prob,
                   probability_mass_function)


WEATHERS = ("dry", "rain", "snow")
COSTS = (0.0, 200.0, 9000.0)


class Weather(Enum):
    elements = WEATHERS


class Cost(Enum):
    elements = COSTS


def _column(f, values) -> np.ndarray:
    """The column of `f`'s semantics for the input values `values`, normalised: the bits
    of the inputs, the first input most significant, read as one number."""
    bits = [b for t, v in zip(f.input_types(), values) for b in t.encoding()(v).to_bits()]
    index = int("".join("1" if b else "0" for b in bits) or "0", 2)
    column = f.evaluated().matrix[:, index]
    return column / column.sum()


@DPP
def late(raining: Bool, weather: Weather) -> Bool:
    jam = flip(0.2) | (weather == "snow") & flip(0.7)
    observe(raining | (weather == "dry"))
    return jam | raining & flip(0.1)


@DPP
def forecast(cloudy: Bool) -> Weather:
    return cloudy.match({True: Weather.random({"dry": 0.2, "rain": 0.6, "snow": 0.2}),
                         False: Weather.random({"dry": 0.8, "rain": 0.15, "snow": 0.05})})


@DPP
def repair(cloudy: Bool) -> Cost:
    return forecast(cloudy).match({"dry": 0.0, "rain": 200.0, "snow": 9000.0},
                                  data_type=Cost)


def test_prob_at_constant_inputs_is_the_column_of_the_table():
    for raining, weather in itertools.product((False, True), WEATHERS):
        if not (raining or weather == "dry"):
            with pytest.raises(ZeroDivisionError, match="acceptance probability"):
                prob(late, raining, weather)    # the observation fails on these inputs
            continue
        expected = _column(late, (raining, weather))[1]
        assert prob(late, raining, weather) == pytest.approx(expected, rel=1e-12)


def test_a_probability_mass_function_at_constant_inputs_is_the_column_of_the_table():
    for cloudy in (False, True):
        expected = _column(forecast, (cloudy,))
        found = probability_mass_function(forecast, cloudy)
        assert [found[w] for w in WEATHERS] == pytest.approx(expected[:3],
                                                                    rel=1e-12)


def test_an_expectation_at_constant_inputs_is_the_mean_of_the_column():
    for cloudy in (False, True):
        expected = _column(repair, (cloudy,))[:3] @ np.array(COSTS)
        assert expectation(repair, cloudy) == pytest.approx(expected, rel=1e-12)


def test_a_sampled_query_at_constant_inputs_contains_the_exact_value():
    p = prob(late, True, "snow", method="smc", rel_err=0.05, seed=0)
    assert p.low <= prob(late, True, "snow") <= p.high


@pytest.mark.parametrize("query, f", [(prob, late), (probability_mass_function, forecast),
                                      (expectation, repair)],
                         ids=lambda x: getattr(x, "__name__", ""))
def test_a_wrong_number_of_values_raises_as_a_call_does(query, f):
    with pytest.raises(TypeError, match="so the query needs"):
        query(f)
    with pytest.raises(TypeError, match="so the query needs"):
        query(f, *([True] * (len(f.input_types()) + 1)))


def test_a_value_for_a_dpp_without_inputs_raises():
    @DPP
    def coin() -> Bool:
        return flip(0.5)

    with pytest.raises(TypeError, match=r"'coin' takes 0 inputs, so the query needs 0 "
                                        r"values after the DPP; got 1"):
        prob(coin, True)


def test_a_variable_as_a_value_raises():
    variable = late.input_variables()[0]
    with pytest.raises(TypeError, match="value 1 for 'late' is a variable of the DPP"):
        prob(late, variable, "dry")


def test_a_value_its_input_cannot_hold_raises():
    with pytest.raises(ValueError, match="a Bool holds True or False; got 1"):
        prob(late, 1, "dry")
    with pytest.raises(ValueError, match="hail"):
        prob(late, True, "hail")


def test_a_repeated_query_at_the_same_values_compiles_once():
    assert late._at((True, "rain")) is late._at((True, "rain"))
    assert late._at((True, "rain")).compiled() is late._at((True, "rain")).compiled()
    assert late._at((True, "rain")) is not late._at((False, "dry"))


def test_an_equal_value_of_another_type_is_not_taken_from_a_query_before():
    prob(late, True, "dry")
    with pytest.raises(ValueError, match="a Bool holds True or False"):
        prob(late, 1, "dry")            # 1 == True, but a Bool does not hold 1


def test_an_invalid_value_inside_a_tuple_is_not_taken_from_a_query_before():
    from pylea import Tuple

    class Two(Tuple):
        types = (Bool, Bool)

    @DPP
    def both(t: Two) -> Bool:
        a, b = t.components()
        assert isinstance(a, Bool) and isinstance(b, Bool)
        return a & b | flip(0.1)

    assert prob(both, (True, True)) == 1.0
    with pytest.raises(ValueError, match="a Bool holds True or False; got 1"):
        prob(both, (1, True))
