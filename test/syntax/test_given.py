"""`given`: a program observed on records equals the loop of its observed calls, counts
and missing values as stated, and complete records absorbed exactly."""
import itertools
import math
from typing import NamedTuple

import numpy as np
import pytest

from pylea import (DPP, PP, Bool, Enum, Probabilities, Probability, Real, flip, observe,
                   prob, probability_mass_function)
from pylea.pp.eliminate import _Eliminator


KINDS, COLOURS = ("a", "b", "c"), ("red", "green", "blue")


class Tri(Enum):
    elements = KINDS


class Colour(Enum):
    elements = COLOURS


class Tables(NamedTuple):
    chance: Probability
    colours: Probabilities[Colour, Tri]


@PP
def answer(kind: Tri, t: Tables) -> tuple[Bool, Colour]:
    lucky = flip(t.chance)
    drawn = Colour.cpt(t.colours)(kind)
    colour = lucky.match({True: drawn, False: Colour.const("red")})
    return lucky, colour


def _records(seed: int, n: int, missing: float) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        lucky = bool(rng.random() < 0.6)
        record = {"kind": KINDS[rng.integers(3)], "lucky": lucky,
                  "colour": COLOURS[rng.integers(3)] if lucky else "red"}
        for name in ("lucky", "colour"):
            if rng.random() < missing:
                record[name] = None
        out.append(record)
    return out


def _tables() -> Tables:
    return Tables(Probability.beta(2, 3), Colour.cpt_prior([Tri], [1, 2, 1]))


def _both_ways(records: list[dict]):
    """The next answer's colour after `records`, through `given` and through the loop of
    observed calls."""
    observed = answer.given(records)

    @PP
    def by_given() -> Colour:
        t = _tables()
        observed(t)
        return answer("b", t)[1]

    @PP
    def by_loop() -> Colour:
        t = _tables()
        for record in records:
            lucky, colour = answer(record["kind"], t)
            if record["lucky"] is not None:
                observe(lucky == record["lucky"])
            if record["colour"] is not None:
                observe(colour == record["colour"])
        return answer("b", t)[1]

    return by_given, by_loop


def _total(pp: PP) -> float:
    """The logarithm of the total mass of `pp`'s eliminated DPP, factors included."""
    array, log_scale = pp.eliminated().matrix()
    return math.log(float(np.asarray(array).sum())) + log_scale


def test_given_equals_the_loop_of_observe_calls():
    for seed in range(3):
        by_given, by_loop = _both_ways(_records(seed, 12, missing=0.0))
        expected = probability_mass_function(by_loop, method="exact")
        found = probability_mass_function(by_given, method="exact")
        for element in COLOURS:
            assert found[element] == pytest.approx(expected[element], rel=1e-12)
        assert _total(by_given) == pytest.approx(_total(by_loop), rel=1e-12)


def test_a_missing_output_is_marginalised():
    for seed in range(3):
        by_given, by_loop = _both_ways(_records(seed, 12, missing=0.3))
        expected = probability_mass_function(by_loop, method="exact")
        found = probability_mass_function(by_given, method="exact")
        for element in COLOURS:
            assert found[element] == pytest.approx(expected[element], rel=1e-12)
        assert _total(by_given) == pytest.approx(_total(by_loop), rel=1e-12)


def test_a_record_counted_c_times_equals_c_equal_records():
    records = [{"kind": "a", "lucky": True, "colour": "green", "count": 3},
               {"kind": "c", "lucky": False, "colour": "red", "count": 2}]
    expanded = [dict(r) for r in records for _ in range(r["count"])]
    for r in expanded:
        del r["count"]

    @PP
    def counted() -> Colour:
        t = _tables()
        answer.given(records, count="count")(t)
        return answer("a", t)[1]

    @PP
    def listed() -> Colour:
        t = _tables()
        answer.given(expanded)(t)
        return answer("a", t)[1]

    assert _total(counted) == pytest.approx(_total(listed), rel=1e-12)
    assert probability_mass_function(counted, method="exact") == pytest.approx(
        probability_mass_function(listed, method="exact"), rel=1e-12)


def test_each_distinct_record_is_analysed_once():
    records = [{"kind": "a", "lucky": True, "colour": "green"}] * 5 + [
        {"kind": "b", "lucky": False, "colour": "red"}] * 3
    observed = answer.given(records)

    @PP
    def fitted() -> Bool:
        t = _tables()
        observed(t)
        return flip(t.chance)

    program = fitted.program()
    eliminator = _Eliminator(program, fitted._describe)
    top, _ = eliminator.analyse(program.root, [])
    (records_found,) = [r for i in eliminator._instances(top) for r in i.given.values()]
    assert [count for _, count in records_found] == [5, 3]
    # Beta(2, 3) after 5 true and 3 false: the mean of Beta(7, 6).
    assert prob(fitted, method="exact") == pytest.approx(7 / 13, rel=1e-14)


def test_records_are_columns_rows_of_mappings_or_named_tuples():
    class Row(NamedTuple):
        kind: str
        lucky: bool
        colour: str

    rows = [Row("a", True, "green"), Row("b", False, "red")]
    as_columns = {"kind": ["a", "b"], "lucky": [True, False], "colour": ["green", "red"]}
    totals = []
    for records in (rows, [r._asdict() for r in rows], as_columns):
        @PP
        def fitted() -> Bool:
            t = _tables()
            answer.given(records)(t)
            return flip(t.chance)
        totals.append(_total(fitted))
    assert totals[0] == pytest.approx(totals[1], rel=1e-14)
    assert totals[0] == pytest.approx(totals[2], rel=1e-14)
    pandas = pytest.importorskip("pandas")
    frame = pandas.DataFrame(as_columns)

    @PP
    def from_frame() -> Bool:
        t = _tables()
        answer.given(frame)(t)
        return flip(t.chance)
    assert _total(from_frame) == pytest.approx(totals[0], rel=1e-14)


def test_a_missing_input_raises_naming_the_record():
    with pytest.raises(ValueError, match=r"record 1 has no value of the input 'kind'"):
        answer.given({"kind": ["a", None], "lucky": [True, False]})


def test_a_column_naming_nothing_raises_naming_the_closest_names():
    with pytest.raises(ValueError, match=r"'colours' \(closest: 'colour'"):
        answer.given({"kind": ["a"], "colours": ["red"]})


def test_a_record_parameter_given_in_part_raises():
    with pytest.raises(ValueError, match=r"record parameter 't' has columns for t.chance"):
        answer.given({"kind": ["a"], "t.chance": [0.5]})


def test_a_count_that_is_not_a_number_of_records_raises():
    with pytest.raises(ValueError, match=r"survey weights are not counts"):
        answer.given({"kind": ["a"], "lucky": [True], "n": [1.5]}, count="n")


def test_a_column_of_a_continuous_output_raises_naming_an_interval_observation():
    @PP
    def level(chance: Probability) -> Real:
        halved = chance * 0.5
        return halved

    with pytest.raises(ValueError, match=r"observe\(\(low <= x\) & \(x < high\)\)"):
        level.given({"halved": [0.25]})


@PP
def dies(dose: Probability, slope: Probability) -> Bool:
    died = flip(slope * dose)
    return died


def test_a_continuous_input_takes_numbers():
    @PP
    def fitted() -> Bool:
        slope = Probability.beta(1, 1)
        dies.given({"dose": [1.0, 1.0, 0.5], "died": [True, True, False]})(slope)
        return flip(slope)

    # Likelihood u * u * (1 - u / 2) against Beta(1, 1): E[u**3 (1 - u/2)] / E[u**2 (1 - u/2)].
    expected = (1 / 4 - 1 / 10) / (1 / 3 - 1 / 8)
    assert prob(fitted, method="exact") == pytest.approx(expected, rel=1e-13)


def test_a_continuous_input_takes_numpy_scalars():
    plain = dies.given({"dose": [1.0, 0.5], "died": [True, False]})
    scalars = dies.given({"dose": [np.int64(1), np.float32(0.5)], "died": [True, False]})
    assert scalars.program() == plain.program()


def test_a_continuous_input_outside_its_range_raises():
    with pytest.raises(ValueError, match=r"record 1, 'dose': 1.5 is not a finite number "
                                         r"within the range \[0.0, 1.0\] of the input"):
        dies.given({"dose": [0.5, 1.5], "died": [True, False]})


def test_a_nan_of_any_real_type_is_a_missing_output():
    expected = answer.given({"kind": ["a", "b"], "lucky": [True, None]})
    for nan in (float("nan"), np.float64("nan"), np.float32("nan")):
        found = answer.given({"kind": ["a", "b"], "lucky": [True, nan]})
        assert found.program() == expected.program()


def test_any_name_of_the_variable_returned_names_its_output():
    @PP
    def toss(bias: Probability) -> Bool:
        heads = flip(bias)
        shown = heads
        return shown

    by_first = toss.given({"heads": [True, False]})
    assert toss.given({"shown": [True, False]}).program() == by_first.program()
    with pytest.raises(ValueError, match=r"the columns 'heads', 'shown' name the same output"):
        toss.given({"heads": [True], "shown": [True]})


def test_an_output_returning_an_input_is_observed_under_its_own_name():
    @PP
    def echo(x: Bool, bias: Probability) -> tuple[Bool, Bool]:
        heads = flip(bias)
        same = x
        return same, heads

    def fitted(records):
        @PP
        def model() -> Bool:
            bias = Probability.beta(1, 1)
            echo.given(records)(bias)
            return flip(bias)
        return model

    assert prob(fitted({"x": [True], "same": [True], "heads": [True]})) == pytest.approx(2 / 3)
    with pytest.raises(ZeroDivisionError):
        prob(fitted({"x": [True], "same": [False], "heads": [True]}))


def test_complete_records_give_the_dirichlet_multinomial_marginal_likelihood():
    # R's datasets::Titanic (R. J. M. Dawson, 1995): the people aboard by class, sex, age
    # and survival.
    counts = np.array([0, 0, 35, 0, 0, 0, 17, 0, 118, 154, 387, 670, 4, 13, 89, 3,
                       5, 11, 13, 0, 1, 13, 14, 0, 57, 14, 75, 192, 140, 80, 76, 20]
                      ).reshape(2, 2, 2, 4).transpose(3, 2, 1, 0)

    classes, sexes, ages = ("1st", "2nd", "3rd", "Crew"), ("Male", "Female"), ("Child", "Adult")

    class Class(Enum):
        elements = classes

    class Sex(Enum):
        elements = sexes

    class Age(Enum):
        elements = ages

    titanic: dict[str, list] = {"cls": [], "sex": [], "age": [], "survived": [], "n": []}
    for c, s, a, v in itertools.product(range(4), range(2), range(2), range(2)):
        if counts[c, s, a, v]:
            for name, value in zip(titanic, (classes[c], sexes[s], ages[a], bool(v),
                                             int(counts[c, s, a, v]))):
                titanic[name].append(value)

    @PP
    def survival(cls: Class, sex: Sex, age: Age,
                 table: Probabilities[Bool, Class, Sex, Age]) -> Bool:
        survived = Bool.cpt(table)(cls, sex, age)
        return survived

    @PP
    def evidence() -> Bool:
        table = Bool.cpt_prior([Class, Sex, Age], 1)
        survival.given(titanic, count="n")(table)
        return Bool.cpt(table)("3rd", "Female", "Adult")

    # Closed form: the sum over the rows of log B(1 + survived, 1 + died) - log B(1, 1).
    assert _total(evidence) == pytest.approx(-1081.4118, abs=1e-4)
    assert prob(evidence, method="exact") == pytest.approx(77 / 167, rel=1e-14)


def test_given_of_a_dpp_is_the_likelihood_of_its_inputs():
    @DPP
    def noisy(kind: Tri, fair: Bool) -> Bool:
        flipped = fair.match({True: flip(0.5), False: kind.match(
            {"a": flip(0.9), "b": flip(0.2), "c": flip(0.6)})})
        return flipped

    records = {"kind": ["a", "a", "b", "c"], "flipped": [True, True, False, None]}
    likelihood = noisy.given(records)
    assert isinstance(likelihood, DPP)
    array, log_scale = likelihood.matrix()
    weights = np.asarray(array).ravel() * math.exp(log_scale)
    np.testing.assert_allclose(weights, [0.9 * 0.9 * 0.8, 0.5 ** 3], rtol=1e-14)


def test_kept_records_equal_the_loop_of_observe_calls():
    # The kind is left out of some records: the colour then reads every row of the table.
    @PP
    def latent(t: Tables) -> tuple[Tri, Bool, Colour]:
        kind = Tri.uniform()
        lucky, colour = answer(kind, t)
        return kind, lucky, colour

    records = [{"kind": None, "lucky": True, "colour": "green"},
               {"kind": "a", "lucky": True, "colour": "blue"},
               {"kind": None, "lucky": True, "colour": "green"},
               {"kind": None, "lucky": False, "colour": "red"}]

    @PP
    def by_given() -> Colour:
        t = _tables()
        latent.given(records)(t)
        return answer("c", t)[1]

    @PP
    def by_loop() -> Colour:
        t = _tables()
        for record in records:
            kind, lucky, colour = latent(t)
            for value, result in ((record["kind"], kind), (record["lucky"], lucky),
                                  (record["colour"], colour)):
                if value is not None:
                    observe(result == value)
        return answer("c", t)[1]

    looped = probability_mass_function(by_loop, method="exact")
    found = probability_mass_function(by_given, method="exact")
    # By hand: the chance is Beta(5, 4) after three lucky records and one not; row a is
    # Dirichlet(1, 2, 2) after its blue, and the two green records of unknown kind weigh
    # (g_a + g_b + g_c)**2 / 9, g_k the green of row k; so the third row's colour is red
    # with 13/60, green with 17/30, and the answer red with 5/9 * 13/60 + 4/9.
    closed = {"red": 61 / 108, "green": 17 / 54, "blue": 13 / 108}
    for element in COLOURS:
        assert found[element] == pytest.approx(closed[element], rel=1e-12)
        assert looped[element] == pytest.approx(closed[element], rel=1e-12)
    assert _total(by_given) == pytest.approx(_total(by_loop), rel=1e-12)

    @PP
    def red() -> Bool:
        t = _tables()
        latent.given(records)(t)
        return answer("c", t)[1] == "red"

    estimate = prob(red, method="batched", rel_err=0.05, seed=0)
    assert estimate.low <= 61 / 108 <= estimate.high
