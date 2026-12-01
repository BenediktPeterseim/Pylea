"""Choices between structures: a variable drawn with numbers chooses which table a draw
reads, and rule 2 updates the tables for each of its values, so that the posterior
probability of each structure is its exact marginal likelihood."""
import itertools
import re
from typing import NamedTuple

import numpy as np
import pytest
from scipy.special import betaln

from pylea import (PP, Bool, Enum, Probabilities, Probability, distribution, flip, observe,
                   prob, probability_mass_function)

# R's datasets::Titanic (R. J. M. Dawson, 1995): the people aboard by class, sex, age and
# survival.
COUNTS = np.array([0, 0, 35, 0, 0, 0, 17, 0, 118, 154, 387, 670, 4, 13, 89, 3,
                   5, 11, 13, 0, 1, 13, 14, 0, 57, 14, 75, 192, 140, 80, 76, 20]
                  ).reshape(2, 2, 2, 4).transpose(3, 2, 1, 0)        # class, sex, age, survived
CLASSES, SEXES, AGES = ("1st", "2nd", "3rd", "Crew"), ("Male", "Female"), ("Child", "Adult")
STRUCTURES = ("class, sex, age", "sex, age", "class, sex")


class Class(Enum):
    elements = CLASSES


class Sex(Enum):
    elements = SEXES


class Age(Enum):
    elements = AGES


class Parents(Enum):
    elements = STRUCTURES


TITANIC: dict[str, list] = {"cls": [], "sex": [], "age": [], "survived": [], "n": []}
for _c, _s, _a, _v in itertools.product(range(4), range(2), range(2), range(2)):
    if COUNTS[_c, _s, _a, _v]:
        for _name, _value in zip(TITANIC, (CLASSES[_c], SEXES[_s], AGES[_a], bool(_v),
                                           int(COUNTS[_c, _s, _a, _v]))):
            TITANIC[_name].append(_value)


class Tables(NamedTuple):
    by_all: Probabilities[Bool, Class, Sex, Age]
    by_sex_and_age: Probabilities[Bool, Sex, Age]
    by_class_and_sex: Probabilities[Bool, Class, Sex]


@PP
def survival(cls: Class, sex: Sex, age: Age, s: Parents, t: Tables) -> Bool:
    survived = s.match({"class, sex, age": Bool.cpt(t.by_all)(cls, sex, age),
                        "sex, age": Bool.cpt(t.by_sex_and_age)(sex, age),
                        "class, sex": Bool.cpt(t.by_class_and_sex)(cls, sex)})
    return survived


RECORDS = survival.given(TITANIC, count="n")


def _tables() -> Tables:
    return Tables(Bool.cpt_prior([Class, Sex, Age], 1), Bool.cpt_prior([Sex, Age], 1),
                  Bool.cpt_prior([Class, Sex], 1))


def _closed_form() -> tuple[np.ndarray, list[float]]:
    """The posterior probability of each structure, by Beta function quotients per row,
    and the probability that a third-class adult woman survived under each."""
    parents = [(0, 1, 2), (1, 2), (0, 1)]
    logs, predictive = [], []
    for kept in parents:
        dropped = tuple(i for i in range(3) if i not in kept)
        rows = COUNTS.sum(axis=dropped) if dropped else COUNTS
        logs.append(sum(betaln(1 + y, 1 + n) - betaln(1, 1)
                        for n, y in rows.reshape(-1, 2)))
        n, y = rows[tuple((2, 1, 1)[i] for i in kept)]
        predictive.append((1 + y) / (2 + n + y))
    logs_array = np.array(logs)
    posterior = np.exp(logs_array - logs_array.max())
    return posterior / posterior.sum(), predictive


def test_the_posterior_of_each_structure_is_its_exact_marginal_likelihood():
    @PP
    def structure() -> Parents:
        s = Parents.uniform()
        RECORDS(s, _tables())
        return s

    posterior, _ = _closed_form()
    found = probability_mass_function(structure, method="exact")
    for name, p in zip(STRUCTURES, posterior):
        assert found[name] == pytest.approx(p, rel=1e-9)
    # 1, 9.8654e-38 and 2.29688e-10: the records are absorbed for each structure, leaving
    # factors over the choice and no call of a record.
    assert found["sex, age"] == pytest.approx(9.8654e-38, rel=1e-4)
    assert len(re.findall(r"\bf\d+\(", str(structure.eliminated()))) == 1


def test_the_predictive_probability_averages_over_structures():
    @PP
    def predictive() -> Bool:
        s = Parents.uniform()
        t = _tables()
        RECORDS(s, t)
        return survival("3rd", "Female", "Adult", s, t)

    posterior, under = _closed_form()
    expected = float(np.dot(posterior, under))
    assert prob(predictive, method="exact") == pytest.approx(expected, rel=1e-12)
    assert expected == pytest.approx(0.461078, abs=1e-6)


class Flips(NamedTuple):
    first: Probability
    second: Probability


@PP
def coin(chooser: Bool, f: Flips) -> Bool:
    heads = chooser.match({True: flip(f.first), False: flip(f.second)})
    return heads


def test_a_parameter_whose_update_depends_on_a_choice_equals_integration():
    records = {"heads": [True, True, False, True, True]}

    @PP
    def twice() -> Bool:
        chooser = flip(0.3)
        f = Flips(Probability.beta(2, 3), Probability.beta(1, 1))
        coin.given(records)(chooser, f)
        return flip(f.first) & flip(f.first)       # degree 2: a rule of two points

    # Given the first coin chosen, Beta(2, 3) becomes Beta(6, 4), and the records have
    # probability B(6, 4) / B(2, 3); given the second, the first stays Beta(2, 3) and the
    # records have probability B(5, 2) / B(1, 1).
    first = 0.3 * np.exp(betaln(6, 4) - betaln(2, 3))
    second = 0.7 * np.exp(betaln(5, 2) - betaln(1, 1))
    squared = (first * (6 * 7) / (10 * 11) + second * (2 * 3) / (5 * 6)) / (first + second)
    assert prob(twice, method="exact") == pytest.approx(squared, rel=1e-12)


def test_a_choice_not_available_where_the_parameter_is_drawn_leaves_rule_three():
    records = {"heads": [True, False, True]}

    @PP
    def drawn() -> Flips:
        return Flips(Probability.beta(2, 3), Probability.beta(1, 1))

    @PP
    def elsewhere() -> Bool:
        f = drawn()
        chooser = flip(0.3)
        coin.given(records)(chooser, f)
        return chooser

    # The choice is drawn after, and outside, the call drawing the parameters: rule 2 does
    # not update them per choice, and rule 3 gives the same answer.
    first = 0.3 * np.exp(betaln(4, 4) - betaln(2, 3))
    second = 0.7 * np.exp(betaln(3, 2) - betaln(1, 1))
    assert prob(elsewhere, method="exact") == pytest.approx(first / (first + second),
                                                              rel=1e-12)


def test_engine_two_draws_choosing_variables_from_their_exact_posterior():
    # A fiftieth of each count, so that every structure keeps some posterior probability.
    small = {name: list(values) for name, values in TITANIC.items()}
    small["n"] = [n // 50 for n in small["n"]]
    records = survival.given(small, count="n")

    @PP
    def woman() -> Probability:
        s = Parents.uniform()
        t = _tables()
        records(s, t)
        return prob(survival, "3rd", "Female", "Adult", s, t)  # pyright: ignore[reportReturnType]

    counts = COUNTS // 50
    logs, cells = [], []
    for kept in [(0, 1, 2), (1, 2), (0, 1)]:
        dropped = tuple(i for i in range(3) if i not in kept)
        rows = counts.sum(axis=dropped) if dropped else counts
        logs.append(sum(betaln(1 + y, 1 + n) - betaln(1, 1) for n, y in rows.reshape(-1, 2)))
        cells.append(rows[tuple((2, 1, 1)[i] for i in kept)])
    posterior = np.exp(np.array(logs) - max(logs))
    posterior /= posterior.sum()

    def mixture(x: float) -> float:
        from scipy.stats import beta
        return float(sum(w * beta(1 + y, 1 + n).cdf(x) for w, (n, y) in zip(posterior, cells)))

    found = distribution(woman, abs_err=0.02, seed=0)
    for x in (0.3, 0.45, 0.6, 0.75):
        estimate = found.cdf(x)
        assert estimate.low <= mixture(x) <= estimate.high


@PP
def learnt() -> tuple[Parents, Tables]:
    s = Parents.uniform()
    t = _tables()
    RECORDS(s, t)
    return s, t


def test_a_choosing_variable_a_call_returns_is_followed():
    @PP
    def woman() -> Probability:
        s, t = learnt()
        return prob(survival, "3rd", "Female", "Adult", s, t)  # pyright: ignore[reportReturnType]

    # The structure with every parent has posterior probability 1 - 2.3e-10, under which
    # the probability is Beta(77, 90).
    from scipy.stats import beta
    found = distribution(woman, abs_err=0.02, seed=0)
    for x in (0.4, 0.46, 0.52):
        estimate = found.cdf(x)
        assert estimate.low <= beta(77, 90).cdf(x) <= estimate.high


# A choosing variable in a call standing for several calls: a record occurring several
# times, or a call with a discrete interface, which calls share.


def test_a_choosing_variable_of_a_repeated_record_is_a_variable_per_occurrence():
    @PP
    def visit(k: Bool, phi: Probability) -> tuple[Bool, Bool, Bool]:
        s = flip(0.5)
        theta = Probability.beta(2, 1)
        y = s.match({True: flip(theta), False: Bool.const(True)})
        v = s | k
        z = flip(phi)
        return y, v, z

    @PP
    def visits() -> Bool:
        k = flip(0.5)
        phi = Probability.beta(1, 1)
        visit.given({"y": [True], "v": [True], "z": [True], "n": [3]}, count="n")(k, phi)
        return k

    # Per occurrence, k = 1 weighs 0.5 * 2/3 + 0.5 = 5/6 and k = 0 weighs 0.5 * 2/3 = 1/3.
    expected = (5 / 6) ** 3 / ((5 / 6) ** 3 + (1 / 3) ** 3)
    assert prob(visits, method="exact") == pytest.approx(expected, rel=1e-14)
    for seed in range(2):
        estimate = prob(visits, method="batched", rel_err=0.01, seed=seed)
        assert estimate.low <= expected <= estimate.high


def test_a_parameter_of_a_repeated_record_updated_per_choice_is_one_per_occurrence():
    @PP
    def visit(t: Bool, phi: Probability) -> Bool:
        q = Probability.beta(2, 1)
        y = t.match({True: flip(q), False: flip(phi)})
        return y

    @PP
    def visits() -> Bool:
        t = flip(0.5)
        phi = Probability.beta(1, 1)
        visit.given({"y": [True], "n": [3]}, count="n")(t, phi)
        return t

    # t = 1: each occurrence draws its own q, of mean 2/3; t = 0: E[phi**3] = 1/4.
    expected = (2 / 3) ** 3 / ((2 / 3) ** 3 + 1 / 4)
    assert prob(visits, method="exact") == pytest.approx(expected, rel=1e-14)
    for seed in range(2):
        estimate = prob(visits, method="batched", rel_err=0.01, seed=seed)
        assert estimate.low <= expected <= estimate.high


def test_a_choosing_variable_of_a_shared_call_leaves_its_observations_as_weights():
    @PP
    def chosen() -> Bool:
        t1, t2 = Probability.beta(2, 1), Probability.beta(1, 2)
        s = flip(0.3)
        y = s.match({True: flip(t1), False: flip(t2)})
        observe(y)
        return s

    @PP
    def agreeing() -> Bool:
        phi = Probability.beta(1, 1)
        k = chosen()
        observe(k.match({True: flip(phi), False: ~flip(phi)}))
        return flip(phi)

    # P(s) = 0.3 * 2/3 / (0.3 * 2/3 + 0.7 * 1/3) = 6/13, so phi has likelihood
    # 6/13 phi + 7/13 (1 - phi) and posterior mean (2 * 6/13 + 7/13) / 3.
    expected = 19 / 39
    assert prob(agreeing, method="exact") == pytest.approx(expected, rel=1e-14)
    estimate = prob(agreeing, method="batched", rel_err=0.01, seed=0)
    assert estimate.low <= expected <= estimate.high


def test_a_choosing_variable_drawn_after_a_reader_of_the_parameter_it_updates():
    @PP
    def late() -> Bool:
        theta = Probability.beta(1, 1)
        x = flip(theta)
        s = flip(0.5)
        y = s.match({True: flip(theta), False: Bool.const(True)})
        observe(y)
        return x

    # (0.5 E[theta**2] + 0.5 E[theta]) / (0.5 E[theta] + 0.5) = (1/6 + 1/4) / (3/4).
    expected = 5 / 9
    assert prob(late, method="exact") == pytest.approx(expected, rel=1e-14)
    estimate = prob(late, method="batched", rel_err=0.01, seed=0)
    assert estimate.low <= expected <= estimate.high


def test_a_term_reading_a_choosing_variable_of_a_repeated_record_equals_integration():
    @PP
    def event(s: Bool, mu: Probability) -> Bool:
        a = s.match({True: flip(mu), False: flip(0.2)})
        return a

    @PP
    def visit(phi: Probability) -> Bool:
        s = flip(0.5)
        theta = Probability.beta(2, 1)
        y = s.match({True: flip(theta), False: Bool.const(True)})
        p = prob(event, s, phi)
        seen = y & flip(p)  # pyright: ignore[reportArgumentType]
        return seen

    @PP
    def visits() -> Bool:
        phi = Probability.beta(1, 1)
        visit.given({"seen": [True], "n": [2]}, count="n")(phi)
        return flip(phi)

    # Each occurrence has likelihood L = 0.5 E[theta] phi + 0.5 * 0.2 = phi / 3 + 0.1, and
    # E[phi L**2] / E[L**2] under Beta(1, 1) is (1/36 + 1/45 + 0.005) / (1/27 + 1/30 + 0.01).
    expected = (1 / 36 + 1 / 45 + 0.005) / (1 / 27 + 1 / 30 + 0.01)
    for seed in range(2):
        estimate = prob(visits, method="batched", rel_err=0.01, seed=seed)
        assert estimate.low <= expected <= estimate.high
