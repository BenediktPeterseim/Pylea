"""`importance`: the measures from one backward pass against separate queries of the DPP
with each variable set."""
import re

import numpy as np
import pytest

from pylea import DPP, Bool, Enum, at_least, flip, importance, observe, prob
from test.syntax.helpers import RandomModel


def _fault_tree(seed: int):
    """A random fault tree with its basic events and gates bound to names."""
    rng = np.random.default_rng(seed)
    probabilities = rng.uniform(0.01, 0.3, size=6)
    kinds = rng.choice(["and", "or", "vote"], size=4)
    picks = [rng.choice(6 + g, size=3, replace=False) for g in range(4)]

    @DPP
    def tree() -> Bool:
        events = {f"e{i}": flip(float(p)) for i, p in enumerate(probabilities)}
        pool = list(events.values())
        gates = {}
        for g, (kind, (a, b, c)) in enumerate(zip(kinds, picks)):
            x, y, z = pool[a], pool[b], pool[c]
            gates[f"g{g}"] = (x & y if kind == "and" else x | y if kind == "or"
                              else at_least(2, [x, y, z]))
            pool.append(gates[f"g{g}"])
        return pool[-1] | pool[-2]

    return tree


def _check_against_queries(f, names) -> None:
    """Every measure of every name against separate exact queries; a name whose setting
    the observations make impossible must be refused, naming it and the value, and so
    must an event of probability 0."""
    if float(prob(f, method="exact")) == 0.0:
        with pytest.raises(ValueError, match="the event has probability 0"):
            importance(f, *names, method="exact")
        return
    possible = []
    for name in names:
        for value in (True, False):
            try:
                prob(f.do({name: value}), method="exact")
            except ZeroDivisionError:
                with pytest.raises(ValueError,
                                   match=re.escape(f"setting {name!r} to {value} makes")):
                    importance(f, name, method="exact")
                break
        else:
            possible.append(name)
    table = importance(f, *possible, method="exact")
    p = float(prob(f, method="exact"))
    for name in possible:
        k1 = float(prob(f.do({name: True}), method="exact"))
        k0 = float(prob(f.do({name: False}), method="exact"))
        row = table[name]
        assert row.if_true == pytest.approx(k1, rel=1e-10, abs=1e-15)
        assert row.if_false == pytest.approx(k0, rel=1e-10, abs=1e-15)
        assert row.birnbaum == pytest.approx(k1 - k0, rel=1e-9, abs=1e-14)
        assert row.raw == pytest.approx(k1 / p, rel=1e-10)
        if k0 > 0:
            assert row.rrw == pytest.approx(p / k0, rel=1e-10)
        assert row.fussell_vesely == pytest.approx(1 - k0 / p, rel=1e-9, abs=1e-12)


def test_the_backward_pass_equals_separate_do_queries():
    for seed in range(15):
        tree = _fault_tree(seed)
        _check_against_queries(tree, list(importance(tree)))


def test_names_through_calls_equal_separate_do_queries():
    checked = 0
    for seed in range(40):
        model = RandomModel(seed, levels=3, steps=4)
        deep = [n for n, _ in model.names() if "/" in n]
        if not deep:
            continue
        inner = model.dpp()

        @DPP
        def top() -> Bool:
            result = inner(flip(0.3))
            return result

        _check_against_queries(top, [f"result/{name}" for name in deep[:3]])
        checked += 1
    assert checked > 10


def test_for_coin_flips_the_measures_equal_their_conditional_definitions():
    tree = _fault_tree(3)
    table = importance(tree)
    for name in [n for n in table if n.startswith("events")]:
        @DPP
        def joint() -> tuple[Bool, Bool]:
            top, x = tree.make_output(name)()
            return top, x

        m = joint.distribution()            # patterns (top, x), top most significant
        p = m[2] + m[3]
        given_true, given_false = m[3] / (m[1] + m[3]), m[2] / (m[0] + m[2])
        assert table[name].birnbaum == pytest.approx(given_true - given_false, rel=1e-9)
        assert table[name].raw == pytest.approx(given_true / p, rel=1e-9)
        assert table[name].fussell_vesely == pytest.approx(1 - given_false / p, rel=1e-9)


def test_for_a_gate_the_measures_are_those_of_setting_it():
    @DPP
    def cooling_fails() -> Bool:
        power = flip(0.001)
        pump_a = power | flip(0.01)
        pump_b = power | flip(0.01)
        return pump_a & pump_b

    row = importance(cooling_fails, "pump_a")["pump_a"]
    assert row.if_true == pytest.approx(prob(cooling_fails.do(pump_a=True)), rel=1e-12)

    @DPP
    def given_pump_a() -> Bool:
        fails, pump_a = cooling_fails.make_output("pump_a")()
        observe(pump_a)
        return fails

    assert row.if_true < 0.5 * prob(given_pump_a)     # conditioning raises it far more


def test_fussell_vesely_approaches_the_minimal_cut_set_value_as_probabilities_fall():
    gaps = []
    for scale in (1e-1, 1e-2, 1e-3):
        pa, pb, pc, pd = 2 * scale, 3 * scale, 5 * scale, 4 * scale * scale

        @DPP
        def top() -> Bool:
            a, b, c, d = flip(pa), flip(pb), flip(pc), flip(pd)
            return (a & b) | (a & c) | d

        cut_sets = pa * pb + pa * pc
        by_cut_sets = cut_sets / (cut_sets + pd)
        gaps.append(abs(importance(top, "a")["a"].fussell_vesely - by_cut_sets))
    assert gaps[0] > gaps[1] > gaps[2]
    assert gaps[2] < 1e-2


def test_with_observations_the_measures_are_normalised():
    @DPP
    def alarm_rang() -> Bool:
        burglary = flip(0.01)
        earthquake = flip(0.02)
        alarm = burglary & flip(0.95) | earthquake & flip(0.3)
        observe(alarm | flip(0.001))
        return burglary

    _check_against_queries(alarm_rang, ["earthquake", "alarm"])


def test_a_setting_that_makes_the_observations_impossible_raises():
    @DPP
    def seen() -> Bool:
        signal = flip(0.4)
        observe(signal)
        return flip(0.5) | signal

    with pytest.raises(ValueError, match="setting 'signal' to False makes the "
                                         "observations impossible"):
        importance(seen, "signal")


@pytest.mark.slow
def test_sampled_measures_contain_the_exact_ones():
    tree = _fault_tree(5)
    exact = importance(tree, method="exact")
    sampled = importance(tree, method="smc", rel_err=0.05, seed=3)
    for name in exact:
        for measure in ("if_true", "if_false", "birnbaum", "raw", "fussell_vesely"):
            got = getattr(sampled[name], measure)
            assert got.low <= getattr(exact[name], measure) <= got.high, (name, measure)


def test_a_small_memory_budget_gives_the_same_measures(monkeypatch):
    import pylea.eval.adjoint as adjoint

    tree = _fault_tree(7)
    before = importance(tree)
    monkeypatch.setattr(adjoint, "MAX_TENSOR_ENTRIES", 0)
    after = importance(tree)
    for name in before:
        assert after[name] == before[name]


def test_without_names_every_bool_of_the_main_body_is_measured_in_body_order():
    class Weather(Enum):
        elements = ("dry", "rain", "snow")

    @DPP
    def late() -> Bool:
        traffic = flip(0.3)
        today = Weather.uniform()
        snow = today == "snow"
        same = traffic                      # a second name of `traffic`
        cold = flip(0.2)
        return (snow & cold) | same

    assert list(importance(late)) == ["traffic", "snow", "cold"]


def test_the_table_prints_one_row_per_name():
    tree = _fault_tree(1)
    table = importance(tree)
    lines = str(table).splitlines()
    assert lines[0].split(" | ")[1:] == ["Birnbaum", "  RAW", "  RRW", "Fussell-Vesely"] \
        or [cell.strip() for cell in lines[0].split("|")] == ["name", "Birnbaum", "RAW",
                                                               "RRW", "Fussell-Vesely"]
    assert len(lines) == 2 + len(table)
    assert [line.split("|")[0].strip() for line in lines[2:]] == list(table)
    assert repr(table) == f"<ImportanceTable of {len(table)} variables>"


def test_a_name_of_a_variable_that_is_not_a_bool_raises():
    class Weather(Enum):
        elements = ("dry", "rain", "snow")

    @DPP
    def late() -> Bool:
        today = Weather.uniform()
        return today == "snow"

    with pytest.raises(TypeError, match="'today' is a Weather"):
        importance(late, "today")

    @DPP
    def gate(x: Bool) -> Bool:
        return x & flip(0.5)

    with pytest.raises(ValueError, match="needs a DPP without inputs"):
        importance(gate)


def test_the_exact_engine_under_a_deadline_gives_the_same_measures():
    """The deadline moves the work into a subprocess, whose contraction tree may differ,
    so the two agree to rounding."""
    tree = _fault_tree(2)
    within = importance(tree, method="exact", max_time=120)
    here = importance(tree)
    assert list(within) == list(here)
    for name in here:
        assert within[name] == pytest.approx(here[name], rel=1e-12)


def test_measures_keep_probabilities_too_small_for_float64_apart():
    @DPP
    def guarded() -> Bool:
        x = flip(0.5)
        observe(x | (flip(1e-200) & flip(1e-200)))   # with x false, 1e-400: not impossible
        return x | flip(0.25)

    row = importance(guarded, "x", method="exact")["x"]
    assert row.if_false == pytest.approx(prob(guarded.do(x=False), method="exact"),
                                         rel=1e-12)

    @DPP
    def rare() -> Bool:
        x = flip(1e-200)
        return x | (flip(1e-200) & flip(1e-200))     # P about 1e-200, K(false) 1e-400

    assert importance(rare, "x", method="exact")["x"].rrw == pytest.approx(1e200, rel=1e-9)


def test_without_names_a_variable_assembled_without_a_step_is_left_out():
    class Three(Enum):
        elements = ("a", "b", "c")

    @DPP
    def picked() -> Bool:
        choice = Three.uniform()
        bit = choice.bits()[0]              # one bit of `choice`, made by no step of its own
        cold = flip(0.3)
        return bit | cold

    assert list(importance(picked)) == ["cold"]
