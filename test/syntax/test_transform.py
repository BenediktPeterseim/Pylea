"""`make_output`, `make_input` and `do`, against the brute-force semantics of
`pylea.ir.reference` on random DPPs with named variables, and on the cooling system."""
import numpy as np
import pytest

from pylea import DPP, Bool, Enum, at_least, flip, observe, prob
from pylea.ir.program import validate
from pylea.ir.reference import semantics
from test.syntax.helpers import RandomModel

SEEDS = range(150)


def _semantics(f) -> np.ndarray:
    validate(f.program())
    return semantics(f.program())


def _models():
    """Random models with at least one call, so that names reach into a call."""
    for seed in SEEDS:
        model = RandomModel(seed, levels=3, steps=4)
        if any("/" in name for name, _ in model.names()):
            yield seed, model


def _pick(model: RandomModel, seed: int, flips_only: bool = False) -> str:
    """A name of a variable of `model` through as many calls as any has, chosen by
    `seed`."""
    names = [n for n, p in model.names() if p is not None or not flips_only]
    deepest = max(n.count("/") for n in names)
    deep = [n for n in names if n.count("/") == deepest]
    return deep[seed % len(deep)]


@DPP
def cooling_fails() -> Bool:
    power = flip(0.001)
    pump_a = power | flip(0.01)
    pump_b = power | flip(0.01)
    sensors = [flip(0.02) for _ in range(3)]
    return (pump_a & pump_b) | at_least(2, *sensors)


def test_discarding_the_new_output_gives_the_original_semantics():
    for seed, model in _models():
        f = model.dpp()
        name = _pick(model, seed)
        exposed = _semantics(f.make_output(name))
        rows, columns = exposed.shape
        np.testing.assert_allclose(exposed.reshape(rows // 2, 2, columns).sum(axis=1),
                                   _semantics(f), rtol=1e-12, atol=1e-15)


def test_an_opened_coin_flip_integrated_against_its_probability_gives_the_original():
    checked = 0
    for seed, model in _models():
        flips = dict((n, p) for n, p in model.names() if p is not None)
        if not flips:
            continue
        name = _pick(model, seed, flips_only=True)
        opened = _semantics(model.dpp().make_input(name))
        p = flips[name]
        # The new input is the last, least significant, bit of the column index.
        integrated = (1 - p) * opened[:, 0::2] + p * opened[:, 1::2]
        np.testing.assert_allclose(integrated, _semantics(model.dpp()), rtol=1e-12,
                                   atol=1e-15)
        checked += 1
    assert checked > 10


def test_do_equals_the_program_written_with_the_constant():
    for seed, model in _models():
        name = _pick(model, seed)
        value = bool(seed % 2)
        np.testing.assert_allclose(_semantics(model.dpp().do({name: value})),
                                   _semantics(model.dpp({name: value})),
                                   rtol=1e-12, atol=1e-15)

    @DPP
    def pump_a_failed() -> Bool:
        power = flip(0.001)
        pump_a = Bool.const(True)
        pump_b = power | flip(0.01)
        sensors = [flip(0.02) for _ in range(3)]
        return (pump_a & pump_b) | at_least(2, *sensors)

    assert prob(cooling_fails.do(pump_a=True)) == pytest.approx(prob(pump_a_failed),
                                                                rel=1e-12)
    assert round(prob(pump_a_failed), 6) == 0.012161


def test_conditioning_differs_from_setting_where_a_cause_is_shared():
    @DPP
    def given_pump_a_failed() -> Bool:
        fails, pump_a = cooling_fails.make_output("pump_a")()
        observe(pump_a)
        return fails

    assert round(prob(given_pump_a_failed), 6) == 0.101147
    assert round(prob(cooling_fails.do(pump_a=True)), 6) == 0.012161


def test_opening_a_variable_in_one_call_leaves_the_other_calls_unchanged():
    @DPP
    def pump() -> Bool:
        motor = flip(0.1)
        return motor | flip(0.05)

    @DPP
    def plant() -> Bool:
        a = pump()
        b = pump()
        return a & b

    @DPP
    def written_out() -> Bool:
        a = Bool.const(True) | flip(0.05)
        b = pump()
        return a & b

    changed = plant.do({"a/motor": True})
    assert prob(changed) == pytest.approx(prob(written_out), rel=1e-12)
    main = changed.program().main
    first, second = main.ops[0].callee, main.ops[1].callee
    assert isinstance(second, int) and first != second  # a copy for the first call only
    assert changed.program().bodies[second] == pump.program().main


def test_transformations_compose():
    for seed, model in _models():
        names = [n for n, _ in model.names()]
        main = [n for n in names if "/" not in n]
        first, second = main[seed % len(main)], _pick(model, seed)
        if first == second:
            continue
        f = model.dpp()
        both = f.do({first: True}).do({second: False})
        np.testing.assert_allclose(
            _semantics(both),
            _semantics(model.dpp({first: True, second: False})), rtol=1e-12, atol=1e-15)
        assert list(both.names()) == list(f.names())
        exposed = f.do({first: True}).make_output(second)
        rows, columns = _semantics(exposed).shape
        np.testing.assert_allclose(
            _semantics(exposed).reshape(rows // 2, 2, columns).sum(axis=1),
            _semantics(f.do({first: True})), rtol=1e-12, atol=1e-15)


def test_a_name_through_a_call_after_a_set_variable_still_reaches_the_call():
    @DPP
    def pump() -> Bool:
        motor = flip(0.1)
        return motor | flip(0.05)

    @DPP
    def plant() -> Bool:
        power = flip(0.01)              # a constant is inserted after this step by `do`
        a = pump()
        return power | a

    both = plant.do(power=False).do({"a/motor": True})
    assert prob(both) == 1.0
    assert prob(plant.do(power=False).make_input("a/motor"), False) == pytest.approx(0.05)


def test_the_original_dpp_is_unchanged():
    program = cooling_fails.program()
    before = semantics(program)
    cooling_fails.do(pump_a=True).make_output("power").make_input("sensors[1]")
    assert cooling_fails.program() is program
    np.testing.assert_array_equal(semantics(cooling_fails.program()), before)


def test_new_inputs_and_outputs_have_the_variables_types_and_names():
    class Weather(Enum):
        elements = ("dry", "rain", "snow")

    @DPP
    def outing(cold: Bool) -> Bool:
        today = Weather.random({"dry": 0.5, "rain": 0.3, "snow": 0.2})
        late = (today == "snow") | cold
        return late

    exposed = outing.make_output("today")
    assert exposed.output_types() == (Bool, Weather)
    assert exposed._output_names() == ("late", "today")
    opened = outing.make_input("today", "late")
    assert opened.input_types() == (Bool, Weather, Bool)
    assert opened.parameter_names() == ("cold", "today", "late")
    assert repr(opened) == "<DPP outing(cold: Bool, today: Weather, late: Bool) -> Bool>"
    assert prob(opened, False, "dry", True) == 1.0


def test_an_observation_of_an_opened_variable_constrains_the_new_input():
    @DPP
    def seen() -> Bool:
        alarm = flip(0.3)
        observe(alarm)
        return flip(0.5)

    matrix = _semantics(seen.make_input("alarm"))
    assert matrix[:, 0].sum() == 0.0                    # the input False fails the observation
    assert matrix[:, 1].sum() == pytest.approx(1.0)


def test_opening_an_input_raises():
    @DPP
    def gate(x: Bool) -> Bool:
        y = x & flip(0.5)
        return y

    with pytest.raises(ValueError, match="'x' is an input of gate"):
        gate.make_input("x")
    with pytest.raises(ValueError, match="'y' is an input of gate"):
        gate.make_input("y").do(y=True)
    with pytest.raises(ValueError, match="name the same variable"):
        cooling_fails.make_input("power", "power")
    with pytest.raises(TypeError, match="at least one name"):
        cooling_fails.make_output()


def test_do_with_a_value_of_another_type_raises():
    class Weather(Enum):
        elements = ("dry", "rain", "snow")

    @DPP
    def outing() -> Bool:
        today = Weather.uniform()
        return today == "snow"

    with pytest.raises(ValueError, match="do: 'today': 'hail' is not an element"):
        outing.do(today="hail")
    with pytest.raises(ValueError, match="a Bool holds True or False; got 1"):
        cooling_fails.do(power=1)
    with pytest.raises(TypeError, match="is set to a variable"):
        cooling_fails.do(power=outing.output_variables()[0])
    with pytest.raises(TypeError, match="given both in the dict and as a keyword"):
        cooling_fails.do({"power": True}, power=False)


def test_do_takes_a_path_through_calls_as_a_dict_key():
    @DPP
    def train() -> Bool:
        pump = flip(0.01)
        valve = flip(0.02)
        return pump | valve

    @DPP
    def injection() -> Bool:
        trains = {"A": train(), "B": train()}
        return trains["A"] & trains["B"]

    expected = (1.0 - 0.99 * 0.98) * 1.0
    assert prob(injection.do({"trains['A']/pump": True})) == pytest.approx(expected,
                                                                          rel=1e-12)
    assert prob(injection.do({'trains["A"]/pump': True})) == pytest.approx(expected,
                                                                          rel=1e-12)


def test_a_transformed_dpp_can_be_called_and_named_into():
    @DPP
    def pump() -> Bool:
        motor = flip(0.1)
        return motor | flip(0.05)

    stuck = pump.do(motor=True)

    @DPP
    def plant() -> Bool:
        a = stuck()
        return a

    assert list(plant.names("a")) == ["a/motor"]
    assert prob(plant) == 1.0
    assert prob(plant.make_input("a/motor"), False) == pytest.approx(0.05)


def test_the_listing_of_a_transformed_dpp_keeps_its_labels():
    listing = str(cooling_fails.do(power=True)).splitlines()
    assert "    power = flip(0.001)" not in listing
    assert any(line.startswith("    power = ") for line in listing)
    assert any("pump_a = power | " in line for line in listing)


def test_a_variable_assembled_without_a_step_of_its_own_cannot_be_set():
    from pylea import Tuple

    class Colour(Enum):
        elements = ("R", "G", "B")

    class Pair(Tuple):
        types = (Colour, Bool)

    @DPP
    def green() -> Bool:
        colour = Colour.random({"R": 0.5, "G": 0.3, "B": 0.2})
        pair = Pair.of(colour, flip(0.4))       # the bits of `colour` and of the coin flip
        return colour == "G"

    for transformation in (lambda: green.do(pair=("R", True)),
                           lambda: green.make_input("pair")):
        with pytest.raises(ValueError, match="'pair' is assembled from other variables"):
            transformation()
    assert prob(green.do(colour="G")) == 1.0      # the variable it is made of can be set
    assert green.make_output("pair").output_types() == (Bool, Pair)
