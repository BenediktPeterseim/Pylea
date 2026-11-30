"""Records: a `typing.NamedTuple` annotation stands for one input or output per field.
Annotations are text here, as under ``from __future__ import annotations`` in user code."""
from __future__ import annotations

from typing import NamedTuple

import pytest

from pylea import DPP, PP, Bool, Enum, flip, prob


class Pumps(NamedTuple):
    a: Bool
    b: Bool


def test_a_namedtuple_annotation_declares_one_input_or_output_per_field():
    @DPP
    def both(pumps: Pumps, power: Bool) -> Bool:
        return (pumps.a | power) & (pumps.b | power)

    @DPP
    def draw() -> Pumps:
        return Pumps(a=flip(0.1), b=flip(0.2))

    assert both.input_types() == (Bool, Bool, Bool)
    assert both.parameter_names() == ("pumps", "power")
    assert both._input_names() == ("pumps.a", "pumps.b", "power")
    assert repr(both) == "<DPP both(pumps: Pumps, power: Bool) -> Bool>"
    assert repr(draw) == "<DPP draw() -> Pumps>"
    assert draw.output_types() == (Bool, Bool)

    @DPP
    def plant() -> Bool:
        drawn = draw()
        assert isinstance(drawn, Pumps)
        return both(drawn, flip(0.001))

    assert float(prob(plant)) == pytest.approx(0.1 * 0.2 + 0.001 * (1 - 0.1 * 0.2))
    assert float(prob(both, Pumps._make((True, False)), False)) == 0.0
    assert float(prob(both, Pumps._make((True, True)), False)) == 1.0


def test_fields_of_a_record_input_have_names_and_labels():
    @PP
    def both(pumps: Pumps) -> Bool:
        together = pumps.a & pumps.b
        return together

    assert list(both.names()) == ["pumps.a", "pumps.b", "pumps[0]", "pumps[1]", "together"]
    assert str(both).splitlines()[1] == "def both(pumps: Pumps) -> Bool:"
    assert "together = pumps.a & pumps.b" in str(both)


def test_a_record_holding_a_record_is_flattened_in_order():
    class Plant(NamedTuple):
        pumps: Pumps
        power: Bool

    @DPP
    def failed(plant: Plant) -> Bool:
        return (plant.pumps.a & plant.pumps.b) | plant.power

    assert failed._input_names() == ("plant.pumps.a", "plant.pumps.b", "plant.power")
    assert float(prob(failed, Plant._make((Pumps._make((True, True)), False)))) == 1.0


def test_a_record_defined_where_the_definition_is_made_is_looked_up():
    class Weather(Enum):
        elements = ("dry", "rain")

    class Day(NamedTuple):
        weather: Weather
        late: Bool

    @DPP
    def wet(day: Day) -> Bool:
        return (day.weather == "rain") | day.late

    assert wet.input_types() == (Weather, Bool)


def test_a_record_parameter_given_anything_but_its_class_raises():
    @DPP
    def both(pumps: Pumps) -> Bool:
        return pumps.a & pumps.b

    with pytest.raises(TypeError, match=r"argument 1 \(pumps\) must be a Pumps, the record "
                                        r"of its fields; got tuple"):
        prob(both, (True, True))


def test_a_returned_record_must_agree_with_the_annotation():
    class Other(NamedTuple):
        a: Bool
        b: Bool

    with pytest.raises(TypeError, match="returns"):
        @DPP
        def draw() -> Pumps:
            return Other(flip(0.5), flip(0.5))  # type: ignore[return-value]


def test_transformations_keep_record_parameters():
    @DPP
    def both(pumps: Pumps) -> Bool:
        either = pumps.a | flip(0.1)
        return either & pumps.b

    opened = both.make_input("either")
    assert repr(opened) == "<DPP both(pumps: Pumps, either: Bool) -> Bool>"
    assert float(prob(opened, Pumps._make((False, True)), True)) == 1.0
    assert repr(both.simplified()) == "<DPP both(pumps: Pumps) -> Bool>"
