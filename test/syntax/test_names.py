"""Names of variables: what `DPP.names` lists and what a name resolves to."""
import sys
import threading
from collections import namedtuple

import pytest

from pylea import DPP, Bool, Enum, at_least, flip, observe
from pylea.syntax import names


def _wires(x) -> tuple[int, ...]:
    return tuple(b.wire for b in x.bits())


def _named(f, name: str):
    """The variable `name` names in `f`."""
    return f._variable_named(name).variable


def test_names_are_the_identifiers_bound_when_the_body_returns():
    @DPP
    def cooling(demand: Bool) -> Bool:
        power = flip(0.001)
        pump = flip(0.01) | power
        return demand & pump

    assert list(cooling.names()) == ["demand", "power", "pump"]
    assert cooling.names()["pump"] is Bool


def test_elements_of_lists_tuples_and_dicts_get_indexed_names():
    Pumps = namedtuple("Pumps", ["a", "b"])

    @DPP
    def plant() -> Bool:
        sensors = [flip(0.1), flip(0.2)]
        events = {"AFW-MDP-FR-B": flip(0.01), ("x", 1): flip(0.02), object(): flip(0.03)}
        pumps = Pumps(flip(0.3), flip(0.4))
        nested = (sensors, {"inner": [pumps.b]})
        return sensors[0] & sensors[1]

    listed = list(plant.names())
    assert listed[:2] == ["sensors[0]", "sensors[1]"]
    assert "events['AFW-MDP-FR-B']" in listed and "events[('x', 1)]" in listed
    assert not any(name.startswith("events[<") for name in listed)   # not a literal key
    assert listed[listed.index("pumps.a"):][:4] == ["pumps.a", "pumps.b", "pumps[0]",
                                                    "pumps[1]"]
    assert "nested[1]['inner'][0]" in listed
    assert _wires(_named(plant, 'events["AFW-MDP-FR-B"]')) == _wires(
        _named(plant, "events['AFW-MDP-FR-B']"))


def test_a_rebound_name_refers_to_its_last_value():
    @DPP
    def relabelled() -> Bool:
        x = flip(0.5)
        first = x
        x = ~x
        return first & x

    assert _wires(_named(relabelled, "x")) != _wires(_named(relabelled, "first"))
    assert relabelled.names()["x"] is Bool


def test_a_variable_bound_to_two_identifiers_has_two_names():
    @DPP
    def aliased() -> Bool:
        pump = flip(0.01)
        same_pump = pump
        return same_pump

    assert _named(aliased, "pump") is _named(aliased, "same_pump")
    assert aliased._output_names() == ("pump",)          # the first name labels it


def test_a_value_only_inside_an_expression_has_no_name():
    @DPP
    def anonymous() -> Bool:
        kept = flip(0.5) & flip(0.5)
        return kept

    assert list(anonymous.names()) == ["kept"]


def test_an_identifier_bound_outside_the_function_gives_no_name():
    shared: list = []

    @DPP
    def collects() -> Bool:
        x = flip(0.5)
        shared.append(x)            # `shared` is bound by the enclosing function
        return x

    assert list(collects.names()) == ["x"]


def test_a_path_through_a_call_reaches_the_callees_variables():
    @DPP
    def pump() -> Bool:
        motor = flip(0.01)
        return motor | flip(0.002)

    @DPP
    def plant() -> Bool:
        a = pump()
        b = pump()
        return a & b

    found = plant._variable_named("b/motor")
    assert found.definition is pump
    assert [(d.name(), position) for d, position in found.calls] == [("plant", 1)]
    assert list(plant.names()) == ["a", "b"]
    assert list(plant.names("b")) == ["b/motor"]


def test_both_results_of_an_unpacked_call_enter_the_same_call():
    @DPP
    def pair() -> tuple[Bool, Bool]:
        cause = flip(0.1)
        return cause, ~cause

    @DPP
    def user() -> Bool:
        high, low = pair()
        return high | low

    assert user._variable_named("high/cause").calls == user._variable_named(
        "low/cause").calls


def test_a_path_through_a_primitive_result_raises():
    @DPP
    def gate() -> Bool:
        both = flip(0.5) & flip(0.5)
        return both

    with pytest.raises(ValueError, match="'both' in gate is not computed by a call"):
        gate._variable_named("both/x")


def test_a_name_does_not_enter_an_operation_computed_by_a_circuit():
    class Weather(Enum):
        elements = ("dry", "rain", "snow")

    @DPP
    def plant() -> Bool:
        a, b, c = flip(0.1), flip(0.1), flip(0.1)
        vote = at_least(2, [a, b, c])
        today = Weather.uniform()
        snow = today == "snow"
        return vote | snow

    assert list(plant.names()) == ["a", "b", "c", "vote", "today", "snow"]
    for name in ("vote", "snow"):
        with pytest.raises(ValueError, match=f"'{name}' in plant is not computed by a call"):
            plant.names(name)
    with pytest.raises(ValueError, match="an operation of the language"):
        plant._variable_named("vote/cs[0]")


def test_listing_names_reads_only_the_definition_asked_about(monkeypatch):
    def chain(depth: int):
        @DPP
        def level0() -> Bool:
            event = flip(0.1)
            return event
        below = level0
        for d in range(1, depth + 1):
            def make(below):
                def level() -> Bool:
                    left = below()
                    right = below()
                    return left | right
                return DPP(level, name=f"level{d}")
            below = make(below)
        return below

    top = chain(20)                     # 2**20 variables `event` once unfolded
    read: list = []
    original = DPP._named_variables
    monkeypatch.setattr(DPP, "_named_variables",
                        lambda self: read.append(self) or original(self))
    assert list(top.names()) == ["left", "right"]
    assert read == [top]
    deep = "/".join(["right"] * 20)
    assert list(top.names(deep)) == [f"{deep}/event"]
    assert len(read) == 1 + 21          # the listed definition, then one per segment


def test_the_variables_of_a_simplified_dpp_have_no_names():
    @DPP
    def coin() -> Bool:
        heads = flip(0.5)
        return heads

    simplified = coin.simplified()
    with pytest.raises(ValueError, match="made from a program rather than traced"):
        simplified.names()

    @DPP
    def caller() -> Bool:
        result = simplified()
        return result

    assert list(caller.names()) == ["result"]
    with pytest.raises(ValueError, match="made from a program rather than traced"):
        caller._variable_named("result/heads")
    with pytest.raises(ValueError, match="made from a program rather than traced"):
        caller.names("result")


def test_an_unknown_name_raises_with_the_closest_ones():
    @DPP
    def plant() -> Bool:
        pump_a = flip(0.01)
        pump_b = flip(0.01)
        return pump_a & pump_b

    with pytest.raises(ValueError, match=r"plant has no variable named 'pump_c'; "
                                         r"closest: pump_[ab], pump_[ab]$"):
        plant._variable_named("pump_c")
    with pytest.raises(ValueError, match="is not a name"):
        plant._variable_named("pump_a(1)")


def test_names_are_read_in_nested_definitions():
    def chain(n: int):
        @DPP
        def level() -> Bool:
            here = flip(0.5)
            below = chain(n - 1)() if n > 0 else flip(0.5)
            return here & below
        return level

    top = chain(2)
    assert list(top.names("below/below")) == ["below/below/here", "below/below/below"]


def test_names_are_read_for_a_function_without_source():
    namespace: dict = {"Bool": Bool, "flip": flip}
    exec("def hidden() -> Bool:\n    b = flip(0.5)\n    return ~b\n", namespace)
    assert list(DPP(namespace["hidden"]).names()) == ["b"]


def test_names_are_read_while_a_trace_function_and_another_monitoring_tool_are_active():
    monitoring = sys.monitoring
    other = next((i for i in (0, 1, 2, 5) if monitoring.get_tool(i) is None), None)
    if other is None:
        pytest.skip("no monitoring tool id free for a second tool")
    lines: list = []
    returns: list = []
    monitoring.use_tool_id(other, "another tool")
    monitoring.register_callback(other, monitoring.events.PY_RETURN,
                                 lambda *args: returns.append(args[0]))
    monitoring.set_events(other, monitoring.events.PY_RETURN)
    previous = sys.gettrace()

    def tracer(frame, event, arg):
        lines.append(event)
        return tracer

    sys.settrace(tracer)
    try:
        @DPP
        def observed() -> Bool:
            seen = flip(0.5)
            return seen
    finally:
        sys.settrace(previous)
        monitoring.set_events(other, 0)
        monitoring.register_callback(other, monitoring.events.PY_RETURN, None)
        monitoring.free_tool_id(other)

    assert list(observed.names()) == ["seen"]
    assert "line" in lines and returns


def test_names_are_read_through_a_profiling_hook_where_other_tools_hold_both_ids(
        monkeypatch):
    monkeypatch.setattr(names, "_TOOL_IDS", ())
    monkeypatch.setattr(names, "_tool", None)
    events: list = []
    previous = sys.getprofile()

    def hook(frame, event, arg):
        events.append(event)

    sys.setprofile(hook)
    try:
        @DPP
        def profiled() -> Bool:
            first = flip(0.5)

            @DPP
            def inner() -> Bool:
                second = flip(0.5)
                return second

            result = inner()
            return first & result
        after = sys.getprofile()
    finally:
        sys.setprofile(previous)

    assert list(profiled.names()) == ["first", "result"]
    assert list(profiled.names("result")) == ["result/second"]
    assert "return" in events, "the profiling hook set before saw no event"
    assert after is hook


def test_definitions_traced_in_several_threads_get_their_own_names():
    found: dict = {}
    errors: list = []

    def define(k: int) -> None:
        try:
            for _ in range(20):
                @DPP
                def own() -> Bool:
                    xs = [flip(0.5) for _ in range(k + 1)]
                    return Bool.any(xs)
                found.setdefault(k, set()).add(tuple(own.names()))
        except Exception as exc:                # noqa: BLE001, collected for the assert
            errors.append(exc)

    threads = [threading.Thread(target=define, args=(k,)) for k in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert found == {k: {tuple(f"xs[{i}]" for i in range(k + 1))} for k in range(6)}


def test_the_listing_writes_a_named_variable_by_its_name():
    @DPP
    def screened() -> Bool:
        ill = flip(0.01)
        positive = ill & flip(0.9)
        observe(positive)
        return ill

    listing = str(screened).splitlines()
    assert "    ill = flip(0.01)" in listing
    assert "    positive = ill & w1" in listing
    assert listing[-1] == "    return ill"
