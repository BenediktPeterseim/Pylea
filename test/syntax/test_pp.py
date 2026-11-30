"""`@PP` with discrete steps: tracing as a DPP traces, calls of DPPs and PPs, and the
refusal of a PP inside a DPP."""
from typing import Any

import pytest

from pylea import DPP, PP, Bool, Enum, at_least, flip, observe
from pylea.ir.body import Body
from pylea.pp.ir import PPBody, validate


def _cooling(decorator: Any) -> Any:
    @decorator
    def cooling_fails(test: Bool) -> Bool:
        power = flip(0.001)
        pumps = [flip(0.01) | power for _ in range(2)]
        controller = at_least(2, [flip(0.02) for _ in range(3)])
        observe(test | power)
        return (pumps[0] & pumps[1]) | controller

    return cooling_fails


def test_a_pp_records_discrete_steps_as_a_dpp_does():
    as_dpp, as_pp = _cooling(DPP), _cooling(PP)
    dpp_main, pp_main = as_dpp.program().main, as_pp.program().main
    assert isinstance(pp_main, PPBody)
    assert pp_main.kinds == dpp_main.bits
    assert (pp_main.inputs, pp_main.outputs) == (dpp_main.inputs, dpp_main.outputs)
    assert [(op.callee, op.args, op.outs) for op in pp_main.ops] == \
        [(op.callee, op.args, op.outs) for op in dpp_main.ops]
    assert str(as_pp) == str(as_dpp).replace("@DPP", "@PP", 1)
    assert repr(as_pp) == "<PP cooling_fails(test: Bool) -> Bool>"
    assert as_pp.names() == as_dpp.names()


def test_a_pp_calls_dpps_and_pps():
    class Weather(Enum):
        elements = ("dry", "rain", "snow")

    @DPP
    def pump(power: Bool) -> Bool:
        return flip(0.01) | power

    @PP
    def train(power: Bool) -> Bool:
        return pump(power) | flip(0.05)

    @PP
    def plant() -> Bool:
        power = Weather.uniform() == "snow"
        return train(power) & train(power) & pump(power)

    program = plant.program()
    validate(program)
    assert sorted(type(b).__name__ for b in program.bodies).count("PPBody") == 2
    assert any(isinstance(b, Body) for b in program.bodies)
    assert {train, pump} <= set(plant._callees())
    assert str(plant).count("= train(power)") == 2


def test_a_dpp_calling_a_pp_raises_naming_eliminated():
    @PP
    def coin() -> Bool:
        return flip(0.5)

    with pytest.raises(TypeError, match=r"'both' is a DPP and calls the PP 'coin'; a DPP "
                                        r"calls only DPPs\.  Call coin\.eliminated\(\)"):
        @DPP
        def both() -> Bool:
            return coin() & coin()


def test_a_pp_is_deterministic_and_discardable_as_its_steps_are():
    @PP
    def gate(a: Bool, b: Bool) -> Bool:
        return a & ~b

    @PP
    def seen() -> Bool:
        x = flip(0.5)
        observe(x)
        return x

    assert gate.is_deterministic and gate.is_discardable
    assert not seen.is_deterministic and not seen.is_discardable
