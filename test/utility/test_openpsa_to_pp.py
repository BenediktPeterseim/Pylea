"""The Open-PSA reader: modules whose top events have the probabilities the model's meaning
gives, computed by hand; the format's rules for names; containers as subroutines; and the
refusals."""
import math
import types
import warnings
from pathlib import Path

import pytest

from pylea import prob
from pylea.utility.openpsa_to_pp import _main, openpsa_to_python, openpsa_to_python_text


def _module(text: str, **kwargs) -> dict:
    """The namespace of the module the reader writes for the model `text`."""
    mod = types.ModuleType("model")
    exec(compile(openpsa_to_python_text(text, **kwargs), "model", "exec"), mod.__dict__)
    return mod.__dict__


def _top(text: str, name: str, **kwargs) -> float:
    return float(prob(_module(text, **kwargs)[name], method="exact"))


def _model(*parts: str) -> str:
    return "<opsa-mef>" + "".join(parts) + "</opsa-mef>"


def _events(**probabilities: float) -> str:
    return "<model-data>" + "".join(
        f'<define-basic-event name="{n}"><float value="{p}"/></define-basic-event>'
        for n, p in probabilities.items()) + "</model-data>"


def _tree(formula: str, name: str = "T", gate: str = "top", role: str = "public") -> str:
    return (f'<define-fault-tree name="{name}"><define-gate name="{gate}" role="{role}">'
            f"{formula}</define-gate></define-fault-tree>")


def _be(*names: str) -> str:
    return "".join(f'<basic-event name="{n}"/>' for n in names)


A, B, C = 0.1, 0.2, 0.3
ABC = _events(a=A, b=B, c=C)


@pytest.mark.parametrize("formula, expected", [
    (f"<and>{_be('a', 'b', 'c')}</and>", A * B * C),
    (f"<or>{_be('a', 'b', 'c')}</or>", 1 - (1 - A) * (1 - B) * (1 - C)),
    (f"<not>{_be('a')}</not>", 1 - A),
    (f"<xor>{_be('a', 'b', 'c')}</xor>",           # an odd number of the three
     A * (1 - B) * (1 - C) + (1 - A) * B * (1 - C) + (1 - A) * (1 - B) * C + A * B * C),
    (f"<iff>{_be('a', 'b')}</iff>", A * B + (1 - A) * (1 - B)),
    (f"<nand>{_be('a', 'b')}</nand>", 1 - A * B),
    (f"<nor>{_be('a', 'b')}</nor>", (1 - A) * (1 - B)),
    (f"<imply>{_be('a', 'b')}</imply>", 1 - A * (1 - B)),
    (f'<atleast min="2">{_be("a", "b", "c")}</atleast>',
     A * B + A * C + B * C - 2 * A * B * C),
    (f'<cardinality min="1" max="1">{_be("a", "b", "c")}</cardinality>',
     A * (1 - B) * (1 - C) + (1 - A) * B * (1 - C) + (1 - A) * (1 - B) * C),
    (_be("a"), A),
    (f'<and>{_be("a")}<constant value="true"/></and>', A),
    (f'<or><and>{_be("a", "b")}</and><not><or>{_be("b", "c")}</or></not></or>',
     A * B + (1 - B) * (1 - C)),            # the two parts exclude each other
])
def test_each_connective_has_the_formats_meaning(formula, expected):
    assert _top(_model(_tree(formula), ABC), "top_T_top") == pytest.approx(expected,
                                                                           rel=1e-12)


def test_the_formats_fault_tree_with_three_components_has_its_probability_and_structure():
    text = _model("""
      <define-fault-tree name="FT">
        <define-gate name="TOP"><or><gate name="G1"/><gate name="G2"/><gate name="G3"/></or>
        </define-gate>
        <define-component name="A">
          <define-gate name="G1"><and><basic-event name="BE1"/><basic-event name="BE2"/></and>
          </define-gate>
          <define-gate name="G2"><and><basic-event name="BE1"/><basic-event name="BE3"/></and>
          </define-gate>
          <define-basic-event name="BE1"><float value="1.2e-3"/></define-basic-event>
          <define-component name="B">
            <define-basic-event name="BE2"><float value="2.4e-3"/></define-basic-event>
            <define-basic-event name="BE3"><float value="5.2e-3"/></define-basic-event>
          </define-component>
        </define-component>
        <define-component name="C">
          <define-gate name="G3"><and><basic-event name="BE1"/><basic-event name="BE4"/></and>
          </define-gate>
          <define-basic-event name="BE4"><float value="1.6e-3"/></define-basic-event>
        </define-component>
      </define-fault-tree>""")
    module = _module(text)
    assert float(prob(module["top_FT_TOP"])) == pytest.approx(
        1.2e-3 * (1 - (1 - 2.4e-3) * (1 - 5.2e-3) * (1 - 1.6e-3)), rel=1e-12)
    # the logic of each component is a subroutine, nested as the file nests them, and the
    # basic events are drawn by a subroutine per container declaring them
    assert {"FT", "FT_A", "FT_C", "FT_A_events", "FT_A_B_events", "FT_C_events"} <= set(module)
    assert [c.name() for c in module["FT"]._callees()] == ["FT_A", "FT_C"]


def test_a_private_name_is_visible_inside_its_container_and_by_its_path():
    text = _model("""
      <define-fault-tree name="FT">
        <define-gate name="TOP"><and><gate name="A.G"/><gate name="FT.B.G"/></and></define-gate>
        <define-component name="A" role="private">
          <define-gate name="G"><basic-event name="x"/></define-gate>
          <define-basic-event name="x"><float value="0.5"/></define-basic-event>
        </define-component>
        <define-component name="B" role="private">
          <define-gate name="G"><basic-event name="x"/></define-gate>
          <define-basic-event name="x"><float value="0.25"/></define-basic-event>
        </define-component>
      </define-fault-tree>""")
    # two private gates and two private basic events of one name, in two components
    assert _top(text, "top_FT_TOP") == pytest.approx(0.5 * 0.25, rel=1e-12)


def test_a_private_name_is_not_visible_outside_its_container():
    text = _model("""
      <define-fault-tree name="FT">
        <define-gate name="TOP"><gate name="G"/></define-gate>
        <define-component name="A" role="private">
          <define-gate name="G"><basic-event name="x"/></define-gate>
        </define-component>
      </define-fault-tree>""", _events(x=0.5))
    with pytest.raises(ValueError, match="no event named 'G' is visible from FT"):
        openpsa_to_python_text(text)


def test_a_public_name_is_visible_everywhere():
    text = _model(_tree('<gate name="G"/>', name="first"),
                  _tree(_be("x"), name="second", gate="G"), _events(x=0.4))
    assert _top(text, "top_first_top") == pytest.approx(0.4, rel=1e-12)


def test_fault_trees_reading_each_others_gates_in_a_cycle_are_one_subroutine():
    text = _model("""
      <define-fault-tree name="one">
        <define-gate name="top"><and><gate name="mid"/><basic-event name="a"/></and></define-gate>
        <define-gate name="low"><basic-event name="b"/></define-gate>
      </define-fault-tree>
      <define-fault-tree name="two">
        <define-gate name="mid"><or><gate name="low"/><basic-event name="c"/></or></define-gate>
      </define-fault-tree>""", ABC)
    module = _module(text)
    assert "model" in module
    assert float(prob(module["top_one_top"])) == pytest.approx(A * (1 - (1 - B) * (1 - C)),
                                                               rel=1e-12)


# -- equal gates, computed once ----------------------------------------------------------

D = 0.4
ABCD = _events(a=A, b=B, c=C, d=D)
EITHER = 1 - (1 - A) * (1 - B)


def _either_count(source: str) -> int:
    """How many statements compute the OR of the basic events `a` and `b`."""
    return sum(line.split(" = ", 1)[-1].split("  #")[0] in ("e.a | e.b", "e.b | e.a")
               for line in source.splitlines())


def _jointly(module: dict, *trees: str) -> float:
    """The probability that the subroutines of `trees`, each returning its top, all
    hold, computed on one drawing of the basic events."""
    from pylea import DPP, Bool

    @DPP
    def joint() -> Bool:
        e = module["basic_events"]()
        args = [e, module["shared_gates"](e)] if "shared_gates" in module else [e]
        return Bool.all([module[t](*args) for t in trees])
    return float(prob(joint, method="exact"))


def test_equal_gates_of_two_fault_trees_are_computed_once():
    text = _model("""
      <define-fault-tree name="one">
        <define-gate name="top" role="private"><and><gate name="either"/>
          <basic-event name="c"/></and></define-gate>
        <define-gate name="either" role="private"><or><basic-event name="a"/>
          <basic-event name="b"/></or></define-gate>
      </define-fault-tree>
      <define-fault-tree name="two">
        <define-gate name="top" role="private"><and><gate name="any"/>
          <basic-event name="d"/></and></define-gate>
        <define-gate name="any" role="private"><or><basic-event name="b"/>
          <basic-event name="a"/></or></define-gate>
      </define-fault-tree>""", ABCD)
    module = _module(text)
    # the arguments' order aside, the two gates have one formula: computed once, by
    # shared_gates, named after the first
    assert module["SharedGates"]._fields == ("one_either",)
    assert _either_count(openpsa_to_python_text(text)) == 1
    assert _jointly(module, "one", "two") == pytest.approx(EITHER * C * D, rel=1e-12)
    assert _top(text, "top_two_top") == pytest.approx(EITHER * D, rel=1e-12)


def test_equal_gates_of_one_fault_tree_and_a_gate_naming_a_gate_are_computed_once():
    text = _model("""
      <define-fault-tree name="T">
        <define-gate name="top"><gate name="both"/></define-gate>
        <define-gate name="both"><and><gate name="g1"/><gate name="g2"/>
          <basic-event name="c"/></and></define-gate>
        <define-gate name="g1"><or><basic-event name="a"/><basic-event name="b"/></or>
        </define-gate>
        <define-gate name="g2"><or><basic-event name="b"/><and><basic-event name="a"/></and>
          </or></define-gate>
      </define-fault-tree>""", ABC)
    source = openpsa_to_python_text(text)
    assert "SharedGates" not in source
    assert _either_count(source) == 1
    assert "    return both" in source
    assert _top(text, "top_T_top") == pytest.approx(EITHER * C, rel=1e-12)


def test_gates_of_one_name_with_different_formulas_are_not_merged():
    text = _model("""
      <define-fault-tree name="one">
        <define-gate name="top" role="private"><and><gate name="G"/><basic-event name="c"/>
          </and></define-gate>
        <define-gate name="G" role="private"><or><basic-event name="a"/>
          <basic-event name="b"/></or></define-gate>
      </define-fault-tree>
      <define-fault-tree name="two">
        <define-gate name="top" role="private"><gate name="G"/></define-gate>
        <define-gate name="G" role="private"><and><basic-event name="a"/>
          <basic-event name="b"/></and></define-gate>
      </define-fault-tree>""", ABC)
    module = _module(text)
    assert "SharedGates" not in module
    assert _jointly(module, "one", "two") == pytest.approx(A * B * C, rel=1e-12)


def test_a_component_reading_a_shared_gate_is_passed_the_shared_gates():
    text = _model("""
      <define-fault-tree name="one">
        <define-gate name="top" role="private"><gate name="A.K"/></define-gate>
        <define-component name="A" role="private">
          <define-gate name="G"><or><basic-event name="a"/><basic-event name="b"/></or>
          </define-gate>
          <define-gate name="K"><and><gate name="G"/><basic-event name="c"/></and>
          </define-gate>
        </define-component>
      </define-fault-tree>
      <define-fault-tree name="two">
        <define-gate name="top" role="private"><and><gate name="H"/><basic-event name="d"/>
          </and></define-gate>
        <define-gate name="H" role="private"><or><basic-event name="b"/>
          <basic-event name="a"/></or></define-gate>
      </define-fault-tree>""", ABCD)
    module = _module(text)
    assert module["SharedGates"]._fields == ("one_A_G",)
    assert [c.name() for c in module["one"]._callees()] == ["one_A"]
    assert _jointly(module, "one", "two") == pytest.approx(EITHER * C * D, rel=1e-12)


def test_the_gates_that_shared_gates_read_are_shared_too():
    text = _model("""
      <define-fault-tree name="three">
        <define-gate name="X"><and><basic-event name="a"/><basic-event name="b"/></and>
        </define-gate>
      </define-fault-tree>
      <define-fault-tree name="one">
        <define-gate name="top" role="private"><and><gate name="G"/><basic-event name="d"/>
          </and></define-gate>
        <define-gate name="G" role="private"><or><gate name="X"/><basic-event name="c"/>
          </or></define-gate>
      </define-fault-tree>
      <define-fault-tree name="two">
        <define-gate name="top" role="private"><and><gate name="H"/><not>
          <basic-event name="c"/></not></and></define-gate>
        <define-gate name="H" role="private"><or><basic-event name="c"/><gate name="X"/>
          </or></define-gate>
      </define-fault-tree>""", ABCD)
    module = _module(text)
    # X, read by the equal gates G and H, is computed by shared_gates as well, and the
    # fault tree declaring it has no subroutine left
    assert module["SharedGates"]._fields == ("three_X", "one_G")
    assert "three" not in module
    assert _jointly(module, "one", "two") == pytest.approx(A * B * (1 - C) * D, rel=1e-12)


def test_gates_depending_on_each_other_in_a_loop_are_refused():
    text = _model("""
      <define-fault-tree name="T">
        <define-gate name="g1"><or><gate name="g2"/><basic-event name="a"/></or></define-gate>
        <define-gate name="g2"><and><gate name="g1"/><basic-event name="b"/></and></define-gate>
      </define-fault-tree>""", ABC)
    with pytest.raises(ValueError, match="loop: 'T.g1' -> 'T.g2'|loop: 'T.g2' -> 'T.g1'"):
        openpsa_to_python_text(text)


def test_house_events_are_false_unless_defined_true():
    text = _model("""
      <define-fault-tree name="T">
        <define-gate name="top"><or><and><house-event name="on"/><basic-event name="a"/>
          </and><and><house-event name="off"/><basic-event name="b"/></and></or></define-gate>
        <define-house-event name="on"><constant value="true"/></define-house-event>
        <define-house-event name="off"/>
      </define-fault-tree>""", ABC)
    assert _top(text, "top_T_top") == pytest.approx(A, rel=1e-12)


def test_expressions_parameters_and_built_ins_give_their_values():
    text = _model(_tree(f"<and>{_be('glm', 'weibull', 'rate')}</and>"), """
      <model-data>
        <define-parameter name="lambda"><mul><float value="2"/><float value="1e-3"/></mul>
        </define-parameter>
        <define-basic-event name="rate"><exponential><parameter name="lambda"/>
          <system-mission-time/></exponential></define-basic-event>
        <define-basic-event name="glm"><GLM><float value="0.01"/><parameter name="lambda"/>
          <float value="0.1"/><system-mission-time/></GLM></define-basic-event>
        <define-basic-event name="weibull"><Weibull><float value="50"/><float value="2"/>
          <float value="4"/><system-mission-time/></Weibull></define-basic-event>
      </model-data>""")
    rate, t, mu, gamma = 2e-3, 24.0, 0.1, 0.01
    glm = rate / (rate + mu) - (rate - gamma * (rate + mu)) / (rate + mu) * math.exp(
        -(rate + mu) * t)
    weibull = 1 - math.exp(-(((t - 4) / 50) ** 2))
    assert _top(text, "top_T_top", mission_time=t) == pytest.approx(
        glm * weibull * (1 - math.exp(-rate * t)), rel=1e-12)


def test_deviates_at_their_means_give_the_formats_regular_context():
    text = _model(_tree(f"<and>{_be('b', 'g', 'u', 'h')}</and>"), """
      <model-data>
        <define-basic-event name="b"><beta-deviate><float value="2"/><float value="8"/>
          </beta-deviate></define-basic-event>
        <define-basic-event name="g"><gamma-deviate><float value="2"/><float value="0.1"/>
          </gamma-deviate></define-basic-event>
        <define-basic-event name="u"><uniform-deviate><float value="0.2"/><float value="0.4"/>
          </uniform-deviate></define-basic-event>
        <define-basic-event name="h"><histogram><float value="0"/>
          <bin><float value="1"/><float value="0.1"/></bin>
          <bin><float value="3"/><float value="0.4"/></bin></histogram></define-basic-event>
      </model-data>""")
    histogram = (1 * 0.1 + 2 * 0.4) / 3
    assert _top(text, "top_T_top", deviates="mean") == pytest.approx(
        0.2 * 0.2 * 0.3 * histogram, rel=1e-12)


def test_a_model_with_deviates_needs_to_be_told_how_to_read_them():
    text = _model(_tree(_be("b")), """<model-data><define-basic-event name="b"><beta-deviate>
      <float value="2"/><float value="8"/></beta-deviate></define-basic-event></model-data>""")
    with pytest.raises(ValueError, match="pass deviates='mean'"):
        openpsa_to_python_text(text)


@pytest.mark.parametrize("data, match", [
    ('<define-basic-event name="a"/>', "has no expression, so no probability"),
    ('<define-basic-event name="a"><float value="1.5"/></define-basic-event>',
     "outside \\[0, 1\\]"),
    ('<define-basic-event name="a"><exponential><float value="1e-3"/><system-mission-time/>'
     '</exponential></define-basic-event>', "pass mission_time"),
    ('<define-basic-event name="a"><periodic-test><float value="1e-3"/><float value="1"/>'
     '<float value="1"/><float value="1"/></periodic-test></define-basic-event>',
     "tentative"),
    ('<define-basic-event name="a"><extern-function name="f"/></define-basic-event>',
     "outside the model"),
    ('<define-parameter name="p"><parameter name="q"/></define-parameter>'
     '<define-parameter name="q"><parameter name="p"/></define-parameter>'
     '<define-basic-event name="a"><parameter name="p"/></define-basic-event>',
     "defined in terms of each other"),
])
def test_basic_events_without_a_probability_are_refused_naming_the_line(data, match):
    text = _model(_tree(_be("a")), f"<model-data>{data}</model-data>")
    with pytest.raises(ValueError, match=match):
        openpsa_to_python_text(text)


def test_a_name_defined_twice_keeps_its_last_definition_with_a_warning():
    text = _model(_tree(_be("a")), _events(a=0.1), _events(a=0.3))
    with pytest.warns(UserWarning, match="the last definition is kept"):
        source = openpsa_to_python_text(text)
    mod = types.ModuleType("model")
    exec(compile(source, "model", "exec"), mod.__dict__)
    assert float(prob(mod.top_T_top)) == pytest.approx(0.3, rel=1e-12)


def test_an_included_file_is_read_relative_to_the_including_one(tmp_path: Path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "events.xml").write_text(_model(_events(a=0.25)))
    (tmp_path / "model.xml").write_text(_model(_tree(_be("a")),
                                               '<include file="data/events.xml"/>'))
    mod = types.ModuleType("model")
    exec(compile(openpsa_to_python(tmp_path / "model.xml"), "model", "exec"), mod.__dict__)
    assert float(prob(mod.top_T_top)) == pytest.approx(0.25, rel=1e-12)


def test_errors_name_the_file_and_line(tmp_path: Path):
    path = tmp_path / "model.xml"
    path.write_text("<opsa-mef>\n" + _tree(_be("missing")) + "\n" + ABC + "\n</opsa-mef>")
    with pytest.raises(ValueError, match=r"model.xml, line 2: no event named 'missing'"):
        openpsa_to_python(path)


def test_the_same_model_always_gives_the_same_module():
    text = _model(_tree(f'<atleast min="2">{_be("a", "b", "c")}</atleast>'), ABC)
    assert openpsa_to_python_text(text) == openpsa_to_python_text(text)


def test_the_command_line_prints_the_module(tmp_path: Path, capsys):
    path = tmp_path / "model.xml"
    path.write_text(_model(_tree(_be("a")), _events(a=0.5)))
    assert _main([str(path)]) == 0
    assert "def top_T_top() -> Bool:" in capsys.readouterr().out


# -- drawn deviates -------------------------------------------------------------------------

AND_AB = _tree(f"<and>{_be('a', 'b')}</and>")


def _drawn(data: str, **kwargs) -> dict:
    return _module(_model(AND_AB, f"<model-data>{data}</model-data>"), deviates="drawn",
                   **kwargs)


def _interval_holds(module: dict, exact: float) -> bool:
    estimate = prob(module["top_T_top"], rel_err=0.02, seed=0, max_time=60)
    return estimate.low <= exact <= estimate.high


def test_a_drawn_rate_read_by_two_basic_events_is_one_parameter():
    k, theta, t = 2.0, 5e-3, 24.0
    module = _drawn(f"""
      <define-parameter name="lambda"><gamma-deviate><float value="{k}"/>
        <float value="{theta}"/></gamma-deviate></define-parameter>
      <define-basic-event name="a"><exponential><parameter name="lambda"/>
        <system-mission-time/></exponential></define-basic-event>
      <define-basic-event name="b"><exponential><parameter name="lambda"/>
        <system-mission-time/></exponential></define-basic-event>""", mission_time=t)
    # E[(1 - exp(-lambda t))**2] for lambda ~ Gamma(k, scale theta)
    exact = 1 - 2 * (1 + theta * t) ** -k + (1 + 2 * theta * t) ** -k
    assert float(prob(module["top_T_top"])) == pytest.approx(exact, rel=1e-10)


def test_drawn_and_mean_readings_of_a_shared_parameter_differ_as_the_format_says():
    data = """<define-parameter name="p"><beta-deviate><float value="2"/><float value="8"/>
      </beta-deviate></define-parameter>
      <define-basic-event name="a"><parameter name="p"/></define-basic-event>
      <define-basic-event name="b"><parameter name="p"/></define-basic-event>"""
    drawn = float(prob(_drawn(data)["top_T_top"]))
    mean = float(prob(_module(_model(AND_AB, f"<model-data>{data}</model-data>"),
                              deviates="mean")["top_T_top"]))
    assert drawn == pytest.approx(2 * 3 / (10 * 11), rel=1e-12)      # E[p**2]
    assert mean == pytest.approx(0.2 ** 2, rel=1e-12)                # E[p]**2


def test_a_drawn_parameter_read_in_two_containers_is_drawn_once_for_both():
    text = _model("""
      <define-fault-tree name="T">
        <define-gate name="top"><and><basic-event name="a"/><basic-event name="b"/></and>
        </define-gate>
        <define-basic-event name="a"><parameter name="p"/></define-basic-event>
      </define-fault-tree>
      <model-data>
        <define-parameter name="p"><beta-deviate><float value="2"/><float value="8"/>
          </beta-deviate></define-parameter>
        <define-basic-event name="b"><parameter name="p"/></define-basic-event>
      </model-data>""")
    module = _module(text, deviates="drawn")
    assert float(prob(module["top_T_top"])) == pytest.approx(2 * 3 / (10 * 11), rel=1e-12)
    # drawn by `parameters`, read by the drawing subroutines of both containers
    assert module["T_events"].input_types() and module["model_data_events"].input_types()


def test_a_drawn_probability_whose_range_leaves_the_unit_interval_is_refused():
    lognormal = ('<lognormal-deviate><float value="1e-3"/><float value="3"/>'
                 '<float value="0.95"/></lognormal-deviate>')
    with pytest.raises(ValueError, match=r"basic event 'a' has the range \[0.0, inf\].*"
                                         r"min\(\.\.\., 1\)"):
        _drawn(f'<define-basic-event name="a">{lognormal}</define-basic-event>'
               '<define-basic-event name="b"><float value="0.5"/></define-basic-event>')
    module = _drawn(f'<define-basic-event name="a"><min>{lognormal}<float value="1"/></min>'
                    '</define-basic-event>'
                    '<define-basic-event name="b"><float value="0.5"/></define-basic-event>')
    # the mean is 1e-3, and the lognormal's mass above 1 is below 1e-20
    assert _interval_holds(module, 1e-3 * 0.5)


def test_a_drawn_histogram_is_a_choice_among_its_bins():
    module = _drawn("""<define-basic-event name="a"><histogram><float value="0"/>
      <bin><float value="1"/><float value="0.1"/></bin>
      <bin><float value="3"/><float value="0.4"/></bin></histogram></define-basic-event>
      <define-basic-event name="b"><float value="0.5"/></define-basic-event>""")
    assert float(prob(module["top_T_top"])) == pytest.approx((0.1 + 2 * 0.4) / 3 * 0.5,
                                                             rel=1e-12)


def test_a_condition_on_a_drawn_value_selects_between_values():
    from scipy.integrate import quad
    from scipy.stats import beta
    module = _drawn("""
      <define-parameter name="p"><beta-deviate><float value="2"/><float value="2"/>
        </beta-deviate></define-parameter>
      <define-basic-event name="a"><if><lt><parameter name="p"/><float value="0.5"/></lt>
        <parameter name="p"/><float value="0.5"/></if></define-basic-event>
      <define-basic-event name="b"><float value="1"/></define-basic-event>""")
    exact = quad(lambda x: min(x, 0.5) * beta.pdf(x, 2, 2), 0, 1)[0]
    assert _interval_holds(module, exact)


def test_deviates_with_drawn_arguments_are_read_by_location_and_scale():
    module = _drawn("""
      <define-parameter name="u"><uniform-deviate><float value="0.5"/><float value="1"/>
        </uniform-deviate></define-parameter>
      <define-basic-event name="a"><uniform-deviate><float value="0"/><parameter name="u"/>
        </uniform-deviate></define-basic-event>
      <define-basic-event name="b"><float value="1"/></define-basic-event>""")
    assert _interval_holds(module, 0.75 / 2)            # E[U(0, u)] = E[u] / 2


def test_a_beta_deviate_with_a_drawn_shape_is_refused():
    with pytest.raises(ValueError, match="prior with variable arguments"):
        _drawn("""
          <define-parameter name="s"><uniform-deviate><float value="1"/><float value="2"/>
            </uniform-deviate></define-parameter>
          <define-basic-event name="a"><beta-deviate><parameter name="s"/>
            <float value="2"/></beta-deviate></define-basic-event>
          <define-basic-event name="b"><float value="1"/></define-basic-event>""")


def test_a_function_of_a_drawn_value_is_read_through_map():
    from scipy.special import beta as beta_function
    module = _drawn("""
      <define-parameter name="p"><beta-deviate><float value="2"/><float value="3"/>
        </beta-deviate></define-parameter>
      <define-basic-event name="a"><sqrt><parameter name="p"/></sqrt></define-basic-event>
      <define-basic-event name="b"><float value="1"/></define-basic-event>""")
    exact = beta_function(2.5, 3) / beta_function(2, 3)              # E[sqrt(p)]
    assert _interval_holds(module, exact)


def test_a_built_in_of_a_drawn_value_is_computed_by_a_function_of_the_module():
    from scipy.integrate import quad
    module = _drawn("""
      <define-parameter name="scale"><uniform-deviate><float value="40"/><float value="60"/>
        </uniform-deviate></define-parameter>
      <define-basic-event name="a"><Weibull><parameter name="scale"/><float value="2"/>
        <float value="4"/><system-mission-time/></Weibull></define-basic-event>
      <define-basic-event name="b"><float value="1"/></define-basic-event>""",
                    mission_time=24.0)
    assert "weibull" in module
    exact = quad(lambda s: (1 - math.exp(-((20 / s) ** 2))) / 20, 40, 60)[0]
    assert _interval_holds(module, exact)


# -- common cause groups and substitutions ---------------------------------------------------

def _group(model: str, members: list[str], total: str, factors: list[tuple[int | None, str]]
           ) -> str:
    listed = "".join(f'<basic-event name="{m}"/>' for m in members)
    given = "".join(f'<factor{"" if level is None else f" level={chr(34)}{level}{chr(34)}"}>'
                    f"{value}</factor>" for level, value in factors)
    return (f'<define-CCF-group name="pumps" model="{model}"><members>{listed}</members>'
            f"<distribution>{total}</distribution><factors>{given}</factors>"
            "</define-CCF-group>")


def _all_fail(members: list[str]) -> str:
    return _tree("<and>" + "".join(f'<event name="{m}"/>' for m in members) + "</and>")


def _float(x: float) -> str:
    return f'<float value="{x}"/>'


def test_the_formats_mgl_group_of_four_pumps_equals_the_library():
    from test.test_common_cause import enumerated
    pumps = ["pumpA", "pumpB", "pumpC", "pumpD"]
    q, (r2, r3, r4) = 0.01, (0.10, 0.20, 0.30)
    text = _model('<define-fault-tree name="T"><define-gate name="top"><and>'
                  + "".join(f'<event name="{m}"/>' for m in pumps) + "</and></define-gate>"
                  + _group("MGL", pumps, _float(q),
                           [(2, _float(r2)), (3, _float(r3)), (4, _float(r4))])
                  + "</define-fault-tree>")
    joint = enumerated(4, {1: (1 - r2) * q, 2: r2 * (1 - r3) * q / 3,
                           3: r2 * r3 * (1 - r4) * q / 3, 4: r2 * r3 * r4 * q})
    assert _top(text, "top_T_top") == pytest.approx(joint[True, True, True, True], rel=1e-12)


def test_the_formats_alpha_factor_model_is_the_non_staggered_one():
    from test.test_common_cause import enumerated
    q, (a1, a2) = 0.01, (0.95, 0.05)
    # a group declared at the top of the model, its members read by a fault tree
    text = _model(_all_fail(["x", "y"]),
                  _group("alpha-factor", ["x", "y"], _float(q),
                         [(1, _float(a1)), (2, _float(a2))]))
    weighted = a1 + 2 * a2
    joint = enumerated(2, {1: a1 * q / weighted, 2: 2 * a2 * q / weighted})
    assert _top(text, "top_T_top") == pytest.approx(joint[True, True], rel=1e-12)


def test_a_beta_factor_group_fails_together_with_probability_beta_q():
    q, b = 0.01, 0.1
    text = _model('<define-fault-tree name="T"><define-gate name="top"><and>'
                  '<event name="x"/><event name="y"/></and></define-gate>'
                  + _group("beta-factor", ["x", "y"], _float(q), [(2, _float(b))])
                  + "</define-fault-tree>")
    together, alone = b * q, (1 - b) * q
    assert _top(text, "top_T_top") == pytest.approx(together + (1 - together) * alone ** 2,
                                                    rel=1e-12)


def test_a_group_whose_distribution_is_drawn_shares_it_among_its_members():
    a, b, beta = 2.0, 50.0, 0.1
    text = _model('<define-fault-tree name="T"><define-gate name="top"><and>'
                  '<event name="x"/><event name="y"/></and></define-gate>'
                  + _group("beta-factor", ["x", "y"],
                           f"<beta-deviate>{_float(a)}{_float(b)}</beta-deviate>",
                           [(None, _float(beta))])
                  + "</define-fault-tree>")

    def moment(n: int) -> float:
        return math.prod((a + i) / (a + b + i) for i in range(n))
    # E[beta q + (1 - beta q) ((1 - beta) q)**2]
    exact = beta * moment(1) + (1 - beta) ** 2 * moment(2) - beta * (1 - beta) ** 2 * moment(3)
    assert _top(text, "top_T_top", deviates="drawn") == pytest.approx(exact, rel=1e-10)


@pytest.mark.parametrize("extra, match", [
    ('<define-basic-event name="x"><float value="0.1"/></define-basic-event>',
     "member of common cause group 'pumps' and defined again"),
])
def test_a_member_defined_again_is_refused(extra, match):
    text = _model('<define-fault-tree name="T"><define-gate name="top"><and>'
                  '<event name="x"/><event name="y"/></and></define-gate>'
                  + _group("beta-factor", ["x", "y"], _float(0.01), [(None, _float(0.1))])
                  + extra + "</define-fault-tree>")
    with pytest.raises(ValueError, match=match):
        openpsa_to_python_text(text)


def test_factors_at_the_wrong_level_are_refused():
    text = _model('<define-fault-tree name="T"><define-gate name="top"><and>'
                  '<event name="x"/><event name="y"/></and></define-gate>'
                  + _group("alpha-factor", ["x", "y"], _float(0.01),
                           [(2, _float(0.9)), (1, _float(0.1))])
                  + "</define-fault-tree>")
    with pytest.raises(ValueError, match="is of level 1, not 2"):
        openpsa_to_python_text(text)


def test_a_delete_term_excludes_its_hypothesis_from_every_top_event():
    text = _model(_tree(f"<or>{_be('a', 'b')}</or>"), ABC, """
      <define-substitution name="exclusive" type="delete-terms">
        <hypothesis><and><basic-event name="a"/><basic-event name="b"/></and></hypothesis>
        <target><constant value="false"/></target>
      </define-substitution>""")
    # the top event and the constraint, a conjunction rather than a condition
    assert _top(text, "top_T_top") == pytest.approx(A * (1 - B) + (1 - A) * B, rel=1e-12)


def test_a_recovery_rule_read_as_a_constraint_adds_its_target():
    text = _model(_tree(f"<or>{_be('a', 'b')}</or>"), ABC, """
      <define-substitution type="recovery-rule">
        <hypothesis><and><basic-event name="a"/><basic-event name="b"/></and></hypothesis>
        <target><basic-event name="c"/></target>
      </define-substitution>""")
    assert _top(text, "top_T_top") == pytest.approx(
        1 - (1 - A) * (1 - B) - A * B * (1 - C), rel=1e-12)


def test_a_substitution_with_a_source_is_refused():
    text = _model(_tree(_be("a")), ABC, """
      <define-substitution><hypothesis><basic-event name="a"/></hypothesis>
        <source><basic-event name="a"/></source><target><basic-event name="b"/></target>
      </define-substitution>""")
    with pytest.raises(ValueError, match="cannot be interpreted with a Boolean logic"):
        openpsa_to_python_text(text)


# -- event trees --------------------------------------------------------------------------------

F, G, H = 0.1, 0.2, 0.3
# three fault trees, each with a private gate named top, as the generic PWR's are
SYSTEMS = (_tree(_be("f"), name="FT_F", role="private")
           + _tree(_be("g"), name="FT_G", role="private")
           + _tree(_be("h"), name="FT_H", role="private") + _events(f=F, g=G, h=H))


def _collect(gate: str, negated: bool = False) -> str:
    formula = f'<gate name="{gate}.top"/>'
    return f"<collect-formula>{'<not>' + formula + '</not>' if negated else formula}" \
           "</collect-formula>"


def _sequences(text: str, program: str, method: str = "exact", **kwargs) -> dict:
    """The probability of each sequence of the program `program` of the model `text`, by
    `method`: floats, or estimates with intervals for a sampling method."""
    from pylea import DPP, PP, Bool
    module = _module(text, **kwargs)
    out = {}
    names = [f for f in module if f.startswith("Sequences_")]
    fields = module[names[0]]._fields
    kind = PP if isinstance(module[program], PP) else DPP
    for field in fields:
        def ends() -> Bool:
            return getattr(module[program](), field)
        ends = kind(ends)
        if method == "exact":
            out[field] = float(prob(ends, method="exact"))
        else:
            out[field] = prob(ends, rel_err=0.02, seed=0, max_time=60)
    return out


def test_the_formats_event_tree_with_a_branch_and_a_bypass_has_its_sequences():
    tree = f"""
      <define-event-tree name="my-first-event-tree">
        <define-functional-event name="F"/><define-functional-event name="G"/>
        <define-functional-event name="H"/>
        <define-sequence name="S1"/><define-sequence name="S2"/>
        <define-sequence name="S5"/><define-sequence name="S6"/>
        <define-branch name="sub-tree7">
          <fork functional-event="H">
            <path state="success">{_collect('FT_H', True)}<sequence name="S1"/></path>
            <path state="failure">{_collect('FT_H')}<sequence name="S2"/></path>
          </fork>
        </define-branch>
        <initial-state>
          <fork functional-event="F">
            <path state="success">{_collect('FT_F', True)}<branch name="sub-tree7"/></path>
            <path state="failure">{_collect('FT_F')}
              <fork functional-event="G">
                <path state="success">{_collect('FT_G', True)}<branch name="sub-tree7"/></path>
                <path state="failure">{_collect('FT_G')}
                  <fork functional-event="H">
                    <path state="bypass"><sequence name="S5"/></path>
                    <path state="failure">{_collect('FT_H')}<sequence name="S6"/></path>
                  </fork>
                </path>
              </fork>
            </path>
          </fork>
        </initial-state>
      </define-event-tree>"""
    sequences = _sequences(_model(SYSTEMS, tree), "my_first_event_tree")
    reach = (1 - F) + F * (1 - G)            # success of F, or failure of F and success of G
    assert sequences["S1"] == pytest.approx(reach * (1 - H), rel=1e-12)
    assert sequences["S2"] == pytest.approx(reach * H, rel=1e-12)
    # the bypass collects nothing, so S5 holds S6: sequences need not exclude each other
    assert sequences["S5"] == pytest.approx(F * G, rel=1e-12)
    assert sequences["S6"] == pytest.approx(F * G * H, rel=1e-12)


def _simple_tree(body: str, name: str = "ET", sequences: str = "S1 S2") -> str:
    declared = "".join(f'<define-sequence name="{s}"/>' for s in sequences.split())
    return (f'<define-event-tree name="{name}"><define-functional-event name="F"/>'
            f'<define-functional-event name="G"/>{declared}'
            f"<initial-state>{body}</initial-state></define-event-tree>")


def test_an_initiating_event_names_its_program_and_collects_its_basic_event():
    text = _model(SYSTEMS, _simple_tree(f"{_collect('FT_F')}<sequence name=\"S1\"/>",
                                        sequences="S1"),
                  '<define-initiating-event name="IE" event-tree="ET">'
                  '<basic-event name="g"/></define-initiating-event>')
    assert _sequences(text, "IE")["S1"] == pytest.approx(F * G, rel=1e-12)


def test_house_events_set_on_a_path_give_the_fault_trees_collected_after_them():
    model = _model(f"""
      <define-fault-tree name="FT">
        <define-gate name="top"><or><and><house-event name="cross"/><basic-event name="g"/>
          </and><basic-event name="f"/></or></define-gate>
        <define-house-event name="cross"/>
      </define-fault-tree>""", _events(f=F, g=G), _simple_tree(f"""
        <fork functional-event="F">
          <path state="one">{_collect('FT')}<sequence name="S1"/></path>
          <path state="two"><set-house-event name="cross"><constant value="true"/>
            </set-house-event>{_collect('FT')}<sequence name="S2"/></path>
        </fork>"""))
    sequences = _sequences(model, "ET")
    assert sequences["S1"] == pytest.approx(F, rel=1e-12)
    assert sequences["S2"] == pytest.approx(1 - (1 - F) * (1 - G), rel=1e-12)


def test_a_house_event_set_backwards_gives_the_fault_trees_collected_before_it():
    model = _model(f"""
      <define-fault-tree name="FT">
        <define-gate name="top"><and><house-event name="on"/><basic-event name="f"/></and>
        </define-gate>
        <define-house-event name="on"/>
      </define-fault-tree>""", _events(f=F), _simple_tree(f"""
        {_collect('FT')}<set-house-event name="on" direction="backward">
          <constant value="true"/></set-house-event><sequence name="S1"/>""", sequences="S1"))
    assert _sequences(model, "ET")["S1"] == pytest.approx(F, rel=1e-12)


def test_conditions_on_the_initiating_event_and_functional_events_choose_instructions():
    rule = (f'<define-rule name="collect-g">{_collect("FT_G")}</define-rule>'
            '<define-initiating-event-group name="all" event-tree="ET">'
            '<initiating-event name="one"/><initiating-event name="two"/>'
            '</define-initiating-event-group>'
            '<define-initiating-event name="one"/><define-initiating-event name="two"/>')
    body = f"""
      <fork functional-event="F">
        <path state="failure">{_collect('FT_F')}
          <if><test-initiating-event name="two"/><rule name="collect-g"/></if>
          <if><test-functional-event name="F" state="failure"/>{_collect('FT_H')}
            {_collect('FT_H', True)}</if>
          <sequence name="S1"/></path>
        <path state="success">{_collect('FT_F', True)}<sequence name="S2"/></path>
      </fork>"""
    text = _model(SYSTEMS, rule, _simple_tree(body))
    assert _sequences(text, "one")["S1"] == pytest.approx(F * H, rel=1e-12)
    assert _sequences(text, "two")["S1"] == pytest.approx(F * G * H, rel=1e-12)


def test_a_sequence_linking_to_another_tree_ends_in_its_sequences():
    first = (f'<define-event-tree name="first"><define-functional-event name="F"/>'
             f'<define-sequence name="go"><event-tree name="second"/></define-sequence>'
             f"<initial-state>{_collect('FT_F')}<sequence name=\"go\"/></initial-state>"
             "</define-event-tree>")
    second = (f'<define-event-tree name="second"><define-functional-event name="G"/>'
              '<define-sequence name="T1"/><define-sequence name="T2"/><initial-state>'
              f'<fork functional-event="G"><path state="s">{_collect("FT_G", True)}'
              f'<sequence name="T1"/></path><path state="f">{_collect("FT_G")}'
              '<sequence name="T2"/></path></fork></initial-state></define-event-tree>')
    text = _model(SYSTEMS, first, second,
                  '<define-initiating-event name="IE" event-tree="first"/>')
    sequences = _sequences(text, "IE")
    assert sequences == pytest.approx({"T1": F * (1 - G), "T2": F * G}, rel=1e-12)


def test_a_consequence_group_is_the_or_of_its_sequences():
    text = _model(SYSTEMS, _simple_tree(f"""
        <fork functional-event="F">
          <path state="failure">{_collect('FT_F')}<sequence name="S1"/></path>
          <path state="success">{_collect('FT_F', True)}{_collect('FT_G')}<sequence name="S2"/>
          </path>
        </fork>"""), '<define-initiating-event name="IE" event-tree="ET"/>'
                     '<define-consequence name="c1"><initiating-event name="IE"/>'
                     '<sequence name="S1"/></define-consequence>'
                     '<define-consequence name="c2"><initiating-event name="IE"/>'
                     '<sequence name="S2"/></define-consequence>'
                     '<define-consequence-group name="damage"><consequence name="c1"/>'
                     '<consequence name="c2"/></define-consequence-group>')
    assert _top(text, "damage_IE") == pytest.approx(F + (1 - F) * G, rel=1e-12)


def test_a_collected_expression_is_a_coin_flip_of_its_value():
    text = _model(SYSTEMS, _simple_tree(
        f'{_collect("FT_F")}<collect-expression><float value="0.5"/></collect-expression>'
        '<sequence name="S1"/>', sequences="S1"))
    assert _sequences(text, "ET")["S1"] == pytest.approx(F * 0.5, rel=1e-12)


def test_substitutions_constrain_every_sequence():
    text = _model(SYSTEMS, _simple_tree(f'{_collect("FT_F")}<sequence name="S1"/>',
                                        sequences="S1"), """
      <define-substitution><hypothesis><basic-event name="f"/></hypothesis>
        <target><basic-event name="g"/></target></define-substitution>""")
    assert _sequences(text, "ET")["S1"] == pytest.approx(F * G, rel=1e-12)


@pytest.mark.parametrize("body, match", [
    ('<fork functional-event="X"><path state="a"><sequence name="S1"/></path></fork>',
     "defines no functional event 'X'"),
    ('<sequence name="nowhere"/>', "no event tree defines the sequence 'nowhere'"),
    ('<event-tree name="ET"/><sequence name="S1"/>', "is an instruction of a sequence"),
    ('<branch name="loop"/>', "defines no branch 'loop'"),
])
def test_ill_formed_event_trees_are_refused(body, match):
    with pytest.raises(ValueError, match=match):
        openpsa_to_python_text(_model(SYSTEMS, _simple_tree(body)))


# -- settings of gates, basic events and parameters; conditions; alignments ----------------

def _two_paths(one: str, two: str) -> str:
    return _simple_tree(f"""
      <fork functional-event="F">
        <path state="one">{one}<sequence name="S1"/></path>
        <path state="two">{two}<sequence name="S2"/></path>
      </fork>""")


def test_a_gate_set_on_a_path_is_read_with_its_formula_as_set():
    text = _model(SYSTEMS, _two_paths(
        _collect("FT_F"),
        '<set-gate name="FT_F.top"><and><basic-event name="f"/><basic-event name="g"/></and>'
        f'</set-gate>{_collect("FT_F")}'))
    sequences = _sequences(text, "ET")
    assert sequences["S1"] == pytest.approx(F, rel=1e-12)
    assert sequences["S2"] == pytest.approx(F * G, rel=1e-12)


def _equal_trees(one: str, two: str, house: str = "") -> str:
    """Fault trees `one` and `two`, whose tops are `either` and `c`, and `any` and `d`."""
    return f"""
      <define-fault-tree name="one">
        <define-gate name="top" role="private"><and><gate name="either"/>
          <basic-event name="c"/></and></define-gate>
        <define-gate name="either" role="private">{one}</define-gate>{house}
      </define-fault-tree>
      <define-fault-tree name="two">
        <define-gate name="top" role="private"><and><gate name="any"/>
          <basic-event name="d"/></and></define-gate>
        <define-gate name="any" role="private">{two}</define-gate>
      </define-fault-tree>"""


def test_a_shared_gate_set_on_a_path_leaves_its_equal_gates_as_they_are():
    trees = _equal_trees(f"<or>{_be('a', 'b')}</or>", f"<or>{_be('b', 'a')}</or>")
    both = _collect("one") + _collect("two")
    text = _model(trees, ABCD, _two_paths(both, f'<set-gate name="one.either"><and>'
                                                 f'{_be("a", "b")}</and></set-gate>{both}'))
    sequences = _sequences(text, "ET")
    assert sequences["S1"] == pytest.approx(EITHER * C * D, rel=1e-12)
    assert sequences["S2"] == pytest.approx(A * B * C * D, rel=1e-12)


def test_shared_gates_read_the_house_events_in_force_on_each_path():
    trees = _equal_trees(f'<or>{_be("a")}<and>{_be("b")}<house-event name="h"/></and></or>',
                         f'<or><and><house-event name="h"/>{_be("b")}</and>{_be("a")}</or>',
                         '<define-house-event name="h"/>')
    both = _collect("one") + _collect("two")
    text = _model(trees, ABCD, _two_paths(
        both, f'<set-house-event name="h"><constant value="true"/></set-house-event>{both}'))
    assert "shared_gates" in _module(text)
    sequences = _sequences(text, "ET")
    assert sequences["S1"] == pytest.approx(A * C * D, rel=1e-12)
    assert sequences["S2"] == pytest.approx(EITHER * C * D, rel=1e-12)


def test_a_basic_event_set_on_a_path_is_its_own_coin_flip_with_the_new_probability():
    text = _model(SYSTEMS, _two_paths(
        _collect("FT_F"),
        '<set-basic-event name="f"><float value="0.5"/></set-basic-event>'
        f'{_collect("FT_F")}{_collect("FT_G")}'))
    sequences = _sequences(text, "ET")
    assert sequences["S1"] == pytest.approx(F, rel=1e-12)
    assert sequences["S2"] == pytest.approx(0.5 * G, rel=1e-12)


def test_a_parameter_set_on_a_path_changes_the_basic_events_computed_from_it():
    text = _model(_tree(_be("a")), """
      <model-data>
        <define-parameter name="rate"><float value="1e-3"/></define-parameter>
        <define-parameter name="twice"><mul><float value="2"/><parameter name="rate"/></mul>
        </define-parameter>
        <define-basic-event name="a"><exponential><parameter name="twice"/>
          <float value="24"/></exponential></define-basic-event>
      </model-data>""", _two_paths(
        '<collect-formula><basic-event name="a"/></collect-formula>',
        '<set-parameter name="rate"><float value="1e-2"/></set-parameter>'
        '<collect-formula><basic-event name="a"/></collect-formula>'))
    sequences = _sequences(text, "ET")
    assert sequences["S1"] == pytest.approx(-math.expm1(-2e-3 * 24), rel=1e-12)
    assert sequences["S2"] == pytest.approx(-math.expm1(-2e-2 * 24), rel=1e-12)


def test_a_drawn_parameter_set_on_a_path_is_drawn_again():
    data = """<model-data>
        <define-parameter name="p"><beta-deviate><float value="2"/><float value="8"/>
          </beta-deviate></define-parameter>
        <define-basic-event name="a"><parameter name="p"/></define-basic-event>
        <define-basic-event name="b"><parameter name="p"/></define-basic-event>
      </model-data>"""
    text = _model(_tree(_be("a")), data, _simple_tree(
        '<collect-formula><basic-event name="a"/></collect-formula>'
        '<set-parameter name="p"><beta-deviate><float value="2"/><float value="8"/>'
        '</beta-deviate></set-parameter>'
        '<collect-formula><basic-event name="b"/></collect-formula><sequence name="S1"/>',
        sequences="S1"))
    # a reads p, b reads a new draw: E[p] E[p'], not E[p**2]
    assert _sequences(text, "ET", deviates="drawn")["S1"] == pytest.approx(0.2 * 0.2,
                                                                           rel=1e-12)


def test_a_condition_on_a_drawn_value_splits_the_path_by_it():
    from scipy.stats import beta
    text = _model(SYSTEMS, """<model-data><define-parameter name="p"><beta-deviate>
        <float value="2"/><float value="2"/></beta-deviate></define-parameter></model-data>""",
                  _simple_tree(f"""
        <if><lt><parameter name="p"/><float value="0.3"/></lt>{_collect('FT_F')}
          {_collect('FT_G')}</if><sequence name="S1"/>""", sequences="S1"))
    below = beta.cdf(0.3, 2, 2)
    estimate = _sequences(text, "ET", method="auto", deviates="drawn")["S1"]
    assert estimate.low <= below * F + (1 - below) * G <= estimate.high


def test_a_collected_expression_of_a_drawn_value_is_a_coin_flip_of_it():
    text = _model(SYSTEMS, """<model-data><define-parameter name="p"><beta-deviate>
        <float value="2"/><float value="8"/></beta-deviate></define-parameter></model-data>""",
                  _simple_tree('<collect-expression><parameter name="p"/></collect-expression>'
                               '<sequence name="S1"/>', sequences="S1"))
    assert _sequences(text, "ET", deviates="drawn")["S1"] == pytest.approx(0.2, rel=1e-12)


ALIGNMENT = """
  <define-alignment name="mission">
    <define-phase name="operation" time-fraction="0.75"/>
    <define-phase name="maintenance" time-fraction="0.25">
      <set-house-event name="out"><constant value="true"/></set-house-event>
    </define-phase>
  </define-alignment>"""


def test_an_alignment_draws_its_phase_with_the_time_fractions():
    text = _model("""
      <define-fault-tree name="FT">
        <define-gate name="top" role="private"><or><house-event name="out"/>
          <basic-event name="f"/></or></define-gate>
        <define-house-event name="out"/>
      </define-fault-tree>""", _events(f=F), ALIGNMENT,
                  _simple_tree(f"{_collect('FT')}<sequence name=\"S1\"/>", sequences="S1"))
    module = _module(text)
    assert _sequences(text, "ET_mission")["S1"] == pytest.approx(0.75 * F + 0.25,
                                                                 rel=1e-12)
    assert float(prob(module["top_FT_top_mission"])) == pytest.approx(0.75 * F + 0.25,
                                                                      rel=1e-12)
    assert float(prob(module["top_FT_top"])) == pytest.approx(F, rel=1e-12)


def test_an_initiating_event_collecting_a_parameter_has_a_frequency_program():
    text = _model(SYSTEMS, _simple_tree(f"{_collect('FT_F')}<sequence name=\"S1\"/>",
                                        sequences="S1"),
                  '<define-initiating-event name="IE" event-tree="ET">'
                  '<parameter name="rate"/></define-initiating-event>'
                  '<model-data><define-parameter name="rate"><float value="0.5"/>'
                  '</define-parameter></model-data>')
    source = openpsa_to_python_text(text)
    assert "def frequency_IE() -> Real:\n    return Real.const(0.5)" in source


@pytest.mark.parametrize("extra, body, match", [
    (_group("beta-factor", ["x", "y"], _float(0.01), [(None, _float(0.1))]),
     '<set-basic-event name="x"><float value="0.5"/></set-basic-event><sequence name="S1"/>',
     "whose probability the group gives"),
    ("", '<set-gate name="FT_F.top"><gate name="FT_F.top"/></set-gate>'
         f'{_collect("FT_F")}<sequence name="S1"/>', "depend on each other in a loop"),
])
def test_ill_formed_settings_are_refused(extra, body, match):
    text = _model(SYSTEMS, f'<define-fault-tree name="CCF">{extra}</define-fault-tree>'
                  if extra else "", _simple_tree(body, sequences="S1"))
    with pytest.raises(ValueError, match=match):
        openpsa_to_python_text(text)


def test_phases_that_do_not_fill_the_mission_are_refused():
    text = _model(SYSTEMS, ALIGNMENT.replace("0.25", "0.2"), _simple_tree(
        f"{_collect('FT_F')}<sequence name=\"S1\"/>", sequences="S1"))
    with pytest.raises(ValueError, match="sum to 0.95, not 1"):
        openpsa_to_python_text(text)
