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


def _tree(formula: str, name: str = "T", gate: str = "top") -> str:
    return (f'<define-fault-tree name="{name}"><define-gate name="{gate}">{formula}'
            "</define-gate></define-fault-tree>")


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


def test_a_parameter_of_one_container_is_passed_to_the_drawing_of_another():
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
    assert module["T_events"].input_types() and not module["model_data_events"].input_types()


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
