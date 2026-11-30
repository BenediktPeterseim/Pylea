"""Diagrams of PPs: continuous variables as open dots, continuous operations as boxes
labelled as the listing writes them."""
from pylea import PP, Bool, Probability, Rate, exp, flip
from pylea.draw.glyph import GlyphKind
from pylea.draw.sketch import sketch_of


@PP
def cooling_fails() -> Bool:
    q = Probability.beta(2, 198)
    lam = Rate.gamma(1.26, 7.17e6)
    fails_to_run = 1 - exp(-24 * lam)
    pump_a = flip(q) | flip(fails_to_run)
    pump_b = flip(q) | flip(fails_to_run)
    return pump_a & pump_b


def test_a_continuous_variable_is_drawn_as_its_own_kind_of_dot():
    assembly = cooling_fails._assembled()
    root = assembly.program.root
    sketch = sketch_of(assembly.program, op_names=assembly.op_names.get(root, {}),
                       wire_names=cooling_fails._labels())
    dots = {n.label: n.kind for n in sketch.nodes if n.op is None and n.label}
    assert dots["q"] is GlyphKind.CONTINUOUS and dots["lam"] is GlyphKind.CONTINUOUS
    assert dots["pump_a"] is GlyphKind.DOT
    boxes = [n.label for n in sketch.nodes if n.op is not None]
    assert "Probability.beta(2, 198)" in boxes and "exp" in boxes
    assert boxes.count("flip") == 4


def test_a_diagram_of_a_pp_and_of_its_eliminated_dpp_render():
    svg = cooling_fails.diagram().svg()
    assert ">fails_to_run<" in svg and "Rate.gamma(1.26, 7170000)" in svg
    assert cooling_fails.eliminated().diagram().svg().startswith("<svg")
