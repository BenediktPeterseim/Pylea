"""`DATA` tables, which the batched evaluation of a PP fills anew for each part: the
simplifier never reads their matrices nor composes them with other ops, so the program it
gives for one part serves every part."""
import numpy as np

from pylea.ir.body import BodyBuilder
from pylea.ir.prim import Prim, Tag
from pylea.ir.program import Program
from pylea.simplify import simplify


def _tables(program: Program) -> list[Prim]:
    return [op.callee for b in program.bodies for op in b.ops
            if isinstance(op.callee, Prim) and op.callee.tag is Tag.DATA]


def test_the_simplifier_leaves_data_tables_as_they_are():
    b = BodyBuilder()
    index = (b.fresh(1), b.fresh(1))
    coin = Prim.data_table(0, 2, 1, True, [[0.9, 0.5, 0.2, 1.0], [0.1, 0.5, 0.8, 0.0]])
    held = Prim.data_table(1, 2, 1, True, [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
    weight = Prim.data_table(2, 2, 0, False, [[0.0, 0.0, 1.0, 0.0]])
    (x,) = b.emit(coin, index)
    (y,) = b.emit(held, index)
    (z,) = b.emit(Prim.not_(), (y,))                # would fold into a table
    b.emit(Prim.observe(), (x,))                    # would be composed into its producer
    b.emit(weight, index)                           # admits one pattern of the index
    (out,) = b.emit(Prim.and_(), (z, b.emit(Prim.flip(0.5), ())[0]))
    program = Program((b.finish(index, (out,)),), 0)
    simplified = simplify(program)
    kept = _tables(simplified)
    assert sorted(t.params[0] for t in kept) == [0, 1, 2]
    for t in kept:
        original = {0: coin, 1: held, 2: weight}[t.params[0]]
        assert t.data is original.data              # the same matrix, not a product
    readers = [op for b_ in simplified.bodies for op in b_.ops
               if set(op.args) & set(simplified.main.inputs)]
    assert all(isinstance(op.callee, Prim) and op.callee.tag is Tag.DATA for op in readers)
    assert len(simplified.main.inputs) == 2
    np.testing.assert_array_equal(kept[0].matrix, kept[0].data)
