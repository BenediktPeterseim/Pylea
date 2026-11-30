"""The PP IR: kinds checked as ops are recorded, interning, validation, and the semantics
at fixed parameter values against the DPP written with those numbers."""
import numpy as np
import pytest

from pylea import DPP, Bool, Enum, flip
from pylea.ir.body import ArityError, Body, Op
from pylea.ir.prim import Prim
from pylea.ir.reference import semantics
from pylea.pp.ir import (SCALAR, Apply, Categorical, Component, Constant, Draw, Flip,
                         Operation, PPBody, PPBodyBuilder, PPOp, PPProgram, Simplex,
                         intern, intern_with_remap, validate)
from pylea.pp.priors import Beta, Dirichlet, Gamma
from pylea.pp.reference import fixed, parameters, semantics_at


def _patterns(t) -> tuple[int, ...]:
    """The bit pattern of each element of the `Enum` `t`, as an integer."""
    return tuple(int("".join("1" if bit else "0" for bit in t.encoding()(e).to_bits()), 2)
                 for e in t.elements)


def _coin_body() -> PPBody:
    """A body drawing ``theta ~ Beta(2, 3)`` and returning a coin flip of it."""
    b = PPBodyBuilder()
    (theta,) = b.emit(Draw(Beta(2, 3)), ())
    (x,) = b.emit(Flip(), (theta,))
    return b.finish(inputs=(), outputs=(x,))


def test_a_continuous_wire_cannot_feed_a_discrete_primitive():
    b = PPBodyBuilder()
    (theta,) = b.emit(Draw(Beta(1, 1)), ())
    (x,) = b.emit(Flip(), (theta,))
    with pytest.raises(ArityError, match="AND: argument 1 is a real number, expected 1 bit"):
        b.emit(Prim.and_(), (x, theta))
    with pytest.raises(ArityError, match="argument 0 is 1 bit, expected a real number"):
        b.emit(Flip(), (x,))
    (w,) = b.emit(Draw(Dirichlet((1.0, 1.0, 1.0))), ())
    with pytest.raises(ArityError, match="expected a point of a simplex over 2 elements"):
        b.emit(Categorical((0, 1), 1), (w,))


def test_equal_pp_bodies_are_interned_once():
    caller = PPBodyBuilder(bodies=[_coin_body(), _coin_body()])
    (a,) = caller.emit(0, ())
    (c,) = caller.emit(1, ())
    (out,) = caller.emit(Prim.or_(), (a, c))
    prog = PPProgram((_coin_body(), _coin_body(), caller.finish((), (out,))), root=2)
    merged, remap = intern_with_remap(prog)
    assert len(merged.bodies) == 2
    assert remap[0] == remap[1]
    validate(merged)


def test_a_dpp_body_in_a_pp_program_is_unchanged():
    @DPP
    def gate(a: Bool, b: Bool) -> Bool:
        return a & ~b

    dpp_body = gate.program().main
    b = PPBodyBuilder(bodies=[dpp_body])
    (theta,) = b.emit(Draw(Beta(2, 3)), ())
    (x,) = b.emit(Flip(), (theta,))
    (y,) = b.emit(Flip(), (theta,))
    (z,) = b.emit(0, (x, y))
    prog = intern(PPProgram((dpp_body, b.finish((), (z,))), root=1))
    validate(prog)
    assert [type(body) for body in prog.bodies] == [Body, PPBody]
    assert prog.bodies[0] == dpp_body


def test_at_fixed_parameters_the_semantics_is_that_of_the_dpp_with_those_numbers():
    class Party(Enum):
        elements = ("con", "lab", "lib")

    @DPP
    def written(x: Bool) -> tuple[Bool, Party]:
        sensors = [flip(0.2) for _ in range(3)]
        rate = 1 - np.exp(-24 * 1e-2)
        pump = flip(rate) | x
        vote = Party.random([0.5, 0.3, 0.2])
        return (sensors[0] & sensors[1]) | (sensors[2] & pump), vote

    @DPP
    def two_of(a: Bool, b: Bool) -> Bool:
        return a & b

    b = PPBodyBuilder(bodies=[two_of.program().main])
    x = b.fresh(1)
    (theta,) = b.emit(Draw(Beta(2, 8)), ())
    s0, s1, s2 = (b.emit(Flip(), (theta,))[0] for _ in range(3))
    (lam,) = b.emit(Draw(Gamma(1.5, 100.0)), ())
    (one,) = b.emit(Constant(1.0), ())
    (t,) = b.emit(Constant(-24.0), ())
    (scaled,) = b.emit(Apply(Operation.MUL), (t, lam))
    (survives,) = b.emit(Apply(Operation.EXP), (scaled,))
    (fails,) = b.emit(Apply(Operation.SUB), (one, survives))
    (pump0,) = b.emit(Flip(), (fails,))
    (pump,) = b.emit(Prim.or_(), (pump0, x))
    (first,) = b.emit(0, (s0, s1))
    (second,) = b.emit(Prim.and_(), (s2, pump))
    (top,) = b.emit(Prim.or_(), (first, second))
    (w,) = b.emit(Draw(Dirichlet((5.0, 3.0, 2.0))), ())
    vote = b.emit(Categorical(_patterns(Party), Party.nbits()), (w,))
    prog = PPProgram((two_of.program().main, b.finish((x,), (top, *vote))), root=1)
    validate(prog)
    assert parameters(prog) == [Beta(2, 8), Gamma(1.5, 100.0), Dirichlet((5.0, 3.0, 2.0))]

    got = semantics_at(prog, [0.2, 1e-2, [0.5, 0.3, 0.2]])
    want = semantics(written.program())
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=1e-14, atol=1e-16)


def test_each_call_of_a_pp_body_draws_its_own_parameter():
    caller = PPBodyBuilder(bodies=[_coin_body()])
    (a,) = caller.emit(0, ())
    (c,) = caller.emit(0, ())
    (out,) = caller.emit(Prim.and_(), (a, c))
    prog = PPProgram((_coin_body(), caller.finish((), (out,))), root=1)
    assert parameters(prog) == [Beta(2, 3), Beta(2, 3)]
    assert semantics_at(prog, [0.5, 0.2]).ravel().tolist() == pytest.approx([0.9, 0.1])


def test_validation_refuses_a_dpp_body_calling_a_pp_body_and_a_wrong_kind():
    dpp_caller = Body((1,), (), (0,), (Op(0, (), (0,)),))
    with pytest.raises(ValueError, match="DPP body calling the PP body 0"):
        validate(PPProgram((_coin_body(), dpp_caller), root=1))
    wrong = PPBody((SCALAR, 1), (), (1,), (PPOp(Constant(0.5), (), (0,)),
                                           PPOp(Component(0, 2), (0,), (1,))))
    with pytest.raises(ValueError, match="is a real number, expected a point of a simplex"):
        validate(PPProgram((wrong,), root=0))


def test_a_value_outside_a_priors_support_or_a_flip_outside_zero_one_raises():
    prog = PPProgram((_coin_body(),), root=0)
    with pytest.raises(ValueError, match="outside the support"):
        fixed(prog, [1.5])
    with pytest.raises(ValueError, match="has 1 draws; got 2"):
        fixed(prog, [0.5, 0.5])
    assert Simplex(3) != Simplex(2)
