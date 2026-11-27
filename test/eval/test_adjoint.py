"""Environments by the backward pass, against contractions with a leaf replaced by each unit
vector in turn, on random programs."""
from dataclasses import replace
from math import exp, prod

import numpy as np
import pytest

from pylea import DPP, Bool, flip, observe
from pylea.compile.lower import compile_program
from pylea.compile.network import Ones, Tensor
from pylea.eval.adjoint import _Backward, environments
from pylea.eval.backend import NumpyBackend
from pylea.eval.interp import evaluate
from pylea.ir.prim import Prim
from test.compile.random_programs import random_program

KAPPA_FORCING_SLICES = 3


def _shape(leaf) -> tuple[int, ...]:
    return leaf.shape if isinstance(leaf, Tensor) else leaf.dims


def _matrix_shape(plans, leaf) -> tuple[int, int]:
    """The shape of the matrix behind `leaf`, whose entries it holds in its own shape."""
    if isinstance(leaf, Ones):
        return prod(leaf.dims), 1
    if isinstance(leaf.callee, Prim):
        return leaf.callee.matrix.shape
    plan = plans[leaf.callee]
    return 1 << plan.out_bits, 1 << plan.in_bits


def _separately(plans, root, k, seed) -> np.ndarray:
    """The environment of leaf `k`, one entry per contraction with the leaf replaced by a
    unit vector."""
    return np.exp(_separate_logs(plans, root, k, seed))


def _separate_logs(plans, root, k, seed) -> np.ndarray:
    """The natural logs of `_separately`'s entries, minus infinity for zero, which keep
    magnitudes float64 cannot hold."""
    plan = plans[root]
    leaf = plan.leaves[k]
    rows, columns = _matrix_shape(plans, leaf)
    reduce = leaf.reduce if isinstance(leaf, Tensor) else ()
    found = []
    for e in range(rows * columns):
        unit = np.zeros(rows * columns)
        unit[e] = 1.0
        leaves = list(plan.leaves)
        leaves[k] = Tensor(Prim.from_matrix(unit.reshape(rows, columns)), _shape(leaf), reduce)
        array, scale = evaluate({**plans, root: replace(plan, leaves=tuple(leaves))}, root)
        weighted = float(seed @ array.reshape(-1))
        found.append(np.log(weighted) + scale if weighted > 0.0 else -np.inf)
    return np.array(found)


def _value(env) -> np.ndarray:
    return env.array.reshape(-1) * exp(env.log_scale)


def _programs(n: int, kappa=None):
    """`n` random programs compiled with `kappa`, small enough to compare entry by entry;
    with `kappa`, only those whose root's plan is sliced, single bodies of ten ops being
    the random programs sliced most often."""
    rng = np.random.default_rng(1)
    made = 0
    while made < n:
        prog = random_program(rng) if kappa is None else random_program(rng, 1, 10)
        plans, root = compile_program(prog, kappa=kappa)
        if sum(prod(s) for s in plans[root].shapes) > 4096:
            continue
        if kappa is not None and not plans[root].sliced_dims:
            continue
        made += 1
        plan = plans[root]
        seed = rng.random(1 << (plan.out_bits + plan.in_bits))
        yield plans, root, seed


def test_environments_equal_separate_contractions():
    for plans, root, seed in _programs(25):
        leaves = range(len(plans[root].leaves))
        [found] = environments(plans, root, leaves, [seed])
        for k in leaves:
            expected = _separately(plans, root, k, seed)
            np.testing.assert_allclose(_value(found[k]), expected, rtol=1e-10,
                                       atol=1e-14 * max(1.0, np.abs(expected).max()))


def test_environments_are_exact_under_slicing():
    for plans, root, seed in _programs(25, kappa=KAPPA_FORCING_SLICES):
        leaves = range(len(plans[root].leaves))
        [found] = environments(plans, root, leaves, [seed])
        for k in leaves:
            expected = _separately(plans, root, k, seed)
            np.testing.assert_allclose(_value(found[k]), expected, rtol=1e-10,
                                       atol=1e-14 * max(1.0, np.abs(expected).max()))


def test_environments_of_rare_reports_are_certified_and_correct():
    @DPP
    def two_reports() -> Bool:
        a = flip(0.5)
        b = (flip(1e-170) & a) | (flip(3e-170) & ~a)
        c = (flip(1e-170) & a) | (flip(3e-170) & ~a)
        observe(b & c)
        return a

    plans, root = compile_program(two_reports.program())
    seed = np.array([0.0, 1.0])
    leaves = range(len(plans[root].leaves))
    [found] = environments(plans, root, leaves, [seed])
    assert {env.path for env in found.values()} == {"extended"}
    for k in leaves:
        # Compared relative to the largest entry, the magnitudes, near 1e-340 and below,
        # having no float64 form.
        logs = _separate_logs(plans, root, k, seed)
        got = found[k].array.reshape(-1)
        if np.isfinite(logs).any():
            np.testing.assert_allclose(got / got.max(), np.exp(logs - logs.max()), rtol=1e-10)


def test_a_leaf_times_its_environment_gives_the_result():
    for plans, root, seed in _programs(25):
        plan = plans[root]
        array, scale = evaluate(plans, root)
        total = float(seed @ array.reshape(-1)) * exp(scale)
        [found] = environments(plans, root, range(len(plan.leaves)), [seed])
        for k, leaf in enumerate(plan.leaves):
            if isinstance(leaf, Ones):
                matrix = np.ones(prod(leaf.dims))
            elif isinstance(leaf.callee, Prim):
                matrix = leaf.callee.matrix.reshape(-1)
            else:
                callee, callee_scale = evaluate(plans, leaf.callee)
                matrix = callee.reshape(-1) * exp(callee_scale)
            assert float(_value(found[k]) @ matrix) == pytest.approx(total, rel=1e-10,
                                                                     abs=1e-300)


def test_numpy_and_torch_environments_agree():
    pytest.importorskip("torch")
    from pylea.eval.backend import TorchBackend

    for plans, root, seed in _programs(10, kappa=KAPPA_FORCING_SLICES):
        leaves = range(len(plans[root].leaves))
        [numpy] = environments(plans, root, leaves, [seed])
        [torch] = environments(plans, root, leaves, [seed], backend=TorchBackend("cpu"))
        for k in leaves:
            np.testing.assert_allclose(_value(torch[k]), _value(numpy[k]), rtol=1e-12,
                                       atol=1e-300)


def test_recomputation_gives_the_environments_of_keeping_every_value():
    for kappa in (None, KAPPA_FORCING_SLICES):
        for plans, root, seed in _programs(15, kappa=kappa):
            leaves = range(len(plans[root].leaves))
            [kept] = environments(plans, root, leaves, [seed])
            [recomputed] = environments(plans, root, leaves, [seed], budget=0)
            for k in leaves:
                np.testing.assert_array_equal(_value(recomputed[k]), _value(kept[k]))


def test_the_reverse_pass_keeps_no_more_than_its_budget():
    for kappa in (None, KAPPA_FORCING_SLICES):
        for plans, root, seed in _programs(15, kappa=kappa):
            leaves = list(range(len(plans[root].leaves)))
            for budget in (0, 8, 64, 10**9):
                backward = _Backward(plans, root, leaves, NumpyBackend(), budget)
                backward.environments([seed])
                assert backward.peak_held <= budget


def test_a_wrong_seed_or_leaf_raises():
    plans, root, seed = next(_programs(1))
    with pytest.raises(ValueError, match="entries; the root's result has"):
        environments(plans, root, [0], [np.ones(seed.size + 1)])
    with pytest.raises(ValueError, match="non-negative"):
        environments(plans, root, [0], [-seed])
    with pytest.raises(ValueError, match="is not a leaf"):
        environments(plans, root, [len(plans[root].leaves)], [seed])


def test_the_logarithms_keep_entries_the_array_cannot_hold():
    @DPP
    def guarded() -> Bool:
        x = flip(0.5)
        observe(x | (flip(1e-200) & flip(1e-200)))
        return x

    plans, root = compile_program(guarded.program())
    plan = plans[root]
    k = next(k for k, leaf in enumerate(plan.leaves)
             if isinstance(leaf, Tensor) and isinstance(leaf.callee, Prim)
             and leaf.callee.matrix.tolist() == [[0.5], [0.5]])
    [found] = environments(plans, root, [k], [np.array([1.0, 1.0])])
    env = found[k]
    logs = env.log_array.reshape(-1)
    assert env.path == "extended"
    assert np.isfinite(logs).all()                      # both entries are positive
    assert logs[0] - logs[1] == pytest.approx(-400 * np.log(10.0), rel=1e-9)
