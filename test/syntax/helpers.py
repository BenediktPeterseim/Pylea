"""Shared helpers for the front-end tests."""
import numpy as np


def matrix_of(dpp, **kwargs) -> np.ndarray:
    """The ``(2**out_bits, 2**in_bits)`` matrix of a DPP, at its true magnitude."""
    array, scale = dpp.compiled(**kwargs).matrix()
    return np.asarray(array, dtype=float) * np.exp(scale)


def _assert_proportional(a: np.ndarray, b: np.ndarray) -> None:
    """Nothing, or an assertion failure unless ``a == c * b`` for some positive `c`."""
    assert a.shape == b.shape, f"Shape mismatch: {a.shape} vs {b.shape}"
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)
    if a_norm == 0 and b_norm == 0:
        return
    assert a_norm > 0 and b_norm > 0, (
        f"One matrix is zero but the other is not:\n{a}\nvs\n{b}")
    assert np.allclose(a / a_norm, b / b_norm), (
        f"Matrices are not proportional:\n{a}\nvs\n{b}")


class RandomModel:
    """A random DPP of `levels` levels, each taking one `Bool` and calling the level below,
    with every variable it makes bound to an entry of a dict `v`, so that each has a name.

    A level's body draws coin flips, combines variables with gates, calls the level below,
    and observes the disjunction of two variables now and then; its input is ``v['x0']``
    and the variable made by step `k` is ``v['xk']``.  The plan is drawn once, from `seed`.
    `dpp` traces it, with each level called through one shared DPP, or with one DPP per
    call and some variables written as constants after the step defining them, which is
    the program `pylea.syntax.traced.Traced.do` must give.  `names` lists the name of every
    `Bool` variable the steps make, through calls too, with the probability of its coin
    flip or `None`.
    """

    KINDS = ("flip", "flip", "and", "or", "not", "call", "observe")

    def __init__(self, seed: int, levels: int = 2, steps: int = 5) -> None:
        rng = np.random.default_rng(seed)
        self.plans: list[list[tuple]] = []
        for level in range(levels):
            plan: list[tuple] = []
            made = 1                                    # v['x0'] is the input
            for _ in range(steps):
                kind = str(rng.choice([k for k in self.KINDS
                                       if k != "call" or level > 0]))
                pick = lambda: int(rng.integers(0, made))   # noqa: E731
                if kind == "flip":
                    plan.append(("flip", round(float(rng.uniform(0.05, 0.95)), 3)))
                elif kind in ("and", "or"):
                    plan.append((kind, pick(), pick()))
                elif kind in ("not", "call"):
                    plan.append((kind, pick()))
                else:
                    plan.append(("observe", pick(), pick()))
                    continue
                made += 1
            self.plans.append(plan)

    def names(self, level: int | None = None) -> list[tuple[str, float | None]]:
        """The name of every variable the steps of `level`, the top one by default, make,
        followed by those inside each call, with the probability of each coin flip."""
        level = len(self.plans) - 1 if level is None else level
        found: list[tuple[str, float | None]] = []
        k = 1
        for step in self.plans[level]:
            if step[0] == "observe":
                continue
            name = f"v['x{k}']"
            found.append((name, step[1] if step[0] == "flip" else None))
            if step[0] == "call":
                found += [(f"{name}/{inner}", p) for inner, p in self.names(level - 1)]
            k += 1
        return found

    def dpp(self, constants: dict[str, bool] | None = None, level: int | None = None,
            shared: dict | None = None):
        """The DPP of `level`, the top one by default.

        Without `constants`, every call of a level is a call of one shared DPP.  With them,
        each call of a level is a DPP of its own, and the variable each name in
        `constants` names is the given constant, after the step defining it has run.
        """
        from pylea import DPP, Bool, flip, observe

        level = len(self.plans) - 1 if level is None else level
        constants = constants or {}
        shared = {} if shared is None else shared
        plan = self.plans[level]

        def below(k: int):
            inner = {name[len(f"v['x{k}']/"):]: value for name, value in constants.items()
                     if name.startswith(f"v['x{k}']/")}
            if inner or level - 1 not in shared:
                made = self.dpp(inner, level - 1, shared if not inner else {})
                if not inner and not constants:
                    shared[level - 1] = made
                return made
            return shared[level - 1]

        callees = {k: below(k) for k, step in enumerate(_numbered(plan), 1)
                   if step[0] == "call"}

        def body(x: Bool) -> Bool:
            v = {"x0": x}
            k = 1
            for step in plan:
                kind = step[0]
                if kind == "observe":
                    observe(v[f"x{step[1]}"] | v[f"x{step[2]}"])
                    continue
                if kind == "flip":
                    value = flip(step[1])
                elif kind == "and":
                    value = v[f"x{step[1]}"] & v[f"x{step[2]}"]
                elif kind == "or":
                    value = v[f"x{step[1]}"] | v[f"x{step[2]}"]
                elif kind == "not":
                    value = ~v[f"x{step[1]}"]
                else:
                    value = callees[k](v[f"x{step[1]}"])
                if f"v['x{k}']" in constants:
                    value = Bool.const(constants[f"v['x{k}']"])
                v[f"x{k}"] = value
                k += 1
            return v[f"x{k - 1}"]

        return DPP(body, name=f"level{level}")


def _numbered(plan):
    """The steps of `plan` that make a variable, in order."""
    return [step for step in plan if step[0] != "observe"]
