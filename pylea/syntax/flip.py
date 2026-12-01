"""The coin flip primitive.

`flip(p)` is a Boolean variable true with probability `p`, held as a float so that any
probability a double represents survives.  A positive `p` that a double cannot tell from 0,
or one below 1 that it cannot tell from 1, is refused rather than rounded, since rounding
would turn an improbable event into an impossible or a certain one.
"""
import numbers
from fractions import Fraction
from typing import TYPE_CHECKING

from pylea.ir.prim import Prim
from pylea.syntax.dpp import Bool, Primitive
from pylea.syntax.variable import Continuous, Variable, is_bool

if TYPE_CHECKING:
    from pylea.syntax.continuous import Real

# The smallest positive probability a float tells from 0.  A positive `p` below it is
# rejected rather than rounded, since rounding an improbable event to an impossible one
# would give a wrong answer with no warning.
_MIN_P = 5e-324          # the smallest positive subnormal double


def flip(p: "float | Fraction | Real") -> Bool:
    """A coin flip: a Boolean variable that is true with probability `p`.

    `p` is a real number: a Python or numpy integer or float, or a `Fraction`.  It is held
    as a float, so any probability a double can represent is kept, and a probability of
    1e-300 stays 1e-300.  An integer or a `Fraction` is tested against [0, 1] before it
    is rounded, so a fraction just above 1 is refused rather than rounded to 1.

        >>> from pylea import DPP, Bool, prob
        >>> @DPP
        ... def coin() -> Bool:
        ...     return flip(0.3)
        >>> prob(coin)
        0.3

    Inside a `pylea.syntax.pp.PP`, `p` may be a continuous variable whose range lies
    within [0, 1], such as a parameter drawn by `pylea.syntax.continuous.Probability.beta`;
    the coin flip then reads it.

    Raises `ValueError` if `p` is outside [0, 1], if a positive `p` is too small for a
    double to tell from 0, or if a `p` below 1 is too close to 1 to tell from certainty.
    Raises `TypeError` for a `bool`, which is a value rather than a probability, and for
    a variable: a probability that depends on a variable is written with
    `pylea.syntax.dpp.Bool.match`, as ``x.match({True: flip(0.9), False: flip(0.1)})``.
    Must be called inside an active definition.
    """
    if isinstance(p, Continuous):
        from pylea.syntax.continuous import Real, flip_of
        if not isinstance(p, Real):
            raise TypeError(f"flip: the probability must be a real variable; got a "
                            f"{type(p).__name__}")
        return flip_of(p)
    if is_bool(p):
        raise TypeError(f"flip({p!r}): a bool is not a probability; a constant is written "
                        f"Bool.const({bool(p)!r})")
    if isinstance(p, Variable):
        raise TypeError("flip: the probability must be a number; a probability that "
                        "depends on a variable is written with match, as "
                        "x.match({True: flip(0.9), False: flip(0.1)})")
    value = checked_probability(p, f"flip({p!r})")
    return Primitive(
        input_types=tuple(),
        output_types=(Bool,),
        name=f"_FLIP__{value!r}_",
        prim=Prim.flip(value),
        label=f"flip({value!r})",
    )()


def checked_probability(p, where: str) -> float:
    """`p`, a probability given as a number, as a float; `flip` and the rows of
    `pylea.syntax.dpp.Bool.cpt` take probabilities this way.

    `p` is a Python or numpy integer or float, or a `Fraction`.  An integer or a `Fraction`
    is tested against [0, 1] before it is rounded, so a fraction just above 1 is refused
    rather than rounded to 1.

        >>> checked_probability(Fraction(1, 4), "flip")
        0.25

    Raises `ValueError`, starting with `where`, for a number outside [0, 1], a positive one
    too small for a double to tell from 0, and one below 1 too close to 1 to tell from
    certainty; `TypeError` for anything that is not a real number, a `bool` included.
    """
    if is_bool(p) or not isinstance(p, numbers.Real):
        raise TypeError(f"{where}: the probability must be a real number; got {p!r} "
                        f"({type(p).__name__})")
    if isinstance(p, numbers.Rational):
        exact = Fraction(int(p.numerator), int(p.denominator))
        if not 0 <= exact <= 1:
            raise ValueError(f"{where}: expected a probability between 0 and 1; got {p}.")
        value = exact.numerator / exact.denominator
        if value == 0.0 and exact > 0:
            raise ValueError(
                f"{where}: probability is below {_MIN_P:.3e}, the smallest a float "
                f"tells from 0, and would be indistinguishable from an impossible event.")
        if value == 1.0 and exact < 1:
            raise ValueError(
                f"{where}: probability is within 2**-53 of 1 and would be "
                f"indistinguishable from a certain event.")
        return value
    value = float(p)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{where}: expected a probability between 0 and 1; got {p}.")
    return value
