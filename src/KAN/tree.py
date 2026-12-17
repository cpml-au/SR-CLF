"""Formula trees in the GP's syntax: build, evaluate, size and write them, and convert sympy expressions.

A tree is ("x", i) for the state x_{i+1}, ("c", value) for a number, or (primitive, child, ...) with the GP's
primitives add, sub, mul, neg, sin, exp and aq (analytic quotient aq(p, q) = p / sqrt(1 + q^2)).  text() writes
the GP's prefix string, in which every number becomes one tunable constant `a`.  to_tree() converts a sympy
expression; cos(z) is written sin(z + pi/2) and tanh(z) as aq(s, s) with s = (exp(z) - exp(-z))/2, both exact.
Integer powers 1..6 become products and (1 + q^2)^(-1/2) an analytic quotient; any other function or power
raises NotWritable.
"""
from __future__ import annotations

import math
import os

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

MAX_NODES, MAX_CONSTANTS = 800, 400          # size limits of the GP's encoder (src/CPU/encode.py)

# ---- trees: ("x", i) | ("c", value) | (primitive, child, ...) -------------------------------------------------------
_OPS = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "neg": np.negative, "sin": np.sin, "exp": np.exp,
        "aq": lambda p, q: p / np.sqrt(1.0 + q * q)}


def const(v):
    return ("c", float(v))


def size(t):
    """Number of nodes of the tree."""
    return 1 if t[0] in ("x", "c") else 1 + sum(size(s) for s in t[1:])


def fold(op, trees):
    """Left fold of the trees that are not None, the largest first (a shallow evaluator stack); None if there is none."""
    trees = sorted((t for t in trees if t is not None), key=size, reverse=True)
    out = trees[0] if trees else None
    for t in trees[1:]:
        out = (op, out, t)
    return out


def value(t, X):
    """The tree evaluated at the rows of X (shape (N, n))."""
    if t[0] == "x":
        return X[:, t[1]]
    if t[0] == "c":
        return np.full(X.shape[0], t[1])
    return _OPS[t[0]](*(value(s, X) for s in t[1:]))


def text(t, constants):
    """The GP's prefix string; every number becomes one tunable `a`, numbered left to right as the encoder numbers them."""
    if t[0] == "x":
        return f"x{t[1] + 1}"
    if t[0] == "c":
        constants.append(t[1])
        return "a"
    return f"{t[0]}(" + ", ".join(text(s, constants) for s in t[1:]) + ")"


# ---- a sympy expression as a tree of the GP's primitives -------------------------------------------------------------
class NotWritable(ValueError):
    """The expression uses a function or power the GP's primitives cannot write."""


def _root(e):
    """q with q*q == e, read off the structure (a number, an even power, a product of those); None otherwise."""
    if e.is_Number:
        return sp.sqrt(e) if e >= 0 else None
    if e.is_Pow and e.exp.is_Integer and e.exp > 0 and e.exp % 2 == 0:
        return e.base ** (e.exp // 2)
    if e.is_Pow and e.exp == -1 and _aq_argument(e.base ** sp.Rational(-1, 2)) is not None:
        return e.base ** sp.Rational(-1, 2)                 # 1/(1 + r^2), the square of a nested analytic quotient
    if e.is_Mul:
        parts = [_root(a) for a in e.args]
        return None if any(p is None for p in parts) else sp.Mul(*parts)
    return None


def _aq_argument(e):
    """q when e == (1 + q^2)^(-1/2), PyOperon's analytic quotient as sympy reads it; None otherwise."""
    if not (e.is_Pow and e.exp.is_Number and float(e.exp) == -0.5 and e.base.is_Add):
        return None
    ones = [a for a in e.base.args if a.is_Number and abs(float(a) - 1.0) < 1e-12]
    return _root(e.base - ones[0]) if len(ones) == 1 else None


def to_tree(e, x):
    """A sympy expression as a tree.  x is the tree put in place of the symbol of a one-symbol expression, or a dict
    {symbol: tree} for an expression in several symbols."""
    if e.is_Symbol:
        return x[e] if isinstance(x, dict) else x
    if e.is_number:
        return const(e.evalf())
    if e.func in (sp.sin, sp.exp):
        return (e.func.__name__, to_tree(e.args[0], x))
    if e.func is sp.cos:
        return ("sin", ("add", to_tree(e.args[0], x), const(math.pi / 2)))
    if e.func is sp.tanh:                                   # tanh z = sinh z / sqrt(1 + sinh^2 z)
        z = to_tree(e.args[0], x)
        s = ("mul", const(0.5), ("sub", ("exp", z), ("exp", ("neg", z))))
        return ("aq", s, s)
    if e.is_Add:
        return fold("add", [to_tree(a, x) for a in e.args])
    if e.is_Mul:
        quotient = [_aq_argument(a) for a in e.args]
        t = fold("mul", [to_tree(a, x) for a, q in zip(e.args, quotient) if q is None]) or const(1.0)
        for q in quotient:
            if q is not None:
                t = ("aq", t, to_tree(q, x))
        return t
    if e.is_Pow:
        q = _aq_argument(e)
        if q is not None:
            return ("aq", const(1.0), to_tree(q, x))
        if e.exp.is_Integer and 1 <= e.exp <= 6:
            return fold("mul", [to_tree(e.base, x)] * int(e.exp))
        raise NotWritable(f"power {e.exp}")
    raise NotWritable(e.func.__name__)


# ---- goodness of fit --------------------------------------------------------------------------------------------------
def r_squared(y, f):
    """Coefficient of determination of the prediction f for the data y (1 when y is constant)."""
    ss = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 if ss == 0.0 else 1.0 - float(np.sum((y - f) ** 2)) / ss
