"""Signal expression engine: parsing, evaluation, classification, windowing.

Pure math — no images, no tracing. An expression like ``2*sin(2*t-1) + u(t-3)``
is parsed into a whitelisted AST and evaluated directly on numpy grids.

Supported names:
    sin cos tan sinh cosh tanh asin acos atan   (aliases: arcsin, sin^-1, ...)
    u ramp rect tri sinc
    constants: pi e tau
Arithmetic: + - * / ** and parentheses. Mirroring is just ``f(-t)``.
"""

from __future__ import annotations

import ast
import math
import re
from fractions import Fraction

import numpy as np


class SignalError(ValueError):
    """Raised for anything wrong with an expression."""


# ---------------------------------------------------------------------------
# signal definitions
# ---------------------------------------------------------------------------

def _u(t):
    """Unit step: 1 for t >= 0, else 0."""
    return (np.asarray(t, dtype=float) >= 0.0).astype(float)


def _r(t):
    """Ramp: t * u(t)."""
    t = np.asarray(t, dtype=float)
    return t * (t >= 0.0)


def _rect(t):
    """rect(t) = 1 for |t| <= 0.5, else 0."""
    t = np.asarray(t, dtype=float)
    return (np.abs(t) <= 0.5).astype(float)


def _tri(t):
    """tri(t) = 1 - |t| for |t| <= 1, else 0."""
    t = np.asarray(t, dtype=float)
    return np.maximum(1.0 - np.abs(t), 0.0)


def _sinc(t):
    """sinc(t) = sin(pi t) / (pi t), sinc(0) = 1. numpy's sinc is exactly this."""
    return np.sinc(np.asarray(t, dtype=float))


FUNCTIONS = {
    'sin': np.sin, 'cos': np.cos, 'tan': np.tan,
    'sinh': np.sinh, 'cosh': np.cosh, 'tanh': np.tanh,
    'asin': np.arcsin, 'acos': np.arccos, 'atan': np.arctan,
    'u': _u, 'ramp': _r, 'rect': _rect, 'tri': _tri, 'sinc': _sinc,
    # harmless extras students often need alongside these
    'exp': np.exp, 'log': np.log, 'sqrt': np.sqrt,
}

# accepted spellings -> canonical name
_ALIASES = {
    'arcsin': 'asin', 'arccos': 'acos', 'arctan': 'atan',
    'sin-1': 'asin', 'cos-1': 'acos', 'tan-1': 'atan',
    'step': 'u', 'unitstep': 'u', 'r': 'ramp',
}

CONSTANTS = {'pi': math.pi, 'e': math.e, 'tau': math.tau}

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
_ALLOWED_UNARY = (ast.UAdd, ast.USub)


# ---------------------------------------------------------------------------
# preprocessing
# ---------------------------------------------------------------------------

_UNI_REPLACEMENTS = {
    '−': '-', '—': '-', '×': '*', '·': '*', 'π': 'pi',
    '⁻¹': '^-1', '√': 'sqrt',
}


def preprocess(text):
    """Normalize a typed expression into parseable python-ish syntax."""
    s = text.strip()
    if not s:
        raise SignalError('empty expression')
    for bad, good in _UNI_REPLACEMENTS.items():
        s = s.replace(bad, good)
    # sin^-1(t) / sin**-1(t) -> asin(t)   (before '^' becomes '**')
    s = re.sub(r'\b(sin|cos|tan)\s*\*\*\s*\(?\s*-\s*1\s*\)?', r'a\1', s)
    s = re.sub(r'\b(sin|cos|tan)\s*\^\s*\(?\s*-\s*1\s*\)?', r'a\1', s)
    # long-form aliases
    for alias, canon in _ALIASES.items():
        s = re.sub(r'\b%s\b' % re.escape(alias), canon, s)
    # 'pi' glued to the next factor: 2pit -> 2*pi*t (pi written via unicode)
    s = re.sub(r'\bpi(?=[a-zA-Z0-9(])', 'pi*', s)
    # remaining '^' is power
    s = s.replace('^', '**')
    # implicit multiplication: 2sin(t) -> 2*sin(t), 3(t-1) -> 3*(t-1)
    s = re.sub(r'(?<=[0-9])(?=[a-zA-Z(])', '*', s)
    # )( and )name : u(t-3)sin(t) -> u(t-3)*sin(t)
    s = re.sub(r'(?<=\))(?=[a-zA-Z(])', '*', s)
    return s


# ---------------------------------------------------------------------------
# parsing / evaluation
# ---------------------------------------------------------------------------

def _validate(node):
    """Recursively check the AST against the whitelist."""
    if isinstance(node, ast.Expression):
        _validate(node.body)
        return
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
            raise SignalError('only numeric constants are allowed')
        return
    if isinstance(node, ast.Name):
        name = node.id.lower()
        if name not in ('t',) and name not in CONSTANTS:
            raise SignalError(f"unknown name: {node.id!r} (use t, pi, e, tau)")
        return
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, _ALLOWED_UNARY):
            raise SignalError(f'operator not allowed: {type(node.op).__name__}')
        _validate(node.operand)
        return
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, _ALLOWED_BINOPS):
            raise SignalError(f'operator not allowed: {type(node.op).__name__}')
        _validate(node.left)
        _validate(node.right)
        return
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise SignalError('only plain function calls are allowed')
        name = node.func.id.lower()
        if name not in FUNCTIONS:
            raise SignalError(
                f"unknown function: {node.func.id!r} "
                f"(allowed: {', '.join(sorted(FUNCTIONS))})")
        if node.keywords or len(node.args) != 1:
            raise SignalError(f'{name}() takes exactly one argument')
        _validate(node.args[0])
        return
    raise SignalError(f'syntax not allowed: {type(node).__name__}')


def _eval(node, env):
    """Evaluate the whitelisted AST. ``env['t']`` is a float array."""
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        name = node.id.lower()
        if name == 't':
            return env['t']
        return CONSTANTS[name]
    if isinstance(node, ast.UnaryOp):
        val = _eval(node.operand, env)
        if isinstance(node.op, ast.USub):
            return -val
        return val
    if isinstance(node, ast.BinOp):
        left = _eval(node.left, env)
        right = _eval(node.right, env)
        op = node.op
        if isinstance(op, ast.Add):
            return left + right
        if isinstance(op, ast.Sub):
            return left - right
        if isinstance(op, ast.Mult):
            return left * right
        if isinstance(op, ast.Div):
            return np.divide(left, right)
        if isinstance(op, ast.Pow):
            return left ** right
    if isinstance(node, ast.Call):
        fn = FUNCTIONS[node.func.id.lower()]
        arg = _eval(node.args[0], env)
        return fn(arg)
    raise SignalError(f'cannot evaluate: {type(node).__name__}')


class SignalExpression:
    """A parsed signal expression, callable as f(t_array) -> value array."""

    def __init__(self, text):
        self.original = text.strip()
        self.source = preprocess(self.original)
        try:
            tree = ast.parse(self.source, mode='eval')
        except SyntaxError as exc:
            raise SignalError(
                f"cannot parse {self.original!r}: {exc.msg}") from exc
        _validate(tree)
        self.tree = tree.body
        self.pretty = _pretty(self.source)

    def __call__(self, t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        with np.errstate(all='ignore'):
            out = _eval(self.tree, {'t': t})
        return np.atleast_1d(np.asarray(out, dtype=float))

    def symbol_range(self):
        """(t_min, t_max) the expression plausibly lives in, or None."""
        return None


def _pretty(source):
    """Tidy spacing for display inside the classification box."""
    s = re.sub(r'\s+', '', source)
    s = s.replace('**', '^')
    return s


# ---------------------------------------------------------------------------
# classification: even / odd / neither
# ---------------------------------------------------------------------------

def classify_symmetry(f, radius=8.0, samples=3201):
    """Return 'even', 'odd' or 'neither' by testing f(t) vs f(-t) numerically."""
    t = np.linspace(-radius, radius, samples)
    a = f(t)
    b = f(-t)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 10:
        return 'neither'
    a, b = a[mask], b[mask]
    if np.allclose(a, b, atol=1e-6, rtol=1e-6):
        return 'even'
    if np.allclose(a, -b, atol=1e-6, rtol=1e-6):
        return 'odd'
    return 'neither'


# ---------------------------------------------------------------------------
# classification: periodic / aperiodic
# ---------------------------------------------------------------------------

def _linear_coeffs(inner):
    """If the sub-expression g(t) is a*t + b, return (a, b); else (None, None)."""
    env0 = {'t': np.array([0.0])}
    env1 = {'t': np.array([1.0])}
    try:
        with np.errstate(all='ignore'):
            b0 = float(np.asarray(_eval(inner, env0)).reshape(-1)[0])
            b1 = float(np.asarray(_eval(inner, env1)).reshape(-1)[0])
    except Exception:
        return None, None
    a = b1 - b0
    t = np.linspace(-5.0, 5.0, 21)
    with np.errstate(all='ignore'):
        g = _eval(inner, {'t': t})
    if not np.allclose(g, a * t + b0, atol=1e-9, rtol=1e-7):
        return None, None
    return a, b0


def _trig_periods(expr):
    """Fundamental periods of sin/cos/tan calls with linear inner arguments."""
    periods = []
    nonlinear = False
    for node in ast.walk(expr.tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        name = node.func.id.lower()
        if name in ('sin', 'cos', 'tan') and len(node.args) == 1:
            a, _b = _linear_coeffs(node.args[0])
            if a is None or abs(a) < 1e-12:
                nonlinear = nonlinear or (a is None)
                continue
            base = math.pi if name == 'tan' else 2.0 * math.pi
            periods.append(base / abs(a))
    return periods, nonlinear


def _frac_lcm(x, y):
    """LCM of two Fractions."""
    if x == 0 or y == 0:
        raise ValueError('no lcm with zero')
    num = math.lcm(x.numerator * y.denominator, y.numerator * x.denominator)
    den = x.denominator * y.denominator
    return Fraction(num, den)


def _common_period(periods, max_den=24):
    """Least common period of a list of periods, or None if incommensurate."""
    if not periods:
        return None
    pmin = min(periods)
    lcm = Fraction(1)
    for p in periods:
        frac = Fraction(p / pmin).limit_denominator(max_den)
        # reject if the rational approximation is not genuinely close
        if abs(float(frac) - p / pmin) > 1e-9 * abs(p / pmin):
            return None
        lcm = _frac_lcm(lcm, frac)
    return float(pmin) * float(lcm)


def _is_period(f, T, tmax):
    """Numeric check: f(t) == f(t + T) everywhere it is finite."""
    t = np.linspace(-tmax, tmax - T, 2001)
    a = f(t)
    b = f(t + T)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 100:
        return False
    return bool(np.allclose(a[mask], b[mask], atol=1e-6, rtol=1e-4))


def classify_periodicity(expr, tmax=30.0):
    """Return 'periodic' or 'aperiodic'.

    Strategy: constants are periodic; otherwise collect the fundamental
    periods of sin/cos/tan components (linear inner argument), try the
    common (LCM) period plus the raw candidates, and verify numerically.
    Anything that fails verification is aperiodic.
    """
    f = expr
    grid = np.linspace(-tmax, tmax, 4801)
    vals = f(grid)
    finite = vals[np.isfinite(vals)]
    if finite.size > 100 and np.allclose(finite, finite[0], atol=1e-9, rtol=1e-9):
        return 'periodic'  # constant: periodic with any period

    periods, _nonlinear = _trig_periods(expr)
    candidates = set(periods)
    common = _common_period(periods)
    if common is not None:
        candidates.add(common)
    candidates.add(2.0 * math.pi)  # last-chance candidate (nested trig etc.)
    candidates.add(math.pi)

    for T in sorted(candidates):
        if not (1e-3 < T <= tmax):
            continue
        if _is_period(f, T, tmax):
            return 'periodic'
    return 'aperiodic'


def classify(expr):
    """(symmetry, periodicity) strings for the classification box."""
    return classify_symmetry(expr), classify_periodicity(expr)


# ---------------------------------------------------------------------------
# window choice: where in t the 10 cm square looks
# ---------------------------------------------------------------------------

def _activity_span(f, lo, hi, n):
    """(t_first, t_last) where the signal is non-zero or non-flat, or None."""
    t = np.linspace(lo, hi, n)
    v = f(t)
    if not np.any(np.isfinite(v)):
        return None
    dv = np.abs(np.diff(v))
    active = np.isfinite(v) & (np.abs(v) > 1e-9)
    if active.size - 1 > 0:
        active[:-1] |= np.isfinite(dv) & (dv > 1e-9)
        active[1:] |= np.isfinite(dv) & (dv > 1e-9)
    idx = np.flatnonzero(active)
    if idx.size == 0:
        return None
    return float(t[idx[0]]), float(t[idx[-1]])


def choose_window(f, width_units, search=60.0, wide_search=2000.0):
    """Return the t-center of the plotting window (window is width_units wide).

    Rules:
    - if the signal has activity visible from an origin-centered window,
      keep the window centered on the origin;
    - else follow the signal: causal (activity runs off to +inf) centers the
      window so the activity start sits 1/4 into the window; anti-causal
      mirrors that; an isolated burst is centered on itself.
    """
    half = width_units / 2.0
    span = _activity_span(f, -search, search, 4801)
    if span is None:
        span = _activity_span(f, -wide_search, wide_search, 16001)
    if span is None:
        return 0.0  # nothing anywhere: default origin view
    t0, t1 = span
    dt_search = 2.0 * search / 4800.0

    # activity visible from the origin? keep origin-centered window
    if t0 <= half and t1 >= -half:
        return 0.0

    if t1 >= search - 3.0 * dt_search:      # runs off the right edge: causal
        return t0 - width_units / 4.0
    if t0 <= -search + 3.0 * dt_search:     # runs off the left edge
        return t1 + width_units / 4.0
    return (t0 + t1) / 2.0                  # isolated burst: center on it


def origin_in_window(center, width_units):
    """True if t=0 is inside the window (so the axes through it can be drawn)."""
    return abs(center) < width_units / 2.0 - 1e-9
