"""Geometry + G-code generation for the signal plot.

Everything the pen draws is a list of strokes (polylines in mm, machine
coordinates: (0,0) = pencil tip at the paper center). The 10 cm graph
square sits centered on the paper:

    mode N: 1 cm = N units  ->  mm_per_unit = 10/N, t window 10*N units
    (mode 1: 10 mm/unit, mode 3: 10/3 mm/unit, ...)

Dialect (matches the proven grbl-servo profile): G21 G90, pen up
``M3 S40`` / pen down ``M3 S0`` re-emitted statelessly per stroke, feed
250 mm/min, G0 rapids + G1 cuts only, no Z.
"""

from __future__ import annotations

import math

import numpy as np

import stroke_font as sf

SQUARE = 100.0          # 10 cm graph square, centered on the paper
HALF = SQUARE / 2.0     # +/- 50 mm
FEED = 250.0
PEN_UP_DEFAULT = 'M3 S40'
PEN_DOWN_DEFAULT = 'M3 S0'
SAMPLES_PER_UNIT = 240   # curve samples per t-unit before simplifying
SAMPLES_MIN = 2400
SAMPLES_MAX = 48000
SIMPLIFY_TOL = 0.04      # mm, perpendicular-distance tolerance


def mode_config(ratio):
    """Layout for mode N, where N means: 1 cm = N units.

    mode 1 -> 1 cm is 1 unit (10 mm/unit, 10-unit window)
    mode 3 -> 1 cm is 3 units (10/3 mm/unit, 30-unit window)
    """
    ratio = float(ratio)
    if not (math.isfinite(ratio) and ratio > 0):
        raise ValueError(
            f'mode must be a positive number of units per cm, got {ratio!r}')
    return {
        'ratio': ratio,
        'name': f'{ratio:g} units/cm',
        'mm_per_unit': 10.0 / ratio,
        'window_units': 10.0 * ratio,
    }


def samples_for_window(window_units):
    """Curve samples across the window (denser for wider windows)."""
    n = int(window_units * SAMPLES_PER_UNIT)
    return max(SAMPLES_MIN, min(SAMPLES_MAX, n))


# ---------------------------------------------------------------------------
# curve sampling and clipping
# ---------------------------------------------------------------------------

def sample_curve(f, center, window_units, mm_per_unit,
                 samples=None):
    """Evaluate the signal across the window.

    Returns (x_mm, y_mm) arrays; x spans [-HALF, HALF], y is raw signal
    value scaled to mm (may be inf/nan or beyond the square).
    """
    if samples is None:
        samples = samples_for_window(window_units)
    half = window_units / 2.0
    t = np.linspace(center - half, center + half, samples)
    y_units = f(t)
    x_mm = (t - center) * mm_per_unit
    y_mm = np.asarray(y_units, dtype=float) * mm_per_unit
    return x_mm, y_mm


def _boundary_cross(px, py, x, y, lim, entering):
    """Point where the segment (px,py)-(x,y) crosses y = +/-lim.

    The boundary is picked from whichever ENDPOINT lies outside, so the
    crossing point always lands on the segment itself.
    """
    outside = py if entering else y
    target = lim if outside > lim else -lim
    if y == py:
        return (x, target)
    frac = (target - py) / (y - py)
    return (px + frac * (x - px), target)


def clip_to_square(x_mm, y_mm, lim=HALF):
    """Split a raw sampled curve into strokes that stay inside |y| <= lim.

    - non-finite y breaks the stroke (division by zero, tan evaluated badly)
    - leaving the square ends the stroke exactly on the boundary
    - entering the square starts a new stroke exactly on the boundary
    - a jump from above +lim to below -lim (asymptote) draws nothing
    - legitimate discontinuities (steps, rect edges) stay connected and
      are drawn as the near-vertical segment, like a hand plot
    """
    strokes = []
    cur = []
    prev = None
    for x, y_raw in zip(x_mm, y_mm):
        if not math.isfinite(y_raw):
            if cur:
                strokes.append(cur)
                cur = []
            prev = None
            continue
        if prev is None:
            if -lim <= y_raw <= lim:
                cur = [(x, y_raw)]
            prev = (x, y_raw)
            continue
        px, py = prev
        a_in = -lim <= py <= lim
        b_in = -lim <= y_raw <= lim
        if a_in and b_in:
            cur.append((x, y_raw))
        elif a_in and not b_in:            # leaving the square
            cur.append(_boundary_cross(px, py, x, y_raw, lim, entering=False))
            strokes.append(cur)
            cur = []
        elif (not a_in) and b_in:          # entering the square
            cross = _boundary_cross(px, py, x, y_raw, lim, entering=True)
            cur = [cross, (x, y_raw)]
        else:                              # both outside
            pass                           # same side: nothing; flip: asymptote
        prev = (x, y_raw)
    if cur:
        strokes.append(cur)
    return [s for s in strokes if len(s) >= 2]


def simplify(points, tol=SIMPLIFY_TOL):
    """Douglas-Peucker perpendicular simplification (keeps pen file small)."""
    n = len(points)
    if n < 3:
        return list(points)
    keep = [False] * n
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        ax, ay = points[i]
        bx, by = points[j]
        dx, dy = bx - ax, by - ay
        seg = math.hypot(dx, dy)
        if seg < 1e-12:
            for k in range(i + 1, j):
                keep[k] = True
            continue
        best_d, best_k = -1.0, -1
        for k in range(i + 1, j):
            px, py = points[k]
            d = abs(dy * (px - ax) - dx * (py - ay)) / seg
            if d > best_d:
                best_d, best_k = d, k
        if best_d > tol:
            keep[best_k] = True
            stack.append((i, best_k))
            stack.append((best_k, j))
    return [p for p, k in zip(points, keep) if k]


def polyline_length(points):
    return sum(math.hypot(b[0] - a[0], b[1] - a[1])
               for a, b in zip(points, points[1:]))


# ---------------------------------------------------------------------------
# axes and classification box
# ---------------------------------------------------------------------------

def axis_strokes():
    """X and Y axis lines through the origin, spanning the square."""
    return [
        [(-HALF, 0.0), (HALF, 0.0)],
        [(0.0, -HALF), (0.0, HALF)],
    ]


def box_strokes(lines_text, x0=-47.0, y_top=47.0, max_w=36.0, pad=2.4):
    """Classification box: outlined rectangle + up to 3 lines of text.

    Top-left corner at (x0, y_top). Text scales down to fit `max_w`;
    an overlong first line is truncated with '..'.
    """
    lines = [t for t in lines_text if t]
    if not lines:
        return []
    # fit the widest line
    base_h = 4.2
    scale = 1.0
    for _ in range(40):
        widths = [sf.text_width(t, base_h * scale) for t in lines]
        if max(widths) <= max_w - 2 * pad or scale <= 0.42:
            break
        scale *= 0.9
    h = base_h * scale
    widths = [sf.text_width(t, h) for t in lines]
    # truncate an expression that still does not fit
    room = max_w - 2 * pad
    if widths and widths[0] > room:
        avail = room - 2 * sf.text_width('..', h)
        cut = len(lines[0])
        while cut > 1 and sf.text_width(lines[0][:cut], h) > avail:
            cut -= 1
        lines[0] = lines[0][:cut] + '..'
        widths[0] = sf.text_width(lines[0], h)

    gap = 1.65 * h
    box_h = 2 * pad + len(lines) * h + (len(lines) - 1) * gap
    box_w = max(max(widths) + 2 * pad, 14.0)
    strokes = [[(x0, y_top), (x0 + box_w, y_top),
                (x0 + box_w, y_top - box_h), (x0, y_top - box_h),
                (x0, y_top)]]
    for i, text in enumerate(lines):
        baseline = y_top - pad - h - i * (h + gap)
        strokes.extend(sf.render_text(text, x0 + pad, baseline, h))
    return strokes


# ---------------------------------------------------------------------------
# whole-plot assembly
# ---------------------------------------------------------------------------

def build_plot(expr, center, window_units, mm_per_unit,
               symmetry, periodicity, axes=True):
    """All pen strokes for one plot.

    Returns dict with 'strokes' (mm), 'curve_len', 'n_curve_strokes' and
    layout info for previews and summaries.
    """
    x_mm, y_mm = sample_curve(expr, center, window_units, mm_per_unit)
    curve = [simplify(s) for s in clip_to_square(x_mm, y_mm)]
    curve = [s for s in curve if len(s) >= 2]

    strokes = []
    if axes:
        strokes += axis_strokes()
    strokes += curve
    box = box_strokes([expr.pretty, symmetry, periodicity])
    strokes += box

    return {
        'strokes': strokes,
        'axes_strokes': axis_strokes() if axes else [],
        'curve_strokes': curve,
        'box_strokes': box,
        'axes_drawn': axes,
        'center': center,
        'window_units': window_units,
        'mm_per_unit': mm_per_unit,
        'curve_len': sum(polyline_length(s) for s in curve),
        'n_curve_strokes': len(curve),
        'n_strokes': len(strokes),
        'bbox': _bbox(strokes),
    }


def _bbox(strokes):
    xs = [p[0] for s in strokes for p in s]
    ys = [p[1] for s in strokes for p in s]
    if not xs:
        return (0.0, 0.0, 0.0, 0.0)
    return (min(xs), max(xs), min(ys), max(ys))


# ---------------------------------------------------------------------------
# G-code emission
# ---------------------------------------------------------------------------

def emit_gcode(plot, pen_up=PEN_UP_DEFAULT, pen_down=PEN_DOWN_DEFAULT,
               feed=FEED, header=()):
    """Strokes -> G-code lines in the machine dialect."""
    out = []
    for line in header:
        out.append('; ' + line)
    out += ['G21', 'G90', pen_up]
    for stroke in plot['strokes']:
        if len(stroke) < 2:
            continue
        x0, y0 = stroke[0]
        out.append(pen_up)
        out.append(f'G0 X{x0:.2f} Y{y0:.2f}')
        out.append(pen_down)
        for i, (x, y) in enumerate(stroke[1:]):
            feed_part = f' F{feed:.0f}' if i == 0 else ''
            out.append(f'G1{feed_part} X{x:.2f} Y{y:.2f}')
    out.append(pen_up)
    return out


# ---------------------------------------------------------------------------
# validation before anything reaches the machine
# ---------------------------------------------------------------------------

_ALLOWED = ('G21', 'G90')


def validate_gcode(lines, pen_up=PEN_UP_DEFAULT, pen_down=PEN_DOWN_DEFAULT,
                   bounds=70.0):
    """Cheap conformance check of our own output. Returns list of problems."""
    problems = []
    for ln, line in enumerate(lines, 1):
        s = line.strip()
        if not s or s.startswith(';'):
            continue
        if s in (pen_up, pen_down):
            continue
        if s in _ALLOWED:
            continue
        body = s
        feed_ok = True
        if ' F' in s:
            parts = s.split(' F')
            feed = parts[1].split(' ')[0]
            feed_ok = feed.isdigit()
            body = parts[0]
        words = body.split()
        if not words or words[0] not in ('G0', 'G1') or not feed_ok:
            problems.append(f'line {ln}: unexpected command {s!r}')
            continue
        for w in words[1:]:
            if w[0] not in 'XY' or len(w) < 2:
                problems.append(f'line {ln}: bad word {w!r}')
                continue
            try:
                v = float(w[1:])
            except ValueError:
                problems.append(f'line {ln}: bad number {w!r}')
                continue
            if abs(v) > bounds:
                problems.append(f'line {ln}: out of bounds {w!r}')
    return problems
