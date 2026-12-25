"""WYSIWYG preview: renders the exact stroke set the pen will draw.

The same polyline data that becomes G-code is drawn on a picture of the
paper (A4 landscape, 297 x 210 mm, machine origin at the center), so
what you see is precisely what the plotter does — axes, curve, clipping
breaks, classification box, everything.

Falls back to an SVG file (opened with the system viewer) if
matplotlib is unavailable.
"""

from __future__ import annotations

import os

import gcode_gen as gg

PAPER_W, PAPER_H = 297.0, 210.0     # A4 landscape, matches $130/$131
COL_AXIS = '#999999'
COL_CURVE = '#1f77b4'
COL_BOX = '#2ca02c'
COL_SQUARE = '#dddddd'


def _iter_stroke(ax, stroke, **kw):
    xs = [p[0] for p in stroke]
    ys = [p[1] for p in stroke]
    ax.plot(xs, ys, **kw)


def draw_strokes(ax, plot):
    """All pen strokes, grouped and colored."""
    for s in plot['axes_strokes']:
        _iter_stroke(ax, s, color=COL_AXIS, lw=1.2)
    for s in plot['curve_strokes']:
        _iter_stroke(ax, s, color=COL_CURVE, lw=1.8)
    for s in plot['box_strokes']:
        _iter_stroke(ax, s, color=COL_BOX, lw=1.0)


def _unit_grid(ax, plot):
    """Light vertical/horizontal lines every 1 unit of the graph."""
    step = plot['mm_per_unit']
    if step <= 0:
        return
    start = -gg.HALF
    import numpy as np  # noqa: F401 - grid via simple loops
    k = 0
    while start + k * step <= gg.HALF + 1e-9:
        v = start + k * step
        ax.axvline(v, color=COL_SQUARE, lw=0.4, zorder=0)
        ax.axhline(v, color=COL_SQUARE, lw=0.4, zorder=0)
        k += 1


def show_preview(plot, expr_text, extra_title='', save_png=None):
    """Show the preview window (blocks until closed). Returns True on success."""
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return _svg_fallback(plot, expr_text, save_png)

    fig, ax = plt.subplots(figsize=(11, 8))
    # paper and the 10 cm square
    ax.add_patch(plt.Rectangle((-PAPER_W / 2, -PAPER_H / 2), PAPER_W, PAPER_H,
                               fill=False, ls='--', ec='#cccccc', lw=0.8))
    ax.add_patch(plt.Rectangle((-gg.HALF, -gg.HALF), gg.SQUARE, gg.SQUARE,
                               fill=False, ec=COL_SQUARE, lw=1.0))
    _unit_grid(ax, plot)
    draw_strokes(ax, plot)

    half = plot['window_units'] / 2.0
    t0 = plot['center'] - half
    t1 = plot['center'] + half
    title = (f"{expr_text}   [{plot.get('symmetry', '')} / "
            f"{plot.get('periodicity', '')}]")
    sub = (f"window t in [{t0:g}, {t1:g}]  |  "
           f"{plot['mm_per_unit']:g} mm/unit  |  "
           f"axes {'drawn' if plot['axes_drawn'] else 'skipped (origin outside)'}"
           f"{extra_title}")
    ax.set_title(title + '\n' + sub, fontsize=11)
    ax.set_xlabel('machine X (mm)')
    ax.set_ylabel('machine Y (mm)')
    ax.set_aspect('equal')
    ax.autoscale_view()
    ax.margins(0.04)
    if save_png:
        try:
            fig.savefig(save_png, dpi=130, bbox_inches='tight')
        except Exception:
            pass
    plt.show()
    return True


def _svg_fallback(plot, expr_text, save_png=None):
    """No matplotlib: write an SVG of the same strokes and open it."""
    out = save_png or os.path.join(os.path.dirname(
        os.path.abspath(__file__)), 'out', 'preview.svg')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    groups = [
        ('#999999', 1.2, plot['axes_strokes']),
        ('#1f77b4', 1.8, plot['curve_strokes']),
        ('#2ca02c', 1.0, plot['box_strokes']),
    ]
    body = []
    for color, width, strokes in groups:
        for s in strokes:
            pts = ' '.join(f'{x:.2f},{y:.2f}' for x, y in s)
            body.append(
                f'<polyline points="{pts}" fill="none" stroke="{color}" '
                f'stroke-width="{width}"/>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{PAPER_W}" '
           f'height="{PAPER_H}" viewBox="{-PAPER_W/2} {-PAPER_H/2} '
           f'{PAPER_W} {PAPER_H}">'
           f'<rect x="{-gg.HALF}" y="{-gg.HALF}" width="{gg.SQUARE}" '
           f'height="{gg.SQUARE}" fill="none" stroke="#ddd"/>'
           + ''.join(body) + '</svg>')
    with open(out, 'w') as fh:
        fh.write(svg)
    print(f'[preview] matplotlib unavailable — wrote {out}')
    try:
        os.system(f'open "{out}"')
    except Exception:
        pass
    return True
