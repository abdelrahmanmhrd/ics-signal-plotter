#!/usr/bin/env python3
"""Signal -> G-code -> plotter.

Type a signal expression, get the plotted graph on the CoreXY pen
plotter. Everything (axes, curve, classification box) is generated
directly from the math — no images, no tracing.

    .venv/bin/python signal_plot.py                      # interactive
    .venv/bin/python signal_plot.py "u(t-3)" --mode 1
    .venv/bin/python signal_plot.py "2*sin(2*t-1)+u(t-3)" --no-send

Workflow: pencil tip at the paper CENTER, power-cycle the Arduino
(so machine (0,0) = paper center), then run and confirm after checking
the preview.
"""

from __future__ import annotations

import argparse
import os
import re
import sys

import gcode_gen as gg
import preview
import signals_core as sc
from signals_core import SignalError, SignalExpression

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'out')


def parse_args(argv):
    ap = argparse.ArgumentParser(
        prog='signal_plot',
        description='plot a signal expression on the XY plotter')
    ap.add_argument('expr', nargs='?', help='signal expression, e.g. "u(t-3)"')
    ap.add_argument('--mode', type=float, default=None, metavar='N',
                    help='scale: N means 1 cm = N units (default 1)')
    ap.add_argument('--no-send', action='store_true',
                    help='generate + preview only, do not touch the machine')
    ap.add_argument('--yes', action='store_true',
                    help='skip the confirmation prompt (still previews)')
    ap.add_argument('--no-preview', action='store_true',
                    help='skip the preview window')
    ap.add_argument('--port', default=None, help='serial port (default: auto)')
    ap.add_argument('--out-dir', default=OUT_DIR, help='G-code output dir')
    return ap.parse_args(argv)


def slugify(text):
    s = re.sub(r'[^A-Za-z0-9]+', '_', text.strip().lower()).strip('_')
    return (s or 'signal')[:48]


def summarize(plot, gcode_lines, path, mode_name):
    half = plot['window_units'] / 2.0
    print()
    print(f'  expression : {plot["expr_pretty"]}')
    print(f'  symmetry   : {plot["symmetry"]}')
    print(f'  periodicity: {plot["periodicity"]}')
    print(f'  mode       : {mode_name} ({plot["mm_per_unit"]:g} mm/unit)')
    print(f'  t window   : [{plot["center"] - half:g}, '
          f'{plot["center"] + half:g}]')
    print(f'  axes       : {"drawn" if plot["axes_drawn"] else "skipped (origin outside window)"}')
    print(f'  strokes    : {plot["n_strokes"]} '
          f'(curve: {plot["n_curve_strokes"]}, '
          f'{plot["curve_len"]:.0f} mm of curve)')
    print(f'  gcode      : {len(gcode_lines)} lines -> {path}')


def main(argv=None):
    args = parse_args(argv if argv is not None else sys.argv[1:])
    print('== ics signal plotter == (tip at paper center, power-cycle first)')

    expr_text = args.expr or input('signal> ').strip()
    try:
        expr = SignalExpression(expr_text)
    except SignalError as exc:
        print(f'[error] {exc}')
        return 1

    mode = args.mode
    if mode is None:
        try:
            raw = input('mode (units per cm, default 1): ').strip()
            mode = float(raw) if raw else 1.0
        except ValueError:
            mode = 1.0
    try:
        cfg = gg.mode_config(mode)
    except ValueError as exc:
        print(f'[error] {exc}')
        return 1

    sym = sc.classify_symmetry(expr)
    per = sc.classify_periodicity(expr)
    center = sc.choose_window(expr, cfg['window_units'])
    axes = sc.origin_in_window(center, cfg['window_units'])

    plot = gg.build_plot(expr, center, cfg['window_units'],
                         cfg['mm_per_unit'], sym, per, axes=axes)
    plot['expr_pretty'] = expr.pretty
    plot['symmetry'] = sym
    plot['periodicity'] = per

    header = [
        f'ics signal plot: {expr.pretty}',
        f'symmetry: {sym} | periodicity: {per}',
        f'mode: {cfg["name"]} ({cfg["mm_per_unit"]:g} mm/unit), '
        f'window [{center - cfg["window_units"] / 2:g}, '
        f'{center + cfg["window_units"] / 2:g}]',
        f'axes: {"drawn" if axes else "skipped"}',
    ]
    gcode_lines = gg.emit_gcode(plot, header=header)

    problems = gg.validate_gcode(gcode_lines)
    if problems:
        print('[error] generated G-code failed its own conformance check:')
        for p in problems[:10]:
            print('   ', p)
        return 1

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, slugify(expr.pretty) + '.gcode')
    with open(path, 'w') as fh:
        fh.write('\n'.join(gcode_lines) + '\n')

    summarize(plot, gcode_lines, path, cfg['name'])

    if not args.no_preview:
        png = os.path.join(args.out_dir, slugify(expr.pretty) + '_preview.png')
        preview.show_preview(plot, expr.pretty, save_png=png)

    if args.no_send:
        print('\n[--no-send] G-code saved, machine untouched. Done.')
        return 0

    if not args.yes:
        try:
            answer = input('\nsend to grbl? [y/N] ').strip().lower()
        except EOFError:
            answer = ''
        if answer not in ('y', 'yes'):
            print('aborted — nothing was sent. G-code is still saved above.')
            return 0

    import grbl_session

    def progress(sent, total):
        pct = 100.0 * sent / max(1, total)
        print(f'  ... {sent}/{total} lines ({pct:.0f}%)', flush=True)

    print(f'streaming to grbl ({args.port or "auto-detected port"})...')
    try:
        ok, sent, failed, err = grbl_session.stream_gcode(
            gcode_lines, port=args.port,
            pen_up=grbl_session.PEN_UP, pen_down=grbl_session.PEN_DOWN,
            on_progress=progress)
    except SystemExit as exc:          # find_port found nothing
        print(f'[error] {exc}')
        return 1
    if ok:
        print(f'done — {sent} lines drawn. Pen is up.')
        return 0
    if failed is not None:
        print(f'[grbl error] line {sent + 1}: {failed!r} -> {err}')
        print('plotting stopped, pen raised. Nothing was lost — retry with:')
        print(f'  the same G-code file: {path}')
        return 1
    print(f'[stopped] {err} (after {sent} lines). Pen is up.')
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
