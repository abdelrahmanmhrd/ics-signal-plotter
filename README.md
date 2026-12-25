# ics-project — Signal → G-code plotter

Type a signal expression (`2*sin(2*t-1) + u(t-3)`), get a plotted graph on
the CoreXY pen plotter: X/Y axes, the curve, and a small classification box
(even/odd/neither, periodic/aperiodic) — all as G-code generated **directly
from the math**. No images, no tracing, no vectorizing.

## Status

Building. Components:

| File | Purpose | Status |
|---|---|---|
| `signals_core.py` | expression parser/evaluator + classification + window logic | done (63 tests) |
| `stroke_font.py` | single-stroke vector font (box text drawn by the pen) | building |
| `gcode_gen.py` | strokes → G-code in the machine's dialect | building |
| `grbl_session.py` | serial GRBL session (copied from the proven beta3 layer) | building |
| `preview.py` | WYSIWYG preview of the exact pen strokes | building |
| `signal_plot.py` | CLI entry: prompt → preview → confirm → stream | building |

## Machine dialect (matches the proven beta3 profile)

- grbl-servo, Arduino Uno + CNC shield, CoreXY, 115200 baud
- pen up `M3 S40`, pen down `M3 S0`, re-emitted statelessly per stroke
- feed 250 mm/min, `G21 G90`, no Z, machine (0,0) = pencil tip at paper
  center (power-cycle the Arduino before each run, same as beta3 workflow)

## Plot layout

- 10 cm × 10 cm graph square centered on the paper.
- Normal mode: 1 cm = 1 unit (10-unit t window). 2x mode: 0.5 cm = 1 unit
  (20-unit t window).
- Window auto-centers on the signal's activity; X/Y axes are drawn only
  when the origin (t = 0) is inside the window — a far-shifted signal is
  drawn without axes.
- Y clipped to the square: the pen lifts at the edge and resumes when the
  curve re-enters (tan asymptotes, division by zero handled the same way).

## Signal definitions

- `u(t)` unit step: 1 for t ≥ 0
- `r(t)` ramp: t·u(t)
- `rect(t)`: 1 for |t| ≤ 0.5
- `tri(t)`: 1 − |t| for |t| ≤ 1, else 0
- `sinc(t)`: sin(πt)/(πt), sinc(0) = 1
- `sin cos tan sinh cosh tanh asin acos atan` (also `sin^-1(t)`, `arcsin`, …)
- arithmetic: `+ - * / **`, parentheses; mirroring is just `f(-t)`

## Setup

```bash
cd ics-project
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Usage

```bash
.venv/bin/python signal_plot.py            # interactive prompt
.venv/bin/python signal_plot.py "u(t-3)" --mode 1
```

Flow: type signal → pick mode (1 = normal, 2 = 2x) → preview shows exactly
what the pen draws → `y/N` confirm → G-code streams to GRBL and is saved to
`out/<slug>.gcode`.

## Tests

```bash
.venv/bin/python -m pytest tests/ -q
```
