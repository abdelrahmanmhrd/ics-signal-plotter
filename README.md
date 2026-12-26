# ics-project — Signal → G-code plotter

Type a signal expression (`2*sin(2*t-1) + u(t-3)`), get a plotted graph on
the CoreXY pen plotter: X/Y axes, the curve, and a small classification box
(even/odd/neither, periodic/aperiodic) — all as G-code generated **directly
from the math**. No images, no tracing, no vectorizing.

## Status

Done and dry-run verified (97 tests passing; no hardware run yet).

| File | Purpose | Status |
|---|---|---|
| `signals_core.py` | expression parser/evaluator + classification + window logic | done |
| `stroke_font.py` | single-stroke vector font (box text drawn by the pen) | done |
| `gcode_gen.py` | strokes → G-code in the machine's dialect | done |
| `grbl_session.py` | serial GRBL session (copied from the proven beta3 layer) | done |
| `preview.py` | WYSIWYG preview of the exact pen strokes | done |
| `signal_plot.py` | CLI entry: prompt → preview → confirm → stream | done |

Outputs land in `out/`: `<slug>.gcode` (machine-ready, validated against
the dialect) and `<slug>_preview.png` (the exact strokes).

## Machine dialect (matches the proven beta3 profile)

- grbl-servo, Arduino Uno + CNC shield, CoreXY, 115200 baud
- pen up `M3 S40`, pen down `M3 S0`, re-emitted statelessly per stroke
- feed 250 mm/min, `G21 G90`, no Z, machine (0,0) = pencil tip at paper
  center (power-cycle the Arduino before each run, same as beta3 workflow)

## Plot layout

- 10 cm × 10 cm graph square centered on the paper.
- **Mode = units per cm:** mode N means 1 cm = N units.
  - `1` → 1 cm is 1 unit (10 mm/unit, 10-unit t window)
  - `3` → 1 cm is 3 units (10/3 mm/unit, 30-unit window)
  - any positive number works (`0.5` → 1 cm is half a unit, window 5 units)
- Window auto-centers on the signal's activity; X/Y axes are drawn only
  when the origin (t = 0) is inside the window — a far-shifted signal is
  drawn without axes.
- Y clipped to the square: the pen lifts at the edge and resumes when the
  curve re-enters (tan asymptotes, division by zero handled the same way).

## Signal definitions

- `u(t)` unit step: 1 for t ≥ 0
- `ramp(t)`: t·u(t) (shorthand `r(t)` also accepted)
- `rect(t)`: 1 for |t| ≤ 0.5
- `tri(t)`: 1 − |t| for |t| ≤ 1, else 0
- `sinc(t)`: sin(πt)/(πt), sinc(0) = 1
- `sin cos tan sinh cosh tanh asin acos atan` (also `sin^-1(t)`, `arcsin`, …)
- arithmetic: `+ - * / **`, parentheses; mirroring is just `f(-t)`

## Setup

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python signal_plot.py
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python signal_plot.py
```

(On Windows use `py` instead of `python` if it is not on PATH.)

The serial port auto-detects on all platforms; on Windows you can
also pass it explicitly, e.g. `--port COM3`.

## Usage

```bash
.venv/bin/python signal_plot.py                          # interactive prompt
.venv/bin/python signal_plot.py "u(t-3)" --mode 1        # 1 cm = 1 unit
.venv/bin/python signal_plot.py "sin(t)" --mode 3        # 1 cm = 3 units
.venv/bin/python signal_plot.py "tan(t)" --no-send        # G-code only, no machine
```

Flags: `--mode N` (units per cm, default 1), `--no-send`, `--yes`
(skip confirm), `--no-preview`, `--port /dev/cu.usbmodem...`,
`--up=/--down=` pen overrides (e.g. `--down='M3 S20'` for a lighter
press).

Flow: type signal → pick mode (1 = normal, 2 = 2x) → preview shows
exactly what the pen draws → `y/N` confirm → G-code streams to GRBL
line-by-line with ok-acks, Ctrl-C stops safely with the pen up.

Before every hardware run: pencil tip at the paper **center**,
power-cycle the Arduino (machine (0,0) = paper center), then run.

Examples of what the classification box shows:

```
u(t-3)      cos(t)          u(t-9)  (window follows the signal,
neither     even             ...     axes skipped: origin outside)
aperiodic   periodic         ...
```

## Tests

```bash
.venv/bin/python -m pytest tests/ -q
```
