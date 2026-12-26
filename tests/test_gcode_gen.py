"""Tests for geometry, clipping, the box and G-code emission."""

import math

import numpy as np
import pytest

import gcode_gen as gg
import signals_core as sc
from signals_core import SignalExpression

PEN_UP, PEN_DOWN = gg.PEN_UP_DEFAULT, gg.PEN_DOWN_DEFAULT


def build(text, mode=1):
    cfg = gg.mode_config(mode)
    e = SignalExpression(text)
    center = sc.choose_window(e, cfg['window_units'])
    sym, per = sc.classify(e)
    axes = sc.origin_in_window(center, cfg['window_units'])
    return gg.build_plot(e, center, cfg['window_units'], cfg['mm_per_unit'],
                         sym, per, axes=axes), e


class TestModeConfig:
    def test_mode_1_is_1_to_1(self):
        cfg = gg.mode_config(1)
        assert cfg['mm_per_unit'] == pytest.approx(10.0)
        assert cfg['window_units'] == pytest.approx(10.0)

    def test_mode_3_fits_3_units_per_cm(self):
        cfg = gg.mode_config(3)
        assert cfg['mm_per_unit'] == pytest.approx(10.0 / 3.0)
        assert cfg['window_units'] == pytest.approx(30.0)

    def test_mode_2_matches_old_2x(self):
        cfg = gg.mode_config(2)
        assert cfg['mm_per_unit'] == pytest.approx(5.0)
        assert cfg['window_units'] == pytest.approx(20.0)

    def test_mode_must_be_positive(self):
        with pytest.raises(ValueError):
            gg.mode_config(0)
        with pytest.raises(ValueError):
            gg.mode_config(-2)

    def test_sampling_grows_with_window(self):
        assert gg.samples_for_window(10.0) >= gg.SAMPLES_MIN
        assert gg.samples_for_window(100.0) > gg.samples_for_window(10.0)
        assert gg.samples_for_window(1e9) <= gg.SAMPLES_MAX


# ---------------------------------------------------------------------------
# curve clipping
# ---------------------------------------------------------------------------

class TestClipping:
    def test_plain_sine_is_one_stroke(self):
        x, y = gg.sample_curve(SignalExpression('sin(t)'), 0.0, 10.0, 10.0)
        strokes = gg.clip_to_square(x, y)
        assert len(strokes) == 1

    def test_tan_splits_at_asymptotes(self):
        # tan(t) over [-5,5]: ~3 periods, each asymptote breaks the curve
        x, y = gg.sample_curve(SignalExpression('tan(t)'), 0.0, 10.0, 10.0)
        strokes = gg.clip_to_square(x, y)
        assert len(strokes) > 3
        for s in strokes:
            for _x, _y in s:
                assert abs(_y) <= 50.0 + 1e-9

    def test_division_by_zero_breaks_stroke(self):
        x, y = gg.sample_curve(SignalExpression('1/t'), 0.0, 10.0, 10.0)
        strokes = gg.clip_to_square(x, y)
        assert len(strokes) == 2   # left of 0 and right of 0

    def test_leaving_and_reentering_clips_to_boundary(self):
        # 20*sin(t) exceeds +/-5 units (50 mm) in the middle of each lobe
        x, y = gg.sample_curve(SignalExpression('20*sin(t)'), 0.0, 10.0, 10.0)
        strokes = gg.clip_to_square(x, y)
        assert len(strokes) > 1
        for s in strokes:
            assert abs(s[0][1]) == pytest.approx(50.0, abs=0.5) or abs(s[0][1]) < 50.0

    def test_step_discontinuity_stays_connected(self):
        # u(t-3): the step at t=3 is drawn, not split into two strokes
        x, y = gg.sample_curve(SignalExpression('u(t-3)'), 0.0, 10.0, 10.0)
        strokes = gg.clip_to_square(x, y)
        assert len(strokes) == 1

    def test_simplify_keeps_endpoints_and_shrinks(self):
        pts = [(i * 0.5, 0.0) for i in range(21)]
        out = gg.simplify(pts, tol=0.04)
        assert out[0] == pts[0] and out[-1] == pts[-1]
        assert len(out) == 2

    def test_simplify_keeps_curvature(self):
        pts = [(math.cos(a / 10.0) * 10.0, math.sin(a / 10.0) * 10.0)
               for a in range(0, 63)]
        out = gg.simplify(pts, tol=0.04)
        assert len(out) > 10


# ---------------------------------------------------------------------------
# axes / window rules
# ---------------------------------------------------------------------------

class TestAxesRule:
    def test_origin_visible_draws_axes(self):
        plot, _ = build('sin(t)')
        assert plot['axes_drawn']
        # first two strokes are the X and Y axis lines
        assert plot['strokes'][0] == [(-50.0, 0.0), (50.0, 0.0)]
        assert plot['strokes'][1] == [(0.0, -50.0), (0.0, 50.0)]

    def test_far_shift_skips_axes(self):
        plot, _ = build('u(t-9)')
        assert not plot['axes_drawn']
        assert abs(plot['center'] - 6.5) < 0.05

    def test_near_shift_keeps_axes(self):
        plot, _ = build('u(t-3)')
        assert plot['axes_drawn']


# ---------------------------------------------------------------------------
# classification box
# ---------------------------------------------------------------------------

class TestBox:
    def test_box_present_with_three_lines(self):
        plot, _ = build('u(t-3)')
        # the box outline is a closed rectangle (5 points) in the strokes
        rects = [s for s in plot['strokes']
                 if len(s) == 5 and s[0] == s[-1]]
        assert rects, 'no closed box rectangle in the stroke set'

    def test_box_inside_square(self):
        plot, _ = build('u(t-3)')
        rects = [s for s in plot['strokes']
                 if len(s) == 5 and s[0] == s[-1]]
        for x, y in rects[0]:
            assert -50.0 <= x <= -5.0
            assert 5.0 <= y <= 50.0

    def test_long_expression_truncates(self):
        strokes = gg.box_strokes(['a' * 200, 'even', 'periodic'])
        # rect closed + text strokes; must not blow the 36 mm budget
        rect = strokes[0]
        assert rect[1][0] - rect[0][0] <= 36.0 + 1e-9


# ---------------------------------------------------------------------------
# G-code emission + validation
# ---------------------------------------------------------------------------

class TestEmission:
    def test_dialect_shape(self):
        plot, _ = build('sin(t)')
        lines = gg.emit_gcode(plot, header=['test plot'])
        assert lines[0] == '; test plot'
        assert 'G21' in lines and 'G90' in lines
        # stateless pen commands: pen up before every rapid, down after
        assert lines[3] == PEN_UP
        i = lines.index('G0 X-50.00 Y0.00')       # first axis stroke
        assert lines[i - 1] == PEN_UP
        assert lines[i + 1] == PEN_DOWN
        assert lines[i + 2].startswith('G1 F250 ')
        assert lines[-1] == PEN_UP

    def test_no_z_no_g91_no_comments_only_body(self):
        plot, _ = build('2*cos(2*t) + u(t-1)')
        for line in gg.emit_gcode(plot):
            s = line.strip()
            if not s or s.startswith(';'):
                continue
            assert 'Z' not in s.upper()
            assert 'G91' not in s
            assert '$' not in s

    def test_validate_accepts_own_output(self):
        for text in ('sin(t)', 'u(t-3)', 'tan(t)', '2*ramp(t-1)/t',
                     'sin(t-9)', 'tri(t)*cos(t)'):
            plot, _ = build(text)
            lines = gg.emit_gcode(plot)
            assert gg.validate_gcode(lines) == [], f'{text} produced bad gcode'

    def test_validate_rejects_bad_input(self):
        problems = gg.validate_gcode(['G1 Z5.0'])
        assert problems
        problems = gg.validate_gcode(['G1 X999.0 Y0.0'])
        assert problems

    def test_feed_appears_once_per_stroke(self):
        plot, _ = build('sin(t)')
        lines = gg.emit_gcode(plot)
        n_feed = sum(1 for l in lines if ' F250 ' in l)
        assert n_feed == plot['n_strokes']

    def test_bounds_within_travel(self):
        for text in ('sin(t)', 'u(t-9)', 'tan(t)'):
            plot, _ = build(text)
            x0, x1, y0, y1 = plot['bbox']
            assert abs(x0) <= 50.5 and abs(x1) <= 50.5
            assert abs(y0) <= 50.5 and abs(y1) <= 50.5


# ---------------------------------------------------------------------------
# end-to-end sanity
# ---------------------------------------------------------------------------

class TestEndToEnd:
    def test_u_t_minus_3_summary(self):
        plot, e = build('u(t-3)')
        assert e.pretty == 'u(t-3)'
        assert plot['axes_drawn']
        assert plot['curve_len'] > 60.0     # 50 mm flat + step + 20 mm top

    def test_far_shift_has_no_axes_but_curve(self):
        plot, e = build('u(t-9)')
        assert not plot['axes_drawn']
        assert plot['n_curve_strokes'] >= 1

    def test_mode_2_sees_far_shift(self):
        plot, e = build('u(t-9)', mode=2)
        assert plot['axes_drawn']           # 20-unit window sees the edge
        assert plot['window_units'] == 20.0
        assert plot['mm_per_unit'] == 5.0

    def test_mode_3_window_is_30_units(self):
        plot, e = build('sin(t)', mode=3)
        assert plot['window_units'] == pytest.approx(30.0)
        assert plot['mm_per_unit'] == pytest.approx(10.0 / 3.0)
        assert plot['axes_drawn']
        # 30 units fit across the same 100 mm square
        x0, x1, _y0, _y1 = plot['bbox']
        assert abs(x0) <= 50.5 and abs(x1) <= 50.5
