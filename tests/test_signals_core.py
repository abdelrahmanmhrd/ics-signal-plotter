"""Tests for the signal expression engine: parsing, definitions,
classification (symmetry, periodicity) and window choice."""

import numpy as np
import pytest

import signals_core as sc
from signals_core import SignalExpression, SignalError


def expr(text):
    return SignalExpression(text)


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------

class TestParsing:
    def test_plain_t(self):
        assert float(expr('t')(np.array([2.0]))[0]) == 2.0

    def test_implicit_multiplication(self):
        e = expr('2sin(t)')            # student-style, no '*'
        t = np.array([0.0, 1.0])
        np.testing.assert_allclose(e(t), 2 * np.sin(t))

    def test_power_caret(self):
        e = expr('t^2')
        assert float(e(np.array([3.0]))[0]) == 9.0

    def test_inverse_alias_caret(self):
        e = expr('sin^-1(0.5)')
        np.testing.assert_allclose(e(np.array([1.0]))[0], np.arcsin(0.5))

    def test_arcsin_alias(self):
        np.testing.assert_allclose(
            expr('arcsin(t)')(np.array([0.3])), np.arcsin(0.3))

    def test_unicode_pi_and_minus(self):
        e = expr('sin(πt− 1)')
        t = np.linspace(0, 2, 5)
        np.testing.assert_allclose(e(t), np.sin(np.pi * t - 1))

    def test_constants(self):
        np.testing.assert_allclose(expr('pi')(np.array([1.0])), np.pi)
        np.testing.assert_allclose(expr('e')(np.array([1.0])), np.e)

    def test_rejects_unknown_name(self):
        with pytest.raises(SignalError):
            expr('x + 1')

    def test_rejects_unknown_function(self):
        with pytest.raises(SignalError):
            expr('frobnicate(t)')

    def test_rejects_two_args(self):
        with pytest.raises(SignalError):
            expr('sin(t, 2)')

    def test_rejects_dunder(self):
        with pytest.raises(SignalError):
            expr('__import__("os")')

    def test_rejects_empty(self):
        with pytest.raises(SignalError):
            expr('   ')

    def test_arithmetic_precedence(self):
        e = expr('2 + 3 * t')
        np.testing.assert_allclose(e(np.array([4.0]))[0], 14.0)

    def test_division_by_zero_is_inf_not_crash(self):
        e = expr('1/t')
        out = e(np.array([0.0]))
        assert np.isinf(out[0])


# ---------------------------------------------------------------------------
# signal definitions
# ---------------------------------------------------------------------------

class TestDefinitions:
    def test_unit_step(self):
        t = np.array([-1.0, -0.0, 0.0, 1.0])
        np.testing.assert_allclose(expr('u(t)')(t), [0, 1, 1, 1])

    def test_ramp(self):
        t = np.array([-2.0, 0.0, 3.0])
        np.testing.assert_allclose(expr('ramp(t)')(t), [0, 0, 3])

    def test_ramp_short_alias(self):
        t = np.array([-2.0, 1.5, 4.0])
        np.testing.assert_allclose(expr('r(t)')(t), expr('ramp(t)')(t))

    def test_ramp_displays_as_ramp(self):
        assert SignalExpression('r(t-2)').pretty == 'ramp(t-2)'

    def test_rect(self):
        t = np.array([-0.6, -0.5, 0.0, 0.5, 0.6])
        np.testing.assert_allclose(expr('rect(t)')(t), [0, 1, 1, 1, 0])

    def test_tri(self):
        t = np.array([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
        np.testing.assert_allclose(
            expr('tri(t)')(t), [0, 0, 0.5, 1, 0.5, 0, 0])

    def test_sinc(self):
        t = np.array([0.0, 0.5, 1.0])
        np.testing.assert_allclose(
            expr('sinc(t)')(t), [1.0, 2 / np.pi, 0.0], atol=1e-12)


# ---------------------------------------------------------------------------
# symmetry
# ---------------------------------------------------------------------------

class TestSymmetry:
    @pytest.mark.parametrize('text, expected', [
        ('cos(t)', 'even'),
        ('sin(t)', 'odd'),
        ('tri(t)', 'even'),
        ('sinc(t)', 'even'),
        ('rect(t)', 'even'),
        ('ramp(t)', 'neither'),
        ('sin(t-1)', 'neither'),
        ('u(t)', 'neither'),
        ('u(t)+u(-t)', 'even'),
        ('u(t)-u(-t)', 'odd'),
        ('t*cos(t)', 'odd'),
        ('sinh(t)', 'odd'),
        ('cosh(t)', 'even'),
        ('t^2', 'even'),
        ('t^3', 'odd'),
    ])
    def test_symmetry(self, text, expected):
        assert sc.classify_symmetry(expr(text)) == expected


# ---------------------------------------------------------------------------
# periodicity
# ---------------------------------------------------------------------------

class TestPeriodicity:
    @pytest.mark.parametrize('text, expected', [
        ('sin(t)', 'periodic'),
        ('cos(t)', 'periodic'),
        ('tan(t)', 'periodic'),
        ('sin(2*t)', 'periodic'),
        ('sin(3*t)+cos(2*t)', 'periodic'),
        ('tan(t)+sin(t)', 'periodic'),
        ('sin(t)*cos(t)', 'periodic'),
        ('sin(t)/cos(t)', 'periodic'),
        ('sin(t-1)', 'periodic'),
        ('2*sin(t)-3*cos(5*t)', 'periodic'),
        ('sin(cos(t))', 'periodic'),
        ('u(t)', 'aperiodic'),
        ('r(t)', 'aperiodic'),
        ('sinc(t)', 'aperiodic'),
        ('sinh(t)', 'aperiodic'),
        ('sin(t)*u(t)', 'aperiodic'),
        ('sin(t)+sin(pi*t)', 'aperiodic'),
        ('sin(t)+ramp(t)', 'aperiodic'),
        ('u(t)+u(-t)', 'periodic'),        # constant 1
        ('exp(t)', 'aperiodic'),
    ])
    def test_periodicity(self, text, expected):
        assert sc.classify_periodicity(expr(text)) == expected


# ---------------------------------------------------------------------------
# window choice
# ---------------------------------------------------------------------------

class TestWindow:
    def test_centered_signal_keeps_origin(self):
        assert sc.choose_window(expr('sin(t)'), 10.0) == 0.0

    def test_near_shift_keeps_origin(self):
        # u(t-3) edge is visible from an origin-centered 10-unit window
        assert sc.choose_window(expr('u(t-3)'), 10.0) == 0.0

    def test_far_shift_follows_signal(self):
        # u(t-9): activity starts at 9, runs to +inf -> window start at 9-10/4
        # (grid quantization: the first active sample can be one step early)
        c = sc.choose_window(expr('u(t-9)'), 10.0)
        assert c == pytest.approx(9.0 - 10.0 / 4.0, abs=0.05)

    def test_far_shift_excludes_origin(self):
        c = sc.choose_window(expr('u(t-9)'), 10.0)
        assert not sc.origin_in_window(c, 10.0)

    def test_far_shift_in_2x_mode_keeps_origin(self):
        # 20-unit window still sees the edge at 9 -> origin centered
        c = sc.choose_window(expr('u(t-9)'), 20.0)
        assert c == 0.0
        assert sc.origin_in_window(c, 20.0)

    def test_isolated_burst_centers_on_itself(self):
        c = sc.choose_window(expr('rect(t-9)'), 10.0)
        assert c == pytest.approx(9.0)

    def test_anticausal_far_shift(self):
        # u(-t-9): activity to -inf -> window end at -9 + 10/4
        c = sc.choose_window(expr('u(-t-9)'), 10.0)
        assert c == pytest.approx(-9.0 + 10.0 / 4.0, abs=0.05)

    def test_very_far_shift_found_in_wide_search(self):
        # wide search grid is coarse (dt = 0.5), so allow a sample of slack
        c = sc.choose_window(expr('u(t-500)'), 10.0)
        assert c == pytest.approx(500.0 - 2.5, abs=0.6)

    def test_no_activity_anywhere(self):
        assert sc.choose_window(expr('0*t'), 10.0) == 0.0
