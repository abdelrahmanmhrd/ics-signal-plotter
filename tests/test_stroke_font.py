"""Tests for the single-stroke vector font."""

import pytest

import stroke_font as sf


class TestGlyphData:
    def test_all_glyph_points_inside_unit_cell(self):
        for char, strokes in sf.GLYPHS.items():
            for stroke in strokes:
                assert len(stroke) >= 2, f'{char!r} has a degenerate stroke'
                for gx, gy in stroke:
                    assert -0.31 <= gy <= 1.01, f'{char!r} y out of cell: {gy}'
                    assert -0.01 <= gx <= 0.66, f'{char!r} x out of cell: {gx}'

    def test_letters_digits_and_symbols_exist(self):
        needed = (
            'abcdefghijklmnopqrstuvwxyz'
            'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
            '0123456789'
            '+-*/().,=^'
        )
        missing = [c for c in needed if c not in sf.GLYPHS]
        assert missing == []

    def test_classification_words_renderable(self):
        for word in ('even', 'odd', 'neither', 'periodic', 'aperiodic'):
            assert sf.available(word) == []

    def test_expression_text_renderable(self):
        text = '2*sin(2*t-1) + u(t-3) - 0.5*ramp(t)'
        missing = sf.available(text)
        assert missing == [], f'unrenderable chars: {missing}'


class TestRendering:
    def test_width_scales_with_height(self):
        assert sf.text_width('abc', 4.0) == pytest.approx(
            sf.text_width('abc', 2.0) * 2.0)

    def test_width_increases_with_length(self):
        assert sf.text_width('ab', 4.0) > sf.text_width('a', 4.0)

    def test_space_is_narrower_than_a_glyph(self):
        assert sf.text_width(' ', 4.0) < sf.text_width('a', 4.0)

    def test_empty_text(self):
        assert sf.text_width('', 4.0) == 0.0
        assert sf.render_text('', 0, 0, 4.0) == []

    def test_render_starts_at_origin(self):
        strokes = sf.render_text('A', 10.0, 20.0, 4.0)
        first = strokes[0][0]
        # glyph 'A' has a 0.05 side bearing in the unit cell
        assert first[0] == pytest.approx(10.0 + 0.05 * 4.0)
        assert first[1] == pytest.approx(20.0)

    def test_render_heights_in_mm(self):
        strokes = sf.render_text('M', 0.0, 0.0, 4.0)
        ys = [p[1] for s in strokes for p in s]
        assert max(ys) == pytest.approx(4.0)     # cap height
        assert min(ys) == pytest.approx(0.0)    # baseline

    def test_advance_moves_cursor(self):
        two = sf.render_text('aa', 0.0, 0.0, 4.0)
        # glyph 'a' begins at x=0.5 in its cell, so the second copy starts at
        # one advance (0.75 * 4) plus that bearing
        assert two[2][0][0] == pytest.approx(4.0 * 0.75 + 0.5 * 4.0)

    def test_descender_goes_below_baseline(self):
        strokes = sf.render_text('g', 0.0, 0.0, 4.0)
        ys = [p[1] for s in strokes for p in s]
        assert min(ys) == pytest.approx(-0.8, abs=0.05)
