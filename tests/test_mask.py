"""Shapes from a grid of kept pieces (design 26): masks, boxes, rules, saving, the panel toggle."""
import itertools

import numpy as np
import pytest

from hypersponge.core import mask as masks
from hypersponge.core import rule as rule_io
from hypersponge.core.rule import Rule


def test_presets_counts_and_names():
    assert [masks.make(2, masks.preset(k, 2)).count() for k in masks.SHAPES] == [5, 5, 5, 4]
    assert [masks.make(3, masks.preset(k, 3)).count() for k in masks.SHAPES] == [7, 9, 19, 18]
    assert [masks.make(4, masks.preset(k, 4)).count() for k in masks.SHAPES] == [9, 17, 65, 64]
    r = Rule(3, 2, mask=masks.preset("Vicsek cross", 3))
    assert r.label() == "Vicsek cross: 7 of 27 kept, dimension 1.771"
    assert Rule(2, 2, mask=masks.preset("Mosely snowflake", 2)).name() == "Corners and centre removed"
    k = list(masks.preset("Vicsek cross", 3))
    k[0] = 1
    assert Rule(3, 2, mask=tuple(k)).name() == "Custom shape"


def test_a_mask_equal_to_an_m_rule_becomes_that_rule():
    for n in (2, 3, 4):
        for m in range(1, n + 1):
            r = Rule(n, 2, max_level=3, mask=masks.from_m(n, m))
            assert r.mask is None and r.m == m and r.max_level == 3 and r == Rule(n, m, 3)


def test_bad_masks():
    with pytest.raises(ValueError):
        Rule(2, 2, mask=(1,) * 9)
    with pytest.raises(ValueError):
        Rule(2, 2, mask=(0,) * 9)
    with pytest.raises(ValueError):
        Rule(3, 2, mask=(1, 0) * 4)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_boxes_hold_only_removed_cells(n):
    """Every box of every preset lies in the removed set of the periodic tiling, contains its
    cell, and the packed codes say the same as the float boxes."""
    for name in masks.SHAPES:
        mk = masks.make(n, masks.preset(name, n))
        codes = mk.box_codes()
        for i in range(3 ** n):
            d = masks.digits(i, n)
            for s in range(masks.BOXES):
                lo, hi = mk.boxes[i, s, 0], mk.boxes[i, s, 1]
                if lo[0] > hi[0]:
                    assert codes[i, s] == 0
                    continue
                assert not mk.is_kept(d)
                ranges = [range(3) if lo[a] < -1e8 else range(int(lo[a]) + 1, int(hi[a]) + 1) for a in range(n)]
                assert all(lo[a] <= d[a] - 1 and d[a] <= hi[a] for a in range(n))
                for c in itertools.product(*ranges):
                    assert not mk.is_kept([v % 3 for v in c])
                code = int(codes[i, s])
                for a in range(4):
                    lc, hc = (code >> (1 + 6 * a)) & 7, (code >> (4 + 6 * a)) & 7
                    if a >= n or lo[a] < -1e8:
                        assert lc == 0
                    else:
                        assert lc - 3 == lo[a]
                    if a >= n or hi[a] > 1e8:
                        assert hc == 7
                    else:
                        assert hc - 1 == hi[a]
            if mk.is_kept(d):
                assert codes[i, 0] == 0
            else:
                assert codes[i, 0] != 0


def test_saved_shapes_round_trip():
    for r in (Rule(2, 1), Rule(3, 3, 4), Rule(4, 2, mask=masks.preset("Vicsek saltire", 4))):
        assert rule_io.from_dict(r.n, rule_io.to_dict(r)) == r
    assert rule_io.from_dict(3, {"m": 9, "keep": "abc"}) == Rule(3, 2)
    assert rule_io.from_dict(3, {"m": 2, "keep": "1" * 27}) == Rule(3, 2)
    for r in (Rule(2, 2, base=2), Rule(4, 3, 7, base=2)):
        assert rule_io.from_dict(r.n, rule_io.to_dict(r)) == r
    assert rule_io.from_dict(3, {"m": 1, "base": 2}) == Rule(3, 2, base=2)
    assert rule_io.from_dict(3, {"m": 2, "base": 5}) == Rule(3, 2)
    assert rule_io.from_dict(2, {"m": 2, "base": 2, "keep": "010111010"}) == Rule(2, 2)


def test_shape_choices():
    for n in (2, 3, 4):
        ch = rule_io.shape_choices(n)
        assert [c[1]["m"] for c in ch[:n]] == list(range(1, n + 1))
        assert all(c[1]["mask"] is None and c[1]["base"] == 3 for c in ch[:n])
        kept = [c[1]["mask"] for c in ch[n:-2]]
        assert len(set(kept)) == len(kept) and all(k is not None for k in kept)
        assert ch[-2][1] == {"m": 2, "mask": None, "base": 2, "regular": True}       # the simplex, regular
        assert ch[-1][1] == {"m": 2, "mask": None, "base": 2, "regular": False}      # ... and in corner form
        for label, choice in ch:
            r = Rule(n, choice["m"], 5, choice["mask"], choice["base"], choice["regular"])
            assert [rule_io.matches(r, c) for _, c in ch].count(True) == 1, label
    # 2D: the 2 m rules, 3 kept-piece shapes (corners removed is the Vicsek cross), the triangle twice
    assert len(rule_io.shape_choices(2)) == 2 + 3 + 2


def test_settings_keep_shapes(tmp_path, monkeypatch):
    from hypersponge import settings as settings_io
    s = settings_io.Settings(shapes={"3d": rule_io.to_dict(Rule(3, 2, mask=masks.preset("Vicsek cross", 3))),
                                     "5d": {}, "2d": "x"})
    s.clean()
    assert list(s.shapes) == ["3d"]
    assert settings_io.save(s)
    back = settings_io.load()
    assert rule_io.from_dict(3, back.shapes["3d"]).mask == masks.preset("Vicsek cross", 3)


def test_render_options():
    from hypersponge.cli import UsageError, shape_mask
    assert shape_mask(3, "vicsek-cross", None) == masks.preset("Vicsek cross", 3)
    assert shape_mask(2, None, "010111010") == masks.preset("Vicsek cross", 2)
    assert shape_mask(2, None, None) is None
    for bad in (("nope", None), (None, "0101"), ("vicsek-cross", "010111010")):
        with pytest.raises(UsageError):
            shape_mask(2, *bad)


def test_panel_toggle_keeps_one_of_each():
    from hypersponge.ui import panel

    class FakeCam:
        def __init__(self, rule):
            self.rule = rule
            self.mode = "2d"

        def set_rule(self, r):
            self.rule = r

    class FakeApp:
        def __init__(self, rule):
            self.camera = FakeCam(rule)
            self.messages = []

        @property
        def rule(self):
            return self.camera.rule

        def set_rule(self, mask):
            self.camera.rule = Rule(2, 2, self.rule.max_level, mask)

        def notify(self, t):
            self.messages.append(t)

    a = FakeApp(Rule(2, 2))
    assert not panel.toggle_piece(a, 4)                    # the carpet with its centre kept is the square
    assert a.messages == ["remove at least one piece"] and a.rule == Rule(2, 2)
    assert panel.toggle_piece(a, 0)                        # a corner goes as well
    assert a.rule.mask is not None and a.rule.kept_cells() == 7 and a.rule.name() == "Custom shape"
    assert panel.toggle_piece(a, 0) and a.rule == Rule(2, 2)
    one = tuple(int(i == 0) for i in range(9))
    a = FakeApp(Rule(2, 2, mask=one))
    assert not panel.toggle_piece(a, 0) and a.messages == ["keep at least one piece"]
    most = tuple(int(i != 0) for i in range(9))
    a = FakeApp(Rule(2, 2, mask=most))
    assert not panel.toggle_piece(a, 0) and a.messages == ["remove at least one piece"]
    assert np.array(a.rule.kept_pieces()).sum() == 8
