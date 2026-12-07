"""The rule family (design section 2), from prototype/check_estimator.py (T1)."""
import itertools

import pytest

from hypersponge.core.rule import NAMES, Rule, from_dict, kept_cells, matches, shape_choices, to_dict


@pytest.mark.parametrize("n", [2, 3, 4])
def test_kept_cells_match_brute_force(n):
    for m in range(1, n + 1):
        c = sum(1 for d in itertools.product(range(3), repeat=n) if sum(x == 1 for x in d) < m)
        assert c == kept_cells(n, m) == Rule(n, m).kept_cells()


def test_names_and_labels():
    assert set(NAMES) == {(n, m) for n in (2, 3, 4) for m in range(1, n + 1)}
    assert Rule(2, 2).name() == "Sierpinski carpet"
    assert Rule(3, 2).label() == "Menger sponge: 20 of 27 kept, dimension 2.727"
    assert Rule(2, 2).label() == "Sierpinski carpet: 8 of 9 kept, dimension 1.893"
    assert Rule(2, 1).kept_cells() == 4 and abs(Rule(2, 1).dimension() - 1.2619) < 1e-4


@pytest.mark.parametrize("args", [(1, 1), (5, 2), (2, 0), (2, 3), (3, 4), (2, 2, 0)])
def test_bad_rules_are_refused(args):
    with pytest.raises(ValueError):
        Rule(*args)


def test_rule_is_a_value():
    assert Rule(2, 2) == Rule(2, 2, None) and Rule(2, 2, 3) != Rule(2, 2)
    assert len({Rule(2, 2), Rule(2, 2), Rule(2, 1)}) == 2


# ---- the simplex family, base 2 (design 27) ---------------------------------------------------------
@pytest.mark.parametrize("n", [2, 3, 4])
def test_base2_kept_cells_match_brute_force(n):
    for m in range(2, n + 1):
        c = sum(1 for d in itertools.product(range(2), repeat=n) if sum(d) < m)
        assert c == kept_cells(n, m, 2) == Rule(n, m, base=2).kept_cells()


def test_base2_names_and_labels():
    assert Rule(2, 2, base=2, regular=True).label() == "Sierpinski triangle: 3 of 4 kept, dimension 1.585"
    assert Rule(3, 2, base=2, regular=True).label() == "Sierpinski tetrahedron: 4 of 8 kept, dimension 2.000"
    assert Rule(4, 2, base=2, regular=True).label() == "Sierpinski pentatope: 5 of 16 kept, dimension 2.322"
    assert Rule(3, 2, base=2).name() == "Sierpinski tetrahedron, corner form"
    assert Rule(4, 3, base=2).name() == "Halving rule"
    assert Rule(3, 2, base=2) != Rule(3, 2)


def test_regular_form_only_for_the_simplices():
    """design 28: the regular form is a view of the same set, for base 2 with m = 2 only"""
    assert Rule(3, 2, base=2, regular=True).regular and Rule(3, 2, base=2, regular=True).simplex
    assert not Rule(3, 2, regular=True).regular                       # the sponge has no regular form
    assert not Rule(4, 3, base=2, regular=True).regular               # nor the halving rules
    assert Rule(3, 2, base=2, regular=True) != Rule(3, 2, base=2)
    for n in (2, 3, 4):
        for reg in (False, True):
            r = Rule(n, 2, None, None, 2, reg)
            assert from_dict(n, to_dict(r)) == r
    assert from_dict(3, {"m": 2, "base": 2}) == Rule(3, 2, base=2)      # settings from 0.7: corner form
    ch = shape_choices(3)
    assert [c["regular"] for _, c in ch[-2:]] == [True, False]
    assert matches(Rule(3, 2, base=2, regular=True), ch[-2][1]) and not matches(Rule(3, 2, base=2), ch[-2][1])
    assert matches(Rule(3, 2, base=2), ch[-1][1]) and ch[-1][0].endswith("corner form")


@pytest.mark.parametrize("args", [(2, 1, None, None, 2), (3, 2, None, None, 4), (2, 2, None, (1,) * 9, 2)])
def test_bad_base2_rules_are_refused(args):
    with pytest.raises(ValueError):
        Rule(*args)
