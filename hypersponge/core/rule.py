"""The fractal families: the unit cube [0,1]^n with every point removed whose coordinates have
digit 1 at the same level on at least m axes (design section 2).  In base 3 (the sponge family)
digit 1 is the middle third; in base 2 (the simplex family, section 27) it is the upper half, and
m = 2 gives the Sierpinski triangle, tetrahedron and pentatope in their corner form.  Their regular
form (section 28) is the same set seen through a fixed linear map."""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import mask as masks

NAMES = {
    (2, 1): "Cantor dust",
    (2, 2): "Sierpinski carpet",
    (3, 1): "Cantor dust",
    (3, 2): "Menger sponge",
    (3, 3): "Centre removed",
    (4, 1): "Cantor dust",
    (4, 2): "4D Menger sponge",
    (4, 3): "Denser 4D sponge",
    (4, 4): "Centre removed",
}

NAMES_2 = {               # base 2 (m = 1 would keep a single point, so it is not offered)
    (2, 2): "Sierpinski triangle",
    (3, 2): "Sierpinski tetrahedron",
    (3, 3): "Halving rule",
    (4, 2): "Sierpinski pentatope",
    (4, 3): "Halving rule",
    (4, 4): "Halving rule",
}

MAX_LEVEL_LIMIT = 12          # the panel's max level slider goes from 1 to this; None = unlimited


@dataclass(frozen=True)
class Rule:
    n: int                          # 2, 3 or 4
    m: int = 2                      # 1 .. n
    max_level: int | None = None    # None = unlimited
    mask: tuple | None = None       # kept pieces (design 26); None = the m rule
    base: int = 3                   # 3: sponge family; 2: simplex family (design 27)
    regular: bool = False           # the simplices (base 2, m = 2) shown regular (design 28)

    def __post_init__(self):
        if self.n not in (2, 3, 4):
            raise ValueError(f"dimension must be 2, 3 or 4, not {self.n}")
        if self.base not in (2, 3):
            raise ValueError(f"base must be 2 or 3, not {self.base}")
        lo = 1 if self.base == 3 else 2
        if not lo <= self.m <= self.n:
            raise ValueError(f"rule m must be between {lo} and {self.n}, not {self.m}")
        if self.base == 2 and self.mask is not None:
            raise ValueError("kept pieces are for the sponge family (base 3)")
        if self.max_level is not None and self.max_level < 1:
            raise ValueError("max level must be at least 1")
        if self.mask is not None:
            kept = tuple(int(bool(k)) for k in self.mask)
            masks.make(self.n, kept)                      # checks the size and kept / removed
            for m in range(1, self.n + 1):                # an m rule keeps its own estimator
                if kept == masks.from_m(self.n, m):
                    object.__setattr__(self, "m", m)
                    kept = None
                    break
            object.__setattr__(self, "mask", kept)
        if self.regular and not self.simplex:            # only a simplex has a regular form
            object.__setattr__(self, "regular", False)
        object.__setattr__(self, "regular", bool(self.regular))

    @property
    def simplex(self) -> bool:
        """The corner simplices: base 2 with m = 2 (the triangle, tetrahedron, pentatope)."""
        return self.base == 2 and self.m == 2 and self.mask is None

    @property
    def cut(self):
        """What the level table and estimator need: m, or the Mask."""
        return self.m if self.mask is None else masks.make(self.n, self.mask)

    def kept_pieces(self) -> tuple:
        return masks.from_m(self.n, self.m) if self.mask is None else self.mask

    def kept_cells(self) -> int:
        """Cells kept out of base^n at each level: sum over j < m of C(n, j) * (base - 1)^(n - j)."""
        if self.mask is not None:
            return sum(self.mask)
        return kept_cells(self.n, self.m, self.base)

    def dimension(self) -> float:
        return math.log(self.kept_cells()) / math.log(float(self.base))

    def name(self) -> str:
        if self.base == 2:
            corner = self.simplex and not self.regular
            return NAMES_2[(self.n, self.m)] + (", corner form" if corner else "")
        if self.mask is None:
            return NAMES[(self.n, self.m)]
        return masks.known_name(self.n, self.mask) or "Custom shape"

    def label(self) -> str:
        """Panel text, for example 'Menger sponge: 20 of 27 kept, dimension 2.727'."""
        return (f"{self.name()}: {self.kept_cells()} of {self.base ** self.n} kept, "
                f"dimension {self.dimension():.3f}")


def kept_cells(n: int, m: int, base: int = 3) -> int:
    return sum(math.comb(n, j) * (base - 1) ** (n - j) for j in range(m))


# ---- saving and naming shapes ---------------------------------------------------------------------
def to_dict(rule: Rule) -> dict:
    return {"m": rule.m, "max_level": rule.max_level, "base": rule.base, "regular": rule.regular,
            "keep": None if rule.mask is None else "".join(str(k) for k in rule.mask)}


def from_dict(n: int, d: dict) -> Rule:
    """A saved shape; anything that does not make a valid rule gives the default."""
    try:
        m = int(d.get("m", 2))
        lv = d.get("max_level")
        lv = None if lv is None else min(MAX_LEVEL_LIMIT, max(1, int(lv)))
        keep = d.get("keep")
        mask = None if keep is None else tuple(int(c) for c in str(keep))
        base = int(d.get("base", 3))
        return Rule(n, min(max(m, 1 if base == 3 else 2), n), lv, mask, base, bool(d.get("regular", False)))
    except (ValueError, TypeError, AttributeError):
        return Rule(n, 2)


def shape_choices(n: int) -> list:
    """(label, {"m", "mask", "base", "regular"}) for the panel's shape list: the m rules, the presets
    of kept pieces that differ from them and from each other, then the simplex in its regular and
    its corner form."""
    out = [(NAMES[(n, m)] + f" (m = {m})", {"m": m, "mask": None, "base": 3, "regular": False})
           for m in range(1, n + 1)]
    seen = {masks.from_m(n, m) for m in range(1, n + 1)}
    for name in masks.SHAPES:
        k = masks.preset(name, n)
        if k in seen:
            continue
        seen.add(k)
        out.append((masks.known_name(n, k), {"m": 2, "mask": k, "base": 3, "regular": False}))
    out.append((NAMES_2[(n, 2)], {"m": 2, "mask": None, "base": 2, "regular": True}))
    out.append((NAMES_2[(n, 2)] + ", corner form", {"m": 2, "mask": None, "base": 2, "regular": False}))
    return out


def matches(rule: Rule, choice: dict) -> bool:
    """Is the rule this shape-list entry (ignoring the max level)?"""
    return (rule.base == choice["base"] and rule.mask == choice["mask"]
            and (choice["mask"] is not None or rule.m == choice["m"])
            and rule.regular == choice.get("regular", False))
