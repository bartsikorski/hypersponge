"""The fractal family: the unit cube [0,1]^n with every point removed whose coordinates have
digit 1 (base 3) at the same level on at least m axes (design section 2)."""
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

MAX_LEVEL_LIMIT = 12          # the panel's max level slider goes from 1 to this; None = unlimited


@dataclass(frozen=True)
class Rule:
    n: int                          # 2, 3 or 4
    m: int = 2                      # 1 .. n
    max_level: int | None = None    # None = unlimited
    mask: tuple | None = None       # kept pieces (design 26); None = the m rule

    def __post_init__(self):
        if self.n not in (2, 3, 4):
            raise ValueError(f"dimension must be 2, 3 or 4, not {self.n}")
        if not 1 <= self.m <= self.n:
            raise ValueError(f"rule m must be between 1 and {self.n}, not {self.m}")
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

    @property
    def cut(self):
        """What the level table and estimator need: m, or the Mask."""
        return self.m if self.mask is None else masks.make(self.n, self.mask)

    def kept_pieces(self) -> tuple:
        return masks.from_m(self.n, self.m) if self.mask is None else self.mask

    def kept_cells(self) -> int:
        """Cells kept out of 3^n at each level: sum over j < m of C(n, j) * 2^(n - j)."""
        if self.mask is not None:
            return sum(self.mask)
        return kept_cells(self.n, self.m)

    def dimension(self) -> float:
        return math.log(self.kept_cells()) / math.log(3.0)

    def name(self) -> str:
        if self.mask is None:
            return NAMES[(self.n, self.m)]
        return masks.known_name(self.n, self.mask) or "Custom shape"

    def label(self) -> str:
        """Panel text, for example 'Menger sponge: 20 of 27 kept, dimension 2.727'."""
        return f"{self.name()}: {self.kept_cells()} of {3 ** self.n} kept, dimension {self.dimension():.3f}"


def kept_cells(n: int, m: int) -> int:
    return sum(math.comb(n, j) * 2 ** (n - j) for j in range(m))


# ---- saving and naming shapes ---------------------------------------------------------------------
def to_dict(rule: Rule) -> dict:
    return {"m": rule.m, "max_level": rule.max_level,
            "keep": None if rule.mask is None else "".join(str(k) for k in rule.mask)}


def from_dict(n: int, d: dict) -> Rule:
    """A saved shape; anything that does not make a valid rule gives the default."""
    try:
        m = int(d.get("m", 2))
        lv = d.get("max_level")
        lv = None if lv is None else min(MAX_LEVEL_LIMIT, max(1, int(lv)))
        keep = d.get("keep")
        mask = None if keep is None else tuple(int(c) for c in str(keep))
        return Rule(n, min(max(m, 1), n), lv, mask)
    except (ValueError, TypeError, AttributeError):
        return Rule(n, 2)


def shape_choices(n: int) -> list:
    """(label, mask or None, m) for the panel's shape list: the m rules, then the presets that
    differ from them and from each other."""
    out = [(NAMES[(n, m)] + f" (m = {m})", None, m) for m in range(1, n + 1)]
    seen = {masks.from_m(n, m) for m in range(1, n + 1)}
    for name in masks.SHAPES:
        k = masks.preset(name, n)
        if k in seen:
            continue
        seen.add(k)
        out.append((masks.known_name(n, k), k, 2))
    return out
