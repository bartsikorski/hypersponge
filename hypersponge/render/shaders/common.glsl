// Hypersponge shared GLSL: level table uniforms and the distance estimator (design sections 3.5, 14.2).
// Prepended (after "#version 330") to march.frag, carpet.frag and the test probe.
#define MAXLEV 64
const float BIG = 1.0e30;
uniform int   uCount;            // active rows, widest first
uniform vec4  uLo[MAXLEV];       // camera-relative lower wall of the middle third, per axis
uniform vec4  uHi[MAXLEV];       // camera-relative upper wall
uniform float uW[MAXLEV];        // width of the middle third (local units)
uniform int   uLevelNo[MAXLEV];  // absolute level number of the row (for colours)
uniform vec4  uBoxLo;            // camera-relative faces of the outer cube
uniform vec4  uBoxHi;
uniform vec4  uOff;              // 1.0 = axis switched off (2D: z and w, 3D: w)
uniform int   uM;                // rule: removed when >= uM coordinates are "middle"
uniform float uBase;            // 3 (sponge family) or 2 (simplex family, design 27): period = uBase * w
uniform int   uMaskOn;           // 1: a mask of kept pieces instead of the m rule (design 26)
uniform ivec2 uMaskBox[81];      // per cell: up to two boxes of removed cells, packed (mask.box_codes)

vec4 sort4(vec4 a) {
    vec2 lo = min(a.xz, a.yw), hi = max(a.xz, a.yw);
    float t0 = min(lo.x, lo.y), t2 = max(lo.x, lo.y);
    float t1 = min(hi.x, hi.y), t3 = max(hi.x, hi.y);
    return vec4(t0, min(t1, t2), max(t1, t2), t3);
}

float boxDist(vec4 q, out vec4 b) {
    b = mix(max(uBoxLo - q, q - uBoxHi), vec4(-BIG), uOff);
    return length(max(b, 0.0)) + min(max(max(b.x, b.y), max(b.z, b.w)), 0.0);
}

// base 2 (design 27.5): signed distance to the slab of row i on each axis, q already clamped to
// the upper faces; pl, ph: the walls of the slab of the period the point is in.  The top slab
// ends on the cube's upper face and beyond it is outside, so it goes on: the face is deep inside
vec4 wallDist2(vec4 q, int i, out vec4 pl, out vec4 ph) {
    float w = uW[i];
    vec4 u = q - uLo[i];
    vec4 a = max(uLo[i] - q, q - uHi[i]);                  // exact near the camera
    float c = 0.5 * w;
    vec4 v = mod(u + c, 2.0 * w) - c;                      // other periods, for far points
    bvec4 far = greaterThan(abs(u - 0.5 * w), vec4(w));
    a = mix(a, max(-v, v - w), far);
    pl = mix(uLo[i], q - v, far);
    ph = mix(uHi[i], q + (w - v), far);
    a = mix(a, pl - q, lessThan(abs(ph - uBoxHi), vec4(0.25 * w)));
    return mix(a, vec4(BIG), uOff);
}

// signed distance to the middle slab of row i on each axis (negative inside)
vec4 wallDist(vec4 q, int i) {
    if (uBase < 2.5) {
        vec4 pl, ph;
        return wallDist2(min(q, uBoxHi), i, pl, ph);       // base 2: past the upper face, as on it
    }
    float w = uW[i];
    vec4 u = q - uLo[i];
    vec4 a = max(uLo[i] - q, q - uHi[i]);                  // exact near the camera
    vec4 v = mod(u + w, 3.0 * w) - w;                      // other periods, for far points
    a = mix(a, max(-v, v - w), greaterThan(abs(u - 0.5 * w), vec4(1.5 * w)));
    return mix(a, vec4(BIG), uOff);
}

// base 2 (design 27.6): walls of different levels meet, so a hole can touch a coarser hole face to
// face, and each level's term alone is 0 on that face (a paper-thin wall).  Per axis: the last row
// with the point out of its slab (oWall: where the coarser slab above it starts) and the last row
// with it inside (iWall: that slab's lower wall), with their widths and the (m-1)-th smallest
// distance of the other axes there.  mergeTerm adds the depth of the box joining the two slabs.
struct Merge { vec4 oWall; vec4 oW; vec4 oB; vec4 iWall; vec4 iW; vec4 iB; ivec4 oAx; ivec4 iAx; };

float mergeTerm(inout Merge s, vec4 q, vec4 a, vec4 srt, vec4 pl, vec4 ph, float w, out int axis) {
    float s2 = srt[uM - 2], s1 = srt[uM - 1];
    vec4 A = mix(vec4(s2), vec4(s1), lessThanEqual(a, vec4(s2)));    // (m-1)-th smallest of the others
    ivec4 aAx = ivec4(0);
    for (int x = 0; x < 4; x++)
        for (int k = 3; k >= 0; k--)
            if (k != x && a[k] == A[x]) aAx[x] = k;
    bvec4 ins = lessThan(a, vec4(0.0));
    vec4 fin = vec4(ins);
    vec4 tol = vec4(0.25 * w);
    vec4 fa = fin * vec4(greaterThan(s.oW, vec4(0.0))) * vec4(lessThan(abs(s.oWall - ph), tol));
    vec4 xa = max(pl - q, q - (s.oWall + s.oW));
    vec4 below = mix(ph, pl - w, lessThan(q, pl));
    vec4 fb = (1.0 - fin) * vec4(greaterThan(s.iW, vec4(0.0))) * vec4(lessThan(abs(below - s.iWall), tol));
    vec4 xb = max(s.iWall - w - q, q - (s.iWall + s.iW));
    vec4 xm = mix(xb, xa, ins);
    vec4 B = mix(s.iB, s.oB, ins);
    ivec4 bAx = ivec4(mix(vec4(s.iAx), vec4(s.oAx), ins));
    vec4 e = max(max(xm, A), B);
    e = mix(vec4(BIG), e, greaterThan((fa + fb) * (1.0 - uOff), vec4(0.5)));
    float emin = min(min(e.x, e.y), min(e.z, e.w));
    int x = e.x == emin ? 0 : (e.y == emin ? 1 : (e.z == emin ? 2 : 3));
    axis = (xm[x] >= A[x] && xm[x] >= B[x]) ? x : (A[x] >= B[x] ? aAx[x] : bAx[x]);
    // move on to this row
    bvec4 on = lessThan(uOff, vec4(0.5));
    bvec4 i_on = bvec4(vec4(ins) * vec4(on));
    bvec4 o_on = bvec4((1.0 - fin) * vec4(on));
    s.iWall = mix(s.iWall, pl, i_on);
    s.iW = mix(s.iW, vec4(w), i_on);
    s.iB = mix(s.iB, A, i_on);
    s.iAx = ivec4(mix(vec4(s.iAx), vec4(aAx), i_on));
    s.oWall = mix(s.oWall, mix(pl + 2.0 * w, pl, lessThan(q, pl)), o_on);
    s.oW = mix(s.oW, vec4(w), o_on);
    s.oB = mix(s.oB, A, o_on);
    s.oAx = ivec4(mix(vec4(s.oAx), vec4(aAx), o_on));
    return -emin;
}

// mergeTerm without the axis, for de(): the same value, and no axis bookkeeping in the loop
struct MergeV { vec4 oWall; vec4 oW; vec4 oB; vec4 iWall; vec4 iW; vec4 iB; };

float mergeValue(inout MergeV s, vec4 q, vec4 a, vec4 srt, vec4 pl, vec4 ph, float w) {
    float s2 = srt[uM - 2], s1 = srt[uM - 1];
    vec4 A = mix(vec4(s2), vec4(s1), lessThanEqual(a, vec4(s2)));
    bvec4 ins = lessThan(a, vec4(0.0));
    vec4 fin = vec4(ins);
    vec4 tol = vec4(0.25 * w);
    vec4 fa = fin * vec4(greaterThan(s.oW, vec4(0.0))) * vec4(lessThan(abs(s.oWall - ph), tol));
    vec4 xa = max(pl - q, q - (s.oWall + s.oW));
    vec4 below = mix(ph, pl - w, lessThan(q, pl));
    vec4 fb = (1.0 - fin) * vec4(greaterThan(s.iW, vec4(0.0))) * vec4(lessThan(abs(below - s.iWall), tol));
    vec4 xb = max(s.iWall - w - q, q - (s.iWall + s.iW));
    vec4 e = max(max(mix(xb, xa, ins), A), mix(s.iB, s.oB, ins));
    e = mix(vec4(BIG), e, greaterThan((fa + fb) * (1.0 - uOff), vec4(0.5)));
    float emin = min(min(e.x, e.y), min(e.z, e.w));
    bvec4 on = lessThan(uOff, vec4(0.5));
    bvec4 i_on = bvec4(vec4(ins) * vec4(on));
    bvec4 o_on = bvec4((1.0 - fin) * vec4(on));
    s.iWall = mix(s.iWall, pl, i_on);
    s.iW = mix(s.iW, vec4(w), i_on);
    s.iB = mix(s.iB, A, i_on);
    s.oWall = mix(s.oWall, mix(pl + 2.0 * w, pl, lessThan(q, pl)), o_on);
    s.oW = mix(s.oW, vec4(w), o_on);
    s.oB = mix(s.oB, A, o_on);
    return -emin;
}

// base 2: the estimate alone (the marcher's every step)
float deBase2Value(vec4 q, float lodcut) {
    vec4 b;
    float d = boxDist(q, b);
    vec4 qc = min(q, uBoxHi);                              // past the upper face: as on it
    MergeV s = MergeV(vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0));
    for (int i = 0; i < uCount; i++) {
        if (uW[i] < lodcut) break;
        vec4 pl, ph;
        vec4 a = wallDist2(qc, i, pl, ph);
        vec4 srt = sort4(a);
        d = max(d, max(-srt[uM - 1], mergeValue(s, qc, a, srt, pl, ph, uW[i])));
    }
    return d;
}

// base 2: the estimate with the joined boxes, and the row and axis that set it
float deBase2(vec4 q, float lodcut, out int row, out int axis) {
    vec4 b;
    float d = boxDist(q, b);
    row = -1;
    float bm = max(max(b.x, b.y), max(b.z, b.w));
    axis = b.x == bm ? 0 : (b.y == bm ? 1 : (b.z == bm ? 2 : 3));
    vec4 qc = min(q, uBoxHi);                              // past the upper face: as on it
    Merge s = Merge(vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), ivec4(0), ivec4(0));
    for (int i = 0; i < uCount; i++) {
        if (uW[i] < lodcut) break;
        vec4 pl, ph;
        vec4 a = wallDist2(qc, i, pl, ph);
        vec4 srt = sort4(a);
        float am = srt[uM - 1];
        if (-am > d) {
            d = -am; row = i;
            axis = a.x == am ? 0 : (a.y == am ? 1 : (a.z == am ? 2 : 3));
        }
        int ax;
        float t = mergeTerm(s, qc, a, srt, pl, ph, uW[i], ax);
        if (t > d) { d = t; row = i; axis = ax; }
    }
    return d;
}

// mask rule: depth of q inside the removed cells of row i (> 0), or -BIG in a kept cell;
// ax is the axis of the nearest face of the box that gave the depth
float maskTerm(vec4 q, int i, out int ax) {
    float w = uW[i];
    ax = 0;
    if (w > 0.5 * BIG) return -BIG;                        // the table's empty row
    vec4 u = q - uLo[i];
    vec4 v = mod(u + w, 3.0 * w) - w;
    vec4 x = mix(u, v, greaterThan(abs(u - 0.5 * w), vec4(1.5 * w)));
    x = mix(x, vec4(-1.0), uOff);                          // off axes: digit 0, boxes open there
    vec4 d = step(vec4(0.0), x) + step(vec4(w), x);        // cell digit 0, 1, 2 on each axis
    int idx = int(dot(d, vec4(1.0, 3.0, 9.0, 27.0)));
    float best = -BIG;
    ivec2 codes = uMaskBox[idx];
    const ivec4 SH = ivec4(1, 7, 13, 19);
    for (int s = 0; s < 2; s++) {
        int code = codes[s];
        if (code == 0) break;
        ivec4 lc = (ivec4(code) >> SH) & 7;
        ivec4 hc = (ivec4(code) >> (SH + 3)) & 7;
        vec4 lo = mix(vec4(lc - 3) * w, vec4(-BIG), equal(lc, ivec4(0)));
        vec4 hi = mix(vec4(hc - 1) * w, vec4(BIG), equal(hc, ivec4(7)));
        vec4 f = min(x - lo, hi - x);
        float m = min(min(f.x, f.y), min(f.z, f.w));
        if (m > best) {
            best = m;
            ax = f.x == m ? 0 : (f.y == m ? 1 : (f.z == m ? 2 : 3));
        }
    }
    return best;
}

// distance estimate; rows narrower than lodcut are skipped
float de(vec4 q, float lodcut) {
    if (uBase < 2.5 && uMaskOn == 0) return deBase2Value(q, lodcut);
    vec4 b;
    float d = boxDist(q, b);
    int ax;
    for (int i = 0; i < uCount; i++) {
        if (uW[i] < lodcut) break;
        if (uMaskOn == 1) d = max(d, maskTerm(q, i, ax));
        else d = max(d, -sort4(wallDist(q, i))[uM - 1]);
    }
    return d;
}

// same value; also the row (-1 = outer cube) and the axis (0..3) that set it
float deInfo(vec4 q, float lodcut, out int row, out int axis) {
    if (uBase < 2.5 && uMaskOn == 0) return deBase2(q, lodcut, row, axis);
    vec4 b;
    float d = boxDist(q, b);
    row = -1;
    float bm = max(max(b.x, b.y), max(b.z, b.w));
    axis = b.x == bm ? 0 : (b.y == bm ? 1 : (b.z == bm ? 2 : 3));
    for (int i = 0; i < uCount; i++) {
        if (uW[i] < lodcut) break;
        if (uMaskOn == 1) {
            int ax;
            float m = maskTerm(q, i, ax);
            if (m > d) { d = m; row = i; axis = ax; }
            continue;
        }
        vec4 a = wallDist(q, i);
        float am = sort4(a)[uM - 1];
        if (-am > d) {
            d = -am; row = i;
            axis = a.x == am ? 0 : (a.y == am ? 1 : (a.z == am ? 2 : 3));
        }
    }
    return d;
}

// 2D/any: first row that removes the point (-1 = kept, -2 = outside the cube)
int removalRow(vec4 q, float lodcut) {
    vec4 b;
    if (boxDist(q, b) > 0.0) return -2;
    for (int i = 0; i < uCount; i++) {
        if (uW[i] < lodcut) break;
        if (uMaskOn == 1) {
            int ax;
            if (maskTerm(q, i, ax) > -0.5 * BIG) return i;
        } else if (sort4(wallDist(q, i))[uM - 1] < 0.0) return i;
    }
    return -1;
}

// base 2 (design 27.7): where three or more holes of different levels meet, de can fall to 0 off the
// shape, so a hit can stand on a corner line or dot of empty space.  The hit at p is checked against
// the cells of the finest row in use that come within r of p (its own and, per axis, the neighbour
// across a wall closer than r: at most two per axis).  Each such cell is wholly kept or wholly
// removed by every row in use.  When one is kept the hit stands (returns 0).  When all are removed,
// nothing of the shape is within r, and the ray may go on to just past where it leaves the box of
// those cells (returns that distance, at least r).
float falseHit(vec4 p, vec4 D, float lodcut, float r) {
    int f = -1;
    for (int i = 0; i < uCount; i++) {
        if (uW[i] < lodcut) break;
        f = i;
    }
    if (f < 0 || uW[f] > 0.5 * BIG) return 0.0;              // the cube alone: de is exact
    float w = uW[f];
    r = min(r, 0.5 * w);
    vec4 c = floor((p - uLo[f]) / w);
    vec4 lo = uLo[f] + c * w;                                 // the cell [lo, lo + w] holding p
    vec4 e = p - lo;
    vec4 nb = vec4(greaterThan(e, vec4(w - r))) - vec4(lessThan(e, vec4(r)));
    nb = mix(nb, vec4(0.0), uOff);
    for (int s = 0; s < 16; s++) {
        vec4 sb = vec4(ivec4(s, s >> 1, s >> 2, s >> 3) & 1);
        if (any(greaterThan(sb, abs(nb)))) continue;          // no neighbour on that axis
        if (removalRow(mix(lo + (0.5 + sb * nb) * w, p, uOff), lodcut) == -1) return 0.0;
    }
    bvec4 flat_ = bvec4(max(vec4(lessThan(abs(D), vec4(1.0e-20))), uOff));
    vec4 Ds = mix(D, vec4(1.0), flat_);
    vec4 blo = lo + min(nb, 0.0) * w, bhi = lo + (1.0 + max(nb, 0.0)) * w;
    vec4 tx = mix((blo - p) / Ds, (bhi - p) / Ds, greaterThan(Ds, vec4(0.0)));
    tx = mix(tx, vec4(BIG), flat_);
    return max(min(min(tx.x, tx.y), min(tx.z, tx.w)), r) + 0.01 * w;
}
