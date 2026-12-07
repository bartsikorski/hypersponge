// Hypersponge 2D carpet (design sections 4.2, 14.4, 17.3).
uniform vec2  uRes;          // render target size in pixels
uniform float uPixel;        // size of one pixel in local units = view height / uRes.y
uniform mat2  uMap;          // screen offsets to the corner coordinates of the table: the identity, or
                             // M^-1 of the regular triangle (design 28)
uniform vec2  uJitter;       // sub-pixel offset for accumulation
uniform int   uSS;           // samples per axis per pixel (3)
uniform float uCut;          // rows narrower than uCut pixels are skipped (1/3; for rule m = 1 use 2.0)
uniform int   uStyle;        // 0 sponge, 1 levels, 3 clay
uniform vec3  uPalette[8];
uniform vec3  uBg;
uniform float uInvert;       // 1.0 swaps holes and material
uniform int   uOutMode;      // 0 colour, 1 data: removalRow at the pixel centre
uniform int   uTri;          // 1: the Sierpinski triangle (design 28.6): a hole has the size and level
                             // of the triangle it is part of, and the outside of the big triangle is
                             // background
uniform float uEdge;         // ... the big triangle's long side is q.x + q.y = uEdge
uniform float uDiag[MAXLEV]; // ... per row, lo.x + lo.y - w: the middle triangle's long side of the
                             // period cell [lo - w, lo + w), computed exactly on the CPU
out vec4 fragColor;

// The triangle (design 28.6): the coarsest row whose period cell has q in its middle triangle
// (lower half on both axes and above the cell's long side), or -1 when that row is not in the table.
int triangleRow(vec2 q, int row) {
    for (int i = 0; i <= row; i++) {
        float w = uW[i];
        vec2 u = q - uLo[i].xy + w;
        vec2 k = floor(u / (2.0 * w));
        u -= 2.0 * w * k;
        if (u.x < w && u.y < w && q.x + q.y - uDiag[i] - 2.0 * w * (k.x + k.y) > 0.0) return i;
    }
    return -1;
}

vec3 shade(int row, vec2 q) {
    if (row == -2) return uBg;
    float hw = row < 0 ? 0.0 : uW[row];
    int hl = row < 0 ? 0 : uLevelNo[row];
    if (uTri == 1) {
        if (q.x + q.y > uEdge) return uBg;        // also where a dyadic wall reads as kept
        int last = row;
        if (row == -1) {                          // a sample on a dyadic wall inside a middle triangle
            last = -1;                            // reads as kept: it is a hole
            for (int i = 0; i < uCount; i++) { if (uW[i] < uCut * uPixel) break; last = i; }
        }
        int t = triangleRow(q, last);
        if (row >= 0 || t >= 0) {
            row = max(row, t);
            hw = t >= 0 ? uW[t] : 729.0 * uPixel;     // not in the table: a hole wider than the view
            hl = t >= 0 ? uLevelNo[t] : max(uLevelNo[0] - 1, 0);
        }
    }
    bool kept = (row == -1) != (uInvert > 0.5);
    // hole size on screen: 0 = one pixel, 1 = 3^6 pixels or more (continuous while zooming)
    float size = row < 0 ? 0.0 : clamp(log(hw / uPixel) / 6.59, 0.0, 1.0);
    if (uStyle == 0) {
        vec3 hole = mix(vec3(0.62, 0.36, 0.08), vec3(0.20, 0.09, 0.01), size);
        return kept ? vec3(0.97, 0.80, 0.26) : hole;
    }
    if (uStyle == 1) {
        vec3 hole = row < 0 ? uBg * 1.5 : uPalette[hl % 8] * 0.55;
        return kept ? vec3(0.93, 0.90, 0.82) : hole;
    }
    return kept ? vec3(0.85, 0.85, 0.88) : uBg * 0.45;
}

void main() {
    vec2 c = gl_FragCoord.xy + uJitter - 0.5 * uRes;
    if (uOutMode == 1) {
        fragColor = vec4(float(removalRow(vec4(uMap * (c * uPixel), 0.0, 0.0), uPixel / 3.0)));
        return;
    }
    vec3 acc = vec3(0.0);
    for (int j = 0; j < uSS; j++)
        for (int i = 0; i < uSS; i++) {
            vec2 o = (vec2(float(i), float(j)) + 0.5) / float(uSS) - 0.5;
            vec2 q = uMap * ((c + o) * uPixel);
            acc += shade(removalRow(vec4(q, 0.0, 0.0), uCut * uPixel), q);
        }
    fragColor = vec4(acc / float(uSS * uSS), 1.0);
}
