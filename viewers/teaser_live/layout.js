// The token boxes of a glimpse with several fixations, at zoom 1, after the avit package
// (avit/tokensets.py: tiling(), separate(), the pattern). A box is [x0, y0, side] in frame pixels.
// check_layout.py compares this file with that code, box for box.
//
//   tile64    one set of squares that do not overlap. The frame is covered by 128 px squares from its top-left corner; a
//             square is split into four while it reaches into the zone where a fixation asks for a smaller side: a 128 px
//             square within 384 px of a fixation, a 64 px square within 64 px, a 32 px square within 32 px (distances
//             along x and along y, to the square's part inside the frame). So a pixel gets 16 px boxes within 32 px of a
//             fixation, 32 px within 64 px, 64 px within 384 px, 128 px further out
//   tile128   the same, a 128 px square being split only within 192 px of a fixation
//   separate  every fixation's own pattern, overlapping: around the fixation, 4 x 4 boxes of 16 px, then rings of 32, 64, 96
//             and 128 px boxes out to 64, 192, 384 and 640 px (172 boxes); the boxes that overlap the frame are kept
// A fixation (x, y) is floored to whole pixels, as the package does.

export const SIDES = [16, 32, 64, 96, 128];
const GRIDS = [4, 4, 6, 8, 10];                      // boxes a side of each level's grid
const HALF = [32, 64, 192, 384, 640];                // half-side of the square each level's grid covers

export function tiling(fix, S, ring = 64) {
  const reach = { 128: ring === 64 ? 384 : 192, 64: 64, 32: 32 }, f = fix.map(([x, y]) => [Math.floor(x), Math.floor(y)]), out = [];
  const visit = (x, y, s) => {
    if (x >= S || y >= S) return;                    // a quarter that lies outside the frame
    if (s > 16) {
      const x1 = Math.min(x + s, S), y1 = Math.min(y + s, S), r = reach[s];
      if (f.some(([fx, fy]) => x < fx + r && x1 > fx - r && y < fy + r && y1 > fy - r)) {
        const h = s / 2; visit(x, y, h); visit(x + h, y, h); visit(x, y + h, h); visit(x + h, y + h, h); return;
      }
    }
    out.push([x, y, s]);
  };
  for (let y = 0; y < S; y += 128) for (let x = 0; x < S; x += 128) visit(x, y, 128);
  return out;
}

export function pattern(fx, fy, S) {                 // one fixation's pattern: the boxes that overlap the frame
  const out = []; fx = Math.floor(fx); fy = Math.floor(fy);
  for (let l = 0; l < 5; l++) {
    const s = SIDES[l], G = GRIDS[l], o = -(G * s) / 2, inner = l ? HALF[l - 1] : 0;
    for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
      const dx = o + i * s, dy = o + j * s;
      if (l && dx >= -inner && dx + s <= inner && dy >= -inner && dy + s <= inner) continue;      // the finer levels' square
      const x0 = fx + dx, y0 = fy + dy;
      if (x0 < S && x0 + s > 0 && y0 < S && y0 + s > 0) out.push([x0, y0, s]);
    }
  }
  return out;
}

export function layout(kind, fix, S) {
  if (!fix.length) return [];
  if (kind === "tile64" || kind === "tile128") return tiling(fix, S, kind === "tile64" ? 64 : 128);
  if (kind === "separate") return fix.flatMap(([x, y]) => pattern(x, y, S));
  throw new Error("unknown layout " + kind);
}
