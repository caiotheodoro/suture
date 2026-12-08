# Brand

Two page edges held together by thread. The left edge is the binder, the right edge is the issued policy. Each stitch is a field that has to read the same on both. Where it does not, the stitch does not hold.

## Palette

| Role | Light ground `#ffffff` | Dark ground `#0d1117` |
|---|---|---|
| Loud: mark pages, hero text lines and field labels | `#111111` | `#fffff5` |
| Mass: hero pages | `#ecebe0` | `#212830` |
| Mid: hero stitches that hold | `#b9b8ab` | `#4d5662` |
| Muted: hero page titles | `#666660` | `#9a9a90` |
| Thread blue: mark stitches, the broken stitch in the hero | `#0284c7` | `#0c96dc` |

Flat fills and round-capped strokes only. No background rectangle. In the mark the blue sits on the page as well as on the ground, so each value clears 3:1 against both: `#0284c7` is 4.10:1 on white and 4.61:1 on ink, `#0c96dc` is 5.78:1 on the dark ground and 3.26:1 on paper.

## Mark

`docs/assets/mark-light.svg`, `mark-dark.svg`. Canvas `0 0 56 64`, no letters.

- Two pages: rectangles 21 wide and 64 tall, at x = 0 and x = 35. The seam between them is 14 wide.
- Stitches are pills 7 thick with fully round ends, starting 12 inside the left page.
- Two stitches hold: 38 long, centred on y = 13 and y = 32, ending 12 inside the right page.
- One stitch is sheared: a 17-long half from each page, the left one centred on y = 47, the right one on y = 55. They pass in the seam and do not meet.

In one colour, cut the stitches out of the pages and keep them filled across the seam.

## Hero

`docs/assets/hero-light.svg`, `hero-dark.svg`. Canvas `0 0 880 306`. Both files share every path; only the tones differ, and the dark strokes are 10% thinner. An illustration, not a plot of a result.

- Pages are mass rectangles 266 wide and 230 tall, at x = 146 and x = 468. The seam is 56 wide.
- Each page has a title and four rows, 38 apart. Labels are Satoshi Medium at 26, outlined to paths. Text left edges: x = 174 on the binder, x = 526 on the policy.
- Three rows are a loud line (4 thick), the same length on both pages, joined by a mid stitch (8 thick) that reaches 40 into each page.
- Row three is legible: `deductible 500` on the binder, `deductible 1000` on the policy, the `DEDUCTIBLE_HIGHER` discrepancy of the `ded_higher` sample pair. Its stitch is sheared as in the mark, and it is the only blue in the picture.

## Regenerating

No build step. The four SVGs are static files; edit the paths to change them. There is no results figure because the repo tracks no machine-readable result file, only the tables in `README.md` and `docs/BENCHMARK.md`.
The two sample pages in the README are `docs/samples/ded_higher_*.png` cropped to their top 560 px (the rest of each page is blank). The generator renders black on white only, so each `-dark.png` twin is the same pixels on a `#212830` mat with 24 px padding.
