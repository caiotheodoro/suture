# Brand

Two page edges held together by thread. The left edge is the binder, the right edge is the issued policy. Each stitch is a field that has to read the same on both. Where it does not, the stitch does not hold.

## Palette

| Role | Light ground `#ffffff` | Dark ground `#0d1117` |
|---|---|---|
| Ink (pages) | `#111111` | `#fffff5` |
| Thread blue (stitches only) | `#0284c7` | `#0c96dc` |

Flat fills only. The blue has to sit on the page as well as on the ground, so each value clears 3:1 against both: `#0284c7` is 4.10:1 on white and 4.61:1 on ink, `#0c96dc` is 5.78:1 on the dark ground and 3.26:1 on paper.

## Mark

`docs/assets/mark-light.svg`, `mark-dark.svg`. Canvas `0 0 56 64`, no letters.

- Two pages: rectangles 21 wide and 64 tall, at x = 0 and x = 35. The seam between them is 14 wide.
- Stitches are pills 7 thick with fully round ends, starting 12 inside the left page.
- Two stitches hold: 38 long, centred on y = 13 and y = 32, ending 12 inside the right page.
- One stitch is sheared: a 17-long half from each page, the left one centred on y = 47, the right one on y = 55. They pass in the seam and do not meet.

In one colour, cut the stitches out of the pages and keep them filled across the seam.

## Hero

`docs/assets/hero-light.svg`, `hero-dark.svg`. Canvas `0 0 1200 400`. The same pages and stitches, drawn wider.

- Pages span x = 40 to 560 and x = 640 to 1160, full height. The seam is 80 wide.
- Seven rows, 50 apart, from y = 50. Each row has a line of text cut out of each page (10 thick) and a stitch 16 thick that reaches 72 into each page.
- Row four: the line on the right page is shorter and the stitch is sheared, as in the mark. A value changed.
- Row six: the right page has no line and the stitch is a single half from the left. A field is missing.

Two breaks because the generator injects at most two discrepancies per pair. The picture is an illustration, not a plot of a result.

## Regenerating

No build step. The four SVGs are static files; edit the paths to change them. There is no results figure because the repo tracks no machine-readable result file, only the tables in `README.md` and `docs/BENCHMARK.md`.

The two sample pages in the README are `docs/samples/ded_higher_*.png` cropped to their top 560 px (the rest of each page is blank).
