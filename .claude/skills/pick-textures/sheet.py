#!/usr/bin/env python3
"""Look through a game's textures and export a chosen few as pictures an image editor can take.

  sheet.py GAME [--source replacements|dumps] sizes [--top N]
  sheet.py GAME [--source ...] sheet [filters] [--page P]    a numbered contact sheet (PNG) of the matching textures
  sheet.py GAME [--source ...] pick NUMBERS --to DIR         export textures from the last list, e.g. 3 7 12-20

GAME is a serial (SLUS-21727) or part of a title (naruto). The source is the upscaler's replacements (default: the
.dds files directly under replacements/, not the hand-made ones in replacements/custom/) or the original dumps.
Filters: --size WxH (repeatable), --min-side N, --max-side N, --aspect W:H (within 5%), --opaque (slower: decodes
every picture). Sizes are the source's own (replacements are larger than their dumps).
Numbers are positions in the whole filtered list, the same on every page. The last list is remembered per game in
~/.cache/pcsx2-upscaler/pick/.

Export (pick): <name>.png, named like the dump so import_custom.py finds it. PS2 alpha (128 = opaque) is stretched to
the full range, so nothing looks half see-through; pictures with real transparency are flattened onto black (what
import_custom.py reads back best), the others are saved without alpha.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from pcsx2_upscale import DEFAULT_TEXTURES, load_game_titles  # noqa: E402

CACHE = Path.home() / ".cache" / "pcsx2-upscaler" / "pick"
SHEET_DIR = Path("/tmp/pcsx2-pick")
PS2_OPAQUE = 128          # alpha value the PS2 uses for fully opaque
TRANSPARENT_BELOW = 250   # after stretching: a picture with alpha lower than this somewhere has real transparency


def find_game(query: str) -> tuple[str, Path]:
    titles = load_game_titles(DEFAULT_TEXTURES)
    games = [p.name for p in DEFAULT_TEXTURES.iterdir() if (p / "dumps").is_dir()]
    hits = [g for g in games if g.lower() == query.lower()] or \
           [g for g in games if query.lower() in g.lower() or query.lower() in titles.get(g, "").lower()]
    if len(hits) != 1:
        sys.exit(f"{'No' if not hits else 'Several'} games match {query!r}: "
                 + ", ".join(f"{g} ({titles.get(g, '?')})" for g in (hits or games)))
    return hits[0], DEFAULT_TEXTURES / hits[0]


def source_files(game_dir: Path, source: str) -> list[Path]:
    folder, ext = (game_dir / "replacements", ".dds") if source == "replacements" else (game_dir / "dumps", ".png")
    if not folder.is_dir():
        sys.exit(f"No {folder}")
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ext)


def read_size(p: Path) -> tuple[int, int]:
    with Image.open(p) as im:
        return im.size


def load(p: Path) -> Image.Image:
    """The texture as RGBA with alpha stretched from the PS2's range (opaque = 128) to 0-255."""
    im = Image.open(p).convert("RGBA")
    a = im.getchannel("A")
    if a.getextrema()[1] <= PS2_OPAQUE + 4:
        im.putalpha(a.point([min(255, v * 255 // PS2_OPAQUE) for v in range(256)]))
    return im


def has_transparency(im: Image.Image) -> bool:
    return im.getchannel("A").getextrema()[0] < TRANSPARENT_BELOW


def export(p: Path, to: Path) -> bool:
    """Writes <stem>.png; returns whether it was flattened onto black (real transparency)."""
    im = load(p)
    flat = has_transparency(im)
    bg = Image.new("RGBA", im.size, (0, 0, 0, 255)) if flat else None
    (Image.alpha_composite(bg, im) if flat else im).convert("RGB").save(to / f"{p.stem}.png")
    return flat


def cmd_sizes(files: list[Path], args) -> None:
    counts = Counter(read_size(p) for p in files)
    print(f"{len(files)} textures, {len(counts)} different sizes")
    for (w, h), n in counts.most_common(args.top):
        print(f"{w}x{h}: {n}")


def filtered(files: list[Path], args) -> list[Path]:
    sizes = {tuple(map(int, s.lower().split("x"))) for s in args.size}
    aspect = None
    if args.aspect:
        a, b = map(float, args.aspect.split(":"))
        aspect = a / b
    out = []
    for p in files:
        w, h = read_size(p)
        if sizes and (w, h) not in sizes:
            continue
        if args.min_side and min(w, h) < args.min_side or args.max_side and max(w, h) > args.max_side:
            continue
        if aspect and abs(w / h / aspect - 1) > 0.05:
            continue
        if args.opaque and has_transparency(load(p)):
            continue
        out.append(p)
    return out


def cmd_sheet(game: str, files: list[Path], args) -> None:
    items = filtered(files, args)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / f"{game}-{args.source}.json").write_text(json.dumps([str(p) for p in items]))
    per_page = args.cols * args.rows
    pages = max(1, -(-len(items) // per_page))
    print(f"{len(items)} textures match, {pages} pages of {per_page}")
    if not items:
        return
    page = min(max(args.page, 1), pages)
    start = (page - 1) * per_page
    cell, pad = args.cell, 14
    sheet = Image.new("RGB", (args.cols * cell, args.rows * (cell + pad)), (40, 40, 40))
    draw = ImageDraw.Draw(sheet)
    for k, p in enumerate(items[start:start + per_page]):
        x, y = (k % args.cols) * cell, (k // args.cols) * (cell + pad)
        im = load(p)
        w, h = im.size
        im.thumbnail((cell - 4, cell - 4))
        bg = Image.new("RGBA", im.size, (90, 90, 90, 255))  # transparent areas show as grey
        sheet.paste(Image.alpha_composite(bg, im).convert("RGB"), (x + 2, y + pad))
        draw.text((x + 3, y + 1), f"{start + k + 1}  {w}x{h}", fill=(255, 255, 0))
    SHEET_DIR.mkdir(exist_ok=True)
    out = SHEET_DIR / f"{game}-{args.source}-p{page}.png"
    sheet.save(out)
    print(f"page {page}/{pages}: {out}   (numbers {start + 1}-{min(start + per_page, len(items))})")


def parse_numbers(tokens: list[str], total: int) -> list[int]:
    nums: list[int] = []
    for t in tokens:
        for part in t.split(","):
            if m := re.fullmatch(r"(\d+)-(\d+)", part):
                nums += range(int(m[1]), int(m[2]) + 1)
            elif part.isdigit():
                nums.append(int(part))
            elif part:
                sys.exit(f"Not a number or range: {part!r}")
    bad = [n for n in nums if not 1 <= n <= total]
    if bad:
        sys.exit(f"Out of range (the list has {total}): {bad[:5]}")
    return sorted(set(nums))


def cmd_pick(game: str, args) -> None:
    try:
        items = [Path(p) for p in json.loads((CACHE / f"{game}-{args.source}.json").read_text())]
    except OSError:
        sys.exit("No list yet for this source: run the sheet command first")
    chosen = parse_numbers(args.numbers, len(items))
    args.to.mkdir(parents=True, exist_ok=True)
    flat = sum(export(items[n - 1], args.to) for n in chosen)
    print(f"exported {len(chosen)} pictures to {args.to} ({flat} with transparency, flattened onto black)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game")
    ap.add_argument("--source", choices=["replacements", "dumps"], default="replacements")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sizes")
    s.add_argument("--top", type=int, default=40)
    f = sub.add_parser("sheet")
    f.add_argument("--size", action="append", default=[])
    f.add_argument("--min-side", type=int)
    f.add_argument("--max-side", type=int)
    f.add_argument("--aspect")
    f.add_argument("--opaque", action="store_true")
    f.add_argument("--page", type=int, default=1)
    f.add_argument("--cols", type=int, default=10)
    f.add_argument("--rows", type=int, default=6)
    f.add_argument("--cell", type=int, default=140)
    k = sub.add_parser("pick")
    k.add_argument("numbers", nargs="+")
    k.add_argument("--to", type=Path, required=True)
    args = ap.parse_args()

    game, game_dir = find_game(args.game)
    if args.cmd == "pick":
        cmd_pick(game, args)
    elif args.cmd == "sizes":
        cmd_sizes(source_files(game_dir, args.source), args)
    else:
        cmd_sheet(game, source_files(game_dir, args.source), args)


if __name__ == "__main__":
    main()
