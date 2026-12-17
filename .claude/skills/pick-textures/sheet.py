#!/usr/bin/env python3
"""Look through a game's texture dumps and copy a chosen few into a folder.

  sheet.py GAME sizes [--top N]                     dimensions of the dumps, most common first
  sheet.py GAME sheet [filters] [--page P]          a numbered contact sheet (PNG) of the matching dumps
  sheet.py GAME pick NUMBERS --to DIR               copy dumps from the last sheet's list, e.g. 3 7 12-20

GAME is a serial (SLUS-21727) or part of a title (naruto). Filters: --size WxH (repeatable), --min-side N,
--max-side N, --aspect W:H (within 5%), --opaque (no transparent pixels, slower: reads every picture).
Numbers are positions in the whole filtered list, the same on every page, so picks stay valid across pages.
The last list is remembered per game in ~/.cache/pcsx2-upscaler/pick/.
"""
import argparse
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from pcsx2_upscale import DEFAULT_TEXTURES, load_game_titles  # noqa: E402

CACHE = Path.home() / ".cache" / "pcsx2-upscaler" / "pick"
SHEET_DIR = Path("/tmp/pcsx2-pick")


def find_game(query: str) -> tuple[str, Path]:
    titles = load_game_titles(DEFAULT_TEXTURES)
    games = [p.name for p in DEFAULT_TEXTURES.iterdir() if (p / "dumps").is_dir()]
    hits = [g for g in games if g.lower() == query.lower()] or \
           [g for g in games if query.lower() in g.lower() or query.lower() in titles.get(g, "").lower()]
    if len(hits) != 1:
        sys.exit(f"{'No' if not hits else 'Several'} games match {query!r}: "
                 + ", ".join(f"{g} ({titles.get(g, '?')})" for g in (hits or games)))
    return hits[0], DEFAULT_TEXTURES / hits[0] / "dumps"


def dump_files(dumps: Path) -> list[Path]:
    return sorted(p for p in dumps.iterdir() if p.suffix.lower() == ".png")


def read_size(p: Path) -> tuple[int, int]:
    with Image.open(p) as im:
        return im.size


def has_alpha(p: Path) -> bool:
    with Image.open(p) as im:
        return im.mode in ("RGBA", "LA") and im.getchannel("A").getextrema()[0] < 250


def cmd_sizes(files: list[Path], args) -> None:
    counts = Counter(read_size(p) for p in files)
    print(f"{len(files)} dumps, {len(counts)} different sizes")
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
        if args.opaque and has_alpha(p):
            continue
        out.append(p)
    return out


def cmd_sheet(game: str, files: list[Path], args) -> None:
    items = filtered(files, args)
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / f"{game}.json").write_text(json.dumps([str(p) for p in items]))
    per_page = args.cols * args.rows
    pages = max(1, -(-len(items) // per_page))
    print(f"{len(items)} dumps match, {pages} pages of {per_page}")
    if not items:
        return
    page = min(max(args.page, 1), pages)
    start = (page - 1) * per_page
    cell, pad = args.cell, 14
    sheet = Image.new("RGB", (args.cols * cell, args.rows * (cell + pad)), (40, 40, 40))
    draw = ImageDraw.Draw(sheet)
    for k, p in enumerate(items[start:start + per_page]):
        x, y = (k % args.cols) * cell, (k // args.cols) * (cell + pad)
        with Image.open(p) as im:
            im = im.convert("RGBA")
            w, h = im.size
            im.thumbnail((cell - 4, cell - 4))
            bg = Image.new("RGBA", im.size, (90, 90, 90, 255))  # transparent areas show as grey
            sheet.paste(Image.alpha_composite(bg, im).convert("RGB"), (x + 2, y + pad))
        draw.text((x + 3, y + 1), f"{start + k + 1}  {w}x{h}", fill=(255, 255, 0))
    SHEET_DIR.mkdir(exist_ok=True)
    out = SHEET_DIR / f"{game}-p{page}.png"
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
        items = [Path(p) for p in json.loads((CACHE / f"{game}.json").read_text())]
    except OSError:
        sys.exit("No list yet: run the sheet command first")
    chosen = parse_numbers(args.numbers, len(items))
    args.to.mkdir(parents=True, exist_ok=True)
    for n in chosen:
        shutil.copy2(items[n - 1], args.to / items[n - 1].name)
    print(f"copied {len(chosen)} dumps to {args.to}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game")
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

    game, dumps = find_game(args.game)
    if args.cmd == "pick":
        cmd_pick(game, args)
    else:
        files = dump_files(dumps)
        (cmd_sizes if args.cmd == "sizes" else lambda fl, a: cmd_sheet(game, fl, a))(files, args)


if __name__ == "__main__":
    main()
