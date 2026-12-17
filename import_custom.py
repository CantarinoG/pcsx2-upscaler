"""Turn hand-made textures (often JPEGs from an image editor) into BC7 .dds replacements.

Each picture is named after the dump it replaces (<hash>.jpeg, .png, ...). Its game is the folder under PCSX2's
textures folder whose dumps/ holds that name. The picture is compared with the dump and fixed:

- Brightness: editors that flatten the PS2's alpha (128 = opaque) onto black save the picture darker, usually
  at half brightness. Pictures without alpha get a per-channel tone curve that maps them back to the dump's tones.
  The curve never lifts dark tones above the picture's overall (midtone) gain, so blacks the artist drew deeper
  than the dump stay black.
- Opacity: textures that are opaque in the game get PS2 alpha 128 throughout. Pictures with their own alpha keep
  it, capped at 128 (an alpha channel that is fully opaque everywhere counts as none). Cut-outs saved without alpha, on black, get the dump's alpha scaled up, plus a soft key on
  near-black so edges drawn past the dump's outline still show.

They're saved to <textures>/<GAME>/replacements/custom/<hash>.dds. pcsx2_upscale.py treats subfolders like
texture packs: it never overwrites, redoes or deletes them (only skip.txt does). An earlier replacement it made
for the same texture (replacements/<hash>.dds) is deleted, so PCSX2 doesn't find two.

Usage: import_custom.py PICTURES_DIR [--textures DIR] [--preview DIR]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from dds import save_dds

DEFAULT_TEXTURES = Path.home() / ".config" / "PCSX2" / "textures"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tga", ".webp", ".tif", ".tiff"}
CUSTOM_DIR = "custom"     # under replacements/
OPAQUE = 124              # dump alpha from this is opaque (PS2: 128)
TONE_BIN = 8              # width of the tone bins the curve is fitted on
TONE_MIN_PIXELS = 100     # bins with fewer dump pixels are ignored
MIDTONE = 32              # bins from this tone set the picture's overall gain
SOLID_ALPHA = 250         # a picture whose alpha is all at least this has no transparency of its own
KEY_LOW, KEY_HIGH = 5, 20 # near-black key for cut-outs, on the picture as saved: clear up to LOW, opaque from HIGH


def isotonic(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted pool-adjacent-violators: the closest non-decreasing curve, so one outlier bin can't lift the rest."""
    blocks = []  # [weighted sum, weight, count]
    for v, wt in zip(y, w):
        blocks.append([v * wt, wt, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s, t, n = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += t
            blocks[-1][2] += n
    return np.concatenate([[s / t] * n for s, t, n in blocks])


def tone_curve(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A 256-entry LUT mapping picture tones `x` onto dump tones `y` (matching pixels of one channel)."""
    cx, cy, w = [0.0], [0.0], [1e9]  # black stays black
    for lo in range(0, 256, TONE_BIN):
        sel = (x >= lo) & (x < lo + TONE_BIN)
        if sel.sum() >= TONE_MIN_PIXELS:
            cx.append(float(np.median(x[sel])))
            cy.append(float(np.median(y[sel])))
            w.append(float(sel.sum()))
    if len(cx) == 1:  # too few pixels to tell: leave the tones alone
        return np.arange(256, dtype=np.uint8)
    cx, cy, w = np.array(cx), np.array(cy), np.array(w)
    mid = cx >= MIDTONE
    if mid.any():  # weighted median gain over the midtones caps the curve
        r = cy[mid] / cx[mid]
        order = np.argsort(r)
        gain = r[order][np.searchsorted(np.cumsum(w[mid][order]), w[mid].sum() / 2)]
        cy = np.minimum(cy, gain * cx)
    cy = isotonic(cy, w)
    if cx[-1] < 255:  # beyond the last bin: same slope, capped at 255
        cy = np.append(cy, min(255.0, cy[-1] + cy[-1] / max(cx[-1], 1.0) * (255 - cx[-1])))
        cx = np.append(cx, 255.0)
    return np.clip(np.rint(np.interp(np.arange(256), cx, cy)), 0, 255).astype(np.uint8)


def fix(picture: Image.Image, dump: Image.Image) -> Image.Image:
    """The picture with brightness and PS2 alpha fixed against its dump (see the module docstring)."""
    dump = dump.convert("RGBA")
    has_alpha = picture.mode in ("RGBA", "LA", "PA") or (picture.mode == "P" and "transparency" in picture.info)
    if has_alpha and np.asarray(picture.convert("RGBA"))[..., 3].min() >= SOLID_ALPHA:
        has_alpha = False  # an alpha channel with nothing transparent in it, as image apps often save: ignore it
    orig = np.asarray(picture.convert("RGB"))
    rgb = orig
    da = np.asarray(dump)[..., 3]
    if not has_alpha:
        small = np.asarray(picture.convert("RGB").resize(dump.size, Image.Resampling.BOX)).astype(np.float32)
        ref = np.asarray(dump)[..., :3].astype(np.float32)
        # away from the outline, where redrawn art and the dump disagree
        inside = np.asarray(dump.getchannel("A").filter(ImageFilter.MinFilter(5))) >= OPAQUE
        if inside.any():
            rgb = np.dstack([tone_curve(small[..., c][inside], ref[..., c][inside])[orig[..., c]] for c in range(3)])
    if da.min() >= OPAQUE:
        a = np.full(rgb.shape[:2], 128, np.uint8)
    elif has_alpha:
        a = np.minimum(np.asarray(picture.convert("RGBA"))[..., 3], 128).astype(np.uint8)
    else:
        up = np.asarray(Image.fromarray(da.astype(np.float32), "F").resize(picture.size, Image.Resampling.BICUBIC))
        key = np.clip((orig.max(-1).astype(np.float32) - KEY_LOW) / (KEY_HIGH - KEY_LOW), 0, 1) * 128
        a = np.clip(np.rint(np.maximum(up, key)), 0, 128).astype(np.uint8)
    return Image.fromarray(np.dstack([rgb, a]), "RGBA")


def find_dump(textures: Path, name: str) -> Path | None:
    for d in sorted(textures.glob(f"*/dumps/{name}.*")):
        if d.suffix.lower() in IMAGE_EXTS:
            return d
    return None


def main():
    ap = argparse.ArgumentParser(description="Turn hand-made textures into BC7 .dds replacements.")
    ap.add_argument("pictures", type=Path, help="folder of pictures named <hash>.<ext> after the dumps they replace")
    ap.add_argument("--textures", type=Path, default=DEFAULT_TEXTURES, help="PCSX2's textures folder")
    ap.add_argument("--preview", type=Path, help="also save the fixed pictures here as .png")
    args = ap.parse_args()
    textures = args.textures.expanduser()
    pictures = sorted(p for p in args.pictures.expanduser().iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not pictures:
        sys.exit(f"No pictures in {args.pictures}")
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=True)
    missing = 0
    for p in pictures:
        dump = find_dump(textures, p.stem)
        if dump is None:
            print(f"{p.name}: no dump with this name in {textures}, skipped")
            missing += 1
            continue
        repl = dump.parent.parent / "replacements"
        with Image.open(p) as pic, Image.open(dump) as d:
            img = fix(pic, d)
        if args.preview:
            img.save(args.preview / f"{p.stem}.png")
        (repl / CUSTOM_DIR).mkdir(parents=True, exist_ok=True)
        save_dds(img, repl / CUSTOM_DIR / f"{p.stem}.dds")
        old = repl / f"{p.stem}.dds"
        note = ""
        if old.is_file():
            old.unlink()
            note = ", replaced the upscaled one"
        print(f"{p.name} -> {dump.parent.parent.name}/replacements/{CUSTOM_DIR}/{p.stem}.dds {img.size}{note}")
    if missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
