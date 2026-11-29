""".hack//Infection (NTSC-U)."""
import numpy as np
from PIL import Image

# HUD map: the game draws the dungeon map in pieces, each a 256x256 texture of this format holding a few thin brown
# lines (rooms and corridors) with red and blue marker pixels on a transparent background. Upscaled, the thin lines
# turn blobby. The format is shared with the game's atlases, menus and wall textures, so the pieces are told apart by
# content: on all 265 dumps of the format, the 109 map pieces had at most 2.7% of their pixels visible and those were
# mostly the map's brown; every other texture had at least 14.8% visible.
MAP_FORMAT = "-00002213"
MAP_MAX_VISIBLE = 0.08   # share of the texture that isn't fully transparent
MAP_MIN_BROWN = 0.5      # share of the visible pixels that are the map's brown
MAP_BROWN = (72, 54, 24)
MAP_BROWN_TOLERANCE = 24  # per channel


def is_map_piece(path) -> bool:
    a = np.asarray(Image.open(path).convert("RGBA")).astype(np.int16)
    visible = a[..., 3] > 0
    if not visible.any() or visible.mean() > MAP_MAX_VISIBLE:
        return False
    rgb = a[visible][:, :3]
    brown = (np.abs(rgb - MAP_BROWN) <= MAP_BROWN_TOLERANCE).all(1)
    return brown.mean() >= MAP_MIN_BROWN


def skip(path):
    if path.stem.endswith(MAP_FORMAT) and is_map_piece(path):
        return "HUD map"
    return None
