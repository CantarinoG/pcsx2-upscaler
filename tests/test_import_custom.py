import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from support import dds_levels

import import_custom


def figure(size=128, darken=1.0) -> tuple[Image.Image, Image.Image]:
    """A dump with a solid square in a clear surround, and a 2x picture of it on black, darkened by `darken`."""
    rng = np.random.default_rng(1)
    d = np.zeros((size, size, 4), np.uint8)
    q = size // 4
    d[q:-q, q:-q, :3] = rng.integers(40, 220, (size - 2 * q, size - 2 * q, 3))
    d[q:-q, q:-q, 3] = 128
    dump = Image.fromarray(d)
    rgb = np.asarray(dump.convert("RGB").resize((size * 2, size * 2), Image.Resampling.NEAREST)).astype(np.float32)
    return dump, Image.fromarray(np.rint(rgb * darken).astype(np.uint8))


class Fix(unittest.TestCase):
    def test_halved_cutout_gets_brightness_and_alpha_back(self):
        dump, pic = figure(darken=128 / 255)
        out = np.asarray(import_custom.fix(pic, dump)).astype(int)
        ref = np.asarray(dump.resize(pic.size, Image.Resampling.NEAREST)).astype(int)
        inner = ref[..., 3] == 128
        self.assertLessEqual(np.abs(out[..., :3][inner] - ref[..., :3][inner]).mean(), 3)
        self.assertEqual(out[..., 3][72:-72, 72:-72].min(), 128)
        self.assertEqual(out[..., 3][:8].max(), 0)

    def test_noise_in_black_background_stays_clear(self):
        dump, pic = figure(darken=128 / 255)
        p = np.array(pic)
        p[:20, :20] = np.random.default_rng(2).integers(0, 3, (20, 20, 3))
        self.assertEqual(np.asarray(import_custom.fix(Image.fromarray(p), dump))[:20, :20, 3].max(), 0)

    def test_deeper_blacks_stay_black(self):
        dump, pic = figure(darken=0.5)
        p = np.array(pic)
        p[120:136, 120:136] = 0  # drawn black where the dump is mid-grey
        out = np.asarray(import_custom.fix(Image.fromarray(p), dump))
        self.assertEqual(out[120:136, 120:136, :3].max(), 0)

    def test_too_small_to_fit_keeps_tones(self):
        dump, pic = figure(size=16, darken=0.5)
        out = np.asarray(import_custom.fix(pic, dump))
        shown = out[..., 3] == 128  # transparent pixels get the colour of the art next to them
        np.testing.assert_array_equal(out[..., :3][shown], np.asarray(pic)[shown])

    def test_opaque_texture_gets_ps2_opaque(self):
        dump = Image.new("RGBA", (32, 32), (100, 100, 100, 128))
        pic = Image.new("RGBA", (64, 64), (100, 100, 100, 255))
        self.assertTrue((np.asarray(import_custom.fix(pic, dump))[..., 3] == 128).all())

    def test_fully_opaque_alpha_counts_as_none(self):
        """Image apps often save RGBA with alpha 255 everywhere: that is no transparency, so fix it like a JPEG."""
        dump, pic = figure(darken=128 / 255)
        a = import_custom.fix(pic, dump)
        b = import_custom.fix(pic.convert("RGBA"), dump)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def test_picture_alpha_is_kept_and_capped(self):
        dump, _ = figure()
        a = np.zeros((256, 256, 4), np.uint8)
        a[..., 3] = np.linspace(0, 255, 256, dtype=np.uint8)
        out = np.asarray(import_custom.fix(Image.fromarray(a), dump))[..., 3]
        np.testing.assert_array_equal(out, np.minimum(a[..., 3], 128))


def on_backdrop(dump: Image.Image, pic: Image.Image, colour, noise=0) -> Image.Image:
    """`pic` with the area the dump leaves clear filled with `colour`, plus +-`noise`."""
    p = np.array(pic).astype(int)
    clear = np.asarray(dump.getchannel("A").resize(pic.size, Image.Resampling.NEAREST)) == 0
    jitter = np.random.default_rng(3).integers(-noise, noise + 1, p.shape) if noise else 0
    p[clear] = (np.array(colour) + jitter)[clear] if noise else colour
    return Image.fromarray(np.clip(p, 0, 255).astype(np.uint8))


class Backdrop(unittest.TestCase):
    def test_white_backdrop_is_clear(self):
        dump, pic = figure()
        out = np.asarray(import_custom.fix(on_backdrop(dump, pic, (255, 255, 255)), dump))
        self.assertEqual(out[:40, :, 3].max(), 0)
        self.assertEqual(out[80:-80, 80:-80, 3].min(), 128)

    def test_noisy_grey_backdrop_is_clear(self):
        dump, pic = figure()
        out = np.asarray(import_custom.fix(on_backdrop(dump, pic, (128, 128, 128), noise=8), dump))
        self.assertEqual(out[:40, :, 3].max(), 0)

    def test_no_backdrop_fringe(self):
        """Pixels showing the backdrop next to the art, clear or on the dump's soft edge, take the art's colour."""
        dump, pic = figure()
        p = np.array(pic)
        p[p.max(-1) > 0] = (40, 60, 80)  # one flat colour, so the edge has a single colour to match
        out = np.asarray(import_custom.fix(on_backdrop(dump, Image.fromarray(p), (255, 255, 255)), dump)).astype(int)
        ring = out[59:64, 70:-70]  # just outside the figure's top edge (it starts at 64)
        self.assertEqual(ring[:1, :, 3].max(), 0)
        art = out[70, 128, :3]  # the art's colour after the tone fix
        self.assertLessEqual(np.abs(ring[..., :3] - art).max(), 2)

    def test_outline_blended_with_backdrop_is_unmixed(self):
        """The outer pixel of a dark outline, half blended with white, becomes a half transparent outline pixel."""
        dump, pic = figure()
        p = np.array(on_backdrop(dump, pic, (255, 255, 255)))
        p[60:64, 64:192] = (20, 20, 20)     # outline drawn just past the dump's edge (which starts at row 64)
        p[59, 64:192] = (138, 138, 138)     # its anti-aliased outer pixel: half outline, half white
        out = np.asarray(import_custom.fix(Image.fromarray(p), dump)).astype(int)[59, 80:176]
        self.assertLessEqual(np.abs(out[:, 3] - 64).max(), 6)
        self.assertLessEqual(out[:, :3].max(), 40)  # outline colour, not grey


class Main(unittest.TestCase):
    def test_writes_to_custom_and_drops_upscaled(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            game, pics = d / "textures" / "SLUS-00000", d / "pics"
            (game / "dumps").mkdir(parents=True)
            (game / "replacements").mkdir()
            pics.mkdir()
            dump, pic = figure(darken=0.5)
            dump.save(game / "dumps" / "abc.png")
            pic.save(pics / "abc.jpeg", quality=95)
            (game / "replacements" / "abc.dds").write_bytes(b"old")
            with mock.patch("sys.argv", ["import_custom.py", str(pics), "--textures", str(d / "textures")]), \
                    contextlib.redirect_stdout(io.StringIO()):
                import_custom.main()
            self.assertFalse((game / "replacements" / "abc.dds").exists())
            levels = dds_levels((game / "replacements" / "custom" / "abc.dds").read_bytes())
            self.assertEqual(levels[0].shape, (256, 256, 4))


if __name__ == "__main__":
    unittest.main()
