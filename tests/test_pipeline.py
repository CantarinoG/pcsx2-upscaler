import contextlib
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from support import cutout, dds_levels, surface

import material
import pcsx2_upscale as u


class Gain(unittest.TestCase):
    def test_identical_colour_is_no_gain_whatever_the_alpha(self):
        p = np.random.default_rng(3).integers(0, 40, (64, 64), np.uint8)
        views = []
        for side in (128, 512):
            a = np.full((side, side, 4), (180, 150, 60, 0), np.uint8)
            a[..., 3] = np.asarray(Image.fromarray(p).resize((side, side), 0))
            views.append(Image.fromarray(a))
        self.assertLess(u.second_pass_gain(*views, 12), 1)

    def test_visible_change_is_a_gain(self):
        self.assertGreater(u.second_pass_gain(Image.new("RGB", (128, 128), (90, 90, 90)), surface(512, 512), 16), 3)


class Run(unittest.TestCase):
    """main() on generated dumps, with stand-ins for the models."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.game = root / "textures" / "TEST-00000"
        (self.game / "dumps").mkdir(parents=True)
        (root / "models").mkdir()
        for name in ("text", "other", "material", "cutout"):
            (root / "models" / f"{name}.onnx").touch()
        self.add("aaaa-1111-00000013", surface(64, 64))         # a surface
        self.add("aaaa-2222-00000013", surface(64, 64, seed=2))  # its palette variant
        self.add("bbbb-1111-00000013", surface(48, 48))         # not a surface
        self.add("cccc-1111-00000013", surface(40, 40))         # text

    def add(self, name, im):
        im.save(self.game / "dumps" / f"{name}.png")

    def size(self, name):
        return u.dds_size(self.game / "replacements" / f"{name}.dds")

    def run_main(self, classifier_error=None, cutout_error=None, args=()):
        classified = self.classified = []
        read = self.read = []

        class Detector:
            def __init__(self, use_cuda):
                pass

            def has_text(self, im):
                read.append(im.width)
                return im.width == 40

        class Upscaler:
            provider = "test"

            def __init__(self, path):
                pass

            def upscale_image(self, im):
                big = im.resize((im.width * 4, im.height * 4), Image.Resampling.BICUBIC)
                noise = np.random.default_rng(im.width).integers(-25, 25, (big.height, big.width, 1))
                return Image.fromarray(np.clip(np.asarray(big, np.int16) + noise, 0, 255).astype(np.uint8))

        class Classifier:
            def __init__(self, path):
                if classifier_error:
                    raise classifier_error

            def family(self, im):
                classified.append(im.width)
                return "asphalt" if im.width == 64 else None

        class Cutouts:
            def __init__(self, path):
                if cutout_error:
                    raise cutout_error

            def family(self, im):
                classified.append(im.width)
                return "stone" if im.width == 96 else None

        models = self.root / "models"
        patches = dict(TEXT_MODEL=models / "text.onnx", OTHER_MODEL=models / "other.onnx",
                       MATERIAL_MODEL=models / "material.onnx", CUTOUT_MODEL=models / "cutout.onnx",
                       USAGE_CACHE=self.root / "cache",
                       PLUGINS_DIR=self.root / "plugins", TextDetector=Detector, Upscaler=Upscaler,
                       init_onnxruntime=lambda: None, load_game_titles=lambda textures: {},
                       ProcessPoolExecutor=lambda n, mp_context: ThreadPoolExecutor(2), choose=lambda *a: 0)
        out = io.StringIO()
        with mock.patch.multiple(u, **patches), mock.patch.object(material, "MaterialClassifier", Classifier), \
                mock.patch.object(material, "CutoutClassifier", Cutouts), \
                mock.patch.object(material.MaterialDetail, "apply", autospec=True,
                                  side_effect=material.MaterialDetail.apply) as apply, \
                mock.patch("sys.argv", ["pcsx2_upscale.py", *args, str(self.game.parent)]), contextlib.redirect_stdout(out):
            u.main()
        self.calls = apply.call_args_list
        return out.getvalue()

    def test_only_surfaces_get_detail(self):
        out = self.run_main()
        self.assertIn("4 written, 0 failed", out)
        self.assertEqual(out.count("(+asphalt)"), 2)
        self.assertNotIn(40, self.classified, "textures with text must not be classified")
        self.assertEqual(self.size("aaaa-1111-00000013"), (512, 512))
        self.assertEqual(self.size("bbbb-1111-00000013"), (192, 192))
        self.assertEqual(self.size("cccc-1111-00000013"), (160, 160))
        for path in (self.game / "replacements").iterdir():
            dds_levels(path.read_bytes())

    def test_palette_variants_pass_the_same_key(self):
        self.run_main()
        self.assertEqual([c.args[-1] for c in self.calls], ["aaaa", "aaaa"])

    def test_second_run_changes_nothing(self):
        self.run_main()
        before = {p.name: p.read_bytes() for p in (self.game / "replacements").iterdir()}
        self.run_main()
        self.assertEqual(before, {p.name: p.read_bytes() for p in (self.game / "replacements").iterdir()})

    def test_without_a_classifier_everything_is_plain_4x(self):
        (self.root / "models" / "material.onnx").unlink()
        (self.root / "models" / "cutout.onnx").unlink()
        self.assertNotIn("(+", self.run_main())
        self.assertEqual(self.size("aaaa-1111-00000013"), (256, 256))

    def test_broken_classifier_stops_with_a_message(self):
        with self.assertRaises(SystemExit) as stop:
            self.run_main(classifier_error=ValueError("bad model"))
        self.assertIn("Material detail can't start", str(stop.exception))

    def test_cutout_gets_detail_only_inside(self):
        self.add("dddd-1111-00000013", cutout(96, 96))
        out = self.run_main()
        self.assertIn("5 written, 0 failed", out)
        self.assertEqual(out.count("(+stone)"), 1)
        self.assertEqual(self.size("dddd-1111-00000013"), (768, 768))
        masks = {c.args[-1]: c.kwargs["mask"] for c in self.calls}
        self.assertIsNone(masks["aaaa"])
        self.assertEqual((int(masks["dddd"][:, :64].min()), int(masks["dddd"][:, 64:].max())), (1, 0))

    def test_cutout_with_text_is_not_classified(self):
        self.add("eeee-1111-00000013", cutout(40, 40))
        self.run_main()
        self.assertNotIn(40, self.classified)

    def test_each_classifier_works_without_the_other(self):
        self.add("dddd-1111-00000013", cutout(96, 96))
        (self.root / "models" / "material.onnx").unlink()
        out = self.run_main()
        self.assertEqual((out.count("(+stone)"), out.count("(+asphalt)")), (1, 0))

    def test_without_a_cutout_classifier_cutouts_stay_plain(self):
        self.add("dddd-1111-00000013", cutout(96, 96))
        (self.root / "models" / "cutout.onnx").unlink()
        out = self.run_main()
        self.assertEqual((out.count("(+stone)"), out.count("(+asphalt)")), (0, 2))
        self.assertEqual(self.size("dddd-1111-00000013"), (384, 384))

    def test_broken_cutout_classifier_names_its_file(self):
        with self.assertRaises(SystemExit) as stop:
            self.run_main(cutout_error=ValueError("bad model"))
        self.assertIn("cutout.onnx", str(stop.exception))

    def test_surface_goes_to_16x_and_back(self):
        name = "aaaa-1111-00000013"
        self.run_main()
        usage = self.game / "usage.json"
        usage.write_text(json.dumps({"textures": {name: {"max_mag": 12.0}}}))
        self.assertIn("(+asphalt)", self.run_main())
        self.assertEqual(self.size(name), (1024, 1024))
        usage.write_text(json.dumps({"textures": {name: {"max_mag": 1.0}}}))
        self.assertIn("(+asphalt)", self.run_main())
        self.assertEqual(self.size(name), (512, 512))

    def detail_txt(self, text):
        (self.game / "detail.txt").write_text(text)

    def details(self, out):
        """texture -> the material its line in the run's output names, or None."""
        found = {}
        for line in out.splitlines():
            m = u.re.search(r"\] (\S+?)\.png .*?(?:\(\+(\w+)\))?$", line)
            if m and " ms" in line:
                found[m[1]] = m[2]
        return found

    def test_material_set_by_hand(self):
        self.detail_txt("# comment\nbbbb-1111-00000013 wood  # was not a surface\n"
                        "replacements/x/aaaa-1111-00000013.dds NONE\ncccc-1111-00000013.png cloth\n")
        found = self.details(self.run_main())
        self.assertEqual(found, {"aaaa-1111-00000013": None, "aaaa-2222-00000013": "asphalt",
                                 "bbbb-1111-00000013": "wood", "cccc-1111-00000013": "cloth"})
        self.assertEqual(self.classified.count(64), 1, "listed textures aren't classified")
        self.assertEqual(self.size("bbbb-1111-00000013"), (384, 384))

    def test_patterns_and_exact_names(self):
        self.detail_txt("aaaa-* none\n*-00000013 metal\naaaa-2222-00000013 grass\n")
        found = self.details(self.run_main())
        self.assertEqual(found, {"aaaa-1111-00000013": None, "aaaa-2222-00000013": "grass",
                                 "bbbb-1111-00000013": "metal", "cccc-1111-00000013": "metal"})
        self.assertEqual(self.classified, [], "every texture is listed")

    def test_works_without_classifiers(self):
        for name in ("material", "cutout"):
            (self.root / "models" / f"{name}.onnx").unlink()
        self.detail_txt("bbbb-1111-00000013 stone\n")
        self.assertEqual(self.details(self.run_main())["bbbb-1111-00000013"], "stone")

    def test_cutout_set_by_hand_keeps_its_holes(self):
        self.add("dddd-1111-00000013", cutout(96, 96))
        self.detail_txt("dddd-1111-00000013 wood\n")
        self.run_main()
        mask = next(c.kwargs["mask"] for c in self.calls if c.args[-1] == "dddd")
        self.assertEqual((int(mask[:, :64].min()), int(mask[:, 64:].max())), (1, 0))

    def test_unknown_material_stops_with_the_line(self):
        self.detail_txt("aaaa-1111-00000013 wood\nbbbb-1111-00000013 plastic\n")
        with self.assertRaises(SystemExit) as stop:
            self.run_main()
        self.assertIn("line 2", str(stop.exception))
        self.assertFalse((self.game / "replacements").exists())

    def test_changed_entries_are_redone_and_nothing_else(self):
        repl = self.game / "replacements"
        self.run_main()
        files = lambda: {p.name: p.read_bytes() for p in repl.iterdir()}
        first = files()
        self.detail_txt("aaaa-1111-00000013 wood\n")
        self.assertEqual(self.details(self.run_main()), {"aaaa-1111-00000013": "wood"})
        second = files()
        self.assertNotEqual(second["aaaa-1111-00000013.dds"], first["aaaa-1111-00000013.dds"])
        self.assertEqual({k: v for k, v in second.items() if k != "aaaa-1111-00000013.dds"},
                         {k: v for k, v in first.items() if k != "aaaa-1111-00000013.dds"})
        self.assertEqual(self.details(self.run_main()), {}, "an unchanged list redoes nothing")
        self.detail_txt("aaaa-1111-00000013 metal\n")
        self.assertEqual(self.details(self.run_main()), {"aaaa-1111-00000013": "metal"})
        (self.game / "detail.txt").unlink()
        self.assertEqual(self.details(self.run_main()), {"aaaa-1111-00000013": "asphalt"}, "back to automatic")
        self.assertEqual(files(), first)
        self.assertEqual(self.details(self.run_main()), {})

    def test_listing_a_texture_made_earlier_redoes_it(self):
        self.run_main()
        (self.root / "cache").joinpath("TEST-00000", "detail.json").unlink()  # made before detail.txt existed
        self.detail_txt("bbbb-1111-00000013 none\n")
        self.assertEqual(self.details(self.run_main()), {"bbbb-1111-00000013": None})

    def test_pack_files_are_never_redone(self):
        pack = self.game / "replacements" / "pack"
        pack.mkdir(parents=True)
        (pack / "aaaa-1111-00000013.dds").write_bytes(b"pack")
        self.detail_txt("aaaa-1111-00000013 wood\n")
        found = self.details(self.run_main())
        self.assertNotIn("aaaa-1111-00000013", found)
        self.assertEqual((pack / "aaaa-1111-00000013.dds").read_bytes(), b"pack")

    def test_skip_wins_over_detail(self):
        (self.game / "skip.txt").write_text("bbbb-1111-00000013\n")
        self.detail_txt("bbbb-1111-00000013 wood\n")
        self.assertNotIn("bbbb-1111-00000013", self.details(self.run_main()))

    def test_skipped_textures_are_left_unreplaced(self):
        (self.game / "skip.txt").write_text("bbbb-*\n")
        self.run_main()
        self.assertFalse((self.game / "replacements" / "bbbb-1111-00000013.dds").exists())

    def test_no_text_removes_own_text_replacements_and_keeps_packs(self):
        self.run_main()
        text = self.game / "replacements" / "cccc-1111-00000013.dds"
        self.assertTrue(text.is_file())
        pack = self.game / "replacements" / "pack"
        pack.mkdir()
        (pack / "cccc-1111-00000013.dds").write_bytes(b"pack")
        out = self.run_main(args=["--no-text"])
        self.assertIn("Removed 1 earlier replacements of textures with text", out)
        self.assertFalse(text.exists())
        self.assertEqual((pack / "cccc-1111-00000013.dds").read_bytes(), b"pack")
        self.assertTrue((self.game / "replacements" / "bbbb-1111-00000013.dds").is_file())
        detail = json.loads((self.root / "cache" / "TEST-00000" / "detail.json").read_text())
        self.assertNotIn("cccc-1111-00000013", detail)

    def test_no_text_never_upscales_text(self):
        out = self.run_main(args=["--no-text"])
        self.assertIn("1 textures with text are left unreplaced", out)
        self.assertFalse((self.game / "replacements" / "cccc-1111-00000013.dds").exists())
        self.assertEqual(self.size("bbbb-1111-00000013"), (192, 192))
        self.assertIn("0 to upscale", self.run_main(args=["--no-text"]))

    def test_text_is_looked_for_once_per_dump(self):
        self.run_main()
        self.assertEqual(sorted(self.read), [40, 48, 64, 64])
        self.run_main(args=["--no-text"])
        self.assertEqual(self.read, [])


if __name__ == "__main__":
    unittest.main()
