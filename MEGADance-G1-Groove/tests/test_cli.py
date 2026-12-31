"""Presets and explicit choices travel through the same command-line path."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from g1_motion.__main__ import arguments, export, options
from g1_motion.bridge import ROOT
from g1_motion.groove import V5, Settings


class TestOptions(unittest.TestCase):
    def parse(self, *flags):
        return arguments(["source.wav", "result", *flags])

    def test_one_default_policy(self):
        args = self.parse()
        self.assertFalse(hasattr(args, "mode"))
        self.assertEqual(options(args), Settings())
        self.assertEqual(args.suite, "full")
        self.assertEqual(args.adapt, ROOT / "simulation")

    def test_manual_controls(self):
        args = self.parse(
            "--turning",
            "limit",
            "--jumping",
            "reduce",
            "--high-kick",
            "preserve",
            "--deep-squat",
            "reduce",
        )
        self.assertEqual(options(args), Settings("limit", "reduce", "preserve", "reduce"))
        self.assertEqual(options(self.parse("--turning", "limit")), Settings(turning="limit"))

    def test_modes_are_independent_of_turn_and_jump_controls(self):
        for level in ("off", "natural", "bold"):
            args = self.parse("--expression", level, "--turning", "limit")
            self.assertEqual(options(args), Settings(turning="limit", expression=level))
        self.assertEqual(options(self.parse()).expression, "natural")
        self.assertEqual(V5().expression, "off")

    def test_no_mixing_existing_screen_and_new_bvh(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            (output / "result.json").write_text("{}")
            with self.assertRaises(FileExistsError):
                export(None, None, None, output, self.parse("--bvh-only"))

    def test_geometry_only(self):
        args = self.parse("--bvh-only")
        self.assertTrue(args.no_render)
        self.assertEqual(args.suite, "off")
