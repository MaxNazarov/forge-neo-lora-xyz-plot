import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lora_xyz_core as core

A = core.LoraInfo("a", "A", "A", 0.8)
B = core.LoraInfo("b", "B", "B", 1.0)
NONE = core.Axis("Nothing", [0])


class NumberTests(unittest.TestCase):
    def test_values(self):
        for text, want in [
            ("0.4, 0.7,1", [0.4, 0.7, 1]), ("0.2-1.0 (+0.2)", [0.2, 0.4, 0.6, 0.8, 1]), ("1-0 (-0.25)", [1, .75, .5, .25, 0]),
            ("0-1 [5]", [0, .25, .5, .75, 1]), ("-2-2 (+2)", [-2, 0, 2]), ("1-3", [1, 2, 3]), ("3-1", [3, 2, 1]), ("-1", [-1]), ("", [])]:
            self.assertEqual(core.parse_numbers(text), want, text)

    def test_integers(self):
        self.assertEqual(core.parse_numbers("20-30 (+5)", True), [20, 25, 30])
        self.assertEqual(core.parse_numbers("1-10 [4]", True), [1, 4, 7, 10])
        self.assertEqual(core.parse_numbers("4294967293, -1", True), [4294967293, -1])

    def test_errors(self):
        for text, integer in [("x", False), ("nan", False), ("1-2 (-1)", False), ("0-1 (+0)", False), ("0-1 [0]", False),
                              ("0-1 [999999999]", False), ("0-1 (+0.0000001)", False), ("1.5", True), ("1-2 (+0.5)", True)]:
            with self.assertRaises(ValueError, msg=text):
                core.parse_numbers(text, integer)

    def test_csv_and_permutations(self):
        self.assertEqual(core.split_csv('cat, "a, b", dog'), ["cat", "a, b", "dog"])
        self.assertEqual(len(core.permute("abc")), 6)
        with self.assertRaises(ValueError):
            core.permute("abcdefghijkl")


class PromptTests(unittest.TestCase):
    def test_strip(self):
        self.assertEqual(core.strip_lora_tags("cat, <lora:A:0.5>, dog, <lora:AB:1>", ["A"]), "cat, dog, <lora:AB:1>")

    def test_add(self):
        self.assertEqual(core.add_to_prompt("cat", "T", "Append"), "cat, T")
        self.assertEqual(core.add_to_prompt("cat", "T", "Prepend"), "T, cat")
        self.assertEqual(core.add_to_prompt("", "T", "Append"), "T")


class PlanTests(unittest.TestCase):
    def test_baseline_rendered_once_per_other_value(self):
        axes = [core.Axis("LoRA", [A, B]), core.Axis("LoRA strength", [None, .5, 1.]), core.Axis("CFG Scale", [5., 7.])]
        jobs, cells = core.plan_jobs(axes, [A, B])
        self.assertEqual((len(jobs), len(cells)), (10, 12))
        self.assertEqual(cells[0, 0, 0], cells[1, 0, 0])
        self.assertNotEqual(cells[0, 0, 0], cells[0, 0, 1])
        self.assertEqual(jobs[cells[1, 2, 0]].loras, ((B, 1.),))
        self.assertEqual(len(core.plan_jobs(axes, [A, B], reuse=False)[0]), 12)

    def test_weights(self):
        lora_only = [core.Axis("LoRA", [A, B]), NONE, NONE]
        self.assertEqual([j.loras[0][1] for j in core.plan_jobs(lora_only, [A, B])[0]], [.8, 1.])
        self.assertEqual([j.loras[0][1] for j in core.plan_jobs(lora_only, [A, B], 0.)[0]], [0., 0.])

    def test_no_lora_axis_applies_all_together(self):
        jobs, _ = core.plan_jobs([core.Axis("CFG Scale", [5., 7.]), NONE, NONE], [A, B])
        self.assertEqual(jobs[0].loras, ((A, .8), (B, 1.)))

    def test_slow_axis_changes_least(self):
        axes = [core.Axis("Checkpoint name", ["m", "n"], 2.), core.Axis("Steps", [1, 2]), NONE]
        self.assertEqual([j.index[0] for j in core.plan_jobs(axes, [])[0]], [0, 0, 1, 1])

    def test_seed_offsets_do_not_overlap(self):
        axes = [core.Axis("Steps", [1, 2, 3]), core.Axis("LoRA", [None, A]), NONE]
        jobs, _ = core.plan_jobs(axes, [A], vary=(True, True, False), seed_step=4)
        self.assertEqual(sorted(j.seed_offset for j in jobs), [0, 4, 8, 12, 16, 20])

    def test_checks(self):
        for labels, n in [(["LoRA", "LoRA", "Nothing"], 1), (["LoRA", "Nothing", "Nothing"], 0)]:
            with self.assertRaises(ValueError):
                core.check_axes(labels, n)
        with self.assertRaises(ValueError):
            core.check_size([core.Axis("Seed", [0] * 100)] * 3)
        self.assertEqual(core.baseline_axis(["LoRA", "LoRA strength", "x"]), "LoRA strength")
        self.assertEqual(core.baseline_axis(["LoRA", "x", "x"]), "LoRA")

    def test_split_rows(self):
        self.assertEqual([len(r) for r in core.split_rows(10, 0)], [4, 4, 2])
        self.assertEqual([len(r) for r in core.split_rows(3, 1)], [3])
        self.assertEqual([len(r) for r in core.split_rows(2, 8)], [1, 1])


if __name__ == "__main__":
    unittest.main()
