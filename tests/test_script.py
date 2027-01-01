"""Runs the script against stand-ins for Forge and Gradio."""
import copy
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
NOTHING = ("Nothing", "", [])


class AxisOption:
    def __init__(self, label, type, apply, format_value=lambda p, o, x: f"{o.label}: {x}", confirm=None, cost=0.0, choices=None, prepare=None):
        self.__dict__.update(label=label, type=type, apply=apply, format_value=format_value, confirm=confirm, cost=cost, choices=choices, prepare=prepare)


def field(name):
    return lambda p, x, xs: setattr(p, name, x)


def replace(p, x, xs):
    if xs[0] not in p.prompt:
        raise RuntimeError("not found")
    p.prompt = p.prompt.replace(xs[0], x)


class P(types.SimpleNamespace):
    def close(self): pass
    def clear_prompt_cache(self): pass


class ScriptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        loras = Path(tmp.name)
        (loras / "sub").mkdir()
        for name in ("A", "B", "sub/C"):
            (loras / f"{name}.safetensors").write_bytes(b"")
        (loras / "A.json").write_text('{"activation text": "trig", "preferred weight": 0.8}')

        self.state = types.SimpleNamespace(interrupted=False, skipped=False, stopping_generation=False)
        self.calls, self.render_fails, self.interrupt_at = [], lambda p: False, None
        self.xyz = types.SimpleNamespace(AxisOption=AxisOption, str_permutations=lambda x: x, refresh_loading_params_for_xyz_grid=MagicMock(), axis_options=[
            AxisOption("Nothing", str, lambda *a: None), AxisOption("Seed", int, field("seed")), AxisOption("CFG Scale", float, field("cfg_scale")),
            AxisOption("Prompt S/R", str, replace), AxisOption("Sampler", str, field("sampler_name"), choices=lambda: ["Euler", "DPM"])])

        def process(p):
            self.calls.append(p)
            if self.render_fails(p):
                raise RuntimeError("boom")
            if len(self.calls) == self.interrupt_at:
                self.state.interrupted = True
            n = p.batch_size * p.n_iter
            p.all_prompts, p.all_seeds, p.all_subseeds = [p.prompt] * n, [p.seed + i for i in range(n)], [0] * n
            return types.SimpleNamespace(images=[Image.new("RGB", (90, 30), "white")] * n, infotexts=["i"] * n, info="i", all_prompts=p.all_prompts, all_seeds=p.all_seeds, seed=p.seed, index_of_first_image=0)

        def fix_seed(p):
            p.seed = 100 if p.seed == -1 else p.seed

        self.images = MagicMock()
        self.images.sanitize_filename_part.side_effect = lambda t, **k: t
        self.opts = types.SimpleNamespace(lora_preferred_name="Filename", img_max_size_mp=200, samples_save=True, save_incomplete_images=True, samples_format="png", grid_format="png", grid_save=True, grid_background_color="#fff")
        shared = types.SimpleNamespace(cmd_opts=types.SimpleNamespace(lora_dir=str(loras)), opts=self.opts, state=self.state, total_tqdm=MagicMock())
        base = type("Base", (), {"elem_id": lambda self, x: x})
        processing = types.SimpleNamespace(
            Processed=lambda p, imgs, seed=None, info="", **k: types.SimpleNamespace(images=imgs, seed=seed, info=info, **k),
            fix_seed=fix_seed, process_images=process, create_infotext=lambda p, *a: str(p.extra_generation_params))
        scripts = types.SimpleNamespace(Script=base, scripts_data=[types.SimpleNamespace(path="x/xyz_grid.py", module=self.xyz)])
        mods = {
            "gradio": MagicMock(), "modules.processing": processing, "modules.shared": shared, "modules.ui_components": MagicMock(),
            "modules": types.SimpleNamespace(devices=MagicMock(), errors=MagicMock(), extra_networks=MagicMock(), images=self.images, processing=processing, scripts=scripts, sd_models=MagicMock(), shared=shared)}
        patcher = patch.dict(sys.modules, mods)
        patcher.start()
        self.addCleanup(patcher.stop)
        spec = importlib.util.spec_from_file_location("lora_xyz_plot_test", ROOT / "scripts" / "lora_xyz_plot.py")
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        grid = patch.object(self.mod, "make_grids", side_effect=self.fake_grids)
        grid.start()
        self.addCleanup(grid.stop)
        self.script = self.mod.Script()
        self.script.xyz = self.xyz
        self.script.options = self.mod.build_axis_options(self.xyz, False)
        self.grids = []

    def fake_grids(self, axes, labels, image_at, row_count, margin):
        cells = {(x, y, z): image_at((x, y, z)) for x in range(len(axes[0].values)) for y in range(len(axes[1].values)) for z in range(len(axes[2].values))}
        self.grids.append((labels, cells))
        return "grid", ["sub"] * len(axes[2].values)

    def run_script(self, x=("LoRA", "", []), y=("LoRA strength", "0.5, 1", []), z=NOTHING, p=None, **kw):
        self.p = P(prompt="cat", hr_prompt="", seed=7, styles=[], width=90, height=30, steps=20, n_iter=1, batch_size=1, enable_hr=False, override_settings={},
                   extra_generation_params={}, do_not_save_samples=False, do_not_save_grid=False, outpath_samples="s", outpath_grids="g", disable_extra_networks=False)
        self.p.__dict__.update(p or {})
        args = dict(directories=["/"], selected_loras=["A", "B"], fixed_strength="", tag_position="Prepend", baseline=False, activation=True, row_count=0, margin_size=0, draw_legend=True,
                    include_images=True, include_sub_grids=False, name_files=True, keep_random=False, vary_x=False, vary_y=False, vary_z=False)
        args.update(kw)
        return self.script.run(self.p, *x, *y, *z, **args)

    def test_lora_by_strength_by_cfg(self):
        out = self.run_script(z=("CFG Scale", "5, 7", []), baseline=True)
        self.assertEqual(len(self.calls), 10)  # 2 x 2 x 2 + one baseline per CFG value
        self.assertEqual({(c.prompt, c.cfg_scale) for c in self.calls}, {(t, g) for g in (5., 7.) for t in (
            "cat", "<lora:A:0.5>, trig, cat", "<lora:A:1>, trig, cat", "<lora:B:0.5>, cat", "<lora:B:1>, cat")})
        self.assertEqual({c.seed for c in self.calls}, {7})
        self.assertEqual(len(self.grids[0][1]), 12)
        self.assertEqual(self.grids[0][0][1], ["No LoRA", "Strength 0.5", "Strength 1"])
        self.assertEqual((len(out.images), len(out.infotexts), len(out.all_seeds), out.index_of_first_image), (11, 11, 11, 1))
        self.assertIn("LoRA XYZ Z", out.info)
        self.assertEqual(self.p.override_settings, {})
        self.xyz.refresh_loading_params_for_xyz_grid.assert_called_once()

    def test_stacking(self):
        self.run_script(stacking="Singles + all together", baseline=True)
        self.assertEqual(len(self.calls), 7)  # 3 x 2 + one baseline
        self.assertEqual({c.prompt for c in self.calls}, {
            "cat", "<lora:A:0.5>, trig, cat", "<lora:A:1>, trig, cat", "<lora:B:0.5>, cat", "<lora:B:1>, cat",
            "<lora:A:0.5>, trig, <lora:B:0.5>, cat", "<lora:A:1>, trig, <lora:B:1>, cat"})
        self.assertEqual(self.grids[0][0][0], ["A", "B", "A + B"])
        self.assertEqual(len(self.grids[0][1]), 9)
        suffixes = [c.kwargs.get("suffix") for c in self.images.save_image.call_args_list]
        self.assertIn("-A+B-Strength 0.5", suffixes)
        self.assertEqual(suffixes.count("-No LoRA"), 1)

    def test_stacking_file_name_keeps_strength(self):
        folder = Path(self.mod.lora_dir)
        names = ["x" * 70, "y" * 70]
        for name in names:
            (folder / f"{name}.safetensors").write_bytes(b"")
        self.run_script(selected_loras=names, stacking="Build up")
        suffix = [c.kwargs["suffix"] for c in self.images.save_image.call_args_list if "+" in c.kwargs.get("suffix", "")]
        self.assertEqual(len(suffix), 2)
        for s, strength in zip(sorted(suffix), ("0.5", "1")):
            self.assertLessEqual(len(s), 101)
            self.assertIn("xxx+yyy", s)
            self.assertTrue(s.endswith(f"-Strength {strength}"), s)

    def test_stacking_limit(self):
        for i in range(9):
            (Path(self.mod.lora_dir) / f"n{i}.safetensors").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "up to 8 LoRAs"):
            self.run_script(selected_loras=[f"n{i}" for i in range(9)], stacking="Every combination")
        self.assertEqual(self.calls, [])

    def test_baseline_label_does_not_name_a_lora(self):
        self.run_script(baseline=True)
        self.assertEqual([c.extra_generation_params["LoRA XYZ"] for c in self.calls].count("No LoRA"), 1)

    def test_preferred_weight_and_fixed_strength(self):
        self.run_script(y=NOTHING)
        self.assertEqual([c.prompt for c in self.calls], ["<lora:A:0.8>, trig, cat", "<lora:B:1>, cat"])
        self.calls.clear()
        self.run_script(y=NOTHING, fixed_strength="0.3", activation=False, tag_position="Append")
        self.assertEqual(self.calls[0].prompt, "cat, <lora:A:0.3>")

    def test_existing_tags_and_hires_prompt(self):
        self.run_script(y=NOTHING, p={"prompt": "<lora:A:1>, cat, <lora:Z:1>", "hr_prompt": "big <lora:B:1>"})
        self.assertEqual(self.calls[1].prompt, "<lora:B:1>, cat, <lora:Z:1>")
        self.assertEqual(self.calls[1].hr_prompt, "<lora:B:1>, big")

    def test_standard_axes_without_loras(self):
        self.run_script(x=("Sampler", "", ["Euler", "DPM"]), y=("Prompt S/R", "cat, dog", []), selected_loras=[])
        self.assertEqual({(c.sampler_name, c.prompt) for c in self.calls}, {(s, t) for s in ("Euler", "DPM") for t in ("cat", "dog")})

    def test_batch_makes_one_grid_per_image_and_seeds_do_not_overlap(self):
        out = self.run_script(p={"batch_size": 2, "n_iter": 2}, vary_x=True, include_sub_grids=True)
        self.assertEqual(len(self.grids), 4)
        self.assertEqual(sorted({c.seed for c in self.calls}), [7, 11])
        self.assertEqual((len(out.images), out.index_of_first_image), (4 * 2 + 16, 8))

    def test_seeds(self):
        self.run_script(y=("Seed", "-1, 5", []), p={"seed": -1})
        self.assertTrue(all(c.seed >= 0 for c in self.calls))
        self.assertEqual(len({c.seed for c in self.calls}), 2)
        self.calls.clear()
        self.run_script(p={"seed": -1}, keep_random=True, vary_x=True)
        self.assertEqual({c.seed for c in self.calls}, {-1})

    def test_failed_cell_is_black_and_rest_continues(self):
        self.render_fails = lambda p: "<lora:B" in p.prompt
        out = self.run_script()
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(self.grids[0][1][1, 0, 0].getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(self.grids[0][1][0, 0, 0].getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(len(out.images), 3)

    def test_all_failed_raises(self):
        self.render_fails = lambda p: True
        with self.assertRaisesRegex(RuntimeError, "boom"):
            self.run_script()

    def test_interrupt_keeps_finished_images(self):
        self.interrupt_at = 2
        out = self.run_script()
        self.assertEqual((len(self.calls), len(out.images)), (2, 3))

    def test_file_names(self):
        self.run_script(y=("CFG Scale", "5", []), selected_loras=["B"])
        self.assertTrue(self.calls[0].do_not_save_samples)
        self.assertEqual(self.images.save_image.call_args_list[0].kwargs["suffix"], "-B-CFG Scale-5.0")
        self.images.save_image.reset_mock()
        self.run_script(name_files=False)
        self.assertFalse(self.calls[-1].do_not_save_samples)
        self.assertEqual(self.images.save_image.call_count, 1)  # the grid

    def test_bad_input(self):
        for kw in [dict(selected_loras=[]), dict(y=("LoRA", "", [])), dict(y=("LoRA strength", "", [])), dict(y=("CFG Scale", "abc", [])), dict(fixed_strength="1, 2")]:
            with self.assertRaises(ValueError, msg=str(kw)):
                self.run_script(**kw)
        self.opts.img_max_size_mp = 0
        with self.assertRaisesRegex(ValueError, "too large"):
            self.run_script()
        self.assertEqual(self.calls, [])

    def test_describe_plan(self):
        def describe(x, y, z, loras, baseline=False, stacking="Off", fixed=""):
            return self.script.describe_plan(*x, *y, *z, loras, fixed, baseline, False, False, False, stacking)
        lora, strength = ("LoRA", "", []), ("LoRA strength", "0.5, 1", [])
        self.assertIn("**5 generations**", describe(lora, strength, NOTHING, ["A", "B"], True))
        self.assertIn("together", describe(strength, NOTHING, NOTHING, ["A", "B"]))
        self.assertIn("ignored", describe(("Seed", "1", []), NOTHING, NOTHING, ["A"], True))
        self.assertIn("⚠️", describe(lora, strength, NOTHING, []))
        self.assertIn("**7 generations**", describe(lora, strength, NOTHING, ["A", "B"], True, "Every combination"))
        self.assertIn("Stacking needs a LoRA axis", describe(strength, NOTHING, NOTHING, ["A", "B"], stacking="Build up"))
        self.assertIn("preferred weight", describe(lora, NOTHING, NOTHING, ["A", "B"], stacking="Build up"))
        self.assertNotIn("preferred weight", describe(lora, NOTHING, NOTHING, ["A", "B"], stacking="Build up", fixed="0.5"))
        self.assertNotIn("preferred weight", describe(lora, strength, NOTHING, ["A", "B"], stacking="Build up"))

    def test_reload_ui_picks_up_updated_core(self):
        del self.mod.core.STACK_OFF  # an older core module, still in memory from before an update
        spec = importlib.util.spec_from_file_location("lora_xyz_plot_reloaded", ROOT / "scripts" / "lora_xyz_plot.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual(mod.core.STACK_OFF, "Off")

    def test_directories(self):
        self.assertEqual(self.mod.get_directories(), ["/", "sub"])
        self.assertEqual(self.mod.list_lora_names(["/", "sub"]), ["A", "B", "C"])
        self.assertEqual(self.mod.list_lora_names([".."]), [])


if __name__ == "__main__":
    unittest.main()
