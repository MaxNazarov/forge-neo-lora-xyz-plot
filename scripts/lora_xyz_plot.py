"""
LoRA X/Y/Z Plot for Forge Neo.

The standard X/Y/Z plot axes plus "LoRA" and "LoRA strength" axes with a LoRA picker.
Standard axis types are read from the installed X/Y/Z plot script, so they always match the WebUI.

LoRA helpers come from LoRA Strength Grid, based on "Lora Queue Helper" by Yinzo
(https://github.com/Yinzo/sd-webui-Lora-queue-helper), MIT License.
"""
import copy
import gc
import importlib
import json
import os
import random
import sys
from pathlib import Path

import gradio as gr
from PIL import Image, ImageColor

from modules import devices, errors, extra_networks, images, processing, scripts, sd_models, shared
from modules.processing import Processed, fix_seed, process_images
from modules.shared import cmd_opts, opts, state
from modules.ui_components import ToolButton

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import lora_xyz_core as core  # noqa: E402

importlib.reload(core)  # "Reload UI" reruns this file but would keep an older core in memory

LOG_PREFIX = "[LoRA X/Y/Z Plot]"
LORA_EXTENSIONS = (".safetensors", ".pt", ".ckpt")
AXES = ("X", "Y", "Z")
DEFAULT_TYPES = (core.AXIS_LORA, core.AXIS_STRENGTH, core.AXIS_NOTHING)
NUMBERS_HELP = "0.4, 0.7, 1.0  |  -2, -1, 0, 1, 2  |  0.2-1.0 (+0.2)  |  0-1 [5]"
MAX_SUFFIX = 100  # characters of axis values in a file name
FILL_SYMBOL = "\U0001f4d2"  # 📒

lora_dir = Path(cmd_opts.lora_dir).resolve()


# --------------------------------------------------------------------------
# LoRA folders and files
# --------------------------------------------------------------------------

def allowed_path(path) -> bool:
    try:
        return Path(path).resolve().is_relative_to(lora_dir)
    except (OSError, ValueError):
        return False


def is_lora_file(filename: str) -> bool:
    return filename.lower().endswith(LORA_EXTENSIONS)


def get_directories() -> list:
    """Folders (relative to the LoRA directory) that contain LoRA files; "/" is the directory itself."""
    found = []
    for folder, subfolders, files in os.walk(lora_dir, followlinks=True):
        subfolders[:] = sorted((d for d in subfolders if allowed_path(os.path.join(folder, d))), key=str.lower)
        if Path(folder) != lora_dir and any(is_lora_file(f) for f in files):
            found.append(os.path.relpath(folder, lora_dir))
    return ["/"] + found


def list_lora_files(directories) -> list:
    """All LoRA files in the chosen directories, in a stable order, without duplicates."""
    files = []
    for directory in directories or []:
        directory = lora_dir if directory == "/" else lora_dir.joinpath(directory)
        if not allowed_path(directory) or not directory.is_dir():
            continue
        for filename in sorted(os.listdir(directory), key=str.lower):
            full = directory.joinpath(filename)
            if is_lora_file(filename) and full.is_file() and full not in files:
                files.append(full)
    return files


def list_lora_names(directories) -> list:
    return list(dict.fromkeys(path.stem for path in list_lora_files(directories)))


def get_lora_name(path: Path) -> str:
    """The name to put inside <lora:...>, resolved the same way Forge's LoRA extension does."""
    try:
        import networks  # Forge's built-in LoRA extension

        entry = networks.available_networks.get(path.stem)
        if entry is not None and Path(entry.filename).resolve() == path.resolve():
            return entry.get_alias()
    except Exception:
        pass

    if opts.lora_preferred_name == "Filename" or path.suffix.lower() != ".safetensors":
        return path.stem
    try:
        name = sd_models.read_metadata_from_safetensors(str(path)).get("ss_output_name")
    except Exception:
        return path.stem
    # Some training tools write Python's None as the string "None".
    return path.stem if not name or name == "None" else name


def load_lora_info(path: Path) -> core.LoraInfo:
    """Reads preferred weight and activation text from the LoRA's .json sidecar (written by the WebUI's LoRA settings)."""
    weight, activation = 1.0, ""
    json_path = path.with_suffix(".json")
    if json_path.is_file():
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            activation = str(data.get("activation text", "") or "")
            weight = float(data.get("preferred weight", 1) or 1)  # 0 means "not set" in the WebUI
        except Exception as e:
            print(f"{LOG_PREFIX} Could not read {json_path.name}: {e}")
    return core.LoraInfo(path=str(path), label=path.stem, tag_name=get_lora_name(path), preferred_weight=weight, activation_text=activation)


# --------------------------------------------------------------------------
# Axes
# --------------------------------------------------------------------------

def find_xyz_module():
    """The WebUI's own X/Y/Z plot script. Other extensions add their axes to the same module."""
    for data in scripts.scripts_data:
        if os.path.basename(data.path) == "xyz_grid.py" and hasattr(data.module, "axis_options"):
            return data.module
    raise RuntimeError("LoRA X/Y/Z Plot needs the WebUI's built-in X/Y/Z plot script (scripts/xyz_grid.py), which was not found")


def build_axis_options(xyz, is_img2img) -> dict:
    def nothing(*args):
        pass

    # Costs: a LoRA change is slower than a prompt change and faster than a checkpoint or VAE change.
    lora_options = [
        xyz.AxisOption(core.AXIS_LORA, str, nothing, cost=0.5),
        xyz.AxisOption(core.AXIS_STRENGTH, float, nothing, cost=0.4),
    ]
    standard = [o for o in xyz.axis_options if getattr(o, "is_img2img", is_img2img) == is_img2img]
    options = {}
    for option in standard[:1] + lora_options + standard[1:]:
        options.setdefault(option.label, option)
    return options


def parse_axis_values(xyz, option, text, picked) -> list:
    """Typed values for a standard axis or the strength axis. Raises ValueError on bad input."""
    if option.choices is not None:
        values = list(picked or [])
    elif option.type in (int, float):
        return core.parse_numbers(text, integer=option.type is int)
    elif option.prepare is not None:
        values = option.prepare(text)
    else:
        values = core.split_csv(text)
    if option.type is xyz.str_permutations:
        return core.permute(values)
    return [option.type(v) for v in values]


def resolve_axes(xyz, options, axis_inputs, loras, baseline, stacking=core.STACK_OFF) -> list:
    """axis_inputs: three (type label, text, picked values) tuples."""
    labels = [label or core.AXIS_NOTHING for label, _, _ in axis_inputs]
    core.check_axes(labels, len(loras))
    baseline_on = core.baseline_axis(labels) if baseline else None

    axes = []
    for name, label, (_, text, picked) in zip(AXES, labels, axis_inputs):
        if label not in options:
            raise ValueError(f"{name} axis: unknown type '{label}'")
        option = options[label]
        if label == core.AXIS_NOTHING:
            values = [0]
        elif label == core.AXIS_LORA:
            values = core.stack_loras(loras, stacking)
        else:
            try:
                values = parse_axis_values(xyz, option, text, picked)
            except ValueError as e:
                raise ValueError(f"{name} axis ({label}): {e}") from None
            if not values:
                raise ValueError(f"{name} axis ({label}) has no values")
        if label == baseline_on:
            values = [core.BASELINE] + values
        axes.append(core.Axis(label, values, option.cost))
    core.check_size(axes)
    return axes


def parse_fixed_strength(text):
    if not str(text or "").strip():
        return None
    values = core.parse_numbers(text)
    if len(values) != 1:
        raise ValueError("Strength when not on an axis: enter one number, or leave it empty")
    return values[0]


def value_label(p, option, value) -> str:
    if option.label == core.AXIS_NOTHING:
        return ""
    if option.label in (core.AXIS_LORA, core.AXIS_STRENGTH):
        if value is core.BASELINE:
            return core.BASELINE_LABEL
        return core.stack_label(value) if option.label == core.AXIS_LORA else f"Strength {core.format_strength(value)}"
    return str(option.format_value(p, option, value))


# --------------------------------------------------------------------------
# Grid drawing
# --------------------------------------------------------------------------

def annotated_grid(cells, col_labels, row_labels, margin=0):
    """cells[row][col]. Labels may be empty strings."""
    flat = [img for row in cells for img in row]
    grid = images.image_grid(flat, rows=len(cells))
    w, h = map(max, zip(*(img.size for img in flat)))
    return images.draw_grid_annotations(
        grid, w, h,
        [[images.GridAnnotation(t)] for t in col_labels],
        [[images.GridAnnotation(t)] for t in row_labels],
        margin,
    ).convert("RGB")


def stack_vertically(parts, margin=0):
    if len(parts) == 1:
        return parts[0]
    background = ImageColor.getcolor(opts.grid_background_color, "RGB")
    size = (max(i.width for i in parts), sum(i.height for i in parts) + margin * (len(parts) - 1))
    result, y = Image.new("RGB", size, background), 0
    for part in parts:
        result.paste(part, (0, y))
        y += part.height + margin
    return result


def make_grids(axes, labels, image_at, row_count, margin):
    """Returns (main grid, one sub-grid per Z value). image_at((ix, iy, iz)) gives a cell's image."""
    nx, ny, nz = (len(axis.values) for axis in axes)
    x_labels, y_labels, z_labels = labels
    only_x = axes[1].label == axes[2].label == core.AXIS_NOTHING

    sub_grids = []
    for iz in range(nz):
        columns = core.split_rows(nx, row_count) if only_x else [range(nx)]
        sub_grids.append(stack_vertically([
            annotated_grid([[image_at((ix, iy, iz)) for ix in cols] for iy in range(ny)], [x_labels[ix] for ix in cols], y_labels, margin)
            for cols in columns
        ], margin))
    if axes[2].label == core.AXIS_NOTHING:
        return sub_grids[0], []
    return annotated_grid([sub_grids], z_labels, [""], margin), sub_grids


# --------------------------------------------------------------------------
# Script
# --------------------------------------------------------------------------

class Script(scripts.Script):
    def title(self):
        return "LoRA X/Y/Z Plot"

    # ---- UI ----

    def ui(self, is_img2img):
        self.xyz = find_xyz_module()
        self.options = build_axis_options(self.xyz, is_img2img)

        def field_state(label):
            """Settings of (text box, dropdown, fill button) for an axis type."""
            option = self.options.get(label) or self.options[core.AXIS_NOTHING]
            has_choices = option.choices is not None
            typed = not has_choices and option.label not in (core.AXIS_NOTHING, core.AXIS_LORA)
            hint = NUMBERS_HELP if option.type in (int, float) else "comma separated"
            return (
                dict(visible=typed, placeholder=hint),
                dict(visible=has_choices, choices=list(option.choices()) if has_choices else []),
                dict(visible=has_choices),
            )

        def show_axis(label, text, picked):
            text_state, picked_state, fill_state = field_state(label)
            kept = [v for v in (picked or []) if v in picked_state["choices"]]
            return gr.update(value=text, **text_state), gr.update(value=kept, **picked_state), gr.update(**fill_state)

        def swap(label_a, text_a, picked_a, label_b, text_b, picked_b):
            return label_b, *show_axis(label_b, text_b, picked_b), label_a, *show_axis(label_a, text_a, picked_a)

        axis_rows = []  # per axis: (type, text, dropdown, fill button)
        with gr.Group():
            for name, default in zip(AXES, DEFAULT_TYPES):
                text_state, picked_state, fill_state = field_state(default)
                key = name.lower()
                with gr.Row():
                    axis_type = gr.Dropdown(label=f"{name} type", choices=list(self.options), value=default, elem_id=self.elem_id(f"{key}_type"), scale=2)
                    text = gr.Textbox(label=f"{name} values", lines=1, elem_id=self.elem_id(f"{key}_values"), scale=5, **text_state)
                    picked = gr.Dropdown(label=f"{name} values", multiselect=True, interactive=True, value=[], elem_id=self.elem_id(f"{key}_values_dropdown"), scale=5, **picked_state)
                    fill = ToolButton(value=FILL_SYMBOL, elem_id=self.elem_id(f"{key}_fill"), scale=1, **fill_state)
                axis_rows.append((axis_type, text, picked, fill))
        with gr.Row():
            swap_buttons = [(gr.Button(f"Swap {AXES[a]}/{AXES[b]} axes"), a, b) for a, b in ((0, 1), (1, 2), (0, 2))]

        plan_info = gr.Markdown("Select at least one LoRA.")

        with gr.Accordion("LoRAs", open=True):
            directories = gr.CheckboxGroup(label="Select directory", choices=get_directories(), value=["/"], elem_id=self.elem_id("directories"))
            with gr.Row():
                all_dirs_button = gr.Button("All")
                clear_dirs_button = gr.Button("Clear")
                refresh_button = gr.Button("Refresh")
            selected_loras = gr.CheckboxGroup(label="LoRA", choices=list_lora_names(["/"]), value=[], elem_id=self.elem_id("loras"))
            with gr.Row():
                all_loras_button = gr.Button("All")
                clear_loras_button = gr.Button("Clear")
            with gr.Row():
                fixed_strength = gr.Textbox(label="Strength when not on an axis", placeholder="Empty = each LoRA's preferred weight", elem_id=self.elem_id("fixed_strength"))
                tag_position = gr.Radio(label="LoRA tag position", choices=[core.POSITION_PREPEND, core.POSITION_APPEND], value=core.POSITION_PREPEND, elem_id=self.elem_id("tag_position"))
            stacking = gr.Radio(label="Stacking", info="What the LoRA axis shows. LoRAs in a stack are applied together, each at the full strength.",
                                choices=list(core.STACKING), value=core.STACK_OFF, elem_id=self.elem_id("stacking"))
            with gr.Row():
                baseline = gr.Checkbox(label="Add baseline (no LoRA)", value=False, elem_id=self.elem_id("baseline"))
                activation = gr.Checkbox(label="Add activation text", value=True, elem_id=self.elem_id("activation"))

        with gr.Row():
            row_count = gr.Slider(label="Row count", info="Only when just X is used (0 = auto)", minimum=0, maximum=8, value=0, step=1, elem_id=self.elem_id("row_count"))
            margin_size = gr.Slider(label="Grid margins", info="In pixels", minimum=0, maximum=500, value=0, step=2, elem_id=self.elem_id("margin_size"))
        with gr.Row():
            draw_legend = gr.Checkbox(label="Draw legend", value=True, elem_id=self.elem_id("draw_legend"))
            include_images = gr.Checkbox(label="Include sub images", value=True, elem_id=self.elem_id("include_images"))
            include_sub_grids = gr.Checkbox(label="Include sub grids", value=False, elem_id=self.elem_id("include_sub_grids"))
            name_files = gr.Checkbox(label="Add axis values to file names", value=True, elem_id=self.elem_id("name_files"))
        with gr.Row():
            keep_random = gr.Checkbox(label="Keep -1 for seeds", value=False, elem_id=self.elem_id("keep_random"))
            vary_seeds = [gr.Checkbox(label=f"Vary seeds for {name}", value=False, elem_id=self.elem_id(f"vary_seeds_{name.lower()}")) for name in AXES]

        # ---- events ----

        for axis_type, text, picked, fill in axis_rows:
            axis_type.change(fn=show_axis, inputs=[axis_type, text, picked], outputs=[text, picked, fill], show_progress=False)
            fill.click(fn=lambda label: gr.update(value=field_state(label)[1]["choices"]), inputs=[axis_type], outputs=[picked], show_progress=False)
        for button, a, b in swap_buttons:
            button.click(fn=swap, inputs=[*axis_rows[a][:3], *axis_rows[b][:3]], outputs=[*axis_rows[a], *axis_rows[b]], show_progress=False)

        def update_loras(selected, dirs):
            names = list_lora_names(dirs)
            return gr.update(choices=names, value=[n for n in names if n in (selected or [])])

        def refresh(selected, dirs):
            available = get_directories()
            kept = [d for d in available if d in (dirs or [])]
            return gr.update(choices=available, value=kept), update_loras(selected, kept)

        directories.change(fn=update_loras, inputs=[selected_loras, directories], outputs=[selected_loras], show_progress=False)
        refresh_button.click(fn=refresh, inputs=[selected_loras, directories], outputs=[directories, selected_loras], show_progress=False)
        all_dirs_button.click(fn=lambda: gr.update(choices=(found := get_directories()), value=found), outputs=[directories], show_progress=False)
        clear_dirs_button.click(fn=lambda: gr.update(value=[]), outputs=[directories], show_progress=False)
        all_loras_button.click(fn=lambda dirs: gr.update(value=list_lora_names(dirs)), inputs=[directories], outputs=[selected_loras], show_progress=False)
        clear_loras_button.click(fn=lambda: gr.update(value=[]), outputs=[selected_loras], show_progress=False)

        axis_components = [c for row in axis_rows for c in row[:3]]
        plan_inputs = [*axis_components, selected_loras, fixed_strength, baseline, *vary_seeds, stacking]
        for component in plan_inputs:
            component.change(fn=self.describe_plan, inputs=plan_inputs, outputs=[plan_info], show_progress=False)

        try:
            from modules_forge import main_entry

            main_entry.on_refresh_checkpoint(
                callback=lambda *labels: [gr.update(choices=field_state(label)[1]["choices"]) for label in labels],
                inputs=[row[0] for row in axis_rows],
                outputs=[row[2] for row in axis_rows],
            )
        except Exception as e:
            print(f"{LOG_PREFIX} Checkpoint lists won't follow the refresh button: {e}")

        return [
            *axis_components,
            directories, selected_loras, fixed_strength, tag_position, baseline, activation,
            row_count, margin_size, draw_legend, include_images, include_sub_grids, name_files,
            keep_random, *vary_seeds, stacking,
        ]

    def describe_plan(self, *args):
        axis_args, (selected, fixed_strength, baseline, *vary, stacking) = args[:9], args[9:]
        inputs = [axis_args[i:i + 3] for i in range(0, 9, 3)]
        loras = [core.LoraInfo(path=name, label=name, tag_name=name) for name in selected or []]
        try:
            strength = parse_fixed_strength(fixed_strength)
            axes = resolve_axes(self.xyz, self.options, inputs, loras, baseline, stacking)
        except Exception as e:
            return f"⚠️ {e}"
        jobs, _ = core.plan_jobs(axes, loras, strength, vary)
        used = [f"{len(axis.values)} {axis.label}" for axis in axes if axis.label != core.AXIS_NOTHING]
        text = f"**{len(jobs)} generation{'s' if len(jobs) != 1 else ''}** ({' × '.join(used) or 'no axes'}), each × batch count × batch size."
        labels = [axis.label for axis in axes]
        if loras and core.AXIS_LORA not in labels:
            text += f" {len(loras)} LoRAs are applied **together** in every image." if len(loras) > 1 else f" {loras[0].label} is applied in every image."
        if stacking != core.STACK_OFF:
            if core.AXIS_LORA not in labels:
                text += " Stacking needs a LoRA axis and is ignored."
            elif strength is None and core.AXIS_STRENGTH not in labels and len(loras) > 1:
                text += " Each LoRA uses its own preferred weight, so strengths within a stack may differ."
        if baseline and core.baseline_axis(labels) is None:
            text += " The baseline needs a LoRA or LoRA strength axis and is ignored."
        return text

    # ---- generation ----

    def run(self, p, x_type, x_text, x_picked, y_type, y_text, y_picked, z_type, z_text, z_picked,
            directories, selected_loras, fixed_strength, tag_position, baseline, activation,
            row_count, margin_size, draw_legend, include_images, include_sub_grids, name_files,
            keep_random, vary_x, vary_y, vary_z, stacking=core.STACK_OFF):
        loras = [load_lora_info(path) for path in list_lora_files(directories) if path.stem in (selected_loras or [])]
        strength = parse_fixed_strength(fixed_strength)
        inputs = ((x_type, x_text, x_picked), (y_type, y_text, y_picked), (z_type, z_text, z_picked))
        axes = resolve_axes(self.xyz, self.options, inputs, loras, baseline, stacking)
        options = [self.options[axis.label] for axis in axes]
        for axis, option in zip(axes, options):
            if option.confirm:
                option.confirm(p, axis.values)

        cell_count = len(axes[0].values) * len(axes[1].values) * len(axes[2].values)
        Image.MAX_IMAGE_PIXELS = None  # large grids are limited by the check below instead
        grid_mp = round(cell_count * p.width * p.height / 1_000_000)
        if grid_mp >= opts.img_max_size_mp:
            raise ValueError(f"The grid would be too large: {grid_mp} megapixels (the limit in Settings is {opts.img_max_size_mp})")

        if not keep_random:
            fix_seed(p)
            for axis in axes:
                if axis.label in core.SEED_AXES:
                    axis.values = [random.randrange(4294967294) if v == -1 else v for v in axis.values]

        labels = [[value_label(p, option, v) for v in axis.values] for axis, option in zip(axes, options)]
        random_seeds = p.seed == -1 or any(axis.label in core.SEED_AXES and -1 in axis.values for axis in axes)
        per_cell = p.batch_size * p.n_iter
        jobs, cell_jobs = core.plan_jobs(axes, loras, strength, (vary_x, vary_y, vary_z), per_cell, reuse=not random_seeds)

        # The tested LoRAs must not also be applied by tags already in the prompt.
        strip_names = {n for lora in loras for n in (lora.label, lora.tag_name)}
        p.prompt = core.strip_lora_tags(p.prompt, strip_names)
        if getattr(p, "hr_prompt", ""):
            p.hr_prompt = core.strip_lora_tags(p.hr_prompt, strip_names)

        save_manually = name_files and opts.samples_save and not p.do_not_save_samples
        p.do_not_save_grid = True  # the WebUI's own per-job grid is not useful here
        state.job_count = len(jobs) * p.n_iter
        shared.total_tqdm.updateTotal(self.total_steps(p, axes, jobs))
        print(f"{LOG_PREFIX} {len(jobs)} generations for a {' x '.join(str(len(a.values)) for a in axes)} grid.")

        results = [[] for _ in jobs]  # per job: list of (image, infotext, prompt, seed)
        grid_info, failures = None, []
        try:
            for job_no, job in enumerate(jobs):
                if state.interrupted or state.stopping_generation:
                    print(f"{LOG_PREFIX} Interrupted after {job_no} of {len(jobs)} generations.")
                    break
                job_label = ", ".join(self.job_labels(axes, labels, job))
                state.job = f"{job_no + 1} out of {len(jobs)}: {job_label}"

                pc = self.copy_processing(p)
                pc.do_not_save_samples = p.do_not_save_samples or save_manually
                try:
                    for axis, option, i in zip(axes, options, job.index):
                        option.apply(pc, axis.values[i], axis.values)
                    self.apply_loras(pc, job.loras, activation, tag_position)
                    if pc.seed != -1:
                        pc.seed += job.seed_offset
                    if job_label:
                        pc.extra_generation_params["LoRA XYZ"] = job_label
                    proc = process_images(pc)
                except Exception as e:
                    errors.display(e, f"generating '{job_label}' for {self.title()}")
                    failures.append(f"{type(e).__name__}: {e}")
                    proc = None
                if proc is None:  # outside the handler, so the traceback no longer holds tensors
                    self.clean_up_failed(p, pc)
                    continue

                results[job_no] = self.collect(proc, per_cell, pc)
                if grid_info is None and results[job_no]:
                    grid_info = self.make_grid_info(pc, axes, labels)
                if save_manually and (opts.save_incomplete_images or not (state.interrupted or state.skipped)):
                    suffix = self.file_suffix(axes, labels, job)
                    for img, info, prompt, seed in results[job_no]:
                        images.save_image(img, p.outpath_samples, "", seed, prompt, opts.samples_format, info=info, p=pc, suffix=suffix)
        finally:
            self.xyz.refresh_loading_params_for_xyz_grid()  # back to the checkpoint selected in the UI

        if failures:
            print(f"{LOG_PREFIX} {len(failures)} of {len(jobs)} generations failed; their cells are black.")
        rendered = [entry for result in results for entry in result]
        if not rendered:
            if failures:
                raise RuntimeError(f"Every generation failed. Last error: {failures[-1]}")
            return Processed(p, [], p.seed, "")

        grids = []
        if cell_count > 1:
            grids = self.build_grids(p, axes, labels if draw_legend else [[""] * len(names) for names in labels], results, cell_jobs, int(row_count), int(margin_size), include_sub_grids, grid_info, rendered[0][3])

        shown = rendered if include_images or not grids else []
        first_seed = rendered[0][3]
        return Processed(
            p,
            grids + [entry[0] for entry in shown],
            seed=first_seed,
            info=grid_info if grids else rendered[0][1],
            all_prompts=[p.prompt] * len(grids) + [entry[2] for entry in shown],
            all_seeds=[first_seed] * len(grids) + [entry[3] for entry in shown],
            infotexts=[grid_info] * len(grids) + [entry[1] for entry in shown],
            index_of_first_image=len(grids),
        )

    @staticmethod
    def total_steps(p, axes, jobs) -> int:
        total = 0
        for job in jobs:
            values = {axis.label: axis.values[i] for axis, i in zip(axes, job.index)}
            steps = values.get("Steps", p.steps)
            total += steps
            if getattr(p, "enable_hr", False):
                total += values.get("Hires steps", p.hr_second_pass_steps) or steps
        return total * p.n_iter

    @staticmethod
    def job_labels(axes, labels, job) -> list:
        """Axis values of one render. A baseline is just "No LoRA", since the other LoRA axis doesn't affect it."""
        parts = []
        for axis, names, i in zip(axes, labels, job.index):
            if axis.label in (core.AXIS_LORA, core.AXIS_STRENGTH) and not job.loras:
                if core.BASELINE_LABEL not in parts:
                    parts.append(core.BASELINE_LABEL)
            elif names[i]:
                parts.append(names[i])
        return parts

    @classmethod
    def file_suffix(cls, axes, labels, job) -> str:
        """Axis values of one render for its file name. Long stacks are shortened so the other values still fit."""
        def clean(text):
            return text.replace(": ", "-").replace(", ", "-")

        parts = [clean(part) for part in cls.job_labels(axes, labels, job)]
        stack = tuple(lora for lora, _ in job.loras)
        stack_name = clean(core.stack_label(stack))
        if len(stack) > 1 and stack_name in parts:  # absent when there is no LoRA axis
            i = parts.index(stack_name)
            room = MAX_SUFFIX - sum(len(part) + 1 for part in parts[:i] + parts[i + 1:])
            parts[i] = clean(core.short_stack_name(stack, room))
        return "-" + images.sanitize_filename_part("-".join(parts))[:MAX_SUFFIX] if parts else ""

    @staticmethod
    def copy_processing(p):
        """An independent copy for one render, prepared like the standard X/Y/Z plot does it."""
        pc = copy.copy(p)
        pc.extra_result_images = []
        pc.latents_after_sampling = []
        pc.pixels_after_sampling = []
        pc.extra_network_data = None
        pc.styles = list(p.styles or [])
        pc.override_settings = dict(p.override_settings)
        pc.extra_generation_params = dict(p.extra_generation_params)
        pc.is_xyz_pass = True
        return pc

    @staticmethod
    def apply_loras(pc, active, activation, position):
        if not active:
            return
        tags = ", ".join(lora.tag(weight, activation) for lora, weight in active)
        pc.prompt = core.add_to_prompt(pc.prompt, tags, position)
        if getattr(pc, "hr_prompt", ""):  # empty = the WebUI reuses the main prompt
            pc.hr_prompt = core.add_to_prompt(pc.hr_prompt, tags, position)

    @staticmethod
    def collect(proc, count, pc) -> list:
        start = proc.index_of_first_image
        found = []
        for i, img in enumerate(proc.images[start:start + count]):
            info = proc.infotexts[start + i] if start + i < len(proc.infotexts) else proc.info
            prompt = proc.all_prompts[i] if i < len(proc.all_prompts) else pc.prompt
            seed = proc.all_seeds[i] if i < len(proc.all_seeds) else proc.seed
            found.append((img, info, prompt, seed))
        return found

    @staticmethod
    def clean_up_failed(p, pc):
        def deactivate():
            if not pc.disable_extra_networks and pc.extra_network_data is not None:
                extra_networks.deactivate(pc, pc.extra_network_data)

        def release():
            state.current_latent = None
            p.clear_prompt_cache()
            gc.collect()
            devices.torch_gc()

        for step in (deactivate, pc.close, release):
            try:
                step()
            except Exception as e:
                errors.display(e, "cleaning up after a failed generation")

    def make_grid_info(self, pc, axes, labels) -> str:
        pc = copy.copy(pc)
        pc.extra_generation_params = dict(pc.extra_generation_params)
        pc.extra_generation_params.pop("LoRA XYZ", None)
        pc.extra_generation_params["Script"] = self.title()
        for name, axis, names in zip(AXES, axes, labels):
            if axis.label != core.AXIS_NOTHING:
                pc.extra_generation_params[f"LoRA XYZ {name}"] = f"{axis.label} = {' | '.join(n.removeprefix(axis.label + ': ') for n in names)}"
        return processing.create_infotext(pc, pc.all_prompts, pc.all_seeds, pc.all_subseeds)

    @staticmethod
    def build_grids(p, axes, labels, results, cell_jobs, row_count, margin, include_sub_grids, info, seed) -> list:
        """One grid per image of a cell (batch count × batch size). Missing images are black."""
        reference = next(result[0][0] for result in results if result)
        blank = Image.new("RGB", reference.size, "black")
        grids = []
        for k in range(max(len(result) for result in results)):
            def image_at(index):
                result = results[cell_jobs[index]]
                return result[k][0] if k < len(result) else blank

            main, sub_grids = make_grids(axes, labels, image_at, row_count, margin)
            grids += [main, *(sub_grids if include_sub_grids else [])]
        if opts.grid_save:
            for grid in grids:
                images.save_image(grid, p.outpath_grids, "lora_xyz_grid", seed=seed, prompt=p.prompt, extension=opts.grid_format, info=info, grid=True, p=p)
        return grids
