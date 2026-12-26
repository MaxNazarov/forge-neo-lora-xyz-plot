"""Forge-independent logic for LoRA X/Y/Z Plot: value parsing, prompt editing and job planning."""
import csv
import itertools
import math
import re
from dataclasses import dataclass
from io import StringIO
from typing import Optional

MAX_VALUES = 500
MAX_CELLS = 5000
MAX_PERMUTED = 6  # 6 items = 720 orders

POSITION_PREPEND = "Prepend"
POSITION_APPEND = "Append"

AXIS_NOTHING = "Nothing"
AXIS_LORA = "LoRA"
AXIS_STRENGTH = "LoRA strength"
SEED_AXES = ("Seed", "Var. seed")

BASELINE_LABEL = "No LoRA"
BASELINE = None  # axis value meaning "without LoRA"


# --------------------------------------------------------------------------
# Values
# --------------------------------------------------------------------------

_NUM = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))"
RE_RANGE = re.compile(rf"{_NUM}\s*-\s*{_NUM}(?:\s*\(\s*{_NUM}\s*\))?")
RE_RANGE_COUNT = re.compile(rf"{_NUM}\s*-\s*{_NUM}\s*\[\s*(\d+)\s*\]")


def parse_numbers(text, integer=False) -> list:
    """
    Comma separated numbers. Each item is one of:
      0.7              a single value
      1-5              a range in steps of 1
      0.2-1.0 (+0.2)   a range with a step (never goes past the end)
      0-1 [5]          a range split into N evenly spaced values
    Raises ValueError with a readable message on bad input.
    """
    values = []
    for token in (text or "").split(","):
        token = token.strip()
        if not token:
            continue

        if m := RE_RANGE.fullmatch(token):
            start, end = float(m.group(1)), float(m.group(2))
            step = float(m.group(3)) if m.group(3) else (1.0 if end >= start else -1.0)
            if step == 0 or (end - start) * step < 0:
                raise ValueError(f"'{token}': the step has to move from {start:g} towards {end:g}")
            count = math.floor((end - start) / step + 1e-9) + 1
            _check_count(len(values) + count)
            new = [start + i * step for i in range(count)]
        elif m := RE_RANGE_COUNT.fullmatch(token):
            start, end, count = float(m.group(1)), float(m.group(2)), int(m.group(3))
            if count < 1:
                raise ValueError(f"'{token}': the count must be at least 1")
            _check_count(len(values) + count)
            new = [start + (end - start) * i / max(count - 1, 1) for i in range(count)]
            if integer:
                new = [round(v) for v in new]
        else:
            try:
                new = [float(token)]
            except ValueError:
                new = [math.nan]
            if not math.isfinite(new[0]):
                raise ValueError(f"Can't read '{token}'. Use numbers like 5, a range with a step like 0.2-1.0 (+0.2), or a range with a count like 0-1 [5]")
            _check_count(len(values) + 1)

        if integer and any(v != int(v) for v in new):
            raise ValueError(f"'{token}': this axis needs whole numbers")
        values.extend(new)

    if integer:
        return [int(v) for v in values]
    return [round(v, 8) + 0.0 for v in values]  # + 0.0 turns -0.0 into 0.0


def _check_count(count):
    if count > MAX_VALUES:
        raise ValueError(f"Too many values on one axis (more than {MAX_VALUES})")


def split_csv(text) -> list:
    """Splits like the standard X/Y/Z plot: commas separate, double quotes protect."""
    return [v.strip() for v in itertools.chain.from_iterable(csv.reader(StringIO(text or ""), skipinitialspace=True))]


def permute(values) -> list:
    if len(values) > MAX_PERMUTED:
        raise ValueError(f"Prompt order supports up to {MAX_PERMUTED} parts, got {len(values)}")
    return list(itertools.permutations(values))


def format_strength(value: float) -> str:
    return f"{value:g}"


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------

def strip_lora_tags(prompt: str, names) -> str:
    """Removes <lora:name...> tags for the given names, so the tested LoRA is not applied twice."""
    names = sorted({n for n in names if n}, key=len, reverse=True)
    if not prompt or not names:
        return prompt
    pattern = re.compile(r"<lora:(?:" + "|".join(re.escape(n) for n in names) + r")(?::[^>]*)?>", re.IGNORECASE)
    stripped = pattern.sub("", prompt)
    if stripped == prompt:
        return prompt
    stripped = re.sub(r"[ \t]*,(?:[ \t]*,)+", ",", stripped)  # empty slots left by removed tags
    return stripped.strip().strip(",").strip()


def add_to_prompt(prompt: str, addition: str, position: str) -> str:
    prompt = (prompt or "").strip()
    addition = (addition or "").strip().strip(",").strip()
    if not addition:
        return prompt
    if not prompt.strip(", "):
        return addition
    if position == POSITION_APPEND:
        return f"{prompt.rstrip(', ')}, {addition}"
    return f"{addition}, {prompt.lstrip(', ')}"


@dataclass(frozen=True)
class LoraInfo:
    path: str
    label: str  # filename, shown in the UI and on the grid
    tag_name: str  # name used inside <lora:...>
    preferred_weight: float = 1.0
    activation_text: str = ""

    def tag(self, weight: float, with_activation: bool) -> str:
        text = f"<lora:{self.tag_name}:{format_strength(weight)}>"
        activation = self.activation_text.strip().strip(",").strip()
        if with_activation and activation:
            text += ", " + activation
        return text


# --------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------

@dataclass
class Axis:
    """One resolved axis. LoRA values are LoraInfo, strengths are floats; None on either is the baseline."""
    label: str
    values: list
    cost: float = 0.0


@dataclass(frozen=True)
class Job:
    index: tuple  # (ix, iy, iz) of the first cell showing this render
    loras: tuple  # ((LoraInfo, weight), ...), empty = no LoRA
    seed_offset: int


def check_axes(labels, n_loras):
    for label in (AXIS_LORA, AXIS_STRENGTH):
        if labels.count(label) > 1:
            raise ValueError(f"'{label}' can only be used on one axis")
        if label in labels and not n_loras:
            raise ValueError(f"'{label}' is on an axis: select at least one LoRA")


def check_size(axes):
    cells = math.prod(len(axis.values) for axis in axes)
    if cells > MAX_CELLS:
        raise ValueError(f"Too many cells: {cells} (the limit is {MAX_CELLS})")


def baseline_axis(labels) -> Optional[str]:
    """The axis that gets the extra "No LoRA" value: strengths if present, otherwise LoRAs."""
    return next((a for a in (AXIS_STRENGTH, AXIS_LORA) if a in labels), None)


def cell_loras(axes, index, loras, fixed_strength) -> tuple:
    """LoRAs and weights for one cell. Without a LoRA axis, all selected LoRAs are applied together."""
    strength = fixed_strength
    active = list(loras)
    for axis, i in zip(axes, index):
        value = axis.values[i]
        if axis.label in (AXIS_LORA, AXIS_STRENGTH) and value is BASELINE:
            return ()
        if axis.label == AXIS_LORA:
            active = [value]
        elif axis.label == AXIS_STRENGTH:
            strength = value
    return tuple((lora, lora.preferred_weight if strength is None else strength) for lora in active)


def seed_offset(axes, index, vary, seed_step) -> int:
    offset, stride = 0, 1
    for axis, i, varies in zip(axes, index, vary):
        if varies:
            offset += i * stride
            stride *= len(axis.values)
    return offset * seed_step


def plan_jobs(axes, loras, fixed_strength=None, vary=(False, False, False), seed_step=1, reuse=True):
    """
    Returns (jobs, cell_jobs): the renders in generation order, and {(ix, iy, iz): job number}.
    Slow axes change least often. Cells that would give the same picture (such as "No LoRA"
    under every LoRA) share one render when reuse is on.
    """
    order = sorted((2, 1, 0), key=lambda a: -axes[a].cost)  # outermost first; ties: Z, Y, X
    jobs, cell_jobs, seen = [], {}, {}
    for combo in itertools.product(*(range(len(axes[a].values)) for a in order)):
        index = tuple(combo[order.index(a)] for a in range(3))
        active = cell_loras(axes, index, loras, fixed_strength)
        offset = seed_offset(axes, index, vary, seed_step)
        other = tuple(-1 if axis.label in (AXIS_LORA, AXIS_STRENGTH) else i for axis, i in zip(axes, index))
        key = (active, offset, other)
        if not reuse or key not in seen:
            seen[key] = len(jobs)
            jobs.append(Job(index, active, offset))
        cell_jobs[index] = seen[key]
    return jobs, cell_jobs


def split_rows(count, rows) -> list:
    """Column ranges for wrapping a single row of `count` cells into about `rows` rows (0 = auto)."""
    rows = rows if rows > 0 else math.isqrt(count)
    per_row = math.ceil(count / max(1, min(rows, count)))
    return [range(i, min(i + per_row, count)) for i in range(0, count, per_row)]
