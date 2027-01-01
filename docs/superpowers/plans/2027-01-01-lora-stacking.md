# LoRA Stacking Implementation Plan

**Goal:** A Stacking choice that puts stacks of ticked LoRAs on the LoRA axis.
**Architecture:** A LoRA axis value becomes a tuple of LoraInfo; `core.stack_loras` builds the values. Grid drawing is untouched.
**Tech Stack:** Python, Gradio, unittest, Pillow.
**Spec:** docs/superpowers/specs/2027-01-01-lora-stacking-design.md
**Execution:** inline, in one session. No commits unless the user asks.

## Global Constraints
- Off is the default and matches today's output. The new argument of `run` goes last.
- Keep the uncommitted negative-strength changes.

## Review Focus
- Same file name in two folders: counted once in a stack.
- One ticked LoRA: one value for every choice.
- 9 LoRAs with Every combination: clear error, nothing generated.
- Long names: strength stays in the file name.
- Stacking without a LoRA axis: ignored, and the info line says so.

### Task 1: Core (`lora_xyz_core.py`, `tests/test_core.py`)
Produces: `STACK_OFF`, `STACK_ALL`, `STACK_BUILD`, `STACK_EVERY`, `STACKING`,
`stack_loras(loras, stacking) -> list[tuple]`, `stack_label(stack) -> str`, `short_stack_name(stack, room) -> str`.
- [x] Failing tests: values per choice, one LoRA, duplicates, 8 and 9 LoRAs, name shortening
- [x] Implement; `cell_loras` takes tuples from the LoRA axis; tests pass

### Task 2: Script (`scripts/lora_xyz_plot.py`, `tests/test_script.py`, `README.md`)
Consumes: Task 1 names.
- [x] Failing tests: prompts at equal strength, baseline rendered once, labels, file names, info line, 9 LoRAs refused
- [x] Implement: radio, `resolve_axes(..., stacking)`, labels, suffix, info line; README; all tests pass
