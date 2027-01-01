# LoRA stacking: short design

Status: approved

## Why
See how LoRAs behave on top of each other, with the same strength applied to each one, next to the same LoRAs on their own.

## Goal
One new **Stacking** choice that sets what the LoRA axis shows. For ticked LoRAs A, B, C:

| Choice | LoRA axis values |
|---|---|
| Off (default) | A, B, C (same as today) |
| Singles + all together | A, B, C, A + B + C |
| Build up | A, A + B, A + B + C |
| Every combination | A, B, C, A + B, A + C, B + C, A + B + C |

## Not included
Different strengths within one stack, typed sets, custom stacking order, automatic strength reduction for larger stacks.

## Approaches
1. **Stacking choice on the LoRA axis (picked by the user).** One control and no typing. Sets can't be hand-picked.
2. A separate axis with typed sets (`A+B, A+C`). Exact control, but long names to type and typos stop the run.

## Behaviour
Decided by the user: the same strength applies to every LoRA in a stack.

Builder's calls:
- The control is a radio in the LoRAs section, next to the strength and tag position settings.
- Each strength axis value applies in full to every LoRA in the stack: A + B at 0.5 is A at 0.5 and B at 0.5.
- With no strength axis, "Strength when not on an axis" applies to every LoRA. If it is empty, each LoRA uses its preferred weight, as today. The info line says so when stacking is on, because strengths may then differ.
- Order is the picker's order, which also decides Build up.
- Repeated values are dropped: one ticked LoRA always gives one value.
- Files with the same name in two ticked folders count once when stacking is on.
- Without a LoRA axis the choice has no effect, and the info line says it is ignored.
- The baseline is unchanged: one "No LoRA" render, reused across the axis.
- Activation text is added for every LoRA in the stack, if that option is on.
- Grid labels read `A + B`. In file names, long stack names are shortened so that other axis values, such as strength, are not cut off.
- The existing limits apply. Every combination allows up to 8 LoRAs (255 values); 9 is refused with a clear message before anything is generated.
- The new script argument goes last and defaults to Off, so existing API calls keep working.

## Changes
- `lora_xyz_core.py`: build the stacks; a LoRA axis value becomes a group of one or more LoRAs.
- `scripts/lora_xyz_plot.py`: the radio, labels, info line and file names.
- `README.md`: document the choices.
- Uncommitted negative-strength changes stay as they are.

## Tests
Values for each choice, one LoRA, the limit, strength and weights in prompts, baseline reuse, labels and file names, the info line, and Off matching today's output.
