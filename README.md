# LoRA X/Y/Z Plot for Forge Neo

A script for [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) that combines the standard **X/Y/Z plot** with **LoRA Strength Grid**: every standard axis, plus **LoRA** and **LoRA strength** axes with a LoRA picker.

```
         CFG Scale: 4                     CFG Scale: 7            ← Z: any standard axis
              LoRA A   LoRA B                  LoRA A   LoRA B    ← X: LoRA
  No LoRA   │  img      img         No LoRA  │  img      img      ← optional baseline
  0.5       │  img      img         0.5      │  img      img      ← Y: LoRA strength
  1.0       │  img      img         1.0      │  img      img
```

## Install

**Extensions** → **Install from URL** → paste `https://github.com/MaxNazarov/forge-neo-lora-xyz-plot` → **Install**, then restart the WebUI. The built-in X/Y/Z plot script must be present, because the standard axes are read from it.

## How to use

1. In txt2img or img2img, choose **LoRA X/Y/Z Plot** in the **Script** menu.
2. Pick a type for each axis. The default is LoRA across and LoRA strength down.
3. Tick the LoRAs to test, and enter values for the other axes. The line below the axes shows how many generations will run.
4. Click **Generate**.

### LoRA axes

| Axes used | Result |
|---|---|
| LoRA + LoRA strength | each LoRA on its own (or stacked, see below), at each strength |
| LoRA only | each LoRA at **Strength when not on an axis**, or at its preferred weight if that is empty |
| LoRA strength only | all ticked LoRAs **together**, at the same strength |
| Neither | all ticked LoRAs together in every image. With none ticked, it works like the standard plot |

### Stacking

**Stacking** sets what the LoRA axis shows, so you can compare LoRAs on their own and on top of each other. With A, B and C ticked:

| Choice | LoRA axis |
|---|---|
| Off | A, B, C |
| Singles + all together | A, B, C, A + B + C |
| Build up | A, A + B, A + B + C |
| Every combination | A, B, C, A + B, A + C, B + C, A + B + C (up to 8 LoRAs) |

Every LoRA in a stack gets the same full strength: A + B at 0.5 is A at 0.5 and B at 0.5. Stacks follow the order of the LoRA list. If strength isn't on an axis and **Strength when not on an axis** is empty, each LoRA uses its own preferred weight.

### Number values

| Input | Result |
|---|---|
| `0.4, 0.7, 1.0` | a list |
| `1-5` | a range in steps of 1 |
| `0.2-1.0 (+0.2)` | a range with a step |
| `-2, -1, 0, 1, 2` | negative strengths, for slider LoRAs |
| `0-1 [5]` | a range split into 5 values |

## Options

| Option | What it does |
|---|---|
| **Add baseline (no LoRA)** | Adds a "No LoRA" value to the strength axis, or to the LoRA axis if strength isn't used. It is rendered once and reused for every LoRA. |
| **Add activation text** | Adds the LoRA's activation text after the tag. |
| **Row count** | Wraps the grid into rows when only X is used. |
| **Include sub images / sub grids** | Shows single images, and one grid per Z value. Shown sub grids are also saved. |
| **Add axis values to file names** | Saves single images as `...-LoRAname-Strength_0.7.png`. |
| **Keep -1 for seeds** | A new random seed for every image. |
| **Vary seeds for X / Y / Z** | A different seed for each value on that axis. |

## Notes

- Tags for the ticked LoRAs that are already in your prompt or hires prompt are removed first. Other LoRA tags stay. Tags inside saved styles are not removed.
- *Prompt S/R* and *Prompt order* run before the LoRA tag is added, so they don't see it.
- Batch count or batch size above 1 makes one grid per image.
- **Interrupt** still makes the grid. Missing or failed images are black.
- With *Add axis values to file names* on, the script saves the final images itself, so optional extra files (such as "before highres fix" copies) aren't saved.
- Slow axes such as checkpoints are changed as rarely as possible.
- LoRAs are listed from `--lora-dir`. Extra `--lora-dirs` folders aren't listed.

## Tests

`python -m unittest discover -s tests` (needs only Pillow)

## License

MIT. See [LICENSE](LICENSE). LoRA handling comes from LoRA Strength Grid, based on [Lora Queue Helper](https://github.com/Yinzo/sd-webui-Lora-queue-helper) by Yinzo.
