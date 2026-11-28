# CYTOS / Astros

Parameter-efficient adaptation for Keras models.  `AstroMod` freezes a
pretrained backbone and replaces selected `Dense`/`Conv` layers with an exact
copy plus learnable context-driven gates.  After training, `collapse()` folds
the gates back into ordinary layers so deployment needs no adapter code.

## New: context-memory gating

Setting `memory > 0` replaces the plain gate MLP with a small attention bank:

1. The context (input summary, previous activation, or both) is projected to a
   `hidden`-dimensional query.
2. The query retrieves a soft mixture of `memory` learned prototype slots.
3. Each slot stores an input gate, an output gate, and optionally a bias shift.
4. The retrieved gates modulate the frozen layer.

All gate values start at identity (`2 * sigmoid(0) = 1`, shift `= 0`), so the
adapted model initially behaves exactly like the original model.  `mem_reg`
adds orthogonality between slot keys and an entropy bonus on the batch-averaged
retrieval weights (load balancing), which discourages all examples from routing
to a single slot.  `slot_noise > 0` initializes the slot values with small
random noise instead of zeros; the model then starts near, not exactly at,
identity.

This is useful when one backbone must handle several regimes (tasks, domains,
or styles): instead of training a separate adapter per regime, the model can
learn a few reusable context slots and route between them.

## Quick start

```python
import keras as k
from src.astrocyte import AstroMod

base = k.applications.vgg16.VGG16(weights="imagenet", include_top=False)
# ... attach a Dense head and train `base` normally ...

adaptive = AstroMod.adapt(
    pre=base,
    outputs=10,
    task="classification",
    target="fc2",          # layer name, index, or list of either
    ctx="both",            # input | prev | both | grid | all
    memory=8,              # 0 falls back to a plain gate MLP
    mem_reg=1e-4,
    sides="ab",
    where="weights",
)
adaptive.fit(x_train, y_train, validation_split=0.2)

# Deployable model: gates averaged/folded into normal layers.
plain = AstroMod.collapse(adaptive, base, x_calibration)
```

`AstroMod.adapt()` preserves Functional graph topology (residual branches and
layers after the head are kept) and works with built Sequential models by
converting them to Functional form.  Only the gates and new head are
trainable; the pretrained layers are frozen.

## Main options

| Option | Meaning |
| --- | --- |
| `target` | Layer index/name or list of them; defaults to last weighted layer before head |
| `ctx` | `input`, `prev`, `both`, `grid`, `all` |
| `sides` | `b` = output gate only, `ab` = input + output gates |
| `where` | `weights` = gate before activation, `outputs` = gate after activation |
| `memory` | Number of context slots; `0` uses a plain MLP gate |
| `mem_reg` | Orthogonality/load-balancing regularisation for the slots |
| `slot_noise` | Std of the random slot-value init; `0` keeps the exact identity start |
| `domain` | Tie gate values across groups of channels |
| `experts` | Older MoE-style router (mutually exclusive with `memory`) |
| `demod` | StyleGAN-style weight demodulation (requires `where="weights"`) |
| `side` | Additive learned bias shift |
| `train_base` | Also fine-tune the wrapped kernel (off by default) |

## Fast Stanford Dogs run

`test/stanford_dogs_fast.py` reuses the rebuilt VGG `block4_pool` feature cache
and its saved labels, pools the maps once into avg+max descriptors, and trains
only a shallow standardized head.  The original `train_128.npy` is unreliable
after ~1400 rows, so the runner uses `train_128_fixed.npy` instead.

```bash
python test/build_dogs_cache.py        # first-time extraction, if needed
python test/resume_dogs_cache.py       # resume from the last completed batch
python test/stanford_dogs_fast.py
```

Requirements: the Kaggle dataset and the Keras VGG16 ImageNet weights must be
cached.  CPU-only is fine.

## Research harness

`test/multi_domain.py` compares a frozen base, head-only training, full
fine-tuning, LoRA, FiLM, the plain gate MLP and memory gating.  A backbone is
pretrained on one domain and adapted on a mixture of four.  `--data synthetic`
uses a different labelling rule per domain; `--data mnist` uses MNIST rotated by
0/90/180/270 degrees.

```bash
python test/multi_domain.py --seeds 5 --epochs 30
python test/multi_domain.py --data mnist --seeds 3 --epochs 10
```

Every trained method gets the same learning-rate search (`--lrs`), chosen on a
held-out validation split.  It prints a line per seed and method as it runs.
The full run needs a few GB of free RAM; a first attempt was killed by low
system memory.

Related helpers: `AstroMod.routing()` returns the slot weights (used for the
routing-purity metric), and `AstroMod.collapse_slots()` collapses once per
top-routed slot and returns the per-slot plain models plus a router function.

### Results so far (preliminary)

The tuned, validation-selected run above was started but never completed.  The
numbers below come from earlier runs in which only memory had its learning rate
varied, and that choice was made on test accuracy.  Treat them as indicative.

Synthetic, 5 seeds, every method at lr 1e-3 (chance 0.333):

| Method | Accuracy | Trainable params |
| --- | --- | --- |
| base | 0.468 | 0 |
| head | 0.543 | 51 |
| lora | 0.856 | 219 |
| film | 0.948 | 755 |
| gate (MLP) | 0.941 | 517 |
| memory | 0.675 | 339 |
| full | 0.959 | 931 |

Memory-only sweep, 3 seeds: at lr 1e-3 memory scores 0.63-0.66, at lr 1e-2 it
scores 0.93-0.94 for every `slot_noise` tried (0, 0.1, 0.5), so the learning
rate mattered and `slot_noise` did not, within seed noise.

MNIST (rotated digits), 2 seeds, 5 epochs, lr 1e-3 except where noted:

| Method | Accuracy | Trainable params |
| --- | --- | --- |
| base | 0.365 | 0 |
| head | 0.522 | 650 |
| lora | 0.662 | 4,298 |
| gate (MLP) | 0.671 | 15,138 |
| memory | 0.560 | 10,610 |
| memory (lr 1e-2, slot_noise 0.1) | 0.709 | 10,610 |
| film | 0.854 | 201,610 |
| full | 0.877 | 109,386 |

What these runs do and do not show:

- A plain gate MLP and FiLM both work well on the synthetic task.  Memory
  gating matches them only after its learning rate is raised; baselines were not
  re-tuned at that rate, so there is no evidence yet that memory beats them.
- `collapse()` averages the gates over a calibration set and loses most of the
  gain (about 0.55 on synthetic, 0.57 on MNIST for memory).  `collapse_slots()`
  recovers most of it (about 0.88-0.89 synthetic, 0.70 MNIST) but deploys one
  model per slot plus a router, not a single plain model.
- Slots only partly track the domain: routing purity was 0.41-0.66 against a
  chance level of 0.25.
- All experiments are synthetic or rotated MNIST, use tiny MLPs, and use few
  seeds; parameter counts are not matched (FiLM on MNIST is far larger).

## Caveats

This is a research/engineering prototype.  The memory gating is motivated by
contextual modulation ideas, but no paper claims are made here.  The results
above are preliminary; finish the tuned comparison, add seeds, and match
parameter counts before making claims.
