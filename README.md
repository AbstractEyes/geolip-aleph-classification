# geolip-aleph-classification

**The aleph classification bed.** Six substrates, one question: *can the geometric address do real
work in a vision network, or is it decoration?*

The answer this repo reached: an **87.23% CIFAR-10** network at **861,450 parameters** whose only
learned nonlinearity is the aleph read. No ReLU, no GELU, no activation module anywhere. The
codebooks that do the work are **1,536 parameters — 0.178% of the model**.

Results repo (evidence, anchors, figures): **[AbstractPhil/geolip-aleph-classification](https://huggingface.co/AbstractPhil/geolip-aleph-classification)**
Core library: **[amoe-lora](https://github.com/AbstractEyes/amoe-lora)** (the address, the adapter,
the laws, the checkpoint format).

---

## The ladder

Every bed failed for a reason that built the next one. Arms are parameter-matched, so a delta is
attributable to the read and nothing else.

| `input_mode` | what the aleph does | verdict |
|---|---|---|
| `linear` | reads one token = the whole image | `soft == none` — a **unigram**, nothing to bind |
| `trigram` | `byte_emb x3` per pixel | `soft == none` — per-token blocks make the model a **generalized additive model**; two pixels >2 raster steps apart never interact |
| `patch` | 2D patch ViT, mixer = the aleph router | mixing restored, still `soft == none` — Campaign Law 2 |
| `addr_conv` | the address re-weights a filter bank | **decorative** — a convex perturbation of a *mean*, sign-collapsed, and the 1×1 address is literally constant on grayscale |
| `conv_tokens` | conv stem → per-token **signed additive** read | read amplitude 0.10 vs 0.007 (14×) |
| **`antipode_conv`** | **the entire convolution IS the antipode read** | **the result** |

### Measured

| bed | arms (val acc) |
|---|---|
| MNIST 3L | `off` 94.44 → `none` 98.02 → `mag` 98.22 → `soft` 98.26 |
| CIFAR 3L / 10 ep | `off` 45.55 → `none` 54.76 → `soft` 54.91 → **`mag` 65.24** |
| CIFAR 3L / 40 ep, d=128 | **`mag` 76.57** @ 401,930 params |
| CIFAR 6L / 100 ep, cosine | **`mag` 87.23** @ 861,450 params |

Two findings worth stating plainly:

- **The magnitude read beats the signed read on natural images** (+10.3 at 3 layers). Contrast
  polarity is a nuisance variable — an edge and its inverse are the same edge. This is the
  scattering **modulus** `√(even² + odd²)` rediscovered from the antipodal read. MNIST hides it
  (consistent polarity ⇒ `soft ≈ mag`).
- **What the aleph contributes is a learned projective vector quantizer.** The read has perplexity
  14.0 of 64 atoms, `|cos(read, nearest atom)| = 0.964` — the representation *lies on the codebook* —
  and all 64 atoms stay alive. `|·|` makes the address RP³, not S³.

### Campaign Law 2, refined

The law says the address pays only where it parameterizes the predictive distribution. Measured
here: the address is **inert when bolted on** to a classifier (`linear`/`trigram`/`patch`, and the
earlier exp014/L-AR8 dial) and **load-bearing when it IS the operator** — `none`→`mag` is **+21.8
points**. A refinement of the law, not a contradiction.

---

## Install

```bash
pip install "geolip-aleph-classification[experiment] @ git+https://github.com/AbstractEyes/geolip-aleph-classification@main"
```

Every dependency is a *floor* Colab already satisfies, so pip reinstalls nothing binary and no
runtime restart is needed. `amoe-lora` comes in pinned to `@main` — the settled core.

## Run

```python
from geolip_aleph_classification import RunConfig, run_conv

cfg = RunConfig(
    dataset='cifar10', input_mode='antipode_conv',
    conv_channels=128, conv_layers=6, pool_every=2, downsample='stride',
    n_slots=32, k_addr=64, tau=0.1, lr_schedule='cosine',
    train_n=None, steps=int((50000/128)*100), batch=128,
)
rows = run_conv(cfg, seeds=(0,))     # arms auto: mag, soft, none, relu, off
```

From a terminal: `aleph-classify --antipode-conv --dataset cifar10`, `--smoke` for shapes/parse,
`--publish` to ship evidence to the hub.

## What's here

```
src/geolip_aleph_classification/
  model/     antipode_conv.py (AntipodeConv2d — the conv IS the read), addressed_conv.py
             (the cautionary filter-steering control), routed_attention.py, trunk.py, heads.py
  train/     conv_bed.py (the conv runner), loop.py, sweep.py, ledger.py, publish.py
  data/      registry -> loaders -> Bed
  diagnostics/  probes, vitals, plots — read-only instruments
experiments/TEST_ARRAY.md    the preregistered arms, none run yet
notebooks/                   the Colab notebook (install -> probe -> run -> publish)
```

## Discipline

Pure Adam, `weight_decay=0` (weight decay destroys the geometric harmonic). No BatchNorm or dropout
on the geometric path. **No global average pooling** — GAP collapsed a geometric encoder 70%→29%.
Every arm parameter-matched; *no champion if it is not actually using the alephs*. Smoke tests are
shapes/parse only — accuracy verdicts come from GPU runs, never from CI.

Apache-2.0.
