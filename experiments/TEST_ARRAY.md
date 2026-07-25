# TEST ARRAY — preregistered, 2026-07-24

The code is **ready for array testing**. Everything below is written down *before* it runs, so a
result cannot be reinterpreted after the fact. Nothing in this table has been run except where the
status says so.

Standing conditions for every cell: arms parameter-matched, pure Adam `wd=0`, no BN/dropout on the
geometric path, no GAP, seed 0 unless stated, ledger + verdict table shipped to
`AbstractPhil/geolip-aleph-classification`.

## The arms

| # | arm / knob | the question it answers | expectation (preregistered) | status |
|---|---|---|---|---|
| A1 | `relu` | Is it *geometry*, or would **any** nonlinearity do? Same net, `out(relu(query(x)))` instead of the read. | If `relu ≈ mag`, the architecture is doing the work and the geometry is a peer, not a win. This is the claim's decisive control. | **built**, queued in the live 5-arm run |
| A2 | `frozen` | Is it the **learned** codebook, or any fixed quantizer? Random codebook, never trained. | If `frozen ≈ mag`, the +21.8 is *quantization*, not *learned* quantization. | **NOT BUILT** — highest-value gap |
| A3 | `tau` ∈ {0.05, 0.1, 0.3, 1.0} | How discrete should the bottleneck be? Measured atom perplexity 5.8 / 14.0 / 40.7 / 50.5 of 64. | Non-monotone with an optimum near the current 0.1; hard tau should starve non-winners (the rich-get-richer law). | knob live, never swept |
| A4 | `downsample` `stride` vs `maxpool` | Does removing max-pool (a non-geometric nonlinearity) cost accuracy? | Roughly neutral; `stride` restores "the antipode is the only nonlinearity" **and** is 1.6× faster (1,680 vs 2,688 read positions). | **built** |
| A5 | generative / masked-recon (`objective="generate"`) | Law 2 proper: the address parameterizes the **output** distribution. | This is where the *signed* read should finally beat `mag` — `soft` bpb < `mag` bpb. | built, never run |
| A6 | matched-param ReLU-CNN | External baseline outside this architecture. | ~91% (ResNet-20 class) — tells us the real headroom above 87.23. | not built |
| A7 | seeds ≥ 3 | Every number on record is seed 0. | ±0.3–0.5 acc spread; any claim under that is noise. | — |

## Open questions this array does not answer

- **`soft` vs `mag` is depth-dependent.** At 3 layers `mag` beat `soft` by +10.3; at 6 layers with
  cosine, `soft` ran *ahead* at matched steps. If that holds, the sign pays once the network is deep
  enough to use it — which would change the modulus story. Needs both arms to completion at 6L.
- **The 6L `mag` run converged and overfits** (train 98.1 / val 87.2, gap +0.45 CE). Remaining
  headroom there is regularization (mixup/cutout), not more steps.
- **Cost.** The read materializes `u` as `(B, n_slots, H, W, K)` — 1.07 GB for one block at 32×32,
  ~8.5 GB across a 6-layer net. The sinh/cosh identity (`exp(-m)` cancels exactly) would roughly
  halve it and is not built.

## Known faults carried into this repo

1. **Max-pool broke the purity claim.** `pool_every>1` inserted 3 `F.max_pool2d` calls while the
   claim "the antipode is the only nonlinearity" was still being stated. True at 3 layers (0
   max-pools), false at 6. A4 fixes it; until A4 is the default, state the claim with the caveat.
2. Every accuracy number on record is **seed 0**.
3. The `addr_conv` bed is retained deliberately as a **cautionary control**, not a candidate: its
   address is a convex re-weighting of a filter mean, sign-collapsed, and constant on grayscale.
