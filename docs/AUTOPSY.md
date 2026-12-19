# Autopsy: surgical weight pruning and isolated study

Autopsy is the LLMIntent surgical technique for cutting weights and then studying the kept circuit and the excised tissue **in isolation**.

Surgery is the prune. Autopsy is the post-cut examination.

## Why this is not ordinary ablation

Ablating a residual or a head asks whether the intact model still works without that part. Autopsy asks a stricter pair of questions:

1. **Sufficiency.** If only the kept weights remain, does the isolated circuit still do the task?
2. **Necessity.** If only the excised weights remain, does that leftover tissue fail the task?

A random mask of the same size is the control. If random pruning works as well as targeted pruning, the cut was not surgical.

## Research anchors

| Work | What autopsy takes |
|------|---------------------|
| Gao et al., *Weight-sparse transformers have interpretable circuits*, ICML 2026 | Prune to a small circuit; test sufficiency and necessity after mean/zero ablation of deleted nodes |
| DiscoGP, EMNLP 2025 | Keep a sparse weight-and-edge skeleton that preserves a capability |
| SCALPEL, arXiv:2601.07411 | Remove one capability while leaving others intact |
| Hatefi et al., arXiv:2506.13727 | Attribution chooses the cut; the remaining model is then tested |
| HAP, arXiv:2510.03282 | Attribution proposes a subgraph; pruning extracts a faithful circuit |
| Csordas et al., *Break It Down*, 2023 | Ablate a modular subnetwork and ask whether other subnetworks still work |

## Protocol

1. Score weights by magnitude or attribution.
2. Keep the top fraction; zero the rest. That is the surgery.
3. Run the task on the **kept** weights alone.
4. Run the task on the **excised** weights alone.
5. Repeat with a random mask of the same keep fraction.
6. Report sufficiency, necessity, and the random control.
7. Attach the ablation to any scientist claim.

## What autopsy does not prove

- Zero pruning can create a new lottery-ticket solution rather than reveal the original mechanism.
- Self-repair can make a necessity test look null.
- A sparse circuit that matches behavior can still be unfaithful to the intact computation.
- Isolated study is a surgical finding, not a complete explanation.

## CLI and MCP

```powershell
llmintent autopsy
```

MCP tool: `li_autopsy`.

## Proposed next studies

1. Run autopsy on Qwen 27B FFN up-projections for intention versus withhold, and compare kept versus excised next-token margins.
2. Combine autopsy with CoAx: after cutting the primary circuit, ask whether a backup subnetwork still repairs the answer.
3. Combine autopsy with context restoration: score the isolated circuit in the intact context and in a resampled context.
4. On the 5090, autopsy a public SAE decoder: keep dominant features, excise the rest, and remeasure reconstruction and task margin.
5. Do not treat a successful isolated circuit as a closed mechanism until sufficiency, necessity, and the random control all hold.
6. After a successful ID autopsy, rerun the kept circuit under the same OOD move as the full model. Report absolute OOD scores as well as the relative `survives_shift` flag. See [`SHIFT.md`](SHIFT.md).
