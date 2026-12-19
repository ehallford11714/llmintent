# Muse Glimmer 1.5 weight anatomy

LLMIntent 1.9.1 read the local INT4 GGUF and SVD-mapped every FFN up-projection.

| Item | Value |
|------|--------|
| Suite key | `glimmer:1.5` |
| HF id | `meta-models/Muse-Glimmer-1.5-30B` |
| Local weights | `C:\Users\ehall\models\Muse-Glimmer-1.5-30B-GGUF\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |
| Layers | 52 |
| Hidden | 6656 |
| FFN up | `(19968, 6656)` |
| Unembed | `(202048, 6656)` |
| Source | weights only (no activation forward) |
| Runtime | 985.5 s on RTX 5090 Laptop CUDA SVD |
| Qwen 3.8 27B | kept |

## What the weights associated

Most layers produced multilingual BPE pieces (Cyrillic, CJK, German, Vietnamese, …) that did not clear the English intent-catalogue floor. That is an unidentified association, not a missing weight read.

Layers with a catalogue hit:

- L11, L13, L31, L34, L36 — `inquire` 1.00
- L45 — `atlas.causal_logic` 1.00, with token `because`

These scores are token-projection candidates from FFN SVD → unembed. They are unvalidated.

## Artifacts

- `anatomy.json` — full per-layer intent scores and tokens
- `anatomy.md` — table and complete graph

```python
from llmintent.anatomy import Anatomy
Anatomy.from_pretrained("glimmer:1.5")
```
