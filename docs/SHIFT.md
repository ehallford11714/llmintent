# Distribution impact and shift studies

`llmintent shift` measures how an intervention or input change moves a distribution.

## What it reports

- KL, Jensen-Shannon, and total variation between baseline and intervened outputs
- Top-1 flip rate
- Residual sparsity, spectral entropy, and spectral gap
- Principal-angle rotation between in-distribution and OOD subspaces
- Topic versus processing pathway shift
- Top-k rank stability
- Layer impact profile
- Autopsy under shift: whether the isolated kept circuit survives the same OOD move as the full model

## Research anchors

- Geometry-Adaptive Explainer, arXiv:2605.21849
- Farther the Shift, Sparser the Representation, arXiv:2603.03415
- Two-pathway OOD processing, arXiv:2605.00269
- EigenTrack, arXiv:2509.15735

A shifted score is a diagnostic. It is not a mechanism claim.

MCP tool: `li_shift`.
