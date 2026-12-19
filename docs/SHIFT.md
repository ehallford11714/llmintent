# Advanced shift studies

`llmintent shift` measures how an intervention, prune, or input change moves a distribution. The 1.14 suite adds the advanced studies that the first shift release only sketched: faithfulness-gap geometry, dictionary realignment, difficulty-sparsity curves, Marchenko-Pastur tracking, length-matched pathway scores, concept-direction transfer, SAE feature recruitment, and autopsy under shift.

A shifted score is a diagnostic. It is not a mechanism claim. Every retained causal claim still needs an ablation or patch.

## What a shift study is for

A model can keep a high in-distribution score and still fail when the input law, the label law, or the active residual subspace changes. Shift studies ask four separate questions:

1. Did the **output law** move?
2. Did the **internal geometry** move?
3. Did an **explainer or circuit** stay faithful after that move?
4. Did a detector or probe **rank** the shifted examples in the intended direction?

Those questions can disagree. A large KL on logits does not prove that a sparse autoencoder is unfaithful. A useful feature set does not prove that distance-from-ID is a valid OOD ranking.

## Shift taxonomy

Classical shift is a change in the joint law \(P(X,Y)\). LLMIntent separates the two cases that matter for later interpretation:

| Kind | What changes | What stays | Typical LLM example |
|------|----------------|------------|---------------------|
| Covariate | \(P(X)\) | \(P(Y\mid X)\) | Same task, new wording, longer context, typos |
| Concept | \(P(Y\mid X)\) | maybe \(P(X)\) | The same prompt now requires a different answer or refusal rule |
| Mixed | both | neither cleanly | A new domain that also changes the decision rule |
| Label / prior | \(P(Y)\) | \(P(X\mid Y)\) | Class balance changes while examples stay familiar |

The suite plants both a covariate case and a concept case. In the covariate fixture the inputs move and an ID-trained linear probe still works. In the concept fixture the inputs stay put and the probe collapses. That split matters because importance weighting can repair a covariate shift and cannot repair a concept shift.

Anchor: *A Unified View of Distribution Shift*, arXiv:2611.40336.

## Output-law impact

The first layer of the suite still compares baseline and intervened outputs:

- mean KL, Jensen-Shannon, and total variation
- top-1 flip rate
- top-\(k\) rank overlap
- layer impact profile, with the peak-KL layer reported separately

These numbers answer only question 1. They say that the output distribution moved. They do not say which residual, head, or dictionary feature caused the move.

On the current fixture, a planted logit swap produces mean KL \(0.387\), total variation \(0.359\), and a top-1 flip rate \(0.781\). Rank-3 overlap falls to \(0.813\).

## Geometry-Adaptive Explainer and the faithfulness gap

Dictionary explainers such as sparse autoencoders and transcoders are trained on in-distribution activations. Under OOD inputs the model can rotate the subspace it actually uses. The ID dictionary then reconstructs the wrong directions even if its sparse codes still look tidy.

GAE formalizes that mismatch as the **faithfulness gap**

\[
\Delta(\Pi_{\mathrm{dec}})=\|\Pi_{\mathrm{OOD}}-\Pi_{\mathrm{dec}}\|_F,
\]

where \(\Pi_{\mathrm{OOD}}\) is the projector onto the top-\(r\) eigenvectors of the OOD second-moment matrix \(M_{\mathrm{OOD}}=\mathbb{E}[hh^\top]\), and \(\Pi_{\mathrm{dec}}\) is the projector onto the explainer subspace.

Two bounds make the gap useful:

- If the ID eigengap \(\gamma_{\mathrm{ID}}=\lambda_r(M_{\mathrm{ID}})-\lambda_{r+1}(M_{\mathrm{ID}})\) is positive, then \(\Delta(\Pi_{\mathrm{ID}})\le (2/\gamma_{\mathrm{ID}})\|M_{\mathrm{OOD}}-M_{\mathrm{ID}}\|_F\).
- Excess OOD projection loss is controlled by \(\Delta(\Pi_{\mathrm{dec}})^2\). Closing the gap is therefore the quantity an adaptation method should target.

GAE Step 1 rotates the ID dictionary onto the estimated OOD-active subspace by orthogonal Procrustes, keeping the encoder and the sparse codes fixed. Step 2, a ridge decoder refit, is not required for the gap measurement and is not run in the current suite.

What LLMIntent reports:

- second-moment shift \(\|M_{\mathrm{OOD}}-M_{\mathrm{ID}}\|_F\)
- ID and OOD eigengaps
- faithfulness gap of the ID dictionary
- the Davis-Kahan style upper bound
- OOD projection loss of the active subspace versus the explainer
- gap and projection loss after Step 1 realignment

On the current fixture the ID dictionary sits on axes \(0..2\) and the OOD cloud sits on axes \(3..5\). The faithfulness gap is \(1.922\). Excess projection loss is \(10.59\). After Step 1 the gap falls to numerical zero and OOD projection loss falls from \(14.40\) to \(3.81\). The reported gap bound is loose (\(77.9\)) because the fixture eigengap is small; a loose bound is still a valid upper bound, not a precise forecast.

Principal angles between ID and OOD subspaces remain in the report as a cheaper rotation proxy. On the older 8-d fixture the mean principal angle is \(1.152\) radians and subspace overlap is \(0.404\).

Limits:

- A closed faithfulness gap restores subspace alignment. It does not prove that individual decoder directions kept their original semantics.
- The encoder is frozen, so the same inputs keep the same sparse codes. Causal effects can still change because the decoder directions moved.
- The suite uses a planted dictionary, not a public SAE on Qwen or Glimmer.

Anchor: Geometry-Adaptive Explainer, arXiv:2605.21849.

## Harder inputs, sparser last states

Jin et al. find a dataset-level regularity: as task difficulty rises, last-hidden-state activations become sparser. The effect is noisy on single examples and consistent across MATH difficulty, distractor count, knowledge conflict, and context length. Their interpretation is familiarity: mastered patterns recruit dense distributed codes; unfamiliar or harder inputs stay concentrated.

LLMIntent now reports three complementary sparsity statistics on each difficulty level:

- **Hoyer sparsity**, \(0\) for a dense uniform vector and \(1\) for a one-hot vector
- **Top-10% energy**, the share of squared mass in the largest coordinates
- **Effective rank**, \(\exp(H(p))/d\) on the coordinate energy distribution; lower means more concentrated

The harder-is-sparser check requires Hoyer and top-10% energy to rise and effective rank to fall from the easiest level to the hardest.

Current fixture:

| Level | Hoyer | Top-10% energy | Effective rank |
|-------|-------|----------------|----------------|
| 0, easier | 0.252 | 0.469 | 0.520 |
| 1 | 0.323 | 0.584 | 0.416 |
| 2, harder | 0.442 | 0.741 | 0.258 |

The older binary comparison remains: ID Hoyer \(0.279\) versus a one-hot OOD cloud at Hoyer \(1.0\). That one-hot cloud is an extreme constructed shift, not a difficulty curve. Use the graded curve when the question is “does sparsity track difficulty?”

Limits:

- Sparsity is a correlate of difficulty and familiarity. It is not a causal difficulty meter.
- Last-layer sparsity is the paper’s most stable readout. Intermediate layers can be weaker.
- Chain-of-thought prompting made the published sparsity trends less stable than implicit answering.

Anchor: *Farther the Shift, Sparser the Representation*, arXiv:2603.03415, NeurIPS 2026.

## Two pathways, then the revision

arXiv:2605.00269v1 proposed a two-pathway account of OOD processing:

- **Embedding pathway.** Captures what the text is about. Strong when OOD text uses distinctive vocabulary, as in many spam or hate-speech sets.
- **Processing trajectory.** Captures how hidden states evolve across layers. Strong when OOD text shares vocabulary with normal text but has unusual structure or intent, as in jailbreaks.

The relative power of the two pathways was claimed to follow a vocabulary-transparency spectrum. LLMIntent still reports sliced-Wasserstein movement on an embedding cloud and on a trajectory cloud, and names the larger movement as the dominant pathway. On the current fixture the processing shift is \(1.439\) and the topic shift is \(0.873\), so the fixture is trajectory-dominant.

The same arXiv record was later revised as *Useful Features, Backward Scores* (v2, October 2026). That revision keeps the trajectory features and adds two warnings that the first LLMIntent shift release did not implement:

1. **Length confound.** Several white-box OOD scores correlate with sequence length. After length matching, apparently strong AUROC can fall to chance. On the published Spam development set, Input-D\(^2\)H fell from \(0.919\) to \(0.530\).
2. **Backward ranking.** Features that separate classes can still produce a distance score that ranks the designated OOD class as *less* anomalous. On length-matched HateSpeech, a labeled linear readout reached AUROC \(0.644\) while ID-distance ranking reached \(0.444\). The OOD group can have a farther center and a tighter spread, so many OOD points sit closer to the ID mean than ID points do.

LLMIntent now runs both checks:

- Length-matched AUROC bins ID and OOD scores by a nuisance length and recomputes AUROC inside shared bins.
- Ranking direction reports AUROC of a predefined “larger distance = more OOD” score and flags a backward ranking when AUROC \(< 0.5\).

Current fixture:

- Raw length-confounded AUROC: \(0.932\)
- Length-matched AUROC: \(0.497\)
- Backward-ranking AUROC on a farther-but-tighter OOD cloud: \(0.160\)

A two-pathway report that omits these checks can treat a length artifact or a reversed distance score as evidence of OOD processing.

Limits:

- The suite uses planted clouds, not Qwen trajectories.
- Length matching changes the evaluated population. It is a control, not a causal length intervention.
- Trajectory features can remain informative for classification after the distance ranking fails.

## EigenTrack and the Marchenko-Pastur null

EigenTrack treats the covariance spectrum of hidden activations as a compact signature of representation geometry. Factual or in-distribution generation tends to show low-rank spikes. Hallucination or OOD drift is hypothesized to move the spectrum toward a noise-like bulk.

The null is the Marchenko-Pastur law for a sample covariance with aspect ratio \(q=d/N\):

\[
\lambda_{\pm}=\sigma^2(1\pm\sqrt{q})^2.
\]

Eigenvalues that persist above \(\lambda_+\) are spikes, the finite-sample signature of the BBP phase transition. LLMIntent reports:

- spectral entropy, spectral gap, and participation ratio, as before
- Marchenko-Pastur KL and a CDF Wasserstein proxy
- spike count above the MP edge
- leading eigenvalue

On the current fixture the structured ID cloud has one spike above the MP edge. An isotropic noise cloud of the same shape has zero spikes. MP KL stays high on both because the histogram comparison is coarse at \(d=8\), \(N=40\); spike count is the more readable statistic at this size.

Limits:

- EigenTrack’s published detector also streams these features through a recurrent classifier over a sliding window. LLMIntent currently reports the spectral features, not that trained detector.
- LayerNorm makes the MP null more plausible, but a spike is still a structure diagnostic, not a hallucination label.
- Small fixture matrices are far from the asymptotic regime of the published LLaMA/Qwen runs.

Anchor: EigenTrack, arXiv:2509.15735.

## CARE: shared concept directions under environment shift

A linear concept direction fit in one prompt style, dataset, or group often fails in another. CARE treats those contexts as environments and splits each concept direction into:

- a **shared** direction \(w_0\), common across environments
- an **environment residual** \(w_z^\perp\), orthogonal to the shared direction

CARE(S) uses only the shared direction and is the transfer object. CARE(C) adds the residual when the environment is known. Invariance-only methods can erase residual structure that still carries the concept.

LLMIntent estimates the shared axis as the mean of unit environment directions and reports residual norms. The current three-environment fixture has shared alignment \(0.982\) and mean residual norm \(0.172\), so the shared axis is the transferable part.

Limits:

- The suite uses planted directions, not refusal or toxicity probes on a live model.
- A transferable shared direction is still a correlate until it is patched or ablated.
- If environments encode the concept in genuinely different subspaces, the residual is the finding, not a nuisance to discard.

Anchor: CARE, NeurIPS 2026.

## SAE feature recruitment under OOD

Suresh et al. recast sparse autoencoders as a microscope on the boundary of a model’s internal regime. OOD inputs, including typos and jailbreaks, recruit more unique SAE features. On their toy GPT-2 residual stream, moving from clean TinyStories prompts to fully typo-corrupted prompts recruited nearly \(30\%\) more features. The extra features are treated as a mechanistic OOD signal, not as proof that those features are the failure mechanism.

LLMIntent counts unique active features and mean active features per example, then reports the OOD/ID recruitment ratio. The current fixture doubles unique features from \(4\) to \(8\).

Limits:

- Recruitment can rise because the dictionary is incomplete, because the input is novel, or because the model is using spurious features. The count alone does not separate those cases.
- Public SAE loads on the 5090 remain a hardware-gated follow-up, not part of this fixture suite.

Anchor: *At the Edge of Understanding*, ICML 2026.

## Autopsy under shift

Autopsy prunes weights and scores the kept circuit in isolation. Autopsy under shift asks a further question: after the same OOD move, does the isolated kept circuit survive as well as the full model?

The suite now scores a planted sparse readout, not hardcoded accuracies:

| Condition | Full model | Kept circuit | Reading |
|-----------|------------|--------------|---------|
| ID | 1.000 | 1.000 | The prune was sufficient on the training law |
| Nuisance OOD, unused axes moved | 1.000 | 1.000 | The kept circuit survives a shift that does not touch the planted readout |
| Causal OOD, planted axes replaced | 0.344 | 0.359 | Both collapse together; the kept circuit is not uniquely fragile |

`survives_shift` means the kept OOD score is at least \(90\%\) of the full-model OOD score. On the causal fixture both scores are low, so the kept circuit “survives” only in the relative sense. Absolute OOD accuracy still has to be reported. A circuit that is sufficient on ID and equally broken on OOD is a different finding from a circuit that is uniquely brittle.

The attached intervention is the magnitude prune plus isolated scoring under ID, nuisance OOD, and causal OOD.

## Recommended protocol

1. Name the shift: covariate, concept, mixed, or an intervention on the intact model.
2. Measure output-law impact: KL, JS, TV, flip rate, rank overlap.
3. If internals are available, measure geometry: subspace rotation, faithfulness gap, sparsity profile, Marchenko-Pastur spikes.
4. If the question is OOD detection, split embedding versus trajectory scores, then length-match and check ranking direction.
5. If a dictionary or concept direction will be reused OOD, measure the faithfulness gap or the CARE residual before trusting the ID object.
6. If a circuit was extracted by autopsy or surgery, rerun the kept circuit on the same shift as the full model.
7. Attach an ablation or patch before writing a causal claim.

## What these studies do not prove

- A moved distribution is not a recovered mechanism.
- A closed faithfulness gap is not semantic identity of SAE features.
- Higher sparsity is not a causal explanation of difficulty.
- A dominant pathway is not a detector until length and ranking checks pass.
- Extra SAE features are not automatically the OOD failure mode.
- Fixture numbers are controlled demonstrations. They are not measurements on Qwen 27B or Glimmer 1.5.

## CLI, Python, and MCP

```powershell
llmintent shift
```

```python
from llmintent.shift import run_shift_suite, faithfulness_gap, gae_realign
report = run_shift_suite()
```

MCP tool: `li_shift`. Dedicated agent: `shift`.

Schema: `llmintent.shift/v2`.

## Proposed next studies

1. Run the faithfulness gap and GAE Step 1 on a public SAE or transcoder loaded on the 5090, using ID and OOD residual clouds from Qwen 27B.
2. Measure last-token Hoyer, top-10% energy, and effective rank on a graded Qwen difficulty set, with and without chain-of-thought.
3. Extract embedding and trajectory scores from local Qwen forwards, then repeat the published length-match and backward-ranking checks.
4. Fit CARE shared and residual refusal directions on two prompt environments and patch each piece separately.
5. After autopsy of an intention or withhold circuit, rerun kept versus full scores on a wording shift and a label-rule shift.
6. Keep Glimmer forwards deferred until that runtime is explicitly turned back on.
