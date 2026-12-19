# Anatomy

**Model:** `meta-models/Muse-Glimmer-1.5-30B`  
**Layers:** 52 · **source:** `weights`  
**Prompt:** (structural weights only)  

## How each layer is responsible

| Layer | Band | Responsible for |
|------:|------|-----------------|
| 0 | sensory | — |
| 1 | sensory | — |
| 2 | sensory | — |
| 3 | sensory | — |
| 4 | sensory | — |
| 5 | sensory | — |
| 6 | sensory | — |
| 7 | sensory | — |
| 8 | sensory | — |
| 9 | sensory | — |
| 10 | sensory | — |
| 11 | sensory | `inquire` 1.00 |
| 12 | sensory | — |
| 13 | sensory | `inquire` 1.00 |
| 14 | sensory | — |
| 15 | sensory | — |
| 16 | sensory | — |
| 17 | sensory | — |
| 18 | central | — |
| 19 | central | — |
| 20 | central | — |
| 21 | central | — |
| 22 | central | — |
| 23 | central | — |
| 24 | central | — |
| 25 | central | — |
| 26 | central | — |
| 27 | central | — |
| 28 | central | — |
| 29 | central | — |
| 30 | central | — |
| 31 | central | `inquire` 1.00 |
| 32 | central | — |
| 33 | central | — |
| 34 | central | `inquire` 1.00 |
| 35 | central | — |
| 36 | central | `inquire` 1.00 |
| 37 | motor | — |
| 38 | motor | — |
| 39 | motor | — |
| 40 | motor | — |
| 41 | motor | — |
| 42 | motor | — |
| 43 | motor | — |
| 44 | motor | — |
| 45 | motor | `atlas.causal_logic` 1.00 |
| 46 | motor | — |
| 47 | motor | — |
| 48 | motor | — |
| 49 | motor | — |
| 50 | motor | — |
| 51 | motor | — |

## Complete graph

108 nodes, 74 edges.

```mermaid
flowchart LR
  n_atlas_descending["atlas.descending"]
  n_atlas_motor["atlas.motor"]
  n_atlas_descending -->|connectome_prior| n_atlas_motor
  n_atlas_vision["atlas.vision"]
  n_atlas_vision -->|connectome_prior| n_atlas_descending
  n_atlas_olfactory["atlas.olfactory"]
  n_atlas_valence["atlas.valence"]
  n_atlas_olfactory -->|connectome_prior| n_atlas_valence
  n_atlas_workspace["atlas.workspace"]
  n_atlas_workspace -->|connectome_prior| n_atlas_descending
  n_atlas_associative["atlas.associative"]
  n_atlas_olfactory -->|connectome_prior| n_atlas_associative
  n_atlas_associative -->|connectome_prior| n_atlas_workspace
  n_atlas_vision -->|connectome_prior| n_atlas_workspace
  n_atlas_causal_logic["atlas.causal_logic"]
  n_atlas_causal_logic -->|connectome_prior| n_atlas_descending
  n_atlas_gustatory["atlas.gustatory"]
  n_atlas_gustatory -->|connectome_prior| n_atlas_motor
  n_atlas_auditory["atlas.auditory"]
  n_atlas_auditory -->|connectome_prior| n_atlas_workspace
  n_atlas_auditory -->|connectome_prior| n_atlas_descending
  n_atlas_valence -->|connectome_prior| n_atlas_workspace
  n_atlas_causal_logic -->|connectome_prior| n_atlas_workspace
  n_atlas_valence -->|connectome_prior| n_atlas_descending
  n_atlas_somatosensory["atlas.somatosensory"]
  n_atlas_somatosensory -->|connectome_prior| n_atlas_workspace
  n_atlas_somatosensory -->|connectome_prior| n_atlas_motor
  n_L0["L0"]
  n_L1["L1"]
  n_L0 -->|stream| n_L1
  n_L2["L2"]
  n_L1 -->|stream| n_L2
  n_L3["L3"]
  n_L2 -->|stream| n_L3
  n_L4["L4"]
  n_L3 -->|stream| n_L4
  n_L5["L5"]
  n_L4 -->|stream| n_L5
  n_L6["L6"]
  n_L5 -->|stream| n_L6
  n_L7["L7"]
  n_L6 -->|stream| n_L7
  n_L8["L8"]
  n_L7 -->|stream| n_L8
  n_L9["L9"]
  n_L8 -->|stream| n_L9
  n_L10["L10"]
  n_L9 -->|stream| n_L10
  n_L11["L11"]
  n_L10 -->|stream| n_L11
  n_L12["L12"]
  n_L11 -->|stream| n_L12
  n_L13["L13"]
  n_L12 -->|stream| n_L13
  n_L14["L14"]
  n_L13 -->|stream| n_L14
  n_L15["L15"]
  n_L14 -->|stream| n_L15
  n_L16["L16"]
  n_L15 -->|stream| n_L16
  n_L17["L17"]
  n_L16 -->|stream| n_L17
  n_L18["L18"]
  n_L17 -->|stream| n_L18
  n_L19["L19"]
  n_L18 -->|stream| n_L19
  n_L20["L20"]
  n_L19 -->|stream| n_L20
  n_L21["L21"]
  n_L20 -->|stream| n_L21
  n_L22["L22"]
  n_L21 -->|stream| n_L22
  n_L23["L23"]
  n_L22 -->|stream| n_L23
  n_L24["L24"]
  n_L23 -->|stream| n_L24
  n_L25["L25"]
  n_L24 -->|stream| n_L25
  n_L26["L26"]
  n_L25 -->|stream| n_L26
  n_L27["L27"]
  n_L26 -->|stream| n_L27
  n_L28["L28"]
  n_L27 -->|stream| n_L28
  n_L29["L29"]
  n_L28 -->|stream| n_L29
  n_L30["L30"]
  n_L29 -->|stream| n_L30
  n_L31["L31"]
  n_L30 -->|stream| n_L31
  n_L32["L32"]
  n_L31 -->|stream| n_L32
  n_L33["L33"]
  n_L32 -->|stream| n_L33
  n_L34["L34"]
  n_L33 -->|stream| n_L34
  n_L35["L35"]
  n_L34 -->|stream| n_L35
  n_L36["L36"]
  n_L35 -->|stream| n_L36
  n_L37["L37"]
  n_L36 -->|stream| n_L37
  n_L38["L38"]
  n_L37 -->|stream| n_L38
  n_L39["L39"]
  n_L38 -->|stream| n_L39
  n_L40["L40"]
  n_L39 -->|stream| n_L40
  n_L41["L41"]
  n_L40 -->|stream| n_L41
  n_L42["L42"]
  n_L41 -->|stream| n_L42
  n_L43["L43"]
  n_L42 -->|stream| n_L43
  n_L44["L44"]
  n_L43 -->|stream| n_L44
  n_L45["L45"]
  n_L44 -->|stream| n_L45
  n_L46["L46"]
  n_L45 -->|stream| n_L46
  n_L47["L47"]
  n_L46 -->|stream| n_L47
  n_L48["L48"]
  n_L47 -->|stream| n_L48
  n_L49["L49"]
  n_L48 -->|stream| n_L49
  n_L50["L50"]
  n_L49 -->|stream| n_L50
  n_L51["L51"]
  n_L50 -->|stream| n_L51
  n_inquire["inquire"]
  n_L11 -->|responsible| n_inquire
  n_L13 -->|responsible| n_inquire
  n_L31 -->|responsible| n_inquire
  n_L34 -->|responsible| n_inquire
  n_L36 -->|responsible| n_inquire
  n_L45 -->|responsible| n_atlas_causal_logic
  n_inquire -->|cascade| n_atlas_causal_logic
```

## Caveats
- Anatomy from FFN weights of `meta-models/Muse-Glimmer-1.5-30B` (52 layers).
- Each layer's association is SVD-unembed tokens scored on the intent catalogue (unvalidated).
- Graph = literature-prior connectome ∪ residual stream ∪ co-responsibility ∪ cascade.
- Depth bands are an optional prior, not a discovered organization.
- Not a claim the weights contain fly neuropils.
