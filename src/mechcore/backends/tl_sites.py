"""Resolve MechCore sites against the actual TransformerLens hook registry.

A block's legacy names are meaningful aliases on TransformerBridge. For example,
on a post-norm model hook_attn_out can point *after* the branch's final norm.
Never replace such an alias with a guessed module output. Unfamiliar hooks can
still be addressed as whole tensors by their exact registered names.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from numbers import Integral
from typing import Any

from mechcore.core.node import NodeRef


@dataclass(frozen=True)
class Site:
    """A registered hook and its axes on a full, batched activation.

    For attention scores and patterns, token selects the query position.
    For K and V, index selects a physical KV head, including on GQA models.
    Bounds are checked against the activation itself, never cfg.n_heads.
    """

    name: str
    token_axis: int | None
    index_axis: int | None
    rank: int | None
    canonical_name: str
    required_flag: str | None = None
    enabled: bool = True
    head_shape: tuple[int, int] | None = None

    def view(self, tensor: Any) -> Any:
        """View a batched native hook in the coordinates of this address."""
        self.validate(tensor)
        if self.head_shape is None:
            return tensor
        heads, width = self.head_shape
        if tensor.shape[2] * tensor.shape[3] != heads * width:
            raise ValueError(
                f"{self.name} width does not match {heads} heads of width {width}"
            )
        return tensor.reshape(*tensor.shape[:2], heads, width)

    def validate(self, tensor: Any) -> None:
        """Reject unexpected layouts before a head or neuron can hit the wrong axis."""
        if self.rank is not None and getattr(tensor, "ndim", None) != self.rank:
            raise ValueError(
                f"{self.name} expects a rank-{self.rank} batched activation, "
                f"got shape {getattr(tensor, 'shape', None)}"
            )
        if (
            self.token_axis is not None
            and not -tensor.ndim < self.token_axis < tensor.ndim
        ):
            raise ValueError(
                f"{self.name} declares an invalid position axis {self.token_axis}"
            )
        if self.token_axis == 0:
            raise ValueError(f"{self.name} declares the batch axis as a position axis")


# Only add a fallback where the canonical name is unambiguous. In particular,
# ln2.hook_in is not resid_mid on a parallel block, and mlp.in.hook_out is
# not mlp.hook_pre on a gated MLP.
_GLOBAL = {
    "embed": {
        "output": ("hook_embed", "embed.hook_out"),
        "input": ("embed.hook_in",),
        "position": ("hook_pos_embed", "pos_embed.hook_out"),
    },
    "unembed": {
        "input": ("unembed.hook_in",),
        "output": ("hook_unembed", "unembed.hook_out"),
        "logits": ("hook_unembed", "unembed.hook_out"),
    },
}
_BLOCK = {
    "residual": {
        "input": ("hook_resid_pre", "hook_in"),
        "pre": ("hook_resid_pre", "hook_in"),
        "mid": ("hook_resid_mid",),
        "post": ("hook_resid_post", "hook_out"),
        "output": ("hook_resid_post", "hook_out"),
    },
    "attention": {
        "input": ("hook_attn_in", "attn.hook_attn_in"),
        "output": ("hook_attn_out",),
        **{k: (f"attn.hook_{k}", f"attn.{k}.hook_out") for k in ("q", "k", "v")},
        **{
            k: (f"hook_{k}", f"attn.hook_{k}")
            for k in ("q_input", "k_input", "v_input")
        },
        **{
            k: (f"attn.hook_{k}",)
            for k in ("rot_q", "rot_k", "result", "pattern", "attn_scores")
        },
        "scores": ("attn.hook_attn_scores",),
        "z": ("attn.hook_z", "attn.o.hook_in"),
        "head_output": ("attn.hook_z", "attn.o.hook_in"),
    },
    "mlp": {
        "input": ("hook_mlp_in",),
        "output": ("hook_mlp_out",),
        **{k: (f"mlp.hook_{k}",) for k in ("pre", "pre_linear", "mid")},
        "post": ("mlp.hook_post", "mlp.out.hook_in"),
    },
}
_GATES = {
    "hook_result": "use_attn_result",
    "hook_attn_in": "use_attn_in",
    "hook_mlp_in": "use_hook_mlp_in",
    **{f"hook_{k}_input": "use_split_qkv_input" for k in ("q", "k", "v")},
}


def _names(node: NodeRef) -> tuple[str, ...]:
    if node.expert is not None or node.step is not None or node.modality is not None:
        raise ValueError(
            "The NodeRef adapter does not implement expert, step or modality selectors"
        )
    for field in ("index", "token", "layer"):
        value = getattr(node, field)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, Integral)
        ):
            raise TypeError(f"{field} must be an integer")
    comp, sub, tensor = node.component, node.subcomponent, node.tensor
    if node.path is not None or comp == "custom":
        if not (
            comp == "custom"
            and node.path
            and node.layer is None
            and sub is None
            and tensor == "output"
        ):
            raise ValueError(
                "Use NodeRef(component='custom', path=...) for an exact hook name"
            )
        return (node.path,)

    if comp == "attention" and (
        sub == "head" or (sub is None and node.index is not None)
    ):
        if tensor == "output":
            tensor = "z"
    elif comp == "mlp" and sub == "neuron":
        if tensor == "output":
            tensor = "post"
        if tensor not in ("pre", "pre_linear", "mid", "post"):
            raise ValueError(
                "A neuron selector requires an MLP intermediate activation"
            )
    elif sub is not None:
        if tensor != "output" or sub == "output":
            raise ValueError(f"Conflicting subcomponent {sub!r} and tensor {tensor!r}")
        tensor = sub

    if comp in _GLOBAL:
        if node.layer is not None:
            raise ValueError(f"{comp} is a global hook and does not take a layer")
        prefix, table = "", _GLOBAL[comp]
    elif comp in _BLOCK:
        if node.layer is None or node.layer < 0:
            raise ValueError(f"{comp} requires a nonnegative layer")
        prefix, table = f"blocks.{node.layer}.", _BLOCK[comp]
    else:
        raise ValueError(f"Unsupported TransformerLens component {comp!r}")
    if tensor not in table:
        raise ValueError(
            f"Unsupported {comp} tensor {tensor!r}. Choose from {sorted(table)}"
        )
    return tuple(prefix + name for name in table[tensor])


def _layout(name: str) -> tuple[int | None, int | None, int | None]:
    """Return (token_axis, index_axis, rank). No inference from tensor sizes."""
    if name in {"embed.hook_in", "pos_embed.hook_in", "hook_tokens"}:
        return 1, None, 2
    if name in {
        "hook_embed",
        "hook_pos_embed",
        "hook_unembed",
        "embed.hook_out",
        "embed_ln.hook_out",
        "pos_embed.hook_out",
        "unembed.hook_in",
        "unembed.hook_out",
    }:
        return 1, 2, 3
    suffix = re.sub(r"^blocks\.\d+\.", "", name)
    if re.fullmatch(
        r"ln(?:[12](?:_post)?|_final)\.hook_(?:in|out|normalized|scale)", suffix
    ):
        return 1, None if suffix.endswith("_scale") else 2, 3
    if name == suffix:
        return None, None, None
    if suffix in {"attn.hook_pattern", "attn.hook_attn_scores"}:
        return 2, 1, 4
    if suffix in {
        "attn.hook_q",
        "attn.hook_k",
        "attn.hook_v",
        "attn.hook_rot_q",
        "attn.hook_rot_k",
        "attn.hook_z",
        "attn.hook_result",
        "attn.q.hook_out",
        "attn.k.hook_out",
        "attn.v.hook_out",
        "attn.o.hook_in",
    } or re.fullmatch(r"(?:attn\.)?hook_(?:[qkv]_input|attn_in)", suffix):
        return 1, 2, 4
    if suffix in {
        "hook_in",
        "hook_out",
        "hook_resid_pre",
        "hook_resid_mid",
        "hook_resid_post",
        "mlp.hook_pre",
        "mlp.hook_mid",
        "mlp.hook_post",
        "mlp.hook_pre_linear",
        "mlp.in.hook_out",
        "mlp.gate.hook_out",
        "mlp.out.hook_in",
    }:
        return 1, 2, 3
    if suffix in {
        "hook_attn_out",
        "hook_mlp_in",
        "hook_mlp_out",
        "mlp.hook_in",
        "mlp.in.hook_in",
        "mlp.gate.hook_in",
        "mlp.out.hook_out",
        "attn.hook_hidden_states",
        "mlp.hook_out",
        "attn.hook_in",
        "attn.hook_out",
        "attn.q.hook_in",
        "attn.k.hook_in",
        "attn.v.hook_in",
        "attn.o.hook_out",
    }:
        return 1, None, 3
    return None, None, None


def _registry(model: Any) -> Mapping[str, Any]:
    hooks = getattr(model, "hook_dict", None)
    if not isinstance(hooks, Mapping):
        raise TypeError("Expected a TransformerLens model with a hook_dict mapping")
    return hooks


def _site(model: Any, hooks: Mapping[str, Any], name: str) -> Site:
    hook = hooks[name]
    canonical = getattr(hook, "name", None)
    if not isinstance(canonical, str) or hooks.get(canonical) is not hook:
        canonical = name
    flag = _GATES.get(canonical.rsplit(".", 1)[-1])
    enabled = flag is None or bool(getattr(getattr(model, "cfg", None), flag, True))
    layout = _layout(name)
    # On sparse layers, TL aliases MLP pre/post to the input/output of
    # the *whole* block. These do not expose an intermediate neuron axis.
    if layout[2] is None or canonical.endswith((".mlp.hook_in", ".mlp.hook_out")):
        layout = _layout(canonical)
    # The gate projection of a dense SwiGLU MLP and the router of a sparse
    # MLP can share a name. A router may collapse batch and tokens together.
    if getattr(hook, "tokens_flattened", False) and ".mlp.dense_" not in canonical:
        return Site(name, None, None, None, canonical, flag, enabled)
    token, index, rank = layout
    # TransformerBridge marks exceptions to its usual batch, position, head
    # layout. For example, DeepSeek MLA Q/K/V are batch, head, position, width.
    pos_dim = getattr(hook, "pos_dim", None)
    if isinstance(pos_dim, int):
        token = pos_dim + rank if rank is not None and pos_dim < 0 else pos_dim
        if rank == 4 and token in (1, 2):
            index = 3 - token
        elif rank is not None and token != 1:
            # Shape semantics are unknown for other nonstandard layouts.
            token, index = None, None
    # DeepSeek MLA concatenates weighted values by physical head before
    # the output projection. TL 4.5 can split this width by the *rotary*
    # dimension instead. Use only the bound attention's explicit metadata.
    physical = None
    z = re.fullmatch(r"blocks\.(\d+)\.attn\.(?:hook_z|o\.hook_in)", name)
    if z and f"blocks.{z[1]}.attn.hook_kv_latent" in hooks:
        blocks = getattr(model, "blocks", ())
        layer = int(z[1])
        attn = getattr(blocks[layer], "attn", None) if layer < len(blocks) else None
        heads = getattr(attn, "num_heads", None)
        width = getattr(attn, "v_head_dim", None)
        if all(isinstance(n, int) and n > 0 for n in (heads, width)) and token == 1:
            physical = (heads, width)
        else:
            index = None
    return Site(name, token, index, rank, canonical, flag, enabled, physical)


def available_sites(model: Any) -> tuple[Site, ...]:
    """List registrations. An enabled hook can still be bypassed by a model's forward path."""
    hooks = _registry(model)
    return tuple(_site(model, hooks, name) for name in sorted(hooks))


def resolve_site(model: Any, node: NodeRef | str) -> Site:
    """Resolve a structured address or exact hook name without changing model config."""
    if not isinstance(node, (str, NodeRef)):
        raise TypeError("Expected a NodeRef or an exact TransformerLens hook name")
    names = (node,) if isinstance(node, str) else _names(node)
    hooks = _registry(model)
    name = next((candidate for candidate in names if candidate in hooks), None)
    if name is None:
        raise KeyError(
            f"No registered hook for {names[0]!r}. Inspect available_sites(model)"
        )
    site = _site(model, hooks, name)
    # Exact hook names request native TL shapes. Address a physical MLA head
    # as NodeRef(layer=..., component="attention", tensor="z", index=...).
    if site.head_shape is not None and (
        isinstance(node, str) or node.component == "custom"
    ):
        site = replace(site, head_shape=None, index_axis=None)
    if not site.enabled:
        raise ValueError(
            f"{name} is disabled. Call model.set_{site.required_flag}(True) first"
        )
    if isinstance(node, NodeRef):
        if node.subcomponent == "neuron" and site.index_axis is None:
            raise ValueError(f"{name} does not expose an MLP neuron axis")
        if node.token is not None and site.token_axis is None:
            raise ValueError(f"No known token axis for {name}")
        if node.index is not None and site.index_axis is None:
            raise ValueError(f"No known head, neuron or feature index axis for {name}")
    return site
