"""Read transformer weights from a local GGUF checkpoint.

Muse Glimmer 1.5 ships locally as INT4 GGUF. Anatomy only needs FFN
up-projections and the unembedding matrix, so this loader dequantizes
those tensors on demand and never runs a forward pass.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

ENV_GLIMMER_GGUF = "LLMINTENT_GLIMMER_GGUF"
DEFAULT_GLIMMER_DIR = Path.home() / "models" / "Muse-Glimmer-1.5-30B-GGUF"
_SKIP_NAME_PARTS = ("mmproj", "dflash", "draft")


def _gpt2_unicode_to_bytes() -> dict[int, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return {c: b for b, c in zip(bs, cs)}


_GPT2_U2B = _gpt2_unicode_to_bytes()


def repair_token(text: str) -> str:
    """Decode a GPT-2 / byte-level BPE piece back to UTF-8 text."""
    if not isinstance(text, str):
        text = str(text)
    try:
        raw = bytes(_GPT2_U2B[ord(ch)] for ch in text)
        return raw.decode("utf-8")
    except (KeyError, UnicodeDecodeError, ValueError):
        try:
            return text.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return text


def _is_windows_drive(path: str) -> bool:
    return len(path) >= 2 and path[1] == ":" and path[0].isalpha()


def looks_like_gguf_target(model_name: str) -> bool:
    """True when ``model_name`` should be served from a local GGUF file."""
    raw = (model_name or "").strip()
    if not raw:
        return False
    lowered = raw.lower().replace("\\", "/")
    if lowered.endswith(".gguf"):
        return True
    if "muse-glimmer" in lowered or "muse_glimmer" in lowered:
        return True
    if lowered in {"glimmer", "glimmer:1.5", "glimmer:30b", "glimmer:medium"}:
        return True
    if lowered.startswith("glimmer:"):
        return True
    path = Path(raw)
    if path.exists() and path.is_dir() and _pick_gguf_in_dir(path) is not None:
        return "glimmer" in lowered or any(path.glob("*.gguf"))
    return False


def _pick_gguf_in_dir(directory: Path) -> Path | None:
    files = [p for p in directory.glob("*.gguf") if p.is_file()]
    usable = [
        p
        for p in files
        if not any(part in p.name.lower() for part in _SKIP_NAME_PARTS)
    ]
    pool = usable or files
    if not pool:
        return None
    return max(pool, key=lambda p: p.stat().st_size)


def glimmer_search_roots() -> list[Path]:
    roots: list[Path] = []
    env = os.environ.get(ENV_GLIMMER_GGUF, "").strip()
    if env:
        roots.append(Path(env))
    roots.extend(
        [
            DEFAULT_GLIMMER_DIR,
            Path(r"C:\Users\ehall\models\Muse-Glimmer-1.5-30B-GGUF"),
            Path.cwd() / "models" / "Muse-Glimmer-1.5-30B-GGUF",
            Path.cwd() / "Muse-Glimmer-1.5-30B-GGUF",
        ]
    )
    seen: set[str] = set()
    out: list[Path] = []
    for root in roots:
        key = str(root)
        if key in seen:
            continue
        seen.add(key)
        out.append(root)
    return out


def resolve_gguf_path(model_name: str) -> Path | None:
    """Return a readable GGUF path for ``model_name``, or None if not a GGUF target."""
    raw = (model_name or "").strip()
    if not raw:
        return None
    path = Path(raw)
    if path.is_file() and path.suffix.lower() == ".gguf":
        return path
    if path.is_dir():
        picked = _pick_gguf_in_dir(path)
        if picked is not None:
            return picked
    if not looks_like_gguf_target(raw):
        return None
    for root in glimmer_search_roots():
        if root.is_file() and root.suffix.lower() == ".gguf":
            return root
        if root.is_dir():
            picked = _pick_gguf_in_dir(root)
            if picked is not None:
                return picked
    return None


def _require_gguf():
    try:
        from gguf import GGUFReader, dequantize
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Reading GGUF weights needs the gguf package. Install with: pip install gguf"
        ) from exc
    return GGUFReader, dequantize


def _tensor_map(reader: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tensor in reader.tensors:
        name = tensor.name
        if isinstance(name, bytes):
            name = name.decode("utf-8")
        out[str(name)] = tensor
    return out


def _field_contents(reader: Any, key: str) -> Any:
    field = reader.fields.get(key)
    if field is None:
        return None
    try:
        return field.contents()
    except Exception:
        return None


def _as_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, (list, tuple)) and value:
        value = value[0]
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class GGUFTokenizer:
    """Minimal decoder over GGUF ``tokenizer.ggml.tokens``."""

    def __init__(self, tokens: list[str], *, bos_id: int | None = None, eos_id: int | None = None):
        self.tokens = tokens
        self.bos_token_id = bos_id
        self.eos_token_id = eos_id
        self.pad_token = None
        self.eos_token = tokens[eos_id] if eos_id is not None and 0 <= eos_id < len(tokens) else None
        self.vocab_size = len(tokens)

    def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        if isinstance(ids, int):
            ids = [ids]
        pieces: list[str] = []
        for raw in ids:
            tid = int(raw)
            if tid < 0 or tid >= len(self.tokens):
                continue
            piece = self.tokens[tid]
            if skip_special_tokens and piece.startswith("<|") and piece.endswith("|>"):
                continue
            pieces.append(repair_token(piece))
        text = "".join(pieces)
        return text.replace("▁", " ")

    def convert_ids_to_tokens(self, ids: Any) -> list[str]:
        if isinstance(ids, int):
            ids = [ids]
        return [self.tokens[int(i)] for i in ids if 0 <= int(i) < len(self.tokens)]


class _LazyWeight:
    def __init__(self, getter: Callable[[], torch.Tensor], shape: tuple[int, ...]):
        self._getter = getter
        self._shape = shape

    @property
    def data(self) -> torch.Tensor:
        return self._getter()

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")


class _Proj:
    def __init__(self, getter: Callable[[], torch.Tensor], shape: tuple[int, ...]):
        self.weight = _LazyWeight(getter, shape)


class _MLP:
    def __init__(self, up: _Proj):
        self.up_proj = up


class _Layer:
    def __init__(self, mlp: _MLP):
        self.mlp = mlp


class _Inner:
    def __init__(self, layers: list[_Layer]):
        self.layers = layers


@dataclass
class _Config:
    hidden_size: int
    num_hidden_layers: int
    vocab_size: int
    intermediate_size: int
    model_type: str = "muse_glimmer"


class GGUFCausalModel:
    """Duck-typed causal LM exposing layers / lm_head for weight anatomy."""

    def __init__(
        self,
        *,
        layers: list[_Layer],
        lm_head: _Proj,
        embed: _Proj | None,
        config: _Config,
    ):
        self.model = _Inner(layers)
        self.lm_head = lm_head
        self._embed = embed
        self.config = config

    def eval(self) -> "GGUFCausalModel":
        return self

    def to(self, *_args: Any, **_kwargs: Any) -> "GGUFCausalModel":
        return self

    def parameters(self):
        return iter(())

    def get_input_embeddings(self) -> _Proj | None:
        return self._embed


class GGUFWeightStore:
    """Lazy dequantizer for one GGUF file. Keeps unembed + one FFN in RAM."""

    def __init__(self, path: Path):
        GGUFReader, dequantize = _require_gguf()
        self.path = Path(path)
        self.reader = GGUFReader(str(self.path))
        self._dequantize = dequantize
        self.tensors = _tensor_map(self.reader)
        self._unembed: torch.Tensor | None = None
        self._embed: torch.Tensor | None = None
        self._ffn: torch.Tensor | None = None
        self._ffn_name: str | None = None

    def has(self, name: str) -> bool:
        return name in self.tensors

    def shape(self, name: str) -> tuple[int, ...]:
        tensor = self.tensors[name]
        # GGUF stores ne[0] as the innermost dim; reverse to PyTorch layout.
        dims = tuple(int(x) for x in tensor.shape)
        if len(dims) >= 2:
            return tuple(reversed(dims))
        return dims

    def dequant(self, name: str) -> torch.Tensor:
        tensor = self.tensors[name]
        array = self._dequantize(tensor.data, tensor.tensor_type)
        arr = np.asarray(array, dtype=np.float32)
        expected = self.shape(name)
        if arr.shape != expected and arr.size == int(np.prod(expected)):
            arr = arr.reshape(expected)
        if arr.ndim == 2 and arr.shape != expected and arr.T.shape == expected:
            arr = arr.T
        return torch.from_numpy(np.ascontiguousarray(arr))

    def unembed(self) -> torch.Tensor:
        if self._unembed is None:
            name = "output.weight" if self.has("output.weight") else "token_embd.weight"
            print(f"llmintent: dequantizing {name} from {self.path.name}", file=sys.stderr, flush=True)
            self._unembed = self.dequant(name)
        return self._unembed

    def embed(self) -> torch.Tensor:
        if self._embed is None:
            self._embed = self.dequant("token_embd.weight")
        return self._embed

    def ffn_up(self, layer: int) -> torch.Tensor:
        name = f"blk.{layer}.ffn_up.weight"
        if name not in self.tensors:
            name = f"blk.{layer}.ffn_gate.weight"
        if self._ffn_name != name:
            self._ffn = self.dequant(name)
            self._ffn_name = name
        assert self._ffn is not None
        return self._ffn

    def n_layers(self) -> int:
        n = 0
        while self.has(f"blk.{n}.ffn_up.weight") or self.has(f"blk.{n}.ffn_gate.weight"):
            n += 1
        if n:
            return n
        meta = _as_int(_field_contents(self.reader, "llama.block_count"))
        if meta:
            return meta
        return _as_int(_field_contents(self.reader, "muse_glimmer.block_count"))


def _load_tokens(reader: Any) -> list[str]:
    raw = _field_contents(reader, "tokenizer.ggml.tokens")
    if not raw:
        raise RuntimeError("GGUF is missing tokenizer.ggml.tokens")
    tokens: list[str] = []
    for item in raw:
        if isinstance(item, bytes):
            try:
                text = item.decode("utf-8")
            except UnicodeDecodeError:
                text = item.decode("latin-1")
        else:
            text = str(item)
        tokens.append(text)
    return tokens


def load_gguf_bundle(path: str | Path, *, name: str | None = None):
    """Build a weights-only :class:`~llmintent.models.ModelBundle` from GGUF."""
    from llmintent.models import ModelBundle

    gguf_path = Path(path)
    store = GGUFWeightStore(gguf_path)
    n_layers = store.n_layers()
    if n_layers <= 0:
        raise RuntimeError(f"No transformer FFN blocks found in {gguf_path}")

    tokens = _load_tokens(store.reader)
    bos_id = _as_int(_field_contents(store.reader, "tokenizer.ggml.bos_token_id"), default=-1)
    eos_id = _as_int(_field_contents(store.reader, "tokenizer.ggml.eos_token_id"), default=-1)
    tokenizer = GGUFTokenizer(
        tokens,
        bos_id=bos_id if bos_id >= 0 else None,
        eos_id=eos_id if eos_id >= 0 else None,
    )

    sample_up = store.shape(
        "blk.0.ffn_up.weight" if store.has("blk.0.ffn_up.weight") else "blk.0.ffn_gate.weight"
    )
    hidden = int(sample_up[-1]) if sample_up else 0
    intermediate = int(sample_up[0]) if sample_up else 0
    unembed_name = "output.weight" if store.has("output.weight") else "token_embd.weight"
    unembed_shape = store.shape(unembed_name)
    vocab = int(unembed_shape[0]) if unembed_shape else len(tokens)
    if hidden <= 0 and unembed_shape:
        hidden = int(unembed_shape[-1])

    layers = []
    for i in range(n_layers):
        up_name = f"blk.{i}.ffn_up.weight" if store.has(f"blk.{i}.ffn_up.weight") else f"blk.{i}.ffn_gate.weight"
        shape = store.shape(up_name)
        layers.append(
            _Layer(
                _MLP(
                    _Proj(lambda idx=i: store.ffn_up(idx), shape),
                )
            )
        )

    embed = None
    if store.has("token_embd.weight"):
        embed = _Proj(store.embed, store.shape("token_embd.weight"))

    config = _Config(
        hidden_size=hidden,
        num_hidden_layers=n_layers,
        vocab_size=vocab,
        intermediate_size=intermediate,
    )
    model = GGUFCausalModel(
        layers=layers,
        lm_head=_Proj(store.unembed, unembed_shape),
        embed=embed,
        config=config,
    )
    model._gguf_store = store  # keep reader alive
    return ModelBundle(
        name=name or str(gguf_path),
        tokenizer=tokenizer,
        model=model,
        device=torch.device("cpu"),
        is_causal=True,
        num_layers=n_layers,
        weights_only=True,
    )


def try_load_gguf_bundle(model_name: str, *, device: str | None = None):
    """Return a GGUF bundle when ``model_name`` points at local GGUF weights."""
    _ = device  # GGUF anatomy stays on CPU; llama-server may already occupy the GPU.
    path = resolve_gguf_path(model_name)
    if path is None:
        if looks_like_gguf_target(model_name):
            searched = ", ".join(str(p) for p in glimmer_search_roots())
            raise FileNotFoundError(
                f"No GGUF weights found for {model_name!r}. "
                f"Set {ENV_GLIMMER_GGUF} or place Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf under {searched}."
            )
        return None
    return load_gguf_bundle(path, name=model_name)
