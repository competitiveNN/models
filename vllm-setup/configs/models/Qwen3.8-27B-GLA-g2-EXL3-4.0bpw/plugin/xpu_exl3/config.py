"""vLLM quantization config for the EXL3 (ExLlamaV3) format on Intel XPU."""

from __future__ import annotations

import json
import os
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from xpu_exl3 import env as _env

logger = init_logger(__name__)

# Codebook ids, matching exllamav3's `cb` template parameter.
CB_3INST = 0
CB_MCG = 1
CB_MUL1 = 2

_DEBUG = bool(_env.getenv("XPU_EXL3_DEBUG_NAMES"))
_resolved: list[str] = []
_unresolved: list[str] = []

_WRAPPER_SEGMENTS = frozenset({"model", "language_model"})


def _normalize(name: str) -> str:
    return ".".join(p for p in name.split(".") if p not in _WRAPPER_SEGMENTS)


class Exl3ModuleInfo:
    """Static description of one EXL3-quantized tensor from the checkpoint."""

    __slots__ = ("name", "in_features", "out_features", "bits", "cb", "cb_mult", "has_bias")

    def __init__(self, name, in_features, out_features, bits, cb, cb_mult, has_bias):
        self.name = name
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.cb = cb
        self.cb_mult = cb_mult
        self.has_bias = has_bias

    def __repr__(self):
        return (
            f"Exl3ModuleInfo({self.name}, {self.in_features}x{self.out_features}, "
            f"bits={self.bits}, cb={self.cb})"
        )


# Layers left alone by online quantization.
_ONLINE_EXCLUDE = ("lm_head", "gate", "router", "e_score_correction", "shared_head")


def _is_online_excluded(prefix: str) -> bool:
    tail = prefix.rsplit(".", 1)[-1]
    # lm_head is always left unquantized (bf16).
    if "lm_head" in prefix:
        return True
    # "gate" (MoE router) must be an exact segment, not a prefix of gate_proj.
    if tail == "gate":
        return True
    # Other exclusions: exact or dotted (e.g. router.foo).
    if tail in ("router", "e_score_correction", "shared_head"):
        return True
    if any(tail.startswith(e + ".") for e in ("router", "e_score_correction", "shared_head")):
        return True
    return False


@register_quantization_config("exl3")
class Exl3Config(QuantizationConfig):
    """EXL3 trellis quantization for Intel XPU."""

    def __init__(self, full_config: dict[str, Any]):
        super().__init__()
        self.full_config = full_config
        self.version = full_config.get("version", "unknown")
        self.default_bits = full_config.get("bits")
        self.codebook_name = full_config.get("codebook", "mul1")

        self.extra_packed_mapping: dict[str, list[str]] = {}
        raw = full_config.get("packed_modules_mapping")
        env_raw = _env.getenv("XPU_EXL3_PACKED_MAPPING")
        if env_raw:
            try:
                parsed = json.loads(env_raw)
                if isinstance(parsed, dict):
                    raw = {**(raw if isinstance(raw, dict) else {}), **parsed}
            except ValueError as e:
                logger.warning("EXL3: XPU_EXL3_PACKED_MAPPING is not valid JSON "
                               "(%s); ignoring it", e)
        if isinstance(raw, dict):
            for k, v in raw.items():
                if isinstance(k, str) and isinstance(v, (list, tuple)) \
                        and all(isinstance(x, str) for x in v):
                    self.extra_packed_mapping[k] = list(v)

        storage = full_config.get("tensor_storage")
        if not storage:
            full_config = self._merge_tensor_storage(full_config)
            self.full_config = full_config
            storage = full_config.get("tensor_storage")
        if not storage:
            raise ValueError(
                "EXL3: could not find `tensor_storage`. xpu-exl3 needs the full "
                "`quantization_config.json` written by exllamav3 (the copy inlined "
                "into config.json is only a summary). Pass it explicitly with "
                "--hf-overrides '{\"quantization_config_file\": \"/path/to/"
                "quantization_config.json\"}' if it is not next to the weights."
            )
        self.modules: dict[str, Exl3ModuleInfo] = {}
        for name, entry in storage.items():
            info = self._parse_module(name, entry)
            if info is not None:
                self.modules[name] = info

        self.modules_norm: dict[str, Exl3ModuleInfo] = {}
        for name, info in self.modules.items():
            key = _normalize(name)
            if key in self.modules_norm:
                logger.warning(
                    "EXL3: normalized name collision on %r (%s vs %s); "
                    "falling back to exact matching for these.",
                    key, self.modules_norm[key].name, name,
                )
                self.modules_norm[key] = None
            else:
                self.modules_norm[key] = info

        recovered = self._augment_from_checkpoint()

        logger.info(
            "EXL3: %d quantized tensors (format v%s, codebook=%s)%s",
            len(self.modules),
            self.version,
            self.codebook_name,
            f", {recovered} recovered from checkpoint headers" if recovered else "",
        )

    @staticmethod
    def _parse_module(name: str, entry: dict) -> Exl3ModuleInfo | None:
        if entry.get("quant_format") != "exl3":
            return None
        tensors = entry.get("stored_tensors", {})
        trellis = tensors.get(f"{name}.trellis")
        if trellis is None:
            return None
        k_tiles, n_tiles, packed = trellis["shape"]
        bits = packed // 16

        if f"{name}.mul1" in tensors:
            cb, cb_mult = CB_MUL1, entry.get("mul1_multiplier", 0)
        elif f"{name}.mcg" in tensors:
            cb, cb_mult = CB_MCG, entry.get("mcg_multiplier", 0)
        else:
            cb, cb_mult = CB_3INST, 0

        return Exl3ModuleInfo(
            name=name,
            in_features=k_tiles * 16,
            out_features=n_tiles * 16,
            bits=bits,
            cb=cb,
            cb_mult=cb_mult,
            has_bias=f"{name}.bias" in tensors,
        )

    _model_path_hint: str | None = None

    @classmethod
    def _merge_tensor_storage(cls, config: dict[str, Any]) -> dict[str, Any]:
        raw = cls._load_config_file(cls._model_path_hint)
        if raw is None:
            return config
        merged = dict(raw)
        merged.update({k: v for k, v in config.items() if k != "tensor_storage"})
        return merged

    @staticmethod
    def _load_config_file(model_path: str | None) -> dict[str, Any] | None:
        if not model_path:
            return None
        fname = "quantization_config.json"
        try:
            if os.path.isdir(model_path):
                path = os.path.join(model_path, fname)
                if not os.path.exists(path):
                    return None
                with open(path) as f:
                    return json.load(f)
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(repo_id=model_path, filename=fname)
            with open(path) as f:
                return json.load(f)
        except Exception as e:
            logger.warning("EXL3: could not load %s from %s: %s", fname, model_path, e)
            return None

    @classmethod
    def from_config_file(cls, path: str) -> "Exl3Config":
        with open(path) as f:
            return cls(json.load(f))

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant, hf_config=None):
        if hf_config is not None:
            path = getattr(hf_config, "_name_or_path", None)
            if path:
                cls._model_path_hint = path
        return None

    def _augment_from_checkpoint(self) -> int:
        path = self._model_path_hint
        if not path or not os.path.isdir(path):
            return 0
        try:
            index_path = os.path.join(path, "model.safetensors.index.json")
            if os.path.exists(index_path):
                with open(index_path) as f:
                    weight_map = json.load(f)["weight_map"]
            elif os.path.exists(os.path.join(path, "model.safetensors")):
                weight_map = None
            else:
                return 0

            from safetensors import safe_open

            if weight_map is None:
                shards = {"model.safetensors": None}
                with safe_open(os.path.join(path, "model.safetensors"),
                               framework="pt") as f:
                    weight_map = {k: "model.safetensors" for k in f.keys()}

            by_module: dict[str, set[str]] = {}
            for key in weight_map:
                mod, _, leaf = key.rpartition(".")
                if leaf in ("trellis", "suh", "svh", "mcg", "mul1", "bias"):
                    by_module.setdefault(mod, set()).add(leaf)

            missing = [
                m for m, leaves in by_module.items()
                if "trellis" in leaves and m not in self.modules
            ]
            if not missing:
                return 0

            handles: dict[str, Any] = {}
            added = 0
            for mod in missing:
                key = f"{mod}.trellis"
                fname = weight_map[key]
                if fname not in handles:
                    handles[fname] = safe_open(os.path.join(path, fname), framework="pt")
                shape = handles[fname].get_slice(key).get_shape()
                if len(shape) != 3:
                    continue
                k_tiles, n_tiles, packed = shape
                leaves = by_module[mod]
                if "mul1" in leaves:
                    cb = CB_MUL1
                elif "mcg" in leaves:
                    cb = CB_MCG
                else:
                    cb = CB_3INST
                info = Exl3ModuleInfo(
                    name=mod,
                    in_features=k_tiles * 16,
                    out_features=n_tiles * 16,
                    bits=packed // 16,
                    cb=cb,
                    cb_mult=0,
                    has_bias="bias" in leaves,
                )
                self.modules[mod] = info
                self.modules_norm.setdefault(_normalize(mod), info)
                added += 1
            return added
        except Exception as e:
            logger.warning("EXL3: could not scan checkpoint headers: %s", e)
            return 0

    def get_name(self):
        return "exl3"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.half, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return ["quantization_config.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Exl3Config":
        return cls(config)

    def _candidate_names(self, prefix: str) -> list[list[str]]:
        out: list[list[str]] = [[prefix]]
        base, _, last = prefix.rpartition(".")
        merged = dict(self.extra_packed_mapping)
        merged.update(self.packed_modules_mapping)
        for packed_name, sub_names in merged.items():
            if last == packed_name:
                out.append([f"{base}.{s}" if base else s for s in sub_names])
        extra = []
        for group in out:
            if all(g.startswith("model.") for g in group):
                extra.append([g[len("model."):] for g in group])
            else:
                extra.append([f"model.{g}" for g in group])
        out.extend(extra)
        return out

    def resolve(self, prefix: str) -> list[Exl3ModuleInfo] | None:
        groups = self._candidate_names(prefix)
        for lookup in (self.modules, self.modules_norm):
            key = (lambda n: n) if lookup is self.modules else _normalize
            for group in groups:
                infos = [lookup.get(key(n)) for n in group]
                if all(i is not None for i in infos):
                    return infos
        return None

    def resolve_moe(self, prefix: str) -> tuple | None:
        out = []
        for proj in ("gate_proj", "up_proj", "down_proj"):
            info = self.resolve(f"{prefix}.0.{proj}")
            if info is None or len(info) != 1:
                return None
            out.append(info[0])
        return tuple(out)

    def _has_exl3_under(self, prefix: str) -> bool:
        key = _normalize(prefix) + "."
        return any(n.startswith(key) for n in self.modules_norm)

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> QuantizeMethodBase | None:
        from xpu_exl3.linear import Exl3LinearMethod

        infos = self.resolve(prefix)

        cls_name = type(layer).__name__
        if cls_name in ("RoutedExperts", "FusedMoE", "SharedFusedMoE") or (
            "MoE" in cls_name and "Method" not in cls_name
        ):
            moe_infos = self.resolve_moe(prefix)
            if moe_infos is not None:
                from xpu_exl3.moe import Exl3MoEMethod
                moe_cfg = getattr(layer, "moe_config", None)
                return Exl3MoEMethod(moe_cfg, self, *moe_infos, prefix=prefix)
            if infos is not None or self._has_exl3_under(prefix):
                raise NotImplementedError(
                    f"EXL3: {prefix} has quantized experts that could not be "
                    "resolved to per-expert gate/up/down tensors."
                )
            return None

        if isinstance(layer, (LinearBase, VocabParallelEmbedding)):
            # Dense embed_tokens: store as per-row int8 to save VRAM on the
            # first PP stage (checkpoint keeps it dense bf16).
            if (
                isinstance(layer, VocabParallelEmbedding)
                and "embed_tokens" in prefix
                and os.environ.get("XPU_EXL3_EMBED_INT8", "1").lower()
                not in ("0", "false", "no")
            ):
                from xpu_exl3.dense_int4 import DenseInt8EmbeddingMethod
                return DenseInt8EmbeddingMethod(prefix)
            # lm_head and other online-quantized layers stay in bf16: the EXL3
            # kernel only supports 4-bit (P=64); lm_head is stored as 6-bit (P=96).
            if _is_online_excluded(prefix):
                if isinstance(layer, LinearBase):
                    if _DEBUG:
                        _unresolved.append(prefix)
                        logger.warning("EXL3: %s -> unquantized (online-excluded)  [%d exl3 / %d bf16]",
                                       prefix, len(_resolved), len(_unresolved))
                    return UnquantizedLinearMethod()
                if (
                    isinstance(layer, VocabParallelEmbedding)
                    and "lm_head" in prefix
                    and os.environ.get("XPU_EXL3_LMHEAD_INT4", "1").lower()
                    not in ("0", "false", "no")
                ):
                    from xpu_exl3.dense_int4 import DenseInt4Method
                    return DenseInt4Method(prefix)
                return None
            if infos is not None:
                if _DEBUG:
                    _resolved.append(prefix)
                    logger.warning("EXL3: %s -> EXL3 (%d shard%s)  [%d exl3 / %d bf16]",
                                   prefix, len(infos), "" if len(infos) == 1 else "s",
                                   len(_resolved), len(_unresolved))
                return Exl3LinearMethod(self, infos, prefix)
            if isinstance(layer, LinearBase):
                if _DEBUG:
                    _unresolved.append(prefix)
                    logger.warning("EXL3: %s -> unquantized  [%d exl3 / %d bf16]",
                                   prefix, len(_resolved), len(_unresolved))
                return UnquantizedLinearMethod()
            return None

        return None
