"""vLLM quantization config for Kintsugi-27B Escha W2 format on Intel XPU."""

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
from kintsugi_xpu import env as _env

logger = init_logger(__name__)

# Escha W2 K values
K2 = 2
K3 = 3

_DEBUG = bool(_env.getenv("KINTSUGI_XPU_DEBUG_NAMES"))
_resolved: list[str] = []
_unresolved: list[str] = []

_WRAPPER_SEGMENTS = frozenset({"model", "language_model"})


def _normalize(name: str) -> str:
    return ".".join(p for p in name.split(".") if p not in _WRAPPER_SEGMENTS)


class KintsugiModuleInfo:
    """Static description of one Escha W2-quantized tensor."""

    __slots__ = ("name", "in_features", "out_features", "K", "has_bias")

    def __init__(self, name, in_features, out_features, K, has_bias):
        self.name = name
        self.in_features = in_features
        self.out_features = out_features
        self.K = K
        self.has_bias = has_bias

    def __repr__(self):
        return f"KintsugiModuleInfo({self.name}, {self.in_features}x{self.out_features}, K={self.K})"


# Layers left in bf16 (not Escha W2 coded).
_ONLINE_EXCLUDE = ("lm_head", "gate", "router", "e_score_correction", "shared_head",
                   "embed_tokens", "norm", "layernorm", "rms_norm")


def _is_online_excluded(prefix: str) -> bool:
    tail = prefix.rsplit(".", 1)[-1]
    if any(tail == e or tail.startswith(e) for e in _ONLINE_EXCLUDE):
        return True
    return "lm_head" in prefix


@register_quantization_config("kintsugi")
class KintsugiConfig(QuantizationConfig):
    """Escha W2 trellis quantization for Intel XPU."""

    def __init__(self, full_config: dict[str, Any]):
        super().__init__()
        self.full_config = full_config
        self.version = full_config.get("version", "unknown")

        self.extra_packed_mapping: dict[str, list[str]] = {}
        raw = full_config.get("packed_modules_mapping")
        env_raw = _env.getenv("KINTSUGI_XPU_PACKED_MAPPING")
        if env_raw:
            try:
                parsed = json.loads(env_raw)
                if isinstance(parsed, dict):
                    raw = {**(raw if isinstance(raw, dict) else {}), **parsed}
            except ValueError as e:
                logger.warning("Kintsugi: KINTSUGI_XPU_PACKED_MAPPING is not valid JSON (%s); ignoring", e)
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
                "Kintsugi: could not find `tensor_storage`. "
                "Pass it explicitly with --hf-overrides if not next to weights."
            )
        self.modules: dict[str, KintsugiModuleInfo] = {}
        for name, entry in storage.items():
            info = self._parse_module(name, entry)
            if info is not None:
                self.modules[name] = info

        self.modules_norm: dict[str, KintsugiModuleInfo] = {}
        for name, info in self.modules.items():
            key = _normalize(name)
            if key in self.modules_norm:
                logger.warning(
                    "Kintsugi: normalized name collision on %r (%s vs %s); falling back to exact matching.",
                    key, self.modules_norm[key].name, name,
                )
                self.modules_norm[key] = None
            else:
                self.modules_norm[key] = info

        recovered = self._augment_from_checkpoint()
        logger.info(
            "Kintsugi: %d quantized tensors (format v%s)%s",
            len(self.modules), self.version,
            f", {recovered} recovered from checkpoint headers" if recovered else "",
        )

    @staticmethod
    def _parse_module(name: str, entry: dict) -> KintsugiModuleInfo | None:
        if entry.get("quant_format") != "kintsugi":
            return None
        tensors = entry.get("stored_tensors", {})
        escha_code = tensors.get(f"{name}.escha_code")
        if escha_code is None:
            return None
        k_tiles, n_tiles, wpt = escha_code["shape"]
        K = wpt // 16
        if K not in (2, 3):
            return None
        return KintsugiModuleInfo(
            name=name,
            in_features=k_tiles * 16,
            out_features=n_tiles * 16,
            K=K,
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
            logger.warning("Kintsugi: could not load %s from %s: %s", fname, model_path, e)
            return None

    @classmethod
    def from_config_file(cls, path: str) -> "KintsugiConfig":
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
                with safe_open(os.path.join(path, "model.safetensors"), framework="pt") as f:
                    weight_map = {k: "model.safetensors" for k in f.keys()}

            by_module: dict[str, set[str]] = {}
            for key in weight_map:
                mod, _, leaf = key.rpartition(".")
                if leaf in ("escha_code", "escha_rin", "escha_rout", "bias"):
                    by_module.setdefault(mod, set()).add(leaf)

            missing = [
                m for m, leaves in by_module.items()
                if "escha_code" in leaves and m not in self.modules
            ]
            if not missing:
                return 0

            handles: dict[str, Any] = {}
            added = 0
            for mod in missing:
                key = f"{mod}.escha_code"
                fname = weight_map[key]
                if fname not in handles:
                    handles[fname] = safe_open(os.path.join(path, fname), framework="pt")
                shape = handles[fname].get_slice(key).get_shape()
                if len(shape) != 3:
                    continue
                k_tiles, n_tiles, wpt = shape
                K = wpt // 16
                if K not in (2, 3):
                    continue
                info = KintsugiModuleInfo(
                    name=mod,
                    in_features=k_tiles * 16,
                    out_features=n_tiles * 16,
                    K=K,
                    has_bias="bias" in by_module[mod],
                )
                self.modules[mod] = info
                self.modules_norm.setdefault(_normalize(mod), info)
                added += 1
            return added
        except Exception as e:
            logger.warning("Kintsugi: could not scan checkpoint headers: %s", e)
            return 0

    def get_name(self):
        return "kintsugi"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.half, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return ["quantization_config.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "KintsugiConfig":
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

    def resolve(self, prefix: str) -> list[KintsugiModuleInfo] | None:
        groups = self._candidate_names(prefix)
        for lookup in (self.modules, self.modules_norm):
            key = (lambda n: n) if lookup is self.modules else _normalize
            for group in groups:
                infos = [lookup.get(key(n)) for n in group]
                if all(i is not None for i in infos):
                    return infos
        return None

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> QuantizeMethodBase | None:
        from kintsugi_xpu.linear import KintsugiLinearMethod

        infos = self.resolve(prefix)
        cls_name = type(layer).__name__
        if "MoE" in cls_name and "Method" not in cls_name:
            if infos is not None or self._has_exl3_under(prefix):
                raise NotImplementedError(
                    f"Kintsugi: {prefix} has quantized experts that could not be resolved."
                )
            return None

        if isinstance(layer, (LinearBase, VocabParallelEmbedding)):
            if _is_online_excluded(prefix):
                if isinstance(layer, LinearBase):
                    if _DEBUG:
                        _unresolved.append(prefix)
                        logger.warning("Kintsugi: %s -> unquantized (online-excluded) [%d / %d]",
                                       prefix, len(_resolved), len(_unresolved))
                    return UnquantizedLinearMethod()
                return None
            if infos is not None:
                if _DEBUG:
                    _resolved.append(prefix)
                    logger.warning("Kintsugi: %s -> Escha W2 K=%d [%d / %d]",
                                   prefix, infos[0].K, len(_resolved), len(_unresolved))
                return KintsugiLinearMethod(self, infos, prefix)
            if isinstance(layer, LinearBase):
                if _DEBUG:
                    _unresolved.append(prefix)
                    logger.warning("Kintsugi: %s -> unquantized [%d / %d]",
                                   prefix, len(_resolved), len(_unresolved))
                return UnquantizedLinearMethod()
            return None

        return None

    def _has_exl3_under(self, prefix: str) -> bool:
        key = _normalize(prefix) + "."
        return any(n.startswith(key) for n in self.modules_norm)
