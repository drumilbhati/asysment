"""Pinned local LLM loader, deterministic JSON decoding, and memory telemetry."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import resource
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Type

MODEL_REPO = "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"
MODEL_REVISION = "13fb94bfda8c8cf22497dc57b78f391a9acb426a"
MODEL_FILENAME = "qwen2.5-coder-7b-instruct-q4_k_m.gguf"
MODEL_SHA256 = "509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c"
DEFAULT_SEED = 42

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")
_MODEL_CACHE: dict[tuple[str, int, int, int, int], Any] = {}


def set_offline_env() -> None:
    """Force Hugging Face / Transformers libraries into strict offline mode."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def set_global_determinism(seed: int = DEFAULT_SEED) -> None:
    """Seed Python and optional numerical libraries for reproducible execution."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch, "use_deterministic_algorithms"):
            torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def verify_sha256(path: str, expected_sha256: str = MODEL_SHA256) -> bool:
    """Verify the SHA-256 checksum of a downloaded model file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower() == expected_sha256.lower()


def get_memory_stats() -> dict[str, Optional[float]]:
    """Return peak process RAM (MB) and CUDA VRAM (MB) when available."""
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_ram_mb = round(max_rss / (1024.0 * 1024.0), 2) if sys.platform == "darwin" else round(max_rss / 1024.0, 2)

    peak_vram_mb: Optional[float] = None
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            allocated = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            if allocated > 0:
                peak_vram_mb = round(allocated, 2)
    except ImportError:
        pass

    if peak_vram_mb is None:
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=2,
                text=True,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first_line = proc.stdout.strip().splitlines()[0].strip()
                peak_vram_mb = float(first_line)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    return {"peak_ram_mb": peak_ram_mb, "peak_vram_mb": peak_vram_mb}


def log_memory_stats(stage: str = "report") -> dict[str, Optional[float]]:
    """Log peak RAM and VRAM usage to stderr and return the measurements."""
    stats = get_memory_stats()
    vram_str = f"{stats['peak_vram_mb']:.2f} MB" if stats["peak_vram_mb"] is not None else "n/a"
    sys.stderr.write(
        f"[telemetry:{stage}] peak_ram_mb={stats['peak_ram_mb']:.2f} MB, peak_vram_mb={vram_str}\n"
    )
    sys.stderr.flush()
    return stats


def _extract_balanced_json(text: str) -> Optional[str]:
    """Find the first balanced JSON object or array in text."""
    start = -1
    open_ch = ""
    close_ch = ""
    for idx, ch in enumerate(text):
        if ch in "{[":
            start = idx
            open_ch = ch
            close_ch = "}" if ch == "{" else "]"
            break
    if start < 0:
        return None

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return text[start:]


def extract_json_text(raw: str) -> str:
    """Strip reasoning tags/markdown fences and extract the primary JSON payload."""
    cleaned = _THINK_RE.sub("", raw).strip()
    fence_match = _FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    balanced = _extract_balanced_json(cleaned)
    return balanced if balanced is not None else cleaned


def repair_json_text(text: str) -> str:
    """Apply safe, deterministic syntax repairs to near-valid JSON."""
    repaired = _TRAILING_COMMA_RE.sub(r"\1", text.strip())
    return repaired


def parse_and_validate_json(
    raw: str,
    schema_model: Optional[Type[Any]] = None,
    required_keys: Optional[Iterable[str]] = None,
) -> Any:
    """Parse JSON from LLM output, repair minor syntax errors, and validate schema."""
    candidate = extract_json_text(raw)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        parsed = json.loads(repair_json_text(candidate))

    if required_keys is not None:
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object with keys {list(required_keys)}, got {type(parsed).__name__}")
        missing = [key for key in required_keys if key not in parsed]
        if missing:
            raise ValueError(f"Missing required JSON key(s): {missing}")

    if schema_model is not None:
        if hasattr(schema_model, "model_validate"):
            validated = schema_model.model_validate(parsed)
            return validated.model_dump() if hasattr(validated, "model_dump") else validated
        if callable(schema_model):
            return schema_model(parsed)

    return parsed


@dataclass
class LLMConfig:
    """Configuration for deterministic local llama.cpp inference."""

    model_path: Optional[str] = None
    n_ctx: int = 4096
    n_gpu_layers: int = -1
    n_batch: int = 512
    seed: int = DEFAULT_SEED
    max_tokens: int = 900


class LocalLLM:
    """Deterministic wrapper around llama-cpp-python with JSON validation & retry."""

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        backend_fn: Optional[Callable[[list[dict[str, str]], int], str]] = None,
    ) -> None:
        self.config = config or LLMConfig()
        if self.config.model_path is None:
            self.config.model_path = os.environ.get("INTERVIEWER_MODEL_PATH")
        self._backend_fn = backend_fn
        self._llama: Any = None
        set_global_determinism(self.config.seed)

    def _ensure_loaded(self) -> None:
        if self._backend_fn is not None or self._llama is not None:
            return
        set_offline_env()
        if not self.config.model_path or not os.path.isfile(self.config.model_path):
            raise FileNotFoundError(
                f"Local GGUF model not found at {self.config.model_path!r}. "
                "Set INTERVIEWER_MODEL_PATH or download the pinned GGUF in notebook setup."
            )
        from llama_cpp import Llama  # type: ignore

        cache_key = (
            os.path.abspath(self.config.model_path),
            self.config.n_ctx,
            self.config.n_gpu_layers,
            self.config.n_batch,
            self.config.seed,
        )
        if cache_key not in _MODEL_CACHE:
            _MODEL_CACHE[cache_key] = Llama(
                model_path=self.config.model_path,
                n_ctx=self.config.n_ctx,
                n_gpu_layers=self.config.n_gpu_layers,
                n_batch=self.config.n_batch,
                seed=self.config.seed,
                verbose=False,
            )
        self._llama = _MODEL_CACHE[cache_key]

    def chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> str:
        """Run a deterministic zero-temperature chat completion."""
        tokens = max_tokens if max_tokens is not None else self.config.max_tokens
        if self._backend_fn is not None:
            return self._backend_fn(messages, tokens)

        self._ensure_loaded()
        kwargs: dict[str, Any] = {
            "messages": messages,
            "max_tokens": tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "repeat_penalty": 1.0,
            "seed": self.config.seed,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        response = self._llama.create_chat_completion(**kwargs)
        return response["choices"][0]["message"]["content"]

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema_model: Optional[Type[Any]] = None,
        required_keys: Optional[Iterable[str]] = None,
        max_tokens: Optional[int] = None,
        max_retries: int = 1,
    ) -> Any:
        """Generate a validated JSON object/array with deterministic repair retries."""
        messages = [
            {
                "role": "system",
                "content": (
                    f"{system_prompt.strip()}\n\n"
                    "Respond with compact valid JSON only (no newlines/indentation, no markdown fences)."
                ),
            },
            {"role": "user", "content": user_prompt.strip()},
        ]

        last_error: Optional[Exception] = None
        last_raw = ""
        for attempt in range(max_retries + 1):
            last_raw = self.chat(messages, max_tokens=max_tokens, json_mode=True)
            try:
                return parse_and_validate_json(
                    last_raw, schema_model=schema_model, required_keys=required_keys
                )
            except Exception as exc:  # noqa: BLE001 - surface exact schema/JSON error on retry
                last_error = exc
                if attempt >= max_retries:
                    break
                messages.append({"role": "assistant", "content": last_raw[:500]})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous reply failed JSON/schema validation: {exc}. "
                            "Return ONLY compact valid JSON matching the required keys."
                        ),
                    }
                )

        raise ValueError(f"Failed to produce valid JSON after {max_retries + 1} attempt(s): {last_error}")
