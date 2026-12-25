"""Zero-dependency OpenAI-compatible HTTP client for local oMLX inference.

Targets a local oMLX server (omlx==0.8.9, default http://127.0.0.1:8000/v1)
for optional LLM prompt planning, multi-stage Agentic Vision QA
(Qwen4-35B-A3B-oQ4e-mtp), and optional specialist tools
(chandra-ocr-2-8bit-mlx, LocateAnything-3B-bf16).

Uses only the Python standard library and never logs credentials.
"""
from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = os.environ.get("OMLX_BASE_URL", "http://127.0.0.1:8000/v1")
DEFAULT_TIMEOUT = float(os.environ.get("OMLX_TIMEOUT", "180"))

PREFERRED_VISION_PATTERNS = (
    re.compile(r"qwen4.*35b", re.I),
    re.compile(r"qwen3\.?5?.*vl", re.I),
    re.compile(r"qwen2\.?5.*vl", re.I),
    re.compile(r"qwen.*vl", re.I),
    re.compile(r"qwen4", re.I),
)
PREFERRED_TEXT_PATTERNS = (
    *PREFERRED_VISION_PATTERNS,
    re.compile(r"qwen3", re.I),
    re.compile(r"qwen", re.I),
)
EXCLUDE_EMBED_RERANK = re.compile(r"(?:embed|rerank|dflash|draft|ocr|locateanything)", re.I)
SPECIALIST_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "ocr": (re.compile(r"chandra[-_]?ocr", re.I), re.compile(r"unlimited[-_]?ocr", re.I), re.compile(r"\bocr\b", re.I)),
    "grounding": (re.compile(r"locateanything", re.I), re.compile(r"grounding", re.I)),
}


class OmlxError(RuntimeError):
    """Base error for local oMLX HTTP transport or response parsing."""


class OmlxConnectionError(OmlxError, ConnectionError):
    """Raised when the local oMLX endpoint cannot be reached."""


def encode_image_data_uri(path: Path) -> str:
    p = Path(path)
    mime = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from model output, ignoring <think> blocks and fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S)
    candidate = fence.group(1) if fence else None
    if candidate is None:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            candidate = cleaned[start:end + 1]
    if not candidate:
        raise ValueError(f"No JSON object found in oMLX response: {cleaned[:200]!r}")
    obj = json.loads(candidate)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object from oMLX, got {type(obj).__name__}")
    return obj


class OmlxClient:
    """Thin, stateless OpenAI-compatible client targeting a local oMLX server."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.base_url = (base_url or os.environ.get("OMLX_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.model = model or os.environ.get("OMLX_MODEL") or None
        self.api_key = api_key if api_key is not None else os.environ.get("OMLX_API_KEY", "")
        self.timeout = float(timeout)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=body, headers=self._headers(), method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
            raise OmlxError(f"oMLX HTTP {exc.code} on {path}: {err_body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise OmlxConnectionError(f"Cannot reach local oMLX server at {self.base_url}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise OmlxError(f"Invalid JSON returned by oMLX on {path}: {exc}") from exc

    def list_models(self) -> list[str]:
        res = self._request("GET", "/models")
        return [str(m["id"]) for m in res.get("data", []) if isinstance(m, dict) and m.get("id")]

    def is_available(self) -> bool:
        try:
            self.list_models()
            return True
        except OmlxError:
            return False

    def resolve_model(self, *, require_vision: bool = False) -> str:
        if self.model:
            return self.model
        models = self.list_models()
        candidates = [m for m in models if not EXCLUDE_EMBED_RERANK.search(m)]
        patterns = PREFERRED_VISION_PATTERNS if require_vision else PREFERRED_TEXT_PATTERNS
        for pat in patterns:
            for model_id in candidates:
                if pat.search(model_id):
                    return model_id
        if candidates:
            return candidates[0]
        raise OmlxError(f"No usable chat/vision models served by oMLX at {self.base_url} (found: {models})")

    def find_specialist_model(self, role: str) -> str | None:
        """Return an installed specialist oMLX model ID ('ocr' or 'grounding'), or None."""
        patterns = SPECIALIST_PATTERNS.get(role)
        if not patterns:
            return None
        try:
            models = self.list_models()
        except OmlxError:
            return None
        for pat in patterns:
            for model_id in models:
                if pat.search(model_id):
                    return model_id
        return None

    def chat_json(
        self,
        *,
        system: str,
        user: str,
        images: list[Path | str] | None = None,
        temperature: float = 0.15,
        max_tokens: int = 1200,
        require_vision: bool = False,
        model_override: str | None = None,
    ) -> tuple[dict[str, Any], str]:
        """Call /chat/completions (text or multimodal) and parse a strict JSON object."""
        model = model_override or self.resolve_model(require_vision=require_vision or bool(images))
        content: Any = user
        if images:
            content = [{"type": "text", "text": user}] + [
                {"type": "image_url", "image_url": {"url": encode_image_data_uri(Path(p))}}
                for p in images
            ]
        payload: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
        }
        res = self._request("POST", "/chat/completions", payload)
        choices = res.get("choices") or []
        if not choices:
            raise OmlxError(f"oMLX returned no choices for model {model}")
        raw_text = str(choices[0].get("message", {}).get("content", ""))
        return extract_json_object(raw_text), model
