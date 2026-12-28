"""Sarvam AI provider profile: Sarvam's OpenAI-compatible Chat Completions API (v2)."""

import hashlib
import json
import logging
import time
import urllib.request
from dataclasses import dataclass
from typing import Any

from agent.reasoning_effort import clamp_effort
from hermes_cli.version_info import hermes_user_agent
from providers import register_provider
from providers.base import LazyHeaders, ProviderProfile

logger = logging.getLogger(__name__)

PLUGIN_VERSION = "1.0.1"
_BASE_URL = "https://api.sarvam.ai/v2"
_CATALOG_TTL_SECONDS = 600.0
# A failed fetch is not retried for this long, so an outage costs one timeout a minute, not one a turn.
_FAILURE_TTL_SECONDS = 60.0
# Hermes refuses models with a smaller context window (agent.model_metadata.MINIMUM_CONTEXT_LENGTH):
# its system prompt and tool schemas alone need most of a 32K window.
_MIN_CONTEXT = 64_000
# Output limit for a model with no listed default (qwen38-27b lists none): a quarter of its
# window, at most 32K, the largest default Sarvam lists. Without one, a V2 request may generate
# up to the context limit.
_MAX_TOKENS_CAP = 32_768


@dataclass(frozen=True)
class _Model:
    """What Hermes needs to know about one model to send a request Sarvam accepts."""

    context_window: int
    vision: bool
    # Reasoning levels the model takes. Empty: no levels (reasoning is fixed, or on/off only).
    efforts: tuple[str, ...]
    # Whether ``reasoning_effort: "none"`` turns thinking off.
    can_disable: bool
    max_tokens: int | None


# Serverless chat models (docs.sarvam.ai, Chat Completion V2), checked against ``GET /v2/models``.
# The live catalog refreshes these at runtime, so a new model or a changed limit needs no release.
_MODELS: dict[str, _Model] = {
    "sarvam-105b": _Model(128_000, False, ("low", "medium", "high"), True, 16_384),
    "sarvam-105b-conversations": _Model(32_000, False, (), False, 2_048),
    "deepseekv4.1-flash-1017": _Model(1_048_576, True, ("low", "high", "max"), True, 32_768),
    "deepseekv4.1-flash-1017-interactive": _Model(1_048_576, True, ("low", "high", "max"), True, 32_768),
    "deepseekv4.1-flash-1214": _Model(1_048_576, True, ("low", "high", "max"), True, 32_768),
    "glm5.3": _Model(1_048_576, False, ("low", "high", "max"), False, 32_768),
    "glm5.3-flash": _Model(1_048_576, True, ("low", "high", "max"), False, 32_768),
    "gemma4": _Model(262_144, True, ("low", "high", "max"), True, 8_192),
    "qwen38-27b": _Model(262_144, True, (), True, None),
}

# Picker order when the live catalog is unreachable; [0] is the setup default.
_FEATURED = (
    "sarvam-105b",
    "deepseekv4.1-flash-1017",
    "deepseekv4.1-flash-1214",
    "glm5.3",
    "glm5.3-flash",
    "gemma4",
    "qwen38-27b",
)

# (models URL, SHA-256 of the API key) -> (fetched at, catalog items, or None after a failed
# fetch). Keyed per account so two Hermes profiles never share a listing; the key itself is
# never stored.
_catalog_cache: dict[tuple[str, str], tuple[float, list[dict] | None]] = {}
# Models URL -> (model id -> spec) from that URL's most recent successful catalog fetch, so a
# SARVAM_BASE_URL proxy's listing never shapes requests to another address. Hermes passes the
# base URL to the request hook but no key, and the catalog is the same for every key.
_live_models: dict[str, dict[str, _Model]] = {}


def _models_url(base_url: str | None) -> str:
    return (base_url or _BASE_URL).rstrip("/") + "/models"


def _is_listed(item: dict) -> bool:
    """Chat models every Sarvam account can call and Hermes can run. Embedding and decision
    models are not chat models, Provisioned Throughput models (``access: provisioned``) need
    per-organisation access, and a window under 64K (``sarvam-105b-conversations``, a voice-agent
    model) is too small for Hermes, so the picker leaves them out. Any id can still be typed in."""
    context = item.get("context_length")
    return (
        isinstance(item.get("id"), str)
        and item.get("type") == "chat"
        and item.get("access", "standard") == "standard"
        and item.get("supports_tools") is not False
        and not (isinstance(context, int) and context < _MIN_CONTEXT)
    )


def _spec_from_item(item: dict) -> _Model | None:
    """A model spec from one ``/v2/models`` entry, falling back to the static table field by field."""
    model_id = item.get("id")
    if not isinstance(model_id, str) or item.get("type") != "chat":
        return None
    base = _MODELS.get(model_id)
    reasoning = item.get("reasoning")
    if isinstance(reasoning, dict):
        efforts = tuple(e for e in reasoning.get("efforts") or () if isinstance(e, str) and e != "none")
        can_disable = bool(reasoning.get("can_disable"))
    elif base:
        efforts, can_disable = base.efforts, base.can_disable
    else:
        efforts, can_disable = (), False
    context = item.get("context_length")
    defaults = item.get("default_parameters") or {}
    max_tokens = defaults.get("max_tokens") if isinstance(defaults, dict) else None
    return _Model(
        context_window=context if isinstance(context, int) and context > 0 else (base.context_window if base else 0),
        vision=vision if isinstance(vision := item.get("supports_image_input"), bool) else bool(base and base.vision),
        efforts=efforts,
        can_disable=can_disable,
        max_tokens=max_tokens if isinstance(max_tokens, int) and max_tokens > 0 else (base.max_tokens if base else None),
    )


def _spec(model: str | None, base_url: str | None = None) -> _Model | None:
    """What the catalog at ``base_url`` (default: Sarvam's own) says about ``model``, else the
    static table."""
    model_id = (model or "").strip()
    return _live_models.get(_models_url(base_url), {}).get(model_id) or _MODELS.get(model_id)


def _max_tokens(spec: _Model) -> int | None:
    if spec.max_tokens:
        return spec.max_tokens
    return min(spec.context_window // 4, _MAX_TOKENS_CAP) if spec.context_window > 0 else None


def _default_effort(model: str | None, spec: _Model) -> str | None:
    """The level to send when the user leaves effort unset. ``glm5.3`` defaults to
    ``max`` on the server, which runs out of a 32K cap on long tasks; ``high`` is the agent
    default for GLM. Other models keep their own default."""
    if model and model.startswith("glm") and "high" in spec.efforts:
        return "high"
    return None


def wire_reasoning_effort(
    model: str | None, reasoning_config: dict | None, base_url: str | None = None,
) -> str | None:
    """The ``reasoning_effort`` to send for ``model``, or None to leave the field out.

    Sarvam's models take different levels: GLM 5.3 answers 400 to ``medium`` and ``none``, while
    ``sarvam-105b-conversations`` and ``qwen38-27b`` have no levels. An unset effort keeps each
    model's own default, except on GLM, where it sends ``high`` so ``glm5.3``'s ``max`` server
    default does not run out of the output cap. Off on a model that cannot disable reasoning sends its
    lowest level. A level the model lacks becomes the nearest one it has.
    """
    spec = _spec(model, base_url)
    if spec is None:
        return None
    if not isinstance(reasoning_config, dict):
        return _default_effort(model, spec)
    effort = str(reasoning_config.get("effort") or "").strip().lower()
    if reasoning_config.get("enabled") is False or effort == "none":
        return "none" if spec.can_disable else next(iter(spec.efforts), None)
    if not effort or not spec.efforts:
        return _default_effort(model, spec) if not effort else None
    # ``medium`` sits between ``low`` and ``high`` on a three-level knob whose middle is ``high``
    # (the server default for those models); ``xhigh`` and above ask for the top level.
    overrides = {"medium": "high"} if "medium" not in spec.efforts and "high" in spec.efforts else {}
    if "max" in spec.efforts:
        overrides.update({"xhigh": "max", "ultra": "max"})
    clamped = clamp_effort(effort, spec.efforts, overrides)
    return clamped if clamped in spec.efforts else None


class SarvamProfile(ProviderProfile):
    """Sarvam AI: picker, context windows and reasoning levels from ``GET /v2/models``, and a
    per-model ``reasoning_effort`` that each model accepts."""

    def _catalog(self, *, api_key: str | None, base_url: str | None, timeout: float) -> list[dict] | None:
        """The account's ``/v2/models`` entries, cached per URL and key."""
        from hermes_cli.urllib_security import open_credentialed_url

        url = _models_url(base_url)
        cache_key = (url, hashlib.sha256((api_key or "").encode()).hexdigest())
        cached = _catalog_cache.get(cache_key)
        if cached:
            ttl = _CATALOG_TTL_SECONDS if cached[1] is not None else _FAILURE_TTL_SECONDS
            if time.monotonic() - cached[0] < ttl:
                return cached[1]
        req = urllib.request.Request(url, headers={"Accept": "application/json", **self.default_headers})
        if api_key:
            req.add_header("Authorization", f"Bearer {api_key}")
        items: list[dict] | None = None
        try:
            with open_credentialed_url(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode())
            data = payload.get("data") if isinstance(payload, dict) else None
            items = [item for item in data if isinstance(item, dict)] if isinstance(data, list) else None
        except (OSError, ValueError) as exc:
            logger.debug("sarvam catalog: %s", exc)
        _catalog_cache[cache_key] = (time.monotonic(), items)
        if items is not None:
            # Replaced whole, so a model the listing drops stops shaping requests.
            _live_models[url] = {
                item["id"]: spec for item in items if (spec := _spec_from_item(item)) is not None
            }
        return items

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0,
    ) -> list[str] | None:
        """Chat models that call tools (Hermes always sends tools), featured models first."""
        items = self._catalog(api_key=api_key, base_url=base_url, timeout=timeout)
        if items is None:
            return None
        live = [item["id"] for item in items if _is_listed(item)]
        return [m for m in _FEATURED if m in live] + [m for m in live if m not in _FEATURED]

    def invalidate_catalog_cache(self) -> None:
        _catalog_cache.clear()
        _live_models.clear()

    def live_context_length(self, model: str, *, api_key: str = "", base_url: str = "") -> int | None:
        """The window listed for exactly ``model``."""
        for item in self._catalog(api_key=api_key or None, base_url=base_url or None, timeout=8.0) or ():
            if item.get("id") == model and isinstance(item.get("context_length"), int):
                return item["context_length"]
        return None

    def get_max_tokens(self, model: str | None) -> int | None:
        """Each model's listed output default, or a quarter of its window (at most 32K) when it
        lists none. On V2, a request without ``max_tokens`` may generate up to the context limit,
        so Hermes sends one unless the user set their own. Reasoning tokens count toward it."""
        spec = _spec(model)
        return _max_tokens(spec) if spec else self.default_max_tokens

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        spec = _spec(model)
        if spec is None:
            return None
        return (("none",) if spec.can_disable else ()) + spec.efforts

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, model: str | None = None, **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Top-level ``reasoning_effort``, only with a level the model accepts, and the Gemma 4
        session-affinity header so turns that share a conversation reuse cached prompt context."""
        effort = wire_reasoning_effort(model, reasoning_config, context.get("base_url"))
        extras: dict[str, Any] = {"reasoning_effort": effort} if effort else {}
        session_id = context.get("session_id")
        if model == "gemma4" and session_id:
            # Hashed because Hermes accepts non-ASCII session IDs, which a header cannot carry.
            digest = hashlib.sha256(str(session_id).encode()).hexdigest()
            extras["extra_headers"] = {"x-session-affinity": digest}
        return {}, extras


sarvam = SarvamProfile(
    name="sarvam",
    aliases=("sarvam-ai", "sarvamai"),
    display_name="Sarvam AI",
    description="Sarvam AI: Sarvam-105B and open models, built in India",
    signup_url="https://indus.sarvam.ai/key-management",
    env_vars=("SARVAM_API_KEY", "SARVAM_BASE_URL"),
    base_url=_BASE_URL,
    auth_type="api_key",
    # A custom endpoint at api.sarvam.ai uses this profile too.
    hostnames=("api.sarvam.ai",),
    # Hermes' attribution set, as its bundled Fireworks profile sends it.
    default_headers=LazyHeaders({
        "HTTP-Referer": "https://hermes-agent.nousresearch.com",
        "X-Title": "Hermes Agent",
        "User-Agent": lambda: hermes_user_agent("HermesAgent"),
    }),
    default_aux_model="sarvam-105b",
    fallback_models=_FEATURED,
    model_capabilities={
        model_id: {
            "supports_tools": True,
            "supports_vision": spec.vision,
            "supports_reasoning": bool(spec.efforts) or spec.can_disable,
            "context_window": spec.context_window,
        }
        for model_id, spec in _MODELS.items()
    },
)

register_provider(sarvam)
