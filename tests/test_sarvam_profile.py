"""Tests for the Sarvam AI provider plugin (see conftest.py for how to run them)."""

import io
import json
import re
import sys

import pytest

from providers import get_provider_profile, profile_for_host

PROVISIONED = ("deepseekv4-pro", "kimi-k3", "kimi-k3.1-pro", "mimo-v2.6-flash", "mimo-v2.6-pro")

# Shaped like GET https://api.sarvam.ai/v2/models (2026-12-09), trimmed to the fields the plugin reads.
_CATALOG = {
    "object": "list",
    "data": [
        {"id": "glm5.3-flash", "type": "chat", "access": "standard", "supports_tools": True,
         "supports_image_input": True, "context_length": 1048576,
         "reasoning": {"can_disable": False, "efforts": ["low", "high", "max"]},
         "default_parameters": {"max_tokens": 32768}},
        {"id": "glm5.3", "type": "chat", "access": "standard", "supports_tools": True,
         "supports_image_input": False, "context_length": 1048576,
         "reasoning": {"can_disable": False, "efforts": ["low", "high", "max"]},
         "default_parameters": {"max_tokens": 32768}},
        {"id": "gemma4", "type": "chat", "access": "standard", "supports_tools": True,
         "supports_image_input": True, "context_length": 262144, "reasoning": None,
         "default_parameters": {"max_tokens": 8192}},
        {"id": "sarvam-105b", "type": "chat", "access": "standard", "supports_tools": True,
         "supports_image_input": False, "context_length": 128000,
         "reasoning": {"can_disable": True, "efforts": ["low", "medium", "high"]},
         "default_parameters": {"max_tokens": 16384}},
        {"id": "sarvam-105b-conversations", "type": "chat", "access": "standard", "supports_tools": True,
         "context_length": 32000, "reasoning": None, "default_parameters": {"max_tokens": 2048}},
        {"id": "deepseekv4.1-flash-1017", "type": "chat", "access": "standard", "supports_tools": True,
         "supports_image_input": True, "context_length": 1048576,
         "reasoning": {"can_disable": True, "efforts": ["low", "high", "max"]},
         "default_parameters": {"max_tokens": 32768}},
        {"id": "deepseekv4.1-flash-1214", "type": "chat", "access": "standard", "supports_tools": True,
         "supports_image_input": True, "context_length": 1048576,
         "reasoning": {"can_disable": True, "efforts": ["low", "high", "max"]},
         "default_parameters": {"max_tokens": 32768}},
        {"id": "clef", "type": "decision", "access": "standard", "supports_tools": False},
        {"id": "embeddinggemma-2", "type": "embedding", "access": "standard", "supports_tools": False},
        {"id": "qwen38-27b", "type": "chat", "access": "standard", "supports_tools": True,
         "supports_image_input": True, "context_length": 262144,
         "reasoning": {"can_disable": True, "efforts": []}},
        {"id": "deepseekv4-pro", "type": "chat", "access": "provisioned", "supports_tools": True,
         "context_length": 1000000, "reasoning": {"can_disable": True, "efforts": ["low", "high", "max"]}},
        {"id": "kimi-k3.1-pro", "type": "chat", "access": "provisioned", "supports_tools": True,
         "context_length": 1048576, "reasoning": {"can_disable": False, "efforts": ["low", "medium", "high", "max"]}},
    ],
}


def _profile():
    p = get_provider_profile("sarvam")
    assert p is not None, "plugin not discovered"
    return p


def _plugin():
    return sys.modules[type(_profile()).__module__]


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch):
    monkeypatch.setattr(_plugin(), "_catalog_cache", {})
    monkeypatch.setattr(_plugin(), "_live_models", {})


@pytest.fixture
def server(monkeypatch):
    """A fake Sarvam host: records each request, serves ``catalog`` until ``down`` is set."""

    class Server:
        requests: list = []
        down = False
        catalog = _CATALOG

    def fake_open(req, timeout):
        Server.requests.append(req)
        if Server.down:
            raise OSError("down")
        return io.BytesIO(json.dumps(Server.catalog).encode())

    Server.requests = []
    monkeypatch.setattr("hermes_cli.urllib_security.open_credentialed_url", fake_open)
    return Server


class TestProfile:
    def test_metadata(self):
        p = _profile()
        assert p.name == "sarvam"
        assert p.display_name == "Sarvam AI"
        assert p.base_url == "https://api.sarvam.ai/v2"
        assert p.auth_type == "api_key"
        assert p.api_mode == "chat_completions"
        assert p.env_vars == ("SARVAM_API_KEY", "SARVAM_BASE_URL")
        assert p.signup_url == "https://indus.sarvam.ai/key-management"
        assert p.fallback_models[0] == "sarvam-105b"
        assert p.default_aux_model == "sarvam-105b"

    def test_aliases_and_credentials_resolve(self, monkeypatch):
        from hermes_cli.auth import resolve_api_key_provider_credentials, resolve_provider

        monkeypatch.setenv("SARVAM_API_KEY", "sk-test")
        for alias in ("sarvam", "sarvam-ai", "sarvamai"):
            assert resolve_provider(alias) == "sarvam"
        creds = resolve_api_key_provider_credentials("sarvam")
        assert creds["api_key"] == "sk-test"
        assert creds["base_url"] == "https://api.sarvam.ai/v2"

    def test_base_url_override(self, monkeypatch):
        from hermes_cli.auth import resolve_api_key_provider_credentials

        monkeypatch.setenv("SARVAM_API_KEY", "sk-test")
        monkeypatch.setenv("SARVAM_BASE_URL", "https://proxy.example.com/v2")
        assert resolve_api_key_provider_credentials("sarvam")["base_url"] == "https://proxy.example.com/v2"

    def test_custom_endpoint_at_sarvam_host_uses_this_profile(self):
        assert profile_for_host("https://api.sarvam.ai/v2").name == "sarvam"

    def test_attribution_headers(self):
        headers = dict(_profile().default_headers)
        assert headers["X-Title"] == "Hermes Agent"
        assert headers["HTTP-Referer"] == "https://hermes-agent.nousresearch.com"
        # Exactly Hermes' own product token, so traffic is attributed to Hermes Agent.
        assert re.fullmatch(r"HermesAgent/\S+", headers["User-Agent"])

    def test_no_provisioned_throughput_models_are_offered(self):
        p = _profile()
        offered = set(p.fallback_models) | set(p.model_capabilities) | set(_plugin()._MODELS)
        assert not offered & set(PROVISIONED)

    def test_model_capabilities_cover_every_featured_model(self):
        caps = _profile().model_capabilities
        for model in _profile().fallback_models:
            assert caps[model]["supports_tools"] is True
            assert caps[model]["context_window"] > 0
        assert caps["sarvam-105b"]["context_window"] == 128_000
        assert caps["glm5.3-flash"]["supports_vision"] is True
        assert caps["glm5.3"]["supports_vision"] is False
        assert caps["sarvam-105b-conversations"]["supports_reasoning"] is False

    def test_plugin_and_manifest_versions_match(self):
        import pathlib
        import re

        text = pathlib.Path(_plugin().__file__).with_name("plugin.yaml").read_text()
        assert re.search(r"^version: (\S+)$", text, re.M).group(1) == _plugin().PLUGIN_VERSION
        assert re.search(r"^kind: (\S+)$", text, re.M).group(1) == "model-provider"
        assert re.findall(r"^  - name: (\S+)$", text, re.M) == ["SARVAM_API_KEY"]


class TestCatalog:
    def test_picker_lists_serverless_chat_models_featured_first(self, server):
        models = _profile().fetch_models(api_key="k")
        assert models == [
            "sarvam-105b", "deepseekv4.1-flash-1017", "deepseekv4.1-flash-1214",
            "glm5.3", "glm5.3-flash", "gemma4", "qwen38-27b",
        ]
        (req,) = server.requests
        assert req.full_url == "https://api.sarvam.ai/v2/models"
        assert req.get_header("Authorization") == "Bearer k"
        assert req.get_header("X-title") == "Hermes Agent"
        assert req.get_header("User-agent").startswith("HermesAgent/")

    def test_picker_leaves_out_provisioned_embedding_and_decision_models(self, server):
        models = _profile().fetch_models(api_key="k")
        for model in (*PROVISIONED, "clef", "embeddinggemma-2"):
            assert model not in models

    def test_picker_leaves_out_models_too_small_for_hermes(self, server):
        # sarvam-105b-conversations has a 32K window; Hermes needs 64K.
        assert "sarvam-105b-conversations" not in _profile().fetch_models(api_key="k")
        assert "sarvam-105b-conversations" not in _profile().fallback_models

    def test_new_live_models_are_appended(self, server):
        server.catalog = {"data": _CATALOG["data"] + [
            {"id": "sarvam-next", "type": "chat", "access": "standard", "supports_tools": True},
        ]}
        assert _profile().fetch_models(api_key="k")[-1] == "sarvam-next"

    def test_custom_base_url_is_used_for_the_catalog(self, server):
        _profile().fetch_models(api_key="k", base_url="https://proxy.example.com/v2/")
        assert server.requests[0].full_url == "https://proxy.example.com/v2/models"

    def test_outage_returns_none_and_costs_one_request(self, server):
        server.down = True
        p = _profile()
        assert p.fetch_models(api_key="k") is None
        assert p.fetch_models(api_key="k") is None
        assert p.live_context_length("sarvam-105b", api_key="k") is None
        assert len(server.requests) == 1

    def test_one_fetch_serves_every_lookup_and_refresh_refetches(self, server):
        p = _profile()
        p.fetch_models(api_key="k")
        assert p.live_context_length("glm5.3", api_key="k") == 1_048_576
        assert p.live_context_length("glm5", api_key="k") is None
        assert len(server.requests) == 1
        p.invalidate_catalog_cache()
        p.fetch_models(api_key="k")
        assert len(server.requests) == 2

    def test_each_key_has_its_own_catalog(self, server):
        p = _profile()
        p.fetch_models(api_key="a")
        p.fetch_models(api_key="b")
        assert len(server.requests) == 2

    def test_cache_never_holds_the_key(self, server):
        _profile().fetch_models(api_key="sk-secret-value")
        for url, key_part in _plugin()._catalog_cache:
            assert "sk-secret-value" not in key_part
            assert len(key_part) == 64  # sha256 hex


class TestReasoning:
    @pytest.mark.parametrize(
        ("model", "config", "expected"),
        [
            # sarvam-105b: low/medium/high, can be turned off.
            ("sarvam-105b", {"enabled": True, "effort": "medium"}, "medium"),
            ("sarvam-105b", {"enabled": True, "effort": "high"}, "high"),
            ("sarvam-105b", {"enabled": True, "effort": "xhigh"}, "high"),
            ("sarvam-105b", {"enabled": True, "effort": "max"}, "high"),
            ("sarvam-105b", {"enabled": True, "effort": "minimal"}, "low"),
            ("sarvam-105b", {"enabled": False}, "none"),
            ("sarvam-105b", {"enabled": True, "effort": "none"}, "none"),
            # GLM 5.3 answers 400 to medium and none: medium -> high, off -> low (the closest
            # level), unset -> high so glm5.3's max server default does not run out of the 32K cap.
            ("glm5.3", {"enabled": True, "effort": "medium"}, "high"),
            ("glm5.3", {"enabled": True, "effort": "low"}, "low"),
            ("glm5.3", {"enabled": True, "effort": "xhigh"}, "max"),
            ("glm5.3", {"enabled": True, "effort": "ultra"}, "max"),
            ("glm5.3", {"enabled": False}, "low"),
            ("glm5.3", {"enabled": True, "effort": "none"}, "low"),
            ("glm5.3", None, "high"),
            ("glm5.3", {}, "high"),
            ("glm5.3", {"enabled": True}, "high"),
            ("glm5.3-flash", {"enabled": True, "effort": "none"}, "low"),
            # DeepSeek V4.1 Flash: low/high/max, can be turned off.
            ("deepseekv4.1-flash-1017", {"enabled": True, "effort": "medium"}, "high"),
            ("deepseekv4.1-flash-1017", {"enabled": False}, "none"),
            ("gemma4", {"enabled": True, "effort": "medium"}, "high"),
            ("gemma4", {"enabled": False}, "none"),
            # No levels: conversations never reasons; qwen38-27b is on/off only.
            ("sarvam-105b-conversations", {"enabled": True, "effort": "high"}, None),
            ("sarvam-105b-conversations", {"enabled": False}, None),
            ("qwen38-27b", {"enabled": True, "effort": "high"}, None),
            ("qwen38-27b", {"enabled": False}, "none"),
            # Unset effort keeps each model's own default; unknown models get nothing.
            ("sarvam-105b", None, None),
            ("sarvam-105b", {}, None),
            ("sarvam-105b", {"enabled": True}, None),
            ("some-other-model", {"enabled": True, "effort": "high"}, None),
        ],
    )
    def test_wire_effort(self, model, config, expected):
        extra_body, top_level = _profile().build_api_kwargs_extras(reasoning_config=config, model=model)
        assert extra_body == {}
        assert top_level == ({"reasoning_effort": expected} if expected else {})

    @pytest.mark.parametrize("session_id", ["conv-1", "चैट-42"])
    def test_gemma4_sends_hashed_session_affinity_header(self, session_id):
        def affinity(sid):
            _, top_level = _profile().build_api_kwargs_extras(
                reasoning_config=None, model="gemma4", session_id=sid
            )
            return top_level["extra_headers"]["x-session-affinity"]

        assert re.fullmatch(r"[0-9a-f]{64}", affinity(session_id))
        assert affinity(session_id) == affinity(session_id)
        assert affinity(session_id) != affinity("another-conversation")

    def test_other_models_do_not_send_session_affinity(self):
        _, top_level = _profile().build_api_kwargs_extras(
            reasoning_config=None, model="glm5.3", session_id="conv-1"
        )

        assert "extra_headers" not in top_level

    def test_live_catalog_teaches_new_models(self, server):
        server.catalog = {"data": [
            {"id": "sarvam-next", "type": "chat", "access": "standard", "supports_tools": True,
             "context_length": 64000, "reasoning": {"can_disable": False, "efforts": ["low", "high"]},
             "default_parameters": {"max_tokens": 4096}},
        ]}
        p = _profile()
        p.fetch_models(api_key="k")
        assert p.build_api_kwargs_extras(reasoning_config={"enabled": True, "effort": "high"}, model="sarvam-next") == (
            {}, {"reasoning_effort": "high"})
        assert p.build_api_kwargs_extras(reasoning_config={"enabled": False}, model="sarvam-next") == (
            {}, {"reasoning_effort": "low"})
        assert p.get_max_tokens("sarvam-next") == 4096

    def test_live_catalog_overrides_static_levels(self, server):
        server.catalog = {"data": [
            {"id": "glm5.3", "type": "chat", "access": "standard", "supports_tools": True,
             "reasoning": {"can_disable": True, "efforts": ["low", "medium", "high"]}},
        ]}
        p = _profile()
        p.fetch_models(api_key="k")
        assert p.build_api_kwargs_extras(reasoning_config={"enabled": True, "effort": "medium"}, model="glm5.3") == (
            {}, {"reasoning_effort": "medium"})
        assert p.build_api_kwargs_extras(reasoning_config={"enabled": False}, model="glm5.3") == (
            {}, {"reasoning_effort": "none"})
        # Fields the entry leaves out keep the static values.
        assert p.get_max_tokens("glm5.3") == 32_768

    def test_catalog_without_reasoning_keeps_static_levels(self, server):
        _profile().fetch_models(api_key="k")  # gemma4 has "reasoning": null in the catalog
        assert _profile().build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "low"}, model="gemma4") == ({}, {"reasoning_effort": "low"})

    def test_null_image_flag_keeps_the_static_value(self, server):
        server.catalog = {"data": [
            {"id": "glm5.3-flash", "type": "chat", "access": "standard", "supports_tools": True,
             "supports_image_input": None},
        ]}
        _profile().fetch_models(api_key="k")
        assert _plugin()._spec("glm5.3-flash").vision is True

    def test_one_base_urls_catalog_does_not_shape_another(self, server):
        # A proxy at SARVAM_BASE_URL lists glm5.3 with medium; Sarvam's own address doesn't.
        server.catalog = {"data": [
            {"id": "glm5.3", "type": "chat", "access": "standard", "supports_tools": True,
             "reasoning": {"can_disable": True, "efforts": ["low", "medium", "high"]}},
        ]}
        proxy = "https://proxy.example.com/v2"
        p = _profile()
        p.fetch_models(api_key="k", base_url=proxy)
        medium = {"enabled": True, "effort": "medium"}
        assert p.build_api_kwargs_extras(reasoning_config=medium, model="glm5.3", base_url=proxy) == (
            {}, {"reasoning_effort": "medium"})
        assert p.build_api_kwargs_extras(
            reasoning_config=medium, model="glm5.3", base_url="https://api.sarvam.ai/v2") == (
            {}, {"reasoning_effort": "high"})
        assert p.build_api_kwargs_extras(reasoning_config=medium, model="glm5.3") == (
            {}, {"reasoning_effort": "high"})

    def test_refresh_forgets_learned_models(self, server):
        server.catalog = {"data": [
            {"id": "sarvam-next", "type": "chat", "access": "standard", "supports_tools": True,
             "reasoning": {"can_disable": False, "efforts": ["low", "high"]}},
        ]}
        p = _profile()
        p.fetch_models(api_key="k")
        assert p.supported_reasoning_efforts("sarvam-next") == ("low", "high")
        p.invalidate_catalog_cache()
        assert p.supported_reasoning_efforts("sarvam-next") is None

    def test_a_model_dropped_from_the_listing_is_forgotten(self, server):
        server.catalog = {"data": [
            {"id": "sarvam-next", "type": "chat", "access": "standard", "supports_tools": True,
             "default_parameters": {"max_tokens": 4096}},
        ]}
        p = _profile()
        p.fetch_models(api_key="k")
        assert p.get_max_tokens("sarvam-next") == 4096
        server.catalog = {"data": []}
        p.invalidate_catalog_cache()
        p.fetch_models(api_key="k")
        assert p.get_max_tokens("sarvam-next") is None

    def test_supported_reasoning_efforts(self):
        p = _profile()
        assert p.supported_reasoning_efforts("sarvam-105b") == ("none", "low", "medium", "high")
        assert p.supported_reasoning_efforts("glm5.3") == ("low", "high", "max")
        assert p.supported_reasoning_efforts("sarvam-105b-conversations") == ()
        assert p.supported_reasoning_efforts("unknown") is None


class TestMaxTokens:
    @pytest.mark.parametrize(
        ("model", "expected"),
        [("sarvam-105b", 16_384), ("sarvam-105b-conversations", 2_048), ("glm5.3", 32_768),
         ("gemma4", 8_192), ("unknown", None),
         # qwen38-27b lists no default: a quarter of its 256K window, capped at 32K.
         ("qwen38-27b", 32_768)],
    )
    def test_per_model_default(self, model, expected):
        assert _profile().get_max_tokens(model) == expected

    def test_live_model_without_a_default_gets_a_quarter_of_its_window(self, server):
        server.catalog = {"data": [
            {"id": "sarvam-next", "type": "chat", "access": "standard", "supports_tools": True,
             "context_length": 64_000, "default_parameters": {}},
            {"id": "sarvam-tiny", "type": "chat", "access": "standard", "supports_tools": True},
        ]}
        _profile().fetch_models(api_key="k")
        assert _profile().get_max_tokens("sarvam-next") == 16_000
        # No window known either: nothing to base a cap on.
        assert _profile().get_max_tokens("sarvam-tiny") is None


class TestTransport:
    def _kwargs(self, model, reasoning_config, **params):
        from agent.transports.chat_completions import ChatCompletionsTransport

        return ChatCompletionsTransport().build_kwargs(
            model=model,
            messages=[{"role": "user", "content": "ping"}],
            tools=None,
            provider_profile=_profile(),
            reasoning_config=reasoning_config,
            base_url="https://api.sarvam.ai/v2",
            provider_name="sarvam",
            # The agent passes this on every real request; it names the wire's max-tokens field.
            max_tokens_param_fn=lambda value: {"max_tokens": value},
            **params,
        )

    def test_reasoning_effort_and_max_tokens_reach_the_request(self):
        kwargs = self._kwargs("glm5.3", {"enabled": True, "effort": "medium"})
        assert kwargs["reasoning_effort"] == "high"
        assert kwargs["max_tokens"] == 32_768
        assert "reasoning" not in (kwargs.get("extra_body") or {})

    def test_disabled_reasoning_on_a_model_that_cannot_turn_it_off(self):
        kwargs = self._kwargs("glm5.3-flash", {"enabled": False})
        assert kwargs["reasoning_effort"] == "low"
        assert "reasoning" not in (kwargs.get("extra_body") or {})

    def test_user_max_tokens_wins(self):
        assert self._kwargs("sarvam-105b", None, max_tokens=1_000)["max_tokens"] == 1_000

    def test_unset_reasoning_sends_nothing(self):
        kwargs = self._kwargs("sarvam-105b", None)
        assert "reasoning_effort" not in kwargs
        assert "reasoning" not in (kwargs.get("extra_body") or {})


def test_catalog_fetch_never_uses_plain_urlopen(server, monkeypatch):
    """The keyed catalog request goes through Hermes' redirect-safe opener, so the key is never
    replayed to another host on a redirect."""
    import urllib.request

    def refuse(*args, **kwargs):
        raise AssertionError("plain urlopen would keep Authorization across a cross-host redirect")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    assert _profile().fetch_models(api_key="k")
    assert len(server.requests) == 1
