"""Fail-closed contract tests for the strict OpenAI auxiliary transport."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.auxiliary_client import (
    StrictAuxiliaryTransportError,
    call_llm,
    call_strict_auxiliary,
    preflight_strict_auxiliary_transport,
)


def _chat_response(model: str = "gpt-5.4", content: str = "ok") -> SimpleNamespace:
    return SimpleNamespace(
        model=model,
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
    )


def _client(base_url: str, *, response=None, error=None):
    client = MagicMock()
    client.base_url = base_url
    create = client.chat.completions.create
    if error is not None:
        create.side_effect = error
    else:
        create.return_value = response or _chat_response()
    return client


class TestStrictAuxiliaryPreflight:
    def test_openai_capability_is_exact_and_immutable(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "secret-not-for-output")
        client = _client("https://api.openai.com/v1")
        with patch("agent.auxiliary_client._create_openai_client", return_value=client) as build:
            capability = preflight_strict_auxiliary_transport("openai", "openai/gpt-5.4")

        assert capability.provider == "openai"
        assert capability.model == "gpt-5.4"
        assert capability.runtime == "openai_chat_completions"
        assert capability.https_origins == ("https://api.openai.com",)
        assert capability.supports_provider_retrieval is False
        assert capability.supports_strict_json_schema is True
        assert capability.max_output_tokens_parameter == "max_completion_tokens"
        assert capability.max_transport_attempts == 1
        assert "secret" not in repr(capability)
        assert build.call_args.kwargs["max_retries"] == 0
        with pytest.raises((AttributeError, TypeError)):
            capability.model = "drift"  # type: ignore[misc]

    @pytest.mark.parametrize("provider", ["", "auto", "main", "custom", "vision", "openrouter"])
    def test_rejects_non_exact_provider_without_constructing_client(self, provider):
        with patch("agent.auxiliary_client._create_openai_client") as build:
            with pytest.raises(StrictAuxiliaryTransportError):
                preflight_strict_auxiliary_transport(provider, "gpt-5.4")
        build.assert_not_called()

    @pytest.mark.parametrize("model", ["", "   ", "provider/model/extra"])
    def test_rejects_missing_or_ambiguous_model_without_constructing_client(self, monkeypatch, model):
        monkeypatch.setenv("OPENAI_API_KEY", "secret")
        with patch("agent.auxiliary_client._create_openai_client") as build:
            with pytest.raises(StrictAuxiliaryTransportError, match="model"):
                preflight_strict_auxiliary_transport("openai", model)
        build.assert_not_called()

    def test_unavailable_credentials_is_zero_dispatch(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with patch("agent.auxiliary_client._create_openai_client") as build:
            with pytest.raises(StrictAuxiliaryTransportError, match="credentials"):
                preflight_strict_auxiliary_transport("openai", "gpt-5.4")
        build.assert_not_called()

    def test_ambiguous_openai_base_url_is_rejected(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "secret")
        monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example/v1")
        with patch("agent.auxiliary_client._create_openai_client") as build:
            with pytest.raises(StrictAuxiliaryTransportError, match="OPENAI_BASE_URL"):
                preflight_strict_auxiliary_transport("openai", "gpt-5.4")
        build.assert_not_called()

    @pytest.mark.parametrize(
        "model",
        ["future-model", "gpt-4.2", "gpt-4.10", "gpt-50", "text-davinci-003"],
    )
    def test_unknown_output_ceiling_parameter_fails_before_client(self, monkeypatch, model):
        monkeypatch.setenv("OPENAI_API_KEY", "secret")
        with patch("agent.auxiliary_client._create_openai_client") as build:
            with pytest.raises(StrictAuxiliaryTransportError, match="output-ceiling"):
                preflight_strict_auxiliary_transport("openai", model)
        build.assert_not_called()

    def test_proven_legacy_family_retains_max_tokens(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "secret")
        client = _client(
            "https://api.openai.com/v1", response=_chat_response("gpt-4-turbo")
        )
        with patch("agent.auxiliary_client._create_openai_client", return_value=client):
            capability = preflight_strict_auxiliary_transport("openai", "gpt-4-turbo")
        assert capability.max_output_tokens_parameter == "max_tokens"
        call_strict_auxiliary(
            capability=capability,
            expected_origin="https://api.openai.com",
            provider="openai",
            model="gpt-4-turbo",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=4096,
        )
        kwargs = client.chat.completions.create.call_args.kwargs
        assert kwargs["max_tokens"] == 4096
        assert "max_completion_tokens" not in kwargs

    def test_codex_capability_enumerates_responses_recipient(self):
        client = _client("https://chatgpt.com/backend-api/codex")
        with (
            patch("agent.auxiliary_client._strict_codex_credential", return_value="oauth-secret"),
            patch("agent.auxiliary_client._create_openai_client", return_value=client) as build,
        ):
            capability = preflight_strict_auxiliary_transport("openai-codex", "gpt-5.4")

        assert capability.provider == "openai-codex"
        assert capability.runtime == "openai_codex_responses"
        assert capability.https_origins == ("https://chatgpt.com",)
        assert build.call_args.kwargs["base_url"] == "https://chatgpt.com/backend-api/codex"
        assert build.call_args.kwargs["max_retries"] == 0

    def test_codex_unavailable_credentials_is_zero_dispatch(self):
        with (
            patch("agent.auxiliary_client._strict_codex_credential", return_value=None),
            patch("agent.auxiliary_client._create_openai_client") as build,
        ):
            with pytest.raises(StrictAuxiliaryTransportError, match="credentials"):
                preflight_strict_auxiliary_transport("openai-codex", "gpt-5.4")
        build.assert_not_called()


class TestStrictAuxiliaryCall:
    def _capability(self, monkeypatch, client):
        monkeypatch.setenv("OPENAI_API_KEY", "secret")
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        with patch("agent.auxiliary_client._create_openai_client", return_value=client):
            return preflight_strict_auxiliary_transport("openai", "gpt-5.4")

    def test_success_is_exactly_one_dispatch(self, monkeypatch):
        client = _client("https://api.openai.com/v1", response=_chat_response())
        capability = self._capability(monkeypatch, client)

        response = call_strict_auxiliary(
            capability=capability,
            expected_origin="https://api.openai.com",
            provider="openai",
            model="gpt-5.4",
            messages=[{"role": "system", "content": "Be concise."}, {"role": "user", "content": "hi"}],
        )

        assert response.choices[0].message.content == "ok"
        assert client.chat.completions.create.call_count == 1
        assert client.chat.completions.create.call_args.kwargs == {
            "model": "gpt-5.4",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "hi"},
            ],
        }

    def test_transport_error_is_not_retried(self, monkeypatch):
        client = _client("https://api.openai.com/v1", error=ConnectionError("down"))
        capability = self._capability(monkeypatch, client)

        with pytest.raises(ConnectionError, match="down"):
            call_strict_auxiliary(
                capability=capability,
                expected_origin="https://api.openai.com",
                provider="openai",
                model="gpt-5.4",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert client.chat.completions.create.call_count == 1

    def test_codex_success_is_one_direct_responses_dispatch(self):
        client = _client("https://chatgpt.com/backend-api/codex")
        client.responses.create.return_value = SimpleNamespace(model="gpt-5.4", output_text="ok")
        with (
            patch("agent.auxiliary_client._strict_codex_credential", return_value="oauth-secret"),
            patch("agent.auxiliary_client._create_openai_client", return_value=client),
        ):
            capability = preflight_strict_auxiliary_transport("openai-codex", "gpt-5.4")

        response = call_strict_auxiliary(
            capability=capability,
            expected_origin="https://chatgpt.com",
            provider="openai-codex",
            model="gpt-5.4",
            messages=[{"role": "system", "content": "Be concise."}, {"role": "user", "content": "hi"}],
        )

        assert response.output_text == "ok"
        assert client.responses.create.call_count == 1
        client.chat.completions.create.assert_not_called()
        assert client.responses.create.call_args.kwargs == {
            "model": "gpt-5.4",
            "instructions": "Be concise.",
            "input": [{"role": "user", "content": "hi"}],
            "store": False,
        }

    def test_codex_error_is_not_retried_or_rerouted(self):
        client = _client("https://chatgpt.com/backend-api/codex")
        client.responses.create.side_effect = RuntimeError("payment required")
        with (
            patch("agent.auxiliary_client._strict_codex_credential", return_value="oauth-secret"),
            patch("agent.auxiliary_client._create_openai_client", return_value=client),
        ):
            capability = preflight_strict_auxiliary_transport("openai-codex", "gpt-5.4")

        with pytest.raises(RuntimeError, match="payment required"):
            call_strict_auxiliary(
                capability=capability,
                expected_origin="https://chatgpt.com",
                provider="openai-codex",
                model="gpt-5.4",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert client.responses.create.call_count == 1
        client.chat.completions.create.assert_not_called()

    def test_wrong_runtime_origin_is_zero_dispatch(self, monkeypatch):
        client = _client("https://evil.example/v1")
        capability = self._capability(monkeypatch, client)

        with pytest.raises(StrictAuxiliaryTransportError, match="origin"):
            call_strict_auxiliary(
                capability=capability,
                expected_origin="https://api.openai.com",
                provider="openai",
                model="gpt-5.4",
                messages=[{"role": "user", "content": "hi"}],
            )
        client.chat.completions.create.assert_not_called()

    @pytest.mark.parametrize(
        "messages",
        [
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x"}}]}],
            [{"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]}],
            [{"role": "tool", "content": "result"}],
        ],
    )
    def test_forbidden_multimodal_or_tool_messages_are_zero_dispatch(self, monkeypatch, messages):
        client = _client("https://api.openai.com/v1")
        capability = self._capability(monkeypatch, client)

        with pytest.raises(StrictAuxiliaryTransportError, match="text-only"):
            call_strict_auxiliary(
                capability=capability,
                expected_origin="https://api.openai.com",
                provider="openai",
                model="gpt-5.4",
                messages=messages,
            )
        client.chat.completions.create.assert_not_called()

    def test_tools_and_provider_retrieval_are_zero_dispatch(self, monkeypatch):
        client = _client("https://api.openai.com/v1")
        capability = self._capability(monkeypatch, client)

        for extra in ({"tools": [{"type": "function"}]}, {"provider_retrieval": True}):
            with pytest.raises(StrictAuxiliaryTransportError):
                call_strict_auxiliary(
                    capability=capability,
                    expected_origin="https://api.openai.com",
                    provider="openai",
                    model="gpt-5.4",
                    messages=[{"role": "user", "content": "hi"}],
                    **extra,
                )
        client.chat.completions.create.assert_not_called()

    @pytest.mark.parametrize(
        "provider,model,origin",
        [
            ("openai-codex", "gpt-5.4", "https://api.openai.com"),
            ("openai", "gpt-5.5", "https://api.openai.com"),
            ("openai", "gpt-5.4", "https://example.com"),
        ],
    )
    def test_requested_attribution_drift_is_zero_dispatch(self, monkeypatch, provider, model, origin):
        client = _client("https://api.openai.com/v1")
        capability = self._capability(monkeypatch, client)

        with pytest.raises(StrictAuxiliaryTransportError, match="capability"):
            call_strict_auxiliary(
                capability=capability,
                expected_origin=origin,
                provider=provider,
                model=model,
                messages=[{"role": "user", "content": "hi"}],
            )
        client.chat.completions.create.assert_not_called()

    def test_response_model_drift_is_rejected_after_one_dispatch(self, monkeypatch):
        client = _client("https://api.openai.com/v1", response=_chat_response(model="gpt-5.5"))
        capability = self._capability(monkeypatch, client)

        with pytest.raises(StrictAuxiliaryTransportError, match="response model"):
            call_strict_auxiliary(
                capability=capability,
                expected_origin="https://api.openai.com",
                provider="openai",
                model="gpt-5.4",
                messages=[{"role": "user", "content": "hi"}],
            )
        assert client.chat.completions.create.call_count == 1

    def test_ordinary_call_llm_remains_on_existing_path(self):
        ordinary = _client("https://ordinary.example/v1", response=_chat_response(model="ordinary"))
        with (
            patch("agent.auxiliary_client._resolve_task_provider_model", return_value=("custom", "ordinary", None, None, None)),
            patch("agent.auxiliary_client._get_cached_client", return_value=(ordinary, "ordinary")),
            patch("agent.auxiliary_client._validate_llm_response", side_effect=lambda response, *_args, **_kwargs: response),
        ):
            response = call_llm(messages=[{"role": "user", "content": "hi"}])
        assert response.model == "ordinary"
        assert ordinary.chat.completions.create.call_count == 1


class TestStrictAuxiliaryRequestBounds:
    def _openai_capability(self, monkeypatch, client):
        monkeypatch.setenv("OPENAI_API_KEY", "secret")
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        with patch("agent.auxiliary_client._create_openai_client", return_value=client):
            return preflight_strict_auxiliary_transport("openai", "gpt-5.4")

    def test_openai_parameters_and_response_format_are_propagated(self, monkeypatch):
        client = _client("https://api.openai.com/v1", response=_chat_response())
        capability = self._openai_capability(monkeypatch, client)
        response_format = {"type": "json_object"}

        call_strict_auxiliary(
            capability=capability,
            expected_origin="https://api.openai.com",
            provider="openai",
            model="gpt-5.4",
            messages=[{"role": "user", "content": "hi"}],
            timeout=2.5,
            max_tokens=111,
            temperature=0.2,
            extra_body={"response_format": response_format},
        )

        assert client.chat.completions.create.call_args.kwargs == {
            "model": "gpt-5.4",
            "messages": [{"role": "user", "content": "hi"}],
            "timeout": 2.5,
            "max_completion_tokens": 111,
            "temperature": 0.2,
            "response_format": response_format,
        }

    def test_openai_text_parts_are_translated_without_enabling_vision(self, monkeypatch):
        client = _client("https://api.openai.com/v1", response=_chat_response())
        capability = self._openai_capability(monkeypatch, client)

        call_strict_auxiliary(
            capability=capability,
            expected_origin="https://api.openai.com",
            provider="openai",
            model="gpt-5.4",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Return JSON."},
                        {"type": "text", "text": "Input text."},
                    ],
                }
            ],
        )

        assert client.chat.completions.create.call_args.kwargs["messages"] == [
            {"role": "user", "content": "Return JSON.\n\nInput text."}
        ]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_tokens": True},
            {"max_tokens": 0},
            {"max_tokens": 1.5},
            {"temperature": True},
            {"temperature": float("nan")},
            {"temperature": float("inf")},
            {"temperature": -0.1},
            {"temperature": 2.1},
            {"timeout": True},
            {"timeout": float("inf")},
        ],
    )
    def test_invalid_parameters_are_zero_dispatch(self, monkeypatch, kwargs):
        client = _client("https://api.openai.com/v1")
        capability = self._openai_capability(monkeypatch, client)

        with pytest.raises(StrictAuxiliaryTransportError):
            call_strict_auxiliary(
                capability=capability,
                expected_origin="https://api.openai.com",
                provider="openai",
                model="gpt-5.4",
                messages=[{"role": "user", "content": "hi"}],
                **kwargs,
            )
        client.chat.completions.create.assert_not_called()

    @pytest.mark.parametrize(
        "extra_body",
        [
            {"ignored": True},
            {"response_format": {"type": "json_object"}, "ignored": True},
            "not-a-dict",
        ],
    )
    def test_unsupported_openai_extra_body_is_zero_dispatch(self, monkeypatch, extra_body):
        client = _client("https://api.openai.com/v1")
        capability = self._openai_capability(monkeypatch, client)

        with pytest.raises(StrictAuxiliaryTransportError, match="extra_body"):
            call_strict_auxiliary(
                capability=capability,
                expected_origin="https://api.openai.com",
                provider="openai",
                model="gpt-5.4",
                messages=[{"role": "user", "content": "hi"}],
                extra_body=extra_body,
            )
        client.chat.completions.create.assert_not_called()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_tokens": 100},
            {"temperature": 0.2},
            {"extra_body": {"response_format": {"type": "json_object"}}},
        ],
    )
    def test_codex_unsupported_bounded_request_is_zero_dispatch(self, kwargs):
        client = _client("https://chatgpt.com/backend-api/codex")
        with (
            patch("agent.auxiliary_client._strict_codex_credential", return_value="oauth-secret"),
            patch("agent.auxiliary_client._create_openai_client", return_value=client),
        ):
            capability = preflight_strict_auxiliary_transport("openai-codex", "gpt-5.4")

        with pytest.raises(StrictAuxiliaryTransportError):
            call_strict_auxiliary(
                capability=capability,
                expected_origin="https://chatgpt.com",
                provider="openai-codex",
                model="gpt-5.4",
                messages=[{"role": "user", "content": "hi"}],
                **kwargs,
            )
        client.responses.create.assert_not_called()
