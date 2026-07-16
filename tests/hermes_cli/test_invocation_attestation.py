from __future__ import annotations

import asyncio
import threading
from dataclasses import FrozenInstanceError

import pytest

from hermes_cli.invocation_attestation import (
    HostInvocationAttestation,
    current_invocation_attestation,
    invocation_attestation_scope,
    new_local_attestation,
    unavailable_attestation,
)
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest


def _ctx() -> PluginContext:
    return PluginContext(PluginManifest(name="attested", source="user"), PluginManager())


def test_attestation_is_closed_immutable_unique_and_local_authenticated(monkeypatch):
    monkeypatch.setattr("os.getuid", lambda: 501)
    first = new_local_attestation(surface="cli", session_id="session-1", profile="work")
    second = new_local_attestation(surface="cli", session_id="session-1", profile="work")

    assert first.schema_version == "1"
    assert first.request_id != second.request_id
    assert first.principal_subject == "local_os:uid:501"
    assert first.authentication_method == "local_os_uid"
    assert first.authenticated is True
    assert first.session_id == "session-1"
    assert first.profile == "work"
    assert first.assurance == "local_process_user"
    with pytest.raises(FrozenInstanceError):
        first.authenticated = False  # type: ignore[misc]
    with pytest.raises(TypeError):
        first.source["uid"] = "0"  # type: ignore[index]
    with pytest.raises(TypeError):
        HostInvocationAttestation(  # type: ignore[call-arg]
            schema_version="1", surface="cli", request_id="x",
            principal_subject="p", session_id="s", profile="default",
            authentication_method="none", authenticated=False,
            issued_at="now", assurance="none", source={}, injected=True,
        )


def test_unavailable_provenance_is_never_inferred_from_surface():
    value = unavailable_attestation(surface="gateway", session_id="s", profile="default")
    assert value.authenticated is False
    assert value.principal_subject == ""
    assert value.authentication_method == "unavailable"
    assert value.assurance == "none"


def test_registered_command_old_signature_and_keyword_metadata_are_compatible():
    ctx = _ctx()
    seen = []
    ctx.register_command("old", lambda raw: f"old:{raw}")

    def modern(raw: str, *, invocation_attestation=None):
        seen.append(invocation_attestation)
        return raw

    ctx.register_command("modern", modern)
    att = new_local_attestation(surface="cli", session_id="sid", profile=ctx.profile_name)
    with invocation_attestation_scope(att):
        assert ctx._manager._plugin_commands["old"]["handler"]("x") == "old:x"
        assert ctx._manager._plugin_commands["modern"]["handler"]("y") == "y"
        assert ctx.invocation_attestation is att
    assert seen == [att]
    assert ctx.invocation_attestation is None


def test_tool_arguments_cannot_spoof_attestation_and_slash_dispatch_propagates_to_tool(monkeypatch):
    ctx = _ctx()
    seen = []

    def tool(args, **kwargs):
        seen.append((args, kwargs))
        return "ok"

    ctx.register_tool("attested_tool", "attested", {"name": "attested_tool", "parameters": {}}, tool)
    ctx.register_command(
        "go",
        lambda raw: ctx.dispatch_tool(
            "attested_tool",
            {
                "value": raw,
                "invocation_attestation": "spoof",
                "host_invocation_attestation": "spoof",
                "approval_callback": lambda *_args: "once",
            },
        ),
    )
    att = new_local_attestation(surface="desktop", session_id="desktop-sid", profile=ctx.profile_name)
    with invocation_attestation_scope(att):
        assert ctx._manager._plugin_commands["go"]["handler"]("payload") == "ok"
        assert ctx.dispatch_tool(
            "attested_tool", {"value": "direct"},
            invocation_attestation="spoof", _hermes_invocation_attestation="spoof",
            approval_callback=lambda *_args: "once",
        ) == "ok"

    assert len(seen) == 2
    args, kwargs = seen[0]
    assert "invocation_attestation" not in args
    assert "host_invocation_attestation" not in args
    assert kwargs["invocation_attestation"] is att
    for _, call_kwargs in seen:
        assert "_hermes_invocation_attestation" not in call_kwargs
        assert "approval_callback" not in call_kwargs


def test_task_id_cannot_borrow_attestation_across_execution_contexts():
    att = new_local_attestation(surface="gateway", session_id="shared", profile="default")
    seen = []

    with invocation_attestation_scope(att):
        thread = threading.Thread(target=lambda: seen.append(current_invocation_attestation()))
        thread.start()
        thread.join()

    assert seen == [None]
    with pytest.raises(TypeError):
        current_invocation_attestation(task_id="shared")  # type: ignore[call-arg]


@pytest.mark.asyncio
async def test_context_is_task_local_and_does_not_leak_across_async_tasks():
    first = new_local_attestation(surface="cli", session_id="one", profile="default")
    second = new_local_attestation(surface="cli", session_id="two", profile="default")

    async def read(att):
        with invocation_attestation_scope(att):
            await asyncio.sleep(0)
            return current_invocation_attestation()

    assert await asyncio.gather(read(first), read(second)) == [first, second]
    assert current_invocation_attestation() is None
