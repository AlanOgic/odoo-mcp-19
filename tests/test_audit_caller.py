"""Every safety audit entry says who made the call.

Odoo records the author of a write that happened; only this log sees the calls that
were blocked or left unconfirmed. The identity goes through the real verifier and the
contextvar FastMCP's bearer middleware sets; only the Odoo client is faked.
"""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastmcp.server.auth import StaticTokenVerifier
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser

import odoo_mcp.user_clients as user_clients
import odoo_mcp.users_db as users_db_module
from odoo_mcp import server
from odoo_mcp.auth_verifier import ENV_ADMIN_CLIENT_ID, DbTokenVerifier
from odoo_mcp.safety import CallerIdentity, audit_log, classify_operation
from odoo_mcp.users_db import UsersDb

STATIC_KEY = "static-operator-key"
MARKER = "[SAFETY AUDIT] "
BLOCKED_OP = {"model": "ir.rule", "method": "unlink", "args_json": "[[1]]"}
GATED_OP = {"model": "res.partner", "method": "unlink", "args_json": "[[1]]"}


@pytest.fixture(autouse=True)
def _audited_server(monkeypatch):
    client = MagicMock()
    client.execute_method.return_value = True
    client.get_model_doc.return_value = None
    monkeypatch.setattr(server, "get_odoo_client", lambda: client)
    monkeypatch.setenv("MCP_SAFETY_AUDIT", "true")
    monkeypatch.setattr(user_clients, "_serving_stdio", False)
    monkeypatch.setattr(user_clients, "_registry", None)
    monkeypatch.setattr(users_db_module, "_users_db", None)


@pytest.fixture
def registry(monkeypatch, users_db_seed):
    monkeypatch.setenv("USERS_DB_PATH", str(users_db_seed.db_path))
    return users_db_seed


@pytest.fixture
def sign_in():
    """Verify a key and install its token where the bearer middleware puts it."""
    resets = []

    def _sign_in(verifier, key):
        token = asyncio.run(verifier.verify_token(key))
        assert token is not None
        resets.append(auth_context_var.set(AuthenticatedUser(token)))
        return token

    yield _sign_in
    for reset in reversed(resets):
        auth_context_var.reset(reset)


@pytest.fixture
def entries(caplog):
    caplog.set_level("INFO", logger="odoo_mcp.safety")

    def _entries() -> list[dict]:
        return [json.loads(r.message.split(MARKER, 1)[1]) for r in caplog.records if MARKER in r.message]

    return _entries


def _execute(op, **kwargs):
    return server.execute_method(ctx=None, **op, **kwargs)


def _batch(*ops, **kwargs):
    return asyncio.run(server.batch_execute(operations=list(ops), progress=AsyncMock(), **kwargs))


class TestWhoTheEntryNames:
    def test_a_registry_user(self, registry, sign_in, entries):
        sign_in(DbTokenVerifier(UsersDb(registry.db_path)), registry.keys["member_odoo"])

        _execute(GATED_OP)

        expected = {"auth": "registry", "user_id": registry.user_ids["member"], "role": "support"}
        assert [e["caller"] for e in entries()] == [expected]

    def test_the_static_key_beside_a_registry(self, registry, sign_in, entries):
        sign_in(DbTokenVerifier(UsersDb(registry.db_path), static_api_key=STATIC_KEY), STATIC_KEY)

        _execute(GATED_OP)

        assert [e["caller"] for e in entries()] == [{"auth": "static", "user_id": None, "role": "admin"}]

    def test_the_static_key_alone(self, sign_in, entries):
        verifier = StaticTokenVerifier(tokens={STATIC_KEY: {"client_id": "mcp-client", "scopes": ["read", "write"]}})
        sign_in(verifier, STATIC_KEY)

        _execute(GATED_OP)

        assert [e["caller"] for e in entries()] == [{"auth": "static", "user_id": None, "role": None}]

    def test_stdio(self, monkeypatch, entries):
        monkeypatch.setattr(user_clients, "_serving_stdio", True)

        _execute(GATED_OP)

        assert [e["caller"] for e in entries()] == [{"auth": "stdio", "user_id": None, "role": None}]

    def test_http_without_authentication(self, entries):
        _execute(GATED_OP)

        assert [e["caller"] for e in entries()] == [{"auth": "none", "user_id": None, "role": None}]

    def test_a_registry_user_whose_id_reads_env_admin_is_still_a_registry_user(self, registry, sign_in):
        token = sign_in(DbTokenVerifier(UsersDb(registry.db_path)), registry.keys["member_odoo"])
        token.client_id = ENV_ADMIN_CLIENT_ID

        assert user_clients.current_caller() == CallerIdentity("registry", ENV_ADMIN_CLIENT_ID, "support")


class TestEveryOutcomeNamesTheCaller:
    """Blocked, unconfirmed and executed calls, through both write tools."""

    @pytest.fixture(autouse=True)
    def member(self, registry, sign_in):
        sign_in(DbTokenVerifier(UsersDb(registry.db_path)), registry.keys["member_odoo"])
        return registry.user_ids["member"]

    @pytest.mark.parametrize("call", [_execute, _batch])
    @pytest.mark.parametrize("op", [BLOCKED_OP, GATED_OP])
    def test_a_call_that_does_not_run(self, call, op, member, entries):
        call(op)

        assert [(e["caller"]["user_id"], e["executed"]) for e in entries()] == [(member, False)]

    @pytest.mark.parametrize("call", [_execute, _batch])
    def test_a_call_that_runs(self, call, monkeypatch, member, entries):
        monkeypatch.setenv("MCP_SAFETY_MODE", "permissive")

        call({"model": "res.partner", "method": "write", "args_json": '[[1], {"name": "Renamed"}]'})

        assert [(e["caller"]["user_id"], e["executed"]) for e in entries()] == [(member, True)]


class TestWhatTheEntryMustNotDo:
    def test_no_name_email_or_key_is_logged(self, registry, sign_in, caplog, entries):
        sign_in(DbTokenVerifier(UsersDb(registry.db_path)), registry.keys["member_odoo"])

        _execute(GATED_OP)

        assert entries()
        for private in ("Thierry Support", "member@cyanview.com", registry.keys["member_odoo"]):
            assert private not in caplog.text

    def test_a_lost_identity_is_refused_not_logged_as_the_operator(self, registry, entries):
        with pytest.raises(PermissionError, match="authenticated"):
            user_clients.current_caller()

        assert _execute(GATED_OP).success is False
        assert entries() == []

    def test_an_audit_call_cannot_leave_the_caller_out(self):
        classification = classify_operation("res.partner", "unlink", [[1]])

        with pytest.raises(TypeError, match="caller"):
            audit_log(classification, confirmed=False, executed=False)
