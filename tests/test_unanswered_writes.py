"""A write sent but never answered has an unknown outcome: the agent must be told not to just retry.

Odoo keeps running a request whose client gave up, and a worker can die after it committed,
so an unanswered ``create`` may exist already and a blind retry would duplicate it. Reads, and calls that never
reached Odoo, carry no such warning.
"""

import asyncio
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import AsyncMock, MagicMock

import pytest
import requests

from odoo_mcp import server
from odoo_mcp.odoo_client import OdooClient

WARNING = "may have been applied"
PROXY_GAVE_UP = [502, 504]


@pytest.fixture
def client(monkeypatch):
    """A real OdooClient behind the tools; only its HTTP session is faked."""
    odoo = OdooClient(url="https://odoo.example.com", db="test", username="user", api_key="key")
    odoo.session.post = MagicMock(side_effect=requests.exceptions.ReadTimeout("read timed out"))
    monkeypatch.setattr(server, "get_odoo_client", lambda: odoo)
    monkeypatch.setattr(server, "_reject_private_method", lambda *args: None)
    monkeypatch.setenv("MCP_SAFETY_MODE", "permissive")
    return odoo


def _proxy_answer(status: int) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response.reason = "Proxy error"
    response.url = "https://odoo.example.com/json/2/res.partner/create"
    response._content = b"<html>proxy error page</html>"
    return response


@pytest.fixture
def real_odoo(monkeypatch):
    """Put a real HTTP server behind the tools: ``answer(handler, release)`` runs once it read the request."""
    release = threading.Event()
    servers = []

    def _serve(answer):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                answer(self, release)
                self.close_connection = True

            def log_message(self, *args):
                pass

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        url = f"http://127.0.0.1:{httpd.server_port}"
        odoo = OdooClient(url=url, db="test", username="user", api_key="key", timeout=1)
        monkeypatch.setattr(server, "get_odoo_client", lambda: odoo)

    yield _serve
    release.set()
    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()


def _announce_a_body(handler) -> None:
    handler.send_response(200)
    handler.send_header("Content-Length", "10")
    handler.end_headers()


def _stall_after_headers(handler, release) -> None:
    _announce_a_body(handler)
    release.wait(timeout=10)


def _hang_up(handler, release) -> None:
    """What a killed Odoo worker looks like: the request was read, no byte comes back."""


def _hang_up_mid_body(handler, release) -> None:
    _announce_a_body(handler)
    handler.wfile.write(b"12")


def _create():
    return server.execute_method(ctx=None, model="res.partner", method="create", args_json='[[{"name": "Test"}]]')


class TestExecuteMethod:
    def test_a_write_that_times_out_warns_it_may_have_been_applied(self, client):
        response = _create()

        assert response.success is False
        assert "Request timeout after 30s" in response.error
        assert WARNING in response.error
        assert "res.partner" in response.error

    def test_a_method_not_known_as_a_read_is_warned_about_too(self, client):
        response = server.execute_method(ctx=None, model="sale.order", method="message_post", args_json="[[1]]")

        assert WARNING in response.error

    @pytest.mark.parametrize("status", PROXY_GAVE_UP)
    def test_a_write_a_proxy_gave_up_on_is_warned_about(self, client, status):
        client.session.post = MagicMock(return_value=_proxy_answer(status))

        response = _create()

        assert str(status) in response.error
        assert WARNING in response.error

    def test_a_read_that_times_out_is_not_warned_about(self, client):
        response = server.execute_method(ctx=None, model="res.partner", method="search_count", args_json="[[]]")

        assert "Request timeout after 30s" in response.error
        assert WARNING not in response.error

    @pytest.mark.parametrize("status", PROXY_GAVE_UP)
    def test_a_read_a_proxy_gave_up_on_is_not_warned_about(self, client, status):
        client.session.post = MagicMock(return_value=_proxy_answer(status))

        response = server.execute_method(ctx=None, model="res.partner", method="search_count", args_json="[[]]")

        assert str(status) in response.error
        assert WARNING not in response.error

    def test_a_write_that_never_connected_is_not_warned_about(self, client):
        """Nothing was sent, so a retry is safe: a warning here would be a false alarm."""
        client.session.post = MagicMock(side_effect=requests.exceptions.ConnectTimeout("no route"))

        response = _create()

        assert "Request timeout after 30s" in response.error
        assert WARNING not in response.error

    def test_a_write_whose_answer_stalls_after_the_headers_is_warned_about(self, client, real_odoo):
        """requests reports this read timeout as a ConnectionError, not as a Timeout."""
        real_odoo(_stall_after_headers)

        response = _create()

        assert "Request timeout after 1s" in response.error
        assert WARNING in response.error

    @pytest.mark.parametrize("answer", [_hang_up, _hang_up_mid_body])
    def test_a_write_whose_connection_drops_is_warned_about(self, client, real_odoo, answer):
        real_odoo(answer)

        response = _create()

        assert "Lost the connection to Odoo" in response.error
        assert WARNING in response.error

    @pytest.mark.parametrize("answer", [_hang_up, _hang_up_mid_body])
    def test_a_read_whose_connection_drops_is_not_warned_about(self, client, real_odoo, answer):
        real_odoo(answer)

        response = server.execute_method(ctx=None, model="res.partner", method="search_count", args_json="[[]]")

        assert "Lost the connection to Odoo" in response.error
        assert WARNING not in response.error

    def test_a_refused_connection_is_not_warned_about(self, monkeypatch, client):
        """A real refusal: nothing listens on the port, so nothing was sent."""
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{probe.getsockname()[1]}"
        odoo = OdooClient(url=url, db="test", username="user", api_key="key", timeout=1)
        monkeypatch.setattr(server, "get_odoo_client", lambda: odoo)

        response = _create()

        assert "Failed to connect to Odoo" in response.error
        assert WARNING not in response.error


class TestBatchExecute:
    OPERATIONS = [{"model": "res.partner", "method": "create", "args_json": json.dumps([[{"name": "Test"}]])}]

    @pytest.mark.parametrize("atomic", [True, False])
    def test_the_timed_out_operation_carries_the_warning(self, client, atomic):
        response = asyncio.run(server.batch_execute(operations=self.OPERATIONS, atomic=atomic, progress=AsyncMock()))

        assert response.success is False
        assert WARNING in response.results[0].error
