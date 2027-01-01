"""
Odoo JSON-2 API client for Odoo 19+

This client uses the v2 JSON-2 API exclusively.
"""

import json
import logging
import os
import re
import threading
import time
import urllib.parse
from typing import Any, Sequence, cast

import requests
from dotenv import load_dotenv
from urllib3.exceptions import ProtocolError, ReadTimeoutError

from .arg_mapping import VERSION_SENSITIVE_METHODS, convert_args_to_v2
from .constants import (
    RATE_LIMIT_MAX_RETRIES,
    RATE_LIMIT_RETRY_DEFAULT_DELAY,
    RATE_LIMIT_RETRY_MAX_DELAY,
    RATE_LIMIT_STATUS,
    SERVER_VERSION_TTL,
    UNKNOWN_OUTCOME_STATUSES,
)
from .safety import is_side_effect_method

logger = logging.getLogger(__name__)


class OdooClient:
    """Client for interacting with Odoo 19+ via JSON-2 API"""

    def __init__(
        self,
        url: str,
        db: str,
        username: str,
        password: str | None = None,
        api_key: str | None = None,
        timeout: int = 30,
        verify_ssl: bool = True,
    ):
        """
        Initialize the Odoo client.

        Args:
            url: Odoo server URL
            db: Database name
            username: Login username
            password: Login password (fallback if no API key)
            api_key: API key for authentication (recommended)
            timeout: Connection timeout in seconds
            verify_ssl: Whether to verify SSL certificates
        """
        # Ensure URL has a protocol
        if not re.match(r"^https?://", url):
            url = f"https://{url}"

        self.url = url.rstrip("/")
        self.db = db
        self.username = username
        self.password = password
        self.api_key = api_key
        self.timeout = timeout
        self.verify_ssl = verify_ssl

        # Priority: api_key > password
        self.auth_credential = api_key if api_key else password
        if not self.auth_credential:
            raise ValueError("Either api_key or password is required")

        # Parse hostname for logging and SaaS detection
        parsed_url = urllib.parse.urlparse(self.url)
        self.hostname = parsed_url.netloc

        # Setup session
        self.session = requests.Session()
        self.session.verify = verify_ssl
        self.session.headers["Content-Type"] = "application/json"

        # Lift the default per-host connection pool from 10 to 20. Bundle and
        # session-bootstrap fan out up to 10 concurrent fetches; without this,
        # any concurrent execute_method call would block waiting for a free
        # connection.
        _adapter = requests.adapters.HTTPAdapter(pool_connections=20, pool_maxsize=20)
        self.session.mount("https://", _adapter)
        self.session.mount("http://", _adapter)

        # Only set X-Odoo-Database for non-SaaS instances.
        # Odoo.com SaaS identifies the DB via subdomain — sending this header causes 404.
        hostname_lower = (parsed_url.hostname or "").lower()
        is_odoo_saas = hostname_lower.endswith(".odoo.com") or hostname_lower == "odoo.com"
        if db and not is_odoo_saas:
            self.session.headers["X-Odoo-Database"] = db

        # JSON-2 authenticates with a bearer API key only — login/password auth
        # was removed in the v2 API. Always send the credential we have as the
        # bearer token (api_key preferred, else the password value). Without a
        # header, requests went out unauthenticated and failed opaquely.
        self.session.headers["Authorization"] = f"Bearer {self.auth_credential}"
        if not api_key and password:
            logger.warning(
                "Authenticating with ODOO_PASSWORD as a bearer token. The Odoo 19 "
                "JSON-2 API only accepts API keys — set ODOO_API_KEY to a valid key. "
                "A login password will be rejected by Odoo with HTTP 401."
            )

        self._version_cache: tuple[float, tuple[int, int]] | None = None

        self._warn_insecure_ssl()

    def _warn_insecure_ssl(self):
        """Emit a security warning when SSL verification is disabled.

        Connection summary (URL / Database / Auth) lives in the verbose
        startup banner in `__main__._print_startup_banner`. This method now
        only carries the SSL-disabled MITM warning, which must fire whenever
        verification is off regardless of MCP_VERBOSE.
        """
        if not self.verify_ssl and self.url.startswith("https://"):
            logger.warning(
                "SSL verification is DISABLED. Connections are vulnerable to MITM attacks. "
                "Set ODOO_VERIFY_SSL=true for production."
            )

    def _execute(self, model: str, method: str, *args, **kwargs) -> Any:
        """
        Execute a method on an Odoo model using JSON-2 API.

        Args:
            model: Model name (e.g., 'res.partner')
            method: Method name (e.g., 'search_read')
            *args: Positional arguments
            **kwargs: Keyword arguments

        Returns:
            Result from Odoo
        """
        url = f"{self.url}/json/2/{model}/{method}"

        # Convert positional args to named args; a few methods differ by server version
        version = self.server_version() if method in VERSION_SENSITIVE_METHODS else None
        payload = convert_args_to_v2(method, tuple(args), kwargs, version)

        try:
            response = self._post_with_rate_limit_retry(url, payload, retry_allowed=not is_side_effect_method(method))

            if response.status_code in UNKNOWN_OUTCOME_STATUSES and is_side_effect_method(method):
                raise ValueError(
                    f"Request failed: {response.status_code} {response.reason} for url: {response.url}"
                    f"{_unknown_outcome_warning(model, method)}"
                )

            # Extract Odoo error details from response body BEFORE raise_for_status
            if response.status_code >= 400:
                try:
                    error_body = response.json()
                    odoo_error = error_body.get("message", "") or error_body.get("name", "")
                    odoo_debug = error_body.get("debug", "")
                    # Build informative error message
                    parts = [f"Request failed: {response.status_code} {response.reason} for url: {response.url}"]
                    if odoo_error:
                        parts.append(f"Odoo error: {odoo_error}")
                    if odoo_debug:
                        # Log full traceback server-side only — never forward to client
                        logger.debug("Server traceback for %s:\n%s", url, odoo_debug)
                    raise ValueError("\n".join(parts))
                except (json.JSONDecodeError, KeyError, AttributeError):
                    # If we can't parse the error body, fall back to raise_for_status
                    response.raise_for_status()

            # JSON-2 returns the bare serialized return value in the body —
            # there is no {"result": ...} envelope (that was the legacy /jsonrpc
            # convention). Unwrapping a "result" key would corrupt any method
            # that legitimately returns a dict containing one.
            return response.json()

        except requests.exceptions.RequestException as e:
            raise self._transport_error(e, model, method)

    def _transport_error(self, e: requests.exceptions.RequestException, model: str, method: str) -> Exception:
        """The exception to raise for a failed request, warning when a side effect may have been applied.

        Only a request that was never sent is free of doubt: a connect timeout, or a refused,
        DNS or TLS failure. requests reports a read timeout after the headers as a
        ConnectionError, so the urllib3 cause decides, not the requests class alone.
        """
        warning = _unknown_outcome_warning(model, method)
        cause = e.args[0] if e.args else None
        if isinstance(e, requests.exceptions.ConnectTimeout):
            return TimeoutError(f"Request timeout after {self.timeout}s: {e}")
        if isinstance(e, requests.exceptions.Timeout) or isinstance(cause, ReadTimeoutError):
            return TimeoutError(f"Request timeout after {self.timeout}s: {e}{warning}")
        if isinstance(cause, ProtocolError):
            return ConnectionError(f"Lost the connection to Odoo before its full answer: {e}{warning}")
        if isinstance(e, requests.exceptions.ConnectionError):
            return ConnectionError(f"Failed to connect to Odoo: {e}")
        return ValueError(f"Request failed: {e}")

    def _post_with_rate_limit_retry(
        self, url: str, payload: dict[str, Any], *, retry_allowed: bool = True
    ) -> requests.Response:
        """POST once, retrying a single time after a 429 Too Many Requests.

        Odoo SaaS throttles bursts (session-bootstrap fans out several
        ``fields_get`` calls at once). The delay honours ``Retry-After`` when
        it is a plain number of seconds, capped at ``RATE_LIMIT_RETRY_MAX_DELAY``;
        any other value falls back to ``RATE_LIMIT_RETRY_DEFAULT_DELAY``. The
        last response — whatever its status — is returned to the normal error
        path so a persistent throttle surfaces as a regular ``429`` error.

        ``retry_allowed`` is False for side-effect methods: a throttle in front
        of Odoo answers before execution, but nothing guarantees that on every
        stack, and re-sending a ``create``/``unlink`` could double-apply it.
        """
        response = self.session.post(url, json=payload, timeout=self.timeout)
        for _ in range(RATE_LIMIT_MAX_RETRIES if retry_allowed else 0):
            if response.status_code != RATE_LIMIT_STATUS:
                break
            delay = _retry_after_delay(response.headers.get("Retry-After"))
            logger.warning("Odoo rate limit (429) on %s — retrying in %.1fs", url, delay)
            time.sleep(delay)
            response = self.session.post(url, json=payload, timeout=self.timeout)
        return response

    def execute_method(self, model: str, method: str, *args, **kwargs) -> Any:
        """Execute an arbitrary method on a model."""
        return self._execute(model, method, *args, **kwargs)

    def server_version(self) -> tuple[int, int] | None:
        """(major, minor) of the connected Odoo, e.g. (19, 3) for saas~19.3; None when unreadable.

        Read from ``GET /web/version`` (rpc addon, the one serving ``/json/2``; auth='none',
        so no group or ACL is needed), which returns ``release.version_info``:
        ``[19, 0, 0, 'final', 0, '']`` or ``['saas~19', 3, 0, 'final', 0, '']``. Kept for
        ``SERVER_VERSION_TTL``; a failed read is not kept, and the caller falls back to
        the 19.0 tables.
        """
        now = time.time()
        if self._version_cache and now - self._version_cache[0] < SERVER_VERSION_TTL:
            return self._version_cache[1]
        try:
            response = self.session.get(f"{self.url}/web/version", timeout=self.timeout)
            response.raise_for_status()
            major, minor = response.json()["version_info"][:2]
            version = (int(str(major).removeprefix("saas~")), int(minor))
        except Exception as e:
            logger.warning("Odoo server version unreadable, using the 19.0 argument tables: %s", e)
            return None
        self._version_cache = (now, version)
        return version

    def get_models(self) -> dict[str, Any]:
        """Get all available models."""
        try:
            result = self._execute("ir.model", "search_read", [], fields=["model", "name"])
            if not result:
                return {"model_names": [], "models_details": {}}

            models = sorted([rec["model"] for rec in result])

            return {
                "model_names": models,
                "models_details": {rec["model"]: {"name": rec.get("name", "")} for rec in result},
            }
        except Exception as e:
            logger.error("Error retrieving models: %s", e)
            return {"model_names": [], "models_details": {}, "error": str(e)}

    def get_model_info(self, model_name: str) -> dict[str, Any]:
        """Get information about a specific model."""
        try:
            result = self._execute(
                "ir.model",
                "search_read",
                [("model", "=", model_name)],
                fields=["name", "model"],
            )
            if not result:
                return {"error": f"Model {model_name} not found"}
            return cast(dict[str, Any], result[0])
        except Exception as e:
            return {"error": str(e)}

    def get_model_fields(self, model_name: str, attributes: Sequence[str] | None = None) -> dict[str, Any]:
        """Get field definitions for a model.

        ``attributes`` narrows the per-field payload to the named keys (Odoo's
        ``fields_get(attributes=...)``). A full definition of a large model is
        ~300 KB; the compact schema views only need a handful of attributes.
        ``None`` requests the complete definition.
        """
        kwargs: dict[str, Any] = {"attributes": list(attributes)} if attributes else {}
        try:
            return cast(dict[str, Any], self._execute(model_name, "fields_get", **kwargs))
        except Exception as e:
            return {"error": str(e)}

    def get_model_doc(self, model_name: str) -> dict[str, Any] | None:
        """Fetch model documentation from /doc-bearer/<model>.json endpoint.

        The api_doc module is auto-installed in Odoo 19 (depends: ['web']).
        Requires the user to have the api_doc.group_allow_doc group.

        Returns the full model doc dict, or None when Odoo refuses it (see
        ``_is_doc_refusal``) — a definitive answer the caller may cache. A failure
        that can clear on retry (network, timeout, 429, 5xx, non-JSON body) raises.
        """
        url = f"{self.url}/doc-bearer/{model_name}.json"
        response = self.session.post(url, json={}, timeout=self.timeout)
        if _is_doc_refusal(response.status_code):
            logger.debug("/doc-bearer/ refused %s: HTTP %s", model_name, response.status_code)
            return None
        response.raise_for_status()
        data = response.json()
        # JSON-2 may wrap in {"result": ...} or return directly
        if isinstance(data, dict) and "result" in data and isinstance(data["result"], dict):
            return cast(dict[str, Any], data["result"])
        return cast("dict[str, Any] | None", data)

    def get_api_index(self) -> dict[str, Any] | None:
        """Fetch /doc-bearer/index.json — every installed module and readable model.

        Same access rule and failure contract as ``get_model_doc``: None for a
        refusal, an exception for anything that can clear on retry.
        """
        url = f"{self.url}/doc-bearer/index.json"
        response = self.session.post(url, json={}, timeout=self.timeout)
        if _is_doc_refusal(response.status_code):
            logger.warning("/doc-bearer/index.json refused: HTTP %s", response.status_code)
            return None
        response.raise_for_status()
        data = response.json()
        return cast("dict[str, Any] | None", data if isinstance(data, dict) else None)

    def search_read(
        self,
        model_name: str,
        domain: list,
        fields: list[str] | None = None,
        offset: int | None = None,
        limit: int | None = None,
        order: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search and read records in one call."""
        kwargs: dict[str, Any] = {}
        if fields is not None:
            kwargs["fields"] = fields
        if offset is not None:
            kwargs["offset"] = offset
        if limit is not None:
            kwargs["limit"] = limit
        if order is not None:
            kwargs["order"] = order

        return cast("list[dict[str, Any]]", self._execute(model_name, "search_read", domain, **kwargs))

    def read_records(self, model_name: str, ids: list[int], fields: list[str] | None = None) -> list[dict[str, Any]]:
        """Read records by IDs."""
        kwargs: dict[str, Any] = {}
        if fields is not None:
            kwargs["fields"] = fields
        return cast("list[dict[str, Any]]", self._execute(model_name, "read", ids, **kwargs))


def _is_doc_refusal(status_code: int) -> bool:
    """Whether a /doc-bearer/ status is Odoo refusing the document, not a passing failure.

    api_doc answers 403 when the user lacks ``api_doc.group_allow_doc`` or read access
    and 404 for an unknown model (``api_doc/controllers/api_doc.py`` @ 19.0). A 429 is
    throttling and clears on retry like a 5xx.
    """
    return 400 <= status_code < 500 and status_code != RATE_LIMIT_STATUS


def _unknown_outcome_warning(model: str, method: str) -> str:
    """What to add to the error of a call that was sent but not answered.

    Odoo does not stop when its client gives up, and a worker can die after it committed,
    so a side effect may be there anyway. Part of the message rather than a response field, so that
    ``execute_method`` and ``batch_execute`` both pass it on. Empty for reads.
    """
    if not is_side_effect_method(method):
        return ""
    return (
        f"\nThis call may have been applied: Odoo may have finished '{method}' on '{model}', or still be running it. "
        f"Do not retry yet: read the affected records first, because a second call can apply it twice."
    )


def _retry_after_delay(header_value: str | None) -> float:
    """Seconds to wait before retrying a 429, from its ``Retry-After`` header.

    Only the delta-seconds form is honoured; the HTTP-date form (and garbage)
    falls back to the default so a bad header never disables the retry.
    """
    try:
        seconds = float(header_value) if header_value is not None else RATE_LIMIT_RETRY_DEFAULT_DELAY
    except (TypeError, ValueError):
        return RATE_LIMIT_RETRY_DEFAULT_DELAY
    if seconds <= 0:
        return RATE_LIMIT_RETRY_DEFAULT_DELAY
    return min(seconds, RATE_LIMIT_RETRY_MAX_DELAY)


def load_config() -> dict[str, str]:
    """Load Odoo configuration from environment or files."""
    # Try .env files
    env_paths = [
        ".env",
        os.path.expanduser("~/.config/odoo/.env"),
    ]

    custom_dir = os.environ.get("ODOO_CONFIG_DIR")
    if custom_dir:
        env_paths.insert(0, os.path.join(os.path.expanduser(custom_dir), ".env"))

    for env_path in env_paths:
        if os.path.exists(env_path):
            logger.info("Loading config from: %s", env_path)
            # The process environment wins: a file must not undo a setting given at
            # launch (MCP_READ_ONLY=true on the command line or by the container).
            load_dotenv(dotenv_path=env_path, override=False)
            break

    # Check environment variables
    required = ["ODOO_URL", "ODOO_DB", "ODOO_USERNAME"]
    if all(var in os.environ for var in required):
        if os.environ.get("ODOO_API_KEY") or os.environ.get("ODOO_PASSWORD"):
            return {
                "url": os.environ["ODOO_URL"],
                "db": os.environ["ODOO_DB"],
                "username": os.environ["ODOO_USERNAME"],
                "password": os.environ.get("ODOO_PASSWORD", ""),
            }

    # Try JSON config files
    config_paths = [
        "./odoo_config.json",
        os.path.expanduser("~/.config/odoo/config.json"),
    ]

    for path in config_paths:
        if os.path.exists(path):
            logger.info("Loading config from: %s", path)
            try:
                with open(path, "r") as f:
                    return cast(dict[str, str], json.load(f))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in config file {path}: {e}") from e

    raise FileNotFoundError(
        "No Odoo configuration found.\n"
        "Set environment variables: ODOO_URL, ODOO_DB, ODOO_USERNAME, ODOO_API_KEY (or ODOO_PASSWORD)\n"
        "Or create a .env file or odoo_config.json"
    )


_client_lock = threading.Lock()
_client_instance: OdooClient | None = None


def get_env_client() -> OdooClient:
    """Get the env-configured Odoo client singleton (stdio / fallback identity)."""
    global _client_instance
    if _client_instance is not None:
        return _client_instance
    with _client_lock:
        if _client_instance is not None:
            return _client_instance
        config = load_config()
        api_key = os.environ.get("ODOO_API_KEY")
        password = os.environ.get("ODOO_PASSWORD") or config.get("password")
        timeout = int(os.environ.get("ODOO_TIMEOUT", "30"))
        verify_ssl = os.environ.get("ODOO_VERIFY_SSL", "1").lower() in ["1", "true", "yes"]
        _client_instance = OdooClient(
            url=config["url"],
            db=config["db"],
            username=config["username"],
            password=password,
            api_key=api_key,
            timeout=timeout,
            verify_ssl=verify_ssl,
        )
        return _client_instance


def get_odoo_client() -> OdooClient:
    """Get the Odoo client for the current caller.

    When an authenticated registry user is present (multi-user HTTP mode),
    returns their personal client — Odoo actions run as the real user. In
    stdio mode or with the static MCP_API_KEY fallback, returns the
    env-configured singleton (today's behavior, unchanged).
    """
    from .user_clients import get_client_for_current_user

    client = get_client_for_current_user()
    if client is not None:
        return client
    return get_env_client()
