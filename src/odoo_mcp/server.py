"""
MCP Server for Odoo 19+

Provides MCP tools and resources for interacting with Odoo ERP via JSON-2 API.

MCP 2025-11-25 Features:
- Background Tasks (SEP-1686) - Async operations with progress tracking
- Icons (SEP-973) - Visual icons for server and components
- Structured Output Schemas - Typed Pydantic responses
- User Elicitation - Interactive configuration
"""

import asyncio
import functools
import hashlib
import json
import logging
import re
import secrets
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, TypeVar

import anyio
from fastmcp import Context
from fastmcp.dependencies import Progress

from . import prompts as _prompts  # noqa: F401 -- import triggers prompt registration
from . import resources as _resources  # noqa: F401 -- import triggers resource registration
from .app import ODOO_ICON, mcp  # noqa: F401 -- mcp import triggers FastMCP setup
from .arg_mapping import VERSION_SENSITIVE_METHODS, convert_args_to_v2
from .constants import (
    _READ_RESOURCE_MAX_CHARS,
    COMPACT_FIELD_ATTRIBUTES,
    DEFAULT_LIMIT,
    MAX_LIMIT,
    PRIVATE_METHOD_HINTS,
    _merge_context,
    _validate_method,
    _validate_model,
)
from .models import (
    BatchExecuteResponse,
    BatchOperationResult,
    ExecuteMethodResponse,
    IssueAnalysis,
)
from .odoo_client import get_odoo_client
from .safety import (
    BLOCKED_MODELS,
    CallerIdentity,
    RiskLevel,
    SafetyClassification,
    audit_log,
    classify_batch,
    classify_operation,
    is_side_effect_method,
)
from .safety_profile import get_profile
from .user_clients import current_caller
from .utils import (
    _dumps,
    _get_live_doc,
    _track_model_issue,
    fit_json_to_budget,
    get_error_suggestion,
    get_fields_for_model,
)

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


async def _run_blocking(fn: Callable[..., _T], /, *args: Any, **kwargs: Any) -> _T:
    """Run a synchronous OdooClient call in the anyio worker threadpool.

    ``batch_execute`` is ``async def`` (it reports
    progress), but ``OdooClient`` is built on synchronous ``requests``. Calling
    it inline would block the event loop for the whole round-trip — in HTTP
    multi-user mode a 100-op batch would freeze every session for 100 × RTT.
    Contextvars propagate through ``anyio.to_thread``, so ``get_odoo_client()``
    and the current access token resolve exactly as on the loop thread.
    """
    return await anyio.to_thread.run_sync(functools.partial(fn, *args, **kwargs))


# ----- Confirmation Token Store -----
# Stateful nonces that tie a confirmed=True re-call to the original safety classification
# AND the original payload (args/kwargs/operations/params). Prevents an agent from bypassing
# the gate by passing confirmed=true with substituted arguments.

# token → (timestamp, model, method, payload_digest)
_CONFIRMATION_TOKENS: dict[str, tuple[float, str, str, str]] = {}
_CONFIRMATION_LOCK = threading.Lock()
_CONFIRMATION_TTL = 120  # seconds


def _payload_digest(payload: Any) -> str:
    """SHA-256 hex digest of a JSON-serializable payload, with sorted keys for determinism.

    Used to bind a confirmation token to the exact arguments seen at gate-issue time.
    Any change between issue and consume — added IDs, swapped model on a resolve target,
    different operation count or content — produces a different digest, invalidating the token.
    """
    serialized = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _issue_confirmation_token(model: str, method: str, payload_digest: str) -> str:
    """Issue a short-lived nonce for a pending confirmation."""
    token = secrets.token_urlsafe(16)
    now = time.time()
    with _CONFIRMATION_LOCK:
        # Evict expired tokens
        expired = [k for k, (ts, *_) in _CONFIRMATION_TOKENS.items() if now - ts > _CONFIRMATION_TTL]
        for k in expired:
            del _CONFIRMATION_TOKENS[k]
        _CONFIRMATION_TOKENS[token] = (now, model, method, payload_digest)
    return token


def _validate_confirmation_token(token: str | None, model: str, method: str, payload_digest: str) -> str | None:
    """Validate and consume a confirmation token. Returns error message or None if valid."""
    if not token:
        return "confirmed=true requires a confirmation_token from the safety gate response."
    with _CONFIRMATION_LOCK:
        entry = _CONFIRMATION_TOKENS.pop(token, None)
    if not entry:
        return "Confirmation token is invalid or already used."
    ts, stored_model, stored_method, stored_digest = entry
    if time.time() - ts > _CONFIRMATION_TTL:
        return f"Confirmation token expired (>{_CONFIRMATION_TTL}s). Re-call without confirmed=true to get a new token."
    if stored_model != model or stored_method != method:
        return f"Confirmation token was issued for {stored_model}.{stored_method}, not {model}.{method}."
    if stored_digest != payload_digest:
        return (
            "Confirmation token was issued for a different payload. The arguments must match "
            "exactly between the gate response and the confirmation re-call. Re-call without "
            "confirmed=true to get a new token for the current payload."
        )
    return None


# ----- Shared guards for the write-capable tools -----


def _elapsed_ms(start_time: float) -> float:
    return round((time.time() - start_time) * 1000, 2)


def _read_only_error(subject: str) -> str:
    """Uniform rejection text for the MCP_READ_ONLY / locked-mode kill-switch."""
    return (
        f"read-only mode is active: {subject}. Set MCP_READ_ONLY=false to enable "
        f"writes (or change MCP_SAFETY_MODE away from 'locked' if MCP_READ_ONLY "
        f"is not set explicitly)."
    )


@dataclass(frozen=True)
class _GateDecision:
    """Outcome of the confirmation gate for one gated operation.

    ``outcome`` is ``"issue"`` (first call — hand ``token`` back to the caller),
    ``"reject"`` (confirmed re-call with a bad token — surface ``error``) or
    ``"proceed"`` (token validated and consumed).
    """

    outcome: str
    token: str | None = None
    error: str | None = None


def _confirmation_gate(
    model_key: str,
    method_key: str,
    payload: Any,
    confirmed: bool,
    confirmation_token: str | None,
) -> _GateDecision:
    """Issue a token on the first call; validate and consume it on the confirmed re-call.

    ``payload`` is the exact operation content the token must be bound to —
    post-resolve args/kwargs for ``execute_method``, the operations list for
    ``batch_execute``. Its digest is what stops a re-call from substituting
    arguments after the gate was shown.
    """
    digest = _payload_digest(payload)
    if not confirmed:
        return _GateDecision("issue", token=_issue_confirmation_token(model_key, method_key, digest))
    error = _validate_confirmation_token(confirmation_token, model_key, method_key, digest)
    if error:
        return _GateDecision("reject", error=f"Confirmation rejected: {error}")
    return _GateDecision("proceed")


# ----- execute_method phases -----


def _parse_json_args(args_json: str | None, kwargs_json: str | None) -> tuple[list, dict, str | None]:
    """Decode the JSON-string parameters and merge MCP_DEFAULT_CONTEXT.

    Returns ``(args, kwargs, error)``; ``error`` is set on malformed input.
    """
    args: list = []
    kwargs: dict = {}
    if args_json:
        try:
            args = json.loads(args_json)
        except json.JSONDecodeError as e:
            return [], {}, f"Invalid args_json: {e}"
        if not isinstance(args, list):
            return [], {}, "args_json must be a JSON array"
    if kwargs_json:
        try:
            kwargs = json.loads(kwargs_json)
        except json.JSONDecodeError as e:
            return [], {}, f"Invalid kwargs_json: {e}"
        if not isinstance(kwargs, dict):
            return [], {}, "kwargs_json must be a JSON object"
        # Odoo builds its context with dict(context), so a list of pairs would be one
        # there while every check here reads a dict.
        if kwargs.get("context") is not None and not isinstance(kwargs["context"], dict):
            return [], {}, "kwargs_json 'context' must be a JSON object"
    merged_ctx = _merge_context(kwargs.get("context"))
    if merged_ctx is not None:
        kwargs = {**kwargs, "context": merged_ctx}
    return args, kwargs, None


def _lookup_resolve_target(
    odoo: Any, field_name: str, spec: Any, start_time: float
) -> tuple[int | None, ExecuteMethodResponse | None]:
    """Resolve one ``resolve_json`` entry to a record id via ``name_search``."""
    target_model = spec.get("model") if isinstance(spec, dict) else None
    search_term = spec.get("search") if isinstance(spec, dict) else None
    if not target_model or not search_term:
        return None, ExecuteMethodResponse(
            success=False, error=f"resolve_json['{field_name}'] requires 'model' and 'search' keys"
        )
    model_err = _validate_model(target_model)
    if model_err:
        return None, ExecuteMethodResponse(success=False, error=f"resolve_json['{field_name}']: {model_err}")
    # Block reads against security-critical models
    if target_model in BLOCKED_MODELS:
        return None, ExecuteMethodResponse(
            success=False, error=f"resolve_json['{field_name}']: model '{target_model}' is blocked for safety."
        )
    # The lookup *and* the unpacking of its result share one boundary: a malformed
    # name_search tuple must surface as a resolve_json failure, not as a generic error.
    try:
        matches = odoo.execute_method(target_model, "name_search", name=search_term, limit=5)
        if not matches:
            return None, ExecuteMethodResponse(
                success=False,
                error=f"resolve_json: No match for '{search_term}' in {target_model}",
                hint=f"Search {target_model} manually to find the correct record",
                execution_time_ms=_elapsed_ms(start_time),
            )
        if len(matches) > 1:
            options = [f"  {m[0]}: {m[1]}" for m in matches[:5]]
            return None, ExecuteMethodResponse(
                success=False,
                error=f"resolve_json: Ambiguous match for '{search_term}' in {target_model} ({len(matches)} results)",
                hint="Multiple matches found:\n" + "\n".join(options) + "\nUse the numeric ID directly instead.",
                execution_time_ms=_elapsed_ms(start_time),
            )
        return matches[0][0], None
    except Exception as e:
        return None, ExecuteMethodResponse(
            success=False,
            error=f"resolve_json: Failed to resolve '{field_name}': {e}",
            execution_time_ms=_elapsed_ms(start_time),
        )


def _inject_resolved_values(method: str, args: list, resolved: dict[str, int]) -> list:
    """Return a copy of ``args`` with the resolved ids merged into the vals dict(s)."""
    if not resolved or not args:
        return args
    if method == "write" and len(args) >= 2 and isinstance(args[1], dict):
        return [args[0], {**args[1], **resolved}, *args[2:]]
    if method == "create":
        if isinstance(args[0], dict):
            return [{**args[0], **resolved}, *args[1:]]
        if isinstance(args[0], list):
            vals_list = [{**vals, **resolved} if isinstance(vals, dict) else vals for vals in args[0]]
            return [vals_list, *args[1:]]
    return args


def _resolve_many2one_names(
    odoo: Any, resolve_json: str, method: str, args: list, start_time: float
) -> tuple[list, ExecuteMethodResponse | None]:
    """Apply ``resolve_json``: name_search every entry and inject the ids into the payload."""
    try:
        resolves = json.loads(resolve_json)
    except json.JSONDecodeError as e:
        return args, ExecuteMethodResponse(success=False, error=f"Invalid resolve_json: {e}")
    if not isinstance(resolves, dict):
        return args, ExecuteMethodResponse(success=False, error="resolve_json must be a JSON object")
    resolved: dict[str, int] = {}
    for field_name, spec in resolves.items():
        record_id, failure = _lookup_resolve_target(odoo, field_name, spec, start_time)
        if failure:
            return args, failure
        resolved[field_name] = record_id  # type: ignore[assignment]
    return _inject_resolved_values(method, args, resolved), None


def _reject_private_method(model: str, method: str, start_time: float) -> ExecuteMethodResponse | None:
    """Refuse ``@api.private`` methods: static hint table first, then the live /doc-bearer/ check."""
    if method in PRIVATE_METHOD_HINTS:
        return ExecuteMethodResponse(
            success=False,
            error=f"Method '{method}' is @api.private and cannot be called via RPC.",
            hint=PRIVATE_METHOD_HINTS[method],
            execution_time_ms=_elapsed_ms(start_time),
        )
    if method.startswith("_"):
        live_doc = _get_live_doc(model)
        if live_doc and method not in live_doc.get("methods", {}):
            return ExecuteMethodResponse(
                success=False,
                error=f"Method '{method}' is not a public method on {model}. It may be @api.private or doesn't exist.",
                hint=f"Use odoo://methods/{model} to see available public methods.",
                execution_time_ms=_elapsed_ms(start_time),
            )
    return None


def _fields_loader(odoo: Any) -> Callable[[str], dict]:
    """Schema loader for the classifier's relational check (cached compact fields_get)."""
    return lambda model: get_fields_for_model(odoo, model, attributes=COMPACT_FIELD_ATTRIBUTES)


def _classify_and_gate(
    odoo: Any,
    model: str,
    method: str,
    args: list,
    kwargs: dict,
    confirmed: bool,
    confirmation_token: str | None,
    start_time: float,
) -> tuple[ExecuteMethodResponse | None, SafetyClassification]:
    """Run the safety classifier, the payload pre-flight and the confirmation gate.

    Returns ``(response, classification)``: the response to send when the call must
    stop here (blocked, token issued, token rejected, payload invalid), or ``None``
    when execution may proceed. The classification is always returned so the
    success response can report it — a caller must be able to see *why* a write
    was or was not gated.
    """
    caller = current_caller()
    classification = classify_operation(
        model, method, args, kwargs, role=caller.role, fields_loader=_fields_loader(odoo)
    )

    if classification.risk_level == RiskLevel.BLOCKED:
        audit_log(classification, confirmed=confirmed, executed=False, caller=caller)
        return (
            ExecuteMethodResponse(
                success=False,
                # Blocked is final: no token exists, so the call is not pending.
                pending_confirmation=False,
                safety=classification,
                error=classification.blocked_reason,
                hint="Use the Odoo web interface instead.",
                execution_time_ms=_elapsed_ms(start_time),
            ),
            classification,
        )

    if classification.requires_confirmation:
        # Payload pre-flight against live fields_get — only when the profile asks
        # for it AND this is a write-shaped call — so a typo'd field fails before
        # a gate round-trip is spent on it.
        if get_profile().validate_payloads and is_side_effect_method(method):
            from .safety import validate_payload_against_schema as _validate_payload

            validation = _validate_payload(odoo, model, method, args=args, kwargs=kwargs)
            if not validation.ok:
                return (
                    ExecuteMethodResponse(
                        success=False,
                        safety=classification,
                        error="Payload validation failed:\n  - " + "\n  - ".join(validation.errors),
                        hint=f"Read odoo://model/{model}/quick-schema for the field list.",
                        execution_time_ms=_elapsed_ms(start_time),
                    ),
                    classification,
                )

        # Args/kwargs are post-resolve_json and post-context-merge, so the digest
        # captures what would actually be sent to Odoo.
        decision = _confirmation_gate(model, method, {"args": args, "kwargs": kwargs}, confirmed, confirmation_token)
        if decision.outcome == "issue":
            audit_log(classification, confirmed=False, executed=False, caller=caller)
            message = classification.reason
            if classification.cascade_warning:
                message += f"\n\nWARNING: {classification.cascade_warning}"
            return (
                ExecuteMethodResponse(
                    success=False,
                    pending_confirmation=True,
                    safety=classification,
                    error=message,
                    hint=(
                        f"Re-call execute_method with confirmed=true and "
                        f"confirmation_token='{decision.token}' to proceed."
                    ),
                    execution_time_ms=_elapsed_ms(start_time),
                ),
                classification,
            )
        if decision.outcome == "reject":
            return (
                ExecuteMethodResponse(
                    success=False,
                    safety=classification,
                    error=decision.error,
                    execution_time_ms=_elapsed_ms(start_time),
                ),
                classification,
            )

    if classification.risk_level != RiskLevel.SAFE:
        audit_log(classification, confirmed=confirmed, executed=True, caller=caller)
    return None, classification


def _apply_search_defaults(method: str, args: list, kwargs: dict) -> tuple[list, dict]:
    """Default/cap the search limit and unwrap a double-wrapped ``[[domain]]``.

    ``search`` / ``search_read`` come back as named arguments only, so a limit given
    positionally is seen (and capped) like one given by name.
    """
    if method in ("search", "search_read", "search_count") and args:
        domain = args[0]
        if isinstance(domain, list) and len(domain) == 1 and isinstance(domain[0], list):
            if domain[0] and isinstance(domain[0][0], list):
                args = [domain[0], *args[1:]]
    if method in ("search", "search_read"):
        kwargs = convert_args_to_v2(method, tuple(args), kwargs)
        kwargs["limit"] = _bounded_limit(kwargs.get("limit"))
        args = []
    return args, kwargs


def _bounded_limit(limit: Any) -> int:
    """The limit to send: the default unless ``limit`` is a positive int, capped at MAX_LIMIT.

    Odoo adds LIMIT only for a truthy value, so 0, false and null mean "every record".
    Any other non-integer is an error: sending the default instead would return more
    than a limit of "10" asked for.
    """
    if limit is None or limit is False:
        return DEFAULT_LIMIT
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError(f"'limit' must be an integer, got {limit!r}.")
    if limit <= 0:
        return DEFAULT_LIMIT
    return min(limit, MAX_LIMIT)


def _full_page_note(method: str, kwargs: dict, result: Any) -> str | None:
    """Say that more records may exist when a search returned exactly its limit."""
    if method not in ("search", "search_read") or not isinstance(result, list):
        return None
    limit = kwargs.get("limit")
    if len(result) != limit:
        return None
    offset = kwargs.get("offset")
    next_offset = limit + (offset if isinstance(offset, int) and not isinstance(offset, bool) else 0)
    return (
        f"Returned {limit} records, which is the limit sent: more may match. A limit of 0, false or null "
        f"is not 'no limit' here (default {DEFAULT_LIMIT}, maximum {MAX_LIMIT}). Fetch the next page with "
        f'"offset": {next_offset} and a stable "order" (e.g. "id"), until a page is shorter than the '
        f"limit; search_count gives the total. See odoo://pagination."
    )


def _search_read_fallback(
    odoo: Any, model: str, kwargs: dict, error_msg: str, start_time: float
) -> ExecuteMethodResponse:
    """Retry a failed ``search_read`` as ``search`` + ``read`` and record the runtime issue.

    ``kwargs`` is the named form ``_apply_search_defaults`` built: reading the raw
    kwargs turned a positional domain into [] and returned unfiltered records.
    """
    domain = kwargs.get("domain", [])
    fields = kwargs.get("fields", [])
    context = kwargs.get("context")
    try:
        search_kwargs: dict[str, Any] = {
            "domain": domain,
            "limit": kwargs.get("limit", 100),
            "offset": kwargs.get("offset", 0),
        }
        if kwargs.get("order"):
            search_kwargs["order"] = kwargs["order"]
        if context:
            search_kwargs["context"] = context
        ids = odoo.execute_method(model, "search", **search_kwargs)

        result: Any = []
        if ids:
            read_kwargs: dict[str, Any] = {}
            if fields:
                read_kwargs["fields"] = fields
            if context:
                read_kwargs["context"] = context
            result = odoo.execute_method(model, "read", ids, **read_kwargs)

        analysis = _track_model_issue(model, "search_read", error_msg, domain=domain, fields=fields)
        return ExecuteMethodResponse(
            success=True,
            result=result,
            fallback_used=True,
            issue_analysis=IssueAnalysis(
                category=analysis["category"],
                cause=analysis["cause"],
                domain_patterns=analysis["domain_patterns"],
                problematic_fields=analysis.get("problematic_fields", []),
                suggested_solutions=analysis["solutions"][:2],
                model_specific_advice=analysis.get("model_specific_advice", []),
            ),
            note=f"Fallback search+read used. Cause: {analysis['cause']}",
            execution_time_ms=_elapsed_ms(start_time),
        )
    except Exception as fallback_error:
        return ExecuteMethodResponse(
            success=False,
            error=f"{error_msg}; Fallback also failed: {fallback_error}",
            suggestion=(
                "Both search_read and fallback search+read failed. " "Check odoo://model-limitations for known issues."
            ),
            execution_time_ms=_elapsed_ms(start_time),
        )


_MISSING_METHOD_PATTERNS = ("the method", "does not exist")
# Local refusal of a method removed after 19.0 (arg_mapping): it already names the replacement.
_VERSION_REFUSAL_PATTERN = "does not exist on odoo"
# Odoo's JSON-2 controller: "the model 'x.y' does not exist".
_MISSING_MODEL_RE = re.compile(r"the model '[^']+' does not exist")
# No bare "does not exist": it is also in "the model ... does not exist", in version refusals
# and in "Record does not exist or has been deleted", none of which is about a field name.
_FIELD_ERROR_PATTERNS = ("invalid field", "unknown field", "field_get", "keyerror", "no field")


def _is_field_error(error_msg: str) -> bool:
    lowered = error_msg.lower()
    return any(p in lowered for p in _FIELD_ERROR_PATTERNS)


def _failure_response(model: str, method: str, error_msg: str, start_time: float) -> ExecuteMethodResponse:
    """Wrap an Odoo error with a pattern-matched suggestion and a schema hint."""
    suggestion = get_error_suggestion(error_msg, model, method)
    hint = None
    lowered = error_msg.lower()
    if _VERSION_REFUSAL_PATTERN in lowered:
        hint = None  # the error itself names the replacement and odoo://api/version-drift
    elif _MISSING_MODEL_RE.search(lowered):
        hint = (
            "Read odoo://find-model/{concept} to find the model by what it holds, odoo://models for the list, or "
            "odoo://api/version-drift if it was renamed."
        )
    elif all(p in lowered for p in _MISSING_METHOD_PATTERNS):
        hint = (
            f"'{method}' does not exist on '{model}' in this Odoo version. Read odoo://methods/{model} for the "
            f"methods that exist, or odoo://api/version-drift for renamed and removed ones."
        )
    elif _is_field_error(error_msg):
        hint = (
            f"Field name error detected. Read odoo://model/{model}/fields to get exact field names "
            f"(odoo://model/{model}/quick-schema for the short list). A field that used to exist may be renamed: "
            f"odoo://api/version-drift."
        )
    elif suggestion:
        hint = f"Check odoo://methods/{model} or odoo://module-knowledge for special methods"
    return ExecuteMethodResponse(
        success=False,
        error=error_msg,
        suggestion=suggestion,
        hint=hint,
        execution_time_ms=_elapsed_ms(start_time),
    )


# ----- MCP Tools (execute_method, batch_execute, read_resource) -----

# Icon list for tools (reusable)
_tool_icons = [ODOO_ICON] if ODOO_ICON else None


@mcp.tool(
    description="""Execute ANY Odoo method on ANY model.

    This is the universal tool for full Odoo API access.

    BEFORE USING: Read these resources for guidance:
    - odoo://actions/{model} - Discover available actions
    - odoo://methods/{model} - Method signatures
    - odoo://domain-syntax - Domain filter reference
    - odoo://aggregation - Aggregation guide (formatted_read_group)

    MANDATORY WORKFLOW (no guessing!):
    1. FIRST: Read odoo://model/{model}/quick-schema to get exact field names/types
    2. THEN: Build your query using schema field names
    Never guess field names - introspect schema first to avoid failed requests.

    Common patterns:
    - search_read: kwargs_json='{"domain": [...], "fields": [...], "limit": 100}'
    - create: kwargs_json='{"vals_list": [{"field": "value"}]}'
    - write: args_json='[[ids], {"field": "value"}]'
    - unlink: args_json='[[ids]]'
    - formatted_read_group (v19): kwargs_json='{"domain": [...], "groupby": ["field"], "aggregates": ["field:sum"]}'

    RELATIONAL FIELD WRITES (critical -- wrong syntax = silent failure):
    - Many2one: ALWAYS numeric ID, never name. Use resolve_json to auto-resolve.
    - Many2many: [4, id] link, [3, id] unlink, [6, 0, [ids]] replace all, [5, 0, 0] clear
    - One2many: [0, 0, {vals}] create child, [1, id, {vals}] update, [2, id, 0] delete

    DATE/DATETIME FORMATS (wrong format = 500 or silent failure):
    - date fields: "YYYY-MM-DD" (e.g. "2026-04-10")
    - datetime fields: "YYYY-MM-DD HH:MM:SS" in UTC (e.g. "2026-04-10 14:30:00")

    STATE CHANGES: Never use write() to change state fields directly.
    Use action methods instead (action_confirm, action_set_won, action_post, etc.).
    Read odoo://methods/{model} to find the correct action method.

    Smart limits: Default 100, Max 1000 records

    DISCOVERY RESOURCES (read these before querying):
    - odoo://model/{model}/quick-schema - Compact field names & types (densest form, best for token savings)
    - odoo://model/{model}/fields - Lightweight field list (e.g. odoo://model/res.partner/fields)
    - odoo://model/{model}/workflow - State machine transitions (e.g. odoo://model/sale.order/workflow)
    - odoo://bundle/{models} - Batch quick-schema for N models (e.g. odoo://bundle/res.partner,sale.order)
    - odoo://session-bootstrap - Bootstrap conversation: writable fields + workflows
    - odoo://methods/{model} - Available methods (e.g. odoo://methods/crm.lead)
    - odoo://actions/{model} - Discover actions (e.g. odoo://actions/sale.order)
    - odoo://model/{model}/docs - Rich docs with help text
    - odoo://record/{model}/{id} - Read a record
    - odoo://find-model/{concept} - Natural language lookup
    - odoo://tools/{query} - Search operations
    - odoo://docs/{target} - Documentation URLs
    - odoo://module-knowledge/{name} - Module-specific methods

    SAFETY: Dangerous operations return pending_confirmation=true with a single-use
    confirmation_token in the hint. After reviewing the classification, re-call with the
    identical arguments plus confirmed=true and that confirmation_token; confirmed=true
    alone is refused.
    """,
    annotations={
        "title": "Execute Odoo Method",
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": False,
        "openWorldHint": True,
    },
    icons=_tool_icons,
)
def execute_method(
    ctx: Context,
    model: str,
    method: str,
    args_json: str | None = None,
    kwargs_json: str | None = None,
    confirmed: bool = False,
    confirmation_token: str | None = None,
    resolve_json: str | None = None,
) -> ExecuteMethodResponse:
    """
    Execute any method on an Odoo model.

    Parameters:
        model: Model name (e.g., 'res.partner')
        method: Method name (e.g., 'search_read', 'create')
        args_json: JSON array of positional arguments
        kwargs_json: JSON object of keyword arguments
        confirmed: Set to true together with confirmation_token to confirm a gated call; alone it is refused
        confirmation_token: Single-use token from the hint of the gated response (valid 120 s, bound to these
            exact arguments)
        resolve_json: JSON object to auto-resolve Many2one names to IDs.
            Format: '{"field_name": {"model": "target.model", "search": "name to find"}}'
            Resolves via name_search before execution. Errors if 0 or >1 matches.

    Examples:
        Search partners:
            model='res.partner'
            method='search_read'
            args_json='[[["is_company", "=", true]]]'
            kwargs_json='{"fields": ["name", "email"], "limit": 10}'

        Create record:
            model='res.partner'
            method='create'
            args_json='[{"name": "Test Company"}]'

        Write with auto-resolved Many2one:
            model='res.partner'
            method='write'
            args_json='[[1], {"user_id": null}]'
            resolve_json='{"user_id": {"model": "res.users", "search": "Administrator"}}'
    """
    start_time = time.time()

    model_err = _validate_model(model)
    if model_err:
        return ExecuteMethodResponse(success=False, error=model_err, execution_time_ms=0)
    method_err = _validate_method(method)
    if method_err:
        return ExecuteMethodResponse(success=False, error=method_err, execution_time_ms=0)

    # Read-only kill-switch — cheap set lookup, runs before the classifier and any round-trip.
    if get_profile().read_only and is_side_effect_method(method):
        return ExecuteMethodResponse(
            success=False,
            error=_read_only_error(f"'{method}' on '{model}' is a side-effect operation"),
            execution_time_ms=_elapsed_ms(start_time),
        )

    odoo = get_odoo_client()
    # Runs outside the try below on purpose: _parse_json_args reports malformed input
    # as a response and must never raise (json errors are caught inside it and
    # _merge_context swallows its own). Keep that invariant if you touch either.
    args, kwargs, parse_err = _parse_json_args(args_json, kwargs_json)
    if parse_err:
        return ExecuteMethodResponse(success=False, error=parse_err)

    try:
        if resolve_json:
            args, failure = _resolve_many2one_names(odoo, resolve_json, method, args, start_time)
            if failure:
                return failure

        rejected = _reject_private_method(model, method, start_time)
        if rejected:
            return rejected

        # Reject a payload JSON-2 cannot express (unmappable positional, parameter
        # given twice, a method the server removed) before the gate: no token is spent on a
        # call that cannot be sent, and the gate never classifies a payload that differs
        # from the one sent.
        version = odoo.server_version() if method in VERSION_SENSITIVE_METHODS else None
        convert_args_to_v2(method, tuple(args), kwargs, version)

        gated, classification = _classify_and_gate(
            odoo, model, method, args, kwargs, confirmed, confirmation_token, start_time
        )
        if gated:
            return gated

        args, kwargs = _apply_search_defaults(method, args, kwargs)
        try:
            result = odoo.execute_method(model, method, *args, **kwargs)
        except Exception as e:
            # Only an error from the Odoo call itself may start the fallback: a local
            # validation message can contain "500" too ('limit' ... got '1500').
            error_msg = str(e)
            # Odoo's "Invalid field ..." fails the same way in search + read: report it once, with the
            # field hint. Other field-shaped 500s (a computed field's search) are what the fallback is for.
            server_error = "500" in error_msg or "Internal Server Error" in error_msg
            if method == "search_read" and server_error and "invalid field" not in error_msg.lower():
                return _search_read_fallback(odoo, model, kwargs, error_msg, start_time)
            raise
        return ExecuteMethodResponse(
            success=True,
            result=result,
            note=_full_page_note(method, kwargs, result),
            safety=classification,
            execution_time_ms=_elapsed_ms(start_time),
        )

    except Exception as e:
        return _failure_response(model, method, str(e), start_time)


# ----- batch_execute phases -----


def _batch_response(
    operations: List[Dict[str, Any]],
    results: List[BatchOperationResult],
    start_time: float,
    **extra: Any,
) -> BatchExecuteResponse:
    """Build a ``BatchExecuteResponse`` with the counters derived from ``results``.

    ``success`` defaults to "no failed result"; gate/rejection responses pass
    ``success=False`` explicitly along with their ``error``/``safety_preview``.
    """
    successful = sum(1 for r in results if r.success)
    failed = len(results) - successful
    return BatchExecuteResponse(
        success=extra.pop("success", failed == 0),
        results=results,
        total_operations=len(operations),
        successful_operations=successful,
        failed_operations=failed,
        execution_time_ms=_elapsed_ms(start_time),
        **extra,
    )


def _batch_read_only_rejection(operations: List[Dict[str, Any]], start_time: float) -> BatchExecuteResponse | None:
    """Reject the whole batch when the read-only kill-switch is on and any op is a side effect."""
    if not get_profile().read_only:
        return None
    for op in operations:
        method = op.get("method", "")
        if is_side_effect_method(method):
            return _batch_response(
                operations,
                [],
                start_time,
                success=False,
                error=_read_only_error(f"batch contains side-effect operation '{method}' on '{op.get('model', '?')}'"),
            )
    return None


def _batch_safety_gate(
    operations: List[Dict[str, Any]],
    classifications: List[SafetyClassification],
    overall_risk: RiskLevel,
    any_needs_confirmation: bool,
    confirmed: bool,
    confirmation_token: str | None,
    start_time: float,
    caller: CallerIdentity,
) -> BatchExecuteResponse | None:
    """Refuse BLOCKED ops, run the confirmation gate, audit what will proceed.

    Returns the response to send when the batch must stop here, else ``None``.
    """
    blocked = [c for c in classifications if c.risk_level == RiskLevel.BLOCKED]
    if blocked:
        for c in blocked:
            audit_log(c, confirmed=confirmed, executed=False, caller=caller)
        blocked_models = ", ".join(sorted({c.model for c in blocked}))
        return _batch_response(
            operations,
            [],
            start_time,
            success=False,
            error=f"Batch contains blocked operations on: {blocked_models}. Remove them and retry.",
            pending_confirmation=False,
            safety_preview=classifications,
            overall_risk=overall_risk.value,
        )

    if any_needs_confirmation:
        # Bind the token to the exact list of operations. Substituting any op (or even
        # a single arg within an op) on the re-call produces a different digest.
        decision = _confirmation_gate("__batch__", "batch", operations, confirmed, confirmation_token)
        if decision.outcome == "issue":
            for c in classifications:
                if c.requires_confirmation:
                    audit_log(c, confirmed=False, executed=False, caller=caller)
            return _batch_response(
                operations,
                [],
                start_time,
                success=False,
                error=(
                    "Batch contains operations that require confirmation. Review safety_preview "
                    f"and re-call with confirmed=true and confirmation_token='{decision.token}'."
                ),
                pending_confirmation=True,
                safety_preview=classifications,
                overall_risk=overall_risk.value,
            )
        if decision.outcome == "reject":
            return _batch_response(operations, [], start_time, success=False, error=decision.error)

    for c in classifications:
        if c.risk_level != RiskLevel.SAFE:
            audit_log(c, confirmed=confirmed, executed=True, caller=caller)
    return None


def _parse_batch_operation(idx: int, op: Dict[str, Any]) -> tuple[str, str, list, dict]:
    """Validate one batch op and decode its payload the same way ``execute_method`` does.

    Raises ``ValueError`` prefixed with the operation index so the caller can
    report which op was malformed without calling Odoo.
    """
    if not op.get("model") or not op.get("method"):
        raise ValueError(f"Operation {idx}: 'model' and 'method' required")
    for err in (_validate_model(op["model"]), _validate_method(op["method"])):
        if err:
            raise ValueError(f"Operation {idx}: {err}")
    args, kwargs, parse_err = _parse_json_args(op.get("args_json"), op.get("kwargs_json"))
    if parse_err:
        raise ValueError(f"Operation {idx}: {parse_err}")
    return op["model"], op["method"], args, kwargs


async def _run_batch_operation(odoo: Any, idx: int, op: Dict[str, Any]) -> BatchOperationResult:
    """Parse, then execute one operation off the loop thread; never raises."""
    try:
        model, method, args, kwargs = _parse_batch_operation(idx, op)
        # Same default and cap as execute_method: a batched search_read without a limit
        # used to return the whole table.
        args, kwargs = _apply_search_defaults(method, args, kwargs)
        result = await _run_blocking(odoo.execute_method, model, method, *args, **kwargs)
        return BatchOperationResult(
            operation_index=idx, success=True, result=result, note=_full_page_note(method, kwargs, result)
        )
    except Exception as e:
        return BatchOperationResult(operation_index=idx, success=False, error=str(e))


@mcp.tool(
    description="""Execute multiple Odoo operations in a batch with progress tracking.

    SAFETY: Dangerous operations return pending_confirmation=true with a single-use
    confirmation_token in the error message, bound to the whole operations list. After
    reviewing the safety preview, re-call with the identical operations plus
    confirmed=true and that confirmation_token; confirmed=true alone is refused.

    atomic=True stops at the first failure; it does not roll back. Each operation is a
    separate request, so operations that completed stay committed.""",
    annotations={
        "title": "Batch Execute",
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": False,
        "openWorldHint": True,
    },
    icons=_tool_icons,
    task=True,  # Enable background task execution with progress
)
async def batch_execute(
    operations: List[Dict[str, Any]],
    atomic: bool = True,
    confirmed: bool = False,
    confirmation_token: str | None = None,
    progress: Progress = Progress(),
) -> BatchExecuteResponse:
    """
    Execute multiple operations efficiently with progress tracking.

    Parameters:
        operations: List of operations, each with:
            - model: str (required)
            - method: str (required)
            - args_json: str (optional)
            - kwargs_json: str (optional)
        atomic: If True, fail fast on first error
        confirmed: Set to true together with confirmation_token to confirm a gated call; alone it is refused
        confirmation_token: Single-use token from the error of the gated response (valid 120 s, bound to this
            exact operations list)
    """
    start_time = time.time()

    if not operations:
        # Docket refuses a progress total below 1 with a bare ValueError.
        return _batch_response(
            operations, [], start_time, success=False, error="'operations' is empty: pass at least one operation."
        )

    rejected = _batch_read_only_rejection(operations, start_time)
    if rejected:
        return rejected

    # Get Odoo client directly (works in both sync and background task modes)
    odoo = get_odoo_client()
    await progress.set_total(len(operations))

    caller = current_caller()
    # Off the loop thread: the relational check may call fields_get.
    classifications, overall_risk, any_needs_confirmation = await _run_blocking(
        classify_batch, operations, role=caller.role, fields_loader=_fields_loader(odoo)
    )
    gated = _batch_safety_gate(
        operations,
        classifications,
        overall_risk,
        any_needs_confirmation,
        confirmed,
        confirmation_token,
        start_time,
        caller,
    )
    if gated:
        return gated

    results: List[BatchOperationResult] = []
    try:
        for idx, op in enumerate(operations):
            label = f"{op.get('model', 'unknown')}.{op.get('method', 'unknown')}"
            await progress.set_message(f"Operation {idx + 1}/{len(operations)}: {label}")
            outcome = await _run_batch_operation(odoo, idx, op)
            results = [*results, outcome]
            if not outcome.success and atomic:
                return _batch_response(
                    operations, results, start_time, success=False, error=f"Failed at operation {idx}: {outcome.error}"
                )
            await progress.increment()
            # Yield to let the event loop flush progress notifications.
            # Was sleep(0.01) — that added ~1s of dead wall-time to a 100-op batch
            # without buying anything; sleep(0) is enough to schedule pending sends.
            await asyncio.sleep(0)

        failed = sum(1 for r in results if not r.success)
        return _batch_response(
            operations, results, start_time, error=None if failed == 0 else f"{failed} operations failed"
        )
    except Exception as e:
        return _batch_response(operations, results, start_time, success=False, error=str(e))


# ----- URI Routing for read_resource tool -----
# Maps odoo:// URIs to their handler functions. Patterns are compiled once at
# import time (re.Pattern objects) so read_resource doesn't depend on Python's
# implicit re._MAXCACHE for its dispatch path.
# More specific patterns (e.g. /schema, /fields, /docs) MUST come before generic /model/{name}.

_RESOURCE_ROUTES: list[tuple[re.Pattern[str], Any, list[str]]] = [
    (re.compile(pattern), handler, param_names)
    for pattern, handler, param_names in [
        (r"^odoo://models$", _resources.get_models, []),
        (r"^odoo://session-bootstrap$", _resources.get_session_bootstrap, []),
        (r"^odoo://server-status$", _resources._server_status_payload, []),
        (r"^odoo://bundle/(.+)$", _resources.get_bundle, ["models_csv"]),
        (r"^odoo://model/([^/]+)/quick-schema$", _resources.get_model_quick_schema, ["model_name"]),
        (r"^odoo://model/([^/]+)/workflow$", _resources.get_model_workflow, ["model_name"]),
        (r"^odoo://model/([^/]+)/schema$", _resources.get_model_schema, ["model_name"]),
        (r"^odoo://model/([^/]+)/fields$", _resources.get_model_fields_light, ["model_name"]),
        (r"^odoo://model/([^/]+)/docs$", _resources.get_model_docs, ["model_name"]),
        (r"^odoo://model/([^/]+)$", _resources.get_model_info, ["model_name"]),
        (r"^odoo://record/([^/]+)/(\d+)$", _resources.get_record, ["model_name", "record_id"]),
        (r"^odoo://methods/([^/]+)$", _resources.get_methods, ["model_name"]),
        (r"^odoo://find-model/(.+)$", _resources.find_model_resource, ["concept"]),
        (r"^odoo://actions/([^/]+)$", _resources.discover_actions_resource, ["model"]),
        (r"^odoo://tools/(.+)$", _resources.search_tools_resource, ["query"]),
        (r"^odoo://docs/(.+)$", _resources.get_documentation_urls, ["target"]),
        (r"^odoo://module-knowledge/(.+)$", _resources.get_module_knowledge_by_name, ["module_name"]),
        (r"^odoo://module-knowledge$", _resources.get_module_knowledge, []),
        (r"^odoo://concepts$", _resources.get_concept_mappings, []),
        (r"^odoo://templates$", _resources.get_resource_templates, []),
        (r"^odoo://workflows$", _resources.get_workflows, []),
        (r"^odoo://server/info$", _resources.get_server_info, []),
        (r"^odoo://domain-syntax$", _resources.get_domain_syntax, []),
        (r"^odoo://model-limitations$", _resources.get_model_limitations, []),
        (r"^odoo://pagination$", _resources.get_pagination_guide, []),
        (r"^odoo://hierarchical$", _resources.get_hierarchical_guide, []),
        (r"^odoo://aggregation$", _resources.get_aggregation_guide, []),
        (r"^odoo://tool-registry$", _resources.get_tool_registry, []),
        (r"^odoo://api/json2-protocol$", _resources.get_json2_protocol, []),
        (r"^odoo://api/version-drift$", _resources.get_version_drift, []),
        (r"^odoo://api/x2many-commands$", _resources.get_x2many_commands, []),
        (r"^odoo://api-index$", _resources.get_api_index, []),
        (r"^odoo://api/datetime$", _resources.get_datetime_guide, []),
        (r"^odoo://api/mail-thread$", _resources.get_mail_thread_guide, []),
        (r"^odoo://api/security-model$", _resources.get_security_model_guide, []),
        (r"^odoo://api/web-read$", _resources.get_web_read_guide, []),
        (r"^odoo://api/xmlids$", _resources.get_xmlids_guide, []),
        (r"^odoo://session$", _resources.get_session, []),
    ]
]


_TRUNCATION_HINT = (
    "Items were dropped to fit max_chars; _dropped lists where (kept / of). Read a narrower resource: "
    "odoo://find-model/{concept} for the model lists, odoo://model/{model}/quick-schema for fields, "
    "odoo://module-knowledge/{name} for one module. max_chars=0 returns everything."
)


@mcp.tool(
    description="""Read any odoo:// resource by URI. Use this for schema discovery, method lookup, guides, etc.

    IMPORTANT: Only fetch resources relevant to the user's current task. Do NOT explore multiple resources just to see what's available.

    Recommended workflow:
    1. odoo://find-model/{concept} - Find the right model name
    2. odoo://model/{model}/quick-schema - Get field names and types (ultra-compact, best for tokens)
    3. odoo://methods/{model} - Check available methods if needed
    Then use execute_method() to query.

    Batch operations:
    - odoo://bundle/{models} - Quick-schema for N models in one call (e.g. odoo://bundle/res.partner,sale.order)
    - odoo://session-bootstrap - Bootstrap conversation: writable fields + workflows for common models

    Other useful resources:
    - odoo://model/{model}/workflow - State machine transitions
    - odoo://model/{model}/fields - Lightweight field list (larger than quick-schema, includes labels)
    - odoo://domain-syntax - Domain filter reference
    - odoo://aggregation - Aggregation/groupby guide
    - odoo://templates - List all available resource URIs
    """,
    annotations={
        "title": "Read Resource",
        "readOnlyHint": True,
        "openWorldHint": False,
    },
    icons=_tool_icons,
)
def read_resource(uri: str, max_chars: int = _READ_RESOURCE_MAX_CHARS) -> str:
    """Read an Odoo MCP resource by URI.

    Parameters:
        uri: Resource URI (e.g. 'odoo://model/res.partner/fields')
        max_chars: Max output length in characters (default: 15000). Set to 0 for unlimited.
            A longer payload stays valid JSON: trailing items of its largest collection are
            dropped and a leading `_truncated` / `_dropped` marker says which and how many.
    """
    if not uri.startswith("odoo://"):
        return _dumps({"error": "Invalid URI: must start with odoo://", "uri": uri})

    for pattern, handler, param_names in _RESOURCE_ROUTES:
        match = pattern.match(uri)
        if match:
            args = dict(zip(param_names, match.groups()))
            result = handler(**args)
            if max_chars and len(result) > max_chars:
                fitted = fit_json_to_budget(result, max_chars, _TRUNCATION_HINT)
                if fitted is not None:
                    return fitted
                # Not JSON (no resource does this today): a plain cut, with the marker after it.
                marker = _dumps({"_truncated": True, "_total_chars": len(result), "_hint": _TRUNCATION_HINT})
                return result[:max_chars] + "\n\n" + marker
            return result

    return _dumps(
        {
            "error": f"Unknown resource URI: {uri}",
            "hint": "Use odoo://templates to list all available resource URIs",
            "examples": [
                "odoo://model/res.partner/schema",
                "odoo://model/sale.order/fields",
                "odoo://methods/res.partner",
                "odoo://find-model/invoice",
                "odoo://domain-syntax",
            ],
        }
    )
