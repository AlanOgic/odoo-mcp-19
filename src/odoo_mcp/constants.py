"""
Pure data constants and validation functions for the Odoo MCP Server.

No local module imports except odoo_client (for module knowledge loading).
"""

import functools
import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ----- Module Knowledge Base -----


def load_module_knowledge() -> Dict[str, Any]:
    """Load the module knowledge base from JSON file."""
    knowledge_path = Path(__file__).parent / "module_knowledge.json"
    try:
        with open(knowledge_path, "r") as f:
            return json.load(f)
    except Exception as e:
        logger.warning("Could not load module knowledge: %s", e)
        return {"modules": {}, "error_patterns": {}}


MODULE_KNOWLEDGE = load_module_knowledge()

# ----- Default Context from env -----


@functools.lru_cache(maxsize=1)
def _parse_default_context(raw: Optional[str]) -> Optional[Dict[str, Any]]:
    """Parse MCP_DEFAULT_CONTEXT once per unique raw value.

    Cached on the raw string so a stable env var doesn't re-parse on every call,
    but a changed env var (e.g. in tests) does.
    """
    if not raw:
        return None
    if len(raw) > 4096:
        logger.warning("MCP_DEFAULT_CONTEXT exceeds 4KB, ignoring")
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.warning("MCP_DEFAULT_CONTEXT invalid JSON: %s", e)
        return None
    if not isinstance(parsed, dict):
        logger.warning("MCP_DEFAULT_CONTEXT must be a JSON object, ignoring")
        return None
    return parsed


def get_default_context() -> Optional[Dict[str, Any]]:
    """Return the parsed MCP_DEFAULT_CONTEXT (read from env on each call)."""
    return _parse_default_context(os.environ.get("MCP_DEFAULT_CONTEXT"))


def _merge_context(explicit_context: Optional[Dict] = None) -> Optional[Dict]:
    """Merge MCP_DEFAULT_CONTEXT with explicit context. Explicit takes priority."""
    default_ctx = get_default_context()
    if not default_ctx and not explicit_context:
        return None
    if not default_ctx:
        return explicit_context
    if not explicit_context:
        return dict(default_ctx)
    merged = dict(default_ctx)
    merged.update(explicit_context)
    return merged


# ----- Input Validation -----

_MODEL_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$")
_METHOD_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def _validate_model(model: str) -> Optional[str]:
    """Validate model name format. Returns error message or None if valid."""
    if not model or len(model) > 128:
        return "Model name is required and must be <= 128 characters"
    if not _MODEL_RE.match(model):
        return f"Invalid model name format: '{model}'. Expected dotted notation (e.g. 'res.partner')"
    return None


def _validate_method(method: str) -> Optional[str]:
    """Validate method name format. Returns error message or None if valid."""
    if not method or len(method) > 64:
        return "Method name is required and must be <= 64 characters"
    if not _METHOD_RE.match(method):
        return f"Invalid method name format: '{method}'. Expected identifier (e.g. 'search_read')"
    return None


# ----- Smart Limits -----

DEFAULT_LIMIT = 100
MAX_LIMIT = 1000
ODOO_VERSION = "19.0"

# Known @api.private methods that cannot be called via RPC in Odoo 19
PRIVATE_METHOD_HINTS = {
    "check_access": "check_access is @api.private in v19. Use has_access(operation) instead (returns boolean).",
    "_read_group": "_read_group is @api.private. Use formatted_read_group (read_group is removed since Odoo Online 19.1).",
    "search_fetch": "search_fetch is @api.private. Use search_read instead.",
    "fetch": "fetch is @api.private. Use read instead.",
}


# ----- State Machine Definitions -----


MODEL_STATE_MACHINES: Dict[str, Dict[str, Any]] = {
    "sale.order": {
        "state_field": "state",
        "states": ["draft", "sent", "sale", "cancel"],
        "transitions": [
            {"from": "draft", "to": "sent", "method": "action_quotation_sent", "label": "Mark as Sent"},
            {
                "from": "draft",
                "to": "sale",
                "method": "action_confirm",
                "label": "Confirm Order",
                "side_effects": ["Creates delivery orders (stock.picking)", "Reserves stock"],
                "irreversible": False,
            },
            {
                "from": "sent",
                "to": "sale",
                "method": "action_confirm",
                "label": "Confirm Order",
                "side_effects": ["Creates delivery orders (stock.picking)", "Reserves stock"],
                "irreversible": False,
            },
            {
                "from": ["draft", "sent", "sale"],
                "to": "cancel",
                "method": "action_cancel",
                "label": "Cancel",
                "irreversible": False,
                "note": "Refused on a locked order: action_unlock first.",
            },
            {
                "from": ["sent", "cancel"],
                "to": "draft",
                "method": "action_draft",
                "label": "Set to Quotation",
                "irreversible": False,
            },
        ],
        # No 'done' state in Odoo 19: locking is the boolean below, the state stays 'sale'.
        "flags": [
            {
                "field": "locked",
                "set": "action_lock",
                "unset": "action_unlock",
                "label": "Lock Order",
                "note": "action_confirm locks the order by itself when the 'Lock Confirmed Sales' setting is on.",
            }
        ],
    },
    "account.move": {
        "state_field": "state",
        "states": ["draft", "posted", "cancel"],
        "transitions": [
            {
                "from": "draft",
                "to": "posted",
                "method": "action_post",
                "label": "Post/Validate",
                "side_effects": ["Creates journal entries", "Updates account balances", "Assigns sequence number"],
                "irreversible": True,
            },
            {
                "from": "posted",
                "to": "draft",
                "method": "button_draft",
                "label": "Reset to Draft",
                "side_effects": ["Removes sequence assignment"],
                "irreversible": False,
            },
            {"from": "posted", "to": "cancel", "method": "button_cancel", "label": "Cancel", "irreversible": False},
        ],
    },
    "crm.lead": {
        "state_field": "type",
        "note": "CRM uses type (lead/opportunity) + stage_id, not a simple state field",
        "stages": "Dynamic - read crm.stage for available stages",
        "transitions": [
            {
                "from": "lead",
                "to": "opportunity",
                "method": "convert_opportunity",
                "label": "Convert to Opportunity",
                "side_effects": ["May create/link partner"],
                "irreversible": False,
            },
            {
                "from": "opportunity",
                "to": "won",
                "method": "action_set_won",
                "label": "Mark Won",
                "side_effects": ["Updates probability to 100%"],
                "irreversible": False,
            },
            {
                "from": "opportunity",
                "to": "lost",
                "method": "action_set_lost",
                "label": "Mark Lost",
                "side_effects": ["Archives the lead"],
                "irreversible": False,
            },
        ],
    },
    "stock.picking": {
        "state_field": "state",
        "states": ["draft", "waiting", "confirmed", "assigned", "done", "cancel"],
        "transitions": [
            {"from": "draft", "to": "confirmed", "method": "action_confirm", "label": "Confirm", "irreversible": False},
            {
                "from": ["confirmed", "waiting"],
                "to": "assigned",
                "method": "action_assign",
                "label": "Check Availability",
                "side_effects": ["Reserves stock quantities"],
                "irreversible": False,
            },
            {
                "from": "assigned",
                "to": "done",
                "method": "button_validate",
                "label": "Validate",
                "side_effects": ["Updates stock levels", "Creates stock moves"],
                "irreversible": True,
            },
            {
                "from": ["draft", "confirmed", "assigned"],
                "to": "cancel",
                "method": "action_cancel",
                "label": "Cancel",
                "irreversible": False,
            },
        ],
    },
    "purchase.order": {
        "state_field": "state",
        "states": ["draft", "sent", "to approve", "purchase", "cancel"],
        "transitions": [
            {
                "from": ["draft", "sent"],
                "to": "purchase",
                "method": "button_confirm",
                "label": "Confirm Order",
                "side_effects": ["Creates incoming receipt (stock.picking)"],
                "irreversible": False,
                "note": "With two-step approval (company setting), an order at or above the company's "
                "approval amount confirmed by a non-manager goes to 'to approve' instead.",
            },
            {
                "from": "to approve",
                "to": "purchase",
                "method": "button_approve",
                "label": "Approve Order",
                "side_effects": [
                    "Creates incoming receipt (stock.picking)",
                    "Locks the order when the company locks confirmed orders",
                ],
                "irreversible": False,
                "note": "Does nothing and still returns {} when the caller may not approve: read the state back.",
            },
            {
                "from": ["draft", "sent", "to approve", "purchase"],
                "to": "cancel",
                "method": "button_cancel",
                "label": "Cancel",
                "irreversible": False,
                "note": "Refused on a locked order: button_unlock first.",
            },
            {"from": "cancel", "to": "draft", "method": "button_draft", "label": "Set to Draft", "irreversible": False},
        ],
        "notes": [
            "No method only marks an RFQ as sent. action_rfq_send opens the e-mail composer and changes no "
            "state; the order becomes 'sent' when that e-mail is posted or the quotation is printed "
            "(print_quotation)."
        ],
        # No 'done' state in Odoo 19: locking is the boolean below, the state stays 'purchase'.
        "flags": [{"field": "locked", "set": "button_lock", "unset": "button_unlock", "label": "Lock"}],
    },
    "hr.leave": {
        # Odoo 19.0 source (hr_holidays/models/hr_leave.py), same states and methods on Odoo Online 19.3.
        # There is no 'draft' state and no action_confirm: a request is created in 'confirm'.
        "state_field": "state",
        "states": ["confirm", "validate1", "validate", "refuse", "cancel"],
        "transitions": [
            {
                "from": "confirm",
                "to": "validate",
                "method": "action_approve",
                "label": "Approve",
                "side_effects": ["Deducts leave allocation"],
                "irreversible": False,
                "note": (
                    "When the time off type needs two approvals (validation_type 'both') and the caller is the "
                    "employee's approver but not a Time Off officer, it stops at 'validate1'; an officer goes "
                    "straight to 'validate'. Read the state back. Raises when the caller may not approve."
                ),
            },
            {
                "from": "validate1",
                "to": "validate",
                "method": "action_approve",
                "label": "Second Approval",
                "side_effects": ["Deducts leave allocation"],
                "irreversible": False,
            },
            {
                "from": "refuse",
                "to": "validate",
                "method": "action_approve",
                "label": "Approve a Refused Request",
                "side_effects": ["Deducts leave allocation"],
                "irreversible": False,
                "note": "Time Off officers, and the approver on types validated by the manager only.",
            },
            {
                "from": ["confirm", "validate1", "validate"],
                "to": "refuse",
                "method": "action_refuse",
                "label": "Refuse",
                "irreversible": False,
            },
            {
                "from": "validate",
                "to": "confirm",
                "method": "action_back_to_approval",
                "label": "Back to Approval",
                "irreversible": False,
                "note": "Silently skips a request the caller may not send back: read the state back.",
            },
        ],
        "notes": [
            "action_cancel changes no state: it returns the hr.holidays.cancel.leave wizard action, "
            "and the wizard sets 'cancel'.",
        ],
    },
}


# Runtime tracking of models that triggered fallback mechanisms
# Structure: {"model.name": {"method": {error_category: {...}}}}
RUNTIME_MODEL_ISSUES: Dict[str, Dict[str, Dict[str, Any]]] = {}
_RUNTIME_ISSUES_LOCK = threading.Lock()

# Error categorization patterns and their solutions
ERROR_CATEGORIES = {
    "timeout": {
        "patterns": ["timeout", "statement timeout", "canceling statement", "took too long"],
        "cause": "Query too complex or slow",
        "solutions": [
            "Reduce limit parameter",
            "Simplify domain (remove complex joins)",
            "Use formatted_read_group for aggregation instead",
            "Add database indexes on filtered fields",
        ],
    },
    "relational_filter": {
        # No "invalid field": execute_method reports that error directly, without the fallback.
        "patterns": ["relation", "join", "does not exist"],
        "cause": "Relational/dot notation filter issue",
        "solutions": [
            "Avoid dot notation in domain (e.g., partner_id.name)",
            "Query related model separately and use 'in' operator",
            "Use search+read fallback (automatic)",
        ],
    },
    "computed_field": {
        "patterns": ["compute", "depends", "_compute_", "stored=false"],
        "cause": "Computed field error during search",
        "solutions": [
            "Exclude computed fields from 'fields' parameter",
            "Use stored computed fields only",
            "Fetch computed fields in separate read() call",
        ],
    },
    "access_rights": {
        "patterns": ["access", "permission", "denied", "not allowed", "security"],
        "cause": "Insufficient permissions",
        "solutions": [
            "Check user access rights on model",
            "Verify record rules allow access",
            "Use fields the user has permission to read",
        ],
    },
    "memory": {
        "patterns": ["memory", "out of memory", "oom", "killed"],
        "cause": "Query uses too much memory",
        "solutions": [
            "Reduce limit significantly",
            "Paginate with smaller batches",
            "Remove large fields (binary, text) from fields list",
        ],
    },
    "data_integrity": {
        "patterns": ["integrity", "constraint", "null", "foreign key", "duplicate"],
        "cause": "Data integrity issue in database",
        "solutions": [
            "Check for orphaned records",
            "Verify foreign key references exist",
            "Contact database administrator",
        ],
    },
    "unknown": {
        "patterns": [],
        "cause": "Unknown server error",
        "solutions": [
            "Check Odoo server logs for details",
            "Try with simpler parameters",
            "Use search+read fallback (automatic)",
        ],
    },
}

# ----- /doc-bearer/ Live Documentation Cache -----

# Cache for /doc-bearer/<model>.json: {(url, username, model): (timestamp, data)}.
# Odoo builds the document per caller (api_doc group, check_access('read'),
# user-filtered fields_get), so the caller's identity is part of the key.
_DOC_CACHE: Dict[tuple[Any, Any, str], tuple[float, dict]] = {}
_DOC_CACHE_TTL = 300  # 5 minutes
_DOC_CACHE_MAX_ENTRIES = 100
_DOC_CACHE_LOCK = threading.Lock()
# Answers without a document that a retry would not change — Odoo's refusals
# (403: no api_doc.group_allow_doc or no read access; 404: unknown model) and a
# 200 whose body is not a doc — by the same key -> time, under _DOC_CACHE_LOCK.
# Kept apart, with their own _DOC_CACHE_MAX_ENTRIES cap, so a run of unknown models
# cannot evict cached documents. Transient failures (network, 429, 5xx) are never recorded.
_DOC_REFUSALS: Dict[tuple[Any, Any, str], float] = {}
_DOC_NEGATIVE_TTL = 60  # a refusal is asked again after a minute

# /doc-bearer/index.json is filtered by the caller's groups, so it is cached per
# (url, username) — never shared across registry users. Same TTLs as the docs.
# Only the compact form (build_api_index) is kept: the raw index is ~2 MB on a
# full instance, the compact one ~80 bytes per model.
_API_INDEX_CACHE: Dict[tuple, tuple[float, dict]] = {}
_API_INDEX_REFUSALS: Dict[tuple, float] = {}  # under _API_INDEX_CACHE_LOCK, like _DOC_REFUSALS
_API_INDEX_CACHE_MAX_ENTRIES = 20
_API_INDEX_CACHE_LOCK = threading.Lock()


# ----- Concept to Model Mappings -----

# Common concept aliases for natural language model discovery
CONCEPT_ALIASES: Dict[str, List[str]] = {
    # Contacts & Partners
    "contact": ["res.partner"],
    "customer": ["res.partner"],
    "vendor": ["res.partner"],
    "supplier": ["res.partner"],
    "company": ["res.partner", "res.company"],
    # Sales
    "quote": ["sale.order"],
    "quotation": ["sale.order"],
    "sales order": ["sale.order"],
    "order": ["sale.order", "purchase.order"],
    # Accounting
    "invoice": ["account.move"],
    "bill": ["account.move"],
    "payment": ["account.payment"],
    "journal": ["account.journal"],
    # Products
    "product": ["product.product", "product.template"],
    "item": ["product.product"],
    "article": ["knowledge.article", "product.product"],
    # HR
    "employee": ["hr.employee"],
    "department": ["hr.department"],
    "leave": ["hr.leave"],
    "expense": ["hr.expense"],
    # Project
    "task": ["project.task"],
    "project": ["project.project"],
    # CRM
    "lead": ["crm.lead"],
    "opportunity": ["crm.lead"],
    "pipeline": ["crm.lead"],
    # Stock
    "stock": ["stock.quant", "stock.move"],
    "inventory": ["stock.quant"],
    "warehouse": ["stock.warehouse"],
    "delivery": ["stock.picking"],
    "shipment": ["stock.picking"],
    "transfer": ["stock.picking"],
    # Communication
    "message": ["mail.message"],
    "channel": ["discuss.channel"],
    "chat": ["discuss.channel"],
    "note": ["mail.message"],
    # Documents
    "document": ["documents.document", "ir.attachment"],
    "attachment": ["ir.attachment"],
    "file": ["ir.attachment"],
    # Users & Access
    "user": ["res.users"],
    "group": ["res.groups"],
    "role": ["res.groups"],
}


# ----- Bootstrap Models -----

# Attribute subset requested from ``fields_get`` by the compact schema views
# (quick-schema, /fields, bundle, session-bootstrap) and by the locked-mode
# payload pre-flight. A full definition of a big model is ~300 KB (help text,
# translations, domains, contexts…); these six attributes are all the compact
# views and the validator read, and requesting them explicitly cuts the
# transfer to a few KB. One shared tuple = one shared cache entry per model.
COMPACT_FIELD_ATTRIBUTES: tuple[str, ...] = ("type", "string", "required", "readonly", "relation", "selection")

_DEFAULT_BOOTSTRAP_MODELS = "res.partner,sale.order,account.move,product.product,stock.picking"

# odoo://session-bootstrap lists up to _BOOTSTRAP_MAX_FIELDS writable fields per model, then lowers
# that cap until the payload is under _BOOTSTRAP_TARGET_CHARS — below the read_resource default
# (_READ_RESOURCE_MAX_CHARS), so the bridge returns it whole. At _BOOTSTRAP_MIN_FIELDS it stops:
# a long MCP_BOOTSTRAP_MODELS list can still exceed the target.
_BOOTSTRAP_MAX_FIELDS = 120
_BOOTSTRAP_MIN_FIELDS = 5
_BOOTSTRAP_TARGET_CHARS = 14000


# ----- Tool Registry for Code-First Pattern -----

TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {
    # Sales Operations
    "create_quotation": {
        "description": "Create a new sales quotation",
        "model": "sale.order",
        "workflow": ["find customer", "add products", "create order"],
        "params": {"partner_id": "int", "order_line": "list of [0, 0, {product_id, qty}]"},
    },
    "confirm_order": {
        "description": "Confirm a quotation to sales order",
        "model": "sale.order",
        "method": "action_confirm",
        "params": {"order_ids": "list of int"},
    },
    "create_invoice_from_order": {
        "description": "Create invoice from confirmed sales order (invoicing wizard, two calls)",
        "model": "sale.order",
        "params": {
            "order_ids": "list of int",
            "advance_payment_method": "'delivered' (regular invoice) | 'percentage' | 'fixed' (down payments)",
            "amount": "float > 0, required for 'percentage'",
            "fixed_amount": "float > 0, required for 'fixed'",
        },
        "steps": [
            {
                "model": "sale.advance.payment.inv",
                "method": "create",
                "vals_list": [{"sale_order_ids": [[6, 0, ["<order ids>"]]], "advance_payment_method": "delivered"}],
            },
            {"model": "sale.advance.payment.inv", "method": "create_invoices", "ids": ["<wizard id>"]},
        ],
        "note": "sale.order._create_invoices is private and cannot be called over JSON-2. A down payment takes "
        "exactly one order. create_invoices returns a window action, not the invoices: read "
        "sale.order.invoice_ids afterwards.",
    },
    # Accounting Operations
    "post_invoice": {
        "description": "Post/validate a draft invoice",
        "model": "account.move",
        "method": "action_post",
        "params": {"invoice_ids": "list of int"},
    },
    "register_payment": {
        "description": "Register payment for an invoice",
        "model": "account.payment",
        "workflow": ["create payment", "link to invoice", "confirm"],
    },
    "get_overdue_invoices": {
        "description": "Find invoices past due date",
        "model": "account.move",
        "domain_template": [
            ["move_type", "=", "out_invoice"],
            ["payment_state", "in", ["not_paid", "partial"]],
            ["invoice_date_due", "<", "{today}"],
        ],
    },
    "get_ar_aging": {
        "description": "Get accounts receivable aging report",
        "model": "account.move",
        "aggregation": True,
        "groupby": ["partner_id"],
        "fields": ["amount_residual:sum"],
    },
    # CRM Operations
    "create_lead": {
        "description": "Create a new CRM lead",
        "model": "crm.lead",
        "params": {"name": "str", "partner_name": "str", "email_from": "str"},
    },
    "convert_lead_to_opportunity": {
        "description": "Convert lead to opportunity",
        "model": "crm.lead",
        "method": "convert_opportunity",
    },
    "mark_opportunity_won": {
        "description": "Mark opportunity as won",
        "model": "crm.lead",
        "method": "action_set_won",
    },
    # Stock Operations
    "check_stock_levels": {
        "description": "Check current stock quantities",
        "model": "stock.quant",
        "aggregation": True,
        "groupby": ["product_id", "location_id"],
        "fields": ["quantity:sum"],
    },
    "validate_delivery": {
        "description": "Validate a delivery/transfer",
        "model": "stock.picking",
        "method": "button_validate",
    },
    # HR Operations
    "create_employee": {
        "description": "Create a new employee record",
        "model": "hr.employee",
        "params": {"name": "str", "department_id": "int", "job_title": "str"},
    },
    # Communication
    "send_message": {
        "description": "Post a message, internal note or system line on a record (chatter)",
        "model": "mail.thread",
        "params": {
            "ids": "list of int (the record to post on)",
            "body": "html (message content)",
            "body_is_html": "true, otherwise the body is escaped as plain text (internal API user only)",
            "message_type": "'comment' (written by a person) | 'notification' (grey system line): "
            "does not change who is notified",
            "subtype_xmlid": "'mail.mt_note' (internal note) | 'mail.mt_comment' (notifies followers)",
            "partner_ids": "list of int (res.partner ids to notify explicitly, like @mentions)",
        },
        "steps": [
            {
                "model": "<the record's own model, e.g. res.partner>",
                "method": "message_post",
                "ids": [123],
                "kwargs": {
                    "body": "<p>Hello!</p>",
                    "body_is_html": True,
                    "message_type": "comment",
                    "subtype_xmlid": "mail.mt_note",
                },
            },
            {
                "model": "mail.message",
                "method": "read",
                "ids": ["<id returned by message_post>"],
                "fields": ["subtype_id", "notified_partner_ids"],
            },
        ],
        "note": "mail.thread is the mixin: call message_post on the record's own model. The subtype and "
        "partner_ids decide who is notified. mail.mt_comment notifies every follower subscribed to "
        "Discussions, customers included: get the user's explicit approval first. Never create "
        "mail.message directly: it notifies nobody. See odoo://api/mail-thread.",
    },
    "create_channel": {
        "description": "Create a discuss channel",
        "model": "discuss.channel",
        "params": {"name": "str", "channel_type": "channel|chat|group"},
    },
}


# ----- read_resource max chars -----

_READ_RESOURCE_MAX_CHARS = 15000  # Safe default for Claude Desktop context window

# ----- Connected Odoo version -----
# OdooClient.server_version is read again after an hour, so an Odoo Online upgrade
# (19.3 -> 19.4 happened without notice) reaches a long-running server.
SERVER_VERSION_TTL = 3600

# ----- HTTP rate-limit retry (Odoo SaaS answers request bursts with 429) -----
# One retry only: a second 429 is raised so a throttled server can never turn
# into an unbounded wait. Retry-After is honoured but capped — a hostile or
# misconfigured header must not stall the event-loop worker for minutes.
RATE_LIMIT_STATUS = 429
RATE_LIMIT_MAX_RETRIES = 1
RATE_LIMIT_RETRY_DEFAULT_DELAY = 1.0  # seconds, when Retry-After is absent or unparseable
RATE_LIMIT_RETRY_MAX_DELAY = 5.0  # seconds, ceiling applied to Retry-After

# A reverse proxy answered in Odoo's place: 502 when it lost Odoo, 504 when it gave up
# waiting. Neither says whether Odoo finished the request.
UNKNOWN_OUTCOME_STATUSES = frozenset({502, 504})
