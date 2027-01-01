"""Static knowledge must not steer agents to methods Odoo has removed.

Checked live against Odoo Online 19.3 (``/doc-bearer``) on 2026-09-30: every name
below answered 404 "The method ... does not exist".
"""

import json
import re
from importlib import resources
from unittest.mock import MagicMock

import pytest

from odoo_mcp import api_reference
from odoo_mcp.constants import ERROR_CATEGORIES, PRIVATE_METHOD_HINTS
from odoo_mcp.utils import get_error_suggestion

KNOWLEDGE = json.loads(resources.files("odoo_mcp").joinpath("module_knowledge.json").read_text())

MISSING_METHOD_ERROR = (
    "Request failed: 404 NOT FOUND for url: https://x/json/2/res.partner/read_group\n"
    "Odoo error: The method 'res.partner.read_group' does not exist"
)


@pytest.mark.parametrize(
    ("module", "method"),
    [
        ("account", "button_set_checked"),
        ("stock", "button_scrap"),
        ("hr_expense", "action_submit_expenses"),
        ("hr_expense", "action_approve_expense_sheets"),
        ("hr_expense", "action_refuse_expense"),
        ("hr_leave", "action_confirm"),
        ("project", "action_assign_to_me"),
        ("documents", "document_create"),
        ("discuss", "channel_create"),
        ("knowledge", "article_duplicate"),
        ("ai", "get_direct_response"),
        ("ai", "create_from_attachments"),
    ],
)
def test_nonexistent_special_method_is_not_documented(module, method):
    assert method not in KNOWLEDGE["modules"][module]["special_methods"]


@pytest.mark.parametrize(
    ("module", "method"),
    [
        ("account", "set_moves_checked"),
        ("stock", "action_scrap"),
        ("hr_expense", "action_submit"),
        ("hr_expense", "action_approve"),
        ("hr_expense", "action_refuse"),
    ],
)
def test_replacement_special_method_is_documented(module, method):
    assert method in KNOWLEDGE["modules"][module]["special_methods"]


def test_orm_signatures_match_the_json2_parameter_names():
    orm = KNOWLEDGE["orm_methods"]

    assert "count" not in orm["search"]["signature"]
    assert orm["default_get"]["signature"] == "Model.default_get(fields)"
    assert "fields" in orm["default_get"]["parameters"]
    assert "fields_list" not in orm["default_get"]["parameters"]


def test_read_group_is_documented_as_19_0_only():
    status = KNOWLEDGE["aggregation"]["read_group"]["status"]

    assert "19.0 only" in status
    assert "formatted_read_group" in status


def test_removed_domain_operators_are_documented():
    removed = KNOWLEDGE["domain_syntax"]["removed_operators"]

    assert removed["<>"] == "use !="
    assert removed["=="] == "use ="


def test_hints_never_recommend_read_group():
    assert "read_group (deprecated" not in PRIVATE_METHOD_HINTS["_read_group"]
    for category in ERROR_CATEGORIES.values():
        assert "Use read_group" not in " ".join(category["solutions"])


def test_missing_method_404_is_not_reported_as_a_wrong_model():
    suggestion = get_error_suggestion(MISSING_METHOD_ERROR, "res.partner", "read_group")

    assert "Method not found" in suggestion
    assert "odoo://api/version-drift" in suggestion
    assert "Verify the model name" not in suggestion


def test_missing_method_hint_is_not_a_field_name_error(monkeypatch):
    odoo = MagicMock()
    odoo.server_version.return_value = None
    odoo.execute_method.side_effect = RuntimeError(MISSING_METHOD_ERROR)
    monkeypatch.setattr("odoo_mcp.server.get_odoo_client", lambda: odoo)
    from odoo_mcp.server import execute_method

    response = execute_method(ctx=MagicMock(), model="res.partner", method="read_group", kwargs_json='{"domain": []}')

    assert response.success is False
    assert "Field name error" not in response.hint
    assert "odoo://methods/res.partner" in response.hint


def test_a_method_the_server_removed_is_refused_before_it_is_sent(monkeypatch):
    odoo = MagicMock()
    odoo.server_version.return_value = (19, 3)
    monkeypatch.setattr("odoo_mcp.server.get_odoo_client", lambda: odoo)
    from odoo_mcp.server import execute_method

    response = execute_method(ctx=MagicMock(), model="res.partner", method="check_access_rights", args_json='["read"]')

    assert response.success is False
    assert "has_access" in response.error
    odoo.execute_method.assert_not_called()


# ----- models and fields renamed in the 19.x releases -----
#
# Read in the Odoo Community branches 19.0, saas-19.1 to saas-19.4, 20.0 and saas-20.1 on
# 2026-12-31: (old name, replacement, first version without the old name).
RENAMED = [
    ("account.group", "account.account.parent_id", "19.3"),
    ("hr.contract.type", "hr.employee.type", "19.3"),
    ("product_uom_id", "uom_id", "19.2"),
    ("stock.scrap", "is_scrap", "19.2"),
    ("hr.leave.type", "hr.work.entry.type", "19.2"),
    ("holiday_status_id", "work_entry_type_id", "19.2"),
    ("res.bank", "res.partner.bank", "19.2"),
    ("acc_number", "account_number", "19.2"),
]
# "In the 19.0 source ..." is not enough: the text must bound the versions it holds for.
VERSION_BOUND = re.compile(r"(?:up to|since|removed in) (?:Odoo )?(?:19|20)\.\d", re.IGNORECASE)
DEAD_MODELS = ["account.group", "hr.contract.type", "stock.scrap", "hr.leave.type", "res.bank"]


@pytest.mark.parametrize(("old", "new", "since"), RENAMED)
def test_renamed_model_or_field_has_a_drift_entry(old, new, since):
    changes = api_reference.version_drift_reference()["changes"]
    entries = [e for e in changes if re.search(rf"(?<![\w]){re.escape(old)}(?![\w])", e["old"])]

    assert [e["since"] for e in entries] == [since]
    assert new in entries[0]["use"]


def test_drift_entry_names_the_lines_that_keep_product_uom_id():
    """sale.order.line and account.move.line were not renamed: a blanket rename breaks them."""
    entry = next(e for e in api_reference.version_drift_reference()["changes"] if "product_uom_id" in e["old"])

    assert "sale.order.line" in entry["json2_impact"]
    assert "account.move.line" in entry["json2_impact"]


@pytest.mark.parametrize("old", ["contract_type_id", "employee_type"])
def test_employee_type_fields_have_a_drift_entry(old):
    entry = next(e for e in api_reference.version_drift_reference()["changes"] if "hr.contract.type" in e["old"])

    assert re.search(rf"\b{old}\b", entry["old"])
    assert "employee_type_id" in entry["use"]


def test_scrap_entry_explains_how_to_scrap_not_only_how_to_read():
    """Setting is_scrap moves no stock: stock.move.action_scrap does."""
    entry = next(e for e in api_reference.version_drift_reference()["changes"] if e["old"] == "stock.scrap")

    assert "action_scrap" in entry["use"]


def test_access_denied_suggestions_name_the_access_model_of_each_version():
    for error in ("403 FORBIDDEN: blocked by ir.rule", "403 FORBIDDEN"):
        suggestion = get_error_suggestion(error, "res.partner", "read")
        assert "ir.access since 19.4" in suggestion


def test_drift_reference_is_served_whole_through_the_bridge():
    from odoo_mcp.server import _READ_RESOURCE_MAX_CHARS
    from odoo_mcp.utils import _dumps

    assert len(_dumps(api_reference.version_drift_reference())) <= _READ_RESOURCE_MAX_CHARS


def _unversioned_mentions(node, name, path=""):
    """Paths of the strings, and of the keys' entries, that carry ``name`` without an Odoo version."""
    pattern = re.compile(rf"(?<![\w.]){re.escape(name)}(?![\w.]\w)")
    if isinstance(node, str):
        return [path] if pattern.search(node) and not VERSION_BOUND.search(node) else []
    if isinstance(node, list):
        return [hit for i, item in enumerate(node) for hit in _unversioned_mentions(item, name, f"{path}[{i}]")]
    if not isinstance(node, dict):
        return []
    hits = []
    for key, value in node.items():
        if pattern.search(key) and not VERSION_BOUND.search(json.dumps(value)):
            hits.append(f"{path}.{key}")
        hits += _unversioned_mentions(value, name, f"{path}.{key}")
    return hits


@pytest.mark.parametrize("model", DEAD_MODELS)
def test_removed_model_is_never_recommended_without_its_version(model):
    assert _unversioned_mentions(KNOWLEDGE, model) == []
    for name in ("prompts.py", "constants.py", "server.py"):
        lines = resources.files("odoo_mcp").joinpath(name).read_text().splitlines()
        assert _unversioned_mentions(lines, model) == [], name


def test_a_version_named_without_a_bound_does_not_count():
    note = {"account.group": {"note": "In the 19.0 source the account hierarchy is account.group."}}

    assert _unversioned_mentions(note, "account.group") == [".account.group", ".account.group.note"]


@pytest.mark.parametrize(
    ("module", "method", "removed_in"),
    [
        ("sale", "action_update_taxes", "19.4"),
        ("sale", "action_update_prices", "20.0"),
        ("stock", "action_view_reception_report", "19.4"),
        ("discuss", "add_members", "19.4"),
    ],
)
def test_special_method_removed_later_says_so(module, method, removed_in):
    description = KNOWLEDGE["modules"][module]["special_methods"][method]["description"]

    assert f"removed in {removed_in}" in description


def test_add_members_names_its_replacement():
    description = KNOWLEDGE["modules"]["discuss"]["special_methods"]["add_members"]["description"]

    assert "discuss.channel.member" in description


@pytest.mark.parametrize(
    ("model", "odoo_error"),
    [
        ("stock.scrap", "404 NOT FOUND\nOdoo error: the model 'stock.scrap' does not exist"),
        ("stock.move", "500 SERVER ERROR\nOdoo error: Invalid field 'product_uom' on model 'stock.move'"),
        ("stock.move", "422 UNPROCESSABLE\nOdoo error: Invalid field 'product_uom' on model 'stock.move'"),
    ],
)
def test_unknown_model_or_field_points_to_the_drift_reference(monkeypatch, model, odoo_error):
    odoo = MagicMock()
    odoo.server_version.return_value = (19, 3)
    odoo.execute_method.side_effect = RuntimeError(odoo_error)
    monkeypatch.setattr("odoo_mcp.server.get_odoo_client", lambda: odoo)
    from odoo_mcp.server import execute_method

    response = execute_method(ctx=MagicMock(), model=model, method="search_read", kwargs_json='{"domain": []}')

    assert response.success is False
    assert "odoo://api/version-drift" in response.hint


def test_missing_model_suggestion_points_to_the_drift_reference():
    error = (
        "Request failed: 404 NOT FOUND for url: https://x/json/2/stock.scrap/search_read\n"
        "Odoo error: the model 'stock.scrap' does not exist"
    )

    assert "odoo://api/version-drift" in get_error_suggestion(error, "stock.scrap", "search_read")
