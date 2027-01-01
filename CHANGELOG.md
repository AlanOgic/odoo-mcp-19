# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Safety audit entries name the caller**: `"caller": {"auth", "user_id", "role"}`, on blocked,
  unconfirmed and executed calls alike. `user_id` is the registry id, never a name, an email or a
  key, and is null for the shared `MCP_API_KEY`, STDIO and unauthenticated HTTP. Existing keys do
  not change. `audit_log` requires `caller`, so a new call site cannot leave it out.
- **`odoo://api/version-drift` lists the models and fields renamed in Odoo 19.2 and 19.3**, read in
  the Community branches 19.0 to saas-20.1: `product_uom` / `product_uom_id` → `uom_id` on
  stock, purchase and mrp models (sale and invoice lines keep `product_uom_id`), `stock.scrap` →
  `stock.move` and its `action_scrap`, `hr.leave.type` →
  `hr.work.entry.type`, `res.bank` and the `res.partner.bank` field names, `hr.contract.type` →
  `hr.employee.type`, `account.group` → `account.account.parent_id`. An unknown model or an
  invalid field now points there.
- **`odoo://api/security-model` explains `ir.access`**, the one access model since 19.4. It only
  described `ir.model.access` and `ir.rule`, which no longer exist there.

### Changed
- **`ir.profile.query` is a privileged model.** On Odoo 20.0 its `action_explain_analyse` executes
  recorded SQL (and rolls it back); `permissive` mode let it through without confirmation.

### Fixed
- **A write that was sent but not answered says it may have been applied.** Odoo keeps running a
  request whose client gave up, so retrying a timed-out `create` can duplicate it, but the error
  only said "Request timeout". Both write-capable tools now tell the agent to read the records
  before retrying: after a read timeout, a connection dropped before the full answer, or a 502 /
  504 from a proxy. Known reads and connections that never opened get no warning. A dropped
  connection is now reported as such, no longer as "Failed to connect to Odoo".
- The hierarchical-query prompt and `odoo://hierarchical` recommended `account.group` on every
  version. It is removed since 19.3, where `account.account` has `parent_id`.
- `action_update_taxes`, `action_view_reception_report`, `add_members` (removed in 19.4) and
  `action_update_prices` (removed in 20.0) say so in their description; `add_members` names its
  replacement.
- The 403 suggestions named `ir.rule` only; they now name `ir.access` for 19.4 and later.

## [2.5.0] - 2026-12-26

### Added
- **`MCP_INSTRUCTIONS_FILE`** sends a text file to every client as the server's `instructions`
  (none were sent before), so a deployment can say which skill to load before which work.
- **`MCP_SKILLS_DIR`** serves a directory of Agent Skills through the MCP Skills extension
  (`io.modelcontextprotocol/skills`). `docker-compose.guidance.yml` mounts both read-only.
  Both are off by default; a configured path that cannot be used stops the server. No skill
  ships with this package.

## [2.4.0] - 2026-12-18

### Added
- **`docker-compose.yml` has a healthcheck.** Every 60 s a Python one-liner requests `/mcp`
  inside the container: any answer below 500 is healthy (an unauthenticated probe gets 401), a
  5xx, a refused connection or a 5 s timeout is not, so a hung event loop shows as `unhealthy`
  in `docker ps`. It is in the compose file and not the Dockerfile, whose default command is
  STDIO. Docker reports the state only; it does not restart the container.

### Changed
- **`fastmcp[tasks]>=4.2.10,<5`** (was `>=4.2.3`). The suite runs on 4.2.10 with MCP SDK 2.3.0
  (1279 passed, both protocol eras, `batch_execute` inline and as a task). The floor brings the
  4.2.7 – 4.2.10 security fixes into every install and every image: a resource URI spelled
  another way (`%33`, a `#fragment`) resolves to the URI its template forwards before
  authorization, templates bound their matching, tokens without a subject stop sharing session
  state. Two upstream changes show here. A background task whose result does not match the
  tool's output schema now fails, as an inline call already did. A server that `run()`s on a
  loopback address (the `locked` default `MCP_HOST=127.0.0.1`) answers `421` to a `Host` or
  `Origin` naming another host: behind a reverse proxy, list its hostname in
  `FASTMCP_HTTP_ALLOWED_HOSTS` as a JSON list (`'["mcp.example.com"]'`; a comma-separated value
  stops the server at import). The Docker image is unaffected: compose sets `MCP_HOST=0.0.0.0`.
- **`odoo://session-bootstrap` is a digest that fits one default `read_resource`.** It was five
  full quick-schemas, 60 KB against a 15 000-char budget: a bridge client received a quarter of
  it. Each model now gets `required`, `writable` (writable fields grouped by type, relational
  ones with their comodel, required first then Odoo's definition order), `state_values`,
  `field_count`, `writable_total` and `writable_shown`. Readonly fields and the chatter / activity / portal mixin
  fields are left to `odoo://model/{model}/quick-schema`. The per-model cap starts at 120 fields
  and is lowered until the payload is under 14 000 chars (just under it on Odoo 19.3 with the default
  five models, 36 to 83 fields each). **The `schemas.{model}.fields` map is gone**; a client that
  read it should read `odoo://bundle/{models}`.

### Fixed
- **The compose service comes back after a Docker daemon restart.** `docker-compose.yml` had no
  `restart:` policy, so when an upgrade of containerd / docker-ce restarted dockerd, every
  container with a policy came back and this one stayed exited (code 0) until someone started
  it. It is now `restart: unless-stopped`: a container that exits, or that dockerd stopped,
  is started again; a deliberate `docker stop` stays stopped. `unhealthy` is still report-only.
  A policy set by hand with `docker update` is lost at the next `compose up` that recreates the
  container; the compose file is what keeps it.
- **A truncated `read_resource` answer is valid JSON.** A payload over `max_chars` was cut at a
  character offset, followed by a second JSON document: no parser accepted it, and ten of the 38
  resources are over the default on a real instance. Trailing items of the collection that
  stands out are now dropped instead (the field map of a schema, the model list of a catalogue), and a leading
  `_truncated` / `_total_chars` / `_dropped` marker names each trimmed path with `kept` and `of`.
  `_returned_chars` is gone. `max_chars=0` still returns everything.
- **The handshake reports this server's version.** `serverInfo.version` was FastMCP's (`4.2.6`);
  it is now `odoo_mcp.__version__`.
- **`execute_method` and `batch_execute` are declared destructive.** Both run `unlink` yet carried
  `destructiveHint: false`. The confirmation gate does not depend on the annotation.
- **A batched search has the limit of a single one.** `batch_execute` skipped the default (100) and
  the cap (1000): one `search_read` without a limit returned 6 989 partners, 300 KB. Each operation
  now goes through `_apply_search_defaults`, and a full page says so in the new `note` field of its
  result.
- **An empty batch is refused with its own message** instead of Docket's "Total must be at least 1".
- **Error hints match the error.** "Field name error detected" was attached to version refusals
  (`read_group`, `toggle_active`), to an unknown model and to "Record does not exist", because the
  pattern list held a bare "does not exist". An unknown model now points at `odoo://find-model`.
  A `search_read` that fails on `Invalid field` is no longer retried as `search` + `read` (same
  failure, twice the time, no field hint): it is reported once with the hint.
- **A blocked call is not pending.** A refused write on a blocked model returned
  `pending_confirmation: true` although no token will ever exist; it is now `false` for
  `execute_method` and `batch_execute`.
- **`confirmation_token` is described** in both tool schemas.
- **Prompts recommend calls that run and answer the question.** Each recipe was executed on Odoo
  Online 19.3. `inventory-check` filters `location_id.usage = internal` (it summed real stock with
  customer, supplier, production and inventory-adjustment locations) and reads `reserved_quantity`.
  `ar-aging-report` filters `state = posted` (cancelled invoices were counted), sums
  `amount_residual_signed` (`amount_residual` mixes invoice currencies) and adds the `search_read`
  that fetches `invoice_date_due`, without which no aging bucket can be computed.
  `aggregation-report` says its examples are sale.order's instead of presenting them as the
  requested model's. `hierarchical-query` no longer reads `child_id`, which res.partner lacks.
  `search-records` and `odoo-api-reference` point at `quick-schema` instead of the ~190 KB
  `/schema`, write x2many commands and domains as JSON lists, and mention `resolve_json`;
  `paginated-search` replaces an invalid Python loop with steps.
- **Time off state machine matches Odoo 19.** `hr.leave` listed a `draft` state and an
  `action_confirm` transition; neither exists (19.0 source and Odoo Online 19.3). It now has
  `confirm`, `validate1`, `validate`, `refuse`, `cancel`, says when `action_approve` stops at
  `validate1` (two approvals, caller not a Time Off officer), adds approving a refused request and
  `action_back_to_approval`, and notes that `action_cancel` only returns the cancel wizard.
- **Two knowledge entries named the wrong model.** `action_view_invoice` is removed from
  `account.move` (it exists on `sale.order` and `purchase.order`), and the hierarchical model
  `documents.folder`, which does not exist, becomes `documents.document` with `folder_id`; the
  account hierarchy is `account.group`, not `account.account`. x2many commands are written as JSON
  lists everywhere (`[0, 0, {...}]`), no longer as Python tuples.
- **Chatter recipes post with `message_post`.** `send_message`, the `mail` and `discuss` module
  knowledge said to create `mail.message` directly because `message_post` "fails via JSON-2",
  with `subtype_id` 1 / 2 hard-coded. That path notifies nobody. They now give `message_post` with
  `body_is_html: true` and `subtype_xmlid`, and `odoo://api/mail-thread` gains `who_is_notified`:
  the subtype and the `partner_ids` decide who is notified (`mail.mt_note` reaches only the
  `partner_ids` passed by default, `mail.mt_comment` notifies every follower, customers included),
  `message_type` does not change the recipients, and the created `mail.message` is to be read back
  to confirm. Both `mail.mt_note` forms were posted and read back on Odoo Online 19.3.
- **Invoicing recipe uses the wizard.** `create_invoice_from_order`, `odoo://workflows` and the
  `sale` module knowledge pointed at `sale.order._create_invoices`, a private method JSON-2
  refuses. They now give `sale.advance.payment.inv`: create it with `sale_order_ids`, then call
  `create_invoices` on the wizard id. Run on Odoo Online 19.3: it returns a window action and
  leaves a draft invoice in `sale.order.invoice_ids`; the private call answers 403.
  Both rewritten recipes are `steps` lists, which `odoo://actions/{model}` now shows.
- **`sale.order` and `purchase.order` workflows no longer list a `done` state.** Odoo 19 has
  none: locking sets the `locked` boolean, now listed under `flags`, and a locked order refuses
  cancellation. `purchase.order` gains `to approve`, `button_approve` and `button_draft`, and
  loses its `draft → sent` transition by `action_rfq_send`, which only opens the e-mail composer.
  `sale.order` gains `action_draft`.
- **`hr.contract` → `hr.version`** in `model_to_module`: the model does not exist in Odoo 19.
- **`odoo://session-bootstrap` was empty under docker-compose.** Compose forwards an unset
  `MCP_BOOTSTRAP_MODELS` as an empty string, which was read instead of the default list.
- **`confirmed` is no longer described as a bypass** in `execute_method` and `batch_execute`: it
  is refused without the `confirmation_token`.

## [2.3.0] - 2026-11-21

### Changed
- **Python 3.11+ and `fastmcp[tasks]>=4.2.3,<5`** (were 3.10+ and `>=4.0.10`). FastMCP 4.2.0
  requires Python 3.11, so a 3.10 install silently resolved the 4.1.x line while 3.11+ resolved
  4.2.x: CI was testing two FastMCP lines. 4.2.3 brings the 4.1.7 and 4.2.1 security fixes
  (Authlib and joserfc floors, `required_scopes` kept with a custom token verifier) and
  `pydocket>=0.29.1` for the tasks extension. `test_dependency_pins.py` now also fails if
  `requires-python` admits a Python the FastMCP floor cannot install, or if the CI matrix and
  the classifiers drift apart.
- **Every `odoo://` resource is served as compact JSON** (`utils._dumps`). 48 serializer calls
  were still indented: 26 % fewer characters across the static guides, 37 % on
  `odoo://model/{m}/fields`. A 150-field `/fields` (20 204 → 12 829 chars) now fits under the
  15 000-char `read_resource` cap instead of being truncated. A test reads one URI per bridge
  route.
- **The `odoo://api-index` cache keeps only the compact catalogue** (`get_compact_api_index`,
  formerly `get_live_api_index`). It stored the raw `/doc-bearer/index.json` (~2 MB per
  identity, up to 20 identities) and recompacted it on every read.
- **Odoo's refusal of a `/doc-bearer/` document is cached for 60 s** (`_DOC_NEGATIVE_TTL`), for
  model docs and the API index alike. An API user without `api_doc.group_allow_doc` paid a
  failing request on each `odoo://methods/{model}` read, private-method check and
  `odoo://api-index` read. Only answers a retry would not change are cached: a 403, a 404, or a 200 without a document. They are stored apart,
  so a run of unknown models cannot evict cached documents. `OdooClient.get_model_doc` and
  `get_api_index` now raise on network errors, 429 and 5xx instead of returning None, and those
  are retried on the next call.

### Added
- **The server reads the connected Odoo version** (`OdooClient.server_version`, from
  `GET /web/version`, which needs no group or access right; kept an hour so an Odoo Online
  upgrade is picked up without a restart) and adapts the calls whose shape changed:
  - `read_group` is sent with the 20.0 signature on Odoo 20 (`groupby`, `aggregates`, `having`,
    `order`), and refused with its replacement on saas-19.1 to 19.4, where it does not exist.
  - `check_access_rights`, `check_access_rule` and `toggle_active` are refused after 19.0 with
    their replacement (`has_access`, `action_archive`), before any request or confirmation token.
  - `odoo://methods/{model}` lists only the methods the connected server has, with their
    parameters for that version.
  The version is read only for those methods; an unreadable version keeps the 19.0 tables.
- **A hint for `401 Invalid apikey`**: the key is wrong, revoked or expired, or its scope does not
  fit. Up to Odoo 19.3 JSON-2 takes a key without a scope or with scope `rpc`; from 19.4 only `rpc`
  (`res_users._check_apikey_credentials`). It matches Odoo's message, not a bare `401`, which also
  appears in record ids and URLs.

### Security
- **`base.import.module` and `base.module.install.review` are blocked.** Both install modules
  without naming `ir.module.module`: the first loads a zip's data files, `.sql` ones through
  `cr.execute` (`base_import_module` is auto-installed on every database), the second calls
  `button_immediate_install()`. They classified as MEDIUM, for every role.
- **A command list in a `default_<field>` context key is refused**, whatever the called model.
  Odoo applies context defaults to every record the request creates:
  `hr.employee.action_create_users` with `default_group_ids` created a `res.users` carrying the
  injected groups, and `res.company.create` with `default_user_ids` repointed a user's partner
  through the partner it creates, while the classifier only checked the key against the called
  model. Pass the value in the record values instead.
- **A `context` that is not a JSON object is refused**, by both tools. Odoo builds its context
  with `dict(context)`, so a list of pairs carried `default_*` keys no check read.
- **`load` column paths are split like Odoo splits them.** `user_ids:id` and `user_ids.id` are
  `user_ids/id` and `user_ids/.id` to Odoo (`fix_import_export_id_paths`); the check split on
  `/` only, so both reached `res.users` as a plain MEDIUM `load`.
- **`website.page` and `website.controller.page` are privileged models.** Both `_inherits`
  `ir.ui.view`, so a write on a page writes the view's `arch` and `inherit_id`: they were a way
  around the `ir.ui.view` rule. Every side-effect call on them now confirms in every mode for
  `admin` and single-user sessions, and any other registry role is refused.
- **The process environment wins over a `.env` file.** `load_config()` loaded it with
  `override=True`, after startup, so `MCP_READ_ONLY=false` in `.env` undid
  `MCP_READ_ONLY=true` given at launch. A variable set in both places now keeps its
  environment value; `.env` only fills what the environment leaves unset.
- **`docker-compose.yml` forwards `MCP_READ_ONLY`, `MCP_WRITE_ALLOWLIST` and
  `MCP_VALIDATE_PAYLOADS`.** Compose reads `.env` for interpolation only, so
  `MCP_READ_ONLY=true` there left writes enabled in the container.

### Fixed
- **The `search_read` fallback keeps a positional domain and field list.** It read `kwargs`
  only: after a 500, a call with the domain in `args_json` ran `search(domain=[])` and returned
  up to 100 unfiltered records, every field, as a success.
- **`search` / `search_read` limits.** A positional limit failed with "received 'limit' both
  positionally and by name" (the default was added by name next to it), `"limit": null` raised
  a `TypeError`, and `0` / `false` skipped the `MAX_LIMIT` cap and returned every record. The
  limit is now read after positional and named arguments are merged: `0`, `false`, `null` and
  negative values get the default, any other non-integer is an error, and the cap applies to
  both spellings. `execute_method` only: `batch_execute` still applies no search defaults.
- **A search that returns exactly its limit says so.** `execute_method` sets `note` on a full
  `search` / `search_read` page (more records may match, next offset, stable `order`), so a
  result cut at the default or the cap no longer looks complete. `odoo://pagination` states
  that there is no "no limit" and asks for an order ending on a unique field.
- **The FastMCP floor test no longer fails on upstream releases.** It compared the floor with
  the installed FastMCP, which follows upstream because CI has no lockfile, so a new release
  could fail the build with nothing changed in this repo.
  `test_fastmcp_floor_not_below_tested_baseline` now checks against a fixed version, and
  `test_installed_fastmcp_is_within_declared_constraint` catches an environment below the floor.

## [2.2.0] - 2026-10-05

### Removed
- **The `execute_workflow` tool** (tools 4 → 3). Its two hard-coded workflows were wrong
  against Odoo 19 JSON-2:
  - `lead_to_won` sent `partner_id` to `crm.lead.convert_opportunity`, whose parameter is
    `partner`, and still ran `action_set_won` when the conversion failed.
  - `create_and_post_invoice` read `create`'s `[id]` result as an int, so `action_post`
    received `[[id]]` and the response failed validation, losing the draft invoice id. Its
    description also asked for `invoice_lines` while the runner read `lines`.

  Multi-step work is `batch_execute` (each operation classified, one confirmation for the
  whole list) or successive `execute_method` calls. Gone with it: `safety.classify_workflow`
  and `_WORKFLOW_STEPS` (including a `stock_transfer` entry that never had a runner), the
  workflow response models and their tests. `odoo://model/{model}/workflow` and
  `odoo://workflows`, which describe Odoo's own state machines and business processes, are
  unchanged; `odoo://tools/{query}` and `odoo://tool-registry` now point at
  `execute_method` / `batch_execute`. A client still calling `execute_workflow` gets an
  unknown-tool error. `tests/test_tool_surface.py` pins the three-tool surface.

### Changed
- The `execute_method` and `batch_execute` descriptions state the whole confirmation
  protocol: the re-call needs `confirmed=true` **and** the `confirmation_token` from the
  gate response. `batch_execute` also says that `atomic=True` stops at the first failure
  without rolling back.
- `odoo://tools/{query}` and `odoo://tool-registry` say how to use an entry: those with a
  `method` map to `execute_method`, the others are recipes to compose.

### Tests
- `tests/test_batch_gate.py` drives `batch_execute`'s confirmation gate through the tool —
  blocked operations get no token, a token is bound to the exact operations list and is
  single-use, a role change cannot reuse one, the confirmed re-call runs every operation.
  The removed workflow tests were the only tool-level tests of that gate.

## [2.1.1] - 2026-10-04

### Security
- **The blocked-model guard now sees every value shape Odoo turns into x2many writes.**
  - `null`/`false` on an x2many: Odoo reads both as `[Command.clear()]`, and on a
    one2many whose inverse is `ondelete="cascade"` that deletes every line —
    `ir.model` write `{"rule_ids": null}` deleted all record rules of a model after one
    confirmation, while the explicit `[[5, 0, 0]]` was already refused. They are now
    judged as that command (a many2many clear stays allowed, like any link-only
    command). Odoo uses identity checks, so `0` and `""` are not a clear.
  - A bare dict in an x2many list: `convert_to_cache` reads it as a new record and
    `default_get` sends every `default_<field>` context key through it, so
    `context={"default_child_ids": [{"user_ids": [[0, 0, {...}]]}]}` on a partner
    `create` created a user. Bare dicts are now followed like CREATE commands.
  - Because any `null`/`false` value may target an x2many, a payload carrying one now
    needs the (cached) compact `fields_get`, and is refused when that schema cannot be
    loaded — the guard's existing fail-closed rule.
  - `tests/test_blocked_relational_writes.py` (`TestClearingAnX2manyWithNullOrFalse`,
    `TestDictShorthandInX2manyLists`).
- **Multi-user mode no longer falls back to the server's own Odoo account when the
  caller's identity is missing.**
  - `odoo://bundle` and `odoo://session-bootstrap` fetched schemas on a
    `ThreadPoolExecutor`, which does not copy contextvars, so every registry user read
    them as env-admin. The workers now run in a copy of the caller's context.
  - With `USERS_DB_PATH`, a call without an access token raises `PermissionError`
    instead of resolving role `None` (the privileged operator) on the env client. Only
    a server the entry point started on STDIO — where nobody authenticates — serves
    token-less calls as the operator. Both facts are recorded once at startup and never
    re-read from the environment, which `load_config()` reloads from `.env` files:
    `app._get_auth_provider` records the registry its verifier uses
    (`user_clients.declare_registry_auth`), and that registry keeps serving credential
    lookups even if `USERS_DB_PATH` changes later; `__main__.main` calls
    `user_clients.declare_stdio_transport()` and then `mcp.run(transport="stdio")`
    explicitly, since a bare `run()` takes `FASTMCP_TRANSPORT` and could serve HTTP.
    `fastmcp run` and an ASGI server on `mcp.http_app()` stay closed.
  - The env account is reserved to the static `MCP_API_KEY` identity, recognised by its
    `auth` claim as well as its `env-admin` id: a registry user whose id reads
    `env-admin` gets their own client.
  - `tests/test_identity_fail_closed.py` drives registry keys through the real
    `DbTokenVerifier` and `main()` through both transports.
- **The `/doc-bearer` cache is keyed by caller.** Odoo builds `/doc-bearer/<model>.json`
  per user (group, read access, user-filtered fields); the cache was keyed by model name
  alone, so one user's document was served to another. A caller whose identity cannot be
  resolved is now refused there too, instead of being answered from static data.
  `tests/test_doc_cache.py`.

### Changed
- `odoo_client.get_env_client()` (was `_get_env_client`) is the env client accessor;
  `app_lifespan` uses it, since no caller exists at startup.
- The unit suite clears `USERS_DB_PATH` and `MCP_TRANSPORT` before the package is first
  imported and again for every test (`tests/conftest.py`), so a value exported in the
  developer's shell no longer changes the outcome.
- `/doc-bearer` failures other than an unresolvable identity (a missing `ODOO_*`
  config, the endpoint down) still fall back to static data.

## [2.1.0] - 2026-10-02

### Removed
- **The 7 `cyanview-*` skill prompts** (prompts 19 → 12). The Cyanview workflows are now
  distributed exclusively from the private skills repository, installed client side
  (plugin or local skills), so their business rules are maintained in one place and no
  longer ship in this public package. Gone with them: `skill_prompts.py`, the packaged
  `skills/*.md`, the `skill_visibility.py` middleware that filtered them per user, and
  `UsersDb.get_skills()`. The registry's `user_skills` table stays in the CLORAG schema
  contract but is no longer read. `tests/test_prompt_surface.py` pins the removal.

## [2.0.2] - 2026-10-01

### Fixed
- **`cyanview-*` prompts named this server's tools with one client's prefix**
  (`mcp__odoo19-mcp__execute_method`, …). Each client prefixes the server its own way —
  the claude.ai connector exposes `mcp__claude_ai_Odoo_prod__…` — so the prompts now
  use the bare names (`execute_method`, `batch_execute`, `read_resource`), which resolve
  in every client. `tests/test_skill_prompts.py` pins it against the registered tools.

## [2.0.1] - 2026-10-01

### Fixed
- **`cyanview-*` prompts no longer assume who runs them.** In multi-user mode every
  colleague reaches Odoo through their own account, so a skill that names, addresses
  or filters on a fixed person reports on the wrong one. The six prompts that query
  Odoo (`customer-360`, `inventory-watchdog`, `quote`, `rma`, `serial-tracker`,
  `shipping-watchdog`) now open on a shared "Step 0": read `odoo://session` and the
  caller's `res.users` record, then use `USER_ID` (a `res.users` id) and
  `USER_PARTNER_ID` (a `res.partner` id) where each belongs. If the session is not
  authenticated, the prompt stops instead of guessing an identity.
- CLORAG tool names in `rma` and `project-designer` follow the claude.ai connector
  (`search_devices` / `get_device`, formerly `search_cameras` / `get_camera`).

## [2.0.0] - 2026-09-30

### Changed
- **FastMCP 4 / MCP 2026-07-28.** The server now runs on `fastmcp[tasks]>=4.0.10,<5`
  (MCP SDK v2). One deployment answers both the sessionless `2026-07-28` protocol and
  the session-based `2025-11-25` handshake, negotiated per connection, so existing
  clients keep working. Verified in both eras in-process, over HTTP against an Odoo
  Online 19.3 instance, and in multi-user mode with a seeded registry.
  `tests/test_protocol_eras.py` pins it.
- Background tasks (`batch_execute`, `execute_workflow`) run through the
  `io.modelcontextprotocol/tasks` extension, registered in `app.py`.
- The per-user skill filter decides "stdio" from `MCP_TRANSPORT` instead of a private
  FastMCP context variable.

### Removed
- **`configure_odoo` tool** (tools 5 → 4). It relied on elicitation, a
  server-initiated request that does not exist on a `2026-07-28` connection. Use
  `python -m odoo_mcp --setup`, which also writes `.env`, the Docker command and the
  Claude Desktop config. In multi-user mode credentials come from the registry.

## [1.19.2] - 2026-09-30

### Fixed
- **`cyanview-quote` prompt used a superseded US duties rule** (15 % of physical
  goods + 80). It now carries the current one — 10 % + 80 — together with the
  newer quote skill: sales-order editing triggers, the "RCP with Gateway" legacy
  wording rule, and the DDP incoterm location taken from the shipping city.
- `cyanview-inventory-watchdog` prompt no longer calls `read_group` "deprecated":
  it is removed since Odoo Online 19.1.

### Changed
- Skill prompt bodies are now exported from the canonical `cyanview-skills`
  repository (`scripts/export_server.py`) instead of being copied by hand from
  `~/.claude/skills`; reference files are appended as appendices.

## [1.19.1] - 2026-09-30

### Fixed
- **The Docker image shipped an empty `odoo_mcp/__init__.py`.** The
  dependency-resolving stub step left its `build/` tree behind; setuptools then
  skipped the real `__init__.py` because the stub copy was newer than the COPY'd
  source. Inside the image `odoo_mcp.__version__` was missing and the `odoo_mcp`
  logger had no handler, so `MCP_SAFETY_AUDIT` lines and INFO-level warnings never
  reached stderr. The stub step now removes `build/` too;
  `tests/test_dependency_pins.py` pins it. pip and STDIO installs were unaffected.

## [1.19.0] - 2026-09-30

### Security
- **`execute_workflow` refuses BLOCKED steps.** The workflow gate only issued and
  validated a confirmation token, so a `readonly` registry user — or any call
  outside `MCP_WRITE_ALLOWLIST` — could self-confirm and run `lead_to_won` or
  `create_and_post_invoice`. A BLOCKED step is now a refusal, checked on every
  call before a token is issued or consumed, as `execute_method` and
  `batch_execute` already did. `tests/test_workflow_blocked_gate.py`.
- **`BLOCKED_MODELS` holds against indirect writes.** The classifier only looked
  at the top-level model name, so `res.users` was writable through x2many
  commands on an allowed model (`res.partner.user_ids`, `res.company.user_ids`).
  `classify_operation` now takes a `fields_loader` and refuses any command that
  creates, updates or deletes records of a forbidden comodel, following nested
  vals through allowed comodels. Fail-closed: a payload carrying commands is
  refused when the schema needed to resolve them cannot be loaded. Attaching or
  detaching existing records on a many2many stays allowed; on a one2many every
  list is refused. The same check covers `default_<field>` context keys, `load`
  column paths (`user_ids/login`), bare id lists, and command codes Odoo treats
  as equal (`true`, `1.0`). The schema is fetched (cached compact `fields_get`)
  only when a vals dict carries a list.
- **Proxy models added to `BLOCKED_MODELS`** — models that act on a blocked one
  without naming it: password wizards (`change.password.*`),
  `res.config.settings`, `res.groups.privilege`, `ir.model.data`,
  `base_import.import`, the `base.module.*` wizards, `ir.mail_server`,
  `fetchmail.server`, `auth.oauth.provider`, `res.company.ldap`, the portal
  wizards, and the credential / 2FA / session satellites of `res.users`. Also
  `ir.access`, which replaces `ir.rule` and `ir.model.access` from Odoo 19.4.
- **`default_get` is no longer a safe method.** It runs on a read-write cursor and
  addons override it with writes; it passed the token gate, `MCP_READ_ONLY`, the
  `readonly` role and the allowlist. It now classifies as an unknown method.
  `name_get`, gone from Odoo 19, is dropped from `SAFE_METHODS` too.
- **A parameter given both positionally and by name is rejected**, before the
  gate. The gate read the positional form while JSON-2 received the named one.
- **An unrecognised `MCP_SAFETY_MODE` falls back to `strict` in the classifier**
  as it already did in `odoo://server-status`; a typo used to report strict while
  classifying as permissive.

### Added
- **`PRIVILEGED_MODELS`** — `ir.actions.server`, `base.automation`, `ir.cron`,
  `ir.model`, `ir.model.fields`, `ir.default`, `ir.ui.view`: models that run code
  or reshape the database. The operator's own session (stdio, static key, `admin`
  role) may write to them, and every side-effect method confirms in every mode,
  including unknown ones such as `run` or `method_direct_trigger`. Any other
  registry role is refused, directly and through x2many commands.
- `odoo://api/version-drift` entries for changes after 19.0: `ir.config_parameter`
  typed accessors (19.1), removed domain operators `<>` / `==` / upper-case
  spellings (19.1), `ir.attachment.datas` → `raw` (19.3), `ir.access` replacing
  `ir.rule` and `ir.model.access` (19.4), mandatory `rpc` scope on API keys
  (19.4), binary fields read as a dict (20.0). Entries without an identified PR
  carry a `source` instead of a `pr`.
- `odoo://domain-syntax` lists the removed operators.

### Changed
- `ir.model` moves from BLOCKED to privileged: an admin can now create a custom
  model. `ir.cron` and `ir.model.fields` move from sensitive to privileged: they
  now confirm in `permissive` for every method, and are refused for non-admin
  registry roles. `ir.model.access` / `ir.rule` / `ir.access` stay BLOCKED, so a
  new model's access rights are still granted in the Odoo interface.
- Reads are unchanged and stay open on every model, blocked ones included: what
  the connected Odoo account can read is decided by Odoo, not by this server.

### Fixed
- **Static knowledge no longer steers agents to methods Odoo removed.** Checked
  live against Odoo Online 19.3 (`/doc-bearer`). `read_group`,
  `check_access_rights`, `check_access_rule` and `toggle_active` were only
  deprecated in 19.0 and are gone since Online 19.1 (404); `name_get` was already
  gone in 19.0. The method catalog, `odoo://aggregation`, `odoo://api/version-drift`,
  the `_read_group` private-method hint and the timeout error advice said
  "deprecated but still works" and recommended `read_group`; they now scope it to
  19.0 and point to `formatted_read_group` / `has_access`.
- **A 404 for a missing method is reported as such.** The suggestion used to be
  "verify the model name" and the hint "field name error detected"; both now say
  the method does not exist in this Odoo version and point to
  `odoo://methods/{model}` and `odoo://api/version-drift`.
- **`module_knowledge.json` special methods that do not exist** are removed or
  renamed: `hr.expense` (`action_submit` / `action_approve` / `action_refuse`),
  `stock.picking.action_scrap` (was `button_scrap`), `account.move.set_moves_checked`
  (was `button_set_checked`), and the nonexistent `hr.leave.action_confirm`,
  `project.task.action_assign_to_me`, `discuss.channel.channel_create`,
  `documents.document.document_create`, `knowledge.article.article_duplicate`,
  `ai.agent.get_direct_response`, `ai.agent.source.create_from_attachments`.
- **ORM signatures in `module_knowledge.json`**: `search` no longer lists `count`,
  `search_count` lists `limit`, `default_get` takes `fields` (not `fields_list`).

## [1.18.1] - 2026-09-09

### Fixed
- **Strict mode now gates every write.** Since v1.10.0 a MEDIUM method
  (`create`, `write`, `copy`, `name_create`, `load`) on a non-sensitive model
  only required confirmation when it touched more than one record: a `write` on
  one real quotation, opportunity or customer executed unconfirmed from a single
  tool call with `pending_confirmation=false`, and `batch_execute` inherited the
  hole because `classify_batch` only aggregates the per-operation flags. In
  `strict` (the default) and `locked` every side-effect call now issues a
  confirmation token whatever the record count; `permissive` is unchanged.
  `tests/test_strict_single_write_gate.py` pins the closure end-to-end through
  `execute_method`.
- **`safety` is reported on successful `execute_method` responses** (it was
  `null` unless the call was blocked or gated), so a caller can see the risk
  level and the reason a call was or was not gated. The `search_read` fallback
  and generic error paths still omit it.

## [1.18.0] - 2026-09-07

### Added
- **Four API reference resources** (`api_reference.py`). Three are static,
  transcribed from the Odoo 19 source and docs so an agent stops guessing:
  `odoo://api/json2-protocol` (the `/json/2` contract — `ids`/`context`/named
  params only, five-key error body, status-code table, one-transaction-per-call
  rule, no rate limiting in Odoo core), `odoo://api/version-drift` (every ORM
  rename since 15.2 with its replacement, JSON-2 impact and PR link — `name_get`
  → `display_name`, `args` → `domain`, `read_group` → `formatted_read_group`,
  `check_access_rights` → `has_access`, `group_operator` → `aggregator`…) and
  `odoo://api/x2many-commands` (the seven literal `[code, id, value]` triples
  with worked examples). The fourth, `odoo://api-index`, is live: it compacts
  `/doc-bearer/index.json` (2.4 MB on a full instance) into the module list
  plus one line per readable model, cached 5 min per `(url, username)` (at
  most 20 identities, oldest evicted) so registry users never share a
  group-filtered index. All four are routed
  through the `read_resource` bridge and listed in `odoo://templates`.
- **Five ORM guides and a live session resource** (`orm_guides.py`).
  `odoo://api/datetime` (server formats `YYYY-MM-DD` / `YYYY-MM-DD HH:MM:SS`,
  UTC storage with client-side tz, the 19.0 dynamic domain values and 17.3
  date parts), `odoo://api/mail-thread` (keyword-only `message_post`
  signature with `body_is_html`, the `mail_notrack` / `tracking_disable` /
  `mail_create_nosubscribe` context kill-switches, followers, activities),
  `odoo://api/security-model` (ACLs are additive, record rules default-allow,
  global rules AND vs group rules OR, field groups vanish from `fields_get`,
  `has_access` / `has_group` as the callable checks), `odoo://api/web-read`
  (the nested `specification` of `web_read` / `web_search_read` / `web_save`)
  and `odoo://api/xmlids` (`ir.model.data.check_object_reference` as the only
  public resolver, custom model/field constraints). `odoo://session` is live:
  `res.users/context_get` + the user's companies + `res.lang.get_installed`,
  so an agent knows which tz, lang and company scope it is reading in.
- **`odoo://domain-syntax` gains `dynamic_dates`, `date_parts` and the `any!`
  / `not any!` operators** (data in `module_knowledge.json`).
- **Handler ↔ bridge-route parity is now tested.** `tests/test_api_reference.py`
  enumerates every registered resource and template and asserts exactly one
  `_RESOURCE_ROUTES` entry matches — adding a resource without a route no
  longer silently 404s the bridge.

### Fixed
- **`odoo://record/{model}/{id}` no longer ships binary blobs.** The handler
  read every field: on `res.partner` that was ~550 KB of base64 images for a
  single record, and the 15 000-char `read_resource` cap then cut the JSON in
  the middle of a blob, leaving the caller with an unparseable fragment. The
  read now excludes `binary` fields (types come from the shared compact
  `fields_get` cache, so it costs no extra round-trip after a quick-schema) and
  lists their names under `_omitted_binary_fields`. Partner 1 drops from 568 KB
  to ~12 KB of valid JSON.
- **`OdooClient` retries once after `429 Too Many Requests`.** Odoo SaaS
  throttles bursts, and `odoo://session-bootstrap` fans out its `fields_get`
  calls in parallel, so one model regularly landed in `errors` instead of
  `schemas`. The client now honours `Retry-After` (delta-seconds form, capped
  at 5 s, 1 s default) for a single retry; a second 429 is raised as before, so
  a persistent throttle can never become an unbounded wait. Only read methods
  (`safety.SAFE_METHODS`) are retried — a throttled `create`/`unlink` is raised
  immediately rather than risk a double application.

## [1.17.0] - 2026-09-07

### Changed
- **`odoo://methods/{model}` is derived from the JSON-2 argument mapping.** The
  static method table was a hand-copied list that had drifted from
  `arg_mapping.V2_ARG_MAPPING`: it advertised `default_get(fields_list)` and
  `copy(id, default)`, so an agent whose Odoo lacks `/doc-bearer/` read the wrong
  names, sent them and got a 422. The catalog now lives in `method_catalog.py`,
  takes every parameter list from the mapping, and applies the live enrichment
  to static and discovered methods through one helper (`_enrich_from_live`)
  instead of two copy-pasted loops. `tests/test_method_catalog.py` fails if the
  catalog and the mapping ever disagree again. `get_methods` drops from
  cyclomatic complexity 37 to a one-liner.
- **`batch_execute` and `execute_workflow` are split into phase helpers**
  (`server.py`), completing the `execute_method` refactor of the previous pass.
  `batch_execute` reuses `_parse_json_args` (it had re-implemented the JSON
  decoding and mutated the parsed kwargs in place when merging
  `MCP_DEFAULT_CONTEXT`); the read-only rejection, the BLOCKED/confirmation gate
  and the per-operation run are separate helpers. The two workflows are
  `_run_lead_to_won` / `_run_create_and_post_invoice`, dispatched through
  `_WORKFLOW_RUNNERS`, each step going through `_attempt_step`. Both tools drop
  from complexity 30 / 26 to under 10. Characterization tests were added to
  `test_tool_execution_paths.py` before the split.
- **Fewer, cheaper resource round-trips.** `odoo://model/{model}/docs` issued
  one `ir.model.fields.selection` query per selection field (up to 20
  sequential round-trips); it now fetches the model's options in one query and
  groups them in Python. `odoo://model/{model}` goes through the shared,
  validated `_fetch_model_fields` cache like every other schema view instead of
  re-fetching the full definition on each read. The large dynamic emitters
  (`/schema`, `odoo://model/{model}`, `odoo://models`, `/methods`, `/docs`) are
  emitted as compact JSON — ~25 % fewer characters for the agent and a later
  hit on `read_resource`'s 15 000-char cap; the human-readable guides keep
  their indentation. `tests/test_resource_payloads.py` pins all three.
- **`configure_odoo` no longer offers password authentication.** The JSON-2
  API accepts bearer API keys only (a password is rejected with HTTP 401, as
  `OdooClient` already warned), yet the elicitation wizard still proposed
  "Password" and emitted an `ODOO_PASSWORD` line. It now asks for URL,
  database and username and always emits `ODOO_API_KEY`
  (`tests/test_configure_odoo.py`, through the in-memory FastMCP client).
- **Odoo round-trips no longer block the event loop.** FastMCP 3.x calls a sync
  *template* resource body (`odoo://model/{model}/…`, `odoo://bundle/…`, …) inline
  on the loop thread, and `batch_execute` / `execute_workflow` are `async def`
  around the synchronous `requests` client — so one slow `fields_get` or a 100-op
  batch froze every session (pings included) for the duration of the Odoo calls.
  Every parameterized resource is now registered through `_threaded_resource`
  (an `async` wrapper that offloads the body via `anyio.to_thread`; the sync body
  is still what `read_resource` and the tests call), and the two async tools run
  their client calls through `_run_blocking`. `tests/test_event_loop_offload.py`
  fails if a template is ever registered without the wrapper. `anyio` is now a
  declared dependency (it was already a transitive one via FastMCP).
- **Compact schema views request only the attributes they use.** `quick-schema`,
  `/fields`, `odoo://bundle`, `session-bootstrap`, the dynamic `/workflow`
  fallback and the locked-mode payload pre-flight now call
  `fields_get(attributes=COMPACT_FIELD_ATTRIBUTES)` — six keys instead of the
  full ~300 KB-per-model definition — and share one TTL+LRU cache entry per
  `(client, model, attributes)`. A 10-model bundle previously transferred ~3 MB
  to emit 15 KB; a quick-schema read followed by a gated write cost two
  `fields_get`. The cache key includes the client identity, so multi-user
  callers never share a definition filtered by someone else's access rights.
  `/schema` and `odoo://model/{model}` still fetch the full definition.
- **`execute_method` split into phases** (`server.py`): JSON parsing,
  `resolve_json` lookup + injection, private-method rejection,
  classify-and-gate, search defaults, `search_read` fallback and error
  enrichment are now separate helpers (cyclomatic complexity 71 → 14, 359 → 86
  lines). The confirmation gate (`_confirmation_gate`) and the read-only
  rejection text (`_read_only_error`) are shared by `execute_method`,
  `batch_execute` and `execute_workflow` instead of being copied three times.
  `resolve_json` injection now returns new arg lists instead of mutating the
  parsed payload in place, and a non-dict `resolve_json` entry gets the clear
  "requires 'model' and 'search' keys" message instead of an `AttributeError`
  text. The read-only rejection wording is now identical across the three
  tools ("… Set MCP_READ_ONLY=false to enable writes …"); `execute_workflow`
  previously said "enable workflows". Behaviour is pinned by
  `tests/test_tool_execution_paths.py`, which covers the previously untested
  `resolve_json`, fallback, search-default, workflow and non-atomic batch paths
  (unit coverage 50 % → 66 %; `server.py` 25 % → 74 %).

### Fixed
- **`odoo://model-limitations` could crash under concurrent use.** It iterated
  the runtime-issue registry outside its lock over a *shallow* snapshot — the
  nested per-method dicts were still the live objects `_track_model_issue`
  mutates from the tool threads, so a `search_read` fallback landing mid-report
  could raise `RuntimeError: dictionary changed size during iteration`. The
  snapshot is now a `deepcopy` taken under the lock (`_snapshot_runtime_issues`).
- **Model-name validation now covers every resource handler.** `get_record`,
  `get_methods`, `get_model_docs` and `discover_actions_resource` built URLs and
  domains from the raw name; the regex guard added to the tool path and the
  schema views in v1.13 never reached them. They return the same
  `{error, hint}` shape as the schema views before touching the client.
- **Silently swallowed lookups are logged.** The three `except Exception: pass`
  in `resources.py` (the `ir.model` search behind `odoo://find-model`, the
  `ir.actions.server` lookups behind `odoo://actions` and `odoo://workflows`)
  and the malformed-JSON branch of `classify_batch` now log instead of vanishing
  (`tests/test_error_visibility.py`).
- **Positional arguments past the first were silently dropped** (`arg_mapping.py`).
  `convert_args_to_v2` iterated the `V2_ARG_MAPPING` table rather than the supplied
  args, so any positional at a position the table did not list was discarded without
  error. The call still succeeded and returned plausible — but wrong — data.
  Verified against `odoo/odoo` @ 19.0 (`odoo/orm/models.py`,
  `addons/web/models/models.py`), the mappings are now complete:
  - `search` gained `offset`/`limit`/`order`; `search_count` gained `limit`.
    `search([], 0, 3)` returned 100 records instead of 3.
  - `search_read` gained `fields`/`offset`/`limit`/`order`; `read` gained `fields`/`load`.
    A single-field `read` of one `res.users` record returned every field —
    334,723 characters, enough to blow an MCP client's output cap.
  - `name_search` gained `domain`/`operator`/`limit`. This was the dangerous one:
    a dropped domain widened the search, so `name_search('a', [['id','=',-1]])`
    returned ~100 partners where the domain admits none.
  - `copy` gained `default`, so a duplicate no longer silently ignores the caller's
    field overrides.
  - `read_group` and `formatted_read_group` gained their full parameter lists;
    `fields_get`, `check_access_rights` and `load` gained their second parameters.
- **`default_get` was broken outright** — the table mapped position 0 to `fields_list`,
  but the parameter is `fields` (the docstring is stale). Every call failed with
  `missing a required argument: 'fields'` (422).
- **`read_group(orderby=...)` was renamed to `order` by `V2_KWARGS_MAPPING`**, a
  parameter that method does not accept. `read_group` is now exempt from the rename;
  the search family still gets it.

### Changed
- `convert_args_to_v2` now raises `ValueError` when a positional argument has no
  JSON-2 parameter name, instead of dropping it. The message names the method, the
  offending position and the method's known parameters, and points at `kwargs_json`.
  This converts the whole class of bug above from a silent wrong answer into a loud
  failure, and makes the next method added to the table fail closed. The generic
  record-bound `ids` fallback is unaffected.

## [1.16.0] - 2026-08-31

### Added
- **`MCP_SAFETY_MODE=locked`** — a hardened deployment profile, with per-flag overrides.
  The mode picks defaults; individual env vars override them. `locked` turns on
  `MCP_READ_ONLY=true`, `MCP_WRITE_ALLOWLIST` enforcement, `MCP_VALIDATE_PAYLOADS=true`,
  and flips the HTTP bind default from `0.0.0.0` to `127.0.0.1`.
  - `MCP_READ_ONLY` — global write kill-switch, enforced in `execute_method`,
    `batch_execute` and `execute_workflow` before any Odoo round-trip.
  - `MCP_WRITE_ALLOWLIST` — comma-separated `model.method` (or `model.*`) entries
    permitted as side effects. Cross-model wildcards (`*.method`) are deliberately
    rejected as over-granting.
  - `MCP_VALIDATE_PAYLOADS` — pre-flight write payloads against a live `fields_get`
    before issuing a confirmation token, catching hallucinated and readonly fields.
    An empty `fields_get` response counts as a failure: a dropped connection must not
    grant a write token.
  - `odoo://server-status` — resolved posture at runtime (mode, host, allowlist contents,
    foot-gun warnings such as `locked` + `MCP_HOST=0.0.0.0`). Resource surface: 27 → 28.
  - Startup banner gained a posture line:
    `[SAFETY locked · READ-ONLY · BIND 127.0.0.1 · ALLOWLIST 0 entries]`.
- **Build/test CI.** `.github/workflows/tests.yml` runs the unit suite on every PR and
  push to master across Python 3.10–3.13 (matrix mirrors the pyproject classifiers), plus
  a quality job where `black` and `isort` block and `ruff`/`mypy` report without blocking.
  CI deliberately supplies no `ODOO_*` config and no lockfile, so a unit test that quietly
  needs a live server — or a dependency drifting out from under the declared bounds —
  fails there instead of passing on a developer machine. Previously the only workflow was
  the Claude code review, which reads code but never executes it.
- `tests/test_dependency_pins.py` — guards the FastMCP and MCP SDK majors from two angles:
  the installed versions (catches a stale or bypassed lock) and the constraint declared in
  `pyproject.toml` (catches the bound being widened without doing the migration).

### Security
- **The read-only kill-switch was a name filter, not a kill-switch.** `is_side_effect_method()`
  matched a literal CRUD set plus `action_*` / `button_*` / `_action_*` prefixes, so any write
  method outside that shape passed the guard. `module_knowledge.json` alone documents eleven
  that do not match (`add_members`, `article_create`, `article_duplicate`, `channel_create`,
  `convert_opportunity`, `create_from_attachments`, `create_from_binary_files`,
  `create_from_urls`, `document_create`, `get_direct_response`, `open_agent_chat`), and the
  standard ORM adds ubiquitous ones like `message_post` and `toggle_active`. They fell through
  to "unknown method → MEDIUM + requires_confirmation", which is not a human gate — an agent
  satisfies it itself by re-calling with the token. The predicate is now **fail-closed**
  (`method not in SAFE_METHODS`), which also closes the same hole in `MCP_WRITE_ALLOWLIST`,
  since allowlist enforcement short-circuited on the same predicate.
- **Write payloads could skip pre-flight validation via `kwargs`.** `_extract_vals_dict()` read
  only positional args while the v2 API is named-args-only, so moving a payload into
  `kwargs_json` bypassed validation entirely. Now table-driven (`_VALS_ARG`, mirroring
  `_COUNTED_ARG`): `create → vals_list`, `write → vals`, `copy → default`, checked positionally
  first and then by kwargs key. Same class of bug as `_estimate_record_count` before it learned
  to read kwargs.
- **`execute_workflow` built the Odoo client before consulting the read-only guard**, so under
  `MCP_READ_ONLY=true` with no configuration it raised `FileNotFoundError` instead of returning
  the rejection. Building the client is what reads config and opens a session — exactly what a
  kill-switch must precede. `execute_method` and `batch_execute` already had the order right.

### Changed
- **FastMCP dependency is now bounded: `fastmcp[tasks]>=3.4.6,<4`** (was `>=3.2.0`, unbounded).
  Because the package is installed from git rather than PyPI, `uv.lock` does not apply to the
  documented install path — every fresh `pip install git+…` resolved dependencies anew. That
  already pulled FastMCP 3.4.6 and a Starlette major bump (0.52 → 1.x) nobody had tested, and
  would silently have pulled FastMCP 4.x on release. FastMCP 4.x is not a drop-in: it targets
  MCP spec 2026-07-28 (stateless core, no server-initiated requests, so `configure_odoo`'s
  elicitation raises at runtime), moves to MCP SDK v2 (`mcp>=2.0` plus the split-out
  `mcp-types`, changing the `mcp.types` imports in `app.py` and `skill_visibility.py`),
  switches to `httpx2`, and relocates background tasks into a separate `fastmcp-tasks`
  package requiring an explicit `TasksExtension` — without which `batch_execute` and
  `execute_workflow` fail to register. The tested baseline moves to 3.4.6 so development and
  fresh installs converge on one verified version. See `docs/mcp-2026-07-28-migration.md`.
- Install documentation now points to GitHub (`pip install git+https://github.com/AlanOgic/odoo-mcp-19.git`)
  and locally built Docker images. The package is deliberately **not** published to PyPI or
  Docker Hub; the previously documented `pip install odoo-mcp-19` and
  `docker pull alanogik/odoo-mcp-19` paths never existed.
- `isort` now skips gitignored paths (`skip_gitignore = true`), matching black. A bare
  `isort .` previously exited 1 by walking stale local virtualenvs.
- `logger = logging.getLogger(__name__)` moved below the imports in `server.py` and
  `utils.py`; it sat above them, which accounted for 13 of the 19 `E402` findings. The
  deliberate "import `app.py` first" ordering is untouched.

### Fixed
- **Documentation accuracy pass.** Three claims in the wiki and tool descriptions were wrong:
  - `batch_execute` was documented as running "in a single transaction" with `atomic`
    meaning "rollback all on error". It does neither. Each operation is a separate JSON-2
    request, and `atomic=true` returns at the first failure leaving every prior operation
    **committed**. Corrected in `wiki/Tools.md` and `CLAUDE.md`, with an explicit warning.
  - `execute_workflow`'s tool description advertised a `stock_transfer` workflow and
    natural-language workflow synthesis. Neither is implemented — both return
    `Unknown workflow`. The description now lists only `lead_to_won` and
    `create_and_post_invoice` with their aliases and required parameters.
  - The CHANGELOG link block pointed at 10 release tags that were never pushed. Only
    v1.0.0, v1.6.0, v1.11.0, v1.14.0 and v1.15.0 exist; the dead links are gone and
    `[Unreleased]` now resolves.
- **CLAUDE.md accuracy pass.** Three further claims did not survive a check against the code:
  the `tests/live` warning named the wrong mechanism (collection imports those modules and
  their `load_dotenv()` leaks real `.env` credentials into `os.environ`; no live tests are
  collected at all); `isort .` was documented as clean when it exited 1; and "repo is
  uv-managed: uv.lock + .venv" implied a lockfile that is gitignored and never covers the
  documented `pip install git+…` path. Added the lint/typecheck baselines, the untested
  `_RESOURCE_ROUTES` parity and ordering constraints, and the 15 000-char `read_resource`
  truncation.
- `test_credential_rotation_rebuilds_client` expired the client cache with `checked_at = 0.0`.
  `checked_at` holds a `time.monotonic()` reading, which counts from boot, so `0.0` only reads
  as "long ago" on a machine up longer than the 300s TTL — it passed on developer machines and
  failed on every CI runner. Now offsets from the current reading. Production logic unchanged.

### Added
- `tests/test_dependency_pins.py` — guards the FastMCP and MCP SDK majors from two angles:
  the installed versions (catches a stale or bypassed lock) and the constraint declared in
  `pyproject.toml` (catches the bound being widened without doing the migration).

### Removed
- The `quote-to-cash` prompt and the `quote_to_cash` workflow (with its
  `quotation_to_invoice` / `sales_workflow` aliases) from `execute_workflow` and the
  safety classifier. Their documentation was already removed from the wiki in March 2026
  (wiki commit `619e5aa`); the code now matches. Prompt surface: 20 → 19 (13 → 12 generic).

## [1.15.0] - 2026-06-14

### Added
- **Multi-user mode (CLORAG registry)** — HTTP transport activated by `USERS_DB_PATH`
  serves many users from one process. Each request's bearer token is hashed (sha256) and
  looked up in the CLORAG-managed `users.db` registry (read-only, `mode=ro`); the caller
  gets a **personal `OdooClient`** built from their own Odoo username + decrypted API key,
  so writes are attributed to the real Odoo account. Six new modules: `auth_verifier.py`
  (`DbTokenVerifier`), `users_db.py` (read-only registry access), `user_clients.py`
  (per-user client cache, 300s TTL with credential-rotation re-check), `token_crypto.py`
  (Fernet/PBKDF2 decrypt — ports CLORAG `utils/token_encryption.py`, 480 000 iterations),
  `skill_visibility.py` (per-user prompt filtering middleware), and `skill_prompts.py`.
  The static `MCP_API_KEY` still works and maps to a synthetic `env-admin` identity; STDIO
  is unchanged. Module count: 12 → 18.
- **Role-based safety** — `users.role` from the registry feeds the safety classifier:
  `admin` → unrestricted, `readonly` → read-only scopes with **every non-safe method
  BLOCKED** before model rules are consulted, other roles → normal rules on their personal
  Odoo account. Pinned by `tests/test_safety_role.py`.
- **7 `cyanview-*` workflow skill prompts** — `cyanview-quote`, `cyanview-rma`,
  `cyanview-customer-360`, `cyanview-serial-tracker`, `cyanview-project-designer`,
  `cyanview-shipping-watchdog`, `cyanview-inventory-watchdog`. Bodies loaded from packaged
  `skills/*.md` (frontmatter stripped at load). In multi-user mode each is gated per user
  via the `user_skills` allowlist (`list_prompts` filtered, `get_prompt` re-enforced,
  fails closed without an access token); generic prompts stay visible to everyone. Prompt
  count: 13 → 20.
- **Multi-user deployment** — `docker-compose.multiuser.yml` overlay mounts the CLORAG data
  dir read-only at `/registry` and injects `TOKEN_ENCRYPTION_KEY` as a Docker secret.
- **New config** — `USERS_DB_PATH`, `TOKEN_ENCRYPTION_KEY` / `TOKEN_ENCRYPTION_KEY_FILE`.
  HTTP startup preflight now exits 1 unless `MCP_API_KEY` **or** `USERS_DB_PATH` is set; with
  `USERS_DB_PATH` it also verifies the db file, `.token_salt`, and the encryption key exist.
- **Unit tests** — `test_auth_verifier.py`, `test_token_crypto.py`, `test_user_clients.py`,
  `test_skill_visibility.py`, `test_skill_prompts.py`, `test_safety_role.py`, plus the
  `users_db_seed` fixture in `tests/conftest.py` that reproduces the exact CLORAG DDL and
  crypto contract.

### Security
- **CRITICAL: `res.users.apikeys` added to `BLOCKED_MODELS`** — Odoo 19.1+ exposes
  programmatic API-key management (`res.users.apikeys.generate` / `.revoke` over JSON-2).
  It is a distinct model name from `res.users`, so without an explicit block an agent could
  mint a persistent API key (up to 3 months) that outlives the MCP session. The
  `resolve_json` target check rejects it too.

### Changed
- **`ir.model.fields` moved from BLOCKED → SENSITIVE** — Studio-style custom-field
  creation/editing is now allowed but always token-gated; whole-model changes (`ir.model`)
  remain BLOCKED. Blocked set is now `ir.rule`, `ir.model.access`, `ir.module.module`,
  `ir.config_parameter`, `ir.model`, `res.users`, `res.groups`, `res.users.apikeys`.
- **`odoo://find-model/{concept}` resolves multi-word concepts** — natural-language
  phrases like `customer invoice` previously returned no match (the phrase was
  neither an exact alias nor a model substring). The resolver now tokenizes the
  concept and matches each word against the alias table, returning the union of
  known models (e.g. `res.partner` + `account.move`) with `source: "alias-token"`.
  Exact single- and multi-word aliases are unchanged.
- **Schema size hints are now relative, not absolute** — `quick-schema` descriptions
  (and the `_build_compact_schema` docstring / `read_resource` tool doc) dropped the
  misleading `~1.5KB` figure in favor of "~60-80% smaller than /fields", since the
  absolute size scales with the model's field count (e.g. `res.partner` ≈ 13 KB).
- Standardized the canonical MCP server name on `odoo19-mcp` across README and the setup
  wizard.

### Fixed
- **`OdooClient` always sends `Authorization: Bearer` and no longer unwraps a `{"result":…}`
  envelope** — the legacy `/jsonrpc` unwrap corrupted JSON-2 methods that legitimately
  return a dict with a `result` key. Pinned by `tests/test_odoo_client.py`.
- **Record-bound methods forward their recordset to the JSON-2 `ids` key** — `action_*` /
  `button_*` / `copy` map position 0 → `"ids"`, and `convert_args_to_v2` has a generic
  fallback routing a leading list-of-ints to `ids` for unmapped record-bound methods
  instead of dropping it. Pinned by `tests/test_arg_mapping.py`.
- **Schema resources leaked a cryptic error on missing/invalid models** — the
  `odoo://model/{m}/quick-schema`, `/fields`, `/schema` and `odoo://bundle`
  resources fed the `get_model_fields` error sentinel straight into the schema
  builders when a model was absent or its name malformed, surfacing the
  internal `'str' object has no attribute 'get'` instead of an actionable
  message. The resource path also skipped the model-name regex enforced on the
  tool path. A shared `_fetch_model_fields()` helper now validates the name via
  `_validate_model` and detects the sentinel before the builders run, returning
  a clear "model not found / invalid format" message with a lookup hint;
  `bundle` reports the bad model in its `errors` map with the same clean
  message. Covered by new `tests/test_resources.py` (6 unit tests, no live
  Odoo required).
- Cleared pre-existing mypy `no-any-return` warnings in the client.

## [1.14.0] - 2026-05-05

### Added
- **Token-based safety confirmation** — the safety gate now issues a single-use,
  120-second, operation-bound `confirmation_token` (cryptographic nonce) with each
  pending confirmation. The confirmation re-call must present a matching token via the
  new `confirmation_token` parameter; `confirmed=true` alone no longer bypasses the gate.
  Applied to all three gates: `execute_method`, `batch_execute`, `execute_workflow`.
- **Payload-digest token binding** — tokens are bound to a SHA-256 digest over the
  deterministic JSON of the operation payload (`_payload_digest()`), not just
  `(model, method)`. The confirmation re-call must reproduce the exact same args/kwargs
  seen at issue time, closing argument-substitution attacks (e.g. obtaining a token for
  `unlink([1])` then re-calling with `unlink([1..1000])`). Digest covers post-`resolve_json`,
  post-context-merge `{args, kwargs}` for `execute_method`, the full ops list for
  `batch_execute`, and the params dict for `execute_workflow`.
- **Verbose startup banner** — `_print_startup_banner()` prints a slant-ASCII startup
  card to **stderr** at boot (version, transport, masked credentials, safety mode, DX
  defaults, capability counts). Gated by `MCP_VERBOSE` (default `true`, both transports).
  Secrets masked to first 4 chars. No protocol changes (stdout stays clean).
- **Live integration tests** — `tests/live/test_safety_live.py` and
  `tests/live/test_v1110_live.py` (script-style runners, not pytest-collected).
- **Unit tests** — `tests/test_token_gate.py` covering happy path, single-use, TTL expiry,
  model/method/digest mismatch, and the argument-substitution attack vectors.

### Fixed
- **CRITICAL: `resolve_json` bypassed `BLOCKED_MODELS`** — the `target_model` in
  `resolve_json` was passed to `name_search` without validation, allowing reads from
  `ir.config_parameter`, `res.users`, `ir.rule`, etc. Now validated against the model
  regex **and** `BLOCKED_MODELS` before execution.
- **CRITICAL: stateless safety confirmation** — an agent could pass `confirmed=true` on
  the first call, skipping the gate entirely. Fixed by the token gate above.
- Read safety env vars (`MCP_SAFETY_MODE`, `MCP_SAFETY_AUDIT`, `MCP_DEFAULT_CONTEXT`) at
  call time so reconfiguration after import takes effect immediately.

### Changed
- **Blocked models expanded** — added `ir.model`, `ir.model.fields`, `res.groups`
  (now 8 total).
- Adopted the `logging` module for audit/diagnostic output (`odoo_mcp.safety` logger).

### Performance
- Faster resource dispatch and parallelized bundle/bootstrap fetches.

### Refactor
- **Split `server.py` (3762 → ~1226 lines) into 12 focused modules** with zero logic
  changes: `app.py`, `constants.py`, `models.py`, `utils.py`, `resources.py`,
  `prompts.py` extracted alongside the existing `server.py`, `odoo_client.py`,
  `arg_mapping.py`, `safety.py`, `__main__.py`. Import order matters — `app.py` binds the
  `mcp` decorator first so the resource/prompt/tool handlers register on import.

## [1.13.0] - 2026-04-10

### Added
- **Security hardening**: mandatory HTTP auth (`sys.exit(1)` if `MCP_API_KEY` unset in
  HTTP mode), input validation (model/method regex, URI-scheme guard), sanitized error
  responses (Odoo `debug` tracebacks never forwarded to clients), non-root Docker user
  (UID 1001), `--env-file` for secrets.
- **Thread safety**: singleton `OdooClient` with double-checked locking; `threading.Lock`
  on `_DOC_CACHE` (100-entry LRU) and `RUNTIME_MODEL_ISSUES`.
- **Resource limits**: `MCP_DEFAULT_CONTEXT` capped at 4 KB; `MCP_BOOTSTRAP_MODELS` capped
  at 20 models.

### Fixed
- `ValueError` self-catch in error parsing.
- Unbound `method_info` referenced outside its `for` loop.
- `batch_execute` missing type checks on `args`/`kwargs`.
- Improved error guidance for relational writes, dates, and state changes.
- Skip the `X-Odoo-Database` header for Odoo.com SaaS instances (#1).

### Changed
- **Dependencies**: `fastmcp>=3.2.0`, `requests>=2.32.4` (CVE fix).

## [1.12.0] - 2026-03-10

### Changed
- **FastMCP SDK upgrade 3.0.0b1 → 3.1.0** — providers, transforms, component versioning,
  OpenTelemetry, and MultiAuth support.

### Added
- HTTP transport in Docker Compose, setup wizard coverage, and docs.

### Fixed
- Inconsistent lifespan context access in `execute_method` — now uses
  `get_odoo_client()`.

## [1.11.0] - 2026-02-12

### Added
- `odoo://model/{model}/quick-schema` — ultra-compact schema (~1.5 KB, 60–80% smaller,
  short keys `t`/`req`/`ro`/`rel`).
- `odoo://bundle/{models}` — batch quick-schema for up to 10 models in one call.
- `odoo://session-bootstrap` — one-call kickoff with schemas + workflows for
  `MCP_BOOTSTRAP_MODELS`.
- `odoo://model/{model}/workflow` — state machines for 6 models with transitions and
  side effects.
- `resolve_json` parameter on `execute_method` for Many2one name→ID auto-resolution.
- `MCP_DEFAULT_CONTEXT` env var merged into all operation contexts.

### Changed
- Expanded error patterns from ~5 to ~25, with `{model}` template substitution.

### Fixed
- Preserve context through the `search_read` → `search`+`read` fallback.

## [1.10.0] - 2026-02-11

### Added
- **Pre-execution safety classification layer** (`safety.py`, zero FastMCP dependency) —
  classifies every operation as `SAFE` / `MEDIUM` / `HIGH` / `BLOCKED` before execution.
  - **Blocked models** (writes refused): `ir.rule`, `ir.model.access`, `ir.module.module`,
    `ir.config_parameter`, `res.users`.
  - **Sensitive models** (writes confirm): `account.move`, `account.payment`,
    `account.bank.statement`, `hr.payslip`, `ir.cron`.
  - **Cascade warnings** for known side effects (`action_confirm`, `action_post`,
    `button_validate`).
  - `confirmed=true` parameter on `execute_method`, `batch_execute`, `execute_workflow`.
  - Audit logging to stderr via `MCP_SAFETY_AUDIT=true`.
- `read_resource` tool — bridge for clients (e.g. Claude Desktop) without resource-template
  support.
- Live `/doc-bearer/` enrichment for `odoo://methods/{model}` (signatures, return types,
  decorators) with static fallback.
- Lightweight `odoo://model/{model}/fields` resource and improved resource discoverability.

## [1.9.0] - 2026-02-02

### Added
- **MCP 2025-11-25 Specification Features**
  - **Background Tasks (SEP-1686)**: `batch_execute` and `execute_workflow` now support async execution with progress tracking via `task=True` and `Progress` dependency
  - **Icons (SEP-973)**: Server and all tools now include Odoo brand icon (#714B67) for visual recognition in MCP clients
  - **Structured Output Schemas**: All tools return typed Pydantic response models instead of plain dicts
  - **User Elicitation**: New `configure_odoo` tool for interactive connection configuration

- **New Tool**: `configure_odoo`
  - Interactive connection setup using MCP elicitation protocol
  - Collects URL, database, authentication method, and username
  - Returns environment variable instructions
  - Graceful fallback when elicitation not supported by client

- **Enhanced Response Models**
  - `ExecuteMethodResponse`: Added `IssueAnalysis`, `execution_time_ms`, `fallback_used` fields
  - `BatchExecuteResponse`: Added `BatchOperationResult` list, `execution_time_ms`
  - `ExecuteWorkflowResponse`: New model with `WorkflowStepResult` list, workflow-specific fields
  - All responses now include execution timing for performance monitoring

- **New Assets**
  - `assets/odoo_icon.svg`: Odoo brand icon in SVG format

### Changed
- **Dependencies**: Updated to `fastmcp[tasks]>=3.0.0b1` for background task support
- **Tools count**: 4 tools (was 3) - added `configure_odoo`
- `batch_execute`: Now async with progress tracking
- `execute_workflow`: Now async with progress tracking

### Technical
- Removed `Context` dependency from task-enabled tools (uses `get_odoo_client()` directly)
- Added `asyncio` import for background task coordination
- Added `time` import for execution timing
- Icon loaded as base64 data URI at module initialization

## [1.8.0] - 2026-01-30

### Added
- **HTTP Transport** with Bearer token authentication
  - New `MCP_TRANSPORT` env var: `stdio` (default) or `streamable-http`
  - New `MCP_API_KEY` env var for Bearer token authentication
  - New `MCP_HOST` and `MCP_PORT` env vars for HTTP server configuration
  - Enables remote MCP server deployments

### Changed
- Added `StaticTokenVerifier` authentication provider for HTTP transport
- Updated documentation with HTTP transport examples

## [1.7.0] - 2026-01-29

### Added
- **Automatic search_read Fallback** with error categorization
  - When `search_read` fails with 500 error, automatically falls back to `search` + `read`
  - Error categorization: timeout, relational_filter, computed_field, access_rights, memory, data_integrity
  - Domain pattern detection: dot notation, complex OR, negation, any operator, hierarchical
  - Problematic field detection for known models (e.g., `stock.move.line`)
  - Runtime issue tracking: Builds knowledge base of model/method problems during operation

- **Model Limitations Resource** (`odoo://model-limitations`)
  - Static limitations from source code analysis
  - Runtime-detected issues with categorization
  - Pattern summary across all models
  - Global recommendations based on detected patterns

- **Known Limitations: stock.move.line**
  - `picking_type_id` with `!=` operator causes NotImplemented error
  - `lots_visible` field is non-stored computed
  - `product_category_name` is 3-level deep related field
  - Documented safe fields and fields to avoid

### Changed
- `execute_method` now returns detailed `issue_analysis` when fallback is used
- Enhanced error messages with suggested solutions

## [1.6.0] - 2026-01-28

### Added
- **AI Module Documentation** (Enterprise) - Complete documentation for Odoo 19 AI module
  - 6 models documented: `ai.agent`, `ai.topic`, `ai.agent.source`, `ai.embedding`, `ai.composer`, `ai.prompt.button`
  - 5 special methods: `get_direct_response`, `open_agent_chat`, `create_from_attachments`, `create_from_binary_files`, `create_from_urls`
  - LLM models reference: OpenAI (gpt-3.5-turbo through gpt-5), Google (gemini-2.5-pro/flash)
  - Response styles: analytical (0.2), balanced (0.5), creative (0.8)
  - Default topics: Natural Language Search, Information Retrieval, Create Leads
  - RAG workflow documentation (source → process → embed → search)
  - AI Tools system (ir.actions.server with use_in_ai=True)

- **16 New ORM Methods** documented in `orm_methods` section
  - Recordset operations: `browse`, `exists`, `ensure_one`
  - Filtering/mapping: `filtered`, `filtered_domain`, `mapped`, `sorted`, `grouped`
  - Environment modifiers: `with_context`, `with_user`, `with_company`, `sudo`
  - Creation: `name_create`
  - Fetching: `search_fetch`, `fetch`
  - Archiving: `action_archive`, `action_unarchive`

- **Enhanced Module Documentation** (validated against Odoo 19 source code)
  - `sale.order`: +7 methods (action_lock, action_unlock, action_quotation_sent, action_preview_sale_order, action_update_taxes, action_update_prices, action_view_invoice)
  - `account.move`: +8 methods (button_set_checked, action_force_register_payment, action_reverse, action_duplicate, action_send_and_print, action_invoice_sent, action_switch_move_type) + move_types reference
  - `crm.lead`: +6 methods (action_set_won_rainbowman, action_set_automated_probability, action_reschedule_meeting, action_show_potential_duplicates, action_restore) + lead vs opportunity docs
  - `stock.picking`: +9 methods (action_detailed_operations, action_split_transfer, action_toggle_is_locked, action_put_in_pack, button_scrap, action_see_move_scrap, action_see_packages, action_see_returns, action_view_reception_report)
  - `purchase.order`: +6 methods (button_approve, button_lock, button_unlock, action_rfq_send, action_acknowledge, action_merge)

- **Relational Commands Documentation** - Enhanced Command class reference with CREATE, UPDATE, DELETE, UNLINK, LINK, CLEAR, SET

### Changed
- **module_knowledge.json** upgraded to v1.4.0
- Added `_validated_against` field for traceability
- Total modules: 13 (was 12)
- Total ORM methods: 30 (was 14)

### Documentation
- Validated against Odoo 19 Enterprise source code
- Validated against official Odoo 19 documentation
- Source paths: `/odoo-19.0+e.20260128/` (Enterprise), `/odoo-19.0.post20260128/` (Community)

## [1.5.0] - 2026-01-28

### Added
- **Official JSON-2 API Specification** from Odoo 19.0 documentation
  - Endpoint format: `/json/2/{model}/{method}`
  - Authentication: Bearer token via `Authorization` header
  - Database: `X-Odoo-Database` header
  - Transaction behavior documented (each call = own SQL transaction)
  - Deprecation notice: XML-RPC/JSON-RPC removed in Odoo 20 (fall 2026)
  - New `/doc` endpoint for built-in API documentation

- **Comprehensive ORM Method Documentation** (`orm_methods` section)
  - `search()` - with `count` parameter for lightweight counting
  - `search_count()` - lightest option for totals
  - `search_read()` - with `load` parameter for Many2one control
  - `read()` - with `load` parameter ('_classic_read' vs null)
  - `create()` - batch creation, @api.model_create_multi, relational commands
  - `write()` - all relational field commands (0-6 tuples)
  - `unlink()` - cascade behavior, ondelete options
  - `name_search()` - autocomplete search for Many2one
  - `default_get()` - get default values for new records
  - `fields_get()` - schema introspection
  - `copy()` - record duplication with overrides
  - `check_access_rights()` - permission checking

- **Field Types Reference** (`field_types` section)
  - Simple types: boolean, char, text, integer, float, date, datetime, binary, html, monetary
  - Selection types: selection, reference
  - Relational types: many2one, one2many, many2many with JSON read/write formats
  - Common field attributes documented

- **Method Decorators Reference** (`method_decorators` section)
  - RPC-accessible: @api.model, @api.model_create_multi, @api.readonly
  - NOT RPC-accessible: @api.private, @api.onchange
  - Validation decorators: @api.constrains, @api.ondelete
  - Computed field decorators: @api.depends, @api.depends_context

- **Model Types Reference** (`model_types` section)
  - models.Model - persistent with DB table
  - models.TransientModel - temporary, auto-cleanup (wizards)
  - models.AbstractModel - no table, for mixins

- **Model Attributes Reference** (`model_attributes` section)
  - _name, _description, _order, _rec_name
  - _inherit, _inherits (inheritance patterns)
  - _parent_name, _parent_store (hierarchies)
  - _sql_constraints, _log_access

- **Enhanced `odoo://methods/{model}` Resource**
  - Now returns 4 categories: read_methods, write_methods, introspection_methods, special_methods
  - Added read_group to read_methods
  - Added copy to write_methods
  - New introspection_methods category

### Changed
- **module_knowledge.json** upgraded to v1.3.0
- Added `load` parameter to arg_mapping.py for read/search_read methods
- Added `lazy` parameter documentation to aggregation section
- Enhanced method descriptions in server.py with parameter details

### Documentation
- Updated from Cybrosys Odoo 19 technical articles and official Odoo documentation
- Sources: odoo.com/documentation/19.0, cybrosys.com/blog (10+ articles reviewed)

## [1.4.1] - 2026-01-27

### Changed
- **Best Practice Enforcement**: Schema introspection is now MANDATORY before queries
  - Updated `execute_method` tool description with "MANDATORY WORKFLOW" section
  - Added clear guidance: "Never guess field names - introspect schema first"
  - Prevents wasted API calls from guessing field names based on "common patterns"

### Documentation
- Updated CLAUDE.md Golden Rule: "Schema First, Query Second"
- Updated Pre-Execution Checklist with schema introspection as step 1
- Added explanation: "Guessing field names based on 'common patterns' wastes API calls"

## [1.4.0] - 2026-01-27

### Changed
- **BREAKING**: Simplified to only 3 tools (was 8)
  - Kept: `execute_method`, `batch_execute`, `execute_workflow`
  - Removed: `get_model_methods`, `find_model`, `search_tools`, `discover_model_actions`, `aggregate_data`
- All discovery functionality moved to resources for better token efficiency

### Added
- **New Resources for Discovery:**
  - `odoo://find-model/{concept}` - Natural language to model name lookup
  - `odoo://tools/{query}` - Search available operations by keyword
  - `odoo://actions/{model}` - Discover all actions for a model
- Updated all prompts to use resources instead of removed tools

### Removed
- `get_model_methods` tool (redundant with `odoo://methods/{model}` resource)
- `find_model` tool (now `odoo://find-model/{concept}` resource)
- `search_tools` tool (now `odoo://tools/{query}` resource)
- `discover_model_actions` tool (now `odoo://actions/{model}` resource)
- `aggregate_data` tool (use `execute_method` with `read_group` + `odoo://aggregation` guide)

### Why this change
Resources are read-only discovery mechanisms that don't count as "tools" in the MCP context.
This reduces cognitive load and keeps the tool interface minimal:
- **Tools** = Actions that modify data or execute operations
- **Resources** = Read-only discovery and documentation

## [1.3.0] - 2026-01-27

### Added
- **Domain Syntax Resource** (`odoo://domain-syntax`)
  - Complete operator reference: comparison, list, text, hierarchical, relational, logic
  - New operators documented: `child_of`, `parent_of`, `=?`, `any`, `not any`, `not =like`, `not =ilike`
  - Dot notation examples for related field traversal
  - Complex domain examples with Polish notation logic
- **Pagination Resource** (`odoo://pagination`)
  - Guide for offset/limit parameters
  - Pattern for getting total count with `search_count`
  - Batch iteration pattern for large datasets
- **Hierarchical Query Resource** (`odoo://hierarchical`)
  - Parent/child tree traversal patterns
  - Common hierarchical models documented (product.category, hr.department, stock.location, etc.)
  - Query patterns: descendants, ancestors, direct children, root records, tree path
- **Aggregation Resource** (`odoo://aggregation`)
  - Complete `read_group` reference with all aggregators
  - Date grouping syntax (`:day`, `:week`, `:month`, `:quarter`, `:year`)
  - Examples for common reporting scenarios
  - v19 deprecation note (use `formatted_read_group` for new code)
- **New MCP Prompts**
  - `domain-builder` - Interactive domain filter construction
  - `hierarchical-query` - Guide for parent/child queries with examples
  - `paginated-search` - Pagination pattern with total count
  - `aggregation-report` - read_group reporting guide

### Changed
- **module_knowledge.json** enhanced to v1.2.0
  - Added `domain_syntax` section with all operators and examples
  - Added `pagination` section with patterns
  - Added `hierarchical_models` section with common models and query patterns
  - Added `aggregation` section with read_group reference and v19 notes

### Documentation
- Updated CLAUDE.md with domain operators quick reference
- Added hierarchical queries section to CLAUDE.md
- Added pagination pattern section to CLAUDE.md

## [1.2.0] - 2026-01-27

### Changed
- **BREAKING**: Upgraded to FastMCP 3.0.0 (from 2.13.0+)
  - Updated all prompts to use `Message` class from `fastmcp.prompts`
  - Prompts now return `list[Message]` instead of `List[Dict[str, str]]`
  - Better compatibility with MCP ecosystem and future updates
- Pinned FastMCP to `>=3.0.0,<4` for stability

### Security
- FastMCP 3.0 addresses security vulnerabilities from 2.x versions
- Improved authentication architecture for HTTP transport deployments

## [1.1.0] - 2026-01-26

### Added
- **Code-First Pattern** (98% token reduction)
  - `search_tools` - Search available operations by keyword on-demand
  - `discover_model_actions` - Discover all actions for a model dynamically
  - `execute_workflow` - Execute multi-step workflows in single calls
  - `TOOL_REGISTRY` - Pre-built operations for sales, accounting, CRM, stock, HR
- **Aggregation Support**
  - `aggregate_data` - Efficient `read_group` for reporting (sum, avg, min, max, count)
  - Date grouping support (:day, :week, :month, :quarter, :year)
- **Natural Language Model Discovery**
  - `find_model` tool - Translate business terms to Odoo models
  - `odoo://concepts` resource - Complete concept-to-model mappings
- **Rich Documentation Resources**
  - `odoo://model/{name}/docs` - Labels, help text, selection options from Odoo metadata
  - `odoo://docs/{model}` - Documentation URLs and GitHub links
  - `odoo://tool-registry` - List all pre-built workflows
- **Business Workflow Prompts**
  - `quote-to-cash` - Complete sales workflow
  - `ar-aging-report` - Accounts receivable aging
  - `inventory-check` - Stock levels analysis
  - `crm-pipeline` - Pipeline analysis
  - `customer-360` - Complete customer view
  - `daily-operations` - Operations dashboard
- **Module Knowledge Enhancements**
  - Added `mail` module with `message_type` documentation
  - Added `discuss` module with channel methods
  - Added `message_types` reference to API patterns
  - Added create examples for mail.message

### Fixed
- `arg_mapping.py`: Changed `create` mapping from `vals` to `vals_list` for v2 API

## [1.0.0] - 2026-01-26

### Added
- Initial release of Odoo MCP Server for Odoo 19+
- **Tools**
  - `execute_method` - Execute any Odoo method on any model
  - `batch_execute` - Execute multiple operations atomically
  - `get_model_methods` - Discover available methods on a model
- **Resources**
  - `odoo://models` - List all models
  - `odoo://model/{name}` - Model info with fields
  - `odoo://model/{name}/schema` - Complete schema
  - `odoo://record/{model}/{id}` - Get specific record
  - `odoo://methods/{model}` - Available methods
  - `odoo://workflows` - Business workflows
  - `odoo://server/info` - Server information
  - `odoo://module-knowledge` - All module-specific knowledge
  - `odoo://module-knowledge/{name}` - Knowledge for specific module
- **Module Knowledge Base**
  - 10 Odoo modules: knowledge, sale, account, crm, stock, purchase, hr_expense, hr_leave, project, documents
  - Special methods documentation for each module
  - Error patterns with contextual suggestions
- **Infrastructure**
  - v2 JSON-2 API only (Bearer token authentication)
  - Argument mapping for positional to named args conversion
  - Smart limits (DEFAULT_LIMIT=100, MAX_LIMIT=1000)
  - Docker support with `Dockerfile` and `docker-compose.yml`
  - `run-docker.sh` wrapper for Claude Desktop

<!-- Only versions with a published git tag are linked. Intermediate releases were
     cut without tags; their entries above remain the record for those versions. -->
[Unreleased]: https://github.com/AlanOgic/odoo-mcp-19/compare/v2.1.0...HEAD
[2.1.0]: https://github.com/AlanOgic/odoo-mcp-19/releases/tag/v2.1.0
[2.0.2]: https://github.com/AlanOgic/odoo-mcp-19/releases/tag/v2.0.2
[2.0.1]: https://github.com/AlanOgic/odoo-mcp-19/releases/tag/v2.0.1
[2.0.0]: https://github.com/AlanOgic/odoo-mcp-19/releases/tag/v2.0.0
[1.19.2]: https://github.com/AlanOgic/odoo-mcp-19/releases/tag/v1.19.2
[1.19.1]: https://github.com/AlanOgic/odoo-mcp-19/releases/tag/v1.19.1
[1.19.0]: https://github.com/AlanOgic/odoo-mcp-19/releases/tag/v1.19.0
[1.18.1]: https://github.com/AlanOgic/odoo-mcp-19/releases/tag/v1.18.1
[1.18.0]: https://github.com/AlanOgic/odoo-mcp-19/releases/tag/v1.18.0
[1.17.0]: https://github.com/AlanOgic/odoo-mcp-19/releases/tag/v1.17.0
[1.16.0]: https://github.com/AlanOgic/odoo-mcp-19/releases/tag/v1.16.0
[1.15.0]: https://github.com/AlanOgic/odoo-mcp-19/releases/tag/v1.15.0
[1.14.0]: https://github.com/AlanOgic/odoo-mcp-19/releases/tag/v1.14.0
[1.11.0]: https://github.com/AlanOgic/odoo-mcp-19/releases/tag/v1.11.0
[1.6.0]: https://github.com/AlanOgic/odoo-mcp-19/releases/tag/v1.6.0
[1.0.0]: https://github.com/AlanOgic/odoo-mcp-19/releases/tag/v1.0.0
