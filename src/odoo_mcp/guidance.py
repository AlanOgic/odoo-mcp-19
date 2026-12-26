"""Operator-supplied guidance: server ``instructions`` and skills served over MCP.

Both come from outside the package, so a deployment can publish its own workflows
without them ever entering this public repository or its image:

- ``MCP_INSTRUCTIONS_FILE``: a text file sent to every client as the server's
  ``instructions``, the place to say which skill to load before which work.
- ``MCP_SKILLS_DIR``: a directory of Agent Skills (``<name>/SKILL.md``) served through
  the MCP Skills extension (``io.modelcontextprotocol/skills``).

Unset or blank means off. A configured value that cannot be used stops the server: a
server running without its guidance looks healthy while agents skip the workflows.
Both are read once, when ``app.py`` is imported, from the process environment.
"""

import logging
from collections.abc import Mapping
from pathlib import Path

from fastmcp.skills.provider import SkillsDirectoryProvider

logger = logging.getLogger(__name__)

INSTRUCTIONS_FILE_ENV = "MCP_INSTRUCTIONS_FILE"
SKILLS_DIR_ENV = "MCP_SKILLS_DIR"

# Claude Code shows the model this many characters of server instructions by default
# (code.claude.com/docs/en/mcp, "For MCP server authors") and cuts the rest.
CLIENT_INSTRUCTIONS_LIMIT = 4096


def load_instructions(env: Mapping[str, str]) -> str | None:
    """Return the configured server instructions, or None when the feature is off."""
    path = _configured_path(env, INSTRUCTIONS_FILE_ENV)
    if path is None:
        return None
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"{INSTRUCTIONS_FILE_ENV}: cannot read {path}: {exc}") from exc
    if not text:
        raise ValueError(f"{INSTRUCTIONS_FILE_ENV}: {path} is empty")
    if len(text) > CLIENT_INSTRUCTIONS_LIMIT:
        logger.warning(
            "%s is %d characters long: Claude Code shows the first %d by default, put the essential rules first",
            INSTRUCTIONS_FILE_ENV,
            len(text),
            CLIENT_INSTRUCTIONS_LIMIT,
        )
    return text


def load_skill_providers(env: Mapping[str, str]) -> list[SkillsDirectoryProvider]:
    """Return the provider serving the configured skills, or no provider when off.

    FastMCP registers the Skills extension with the provider, so an empty list also
    keeps the capability undeclared.
    """
    root = _configured_path(env, SKILLS_DIR_ENV)
    if root is None:
        return []
    if not root.is_dir():
        raise ValueError(f"{SKILLS_DIR_ENV}: {root} is not a directory")
    if not any(root.rglob("SKILL.md")):
        raise ValueError(f"{SKILLS_DIR_ENV}: no skill (<name>/SKILL.md) found in {root}")
    try:
        return [SkillsDirectoryProvider(root)]
    except (OSError, ValueError) as exc:
        raise ValueError(f"{SKILLS_DIR_ENV}: {exc}") from exc


def _configured_path(env: Mapping[str, str], name: str) -> Path | None:
    value = env.get(name, "").strip()
    return Path(value).expanduser() if value else None
