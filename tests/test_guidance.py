"""Operator-supplied guidance: server ``instructions`` and skills served over MCP.

Both are off by default and come from outside the package (MCP_INSTRUCTIONS_FILE,
MCP_SKILLS_DIR), so this public server never carries a deployment's workflows.
"""

import asyncio
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastmcp import Client

import odoo_mcp.server  # noqa: F401  registers the whole surface
from odoo_mcp.app import mcp
from odoo_mcp.guidance import INSTRUCTIONS_FILE_ENV, SKILLS_DIR_ENV, load_instructions, load_skill_providers

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_BODY = "---\nname: {name}\ndescription: Use for {name} work.\n---\n# {name}\n"

# Runs in a fresh process: app.py reads both variables when it is first imported.
PROBE = """
import asyncio, json, sys
from unittest.mock import MagicMock
from fastmcp import Client
from fastmcp.skills.client import SkillsClientExtension
import odoo_mcp.app as app
import odoo_mcp.server
app.get_env_client = lambda: MagicMock()

async def main(era):
    if era == "legacy":
        client = Client(app.mcp, mode="legacy")
    else:
        client = Client(app.mcp, extensions=[SkillsClientExtension()])
    async with client:
        out = {"instructions": client.instructions, "tools": len(await client.list_tools())}
        if era == "modern":
            out["skills"] = [s.uri for s in await client.list_skills()]
            out["body"] = (await client.read_resource("skill://demo/SKILL.md"))[0].text
        return out

print(json.dumps(asyncio.run(main(sys.argv[1])), default=str))
"""


def _write_skill(root: Path, name: str, folder: str | None = None) -> None:
    target = root / (folder or name)
    target.mkdir(parents=True)
    (target / "SKILL.md").write_text(SKILL_BODY.format(name=name), encoding="utf-8")


class TestInstructions:
    @pytest.mark.parametrize("env", [{}, {INSTRUCTIONS_FILE_ENV: ""}, {INSTRUCTIONS_FILE_ENV: "  "}])
    def test_off_when_unset_or_blank(self, env):
        assert load_instructions(env) is None

    def test_returns_the_file_content_stripped(self, tmp_path):
        path = tmp_path / "instructions.md"
        path.write_text("\nLoad the quote skill first. é\n\n", encoding="utf-8")
        assert load_instructions({INSTRUCTIONS_FILE_ENV: str(path)}) == "Load the quote skill first. é"

    def test_missing_file_stops_startup_naming_the_variable(self, tmp_path):
        with pytest.raises(ValueError, match=INSTRUCTIONS_FILE_ENV):
            load_instructions({INSTRUCTIONS_FILE_ENV: str(tmp_path / "absent.md")})

    def test_empty_file_stops_startup(self, tmp_path):
        path = tmp_path / "instructions.md"
        path.write_text(" \n", encoding="utf-8")
        with pytest.raises(ValueError, match="empty"):
            load_instructions({INSTRUCTIONS_FILE_ENV: str(path)})

    def test_non_utf8_file_stops_startup_naming_the_variable(self, tmp_path):
        path = tmp_path / "instructions.md"
        path.write_bytes(b"\xff\xfe\x00")
        with pytest.raises(ValueError, match=INSTRUCTIONS_FILE_ENV):
            load_instructions({INSTRUCTIONS_FILE_ENV: str(path)})

    @pytest.mark.parametrize("length, warns", [(4096, False), (4097, True)])
    def test_warns_past_what_claude_code_shows(self, tmp_path, caplog, length, warns):
        path = tmp_path / "instructions.md"
        path.write_text("x" * length, encoding="utf-8")
        with caplog.at_level(logging.WARNING, logger="odoo_mcp"):
            assert len(load_instructions({INSTRUCTIONS_FILE_ENV: str(path)})) == length
        assert ("4096" in caplog.text) is warns


class TestSkills:
    @pytest.mark.parametrize("env", [{}, {SKILLS_DIR_ENV: ""}, {SKILLS_DIR_ENV: "  "}])
    def test_off_when_unset_or_blank(self, env):
        assert load_skill_providers(env) == []

    def test_missing_directory_stops_startup(self, tmp_path):
        with pytest.raises(ValueError, match=SKILLS_DIR_ENV):
            load_skill_providers({SKILLS_DIR_ENV: str(tmp_path / "absent")})

    def test_directory_without_skill_stops_startup(self, tmp_path):
        with pytest.raises(ValueError, match="no skill"):
            load_skill_providers({SKILLS_DIR_ENV: str(tmp_path)})

    def test_invalid_skill_stops_startup_naming_the_variable(self, tmp_path):
        _write_skill(tmp_path, "demo", folder="other-name")
        with pytest.raises(ValueError, match=SKILLS_DIR_ENV):
            load_skill_providers({SKILLS_DIR_ENV: str(tmp_path)})

    def test_every_skill_of_the_directory_is_served(self, tmp_path):
        _write_skill(tmp_path, "demo")
        _write_skill(tmp_path, "second")
        (provider,) = load_skill_providers({SKILLS_DIR_ENV: str(tmp_path)})
        assert set(asyncio.run(provider.load_skills())) == {"demo", "second"}


def _probe(era: str, tmp_path: Path) -> dict:
    instructions = tmp_path / "instructions.md"
    instructions.write_text("Load the demo skill first.", encoding="utf-8")
    skills = tmp_path / "skills"
    _write_skill(skills, "demo")
    env = {**os.environ, INSTRUCTIONS_FILE_ENV: str(instructions), SKILLS_DIR_ENV: str(skills)}
    run = subprocess.run(
        [sys.executable, "-c", PROBE, era], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=60
    )
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_configured_server_publishes_both_to_a_modern_client(tmp_path):
    out = _probe("modern", tmp_path)
    assert out["instructions"] == "Load the demo skill first."
    assert out["skills"] == ["skill://demo/SKILL.md"]
    assert out["body"] == SKILL_BODY.format(name="demo")
    assert out["tools"] == 3


def test_legacy_client_still_gets_instructions_and_tools(tmp_path):
    out = _probe("legacy", tmp_path)
    assert out["instructions"] == "Load the demo skill first."
    assert out["tools"] == 3


def test_default_server_publishes_neither(monkeypatch):
    monkeypatch.setattr("odoo_mcp.app.get_env_client", lambda: None)

    async def body():
        async with Client(mcp) as client:
            uris = [str(r.uri) for r in await client.list_resources()]
            return client.instructions, uris, client.server_capabilities.extensions or {}

    instructions, uris, extensions = asyncio.run(body())
    assert not instructions
    assert not [u for u in uris if u.startswith("skill://")]
    assert "io.modelcontextprotocol/skills" not in extensions


def test_compose_overlay_mounts_the_guidance_read_only():
    overlay = (REPO_ROOT / "docker-compose.guidance.yml").read_text(encoding="utf-8")
    assert ":/guidance:ro" in overlay
    assert INSTRUCTIONS_FILE_ENV in overlay and SKILLS_DIR_ENV in overlay
