import importlib.metadata
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from semble.installer import run
from semble.installer.agents import (
    _STDIO_SERVER_CONFIG,
    AGENTS,
    CLI_INSTRUCTIONS,
    INSTRUCTIONS,
    SEMBLE_END,
    SEMBLE_PIN,
    SEMBLE_START,
    SKILL_POINTER,
    IntegrationType,
    _vscode_mcp_path,
    _xdg_jsonc_path,
    is_detected,
    semble_pin,
)
from semble.installer.config import (
    _CODEX_MCP_BLOCK,
    _CODEX_MCP_HEADER,
    _json5_parser,
    merge_json_member,
    merge_toml_block,
    remove_json_member,
    remove_marked,
    remove_toml_block,
    replace_or_append_marked,
)
from semble.installer.installer import (
    _INTEGRATIONS,
    _apply_instructions,
    _apply_mcp,
    _apply_skill,
    _apply_subagent,
    _bundled,
    _checkbox,
    _has_mcp,
    _print_plan,
    merge_mcp,
    remove_mcp,
)
from semble.version import __version__

_BLOCK = f"{SEMBLE_START}\n## Semble\nsome instructions\n{SEMBLE_END}\n"
_BLOCK_V2 = f"{SEMBLE_START}\n## Semble\nupdated instructions\n{SEMBLE_END}\n"


@pytest.fixture
def claude_agent(tmp_path):
    """A Claude agent target with MCP/instructions paths rooted in tmp_path."""
    a = next(a for a in AGENTS if a.id == "claude")
    return replace(
        a,
        config_dir=tmp_path / ".claude",
        mcp=replace(a.mcp, path=tmp_path / ".claude.json"),
        instructions_path=tmp_path / ".claude" / "CLAUDE.md",
        subagent_path=tmp_path / ".claude" / "agents" / "semble-search.md",
        skill_path=tmp_path / ".claude" / "skills" / "semble" / "SKILL.md",
    )


@pytest.fixture
def run_setup(monkeypatch, tmp_path, claude_agent):
    """Patches AGENTS with claude+cursor in tmp_path; stubs _checkbox to select all."""
    cursor = next(a for a in AGENTS if a.id == "cursor")
    cursor = replace(
        cursor,
        mcp=replace(cursor.mcp, path=tmp_path / "cursor.json"),
        subagent_path=tmp_path / "cursor_subagent.md",
        skill_path=tmp_path / "cursor_skill" / "SKILL.md",
    )
    monkeypatch.setattr("semble.installer.installer.AGENTS", [claude_agent, cursor])
    monkeypatch.setattr("semble.installer.installer._checkbox", lambda _p, items: [v for _, v, _ in items])
    return monkeypatch


def test_merge_mcp_creates_fresh_file(claude_agent):
    """merge_mcp writes a clean new config file when none exists."""
    assert merge_mcp(claude_agent).action == "created"
    data = json.loads(claude_agent.mcp.path.read_text())
    assert data["mcpServers"]["semble"] == _STDIO_SERVER_CONFIG


def test_merge_mcp_preserves_comments_and_other_entries(claude_agent):
    """merge_mcp adds semble while leaving existing comments and entries byte-intact."""
    claude_agent.mcp.path.write_text('{\n  // my servers\n  "mcpServers": {\n    "other": {"command": "x"}\n  }\n}\n')
    assert merge_mcp(claude_agent).action == "updated"
    text = claude_agent.mcp.path.read_text()
    assert "// my servers" in text  # comment preserved
    assert '"other"' in text  # existing entry preserved
    assert '"semble"' in text  # semble added


def test_merge_mcp_adds_section_when_absent(claude_agent):
    """merge_mcp creates the mcpServers section if missing, keeping other keys and comments."""
    claude_agent.mcp.path.write_text('{\n  // keep me\n  "theme": "dark"\n}\n')
    assert merge_mcp(claude_agent).action == "updated"
    text = claude_agent.mcp.path.read_text()
    assert "// keep me" in text
    assert '"theme"' in text
    assert '"mcpServers"' in text
    assert '"semble"' in text


@pytest.mark.parametrize(
    "initial",
    ['{\n  "mcpServers": {}\n}\n', '{"mcpServers": {}}\n', "{}"],
)
def test_merge_mcp_into_empty_object_produces_valid_json(claude_agent, initial):
    """Inserting into an empty strict-JSON object must not produce a trailing comma."""
    claude_agent.mcp.path.write_text(initial)
    assert merge_mcp(claude_agent).action == "updated"
    json.loads(claude_agent.mcp.path.read_text())  # raises if invalid


@pytest.mark.parametrize(
    "stale",
    ['{"command": "old"}', '{"command": "uvx",}'],  # outdated entry; JSON5-only syntax is rewritten too
)
def test_merge_mcp_replaces_stale_entry(claude_agent, stale):
    """merge_mcp rewrites an existing semble entry that differs from the current one."""
    claude_agent.mcp.path.write_text(f'{{"mcpServers": {{"semble": {stale}}}}}')
    assert merge_mcp(claude_agent).action == "updated"
    assert json.loads(claude_agent.mcp.path.read_text())["mcpServers"]["semble"] == claude_agent.mcp.entry


@pytest.mark.parametrize(("initial", "first"), [('{\n  "mcpServers": {}\n}\n', "updated"), (None, "created")])
def test_merge_mcp_idempotent(claude_agent, initial, first):
    """Running merge twice adds semble once and reports unchanged the second time, also for a fresh file."""
    if initial is not None:
        claude_agent.mcp.path.write_text(initial)
    assert merge_mcp(claude_agent).action == first
    assert merge_mcp(claude_agent).action == "unchanged"
    assert claude_agent.mcp.path.read_text().count('"semble":') == 1  # the member key, once


@pytest.mark.parametrize(
    "content",
    [
        "this is not json {{{{ ",
        '{ "mcpServers": "not-an-object" }',
    ],
)
def test_merge_mcp_errors(claude_agent, content):
    """merge_mcp reports error for an unparseable or structurally invalid config."""
    claude_agent.mcp.path.write_text(content)
    assert merge_mcp(claude_agent).action == "error"


def test_merge_and_remove_json_member_nested_section_key(tmp_path):
    """A dotted section_key (e.g. ZCode's "mcp.servers") creates missing intermediate levels on demand."""
    f = tmp_path / "config.json"

    f.write_text('{\n  "mcp": {\n    "other": true\n  }\n}\n')  # only the outer level exists
    assert merge_json_member(f, "mcp.servers", "semble", _STDIO_SERVER_CONFIG) == "updated"
    data = json.loads(f.read_text())
    assert data["mcp"]["other"] is True
    assert data["mcp"]["servers"]["semble"] == _STDIO_SERVER_CONFIG

    assert remove_json_member(f, "mcp.servers", "semble") == "removed"
    data = json.loads(f.read_text())
    assert "semble" not in data["mcp"]["servers"]
    assert data["mcp"]["other"] is True


@pytest.mark.parametrize(
    ("agent_id", "key"),
    [
        ("zed", "context_servers"),
        ("windsurf", "mcpServers"),
        ("copilot", "mcpServers"),
        ("reasonix", "mcpServers"),
        ("pi", "mcpServers"),
        ("commandcode", "mcpServers"),
        ("antigravity", "mcpServers"),
        ("qwen", "mcpServers"),
        ("cline", "mcpServers"),
        ("kilo", "mcp"),
        ("zcode", "mcp.servers"),  # dotted key: nested two levels deep
    ],
)
def test_merge_mcp_writes_under_agent_key(tmp_path, agent_id, key):
    """merge_mcp writes the semble entry under each agent's own (possibly nested) MCP key."""
    src = next(a for a in AGENTS if a.id == agent_id)
    agent = replace(src, mcp=replace(src.mcp, path=tmp_path / "cfg.json"))
    merge_mcp(agent)
    section = json.loads((tmp_path / "cfg.json").read_text())
    for part in key.split("."):
        section = section[part]
    assert "semble" in section


def test_mcp_skipped_when_grammar_unavailable(claude_agent, monkeypatch):
    """When the JSON5 grammar is unavailable, merge/remove return 'skipped'."""
    claude_agent.mcp.path.write_text('{ "mcpServers": {} }')
    monkeypatch.setattr("semble.installer.config.get_parser", lambda _: 1 / 0)
    _json5_parser.cache_clear()
    assert merge_mcp(claude_agent).action == "skipped"
    assert remove_mcp(claude_agent).action == "skipped"
    _json5_parser.cache_clear()


def test_merge_mcp_reparse_guard(claude_agent, monkeypatch):
    """merge_mcp reports error when the edited JSON5 fails reparse validation."""
    claude_agent.mcp.path.write_text('{\n  "mcpServers": {}\n}\n')
    monkeypatch.setattr("semble.installer.config._reparse_ok", lambda _: False)
    assert merge_mcp(claude_agent).action == "error"


def test_remove_mcp_preserves_comments(claude_agent):
    """remove_mcp deletes only semble, keeping comments and sibling entries intact."""
    claude_agent.mcp.path.write_text(
        "{\n"
        "  // my servers\n"
        '  "mcpServers": {\n'
        '    "semble": {"command": "uvx"},\n'
        '    "other": {"command": "x"}\n'
        "  }\n"
        "}\n"
    )
    assert remove_mcp(claude_agent).action == "removed"
    text = claude_agent.mcp.path.read_text()
    assert "// my servers" in text
    assert '"other"' in text
    assert '"semble"' not in text


@pytest.mark.parametrize(
    "initial",
    [
        '{\n  "mcpServers": {\n    "other": {},\n    "semble": {}\n  }\n}\n',
        '{\n  "mcpServers": {\n    "semble": {}  ,\n    "other": {}\n  }\n}\n',
        '{\n  "mcpServers": {\n    "other": {},  \n    "semble": {}\n  }\n}\n',
    ],
)
def test_remove_mcp_no_trailing_comma(claude_agent, initial):
    """Removing semble must not leave a trailing comma regardless of its position or whitespace."""
    claude_agent.mcp.path.write_text(initial)
    assert remove_mcp(claude_agent).action == "removed"
    json.loads(claude_agent.mcp.path.read_text())  # raises if trailing comma or invalid


def test_remove_mcp_reparse_guard(claude_agent, monkeypatch):
    """remove_mcp reports error when the result fails reparse validation."""
    claude_agent.mcp.path.write_text('{\n  "mcpServers": {\n    "semble": {}\n  }\n}\n')
    monkeypatch.setattr("semble.installer.config._reparse_ok", lambda _: False)
    assert remove_mcp(claude_agent).action == "error"


@pytest.mark.parametrize(
    "setup",
    [None, '{\n  "mcpServers": {"other": {}}\n}\n', '{"other": "stuff"}'],
)
def test_remove_mcp_not_found(claude_agent, setup):
    """remove_mcp reports not-found when the file is missing, has no semble entry, or no mcpServers key."""
    if setup is not None:
        claude_agent.mcp.path.write_text(setup)
    assert remove_mcp(claude_agent).action == "not-found"


def test_codex_toml_merge_and_remove(tmp_path):
    """The Codex TOML helpers add/remove [mcp_servers.semble] while preserving other tables and keys."""
    f = tmp_path / "config.toml"
    codex = next(a for a in AGENTS if a.id == "codex")
    codex = replace(codex, mcp=replace(codex.mcp, path=f))
    f.write_text('model = "gpt-5"\n\n[mcp_servers.other]\ncommand = "x"\n')
    assert not _has_mcp(codex)
    assert merge_toml_block(f) == "updated"
    assert _has_mcp(codex)
    text = f.read_text()
    assert _CODEX_MCP_HEADER in text
    assert 'model = "gpt-5"' in text
    assert "[mcp_servers.other]" in text
    assert merge_toml_block(f) == "unchanged"  # idempotent

    assert remove_toml_block(f) == "removed"
    text = f.read_text()
    assert _CODEX_MCP_HEADER not in text
    assert "[mcp_servers.other]" in text  # only the semble table is removed
    f.write_text(f"# {_CODEX_MCP_HEADER}\n" + text)
    assert not _has_mcp(codex)


def test_codex_toml_merge_replaces_section_with_inline_comment(tmp_path):
    """_merge_toml_block replaces an existing semble table even when the header has a trailing comment."""
    f = tmp_path / "config.toml"
    f.write_text('[mcp_servers.semble] # added manually\ncommand = "old"\n')
    assert merge_toml_block(f) == "updated"
    text = f.read_text()
    assert text.count("[mcp_servers.semble]") == 1


@pytest.mark.parametrize(
    ("setup", "expected"),
    [(None, "not-found"), ("model = 'gpt-5'\n", "not-found")],
)
def test_remove_toml_not_found(tmp_path, setup, expected):
    """_remove_toml_block reports not-found when the file is absent or has no semble header."""
    f = tmp_path / "config.toml"
    if setup is not None:
        f.write_text(setup)
    assert remove_toml_block(f) == expected


def test_remove_toml_deletes_file_when_only_semble(tmp_path):
    """_remove_toml_block unlinks the file when removing semble leaves it empty."""
    f = tmp_path / "config.toml"
    merge_toml_block(f)
    remove_toml_block(f)
    assert not f.exists()


_SUB_AFTER = (
    '[mcp_servers.semble]\ncommand = "uvx"\n\n'
    '[mcp_servers.semble.tools.search]\napproval_mode = "approve"\n\n'
    '[other]\nkey = "val"\n'
)
_SUB_BEFORE = (
    '[mcp_servers.semble.tools.search]\napproval_mode = "approve"\n\n'
    '[mcp_servers.semble]\ncommand = "uvx"\n\n'
    '[other]\nkey = "val"\n'
)


@pytest.mark.parametrize("content", [_SUB_AFTER, _SUB_BEFORE])
def test_remove_toml_strips_sub_tables(tmp_path, content):
    """_remove_toml_block removes sub-tables like [mcp_servers.semble.tools.search], before or after the main header."""
    f = tmp_path / "config.toml"
    f.write_text(content)
    assert remove_toml_block(f) == "removed"
    text = f.read_text()
    assert "[mcp_servers.semble]" not in text
    assert "[mcp_servers.semble.tools.search]" not in text
    assert "[other]" in text


@pytest.mark.parametrize(
    ("platform", "env_vars"),
    [
        ("darwin", {}),
        ("win32", {"APPDATA": "/appdata"}),
        ("linux", {"XDG_CONFIG_HOME": "/xdg"}),
    ],
)
def test_vscode_mcp_path(monkeypatch, platform, env_vars):
    """_vscode_mcp_path returns a Code/User/mcp.json path for each supported OS."""
    monkeypatch.setattr("sys.platform", platform)
    for k, v in env_vars.items():
        monkeypatch.setenv(k, v)
    p = _vscode_mcp_path()
    assert p.name == "mcp.json"
    assert "Code" in str(p)


@pytest.mark.parametrize("app", ["opencode", "kilo"])
def test_xdg_jsonc_path(monkeypatch, tmp_path, app):
    """_xdg_jsonc_path respects XDG_CONFIG_HOME and prefers .jsonc over .json."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert _xdg_jsonc_path(app) == tmp_path / app / f"{app}.jsonc"  # fallback when neither exists

    (tmp_path / app).mkdir()
    json_ = tmp_path / app / f"{app}.json"
    json_.touch()
    assert _xdg_jsonc_path(app) == json_  # json when no jsonc

    jsonc = tmp_path / app / f"{app}.jsonc"
    jsonc.touch()
    assert _xdg_jsonc_path(app) == jsonc  # jsonc preferred


@pytest.mark.parametrize("agent_id", ["codex", "grok"])
def test_apply_mcp(tmp_path, agent_id):
    """_apply_mcp returns None for mcp=None agents and writes a [mcp_servers.semble] table for TOML agents."""
    no_mcp = replace(next(a for a in AGENTS if a.id == "claude"), mcp=None)
    assert _apply_mcp(no_mcp, "install") is None

    agent = next(a for a in AGENTS if a.id == agent_id)
    agent = replace(agent, mcp=replace(agent.mcp, path=tmp_path / "config.toml"))
    assert _apply_mcp(agent, "install").action == "created"
    assert "[mcp_servers.semble]" in (tmp_path / "config.toml").read_text()


def test_apply_instructions_none():
    """_apply_instructions returns None for agents with no instructions_path."""
    cursor = next(a for a in AGENTS if a.id == "cursor")
    assert _apply_instructions(cursor, "install") is None


def test_apply_subagent(tmp_path):
    """_apply_subagent installs/uninstalls the sub-agent file; returns error for missing resource."""
    dest = tmp_path / "agents" / "semble-search.md"
    agent = replace(next(a for a in AGENTS if a.id == "claude"), subagent_path=dest)

    assert _apply_subagent(agent, "install").action == "created"
    assert dest.exists()
    assert _apply_subagent(agent, "install").action == "unchanged"
    for stale in (b"stale", b"\xff\xfe"):  # outdated or not valid UTF-8
        dest.write_bytes(stale)
        assert _apply_subagent(agent, "install").action == "updated"
    assert _apply_subagent(agent, "uninstall").action == "removed"
    assert not dest.exists()
    assert _apply_subagent(agent, "uninstall").action == "not-found"
    assert _apply_subagent(replace(agent, subagent_path=None), "install") is None
    assert _apply_subagent(replace(agent, id="zzz"), "install").action == "error"


def test_apply_skill(claude_agent):
    """_apply_skill installs the pinned SKILL.md plus a pointer, and removes only its own pointer on uninstall."""
    dest, md = claude_agent.skill_path, claude_agent.instructions_path

    assert _apply_skill(claude_agent, "install").action == "created"
    text = dest.read_bytes().decode("utf-8")
    assert text.startswith("---\nname: semble\n") and SEMBLE_PIN in text and '"semble[mcp]"' not in text
    assert md.read_text(encoding="utf-8") == SKILL_POINTER
    assert _apply_skill(claude_agent, "install").action == "unchanged"
    assert _apply_skill(claude_agent, "uninstall").action == "removed"
    assert not dest.parent.exists() and not md.exists()
    assert _apply_skill(claude_agent, "uninstall").action == "not-found"
    assert _apply_skill(replace(claude_agent, skill_path=None), "install") is None

    _apply_instructions(claude_agent, "install")
    _apply_skill(claude_agent, "uninstall")
    assert md.read_text(encoding="utf-8") == CLI_INSTRUCTIONS


def test_run_skill_and_instructions_keeps_full_block(run_setup, claude_agent):
    """Choosing both skill and instructions leaves the full instructions block, not the pointer."""
    both = [IntegrationType.INSTRUCTIONS, IntegrationType.SKILL]
    run("install", agent_ids=["claude"], integration_ids=both, yes=True)
    assert claude_agent.skill_path.exists()
    assert claude_agent.instructions_path.read_text(encoding="utf-8") == CLI_INSTRUCTIONS


def test_run_instructions_follow_installed_mcp(run_setup, claude_agent, capsys):
    """MCP changes refresh semble's instructions block, even if edited, and sub-agent, but not a skill pointer."""
    path = claude_agent.instructions_path
    mcp = [IntegrationType.MCP]
    run("install", agent_ids=["claude"], integration_ids=[IntegrationType.SKILL], yes=True)
    run("install", agent_ids=["claude"], integration_ids=mcp, yes=True)
    assert path.read_text(encoding="utf-8") == SKILL_POINTER

    subagent, cli_subagent, mcp_subagent = (
        claude_agent.subagent_path,
        _bundled("claude.md"),
        _bundled("claude.md", True),
    )
    assert "\ntools: Bash, Read\n" in cli_subagent and "\ntools: mcp__semble__search, " in mcp_subagent
    assert "mcp-tools" not in cli_subagent + mcp_subagent
    types = [IntegrationType.INSTRUCTIONS, IntegrationType.SUBAGENT]
    run("install", agent_ids=["claude"], integration_ids=types, yes=True)
    assert (path.read_text(encoding="utf-8"), subagent.read_text(encoding="utf-8")) == (INSTRUCTIONS, mcp_subagent)
    run("uninstall", agent_ids=["claude"], integration_ids=mcp, yes=True)
    assert (path.read_text(encoding="utf-8"), subagent.read_text(encoding="utf-8")) == (CLI_INSTRUCTIONS, cli_subagent)

    edited = CLI_INSTRUCTIONS.replace(SEMBLE_END, f"Edited guidance\n{SEMBLE_END}")
    path.write_text("My instructions\n\n" + edited, encoding="utf-8")
    run("install", agent_ids=["claude"], integration_ids=mcp, yes=True)
    assert path.read_text(encoding="utf-8") == "My instructions\n\n" + INSTRUCTIONS

    claude_agent.mcp.path.write_text("{broken", encoding="utf-8")
    run("install", agent_ids=["claude"], integration_ids=mcp, yes=True)
    assert path.read_text(encoding="utf-8") == "My instructions\n\n" + INSTRUCTIONS

    malformed = f"{SEMBLE_END}\n\n{INSTRUCTIONS}"
    path.write_text(malformed, encoding="utf-8")
    claude_agent.mcp.path.unlink()
    run("install", agent_ids=["claude"], integration_ids=mcp, yes=True)
    assert path.read_text(encoding="utf-8") == malformed

    subagent.chmod(0o444)
    run("uninstall", agent_ids=["claude"], integration_ids=mcp, yes=True)
    assert "refresh for the MCP change (error)" in capsys.readouterr().out
    subagent.chmod(0o644)

    path.write_text(CLI_INSTRUCTIONS, encoding="utf-8")
    run("uninstall", agent_ids=["claude"], integration_ids=types, yes=True)
    assert not path.exists() and not subagent.exists()


def test_run_shared_instructions_need_mcp_for_every_reader(monkeypatch, tmp_path):
    """Gemini CLI and Antigravity share GEMINI.md: it gets the MCP block only if every set-up reader has the server."""
    shared = tmp_path / "GEMINI.md"
    agents = {
        a.id: replace(
            a,
            binary=None,
            config_dir=tmp_path,
            mcp=replace(a.mcp, path=tmp_path / f"{a.id}.json"),
            instructions_path=shared,
            subagent_path=None,
        )
        for a in AGENTS
        if a.id in ("gemini", "antigravity")
    }
    monkeypatch.setattr("semble.installer.installer.AGENTS", list(agents.values()))
    mcp = [IntegrationType.MCP]
    run("install", agent_ids=["antigravity"], integration_ids=[*mcp, IntegrationType.INSTRUCTIONS], yes=True)
    assert shared.read_text(encoding="utf-8") == INSTRUCTIONS  # Gemini CLI isn't set up
    agents["gemini"].mcp.path.write_text("{}", encoding="utf-8")
    run("install", agent_ids=["antigravity"], integration_ids=mcp, yes=True)
    assert shared.read_text(encoding="utf-8") == CLI_INSTRUCTIONS
    run("install", agent_ids=["gemini"], integration_ids=mcp, yes=True)
    assert shared.read_text(encoding="utf-8") == INSTRUCTIONS


@pytest.mark.parametrize("agent", [a for a in AGENTS if a.subagent_path is not None], ids=lambda a: a.id)
def test_apply_subagent_bundled_file_for_every_agent(tmp_path, agent):
    """Every agent with a sub-agent path ships a bundled file that installs with the pinned uvx spec."""
    dest = tmp_path / agent.subagent_path.name
    assert _apply_subagent(replace(agent, subagent_path=dest), "install").action == "created"
    text = dest.read_text()
    assert "semble-search" in text or "semble_search" in text
    assert '"semble[mcp]"' not in text


def test_apply_subagent_codex_toml(tmp_path):
    """_apply_subagent writes a .toml file for codex (deriving source extension from destination)."""
    dest = tmp_path / "agents" / "semble-search.toml"
    codex = next(a for a in AGENTS if a.id == "codex")
    agent = replace(codex, subagent_path=dest)

    assert _apply_subagent(agent, "install").action == "created"
    assert dest.exists()
    text = dest.read_text()
    assert 'name = "semble_search"' in text
    assert "developer_instructions" in text
    assert _apply_subagent(agent, "uninstall").action == "removed"
    assert not dest.exists()


class _FakeDistribution:
    def __init__(self, direct_url: str | None):
        self._direct_url = direct_url

    def read_text(self, name: str) -> str | None:
        return self._direct_url if name == "direct_url.json" else None


def test_semble_pin_matches_installed_version(monkeypatch):
    """For a normal (non-editable) install, semble_pin() pins the mcp extra to the exact installed version."""
    monkeypatch.setattr("semble.installer.agents.importlib.metadata.distribution", lambda name: _FakeDistribution(None))
    assert semble_pin() == f"semble[mcp]=={__version__}"


def test_semble_pin_uses_local_path_for_editable_install(monkeypatch, tmp_path):
    """An editable/local-directory install pins to the local source path, not the released PyPI version."""
    direct_url = json.dumps({"url": tmp_path.as_uri(), "dir_info": {"editable": True}})
    monkeypatch.setattr(
        "semble.installer.agents.importlib.metadata.distribution", lambda name: _FakeDistribution(direct_url)
    )
    assert semble_pin() == f"{tmp_path}[mcp]"


def test_semble_pin_uses_git_commit_for_non_editable_git_install(monkeypatch):
    """A non-editable `pip install git+URL` pins to the exact commit, since it may not match any PyPI release."""
    direct_url = json.dumps(
        {
            "url": "https://github.com/example/semble.git",
            "vcs_info": {"vcs": "git", "commit_id": "abc123", "requested_revision": "main"},
        }
    )
    monkeypatch.setattr(
        "semble.installer.agents.importlib.metadata.distribution", lambda name: _FakeDistribution(direct_url)
    )
    assert semble_pin() == "git+https://github.com/example/semble.git@abc123#egg=semble[mcp]"


def test_semble_pin_falls_back_when_distribution_lookup_fails(monkeypatch):
    """If the distribution metadata can't be read at all, semble_pin() falls back to the version pin."""

    def _raise(name: str):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr("semble.installer.agents.importlib.metadata.distribution", _raise)
    assert semble_pin() == f"semble[mcp]=={__version__}"


@pytest.mark.parametrize(
    "config",
    [
        _STDIO_SERVER_CONFIG,
        next(a for a in AGENTS if a.id == "opencode").mcp.entry,
        next(a for a in AGENTS if a.id == "windsurf").mcp.entry,
        next(a for a in AGENTS if a.id == "zed").mcp.entry,
    ],
)
def test_mcp_configs_pin_version(config):
    """Every uvx-based MCP server config passes the version-pinned spec, never a bare 'semble[mcp]'."""
    assert SEMBLE_PIN in config.get("args", ()) or SEMBLE_PIN in config.get("command", ())


def test_instructions_pin_version():
    """Both instructions blocks pin their CLI fallback line, not a bare uvx invocation."""
    for text in (INSTRUCTIONS, CLI_INSTRUCTIONS):
        assert f'"{SEMBLE_PIN}"' in text
        assert '"semble[mcp]"' not in text


def test_codex_mcp_block_pins_version():
    """The Codex TOML block embeds the same version pin as the JSON-based agent configs."""
    assert SEMBLE_PIN in _CODEX_MCP_BLOCK


def test_apply_subagent_pins_version(tmp_path):
    """_apply_subagent rewrites the template's fallback uvx line with the version-pinned spec."""
    dest = tmp_path / "agents" / "semble-search.md"
    agent = replace(next(a for a in AGENTS if a.id == "claude"), subagent_path=dest)
    _apply_subagent(agent, "install")
    text = dest.read_text()
    assert f'"{SEMBLE_PIN}"' in text
    assert '"semble[mcp]"' not in text


def test_is_detected(monkeypatch, tmp_path):
    """is_detected returns True when binary is on PATH or config dir exists."""
    agent = next(a for a in AGENTS if a.id == "claude")
    monkeypatch.setattr("semble.installer.agents.shutil.which", lambda _: "/usr/bin/claude")
    assert is_detected(agent)

    agent_no_bin = replace(agent, binary=None, config_dir=tmp_path)
    assert is_detected(agent_no_bin)

    agent_missing = replace(agent, binary=None, config_dir=tmp_path / "nonexistent")
    assert not is_detected(agent_missing)


def test_is_detected_true_when_config_dir_stat_denied(monkeypatch, tmp_path):
    """A config dir blocked by sandboxing (EPERM/EACCES) still counts as detected, not absent."""
    agent = replace(next(a for a in AGENTS if a.id == "claude"), binary=None, config_dir=tmp_path)

    def _denied(self):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(Path, "stat", _denied)
    assert is_detected(agent)


def test_is_detected_false_on_other_os_error(monkeypatch, tmp_path):
    """A non-permission OSError (e.g. ENOTDIR) is treated as absent, not detected."""
    agent = replace(next(a for a in AGENTS if a.id == "claude"), binary=None, config_dir=tmp_path)

    def _not_a_dir(self):
        raise NotADirectoryError(20, "Not a directory")

    monkeypatch.setattr(Path, "stat", _not_a_dir)
    assert not is_detected(agent)


def test_checkbox(monkeypatch):
    """_checkbox wraps questionary.checkbox and returns the selected values."""

    class _Fake:
        def ask(self):
            return ["a"]

    monkeypatch.setattr("semble.installer.installer.questionary.checkbox", lambda *_, **__: _Fake())
    assert _checkbox("Pick:", [("Option A", "a", False)]) == ["a"]


@pytest.mark.parametrize("under_home", [True, False])
def test_print_plan(capsys, claude_agent, monkeypatch, tmp_path, under_home):
    """_print_plan prints each agent, integration, and path (shortened to ~ under home, or 'not supported')."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path if under_home else tmp_path / "elsewhere")
    no_mcp = replace(claude_agent, display_name="No MCP Agent", mcp=None)
    _print_plan([claude_agent, no_mcp], _INTEGRATIONS)
    out = capsys.readouterr().out
    assert "Claude Code" in out
    assert "not supported" in out  # no_mcp has no MCP
    expected = Path("~") / ".claude" / "CLAUDE.md" if under_home else claude_agent.instructions_path
    assert str(expected) in out


def test_run_completes(run_setup, monkeypatch, capsys):
    """run('install') completes a full interactive install and prints Done."""

    class _Yes:
        def ask(self):
            return True

    monkeypatch.setattr("semble.installer.installer.questionary.confirm", lambda *_, **__: _Yes())
    run("install")
    assert "Done!" in capsys.readouterr().out


def test_run_cancels(run_setup, monkeypatch):
    """Run exits when the user declines the confirmation prompt."""

    class _No:
        def ask(self):
            return False

    monkeypatch.setattr("semble.installer.installer.questionary.confirm", lambda *_, **__: _No())
    with pytest.raises(SystemExit):
        run("install")


@pytest.mark.parametrize(
    ("initial", "block", "expected", "present", "absent"),
    [
        (None, _BLOCK, "created", [SEMBLE_START], []),
        ("# Existing\n", _BLOCK, "updated", ["# Existing", SEMBLE_START], []),
        (
            f"# Before\n\n{_BLOCK}\n# After\n",
            _BLOCK_V2,
            "updated",
            ["updated instructions", "# Before", "# After"],
            ["some instructions"],
        ),
        (_BLOCK, _BLOCK, "unchanged", [SEMBLE_START], []),
    ],
)
def test_replace_or_append_marked(tmp_path, initial, block, expected, present, absent):
    """replace_or_append_marked creates, appends, or replaces the marked block and reports the action."""
    f = tmp_path / "CLAUDE.md"
    if initial is not None:
        f.write_text(initial)
    assert replace_or_append_marked(f, block) == expected
    text = f.read_text()
    assert all(s in text for s in present)
    assert all(s not in text for s in absent)


def test_remove_marked_strips_block_and_deletes_empty_file(tmp_path):
    """remove_marked strips the block (keeping surrounding text), and deletes the file if nothing remains."""
    f = tmp_path / "CLAUDE.md"
    f.write_text(f"# Before\n\n{_BLOCK}\n# After\n")
    assert remove_marked(f) == "removed"
    text = f.read_text()
    assert SEMBLE_START not in text
    assert "# Before" in text
    assert "# After" in text

    f.write_text(_BLOCK)
    remove_marked(f)
    assert not f.exists()


@pytest.mark.parametrize("initial", [None, "# No semble section here\n"])
def test_remove_marked_not_found(tmp_path, initial):
    """remove_marked reports not-found for a missing file or one without markers."""
    f = tmp_path / "CLAUDE.md"
    if initial is not None:
        f.write_text(initial)
    assert remove_marked(f) == "not-found"


@pytest.mark.parametrize("command", ["install", "uninstall"])
def test_cli_dispatches_to_installer_run(monkeypatch, command):
    """`semble install` / `semble uninstall` route to installer.run with the command name."""
    import semble.cli as cli

    calls = []
    monkeypatch.setattr("semble.installer.run", lambda mode, **kwargs: calls.append((mode, kwargs)))
    monkeypatch.setattr(sys, "argv", ["semble", command])
    cli.main()
    assert calls == [(command, {"agent_ids": None, "integration_ids": None, "yes": False})]


@pytest.mark.parametrize("command", ["install", "uninstall"])
def test_cli_unattended_flags(monkeypatch, command):
    """--agent/--type/--yes flags run non-interactively without prompting."""
    import semble.cli as cli

    calls = []
    monkeypatch.setattr("semble.installer.run", lambda mode, **kwargs: calls.append((mode, kwargs)))
    monkeypatch.setattr(sys, "argv", ["semble", command, "--agent", "pi", "--type", "subagent", "--yes"])
    cli.main()
    assert calls == [(command, {"agent_ids": ["pi"], "integration_ids": [IntegrationType.SUBAGENT], "yes": True})]
    assert isinstance(calls[0][1]["integration_ids"][0], IntegrationType)

    monkeypatch.setattr(sys, "argv", ["semble", command, "--agent", "pi", "--type", "all"])
    cli.main()
    assert calls[-1][1]["integration_ids"] == list(IntegrationType)


def test_cli_type_without_agent_errors(monkeypatch, capsys):
    """--type without --agent is rejected with a usage error."""
    import semble.cli as cli

    monkeypatch.setattr(sys, "argv", ["semble", "install", "--type", "mcp"])
    with pytest.raises(SystemExit):
        cli.main()
    assert "--type requires --agent" in capsys.readouterr().err


def test_run_unattended_skips_prompts(run_setup, monkeypatch, claude_agent):
    """run() with agent_ids skips the prompts and installs only the default integrations."""
    from semble.installer import run

    def _boom(*_: object, **__: object) -> None:
        raise AssertionError("should not prompt in unattended mode")

    monkeypatch.setattr("semble.installer.installer._checkbox", _boom)
    monkeypatch.setattr("semble.installer.installer.questionary.confirm", _boom)
    run("install", agent_ids=["claude"], yes=True)
    assert claude_agent.instructions_path.exists()
    assert not claude_agent.skill_path.exists()


@pytest.mark.parametrize(
    ("agent_ids", "integration_ids"),
    [([], None), (["nonexistent"], None), (["claude"], [])],
)
def test_run_unattended_empty_selection_exits(run_setup, agent_ids, integration_ids):
    """run() exits with a non-zero code instead of silently no-opping when nothing matches."""
    from semble.installer import run

    with pytest.raises(SystemExit) as exc_info:
        run("install", agent_ids=agent_ids, integration_ids=integration_ids, yes=True)
    assert exc_info.value.code == 1
