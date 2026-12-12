from __future__ import annotations

import sys
from contextlib import suppress
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Callable, NoReturn, Sequence, TypeVar

import questionary

from semble.installer.agents import (
    AGENTS,
    CLI_INSTRUCTIONS,
    INSTRUCTIONS,
    SEMBLE_PIN,
    SEMBLE_START,
    SKILL_POINTER,
    AgentTarget,
    IntegrationType,
    Mode,
    WriteResult,
    is_detected,
)
from semble.installer.config import (
    has_json_member,
    has_toml_block,
    merge_json_member,
    merge_toml_block,
    remove_json_member,
    remove_marked,
    remove_toml_block,
    replace_or_append_marked,
)

_T = TypeVar("_T")

_GREEN = "\033[32m"
_DIM = "\033[2m"
_RESET = "\033[0m"
_BOLD = "\033[1m"
_ACTION_DETAIL: dict[str, str] = {
    "skipped": "JSON5 grammar unavailable — add manually (see README)",
    "error": "could not parse or edit config",
}


@dataclass(frozen=True)
class _Integration:
    """Descriptor for one installer integration (MCP server, instructions, sub-agent, skill)."""

    id: IntegrationType
    label: str
    desc: str
    apply: Callable[[AgentTarget, Mode], WriteResult | None]
    plan_path: Callable[[AgentTarget], Path | None]
    default: bool = True  # selected when the user doesn't choose integrations


def merge_mcp(agent: AgentTarget) -> WriteResult:
    """Add the semble MCP entry to the agent's config."""
    assert agent.mcp is not None
    path = agent.mcp.path
    return WriteResult(path, merge_json_member(path, agent.mcp.key, "semble", agent.mcp.entry))


def remove_mcp(agent: AgentTarget) -> WriteResult:
    """Remove the semble MCP entry from the agent's config."""
    assert agent.mcp is not None
    path = agent.mcp.path
    return WriteResult(path, remove_json_member(path, agent.mcp.key, "semble"))


def _apply_mcp(agent: AgentTarget, mode: Mode) -> WriteResult | None:
    """Apply or remove the MCP server integration for one agent."""
    if agent.mcp is None:
        return None
    path = agent.mcp.path
    if agent.mcp.format == "toml":
        return WriteResult(path, merge_toml_block(path) if mode == "install" else remove_toml_block(path))
    return merge_mcp(agent) if mode == "install" else remove_mcp(agent)


def has_mcp(agent: AgentTarget) -> bool:
    """Return True if the agent's config has the semble MCP server."""
    if agent.mcp is not None and agent.mcp.format == "toml":
        return has_toml_block(agent.mcp.path)
    return agent.mcp is not None and has_json_member(agent.mcp.path, agent.mcp.key, "semble")


def _apply_instructions(agent: AgentTarget, mode: Mode) -> WriteResult | None:
    """Apply or remove the instructions block integration for one agent; without MCP the block covers the CLI only."""
    path = agent.instructions_path
    if path is None:
        return None
    if mode == "uninstall":
        return WriteResult(path, remove_marked(path))
    return WriteResult(path, replace_or_append_marked(path, INSTRUCTIONS if has_mcp(agent) else CLI_INSTRUCTIONS))


def _sync_file(dest: Path, mode: Mode, render: Callable[[], str]) -> WriteResult:
    """Write the rendered file to dest on install, or delete it on uninstall."""
    if mode == "uninstall":
        if not dest.exists():
            return WriteResult(dest, "not-found")
        dest.unlink()
        return WriteResult(dest, "removed")
    existed = dest.exists()
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Bytes on both sides: no newline translation on Windows, and an undecodable file is just stale.
        content = render().encode("utf-8")
        if existed and dest.read_bytes() == content:
            return WriteResult(dest, "unchanged")
        dest.write_bytes(content)
    except Exception:
        return WriteResult(dest, "error")
    return WriteResult(dest, "updated" if existed else "created")


def _bundled(name: str, mcp: bool = False) -> str:
    """Render a bundled agent file: its own header plus the shared CLI body, or the MCP body if its header allows it.

    A header's `mcp-tools:` line replaces its `tools:` line when rendering for MCP, and is dropped otherwise.
    A TOML header marks where the body goes with `{body}`, so it stays valid TOML.
    The uvx fallback is pinned to the installed semble version.
    """
    agents = files("semble").joinpath("agents")
    header_lines = agents.joinpath(name).read_text(encoding="utf-8").splitlines(keepends=True)
    mcp = mcp and any(line.startswith("mcp-tools:") for line in header_lines)
    header = "".join(
        line.removeprefix("mcp-") for line in header_lines if not line.startswith("mcp-tools:" if not mcp else "tools:")
    )
    body = agents.joinpath("_body_mcp.md" if mcp else "_body_cli.md").read_text(encoding="utf-8")
    text = header.replace("{body}", body) if name.endswith(".toml") else header + "\n" + body
    return text.replace('"semble[mcp]"', f'"{SEMBLE_PIN}"')


def _apply_subagent(agent: AgentTarget, mode: Mode) -> WriteResult | None:
    """Apply or remove the global sub-agent file for one agent."""
    dest = agent.subagent_path
    if dest is None:
        return None
    return _sync_file(dest, mode, lambda: _bundled(f"{agent.id}{dest.suffix}", mcp=has_mcp(agent)))


def _is_installed(integration: IntegrationType, agent: AgentTarget) -> bool:
    """Return True if the agent already has semble's instructions block or sub-agent file, whose text depends on MCP."""
    if integration is IntegrationType.SUBAGENT:
        return agent.subagent_path is not None and agent.subagent_path.exists()
    path = agent.instructions_path
    if integration is not IntegrationType.INSTRUCTIONS or path is None or not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    return SEMBLE_START in text and SKILL_POINTER not in text


def _apply_skill(agent: AgentTarget, mode: Mode) -> WriteResult | None:
    """Apply or remove the global semble skill for one agent."""
    dest = agent.skill_path
    if dest is None:
        return None
    result = _sync_file(dest, mode, lambda: _bundled("skill.md"))
    if result.action == "removed":
        with suppress(OSError):  # leave the skill directory if anything else is in it
            dest.parent.rmdir()
    # Agents rarely load a skill unprompted, so point to it from the instructions file.
    pointer = agent.instructions_path
    if pointer is not None and mode == "install":
        replace_or_append_marked(pointer, SKILL_POINTER)
    elif pointer is not None and pointer.exists() and SKILL_POINTER in pointer.read_text(encoding="utf-8"):
        remove_marked(pointer)  # leave a full instructions block alone
    return result


_INTEGRATIONS: list[_Integration] = [
    _Integration(
        IntegrationType.MCP,
        "MCP server",
        "lets the agent call semble directly as a tool",
        _apply_mcp,
        lambda a: a.mcp.path if a.mcp else None,
    ),
    _Integration(
        IntegrationType.SKILL,
        "Skill",
        "installs a semble skill, with a one-line pointer in AGENTS.md / CLAUDE.md",
        _apply_skill,
        lambda a: a.skill_path,
        default=False,  # alternative to the instructions block; listed first so a chosen full block wins
    ),
    _Integration(
        IntegrationType.INSTRUCTIONS,
        "Instructions",
        "adds CLI usage guidance to AGENTS.md / CLAUDE.md",
        _apply_instructions,
        lambda a: a.instructions_path,
    ),
    _Integration(
        IntegrationType.SUBAGENT,
        "Sub-agent",
        "installs a dedicated semble-search sub-agent",
        _apply_subagent,
        lambda a: a.subagent_path,
    ),
]


def _tick(ok: bool) -> str:
    """Return a green ✓ or dim – for use in apply output."""
    return f"{_GREEN}✓{_RESET}" if ok else f"{_DIM}–{_RESET}"


def _exit(message: str, code: int = 0) -> NoReturn:
    """Print message and exit with the given code (0 by default, for user-cancelled runs)."""
    print(message)
    sys.exit(code)


def _checkbox(prompt: str, items: Sequence[tuple[str, _T, bool]]) -> list[_T] | None:
    """Show an interactive multi-select checkbox; return selected values or None if cancelled."""
    # prompt_toolkit defaults "selected" to reverse-video (a filled block); override it
    # so checked rows show a clean green ● and the cursor row is just bold.
    style = questionary.Style(
        [
            ("pointer", "bold"),
            ("highlighted", "noreverse bold"),
            ("selected", "noreverse fg:ansigreen"),
        ]
    )
    choices = [questionary.Choice(title=label, value=value, checked=checked) for label, value, checked in items]
    instruction = "(↑↓ move · space select · a all · enter confirm)"
    return questionary.checkbox(prompt, choices=choices, style=style, instruction=instruction).ask()


def _display_path(path: Path) -> str:
    """Return path with the home directory shortened to ~, keeping installer output readable."""
    home = Path.home()
    return str(Path("~") / path.relative_to(home)) if path.is_relative_to(home) else str(path)


def _print_plan(agents: list[AgentTarget], integrations: list[_Integration]) -> None:
    """Print what will be written or removed for each selected agent and integration."""
    print(f"\n  {_BOLD}Plan:{_RESET}\n")
    for agent in agents:
        print(f"  {_BOLD}{agent.display_name}{_RESET}")
        for integ in integrations:
            path = integ.plan_path(agent)
            shown = _display_path(path) if path is not None else "(not supported)"
            print(f"    {integ.label:<13} {_tick(path is not None)}  {shown}")
    print()


def _apply(mode: Mode, agents: list[AgentTarget], integrations: list[_Integration]) -> None:
    """Execute install or uninstall for all chosen agents and integrations, printing results."""
    print()
    for agent in agents:
        print(f"  {_BOLD}{agent.display_name}{_RESET}")
        for integ in integrations:
            result = integ.apply(agent, mode)
            if result is None:
                print(f"    {_DIM}– {integ.id.value}: not supported{_RESET}")
                continue
            ok = result.action in ("created", "updated", "removed", "unchanged")
            detail = _ACTION_DETAIL.get(result.action, "")
            suffix = f" — {detail}" if detail else ""
            print(f"    {_tick(ok)} {integ.id.value} ({result.action}){suffix} → {_display_path(result.path)}")
        # Files installed in an earlier run follow the MCP setup this run may have changed.
        for integ in _INTEGRATIONS:
            if integ not in integrations and _is_installed(integ.id, agent):
                result = integ.apply(agent, "install")
                if result is not None and result.action == "updated":
                    print(f"    {_tick(True)} {integ.id.value} (refreshed) → {_display_path(result.path)}")
        print()


def run(
    mode: Mode,
    agent_ids: list[str] | None = None,
    integration_ids: list[IntegrationType] | None = None,
    yes: bool = False,
) -> None:
    """Install or uninstall semble across coding agents.

    Prompts interactively unless `agent_ids` is given, in which case it runs unattended
    against those agents (and `integration_ids`, or the default integrations if omitted).
    """
    install = mode == "install"
    print(f"\n  {_BOLD}{'Semble Installer' if install else 'Semble Uninstaller'}{_RESET}\n")

    if agent_ids is not None:
        chosen_agents = [a for a in AGENTS if a.id in agent_ids] or _exit("No matching agents. Exiting.", code=1)
        chosen_integrations = (
            [i for i in _INTEGRATIONS if i.id in integration_ids]
            if integration_ids is not None
            else [i for i in _INTEGRATIONS if i.default]
        ) or _exit("No matching integrations. Exiting.", code=1)
    else:
        agent_items = [
            (f"{a.display_name}{'  (detected)' if (detected := is_detected(a)) else ''}", a, detected and install)
            for a in sorted(AGENTS, key=lambda a: not is_detected(a))
        ]
        chosen_agents = _checkbox(
            f"Select agents to {'configure' if install else 'remove configuration from'}:", agent_items
        ) or _exit("Nothing selected. Exiting.")

        max_label = max(len(i.label) for i in _INTEGRATIONS)
        integ_items = [(f"{i.label:<{max_label}}  —  {i.desc}", i, i.default) for i in _INTEGRATIONS]
        chosen_integrations = _checkbox(
            f"Select integrations to {'enable' if install else 'remove'}:", integ_items
        ) or _exit("Nothing selected. Exiting.")

    _print_plan(chosen_agents, chosen_integrations)

    if not yes:
        question = "Proceed?" if install else "Remove semble configuration?"
        if not questionary.confirm(question, default=install).ask():
            _exit("Cancelled.")

    _apply(mode, chosen_agents, chosen_integrations)
    footer = " Restart your agents to pick up the changes." if install else ""
    print(f"  {_GREEN}Done!{_RESET}{footer}\n")
