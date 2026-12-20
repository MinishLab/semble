Use semble's MCP tools to find code by describing what it does. If you already know the exact name of a function, class or string, grep for it instead. They return file paths and line numbers; the index is built on the first call and cached for the session.

If the MCP tools are unavailable, use the CLI instead, e.g. `semble search "authentication flow" ./my-project`, or `uvx --from "semble[mcp]" semble` if `semble` is not on `$PATH`.

### Workflow

1. Start with semble's `search` tool; set `content` to `docs`, `config` or `all` when searching beyond code.
2. Navigate directly to the returned file and line. Do not re-search or grep for the same content.
3. Optionally use `find_related` with a result's `file_path` and `line` to discover related code.
4. If the answer may live in a sibling repo, pass all relevant repo paths to one `search` call.
