Use semble's MCP tools to find code by describing what it does or naming a symbol, instead of grep. They return file paths and line numbers; the index is built on the first call and cached for the session.

- `search`: pass a natural-language or code `query` and the repository path or git URL as `repo` (a list searches several repos together). Results show the signature and first lines; set `max_snippet_lines` to `null` for the full chunk, or raise `top_k` for more results. Set `content` to `docs`, `config` or `all` to search beyond code.
- `find_related`: pass `file_path` and `line` from a search result, plus the same `repo` and `content`, to find similar code.

If the MCP tools are unavailable, use the CLI instead, e.g. `semble search "authentication flow" ./my-project`, or `uvx --from "semble[mcp]" semble` if `semble` is not on `$PATH`.

### Workflow

1. Start with semble's `search` tool; set `content` when searching beyond code.
2. Navigate directly to the returned file and line. Do not re-search or grep for the same content.
3. Optionally use `find_related` with a result's `file_path` and `line` to discover related code.
4. If the answer may live in a sibling repo, pass all relevant repo paths to one `search` call.
5. Use a literal text search only when you need every occurrence of a literal string across the whole repo (e.g., all callers of a renamed function).
