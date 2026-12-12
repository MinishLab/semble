Use `semble search` to find code by describing what it does or naming a symbol, instead of grep. It returns file paths and line numbers; the index is built on first run and cached automatically.

```bash
semble search "authentication flow" ./my-project --max-snippet-lines 10  # signature + first lines only
semble search "save model to disk" ./my-project --top-k 10               # more results
semble search "deployment guide" ./my-project --content docs             # also: config, all
semble find-related src/auth.py 42 ./my-project                          # code similar to a location
semble search "invoice endpoint" ./service-a ../service-b                # several repos together
```

`path` defaults to the current directory, and git URLs work too. If `semble` is not on `$PATH`, use `uvx --from "semble[mcp]" semble` in its place.

### Workflow

1. Start with `semble search`; add `--content docs`, `config` or `all` when searching beyond code.
2. Navigate directly to the returned file and line. Do not re-search or grep for the same content.
3. Optionally run `semble find-related` with a result's file and line, and the same `--content`, to discover related code.
4. If the answer may live in a sibling repo, pass all relevant repo paths to one `semble search` call.
5. Use a literal text search only when you need every occurrence of a literal string across the whole repo (e.g., all callers of a renamed function).
