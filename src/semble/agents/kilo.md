---
name: semble-search
description: Code search agent for exploring any codebase. Use for finding code by intent, locating implementations, understanding how something works, or discovering related code. Prefer over Bash/Read for any semantic or exploratory question.
mode: subagent
permission:
  bash: allow
  read: allow
  glob: deny
  grep: deny
---

{body}
