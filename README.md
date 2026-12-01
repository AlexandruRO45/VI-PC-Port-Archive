# VIctory-NVIDIA GitHub export

Issues, pull requests and comments from `trustno1-coder/VIctory-NVIDIA`, exported from the GitHub REST API on 2026-12-01.

Each file in `data/` is gzipped JSON Lines: one API object per line, unchanged.

| File | Contents | Items |
|---|---|---|
| `issues_and_prs.jsonl.gz` | every issue and PR (title, body, labels, state, author) | 2,290 |
| `pulls.jsonl.gz` | PR details (head and base branch, merge state) | 2,113 |
| `issue_comments.jsonl.gz` | conversation comments on issues and PRs | 10,179 |
| `review_comments.jsonl.gz` | inline code-review comments | 68 |
| `labels.jsonl.gz` | labels | 50 |

Not included: PR approval reviews and images attached to comments (only their links).

`export.py` made these files (`python -I export.py`, needs the `gh` CLI signed in).
