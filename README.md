# Leonida Continued GitHub export

Issues, pull requests and comments from `ubiquitarianism/leonida`, exported from the GitHub REST API on 2026-12-02.

Each file in `data/` is gzipped JSON Lines: one API object per line, unchanged.

| File | Contents | Items |
|---|---|---|
| `issues_and_prs.jsonl.gz` | every issue and PR (title, body, labels, state, author) | 680 |
| `pulls.jsonl.gz` | PR details (head and base branch, merge state) | 2,908 |
| `issue_comments.jsonl.gz` | conversation comments on issues and PRs | 17,585 |
| `review_comments.jsonl.gz` | inline code-review comments | 151 |
| `labels.jsonl.gz` | labels | 14 |

Not included: PR approval reviews and images attached to comments (only their links).

`export.py` made these files (`python -I export.py`, needs the `gh` CLI signed in).
