# XCL Live Testing Queue (`testing-feed`)

Auto-generated every 15 minutes by `.github/workflows/testing-feed.yml`.
Consume directly at:
`https://raw.githubusercontent.com/xcl-dev/xcl/testing-feed/queue.json`

- `items`: open, non-draft, mergeable, CI-green, PR-check-green PRs on `main` still needing testing/merge-checks.
- `ready_to_merge`: gate-passing PRs with 2+ independent `safe to merge` checks on their current head.
- PRs disappear from `items` automatically when merged, closed, conflicted, draft, or ready to merge.
