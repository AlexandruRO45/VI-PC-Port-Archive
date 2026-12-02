# Sync local main with readmet3xt-lab/foxhound and rebase the active dev branch onto upstream/main.
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
Push-Location $repo
try {
    $dirty = git status --porcelain
    if ($dirty) {
        throw "Working tree is not clean. Commit or stash your changes before rebasing:`n$($dirty -join "`n")"
    }
    $branch = (git branch --show-current).Trim()
    if (-not $branch) { throw "Detached HEAD; checkout your branch first." }

    git fetch upstream
    $incoming = git log --oneline "HEAD..upstream/main"
    if (-not $incoming) {
        Write-Output "Already up to date with upstream/main ($(git rev-parse --short upstream/main))."
        exit 0
    }
    Write-Output "Incoming commits on upstream/main:"
    $incoming | ForEach-Object { Write-Output "  $_" }

    if ($branch -ne 'main') {
        git branch -f main upstream/main
        git rebase upstream/main
    } else {
        git merge --ff-only upstream/main
    }
    Write-Output "Synced '$branch' onto upstream/main ($(git rev-parse --short HEAD))."
} finally {
    Pop-Location
}
