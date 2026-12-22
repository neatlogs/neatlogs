#!/usr/bin/env bash
# Open the pull request that releases a version. A person approves and merges
# it, and the release workflow publishes only after that merge.
#
# Usage: open-release-pr.sh <branch> <title> <body> <path>...
#
# The version edits must already be in the work tree, and only in <path>s.
# Needs GH_TOKEN and an `origin` remote that may push branches.
set -euo pipefail

branch=$1
title=$2
body=$3
shift 3
prefix="${branch%%/*}/"

# A fork can use any branch name, so its pull requests never count.
own_pull_requests() {
  gh pr list --base main --limit 100 \
    --json number,state,url,headRefName,isCrossRepository "$@" |
    jq -c 'map(select(.isCrossRepository | not))'
}

existing=$(own_pull_requests --state all --head "$branch")
open_url=$(jq -r 'map(select(.state == "OPEN")) | first.url // empty' <<<"$existing")
if [[ -n "$open_url" ]]; then
  # Leave it alone: a push could dismiss an approval, and merging it releases
  # everything on main anyway.
  echo "Release pull request is already open: $open_url"
  exit 0
fi

ended_url=$(jq -r 'first.url // empty' <<<"$existing")
if [[ -n "$ended_url" ]]; then
  echo "::warning::$ended_url is already closed or merged, so no new release pull request was opened. Reopen it to release."
  exit 0
fi

# Never adopt a branch this run did not create: its contents are unknown, and
# the pull request would present them as a routine version bump.
if git ls-remote --exit-code --heads origin "refs/heads/$branch" >/dev/null; then
  echo "::error::Branch $branch exists without a pull request. Check it, delete it, then rerun." >&2
  exit 1
fi

git add -- "$@"
git diff --exit-code
git diff --cached --check
git commit --quiet -m "$title"
git push origin "HEAD:refs/heads/$branch"
url=$(gh pr create --base main --head "$branch" --title "$title" --body "$body") || {
  git push origin --delete "refs/heads/$branch"
  exit 1
}
echo "Opened $url"

# Only one release can be next. Close older ones that were never merged.
own_pull_requests --state open |
  jq -r --arg prefix "$prefix" --arg branch "$branch" \
    '.[] | select((.headRefName | startswith($prefix)) and .headRefName != $branch) | .number' |
  while read -r number; do
    gh pr close "$number" --comment "Replaced by $url" </dev/null
  done
