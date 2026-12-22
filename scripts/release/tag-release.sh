#!/usr/bin/env bash
# Make a release tag point at one exact commit on origin, or fail. An existing
# tag is never moved.
#
# Usage: tag-release.sh <tag> <commit> <message>
#
# Needs an `origin` remote that may push tags, and full history of main at HEAD.
set -euo pipefail

tag=$1
commit=$2
message=$3

fail() {
  echo "::error::$1" >&2
  exit 1
}

# What the tag means on origin now, not what this checkout fetched earlier.
tagged_commit() {
  git ls-remote --tags origin "refs/tags/$tag" "refs/tags/$tag^{}" |
    awk '$2 ~ /\^\{\}$/ { peeled = $1 } $2 !~ /\^\{\}$/ { direct = $1 }
      END { print peeled ? peeled : direct }'
}

[[ "$commit" =~ ^[0-9a-f]{40}$ ]] || fail "Expected a full commit SHA to tag, got '$commit'"
git merge-base --is-ancestor "$commit" HEAD || fail "$commit is not on main, so it cannot be released"

existing=$(tagged_commit)
if [[ -z "$existing" ]]; then
  git tag -a "$tag" -m "$message" "$commit"
  git push origin "refs/tags/$tag"
  existing=$(tagged_commit)
fi
[[ "$existing" == "$commit" ]] || fail "$tag points to ${existing:-nothing}, but $commit was built and tested"
echo "$tag is $commit"
