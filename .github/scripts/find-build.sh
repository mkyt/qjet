#!/usr/bin/env bash
# Finds the build of main that a release tag publishes: the newest run of WORKFLOW on main whose commit is the tag's or
# one before it with the same files (those of the workflow's `paths`, which are what goes into the build). Waits for it
# when it still runs (main and the tag pushed together).
#   find-build.sh WORKFLOW TAG      (WORKFLOW: image.yml or windows.yml; needs gh, GITHUB_REPOSITORY and all the history)
# Prints run=ID and sha=COMMIT for GITHUB_OUTPUT, both empty when there is no such build. Fails when its run failed.
set -euo pipefail
workflow=$1 tag=$2 repo=$GITHUB_REPOSITORY
commit=$(git rev-parse "$tag^{commit}")
mapfile -t paths < <(awk '/^    paths:/ {on = 1; next} on && /^      - / {print $2; next} on {exit}' ".github/workflows/$workflow")
[ "${#paths[@]}" -gt 0 ] || { echo "no paths in $workflow" >&2; exit 1; }

# What a run leaves: the package is an artifact, kept for a time; the image stays in the registry under its commit
has_output() {  # RUN COMMIT
  if [ "$workflow" = windows.yml ]; then
    [ "$(gh api "repos/$repo/actions/runs/$1/artifacts" \
         -q '[.artifacts[] | select(.expired | not) | select(.name | test("^qjet-.*-windows-x64$"))] | length')" -gt 0 ]
  else
    docker buildx imagetools inspect "ghcr.io/$repo:sha-${2:0:7}" >/dev/null 2>&1
  fi
}

for try in 1 2 3 4 5 6; do
  runs=$(gh api "repos/$repo/actions/workflows/$workflow/runs?branch=main&per_page=50" \
         -q '.workflow_runs[] | select(.event == "push" or (.event == "workflow_dispatch" and (.display_title | startswith("Publish ") | not))) | "\(.id) \(.head_sha) \(.status) \(.conclusion)"')
  while read -r run sha status conclusion; do
    [ -n "$run" ] || continue
    git merge-base --is-ancestor "$sha" "$commit" 2>/dev/null || continue
    git diff --quiet "$sha" "$commit" -- "${paths[@]}" || continue
    if [ "$status" != completed ]; then
      echo "waiting for run $run of ${sha:0:7}" >&2
      gh run watch "$run" -R "$repo" --interval 20 >/dev/null
      conclusion=$(gh api "repos/$repo/actions/runs/$run" -q .conclusion)
    fi
    if [ "$conclusion" != success ]; then
      echo "::error::the build of ${sha:0:7} on main did not succeed ($conclusion): run it again, then this one: https://github.com/$repo/actions/runs/$run" >&2
      exit 1
    fi
    has_output "$run" "$sha" || continue
    echo "::notice::$tag publishes the build of ${sha:0:7}: https://github.com/$repo/actions/runs/$run" >&2
    echo "run=$run"
    echo "sha=$sha"
    exit 0
  done <<< "$runs"
  # (the run of a push made together with the tag's may not be listed yet)
  [ "$try" = 6 ] || sleep "${FIND_BUILD_WAIT:-10}"
done
echo "::notice::main has no build of $tag's files" >&2
echo "run="
echo "sha="
