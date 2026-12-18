#!/usr/bin/env bash
# Sourced before either image starts services or changes the workspace.
fork_url="https://github.com/WillSP96/Fizgig.git"
fork_ref="codex/model-path-warning"
if [[ -e /workspace/Fizgig && ( -z "${FIZGIG_REPO:-}" || -z "${FIZGIG_REF:-}" ) ]] && ! cmp -s "${BASH_SOURCE[0]}" /workspace/Fizgig/docker/fork_source.sh; then
    echo "Unofficial Fizgig: existing workspace. To allow a reset, set FIZGIG_REPO=$fork_url and FIZGIG_REF=$fork_ref." >&2
    exit 1
fi
export FIZGIG_REPO="${FIZGIG_REPO:-$fork_url}"
export FIZGIG_REF="${FIZGIG_REF:-$fork_ref}"
if [[ "$FIZGIG_REPO" != "$fork_url" ]]; then
    echo "Unofficial Fizgig: automatic updates from other repositories can overwrite fork changes." >&2
    echo "Set FIZGIG_REPO=$fork_url and FIZGIG_REF=$fork_ref to run this fork." >&2
    exit 1
fi
echo "Unofficial Fizgig (WillSP96) - $FIZGIG_REF"
