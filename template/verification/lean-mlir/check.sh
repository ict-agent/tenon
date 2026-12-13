#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Reuse a prepared upstream Lake environment. No dependency update or build.
set -euo pipefail

if [[ $# != 1 && $# != 4 ]]; then
  echo "Usage: $0 /path/to/lean-mlir [M N K]" >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
upstream=$(cd -- "$1" && pwd -P)
shift
for dim in "$@"; do
  if [[ ! $dim =~ ^[1-9][0-9]*$ ]]; then
    echo "Tile dimensions must be positive decimal integers" >&2
    exit 2
  fi
done

cd -- "$upstream"
expected=$(<"$here/lean-mlir.rev")
if [[ $(git rev-parse HEAD) != "$expected" ]] ||
    [[ $(<lean-toolchain) != $(<"$here/lean-toolchain") ]]; then
  echo "Expected lean-mlir $expected and $(<"$here/lean-toolchain")" >&2
  exit 2
fi
if [[ ! -f LeanMLIR/.lake/build/lib/lean/LeanMLIR/Framework/Basic.olean ]]; then
  echo "Prepare LeanMLIR.Framework.Basic in the upstream Lake environment first" >&2
  exit 2
fi

if [[ $# == 0 ]]; then
  exec lake env lean "$here/TenonTile.lean"
fi
{
  cat "$here/TenonTile.lean"
  printf '\nexample : TenonTile.Equivalent %s %s %s := TenonTile.dense_rewrite %s %s %s\n' "$@" "$@"
} | lake env lean --stdin
