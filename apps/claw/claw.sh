#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$script_dir/g1" ]]; then
    root_dir="$script_dir"
else
    root_dir="$(cd -- "$script_dir/../.." && pwd)"
fi
exec bash "$root_dir/g1" claw "$@"
