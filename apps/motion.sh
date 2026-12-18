#!/usr/bin/env bash
set -euo pipefail
root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
application="${1:?Specify claw or jump}"; shift
case "$application" in claw|jump) ;; *) exit 2 ;; esac
if [[ -f "$root_dir/CMakeLists.txt" ]]; then
    controller="$root_dir/build/g1_$application"
else
    controller="$root_dir/bin/g1_$application"
fi
usage() {
    echo "Usage: ./g1 $application check|sim|help [options]"
    echo "       ./g1 $application read-only ROBOT_INTERFACE"
    if [[ "$application" == jump ]]; then
        echo '       ./g1 jump real ROBOT_INTERFACE'
        echo '       ./g1 jump read-only ROBOT_INTERFACE --observe-j   Joint and IMU diagnostics only'
        echo 'C2 jump: Start/9 -> X/P reset -> wait -> A/R policy hold -> keyboard J to jump once. Space/Select exits.'
    else
        echo 'Start/9: enable simulation output; X/P: reset; A/R: run reference from beginning; B/Space: exit.'
    fi
    echo 'check supports --check-steps N, --state-input FILE and --trace JSONL.'
}
(($#)) || { usage; exit 0; }
mode="$1"; shift
if [[ "$mode" == help || "$mode" == --help ]]; then
    usage
    if [[ -x "$controller" ]]; then "$controller" --help; fi
    exit 0
fi
[[ -x "$controller" ]] || { echo "Missing executable: $controller" >&2; exit 1; }
export LD_LIBRARY_PATH="$root_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
common=(--config "$root_dir/apps/$application/config/g1_$application.json")
case "$mode" in
    check) exec "$controller" "${common[@]}" --check-policy "$@" ;;
    sim) exec "$controller" "${common[@]}" --sim --domain 1 --interface lo "$@" ;;
    read-only|real)
        (($#)) || { usage >&2; exit 2; }
        interface="$1"; shift
        if [[ "$mode" == read-only ]]; then
            exec "$controller" "${common[@]}" --hardware-read-only --domain 0 --interface "$interface" "$@"
        fi
        exec "$controller" "${common[@]}" --hardware --domain 0 --interface "$interface" "$@"
        ;;
    *) usage >&2; exit 2 ;;
esac
