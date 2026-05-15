#!/bin/bash

set -eu

print_help() {
    echo "Usage: $0 <file/folder>"
    echo
    echo "Options:"
    echo "--fix: attempt to automatically apply fixes"
    echo
    echo "Example: linting/format_toml.sh ."
}

find_taplo() {
    if command -v "taplo" >/dev/null; then
        echo "taplo"
    # Specific to our mdk container
    elif [ -x "/opt/rusthome/.cargo/bin/taplo" ]; then
        echo "/opt/rusthome/.cargo/bin/taplo"
    elif [ -x "$HOME/.cargo/bin/taplo" ]; then
        echo "$HOME/.cargo/bin/taplo"
    else
        echo "Unable to find taplo" >&2
        return 1
    fi
}

if ! taplo_bin="$(find_taplo)"; then
    echo "To install the taplo formatter (required for this script) use \`cargo install --locked taplo-cli\`" >&2
    exit 1
fi

# Find config file relative to this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAPLO_CONFIG="${SCRIPT_DIR}/../.taplo.toml"

fix_files=false
while [ "$#" -gt 0 ]; do
    case "$1" in
    -f|--fix)
        fix_files=true
        shift 1
        break
    ;;
    -h|--help)
        print_help
        exit 0
    ;;
    --)
        shift 1
        break
    ;;
    -*)
        echo "Unknown option $1" >&2
        exit 1
    ;;
    *)
        break
    ;;
    esac
done

if [ "$#" -eq 0 ]; then
    echo "Warning: specifying no files, or folders is a no-op"
fi

format_args=()
if [ "${fix_files}" = "false" ]; then
    format_args+=("--check" "--diff")
fi

taplo_format() {
    if [ "${#format_args[@]}" -eq 0 ]; then
        "${taplo_bin}" format --config "$TAPLO_CONFIG" -- "$1"
    else
        "${taplo_bin}" format --config "$TAPLO_CONFIG" "${format_args[@]}" -- "$1"
    fi
}

while [ "$#" -gt 0 ]; do
    # Ideally, we would also escape globs for arguments here.

    if [ -f "$1" ]; then
        if ! [[ "$1" = *.toml ]]; then
            echo "Error: The default .taplo.toml includes value will ignore non-toml files" >&2
            exit 1
        fi

        taplo_format "$1"
        "${taplo_bin}" lint --config "$TAPLO_CONFIG" -- "$1"
    elif [ -d "$1" ]; then
        taplo_format "$1/**/*.toml"
        "${taplo_bin}" lint --config "$TAPLO_CONFIG" -- "$1/**/*.toml"
    else
        echo "Missing, or special file $1"
        exit 1
    fi
    shift 1
done
