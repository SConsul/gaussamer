#!/usr/bin/env python3

import argparse
import os
import subprocess
import sys
from pathlib import Path


def find_clang_format():
    """
    Find the clang-format executable on the system.
    """
    # Check if it's in PATH
    try:
        subprocess.run(
            ["clang-format", "--version"],
            capture_output=True,
            check=True,
        )
        return "clang-format"
    except (subprocess.SubprocessError, FileNotFoundError):
        # Check common locations
        common_paths = ["/usr/bin/clang-format", "/usr/local/bin/clang-format"]

        for path in common_paths:
            if os.path.isfile(path) and os.access(path, os.X_OK):
                return path

        print("Unable to find clang-format", file=sys.stderr)
        print("To install clang-format (required for this script):", file=sys.stderr)
        print("  - Ubuntu/Debian: sudo apt install clang-format", file=sys.stderr)
        print("  - macOS: brew install clang-format", file=sys.stderr)
        print("  - Windows: Install via LLVM package", file=sys.stderr)
        return None


def format_proto_file(clang_format_bin, file_path, fix_files):
    """
    Format a single proto file.
    """
    format_args = [clang_format_bin]

    if not fix_files:
        format_args.extend(["-n", "--Werror"])
    else:
        format_args.append("-i")

    format_args.append(str(file_path))

    try:
        result = subprocess.run(format_args, capture_output=True, check=False, text=True)

        output = result.stdout + result.stderr

        if "would be replaced" in output or "error" in output:
            print(output)
            return False
        return True
    except subprocess.SubprocessError as e:
        print(f"Error running clang-format: {e}", file=sys.stderr)
        return False


def main():
    parser = argparse.ArgumentParser(description="Format Protocol Buffer files using clang-format")
    parser.add_argument("paths", nargs="*", help="Files or directories to format")
    parser.add_argument(
        "-f", "--fix", action="store_true", help="Attempt to automatically apply fixes"
    )

    args = parser.parse_args()

    clang_format_bin = find_clang_format()
    if not clang_format_bin:
        sys.exit(1)

    if not args.paths:
        print("Specifying no files or folders is a no-op\n")
        parser.print_help()
        sys.exit(0)

    exit_code = 0

    for path in args.paths:
        path_obj = Path(path)

        if path_obj.is_file():
            if not path.endswith(".proto"):
                print(f"Error: This script only works with .proto files: {path}", file=sys.stderr)
                sys.exit(1)

            print(f"Checking file: {path}")
            if not format_proto_file(clang_format_bin, path_obj, args.fix):
                sys.exit(1)

        elif path_obj.is_dir():
            print(f"Checking directory: {path}")
            for proto_file in path_obj.glob("**/*.proto"):
                if not format_proto_file(clang_format_bin, proto_file, args.fix):
                    exit_code = 1
        else:
            print(f"Missing or special path {path}")
            sys.exit(1)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
