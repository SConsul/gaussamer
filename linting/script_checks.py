#!/usr/bin/env python3

import os
import select
import subprocess
import sys
import tempfile
import typing
from dataclasses import dataclass

import click

MAX_ACTIVE_JOBS = 64


@dataclass
class Job:
    command_array: list[str]
    file_path: str
    popen_handle: subprocess.Popen | None
    stdout_tmp_file: typing.Any


def create_job(command_array, file_path):
    job = Job(command_array, file_path, None, None)
    return job


def print_help():
    print(
        "script_checks.py <file_type> <directory> <failing_scripts_whitelist> <skip_scripts_list>"
    )
    print("  file_type may be only sh [py deprecated]")


def normalize_path(path):
    path = os.path.normpath(path)
    if path.startswith("//"):
        return path[1:]
    elif path.startswith(("/", "../", "./")) or path == "." or path == "..":
        return path
    else:
        return "./" + path


# The paths must have been normalized before calling this
def is_script_skipped(file_path, skip_script_paths):
    if file_path in skip_script_paths:
        return True
    for skip_script_path in skip_script_paths:
        if file_path.startswith(skip_script_path + "/"):
            return True
    return False


def log_checks(tool: str, file_path: str, error_text: str):
    print(
        f"Checks using {tool} failed on {file_path}, output follows\n"
        "======== START ========\n"
        f"{error_text}\n"
        "========= END ========="
    )


def handle_completed_job(job, expected_failing_scripts_files, actual_failing_script_files, errors):
    if job.file_path in expected_failing_scripts_files:
        if job.popen_handle.returncode != 0:
            actual_failing_script_files.add(job.file_path)
    else:
        if job.popen_handle.returncode != 0:
            job.stdout_tmp_file.seek(0)
            log_checks(
                job.command_array[0], job.file_path, job.stdout_tmp_file.read().decode("utf-8")
            )
            errors = True

    job.stdout_tmp_file.close()
    return errors


def read_paths_from_file(file_path: str):
    paths = list()
    with open(file_path) as file:
        for path in file.read().split("\n"):
            if path != "":
                paths.append(normalize_path(path))
    return paths


@click.command()
@click.argument("file_type")
@click.argument("directory")
@click.argument("failing_scripts_path")
@click.argument("skip_scripts_file_path")
def main(file_type, directory, failing_scripts_path, skip_scripts_file_path):
    if file_type not in ["sh"]:
        print_help()
        sys.exit(2)

    # The reason that two separate methods of parallelism are implemented is that shellcheck is a C

    expected_failing_scripts_files = read_paths_from_file(failing_scripts_path)
    skip_script_paths = read_paths_from_file(skip_scripts_file_path)

    if expected_failing_scripts_files != sorted(expected_failing_scripts_files):
        print("Expected failing scripts list isn't sorted")
        sys.exit(1)

    if skip_script_paths != sorted(skip_script_paths):
        print("Skip scripts list isn't sorted")
        sys.exit(1)

    expected_failing_scripts_files = set(expected_failing_scripts_files)
    skip_script_paths = set(skip_script_paths)

    files_to_test = set()
    unstarted_jobs = list()
    ending_pattern = f".{file_type}"
    actual_failing_script_files = set()

    errors = False
    for dirpath, _, filenames in os.walk(directory):
        for filename in filenames:
            file_path = normalize_path(os.path.join(dirpath, filename))
            if filename.endswith(ending_pattern) and not is_script_skipped(
                file_path, skip_script_paths
            ):
                files_to_test.add(file_path)
                if file_type == "sh":
                    unstarted_jobs.append(
                        create_job(
                            ["shellcheck", "-x", "--source-path=SCRIPTDIR", "--", file_path],
                            file_path,
                        )
                    )
                else:
                    print("Invalid file type specified")
                    sys.exit(1)

    # pidfd_open is needed to make use of epoll
    epoll_usable = sys.version_info[0] == 3 and sys.version_info[1] >= 9
    active_jobs = dict()
    if epoll_usable:
        epoll_handle = select.epoll()
    while len(unstarted_jobs) > 0 or len(active_jobs) > 0:
        if len(unstarted_jobs) > 0 and len(active_jobs) < MAX_ACTIVE_JOBS:
            job = unstarted_jobs.pop()
            job.stdout_tmp_file = tempfile.TemporaryFile()  # noqa: SIM115
            job.popen_handle = subprocess.Popen(
                job.command_array, stdout=job.stdout_tmp_file, stderr=job.stdout_tmp_file
            )
            if epoll_usable:
                fd = os.pidfd_open(job.popen_handle.pid)
                active_jobs[fd] = job
                epoll_handle.register(fd, select.EPOLLIN)
            else:
                job.popen_handle.wait()
                errors = handle_completed_job(
                    job, expected_failing_scripts_files, actual_failing_script_files, errors
                )

        if epoll_usable:
            # Wait for a job to finish (there will always be at least one)
            events = epoll_handle.poll()
            for fd, _event in events:
                job = active_jobs.pop(fd)
                os.close(fd)
                job.popen_handle.wait()
                errors = handle_completed_job(
                    job, expected_failing_scripts_files, actual_failing_script_files, errors
                )
    if epoll_usable:
        epoll_handle.close()

    unexpected_passing_scripts = expected_failing_scripts_files.difference(
        actual_failing_script_files
    )
    if len(unexpected_passing_scripts) > 0:
        errors = True
    for file in unexpected_passing_scripts:
        print(
            f"Checks passed on {file} please remove it from "
            f"the list of failing scripts ({failing_scripts_path})"
        )

    missing_failing_scripts = expected_failing_scripts_files.difference(files_to_test)
    if len(missing_failing_scripts) > 0:
        errors = True
    for file in missing_failing_scripts:
        print(f"The whitelisted script {file} no longer exists please remove it from the list")

    if errors:
        print("There were errors found while checking the shell scripts")
        sys.exit(1)
    else:
        sys.exit(0)


if __name__ == "__main__":
    main()
