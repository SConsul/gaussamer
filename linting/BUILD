load("@buildifier_prebuilt//:rules.bzl", "buildifier")

buildifier(
    name = "buildifier",
    exclude_patterns = [
        "./.git/*",
        "./third_party/rules_rust/*",
        "./docker/new/Dockerfile.bazel",
        "./tools/debian/multistraps.bzl",
        "./third_party/nvidia/jetson/*/jetson_source_ids.bzl",
    ],
    lint_mode = "warn",
    mode = "fix",
    visibility = ["//visibility:public"],
)
