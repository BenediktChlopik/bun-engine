#!/usr/bin/env python3
"""The recorded Strata with our patches, without a card: the draft sources compile and their own tests pass. The daily engine
job runs it before it puts a newer Strata on main. Needs cmake and a C++ compiler; fetches the engine's source if it is not here."""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT + "/scripts")
import engines  # noqa: E402

TESTS = ["suffix_drafter_test", "draft_store_test", "draft_bridge_test", "draft_copy_test", "controller_test", "draft_policy_test"]


def main():
    if not shutil.which("cmake"):
        print("skip cmake is missing, nothing compiled")
        return 0
    source = ROOT + "/runs/update/strata-cpu"
    build = source + "-build"
    engines.checkout("strata", source)
    for command in (["cmake", "-S", source + "/engine", "-B", build, "-DSTRATA_ENABLE_CUDA=OFF", "-DSTRATA_BUILD_TESTS=ON"],  # off on ARM unless asked for
                    ["cmake", "--build", build, "-j", str(os.cpu_count() or 2), "--target", *TESTS]):
        if subprocess.run(command).returncode:
            return 1
    return subprocess.run(["ctest", "--test-dir", build, "-R", "^(%s)$" % "|".join(TESTS), "--output-on-failure"]).returncode


if __name__ == "__main__":
    sys.exit(main())
