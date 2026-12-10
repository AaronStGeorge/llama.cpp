#!/usr/bin/env python3
"""Move HRX CI binaries and CTest metadata between checkouts of the same revision.

The consumer supplies the source checkout and model cache. The archive contains
both build configurations, SDK shared libraries and OpenMP, but no compiler or objects.
"""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile


BUILD_DIRS = ("build-ci-debug", "build-ci-release")
SOURCE_TOKEN = "@LLAMA_CI_SOURCE@"
CMAKE_TOKEN = "@LLAMA_CI_CMAKE@"


def revision(source):
    return subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()


def package(source, sdk, archive):
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        for name in BUILD_DIRS:
            build = source / name
            shutil.copytree(build / "bin", root / name / "bin", symlinks=True)
            cmake_command = next(line.split("=", 1)[1] for line in (build / "CMakeCache.txt").read_text().splitlines()
                                 if line.startswith("CMAKE_COMMAND:INTERNAL="))
            for path in build.rglob("*"):
                if "CMakeFiles" in path.parts or "bin" in path.relative_to(build).parts:
                    continue
                target = root / path.relative_to(source)
                if path.is_dir():
                    # CMake creates empty directories used by model fixtures.
                    target.mkdir(parents=True, exist_ok=True)
                elif path.name == "CTestTestfile.cmake":
                    text = path.read_text().replace(str(source), SOURCE_TOKEN)
                    text = text.replace(cmake_command, CMAKE_TOKEN)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(text)

        runtime = root / "hrx-runtime" / "lib"
        runtime.mkdir(parents=True)
        for library in (sdk / "lib").glob("*.so*"):
            shutil.copy2(library, runtime / library.name)
        # Minimal consumer images do not necessarily include the GCC OpenMP runtime.
        openmp = Path(subprocess.check_output(["cc", "-print-file-name=libgomp.so.1"], text=True).strip())
        if not openmp.is_file():
            raise FileNotFoundError("The build compiler could not locate libgomp.so.1")
        shutil.copy2(openmp, runtime / "libgomp.so.1")
        shutil.copy2("/usr/share/doc/libgomp1/copyright", runtime.parent / "libgomp-copyright")
        (root / "hrx-package.json").write_text(json.dumps({"source_sha": revision(source)}, indent=2) + "\n")
        archive.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "w:gz") as tar:
            for path in sorted(root.iterdir()):
                tar.add(path, arcname=path.name)
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    archive.with_suffix(archive.suffix + ".sha256").write_text(f"{digest.hexdigest()}  {archive.name}\n")


def unpack(source, archive):
    # Validate the downloaded archive before replacing any build directories.
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(root, filter="data")
        metadata = json.loads((root / "hrx-package.json").read_text())
        if metadata["source_sha"] != revision(source):
            raise ValueError("HRX package revision does not match this source checkout")
        for name in (*BUILD_DIRS, "hrx-runtime", "hrx-package.json"):
            destination = source / name
            if destination.is_dir():
                shutil.rmtree(destination)
            elif destination.exists():
                destination.unlink()
            shutil.move(str(root / name), destination)
        for name in BUILD_DIRS:
            for path in (source / name).rglob("CTestTestfile.cmake"):
                text = path.read_text().replace(SOURCE_TOKEN, str(source))
                path.write_text(text.replace(CMAKE_TOKEN, shutil.which("cmake")))


def verify(source):
    """Check relocation and library closure on a CPU host without executing GPU tests."""
    env = dict(os.environ, LD_LIBRARY_PATH=str(source / "hrx-runtime" / "lib"))
    for name in BUILD_DIRS:
        build = source / name
        tests = json.loads(subprocess.check_output([
            "ctest", "--test-dir", str(build), "--show-only=json-v1",
        ], text=True, env=env))
        if not tests["tests"]:
            raise ValueError(f"No packaged CTest tests in {name}")
        for test in tests["tests"]:
            if not test.get("command") or not Path(test["command"][0]).exists():
                raise ValueError(f"Missing packaged test command: {test['name']}")
        for binary in ("llama-bench", "test-backend-ops"):
            result = subprocess.run(["ldd", str(build / "bin" / binary)], env=env,
                                    capture_output=True, text=True, check=True)
            if "not found" in result.stdout:
                raise ValueError(f"Missing runtime dependency for {name}/{binary}:\n{result.stdout}")
        logging.info("%s: %d tests found; runtime libraries resolved", name, len(tests["tests"]))


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("pack", "unpack", "verify"))
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--sdk", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    if args.operation in ("pack", "unpack") and args.archive is None:
        parser.error("--archive is required for pack/unpack")
    if args.operation == "pack":
        if args.sdk is None:
            parser.error("--sdk is required for pack")
        package(source, args.sdk.resolve(), args.archive.resolve())
    elif args.operation == "unpack":
        unpack(source, args.archive.resolve())
    else:
        verify(source)


if __name__ == "__main__":
    main()
