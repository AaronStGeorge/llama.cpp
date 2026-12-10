"""Exercise package relocation with real ELF binaries and CTest, without a GPU."""

import io
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import hrx_package


class PackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.source = cls.root / "producer"
        cls.source.mkdir()
        (cls.source / "main.c").write_text("extern int value(void); int main(void) { return value(); }\n")
        (cls.source / "library.c").write_text("int value(void) { return 0; }\n")
        (cls.source / "CMakeLists.txt").write_text("""
cmake_minimum_required(VERSION 3.16)
project(package_fixture C)
enable_testing()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
add_library(fixture SHARED library.c)
foreach(name llama-bench test-backend-ops)
    add_executable(${name} main.c)
    target_link_libraries(${name} fixture)
endforeach()
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/tests/test-models")
add_test(NAME fixture COMMAND llama-bench "${PROJECT_SOURCE_DIR}/main.c")
set_tests_properties(fixture PROPERTIES LABELS main)
""")
        for name in hrx_package.BUILD_DIRS:
            subprocess.run(["cmake", "-S", str(cls.source), "-B", str(cls.source / name)],
                           check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["cmake", "--build", str(cls.source / name)],
                           check=True, stdout=subprocess.DEVNULL)
        cls.sdk = cls.root / "sdk"
        (cls.sdk / "lib").mkdir(parents=True)
        cls.archive = cls.root / "package.tar.gz"
        with patch.object(hrx_package, "revision", return_value="a" * 40):
            hrx_package.package(cls.source, cls.sdk, cls.archive)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        self.destination = Path(tempfile.mkdtemp(dir=self.root))
        (self.destination / "main.c").write_text("fixture source\n")

    def unpack(self):
        with patch.object(hrx_package, "revision", return_value="a" * 40):
            hrx_package.unpack(self.destination, self.archive)

    def test_relocated_package_runs_without_producer_or_compiler(self):
        self.unpack()
        ci = self.destination / "ci"
        ci.mkdir()
        shutil.copy2(Path(__file__).with_name("run.sh"), ci / "run.sh")
        # Remove the original libraries; an absolute producer RPATH must not pass.
        hidden = self.root / "hidden-producer"
        self.source.rename(hidden)
        try:
            hrx_package.verify(self.destination)
            for name in hrx_package.BUILD_DIRS:
                self.assertTrue((self.destination / name / "tests/test-models").is_dir())
                subprocess.run(["ctest", "--test-dir", str(self.destination / name),
                                "--output-on-failure"], check=True, stdout=subprocess.DEVNULL)
            # Fail if the actual test-only entry point invokes a build command.
            tools = self.destination / "no-build-tools"
            tools.mkdir()
            for name in ("cmake", "make", "ninja", "cc", "c++"):
                tool = tools / name
                tool.write_text("#!/bin/sh\necho Unexpected compiler/build invocation >&2\nexit 99\n")
                tool.chmod(0o755)
            env = dict(os.environ, GG_TEST_ONLY="1", GG_BUILD_LOW_PERF="1",
                       PATH=f"{tools}:{os.environ['PATH']}")
            subprocess.run(["bash", str(ci / "run.sh"), str(self.destination / "results"),
                            str(self.destination / "mnt")], env=env, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        finally:
            hidden.rename(self.source)

    def test_package_excludes_build_objects_and_cache(self):
        with tarfile.open(self.archive) as archive:
            names = archive.getnames()
        self.assertFalse(any("CMakeFiles" in name or name.endswith("CMakeCache.txt") for name in names))
        self.assertTrue(self.archive.with_suffix(".gz.sha256").is_file())
        self.assertIn("hrx-runtime/lib/libgomp.so.1", names)

    def test_revision_mismatch_leaves_existing_build_untouched(self):
        sentinel = self.destination / "build-ci-release" / "sentinel"
        sentinel.parent.mkdir()
        sentinel.touch()
        with patch.object(hrx_package, "revision", return_value="b" * 40):
            with self.assertRaisesRegex(ValueError, "revision"):
                hrx_package.unpack(self.destination, self.archive)
        self.assertTrue(sentinel.exists())

    def test_archive_cannot_escape_extraction_directory(self):
        archive = self.root / "invalid.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            entry = tarfile.TarInfo("../escaped")
            entry.size = 1
            tar.addfile(entry, io.BytesIO(b"x"))
        with self.assertRaises(tarfile.FilterError):
            hrx_package.unpack(self.destination, archive)
        self.assertFalse((self.root / "escaped").exists())


if __name__ == "__main__":
    unittest.main()
