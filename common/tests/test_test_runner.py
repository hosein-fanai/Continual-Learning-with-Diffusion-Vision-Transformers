"""Exercise repository test discovery and phase execution in isolated checkouts.

Fixtures use only the standard library and a temporary Git repository. Child
processes run the actual project runner without importing the real model stack.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import sys
import tempfile
import unittest

from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from common import test as project_tests


class TestRunnerTests(unittest.TestCase):
    """Verify discovery boundaries, module identities, and failure propagation."""

    def setUp(self) -> None:
        """Copy the real runner into a fresh, standard-library-only Git checkout."""

        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.receipt = self.root / "executed.txt"
        self.runner = self.root / "common/test.py"
        self._write("common/__init__.py", '"""Temporary runner package."""\n')
        shutil.copyfile(project_tests.__file__, self.runner)
        self._write(
            "tensorflow.py", 
            '"""Reject unexpected model-stack imports in the runner fixture."""\n\n'
            'raise RuntimeError("TensorFlow must remain unloaded in runner fixture")\n'
        )
        self._git("init", "--quiet")

    def _write(self, relative_path: str, source: str) -> Path:
        """Write one fixture source file below the isolated checkout root."""

        path = self.root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
        return path

    def _git(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        """Run a bounded Git operation against only the temporary checkout."""

        return subprocess.run(
            ["git", "-c", f"safe.directory={self.root.as_posix()}", *arguments], 
            cwd=self.root, capture_output=True, text=True, check=True, timeout=30
        )

    def _write_test(
        self, relative_path: str, class_name: str = "Probe", failing: bool = False
    ) -> Path:
        """Create a test that records its qualified identity before its assertion."""

        outcome = "False" if failing else "True"
        source = (
            '"""Synthetic runner integration case."""\n\n'
            "import unittest\n"
            "from pathlib import Path\n\n\n"
            f"class {class_name}(unittest.TestCase):\n"
            '    """Record exactly which qualified case the runner executes."""\n\n'
            "    def test_once(self) -> None:\n"
            '        """Append execution evidence and report the configured outcome."""\n\n'
            f"        with Path({str(self.receipt)!r}).open('a', encoding='utf-8') as stream:\n"
            "            stream.write(self.id() + '\\n')\n"
            f"        self.assertTrue({outcome}, 'intentional test failure')\n"
        )
        return self._write(relative_path, source)

    def _run_runner(self, arguments: list[str]) -> subprocess.CompletedProcess[str]:
        """Invoke the actual CLI in a fresh interpreter with a bounded timeout."""

        return subprocess.run(
            [sys.executable, str(self.runner), *arguments], 
            cwd=self.root, capture_output=True, text=True, timeout=90
        )

    def _events(self) -> list[str]:
        """Return recorded test executions, including duplicates if any occurred."""

        # No receipt means that no fixture test method was entered.
        if not self.receipt.exists():
            return []
        return self.receipt.read_text(encoding="utf-8").splitlines()

    def test_discovery_uses_inventory_and_nearest_tests_ancestor(self) -> None:
        """Assign each inventory file once while retaining fully qualified names."""

        first = self._write_test("alpha/tests/test_same.py")
        second = self._write_test("beta/tests/test_same.py")
        helper = self._write_test("alpha/tests/helpers/test_extra.py")
        nested = self._write_test("alpha/tests/nested/tests/test_nested.py")
        outside = self._write_test("alpha/test_outside.py")
        inventory = (nested, second, outside, first, helper, first)
        with patch.object(project_tests, "__file__", str(self.runner)), \
             patch.object(project_tests, "_project_python_files", return_value=inventory) as discovered:
            directories = project_tests.discover_test_directories()
        discovered.assert_called()
        self.assertEqual(directories, {
            "alpha/tests": ("alpha.tests.helpers.test_extra", "alpha.tests.test_same"), 
            "alpha/tests/nested/tests": tuple(["alpha.tests.nested.tests.test_nested"]), 
            "beta/tests": tuple(["beta.tests.test_same"])
        })

    def test_list_uses_real_git_inventory_without_importing_tests(self) -> None:
        """Include tracked and new modules while omitting ignored or deleted files."""

        unimportable = (
            '"""Listing must inspect this path without importing the module."""\n\n'
            'raise RuntimeError("test module imported during listing")\n'
        )
        self._write("tracked/tests/test_existing.py", unimportable)
        deleted = self._write("deleted/tests/test_removed.py", unimportable)
        self._git("add", "tracked/tests/test_existing.py", "deleted/tests/test_removed.py")
        deleted.unlink()
        self._write("untracked/tests/test_new.py", unimportable)
        self._write(".gitignore", "ignored/\n")
        self._write("ignored/tests/test_ignored.py", unimportable)

        result = self._run_runner(["--list"])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertRegex(result.stdout, r"(?m)^tracked/tests(?:\s|:)")
        self.assertRegex(result.stdout, r"(?m)^untracked/tests(?:\s|:)")
        self.assertNotIn("ignored/tests", result.stdout)
        self.assertNotIn("deleted/tests", result.stdout)
        self.assertEqual(self._events(), [])

    def test_namespace_duplicate_leaves_and_nested_directories_run_once(self) -> None:
        """Import namespaces without init files and keep same-named modules distinct."""

        self._write_test("alpha/tests/test_same.py")
        self._write_test("beta/tests/test_same.py")
        self._write_test("alpha/tests/nested/tests/test_nested.py")
        result = self._run_runner(["--tests-only"])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertCountEqual(self._events(), [
            "alpha.tests.test_same.Probe.test_once", 
            "beta.tests.test_same.Probe.test_once", 
            "alpha.tests.nested.tests.test_nested.Probe.test_once"
        ])
        self.assertFalse((self.root / "alpha/__init__.py").exists())
        self.assertFalse((self.root / "alpha/tests/__init__.py").exists())

    def test_imported_base_is_not_run_and_alias_does_not_duplicate_ids(self) -> None:
        """Execute inherited methods only through the locally defined test class."""

        self._write_test("support.py", class_name="ParentCase")
        self._write(
            "alpha/tests/test_owned.py", 
            '"""A local subclass with an imported base and a public alias."""\n\n'
            "from support import ParentCase\n\n\n"
            "class OwnedTests(ParentCase):\n"
            '    """Inherit the standard receipt-producing test method."""\n\n\n'
            "Alias = OwnedTests\n"
        )
        result = self._run_runner(["--tests-only"])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self._events(), ["alpha.tests.test_owned.OwnedTests.test_once"])

    def test_direct_cli_does_not_shadow_standard_library_random(self) -> None:
        """Remove the script directory before importing tests that use stdlib modules."""

        self._write(
            "common/random.py", 
            '"""Reject accidental imports through the script-directory search path."""\n\n'
            'raise RuntimeError("common/random.py shadowed standard-library random")\n'
        )
        self._write(
            "alpha/tests/test_stdlib.py", 
            '"""Exercise standard-library imports through the direct runner CLI."""\n\n'
            "import random\n"
            "import tempfile\n"
            "import unittest\n"
            "from pathlib import Path\n\n\n"
            "class StdlibImports(unittest.TestCase):\n"
            '    """Use genuine stdlib random and temporary-directory facilities."""\n\n'
            "    def test_imports(self) -> None:\n"
            '        """Record success only after both standard-library operations work."""\n\n'
            "        self.assertIsInstance(random.Random(7).random(), float)\n"
            "        with tempfile.TemporaryDirectory() as directory:\n"
            "            self.assertTrue(Path(directory).is_dir())\n"
            f"        with Path({str(self.receipt)!r}).open('a', encoding='utf-8') as stream:\n"
            "            stream.write(self.id() + '\\n')\n"
        )
        result = self._run_runner(["--tests-only"])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self._events(), ["alpha.tests.test_stdlib.StdlibImports.test_imports"])

    def test_directory_selection_does_not_run_other_suites(self) -> None:
        """Honor an explicit directory without invoking unselected test phases."""

        self._write_test("alpha/tests/test_one.py")
        self._write_test("beta/tests/test_two.py", failing=True)
        result = self._run_runner(["--tests-only", "--directory", "alpha/tests"])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self._events(), ["alpha.tests.test_one.Probe.test_once"])

    def test_unknown_directory_rejects_entire_selection_before_launch(self) -> None:
        """Do not start an earlier valid directory when a later selection is invalid."""

        self._write_test("alpha/tests/test_one.py")
        result = self._run_runner([
            "--tests-only", "--directory", "alpha/tests", 
            "--directory", "missing/tests"
        ])
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self._events(), [])

    def test_import_error_is_nonzero_and_later_tests_still_run(self) -> None:
        """Keep both the remaining module and the later directory after import failure."""

        self._write(
            "alpha/tests/test_bad.py", 
            '"""Deliberately fail while importing this synthetic suite."""\n\n'
            'raise RuntimeError("intentional module import failure")\n'
        )
        self._write_test("alpha/tests/test_survivor.py")
        self._write_test("zeta/tests/test_after.py")
        result = self._run_runner(["--tests-only"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("intentional module import failure", result.stdout + result.stderr)
        self.assertCountEqual(self._events(), [
            "alpha.tests.test_survivor.Probe.test_once", 
            "zeta.tests.test_after.Probe.test_once"
        ])

    def test_empty_module_fails_without_skipping_valid_sibling(self) -> None:
        """Report an empty module even when its directory also contains executable cases."""

        self._write(
            "alpha/tests/test_empty.py", 
            '"""A discovered test module with no executable test cases."""\n'
        )
        self._write_test("alpha/tests/test_valid.py")
        result = self._run_runner(["--tests-only"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("alpha.tests.test_empty", result.stdout + result.stderr)
        self.assertEqual(self._events(), ["alpha.tests.test_valid.Probe.test_once"])

    def test_test_failure_is_nonzero_and_later_directory_still_runs(self) -> None:
        """Return failure for an assertion without stopping subsequent subprocesses."""

        self._write_test("alpha/tests/test_bad.py", failing=True)
        self._write_test("zeta/tests/test_after.py")
        result = self._run_runner(["--tests-only"])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("intentional test failure", result.stdout + result.stderr)
        self.assertCountEqual(self._events(), [
            "alpha.tests.test_bad.Probe.test_once", 
            "zeta.tests.test_after.Probe.test_once"
        ])

    def test_failing_check_phases_do_not_prevent_directory_execution(self) -> None:
        """Continue through static and registry errors without importing real TensorFlow."""

        self._write(
            "invalid_contract.py", 
            '"""Deliberate source-contract violation for phase-continuation coverage."""\n\n'
            "def undocumented(value):\n    return value\n"
        )
        self._write_test("alpha/tests/test_after_checks.py")
        result = self._run_runner([])
        self.assertNotEqual(result.returncode, 0)
        output = result.stdout + result.stderr
        self.assertIn("invalid_contract.py", output)
        self.assertIn("TensorFlow must remain unloaded in runner fixture", output)
        self.assertEqual(self._events(), ["alpha.tests.test_after_checks.Probe.test_once"])

    def test_optimized_python_is_rejected_before_running_tests(self) -> None:
        """Simulate optimization flags without launching an optimized interpreter."""

        self._write_test("alpha/tests/test_one.py")
        flags = SimpleNamespace(**{
            name: getattr(sys.flags, name) for name in dir(sys.flags)
            if not name.startswith("_")
        })
        flags.optimize = 1
        with patch.object(project_tests.sys, "flags", flags):
            with self.assertRaisesRegex(RuntimeError, "without Python -O"):
                project_tests.run_all_tests(checks=False)
            with redirect_stderr(io.StringIO()) as errors:
                with self.assertRaises(SystemExit) as raised:
                    project_tests.main(["--tests-only"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("without Python -O", errors.getvalue())
        self.assertEqual(self._events(), [])


# Run these standard-library integration fixtures independently when requested.
if __name__ == "__main__":
    unittest.main()
