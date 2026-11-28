"""Check separate self-test resolution without running the model test registry."""

import sys
import unittest
from types import ModuleType
from unittest.mock import Mock, patch

from common import test as project_tests


class ProjectSelfTestRegistryTests(unittest.TestCase):
    """Retain exact production-class coverage when suites live in another package."""

    def setUp(self) -> None:
        """Create one production class and one independently located test runner."""

        self.production_name = "diffusion.layers.registry_fixture"
        self.suite_name = "diffusion.tests.test_layers_registry_fixture"
        self.production = ModuleType(self.production_name)
        self.production.Example = type("Example", (), {"__module__": self.production_name})
        self.suite = ModuleType(self.suite_name)
        self.suite.run_self_tests = Mock(return_value={"Example": "passed"})
        self.modules = {self.production_name: self.production, self.suite_name: self.suite}
        for name, module in self.modules.items():
            sys.modules[name] = module
            self.addCleanup(sys.modules.pop, name, None)

    def run_registry(self, defer: bool = False) -> dict:
        """Execute actual registry validation against the isolated class and suite."""

        with patch.object(project_tests, "PROJECT_SELF_TEST_CLASSES", {self.production_name: tuple(["Example"])}), \
             patch.object(project_tests, "PROJECT_SELF_TEST_MODULES", {self.production_name: self.suite_name}), \
             patch.object(project_tests, "assert_static_contracts", return_value={"files": 0}):
            # The all-directory runner audits external suites before their unittest phase.
            if defer:
                return project_tests._run_registered_self_tests(
                    deferred_modules=tuple([self.suite_name]), verbose=False
                )
            return project_tests.run_project_self_tests(verbose=False)

    def test_diffusion_suites_have_separate_locations(self) -> None:
        """Every diffusion registration resolves into the dedicated tests package."""

        self.assertEqual(set(project_tests.PROJECT_SELF_TEST_MODULES), set(project_tests.PROJECT_SELF_TEST_CLASSES))
        for production, suite in project_tests.PROJECT_SELF_TEST_MODULES.items():
            # The relocation changes only the requested production package.
            if production.startswith("diffusion."):
                self.assertEqual(suite, "diffusion.tests.test_" + production.removeprefix("diffusion.").replace(".", "_"))
            # Other packages retain their existing embedded test entry points.
            else:
                self.assertEqual(suite, production)

    def test_external_runner_covers_original_production_classes(self) -> None:
        """A production module needs no test function to retain full class coverage."""

        self.assertFalse(hasattr(self.production, "run_self_tests"))
        self.assertEqual(self.run_registry(), {self.production_name: {"Example": "passed"}})
        self.suite.run_self_tests.assert_called_once_with()

    def test_missing_external_runner_is_reported(self) -> None:
        """A missing test callable cannot silently skip a registered module."""

        del self.suite.run_self_tests
        for defer in (False, True):
            with self.assertRaisesRegex(AssertionError, "has no callable run_self_tests"):
                self.run_registry(defer=defer)

    def test_deferred_runner_is_audited_without_execution(self) -> None:
        """Dedicated unittest execution must not duplicate the regression body."""

        self.assertEqual(self.run_registry(defer=True), {})
        self.suite.run_self_tests.assert_not_called()

    def test_wrong_external_coverage_is_reported(self) -> None:
        """A suite must still report every original class and no unrelated class."""

        self.suite.run_self_tests.return_value = {"Other": "passed"}
        with self.assertRaisesRegex(AssertionError, "Self-test coverage mismatch"):
            self.run_registry()

    def test_extra_production_class_is_reported(self) -> None:
        """Moving tests must not weaken detection of an unregistered production class."""

        self.production.Extra = type("Extra", (), {"__module__": self.production_name})
        for defer in (False, True):
            with self.assertRaisesRegex(AssertionError, "Class registry mismatch"):
                self.run_registry(defer=defer)
        self.suite.run_self_tests.assert_not_called()


# This module validates registry routing without invoking real model suites.
if __name__ == "__main__":
    unittest.main()
