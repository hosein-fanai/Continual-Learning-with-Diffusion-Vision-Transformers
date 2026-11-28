"""Check bounded NVIDIA query retries without weakening admission evidence."""

import subprocess
import unittest
from unittest.mock import call, patch

from common.hpo import gpu_resource_slots as slots


class GpuInventoryRetryTests(unittest.TestCase):
    """Preserve successful query text and propagate every terminal inventory failure."""

    def test_transient_timeout_retries_the_identical_query(self) -> None:
        """One delayed driver response can recover without changing arguments or timeout."""

        arguments = ['-i', '0', '--query-gpu=uuid', '--format=csv,noheader']
        with patch.object(slots.subprocess, 'check_output', side_effect=[
            subprocess.TimeoutExpired('nvidia-smi', 15), 'GPU-observed\n'
        ]) as query:
            self.assertEqual(slots._query_nvidia_smi(arguments), 'GPU-observed\n')
        expected = call(['nvidia-smi', *arguments], text=True, timeout=15)
        self.assertEqual(query.call_args_list, [expected, expected])

    def test_three_timeouts_propagate_instead_of_returning_idle_inventory(self) -> None:
        """The final timeout remains an error after the fixed three-attempt allowance."""

        errors = [subprocess.TimeoutExpired('nvidia-smi', 15) for index in range(3)]
        with patch.object(slots.subprocess, 'check_output', side_effect=errors) as query:
            with self.assertRaises(subprocess.TimeoutExpired) as caught:
                slots._gpu_inventory(0)
        self.assertIs(caught.exception, errors[-1])
        self.assertEqual(query.call_count, 3)

    def test_non_timeout_failure_is_not_retried_or_hidden(self) -> None:
        """Driver command failures retain their original failure type and details."""

        error = subprocess.CalledProcessError(9, 'nvidia-smi', output='driver failure')
        with patch.object(slots.subprocess, 'check_output', side_effect=error) as query:
            with self.assertRaises(subprocess.CalledProcessError) as caught:
                slots._query_nvidia_smi(['-i', '0'])
        self.assertIs(caught.exception, error)
        self.assertEqual(query.call_count, 1)

    def test_process_query_retry_preserves_observed_pid_and_memory(self) -> None:
        """A retried process query still identifies every matching GPU workload exactly."""

        with patch.object(slots.subprocess, 'check_output', side_effect=[
            'GPU-one, A100, 70000, 81920\n', 
            subprocess.TimeoutExpired('nvidia-smi', 15), 
            'GPU-other, 101, 8000\nGPU-one, 202, 4096\nGPU-one, 303, 2048\n'
        ]) as query:
            inventory = slots._gpu_inventory(0)
        self.assertEqual(inventory, {
            'uuid': 'GPU-one', 'model': 'A100', 'free_mb': 70000, 'total_mb': 81920, 
            'processes': [{'pid': 202, 'memory_mb': 4096}, {'pid': 303, 'memory_mb': 2048}]
        })
        self.assertEqual(query.call_count, 3)
        self.assertEqual(query.call_args_list[1], query.call_args_list[2])


if __name__ == '__main__':
    # Run in a fresh process on the supplied remote Linux container.
    unittest.main()
