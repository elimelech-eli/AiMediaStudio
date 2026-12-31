"""GPU onnxruntime for the auditor venv (PR #129).

The face-swap worker shares the auditor's venv and already
requests CUDA first; the venv only ever carried the CPU
build of onnxruntime, so every swap ran on
CPUExecutionProvider (~9 min a clip, card idle). These
tests pin: the requirements carry the GPU build (with the
CUDA/cuDNN extras the provider needs to exist at all) and
not the CPU distribution; the install hook removes the CPU
distribution when a dependency pulls it in beside the GPU
one (the two must never coexist); the import verification
fails loud if the GPU distribution is ever absent; the
auditor's own sessions stay pinned to CPU; and the
worker's provider order is CUDA-first with CPU fallback.
"""
import subprocess
import unittest
from pathlib import Path

import studio_auditor
from face_swap_worker import _providers

ROOT = Path(__file__).resolve().parent


class FakeResult:
    def __init__(self, returncode=0, stdout=''):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = ''


class FakeRunner:
    def __init__(self, probe_stdout='single', probe_rc=0):
        self.calls = []
        self.probe_stdout = probe_stdout
        self.probe_rc = probe_rc

    def __call__(self, argv, **kwargs):
        self.calls.append(argv)
        if '-c' in argv:
            return FakeResult(self.probe_rc, self.probe_stdout)
        return FakeResult(0)


class RequirementsPinTests(unittest.TestCase):
    def test_gpu_build_pinned_cpu_build_absent(self):
        lines = [line.strip() for line in
                 (ROOT / 'requirements-auditor.txt')
                 .read_text(encoding='utf-8').splitlines()
                 if line.strip() and not line.startswith('#')]
        self.assertIn('onnxruntime-gpu[cuda,cudnn]==1.23.2', lines)
        self.assertFalse(
            any(line.startswith('onnxruntime==') for line in lines),
            'the CPU distribution must not be pinned beside the GPU one')


class DropCpuOnnxruntimeTests(unittest.TestCase):
    def test_both_present_removes_the_cpu_distribution(self):
        runner = FakeRunner(probe_stdout='both')
        self.assertTrue(
            studio_auditor._drop_cpu_onnxruntime('python', runner))
        uninstalls = [c for c in runner.calls if 'uninstall' in c]
        self.assertEqual(len(uninstalls), 1)
        self.assertEqual(uninstalls[0][-1], 'onnxruntime')

    def test_single_distribution_is_left_alone(self):
        runner = FakeRunner(probe_stdout='single')
        self.assertFalse(
            studio_auditor._drop_cpu_onnxruntime('python', runner))
        self.assertFalse(any('uninstall' in c for c in runner.calls))

    def test_probe_failure_removes_nothing(self):
        runner = FakeRunner(probe_rc=1)
        self.assertFalse(
            studio_auditor._drop_cpu_onnxruntime('python', runner))
        self.assertFalse(any('uninstall' in c for c in runner.calls))


class VerifyImportsTests(unittest.TestCase):
    def test_probe_asserts_the_gpu_distribution(self):
        runner = FakeRunner()
        studio_auditor.verify_auditor_imports('python', runner)
        probe = runner.calls[0][runner.calls[0].index('-c') + 1]
        self.assertIn('onnxruntime-gpu', probe)

    def test_failed_probe_raises(self):
        runner = FakeRunner(probe_rc=1)
        with self.assertRaises(ValueError):
            studio_auditor.verify_auditor_imports('python', runner)


class AuditorUnaffectedTests(unittest.TestCase):
    def test_auditor_sessions_pin_cpu_providers(self):
        # The auditor's own InferenceSessions name
        # CPUExecutionProvider explicitly -- the GPU build
        # changes nothing about detection/recognition,
        # whatever providers the runtime offers.
        source = (ROOT / 'studio_auditor.py').read_text(encoding='utf-8')
        self.assertGreaterEqual(
            source.count("providers=['CPUExecutionProvider']"), 2)


class WorkerProviderTests(unittest.TestCase):
    class FakeOrt:
        def __init__(self, available):
            self._available = available

        def get_available_providers(self):
            return list(self._available)

    def test_cuda_first_when_available(self):
        ort = self.FakeOrt(['CPUExecutionProvider',
                            'CUDAExecutionProvider'])
        self.assertEqual(_providers(ort),
                         ['CUDAExecutionProvider',
                          'CPUExecutionProvider'])

    def test_cpu_fallback_when_no_cuda(self):
        ort = self.FakeOrt(['CPUExecutionProvider'])
        self.assertEqual(_providers(ort), ['CPUExecutionProvider'])


if __name__ == '__main__':
    unittest.main()
