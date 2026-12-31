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
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import studio_auditor
from face_swap_worker import _providers

ROOT = Path(__file__).resolve().parent


class FakeResult:
    def __init__(self, returncode=0, stdout=''):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = ''


class FakeRunner:
    """Answers the install hook's probes from a scripted
    venv state: which distributions exist, and whether the
    onnxruntime package files answer the InferenceSession
    probe (the #129 damage signature)."""

    def __init__(self, distributions=('onnxruntime-gpu',),
                 session_ok=True, verify_rc=0):
        self.calls = []
        self.distributions = set(distributions)
        self.session_ok = session_ok
        self.verify_rc = verify_rc

    def __call__(self, argv, **kwargs):
        self.calls.append(argv)
        if 'uninstall' in argv:
            self.distributions.discard('onnxruntime')
            return FakeResult(0)
        if '--force-reinstall' in argv:
            self.session_ok = True
            return FakeResult(0)
        if '-c' in argv:
            probe = argv[argv.index('-c') + 1]
            if 'distributions' in probe:
                return FakeResult(
                    0, '\n'.join(sorted(self.distributions)))
            if 'o.InferenceSession' in probe:
                return FakeResult(0 if self.session_ok else 1)
            return FakeResult(self.verify_rc)
        return FakeResult(0)

    def kinds(self):
        out = []
        for call in self.calls:
            if 'uninstall' in call:
                out.append('uninstall')
            elif '--force-reinstall' in call:
                out.append('reinstall')
            elif '-r' in call:
                out.append('install')
        return out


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


class InstallOrderTests(unittest.TestCase):
    """The PR #129 deploy failure was an ORDERING defect:
    the CPU distribution was dropped after the GPU install,
    and pip's uninstall took the shared package files with
    it. These tests pin the safe sequence."""

    def test_cpu_distribution_drops_before_the_install(self):
        runner = FakeRunner(distributions=('onnxruntime',))
        studio_auditor._install_requirements('python', runner)
        self.assertEqual(runner.kinds()[:2], ['uninstall', 'install'])

    def test_coexistence_after_install_drops_then_repairs(self):
        # The dependency drags the CPU distribution in during
        # the resolve: both exist after the install, the
        # package files still answer (the GPU copy landed
        # last) -- the settle must drop AND force-reinstall,
        # in that order, because the drop removes shared
        # files.
        class DraggingRunner(FakeRunner):
            def __call__(self, argv, **kwargs):
                result = super().__call__(argv, **kwargs)
                if '-r' in argv:
                    self.distributions.add('onnxruntime')
                return result

        runner = DraggingRunner(distributions=('onnxruntime-gpu',))
        studio_auditor._install_requirements('python', runner)
        kinds = runner.kinds()
        self.assertEqual(kinds[0], 'install')
        self.assertEqual(kinds[1:], ['uninstall', 'reinstall'])

    def test_damaged_gpu_package_is_repaired(self):
        # The box's post-#129 state: only the GPU
        # distribution's metadata, its files decapitated --
        # pip would call the pin satisfied forever. The
        # settle's probe sees the damage and repairs it.
        runner = FakeRunner(distributions=('onnxruntime-gpu',),
                            session_ok=False)
        studio_auditor._install_requirements('python', runner)
        self.assertEqual(runner.kinds(), ['install', 'reinstall'])
        self.assertTrue(runner.session_ok)

    def test_healthy_venv_is_left_alone(self):
        runner = FakeRunner(distributions=('onnxruntime-gpu',))
        studio_auditor._install_requirements('python', runner)
        self.assertEqual(runner.kinds(), ['install'])

    def test_repair_uses_the_requirements_pin_verbatim(self):
        runner = FakeRunner(distributions=('onnxruntime-gpu',),
                            session_ok=False)
        studio_auditor._settle_onnxruntime('python', runner)
        reinstall = next(c for c in runner.calls
                         if '--force-reinstall' in c)
        self.assertEqual(reinstall[-1],
                         'onnxruntime-gpu[cuda,cudnn]==1.23.2')


class VerifyImportsTests(unittest.TestCase):
    def test_probe_asserts_the_gpu_distribution(self):
        runner = FakeRunner()
        studio_auditor.verify_auditor_imports('python', runner)
        probe = runner.calls[0][runner.calls[0].index('-c') + 1]
        self.assertIn('onnxruntime-gpu', probe)

    def test_failed_probe_raises(self):
        runner = FakeRunner(verify_rc=1)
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


def _craft_wheel(path, dist_name, marker):
    """A minimal real wheel shipping the shared onnxruntime
    package path -- the collision the two real distributions
    have -- so pip's own install/uninstall machinery behaves
    exactly as it does with them."""
    import base64
    import hashlib
    import zipfile

    def record_line(name, data):
        digest = base64.urlsafe_b64encode(
            hashlib.sha256(data).digest()).rstrip(b'=').decode()
        return f'{name},sha256={digest},{len(data)}'

    init = ("MARKER = %r\n\n\nclass InferenceSession:\n"
            "    pass\n" % marker).encode()
    dist_info = f"{dist_name.replace('-', '_')}-1.23.2.dist-info"
    metadata = (f'Metadata-Version: 2.1\nName: {dist_name}\n'
                'Version: 1.23.2\n').encode()
    wheel_meta = (b'Wheel-Version: 1.0\nGenerator: test\n'
                  b'Root-Is-Purelib: true\nTag: py3-none-any\n')
    files = {'onnxruntime/__init__.py': init,
             f'{dist_info}/METADATA': metadata,
             f'{dist_info}/WHEEL': wheel_meta}
    record = ('\n'.join(record_line(n, d) for n, d in files.items())
              + f'\n{dist_info}/RECORD,,\n').encode()
    files[f'{dist_info}/RECORD'] = record
    with zipfile.ZipFile(path, 'w') as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return path


class RealCollisionTests(unittest.TestCase):
    """Kavya's condition on the #131 fix: the guard is
    exercised against a venv in the state production
    actually has -- real pip, real wheels sharing the
    package path, CPU distribution installed first."""

    def test_hook_sequence_heals_the_real_collision(self):
        import subprocess as sp
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__('shutil').rmtree(tmp, True))
        cpu_wheel = _craft_wheel(
            tmp / 'onnxruntime-1.23.2-py3-none-any.whl',
            'onnxruntime', 'cpu')
        gpu_wheel = _craft_wheel(
            tmp / 'onnxruntime_gpu-1.23.2-py3-none-any.whl',
            'onnxruntime-gpu', 'gpu')
        venv = tmp / 'venv'
        made = sp.run([sys.executable, '-m', 'venv', str(venv)],
                      capture_output=True, text=True)
        if made.returncode != 0:
            self.skipTest('venv unavailable: ' + made.stderr[-200:])
        python = next((venv / d / 'python').with_suffix(
            '.exe' if sys.platform == 'win32' else '')
            for d in ('Scripts', 'bin') if (venv / d).exists())

        def pip(*args):
            result = sp.run(
                [str(python), '-m', 'pip', 'install',
                 '--disable-pip-version-check', '--no-deps', *args],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0,
                             result.stderr[-400:])

        # The box's exact mid-sequence state: CPU first, GPU
        # beside it, both distributions registered.
        pip(str(cpu_wheel))
        pip(str(gpu_wheel))
        requirements = tmp / 'requirements-auditor.txt'
        requirements.write_text(
            'onnxruntime-gpu @ ' + gpu_wheel.as_uri() + '\n')
        with patch.object(studio_auditor, 'REQUIREMENTS', requirements):
            studio_auditor._install_requirements(str(python), sp.run)
        probe = sp.run(
            [str(python), '-c',
             'import onnxruntime as o; o.InferenceSession; '
             'import importlib.metadata as m; '
             'names = sorted({d.metadata["Name"].lower() '
             'for d in m.distributions() '
             'if "onnxruntime" in d.metadata["Name"].lower()}); '
             'print(o.MARKER, names)'],
            capture_output=True, text=True)
        self.assertEqual(probe.returncode, 0, probe.stderr[-400:])
        self.assertIn("gpu ['onnxruntime-gpu']", probe.stdout)


if __name__ == '__main__':
    unittest.main()
