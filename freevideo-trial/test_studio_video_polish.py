"""Video polish (PR #108): the recipe's landmines are pinned
as tests -- the esrgan '-s 2' flag (its absence shredded every
frame of the first av3 audition), the single-pass RIFE call,
the verify-before-swap gate, and the failure contract (the
original always survives a failed polish, visibly marked)."""
import hashlib
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import studio_video_polish as polish


SOURCE_INFO = dict(width=480, height=832, fps=24.0, duration=5.04, frames=121)
POLISHED_INFO = dict(width=960, height=1664, fps=48.0, duration=5.04, frames=242)


def fake_tools(root):
    return dict(esrgan=root / 'esrgan.exe', rife=root / 'rife.exe',
                rife_model=root / 'rife-v4.6', ffmpeg=root / 'ffmpeg.exe')


class FakeRunner:
    """Stands in for the stage runner: records every command
    and manufactures the outputs the real tools would."""
    def __init__(self, frames=121, fail_at=None):
        self.commands = []
        self.frames = frames
        self.fail_at = fail_at

    def __call__(self, command, stage):
        argv = [str(part) for part in command]
        self.commands.append((stage, argv))
        if self.fail_at == stage:
            raise polish.PolishError('%s failed (exit 1): boom' % stage)
        if stage == 'frame extraction':
            out_dir = Path(argv[-1]).parent
            for i in range(1, self.frames + 1):
                (out_dir / ('%06d.png' % i)).write_bytes(b'f')
        elif stage == 'upscale':
            out_dir = Path(argv[argv.index('-o') + 1])
            for i in range(1, self.frames + 1):
                (out_dir / ('%06d.png' % i)).write_bytes(b'u')
        elif stage == 'interpolation':
            out_dir = Path(argv[argv.index('-o') + 1])
            for i in range(1, self.frames * 2 + 1):
                (out_dir / ('%08d.png' % i)).write_bytes(b'r')
        elif stage == 'assembly':
            Path(argv[-1]).write_bytes(b'POLISHED')
        return None


def probe_fake(infos):
    def probe(path, ffmpeg):
        return infos['polished'] if Path(path).name == 'polished.mp4' else infos['source']
    return probe


class ManifestTests(unittest.TestCase):
    def test_tools_are_pinned(self):
        self.assertEqual(len(polish.TOOLS), 2)
        for row in polish.TOOLS:
            self.assertTrue(row['url'].startswith('https://github.com/'))
            self.assertGreater(row['bytes'], 0, row['id'])
            self.assertEqual(len(row['sha256']), 64, row['id'])
            int(row['sha256'], 16)

    def test_recipe_constants(self):
        self.assertEqual(polish.ESRGAN_MODEL, 'realesr-animevideov3-x2')
        self.assertEqual(polish.RIFE_MODEL, 'rife-v4.6')


class PipelineShapeTests(unittest.TestCase):
    def run_pipeline(self, runner=None, infos=None, guard=None):
        runner = runner or FakeRunner()
        infos = infos or dict(source=SOURCE_INFO, polished=POLISHED_INFO)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'video.mp4'
            source.write_bytes(b'ORIGINAL')
            stamp = polish.polish_video(source, tools=fake_tools(Path(tmp)),
                                        guard=guard, probe_fn=probe_fake(infos),
                                        run=runner)
            return stamp, source.read_bytes(), runner

    def test_esrgan_scale_flag_is_explicit(self):
        # THE landmine: no '-s 2' -> the binary's default scale
        # 4 shreds every frame into a mosaic.
        _, _, runner = self.run_pipeline()
        stages = dict(runner.commands)
        esrgan = stages['upscale']
        self.assertEqual(esrgan[esrgan.index('-s') + 1], '2')
        self.assertEqual(esrgan[esrgan.index('-n') + 1], 'realesr-animevideov3-x2')
        self.assertNotIn('-t', esrgan)  # whole frames, no tiling

    def test_rife_runs_single_pass(self):
        _, _, runner = self.run_pipeline()
        rife_calls = [argv for stage, argv in runner.commands if stage == 'interpolation']
        self.assertEqual(len(rife_calls), 1)
        self.assertIn('rife-v4.6', ' '.join(rife_calls[0]))

    def test_assembly_doubles_fps_and_passes_audio_through(self):
        _, _, runner = self.run_pipeline()
        assembly = dict(runner.commands)['assembly']
        self.assertEqual(assembly[assembly.index('-framerate') + 1], '48')
        self.assertIn('1:a?', assembly)
        self.assertEqual(assembly[assembly.index('-crf') + 1], '17')
        self.assertIn('libx264', assembly)
        self.assertIn('yuv420p', assembly)

    def test_success_replaces_the_original_and_stamps(self):
        stamp, content, _ = self.run_pipeline()
        self.assertEqual(content, b'POLISHED')
        self.assertEqual(stamp['status'], 'polished')
        self.assertEqual(stamp['from']['frames'], 121)
        self.assertEqual(stamp['to']['frames'], 242)
        self.assertEqual(stamp['to']['width'], 960)

    def test_guard_sees_every_stage_in_order(self):
        seen = []
        self.run_pipeline(guard=seen.append)
        self.assertEqual(seen, ['extract', 'upscale', 'interpolate', 'assemble'])

    def test_stage_failure_keeps_the_original(self):
        runner = FakeRunner(fail_at='upscale')
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'video.mp4'
            source.write_bytes(b'ORIGINAL')
            stamp = polish.polish_stamp_for(
                source, tools=fake_tools(Path(tmp)),
                probe_fn=probe_fake(dict(source=SOURCE_INFO, polished=POLISHED_INFO)),
                run=runner)
            self.assertEqual(stamp['status'], 'failed')
            self.assertIn('upscale', stamp['reason'])
            self.assertEqual(source.read_bytes(), b'ORIGINAL')

    def test_unverified_output_keeps_the_original(self):
        infos = dict(source=SOURCE_INFO,
                     polished=dict(POLISHED_INFO, width=958))  # not exactly 2x
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'video.mp4'
            source.write_bytes(b'ORIGINAL')
            stamp = polish.polish_stamp_for(
                source, tools=fake_tools(Path(tmp)), probe_fn=probe_fake(infos),
                run=FakeRunner())
            self.assertEqual(stamp['status'], 'failed')
            self.assertIn('verification', stamp['reason'])
            self.assertEqual(source.read_bytes(), b'ORIGINAL')

    def test_unavailable_when_tools_missing(self):
        original = polish.tool_paths
        polish.tool_paths = lambda: None
        try:
            stamp = polish.polish_stamp_for(Path('whatever.mp4'))
        finally:
            polish.tool_paths = original
        self.assertEqual(stamp['status'], 'unavailable')


class CleanupTests(unittest.TestCase):
    """The frame work directory must not survive ANY outcome
    (Kavya's promoted requirement, PR #108): a failed polish
    that leaves a frame dump per job fills the drive silently."""

    def run_in_folder(self, runner=None, infos=None):
        infos = infos or dict(source=SOURCE_INFO, polished=POLISHED_INFO)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / 'video.mp4'
            source.write_bytes(b'ORIGINAL')
            polish.polish_stamp_for(
                source, tools=fake_tools(folder), probe_fn=probe_fake(infos),
                run=runner or FakeRunner())
            return sorted(p.name for p in folder.iterdir())

    def test_work_dir_removed_on_success(self):
        self.assertEqual(self.run_in_folder(), ['video.mp4'])

    def test_work_dir_removed_on_stage_failure(self):
        self.assertEqual(self.run_in_folder(runner=FakeRunner(fail_at='upscale')),
                         ['video.mp4'])

    def test_work_dir_removed_on_verify_failure(self):
        infos = dict(source=SOURCE_INFO, polished=dict(POLISHED_INFO, width=958))
        self.assertEqual(self.run_in_folder(infos=infos), ['video.mp4'])


class VerifyTests(unittest.TestCase):
    def test_exact_double_passes(self):
        self.assertIsNone(polish.verify(SOURCE_INFO, POLISHED_INFO))

    def test_wrong_dimensions_rejected(self):
        self.assertIn('2x', polish.verify(SOURCE_INFO, dict(POLISHED_INFO, height=1600)))

    def test_frame_count_within_tolerance(self):
        self.assertIsNone(polish.verify(SOURCE_INFO, dict(POLISHED_INFO, frames=241)))
        self.assertIsNotNone(polish.verify(SOURCE_INFO, dict(POLISHED_INFO, frames=200)))

    def test_duration_drift_rejected(self):
        self.assertIn('duration', polish.verify(SOURCE_INFO, dict(POLISHED_INFO, duration=6.0)))


class EnsureToolsTests(unittest.TestCase):
    def fixture(self, tmp, corrupt=False):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as bundle:
            bundle.writestr('tool.exe', b'EXE')
        data = buffer.getvalue()
        if corrupt:
            data += b'x'
        row = dict(id='fixture-tool', url='https://example.invalid/tool.zip',
                   bytes=len(buffer.getvalue()),
                   sha256=hashlib.sha256(buffer.getvalue()).hexdigest(),
                   exe='tool.exe')
        return row, data

    def test_installs_a_verified_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            row, data = self.fixture(tmp)
            root = Path(tmp) / 'tools'
            original_tools, original_root = polish.TOOLS, polish.tools_root
            polish.TOOLS = [row]
            polish.tools_root = lambda: root
            try:
                polish.ensure_tools(download=lambda url, dest: Path(dest).write_bytes(data))
                self.assertTrue((root / 'fixture-tool' / 'tool.exe').is_file())
            finally:
                polish.TOOLS, polish.tools_root = original_tools, original_root

    def test_installs_with_an_uppercase_pinned_hash(self):
        # Same case rule as the catalog resolvers (Eli's ruling,
        # 2026-12-29): the pin's letter case is not information;
        # the bytes still have to be the pinned archive.
        with tempfile.TemporaryDirectory() as tmp:
            row, data = self.fixture(tmp)
            row['sha256'] = row['sha256'].upper()
            root = Path(tmp) / 'tools'
            original_tools, original_root = polish.TOOLS, polish.tools_root
            polish.TOOLS = [row]
            polish.tools_root = lambda: root
            try:
                polish.ensure_tools(download=lambda url, dest: Path(dest).write_bytes(data))
                self.assertTrue((root / 'fixture-tool' / 'tool.exe').is_file())
            finally:
                polish.TOOLS, polish.tools_root = original_tools, original_root

    def test_rejects_a_corrupt_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            row, data = self.fixture(tmp, corrupt=True)
            root = Path(tmp) / 'tools'
            original_tools, original_root = polish.TOOLS, polish.tools_root
            polish.TOOLS = [row]
            polish.tools_root = lambda: root
            try:
                with self.assertRaises(polish.PolishError):
                    polish.ensure_tools(download=lambda url, dest: Path(dest).write_bytes(data))
                self.assertFalse((root / 'fixture-tool' / 'tool.exe').exists())
            finally:
                polish.TOOLS, polish.tools_root = original_tools, original_root


class TransportTests(unittest.TestCase):
    """The default download transport (the #108 deploy defect):
    the unified env's bundled cert store rejects github.com,
    so a certificate-verification failure under Windows retries
    through curl.exe (the Windows store) -- and nothing else
    falls back, ever."""

    def _cert_error(self):
        import ssl
        import urllib.error
        return urllib.error.URLError(
            ssl.SSLCertVerificationError(
                '[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed'))

    def _run(self, urlretrieve, platform='win32', which='curl.exe',
             run_rc=0):
        """Run _default_download INSIDE the patched context (the
        patches die with the with block, so the call must happen
        there). Returns (dest, curl argv list, error or None)."""
        import subprocess as sp
        import urllib.request
        from unittest import mock
        calls = []

        def fake_run(argv, **kw):
            calls.append(argv)
            Path(argv[argv.index('-o') + 1]).write_bytes(b'ARCHIVE')
            return sp.CompletedProcess(argv, run_rc, '', 'curl boom')

        dest = Path(tempfile.mkdtemp()) / 'tool.zip'
        error = None
        with mock.patch.object(urllib.request, 'urlretrieve', urlretrieve), \
                mock.patch.object(sys, 'platform', platform), \
                mock.patch('shutil.which', lambda name: which), \
                mock.patch.object(sp, 'run', fake_run):
            try:
                polish._default_download(
                    'https://example.invalid/tool.zip', str(dest))
            except polish.PolishError as exc:
                error = exc
        return dest, calls, error

    def test_cert_failure_on_windows_retries_through_curl(self):
        def fail(url, dest):
            raise self._cert_error()
        dest, calls, error = self._run(fail)
        self.assertIsNone(error)
        self.assertEqual(dest.read_bytes(), b'ARCHIVE')
        self.assertEqual(len(calls), 1)
        self.assertIn('-fL', calls[0])
        self.assertIn('https://example.invalid/tool.zip', calls[0])

    def test_curl_failure_is_a_polish_error(self):
        def fail(url, dest):
            raise self._cert_error()
        dest, calls, error = self._run(fail, run_rc=22)
        self.assertIsNotNone(error)
        self.assertIn('curl exited 22', str(error))

    def test_non_cert_failure_never_falls_back(self):
        import urllib.error

        def fail(url, dest):
            raise urllib.error.URLError('connection refused')
        dest, calls, error = self._run(fail)
        self.assertIsNotNone(error)
        self.assertEqual(calls, [])

    def test_cert_failure_off_windows_never_falls_back(self):
        def fail(url, dest):
            raise self._cert_error()
        dest, calls, error = self._run(fail, platform='linux')
        self.assertIsNotNone(error)
        self.assertEqual(calls, [])

    def test_urllib_success_needs_no_curl(self):
        def ok(url, dest):
            Path(dest).write_bytes(b'ARCHIVE')
        dest, calls, error = self._run(ok)
        self.assertIsNone(error)
        self.assertEqual(dest.read_bytes(), b'ARCHIVE')
        self.assertEqual(calls, [])


class RealProbeTests(unittest.TestCase):
    """probe() against the REAL ffmpeg binary and REAL files --
    no fakes anywhere near it (PR #116). The shipped probe
    failed on every real file (its count run carried '-v error',
    which suppresses the status line it parses, and
    '-count_frames', removed in ffmpeg 7) while every other
    test in this file stubbed the probe out. This class is the
    standing antidote: it generates real clips with the real
    encoder and asserts probe() reads them true."""

    def _ffmpeg(self):
        """A real ffmpeg, or the test FAILS -- never skips
        (PR #117). A guard that goes silently green when its
        tool is missing is the same shape as the defect it
        guards: PR #116's deploy canary skipped both tests on
        a bare PATH before passing genuinely with the bundled
        binary added. Look on PATH, then at the Studio's
        bundled locations inside the tree."""
        import shutil
        found = shutil.which('ffmpeg')
        if found:
            return found
        here = Path(__file__).resolve().parent
        for candidate in (here / 'runtime' / 'ffmpeg' / 'ffmpeg.exe',
                          here / 'runtime' / 'ffmpeg' / 'ffmpeg'):
            if candidate.is_file():
                return str(candidate)
        self.fail('RealProbeTests require a real ffmpeg (PATH or '
                  'the Studio bundled runtime/ffmpeg) -- refusing '
                  'to skip the probe guard silently')

    def _make_clip(self, folder, name, size, rate, seconds,
                   audio=False):
        ffmpeg = self._ffmpeg()
        target = Path(folder) / name
        args = [ffmpeg, '-hide_banner', '-loglevel', 'error',
                '-f', 'lavfi', '-i',
                'testsrc=duration=%s:size=%s:rate=%s' % (seconds, size, rate)]
        if audio:
            args += ['-f', 'lavfi', '-i',
                     'sine=frequency=440:duration=%s' % seconds]
        args += ['-c:v', 'libx264', '-pix_fmt', 'yuv420p']
        if audio:
            args += ['-c:a', 'aac', '-shortest']
        args += [str(target), '-y']
        import subprocess
        subprocess.run(args, check=True, capture_output=True)
        return target

    def test_ffmpeg_absence_fails_loud(self):
        # The fail-loud path itself, exercised (Kavya's review
        # condition): with the PATH lookup and every bundled
        # candidate made to miss, _ffmpeg() must raise the
        # named failure -- not return None, not skip.
        import shutil
        from unittest import mock
        with mock.patch.object(shutil, 'which', return_value=None), \
                mock.patch.object(Path, 'is_file', return_value=False):
            with self.assertRaises(AssertionError) as caught:
                self._ffmpeg()
        self.assertIn('require a real ffmpeg', str(caught.exception))

    def test_probe_reads_a_real_video_only_clip(self):
        ffmpeg = self._ffmpeg()
        with tempfile.TemporaryDirectory() as tmp:
            clip = self._make_clip(tmp, 'v.mp4', '320x240', 10, 1)
            info = polish.probe(clip, ffmpeg)
        self.assertEqual((info['width'], info['height']), (320, 240))
        self.assertEqual(info['fps'], 10.0)
        self.assertEqual(info['frames'], 10)
        self.assertAlmostEqual(info['duration'], 1.0, delta=0.2)

    def test_probe_reads_a_real_clip_with_audio(self):
        # The H3 output shape that failed in production: a
        # video stream with a native audio track beside it.
        ffmpeg = self._ffmpeg()
        with tempfile.TemporaryDirectory() as tmp:
            clip = self._make_clip(tmp, 'av.mp4', '640x576', 24, 2,
                                   audio=True)
            info = polish.probe(clip, ffmpeg)
        self.assertEqual((info['width'], info['height']), (640, 576))
        self.assertEqual(info['fps'], 24.0)
        self.assertEqual(info['frames'], 48)
        self.assertAlmostEqual(info['duration'], 2.0, delta=0.2)


class FinishHookTests(unittest.TestCase):
    def test_polish_helper_stamps_the_row_and_restores_phase(self):
        import studio
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'video.mp4').write_bytes(b'ORIGINAL')
            row = dict(id='job1', settings=dict(workspace_id='ws'), phase='Generating')
            instance = studio.Studio.__new__(studio.Studio)
            instance.directory = folder
            original = polish.polish_stamp_for
            polish.polish_stamp_for = lambda source, **kw: dict(status='failed', reason='boom')
            try:
                instance._polish_completed_video(folder, row)
            finally:
                polish.polish_stamp_for = original
            self.assertEqual(row['polish'], dict(status='failed', reason='boom'))
            self.assertEqual(row['phase'], 'Generating')


if __name__ == '__main__':
    unittest.main()
