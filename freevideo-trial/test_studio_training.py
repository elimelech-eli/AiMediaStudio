"""LoRA training integration: recipe, datasets, installer, runner, promote."""
import io, json, subprocess, sys, tempfile, time, unittest, zipfile
from pathlib import Path
from types import SimpleNamespace

import studio_training as tr


def make_dataset(root, name='nyxie', count=3, captioned=3):
    folder = Path(root) / 'datasets' / name
    folder.mkdir(parents=True)
    for i in range(count):
        (folder / f'shot{i}.png').write_bytes(b'png')
        if i < captioned: (folder / f'shot{i}.txt').write_text('nyxieprime, pose', encoding='utf-8')
    return folder


def make_toolkit(root):
    root = Path(root)
    (root / 'toolkit').mkdir(parents=True); (root / 'toolkit' / 'run.py').write_text('# fake')
    (root / 'venv').mkdir()
    (root / 'toolkit' / 'install-stamp.json').write_text(json.dumps(
        dict(commit=tr.TOOLKIT['commit'], archive_sha256='x')), encoding='utf-8')


class FakeThermal:
    def __init__(self, temp=65.0, cooling=False):
        self.sensor = SimpleNamespace(available=temp is not None,
                                      read=lambda force=False: dict(temp_c=temp) if temp is not None else None)
        self._state = dict(temp_c=temp, cooling=cooling, resume_c=74, pause_c=83, warn_c=78)
    def refresh(self): return dict(self._state)
    def state(self): return dict(self._state)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'lora-training'; self.root.mkdir(parents=True)

    def test_defaults_are_the_proven_recipe(self):
        p = tr.validate_params(dict(dataset='nyxie'))
        self.assertEqual((p['trigger'], p['rank'], p['steps']), ('nyxieprime', 32, 1500))
        self.assertEqual((p['lr'], p['batch'], p['save_every'], p['buckets']), (1e-4, 1, 250, [512, 768]))
        self.assertFalse(p['smoke'])

    def test_smoke_forces_20_steps_and_remembers_full_run(self):
        p = tr.validate_params(dict(dataset='nyxie', steps=1500), smoke=True)
        self.assertEqual(p['steps'], 20); self.assertEqual(p['full_steps'], 1500); self.assertTrue(p['smoke'])

    def test_validation_rejects_bad_inputs(self):
        for bad in (dict(dataset='../escape'), dict(dataset='nyxie', trigger='1bad'),
                    dict(dataset='nyxie', rank=2), dict(dataset='nyxie', lr=1.0),
                    dict(dataset='nyxie', steps=5)):
            with self.assertRaises(ValueError, msg=str(bad)): tr.validate_params(bad)

    def test_yaml_matches_recipe(self):
        p = tr.validate_params(dict(dataset='nyxie', steps=900))
        y = tr.build_yaml(p, 'D:/data/datasets/nyxie', 'D:/data/out')
        for needle in ('arch: qwen_image_2', 'qtype: convrot8', 'low_vram: true', 'linear: 32',
                       'steps: 900', 'save_every: 250', 'sample_every: 250', 'resolution: [512, 768]',
                       'trigger_word: nyxieprime', 'optimizer: adamw8bit', 'folder_path: D:/data/datasets/nyxie'):
            self.assertIn(needle, y)

    def test_parse_progress(self):
        self.assertEqual(tr.parse_progress('step 250/1500'), (250, 1500))
        self.assertEqual(tr.parse_progress(' 42%|████ | 630/1500 [10:00<14:00]'), (630, 1500))
        self.assertIsNone(tr.parse_progress('loss: 0.123'))
        self.assertIsNone(tr.parse_progress('step 2000/1500'))

    def test_inspect_dataset_counts_and_missing_captions(self):
        make_dataset(self.root, captioned=2)
        info = tr.inspect_dataset(self.root, 'nyxie')
        self.assertEqual((info['images'], info['captioned'], info['missing_captions']), (3, 2, ['shot2.png']))
        self.assertFalse(info['ok'])
        (self.root / 'datasets' / 'nyxie' / 'shot2.txt').write_text('x')
        self.assertTrue(tr.inspect_dataset(self.root, 'nyxie')['ok'])

    def test_collect_outputs_maps_samples_to_checkpoints(self):
        out = self.root / 'job' / 'output'; (out / 'samples').mkdir(parents=True)
        (out / 'nyxieprime_000000250.safetensors').write_bytes(b'ckpt')
        (out / 'samples' / 'sample_000000250.jpg').write_bytes(b'img')
        found = tr.collect_outputs(out)
        self.assertEqual(found['checkpoints'][0]['step'], 250)
        self.assertEqual(found['checkpoints'][0]['samples'][0]['name'], 'sample_000000250.jpg')
        self.assertTrue(found['checkpoints'][0]['rel'].endswith('.safetensors'))

    def test_install_is_pinned_and_idempotent(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as zf:
            zf.writestr('ai-toolkit-abc/run.py', '# real-ish')
            zf.writestr('ai-toolkit-abc/requirements.txt', '')
        payload = buffer.getvalue()
        calls = []
        def opener(url, timeout=None):
            calls.append(url); return io.BytesIO(payload)
        def runner(cmd, check=False):
            calls.append(cmd[1] if len(cmd) > 1 else cmd[0])
            if '-m' in cmd and 'venv' in cmd: (self.root / 'venv').mkdir(exist_ok=True)
        first = tr.install_toolkit(self.root, opener=opener, runner=runner)
        self.assertEqual(first['state'], 'installed'); self.assertTrue(first['installed'])
        self.assertEqual(first['commit'], tr.TOOLKIT['commit']); self.assertTrue(first['archive_sha256'])
        second = tr.install_toolkit(self.root, opener=opener, runner=runner)
        self.assertEqual(second['state'], 'already-installed')
        self.assertEqual(len([c for c in calls if isinstance(c, str) and c.startswith('http')]), 1)  # one download only

    def test_promote_copies_with_sha_and_refuses_clobber(self):
        job = self.root.parent / 'proj' / 'lora-training' / 'job1' / 'output'
        job.mkdir(parents=True); ck = job / 'ckpt_000000500.safetensors'; ck.write_bytes(b'weights')
        entry = tr.promote(self.root, str(ck), 'nyxie-v1')
        self.assertEqual(entry['id'], 'nyxie-v1'); self.assertEqual(len(entry['sha256']), 64)
        self.assertEqual(tr.catalog(self.root)[0]['sha256'], entry['sha256'])
        ck.write_bytes(b'different')
        with self.assertRaisesRegex(ValueError, 'already uses this catalog name'):
            tr.promote(self.root, str(ck), 'nyxie-v1')
        # A checkpoint outside the Studio data tree is refused. Use a real
        # second temp dir: a hard-coded '/tmp/...' path does not exist on
        # Windows runners and made this test error instead of pass there.
        other = tempfile.TemporaryDirectory(); self.addCleanup(other.cleanup)
        outside = Path(other.name) / 'studio-training-outside.safetensors'; outside.write_bytes(b'x')
        with self.assertRaisesRegex(ValueError, 'training job'):
            tr.promote(self.root, str(outside), 'x')

    def fake_service(self, script, temp=65.0):
        make_dataset(self.root); make_toolkit(self.root)
        def popen(cmd, **kw):
            return subprocess.Popen([sys.executable, '-c', script], **kw)
        return tr.TrainingService(self.root, thermal=FakeThermal(temp), popen=popen, psutil_module=None)

    def wait_status(self, job_file, want, timeout=20):
        deadline = time.time() + timeout
        while time.time() < deadline:
            row = json.loads(Path(job_file).read_text(encoding='utf-8'))
            if row['status'] in want: return row
            time.sleep(0.1)
        raise AssertionError(f'job never reached {want}: {row}')

    def wait_drained(self, service, timeout=10):
        # _finish pops the job only after its final write; waiting for the
        # pop keeps TemporaryDirectory cleanup from racing the watcher /
        # reader threads on Windows, where open files cannot be deleted.
        deadline = time.time() + timeout
        while service.jobs and time.time() < deadline: time.sleep(0.05)

    def test_service_runs_and_reports_smoke(self):
        service = self.fake_service("print('step 10/20', flush=True); print('step 20/20', flush=True)")
        folder = self.root.parent / 'ws' / 'job1'; folder.mkdir(parents=True)
        job_file = folder / 'job.json'
        row = dict(id='a' * 32, workspace='free-work')
        service.start(row, dict(dataset='nyxie', smoke=True), job_file)
        done = self.wait_status(job_file, {'completed'})
        self.assertEqual(done['training']['step'], 20)
        report = done['training_report']
        self.assertEqual(report['verdict'], 'clean'); self.assertFalse(report['oom'])
        self.assertEqual(report['projected_full_steps'], 1500)
        self.assertGreater(report['sec_per_step'], 0)
        self.assertTrue((folder / 'config.yaml').is_file())
        self.assertIn('steps: 20', (folder / 'config.yaml').read_text(encoding='utf-8'))
        self.wait_drained(service)

    def test_service_refuses_to_start_without_sensor(self):
        service = self.fake_service("print('never')", temp=None)
        folder = self.root.parent / 'ws' / 'job2'; folder.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'refuses to start'):
            service.start(dict(id='b' * 32), dict(dataset='nyxie'), folder / 'job.json')

    def test_service_requires_installed_toolkit_and_ready_dataset(self):
        service = tr.TrainingService(self.root, thermal=FakeThermal(), psutil_module=None)
        folder = self.root.parent / 'ws' / 'job3'; folder.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'not training-ready'):
            service.start(dict(id='c' * 32), dict(dataset='nyxie'), folder / 'job.json')
        make_dataset(self.root)
        with self.assertRaisesRegex(ValueError, 'not installed'):
            service.start(dict(id='c' * 32), dict(dataset='nyxie'), folder / 'job.json')

    def test_cancel_kills_and_marks_cancelled(self):
        service = self.fake_service("import time; print('step 1/1500', flush=True); time.sleep(60)")
        folder = self.root.parent / 'ws' / 'job4'; folder.mkdir(parents=True)
        job_file = folder / 'job.json'
        service.start(dict(id='d' * 32), dict(dataset='nyxie'), job_file)
        time.sleep(0.5); service.cancel('d' * 32)
        self.assertEqual(self.wait_status(job_file, {'cancelled'})['status'], 'cancelled')
        self.wait_drained(service)

    def test_thermal_suspend_resume_uses_process_tree(self):
        events = []
        class FakeProc:
            def __init__(self, pid): self.pid = pid
            def children(self, recursive=True): return []
            def suspend(self): events.append('suspend')
            def resume(self): events.append('resume')
        service = self.fake_service("import time; time.sleep(60)")
        folder = self.root.parent / 'ws' / 'job5'; folder.mkdir(parents=True)
        job_file = folder / 'job.json'
        service.start(dict(id='e' * 32), dict(dataset='nyxie'), job_file)
        service.psutil = SimpleNamespace(Process=lambda pid: FakeProc(pid))
        self.assertTrue(service.thermal_suspend('e' * 32))
        self.assertTrue(service.thermal_resume('e' * 32))
        self.assertEqual(events, ['suspend', 'resume'])
        service.psutil = None  # fake tree has no kill(); cancel via the real proc
        service.cancel('e' * 32); self.wait_status(job_file, {'cancelled'})
        self.wait_drained(service)


if __name__ == '__main__':
    unittest.main()
