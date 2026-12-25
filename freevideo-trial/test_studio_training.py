"""LoRA training integration: recipe, datasets, installer, runner, promote."""
import io, json, struct, subprocess, sys, tempfile, threading, time, unittest, zipfile
import importlib.util, types
from unittest import mock
from pathlib import Path
from types import SimpleNamespace


def _pil_absent():
    try:
        return importlib.util.find_spec('PIL') is None
    except (ImportError, ValueError):
        return True


if _pil_absent():
    # The node-tests CI job's bare python has no Pillow, but the SDXL
    # registry-resolution test reaches it lazily at call time:
    # studio_training._resolve_sdxl_model imports studio_models, whose
    # chain (workspace_store -> studio_attachments) does
    # `from PIL import Image, ImageOps` at module level, so the test
    # errored there while passing everywhere PIL exists. Install a
    # minimal stand-in for the import only, in the spirit of
    # test_studio_remote_parity.py's scoped PIL stub:
    # studio_attachments uses Image/ImageOps solely inside its
    # thumbnail helper, which these tests never call, and the real
    # PIL is used untouched whenever it is present.
    _pil = types.ModuleType('PIL')
    _pil.Image = types.ModuleType('PIL.Image')
    _pil.ImageOps = types.ModuleType('PIL.ImageOps')
    sys.modules.setdefault('PIL', _pil)
    sys.modules.setdefault('PIL.Image', _pil.Image)
    sys.modules.setdefault('PIL.ImageOps', _pil.ImageOps)

import studio_training as tr


def make_safetensors(path, step=None):
    """A minimal safetensors file: header + dummy payload, with the
    training_info metadata AI-Toolkit stamps into every save."""
    meta = {'format': 'pt'}
    if step is not None: meta['training_info'] = json.dumps({'step': step, 'epoch': 1})
    header = json.dumps({'__metadata__': meta}).encode('utf-8')
    Path(path).write_bytes(struct.pack('<Q', len(header)) + header + b'weights')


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
                       'trigger_word: nyxieprime', 'optimizer: adamw8bit', 'folder_path: D:/data/datasets/nyxie',
                       'disable_sampling: true'):
            self.assertIn(needle, y)

    # --- PR #76: the SDXL trainer profile ---

    # The incumbent Qwen recipe, byte for byte, captured from the
    # pre-profile code for validate_params(dataset='nyxie',
    # steps=900) at the paths test_yaml_matches_recipe uses. Any
    # drift -- even whitespace -- fails the golden test below, so a
    # future arch enters as its own template instead of editing the
    # proven text. Regenerated ONCE deliberately by PR #80: the
    # only diff against the pre-#80 golden is the single added
    # line 'disable_sampling: true' in the train block (the
    # disable-sampling fix; see _build_yaml_qwen's docstring).
    QWEN_GOLDEN_YAML = """job: extension
config:
  name: nyxieprime-qwen21
  process:
    - type: sd_trainer
      training_folder: D:/data/out
      device: cuda:0
      trigger_word: nyxieprime
      network:
        type: lora
        linear: 32
        linear_alpha: 32
      save:
        dtype: float16
        save_every: 250
        max_step_saves_to_keep: 8
      datasets:
        - folder_path: D:/data/datasets/nyxie
          caption_ext: txt
          caption_dropout_rate: 0.05
          shuffle_tokens: false
          cache_latents_to_disk: true
          resolution: [512, 768]
      train:
        batch_size: 1
        steps: 900
        disable_sampling: true
        gradient_accumulation: 1
        train_unet: true
        train_text_encoder: false
        gradient_checkpointing: true
        noise_scheduler: flowmatch
        timestep_type: shift
        optimizer: adamw8bit
        lr: 0.0001
        ema_config: {use_ema: false}
        dtype: bf16
        cache_text_embeddings: true
      model:
        name_or_path: Comfy-Org/Qwen-Image-2.1
        arch: qwen_image_2
        quantize: true
        qtype: convrot8
        quantize_te: true
        qtype_te: convrot8
        low_vram: true
        model_kwargs: {rgba: false}
      sample:
        sampler: flowmatch
        sample_every: 250
        width: 832
        height: 1216
        prompts:
          - "nyxieprime, nude, hands behind back, neon streamer room, photorealistic"
          - "nyxieprime, tight red dress, hands behind back, photorealistic"
          - "a woman in a red dress, photorealistic"
        seed: 1667432369
        walk_seed: false
        guidance_scale: 3
        sample_steps: 25
"""

    def test_qwen_yaml_byte_identical_golden(self):
        p = tr.validate_params(dict(dataset='nyxie', steps=900))
        self.assertEqual(tr.build_yaml(p, 'D:/data/datasets/nyxie', 'D:/data/out'),
                         self.QWEN_GOLDEN_YAML)

    def test_sampling_disabled_in_every_run_yaml(self):
        # PR #80: train.disable_sampling is the pinned toolkit's
        # native switch (config_modules.py:567 in the pinned
        # source); it suppresses the baseline, boundary and final
        # sample batches at once -- sample_every tweaks cannot
        # reach the final batch. EVERY run the Studio writes gets
        # it: production and smoke, both profiles (the smoke
        # decision and its reasons live in _build_yaml_qwen's
        # docstring). The line must sit inside the train block --
        # the toolkit reads it from TrainConfig, so the same key
        # anywhere else would parse cleanly and do nothing.
        cases = (dict(dataset='nyxie', steps=900),
                 dict(dataset='nyxie', arch='sdxl', steps=500))
        for kwargs in cases:
            for smoke in (False, True):
                p = tr.validate_params(kwargs, smoke=smoke)
                if p['arch'] == 'sdxl':
                    # start() resolves the catalog id before
                    # build_yaml runs; mirror that here.
                    p['model'] = 'D:/models/RealVisXL_V5.0_fp16.safetensors'
                y = tr.build_yaml(p, 'D:/data/datasets/nyxie', 'D:/data/out')
                self.assertEqual(y.count('disable_sampling: true'), 1, (kwargs, smoke))
                self.assertTrue(y.index('      train:') < y.index('disable_sampling: true')
                                < y.index('      model:'), (kwargs, smoke))
                try:
                    import yaml
                except ImportError:
                    continue
                doc = yaml.safe_load(y)
                self.assertIs(doc['config']['process'][0]['train']['disable_sampling'], True,
                              (kwargs, smoke))

    def test_validate_arch_selector_and_profile_values(self):
        p = tr.validate_params(dict(dataset='nyxie', arch='sdxl'))
        self.assertEqual((p['arch'], p['model'], p['buckets']),
                         ('sdxl', 'image-sdxl-realvis', [512, 768]))
        q = tr.validate_params(dict(dataset='nyxie'))
        self.assertEqual((q['arch'], q['model']), ('qwen_image_2', 'Comfy-Org/Qwen-Image-2.1'))
        custom = tr.validate_params(dict(dataset='nyxie', arch='sdxl', buckets=[1024]))
        self.assertEqual(custom['buckets'], [1024])
        for bad in (dict(dataset='nyxie', arch='flux'),
                    dict(dataset='nyxie', arch='sdxl', buckets=[128]),
                    dict(dataset='nyxie', arch='sdxl', buckets=[4096]),
                    dict(dataset='nyxie', arch='sdxl', buckets='1024'),
                    dict(dataset='nyxie', arch='sdxl', buckets=[]),
                    dict(dataset='nyxie', arch='sdxl', model=' '),
                    dict(dataset='nyxie', arch='sdxl', model=7)):
            with self.assertRaises(ValueError, msg=str(bad)): tr.validate_params(bad)

    def test_sdxl_yaml_carries_the_spike_recipe(self):
        p = tr.validate_params(dict(dataset='nyxie', arch='sdxl', steps=500, save_every=250))
        # start() resolves the catalog id to the installed file
        # before build_yaml runs; the template sees the file path.
        p['model'] = 'D:/models/image-sdxl-realvis/RealVisXL_V5.0_fp16.safetensors'
        y = tr.build_yaml(p, 'D:/data/datasets/nyxie', 'D:/data/out')
        for needle in ('name: nyxieprime-sdxl', 'arch: sdxl',
                       'name_or_path: D:/models/image-sdxl-realvis/RealVisXL_V5.0_fp16.safetensors',
                       'linear: 32', 'linear_alpha: 32', 'batch_size: 1', 'steps: 500',
                       'save_every: 250', 'sample_every: 250', 'resolution: [512, 768]',
                       'trigger_word: nyxieprime', 'optimizer: adamw8bit', 'low_vram: true',
                       'cache_latents_to_disk: true', 'cache_text_embeddings: true',
                       'gradient_checkpointing: true', 'noise_scheduler: ddpm', 'sampler: ddpm',
                       'train_unet: true', 'train_text_encoder: false', 'disable_sampling: true'):
            self.assertIn(needle, y)
        # The Qwen-only keys the spike named stay out of the profile.
        for absent in ('quantize', 'convrot8', 'rgba', 'flowmatch', 'timestep_type', 'qwen'):
            self.assertNotIn(absent, y)

    def test_sdxl_yaml_parses(self):
        try: import yaml
        except ImportError: self.skipTest('PyYAML not available in this interpreter')
        p = tr.validate_params(dict(dataset='nyxie', arch='sdxl', steps=500))
        doc = yaml.safe_load(tr.build_yaml(p, 'D:/data/datasets/nyxie', 'D:/data/out'))
        process = doc['config']['process'][0]
        self.assertEqual(process['type'], 'sd_trainer')
        self.assertEqual(process['model']['arch'], 'sdxl')
        self.assertEqual(process['network']['linear'], 32)
        self.assertEqual(process['train']['batch_size'], 1)
        self.assertEqual(process['train']['steps'], 500)
        self.assertIs(process['train']['disable_sampling'], True)

    def test_sdxl_smoke_runs_through_the_same_gate(self):
        # The 20-step smoke is the SDXL profile's VRAM verdict; it
        # flows through the identical gate (steps forced to 20, fresh
        # start, smoke report) and writes an SDXL config.
        base = self.root / 'RealVisXL_V5.0_fp16.safetensors'; base.write_bytes(b'ckpt')
        service = self.fake_service("print('step 20/20', flush=True)")
        folder = self.root.parent / 'ws' / 'jobsdxlsmoke'; folder.mkdir(parents=True)
        job_file = folder / 'job.json'
        service.start(dict(id='6' * 32), dict(dataset='nyxie', arch='sdxl', smoke=True,
                                              model=str(base)), job_file)
        done = self.wait_status(job_file, {'completed'})
        config = (folder / 'config.yaml').read_text(encoding='utf-8')
        self.assertIn('arch: sdxl', config); self.assertIn('steps: 20', config)
        self.assertIn('name_or_path: ' + str(base), config)
        self.assertEqual(done['training_report']['verdict'], 'clean')
        self.assertEqual(done['training_report']['projected_full_steps'], 1500)
        self.assertEqual(done['training']['params']['arch'], 'sdxl')
        self.wait_drained(service)

    def test_sdxl_model_resolves_through_the_registry(self):
        make_dataset(self.root); make_toolkit(self.root)
        base = self.root / 'realvis.safetensors'; base.write_bytes(b'ckpt')
        seen = []
        class FakeModels:
            def resolved_entry(self, id):
                seen.append(id); return {'paths': [str(base)]}
        def popen(cmd, **kw):
            return subprocess.Popen([sys.executable, '-c', "print('step 500/500', flush=True)"], **kw)
        service = tr.TrainingService(self.root, thermal=FakeThermal(), popen=popen,
                                     psutil_module=None, models=FakeModels())
        folder = self.root.parent / 'ws' / 'jobsdxlreg'; folder.mkdir(parents=True)
        job_file = folder / 'job.json'
        service.start(dict(id='7' * 32), dict(dataset='nyxie', arch='sdxl', steps=500,
                                             save_every=250), job_file)
        done = self.wait_status(job_file, {'completed'})
        self.assertEqual(seen, ['image-sdxl-realvis'])
        self.assertIn('name_or_path: ' + str(base), (folder / 'config.yaml').read_text(encoding='utf-8'))
        self.assertEqual(done['training']['params']['model'], str(base))
        self.wait_drained(service)
        # No registry wired: a catalog id cannot resolve -- stated refusal.
        bare = tr.TrainingService(self.root, thermal=FakeThermal(), popen=popen, psutil_module=None)
        with self.assertRaisesRegex(ValueError, 'no model registry'):
            bare.start(dict(id='8' * 32), dict(dataset='nyxie', arch='sdxl'),
                       self.root.parent / 'ws' / 'jobbare' / 'job.json')
        # A non-SDXL catalog row is not a training base.
        with self.assertRaisesRegex(ValueError, 'SDXL checkpoint'):
            service._resolve_sdxl_model('video-h3')

    def test_sdxl_checkpoints_collect_by_step_and_promote(self):
        # Paired-rung collection and the catalog flow are arch-blind:
        # SDXL saves (same <name>_<step> + bare-final forms) collect
        # by step and promote like Qwen ones.
        out = self.root.parent / 'ws' / 'jobsdxlout' / 'output'; out.mkdir(parents=True)
        make_safetensors(out / 'nyxieprime-sdxl_000000500.safetensors', step=500)
        make_safetensors(out / 'nyxieprime-sdxl.safetensors', step=1500)
        found = tr.collect_outputs(out)
        self.assertEqual(sorted(c['step'] for c in found['checkpoints']), [500, 1500])
        entry = tr.promote(self.root, str(out / 'nyxieprime-sdxl_000000500.safetensors'),
                           'nyxie-sdxl-500')
        self.assertEqual(tr.catalog(self.root)[0]['id'], 'nyxie-sdxl-500')
        self.assertEqual(entry['sha256'], tr.catalog(self.root)[0]['sha256'])

    def test_parse_progress(self):
        self.assertEqual(tr.parse_progress('step 250/1500'), (250, 1500))
        self.assertEqual(tr.parse_progress(' 42%|████ | 630/1500 [10:00<14:00]'), (630, 1500))
        self.assertIsNone(tr.parse_progress('loss: 0.123'))
        self.assertIsNone(tr.parse_progress('step 2000/1500'))

    def test_parse_progress_takes_last_match_and_gates_total(self):
        # Regression (2026-12-22 live smoke job): tqdm rewrites one
        # line with \r, so a pipe chunk holds many bar states; the old
        # first-match search froze the report at step 3 of 20. A
        # sampling bar (total 25) trails the finished training bar in
        # the same stream -- the expected-total gate keeps it out.
        blob = ('nyxieprime-qwen21:   0%|          | 0/20 [00:00<?, ?s/it]'
                '\rnyxieprime-qwen21:  15%|#5        | 3/20 [47:30<4:29:10, 950.7s/it]'
                '\rnyxieprime-qwen21: 100%|##########| 20/20 [5:17:00<00:00, 950.7s/it]'
                '\rSampling: 100%|##########| 25/25 [00:30<00:00, 1.2s/it]')
        self.assertEqual(tr.parse_progress(blob, expected_total=20), (20, 20))
        self.assertEqual(tr.parse_progress(blob), (25, 25))  # ungated, the sample bar wins -- hence the gate
        self.assertIsNone(tr.parse_progress('caching latents: 817/817 [10:00<00:00]', expected_total=1500))
        self.assertEqual(tr.parse_progress('caching latents: 817/817 [10:00<00:00]'), (817, 817))

    def test_checkpoint_step_comes_from_metadata_not_the_model_name(self):
        out = self.root / 'job' / 'output'; out.mkdir(parents=True)
        bare = out / 'nyxieprime-qwen21.safetensors'
        make_safetensors(bare, step=20)
        self.assertEqual(tr.checkpoint_step(bare), 20)  # not 21 from 'qwen21'
        self.assertEqual(tr.collect_outputs(out)['checkpoints'][0]['step'], 20)
        mystery = out / 'other-qwen21.safetensors'; mystery.write_bytes(b'not a safetensors file')
        self.assertIsNone(tr.checkpoint_step(mystery))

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

    def test_install_pins_torch_stack_and_verifies_imports(self):
        # INSTALL_FIXLIST #14: the venv must land the pinned torch
        # stack from the CUDA index and pass an import check before
        # the install may call itself done.
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as zf:
            zf.writestr('ai-toolkit-abc/run.py', '# real-ish')
            zf.writestr('ai-toolkit-abc/requirements.txt', '')
        payload = buffer.getvalue()
        calls = []
        def opener(url, timeout=None): return io.BytesIO(payload)
        def runner(cmd, check=False):
            calls.append(cmd)
            if '-m' in cmd and 'venv' in cmd: (self.root / 'venv').mkdir(exist_ok=True)
            return SimpleNamespace(returncode=0)
        result = tr.install_toolkit(self.root, opener=opener, runner=runner)
        self.assertEqual(result['state'], 'installed')
        pip_calls = [c for c in calls if 'pip' in c]
        pin = next(c for c in pip_calls if '--index-url' in c)
        self.assertIn(tr.TORCH_INDEX, pin)
        for spec in tr.TORCH_STACK: self.assertIn(spec, pin)
        checks = [c for c in calls if '-c' in c and any(tr.TRAINING_IMPORT_CHECK == a for a in c)]
        self.assertEqual(len(checks), 1)

    def test_install_fails_loudly_when_import_check_fails(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as zf:
            zf.writestr('ai-toolkit-abc/run.py', '# real-ish')
            zf.writestr('ai-toolkit-abc/requirements.txt', '')
        payload = buffer.getvalue()
        def opener(url, timeout=None): return io.BytesIO(payload)
        def runner(cmd, check=False):
            if '-m' in cmd and 'venv' in cmd: (self.root / 'venv').mkdir(exist_ok=True)
            if '-c' in cmd: return SimpleNamespace(returncode=1)
            return SimpleNamespace(returncode=0)
        with self.assertRaisesRegex(ValueError, 'import check'):
            tr.install_toolkit(self.root, opener=opener, runner=runner)

    def _toolkit_payload(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w') as zf:
            zf.writestr('ai-toolkit-abc/run.py', '# real-ish')
            zf.writestr('ai-toolkit-abc/requirements.txt', '')
        return buffer.getvalue()

    def test_install_force_reinstalls_a_cpu_flavored_torch(self):
        # Debts PR: the requirements resolve lands a CPU-only torch
        # of the pinned version, so pip calls the plain stack
        # install "already satisfied" and no-ops (the PR #62 voice
        # deployment defect, second site). The flavor probe must
        # catch it and the install must force the reinstall.
        payload = self._toolkit_payload()
        state = {'cuda': False}; calls = []
        def opener(url, timeout=None): return io.BytesIO(payload)
        def runner(cmd, check=False):
            calls.append(cmd)
            if '-m' in cmd and 'venv' in cmd: (self.root / 'venv').mkdir(exist_ok=True)
            if 'pip' in cmd and '--force-reinstall' in cmd: state['cuda'] = True
            if '-c' in cmd and tr.TORCH_FLAVOR_CHECK in cmd:
                return SimpleNamespace(returncode=0 if state['cuda'] else 1)
            return SimpleNamespace(returncode=0)
        result = tr.install_toolkit(self.root, opener=opener, runner=runner)
        self.assertEqual(result['state'], 'installed')
        stack = [c for c in calls if 'pip' in c and '--index-url' in c]
        self.assertEqual(len(stack), 2)
        self.assertNotIn('--force-reinstall', stack[0])
        self.assertIn('--force-reinstall', stack[1])
        self.assertIn(tr.TORCH_INDEX, stack[1])

    def test_install_fails_loudly_when_torch_flavor_never_lands(self):
        # Imports pass (a CPU torch imports fine) but the flavor
        # probe never passes, even after the forced reinstall: the
        # install must fail loudly, never report itself done.
        payload = self._toolkit_payload()
        def opener(url, timeout=None): return io.BytesIO(payload)
        def runner(cmd, check=False):
            if '-m' in cmd and 'venv' in cmd: (self.root / 'venv').mkdir(exist_ok=True)
            if '-c' in cmd and tr.TORCH_FLAVOR_CHECK in cmd:
                return SimpleNamespace(returncode=1)
            return SimpleNamespace(returncode=0)
        with self.assertRaisesRegex(ValueError, 'not the pinned CUDA build'):
            tr.install_toolkit(self.root, opener=opener, runner=runner)

    def test_already_installed_repairs_a_cpu_flavored_venv(self):
        # The stamp matches, but the venv's torch lost its flavor
        # (or never had it): already-installed must not pass over
        # it -- it repairs in place, with no re-download.
        payload = self._toolkit_payload()
        def opener(url, timeout=None): return io.BytesIO(payload)
        def healthy(cmd, check=False):
            if '-m' in cmd and 'venv' in cmd: (self.root / 'venv').mkdir(exist_ok=True)
            return SimpleNamespace(returncode=0)
        first = tr.install_toolkit(self.root, opener=opener, runner=healthy)
        self.assertEqual(first['state'], 'installed')
        state = {'cuda': False}; calls = []; downloads = []
        def opener2(url, timeout=None): downloads.append(url); return io.BytesIO(payload)
        def runner(cmd, check=False):
            calls.append(cmd)
            if 'pip' in cmd and '--force-reinstall' in cmd: state['cuda'] = True
            if '-c' in cmd and tr.TORCH_FLAVOR_CHECK in cmd:
                return SimpleNamespace(returncode=0 if state['cuda'] else 1)
            return SimpleNamespace(returncode=0)
        second = tr.install_toolkit(self.root, opener=opener2, runner=runner)
        self.assertEqual(second['state'], 'already-installed')
        self.assertEqual(downloads, [])
        forced = [c for c in calls if 'pip' in c and '--force-reinstall' in c]
        self.assertEqual(len(forced), 1)

    def test_already_installed_with_cuda_flavor_runs_no_pip(self):
        # Present + right flavor is genuinely satisfied: the
        # already-installed path runs no pip at all.
        payload = self._toolkit_payload()
        def opener(url, timeout=None): return io.BytesIO(payload)
        def healthy(cmd, check=False):
            if '-m' in cmd and 'venv' in cmd: (self.root / 'venv').mkdir(exist_ok=True)
            return SimpleNamespace(returncode=0)
        tr.install_toolkit(self.root, opener=opener, runner=healthy)
        calls = []
        def recording(cmd, check=False):
            calls.append(cmd); return SimpleNamespace(returncode=0)
        second = tr.install_toolkit(self.root, opener=opener, runner=recording)
        self.assertEqual(second['state'], 'already-installed')
        self.assertEqual([c for c in calls if 'pip' in c], [])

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

    def wait_status(self, job_file, want, timeout=120):
        # Condition-based wait with a generous deadline (hardened
        # 2026-12-24): the old 20s cap flaked on CI, where the full
        # node --test suite runs in parallel and process spawn plus
        # watcher-thread scheduling can stall for many seconds on a
        # loaded windows-latest runner. The condition, not the clock,
        # decides success.
        deadline = time.time() + timeout
        row = None
        while time.time() < deadline:
            try: row = json.loads(Path(job_file).read_text(encoding='utf-8'))
            except (OSError, ValueError): row = None
            if row and row['status'] in want: return row
            time.sleep(0.1)
        raise AssertionError(f'job never reached {want}: {row}')

    def wait_drained(self, service, timeout=60):
        # _finish pops the job only after its final write; waiting for the
        # pop keeps TemporaryDirectory cleanup from racing the watcher /
        # reader threads on Windows, where open files cannot be deleted.
        # Generous deadline (hardened 2026-12-24): the old 10s cap could
        # expire silently under CI load, handing cleanup a still-busy
        # tree and failing the test in TemporaryDirectory.cleanup.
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

    def test_finish_waits_for_reader_to_drain_final_progress(self):
        # Regression (PR #78 push leg, run 51732946880): a completed
        # 20-step smoke finalized with training.step 10. The watcher
        # saw the trainer exit and _finish read job['step'] while the
        # reader thread had not yet drained the pipe's final line --
        # the terminal record settled from a stale read (the sibling
        # reconcile test never caught it: its checkpoint metadata
        # supplies step 20 even when the log parse lags). The gate
        # below forces the interleaving deterministically: the reader
        # cannot parse the second progress line until the gate opens,
        # so a service that finalizes early writes its terminal
        # record (step 10) while the gate is held, and a settled
        # service cannot complete at all until the drain finishes.
        gate = threading.Event()
        real_parse = tr.parse_progress
        calls = []
        def gated_parse(line, expected_total=None):
            calls.append(line)
            if len(calls) > 1: gate.wait(30)
            return real_parse(line, expected_total)
        folder = self.root.parent / 'ws' / 'jobdrain'; folder.mkdir(parents=True)
        job_file = folder / 'job.json'
        service = self.fake_service("print('step 10/20', flush=True); print('step 20/20', flush=True)")
        terminal = None
        with mock.patch.object(tr, 'parse_progress', gated_parse):
            try:
                service.start(dict(id='9' * 32, workspace='free-work'), dict(dataset='nyxie', smoke=True), job_file)
                # Condition: the reader consumed the first line (step
                # 10 is on the record) and is parked in the gated
                # second parse; the trainer itself has already exited.
                deadline = time.time() + 30
                row = None
                while time.time() < deadline:
                    try: row = json.loads(Path(job_file).read_text(encoding='utf-8'))
                    except (OSError, ValueError): row = None
                    if row and row.get('training', {}).get('step') == 10: break
                    time.sleep(0.05)
                self.assertIsNotNone(row)
                self.assertEqual(row['training']['step'], 10)
                # Observation window, not synchronization: the
                # watcher's poll cadence is 2s, so a service that
                # finalizes on exit writes its terminal record well
                # inside 10s. A settled service writes nothing here.
                deadline = time.time() + 10
                while time.time() < deadline and terminal is None:
                    try: row = json.loads(Path(job_file).read_text(encoding='utf-8'))
                    except (OSError, ValueError): row = None
                    if row and row['status'] in ('completed', 'failed', 'cancelled'): terminal = row
                    else: time.sleep(0.05)
            finally:
                gate.set()
            done = terminal or self.wait_status(job_file, {'completed'})
        self.assertEqual(done['status'], 'completed')
        self.assertEqual(done['training']['step'], 20)
        self.assertEqual(done['training_report']['steps_done'], 20)
        self.wait_drained(service)

    def test_smoke_report_reconciles_with_checkpoint_metadata(self):
        # Regression (2026-12-22 live job 152efc66): the report said
        # steps_done=3 / sec_per_step=6337.91 for a clean 20-step run
        # because the reader took the first tqdm state in each pipe
        # chunk. This fake trainer emits the same output shape -- a
        # \r-rewritten bar plus a trailing sampling bar -- and writes
        # its final bare-named checkpoint with training_info step 20.
        folder = self.root.parent / 'ws' / 'jobsmoke'; folder.mkdir(parents=True)
        save_root = folder / 'output' / 'nyxieprime-qwen21'
        script = (
            "import json,os,struct;"
            f"os.makedirs(r'{save_root}',exist_ok=True);"
            "meta=json.dumps({'__metadata__':{'format':'pt','training_info':json.dumps({'step':20,'epoch':1})}}).encode();"
            f"open(r'{save_root / 'nyxieprime-qwen21.safetensors'}','wb').write(struct.pack('<Q',len(meta))+meta+b'w');"
            "print('nyxieprime-qwen21:  15%|#5        | 3/20 [47:30<4:29:10, 950.7s/it]"
            "\\rnyxieprime-qwen21: 100%|##########| 20/20 [5:17:00<00:00, 950.7s/it]',flush=True);"
            "print('Sampling: 100%|##########| 25/25 [00:30<00:00, 1.2s/it]',flush=True)"
        )
        service = self.fake_service(script)
        job_file = folder / 'job.json'
        service.start(dict(id='1' * 32), dict(dataset='nyxie', smoke=True), job_file)
        done = self.wait_status(job_file, {'completed'})
        report = done['training_report']
        self.assertEqual(report['steps_done'], 20)
        self.assertAlmostEqual(report['sec_per_step'] * 20, report['seconds'], delta=0.5)
        self.assertEqual(done['training']['checkpoints'][0]['step'], 20)
        self.wait_drained(service)

    def test_resume_from_catalog_lora_warm_starts(self):
        job = self.root.parent / 'proj' / 'lora-training' / 'job1' / 'output'
        job.mkdir(parents=True); ck = job / 'ckpt_000000500.safetensors'; ck.write_bytes(b'weights')
        entry = tr.promote(self.root, str(ck), 'nyxie-v0')
        service = self.fake_service("print('step 100/100', flush=True)")
        folder = self.root.parent / 'ws' / 'jobwarm'; folder.mkdir(parents=True)
        job_file = folder / 'job.json'
        service.start(dict(id='2' * 32), dict(dataset='nyxie', steps=100, resume_from='nyxie-v0'), job_file)
        done = self.wait_status(job_file, {'completed'})
        config = (folder / 'config.yaml').read_text(encoding='utf-8')
        self.assertIn('pretrained_lora_path: ' + entry['path'], config)
        self.assertIn('training_folder: ' + str(folder / 'output'), config)
        self.assertEqual(done['training']['params']['resume_mode'], 'pretrained')
        self.assertEqual(done['training']['params']['resume_path'], entry['path'])
        self.wait_drained(service)

    def test_resume_from_prior_job_continues_in_its_folder(self):
        prior_id = 'f' * 32
        prior_out = self.root.parent / 'ws' / prior_id / 'output'
        save_root = prior_out / 'nyxieprime-qwen21'; save_root.mkdir(parents=True)
        make_safetensors(save_root / 'nyxieprime-qwen21.safetensors', step=250)
        service = self.fake_service("print('step 300/1500', flush=True)")
        folder = self.root.parent / 'ws' / 'jobnext'; folder.mkdir(parents=True)
        job_file = folder / 'job.json'
        # A total at or below the reached step is a lie; refuse it.
        with self.assertRaisesRegex(ValueError, 'already reached step 250'):
            service.start(dict(id='3' * 32), dict(dataset='nyxie', steps=250, resume_from=prior_id),
                          self.root.parent / 'ws' / 'jobbad' / 'job.json')
        service.start(dict(id='4' * 32), dict(dataset='nyxie', steps=1500, resume_from=prior_id), job_file)
        done = self.wait_status(job_file, {'completed'})
        config = (folder / 'config.yaml').read_text(encoding='utf-8')
        self.assertIn('training_folder: ' + str(prior_out), config)
        params = done['training']['params']
        self.assertEqual(params['resume_mode'], 'resume'); self.assertEqual(params['resume_start_step'], 250)
        self.assertEqual(done['training']['checkpoints'][0]['step'], 250)
        self.assertEqual(done['training']['step'], 300)
        self.wait_drained(service)

    def test_resume_rejections(self):
        with self.assertRaisesRegex(ValueError, 'smoke'):
            tr.validate_params(dict(dataset='nyxie', resume_from='x'), smoke=True)
        with self.assertRaisesRegex(ValueError, 'resume_from'):
            tr.validate_params(dict(dataset='nyxie', resume_from='  '))
        service = self.fake_service("print('never')")
        folder = self.root.parent / 'ws' / 'jobx'; folder.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'Cannot continue from'):
            service.start(dict(id='5' * 32), dict(dataset='nyxie', resume_from='no-such-thing'), folder / 'job.json')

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
        # Condition wait, not a fixed sleep (hardened 2026-12-24): the
        # old time.sleep(0.5) assumed the subprocess was up within half
        # a second, which a loaded CI runner does not guarantee.
        self.wait_status(job_file, {'running'})
        service.cancel('d' * 32)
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


class ResolveCatalogLoraTests(unittest.TestCase):
    """PR #77: generation resolves a trained LoRA through the
    SAME catalog promote() writes -- by id, with the file's bytes
    verified against the SHA promote() pinned. The fixture is a
    real promote() of a training checkpoint, so resolver and
    promoter can never drift onto different catalogs."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'lora-training'
        source = (Path(self.temp.name) / 'job-x' / 'output'
                  / 'nyxieprime-sdxl_000000500.safetensors')
        source.parent.mkdir(parents=True)
        source.write_bytes(b'trained-lora-bytes')
        self.entry = tr.promote(self.root, str(source),
                                'nyxie-sdxl-500')

    def test_resolves_the_promoted_entry(self):
        got = tr.resolve_catalog_lora(self.root, 'nyxie-sdxl-500')
        self.assertEqual(got['id'], 'nyxie-sdxl-500')
        self.assertEqual(got['path'], self.entry['path'])
        self.assertEqual(got['sha256'], self.entry['sha256'])

    def test_unknown_id_is_a_stated_refusal(self):
        with self.assertRaises(ValueError) as caught:
            tr.resolve_catalog_lora(self.root, 'no-such-lora')
        self.assertIn('unknown training-catalog LoRA id',
                      str(caught.exception))

    def test_missing_file_is_a_stated_refusal(self):
        Path(self.entry['path']).unlink()
        with self.assertRaises(ValueError) as caught:
            tr.resolve_catalog_lora(self.root, 'nyxie-sdxl-500')
        self.assertIn('missing', str(caught.exception))

    def test_sha_mismatch_is_a_stated_refusal(self):
        Path(self.entry['path']).write_bytes(b'tampered bytes')
        with self.assertRaises(ValueError) as caught:
            tr.resolve_catalog_lora(self.root, 'nyxie-sdxl-500')
        self.assertIn('SHA-256', str(caught.exception))

    def test_empty_id_is_a_stated_refusal(self):
        with self.assertRaises(ValueError):
            tr.resolve_catalog_lora(self.root, '')
        with self.assertRaises(ValueError):
            tr.resolve_catalog_lora(self.root, None)


if __name__ == '__main__':
    unittest.main()
