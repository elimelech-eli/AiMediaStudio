"""Per-job finish-lane toggles (PR #136).

Eli's principle: every step in the pipeline should be
toggleable, in the UI and through the handling. The
finish lane's three stages (polish, face swap, skin
match) take per-job payload booleans -- 'polish',
'face_swap', 'skin_match' -- absent means ON (the
standing default; untoggled jobs' records are exactly
what they were). A stage toggled off never runs and
never waits for admission; it names its own skip on
its own stamp field ('skipped', reason 'disabled by
finish toggle' -- the #132 rule, no silent absences),
and the stages left on compose on whatever it left
them. Tests enter through the real seams: prepare()
(the settings stamp both video engines carry), hub
capture end to end (the #126 lesson), and the lane
itself with stub stage seams (the #130 harness).
"""
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import studio

if not hasattr(subprocess, 'CREATE_NO_WINDOW'):
    subprocess.CREATE_NO_WINDOW = 0


class RootPatchMixin:
    def patch_roots(self):
        self.temp = tempfile.TemporaryDirectory(dir=studio.ROOT / 'tmp')
        self.root = Path(self.temp.name)
        self.patches = [
            patch.object(studio, 'UPLOADS', self.root / 'uploads'),
            patch.object(studio, 'JOBS', self.root / 'jobs'),
            patch.object(studio, 'IMAGE_JOBS', self.root / 'image-jobs'),
            patch.object(studio, 'VOICE_DATA', self.root / 'voices')]
        import shutil
        if not Path(studio.FFMPEG).exists() and shutil.which('ffmpeg'):
            self.patches.append(
                patch.object(studio, 'FFMPEG', shutil.which('ffmpeg')))
        for p in self.patches:
            p.start()
        studio.UPLOADS.mkdir()
        studio.JOBS.mkdir()
        self.addCleanup(self._unpatch)

    def _unpatch(self):
        for p in self.patches:
            p.stop()
        self.temp.cleanup()


class PrepareToggleTests(RootPatchMixin, unittest.TestCase):
    def setUp(self):
        self.patch_roots()

    def options(self, **extra):
        return dict(prompt='She crosses the room.', quality='high',
                    size='source', seconds=3, **extra)

    def test_toggles_stamp_into_settings(self):
        _c, settings = studio.prepare(
            self.options(polish=False, skin_match=False),
            studio.JOBS / 't1')
        self.assertEqual(settings['finish_toggles'],
                         {'polish': False, 'skin_match': False})

    def test_explicit_on_is_recorded_too(self):
        _c, settings = studio.prepare(
            self.options(face_swap=True), studio.JOBS / 't2')
        self.assertEqual(settings['finish_toggles'],
                         {'face_swap': True})

    def test_no_toggles_stamps_none(self):
        _c, settings = studio.prepare(
            self.options(), studio.JOBS / 't3')
        self.assertIsNone(settings['finish_toggles'])

    def test_non_bool_refuses_by_name(self):
        with self.assertRaises(ValueError) as caught:
            studio.prepare(self.options(polish='no'), studio.JOBS / 't4')
        self.assertIn("'polish'", str(caught.exception))
        with self.assertRaises(ValueError):
            studio.stage_toggles_from({'face_swap': 0},
                                      studio.FINISH_TOGGLE_KEYS)

    def test_contract_is_general_not_finish_shaped(self):
        # The validator takes any pipeline's stage list:
        # a future stage plugs in by naming its keys,
        # with no finish-specific code anywhere.
        self.assertEqual(
            studio.stage_toggles_from({'upscale': False},
                                      ('upscale', 'detail')),
            {'upscale': False})
        self.assertIsNone(
            studio.stage_toggles_from({}, ('upscale', 'detail')))


class CaptureToggleTests(RootPatchMixin, unittest.TestCase):
    """Through the REAL hub capture, then prepare: the
    toggle keys survive the route submissions take,
    untouched by enrich, and land in the settings the
    lane reads."""

    def setUp(self):
        from studio_workspaces import StudioHub
        from workspace_store import WorkspaceStore, atomic
        self.patch_roots()
        (studio.UPLOADS / 'anchor.png').write_bytes(b'frame bytes')
        hub_root = Path(self.temp.name) / 'hub-root'
        hub_root.mkdir(parents=True)
        self.store = WorkspaceStore(hub_root)
        atomic(hub_root / 'migration.json', {'state': 'complete'})
        self.hub = StudioHub(hub_root)
        self.hub.models.state['installed']['video-h3'] = dict(
            path=str(hub_root), verified=True)
        self.w = self.store.create('Toggle e2e')['id']
        self.store.context(self.w, dict(revision=0, references=[]))

    def test_capture_to_prepare_carries_the_toggle(self):
        captured = self.hub.capture(self.w, 'video', dict(
            owner='Nyxie', prompt='she turns to camera', seconds=5,
            image='anchor.png', polish=False))
        self.assertIs(captured['polish'], False)
        _command, settings = studio.prepare(
            captured, studio.JOBS / 'e2e')
        self.assertEqual(settings['finish_toggles'], {'polish': False})


def stamp_seam(order, name, stamp):
    def seam(instance, folder, row):
        order.append(name)
        row[stamp[0]] = {'status': stamp[1]}
    return seam


class LaneToggleTests(RootPatchMixin, unittest.TestCase):
    def setUp(self):
        self.patch_roots()
        self.order = []
        self.patches += [
            patch.object(studio.Studio, '_polish_completed_video',
                         stamp_seam(self.order, 'polish',
                                    ('polish', 'polished'))),
            patch.object(studio.Studio, '_swap_completed_video',
                         stamp_seam(self.order, 'swap',
                                    ('face_swap', 'swapped'))),
            patch.object(studio.Studio, '_match_completed_video',
                         stamp_seam(self.order, 'match',
                                    ('skin_match', 'matched'))),
            patch('studio_media.attach_media', lambda row, folder: None)]
        for p in self.patches[4:]:
            p.start()

    def make_job(self, job_id='seg1', settings=None):
        import time
        folder = studio.JOBS / job_id
        folder.mkdir()
        (folder / 'video.mp4').write_bytes(b'video')
        row = dict(id=job_id, status='finishing',
                   started=time.time() - 5, elapsed_base=0,
                   finish={'queued_at': time.time(), 'stages': {}},
                   settings=settings or {})
        studio.write_json(folder / 'job.json', row)
        return folder, row

    def drain(self, folder, row):
        from studio_test_support import wait_for_job
        app = studio.Studio()
        app.finish_lane.submit(folder, row)
        wait_for_job(app)
        return json.loads((folder / 'job.json').read_text())

    def test_polish_off_skips_by_name_others_run(self):
        folder, row = self.make_job(
            settings={'finish_toggles': {'polish': False}})
        saved = self.drain(folder, row)
        self.assertEqual(self.order, ['swap', 'match'])
        self.assertEqual(saved['polish'],
                         {'status': 'skipped',
                          'reason': 'disabled by finish toggle'})
        self.assertEqual(saved['finish']['stages']['polish'],
                         {'skipped': 'disabled by toggle'})
        self.assertEqual(saved['face_swap'], {'status': 'swapped'})
        self.assertEqual(saved['skin_match'], {'status': 'matched'})
        self.assertEqual(saved['status'], 'completed')

    def test_all_off_still_completes_with_three_named_skips(self):
        folder, row = self.make_job(settings={'finish_toggles': {
            'polish': False, 'face_swap': False, 'skin_match': False}})
        saved = self.drain(folder, row)
        self.assertEqual(self.order, [])
        for field in ('polish', 'face_swap', 'skin_match'):
            self.assertEqual(saved[field]['status'], 'skipped')
            self.assertEqual(saved[field]['reason'],
                             'disabled by finish toggle')
        self.assertEqual(saved['status'], 'completed')

    def test_defaults_unchanged_every_stage_runs(self):
        folder, row = self.make_job()
        saved = self.drain(folder, row)
        self.assertEqual(self.order, ['polish', 'swap', 'match'])
        self.assertEqual(saved['polish'], {'status': 'polished'})
        self.assertEqual(saved['status'], 'completed')


class UiTogglePinTests(unittest.TestCase):
    def test_form_carries_the_three_toggles_and_sends_them(self):
        html = (Path(studio.__file__).parent / 'studio.html').read_text(
            encoding='utf-8')
        for element_id in ('finishPolish', 'finishFaceSwap',
                           'finishSkinMatch'):
            self.assertIn('id="%s"' % element_id, html)
            self.assertIn('id="%s" type="checkbox" checked' % element_id,
                          html)
        for key in ('polish:$(\'finishPolish\').checked',
                    'face_swap:$(\'finishFaceSwap\').checked',
                    'skin_match:$(\'finishSkinMatch\').checked'):
            self.assertIn(key, html)


class UiSizePinTests(unittest.TestCase):
    """The video form's size selector must offer every size
    the backend can resolve. PR #135 added 'large'
    (1024x1024) to the backend SIZES dict; the form never
    offered it, so the native size was unreachable from the
    UI. This pin keeps the two from drifting apart again:
    the selector's option values are read out of
    studio.html and the backend keys are parsed out of
    studio.py's SIZES literal, both as static text."""

    def test_size_selector_covers_every_backend_size(self):
        folder = Path(studio.__file__).parent
        html = (folder / 'studio.html').read_text(encoding='utf-8')
        select = re.search(r'<select id="size">(.*?)</select>',
                           html, re.S)
        self.assertIsNotNone(select,
                             'video form size selector missing')
        offered = re.findall(r'<option value="([^"]+)"',
                             select.group(1))
        source = (folder / 'studio.py').read_text(encoding='utf-8')
        sizes = re.search(r'^SIZES = \{(.*?)\}', source,
                          re.S | re.M)
        self.assertIsNotNone(sizes, 'backend SIZES dict not found')
        backend = re.findall(r"'([^']+)':", sizes.group(1))
        self.assertTrue(backend, 'backend SIZES dict parsed empty')
        for key in backend:
            self.assertIn(
                key, offered,
                'size %r is resolvable by the backend but not '
                'offered by the form' % key)


class UiLoraPinTests(unittest.TestCase):
    """The video form's LoRA surfaces, bound to the three
    merged contracts they serve (PRs #140/#141/#142).

    #140: a video job's payload may carry 'loras' -- an
    ordered list of {id, scale} entries, 1..8 of them,
    scale in (0, 2], no duplicate ids -- and the singular
    'lora' surface must never ride alongside it (the
    backend refuses both by name). #141: a job may carry
    'act' instead, and an explicit surface wins over the
    act, so the form emits one surface or the other,
    never both. #142: the picker reads the catalog, the
    act registry and its fault marker from the SAME
    /api/training status payload dispatch reads -- never
    a page-local copy of the act definitions, which would
    drift. These pins are static text assertions over
    studio.html, in the UiTogglePinTests pattern."""

    def html(self):
        return (Path(studio.__file__).parent / 'studio.html'
                ).read_text(encoding='utf-8')

    def surface_body(self, html):
        match = re.search(r'function loraSurface\(\)\{(.*?)\n\}',
                          html, re.S)
        self.assertIsNotNone(match,
                             'form payload builder loraSurface() '
                             'missing')
        return match.group(1)

    def test_list_emission_matches_the_stack_contract(self):
        html = self.html()
        body = self.surface_body(html)
        # The list is built from the picks in their arranged
        # order, each entry exactly {id, scale}.
        self.assertIn(
            'return {loras:loraPicks.map('
            'p=>({id:p.id,scale:p.scale}))}', body)
        # The submit body spreads the builder's one surface
        # into the /api/generate payload.
        self.assertIn('...loraSurface()', html)
        self.assertIn("request('/api/generate'", html)
        # The singular surface is never emitted by the page:
        # no bare 'lora:' or 'lora_scale' key anywhere.
        self.assertEqual(
            re.findall(r'(?<![\w])lora:', html), [],
            'the form must not emit the singular lora surface')
        self.assertNotIn('lora_scale', html)

    def test_act_and_list_are_mutually_exclusive(self):
        body = self.surface_body(self.html())
        # Act-only emission exists and is a separate return:
        # the list branch returns first, so an explicit list
        # wins over the act exactly as dispatch rules it.
        self.assertIn('return {act}', body)
        self.assertLess(body.index('return {loras:'),
                        body.index('return {act}'))
        # No single return statement names both surfaces.
        for statement in re.findall(r'return\s*\{[^}]*\}', body):
            self.assertFalse(
                'loras' in statement and 'act' in statement,
                'one payload surface per job: %s' % statement)

    def test_picker_binds_to_the_training_status_payload(self):
        html = self.html()
        # One read path: the status payload #142 extended.
        self.assertIn("fetch('/api/training')", html)
        for key in ('training.catalog', 'training.acts',
                    'training.acts_error'):
            self.assertIn(key, html,
                          'picker must read %s from the status '
                          'payload' % key)
        # Act options are the registry's own keys, iterated
        # from the payload -- not a copied list of names.
        self.assertIn('for(const name of '
                      'Object.keys(actRegistry))', html)
        # A broken registry is shown BY NAME, never as a
        # silent empty list: the marker's text reaches the
        # page's alert element verbatim.
        self.assertIn('id="actError"', html)
        self.assertIn("'Act registry problem: '"
                      '+actRegistryError', html)
        # The picker controls themselves.
        for element_id in ('actSelect', 'actResolved',
                           'actOverridden', 'loraRows',
                           'loraAddSelect', 'loraAdd', 'loraNote'):
            self.assertIn('id="%s"' % element_id, html)

    def test_form_enforces_the_named_refusals_itself(self):
        html = self.html()
        # Scale bounds (0, 2], checked in the payload
        # builder before anything is sent.
        self.assertIn('pick.scale>0&&pick.scale<=2', html)
        # The eight-entry payload-sanity cap, at add time.
        self.assertIn('loraPicks.length>=8', html)
        # Duplicate ids are refused by the form, mirroring
        # the backend's named refusal.
        self.assertIn('loraPicks.some(p=>p.id===id)', html)
        # Picked ids leave the add menu, so a duplicate
        # cannot be picked twice in the first place.
        self.assertIn('loraPicks.some(p=>p.id===entry.id)', html)


if __name__ == '__main__':
    unittest.main()
