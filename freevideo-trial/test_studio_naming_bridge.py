"""Naming bridge tests (PR #124).

A hand-built character_guidance payload (the API-script
shape) routes ref2va but used to stay anonymous: no
character_snapshot, so job_character -- the resolution
the auditor, face-swap and skin stages all share --
returned None and the identity stack stood down. The
bridge resolves the guidance entries' names against the
workspace registry and stamps the snapshot in enrich's
shape; unresolvable names land on the record as
character_guidance_unresolved instead of silence.
"""
import tempfile
import unittest
from pathlib import Path

import studio
from studio_auto_audit import job_character
from studio_characters import bridge_guidance_snapshot


def character(cid, name, aliases=(), trashed=False):
    return dict(id=cid, name=name, aliases=list(aliases),
                revision=1, trashed=trashed, appearance='spec',
                body_language='', state={}, outfits=[],
                references=[dict(asset='asset-' + cid,
                                 role='image')],
                history=[dict(id=cid, name=name)])


class FakeStore:
    def __init__(self, characters, fail_assets=False):
        self.doc = {'characters': characters}
        self.fail_assets = fail_assets

    def get(self, w):
        return self.doc

    def asset(self, w, a):
        if self.fail_assets:
            raise ValueError('asset store unavailable')
        return ({'sha256': 'sha-' + a}, None)


class FakeHub:
    def __init__(self, characters, **kwargs):
        self.store = FakeStore(characters, **kwargs)


def guidance(*names):
    return [dict(image='upload-%d.png' % i, character=name)
            for i, name in enumerate(names)]


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.hub = FakeHub({
            'c1': character('c1', 'Vexia', aliases=['Vex']),
            'c2': character('c2', 'Nyxie'),
            'c3': character('c3', 'Ghost', trashed=True),
        })

    def bridge(self, result, hub=None):
        return bridge_guidance_snapshot(hub or self.hub, 'w', result)

    def test_guidance_name_stamps_the_snapshot(self):
        result = self.bridge(dict(
            prompt='a scene', character_guidance=guidance(
                'Vexia', 'Vexia')))
        snapshot = result['character_snapshot']
        self.assertEqual(snapshot['version'], 1)
        self.assertEqual(
            [row['name'] for row in snapshot['characters']],
            ['Vexia'])
        self.assertIn('bridged',
                      snapshot['warnings'][0].lower())
        # The consumer's own resolution now engages.
        row = dict(settings=result)
        self.assertEqual(job_character(row), 'Vexia')
        # Registry fingerprints ride, history does not.
        stamped = snapshot['characters'][0]
        self.assertEqual(stamped['asset_fingerprints'],
                         {'asset-c1': 'sha-asset-c1'})
        self.assertNotIn('history', stamped)
        self.assertNotIn('character_guidance_unresolved', result)

    def test_alias_and_case_resolve(self):
        result = self.bridge(dict(
            character_guidance=guidance('vex')))
        self.assertEqual(
            result['character_snapshot']['characters'][0]['name'],
            'Vexia')

    def test_existing_snapshot_is_untouched(self):
        existing = dict(version=1, characters=[{'name': 'Nyxie'}])
        result = self.bridge(dict(
            character_snapshot=existing,
            character_guidance=guidance('Vexia')))
        self.assertIs(result['character_snapshot'], existing)
        self.assertNotIn('character_guidance_unresolved', result)

    def test_unresolvable_name_is_visible_not_silent(self):
        result = self.bridge(dict(
            character_guidance=guidance('Nobody')))
        self.assertNotIn('character_snapshot', result)
        self.assertEqual(result['character_guidance_unresolved'],
                         ['Nobody'])
        self.assertIsNone(job_character(dict(settings=result)))

    def test_trashed_character_does_not_resolve(self):
        result = self.bridge(dict(
            character_guidance=guidance('Ghost')))
        self.assertEqual(result['character_guidance_unresolved'],
                         ['Ghost'])
        self.assertNotIn('character_snapshot', result)

    def test_mixed_resolution_stamps_and_reports(self):
        result = self.bridge(dict(
            character_guidance=guidance('Nyxie', 'Nobody')))
        self.assertEqual(
            result['character_snapshot']['characters'][0]['name'],
            'Nyxie')
        self.assertEqual(result['character_guidance_unresolved'],
                         ['Nobody'])

    def test_no_guidance_no_op(self):
        for result in (dict(prompt='x'),
                       dict(character_guidance=[]),
                       dict(character_guidance=[dict(image='a.png')])):
            out = self.bridge(result)
            self.assertNotIn('character_snapshot', out)
            self.assertNotIn('character_guidance_unresolved', out)

    def test_guidance_itself_is_not_modified(self):
        entries = guidance('Vexia')
        result = self.bridge(dict(character_guidance=entries))
        self.assertEqual(result['character_guidance'], entries)

    def test_fingerprint_failure_degrades_not_refuses(self):
        hub = FakeHub({'c1': character('c1', 'Vexia')},
                      fail_assets=True)
        result = self.bridge(
            dict(character_guidance=guidance('Vexia')), hub=hub)
        stamped = result['character_snapshot']['characters'][0]
        self.assertEqual(stamped['asset_fingerprints'], {})


class CaptureEndToEndTests(unittest.TestCase):
    """Through the REAL hub capture (PR #126): #124's bridge
    was unreachable on this route because capture popped
    character_guidance before the bridge read it -- the
    direct-call tests above never saw the dead seam. These
    tests enter where submissions actually enter."""

    def setUp(self):
        from studio_characters import action
        from studio_workspaces import StudioHub
        from workspace_store import WorkspaceStore, atomic
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name) / 'hub-root'
        root.mkdir(parents=True)
        self.store = WorkspaceStore(root)
        atomic(root / 'migration.json', {'state': 'complete'})
        self.hub = StudioHub(root)
        # Capture validates the selected video model; seed
        # the install record the way the Wan capture test does.
        self.hub.models.state['installed']['video-h3'] = dict(
            path=str(root), verified=True)
        self.w = self.store.create('Bridge e2e')['id']
        self.store.context(self.w, dict(revision=0, references=[]))
        face = Path(self.temp.name) / 'face.png'
        face.write_bytes(b'identity fixture')
        self.face = self.store.import_file(self.w, face)
        self.character = action(self.hub, self.w, dict(
            action='save', character=dict(
                name='Vexia', aliases=[], appearance='Horned.',
                body_language='', behavior='',
                references=[dict(asset=self.face['id'],
                                 role='face', approved=True)],
                outfits=[], state={})))

    def capture(self, value):
        return self.hub.capture(self.w, 'video', value)

    def test_hand_built_guidance_bridges_through_capture(self):
        entries = [dict(image='upload-a.png', character='Vexia'),
                   dict(image='upload-b.png', character='Vexia')]
        captured = self.capture(dict(
            owner='Nyxie', prompt='she turns to camera',
            character_guidance=entries))
        # The guidance itself survives the route now...
        self.assertEqual(captured['character_guidance'], entries)
        # ...and the bridge stamped the snapshot from it.
        snapshot = captured['character_snapshot']
        self.assertEqual(
            snapshot['characters'][0]['name'], 'Vexia')
        self.assertEqual(
            job_character(dict(settings=captured)), 'Vexia')

    def test_unresolvable_guidance_is_visible_through_capture(self):
        captured = self.capture(dict(
            owner='Nyxie', prompt='she turns to camera',
            character_guidance=[dict(image='u.png',
                                     character='Nobody')]))
        self.assertNotIn('character_snapshot', captured)
        self.assertEqual(
            captured['character_guidance_unresolved'], ['Nobody'])
        self.assertEqual(len(captured['character_guidance']), 1)

    def test_enrich_guidance_wins_over_client_guidance(self):
        captured = self.capture(dict(
            owner='user', prompt='she turns to camera',
            character_ids=[self.character['id']],
            character_guidance=[dict(image='forged.png',
                                     character='Nobody')]))
        minted = captured['character_guidance']
        self.assertTrue(minted)
        self.assertTrue(all(
            entry.get('character') == 'Vexia' for entry in minted))
        self.assertEqual(
            captured['character_snapshot']['characters'][0]['name'],
            'Vexia')
        self.assertNotIn('character_guidance_unresolved', captured)


class PreparePassthroughTests(unittest.TestCase):
    def test_snapshot_and_unresolved_reach_the_record(self):
        snapshot = dict(version=1,
                        characters=[{'name': 'Vexia'}])
        with tempfile.TemporaryDirectory() as tmp:
            _command, settings = studio.prepare(dict(
                prompt='a scene', owner='Nyxie',
                character_snapshot=snapshot,
                character_guidance_unresolved=['Nobody']),
                Path(tmp) / 'job')
        self.assertEqual(settings['character_snapshot'], snapshot)
        self.assertEqual(
            settings['character_guidance_unresolved'], ['Nobody'])


if __name__ == '__main__':
    unittest.main()
