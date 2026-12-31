"""Video size-dict tests (PR #135).

prepare() takes a video job's width/height ONLY from the
SIZES dict (no payload override exists), so a payload can
never render above the dict's entries. The 'large' entry
(1024x1024, ~0.98 MP) unblocks payload size: "large" for
H3's native-resolution tests. These tests pin the entry
and its resolution through the real prepare() seam: the
produced engine command must carry --width 1024
--height 1024, and the pre-existing entries must stay
byte-identical (side-by-side: additions never move what
already renders).
"""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import studio

if not hasattr(subprocess, 'CREATE_NO_WINDOW'):
    subprocess.CREATE_NO_WINDOW = 0


class LargeSizeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=studio.ROOT / 'tmp')
        self.root = Path(self.temp.name)
        self.patches = [
            patch.object(studio, 'UPLOADS', self.root / 'uploads'),
            patch.object(studio, 'JOBS', self.root / 'jobs'),
            patch.object(studio, 'IMAGE_JOBS', self.root / 'image-jobs'),
            patch.object(studio, 'VOICE_DATA', self.root / 'voices')]
        for p in self.patches:
            p.start()
        studio.UPLOADS.mkdir()
        studio.JOBS.mkdir()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.temp.cleanup()

    def test_large_entry_present(self):
        self.assertEqual(studio.SIZES['large'], (1024, 1024))

    def test_prepare_large_resolves_to_1024_square(self):
        command, _settings = studio.prepare(
            dict(prompt='She crosses the room.', quality='high',
                 size='large', seconds=3),
            studio.JOBS / 'largejob')
        self.assertEqual(command[command.index('--width') + 1], '1024')
        self.assertEqual(command[command.index('--height') + 1], '1024')

    def test_existing_sizes_unchanged(self):
        self.assertEqual(studio.SIZES['source'], (640, 576))
        self.assertEqual(studio.SIZES['portrait'], (512, 768))
        self.assertEqual(studio.SIZES['landscape'], (768, 512))
        command, _settings = studio.prepare(
            dict(prompt='She crosses the room.', quality='high',
                 size='source', seconds=3),
            studio.JOBS / 'sourcejob')
        self.assertEqual(command[command.index('--width') + 1], '640')
        self.assertEqual(command[command.index('--height') + 1], '576')


if __name__ == '__main__':
    unittest.main()
