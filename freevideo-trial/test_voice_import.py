"""Voice-profile import tests (PR #121).

An imported profile must be indistinguishable from a
design-born one: same folder shape, same profile.json
fields, a sha256 the read route's re-verification accepts,
and a reference in the design-born format (24 kHz mono
PCM_16). The converter subprocess is seamed; a fake writes
real WAVs with the stdlib so valid_profile and the duration
checks run against genuine files.
"""
import hashlib
import math
import py_compile
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import studio
import voice_studio
from voice_studio import VoiceStudio

TEXT = ('This is the exact transcript of the supplied '
        'recording, spoken clearly and at a natural pace.')


def write_wav(path, seconds=10.0, rate=24000, channels=1):
    frames = int(seconds * rate)
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        block = b''.join(
            struct.pack('<h', int(8000 * math.sin(i / 10.0)))
            for i in range(1024))
        silence = b'\0' * 2048
        written = 0
        while written < frames:
            take = min(1024, frames - written)
            for _ in range(take):
                for _channel in range(channels):
                    out.writeframesraw(block[:2])
            written += take
    return path


def fake_converter(seconds=10.0, rate=24000, channels=1):
    def convert(source, dest):
        return write_wav(dest, seconds=seconds, rate=rate,
                         channels=channels)
    return convert


class ImportProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.voice = VoiceStudio(root / 'voice')
        self.source = root / 'clip.mp3'
        self.source.write_bytes(b'supplied-recording')

    def profiles(self):
        return [p for p in self.voice.local_profiles.iterdir()]

    def test_import_creates_a_design_shaped_profile(self):
        row = self.voice.import_profile(
            self.source, 'Nyxie (recorded)', TEXT,
            description='Imported from the Avocado dataset',
            convert=fake_converter(10.0))
        self.assertEqual(row['name'], 'Nyxie (recorded)')
        self.assertEqual(row['reference_text'], TEXT)
        self.assertEqual(row['description'],
                         'Imported from the Avocado dataset')
        folder = self.voice.local_profiles / row['id']
        reference = folder / 'reference.wav'
        # The read route's own re-verification: the stored
        # sha256 is over the reference file's actual bytes.
        self.assertEqual(
            row['sha256'],
            hashlib.sha256(reference.read_bytes()).hexdigest())
        with wave.open(str(reference), 'rb') as check:
            self.assertEqual(check.getframerate(), 24000)
            self.assertEqual(check.getnchannels(), 1)
        # And the profile lists like any design-born one.
        self.assertIn(row['id'],
                      [p['id'] for p in
                       self.voice.profile_listing()])

    def test_missing_transcript_refuses_and_leaves_nothing(self):
        with self.assertRaises(ValueError) as caught:
            self.voice.import_profile(
                self.source, 'Name', '   ',
                convert=fake_converter())
        self.assertIn('exact transcript', str(caught.exception))
        self.assertEqual(self.profiles(), [])

    def test_name_and_text_limits(self):
        with self.assertRaises(ValueError):
            self.voice.import_profile(
                self.source, 'x' * 81, TEXT,
                convert=fake_converter())
        with self.assertRaises(ValueError):
            self.voice.import_profile(
                self.source, 'Name', 'x' * 5001,
                convert=fake_converter())
        self.assertEqual(self.profiles(), [])

    def test_missing_source_refuses(self):
        with self.assertRaises(ValueError) as caught:
            self.voice.import_profile(
                Path(self.temp.name) / 'nope.wav', 'Name', TEXT,
                convert=fake_converter())
        self.assertIn('missing', str(caught.exception))

    def test_converter_failure_refuses_named_and_cleans_up(self):
        def broken(source, dest):
            raise ValueError('Recording could not be imported: '
                             'could not decode clip.mp3')
        with self.assertRaises(ValueError) as caught:
            self.voice.import_profile(
                self.source, 'Name', TEXT, convert=broken)
        self.assertIn('could not decode', str(caught.exception))
        self.assertEqual(self.profiles(), [])

    def test_duration_bounds(self):
        with self.assertRaises(ValueError) as caught:
            self.voice.import_profile(
                self.source, 'Name', TEXT,
                convert=fake_converter(1.0))
        self.assertIn('too short', str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            self.voice.import_profile(
                self.source, 'Name', TEXT * 20,
                convert=fake_converter(200.0))
        self.assertIn('too long', str(caught.exception))
        self.assertEqual(self.profiles(), [])

    def test_transcript_must_fit_the_recording(self):
        with self.assertRaises(ValueError) as caught:
            self.voice.import_profile(
                self.source, 'Name', 'Too short.',
                convert=fake_converter(10.0))
        self.assertIn('does not fit', str(caught.exception))
        with self.assertRaises(ValueError):
            self.voice.import_profile(
                self.source, 'Name', 'word ' * 200,
                convert=fake_converter(10.0))
        self.assertEqual(self.profiles(), [])

    def test_wrong_reference_format_refuses(self):
        with self.assertRaises(ValueError) as caught:
            self.voice.import_profile(
                self.source, 'Name', TEXT,
                convert=fake_converter(10.0, rate=44100,
                                       channels=2))
        self.assertIn('not 24 kHz mono', str(caught.exception))
        self.assertEqual(self.profiles(), [])


class ApiSurfaceTests(unittest.TestCase):
    def test_import_endpoint_is_remote_reachable(self):
        self.assertIn('/api/voice/import',
                      studio.REMOTE_POST_PATHS)

    def test_asset_audio_rejects_traversal(self):
        with self.assertRaises(ValueError):
            studio.asset_audio('../evil.wav')
        with self.assertRaises(ValueError):
            studio.asset_audio('missing-clip.wav')


class ConverterContractTests(unittest.TestCase):
    def test_converter_compiles(self):
        py_compile.compile(
            str(Path(voice_studio.ROOT) / 'voice_import.py'),
            doraise=True)

    def test_converter_refuses_named_without_dependencies(self):
        # The VM python has no soundfile: the converter must
        # exit nonzero with the reason named.
        done = subprocess.run(
            [sys.executable,
             str(Path(voice_studio.ROOT) / 'voice_import.py'),
             'in.wav', 'out.wav'],
            capture_output=True, text=True, timeout=60)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn('missing dependency', done.stderr)


if __name__ == '__main__':
    unittest.main()
