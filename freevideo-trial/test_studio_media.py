"""Media metadata probing: canned ffmpeg output, never a real binary.

The runner is faked, so these tests exercise parsing and field
semantics only; the bundled-ffmpeg integration is covered by the
post-merge smoke test in the PR description.
"""
import tempfile, unittest
from pathlib import Path

import studio_media


VIDEO_WITH_AUDIO = b"""Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'video.mp4':
  Metadata:
    major_brand     : isom
  Duration: 00:00:05.04, start: 0.000000, bitrate: 1200 kb/s
  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 640x576 [SAR 1:1 DAR 10:9], 25 fps, 25 tbr, 12800 tbn (default)
  Stream #0:1[0x2](und): Audio: aac (LC) (mp4a / 0x6134706D), 48000 Hz, stereo, fltp, 128 kb/s (default)
"""

VIDEO_NO_AUDIO = b"""Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'video.mp4':
  Duration: 00:00:05.04, start: 0.000000, bitrate: 900 kb/s
  Stream #0:0[0x1](und): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 512x768 [SAR 1:1 DAR 2:3], 24 fps, 24 tbr, 12288 tbn (default)
"""

IMAGE_PNG = b"""Input #0, png_pipe, from 'still.png':
  Duration: N/A, start: 0.000000, bitrate: N/A
  Stream #0:0: Video: png, rgb24(pc), 768x1024, 25 fps, 25 tbr, 25 tbn, 25 tbc
"""

AUDIO_WAV = b"""Input #0, wav, from 'audio.wav':
  Duration: 00:00:03.50, bitrate: 1411 kb/s
  Stream #0:0: Audio: pcm_s16le ([1][0][0][0] / 0x0001), 44100 Hz, 2 channels, s16, 1411 kb/s
"""


def volume(max_db):
    return ("[Parsed_volumedetect_0 @ 0x1] mean_volume: -22.0 dB\n"
            f"[Parsed_volumedetect_0 @ 0x1] max_volume: {max_db}\n").encode()


class Result:
    def __init__(self, stderr):
        self.stderr = stderr
        self.returncode = 0


class FakeRunner:
    """Answers `ffmpeg -i` with canned stderr, volumedetect on demand."""

    def __init__(self, probe, volumes=None):
        self.probe = probe
        self.volumes = volumes  # None -> volumedetect output unusable
        self.calls = []

    def __call__(self, args, **kwargs):
        self.calls.append(args)
        if 'volumedetect' in args:
            if self.volumes is None:
                raise RuntimeError('volumedetect failed')
            return Result(self.volumes)
        return Result(self.probe)


class MediaMetadataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.file = self.dir / 'video.mp4'
        self.file.write_bytes(b'x' * 12345)
        self.ffmpeg = self.dir / 'ffmpeg.exe'
        self.ffmpeg.write_bytes(b'fake')

    def tearDown(self):
        self.tmp.cleanup()

    def probe(self, canned, volumes=None):
        runner = FakeRunner(canned, volumes)
        return studio_media.probe_media(self.file, ffmpeg=self.ffmpeg, runner=runner), runner

    def test_video_with_loud_audio(self):
        media, _ = self.probe(VIDEO_WITH_AUDIO, volume('-3.2 dB'))
        self.assertEqual(media['duration_seconds'], 5.04)
        self.assertEqual((media['width'], media['height']), (640, 576))
        self.assertIs(media['has_audio'], True)
        self.assertIs(media['audio_silent'], False)
        self.assertEqual(media['file_size_bytes'], 12345)

    def test_video_with_silent_audio_track(self):
        # A present-but-silent track is the reject case Eli triages on.
        media, _ = self.probe(VIDEO_WITH_AUDIO, volume('-inf dB'))
        self.assertIs(media['has_audio'], True)
        self.assertIs(media['audio_silent'], True)
        media, _ = self.probe(VIDEO_WITH_AUDIO, volume('-91.5 dB'))
        self.assertIs(media['audio_silent'], True)

    def test_video_without_audio_stream(self):
        media, runner = self.probe(VIDEO_NO_AUDIO)
        self.assertIs(media['has_audio'], False)
        self.assertIsNone(media['audio_silent'])
        self.assertEqual((media['width'], media['height']), (512, 768))
        # No audio stream -> volumedetect must not even run.
        self.assertFalse(any('volumedetect' in call for call in runner.calls))

    def test_silence_undetectable_is_null_not_false(self):
        media, _ = self.probe(VIDEO_WITH_AUDIO, None)
        self.assertIs(media['has_audio'], True)
        self.assertIsNone(media['audio_silent'])

    def test_image_dimensions_without_duration_or_audio(self):
        still = self.dir / 'still.png'
        still.write_bytes(b'y' * 999)
        runner = FakeRunner(IMAGE_PNG)
        media = studio_media.probe_media(still, ffmpeg=self.ffmpeg, runner=runner)
        self.assertEqual((media['width'], media['height']), (768, 1024))
        self.assertIsNone(media['duration_seconds'])
        self.assertIs(media['has_audio'], False)
        self.assertIsNone(media['audio_silent'])
        self.assertEqual(media['file_size_bytes'], 999)

    def test_audio_only_file(self):
        media, _ = self.probe(AUDIO_WAV, volume('-12.0 dB'))
        self.assertEqual(media['duration_seconds'], 3.5)
        self.assertIs(media['has_audio'], True)
        self.assertIsNone(media['width'])

    def test_missing_ffmpeg_reports_size_only(self):
        media = studio_media.probe_media(self.file, ffmpeg=self.dir / 'nope.exe',
                                         runner=FakeRunner(VIDEO_WITH_AUDIO))
        self.assertEqual(media['file_size_bytes'], 12345)
        for field in ('duration_seconds', 'has_audio', 'audio_silent', 'width', 'height'):
            self.assertIsNone(media[field], field)

    def test_missing_file_is_all_null_and_never_raises(self):
        media = studio_media.probe_media(self.dir / 'gone.mp4', ffmpeg=self.ffmpeg,
                                         runner=FakeRunner(VIDEO_WITH_AUDIO))
        self.assertEqual(media, studio_media.empty_media())

    def test_job_output_resolution(self):
        folder = self.dir / 'job1'
        folder.mkdir()
        (folder / 'video.mp4').write_bytes(b'v')
        row = {'status': 'completed'}
        self.assertEqual(studio_media.job_output(folder, row), folder / 'video.mp4')
        (folder / 'combined.mp4').write_bytes(b'c')
        row['combined'] = True
        self.assertEqual(studio_media.job_output(folder, row), folder / 'combined.mp4')

    def test_job_output_image_lives_in_uploads(self):
        folder = self.dir / 'image-job'
        folder.mkdir()
        uploads = self.dir / 'uploads'
        uploads.mkdir()
        (uploads / 'abc.png').write_bytes(b'i')
        row = {'status': 'completed', 'image': 'abc.png'}
        self.assertEqual(studio_media.job_output(folder, row, self.dir), uploads / 'abc.png')
        self.assertIsNone(studio_media.job_output(folder, {'status': 'completed'}, self.dir))

    def test_attach_media_only_for_completed(self):
        folder = self.dir / 'job2'
        folder.mkdir()
        (folder / 'video.mp4').write_bytes(b'v' * 10)
        runner = FakeRunner(VIDEO_NO_AUDIO)
        row = {'status': 'running'}
        studio_media.attach_media(row, folder, ffmpeg=self.ffmpeg, runner=runner)
        self.assertNotIn('media', row)
        row['status'] = 'completed'
        studio_media.attach_media(row, folder, ffmpeg=self.ffmpeg, runner=runner)
        self.assertEqual(row['media']['file_size_bytes'], 10)
        self.assertIs(row['media']['has_audio'], False)


if __name__ == '__main__':
    unittest.main()
