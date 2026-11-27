"""Synthetic encoded media, not BJJ study data."""

import subprocess
import tempfile
import unittest
from pathlib import Path

from bjj_pilot.media import extract_timestamps, probe_metadata, resolve_ffprobe

ROOT = Path(__file__).resolve().parents[1]
FFMPEG = ROOT / "tools/ffmpeg/bin/ffmpeg.exe"


@unittest.skipUnless(FFMPEG.is_file() and resolve_ffprobe(), "Project media binaries not installed")
class MediaIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def encode(self, output, *options):
        subprocess.run([str(FFMPEG), "-hide_banner", "-loglevel", "error", "-nostdin", *options, str(output)],
                       check=True, capture_output=True, timeout=30)

    def video(self, *extra):
        path = self.root / "synthetic with spaces.mp4"
        self.encode(path, "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=12:duration=1",
                    *extra, "-c:v", "libx264", "-pix_fmt", "yuv420p")
        return path

    def test_encoded_metadata_and_frame_pts(self):
        path = self.video()
        metadata = probe_metadata(path, resolve_ffprobe())
        self.assertEqual(metadata["status"], "ok")
        self.assertEqual((metadata["width"], metadata["height"]), (64, 64))
        timing = extract_timestamps(path, resolve_ffprobe())
        self.assertEqual(timing["status"], "ok")
        self.assertEqual(timing["frame_count"], 12)
        self.assertAlmostEqual(timing["source_end_s"], 1, places=5)
        self.assertAlmostEqual(timing["frames"][1]["source_local_s"], 1 / 12, places=5)

    def test_nonuniform_timing_not_replaced_with_average_fps(self):
        path = self.video("-vf", "select=not(eq(n\\,2))", "-fps_mode", "vfr")
        timing = extract_timestamps(path, resolve_ffprobe())
        self.assertEqual(timing["status"], "ok")
        self.assertEqual(timing["frame_count"], 11)
        self.assertGreater(timing["max_positive_delta_s"], 1.8 * timing["min_positive_delta_s"])

    def test_audio_only_reported(self):
        path = self.root / "synthetic.m4a"
        self.encode(path, "-f", "lavfi", "-i", "sine=frequency=440:duration=0.1", "-c:a", "aac")
        self.assertEqual(probe_metadata(path, resolve_ffprobe())["status"], "no_video_stream")

    def test_corrupt_media_reported(self):
        path = self.root / "corrupt.mp4"
        path.write_bytes(b"synthetic invalid container")
        self.assertEqual(probe_metadata(path, resolve_ffprobe())["status"], "probe_error")
