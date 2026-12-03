"""Offline tests: no Groq or Hugging Face calls and no downloaded models."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

MODULE_PATH = Path(__file__).resolve().parents[1] / "backend" / "diarization.py"

# Import module without requiring external services or model downloads.
for name in ("dotenv", "groq", "pyannote", "pyannote.audio"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["dotenv"].load_dotenv = lambda: None
sys.modules["groq"].Groq = type("GroqStub", (), {})
sys.modules["pyannote.audio"].Pipeline = type("PipelineStub", (), {})

spec = importlib.util.spec_from_file_location("reviewer_diarization", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class SpeakerTests(unittest.TestCase):
    def test_auto_count_passes_no_forced_num_speakers(self):
        self.assertEqual(module._speaker_options(), {})

    def test_optional_exact_count(self):
        self.assertEqual(module._speaker_options(num_speakers=4), {"num_speakers": 4})

    def test_optional_range(self):
        self.assertEqual(module._speaker_options(min_speakers=2, max_speakers=6),
                         {"min_speakers": 2, "max_speakers": 6})

    def test_invalid_hint_rejected(self):
        for args in ({"num_speakers": 0}, {"min_speakers": 4, "max_speakers": 2},
                     {"num_speakers": 3, "max_speakers": 5}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                module._speaker_options(**args)

    def test_two_speakers(self):
        turns = [{"speaker": "SPEAKER_00", "start": 0, "end": 2},
                 {"speaker": "SPEAKER_01", "start": 2, "end": 4}]
        self.assertEqual(module._best_speaker(0.1, 1.5, turns), "SPEAKER_00")
        self.assertEqual(module._best_speaker(2.2, 3.9, turns), "SPEAKER_01")

    def test_four_speakers(self):
        turns = [{"speaker": f"SPEAKER_{i:02d}", "start": i, "end": i + 1}
                 for i in range(4)]
        for i in range(4):
            self.assertEqual(module._best_speaker(i + .1, i + .9, turns), f"SPEAKER_{i:02d}")

    def test_total_overlap_per_speaker(self):
        turns = [{"speaker": "A", "start": 0, "end": 1},
                 {"speaker": "B", "start": 1, "end": 2.1},
                 {"speaker": "A", "start": 2.1, "end": 4}]
        self.assertEqual(module._best_speaker(0, 4, turns), "A")

    def test_no_overlap_is_unknown(self):
        self.assertEqual(module._best_speaker(5, 6, [{"speaker": "A", "start": 0, "end": 1}]), "UNKNOWN")

    def test_pipeline_auto_and_four_speakers_without_api(self):
        import numpy as np
        from types import SimpleNamespace
        class FakeAnnotation:
            def itertracks(self, yield_label=False):
                for i in range(4):
                    yield (SimpleNamespace(start=float(i), end=float(i+1)), None, f"SPEAKER_{i:02d}")
        class FakePipeline:
            def __init__(self):
                self.options = None
            def __call__(self, audio, **kwargs):
                self.options = kwargs
                return SimpleNamespace(speaker_diarization=FakeAnnotation())
        fake_pipeline = FakePipeline()
        transcription = SimpleNamespace(
            text="One Two Three Four",
            segments=[{"start": i, "end": i+1, "text": str(i)} for i in range(4)],
        )
        fake_client = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(
            create=lambda **kwargs: transcription,
        )))
        with patch.object(module, "_load_audio", return_value=(np.zeros((64000, 1), dtype="float32"), 16000)), \
             patch.object(module, "_get_diarization_pipeline", return_value=fake_pipeline), \
             patch.object(module, "_get_groq_client", return_value=fake_client), \
             patch("builtins.open", create=True) as mock_open:
            mock_open.return_value.__enter__.return_value.read.return_value = b"fake audio"
            result = module.diarize_audio("meeting.wav")
        self.assertEqual(fake_pipeline.options, {})
        self.assertEqual(result["detected_speaker_count"], 4)
        self.assertEqual([s["speaker"] for s in result["segments"]],
                         [f"SPEAKER_{i:02d}" for i in range(4)])


if __name__ == "__main__":
    unittest.main()
