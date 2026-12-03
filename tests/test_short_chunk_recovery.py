"""Offline tests for short-chunk Kazakh/Russian ASR recovery.

Run from project root: python -m unittest discover -s tests -p test_short_chunk_recovery.py -v
No Groq API key, internet access, or real transcription is required.
"""
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

try:
    import groq
except ImportError:
    stub = types.ModuleType("groq")
    stub.Groq = lambda *a, **kw: None
    sys.modules["groq"] = stub

# Run both when this file is in the project/tests folder and in this ZIP.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import diarization as d


class FakeGroq:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        value = next(self.responses)
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(segments=value)


class ShortChunkRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.audio = np.ones((30 * 16000, 1), dtype="float32") * 0.02
        self.turns = [
            {"speaker": "SPEAKER_00", "start": 1, "end": 8},
            {"speaker": "SPEAKER_01", "start": 11, "end": 18},
            {"speaker": "SPEAKER_02", "start": 21, "end": 28},
        ]
        self.original = [{"start": 0, "end": 29.98, "text": "Баршаңызға сәлем!"}]

    def test_three_chunks_recover_with_absolute_timestamps(self):
        mock = FakeGroq([
            [{"start": 1, "end": 7, "text": "Баршаңызға сәлем! Бүгін конференция туралы сөйлесеміз."}],
            [{"start": 1, "end": 7, "text": "Мен бағдарламаны он екі қарашаға дейін дайындаймын."}],
            [{"start": 2, "end": 8, "text": "Мен проекторларды үш күн ішінде тексеремін."}],
        ])
        with patch.object(d, "_get_groq_client", return_value=mock):
            result, warnings = d._recover_sparse_segments(
                self.original, self.audio, 16000, self.turns, "Kazakh")
        self.assertEqual(len(mock.calls), 3)
        self.assertEqual(len(result), 3)
        self.assertEqual([x["start"] for x in result], [1, 11, 22])
        self.assertEqual([d._best_speaker(x["start"], x["end"], self.turns)
                          for x in result], ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"])
        self.assertTrue(any("verify transcript manually" in w for w in warnings))
        self.assertTrue(all(c["language"] == "kk" for c in mock.calls))

    def test_no_recovery_keeps_original(self):
        mock = FakeGroq([[], [], []])
        with patch.object(d, "_get_groq_client", return_value=mock):
            result, warnings = d._recover_sparse_segments(
                self.original, self.audio, 16000, self.turns, "Kazakh")
        self.assertEqual(result, self.original)
        self.assertTrue(any("original segment retained" in w for w in warnings))

    def test_rate_limit_stops_retries_and_preserves_text(self):
        mock = FakeGroq([RuntimeError("429 rate_limit_exceeded")])
        with patch.object(d, "_get_groq_client", return_value=mock):
            result, warnings = d._recover_sparse_segments(
                self.original, self.audio, 16000, self.turns, "Kazakh")
        self.assertEqual(len(mock.calls), 1)
        self.assertEqual(result, self.original)
        self.assertTrue(any("rate limit" in w.lower() for w in warnings))

    def test_no_retry_on_short_normal_segment(self):
        result, warnings = d._recover_sparse_segments(
            [{"start": 0, "end": 5, "text": "Сәлем, бүгін кездесеміз."}],
            self.audio, 16000, self.turns, "Kazakh")
        self.assertEqual(len(result), 1)
        self.assertEqual(warnings, [])

    def test_silent_audio_no_retry(self):
        result, warnings = d._recover_sparse_segments(
            self.original, self.audio * 0, 16000, [], "Kazakh")
        self.assertEqual(result, self.original)
        self.assertEqual(warnings, [])

    def test_invalid_chunk_timestamps_discarded(self):
        mock = FakeGroq([
            [{"start": 10.5, "end": 14, "text": "outside this chunk"}],
            [{"start": 0, "end": 3, "text": "Мен бағдарламаны конференция басталғанға дейін дайындаймын."}],
            [{"start": 0, "end": 4, "text": "Мен барлық проекторларды ертең тексеремін."}],
        ])
        with patch.object(d, "_get_groq_client", return_value=mock):
            result, warnings = d._recover_sparse_segments(
                self.original, self.audio, 16000, self.turns, "Kazakh")
        self.assertTrue(all("outside this chunk" not in x["text"] for x in result))
        self.assertEqual(len(result), 2)

    def test_russian_language_hint(self):
        mock = FakeGroq([
            [{"start": 0, "end": 6, "text": "Всем привет. Сегодня обсудим конференцию."}],
            [{"start": 0, "end": 6, "text": "Я подготовлю программу до ноября."}],
            [{"start": 0, "end": 6, "text": "Я проверю оборудование завтра."}],
        ])
        with patch.object(d, "_get_groq_client", return_value=mock):
            result, _ = d._recover_sparse_segments(
                self.original, self.audio, 16000, self.turns, "Russian")
        self.assertEqual(len(result), 3)
        self.assertTrue(all(c["language"] == "ru" for c in mock.calls))


if __name__ == "__main__":
    unittest.main(verbosity=2)
