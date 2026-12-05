"""Unit tests for Phase 0 LLM wrapper, JSON repair/retry, and memory telemetry."""

import json
import os
import tempfile
import unittest

from interviewer.llm import (
    LocalLLM,
    LLMConfig,
    extract_json_text,
    get_memory_stats,
    parse_and_validate_json,
    repair_json_text,
    verify_sha256,
)


class TestPhase0LLM(unittest.TestCase):
    def test_extract_and_repair_json(self):
        raw = "<think>reasoning</think>\n```json\n{\"a\": 1, \"b\": [2, 3,],}\n```\ntrailing"
        extracted = extract_json_text(raw)
        repaired = repair_json_text(extracted)
        parsed = json.loads(repaired)
        self.assertEqual(parsed, {"a": 1, "b": [2, 3]})

    def test_validate_required_keys_and_retry(self):
        replies = iter(
            [
                "not json at all",
                '{"question": "Why?"}',  # missing 'reason'
                '{"question": "Why?", "reason": "Check level 3."}',
            ]
        )
        seen_calls = []

        def fake_backend(messages, _max_tokens):
            seen_calls.append(len(messages))
            return next(replies)

        llm = LocalLLM(LLMConfig(model_path=None), backend_fn=fake_backend)
        result = llm.generate_json(
            "System",
            "User",
            required_keys=("question", "reason"),
            max_retries=2,
        )
        self.assertEqual(result, {"question": "Why?", "reason": "Check level 3."})
        self.assertEqual(seen_calls, [2, 4, 6])

    def test_parse_rejects_missing_keys(self):
        with self.assertRaises(ValueError):
            parse_and_validate_json('{"only": 1}', required_keys=("only", "missing"))

    def test_memory_stats_and_sha256(self):
        stats = get_memory_stats()
        self.assertIsNotNone(stats["peak_ram_mb"])
        self.assertGreater(stats["peak_ram_mb"], 0)
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(b"abc")
            path = tmp.name
        try:
            self.assertTrue(
                verify_sha256(
                    path,
                    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                )
            )
            self.assertFalse(verify_sha256(path, "0" * 64))
        finally:
            os.remove(path)


if __name__ == "__main__":
    unittest.main()
