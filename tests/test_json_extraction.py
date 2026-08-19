"""Tests for recovering JSON from real LLM output.

Small local models frequently emit fenced blocks, prose preambles, or output cut
off by a token limit. `extract_json` must salvage whatever completed rather than
losing the whole response.
"""

import pytest

from llms_council.llm.base_client import extract_json, repair_truncated_json


class TestWellFormedOutput:
    def test_bare_json(self):
        assert extract_json('{"a": 1, "b": [1, 2]}') == {"a": 1, "b": [1, 2]}

    def test_markdown_fenced(self):
        assert extract_json('```json\n{"x": 1}\n```') == {"x": 1}

    def test_fence_without_language(self):
        assert extract_json('```\n{"x": 1}\n```') == {"x": 1}

    def test_embedded_in_prose(self):
        assert extract_json('Sure, here you go: {"y": 2} hope that helps') == {"y": 2}

    def test_preserves_escaped_quotes(self):
        assert extract_json('{"a": "say \\"hi\\""}') == {"a": 'say "hi"'}


class TestUnrecoverableOutput:
    @pytest.mark.parametrize("raw", ["", "no json at all", "   ", "[1, 2, 3]"])
    def test_returns_empty_dict(self, raw):
        assert extract_json(raw) == {}

    def test_list_wrapped_object_is_salvaged(self):
        """A model that wraps its object in a list still yields usable fields."""
        assert extract_json('[{"a": 1}]') == {"a": 1}


class TestTruncatedOutput:
    """Recovery of responses cut off mid-generation by a token limit."""

    def test_missing_closing_brace(self):
        raw = '{"counterarguments": ["one", "two"], "confidence": "low"'

        assert extract_json(raw) == {
            "counterarguments": ["one", "two"],
            "confidence": "low",
        }

    def test_cut_inside_a_string_keeps_earlier_fields(self):
        raw = '{"a": ["done"], "b": "half-writ'

        assert extract_json(raw) == {"a": ["done"]}

    def test_cut_inside_an_array_keeps_complete_elements(self):
        raw = '{"risks": ["a", "b", "c'

        assert extract_json(raw) == {"risks": ["a", "b"]}

    def test_cut_after_a_key_drops_the_orphan_key(self):
        raw = '{"a": [1, 2], "b":'

        assert extract_json(raw) == {"a": [1, 2]}

    def test_nested_object_survives(self):
        raw = '{"a": {"x": 1, "y": 2}, "b": ["p", "q'

        assert extract_json(raw) == {"a": {"x": 1, "y": 2}, "b": ["p"]}

    def test_complete_trailing_string_value_is_not_stripped(self):
        """Guards against mistaking a final value for an orphaned key."""
        raw = '{"a": 1, "b": "done"'

        assert extract_json(raw) == {"a": 1, "b": "done"}


class TestRepairTruncatedJson:
    def test_leaves_complete_json_untouched(self):
        assert repair_truncated_json('{"a": 1}') == '{"a": 1}'

    def test_ignores_text_that_is_not_json(self):
        assert repair_truncated_json("hello") == "hello"

    def test_closes_open_containers(self):
        assert repair_truncated_json('{"a": ["x", "y"') == '{"a": ["x", "y"]}'

    def test_drops_trailing_bare_number(self):
        """A trailing number may itself be truncated (25 cut to 2), so drop it."""
        assert repair_truncated_json('{"a": [1, 2') == '{"a": [1]}'
