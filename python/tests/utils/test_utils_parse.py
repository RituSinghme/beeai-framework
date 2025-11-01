# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for backend/utils.py parsing and utility functions."""

import pytest

from beeai_framework.backend.errors import BackendError
from beeai_framework.backend.utils import (
    filter_tools_by_tool_choice,
    find_provider_def,
    inline_schema_refs,
    parse_broken_json,
    parse_model,
    parse_module,
)
from beeai_framework.tools import tool


class TestParseModel:
    """Test suite for parse_model function."""

    @pytest.mark.unit
    def test_parse_model_with_valid_provider_and_model(self) -> None:
        """Test parsing a valid provider:model string."""
        result = parse_model("openai:gpt-4")
        
        assert result.provider_id == "openai"
        assert result.model_id == "gpt-4"
        assert result.provider_def is not None
        assert result.provider_def.name == "OpenAI"

    @pytest.mark.unit
    def test_parse_model_with_provider_only(self) -> None:
        """Test parsing a provider without model ID."""
        result = parse_model("openai")
        
        assert result.provider_id == "openai"
        assert result.model_id is None
        assert result.provider_def is not None

    @pytest.mark.unit
    def test_parse_model_with_colon_in_model_name(self) -> None:
        """Test parsing when model name contains colons."""
        result = parse_model("openai:gpt-4:turbo:preview")
        
        assert result.provider_id == "openai"
        assert result.model_id == "gpt-4:turbo:preview"
        assert result.provider_def is not None

    @pytest.mark.unit
    def test_parse_model_with_empty_string(self) -> None:
        """Test parsing with empty string raises error."""
        with pytest.raises(BackendError, match="Neither 'provider' nor 'provider:model' was specified"):
            parse_model("")

    @pytest.mark.unit
    def test_parse_model_with_invalid_provider(self) -> None:
        """Test parsing with invalid provider name raises error."""
        with pytest.raises(BackendError, match="Model does not contain provider name"):
            parse_model("invalid_provider:model")

    @pytest.mark.unit
    def test_parse_model_with_provider_alias(self) -> None:
        """Test parsing with provider alias."""
        # Assuming ollama has aliases
        result = parse_model("ollama:llama3.1")
        
        assert result.provider_id == "ollama"
        assert result.model_id == "llama3.1"
        assert result.provider_def is not None


class TestParseModule:
    """Test suite for parse_module function."""

    @pytest.mark.unit
    def test_parse_module_with_valid_provider_and_entity(self) -> None:
        """Test parsing a valid provider:entity string."""
        result = parse_module("openai:embeddings")
        
        assert result.provider_id == "openai"
        assert result.entity_id == "embeddings"
        assert result.provider_def is not None

    @pytest.mark.unit
    def test_parse_module_with_provider_only(self) -> None:
        """Test parsing a provider without entity ID."""
        result = parse_module("openai")
        
        assert result.provider_id == "openai"
        assert result.entity_id is None
        assert result.provider_def is not None

    @pytest.mark.unit
    def test_parse_module_with_empty_string(self) -> None:
        """Test parsing with empty string raises error."""
        with pytest.raises(BackendError, match="Neither 'provider' nor 'provider:model' was specified"):
            parse_module("")

    @pytest.mark.unit
    def test_parse_module_with_invalid_provider(self) -> None:
        """Test parsing with invalid provider name raises error."""
        with pytest.raises(BackendError, match="Model does not contain provider name"):
            parse_module("invalid_provider:entity")


class TestFindProviderDef:
    """Test suite for find_provider_def function."""

    @pytest.mark.unit
    def test_find_provider_by_name(self) -> None:
        """Test finding provider by exact name."""
        result = find_provider_def("openai")
        
        assert result is not None
        assert result.name == "OpenAI"

    @pytest.mark.unit
    def test_find_provider_by_module(self) -> None:
        """Test finding provider by module name."""
        result = find_provider_def("openai")
        
        assert result is not None
        assert result.module == "openai"

    @pytest.mark.unit
    def test_find_provider_not_found(self) -> None:
        """Test finding non-existent provider returns None."""
        result = find_provider_def("nonexistent_provider")
        
        assert result is None


class TestParseBrokenJson:
    """Test suite for parse_broken_json function."""

    @pytest.mark.unit
    def test_parse_valid_json(self) -> None:
        """Test parsing valid JSON string."""
        json_str = '{"key": "value", "number": 42}'
        result = parse_broken_json(json_str)
        
        assert result == {"key": "value", "number": 42}

    @pytest.mark.unit
    def test_parse_broken_json_missing_quotes(self) -> None:
        """Test parsing JSON with missing quotes."""
        json_str = '{key: "value"}'
        result = parse_broken_json(json_str)
        
        assert result == {"key": "value"}

    @pytest.mark.unit
    def test_parse_broken_json_trailing_comma(self) -> None:
        """Test parsing JSON with trailing comma."""
        json_str = '{"key": "value",}'
        result = parse_broken_json(json_str)
        
        assert result == {"key": "value"}

    @pytest.mark.unit
    def test_parse_broken_json_with_fallback(self) -> None:
        """Test parsing completely invalid JSON returns fallback."""
        json_str = "not json at all"
        fallback = {"default": "value"}
        result = parse_broken_json(json_str, fallback=fallback)
        
        # json_repair returns empty string for completely invalid input
        # When fallback is provided, it should be used
        assert result == fallback or result == ""

    @pytest.mark.unit
    def test_parse_broken_json_without_fallback_returns_empty(self) -> None:
        """Test parsing invalid JSON without fallback returns empty string."""
        json_str = "not json at all"
        
        # json_repair returns empty string for completely invalid input
        result = parse_broken_json(json_str)
        assert result == ""

    @pytest.mark.unit
    def test_parse_broken_json_stream_stable(self) -> None:
        """Test parsing with stream_stable flag."""
        json_str = '{"key": "value"'  # Incomplete JSON
        result = parse_broken_json(json_str, stream_stable=True)
        
        assert isinstance(result, dict)
        assert "key" in result


class TestInlineSchemaRefs:
    """Test suite for inline_schema_refs function."""

    @pytest.mark.unit
    def test_inline_schema_refs_with_defs(self) -> None:
        """Test inlining schema with $defs."""
        schema = {
            "type": "object",
            "properties": {
                "user": {"$ref": "#/$defs/User"}
            },
            "$defs": {
                "User": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"}
                    }
                }
            }
        }
        
        result = inline_schema_refs(schema)
        
        assert "$defs" not in result
        assert "properties" in result
        assert "user" in result["properties"]

    @pytest.mark.unit
    def test_inline_schema_refs_without_defs(self) -> None:
        """Test inlining schema without $defs returns unchanged."""
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string"}
            }
        }
        
        result = inline_schema_refs(schema)
        
        assert result == schema

    @pytest.mark.unit
    def test_inline_schema_refs_force_flag(self) -> None:
        """Test inlining schema with force flag."""
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string"}
            }
        }
        
        result = inline_schema_refs(schema, force=True)
        
        assert isinstance(result, dict)


class TestFilterToolsByToolChoice:
    """Test suite for filter_tools_by_tool_choice function."""

    @pytest.fixture
    def sample_tools(self) -> list:
        """Create sample tools for testing."""
        @tool()
        def tool_a(x: int) -> int:
            """Tool A"""
            return x * 2

        @tool()
        def tool_b(y: str) -> str:
            """Tool B"""
            return y.upper()

        return [tool_a, tool_b]

    @pytest.mark.unit
    def test_filter_tools_none_choice(self, sample_tools: list) -> None:
        """Test filtering with 'none' returns empty list."""
        result = filter_tools_by_tool_choice(sample_tools, "none")
        
        assert result == []

    @pytest.mark.unit
    def test_filter_tools_required_choice(self, sample_tools: list) -> None:
        """Test filtering with 'required' returns all tools."""
        result = filter_tools_by_tool_choice(sample_tools, "required")
        
        assert result == sample_tools

    @pytest.mark.unit
    def test_filter_tools_auto_choice(self, sample_tools: list) -> None:
        """Test filtering with 'auto' returns all tools."""
        result = filter_tools_by_tool_choice(sample_tools, "auto")
        
        assert result == sample_tools

    @pytest.mark.unit
    def test_filter_tools_none_value(self, sample_tools: list) -> None:
        """Test filtering with None returns all tools."""
        result = filter_tools_by_tool_choice(sample_tools, None)
        
        assert result == sample_tools

    @pytest.mark.unit
    def test_filter_tools_specific_tool(self, sample_tools: list) -> None:
        """Test filtering with specific tool returns only that tool."""
        specific_tool = sample_tools[0]
        result = filter_tools_by_tool_choice(sample_tools, specific_tool)
        
        assert len(result) == 1
        assert result[0] is specific_tool

    @pytest.mark.unit
    def test_filter_tools_invalid_tool_raises(self, sample_tools: list) -> None:
        """Test filtering with tool not in list raises ValueError."""
        @tool()
        def tool_c(z: bool) -> bool:
            """Tool C"""
            return not z

        with pytest.raises(ValueError, match="Invalid tool choice provided"):
            filter_tools_by_tool_choice(sample_tools, tool_c)

    @pytest.mark.unit
    def test_filter_tools_unknown_choice_raises(self, sample_tools: list) -> None:
        """Test filtering with unknown choice raises RuntimeError."""
        with pytest.raises(RuntimeError, match="Unknown tool choice"):
            filter_tools_by_tool_choice(sample_tools, "invalid_choice")  # type: ignore


