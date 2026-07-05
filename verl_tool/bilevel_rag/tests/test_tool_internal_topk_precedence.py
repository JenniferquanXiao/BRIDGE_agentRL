"""Explicit --internal_topk must beat the inherited INTERNAL_TOPK environment."""

import pytest

from verl_tool.bilevel_rag.tool_server.search_retrieval import BilevelSearchRetrievalTool


def make_tool(**kwargs):
    return BilevelSearchRetrievalTool(retriever_url="http://127.0.0.1:9/retrieve", **kwargs)


def test_explicit_arg_beats_env(monkeypatch):
    # The launcher leaks the trainer-side schedule base (e.g. 10) into the tool
    # server environment; the recipe's explicit CLI value must win.
    monkeypatch.setenv("INTERNAL_TOPK", "10")
    tool = make_tool(topk=3, internal_topk=20)
    assert tool.internal_topk == 20


def test_env_used_when_arg_absent(monkeypatch):
    monkeypatch.setenv("INTERNAL_TOPK", "12")
    tool = make_tool(topk=3, internal_topk=None)
    assert tool.internal_topk == 12


def test_bilevel_env_alias_used_when_arg_absent(monkeypatch):
    monkeypatch.delenv("INTERNAL_TOPK", raising=False)
    monkeypatch.setenv("BILEVEL_RETRIEVER_INTERNAL_TOPK", "14")
    tool = make_tool(topk=3, internal_topk=None)
    assert tool.internal_topk == 14


def test_falls_back_to_visible_topk(monkeypatch):
    monkeypatch.delenv("INTERNAL_TOPK", raising=False)
    monkeypatch.delenv("BILEVEL_RETRIEVER_INTERNAL_TOPK", raising=False)
    tool = make_tool(topk=3, internal_topk=None)
    assert tool.internal_topk == 3


def test_rejects_internal_topk_below_visible_topk(monkeypatch):
    monkeypatch.delenv("INTERNAL_TOPK", raising=False)
    with pytest.raises(ValueError, match="internal_topk must be >= topk"):
        make_tool(topk=5, internal_topk=2)
