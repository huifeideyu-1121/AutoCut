"""Markdown 解析与句子拆分测试。"""
import pytest
from autocut.parse_md import parse_md, md_to_plain_sentences, read_md


def test_parse_md_blocks():
    content = "# Title\n\nFirst paragraph. Second sentence.\n\n## Section\n\nAnother."
    blocks = parse_md(content)
    assert len(blocks) >= 3
    assert blocks[0].kind == "heading" and blocks[0].text == "Title"
    assert blocks[1].kind == "paragraph"


def test_md_to_plain_sentences():
    content = "Hello world. How are you? Fine!"
    assert md_to_plain_sentences(content) == ["Hello world.", "How are you?", "Fine!"]


def test_md_to_plain_sentences_with_headings():
    content = "# Intro\n\nFirst. Second.\n\n## Part 2\n\nThird."
    s = md_to_plain_sentences(content)
    assert "First." in s
    assert "Second." in s
    assert "Third." in s
