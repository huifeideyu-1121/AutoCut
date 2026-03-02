"""Whisper 对齐逻辑测试（不调用真实 Whisper）。"""
import pytest
from autocut.whisper_align import align_whisper_to_transcript, AlignedSentence


def test_align_single_sentence():
    segments = [
        {"start": 0.0, "end": 1.5, "text": "Today we will"},
        {"start": 1.5, "end": 3.0, "text": "talk about AI."},
    ]
    sentences = ["Today we will talk about AI."]
    r = align_whisper_to_transcript(segments, sentences)
    assert len(r.sentences) == 1
    assert r.sentences[0].aligned is True
    assert r.sentences[0].start_time == 0.0
    assert r.sentences[0].end_time == 3.0
    assert r.skipped_indices == []


def test_align_skip_on_no_match():
    # 文本完全不重叠且长度差异大，应跳过
    segments = [{"start": 0.0, "end": 2.0, "text": "One two three."}]
    sentences = ["Alpha beta gamma delta epsilon completely unrelated content."]
    r = align_whisper_to_transcript(segments, sentences)
    assert len(r.sentences) == 1
    assert r.sentences[0].aligned is False
    assert r.skipped_indices == [0]


def test_align_two_sentences():
    segments = [
        {"start": 0.0, "end": 1.0, "text": "First sentence."},
        {"start": 1.0, "end": 2.5, "text": "Second one."},
    ]
    sentences = ["First sentence.", "Second one."]
    r = align_whisper_to_transcript(segments, sentences)
    assert len(r.sentences) == 2
    assert r.sentences[0].aligned and r.sentences[0].start_time == 0.0 and r.sentences[0].end_time == 1.0
    assert r.sentences[1].aligned and r.sentences[1].start_time == 1.0 and r.sentences[1].end_time == 2.5
