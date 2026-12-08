"""Word-based overlapping document chunking with noise filtering."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import config
from backend.text_extractor import ExtractedSegment

_ALNUM_WORD_RE = re.compile(r"[A-Za-z0-9]+")


@dataclass
class TextChunk:
    """A single indexed text passage ready for embedding."""

    passage_number: int
    page_number: Optional[int]
    text: str
    word_count: int


def is_meaningful_chunk(text: str, min_words: int = config.MIN_CHUNK_WORDS) -> bool:
    """Return True if chunk contains enough alphanumeric words to be worth embedding."""
    if not text or not text.strip():
        return False
    alnum_tokens = _ALNUM_WORD_RE.findall(text)
    if len(alnum_tokens) < min_words:
        return False
    total_chars = sum(len(tok) for tok in alnum_tokens)
    return total_chars >= 8


def chunk_segments(
    segments: list[ExtractedSegment],
    chunk_size: int = config.DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = config.DEFAULT_CHUNK_OVERLAP,
    min_words: int = config.MIN_CHUNK_WORDS,
) -> list[TextChunk]:
    """
    Split extracted document segments into overlapping word chunks.

    Preserves segment page numbers (for PDFs) and filters empty or trivial chunks.
    """
    if chunk_size < 10:
        raise ValueError("chunk_size must be at least 10 words.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    step = chunk_size - chunk_overlap
    chunks: list[TextChunk] = []
    passage_counter = 1

    for segment in segments:
        words = segment.text.split()
        if not words:
            continue

        if len(words) <= chunk_size:
            candidate = " ".join(words)
            if is_meaningful_chunk(candidate, min_words=min_words):
                chunks.append(
                    TextChunk(
                        passage_number=passage_counter,
                        page_number=segment.page_number,
                        text=candidate,
                        word_count=len(words),
                    )
                )
                passage_counter += 1
            continue

        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            slice_words = words[start:end]
            candidate = " ".join(slice_words)

            if is_meaningful_chunk(candidate, min_words=min_words):
                chunks.append(
                    TextChunk(
                        passage_number=passage_counter,
                        page_number=segment.page_number,
                        text=candidate,
                        word_count=len(slice_words),
                    )
                )
                passage_counter += 1

            if end >= len(words):
                break
            start += step

    return chunks
