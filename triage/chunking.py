"""Chunking: how a long document is cut into pieces before it is indexed.

WHY CHUNK AT ALL
    A language model reads a limited amount of text per request (its context window), and
    every word sent costs money and attention. A team handbook of several pages cannot be
    pasted in whole for every question. So long documents are cut into chunks, the chunks
    are indexed, and only the best few are handed to the model.

WHAT CAN GO WRONG
    * Chunks too big: the right passage is in there, but most of the context is spent on
      text about something else, or the chunk does not fit and is cut off.
    * Chunks too small: the match is precise, but the answer is cut in half, or sits in the
      neighbouring chunk that was not retrieved.
    * The chunk that matches is not the chunk that answers: an incident report looks like
      the "symptoms" and "diagnosis" part of a guide, while the fix is in "mitigation".

WHAT THIS FILE BUILDS
    The 15 guides of the dataset are a few sentences each, too short to need chunking. To
    study the problem they are glued into three long handbooks of five guides each, the way
    a team wiki page collects many procedures. Every word remembers which guide, section
    and sentence it came from, so that experiment 11 can check exactly how much of the right
    fix ended up in the context.

THE STRATEGIES COMPARED
    whole       the handbook as one chunk (no chunking)
    fixed       a window of N words, optionally overlapping the previous window
    neighbours  small fixed chunks, each returned together with the chunk before and after
    by_guide    one chunk per guide: cut at headings (structure-aware chunking)
    by_section  one chunk per section of a guide
    parent      match on a section, return the whole guide it belongs to ("small-to-big")
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

SECTIONS = ("symptoms", "diagnosis", "mitigation", "questions")
GUIDES_PER_HANDBOOK = 5


@dataclass(frozen=True)
class Word:
    """One word of a handbook, with a note of where it came from."""
    text: str
    guide: str       # id of the guide, for example TSG-004
    section: str     # "title" or one of SECTIONS
    step: int        # which sentence of that section (0, 1, 2, ...)


@dataclass(frozen=True)
class Chunk:
    """A run of words in one handbook: positions start (included) to end (not included)."""
    book: int
    start: int
    end: int

    def positions(self) -> list[tuple[int, int]]:
        return [(self.book, i) for i in range(self.start, self.end)]


Handbook = list[Word]


def build_handbooks(guides: Sequence[dict], per_book: int = GUIDES_PER_HANDBOOK) -> list[Handbook]:
    """Glue the guides, in id order, into handbooks of `per_book` guides each."""
    books: list[Handbook] = []
    ordered = sorted(guides, key=lambda g: g["id"])
    for first in range(0, len(ordered), per_book):
        book: Handbook = []
        for guide in ordered[first:first + per_book]:
            book += [Word(w, guide["id"], "title", 0) for w in guide["title"].split()]
            for section in SECTIONS:
                for step, sentence in enumerate(guide[section]):
                    book += [Word(w, guide["id"], section, step) for w in sentence.split()]
        books.append(book)
    return books


def text_of(chunk: Chunk, books: Sequence[Handbook]) -> str:
    return " ".join(w.text for w in books[chunk.book][chunk.start:chunk.end])


# --- strategies ---------------------------------------------------------------------------
def whole(books: Sequence[Handbook]) -> list[Chunk]:
    return [Chunk(b, 0, len(book)) for b, book in enumerate(books)]


def fixed(books: Sequence[Handbook], size: int, overlap: int = 0) -> list[Chunk]:
    """Windows of `size` words. With overlap, each window repeats the last `overlap` words
    of the previous one, so a sentence cut by one boundary is whole in the next window."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be smaller than the chunk size")
    chunks = []
    for b, book in enumerate(books):
        start = 0
        while start < len(book):
            chunks.append(Chunk(b, start, min(start + size, len(book))))
            if start + size >= len(book):
                break
            start += size - overlap
    return chunks


def _cut_book(b: int, book: Handbook, key) -> list[Chunk]:
    """One chunk per run of neighbouring words that share the same key."""
    chunks, start = [], 0
    for i in range(1, len(book) + 1):
        if i == len(book) or key(book[i]) != key(book[start]):
            chunks.append(Chunk(b, start, i))
            start = i
    return chunks


def by_guide(books: Sequence[Handbook]) -> list[Chunk]:
    """Cut at headings: every guide becomes one chunk."""
    return [chunk for b, book in enumerate(books) for chunk in _cut_book(b, book, lambda w: w.guide)]


def by_section(books: Sequence[Handbook]) -> list[Chunk]:
    """Every section of every guide becomes one chunk. A title stays with the section after it."""
    chunks = []
    for b, book in enumerate(books):
        first_section: dict[str, str] = {}
        for word in book:
            if word.section != "title":
                first_section.setdefault(word.guide, word.section)

        def key(word: Word, first_section=first_section):
            return word.guide, first_section[word.guide] if word.section == "title" else word.section

        chunks += _cut_book(b, book, key)
    return chunks


def with_neighbours(chunk: Chunk, chunks: Sequence[Chunk]) -> Chunk:
    """The chunk plus the one before and the one after it in the same handbook."""
    same_book = [c for c in chunks if c.book == chunk.book]
    i = same_book.index(chunk)
    return Chunk(chunk.book, same_book[max(0, i - 1)].start, same_book[min(len(same_book) - 1, i + 1)].end)


def parent_guide(chunk: Chunk, books: Sequence[Handbook]) -> Chunk:
    """The whole guide that a (smaller) chunk starts in: match small, return big."""
    book = books[chunk.book]
    guide = book[chunk.start].guide
    start = end = chunk.start
    while start > 0 and book[start - 1].guide == guide:
        start -= 1
    while end < len(book) and book[end].guide == guide:
        end += 1
    return Chunk(chunk.book, start, end)


# --- context assembly and scoring ---------------------------------------------------------
def build_context(ranked: Sequence[Chunk], budget: int) -> list[tuple[int, int]]:
    """Fill a context of at most `budget` words with the best-ranked chunks.

    Chunks are taken in rank order. A word already in the context is not added twice
    (overlapping chunks would otherwise waste the budget), and the last chunk is cut off
    where the budget ends, exactly as a real prompt builder has to do.
    """
    context: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for chunk in ranked:
        for position in chunk.positions():
            if len(context) >= budget:
                return context
            if position not in seen:
                seen.add(position)
                context.append(position)
    return context


def score_context(context: Sequence[tuple[int, int]], books: Sequence[Handbook], guide_id: str) -> dict:
    """How useful is this context for an incident whose right guide is `guide_id`?

    fix_recall    share of the guide's mitigation steps that are in the context in full
    complete_fix  True if every mitigation step is there in full
    precision     share of the context's words that come from the right guide
    """
    in_context = set(context)
    steps: dict[int, list[tuple[int, int]]] = {}
    for b, book in enumerate(books):
        for i, word in enumerate(book):
            if word.guide == guide_id and word.section == "mitigation":
                steps.setdefault(word.step, []).append((b, i))
    present = sum(1 for positions in steps.values() if all(p in in_context for p in positions))
    from_right_guide = sum(1 for b, i in context if books[b][i].guide == guide_id)
    return {"fix_recall": present / len(steps) if steps else 0.0,
            "complete_fix": bool(steps) and present == len(steps),
            "precision": from_right_guide / len(context) if context else 0.0}
