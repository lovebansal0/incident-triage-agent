"""Chunking strategies, context assembly, the two kinds of knowledge store, and tracing."""
import pytest

from triage import chunking as ck
from triage.knowledge import CauseClassifier, RetrievalMemory, as_resolved
from triage.tracing import Trace, estimated_cost, latency_summary, percentile, usage_from_messages


@pytest.fixture(scope="module")
def books(kb):
    return ck.build_handbooks(kb.tsgs)


def _covers_every_word_once(chunks, books) -> bool:
    positions = [p for chunk in chunks for p in chunk.positions()]
    return len(positions) == len(set(positions)) == sum(len(book) for book in books)


# --- handbooks and strategies -------------------------------------------------------------
def test_handbooks_hold_every_guide_once_and_every_word_knows_its_origin(kb, books):
    assert len(books) == 3
    guides_per_book = [list(dict.fromkeys(word.guide for word in book)) for book in books]
    assert sorted(g for guides in guides_per_book for g in guides) == sorted(t["id"] for t in kb.tsgs)
    first = kb.guide(guides_per_book[0][0])
    title_words = [w.text for w in books[0] if w.guide == first["id"] and w.section == "title"]
    assert " ".join(title_words) == first["title"]
    step_two = [w.text for w in books[0] if (w.guide, w.section, w.step) == (first["id"], "mitigation", 1)]
    assert " ".join(step_two) == first["mitigation"][1]


def test_strategies_without_overlap_cover_every_word_exactly_once(books):
    for chunks in (ck.whole(books), ck.fixed(books, 50), ck.by_guide(books), ck.by_section(books)):
        assert _covers_every_word_once(chunks, books)


def test_fixed_windows_overlap_by_the_requested_number_of_words(books):
    chunks = ck.fixed(books, 50, 25)
    first, second = chunks[0], chunks[1]
    assert (first.start, first.end, second.start) == (0, 50, 25)
    assert all(chunk.end - chunk.start <= 50 for chunk in chunks)
    with pytest.raises(ValueError):
        ck.fixed(books, 50, 50)


def test_cutting_at_headings_gives_one_chunk_per_guide(kb, books):
    chunks = ck.by_guide(books)
    assert len(chunks) == len(kb.tsgs)
    for chunk in chunks:
        assert len({word.guide for word in books[chunk.book][chunk.start:chunk.end]}) == 1


def test_section_chunks_keep_the_title_with_the_first_section(books):
    chunks = ck.by_section(books)
    first = books[0][chunks[0].start:chunks[0].end]
    assert {word.section for word in first} == {"title", "symptoms"}
    assert {word.section for word in books[0][chunks[1].start:chunks[1].end]} == {"diagnosis"}
    for chunk in chunks:                                     # never two guides in one section chunk
        assert len({word.guide for word in books[chunk.book][chunk.start:chunk.end]}) == 1


def test_parent_of_a_section_is_its_whole_guide_and_neighbours_stay_inside_the_book(books):
    sections, guides = ck.by_section(books), ck.by_guide(books)
    assert ck.parent_guide(sections[2], books) == guides[0]
    small = ck.fixed(books, 25)
    assert ck.with_neighbours(small[0], small) == ck.Chunk(0, 0, 50)             # no chunk before the first
    assert ck.with_neighbours(small[3], small) == ck.Chunk(0, 50, 125)
    last = small[-1]
    assert ck.with_neighbours(last, small).end == last.end                        # no chunk after the last


# --- context assembly and scoring ---------------------------------------------------------
def test_context_respects_the_budget_and_does_not_repeat_words():
    ranked = [ck.Chunk(0, 0, 50), ck.Chunk(0, 25, 75), ck.Chunk(1, 0, 50)]
    context = ck.build_context(ranked, 90)
    assert len(context) == 90 == len(set(context))
    assert context[:75] == [(0, i) for i in range(75)]       # the overlap was added once
    assert context[75:] == [(1, i) for i in range(15)]       # the last chunk is cut where the budget ends
    assert ck.build_context(ranked, 1000) == [(0, i) for i in range(75)] + [(1, i) for i in range(50)]


def test_scoring_knows_a_complete_fix_from_half_of_one(kb, books):
    guide = ck.by_guide(books)[1]
    guide_id = books[guide.book][guide.start].guide
    whole = ck.score_context(guide.positions(), books, guide_id)
    assert whole == {"fix_recall": 1.0, "complete_fix": True, "precision": 1.0}

    mitigation = [(guide.book, i) for i in range(guide.start, guide.end)
                  if books[guide.book][i].section == "mitigation"]
    half = ck.score_context(mitigation[:len(mitigation) // 2], books, guide_id)
    assert 0 < half["fix_recall"] < 1 and half["complete_fix"] is False and half["precision"] == 1.0

    other = ck.by_guide(books)[2]
    wrong = ck.score_context(other.positions(), books, guide_id)
    assert wrong == {"fix_recall": 0.0, "complete_fix": False, "precision": 0.0}
    assert ck.score_context([], books, guide_id)["precision"] == 0.0


# --- knowledge in an index, knowledge in weights ------------------------------------------
def test_resolving_an_incident_moves_its_labels_into_the_record(kb):
    incident = kb.test[0]
    record = as_resolved(incident)
    assert "labels" not in record and record["root_cause"] == incident["labels"]["root_cause"]
    assert record["title"] == incident["title"] and "labels" in incident          # the original is untouched


def test_a_classifier_cannot_name_a_cause_it_never_saw_and_an_index_learns_it_from_one_document(kb):
    cause = "disk_full"
    known = [doc for doc in kb.history if doc["root_cause"] != cause]
    example = next(as_resolved(i) for i in kb.test if i["labels"]["root_cause"] == cause)

    classifier = CauseClassifier(known)
    assert cause not in classifier.known_causes and classifier.predict(example) != cause

    memory = RetrievalMemory(known)
    assert memory.predict(example, 1) != cause
    updated = memory.write_back([example])                                         # learning = one append
    assert updated.predict(example, 1) == cause and len(updated.docs) == len(known) + 1
    assert len(memory.docs) == len(known)                                          # write_back returns a new store

    retrained = CauseClassifier(known + [example])
    assert cause in retrained.known_causes


def test_classifier_batch_and_single_predictions_agree(kb):
    classifier = CauseClassifier(kb.history[:200])
    sample = kb.test[:10]
    assert classifier.predict_many(sample) == [classifier.predict(i) for i in sample]


# --- tracing ------------------------------------------------------------------------------
def test_trace_records_spans_in_order_with_attributes_filled_in_late():
    trace = Trace()
    with trace.span("search", index="tfidf") as attrs:
        attrs["results"] = 5
    with trace.span("vote"):
        pass
    assert [span.name for span in trace.spans] == ["search", "vote"]
    assert trace.spans[0].attributes == {"index": "tfidf", "results": 5}
    assert trace.seconds == pytest.approx(sum(span.seconds for span in trace.spans)) and trace.seconds >= 0
    rendered = trace.render().splitlines()
    assert rendered[0] == "Trace:" and "index=tfidf, results=5" in rendered[1]
    assert rendered[-1].strip().startswith("total")


def test_a_span_is_recorded_even_when_the_step_fails():
    trace = Trace()
    with pytest.raises(RuntimeError):
        with trace.span("flaky tool"):
            raise RuntimeError("boom")
    assert [span.name for span in trace.spans] == ["flaky tool"]


def test_offline_triage_reports_where_its_time_went(kb):
    from triage import offline

    trace = Trace()
    offline.triage(kb.test_incident("INC-T-0074"), kb, trace=trace)
    assert [span.name for span in trace.spans] == ["search past incidents", "vote on root cause",
                                                    "check for a recurrence", "pick the guide", "assemble the report"]
    assert trace.spans[2].attributes == {"match": "INC-H-0095"}


def test_usage_and_cost_arithmetic():
    class Usage:
        def __init__(self, prompt, completion):
            self.prompt_tokens, self.completion_tokens = prompt, completion

    class Message:
        def __init__(self, usage=None):
            self.metadata = {"usage": usage} if usage else {}

    usage = usage_from_messages([Message(), Message(Usage(100, 10)), Message(Usage(250, 40)), Message()])
    assert usage == {"model_calls": 2, "prompt_tokens": 350, "completion_tokens": 50}
    assert estimated_cost(usage, None) is None
    assert estimated_cost(usage, (2.0, 8.0)) == pytest.approx((350 * 2.0 + 50 * 8.0) / 1_000_000)


def test_percentiles_use_the_nearest_rank():
    values = [0.010] * 19 + [1.0]
    assert percentile(values, 0.95) == 0.010 and percentile(values, 1.0) == 1.0 and percentile([], 0.5) == 0.0
    summary = latency_summary(values)
    assert summary["median_ms"] == pytest.approx(10.0) and summary["p95_ms"] == pytest.approx(10.0)
    assert latency_summary([]) == {"median_ms": 0.0, "p95_ms": 0.0}
