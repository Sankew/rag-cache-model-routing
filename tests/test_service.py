from dataclasses import replace

from rag_portfolio.access import ACLStore
from rag_portfolio.baseline import ExtractiveDemoGenerator, HashingEmbedder, MemoryIndex, ingest_document
from rag_portfolio.domain import ACL, Answer, Citation, Principal
from rag_portfolio.optimization import AnswerCache, ModelPrice, ModelRouter, OptimizationMetrics
from rag_portfolio.service import SecureRAGService


class FixedGenerator:
    def __init__(self, model_id):
        self.model_id = model_id

    def generate(self, question, evidence):
        if not evidence:
            return Answer("No evidence", (), self.model_id, 5, 2)
        chunk = evidence[0].chunk
        return Answer("20 days", (Citation(chunk.document_id, chunk.chunk_id, chunk.version),), self.model_id, 10, 2)


class UncitedGenerator:
    def __init__(self, model_id):
        self.model_id = model_id

    def generate(self, question, evidence):
        return Answer("20 days", (), self.model_id, 10, 2)


def test_service_cache_and_revocation():
    embedder = HashingEmbedder()
    index = MemoryIndex()
    store = ACLStore()
    acl = ACL("tenant", frozenset({"staff"}), frozenset())
    chunks = ingest_document("leave", "Annual leave is 20 days per year.", acl, embedder)
    index.upsert(chunks)
    store.update(chunks[0].document_id, acl)
    user = Principal("alice", "tenant", frozenset({"staff"}))
    metrics = OptimizationMetrics({"small": ModelPrice(1, 2), "strong": ModelPrice(5, 10)}, "test")
    service = SecureRAGService(
        index=index, acl_store=store, embedder=embedder,
        generators={name: FixedGenerator(name) for name in ("small", "strong")},
        default_model="strong", top_k=1, cache=AnswerCache(acl_store=store),
        router=ModelRouter("small", "strong"), metrics=metrics,
    )
    first = service.answer(user, "How many annual leave days?")
    second = service.answer(user, "How many annual leave days?")
    assert first.cache_status == "miss" and first.answer.model_id == "small"
    assert second.cache_status == "exact" and second.answer == first.answer
    assert metrics.summary()["cache_hit_rate"] == 0.5

    store.update(chunks[0].document_id, replace(acl, allowed_roles=frozenset(), revision=2))
    revoked = service.answer(user, "How many annual leave days?")
    assert revoked.cache_status == "miss"
    assert revoked.answer.citations == ()


def test_uncited_escalation_abstains_and_counts_both_calls():
    embedder = HashingEmbedder()
    index = MemoryIndex()
    store = ACLStore()
    acl = ACL("tenant", frozenset({"staff"}), frozenset())
    chunks = ingest_document("leave", "Annual leave is 20 days per year.", acl, embedder)
    index.upsert(chunks)
    store.update(chunks[0].document_id, acl)
    metrics = OptimizationMetrics({"small": ModelPrice(1, 2), "strong": ModelPrice(5, 10)}, "test")
    service = SecureRAGService(
        index=index, acl_store=store, embedder=embedder,
        generators={name: UncitedGenerator(name) for name in ("small", "strong")},
        default_model="strong", top_k=1, cache=AnswerCache(acl_store=store),
        router=ModelRouter("small", "strong"), metrics=metrics,
    )
    user = Principal("alice", "tenant", frozenset({"staff"}))

    result = service.answer(user, "How many annual leave days?")
    assert result.answer.text == "I don't know based on the available documents."
    assert result.answer.citations == ()
    assert result.route_reason == "single_document_fact+escalated"
    assert metrics.summary()["total_cost"] == 0.000084

    repeated = service.answer(user, "How many annual leave days?")
    assert repeated.cache_status == "miss"


def cached_service():
    embedder, index, store = HashingEmbedder(), MemoryIndex(), ACLStore()
    acl = ACL("tenant", frozenset({"staff"}), frozenset())

    def write(name, text):
        chunks = ingest_document(name, text, acl, embedder)
        index.upsert(chunks)
        if store.get(chunks[0].document_id) is None:
            store.update(chunks[0].document_id, acl)
    write("leave", "Annual leave is 20 days per year.")
    service = SecureRAGService(
        index=index, acl_store=store, embedder=embedder,
        generators={"strong": ExtractiveDemoGenerator()}, default_model="strong", top_k=1,
        cache=AnswerCache(acl_store=store),
    )
    return service, write


USER = Principal("alice", "tenant", frozenset({"staff"}))
LEAVE = "How many annual leave days per year?"


def test_unrelated_write_keeps_the_cached_answer_and_new_text_replaces_it():
    service, write = cached_service()
    assert service.answer(USER, LEAVE).cache_status == "miss"
    write("parking", "Bays are numbered from one to forty.")
    assert service.answer(USER, LEAVE).cache_status == "exact"
    write("leave", "Annual leave is 25 days per year.")  # same version number, new text
    changed = service.answer(USER, LEAVE)
    assert changed.cache_status == "miss" and "25 days" in changed.answer.text
    other = service.answer(Principal("bob", "tenant", frozenset({"staff"})), LEAVE)
    assert other.cache_status == "miss"


def test_text_replaced_during_a_request_is_not_answered_from_the_cache_later(monkeypatch):
    service, write = cached_service()
    query = service.index.query

    def query_then_replace(*args, **kwargs):
        hits = query(*args, **kwargs)
        write("leave", "Annual leave is 25 days per year.")
        return hits
    monkeypatch.setattr(service.index, "query", query_then_replace)
    assert "20 days" in service.answer(USER, LEAVE).answer.text
    monkeypatch.setattr(service.index, "query", query)
    later = service.answer(USER, LEAVE)
    assert later.cache_status == "miss" and "25 days" in later.answer.text
