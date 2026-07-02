"""Memory and knowledge tests: recall, compression, persistence, RAG."""
from agentum.core.types import Message
from agentum.knowledge import Document, KnowledgeBase, RagPipeline, chunk_text
from agentum.memory import (ConversationMemory, MemoryKind, MemoryManager,
                            SQLiteMemory, VectorMemory)
from agentum.models.mock import MockProvider


def test_vector_memory_semantic_recall():
    memory = VectorMemory()
    memory.remember("The deploy pipeline runs on Kubernetes in us-east-1")
    memory.remember("Alice prefers short bullet-point summaries",
                    kind=MemoryKind.PREFERENCE)
    memory.remember("The cat sat on the mat")
    hits = memory.search("where does the deploy pipeline run", limit=1)
    assert "Kubernetes" in hits[0].item.text


def test_metadata_and_kind_filtering():
    memory = VectorMemory()
    memory.remember("project alpha uses postgres", project="alpha")
    memory.remember("project beta uses mysql", project="beta")
    hits = memory.search("database", limit=5,
                         metadata_filter={"project": "beta"})
    assert len(hits) == 1 and "beta" in hits[0].item.text


def test_conversation_compression():
    memory = ConversationMemory(max_messages=6, keep_recent=3)
    for i in range(10):
        memory.add(Message.user(f"message number {i}"))
    assert len(memory.messages) <= 6
    assert "compressed" in memory.summary
    context = memory.context()
    assert context[0].content.startswith("Earlier conversation")


def test_sqlite_memory_persists(tmp_path):
    path = str(tmp_path / "mem.db")
    first = SQLiteMemory(path=path)
    first.remember("the API rate limit is 100 rps")
    second = SQLiteMemory(path=path)  # fresh instance, same file
    hits = second.search("what is the API rate limit")
    assert hits and "100 rps" in hits[0].item.text
    assert second.delete(hits[0].item.id)
    third = SQLiteMemory(path=path)
    assert not third.all()


def test_memory_manager_context_assembly():
    manager = MemoryManager()
    manager.remember_fact("The service is deployed in Frankfurt")
    manager.scratchpad.note("checked DNS, all fine")
    manager.conversation.add(Message.user("hello"))
    context = manager.context_for("where is the service deployed?")
    joined = "\n".join(m.content for m in context)
    assert "Frankfurt" in joined and "checked DNS" in joined
    assert context[-1].content == "hello"


def test_chunking_respects_size():
    text = ". ".join(f"Sentence number {i}" for i in range(100))
    chunks = chunk_text(text, chunk_size=200, overlap=20)
    assert len(chunks) > 5
    assert all(len(c) <= 260 for c in chunks)  # size + one sentence slack


def test_kb_incremental_indexing_and_versioning():
    kb = KnowledgeBase()
    doc = Document(text="Widgets cost $5 each.", source="pricing.md")
    assert kb.ingest(doc) == 1
    assert kb.ingest(doc) == 0  # unchanged -> skipped
    updated = Document(text="Widgets cost $7 each after the update.",
                       source="pricing.md")
    assert kb.ingest(updated) == 1  # replaced
    chunks = kb.retrieve("widget price")
    assert len(chunks) == 1 and "$7" in chunks[0].text


def test_rag_pipeline_cites_sources():
    kb = KnowledgeBase()
    kb.ingest(Document(text="The capital of Freedonia is Fredville.",
                       source="atlas.md"))
    model = MockProvider(script=["The capital is Fredville [1]."])
    answer = RagPipeline(model, kb).ask("What is the capital of Freedonia?")
    assert "[1]" in answer.text
    assert answer.citations == ["[1] atlas.md"]


def test_rag_pipeline_without_knowledge():
    answer = RagPipeline(MockProvider(), KnowledgeBase()).ask("anything?")
    assert answer.citations == []
