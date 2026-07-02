"""RAG: ingest documents, retrieve with citations.

    PYTHONPATH=src python3 examples/04_rag_pipeline.py
"""
from agentum.knowledge import Document, KnowledgeBase, RagPipeline
from agentum.models.mock import MockProvider

kb = KnowledgeBase()
kb.ingest(Document(
    text=("Agentum's core is dependency-free. Providers and the API server "
          "are optional extras. The test suite runs entirely offline."),
    source="docs/architecture.md"))
kb.ingest(Document(
    text=("Workflows checkpoint every step, so they can pause for human "
          "approval and resume later, even after a crash."),
    source="docs/capabilities.md"))

model = MockProvider(script=[
    "Workflows checkpoint at every step and can resume after a crash [2]."])
rag = RagPipeline(model, kb)

answer = rag.ask("How do workflows survive interruptions?")
print("answer:   ", answer.text)
print("citations:", answer.citations)
