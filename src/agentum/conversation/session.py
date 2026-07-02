"""Conversation engine: persistent sessions, personas, branching, summaries.

Sessions wrap an Agent with durable multi-turn context: each session owns a
ConversationMemory, can switch personas mid-conversation, branch into
alternate continuations, and persist/restore across process restarts via a
SessionStore.
"""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field
from typing import Any

from ..core.agent import Agent
from ..core.types import Message, Role, RunResult, new_id, now
from ..memory.short_term import ConversationMemory


@dataclass
class Persona:
    name: str
    system_prompt: str
    language: str = "en"   # reply language; multi-language support


@dataclass
class Session:
    agent: Agent
    id: str = field(default_factory=lambda: new_id("sess"))
    persona: Persona | None = None
    parent_id: str | None = None     # set when branched
    created_at: float = field(default_factory=now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def send(self, text: str) -> RunResult:
        """One conversational turn (context accumulates in agent memory)."""
        if self.persona:
            base = self.persona.system_prompt
            if self.persona.language != "en":
                base += f"\nAlways reply in language: {self.persona.language}."
            self.agent.config.system_prompt = base
        return self.agent.run(text)

    def switch_persona(self, persona: Persona) -> None:
        """Role switching mid-conversation; history is preserved."""
        self.persona = persona

    def branch(self) -> "Session":
        """Fork the conversation: the branch shares history so far, then
        diverges independently (conversation branching / what-if turns)."""
        clone_memory = ConversationMemory(
            max_messages=self.agent.memory.conversation.max_messages,
            keep_recent=self.agent.memory.conversation.keep_recent,
            summarizer=self.agent.memory.conversation.summarizer)
        clone_memory.messages = list(self.agent.memory.conversation.messages)
        clone_memory.summary = self.agent.memory.conversation.summary
        branched_agent = Agent(
            name=self.agent.name, model=self.agent.model,
            tools=self.agent.registry, config=self.agent.config,
            bus=self.agent.bus, tracer=self.agent.tracer,
            costs=self.agent.costs)
        branched_agent.memory.conversation = clone_memory
        branched_agent.memory.long_term = self.agent.memory.long_term
        return Session(agent=branched_agent, persona=self.persona,
                       parent_id=self.id)

    def summary(self) -> str:
        memory = self.agent.memory.conversation
        parts = []
        if memory.summary:
            parts.append(memory.summary)
        recent = [f"{m.role.value}: {m.content[:150]}"
                  for m in memory.messages[-10:] if m.content]
        parts.extend(recent)
        return "\n".join(parts)

    def compress(self) -> None:
        self.agent.memory.conversation.compress()


class SessionStore:
    """JSON-file persistence for sessions (transcript + metadata).

    Agents are reattached on load — models/tools aren't serialized, only
    conversational state, so restores work across code changes.
    """

    def __init__(self, root: str = ".agentum_sessions"):
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, session: Session) -> pathlib.Path:
        memory = session.agent.memory.conversation
        data = {
            "id": session.id,
            "parent_id": session.parent_id,
            "created_at": session.created_at,
            "metadata": session.metadata,
            "persona": ({"name": session.persona.name,
                         "system_prompt": session.persona.system_prompt,
                         "language": session.persona.language}
                        if session.persona else None),
            "summary": memory.summary,
            "messages": [{"role": m.role.value, "content": m.content,
                          "name": m.name} for m in memory.messages],
        }
        path = self.root / f"{session.id}.json"
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return path

    def load(self, session_id: str, agent: Agent) -> Session:
        data = json.loads((self.root / f"{session_id}.json").read_text("utf-8"))
        agent.memory.conversation.summary = data["summary"]
        agent.memory.conversation.messages = [
            Message(role=Role(m["role"]), content=m["content"], name=m.get("name"))
            for m in data["messages"]]
        persona = None
        if data.get("persona"):
            persona = Persona(**data["persona"])
        return Session(agent=agent, id=data["id"], persona=persona,
                       parent_id=data.get("parent_id"),
                       created_at=data.get("created_at", now()),
                       metadata=data.get("metadata", {}))

    def list_sessions(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.json"))
