"""Multi-agent system: registry, supervision, group chat, consensus."""
from .team import (AgentRegistry, GroupChat, Handoff, Supervisor, debate,
                   handoff, vote)

__all__ = ["AgentRegistry", "GroupChat", "Handoff", "Supervisor", "debate",
           "handoff", "vote"]
