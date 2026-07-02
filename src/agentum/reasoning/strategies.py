"""Reasoning strategies layered on top of any ModelProvider.

These are model-agnostic implementations of structured reasoning:
- ``chain_of_thought``: staged think-then-answer abstraction.
- ``self_consistency``: multi-path reasoning with majority answer.
- ``verify``: independent verification pass with error correction.
- ``TreeSearch``: propose/score/expand search over solution candidates.
- ``hypothesize``: hypothesis generation + evidence gathering via tools.

(Adversarial debate lives in agentum.agents.team.debate.)
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from ..core.types import Message
from ..models.base import ModelProvider, ModelRequest


def _ask(model: ModelProvider, prompt: str, *, system: str = "",
         temperature: float = 0.7) -> str:
    response = model.complete(ModelRequest(
        messages=[Message.user(prompt)], system=system, temperature=temperature))
    return response.text.strip()


def chain_of_thought(model: ModelProvider, question: str) -> tuple[str, str]:
    """Two-stage reasoning: private reasoning, then a clean final answer.

    Returns (answer, reasoning). The reasoning stays out of the final answer
    so callers can log it without exposing it to end users.
    """
    reasoning = _ask(model, f"Think step by step about this problem. Write out "
                            f"your full reasoning but no final answer yet.\n\n"
                            f"{question}", temperature=0.3)
    answer = _ask(model, f"Problem: {question}\n\nReasoning:\n{reasoning}\n\n"
                         "Based on this reasoning, give only the final answer.",
                  temperature=0.0)
    return answer, reasoning


def self_consistency(model: ModelProvider, question: str, paths: int = 3) -> str:
    """Sample several independent reasoning paths; return the majority answer."""
    answers = [chain_of_thought(model, question)[0] for _ in range(paths)]
    return Counter(a.strip() for a in answers).most_common(1)[0][0]


def verify(model: ModelProvider, question: str, answer: str) -> tuple[bool, str]:
    """Independent verification; returns (is_correct, corrected_or_note)."""
    review = _ask(model,
                  f"Question: {question}\nProposed answer: {answer}\n\n"
                  "Verify this answer rigorously. If correct reply exactly "
                  "'CORRECT'. If wrong, reply 'WRONG:' followed by the "
                  "corrected answer.",
                  system="You are a meticulous verifier.", temperature=0.0)
    if review.upper().startswith("CORRECT"):
        return True, answer
    corrected = review.split(":", 1)[-1].strip() if ":" in review else review
    return False, corrected


def correct_until_valid(model: ModelProvider, question: str,
                        validate: Callable[[str], str | None],
                        max_attempts: int = 3) -> str:
    """Error-correction loop against a programmatic validator.

    ``validate`` returns None when the answer is acceptable, else an error
    message that is fed back for another attempt.
    """
    prompt = question
    answer = _ask(model, prompt)
    for _ in range(max_attempts - 1):
        error = validate(answer)
        if error is None:
            return answer
        answer = _ask(model, f"{question}\n\nYour previous answer:\n{answer}\n"
                             f"It failed validation: {error}\nProvide a "
                             "corrected answer.")
    return answer


@dataclass
class Thought:
    text: str
    score: float = 0.0
    depth: int = 0
    parent: "Thought | None" = None

    def path(self) -> list[str]:
        node, chain = self, []
        while node:
            chain.append(node.text)
            node = node.parent
        return list(reversed(chain))


@dataclass
class TreeSearch:
    """Beam-style tree-of-thoughts search over partial solutions."""

    model: ModelProvider
    breadth: int = 3      # candidates generated per expansion
    beam: int = 2         # candidates kept per depth
    max_depth: int = 3
    scorer: Callable[[str, str], float] | None = None
    _frontier: list[Thought] = field(default_factory=list)

    def solve(self, problem: str) -> tuple[str, list[str]]:
        self._frontier = [Thought(text="(start)")]
        best = self._frontier[0]
        for depth in range(1, self.max_depth + 1):
            candidates: list[Thought] = []
            for node in self._frontier:
                candidates.extend(self._expand(problem, node, depth))
            if not candidates:
                break
            candidates.sort(key=lambda t: t.score, reverse=True)
            self._frontier = candidates[: self.beam]
            if self._frontier[0].score > best.score:
                best = self._frontier[0]
        answer = _ask(self.model,
                      f"Problem: {problem}\n\nBest reasoning path:\n"
                      + "\n".join(best.path())
                      + "\n\nGive the final answer.", temperature=0.0)
        return answer, best.path()

    def _expand(self, problem: str, node: Thought, depth: int) -> list[Thought]:
        steps = "\n".join(node.path()[1:]) or "(none yet)"
        children: list[Thought] = []
        for _ in range(self.breadth):
            text = _ask(self.model,
                        f"Problem: {problem}\nSteps so far:\n{steps}\n\n"
                        "Propose the single next reasoning step.",
                        temperature=0.9)
            child = Thought(text=text, depth=depth, parent=node)
            child.score = self._score(problem, child)
            children.append(child)
        return children

    def _score(self, problem: str, node: Thought) -> float:
        if self.scorer:
            return self.scorer(problem, node.text)
        graded = _ask(self.model,
                      f"Problem: {problem}\nProposed step: {node.text}\n"
                      "Rate how promising this step is from 0 to 10. "
                      "Reply with only the number.", temperature=0.0)
        try:
            return float(graded.split()[0]) / 10
        except (ValueError, IndexError):
            return 0.5


def hypothesize(model: ModelProvider, observation: str,
                gather_evidence: Callable[[str], str] | None = None,
                n: int = 3) -> list[tuple[str, str]]:
    """Generate hypotheses for an observation and optionally gather evidence.

    Returns list of (hypothesis, evidence) pairs; evidence is "" when no
    gatherer is provided.
    """
    raw = _ask(model, f"Observation: {observation}\n\nGenerate {n} distinct, "
                      "testable hypotheses that could explain it. One per "
                      "line, no numbering.")
    hypotheses = [line.strip("-• ").strip()
                  for line in raw.splitlines() if line.strip()][:n]
    out: list[tuple[str, str]] = []
    for hypothesis in hypotheses:
        evidence = gather_evidence(hypothesis) if gather_evidence else ""
        out.append((hypothesis, evidence))
    return out
