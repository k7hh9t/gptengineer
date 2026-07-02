"""Agentum CLI.

    agentum version
    agentum tools                          # list built-in tools
    agentum run "goal" [--mock] [--model NAME] [--max-iterations N]
    agentum serve [--host H] [--port P]    # REST/WS API (requires [server])
    agentum simulate "goal"                # local simulator on the mock model

Provider selection for ``run``: uses Anthropic if ANTHROPIC_API_KEY is set,
else OpenAI if OPENAI_API_KEY is set, else the mock model (with a notice).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from ..core.agent import AgentConfig, Budget
from ..models.base import ModelProvider
from ..models.mock import MockProvider
from ..platform import Platform
from ..tools.builtin import DEFAULT_TOOLS

VERSION = "0.1.0"


def _pick_model(args: argparse.Namespace) -> ModelProvider:
    if getattr(args, "mock", False):
        return MockProvider()
    if os.environ.get("ANTHROPIC_API_KEY"):
        from ..models.providers import AnthropicProvider
        return AnthropicProvider(model=args.model or "claude-sonnet-5")
    if os.environ.get("OPENAI_API_KEY"):
        from ..models.providers import OpenAIProvider
        return OpenAIProvider(model=args.model or "gpt-4o")
    print("note: no API key found (ANTHROPIC_API_KEY / OPENAI_API_KEY); "
          "using the mock model", file=sys.stderr)
    return MockProvider()


def _build_platform(model: ModelProvider) -> Platform:
    platform = Platform()
    platform.add_model(model)
    for t in DEFAULT_TOOLS:
        platform.add_tool(t)
    return platform


def cmd_run(args: argparse.Namespace) -> int:
    model = _pick_model(args)
    platform = _build_platform(model)
    config = AgentConfig(budget=Budget(max_iterations=args.max_iterations),
                         reflection=args.reflect)
    agent = platform.create_agent("cli", model=model, config=config,
                                  use_approvals=False)
    result = agent.run(args.goal)
    print(result.output)
    if args.verbose:
        print(json.dumps({
            "status": result.status.value, "iterations": result.iterations,
            "confidence": result.confidence,
            "tokens": result.usage.total_tokens,
            "cost_report": platform.costs.report(),
        }, indent=2), file=sys.stderr)
    return 0 if result.ok else 1


def cmd_simulate(args: argparse.Namespace) -> int:
    args.mock = True
    return cmd_run(args)


def cmd_tools(args: argparse.Namespace) -> int:
    for t in DEFAULT_TOOLS:
        danger = " [dangerous]" if t.dangerous else ""
        perms = f" (permissions: {', '.join(t.permissions)})" if t.permissions else ""
        print(f"{t.name}{danger}{perms}\n    {t.description.splitlines()[0]}")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print("serve requires the server extra: pip install agentum[server]",
              file=sys.stderr)
        return 2
    from ..server.api import create_app
    model = _pick_model(args)
    platform = _build_platform(model)
    platform.create_agent("assistant", use_approvals=False)
    platform.start()
    app = create_app(platform, require_auth=args.auth)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentum",
                                     description="Agentum agent platform CLI")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("version", help="print version")
    sub.add_parser("tools", help="list built-in tools")

    def add_run_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("goal", help="goal for the agent")
        p.add_argument("--model", default="", help="model name override")
        p.add_argument("--mock", action="store_true", help="use the mock model")
        p.add_argument("--max-iterations", type=int, default=15)
        p.add_argument("--reflect", action="store_true",
                       help="enable self-critique of final answers")
        p.add_argument("-v", "--verbose", action="store_true")

    run_parser = sub.add_parser("run", help="run an agent on a goal")
    add_run_args(run_parser)
    sim_parser = sub.add_parser("simulate",
                                help="run locally on the mock model")
    add_run_args(sim_parser)

    serve_parser = sub.add_parser("serve", help="start the REST/WS API server")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--auth", action="store_true",
                              help="require X-API-Key")
    serve_parser.add_argument("--model", default="")
    serve_parser.add_argument("--mock", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "version":
        print(VERSION)
        return 0
    if args.command == "tools":
        return cmd_tools(args)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "simulate":
        return cmd_simulate(args)
    if args.command == "serve":
        return cmd_serve(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
