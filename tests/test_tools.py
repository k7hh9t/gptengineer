"""Tool system tests: schema inference, registry, executor safety."""
import pytest

from agentum import tool
from agentum.core.types import ToolCall
from agentum.core.errors import ToolNotFoundError
from agentum.tools.builtin import calculator, json_query
from agentum.tools.registry import ToolExecutor, ToolRegistry


@tool()
def greet(name: str, excited: bool = False) -> str:
    """Greet a person."""
    return f"Hello {name}" + ("!" if excited else ".")


@tool(permissions=["net"])
def fetch(url: str) -> str:
    """Pretend to fetch a URL."""
    return f"contents of {url}"


@tool(dangerous=True)
def delete_everything(confirm: str) -> str:
    """Dangerous operation."""
    return "deleted"


def test_schema_inference():
    schema = greet.parameters
    assert schema["properties"]["name"] == {"type": "string"}
    assert schema["properties"]["excited"]["type"] == "boolean"
    assert schema["required"] == ["name"]
    assert greet.description == "Greet a person."


def test_registry_versioning_and_search():
    registry = ToolRegistry([greet])
    v2 = tool(name="greet", version="2.0.0")(lambda name: f"Hi {name}")
    registry.register(v2)
    assert registry.get("greet").version == "2.0.0"
    assert registry.get("greet", version="1.0.0").version == "1.0.0"
    assert registry.search("greet")
    with pytest.raises(ToolNotFoundError):
        registry.get("nope")


def test_executor_validates_arguments():
    executor = ToolExecutor(ToolRegistry([greet]))
    missing = executor.execute(ToolCall(name="greet", arguments={}))
    assert not missing.ok and "missing required" in missing.error
    wrong = executor.execute(ToolCall(name="greet",
                                      arguments={"name": 42}))
    assert not wrong.ok and "expected string" in wrong.error


def test_executor_permission_enforcement():
    executor = ToolExecutor(ToolRegistry([fetch]),
                            granted_permissions=set())
    result = executor.execute(ToolCall(name="fetch",
                                       arguments={"url": "https://x.test"}))
    assert not result.ok and "permissions" in result.error
    allowed = ToolExecutor(ToolRegistry([fetch]),
                           granted_permissions={"net"})
    assert allowed.execute(ToolCall(name="fetch",
                                    arguments={"url": "https://x.test"})).ok


def test_executor_approval_hook_blocks():
    executor = ToolExecutor(ToolRegistry([delete_everything]),
                            approval_hook=lambda t, a: False)
    result = executor.execute(ToolCall(name="delete_everything",
                                       arguments={"confirm": "yes"}))
    assert not result.ok and "not approved" in result.error


def test_dry_run_mode():
    executor = ToolExecutor(ToolRegistry([greet]), dry_run=True)
    result = executor.execute(ToolCall(name="greet", arguments={"name": "Bo"}))
    assert result.ok and "[dry-run]" in result.output


def test_parallel_execution():
    executor = ToolExecutor(ToolRegistry([greet]))
    calls = [ToolCall(name="greet", arguments={"name": f"p{i}"})
             for i in range(4)]
    results = executor.execute_many(calls)
    assert [r.ok for r in results] == [True] * 4
    # Results keep call order and identity.
    assert [r.call_id for r in results] == [c.id for c in calls]


def test_builtin_calculator_and_json_query():
    executor = ToolExecutor(ToolRegistry([calculator, json_query]))
    calc = executor.execute(ToolCall(name="calculator",
                                     arguments={"expression": "2 * (3 + 4)"}))
    assert calc.output == 14
    evil = executor.execute(ToolCall(
        name="calculator", arguments={"expression": "__import__('os')"}))
    assert not evil.ok
    extracted = executor.execute(ToolCall(
        name="json_query",
        arguments={"data": '{"a": {"b": [10, 20]}}', "path": "a.b.1"}))
    assert extracted.output == "20"
