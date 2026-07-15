"""Tests for auto_recipe.mcp_server — MCP protocol handling."""
import json
import subprocess
import sys


def _send_request(method: str, params: dict | None = None) -> dict:
    """Simulate sending a JSON-RPC message to the server and reading response."""
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": params or {},
    }
    proc = subprocess.run(
        [sys.executable, "-m", "auto_recipe.mcp_server"],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0, f"Server failed: {proc.stderr}"
    return json.loads(proc.stdout.strip())


def test_tools_list():
    """tools/list returns the expected tool definitions."""
    result = _send_request("tools/list")
    assert "result" in result, f"Unexpected response: {result}"
    tools = result["result"]["tools"]
    tool_names = {t["name"] for t in tools}
    assert "find_best_recipe" in tool_names, f"Missing find_best_recipe in {tool_names}"
    assert "scrape_recipe" in tool_names, f"Missing scrape_recipe in {tool_names}"
    assert "benchmark_config" in tool_names, f"Missing benchmark_config in {tool_names}"
    # Each tool has name, description, inputSchema
    for t in tools:
        assert "description" in t, f"Tool {t['name']} missing description"
        assert "inputSchema" in t, f"Tool {t['name']} missing inputSchema"


def test_unknown_tool_error():
    """Calling an unknown tool returns an error response."""
    result = _send_request("tools/call", {"name": "nonexistent", "arguments": {}})
    assert "error" in result, f"Expected error, got: {result}"
    assert result["error"]["code"] == -32601  # Method not found


def test_invalid_method_error():
    """Calling an unknown method returns an error."""
    result = _send_request("bogus_method", {})
    assert "error" in result, f"Expected error, got: {result}"
    assert result["error"]["code"] == -32601


def test_missing_jsonrpc_field():
    """Missing jsonrpc field returns Invalid Request error."""
    proc = subprocess.run(
        [sys.executable, "-m", "auto_recipe.mcp_server"],
        input=json.dumps({"id": 1, "method": "tools/list"}),
        capture_output=True,
        text=True,
        timeout=10,
    )
    result = json.loads(proc.stdout.strip())
    assert "error" in result, f"Expected error, got: {result}"
    assert result["error"]["code"] == -32600  # Invalid Request
