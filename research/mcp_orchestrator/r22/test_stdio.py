"""Exercise the read-only facade through the real MCP SDK over stdio."""
import asyncio
import json
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def exam(receipt_path):
    receipt = json.loads(receipt_path.read_text())
    root = Path(__file__).resolve().parents[3]
    server = root / "research/mcp_orchestrator/server.py"
    params = StdioServerParameters(command=sys.executable, args=[str(server)], env={"PYTHONPATH": str(server.parent)})
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = {tool.name: tool for tool in (await session.list_tools()).tools}
            names = ("get_training_recovery_policy", "validate_training_recovery_receipt")
            assert all(tools[name].annotations.readOnlyHint is True for name in names)
            limits = await session.call_tool(names[0], {})
            assert not limits.isError and limits.structuredContent["max_resume_attempts"] == 1
            good = await session.call_tool(names[1], {"receipt": receipt})
            assert not good.isError and good.structuredContent["status"] == "PASS_CONTENT_ONLY"
            bad = await session.call_tool(names[1], {"receipt": {**receipt, "saved_step": 0}})
            assert not bad.isError and bad.structuredContent["status"] == "HOLD"
            assert all(x.structuredContent["execution_authority"] is False for x in (limits, good, bad))
    print("MCP_R22_STDIO_PASS tools=2 valid_receipt=PASS_CONTENT_ONLY tamper=HOLD authority=false")


if __name__ == "__main__":
    asyncio.run(exam(Path(sys.argv[1])))
