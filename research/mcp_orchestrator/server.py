"""R1 MCP facade: stdio only, no network listener or mutation tools."""
from typing import Any
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
import research_policy as p
from r22 import recovery_contract as r22
mcp=FastMCP("JANUS Research Orchestrator R1")
readonly=ToolAnnotations(readOnlyHint=True,destructiveHint=False,idempotentHint=True,openWorldHint=False)
@mcp.tool(annotations=readonly)
def get_research_policy()->dict[str,Any]:
    """Inspect immutable R1 authority and spending constraints."""
    return p.get_policy()
@mcp.tool(annotations=readonly)
def get_resource_catalog()->dict[str,Any]:
    """Inspect KEY registered resource IDs; no calls, keys or quota claims."""
    return p.resource_catalog()
@mcp.tool(annotations=readonly)
def plan_research_batch(batch_id:str=p.BATCH,parallelism:int=2)->dict[str,Any]:
    """Compile the only allowlisted R1 research plan; does not dispatch."""
    return p.plan_batch(batch_id,parallelism)
@mcp.tool(annotations=readonly)
def validate_batch_receipts(receipts:list[dict[str,Any]],run_id:int,attempt:int,worker_commit:str)->dict[str,Any]:
    """Validate bounded receipt content; not proof of authentic execution or authority."""
    return p.validate_receipts(receipts,run_id,attempt,worker_commit)
@mcp.tool(annotations=readonly)
def get_training_recovery_policy() -> dict[str, Any]:
    """Inspect the fixed R2.2 CPU exam limits."""
    return r22.policy()

@mcp.tool(annotations=readonly)
def validate_training_recovery_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    """Validate receipt content without granting dispatch or admission."""
    return r22.validate_receipt(receipt)

if __name__ == "__main__":
    mcp.run(transport="stdio")
