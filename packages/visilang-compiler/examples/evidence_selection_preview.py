"""No network/model needed; run after installing the wheel."""
from relativity_kernel_dsl.agent_preview import (
    AgentProgram, EvidenceItem, MockProvider, Selection, SelectionRequest, run,
)

request = SelectionRequest(
    question="Who owns the service, and where is its endpoint?",
    obligations=("owner", "endpoint"),
    candidates=(EvidenceItem("owner-1", "The service owner is Ada."),
                EvidenceItem("endpoint-1", "The service endpoint is /v1/items.")),
)
program = AgentProgram.from_json(AgentProgram().to_json())
result = run(program, request, MockProvider(Selection(("owner-1", "endpoint-1"), ())))
assert result.status == "selected"
print(result.to_json())
# A real reader receives result.evidence, resolved from the original records.
# This mock demonstrates the contract; it does not evaluate retrieval quality.
