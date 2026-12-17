"""Installed-package DSPy mock example; no credential or network required.

After installing the [dspy] extra, run this file from any working directory.
It proves interface behavior only, not retrieval quality or real model support.
"""
import os

# Pin DSPy's advisory metadata to its bundled snapshot for this offline demo.
# Library imports do not mutate process-wide environment or DSPy configuration.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "true"

from relativity_kernel_dsl.agent_preview import AgentProgram, EvidenceItem, SelectionRequest, run
from relativity_kernel_dsl.dspy_bridge import BridgeConfig, DSPySelector, MockSelectionEngine


def main():
    request = SelectionRequest(
        "Which endpoint serves reads?", ("endpoint",),
        (EvidenceItem("registry-1", "The read endpoint is /v1/read."),),
    )
    provider = DSPySelector(
        BridgeConfig("mock/evidence-selector", "deterministic-fixture-v1"),
        engine=MockSelectionEngine(("registry-1",)),
    )
    result = run(AgentProgram(), request, provider)
    print(result.to_json())
    if result.status != "selected":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
