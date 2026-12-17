"""Local synthetic adapter demo; ephemeral key/state, no network or model."""
import json
import os
from pathlib import Path
import tempfile

from relativity_kernel_dsl.structured_runtime import Edge, Program, SourceBinding, StructuredPlan
from relativity_kernel_dsl.feature_vector_transport import RuntimeSender, RuntimeReceiver, policy_for


def main():
    plan = StructuredPlan(Program(7, (
        Edge(0, 1, True, 1, 9), Edge(1, 2, True, -1, 4), Edge(2, 3, True, 0, 99))))
    bindings = tuple(SourceBinding(source, f"synthetic-{source}", "fixture-v1", str(source) * 64, True, value)
                     for source, value in ((1, 9), (2, 4), (3, 99)))
    policy = policy_for(plan, feature_vector_id="example", revision=1, context="synthetic-local", bindings=bindings)
    with tempfile.TemporaryDirectory(prefix="relativity-feature_vector-") as folder:
        settings = dict(key=os.urandom(32), key_id="ephemeral", sender="A", recipient="B", context="synthetic-local")
        sender = RuntimeSender(Path(folder) / "sender.sqlite", create=True, **settings)
        receiver = RuntimeReceiver(Path(folder) / "receiver.sqlite", create=True, **settings)
        sealed = sender.seal(plan, policy=policy)
        recovered = receiver.open(sealed.token, policy=policy)
        assert (recovered.exact_result.total, recovered.exact_result.count) == (5, 2)
        print(json.dumps({"total": recovered.exact_result.total, "count": recovered.exact_result.count,
                          "valid": recovered.exact_result.valid, "receipt": json.loads(recovered.receipt.to_json())}, indent=2))


if __name__ == "__main__":
    main()
