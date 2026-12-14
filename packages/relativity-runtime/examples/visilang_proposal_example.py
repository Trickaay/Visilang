"""One deterministic DSPy proposal, checked against a host-pinned registry."""
from pathlib import Path
import tempfile

from relativity_kernel_dsl import visilang_frontend as frontend
from relativity_kernel_dsl import source_registry
from relativity_kernel_dsl.visilang_proposal import ProposalRequest
from relativity_kernel_dsl.dspy_visilang_proposal import FixtureProposalEngine, propose
from relativity_kernel_dsl._workbench_io import digest, dumps, write_new


def main():
    with tempfile.TemporaryDirectory(prefix='visilang-proposal-example-') as folder:
        root = Path(folder)
        scalar = dumps({'schema': 'visilang.scalar-source.v1', 'source_id': 'fixture:memory',
                        'revision': 'r1', 'value': 2**63 - 1}).encode('utf-8')
        write_new(root / 'memory.json', scalar)
        declaration = frontend.Declaration('agent', '2')
        document = {'schema': 'visilang.registry.v1', 'registry_id': 'demo', 'revision': 'r1',
                    'context': {'schema': 'visilang.tva-context.v1', 'id': 'demo', 'revision': 'r1',
                                'destination': 7, 'symbols': [{'declaration': declaration.to_dict(), 'sources': [1]}]},
                    'sources': [{'source': 1, 'source_id': 'fixture:memory', 'revision': 'r1',
                                 'path': 'memory.json', 'sha256': digest(scalar), 'eligible': True}]}
        raw_registry = dumps(document).encode('utf-8')
        registry = source_registry.load_registry(raw_registry, expected_sha256=digest(raw_registry))
        request = ProposalRequest('Include agent₂ twice with aligned polarity.', (declaration,), max_edges=2)
        scripted = frontend.SourceProgram(7, 'demo', 'r1', (
            frontend.SourceEdge(0, 'agent₂', True, 1), frontend.SourceEdge(1, 'agent_{2}', True, 1))).to_json()
        envelope = dumps({'schema': 'visilang.proposal.v1', 'decision': 'propose', 'source': scripted,
                          'explanation': 'Scripted fixture; no language-model inference.'})
        result = propose(request, registry=registry, source_root=root,
                         engine=FixtureProposalEngine(envelope, fixture_id='example-v1'))
        assert result['status'] == 'CANDIDATE_VALIDATED', result
        assert result['execution'] == 'NOT_RUN' and result['intent'] == 'NOT_ESTABLISHED'
        assert len(result['trace']['attempts']) == 1
        print(dumps(result))


if __name__ == '__main__':
    main()
