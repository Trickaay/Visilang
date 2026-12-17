from relativity_kernel_dsl.visilang_canonical_guidance import guide_request, GUIDANCE
from relativity_kernel_dsl.visilang_proposal import ProposalRequest
from relativity_kernel_dsl.visilang_frontend import Declaration


def test_guidance_preserves_host_request_and_uses_exact_catalog_spellings():
    request = ProposalRequest('Include the chosen symbol.', (Declaration('sensor', '2'),), max_edges=2)
    original = request.to_json()
    guided = guide_request(request)
    assert request.to_json() == original
    assert guided.task == request.task + '\n\n' + GUIDANCE
    assert guided.allowed_symbols == request.allowed_symbols
    assert guided.max_edges == request.max_edges and guided.allow_empty == request.allow_empty
    assert 'sensor_{2}' in GUIDANCE and 'sensor_2' in GUIDANCE
