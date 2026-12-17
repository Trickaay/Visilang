from relativity_kernel_dsl.visilang_response_guidance import GUIDANCE, guide_request
from relativity_kernel_dsl.visilang_canonical_guidance import guide_request as canonical_request
from relativity_kernel_dsl.visilang_proposal import ProposalRequest
from relativity_kernel_dsl.visilang_frontend import Declaration


def test_response_guidance_is_additive_and_owned():
    original = ProposalRequest('Include the selected symbol aligned.', (Declaration('item', '3'),), max_edges=1)
    before = original.to_json()
    guided = guide_request(original)
    assert original.to_json() == before
    assert guided.task == canonical_request(original).task + '\n\n' + GUIDANCE
    assert guided.allowed_symbols == original.allowed_symbols
    assert guided.max_edges == 1 and guided.allow_empty is False
    assert 'explanation' in GUIDANCE and all(glyph in GUIDANCE for glyph in ('⊕', '⊖', '?'))
