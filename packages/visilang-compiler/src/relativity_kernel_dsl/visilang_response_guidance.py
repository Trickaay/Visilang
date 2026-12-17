"""Inert envelope and polarity guidance for a separate diagnostic retest.

No result is repaired or evaluated. All validation and authority remain with the
unchanged proposal validator, frontend, registry and exact runtime.
"""
from .visilang_canonical_guidance import guide_request as canonical_request
from .visilang_proposal import ProposalRequest

GUIDANCE = (
    'VisiLang response completeness and polarity guidance: '
    'The proposal_json output must be one JSON object with exactly these four outer fields: '
    'schema, decision, source, explanation. Always include explanation as a JSON string for BOTH '
    'propose and abstain; never omit it, even if the decision seems obvious. '
    'Use schema="visilang.proposal.v1". For propose, source is the complete '
    'visilang.tva-source.v1 JSON document encoded as a JSON string, and explanation briefly '
    'describes the proposed choice. For abstain, source is an empty string and explanation '
    'is a nonempty reason. Do not add fields or claim execution. '
    'For each edge, translate the requested polarity exactly: aligned means "⊕"; '
    'opposed means "⊖"; explicitly unknown means "?". '
    'Do not use "?" as a default for an aligned or opposed request. Polarity is independent '
    'of eligibility and of the scalar value: a missing or hidden scalar value, or a zero value, '
    'does not change the requested polarity. Preserve requested edge IDs, order, symbols, '
    'eligibility, context and destination. Before returning the one response, check that '
    'all four outer fields are present and each edge polarity matches its task instruction. '
    'These checks are response guidance, not permission to change host authority or execute.'
)


def guide_request(request):
    """Copy the original request, retaining spelling guidance and adding this profile."""
    guided = canonical_request(request)
    return ProposalRequest(guided.task + '\n\n' + GUIDANCE, guided.allowed_symbols,
                           max_edges=guided.max_edges, allow_empty=guided.allow_empty)


__all__ = ('GUIDANCE', 'guide_request')
