"""Inert spelling guidance for a separate diagnostic proposal trial.

No parser repair, source resolution, model call or runtime evaluation occurs.
The host declaration is copied and the existing request bounds still apply.
"""
from .visilang_proposal import ProposalRequest
from ._workbench_io import require

GUIDANCE = (
    'VisiLang source spelling guidance (serialization only): '
    'For every edge source, copy exactly the safe string from that symbol\'s catalog_json entry. '
    'Preserve all braces, underscores and superscript notation in that safe string. '
    'Do not flatten a subscript into an underscore followed by a bare digit. '
    'For example, if a catalog entry has safe="sensor_{2}", copy source="sensor_{2}"; '
    'source="sensor_2" is invalid. This is a syntax example, not a symbol to add to the task. '
    'Use only the actual selected catalog entries. '
    'Spelling guidance does not change the requested symbols, edge IDs or order, eligibility, '
    'polarity, context or destination. If you cannot copy a permitted catalog spelling, abstain.'
)


def guide_request(request):
    """Return an owned request with fixed guidance; never modify the original."""
    require(type(request) is ProposalRequest, 'INVALID_REQUEST', 'expected host ProposalRequest')
    owned = ProposalRequest.from_json(request.to_json())
    return ProposalRequest(owned.task + '\n\n' + GUIDANCE, owned.allowed_symbols,
                           max_edges=owned.max_edges, allow_empty=owned.allow_empty)


__all__ = ('GUIDANCE', 'guide_request')
