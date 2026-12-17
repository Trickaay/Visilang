"""Versioned, inert description of the existing bounded VisiLang profiles.

This module describes capabilities; it cannot load a replacement specification,
create source authority, resolve natural-language intent, or execute a program.
The model guidance and offline help are projections of the same immutable rules.
"""
from __future__ import annotations

from ._workbench_io import digest, dumps, require

CAPABILITY_SCHEMA = 'relativity.visilang-capabilities/v1'

# Tuples and scalar values only: each call to describe_capabilities owns its data.
# Facts describe existing contracts, not extra syntax or configurable permissions.
_RULES = (
    ('source_catalog', (('catalog_kind', 'HOST_SOURCE_DECLARATIONS'),
                        ('catalog_contains_program_edges', False)),
     'The source catalog describes host source declarations and their bindings. '
     'It is not a list of pre-existing program edges, edge IDs or edge polarities.'),
    ('program_edges', (('edge_ids_from_program', True), ('edge_order_preserved', True),
                       ('unique_edge_ids_required', True), ('repeated_sources_allowed', True)),
     'The requested program supplies edge IDs, order, source references, eligibility and '
     'polarity within host bounds. A uniquely resolved source may be used in multiple '
     'edges with distinct edge IDs; repeated-source multiplicity and edge order are preserved. '
     'Do not require the source catalog to contain each requested edge ID or repeated instance.'),
    ('lexical_identity', (('qualifiers_are_lexical', True), ('implicit_arithmetic', False),
                         ('unicode_normalization', False)),
     'Declaration subscripts and superscripts are lexical identity components. They do '
     'not imply powers, indexing, units, transpose, routing or execution. Copy the '
     'catalog safe spelling; no normalization or confusable substitution is performed.'),
    ('source_resolution', (('required_candidate_count', 1), ('automatic_ambiguity_choice', False)),
     'Every referenced source must be in the host-selected catalog and have exactly '
     'one host binding. Missing, unresolved or ambiguous sources cannot be invented '
     'or chosen by the proposal. Unknown polarity does not resolve an unknown source.'),
    ('eligibility', (('host_ceiling_enforced', True), ('explicit_ineligible_edge_allowed', True)),
     'An eligible edge cannot exceed its source eligibility ceiling. A request for an '
     'ineligible edge is permitted even when that ceiling is false; retain the edge '
     'when requested. Do not silently change requested eligibility or drop a required edge.'),
    ('polarity', (('aligned', 1), ('opposed', -1), ('unknown', 0),
                  ('unknown_contributes_to_total', False), ('unknown_contributes_to_count', False)),
     'For this TVA field, aligned is ⊕ (+1), opposed is ⊖ (-1), and explicitly unknown '
     'is ? (0). Unknown and ineligible edges contribute neither total nor count. '
     'Hidden scalar values and zero values do not alter requested polarity.'),
    ('exact_integer_result', (('input_scalar_bits', 64), ('input_scalar_signed', True),
                              ('accumulator', 'UNBOUNDED_INTEGER'),
                              ('normalization', 'EXACT_UNREDUCED_NUMERATOR_DENOMINATOR')),
     'Source scalars are signed64 integers. The exact-reference sum uses unbounded '
     'integer arithmetic; normalization is an unreduced numerator/denominator pair. '
     'A known eligible zero contribution counts: total zero with positive count is '
     'valid, while no known eligible contributions gives count zero and valid false.'),
    ('whole_request', (('silent_substitution_allowed', False), ('partial_program_allowed', False)),
     'A host-permitted candidate can still fail the task. Preserve all required edges '
     'and their order, identities, source references, eligibility and polarity. If the '
     'entire request cannot be satisfied, abstain rather than weaken it or return a subset.'),
    ('host_context', (('model_authored_context_is_authority', False),
                      ('model_authored_scalar_is_authority', False)),
     'Context identity, revision, destination, selected symbols, scalar records and '
     'eligibility ceilings come from the host. A proposal cannot replace that authority. '
     'File integrity establishes byte custody, not truth.'),
    ('bounds', (('request_specific_bounds_apply', True), ('empty_program_requires_host_permission', True)),
     'The host request may impose a smaller edge limit and may forbid an empty '
     'program. Satisfying general frontend limits does not override those request bounds.'),
    ('intent_and_execution', (('description_grants_authority', False), ('automatic_execution', False),
                             ('natural_language_intent_established', False),
                             ('explanation_truth_established', False)),
     'This capability description and its guidance are informational, not authority or '
     'execution permission. Parsing, source validation and a generated explanation do '
     'not establish natural-language intent or explanation truth. Structured intent '
     'requires a separate host confirmation; evaluation is a separate explicit operation.'),
    ('separate_profiles', (('implicit_integer_to_float_conversion', False),
                          ('native_gpu_execution_in_this_profile', False),
                          ('float64_transport_is_separate', True)),
     'The exact integer TVA profile is separate from float64 feature_vector transport and '
     'numerical/native GPU profiles. It does not implicitly convert arithmetic, '
     'authorize transport, expand .rfrk syntax or qualify native execution.'),
)
_PROFILES = (
    ('visilang.declaration.v1', 'LEXICAL_DECLARATION'),
    ('visilang.tva-context.v1', 'HOST_CONTEXT'),
    ('visilang.tva-source.v1', 'CANDIDATE_SOURCE_PROGRAM'),
    ('tva.message-int.v1', 'EXACT_INTEGER_RUNTIME_PROGRAM'),
)
_BOUNDS = (
    ('frontend', (('max_surface_bytes', 4096), ('max_component_bytes', 512),
                  ('max_json_bytes', 1048576), ('max_edges', 4096),
                  ('max_context_symbols', 1024), ('max_candidates_per_symbol', 8),
                  ('identifier_min', 0), ('identifier_max', 2147483647))),
    ('proposal_request', (('max_task_bytes', 8192), ('max_allowed_symbols', 64),
                          ('min_max_edges', 1), ('max_max_edges', 256),
                          ('default_max_edges', 16), ('default_allow_empty', False))),
    ('exact_runtime', (('input_scalar_min', -9223372036854775808),
                       ('input_scalar_max', 9223372036854775807),
                       ('max_edges', 1000000), ('max_json_bytes', 67108864))),
)


def describe_capabilities():
    """Return an owned JSON-compatible description; it is not host policy."""
    return {
        'schema': CAPABILITY_SCHEMA,
        'scope': 'EXISTING_BOUNDED_VISILANG_INTEGER_PROFILE',
        'execution': 'NOT_RUN',
        'profiles': [{'schema': schema, 'role': role} for schema, role in _PROFILES],
        'bounds': {profile: dict(values) for profile, values in _BOUNDS},
        'rules': [{'id': identifier, 'facts': dict(facts), 'statement': statement}
                  for identifier, facts, statement in _RULES],
    }


def capability_digest():
    """SHA-256 of the canonical description, for binding a versioned contract."""
    return digest(dumps(describe_capabilities()).encode('utf-8'))


def render_guidance():
    """Render model-facing instructions from the same structured description."""
    description = describe_capabilities()
    return ('VisiLang capability description (' + description['schema'] + '):\n'
            + '\n'.join(rule['statement'] for rule in description['rules']))


def render_help():
    """Render offline workbench help from the same rules and bounds."""
    description = describe_capabilities()
    lines = ['VisiLang capabilities: ' + description['schema'],
             'Profiles: ' + ', '.join(profile['schema'] for profile in description['profiles'])]
    lines.extend('[' + rule['id'] + '] ' + rule['statement'] for rule in description['rules'])
    lines.append('Profile bounds: ' + dumps(description['bounds']))
    return '\n'.join(lines)


def guide_request(request):
    """Append this description to an owned request, preserving host constraints.

    This is opt-in; earlier guidance transforms and existing trial inputs are
    never changed. Existing request size limits apply after the append.
    """
    from .visilang_proposal import ProposalRequest
    require(type(request) is ProposalRequest, 'INVALID_REQUEST', 'expected host ProposalRequest')
    owned = ProposalRequest.from_json(request.to_json())
    return ProposalRequest(owned.task + '\n\n' + render_guidance(), owned.allowed_symbols,
                           max_edges=owned.max_edges, allow_empty=owned.allow_empty)


__all__ = ('CAPABILITY_SCHEMA', 'describe_capabilities', 'capability_digest',
           'render_guidance', 'render_help', 'guide_request')
