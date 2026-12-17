import pytest
from relativity_kernel_dsl import visilang_frontend as v
from relativity_kernel_dsl.structured_runtime import SourceBinding, evaluate, StructuredPlan, Program, Edge


def test_declaration_to_exact_runtime_vertical_slice():
    parsed = v.parse_declaration('agent₂')
    assert parsed.declaration == v.Declaration('agent', '2')
    assert parsed.surface == 'agent₂'
    assert v.render_declaration(parsed.declaration) == 'agent_{2}'
    context = v.Context('fixture', 'r1', 7, (v.SymbolBinding(parsed.declaration, (1,)),))
    source = v.SourceProgram(7, 'fixture', 'r1', (v.SourceEdge(0, 'agent₂', True, 1),v.SourceEdge(1, 'agent_{2}', True, 1)))
    value = 2**63 - 1
    bindings = (SourceBinding(1, 'fixture:scalar', 'r1', 'a'*64, True, value),)
    compiled = v.compile_source(source.to_json(), context=context, bindings=bindings)
    expected = StructuredPlan(Program(7, (Edge(0,1,True,1,value),Edge(1,1,True,1,value))))
    assert compiled.plan.to_json() == expected.to_json()
    result = evaluate(compiled.plan, backend='exact-reference', bindings=compiled.bindings)
    assert (result.total,result.count,result.denominator) == (2*value,2,2)

from dataclasses import replace
import hashlib
import json
import random


@pytest.mark.parametrize('base,suffix,modifier,surface', [
    ('8','par','yes','8ₚₐᵣʸᵉˢ'),
    ('agent','on','yes','agentₒₙʸᵉˢ'),
    ('matrix','5','tile','matrix₅ᵗⁱˡᵉ'),
    ('node','ctx','crit','node_{ctx}^{crit}'),
    ('swarm','parallel','opt','swarmₚₐᵣₐₗₗₑₗᵒᵖᵗ'),
    ('memory','knowledge','verified','memory_{knowledge}^{verified}'),
])
def test_all_six_supplied_roundtrip_cases(base,suffix,modifier,surface):
    expected=v.Declaration(base,suffix,modifier)
    assert v.parse_declaration(surface).declaration==expected
    assert v.parse_declaration(v.render_declaration(expected)).declaration==expected


# The 13 supplied Experiment 22 design cases are lexical/context collision
# controls here, never a claimed arithmetic or natural-language benchmark.
@pytest.mark.parametrize('surface,expected', [
    ('2³',v.Declaration('2',None,'3')), ('x₂',v.Declaration('x','2')),
    ('Aᵀ',None), ('agent₂',v.Declaration('agent','2')),
    ('agentₒₙʸᵉˢ',v.Declaration('agent','on','yes')),
    ('memory_{ctx}^{verified}',v.Declaration('memory','ctx','verified')),
    ('H₂O',None), ('CO₂',v.Declaration('CO','2')),
    ('word²',v.Declaration('word',None,'2')),
    ('8ₚₐᵣʸᵉˢ',v.Declaration('8','par','yes')),
    ('8',v.Declaration('8')), ('eight',v.Declaration('eight')), ('VIII',v.Declaration('VIII')),
])
def test_experiment22_cases_have_no_implicit_semantics(surface,expected):
    if expected is None:
        with pytest.raises(v.FrontendError):v.parse_declaration(surface)
    else:
        assert v.parse_declaration(surface).declaration==expected
        result=v.resolve(expected,context=v.Context('unassigned','r1',0,()))
        assert result.status=='UNRESOLVED' and result.candidates==()


def compile_one(surface='x', value=7, *, eligible=True, polarity=1):
    decl=v.parse_declaration(surface).declaration
    ctx=v.Context('fixture','r1',7,(v.SymbolBinding(decl,(1,)),))
    bindings=(SourceBinding(1,'fixture:scalar','r1','a'*64,True,value),)
    source=v.SourceProgram(7,'fixture','r1',(v.SourceEdge(0,surface,eligible,polarity),)).to_json()
    return v.compile_source(source,context=ctx,bindings=bindings)


def test_source_spelling_ast_and_runtime_identities_are_separate():
    one=compile_one('agent₂')
    two=compile_one('agent_{2}')
    assert one.source!=two.source
    assert one.receipt.source_sha256!=two.receipt.source_sha256
    assert one.receipt.ast_sha256==two.receipt.ast_sha256
    assert one.receipt.context_sha256==two.receipt.context_sha256
    assert one.receipt.bindings_sha256==two.receipt.bindings_sha256
    assert one.receipt.program_sha256==two.receipt.program_sha256
    assert one.receipt.source_sha256==hashlib.sha256(one.source.encode()).hexdigest()
    assert one.receipt.program_sha256==hashlib.sha256(one.plan.to_json().encode()).hexdigest()
    result=evaluate(one.plan,backend='exact-reference',bindings=one.bindings)
    assert one.receipt.bindings_sha256==result.receipt.bindings_sha256
    receipt=json.loads(one.receipt.to_json())
    assert (receipt['status'],receipt['execution'],receipt['proof_check_status'])==('CANDIDATE','NOT_RUN','NOT_RUN')
    assert receipt['provenance_claim']=='CALLER_SUPPLIED_NOT_ATTESTED'


@pytest.mark.parametrize('field,value', [('status','VERIFIED'),('execution','PASS'),
    ('proof_check_status','PASS'),('frontend_profile','visilang.tva-message.v1'),
    ('program_sha256','not-a-hash'),('source_sha256',True)])
def test_receipt_cannot_advertise_execution_or_proof(field,value):
    receipt=compile_one().receipt
    with pytest.raises(v.FrontendError):replace(receipt,**{field:value})
    object.__setattr__(receipt,field,value)
    with pytest.raises(v.FrontendError):receipt.to_json()


@pytest.mark.parametrize('value,eligible,polarity,expected', [
    (-(2**63),True,-1,(2**63,1,True)),
    (0,True,1,(0,1,True)), (7,True,0,(0,0,False)),
    (7,False,1,(0,0,False)),
])
def test_runtime_boundaries_remain_exact(value,eligible,polarity,expected):
    compiled=compile_one(value=value,eligible=eligible,polarity=polarity)
    result=evaluate(compiled.plan,backend='exact-reference',bindings=compiled.bindings)
    assert (result.total,result.count,result.valid)==expected
    assert result.denominator==max(expected[1],1)


def test_context_is_detached_and_order_is_not_a_rank():
    original=v.Declaration('x')
    symbol=v.SymbolBinding(original,(2,1))
    ctx=v.Context('c','r',7,(symbol,))
    object.__setattr__(original,'base','y')
    object.__setattr__(symbol.declaration,'base','z')
    object.__setattr__(symbol,'sources',(3,))
    resolution=v.resolve(v.Declaration('x'),context=ctx)
    assert resolution.status=='AMBIGUOUS' and resolution.candidates==(1,2)


@pytest.mark.parametrize('data', [b'\xff', '\ud800', True, 42, [], {}, b''])
def test_invalid_input_types_and_encoding(data):
    with pytest.raises(v.FrontendError):v.parse_declaration(data)
    with pytest.raises(v.FrontendError):v.SourceProgram.from_json(data)


def test_declaration_json_strict_schema_and_limits():
    for text in ('{"schema":"visilang.declaration.v1","base":"x","base":"y","suffix":null,"modifier":null}',
                 '{"schema":"visilang.declaration.v1","base":"x","suffix":null,"modifier":null,"execute":true}',
                 '{"schema":"visilang.declaration.v1","base":NaN,"suffix":null,"modifier":null}',
                 '{"schema":"visilang.declaration.v1","base":1e0,"suffix":null,"modifier":null}'):
        with pytest.raises(v.FrontendError):v.Declaration.from_json(text)
    for source in ('x'*513,'"'+'é'*257+'"','x_{'+'a'*513+'}'):
        with pytest.raises(v.FrontendError):v.parse_declaration(source)
    good=v.Declaration('é'*256)
    assert v.parse_declaration(v.render_declaration(good)).declaration==good


def test_program_and_context_capacity_boundaries():
    edges=tuple(v.SourceEdge(i,'x',True,1) for i in range(v.MAX_EDGES))
    program=v.SourceProgram(7,'c','r',edges)
    assert len(v.SourceProgram.from_json(program.to_json()).edges)==v.MAX_EDGES
    with pytest.raises(v.FrontendError):replace(program,edges=edges+(v.SourceEdge(v.MAX_EDGES,'x',True,1),))
    with pytest.raises(v.FrontendError):replace(program,edges=(edges[0],edges[0]))
    symbols=tuple(v.SymbolBinding(v.Declaration(str(i)),(i,)) for i in range(v.MAX_SYMBOLS))
    ctx=v.Context('c','r',7,symbols)
    assert v.resolve(v.Declaration('0'),context=ctx).candidates==(0,)
    with pytest.raises(v.FrontendError):replace(ctx,symbols=symbols+(v.SymbolBinding(v.Declaration('last'),()),))


def test_seeded_lowering_matches_independent_integer_oracle():
    rng=random.Random(4183)
    for _ in range(100):
        values={i:rng.choice((-(2**63),2**63-1,0,rng.randint(-1000,1000))) for i in range(1,5)}
        source_edges=[];expected=[]
        for edge_id in range(rng.randrange(1,25)):
            source=rng.choice(tuple(values));eligibility=rng.choice((False,True));polarity=rng.choice((-1,0,1))
            source_edges.append(v.SourceEdge(edge_id,'s'+str(source),eligibility,polarity))
            expected.append((source,eligibility,polarity))
        used=sorted({source for source,_,_ in expected})
        ctx=v.Context('c','r',7,tuple(v.SymbolBinding(v.Declaration('s'+str(i)),(i,)) for i in used))
        bindings=tuple(SourceBinding(i,str(i),'r','a'*64,True,values[i]) for i in used)
        text=v.SourceProgram(7,'c','r',tuple(source_edges)).to_json()
        compiled=v.compile_source(text,context=ctx,bindings=bindings)
        result=evaluate(compiled.plan,backend='exact-reference',bindings=compiled.bindings)
        assert result.total==sum(values[i]*p for i,e,p in expected if e and p!=0)
        assert result.count==sum(1 for i,e,p in expected if e and p!=0)
        assert StructuredPlan.from_tokens(compiled.plan.to_tokens())==compiled.plan


def test_frontend_candidate_enters_unchanged_float64_transport(tmp_path):
    pytest.importorskip('cryptography')
    import os
    from relativity_kernel_dsl.feature_vector_transport import RuntimeSender, RuntimeReceiver, policy_for
    from relativity_kernel_dsl._experimental_v1.feature_vector_features import make_payload
    ctx=v.Context('c','r',7,(v.SymbolBinding(v.Declaration('x','1'),(1,)),))
    bindings=(SourceBinding(1,'fixture:scalar','r','a'*64,True,1000000),)
    source=v.SourceProgram(7,'c','r',tuple(v.SourceEdge(i,'x₁',True,1) for i in range(256)))
    compiled=v.compile_source(source.to_json(),context=ctx,bindings=bindings)
    policy=policy_for(compiled.plan,feature_vector_id='fixture',revision=1,context='transport-c',bindings=compiled.bindings)
    settings=dict(key=os.urandom(32),key_id='ephemeral',sender='A',recipient='B',context='transport-c',create=True)
    sender=RuntimeSender(tmp_path/'sender.sqlite',**settings)
    receiver=RuntimeReceiver(tmp_path/'receiver.sqlite',**settings)
    recovered=receiver.open(sender.seal(compiled.plan,policy=policy).token,policy=policy)
    assert (recovered.exact_result.total,recovered.exact_result.count)==(256000000,256)
    assert recovered.features==make_payload(recovered.feature_vector)['features']
    assert recovered.feature_vector['program']==json.loads(compiled.plan.to_json())
