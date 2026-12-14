"""Independent public-boundary review for typed pipeline templates v1."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pytest

from relativity_kernel_dsl import visilang_pipeline_template_v1 as T
from relativity_kernel_dsl import visilang_pipeline_template_cli as CLI
from relativity_kernel_dsl import visilang_pipeline_frontend_v1 as F
from relativity_kernel_dsl import visilang_pipeline_intent_v1 as I
from relativity_kernel_dsl import visilang_pipeline_run_v1 as R
from relativity_kernel_dsl import field_execution_v1 as E, operation_contract_v1 as C, pipeline_contract_v1 as P
from relativity_kernel_dsl.record_fields_v1 import (
    canonical_json_v1 as dump, parse_record_v1, make_record_v1, pack_records_v1, schema_sha256_v1,
)
from relativity_kernel_dsl.execution_graph_capabilities_v1 import (
    CapabilityCatalogV1, CapabilityCatalogEntryV1, HEADLESS_EXECUTABLE,
)
from relativity_kernel_dsl.sparse_fields_v1 import SparseSpecV1, SparseFieldV1


def sha(value):
    return hashlib.sha256(value).hexdigest()


def fixture(kind='i32', *, empty_rank=None):
    schema = parse_record_v1(f'record Review:\n    amount: {kind}\n    marker: vec2\n')
    initial, operand, final = (4.0, 2.0, 6.0) if kind == 'f32' else (4, 2, 6)
    if empty_rank:
        states = (E.prepare_sparse_v1(SparseFieldV1(
            SparseSpecV1(schema,(2,)*empty_rank,(2,)*empty_rank,1,'SOA'), ())),)*2
    else:
        states = tuple(E.prepare_records_v1(pack_records_v1(schema,
            (make_record_v1(schema, {'amount':value,'marker':(-0.0,2.0**-149)}),), 'SOA'))
            for value in (initial,final))
    catalog = CapabilityCatalogV1((CapabilityCatalogEntryV1(C.CAPABILITY_IDENTITY,
        HEADLESS_EXECUTABLE,None,sha(b'independent template fixture')),))
    bindings = F.make_bindings_v1('independent-host','r1',schemas=(('Review',schema),),
        snapshots=(('before',states[0]),('after',states[1])))
    source = {'schema':F.SOURCE_SCHEMA,'pipeline_id':'review/one','profile':'layout32-v1',
        'bindings':{'id':'independent-host','revision':'r1'},'record':'Review',
        'snapshots':['before','after'],'max_steps':7,'stages':[
            {'id':'add','operation':'CHECKED_ADD_CONSTANT_V1','member':'amount',
             'dtype':kind,'operand':operand,'max_steps':7}]}
    # Expected concrete contract derives from declared scalar states and old APIs,
    # before this fixture authors a template or invokes its instantiator.
    contract = C.draft_contract_v1(states[0],E.add_constant_v1(schema,'amount',operand),catalog,
        contract_id='review/one/add',max_steps=7)
    manual = P.draft_pipeline_v1((contract,),tuple(p.input_bytes for p in states),
        pipeline_id='review/one',max_steps=7,stage_max_steps=(7,),catalog=catalog)
    body = deepcopy(source)
    body['snapshots'] = [{'slot':'start'},{'slot':'end'}]
    body['stages'][0]['operand'] = {'parameter':'increment'}
    template = {'schema':T.TEMPLATE_SCHEMA,'template_id':'review/template','profile':'layout32-v1',
        'parameters':[{'name':'increment','dtype':kind}],'snapshot_slots':['start','end'],
        'field':{'schema_sha256':schema_sha256_v1(schema),
                 'mode':f'SPARSE{empty_rank}D' if empty_rank else 'RECORDS','layout':'SOA'},'source':body}
    arguments = {'schema':T.ARGUMENTS_SCHEMA,'template_id':'review/template',
        'values':{'increment':operand},'snapshots':{'start':'before','end':'after'}}
    hosts = dict(bindings=bindings,catalog=catalog,expected_bindings_sha256=sha(bindings.document),
                 expected_catalog_sha256=sha(C.catalog_bytes_v1(catalog)))
    return template,arguments,hosts,source,manual,states


def instantiate(template, arguments, hosts, **pins):
    t = template if type(template) is bytes else dump(template)
    a = arguments if type(arguments) is bytes else dump(arguments)
    opts = dict(expected_template_sha256=sha(t),expected_arguments_sha256=sha(a),**hosts)
    opts.update(pins)
    return T.instantiate_template_v1(t,a,**opts)


@pytest.fixture
def no_execution(monkeypatch):
    calls = []
    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError('template dispatched computation or manufactured intent')
    for module,names in ((E,('execute_prepared_v1','replay_execution_v1')),
        (C,('execute_contract_v1','replay_contract_v1')),(P,('execute_pipeline_v1','replay_pipeline_v1')),
        (R,('execute_run_request_v1','replay_run_v1','draft_run_request_v1')),(I,('draft_intent_v1',))):
        for name in names:
            monkeypatch.setattr(module,name,forbidden)
    yield calls
    assert not calls


@pytest.mark.parametrize('kind',['i32','u32','f32'])
def test_independent_manual_pipeline_and_raw_retention(kind,no_execution):
    t,a,h,s,manual,_=fixture(kind)
    raw_t=(json.dumps(t,indent=2)+'\n').encode();raw_a=(json.dumps(a,indent=3)+'\n').encode()
    result=instantiate(raw_t,raw_a,h)
    assert result.raw_template==raw_t and result.raw_arguments==raw_a
    assert result.source==F.render_source_v1(F.parse_source_v1(dump(s)))
    assert result.compiled.pipeline.document==manual.document
    assert instantiate(raw_t,raw_a,h)==result
    verified=T.verify_instantiation_v1(result.manifest,template=raw_t,arguments=raw_a,
        expected_template_sha256=sha(raw_t),expected_arguments_sha256=sha(raw_a),**h)
    assert verified==result
    manifest=json.loads(result.manifest)
    assert manifest['template_sha256']==sha(raw_t)
    assert manifest['canonical_template_sha256']==sha(dump(t))
    assert manifest['execution']=='NOT_RUN' and manifest['intent']=='NOT_CHECKED'
    assert manifest['source_authority']=='NOT_GRANTED' and manifest['formal_proof']=='NOT_PROVED'


@pytest.mark.parametrize('rank',[2,3])
def test_empty_sparse_rank_is_checked_from_specification(rank,no_execution):
    t,a,h,_,manual,_=fixture(empty_rank=rank)
    assert instantiate(t,a,h).compiled.pipeline.document==manual.document
    t['field']['mode']=f'SPARSE{5-rank}D'
    with pytest.raises(T.TemplateErrorV1,match='FIELD_MISMATCH'):
        instantiate(t,a,h)


@pytest.mark.parametrize('kind,value',[
    ('i32',True),('i32',2.0),('i32','2'),('i32',-2**31-1),('i32',2**31),
    ('u32',False),('u32',2.0),('u32',-1),('u32',2**32),
    ('f32',2),('f32',True),('f32','2.0'),('f32',None),('f32',{}),('f32',[]),('f32',1e300),
])
def test_exact_operand_kinds_and_widths(kind,value,no_execution):
    t,a,h,*_=fixture(kind);a['values']['increment']=value
    with pytest.raises(T.TemplateErrorV1): instantiate(t,a,h)


@pytest.mark.parametrize('kind,value',[('i32',-2**31),('i32',2**31-1),('u32',0),('u32',2**32-1),
    ('f32',-0.0),('f32',0.0),('f32',2**-149),('f32',3.4028234663852886e38)])
def test_exact_valid_operand_bounds(kind,value,no_execution):
    t,a,h,*_=fixture(kind);a['values']['increment']=value
    result=instantiate(t,a,h)
    encoded=json.loads(result.compiled.ast.document)['stages'][0]['operand']
    assert dump(encoded)==dump(value)


def test_signed_zero_and_same_f32_rounding_keep_distinct_ast(no_execution):
    t,a,h,*_=fixture('f32')
    outputs=[]
    for value in (-0.0,0.0,1.00000001,1.00000002):
        a['values']['increment']=value
        outputs.append(instantiate(t,a,h))
    assert outputs[0].compiled.ast.document!=outputs[1].compiled.ast.document
    assert outputs[2].compiled.ast.document!=outputs[3].compiled.ast.document
    assert outputs[2].compiled.pipeline.document==outputs[3].compiled.pipeline.document
    assert len({r.manifest for r in outputs})==4


MUTATIONS=[
 ('/schema',None),('/schema','visilang.pipeline-template.v2'),('/profile','float64'),
 ('/template_id',[]),('/template_id','../bad'),('/template_id','x'*97),
 ('/parameters',None),('/parameters',{}),('/parameters',[{'name':'increment','dtype':'f64'}]),
 ('/parameters',[{'name':[],'dtype':'i32'}]),('/parameters',[{'name':'increment','dtype':{}}]),
 ('/parameters',[{'name':'increment','dtype':'i32','approved':True}]),
 ('/parameters',[{'name':'increment','dtype':'i32'}]*2),
 ('/parameters',[{'name':'unused','dtype':'i32'},{'name':'increment','dtype':'i32'}]),
 ('/snapshot_slots',[]),('/snapshot_slots',{}),('/snapshot_slots',['start','start','end']),
 ('/snapshot_slots',['start','end','unused']),('/snapshot_slots',['start',[]]),
 ('/field',[]),('/field/schema_sha256',True),('/field/schema_sha256','0'*64),
 ('/field/mode','SPARSE2D'),('/field/layout','AOS'),('/field/layout',{}),
 ('/source/record',{'parameter':'increment'}),('/source/pipeline_id',{'parameter':'increment'}),
 ('/source/stages',[]),('/source/stages',[None]),
 ('/source/stages/0/id',{'parameter':'increment'}),('/source/stages/0/dtype','u32'),
 ('/source/stages/0/operation','MULTIPLY'),('/source/stages/0/member',{'parameter':'increment'}),
 ('/source/stages/0/operand',{'parameter':'missing'}),
 ('/source/stages/0/operand',{'parameter':'increment','approved':True}),
 ('/source/stages/0/max_steps',True),('/source/max_steps',-1),
 ('/source/snapshots',['before','after']),('/source/snapshots',[{'slot':'start'},{'slot':'bad'}]),
 ('/source/snapshots',[{'slot':'start','default':'before'},{'slot':'end'}]),
 ('/source/bindings/revision','stale'),('/source/bindings/id','missing'),
]


def change(doc,path,value):
    pieces=path.strip('/').split('/');node=doc
    for part in pieces[:-1]: node=node[int(part)] if type(node) is list else node[part]
    key=int(pieces[-1]) if type(node) is list else pieces[-1]
    node[key]=value


@pytest.mark.parametrize('path,value',MUTATIONS,ids=[p+'='+repr(v) for p,v in MUTATIONS])
def test_structural_and_host_mutations_raise_public_error(path,value,no_execution):
    t,a,h,*_=fixture();change(t,path,value)
    with pytest.raises(T.TemplateErrorV1) as caught: instantiate(t,a,h)
    assert caught.value.code and caught.value.path.startswith('/')


@pytest.mark.parametrize('mutation',['extra','missing','snapshot-missing','snapshot-extra','coercion','bad-ref','missing-ref','wrong-id','approval'])
def test_argument_inventory_and_reference_mutations(mutation,no_execution):
    t,a,h,*_=fixture()
    if mutation=='extra':a['values']['extra']=2
    elif mutation=='missing':del a['values']['increment']
    elif mutation=='snapshot-missing':del a['snapshots']['end']
    elif mutation=='snapshot-extra':a['snapshots']['extra']='after'
    elif mutation=='coercion':a['snapshots']['end']=False
    elif mutation=='bad-ref':a['snapshots']['end']='bad\nname'
    elif mutation=='missing-ref':a['snapshots']['end']='missing'
    elif mutation=='wrong-id':a['template_id']='other'
    elif mutation=='approval':a['approved']=True
    with pytest.raises(T.TemplateErrorV1):instantiate(t,a,h)


@pytest.mark.parametrize('field',['expected_template_sha256','expected_arguments_sha256','expected_bindings_sha256','expected_catalog_sha256'])
@pytest.mark.parametrize('pin',[None,'0'*64,True])
def test_independent_pins_required(field,pin,no_execution):
    t,a,h,*_=fixture()
    with pytest.raises(T.TemplateErrorV1):instantiate(t,a,h,**{field:pin})


@pytest.mark.parametrize('document',['template','arguments'])
def test_raw_spelling_change_requires_new_pin(document,no_execution):
    t,a,h,*_=fixture();t,a=dump(t),dump(a)
    pins=dict(expected_template_sha256=sha(t),expected_arguments_sha256=sha(a))
    if document=='template':t=b' '+t
    else:a=b' '+a
    with pytest.raises(T.TemplateErrorV1,match='PIN_MISMATCH'):instantiate(t,a,h,**pins)


@pytest.mark.parametrize('raw',[b'{',b'[]',b'{}',b'{"a":1,"a":2}',b'\xff',b'{"x":"\\ud800"}',b'{"x":NaN}',b'{"x":1e999}',b' '*131073,bytearray(b'{}'),None])
def test_malformed_json_has_public_diagnostic(raw,no_execution):
    with pytest.raises(T.TemplateErrorV1) as caught:T.parse_template_v1(raw)
    assert caught.value.code
    if raw==b'{': assert caught.value.diagnostic['line']==1


@pytest.mark.parametrize('key',['execution','confirmation','source_authority','pipeline_sha256','source_sha256','template_sha256','arguments_sha256','field','new_approval'])
def test_manifest_revalidation_rejects_every_tampered_claim(key,no_execution):
    t,a,h,*_=fixture();result=instantiate(t,a,h)
    doc=json.loads(result.manifest);doc[key]='forged'
    with pytest.raises(T.TemplateErrorV1):T.verify_instantiation_v1(dump(doc),template=dump(t),arguments=dump(a),
        expected_template_sha256=sha(dump(t)),expected_arguments_sha256=sha(dump(a)),**h)


def test_forged_template_object_is_reparsed(no_execution):
    t,a,*_=fixture()
    with pytest.raises(T.TemplateErrorV1):T.parse_arguments_v1(dump(a),T.PipelineTemplateV1(b' '+dump(t)))
    with pytest.raises(T.TemplateErrorV1):T.parse_arguments_v1(dump(a),object())


def test_changed_valid_argument_cannot_create_matching_intent_or_run():
    t,a,h,source,_,_=fixture()
    independent=I.draft_intent_v1(dump(source),**h)
    pin=I.intent_sha256_v1(independent)
    a['values']['increment']=3
    candidate=instantiate(t,a,h)
    report=I.check_intent_v1(candidate.source,intent=independent,expected_intent_sha256=pin,**h)
    assert json.loads(report.document)['status']=='MISMATCH'
    with pytest.raises(R.RunErrorV1):R.draft_run_request_v1(candidate.source,intent=independent,
        expected_intent_sha256=pin,request_id='must-reject',max_steps=7,**h)


def test_cli_exact_artifacts_and_no_overwrite(tmp_path,capsys,no_execution):
    t,a,h,*_=fixture();paths={}
    for name,data in {'template':dump(t),'arguments':dump(a),'bindings':h['bindings'].document,
                      'catalog':C.catalog_bytes_v1(h['catalog'])}.items():
        paths[name]=tmp_path/(name+'.json');paths[name].write_bytes(data)
    argv=['instantiate',str(paths['template']),'--output',str(tmp_path/'result')]
    for name,path in paths.items():
        if name!='template':argv += ['--'+name,str(path)]
        argv += ['--'+name+'-sha256',sha(path.read_bytes())]
    assert CLI.main(argv)==0
    summary=json.loads(capsys.readouterr().out)
    assert summary['execution']=='NOT_RUN'
    result=tmp_path/'result';manifest=json.loads((result/'manifest.json').read_bytes())
    assert set(manifest)=={p.name for p in result.iterdir()}-{'manifest.json'}
    assert all(sha((result/name).read_bytes())==digest for name,digest in manifest.items())
    before={p.name:p.read_bytes() for p in result.iterdir()}
    with pytest.raises(SystemExit) as caught:CLI.main(argv)
    assert caught.value.code==2
    assert {p.name:p.read_bytes() for p in result.iterdir()}==before


def test_cli_invalid_unicode_no_result_and_broken_symlink_preserved(tmp_path,capsys,no_execution):
    source=tmp_path/'template.json';source.write_bytes(b'{"x":"\\ud800"}')
    with pytest.raises(SystemExit) as caught:CLI.main(['inspect',str(source),'--output',str(tmp_path/'output')])
    assert caught.value.code==2 and not (tmp_path/'output').exists()
    assert json.loads(capsys.readouterr().err)['status']=='REJECTED'
    t,*_=fixture();source.write_bytes(dump(t));target=tmp_path/'missing'
    output=tmp_path/'link';output.symlink_to(target)
    with pytest.raises(SystemExit):CLI.main(['inspect',str(source),'--output',str(output)])
    assert output.is_symlink() and not target.exists()
