"""Independent custody/adversarial tests for the offline workbench boundary.

Fixtures are newly authored local scalar records, not modified experiment data.
No original experiment code or source registry is executed.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl import source_registry as registry_api
from relativity_kernel_dsl import visilang_frontend as frontend
from relativity_kernel_dsl import visilang_workbench as workbench
from relativity_kernel_dsl import structured_runtime as runtime
from relativity_kernel_dsl._workbench_io import WorkbenchError, dumps, write_new


def raw(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf-8')


def sha(value):
    return hashlib.sha256(value).hexdigest()


def rejects(call):
    with pytest.raises((WorkbenchError, frontend.FrontendError, runtime.StructuredRuntimeError)) as caught:
        call()
    return caught.value


def fixture(tmp_path, *, count=1, value=7, eligible=True):
    records=[]
    sources=[]
    for source in range(1,count+1):
        payload=raw({'schema':'visilang.scalar-source.v1','source_id':f'fixture:{source}',
                     'revision':'r1','value':value})
        (tmp_path/f'{source}.json').write_bytes(payload)
        records.append(payload)
        sources.append({'source':source,'source_id':f'fixture:{source}','revision':'r1',
                        'path':f'{source}.json','sha256':sha(payload),'eligible':eligible})
    document={'schema':'visilang.registry.v1','registry_id':'fixture','revision':'r1',
              'context':{'schema':'visilang.tva-context.v1','id':'ctx','revision':'r1','destination':7,
                         'symbols':[{'declaration':frontend.Declaration('x').to_dict(),'sources':[1]}]},
              'sources':sources}
    source=frontend.SourceProgram(7,'ctx','r1',(frontend.SourceEdge(0,'x',True,1),)).to_json()
    return document, source, records


def load(document):
    data=raw(document)
    return registry_api.load_registry(data,expected_sha256=sha(data))


def evaluate(document,source,root):
    return workbench.evaluate_registered(source,registry=load(document),source_root=root)


def replay(bundle, document, *, source_root=None):
    data=dumps(bundle).encode('utf-8')
    return workbench.replay_bundle(data,expected_sha256=sha(data),
                                  expected_registry_sha256=sha(raw(document)),source_root=source_root)


def test_registry_pin_is_raw_byte_identity_and_never_learned_from_file(tmp_path):
    document,_,_=fixture(tmp_path)
    data=raw(document)
    rejects(lambda: registry_api.load_registry(data,expected_sha256='0'*64))
    pretty=json.dumps(document,indent=2).encode()
    assert pretty!=data
    rejects(lambda: registry_api.load_registry(pretty,expected_sha256=sha(data)))
    verified=registry_api.load_registry(pretty,expected_sha256=sha(pretty))
    assert registry_api.verify_sources(verified,tmp_path).bindings[0].value==7


def test_verified_scalar_comes_from_checked_bytes_and_registry_eligibility(tmp_path):
    document,_,records=fixture(tmp_path,value=-(2**63),eligible=False)
    verified=registry_api.verify_sources(load(document),tmp_path)
    binding=verified.bindings[0]
    assert type(binding) is runtime.SourceBinding
    assert (binding.source,binding.source_id,binding.revision,binding.value,binding.eligible)==(1,'fixture:1','r1',-(2**63),False)
    assert binding.sha256==sha(records[0])
    assert verified.snapshots[0].content.encode('utf-8')==records[0]


@pytest.mark.parametrize('field,value', [('source_id','other'),('revision','r2'),('value',True),
    ('value',1.0),('value',2**63),('value',-(2**63)-1),('eligible',True),('extra','x'),('schema','other')])
def test_matching_hash_does_not_bypass_record_schema_revision_or_integer_contract(tmp_path,field,value):
    document,_,records=fixture(tmp_path)
    record=json.loads(records[0]);record[field]=value
    payload=raw(record);(tmp_path/'1.json').write_bytes(payload)
    document['sources'][0]['sha256']=sha(payload)
    rejects(lambda: registry_api.verify_sources(load(document),tmp_path))


def test_source_drift_missing_file_and_non_utf8_are_not_repaired(tmp_path):
    document,_,_=fixture(tmp_path)
    selected=load(document)
    (tmp_path/'1.json').write_text('changed')
    rejects(lambda: registry_api.verify_sources(selected,tmp_path))
    (tmp_path/'1.json').unlink()
    rejects(lambda: registry_api.verify_sources(selected,tmp_path))
    payload=b'\xff';(tmp_path/'1.json').write_bytes(payload)
    document['sources'][0]['sha256']=sha(payload)
    rejects(lambda: registry_api.verify_sources(load(document),tmp_path))


@pytest.mark.parametrize('path', ['../1.json','/tmp/1.json','./1.json','a/../1.json','a//1.json',
    'a\\1.json','C:\\1.json','','a/','1.json\x00','a\n1.json'])
def test_registry_rejects_nonportable_or_traversing_paths(tmp_path,path):
    document,_,_=fixture(tmp_path)
    document['sources'][0]['path']=path
    rejects(lambda: load(document))


def test_symlink_leaf_and_directory_cannot_escape_source_root(tmp_path):
    document,_,records=fixture(tmp_path)
    outside=tmp_path/'outside';outside.mkdir()
    (outside/'record.json').write_bytes(records[0])
    root=tmp_path/'root';root.mkdir()
    (root/'1.json').symlink_to(outside/'record.json')
    rejects(lambda: registry_api.verify_sources(load(document),root))
    (root/'linked').symlink_to(outside,target_is_directory=True)
    document['sources'][0]['path']='linked/record.json'
    rejects(lambda: registry_api.verify_sources(load(document),root))


def test_directory_source_is_rejected_without_descending(tmp_path):
    document,_,_=fixture(tmp_path)
    (tmp_path/'1.json').unlink();(tmp_path/'1.json').mkdir()
    rejects(lambda: registry_api.verify_sources(load(document),tmp_path))


def test_fifo_source_fails_promptly_in_isolated_process(tmp_path):
    if not hasattr(os,'mkfifo'):
        pytest.skip('FIFO fixture requires POSIX')
    document,_,_=fixture(tmp_path)
    (tmp_path/'1.json').unlink();os.mkfifo(tmp_path/'1.json')
    registry_path=tmp_path/'registry.json';registry_path.write_bytes(raw(document))
    script='''
from pathlib import Path
import hashlib,sys
from relativity_kernel_dsl import source_registry as s
from relativity_kernel_dsl._workbench_io import WorkbenchError
p=Path(sys.argv[1]);data=p.read_bytes()
r=s.load_registry(data,expected_sha256=hashlib.sha256(data).hexdigest())
try:s.verify_sources(r,p.parent)
except WorkbenchError:sys.exit(0)
raise AssertionError('FIFO was admitted')
'''
    env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(Path(__file__).parents[1]/'src')}
    done=subprocess.run([sys.executable,'-B','-c',script,str(registry_path)],env=env,capture_output=True,text=True,timeout=3)
    assert done.returncode==0,done.stdout+done.stderr


def test_duplicate_registry_fields_ids_paths_and_unknown_context_sources_fail(tmp_path):
    document,_,_=fixture(tmp_path,count=2)
    data=raw(document)
    duplicate=b'{"schema":"visilang.registry.v1",'+data[1:]
    rejects(lambda: registry_api.load_registry(duplicate,expected_sha256=sha(duplicate)))
    for field in ('source','source_id','path'):
        altered=copy.deepcopy(document);altered['sources'][1][field]=altered['sources'][0][field]
        rejects(lambda: load(altered))
    altered=copy.deepcopy(document);altered['context']['symbols'][0]['sources']=[999]
    rejects(lambda: load(altered))


def test_compile_only_checks_selected_subset_but_explicit_verification_checks_all(tmp_path):
    document,source,_=fixture(tmp_path,count=2)
    (tmp_path/'2.json').unlink()
    selected=load(document)
    compiled=workbench.compile_registered(source,registry=selected,source_root=tmp_path)
    assert compiled['plan']['edges'][0]['value']==7
    rejects(lambda: registry_api.verify_sources(selected,tmp_path))
    verified=registry_api.verify_sources(selected,tmp_path,sources=(1,))
    assert tuple(x.source for x in verified.bindings)==(1,)
    rejects(lambda: registry_api.verify_sources(selected,tmp_path,sources=(1,1)))
    rejects(lambda: registry_api.verify_sources(selected,tmp_path,sources=(999,)))


def test_ambiguity_report_keeps_all_candidates_without_file_reads_or_evaluation(tmp_path,monkeypatch):
    document,source,_=fixture(tmp_path,count=2)
    document['context']['symbols'][0]['sources']=[2,1]
    def forbidden(*args,**kwargs):raise AssertionError('resolve crossed its stage boundary')
    monkeypatch.setattr(registry_api,'verify_sources',forbidden)
    monkeypatch.setattr(runtime,'evaluate',forbidden)
    report=workbench.resolve_source(source,registry=load(document))
    assert report['status']=='BLOCKED'
    assert 'AMBIGUOUS' in json.dumps(report)
    assert 'NOT_CHECKED' in json.dumps(report)
    rejects(lambda: workbench.compile_registered(source,registry=load(document),source_root=tmp_path))


def test_compile_never_aggregates_or_evaluates(tmp_path,monkeypatch):
    document,source,_=fixture(tmp_path,value=2**63-1)
    def forbidden(*args,**kwargs):raise AssertionError('compile evaluated a candidate')
    monkeypatch.setattr(runtime,'evaluate',forbidden)
    from relativity_kernel_dsl._experimental_v1 import tva_visilang
    monkeypatch.setattr(tva_visilang,'aggregate',forbidden)
    compiled=workbench.compile_registered(source,registry=load(document),source_root=tmp_path)
    expected=runtime.StructuredPlan(runtime.Program(7,(runtime.Edge(0,1,True,1,2**63-1),)))
    assert compiled['plan']==json.loads(expected.to_json())
    assert compiled['status']=='CANDIDATE'


def test_ineligible_and_unknown_edges_still_need_verified_source_content(tmp_path):
    document,_,_=fixture(tmp_path,eligible=False)
    source=frontend.SourceProgram(7,'ctx','r1',(frontend.SourceEdge(0,'x',False,0),)).to_json()
    compiled=workbench.compile_registered(source,registry=load(document),source_root=tmp_path)
    assert compiled['plan']['edges'][0]['eligible'] is False
    (tmp_path/'1.json').unlink()
    rejects(lambda: workbench.compile_registered(source,registry=load(document),source_root=tmp_path))


def test_qualifier_cannot_increase_registry_eligibility(tmp_path):
    document,source,_=fixture(tmp_path,eligible=False)
    rejects(lambda: workbench.compile_registered(source,registry=load(document),source_root=tmp_path))


def test_saved_replay_survives_source_removal_and_current_mode_fails(tmp_path):
    document,source,_=fixture(tmp_path,value=2**63-1)
    source=frontend.SourceProgram(7,'ctx','r1',(frontend.SourceEdge(0,'x',True,1),frontend.SourceEdge(1,'x',True,1))).to_json()
    bundle=evaluate(document,source,tmp_path)
    before=raw(bundle)
    replayed=replay(bundle,document,source_root=tmp_path)
    assert 'CURRENT_SOURCES_MATCH' in json.dumps(replayed)
    (tmp_path/'1.json').unlink()
    saved=replay(bundle,document)
    assert 'SAVED_SNAPSHOTS_VERIFIED' in json.dumps(saved)
    assert 'NOT_CHECKED' in json.dumps(saved)
    assert str(18446744073709551614) in json.dumps(saved)
    rejects(lambda: replay(bundle,document,source_root=tmp_path))
    assert raw(bundle)==before


def test_replay_requires_independent_bundle_and_registry_pins(tmp_path):
    document,source,_=fixture(tmp_path)
    bundle=evaluate(document,source,tmp_path);data=dumps(bundle).encode()
    rejects(lambda: workbench.replay_bundle(data,expected_sha256='0'*64,expected_registry_sha256=sha(raw(document))))
    rejects(lambda: workbench.replay_bundle(data,expected_sha256=sha(data),expected_registry_sha256='0'*64))


def test_bundle_is_deterministic_without_timestamps_or_operation_ids(tmp_path):
    document,source,_=fixture(tmp_path)
    first=evaluate(document,source,tmp_path)
    second=evaluate(document,source,tmp_path)
    assert dumps(first)==dumps(second)


def test_write_new_never_overwrites_or_follows_an_existing_output_symlink(tmp_path):
    existing=tmp_path/'existing';existing.write_bytes(b'original')
    rejects(lambda: write_new(existing,b'changed'))
    assert existing.read_bytes()==b'original'
    link=tmp_path/'link';link.symlink_to(existing)
    rejects(lambda: write_new(link,b'changed'))
    assert existing.read_bytes()==b'original'
    new=tmp_path/'new';write_new(new,b'complete')
    assert new.read_bytes()==b'complete'
    rejects(lambda: write_new(tmp_path/'missing'/'new',b'no-parent'))


def test_scalar_json_duplicate_keys_and_nonfinite_values_fail_after_hash_match(tmp_path):
    document,_,records=fixture(tmp_path)
    for payload in (b'{"value":99,'+records[0][1:],
                    records[0].replace(b'"value":7',b'"value":NaN'),
                    records[0].replace(b'"value":7',b'"value":'+b'9'*129)):
        (tmp_path/'1.json').write_bytes(payload)
        document['sources'][0]['sha256']=sha(payload)
        rejects(lambda: registry_api.verify_sources(load(document),tmp_path))


def test_per_record_and_total_byte_budgets_are_independent(tmp_path):
    document,source,records=fixture(tmp_path,count=65)
    oversized=records[0]+b' '*(65537-len(records[0]))
    (tmp_path/'1.json').write_bytes(oversized)
    document['sources'][0]['sha256']=sha(oversized)
    rejects(lambda: registry_api.verify_sources(load(document),tmp_path,sources=(1,)))
    for number,record in enumerate(records,1):
        bounded=record+b' '*(65536-len(record))
        (tmp_path/f'{number}.json').write_bytes(bounded)
        document['sources'][number-1]['sha256']=sha(bounded)
    selected=load(document)
    assert registry_api.verify_sources(selected,tmp_path,sources=(1,)).bindings[0].value==7
    assert workbench.compile_registered(source,registry=selected,source_root=tmp_path)['plan']['edges'][0]['value']==7
    rejects(lambda: registry_api.verify_sources(selected,tmp_path))


def test_compile_evaluate_and_replay_do_not_modify_source_root(tmp_path):
    document,source,_=fixture(tmp_path)
    before={p.name:p.read_bytes() for p in tmp_path.iterdir()}
    workbench.compile_registered(source,registry=load(document),source_root=tmp_path)
    bundle=evaluate(document,source,tmp_path)
    replay(bundle,document)
    replay(bundle,document,source_root=tmp_path)
    after={p.name:p.read_bytes() for p in tmp_path.iterdir()}
    assert after==before


@pytest.mark.parametrize('mutation', [
    'plan_value','plan_boolean_id','result_value','result_boolean_count','frontend_claim',
    'verification_path','verification_eligibility','snapshot_bytes','snapshot_id',
    'duplicate_snapshot','missing_snapshot','source_text','implementation_hash','extra_field',
])
def test_rehashed_bundle_tampering_is_not_promoted_to_authority(tmp_path,mutation):
    document,source,_=fixture(tmp_path)
    bundle=evaluate(document,source,tmp_path)
    changed=copy.deepcopy(bundle)
    if mutation=='plan_value':changed['compile_report']['plan']['edges'][0]['value']=8
    elif mutation=='plan_boolean_id':changed['compile_report']['plan']['edges'][0]['id']=False
    elif mutation=='result_value':
        changed['runtime_result']['total']=8;changed['runtime_result']['numerator']=8
    elif mutation=='result_boolean_count':changed['runtime_result']['count']=True
    elif mutation=='frontend_claim':changed['compile_report']['frontend_receipt']['execution']='PASS'
    elif mutation=='verification_path':changed['compile_report']['source_verification']['records'][0]['path']='../outside.json'
    elif mutation=='verification_eligibility':changed['compile_report']['source_verification']['records'][0]['eligible']=False
    elif mutation=='snapshot_bytes':changed['snapshots'][0]['content']=changed['snapshots'][0]['content'].replace('"value":7','"value":8')
    elif mutation=='snapshot_id':changed['snapshots'][0]['source']=2
    elif mutation=='duplicate_snapshot':changed['snapshots'].append(copy.deepcopy(changed['snapshots'][0]))
    elif mutation=='missing_snapshot':changed['snapshots'].clear()
    elif mutation=='source_text':changed['source_text']=' '+changed['source_text']
    elif mutation=='implementation_hash':changed['implementation']['structured_runtime.py']='0'*64
    elif mutation=='extra_field':changed['execute_tool']='arbitrary'
    # Deliberately recompute the outer digest: nested records must still be
    # independently verified, rather than assuming outer consistency is enough.
    rejects(lambda: replay(changed,document))


def test_saved_replay_never_reads_current_sources_implicitly(tmp_path,monkeypatch):
    document,source,_=fixture(tmp_path)
    bundle=evaluate(document,source,tmp_path)
    def forbidden(*args,**kwargs):raise AssertionError('saved replay read current filesystem')
    monkeypatch.setattr(registry_api,'read_under',forbidden)
    result=replay(bundle,document)
    assert result['mode']=='SAVED_SNAPSHOTS_VERIFIED'
    assert result['current_sources']=='NOT_CHECKED'
    assert result['result']['total']==7


def test_replay_cannot_replace_the_external_registry_pin_with_a_saved_one(tmp_path):
    document,source,_=fixture(tmp_path)
    bundle=evaluate(document,source,tmp_path)
    changed=copy.deepcopy(bundle)
    alternative=copy.deepcopy(document)
    alternative['registry_id']='attacker-selected'
    changed['registry_text']=raw(alternative).decode()
    changed['registry_sha256']=sha(raw(alternative))
    rejects(lambda: replay(changed,document))


def test_current_replay_failure_occurs_before_reference_evaluation(tmp_path,monkeypatch):
    document,source,_=fixture(tmp_path)
    bundle=evaluate(document,source,tmp_path)
    (tmp_path/'1.json').write_bytes(b'changed')
    def forbidden(*args,**kwargs):raise AssertionError('current-source failure evaluated anyway')
    monkeypatch.setattr(runtime,'evaluate',forbidden)
    rejects(lambda: replay(bundle,document,source_root=tmp_path))
