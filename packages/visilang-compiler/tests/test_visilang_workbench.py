from relativity_kernel_dsl import source_registry, visilang_workbench


def test_public_workbench_seams_exist():
    assert callable(source_registry.load_registry)
    assert callable(source_registry.verify_sources)
    assert callable(visilang_workbench.compile_registered)
    assert callable(visilang_workbench.replay_bundle)

import hashlib
import json
import os
from pathlib import Path

import pytest

from relativity_kernel_dsl import visilang_frontend as frontend
from relativity_kernel_dsl import structured_runtime as runtime
from relativity_kernel_dsl import _workbench_io as io


def fixture(root, value=2**63-1, eligible=True):
    scalar=io.dumps({'schema':'visilang.scalar-source.v1','source_id':'scalar','revision':'r1','value':value}).encode()
    (root/'scalar.json').write_bytes(scalar)
    registry={'schema':'visilang.registry.v1','registry_id':'demo','revision':'r1',
        'context':{'schema':'visilang.tva-context.v1','id':'c','revision':'r1','destination':7,
                   'symbols':[{'declaration':frontend.Declaration('x','1').to_dict(),'sources':[1]}]},
        'sources':[{'source':1,'source_id':'scalar','revision':'r1','path':'scalar.json','sha256':io.digest(scalar),'eligible':eligible}]}
    raw=io.dumps(registry)
    selected=source_registry.load_registry(raw,expected_sha256=io.digest(raw.encode()))
    program=frontend.SourceProgram(7,'c','r1',(frontend.SourceEdge(0,'x₁',True,1),frontend.SourceEdge(1,'x_{1}',True,1))).to_json()
    return selected, program, scalar


def replay(bundle, registry, root=None):
    raw=io.dumps(bundle).encode()
    return visilang_workbench.replay_bundle(raw,expected_sha256=io.digest(raw),expected_registry_sha256=registry.sha256,source_root=root)


def test_complete_workflow_exact_result_and_raw_source_retention(tmp_path):
    registry,source,scalar=fixture(tmp_path)
    pretty=json.dumps(json.loads(source),ensure_ascii=True,indent=2)+'\n'
    inspection=visilang_workbench.inspect_source(pretty)
    assert inspection['status']=='PARSED' and inspection['execution']=='NOT_RUN'
    assert inspection['declarations'][0]['declaration']==inspection['declarations'][1]['declaration']
    resolved=visilang_workbench.resolve_source(pretty,registry=registry)
    assert resolved['status']=='READY' and resolved['source_verification']=='NOT_CHECKED'
    candidate=visilang_workbench.compile_registered(pretty,registry=registry,source_root=tmp_path)
    assert candidate['source']==pretty and candidate['execution']=='NOT_RUN'
    bundle=visilang_workbench.evaluate_registered(pretty,registry=registry,source_root=tmp_path)
    assert bundle['source_text']==pretty and bundle['registry_text']==registry.raw
    assert bundle['snapshots'][0]['content'].encode()==scalar
    assert bundle['compile_report']==candidate
    assert (bundle['runtime_result']['total'],bundle['runtime_result']['count'])==(18446744073709551614,2)
    frozen=replay(bundle,registry)
    current=replay(bundle,registry,tmp_path)
    assert frozen['result']==current['result']==bundle['runtime_result']
    assert frozen['current_sources']=='NOT_CHECKED' and current['current_sources']=='VERIFIED'


@pytest.mark.parametrize('value,polarity,eligible,expected', [
    (-(2**63),-1,True,(2**63,1,True)),(0,1,True,(0,1,True)),
    (7,0,True,(0,0,False)),(7,1,False,(0,0,False))])
def test_workbench_preserves_integer_and_validity_boundaries(tmp_path,value,polarity,eligible,expected):
    registry,_,_=fixture(tmp_path,value)
    source=frontend.SourceProgram(7,'c','r1',(frontend.SourceEdge(0,'x₁',eligible,polarity),)).to_json()
    bundle=visilang_workbench.evaluate_registered(source,registry=registry,source_root=tmp_path)
    result=bundle['runtime_result']
    assert (result['total'],result['count'],result['valid'])==expected
    assert result['numerator']==expected[0] and result['denominator']==max(expected[1],1)
    assert replay(bundle,registry)['result']==result


def test_hash_verified_sources_are_not_truth_or_eligibility_inferences(tmp_path):
    registry,source,_=fixture(tmp_path,7,False)
    verified=source_registry.verify_sources(registry,tmp_path)
    assert verified.report['truth']=='NOT_ESTABLISHED'
    assert verified.report['eligibility_authority']=='HOST_PINNED_REGISTRY'
    with pytest.raises(frontend.FrontendError):
        visilang_workbench.compile_registered(source,registry=registry,source_root=tmp_path)


def test_snapshot_binding_and_reports_cannot_rewrite_registry_authority(tmp_path):
    registry,source,_=fixture(tmp_path)
    verified=source_registry.verify_sources(registry,tmp_path)
    object.__setattr__(verified.bindings[0],'value',0)
    verified.report['status']='TRUSTED'
    candidate=visilang_workbench.compile_registered(source,registry=registry,source_root=tmp_path)
    assert candidate['plan']['edges'][0]['value']==2**63-1
    assert candidate['source_verification']['status']=='BYTES_VERIFIED'
    object.__setattr__(registry,'raw',registry.raw+' ')
    with pytest.raises(io.WorkbenchError,match='REGISTRY_PIN_MISMATCH'):
        source_registry.verify_sources(registry,tmp_path)


def test_empty_program_and_registry_replay_without_sources(tmp_path):
    document={'schema':'visilang.registry.v1','registry_id':'empty','revision':'r',
              'context':{'schema':'visilang.tva-context.v1','id':'c','revision':'r','destination':0,'symbols':[]},'sources':[]}
    raw=io.dumps(document);registry=source_registry.load_registry(raw,expected_sha256=io.digest(raw.encode()))
    source=frontend.SourceProgram(0,'c','r',()).to_json()
    bundle=visilang_workbench.evaluate_registered(source,registry=registry,source_root=tmp_path)
    assert bundle['snapshots']==[]
    assert (bundle['runtime_result']['total'],bundle['runtime_result']['count'],bundle['runtime_result']['valid'])==(0,0,False)
    assert replay(bundle,registry)['status']=='REPRODUCED'


def test_observed_file_change_during_read_is_rejected(tmp_path,monkeypatch):
    registry,_,scalar=fixture(tmp_path)
    original=io.os.read;changed=False
    def changing(fd,size):
        nonlocal changed
        data=original(fd,size)
        if not changed:
            changed=True
            (tmp_path/'scalar.json').write_bytes(scalar+b' ')
        return data
    monkeypatch.setattr(io.os,'read',changing)
    with pytest.raises(io.WorkbenchError,match='SOURCE_CHANGED'):
        source_registry.verify_sources(registry,tmp_path)


def test_directory_descriptor_retains_selected_root_during_path_replacement(tmp_path,monkeypatch):
    root=tmp_path/'root';root.mkdir()
    registry,_,_=fixture(root)
    original=io.os.open;changed=False
    # Keep capability detection aware that this wrapper delegates the same API.
    def swapping(path,flags,*args,**kwargs):
        nonlocal changed
        if path=='scalar.json' and 'dir_fd' in kwargs and not changed:
            changed=True
            root.rename(tmp_path/'old-root')
            root.mkdir();(root/'scalar.json').write_bytes(b'not-the-pinned-record')
        return original(path,flags,*args,**kwargs)
    monkeypatch.setattr(io.os,'open',swapping)
    monkeypatch.setattr(io.os,'supports_dir_fd',io.os.supports_dir_fd|{swapping})
    verified=source_registry.verify_sources(registry,root)
    assert verified.bindings[0].value==2**63-1
    with pytest.raises(io.WorkbenchError):source_registry.verify_sources(registry,root)


def test_explicit_root_alias_is_allowed_but_registry_symlinks_are_not(tmp_path):
    root=tmp_path/'root';root.mkdir();registry,_,_=fixture(root)
    alias=tmp_path/'host-selected-alias';alias.symlink_to(root,target_is_directory=True)
    assert source_registry.verify_sources(registry,alias).bindings[0].value==2**63-1


def test_unsupported_filesystem_capabilities_fail_closed(tmp_path,monkeypatch):
    registry,_,_=fixture(tmp_path)
    monkeypatch.setattr(io.os,'supports_dir_fd',set())
    with pytest.raises(io.WorkbenchError,match='UNSUPPORTED_HOST'):
        source_registry.verify_sources(registry,tmp_path)


def test_evaluation_uses_verified_snapshot_even_if_current_file_changes_after_read(tmp_path,monkeypatch):
    registry,source,_=fixture(tmp_path,7)
    original=runtime.evaluate
    def after_snapshot(plan,**kwargs):
        (tmp_path/'scalar.json').write_bytes(b'changed after verified snapshot')
        return original(plan,**kwargs)
    monkeypatch.setattr(runtime,'evaluate',after_snapshot)
    bundle=visilang_workbench.evaluate_registered(source,registry=registry,source_root=tmp_path)
    assert bundle['runtime_result']['total']==14
    monkeypatch.setattr(runtime,'evaluate',original)
    assert replay(bundle,registry)['result']['total']==14
    with pytest.raises(io.WorkbenchError,match='SOURCE_HASH_MISMATCH'):replay(bundle,registry,tmp_path)


def test_write_new_race_has_one_complete_winner(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    target=tmp_path/'single.json'
    def publish(number):
        value=str(number).encode()*1000
        try:io.write_new(target,value);return value
        except io.WorkbenchError:return None
    with ThreadPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(publish,range(8)))
    winners=[result for result in results if result is not None]
    assert len(winners)==1 and target.read_bytes()==winners[0]
    assert list(tmp_path.iterdir())==[target]
