import json
from pathlib import Path
from relativity_kernel_dsl.visilang_intent_cli import main
from relativity_kernel_dsl.visilang_intent import draft_intent
from tests.test_visilang_intent import fixture,envelope
from relativity_kernel_dsl._workbench_io import dumps

def test_capabilities_all_views(capsys):
    for fmt in ('json','help','guidance'):
        assert main(['capabilities','--format',fmt])==0
        assert 'repeated' in capsys.readouterr().out

def test_draft_check_confirmation_and_exclusive_output(tmp_path,capsys):
    registry,request,program=fixture(tmp_path)
    for name,data in [('registry.json',registry.raw),('request.json',request.to_json()),('program.json',program.to_json()),('proposal.json',envelope(program))]:
        (tmp_path/name).write_text(data)
    common=['--request',str(tmp_path/'request.json'),'--registry',str(tmp_path/'registry.json'),'--registry-sha256',registry.sha256]
    draft=['draft',*common,'--program',str(tmp_path/'program.json'),'--output',str(tmp_path/'intent.json')]
    assert main(draft)==0
    summary=json.loads(capsys.readouterr().out);assert summary['confirmation']=='UNCONFIRMED'
    assert main(draft)==2;capsys.readouterr()
    check=['check',*common,'--proposal',str(tmp_path/'proposal.json'),'--source-root',str(tmp_path),'--intent',str(tmp_path/'intent.json')]
    assert main(check)==3;assert json.loads(capsys.readouterr().out)['status']=='UNCONFIRMED'
    assert main(check+['--intent-sha256',summary['intent_sha256']])==0
    result=json.loads(capsys.readouterr().out)
    assert result['status']=='MATCH' and result['execution']=='NOT_RUN'
    (tmp_path/'proposal.json').write_text(envelope())
    assert main(check+['--intent-sha256',summary['intent_sha256']])==1
    assert json.loads(capsys.readouterr().out)['status']=='UNNECESSARY_ABSTENTION'
