"""Host-authored synthetic intent, offline checking; no evaluation or provider."""
import tempfile
from pathlib import Path
from relativity_kernel_dsl import source_registry as sr,visilang_frontend as v
from relativity_kernel_dsl.visilang_proposal import ProposalRequest
from relativity_kernel_dsl.visilang_intent import draft_intent,check_intent
from relativity_kernel_dsl._workbench_io import dumps,digest


def main():
    with tempfile.TemporaryDirectory(prefix='visilang-intent-') as directory:
        root=Path(directory)
        record=dumps({'schema':sr.SOURCE_SCHEMA,'source_id':'example:one','revision':'r1','value':-(2**63)})
        (root/'scalar.json').write_text(record)
        symbol=v.Declaration('signal','4')
        raw=dumps({'schema':sr.REGISTRY_SCHEMA,'registry_id':'example','revision':'r1',
          'context':{'schema':v.CONTEXT_SCHEMA,'id':'example','revision':'r1','destination':8,
                     'symbols':[{'declaration':symbol.to_dict(),'sources':[1]}]},
          'sources':[{'source':1,'source_id':'example:one','revision':'r1','path':'scalar.json',
                      'sha256':digest(record.encode()),'eligible':True}]})
        registry=sr.load_registry(raw,expected_sha256=digest(raw.encode()))
        request=ProposalRequest('Use signal twice, eligible and opposed, IDs 4 then 2.',(symbol,),max_edges=2)
        required=v.SourceProgram(8,'example','r1',(v.SourceEdge(4,'signal₄',True,-1),v.SourceEdge(2,'signal₄',True,-1)))
        draft=draft_intent(required,request,registry=registry)
        # This synthetic host owns the explicit requirements. In a user workflow,
        # review a draft before retaining its digest; never trust a model's pin.
        host_pin=draft.sha256
        proposal=dumps({'schema':'visilang.proposal.v1','decision':'propose','source':required.to_json(),'explanation':'Synthetic candidate.'})
        result=check_intent(proposal,request,registry=registry,source_root=root,intent=draft,expected_intent_sha256=host_pin)
        assert result['status']=='MATCH' and result['execution']=='NOT_RUN'
        abstain=dumps({'schema':'visilang.proposal.v1','decision':'abstain','source':'','explanation':'Incorrect fixture refusal.'})
        second=check_intent(abstain,request,registry=registry,source_root=root,intent=draft,expected_intent_sha256=host_pin)
        assert second['status']=='UNNECESSARY_ABSTENTION'
        print(dumps({'matching_candidate':result['status'],'wrong_abstention':second['status'],
                     'execution':result['execution'],'natural_language_intent':result['natural_language_intent'],
                     'explanation_truth':result['explanation_truth']}))

if __name__=='__main__':main()
