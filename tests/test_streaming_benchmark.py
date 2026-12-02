import json
import httpx
import pytest
from backend.eval import streaming

class CharacterTokenizer:
    def encode(self,text): return list(text.encode('ascii'))
    def decode(self,ids): return bytes(ids).decode('ascii')

def test_exact_updates_and_roundtrip_failure():
    prefixes=streaming.make_prefixes(CharacterTokenizer(),3,256,'test')
    assert [len(p.encode()) for p in prefixes]==[256,384,512,640]
    assert all(b.startswith(a) for a,b in zip(prefixes,prefixes[1:]))
    class Broken(CharacterTokenizer):
        def decode(self,ids):return super().decode(ids)+'x'
    with pytest.raises(ValueError,match='roundtrip'):streaming.make_prefixes(Broken(),1,256,'test')

def test_followup_depends_on_actual_answer():
    first=streaming.questions_for(1,4,[{'selected_index':0,'selected_option':'Emergency'}])
    second=streaming.questions_for(1,4,[{'selected_index':1,'selected_option':'Routine'}])
    assert first!=second
    assert all(q['orders']==2 and 2<=len(q['options'])<=10 for q in first+second)

def test_telemetry_does_not_infer_cache_work():
    assert streaming.telemetry_verdict(None,{})['status']=='unavailable'
    row={'question_index':0,'order':'original','context_tokens':384,'context_cached_tokens':256,
         'context_processed_tokens':128,'previous_context_tokens':256,'previous_context_lcp_tokens':256,'answer_cache_hit':False}
    check=lambda:streaming.telemetry_verdict({'readouts':[row]},{'0:original':256})['readout_verdicts'][0]
    assert check()=='verified_128_context_tokens_processed'
    row['answer_cache_hit']=True
    assert check()=='answer_cache_or_unknown'
    row['answer_cache_hit']=False;row['context_processed_tokens']=0
    assert check()=='invalid_accounting'


def test_both_workloads_stages_and_no_telemetry(tmp_path,monkeypatch):
    requests=[]
    def handler(request):
        body=json.loads(request.content)
        if request.url.path=='/benchmark/tokenize':return httpx.Response(200,json={'token_ids':list(body['text'].encode('ascii')),'model':'test'})
        if request.url.path=='/benchmark/detokenize':return httpx.Response(200,json={'text':bytes(body['token_ids']).decode('ascii')})
        if request.url.path=='/api/decide/batch':
            requests.append((dict(request.headers),body))
            results=[{'index':i,'model':'test','options':[{'index':j,'probability':float(j==i%len(q['options']))} for j in range(len(q['options']))]} for i,q in enumerate(body['questions'])]
            return httpx.Response(200,json={'results':results})
        return httpx.Response(404)
    original=httpx.Client
    monkeypatch.setattr(streaming.httpx,'Client',lambda **kwargs:original(transport=httpx.MockTransport(handler),**kwargs))
    report=streaming.run_streaming('http://test',tmp_path,cycles=2,stages=4,batch_size=4,seed_tokens=256,rolling_tokens=256)
    assert report['status']=='complete'
    assert len(requests)==24
    assert len(report['cycles'])==6
    rows=report['rows']
    assert all(r['new_transcript_tokens']==128 for r in rows if r['cycle']>0)
    assert all(r['prefill_verification']['status']=='unavailable' for r in rows)
    append=[r['request']['state'] for r in rows if r['workload']=='append_only' and r['stage']==1]
    assert all(b.startswith(a) for a,b in zip(append,append[1:]))
    rolling=[r['request']['state'] for r in rows if r['workload']=='rolling_state' and r['stage']==1]
    assert [r['patient']['review_cycle'] for r in rolling]==[0,1,2]
    assert all(len(r['recent_conversation'][0]['text'])<=256 for r in rolling)
    assert (tmp_path/'streaming.md').exists()


def test_failed_tokenizer_checkpoint(tmp_path,monkeypatch):
    original=httpx.Client
    monkeypatch.setattr(streaming.httpx,'Client',lambda **kwargs:original(transport=httpx.MockTransport(lambda r:httpx.Response(404)),**kwargs))
    with pytest.raises(httpx.HTTPStatusError):streaming.run_streaming('http://test',tmp_path,cycles=1)
    assert json.loads((tmp_path/'streaming.json').read_text())['status']=='failed'
