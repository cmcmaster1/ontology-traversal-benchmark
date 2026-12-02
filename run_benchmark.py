"""Portable decision benchmark: same production prompts, adapters and acceptance gates."""
import argparse, asyncio, json, os, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:9443',help='Gateway base URL, excluding /docs and /api/decide')
    parser.add_argument('--suite',choices=['short','replay','all','streaming'],default='all')
    parser.add_argument('--repeats',type=int,default=2)
    parser.add_argument('--out',type=Path,default=Path('results'))
    parser.add_argument('--simulate',action='store_true',help='Offline installation smoke test; replay only, never a model result')
    parser.add_argument('--cycles',type=int,default=8)
    parser.add_argument('--stages',type=int,choices=[4,5],default=5)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--seed-tokens',type=int,default=256)
    parser.add_argument('--rolling-tokens',type=int,default=512)
    parser.add_argument('--tokenizer-file',type=Path)
    parser.add_argument('--tokenizer-url')
    parser.add_argument('--cache-mode',choices=['observe','reset_per_workload'],default='observe')
    args=parser.parse_args()
    if not 1<=args.cycles<=64 or not 1<=args.batch_size<=32 or not 128<=args.seed_tokens<=2048 or not 128<=args.rolling_tokens<=4096:
        parser.error('Invalid streaming limits')
    if args.repeats<1:parser.error('--repeats must be positive')
    if args.simulate and args.suite!='replay':parser.error('--simulate requires --suite replay')
    os.chdir(ROOT)
    output=args.out.resolve();output.mkdir(parents=True,exist_ok=True)
    os.environ.update(JEV_MODE='simulated' if args.simulate else 'gateway',JEV_GATEWAY_URL=args.url.rstrip('/'),QWEN_MODE='simulated',ASR_MODE='simulated',NOTE_BACKEND='llm',EVIDENCE_ONLINE='false',EVIDENCE_MCP_ENABLED='false',QWEN_PREFIX_WARMING='false')
    import httpx
    if not args.simulate:
        with httpx.Client(timeout=30) as client:
            health=client.get(args.url.rstrip('/')+'/health');health.raise_for_status()
            metadata={'url':args.url,'health':health.json(),'date_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
            guide=client.get(args.url.rstrip('/')+'/docs')
            if guide.is_success:(output/'endpoint_guide.md').write_text(guide.text,encoding='utf-8')
            (output/'deployment.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    if args.suite == 'streaming':
        from backend.eval.streaming import run_streaming
        run_streaming(args.url,output,args.cycles,args.stages,args.batch_size,args.seed_tokens,args.rolling_tokens,args.tokenizer_file,args.tokenizer_url,args.cache_mode)
    if args.suite in ('short','all'):
        subprocess.run([sys.executable,str(ROOT/'scripts/eval_disposition_prompts.py'),'--url',args.url,'--repeats',str(args.repeats),'--out',str(output/'short.json')],check=True)
    if args.suite in ('replay','all'):
        asyncio.run(replay(output,args.simulate))

async def replay(output,simulated):
    import httpx
    from backend.config import Settings
    from backend.eval.harness import EvalHarness,EvalReport,load_cases
    original=httpx.AsyncClient.post
    async def observed(self,*args,**kwargs):
        response=await original(self,*args,**kwargs)
        if response.status_code>=400:
            (output/'http_failure.json').write_text(json.dumps({'status':response.status_code,'body':response.text,'request':kwargs.get('json')},indent=2,default=str),encoding='utf-8')
        return response
    httpx.AsyncClient.post=observed
    report=EvalReport();harness=EvalHarness(Settings())
    def save(status,**extra):
        (output/'replay.json').write_text(json.dumps({'status':status,'simulated':simulated,'aggregate':report.aggregate(),'outcomes':[o.to_dict() for o in report.outcomes],**extra},indent=2,default=str),encoding='utf-8')
    try:
        for case in load_cases():
            print('Starting',case.id,flush=True)
            try:outcome=await harness.run_case(case)
            except Exception as error:
                report.finished_at=time.time();save('failed',failed_case=case.id,error=str(error));raise
            report.outcomes.append(outcome);save('in_progress')
            print('Completed',case.id,outcome.duration_s,'seconds',flush=True)
        report.finished_at=time.time();save('complete')
        (output/'replay.md').write_text(report.to_markdown(),encoding='utf-8')
        print(json.dumps(report.aggregate(),indent=2),flush=True)
    finally:httpx.AsyncClient.post=original

if __name__=='__main__':main()
