"""Synthetic streaming throughput workload with exact tokenizer updates and optional telemetry."""
from __future__ import annotations
import hashlib
import json
import time
import uuid
from pathlib import Path
import httpx

UPDATE_TOKENS = 128
TEXT = (
    'Clinician: Please describe the symptoms and when they started. '
    'Patient: The shoulder stiffness started this morning and improves after gentle movement. '
    'Clinician: We will clarify the current observations, medication history and followup plan. '
    'Patient: I can walk, eat and drink, and I have not noticed a new change in vision. '
    'Clinician: We will review new symptoms before deciding the next assessment. '
)
TOPICS = [
    ('care', 'Which level of care is supported by the current record?',
     ['Emergency assessment now', 'Planned hospital care', 'Close outpatient followup', 'Routine outpatient care', 'Insufficient information']),
    ('missing', 'Which information should be clarified next?',
     ['Current observations', 'Symptom progression', 'Medication history', 'Focused examination', 'No additional information']),
    ('threat', 'Is there a documented new time-critical threat to life or organ function?', ['Yes', 'No']),
    ('evidence', 'What is the strongest supporting evidence category?',
     ['Current symptoms', 'Objective observations', 'Medication exposure', 'Documented plan', 'No supporting evidence']),
]

class Tokenizer:
    def __init__(self, client, tokenizer_url, tokenizer_file):
        self.client = client
        self.url = tokenizer_url.rstrip('/')
        self.local = None
        if tokenizer_file:
            from tokenizers import Tokenizer as LocalTokenizer
            self.local = LocalTokenizer.from_file(str(tokenizer_file))
            self.identity = {'source': 'tokenizer.json', 'sha256': hashlib.sha256(Path(tokenizer_file).read_bytes()).hexdigest()}
        else:
            self.identity = {'source': self.url + '/benchmark/tokenize'}

    def encode(self, text):
        if self.local: return self.local.encode(text, add_special_tokens=False).ids
        response = self.client.post(self.url + '/benchmark/tokenize', json={'text': text, 'add_special_tokens': False})
        response.raise_for_status()
        data = response.json()
        ids = data['token_ids']
        if not isinstance(ids, list) or not all(isinstance(i, int) for i in ids): raise ValueError('Invalid tokenizer token_ids')
        self.identity.update({k:data[k] for k in ('model', 'tokenizer_sha256') if k in data})
        return ids

    def decode(self, ids):
        if self.local: return self.local.decode(ids, skip_special_tokens=False)
        response = self.client.post(self.url + '/benchmark/detokenize', json={'token_ids': ids})
        response.raise_for_status()
        return response.json()['text']


def make_prefixes(tokenizer, cycles, seed_tokens, run_id):
    # Distinct run prefix prevents exact-answer reuse between benchmark runs.
    text = f'Synthetic benchmark consultation {run_id}. ' + TEXT * ((seed_tokens + cycles * 128) // 50 + 20)
    ids = tokenizer.encode(text)
    required = seed_tokens + cycles * UPDATE_TOKENS
    while len(ids) < required:
        text += TEXT * 20; ids = tokenizer.encode(text)
    prefixes = []
    for count in range(seed_tokens, required + 1, UPDATE_TOKENS):
        prefix = tokenizer.decode(ids[:count])
        encoded = tokenizer.encode(prefix)
        if encoded != ids[:count]:
            raise ValueError(f'Tokenizer roundtrip failed at {count} tokens; exact append-only update cannot be established')
        if prefixes and not prefix.startswith(prefixes[-1]):
            raise ValueError('Decoded context is not byte append-only')
        prefixes.append(prefix)
    return prefixes


def questions_for(stage, batch_size, parents):
    questions = []
    for i in range(batch_size):
        topic, wording, options = TOPICS[i % len(TOPICS)]
        if stage:
            parent = parents[i % len(parents)]
            # The answer determines this stage's topic/options; not just a fixed repeated prompt.
            topic, wording, options = TOPICS[(i + parent['selected_index'] + stage) % len(TOPICS)]
            wording = (f"Follow-up stage {stage + 1}: previous decision was {parent['selected_option']}. " + wording)
        questions.append({'question': f'Check {i + 1} ({topic}): {wording}',
                          'options': options, 'qtype': 'noul' if options == ['Yes', 'No'] else 'choice', 'orders': 2})
    return questions


def parse_answers(data, questions):
    rows = data['results']
    if len(rows) != len(questions): raise ValueError('Missing question results')
    indexed = {row['index']: row for row in rows}
    if set(indexed) != set(range(len(questions))): raise ValueError('Invalid question indices')
    answers = []
    for i, q in enumerate(questions):
        row = indexed[i]; probabilities = {o['index']: o['probability'] for o in row['options']}
        if set(probabilities) != set(range(len(q['options']))): raise ValueError('Invalid option indices')
        import math
        if any(not isinstance(p,(int,float)) or not math.isfinite(p) or p < 0 or p > 1 for p in probabilities.values()) or abs(sum(probabilities.values()) - 1) > .01:
            raise ValueError('Invalid option probabilities')
        selected = max(probabilities, key=probabilities.get)
        answers.append({'selected_index': selected, 'selected_option': q['options'][selected],
                        'probabilities': probabilities, 'model': row.get('model')})
    return answers


def telemetry_verdict(telemetry, previous_context_tokens):
    if not isinstance(telemetry, dict) or not isinstance(telemetry.get('readouts'), list):
        return {'status': 'unavailable', 'reason': 'Server did not return per-readout telemetry'}
    verdicts = []
    for row in telemetry['readouts']:
        fields = ('context_tokens', 'context_processed_tokens', 'context_cached_tokens')
        if not isinstance(row, dict) or any(type(row.get(k)) is not int or row[k] < 0 for k in fields):
            verdicts.append('insufficient_telemetry'); continue
        n, processed, cached = (row[k] for k in fields)
        if n != processed + cached: verdicts.append('invalid_accounting'); continue
        if row.get('answer_cache_hit') is not False:
            verdicts.append('answer_cache_or_unknown'); continue
        if previous_context_tokens is None:
            verdicts.append('first_cycle'); continue
        key = str(row.get('question_index')) + ':' + str(row.get('order'))
        previous = previous_context_tokens.get(key)
        if previous is None or row.get('previous_context_tokens') != previous:
            verdicts.append('missing_previous_context'); continue
        if row.get('previous_context_lcp_tokens') == previous and n - previous == 128 and cached == previous and processed == 128:
            verdicts.append('verified_128_context_tokens_processed')
        else: verdicts.append('not_128_or_prefix_not_fully_reused')
    return {'status': 'reported', 'readout_verdicts': verdicts,
            'scope': 'Context-only accounting, not total prompt prefill; server telemetry must be trusted'}


def run_streaming(url, output, cycles=8, stages=5, batch_size=4, seed_tokens=256,
                  rolling_tokens=512, tokenizer_file=None, tokenizer_url=None, cache_mode='observe'):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    run_id = str(uuid.uuid4())
    report = {'status': 'running', 'run_id': run_id, 'synthetic': True, 'clinical_accuracy_scored': False,
              'configuration': {'cycles': cycles, 'stages': stages, 'questions_per_stage': batch_size,
                                'update_tokens':128, 'seed_tokens':seed_tokens,'rolling_tokens':rolling_tokens,
                                'cache_mode':cache_mode}, 'rows': []}
    def save():
        temp = output/'streaming.tmp'; temp.write_text(json.dumps(report, indent=2), encoding='utf-8'); temp.replace(output/'streaming.json')
    save()
    try:
        with httpx.Client(timeout=300) as client:
            tokenizer = Tokenizer(client, tokenizer_url or url, tokenizer_file)
            prefixes = make_prefixes(tokenizer, cycles, seed_tokens, run_id)
            report['tokenizer'] = tokenizer.identity; save()
            models = set()
            for workload in ('append_only','rolling_state'):
                if cache_mode == 'reset_per_workload':
                    r = client.post(url.rstrip('/')+'/benchmark/cache/reset',json={'run_id':run_id,'workload':workload})
                    r.raise_for_status()
                    if r.json().get('cleared') != ['answer','prefix']:
                        raise ValueError('Cache reset must acknowledge cleared=[answer,prefix]')
                    report.setdefault('cache_resets',[]).append(r.json())
                previous_by_stage = {}
                for cycle in range(cycles + 1):
                    full = prefixes[cycle]; ids = tokenizer.encode(full)
                    if workload == 'append_only': state = full
                    else:
                        window = tokenizer.decode(ids[-rolling_tokens:])
                        state = {'patient': {'demographics': {'age':74}, 'review_cycle':cycle,
                                  'symptoms': [{'kind':'shoulder_stiffness','status':'present','progression':'under_review'}]},
                                 'recent_conversation':[{'speaker':'synthetic','text':window}]}
                    context_ids = tokenizer.encode(state if isinstance(state,str) else json.dumps(state,ensure_ascii=False,separators=(',',':')))
                    parents = []; cycle_start = time.perf_counter(); checkpoint_seconds = 0
                    for stage in range(stages):
                        questions = questions_for(stage,batch_size,parents)
                        request_id = f'{run_id}/{workload}/{cycle}/{stage}'
                        request = {'state':state,'questions':questions}
                        started = time.perf_counter()
                        r = client.post(url.rstrip('/')+'/api/decide/batch',json=request,
                                        headers={'X-Benchmark-Request-ID':request_id,'X-Benchmark-Workload':workload,
                                                 'X-Benchmark-Cycle':str(cycle),'X-Benchmark-Stage':str(stage)})
                        elapsed = (time.perf_counter()-started)*1000
                        if not r.is_success:
                            (output/'http_failure.json').write_text(json.dumps({'request':request,'status':r.status_code,'body':r.text},indent=2),encoding='utf-8')
                        r.raise_for_status(); data=r.json(); parents=parse_answers(data,questions)
                        models.update(a['model'] for a in parents if a['model'])
                        if len(models)>1: raise ValueError('Model changed during streaming run')
                        telemetry = data.get('benchmark_telemetry')
                        row = {'workload':workload,'cycle':cycle,'stage':stage+1,'request_id':request_id,
                               'new_transcript_tokens':0 if cycle==0 else 128,'total_transcript_tokens':len(ids),
                               'client_context_tokens':len(context_ids),'context_sha256':hashlib.sha256(json.dumps(state,ensure_ascii=False).encode()).hexdigest(),
                               'latency_ms':elapsed,'questions':questions,'answers':parents,
                               'server_usage':data.get('usage'),'server_telemetry':telemetry,
                               'prefill_verification':telemetry_verdict(telemetry,previous_by_stage.get(stage)),
                               'request':request}
                        report['rows'].append(row)
                        if isinstance(telemetry,dict) and isinstance(telemetry.get('readouts'),list):
                            previous_by_stage[stage]={str(x.get('question_index'))+':'+str(x.get('order')):x.get('context_tokens') for x in telemetry['readouts'] if isinstance(x,dict)}
                        checkpoint_start = time.perf_counter(); save(); checkpoint_seconds += time.perf_counter() - checkpoint_start
                    cycle_ms=(time.perf_counter()-cycle_start-checkpoint_seconds)*1000
                    report.setdefault('cycles',[]).append({'workload':workload,'cycle':cycle,'latency_ms':cycle_ms})
                    save();print(workload,'cycle',cycle,'transcript_tokens',len(ids),'cycle_ms',round(cycle_ms),flush=True)
            report['models']=sorted(models)
            report['summary']={workload:{'first_cycle_ms':next(x['latency_ms'] for x in report['cycles'] if x['workload']==workload and x['cycle']==0),
              'mean_update_cycle_ms':sum(x['latency_ms'] for x in report['cycles'] if x['workload']==workload and x['cycle']>0)/cycles}
              for workload in ('append_only','rolling_state')}
            for workload in ('append_only', 'rolling_state'):
                rows = [r for r in report['rows'] if r['workload'] == workload]
                report['summary'][workload]['mean_stage_latency_ms'] = {str(stage):sum(r['latency_ms'] for r in rows if r['stage']==stage)/sum(r['stage']==stage for r in rows) for stage in range(1,stages+1)}
                readouts = [x for r in rows if isinstance(r['server_telemetry'],dict) for x in r['server_telemetry'].get('readouts',[]) if isinstance(x,dict)]
                expected = len(rows)*batch_size*2
                counts = {}
                for key in ('prompt_tokens','processed_tokens','cached_tokens','context_tokens','context_processed_tokens','context_cached_tokens','evaluated_token_positions'):
                    reported = [x[key] for x in readouts if type(x.get(key)) is int and x[key]>=0]
                    counts[key] = {'reported_readouts':len(reported), 'expected_readouts':expected, 'sum_reported':sum(reported) if reported else None}
                report['summary'][workload]['server_token_counts'] = counts
            report['status']='complete';save()
            lines=['# Streaming benchmark', '', 'Synthetic speed workload; not a clinical accuracy benchmark.', '',
                   '| Workload | First cycle ms | Mean subsequent cycle ms |','| --- | ---: | ---: |']
            for workload,values in report['summary'].items():lines.append(f"| {workload} | {values['first_cycle_ms']:.1f} | {values['mean_update_cycle_ms']:.1f} |")
            lines += ['', 'Inspect streaming.json for per-stage timings, exact token increments and server telemetry.',
                      'Cache reuse is unverified where telemetry is absent. Transcript tokens are not total prompt tokens.']
            (output/'streaming.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    except Exception as error:
        report.update(status='failed',error=f'{type(error).__name__}: {error}');save();raise
    return report
