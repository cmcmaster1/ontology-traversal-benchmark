"""Tailnet benchmark job API. Run one uvicorn worker; synthetic fixtures only."""
from __future__ import annotations
import asyncio
import json
import os
import signal
import sys
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / 'var' / 'benchmark_jobs'
active: dict[str, asyncio.subprocess.Process] = {}
lock = asyncio.Lock()

class RunRequest(BaseModel):
    url: str = 'http://127.0.0.1:9443'
    suite: Literal['short', 'replay', 'all', 'streaming'] = 'all'
    repeats: int = Field(default=2, ge=1, le=10)
    simulate: bool = False
    cycles: int = Field(default=8, ge=1, le=64)
    stages: Literal[4, 5] = 5
    batch_size: int = Field(default=4, ge=1, le=32)
    seed_tokens: int = Field(default=256, ge=128, le=2048)
    rolling_tokens: int = Field(default=512, ge=128, le=4096)
    tokenizer_file: str | None = None
    tokenizer_url: str | None = None
    cache_mode: Literal['observe', 'reset_per_workload'] = 'observe'

    @field_validator('url', 'tokenizer_url')
    @classmethod
    def gateway_url(cls, value):
        if value is None: return value
        parsed = urlparse(value)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError('Use an HTTP(S) gateway base URL without credentials')
        if parsed.path not in ('', '/') or parsed.query or parsed.fragment:
            raise ValueError('Use the base URL, without /docs or API path')
        return value.rstrip('/')

def now():
    return datetime.now(timezone.utc).isoformat()

def folder(job_id: str):
    try:
        if str(uuid.UUID(job_id)) != job_id: raise ValueError()
    except ValueError:
        raise HTTPException(404, 'Unknown run')
    path = JOBS / job_id
    if not (path / 'job.json').exists(): raise HTTPException(404, 'Unknown run')
    return path

def save(path, data):
    temporary = path / 'job.tmp'
    temporary.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temporary.replace(path / 'job.json')

async def finish(job_id, process, log):
    path = JOBS / job_id
    try:
        code = await process.wait()
        data = json.loads((path / 'job.json').read_text())
        if data['status'] != 'cancelled':
            data.update(status='complete' if code == 0 else 'failed', exit_code=code, finished_at=now())
            save(path, data)
    finally:
        log.close()
        active.pop(job_id, None)

def terminate(process):
    if process.returncode is None:
        if os.name == 'posix': os.killpg(process.pid, signal.SIGTERM)
        else: process.terminate()

@asynccontextmanager
async def lifespan(app):
    JOBS.mkdir(parents=True, exist_ok=True)
    for path in JOBS.iterdir():
        metadata = path / 'job.json'
        if metadata.exists():
            data = json.loads(metadata.read_text())
            if data['status'] == 'running':
                data.update(status='interrupted', finished_at=now())
                save(path, data)
    yield
    for process in list(active.values()): terminate(process)

app = FastAPI(title='Clinical decision model benchmark API', version='1.1', lifespan=lifespan,
 description='Synthetic benchmark jobs using production prompts and gates. One job at a time. Tailnet access only; no application authentication. This host must stay awake. Short, full replay and exact-token streaming suites are available. Streaming requires the model tokenizer.')

@app.get('/health')
def health():
    return {'status': 'ok', 'running_jobs': len(active)}

@app.get('/benchmark/spec')
def spec():
    return {'suites': {'short': '16 synthetic urgency cases, original/revised prompts, 2 repeats by default',
                       'replay': '4 evolving consultations; surveillance per transcript segment; variable dependent decision depth',
                       'all': 'short followed by replay',
                       'streaming': 'Exact 128-token updates, append-only and rolling state, 4 or 5 dependent batched stages'},
            'limits': {'concurrent_jobs': 1, 'gateway_questions_per_batch': 32, 'options_per_question': '2–10', 'orders': 2},
            'streaming_128_token_suite': True,
            'streaming_tokenizer': 'Exact model tokenizer.json path on API host or /benchmark/tokenize + /benchmark/detokenize at tokenizer_url (defaults to gateway URL)',
            'streaming_cache': 'observe or reset_per_workload (requires server reset endpoint)',
            'telemetry': 'Optional benchmark_telemetry.readouts; missing counters are unavailable, never zero',
            'instrumentation_docs': '/benchmark/instrumentation',
            'labels': 'Author-defined synthetic expectations, not clinical validation',
            'cache': 'Uncontrolled endpoint cache; exact repeats may be cached',
            'usage': 'POST /benchmark/runs, poll GET /benchmark/runs/{id}, download artifacts or results'}

@app.post('/benchmark/runs', status_code=202)
async def start(request: RunRequest):
    if request.simulate and request.suite != 'replay':
        raise HTTPException(422, 'Simulation requires suite=replay')
    async with lock:
        if active: raise HTTPException(409, 'A benchmark is already running')
        job_id = str(uuid.uuid4()); path = JOBS / job_id; path.mkdir(parents=True)
        data = {'id': job_id, 'status': 'running', 'created_at': now(), 'request': request.model_dump()}
        command = [sys.executable, str(ROOT / 'benchmark_runner.py'), '--url', request.url, '--suite', request.suite,
                   '--repeats', str(request.repeats), '--out', str(path)]
        if request.suite == 'streaming':
            command += ['--cycles',str(request.cycles),'--stages',str(request.stages),'--batch-size',str(request.batch_size),
                        '--seed-tokens',str(request.seed_tokens),'--rolling-tokens',str(request.rolling_tokens),'--cache-mode',request.cache_mode]
            if request.tokenizer_file: command += ['--tokenizer-file',request.tokenizer_file]
            if request.tokenizer_url: command += ['--tokenizer-url',request.tokenizer_url]
        if request.simulate: command.append('--simulate')
        log = (path / 'run.log').open('wb')
        try:
            process = await asyncio.create_subprocess_exec(*command, cwd=ROOT, stdout=log, stderr=asyncio.subprocess.STDOUT,
                                                          start_new_session=os.name == 'posix')
        except Exception:
            log.close(); data['status']='failed';save(path,data);raise
        active[job_id] = process;save(path, data)
        asyncio.create_task(finish(job_id, process, log))
        return {**data, 'status_url': f'/benchmark/runs/{job_id}'}

@app.get('/benchmark/runs')
def list_runs():
    return [json.loads(p.read_text()) for p in sorted(JOBS.glob('*/job.json'), key=lambda p:p.stat().st_mtime, reverse=True)]

@app.get('/benchmark/runs/{job_id}')
def status(job_id: str):
    path = folder(job_id); data = json.loads((path/'job.json').read_text())
    data['artifacts'] = [p.name for p in sorted(path.iterdir()) if p.is_file() and p.suffix in ('.json','.md','.log')]
    data['log_tail'] = (path/'run.log').read_text(encoding='utf-8', errors='replace')[-12000:]
    return data

@app.get('/benchmark/runs/{job_id}/results')
def results(job_id: str):
    path = folder(job_id)
    reports = {}
    for name in ('short.json', 'replay.json', 'streaming.json'):
        if (path / name).exists():
            try:
                reports[name] = json.loads((path / name).read_text())
            except json.JSONDecodeError:
                reports[name] = {'status': 'checkpoint_being_written', 'retry': True}
    return reports

@app.get('/benchmark/runs/{job_id}/artifacts/{name}')
def artifact(job_id: str, name: str):
    path = folder(job_id)
    if name not in [p.name for p in path.iterdir() if p.is_file() and p.suffix in ('.json','.md','.log')]:
        raise HTTPException(404, 'Unknown artifact')
    return FileResponse(path/name, filename=name)

@app.post('/benchmark/runs/{job_id}/cancel')
async def cancel(job_id: str):
    path=folder(job_id)
    process=active.get(job_id)
    if not process: raise HTTPException(409, 'Run is no longer active')
    data=json.loads((path/'job.json').read_text());data.update(status='cancelled',finished_at=now());save(path,data)
    terminate(process)
    return data

@app.get('/benchmark/instrumentation')
def instrumentation():
    return FileResponse(ROOT/'docs/streaming-benchmark.md', media_type='text/plain; charset=utf-8')
