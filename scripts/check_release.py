"""Local Docker release rehearsal. No changes to the registry or running services."""
import json, subprocess, sys, time, hashlib, statistics
from pathlib import Path
from datetime import datetime, timezone
import httpx

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT/'mlartifacts/1/3d62966371d74e9bb771e23004ddeee6/artifacts/ranker'
V1 = 'nyc-food-api:v1'
V2 = 'nyc-food-api:v2'
URL = 'http://127.0.0.1:18000'


def cmd(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True, encoding='utf8',
                                   errors='replace', stderr=subprocess.STDOUT).strip()


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def probe(client, tag):
    version = client.get('/version')
    version.raise_for_status()
    require(version.json()['model_version']=='1', 'Unexpected model')
    require(version.headers.get('X-Service-Version','v1') == tag, 'Service version mismatch')
    events = []
    query = dict(borough='Manhattan',venue_types=['Restaurant'],cuisines=['Italian'],
                 max_price_level=1,limit=5,ranking_method='B2')
    for payload in [query]*5 + [{'limit':0}]:
        r = client.post('/predict', json=payload)
        expected = 422 if payload['limit']==0 else 200
        require(r.status_code==expected, 'Unexpected response code')
        event = dict(request_id=r.headers['X-Request-ID'],input_bytes=len(r.request.content),
                     status_code=r.status_code,elapsed_ms=round(r.elapsed.total_seconds()*1000,3))
        if expected==200:
            result = r.json()['result']
            require(result['returned']==5 and result['total_candidates']==13 and
                    result['ranked'][0]['name']=='Pisillo','B2 result mismatch')
            if tag=='v2':
                event['inference_ms']=result['inference_ms']
        events.append(event)
    return events


def trial(tag, phase, image):
    cid = cmd('docker','run','-d','--cpus','2','--memory','2g',
              '-p','127.0.0.1:18000:8000','--mount',f'type=bind,source={MODEL},target=/model,readonly',
              '-e','RANKER_MODEL_VERSION=1',image)
    try:
        with httpx.Client(base_url=URL,timeout=30,trust_env=False) as client:
            for _ in range(90):
                try:
                    if client.get('/health',timeout=2).status_code==200: break
                except httpx.HTTPError: pass
                if cmd('docker','inspect','-f','{{.State.Running}}',cid)!='true': break
                time.sleep(1)
            subprocess.run([sys.executable,'scripts/smoke_api.py','--url',URL],cwd=ROOT,check=True)
            events=probe(client,tag)
        logs={}
        for line in cmd('docker','logs',cid).splitlines():
            if 'rank_request {' in line:
                row=json.loads(line.split('rank_request ',1)[1])
                logs[row['request_id']]=row
        for e in events:
            row=logs[e['request_id']]
            require(row['status_code']==e['status_code'] and row['model_version']=='1','Log mismatch')
            e.update(row)
        times=[e['latency_ms'] for e in events if e['status_code']==200]
        summary=dict(phase=phase,service=tag,model_version='1',success=len(times),
                     expected_422=1,errors_5xx=0,mean_api_ms=round(statistics.mean(times),2))
        if tag=='v2':
            summary['mean_inference_ms']=round(statistics.mean(e['inference_ms'] for e in events[:-1]),3)
        print(json.dumps(summary),flush=True)
        return dict(summary=summary,image=image,requests=events)
    except Exception:
        print(cmd('docker','logs','--tail','15',cid))
        raise
    finally:
        subprocess.run(['docker','rm','-f',cid],stdout=subprocess.DEVNULL,check=True)


def main():
    require((MODEL/'MLmodel').is_file(),'Missing model')
    subprocess.run([sys.executable,'pipeline/ci_gate.py'],cwd=ROOT,check=True)
    def image(tag):
        return cmd('docker','image','inspect',tag,'--format','{{.Id}}')
    stable=image(V1)
    info=json.loads((ROOT/'artifacts/airflow.json').read_text(encoding='utf8'))
    require(stable==info['source']['api_image'],'v1 image differs from Airflow evidence')
    subprocess.run(['docker','build','-t',V2,'scripts/release'],cwd=ROOT,check=True)
    candidate=image(V2)
    require(candidate!=stable,'Expected distinct images')
    runs=[trial('v1','baseline',stable)]
    try:
        runs.append(trial('v2','release',candidate))
    finally:
        runs.append(trial('v1','rollback',stable))
    report=dict(utc=datetime.now(timezone.utc).isoformat(),base_commit=cmd('git','rev-parse','HEAD'),
                code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                      [Path(__file__),ROOT/'scripts/release/Dockerfile',ROOT/'scripts/release/monitored.py']},
                cpu_limit=2,memory_limit='2g',runs=runs)
    dest=ROOT/'artifacts/rollback.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print('Release and rollback: PASS')
    print('Saved:',dest)


if __name__=='__main__':
    try: main()
    except subprocess.CalledProcessError as exc:
        if exc.output: print(exc.output)
        raise
