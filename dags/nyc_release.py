"""Manual DAG. Run with pipeline/run_airflow.py and the packaged API."""
import json, time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from datetime import datetime, timezone, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.exceptions import AirflowFailException

BASE=Path('/evidence')
URL='http://127.0.0.1:8000'
def read(path):
    return json.loads(path.read_text())
def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)

def request(payload):
    start=time.monotonic()
    try:
        with urlopen(Request(URL+'/predict',json.dumps(payload).encode(),
                            {'Content-Type':'application/json'}),timeout=30) as r:
            status, body, rid=r.status,json.load(r),r.headers['X-Request-ID']
    except HTTPError as e:
        if e.code!=422: raise
        status,body,rid=e.code,{},e.headers['X-Request-ID']
    return status,body,rid,round(1000*(time.monotonic()-start),2)

def check(c,method):
    status,body,rid,ms=request(dict(c['input'],ranking_method=method))
    expected=c['expected']
    actual=status
    if status==200:
        result=body['result']
        field='gmap_id' if 'ids' in c else 'name'
        actual=[x[field] for x in result['ranked']]
        expected=c.get('ids',expected)
        if body['model_version']!='1' or result['ranking_method']!=method:
            raise ValueError('Unexpected model or method')
    return dict(id=c['id'],ok=bool(rid) and actual==expected,actual=actual,
                expected=expected,status=status,request_id=rid,latency_ms=ms)

def gate(rows,method):
    data=rows[method]
    return len(data)==10 and all(r['ok'] for r in data)

def step(stage,**context):
    run=context['dag_run']
    folder=BASE/run.run_id.replace(':','_').replace('+','_').replace('/','_')
    folder.mkdir(exist_ok=True)
    if stage=='prepare':
        data=read(BASE/'input.json')
        if [c['id'] for c in data['cases']] != [f'{i:02}' for i in range(1,11)]:
            raise ValueError('Bad eval set')
        data['candidate']=run.conf['candidate']
        save(folder/'prepare.json',data)
        return
    data=read(folder/'prepare.json')
    method=data['candidate']
    if stage=='evaluate':
        rows={m:[check(c,m) for c in data['cases']] for m in ['B1','B2']}
        save(folder/'evaluate.json',rows)
        return
    rows=read(folder/'evaluate.json')
    if stage=='validate':
        decision=dict(candidate=method,passed=gate(rows,method),required=10,
                      scores={k:sum(r['ok'] for r in v) for k,v in rows.items()})
        save(folder/'validate.json',decision)
        if not decision['passed']: raise AirflowFailException('BLOCK: '+str(decision))
        return
    decision=read(folder/'validate.json')
    if not decision['passed'] or decision['candidate']!=method or not gate(rows,method):
        raise AirflowFailException('No approval')
    save(folder/'release.json',{**decision,**{k:v for k,v in data.items() if k!='cases'}})

with DAG('nyc_release',schedule=None,start_date=datetime(2024,1,1,tzinfo=timezone.utc),
         catchup=False) as dag:
    tasks=[PythonOperator(task_id=s,python_callable=step,op_kwargs={'stage':s},retries=0)
           for s in ('prepare','evaluate','validate','publish')]
    tasks[0] >> tasks[1] >> tasks[2] >> tasks[3]

if __name__=='__main__':
    for i in range(60):
        try:
            with urlopen(URL+'/health',timeout=2) as r:
                if json.load(r)['status']=='ok': break
        except OSError: pass
        time.sleep(1)
    else: raise RuntimeError('API startup timeout')
    summary={'dependencies':{t.task_id:sorted(t.upstream_task_ids) for t in tasks},'runs':[]}
    start=datetime.now(timezone.utc)-timedelta(minutes=5)
    for n,m in enumerate(['B2','B1','B2']):
        run=dag.test(execution_date=start+timedelta(minutes=n),run_conf={'candidate':m})
        folder=BASE/run.run_id.replace(':','_').replace('+','_').replace('/','_')
        states={t.task_id:t.state for t in run.get_task_instances()}
        decision=read(folder/'validate.json')
        published=(folder/'release.json').exists()
        summary['runs'].append(dict(run_id=run.run_id,states=states,published=published,**decision))
        save(BASE/'summary.json',summary)
        ok=m=='B2'
        if not (states['prepare']==states['evaluate']=='success' and
                states['validate']==('success' if ok else 'failed') and
                states['publish']==('success' if ok else 'upstream_failed') and
                published==ok==decision['passed']):
            raise RuntimeError('Unexpected DAG result: '+str(summary))
        if n==0: first=read(folder/'release.json')
        if n==2 and read(folder/'release.json')!=first: raise RuntimeError('Repeat differs')
