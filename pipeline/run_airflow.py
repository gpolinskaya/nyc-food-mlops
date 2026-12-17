import hashlib, json, subprocess, uuid, sys
from pathlib import Path
import duckdb

root = Path(__file__).resolve().parents[1]
def cmd(*args):
    return subprocess.check_output(args, cwd=root, text=True).strip()

def run():
    key = uuid.uuid4().hex[:12]
    out = root/'outputs'/'airflow'/key
    out.mkdir(parents=True)
    print('Evidence:', out, flush=True)
    model = root/'mlartifacts/1/3d62966371d74e9bb771e23004ddeee6/artifacts/ranker'
    db = model/'artifacts/nyc_food.duckdb'
    with db.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != 'ea824fa63a645c66c0601cd0534e5314bb80d0fa0ffc33041502154ab34b6d23':
        raise ValueError('Unexpected model database')
    raw = (root/'pipeline/ranker.jsonl').read_bytes().replace(b'\r\n',b'\n')
    cases = [json.loads(s) for s in raw.splitlines()]
    with duckdb.connect(str(db), read_only=True) as con:
        for c in cases:
            if c['expected']=='adjusted_top':
                q=c['input']
                rows=con.execute("""select gmap_id from venues where BoroName=?
                    and rating_adjusted is not null order by rating_adjusted desc,
                    num_of_reviews desc nulls last, gmap_id asc limit ?""",
                    [q['borough'],q['limit']]).fetchall()
                c['ids']=[r[0] for r in rows]
                if len(rows)!=q['limit']: raise ValueError(c)
    image=cmd('docker','image','inspect','nyc-food-api:v1','--format','{{.Id}}')
    info=dict(commit=cmd('git','rev-parse','HEAD'),dirty=bool(cmd('git','status','--porcelain')),
              api_image=image,model_version='1',database=digest,eval_sha256=hashlib.sha256(raw).hexdigest(),
              code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                           (Path(__file__),root/'dags/nyc_release.py')},cases=cases)
    (out/'input.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    airflow='apache/airflow:2.10.5-python3.11'
    if subprocess.call(['docker','image','inspect',airflow],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL):
        subprocess.run(['docker','pull',airflow],check=True)
    api=cmd('docker','run','-d','--mount',f'type=bind,source={model},target=/model,readonly',
            '-e','RANKER_MODEL_VERSION=1',image)
    try:
        subprocess.run(['docker','run','--rm','--network','container:'+api,
           '--mount',f'type=bind,source={root/"dags"},target=/opt/airflow/dags,readonly',
           '--mount',f'type=bind,source={out},target=/evidence',
           '-e','AIRFLOW__CORE__LOAD_EXAMPLES=False','-e','AIRFLOW__LOGGING__LOGGING_LEVEL=ERROR',
           airflow,'bash','-c','airflow db migrate > /tmp/migrate.log && python /opt/airflow/dags/nyc_release.py'],check=True)
    except Exception:
        subprocess.run(['docker','logs',api,'--tail','12'])
        raise
    finally:
        subprocess.run(['docker','rm','-f',api],stdout=subprocess.DEVNULL)
    print((out/'summary.json').read_text())
    print('Airflow check: PASS')
if __name__=='__main__': run()
