"""Independent cross-fit daily demand examiner. Candidate never imported."""
import csv, io, itertools, math, os, secrets, sys, json, zipfile
from datetime import date,timedelta
from nimb_r2_graph_independent_exam import sha,raw,read,write,need
SOURCE='https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip'
CANDIDATE='dfc1dcf828a582e6512472681914bd40cb7d7773'
FEATURES=('date','season','holiday','weekday','workingday','weathersit','temp','atemp','hum','windspeed')
def freeze(path):
 b=raw(path)
 with zipfile.ZipFile(io.BytesIO(b)) as z:
  need(z.namelist().count('day.csv')==1,'ARCHIVE_MEMBER')
  data=z.read('day.csv')
 rows=[]
 for i,r in enumerate(csv.DictReader(io.StringIO(data.decode('utf-8-sig')))):
  d=str(date(2011,1,1)+timedelta(days=i))
  need(r['dteday']==d,'NONCONTIGUOUS_DATE')
  v={'id':sha(('UCI275:'+d).encode()),'date':d}
  for k in FEATURES[1:6]:v[k]=int(r[k])
  for k in FEATURES[6:]:v[k]=float(r[k])
  v['cnt']=int(r['cnt'])
  need(v['cnt']==int(r['casual'])+int(r['registered']),'TARGET_COMPONENT_INTEGRITY')
  need(v['cnt']>=0 and all(math.isfinite(v[k]) for k in FEATURES[6:]),'DATA_RANGE')
  rows.append(v)
 need(len(rows)==731 and rows[-1]['date']=='2012-12-31','SOURCE_ROWS')
 charge=[r for r in rows if r['date']<='2012-09-30'];held=rows[len(charge):]
 need(len(charge)==639 and len(held)==92 and len({r['id'] for r in rows})==731,'SPLIT')
 write('public/charge.json',{'schema':'NIMB_R2_CROSSFIT_CHARGE_V1','source_sha256':sha(b),'rows':charge})
 write('public/queries.json',{'schema':'NIMB_R2_CROSSFIT_QUERY_V1','rows':[{k:v for k,v in r.items() if k!='cnt'} for r in held]})
 t={'schema':'NIMB_R2_CROSSFIT_TRUTH_V1','candidate':CANDIDATE,'source_url':SOURCE,'doi':'10.24432/C5W894','license':'CC BY 4.0','source_sha256':sha(b),'daily_csv_sha256':sha(data),'charge_sha256':sha(raw('public/charge.json')),'query_sha256':sha(raw('public/queries.json')),'rows':held,'source_rows':731,'train':547,'validation':92,'holdout':92,'cutoffs':['2012-06-30','2012-09-30','2012-12-31'],'novelty_scope':'historical unseen dates; observed weather, not genuine future forecasting or independent field replication'}
 write('truth/truth.json',t)
 print('FROZEN_CROSSFIT',json.dumps({k:v for k,v in t.items() if k!='rows'},sort_keys=True))
 print('SEALED_TRUTH_SHA256',sha(raw('truth/truth.json')))
def expected_trace(n):
 start=n*2//5;bounds=[start+(n-start)*i//4 for i in range(5)]
 d=lambda i:str(date(2011,1,1)+timedelta(days=i))
 return [{'train_n':a,'train_end':d(a-1),'test_start':d(a),'test_end':d(b-1),'test_n':b-a} for a,b in zip(bounds,bounds[1:])]
def blind():
 rows=[read('candidate/AFTERGLOW.json'),read('candidate/CONTROL.json')]
 need([r['arm'] for r in rows]==['AFTERGLOW','CONTROL'],'ARM_ORDER')
 for r in rows:
  need(r['schema']=='NIMB_R2_CROSSFIT_OUTPUT_V1' and r['native_admission'] is False and 1<=r['fit_count']<=20 and math.isfinite(r['cpu_s']) and r['cpu_s']>=0,'OUTPUT_SCOPE')
  need(all(math.isfinite(x['estimate']) for x in r['predictions']+r['claims']),'FINITE_ESTIMATE')
 need(rows[0]['charge_sha256']==rows[1]['charge_sha256'] and rows[0]['query_sha256']==rows[1]['query_sha256'],'INPUT_PARITY')
 need(rows[0]['fold_trace']=={'validation_fit':expected_trace(547),'final_fit':expected_trace(639)} and rows[1]['fold_trace']=={'validation_fit':[],'final_fit':[]},'OOF_TRACE')
 swap=secrets.randbelow(2)
 def neutral(r):return {k:r[k] for k in ('predictions','claims')}
 packet={'schema':'NIMB_R2_CROSSFIT_BLIND_V1','candidate':CANDIDATE,'charge_sha256':rows[0]['charge_sha256'],'query_sha256':rows[0]['query_sha256'],'A':neutral(rows[swap]),'B':neutral(rows[1-swap])}
 write('packet/packet.json',packet)
 mapping={'candidate':CANDIDATE,'packet_sha256':sha(raw('packet/packet.json')),'nonce':secrets.token_hex(32),'treatment':'B' if swap else 'A','metrics':{r['arm']:{k:r[k] for k in ('fit_count','cpu_s','validation_mae','selection','fold_trace')} for r in rows}}
 write('mapping/mapping.json',mapping)
 write('packet/commitment.json',{'packet_sha256':mapping['packet_sha256'],'mapping_sha256':sha(raw('mapping/mapping.json')),'candidate':CANDIDATE})
 print('COMMITMENT_SHA256',sha(raw('packet/commitment.json')))
def expected_claims(rows,values):
 out=[]
 for month in sorted({r['date'][:7] for r in rows}):
  group=[r for r in rows if r['date'].startswith(month)]
  mean=lambda rs:sum(values[r['id']] for r in rs)/len(rs)
  out.append({'kind':'MONTH_MEAN','month':month,'n':len(group),'estimate':mean(group)})
  a=[r for r in group if r['workingday']==1];b=[r for r in group if r['workingday']==0]
  if min(len(a),len(b))>=5:out.append({'kind':'WORKDAY_CONTRAST','month':month,'estimate':mean(a)-mean(b)})
 return out
def score(arm,rows):
 ids=[r['id'] for r in rows]; ps=arm['predictions'];need([r['id'] for r in ps]==ids,'ROW_COVERAGE')
 p={r['id']:r['estimate'] for r in ps}; actual={r['id']:r['cnt'] for r in rows}
 need(all(math.isfinite(v) for v in p.values()),'BAD_PREDICTION')
 expected=expected_claims(rows,p); observed=arm['claims']; actual_claims=expected_claims(rows,actual)
 need(len(expected)==len(observed)==len(actual_claims)>0,'CLAIM_COVERAGE')
 verified=[];errors=[];blocks={}
 for r in rows:
  e=abs(p[r['id']]-actual[r['id']]);errors.append(e);group=str(date.fromisoformat(r['date']).isocalendar()[:2]);blocks[group]=blocks.get(group,0)+e
 for o,e,t in zip(observed,expected,actual_claims):
  need({k:v for k,v in o.items() if k!='estimate'}=={k:v for k,v in e.items() if k!='estimate'} and abs(o['estimate']-e['estimate'])<1e-7,'UNBOUND_CLAIM')
  error=abs(o['estimate']-t['estimate']);tol=500 if o['kind']=='MONTH_MEAN' else 750
  verified.append({'claim':o,'observed':t['estimate'],'error':error,'tolerance':tol,'verified':error<=tol})
 return {'n':len(rows),'mae':sum(errors)/len(errors),'rmse':math.sqrt(sum(e*e for e in errors)/len(errors)),'novel_correct_within_500':sum(e<=500 for e in errors),'group_or_contrast_verified':sum(r['verified'] for r in verified),'claim_count':len(verified),'claims':verified,'block_absolute_errors':blocks}
def grade():
 p=read('packet/packet.json');c=read('packet/commitment.json');t=read('truth/truth.json')
 need(c['packet_sha256']==sha(raw('packet/packet.json')) and p['candidate']==c['candidate']==t['candidate']==CANDIDATE and p['charge_sha256']==t['charge_sha256'] and p['query_sha256']==t['query_sha256'],'GRADE_BINDING')
 g={'schema':'NIMB_R2_CROSSFIT_SEALED_GRADES_V1','candidate':CANDIDATE,'packet_sha256':c['packet_sha256'],'commitment_sha256':sha(raw('packet/commitment.json')),'truth_sha256':sha(raw('truth/truth.json')),'scores':{a:score(p[a],t['rows']) for a in ('A','B')},'native_admission':False}
 write('grades/grades.json',g);print('SEALED_GRADES_SHA256',sha(raw('grades/grades.json')))
def reveal():
 c=read('packet/commitment.json');m=read('mapping/mapping.json');g=read('grades/grades.json')
 need(c['mapping_sha256']==sha(raw('mapping/mapping.json')) and c['packet_sha256']==m['packet_sha256']==g['packet_sha256']==sha(raw('packet/packet.json')) and g['commitment_sha256']==sha(raw('packet/commitment.json')) and m['candidate']==g['candidate']==CANDIDATE and m['treatment'] in ('A','B'),'REVEAL_BINDING')
 t=g['scores'][m['treatment']];b=g['scores']['B' if m['treatment']=='A' else 'A']
 blocks=t['block_absolute_errors'];need(set(blocks)==set(b['block_absolute_errors']),'BLOCK_PARITY')
 ds=[b['block_absolute_errors'][k]-blocks[k] for k in sorted(blocks)]
 observed=sum(ds)
 p=sum(sum(v*s for v,s in zip(ds,signs))>=observed-1e-9 for signs in itertools.product((-1,1),repeat=len(ds)))/2**len(ds)
 reduction=1-t['mae']/b['mae'] if b['mae']>0 else 0.
 gates={'mae_reduction_at_least_5pct':reduction>=.05,'more_correct_novel_holdout_predictions':t['novel_correct_within_500']>b['novel_correct_within_500'],'more_verified_group_claims':t['group_or_contrast_verified']>b['group_or_contrast_verified'],'paired_block_sign_flip_p_le_0025':p<=.025}
 out={'schema':'NIMB_R2_CROSSFIT_INDEPENDENT_EXAM_V1','status':'HOLD_FULL_SCIENTIFIC_ADMISSION','source_url':SOURCE,'candidate':CANDIDATE,'run_id':os.environ['GITHUB_RUN_ID'],'sealed_grades_sha256':sha(raw('grades/grades.json')),'commitment_sha256':sha(raw('packet/commitment.json')),'mapping':m['treatment'],'AFTERGLOW':t,'CONTROL':b,'metrics':m['metrics'],'mae_reduction':reduction,'block_sign_flip_p':p,'blocks':len(ds),'quality_gates':gates,'operational_quality_advantage':all(gates.values()),'crossfit_selected':m['metrics']['AFTERGLOW']['selection']['weight']>0,'scientific_novelty':'NOT_ESTABLISHED_PREDICTIVE_HYPOTHESES_ONLY','replication':'HOLD_SINGLE_HISTORICAL_QUARTER','survive':'HOLD','maat':'HOLD','native_admission':False,'scientific_pass':False}
 write('result/result.json',out)
 print('CROSSFIT_RESULT',json.dumps(out,sort_keys=True))
if __name__=='__main__':
 cmd=sys.argv[1]
 if cmd=='freeze': freeze(sys.argv[2])
 elif cmd=='blind':blind()
 elif cmd=='grade':grade()
 elif cmd=='reveal':reveal()
 else:raise RuntimeError('INVALID_PHASE')
