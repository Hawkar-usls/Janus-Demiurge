"""Independent AEM hourly demand examiner. Never imports candidate estimators."""
import csv,io,itertools,math,os,secrets,sys,json,zipfile
from datetime import date,datetime,timedelta
from nimb_r2_graph_independent_exam import sha,raw,read,write,need
SOURCE='https://archive.ics.uci.edu/static/public/560/seoul+bike+sharing+demand.zip'
CANDIDATE='6d9c7d80fab6ab22ebe52b09f3e811e043505552'
FEATURES=('date','hour','temp','hum','wind','visibility','dew','solar','rain','snow','holiday')
def freeze(path):
 b=raw(path)
 with zipfile.ZipFile(io.BytesIO(b)) as z:
  need(z.namelist().count('SeoulBikeData.csv')==1,'ARCHIVE_MEMBER')
  data=z.read('SeoulBikeData.csv')
 f=csv.reader(io.StringIO(data.decode('latin1')));header=next(f)
 expected=['Date','Rented Bike Count','Hour','Temperature','Humidity','Wind speed','Visibility','Dew point temperature','Solar Radiation','Rainfall','Snowfall','Seasons','Holiday','Functioning Day']
 need(len(header)==14 and all(a.strip().lower().startswith(k.lower()) for a,k in zip(header,expected)),'SOURCE_HEADER')
 rows=[];excluded=0;count=0
 for i,r in enumerate(f):
  need(len(r)==14,'ROW_SHAPE')
  d=datetime.strptime(r[0],'%d/%m/%Y').date();h=int(r[2])
  need(d==date(2017,12,1)+timedelta(days=i//24) and h==i%24,'NONCONTIGUOUS_HOUR')
  count+=1
  need(r[13] in ('Yes','No') and r[12] in ('Holiday','No Holiday'),'CATEGORIES')
  if r[13]=='No':
   excluded+=1;continue
  v={'id':sha(('UCI560:'+str(d)+':'+str(h)).encode()),'date':str(d),'hour':h,'cnt':int(r[1]),'holiday':int(r[12]=='Holiday')}
  for k,idx in zip(FEATURES[2:10],range(3,11)):v[k]=float(r[idx])
  need(v['cnt']>=0 and all(math.isfinite(v[k]) for k in FEATURES[2:10]),'DATA_RANGE')
  rows.append(v)
 need(count==8760 and len(rows)+excluded==count and len({r['id'] for r in rows})==len(rows),'SOURCE_ROWS')
 charge=[r for r in rows if r['date']<='2018-08-31'];held=rows[len(charge):]
 train=sum(r['date']<='2018-06-30' for r in charge);valid=sum('2018-07-01'<=r['date']<='2018-07-31' for r in charge);cal=len(charge)-train-valid
 need(min(train,valid,cal,len(held))>=192 and all(r['date']>='2018-09-01' for r in held),'SPLIT')
 write('public/charge.json',{'schema':'NIMB_R2_AEM_CHARGE_V1','source_sha256':sha(b),'rows':charge})
 write('public/queries.json',{'schema':'NIMB_R2_AEM_QUERY_V1','rows':[{k:v for k,v in r.items() if k!='cnt'} for r in held]})
 t={'schema':'NIMB_R2_AEM_TRUTH_V1','candidate':CANDIDATE,'source_url':SOURCE,'doi':'10.24432/C5F62R','license':'CC BY 4.0','source_sha256':sha(b),'source_csv_sha256':sha(data),'charge_sha256':sha(raw('public/charge.json')),'query_sha256':sha(raw('public/queries.json')),'rows':held,'source_rows':count,'excluded_nonfunctioning':excluded,'train':train,'selection':valid,'calibration':cal,'holdout':len(held),'cutoffs':['2018-06-30','2018-07-31','2018-08-31','2018-11-30'],'novelty_scope':'Historical unseen operational hours, distinct city/corpus; observed weather, no guaranteed forecasting or field replication'}
 write('truth/truth.json',t)
 print('FROZEN_AEM',json.dumps({k:v for k,v in t.items() if k!='rows'},sort_keys=True))
 print('SEALED_TRUTH_SHA256',sha(raw('truth/truth.json')))
def expected_trace(rows):
 tr=[r for r in rows if r['date']<='2018-06-30'];dates=sorted({r['date'] for r in tr});start=len(dates)*2//5
 bounds=[start+(len(dates)-start)*i//4 for i in range(5)]
 out=[]
 for a,b in zip(bounds,bounds[1:]):
  past=[r for r in tr if r['date']<dates[a]];test=[r for r in tr if dates[a]<=r['date']<=dates[b-1]]
  out.append({'train_end':past[-1]['date'],'test_start':dates[a],'test_end':dates[b-1],'train_n':len(past),'test_n':len(test)})
 return out
def blind():
 rows=[read('candidate/AFTERGLOW.json'),read('candidate/CONTROL.json')]
 need([r['arm'] for r in rows]==['AFTERGLOW','CONTROL'],'ARM_ORDER')
 for r in rows:
  need(r['schema']=='NIMB_R2_AEM_OUTPUT_V1' and r['native_admission'] is False and r['fit_count']==30 and math.isfinite(r['cpu_s']) and r['cpu_s']>=0,'OUTPUT_SCOPE')
  need(all(math.isfinite(x['estimate']) for x in r['predictions']+r['claims']),'FINITE_ESTIMATE')
 need(rows[0]['charge_sha256']==rows[1]['charge_sha256'] and rows[0]['query_sha256']==rows[1]['query_sha256'],'INPUT_PARITY')
 charge=read('public/charge.json');q=read('public/queries.json')
 need(rows[0]['charge_sha256']==sha(raw('public/charge.json')) and rows[0]['query_sha256']==sha(raw('public/queries.json')),'FROZEN_INPUT_BINDING')
 trace=expected_trace(charge['rows']);cal=sum('2018-08-01'<=r['date']<='2018-08-31' for r in charge['rows'])
 for r in rows:
  need(r['fold_trace']==trace and r['memory_rows']==sum(k['test_n'] for k in trace) and r['calibration_rows']==cal,'OOF_TRACE')
  need([x['id'] for x in r['predictions']]==[x['id'] for x in q['rows']],'QUERY_COVERAGE')
  need(all(math.isfinite(x['lower']) and math.isfinite(x['upper']) and 0<=x['lower']<=x['estimate']<=x['upper'] for x in r['predictions']),'INTERVAL_SANITY')
  need(math.isfinite(r['interval_factor']) and r['interval_factor']>=0,'CALIBRATION_FACTOR')
 need(rows[0]['selection']['base_models']==rows[1]['selection']['base_models'] and rows[0]['base_validation_mae']==rows[1]['base_validation_mae'],'STRONG_BASE_PARITY')
 need(rows[1]['selection']['weight']==0 and rows[1]['corrected_query_count']==0,'CONTROL_SCOPE')
 need(rows[0]['selection']['weight']==0 or rows[0]['validation_mae']<=.99*rows[0]['base_validation_mae'],'VALIDATION_GATE')
 swap=secrets.randbelow(2)
 def neutral(r):return {k:r[k] for k in ('predictions','claims')}
 packet={'schema':'NIMB_R2_AEM_BLIND_V1','candidate':CANDIDATE,'charge_sha256':rows[0]['charge_sha256'],'query_sha256':rows[0]['query_sha256'],'A':neutral(rows[swap]),'B':neutral(rows[1-swap])}
 write('packet/packet.json',packet)
 mapping={'candidate':CANDIDATE,'packet_sha256':sha(raw('packet/packet.json')),'nonce':secrets.token_hex(32),'treatment':'B' if swap else 'A','metrics':{r['arm']:{k:r[k] for k in ('fit_count','cpu_s','validation_mae','base_validation_mae','selection','fold_trace','memory_rows','calibration_rows','interval_factor','corrected_query_count','corrected_validation_count')} for r in rows}}
 write('mapping/mapping.json',mapping)
 write('packet/commitment.json',{'packet_sha256':mapping['packet_sha256'],'mapping_sha256':sha(raw('mapping/mapping.json')),'candidate':CANDIDATE})
 print('COMMITMENT_SHA256',sha(raw('packet/commitment.json')))
def expected_claims(rows,values):
 out=[]
 for month in sorted({r['date'][:7] for r in rows}):
  group=[r for r in rows if r['date'].startswith(month)]
  mean=lambda rs:sum(values[r['id']] for r in rs)/len(rs)
  out.append({'kind':'MONTH_MEAN','month':month,'n':len(group),'estimate':mean(group)})
  a=[r for r in group if date.fromisoformat(r['date']).weekday()<5 and not r['holiday']]
  b=[r for r in group if date.fromisoformat(r['date']).weekday()>=5 or r['holiday']]
  if min(len(a),len(b))>=24:out.append({'kind':'WORKDAY_CONTRAST','month':month,'estimate':mean(a)-mean(b)})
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
  error=abs(o['estimate']-t['estimate']);tol=100 if o['kind']=='MONTH_MEAN' else 150
  verified.append({'claim':o,'observed':t['estimate'],'error':error,'tolerance':tol,'verified':error<=tol})
 covered=[];width=[];interval_score=[]
 for z in ps:
  y=actual[z['id']];lo=z['lower'];hi=z['upper'];need(0<=lo<=z['estimate']<=hi and math.isfinite(hi),'INTERVAL')
  covered.append(lo<=y<=hi);width.append(hi-lo);interval_score.append(hi-lo+20*max(lo-y,y-hi,0))
 return {'interval_coverage':sum(covered)/len(covered),'mean_interval_width':sum(width)/len(width),'mean_interval_score':sum(interval_score)/len(interval_score),'n':len(rows),'mae':sum(errors)/len(errors),'rmse':math.sqrt(sum(e*e for e in errors)/len(errors)),'novel_correct_within_100':sum(e<=100 for e in errors),'group_or_contrast_verified':sum(r['verified'] for r in verified),'claim_count':len(verified),'claims':verified,'block_absolute_errors':blocks}
def grade():
 p=read('packet/packet.json');c=read('packet/commitment.json');t=read('truth/truth.json')
 need(c['packet_sha256']==sha(raw('packet/packet.json')) and p['candidate']==c['candidate']==t['candidate']==CANDIDATE and p['charge_sha256']==t['charge_sha256'] and p['query_sha256']==t['query_sha256'],'GRADE_BINDING')
 g={'schema':'NIMB_R2_AEM_SEALED_GRADES_V1','candidate':CANDIDATE,'packet_sha256':c['packet_sha256'],'commitment_sha256':sha(raw('packet/commitment.json')),'truth_sha256':sha(raw('truth/truth.json')),'scores':{a:score(p[a],t['rows']) for a in ('A','B')},'native_admission':False}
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
 gates={'mae_reduction_at_least_5pct':reduction>=.05,'more_correct_novel_holdout_predictions':t['novel_correct_within_100']>b['novel_correct_within_100'],'more_verified_group_claims':t['group_or_contrast_verified']>b['group_or_contrast_verified'],'paired_block_sign_flip_p_le_001667':p<=1/60,'interval_coverage_ge_85pct':t['interval_coverage']>=.85,'coverage_noninferiority_3pp':t['interval_coverage']>=b['interval_coverage']-.03,'interval_score_noninferiority':t['mean_interval_score']<=b['mean_interval_score'],'nonzero_correction':m['metrics']['AFTERGLOW']['corrected_query_count']>0}
 out={'schema':'NIMB_R2_AEM_INDEPENDENT_EXAM_V1','status':'HOLD_FULL_SCIENTIFIC_ADMISSION','source_url':SOURCE,'candidate':CANDIDATE,'run_id':os.environ['GITHUB_RUN_ID'],'sealed_grades_sha256':sha(raw('grades/grades.json')),'commitment_sha256':sha(raw('packet/commitment.json')),'mapping':m['treatment'],'AFTERGLOW':t,'CONTROL':b,'metrics':m['metrics'],'mae_reduction':reduction,'block_sign_flip_p':p,'blocks':len(ds),'quality_gates':gates,'operational_quality_advantage':all(gates.values()),'adaptive_correction_selected':m['metrics']['AFTERGLOW']['selection']['weight']>0,'uncertainty_scope':'empirical historical coverage, not exchangeability guarantee','scientific_novelty':'NOT_ESTABLISHED_PREDICTIVE_HYPOTHESES_ONLY','replication':'HOLD_DISTINCT_CITY_HISTORICAL_QUARTER','survive':'HOLD','maat':'HOLD','native_admission':False,'scientific_pass':False}
 write('result/result.json',out)
 print('AEM_RESULT',json.dumps(out,sort_keys=True))
if __name__=='__main__':
 cmd=sys.argv[1]
 if cmd=='freeze': freeze(sys.argv[2])
 elif cmd=='blind':blind()
 elif cmd=='grade':grade()
 elif cmd=='reveal':reveal()
 else:raise RuntimeError('INVALID_PHASE')
