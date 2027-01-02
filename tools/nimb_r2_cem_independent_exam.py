"""Independent CEM traffic-volume examiner. Never imports candidate estimators."""
import csv,io,itertools,math,os,secrets,sys,json,zipfile,gzip
from datetime import date,datetime
from nimb_r2_graph_independent_exam import sha,raw,read,write,need
SOURCE='https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip'
CANDIDATE='9caf2ac08a2748d6d4807d00410f7e68bd248740'
FEATURES=('date','hour','temp','rain','snow','clouds','weather','holiday')
def group(r):return 4*int(date.fromisoformat(r['date']).weekday()>=5 or r['holiday'])+r['hour']//6
def freeze(path):
 b=raw(path)
 with zipfile.ZipFile(io.BytesIO(b)) as z:
  names=[n for n in z.namelist() if n in ('Metro_Interstate_Traffic_Volume.csv.gz','Metro_Interstate_Traffic_Volume.csv')]
  need(len(names)==1,'ARCHIVE_MEMBER');data=z.read(names[0])
  if names[0].endswith('.gz'):data=gzip.decompress(data)
 f=csv.DictReader(io.StringIO(data.decode('utf-8-sig')))
 need(f.fieldnames==['holiday','temp','rain_1h','snow_1h','clouds_all','weather_main','weather_description','date_time','traffic_volume'],'SOURCE_HEADER')
 chosen={};count=outside=invalid=dup=0
 for r in f:
  count+=1;dt=datetime.strptime(r['date_time'],'%Y-%m-%d %H:%M:%S');d=str(dt.date());h=dt.hour
  need(dt.minute==0 and dt.second==0,'HOURLY')
  if not '2017-01-01'<=d<='2018-09-30':outside+=1;continue
  vals=[float(r[k]) for k in ('temp','rain_1h','snow_1h','clouds_all')]
  if not (all(math.isfinite(v) for v in vals) and 200<=vals[0]<=340 and 0<=vals[1]<=100 and 0<=vals[2]<=100 and 0<=vals[3]<=100 and r['weather_main']):invalid+=1;continue
  key=(d,h)
  if key in chosen:dup+=1;continue
  v={'id':sha(('UCI492:'+d+':'+str(h)).encode()),'date':d,'hour':h,'temp':vals[0],'rain':vals[1],'snow':vals[2],'clouds':vals[3],'weather':r['weather_main'],'holiday':int(r['holiday'] not in ('None','')),'cnt':int(r['traffic_volume'])}
  need(v['cnt']>=0,'TARGET_RANGE');chosen[key]=v
 rows=[chosen[k] for k in sorted(chosen)]
 need(count==48204 and count==outside+invalid+dup+len(rows) and len({r['id'] for r in rows})==len(rows),'SOURCE_ROWS')
 charge=[r for r in rows if r['date']<='2018-06-30'];held=rows[len(charge):]
 train=sum(r['date']<='2017-12-31' for r in charge);sel=sum('2018-01-01'<=r['date']<='2018-02-28' for r in charge);conf=sum('2018-03-01'<=r['date']<='2018-04-30' for r in charge);cal=len(charge)-train-sel-conf
 need(min(train,sel,conf,cal,len(held))>=384 and all(r['date']>='2018-07-01' for r in held),'SPLIT')
 write('public/charge.json',{'schema':'NIMB_R2_CEM_CHARGE_V1','source_sha256':sha(b),'rows':charge})
 write('public/queries.json',{'schema':'NIMB_R2_CEM_QUERY_V1','rows':[{k:v for k,v in r.items() if k!='cnt'} for r in held]})
 t={'schema':'NIMB_R2_CEM_TRUTH_V1','candidate':CANDIDATE,'source_url':SOURCE,'doi':'10.24432/C5X60B','license':'CC BY 4.0','source_sha256':sha(b),'source_csv_sha256':sha(data),'charge_sha256':sha(raw('public/charge.json')),'query_sha256':sha(raw('public/queries.json')),'rows':held,'source_rows':count,'excluded_outside_window':outside,'excluded_invalid_inputs':invalid,'excluded_duplicate_timestamps':dup,'train':train,'selection':sel,'confirmation':conf,'calibration':cal,'holdout':len(held),'cutoffs':['2017-12-31','2018-02-28','2018-04-30','2018-06-30','2018-09-30'],'novelty_scope':'Distinct traffic domain, historical unseen hours; observed weather, not independent field replication'}
 write('truth/truth.json',t)
 print('FROZEN_CEM',json.dumps({k:v for k,v in t.items() if k!='rows'},sort_keys=True))
 print('SEALED_TRUTH_SHA256',sha(raw('truth/truth.json')))
def expected_trace(rows):
 tr=[r for r in rows if r['date']<='2017-12-31'];dates=sorted({r['date'] for r in tr});start=len(dates)*2//5
 bounds=[start+(len(dates)-start)*i//4 for i in range(5)]
 out=[]
 for a,b in zip(bounds,bounds[1:]):
  past=[r for r in tr if r['date']<dates[a]];test=[r for r in tr if dates[a]<=r['date']<=dates[b-1]]
  out.append({'train_end':past[-1]['date'],'test_start':dates[a],'test_end':dates[b-1],'train_n':len(past),'test_n':len(test)})
 return out
def calc_evidence(rs,a):
 days={};berr=[];perr=[];nz=0
 for r,z in zip(rs,a):
  need(r['id']==z['id'] and group(r)==z['group'] and math.isfinite(z['base']) and math.isfinite(z['proposal']),'AUDIT_ROW')
  b=abs(r['cnt']-z['base']);p=abs(r['cnt']-z['proposal']);berr.append(b);perr.append(p);days[r['date']]=days.get(r['date'],0.)+b-p
  nz+=abs(z['proposal']-z['base'])>1e-9
 bm=sum(berr)/len(rs);pm=sum(perr)/len(rs);pos=sum(v>1e-9 for v in days.values());neg=sum(v< -1e-9 for v in days.values());n=pos+neg
 p=sum(math.comb(n,i) for i in range(pos,n+1))/2**n if n else 1.
 return {'n':len(rs),'base_mae':bm,'proposal_mae':pm,'relative_gain':1-pm/bm if bm>0 else 0.,'nonzero':nz,'day_blocks_nonzero':n,'one_sided_day_sign_p':p}
def same_metrics(a,b):return set(a)==set(b) and all(math.isclose(a[k],b[k],rel_tol=1e-9,abs_tol=1e-9) for k in a)
def check_ledger(r,charge,q):
 tr=charge['rows'];trace=expected_trace(tr);cal=sum('2018-05-01'<=x['date']<='2018-06-30' for x in tr)
 need(r['fold_trace']==trace and r['memory_rows']==sum(x['test_n'] for x in trace) and r['calibration_rows']==cal,'OOF_TRACE')
 stages=[([x for x in tr if '2018-01-01'<=x['date']<='2018-02-28'],r['selection_audit']),([x for x in tr if '2018-03-01'<=x['date']<='2018-04-30'],r['confirmation_audit'])]
 for xs,aa in stages:need([x['id'] for x in xs]==[z['id'] for z in aa],'AUDIT_COVERAGE')
 led=r['condition_ledger'];need([x['group'] for x in led]==list(range(8)),'REGIMES')
 admitted=[]
 for g,k in enumerate(led):
  opts=k['discovery_candidates'];need(len(opts)==8 and {(x['k'],x['weight'],x['agreement_min']) for x in opts}==set(itertools.product((96,192),(.5,1.),(.65,.75))),'GRID')
  eligible=[o for o in opts if o['discovery']['relative_gain']>=.01 and o['discovery']['nonzero']>=32]
  chosen=min(eligible,key=lambda o:(o['discovery']['proposal_mae'],o['k'],o['weight'],o['agreement_min'])) if eligible else None
  need(k['selected']==chosen,'SELECTION_GRID')
  es=[]
  for xs,aa in stages:
   rs=[x for x in xs if group(x)==g];audit=[z for z in aa if z['group']==g]
   es.append(calc_evidence(rs,audit))
  if chosen is None:
   need(es[0]['nonzero']==es[1]['nonzero']==0 and k['confirmation'] is None and not k['admit'],'ABSTAIN_SCOPE')
  else:
   need(same_metrics(chosen['discovery'],es[0]) and same_metrics(k['confirmation'],es[1]),'RECOMPUTED_GATE_EVIDENCE')
   e=es[1];admit=e['relative_gain']>=.01 and e['nonzero']>=32 and e['day_blocks_nonzero']>=10 and e['one_sided_day_sign_p']<=.05/8
   need(k['admit']==admit,'CONFIRMATION_GATE')
  if k['admit'] and r['arm']=='AFTERGLOW':admitted.append(g)
 need(r['admitted_groups']==admitted,'ADMITTED_GROUPS')
 need([x['id'] for x in r['predictions']]==[x['id'] for x in q['rows']]==[x['id'] for x in r['query_audit']],'QUERY_COVERAGE')
 count=0
 for x,z,p in zip(q['rows'],r['query_audit'],r['predictions']):
  need(z['group']==group(x) and z['proposal']==p['estimate'] and math.isfinite(z['base']),'QUERY_AUDIT')
  changed=abs(z['proposal']-z['base'])>1e-9
  need(not changed or z['group'] in admitted,'FORBIDDEN_CORRECTION')
  count+=changed
 need(count==r['corrected_query_count'],'CORRECTION_COUNT')
def blind():
 rows=[read('candidate/AFTERGLOW.json'),read('candidate/CONTROL.json')]
 need([r['arm'] for r in rows]==['AFTERGLOW','CONTROL'],'ARM_ORDER')
 charge=read('public/charge.json');q=read('public/queries.json')
 for r in rows:
  need(r['schema']=='NIMB_R2_CEM_OUTPUT_V1' and r['native_admission'] is False and r['fit_count']==30 and math.isfinite(r['cpu_s']) and r['cpu_s']>=0,'OUTPUT_SCOPE')
  need(r['charge_sha256']==sha(raw('public/charge.json')) and r['query_sha256']==sha(raw('public/queries.json')),'FROZEN_INPUT')
  need(all(math.isfinite(x['estimate']) for x in r['predictions']+r['claims']),'FINITE_ESTIMATE')
  need(all(math.isfinite(x['lower']) and math.isfinite(x['upper']) and 0<=x['lower']<=x['estimate']<=x['upper'] for x in r['predictions']),'INTERVAL_SANITY')
  need(math.isfinite(r['interval_factor']) and r['interval_factor']>=0,'CALIBRATION_FACTOR')
  check_ledger(r,charge,q)
 need(rows[0]['condition_ledger']==rows[1]['condition_ledger'] and rows[0]['global_base_models']==rows[1]['global_base_models'] and rows[0]['selection_audit']==rows[1]['selection_audit'] and rows[0]['confirmation_audit']==rows[1]['confirmation_audit'],'STRONG_CONDITIONAL_CONTROL_PARITY')
 need([x['base'] for x in rows[0]['query_audit']]==[x['base'] for x in rows[1]['query_audit']]==[x['estimate'] for x in rows[1]['predictions']],'DIRECT_CONTROL_PARITY')
 swap=secrets.randbelow(2)
 def neutral(r):return {k:r[k] for k in ('predictions','claims')}
 packet={'schema':'NIMB_R2_CEM_BLIND_V1','candidate':CANDIDATE,'charge_sha256':rows[0]['charge_sha256'],'query_sha256':rows[0]['query_sha256'],'A':neutral(rows[swap]),'B':neutral(rows[1-swap])}
 write('packet/packet.json',packet)
 mapping={'candidate':CANDIDATE,'packet_sha256':sha(raw('packet/packet.json')),'nonce':secrets.token_hex(32),'treatment':'B' if swap else 'A','metrics':{r['arm']:{k:r[k] for k in ('fit_count','cpu_s','selection_mae','global_base_models','fold_trace','memory_rows','calibration_rows','interval_factor','corrected_query_count','admitted_groups')} for r in rows},'condition_ledger':[{k:v for k,v in z.items() if k!='discovery_candidates'} for z in rows[0]['condition_ledger']]}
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
  error=abs(o['estimate']-t['estimate']);tol=200 if o['kind']=='MONTH_MEAN' else 300
  verified.append({'claim':o,'observed':t['estimate'],'error':error,'tolerance':tol,'verified':error<=tol})
 covered=[];width=[];interval_score=[]
 for z in ps:
  y=actual[z['id']];lo=z['lower'];hi=z['upper'];need(0<=lo<=z['estimate']<=hi and math.isfinite(hi),'INTERVAL')
  covered.append(lo<=y<=hi);width.append(hi-lo);interval_score.append(hi-lo+20*max(lo-y,y-hi,0))
 return {'interval_coverage':sum(covered)/len(covered),'mean_interval_width':sum(width)/len(width),'mean_interval_score':sum(interval_score)/len(interval_score),'n':len(rows),'mae':sum(errors)/len(errors),'rmse':math.sqrt(sum(e*e for e in errors)/len(errors)),'novel_correct_within_200':sum(e<=200 for e in errors),'group_or_contrast_verified':sum(r['verified'] for r in verified),'claim_count':len(verified),'claims':verified,'block_absolute_errors':blocks}
def grade():
 p=read('packet/packet.json');c=read('packet/commitment.json');t=read('truth/truth.json')
 need(c['packet_sha256']==sha(raw('packet/packet.json')) and p['candidate']==c['candidate']==t['candidate']==CANDIDATE and p['charge_sha256']==t['charge_sha256'] and p['query_sha256']==t['query_sha256'],'GRADE_BINDING')
 g={'schema':'NIMB_R2_CEM_SEALED_GRADES_V1','candidate':CANDIDATE,'packet_sha256':c['packet_sha256'],'commitment_sha256':sha(raw('packet/commitment.json')),'truth_sha256':sha(raw('truth/truth.json')),'scores':{a:score(p[a],t['rows']) for a in ('A','B')},'native_admission':False}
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
 gates={'mae_reduction_at_least_5pct':reduction>=.05,'more_correct_novel_holdout_predictions':t['novel_correct_within_200']>b['novel_correct_within_200'],'more_verified_group_claims':t['group_or_contrast_verified']>b['group_or_contrast_verified'],'paired_block_sign_flip_p_le_00125':p<=.0125,'interval_coverage_ge_85pct':t['interval_coverage']>=.85,'coverage_noninferiority_3pp':t['interval_coverage']>=b['interval_coverage']-.03,'interval_score_noninferiority':t['mean_interval_score']<=b['mean_interval_score'],'nonzero_correction':m['metrics']['AFTERGLOW']['corrected_query_count']>0}
 out={'schema':'NIMB_R2_CEM_INDEPENDENT_EXAM_V1','status':'HOLD_FULL_SCIENTIFIC_ADMISSION','source_url':SOURCE,'candidate':CANDIDATE,'run_id':os.environ['GITHUB_RUN_ID'],'sealed_grades_sha256':sha(raw('grades/grades.json')),'commitment_sha256':sha(raw('packet/commitment.json')),'mapping':m['treatment'],'AFTERGLOW':t,'CONTROL':b,'metrics':m['metrics'],'mae_reduction':reduction,'block_sign_flip_p':p,'blocks':len(ds),'quality_gates':gates,'operational_quality_advantage':all(gates.values()),'conditional_correction_admitted':bool(m['metrics']['AFTERGLOW']['admitted_groups']),'condition_ledger':m['condition_ledger'],'uncertainty_scope':'empirical historical coverage, not exchangeability guarantee','scientific_novelty':'NOT_ESTABLISHED_PREDICTIVE_HYPOTHESES_ONLY','replication':'HOLD_DISTINCT_DOMAIN_HISTORICAL_QUARTER','survive':'HOLD','maat':'HOLD','native_admission':False,'scientific_pass':False}
 write('result/result.json',out)
 print('CEM_RESULT',json.dumps(out,sort_keys=True))
if __name__=='__main__':
 cmd=sys.argv[1]
 if cmd=='freeze': freeze(sys.argv[2])
 elif cmd=='blind':blind()
 elif cmd=='grade':grade()
 elif cmd=='reveal':reveal()
 else:raise RuntimeError('INVALID_PHASE')
