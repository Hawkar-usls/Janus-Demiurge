"""Independent PUM air-quality examiner; no candidate imports or outcome tuning."""
import csv,io,itertools,math,os,secrets,sys,json,zipfile
from datetime import date,datetime,timedelta
from nimb_r2_graph_independent_exam import sha,raw,read,write,need
SOURCE='https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip'
CANDIDATE='3ac7375ed24204f3775d412dc19eefae4add7783'
FEATURES=('date','hour','dew','temp','pressure','wind','wind_speed','snow_hours','rain_hours')
ACTIONS=(-60.,-30.,-15.,-5.,5.,15.,30.,60.)
def group(r):return 4*int(date.fromisoformat(r['date']).weekday()>=5)+r['hour']//6
def freeze(path):
 b=raw(path)
 with zipfile.ZipFile(io.BytesIO(b)) as z:
  name='PRSA_data_2010.1.1-2014.12.31.csv'
  need(z.namelist().count(name)==1,'ARCHIVE_MEMBER');data=z.read(name)
 f=csv.DictReader(io.StringIO(data.decode('utf-8-sig')))
 need(f.fieldnames==['No','year','month','day','hour','pm2.5','DEWP','TEMP','PRES','cbwd','Iws','Is','Ir'],'SOURCE_HEADER')
 rows=[];count=outside=missing_y=missing_x=0
 for i,r in enumerate(f):
  dt=datetime(int(r['year']),int(r['month']),int(r['day']),int(r['hour']))
  need(dt==datetime(2010,1,1)+timedelta(hours=i) and int(r['No'])==i+1,'CONTIGUOUS_TIME')
  count+=1;d=str(dt.date());h=dt.hour
  if not '2013-01-01'<=d<='2014-09-30':outside+=1;continue
  try:y=float(r['pm2.5'])
  except (ValueError,TypeError):missing_y+=1;continue
  if not math.isfinite(y) or y<0:missing_y+=1;continue
  try:vals=[float(r[k]) for k in ('DEWP','TEMP','PRES','Iws','Is','Ir')]
  except (ValueError,TypeError):missing_x+=1;continue
  if not all(math.isfinite(v) for v in vals) or min(vals[3:])<0 or r['cbwd'] not in ('NW','NE','SE','cv'):missing_x+=1;continue
  v={'id':sha(('UCI381:'+d+':'+str(h)).encode()),'date':d,'hour':h,'dew':vals[0],'temp':vals[1],'pressure':vals[2],'wind':r['cbwd'],'wind_speed':vals[3],'snow_hours':vals[4],'rain_hours':vals[5],'cnt':y}
  rows.append(v)
 need(count==43824 and count==outside+missing_y+missing_x+len(rows) and len({r['id'] for r in rows})==len(rows),'SOURCE_ROWS')
 charge=[r for r in rows if r['date']<='2014-06-30'];held=rows[len(charge):]
 train=sum(r['date']<='2013-12-31' for r in charge);sel=sum('2014-01-01'<=r['date']<='2014-02-28' for r in charge);conf=sum('2014-03-01'<=r['date']<='2014-04-30' for r in charge);cal=len(charge)-train-sel-conf
 need(min(train,sel,conf,cal,len(held))>=384 and all(r['date']>='2014-07-01' for r in held),'SPLIT')
 write('public/charge.json',{'schema':'NIMB_R2_PUM_CHARGE_V1','source_sha256':sha(b),'rows':charge})
 write('public/queries.json',{'schema':'NIMB_R2_PUM_QUERY_V1','rows':[{k:v for k,v in r.items() if k!='cnt'} for r in held]})
 t={'schema':'NIMB_R2_PUM_TRUTH_V1','candidate':CANDIDATE,'source_url':SOURCE,'doi':'10.24432/C5JS49','license':'CC BY 4.0','source_sha256':sha(b),'source_csv_sha256':sha(data),'charge_sha256':sha(raw('public/charge.json')),'query_sha256':sha(raw('public/queries.json')),'rows':held,'source_rows':count,'excluded_outside_window':outside,'excluded_missing_target':missing_y,'excluded_missing_inputs':missing_x,'train':train,'selection':sel,'confirmation':conf,'calibration':cal,'holdout':len(held),'cutoffs':['2013-12-31','2014-02-28','2014-04-30','2014-06-30','2014-09-30'],'novelty_scope':'Distinct air quality domain, historical measured hours only; observed weather, no independent field replication'}
 write('truth/truth.json',t)
 print('FROZEN_PUM',json.dumps({k:v for k,v in t.items() if k!='rows'},sort_keys=True))
 print('SEALED_TRUTH_SHA256',sha(raw('truth/truth.json')))
def expected_trace(rows):
 tr=[r for r in rows if r['date']<='2013-12-31'];dates=sorted({r['date'] for r in tr});start=len(dates)*2//5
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
 tr=charge['rows'];trace=expected_trace(tr);cal=sum('2014-05-01'<=x['date']<='2014-06-30' for x in tr)
 need(r['fold_trace']==trace and r['memory_rows']==sum(x['test_n'] for x in trace) and r['calibration_rows']==cal,'OOF_TRACE')
 need(r['utility_fit_rows']==sum(x['test_n'] for x in trace[:3]) and r['utility_calibration_rows']==trace[-1]['test_n'] and r['utility_fit_end']==trace[-2]['test_end'] and r['utility_calibration_start']==trace[-1]['test_start'] and r['utility_fit_end']<r['utility_calibration_start'],'UTILITY_TIME_CUSTODY')
 stages=[([x for x in tr if '2014-01-01'<=x['date']<='2014-02-28'],r['selection_audit']),([x for x in tr if '2014-03-01'<=x['date']<='2014-04-30'],r['confirmation_audit'])]
 for xs,aa in stages:need([x['id'] for x in xs]==[z['id'] for z in aa],'AUDIT_COVERAGE')
 led=r['condition_ledger'];need([x['group'] for x in led]==list(range(8)),'REGIMES')
 admitted=[]
 for g,k in enumerate(led):
  opts=k['discovery_candidates'];need(len(opts)==8 and {(x['beta'],x['min_gain']) for x in opts}==set(itertools.product((.5,1.,1.645,2.),(0.,2.5))),'GRID')
  eligible=[o for o in opts if o['discovery']['relative_gain']>=.01 and o['discovery']['nonzero']>=32]
  chosen=min(eligible,key=lambda o:(o['discovery']['proposal_mae'],o['beta'],o['min_gain'])) if eligible else None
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
def verify_utility(r,q):
 need([z['id'] for z in r['utility_forecasts']]==[x['id'] for x in q['rows']],'UTILITY_COVERAGE')
 for z,a in zip(r['utility_forecasts'],r['query_audit']):
  need(z['base']==a['base'] and z['base']>=0,'UTILITY_BASE')
  need(all(len(z[k])==len(ACTIONS) for k in ('mean','lower','upper','mean_se')),'UTILITY_ACTION_COUNT')
  for off,m,l,h,s in zip(ACTIONS,z['mean'],z['lower'],z['upper'],z['mean_se']):
   lim=abs(max(0,z['base']+off)-z['base'])
   need(all(math.isfinite(v) for v in (m,l,h,s)) and -lim-1e-8<=l<=m<=h<=lim+1e-8 and s>=0,'UTILITY_BOUNDS')
def blind():
 rows=[read('candidate/AFTERGLOW.json'),read('candidate/CONTROL.json')]
 need([r['arm'] for r in rows]==['AFTERGLOW','CONTROL'],'ARM_ORDER')
 charge=read('public/charge.json');q=read('public/queries.json')
 for r in rows:
  need(r['schema']=='NIMB_R2_PUM_OUTPUT_V1' and r['native_admission'] is False and r['fit_count']==41 and math.isfinite(r['cpu_s']) and r['cpu_s']>=0,'OUTPUT_SCOPE')
  need(r['charge_sha256']==sha(raw('public/charge.json')) and r['query_sha256']==sha(raw('public/queries.json')),'FROZEN_INPUT')
  need(all(math.isfinite(x['estimate']) for x in r['predictions']+r['claims']),'FINITE_ESTIMATE')
  need(all(math.isfinite(x['lower']) and math.isfinite(x['upper']) and 0<=x['lower']<=x['estimate']<=x['upper'] for x in r['predictions']),'INTERVAL_SANITY')
  need(math.isfinite(r['interval_factor']) and r['interval_factor']>=0,'CALIBRATION_FACTOR')
  check_ledger(r,charge,q);verify_utility(r,q)
 need(rows[0]['condition_ledger']==rows[1]['condition_ledger'] and rows[0]['global_base_models']==rows[1]['global_base_models'] and rows[0]['selection_audit']==rows[1]['selection_audit'] and rows[0]['confirmation_audit']==rows[1]['confirmation_audit'],'STRONG_CONDITIONAL_CONTROL_PARITY')
 need([x['base'] for x in rows[0]['query_audit']]==[x['base'] for x in rows[1]['query_audit']]==[x['estimate'] for x in rows[1]['predictions']],'DIRECT_CONTROL_PARITY')
 swap=secrets.randbelow(2)
 def neutral(r):return {k:r[k] for k in ('predictions','claims','utility_forecasts')}
 packet={'schema':'NIMB_R2_PUM_BLIND_V1','candidate':CANDIDATE,'charge_sha256':rows[0]['charge_sha256'],'query_sha256':rows[0]['query_sha256'],'A':neutral(rows[swap]),'B':neutral(rows[1-swap])}
 write('packet/packet.json',packet)
 mapping={'candidate':CANDIDATE,'packet_sha256':sha(raw('packet/packet.json')),'nonce':secrets.token_hex(32),'treatment':'B' if swap else 'A','metrics':{r['arm']:{k:r[k] for k in ('fit_count','cpu_s','selection_mae','global_base_models','fold_trace','memory_rows','utility_fit_rows','utility_calibration_rows','utility_fit_end','utility_calibration_start','calibration_rows','interval_factor','corrected_query_count','admitted_groups')} for r in rows},'condition_ledger':[{k:v for k,v in z.items() if k!='discovery_candidates'} for z in rows[0]['condition_ledger']]}
 write('mapping/mapping.json',mapping)
 write('packet/commitment.json',{'packet_sha256':mapping['packet_sha256'],'mapping_sha256':sha(raw('mapping/mapping.json')),'candidate':CANDIDATE})
 print('COMMITMENT_SHA256',sha(raw('packet/commitment.json')))
def expected_claims(rows,values):
 out=[]
 for month in sorted({r['date'][:7] for r in rows}):
  group=[r for r in rows if r['date'].startswith(month)]
  mean=lambda rs:sum(values[r['id']] for r in rs)/len(rs)
  out.append({'kind':'MONTH_MEAN','month':month,'n':len(group),'estimate':mean(group)})
  a=[r for r in group if date.fromisoformat(r['date']).weekday()<5]
  b=[r for r in group if date.fromisoformat(r['date']).weekday()>=5]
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
  error=abs(o['estimate']-t['estimate']);tol=15 if o['kind']=='MONTH_MEAN' else 20
  verified.append({'claim':o,'observed':t['estimate'],'error':error,'tolerance':tol,'verified':error<=tol})
 covered=[];width=[];interval_score=[]
 for z in ps:
  y=actual[z['id']];lo=z['lower'];hi=z['upper'];need(0<=lo<=z['estimate']<=hi and math.isfinite(hi),'INTERVAL')
  covered.append(lo<=y<=hi);width.append(hi-lo);interval_score.append(hi-lo+20*max(lo-y,y-hi,0))
 uf=arm['utility_forecasts'];need([z['id'] for z in uf]==ids,'UTILITY_ROWS')
 ue=[];uc=[];uw=[];uis=[];ue_by_action=[[] for _ in ACTIONS]
 for z in uf:
  y=actual[z['id']];b=z['base']
  for j,(off,m,l,h,s) in enumerate(zip(ACTIONS,z['mean'],z['lower'],z['upper'],z['mean_se'])):
   gain=abs(y-b)-abs(y-max(0,b+off));e=abs(gain-m)
   need(all(math.isfinite(v) for v in (gain,m,l,h,s)) and l<=m<=h,'UTILITY_INTERVAL')
   ue.append(e);ue_by_action[j].append(e);uc.append(l<=gain<=h);uw.append(h-l);uis.append(h-l+20*max(l-gain,gain-h,0))
 need(len(ue)==len(rows)*len(ACTIONS),'UTILITY_COUNT')
 return {'utility_forecast_count':len(ue),'utility_mae':sum(ue)/len(ue),'utility_mae_by_action':[sum(x)/len(x) for x in ue_by_action],'utility_interval_coverage':sum(uc)/len(uc),'utility_interval_width':sum(uw)/len(uw),'utility_interval_score':sum(uis)/len(uis),'interval_coverage':sum(covered)/len(covered),'mean_interval_width':sum(width)/len(width),'mean_interval_score':sum(interval_score)/len(interval_score),'n':len(rows),'mae':sum(errors)/len(errors),'rmse':math.sqrt(sum(e*e for e in errors)/len(errors)),'novel_correct_within_25':sum(e<=25 for e in errors),'group_or_contrast_verified':sum(r['verified'] for r in verified),'claim_count':len(verified),'claims':verified,'block_absolute_errors':blocks}
def grade():
 p=read('packet/packet.json');c=read('packet/commitment.json');t=read('truth/truth.json')
 need(c['packet_sha256']==sha(raw('packet/packet.json')) and p['candidate']==c['candidate']==t['candidate']==CANDIDATE and p['charge_sha256']==t['charge_sha256'] and p['query_sha256']==t['query_sha256'],'GRADE_BINDING')
 g={'schema':'NIMB_R2_PUM_SEALED_GRADES_V1','candidate':CANDIDATE,'packet_sha256':c['packet_sha256'],'commitment_sha256':sha(raw('packet/commitment.json')),'truth_sha256':sha(raw('truth/truth.json')),'scores':{a:score(p[a],t['rows']) for a in ('A','B')},'native_admission':False}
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
 ur=1-t['utility_mae']/b['utility_mae'] if b['utility_mae']>0 else 0.
 gates={'mae_reduction_at_least_5pct':reduction>=.05,'more_correct_novel_holdout_predictions':t['novel_correct_within_25']>b['novel_correct_within_25'],'more_verified_group_claims':t['group_or_contrast_verified']>b['group_or_contrast_verified'],'paired_block_sign_flip_p_le_001':p<=.01,'interval_coverage_ge_85pct':t['interval_coverage']>=.85,'coverage_noninferiority_3pp':t['interval_coverage']>=b['interval_coverage']-.03,'interval_score_noninferiority':t['mean_interval_score']<=b['mean_interval_score'],'nonzero_correction':m['metrics']['AFTERGLOW']['corrected_query_count']>0,'utility_mae_reduction_at_least_5pct':ur>=.05,'utility_interval_coverage_ge_85pct':t['utility_interval_coverage']>=.85,'utility_interval_score_noninferiority':t['utility_interval_score']<=b['utility_interval_score']}
 out={'schema':'NIMB_R2_PUM_INDEPENDENT_EXAM_V1','status':'HOLD_FULL_SCIENTIFIC_ADMISSION','source_url':SOURCE,'candidate':CANDIDATE,'run_id':os.environ['GITHUB_RUN_ID'],'sealed_grades_sha256':sha(raw('grades/grades.json')),'commitment_sha256':sha(raw('packet/commitment.json')),'mapping':m['treatment'],'AFTERGLOW':t,'CONTROL':b,'metrics':m['metrics'],'mae_reduction':reduction,'utility_mae_reduction':ur,'block_sign_flip_p':p,'blocks':len(ds),'quality_gates':gates,'operational_quality_advantage':all(gates.values()),'utility_correction_admitted':bool(m['metrics']['AFTERGLOW']['admitted_groups']),'condition_ledger':m['condition_ledger'],'uncertainty_scope':'empirical historical concentration and realized-utility coverage; day-block SE heuristic, not exchangeability guarantee','scientific_novelty':'NOT_ESTABLISHED_PREDICTIVE_HYPOTHESES_ONLY','replication':'HOLD_DISTINCT_DOMAIN_HISTORICAL_QUARTER','survive':'HOLD','maat':'HOLD','native_admission':False,'scientific_pass':False}
 write('result/result.json',out)
 print('PUM_RESULT',json.dumps(out,sort_keys=True))
if __name__=='__main__':
 cmd=sys.argv[1]
 if cmd=='freeze': freeze(sys.argv[2])
 elif cmd=='blind':blind()
 elif cmd=='grade':grade()
 elif cmd=='reveal':reveal()
 else:raise RuntimeError('INVALID_PHASE')
