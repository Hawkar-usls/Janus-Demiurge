"""Independent UC energy-demand examiner: actual raw hourly aggregates, no candidate imports."""
import csv,io,itertools,math,os,secrets,sys,json,zipfile,heapq
from datetime import date,datetime,timedelta
from nimb_r2_graph_independent_exam import sha,raw,read,write,need
SOURCE='https://archive.ics.uci.edu/static/public/849/power+consumption+of+tetouan+city.zip'
CANDIDATE='794b787284778d9dd94114641083667e8bdf516d'
FEATURES=('date','hour','temp','hum','wind','general','diffuse')
ACTIONS=(-4000.,-2000.,-1000.,-500.,500.,1000.,2000.,4000.)
def group(r):return 4*int(date.fromisoformat(r['date']).weekday()>=5)+r['hour']//6
def freeze(path):
 b=raw(path)
 with zipfile.ZipFile(io.BytesIO(b)) as z:
  name='Tetuan City power consumption.csv';need(z.namelist().count(name)==1,'ARCHIVE_MEMBER');data=z.read(name)
 f=csv.reader(io.StringIO(data.decode('utf-8-sig')));header=[' '.join(x.lower().split()) for x in next(f)]
 need(header==['datetime','temperature','humidity','wind speed','general diffuse flows','diffuse flows','zone 1 power consumption','zone 2 power consumption','zone 3 power consumption'],'SOURCE_HEADER')
 hours={};count=0
 for i,r in enumerate(f):
  need(len(r)==9,'ROW_SHAPE')
  try:dt=datetime.strptime(r[0],'%m/%d/%Y %H:%M')
  except ValueError:dt=datetime.strptime(r[0],'%m/%d/%Y %H:%M:%S')
  need(dt==datetime(2017,1,1)+timedelta(minutes=10*i),'CONTIGUOUS_TIME')
  count+=1;d=str(dt.date());h=dt.hour
  try:v=[float(r[k]) for k in range(1,7)]
  except (ValueError,TypeError):v=None
  if v is not None and (not all(math.isfinite(x) for x in v) or min(v[2:])<0):v=None
  hours.setdefault((d,h),[]).append(v)
 need(count==52416 and len(hours)*6==count and all(len(z)==6 for z in hours.values()),'SOURCE_ROWS')
 rows=[];outside=invalid=0
 for (d,h),vs in sorted(hours.items()):
  if not '2017-01-01'<=d<='2017-11-30':outside+=1;continue
  if any(v is None for v in vs):invalid+=1;continue
  means=[sum(v[k] for v in vs)/6 for k in range(6)]
  row={'id':sha(('UCI849:'+d+':'+str(h)).encode()),'date':d,'hour':h,**dict(zip(FEATURES[2:]+('cnt',),means))}
  rows.append(row)
 need(len(rows)+outside+invalid==len(hours) and len({r['id'] for r in rows})==len(rows),'HOURLY_CUSTODY')
 charge=[r for r in rows if r['date']<='2017-08-31'];held=rows[len(charge):]
 ranges=[('2017-01-01','2017-04-30'),('2017-05-01','2017-05-15'),('2017-05-16','2017-05-31'),('2017-06-01','2017-06-30'),('2017-07-01','2017-07-31'),('2017-08-01','2017-08-15'),('2017-08-16','2017-08-31')]
 ns=[sum(a<=r['date']<=b for r in charge) for a,b in ranges]
 need(sum(ns)==len(charge) and min(ns)>=240 and len(held)>=1000,'SPLIT')
 write('public/charge.json',{'schema':'NIMB_R2_UC_CHARGE_V1','source_sha256':sha(b),'rows':charge})
 write('public/queries.json',{'schema':'NIMB_R2_UC_QUERY_V1','rows':[{k:v for k,v in r.items() if k!='cnt'} for r in held]})
 t={'schema':'NIMB_R2_UC_TRUTH_V1','candidate':CANDIDATE,'source_url':SOURCE,'doi':'10.24432/C5B034','license':'CC BY 4.0','source_sha256':sha(b),'source_csv_sha256':sha(data),'charge_sha256':sha(raw('public/charge.json')),'query_sha256':sha(raw('public/queries.json')),'rows':held,'source_rows':count,'source_hours':len(hours),'excluded_outside_window_hours':outside,'excluded_invalid_hours':invalid,'train':ns[0],'direct_selection':ns[1],'utility_adaptation':ns[2],'selection':ns[3],'confirmation':ns[4],'utility_interval_calibration':ns[5],'concentration_interval_calibration':ns[6],'holdout':len(held),'cutoffs':[b for a,b in ranges]+['2017-11-30'],'novelty_scope':'Distinct measured power domain; six-reading hourly means, no invented observations, historical evaluation'}
 write('truth/truth.json',t)
 print('FROZEN_UC',json.dumps({k:v for k,v in t.items() if k!='rows'},sort_keys=True));print('SEALED_TRUTH_SHA256',sha(raw('truth/truth.json')))
def expected_trace(rows):
 tr=[r for r in rows if r['date']<='2017-04-30'];dates=sorted({r['date'] for r in tr});start=len(dates)*2//5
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
 tr=charge['rows'];trace=expected_trace(tr);cal=sum('2017-08-16'<=x['date']<='2017-08-31' for x in tr)
 need(r['fold_trace']==trace and r['memory_rows']==sum(x['test_n'] for x in trace) and r['calibration_rows']==cal,'OOF_TRACE')
 need(r['direct_selection_rows']==sum('2017-05-01'<=x['date']<='2017-05-15' for x in tr) and r['utility_adaptation_rows']==sum('2017-05-16'<=x['date']<='2017-05-31' for x in tr) and r['utility_interval_calibration_rows']==sum('2017-08-01'<=x['date']<='2017-08-15' for x in tr),'RECENT_CAL_TIME')
 need(r['utility_fit_rows']==sum(x['test_n'] for x in trace[:3]) and r['utility_calibration_rows']==trace[-1]['test_n'] and r['utility_fit_end']==trace[-2]['test_end'] and r['utility_calibration_start']==trace[-1]['test_start'] and r['utility_fit_end']<r['utility_calibration_start'],'UTILITY_TIME_CUSTODY')
 stages=[([x for x in tr if '2017-06-01'<=x['date']<='2017-06-30'],r['selection_audit']),([x for x in tr if '2017-07-01'<=x['date']<='2017-07-31'],r['confirmation_audit'])]
 for xs,aa in stages:need([x['id'] for x in xs]==[z['id'] for z in aa],'AUDIT_COVERAGE')
 led=r['condition_ledger'];need([x['group'] for x in led]==list(range(8)),'REGIMES')
 admitted=[]
 for g,k in enumerate(led):
  opts=k['discovery_candidates'];need(len(opts)==8 and {(x['beta'],x['min_gain']) for x in opts}==set(itertools.product((.5,1.,1.645,2.),(0.,250.))),'GRID')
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
  need(not changed or (z['group'] in admitted and not z['ood']),'FORBIDDEN_CORRECTION')
  count+=changed
 need(count==r['corrected_query_count'],'CORRECTION_COUNT')
def close(a,b):return math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-8)
def cq(xs):
 s=sorted(xs);need(len(s)>0,'EMPTY_CALIBRATION');return s[min(len(s)-1,math.ceil((len(s)+1)*.9)-1)]
def support_rows(r):
 h=r['hour'];b=2*math.pi*h/24
 return [r['temp'],r['hum'],r['wind'],math.log1p(r['general']),math.log1p(r['diffuse']),math.sin(b),math.cos(b),int(date.fromisoformat(r['date']).weekday()>=5)]
def ood_reference(charge,q):
 tr=charge['rows'];trace=expected_trace(tr);support=[support_rows(r) for r in tr if trace[0]['test_start']<=r['date']<=trace[2]['test_end']];n=len(support)
 mu=[math.fsum(x[j] for x in support)/n for j in range(8)];sd=[math.sqrt(math.fsum((x[j]-mu[j])**2 for x in support)/n) for j in range(8)];sd=[x if x>=1e-8 else 1. for x in sd]
 z=[tuple((v-m)/s for v,m,s in zip(x,mu,sd)) for x in support];lo=[min(x[j] for x in support) for j in range(5)];hi=[max(x[j] for x in support) for j in range(5)]
 def dist(r):
  x=support_rows(r);p=tuple((v-m)/s for v,m,s in zip(x,mu,sd))
  d=math.sqrt(heapq.nsmallest(32,(sum((a-b)**2 for a,b in zip(p,y)) for y in z))[-1])
  return d,any(x[j]<lo[j] or x[j]>hi[j] for j in range(5))
 adapt=[r for r in tr if '2017-05-16'<=r['date']<='2017-05-31'];ds=sorted(dist(r)[0] for r in adapt);k=.95*(len(ds)-1);i=int(k);limit=max(1e-9,ds[i]+(k-i)*(ds[min(i+1,len(ds)-1)]-ds[i]))
 allrows=[r for r in tr if '2017-06-01'<=r['date']<='2017-07-31']+q['rows'];out={}
 for r in allrows:
  d,ext=dist(r);out[r['id']]=(d,d>limit or ext)
 return limit,out
def verify_utility(r,q,charge,reference):
 limit,flags=reference;need(close(r['ood_distance_limit'],limit),'OOD_THRESHOLD')
 for stage in ('selection_audit','confirmation_audit','query_audit'):
  for z in r[stage]:
   need(z['ood']==flags[z['id']][1] and (not z['ood'] or close(z['proposal'],z['base'])),'OOD_VETO')
  # No target values from holdout are involved in support assessment.
  need(len({x['id'] for x in r[stage]})==len(r[stage]),'AUDIT_ID')
 ic=[x for x in charge['rows'] if '2017-08-01'<=x['date']<='2017-08-15'];ca=[x for x in charge['rows'] if '2017-08-16'<=x['date']<='2017-08-31']
 ia=r['utility_interval_calibration_audit'];caa=r['concentration_calibration_audit']
 need([x['id'] for x in ic]==[x['id'] for x in ia] and [x['id'] for x in ca]==[x['id'] for x in caa],'CALIBRATION_COVERAGE')
 scores=[]
 for x,z in zip(ic,ia):
  need(len(z['lower'])==len(z['upper'])==8,'CAL_ACTIONS')
  aa=[]
  for off,l,h in zip(ACTIONS,z['lower'],z['upper']):
   lim=abs(max(0,z['base']+off)-z['base']);gain=abs(x['cnt']-z['base'])-abs(x['cnt']-max(0,z['base']+off))
   need(-lim-1e-8<=l<=h<=lim+1e-8,'CAL_INTERVAL_BOUND')
   scale=max(1.,.1*lim,(h-l)/2);aa.append(max(0,l-gain,gain-h)/scale)
  scores.append(aa)
 baseq=[max(cq([s[j] for s in scores]),cq([s[j] for x,s in zip(ic,scores) if x['date']>='2017-08-09'])) for j in range(8)]
 factors=[]
 for g in range(8):
  ss=[s for x,s in zip(ic,scores) if group(x)==g]
  factors.append([max(baseq[j],cq([s[j] for s in ss])) for j in range(8)] if len(ss)>=24 else baseq)
 need(len(r['utility_interval_factors'])==8 and all(len(x)==8 for x in r['utility_interval_factors']) and all(close(a,b) for x,y in zip(factors,r['utility_interval_factors']) for a,b in zip(x,y)),'UTILITY_CAL_FACTOR')
 conc=[]
 for x,z in zip(ca,caa):need(z['scale']>=100 and math.isfinite(z['prediction']),'CONC_CAL_SCALE');conc.append(abs(x['cnt']-z['prediction'])/z['scale'])
 cf=max(cq(conc),cq([s for x,s in zip(ca,conc) if x['date']>='2017-08-25']));need(close(cf,r['interval_factor']),'CONC_CAL_FACTOR')
 need([z['id'] for z in r['utility_forecasts']]==[x['id'] for x in q['rows']] and len(r['query_concentration_scale'])==len(q['rows']),'UTILITY_COVERAGE')
 ocount=0
 for x,z,a,p,sc in zip(q['rows'],r['utility_forecasts'],r['query_audit'],r['predictions'],r['query_concentration_scale']):
  d,flag=flags[x['id']];future=(date.fromisoformat(x['date'])-date(2017,8,15)).days
  need(z['base']==a['base'] and z['base']>=0 and z['ood']==a['ood']==flag and close(z['distance'],d) and z['drift_days']==future,'UTILITY_OOD_BASE')
  ocount+=flag
  need(all(len(z[k])==len(ACTIONS) for k in ('mean','lower','upper','mean_se','pre_lower','pre_upper')),'UTILITY_ACTION_COUNT')
  infl=1+min(1.,future/90)+.25*min(1.,d/limit)
  for j,(off,m,l,h,s,pl,ph) in enumerate(zip(ACTIONS,z['mean'],z['lower'],z['upper'],z['mean_se'],z['pre_lower'],z['pre_upper'])):
   lim=abs(max(0,z['base']+off)-z['base']);need(all(math.isfinite(v) for v in (m,l,h,s,pl,ph)) and -lim-1e-8<=pl<=m<=ph<=lim+1e-8 and s>=0,'PRELIMINARY_UTILITY_BOUNDS')
   expand=factors[group(x)][j]*max(1.,.1*lim,(ph-pl)/2)*infl
   el=-lim if flag else min(m,max(-lim,pl-expand));eh=lim if flag else max(m,min(lim,ph+expand))
   need(close(l,el) and close(h,eh),'UTILITY_WIDENING')
  days=(date.fromisoformat(x['date'])-date(2017,8,31)).days;w=cf*sc*(1+min(.5,days/180))*(1.25 if flag else 1.)
  need(sc>=100 and close(p['lower'],max(0,p['estimate']-w)) and close(p['upper'],p['estimate']+w),'CONCENTRATION_WIDENING')
 need(ocount==r['ood_query_count'],'OOD_COUNT')
def blind():
 rows=[read('candidate/AFTERGLOW.json'),read('candidate/CONTROL.json')]
 need([r['arm'] for r in rows]==['AFTERGLOW','CONTROL'],'ARM_ORDER')
 charge=read('public/charge.json');q=read('public/queries.json');reference=ood_reference(charge,q)
 for r in rows:
  need(r['schema']=='NIMB_R2_UC_OUTPUT_V1' and r['native_admission'] is False and r['fit_count']==41 and math.isfinite(r['cpu_s']) and r['cpu_s']>=0,'OUTPUT_SCOPE')
  need(r['charge_sha256']==sha(raw('public/charge.json')) and r['query_sha256']==sha(raw('public/queries.json')),'FROZEN_INPUT')
  need(all(math.isfinite(x['estimate']) for x in r['predictions']+r['claims']),'FINITE_ESTIMATE')
  need(all(math.isfinite(x['lower']) and math.isfinite(x['upper']) and 0<=x['lower']<=x['estimate']<=x['upper'] for x in r['predictions']),'INTERVAL_SANITY')
  need(math.isfinite(r['interval_factor']) and r['interval_factor']>=0,'CALIBRATION_FACTOR')
  check_ledger(r,charge,q);verify_utility(r,q,charge,reference)
 need(rows[0]['condition_ledger']==rows[1]['condition_ledger'] and rows[0]['global_base_models']==rows[1]['global_base_models'] and rows[0]['selection_audit']==rows[1]['selection_audit'] and rows[0]['confirmation_audit']==rows[1]['confirmation_audit'],'STRONG_CONDITIONAL_CONTROL_PARITY')
 need([x['base'] for x in rows[0]['query_audit']]==[x['base'] for x in rows[1]['query_audit']]==[x['estimate'] for x in rows[1]['predictions']],'DIRECT_CONTROL_PARITY')
 swap=secrets.randbelow(2)
 def neutral(r):return {'predictions':r['predictions'],'claims':r['claims'],'utility_forecasts':[{k:z[k] for k in ('id','base','mean','lower','upper','mean_se','ood','distance','drift_days')} for z in r['utility_forecasts']]}
 packet={'schema':'NIMB_R2_UC_BLIND_V1','candidate':CANDIDATE,'charge_sha256':rows[0]['charge_sha256'],'query_sha256':rows[0]['query_sha256'],'A':neutral(rows[swap]),'B':neutral(rows[1-swap])}
 write('packet/packet.json',packet)
 mapping={'candidate':CANDIDATE,'packet_sha256':sha(raw('packet/packet.json')),'nonce':secrets.token_hex(32),'treatment':'B' if swap else 'A','metrics':{r['arm']:{k:r[k] for k in ('fit_count','cpu_s','selection_mae','global_base_models','fold_trace','memory_rows','utility_fit_rows','utility_calibration_rows','utility_fit_end','utility_calibration_start','direct_selection_rows','utility_adaptation_rows','utility_interval_calibration_rows','calibration_rows','utility_interval_factors','ood_distance_limit','ood_query_count','interval_factor','corrected_query_count','admitted_groups')} for r in rows},'condition_ledger':[{k:v for k,v in z.items() if k!='discovery_candidates'} for z in rows[0]['condition_ledger']]}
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
  error=abs(o['estimate']-t['estimate']);tol=1000 if o['kind']=='MONTH_MEAN' else 1500
  verified.append({'claim':o,'observed':t['estimate'],'error':error,'tolerance':tol,'verified':error<=tol})
 covered=[];width=[];interval_score=[]
 for z in ps:
  y=actual[z['id']];lo=z['lower'];hi=z['upper'];need(0<=lo<=z['estimate']<=hi and math.isfinite(hi),'INTERVAL')
  covered.append(lo<=y<=hi);width.append(hi-lo);interval_score.append(hi-lo+20*max(lo-y,y-hi,0))
 uf=arm['utility_forecasts'];need([z['id'] for z in uf]==ids,'UTILITY_ROWS')
 ue=[];uc=[];uw=[];uis=[];ue_by_action=[[] for _ in ACTIONS];strata={False:[],True:[]}
 for z in uf:
  y=actual[z['id']];b=z['base']
  for j,(off,m,l,h,s) in enumerate(zip(ACTIONS,z['mean'],z['lower'],z['upper'],z['mean_se'])):
   gain=abs(y-b)-abs(y-max(0,b+off));e=abs(gain-m)
   need(all(math.isfinite(v) for v in (gain,m,l,h,s)) and l<=m<=h,'UTILITY_INTERVAL')
   ue.append(e);ue_by_action[j].append(e);uc.append(l<=gain<=h);uw.append(h-l);uis.append(h-l+20*max(l-gain,gain-h,0));strata[z['ood']].append((e,l<=gain<=h,h-l,h-l+20*max(l-gain,gain-h,0)))
 need(len(ue)==len(rows)*len(ACTIONS),'UTILITY_COUNT')
 def stratum(flag):
  zz=strata[flag];n=len(zz)
  return {'forecasts':n,'hours':n//8,'mae':sum(z[0] for z in zz)/n if n else None,'coverage':sum(z[1] for z in zz)/n if n else None,'width':sum(z[2] for z in zz)/n if n else None,'interval_score':sum(z[3] for z in zz)/n if n else None}
 return {'utility_ood':stratum(True),'utility_known':stratum(False),'utility_forecast_count':len(ue),'utility_mae':sum(ue)/len(ue),'utility_mae_by_action':[sum(x)/len(x) for x in ue_by_action],'utility_interval_coverage':sum(uc)/len(uc),'utility_interval_width':sum(uw)/len(uw),'utility_interval_score':sum(uis)/len(uis),'interval_coverage':sum(covered)/len(covered),'mean_interval_width':sum(width)/len(width),'mean_interval_score':sum(interval_score)/len(interval_score),'n':len(rows),'mae':sum(errors)/len(errors),'rmse':math.sqrt(sum(e*e for e in errors)/len(errors)),'novel_correct_within_2000':sum(e<=2000 for e in errors),'group_or_contrast_verified':sum(r['verified'] for r in verified),'claim_count':len(verified),'claims':verified,'block_absolute_errors':blocks}
def grade():
 p=read('packet/packet.json');c=read('packet/commitment.json');t=read('truth/truth.json')
 need(c['packet_sha256']==sha(raw('packet/packet.json')) and p['candidate']==c['candidate']==t['candidate']==CANDIDATE and p['charge_sha256']==t['charge_sha256'] and p['query_sha256']==t['query_sha256'],'GRADE_BINDING')
 g={'schema':'NIMB_R2_UC_SEALED_GRADES_V1','candidate':CANDIDATE,'packet_sha256':c['packet_sha256'],'commitment_sha256':sha(raw('packet/commitment.json')),'truth_sha256':sha(raw('truth/truth.json')),'scores':{a:score(p[a],t['rows']) for a in ('A','B')},'native_admission':False}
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
 gates={'mae_reduction_at_least_5pct':reduction>=.05,'more_correct_novel_holdout_predictions':t['novel_correct_within_2000']>b['novel_correct_within_2000'],'more_verified_group_claims':t['group_or_contrast_verified']>b['group_or_contrast_verified'],'paired_block_sign_flip_p_le_000833':p<=1/120,'interval_coverage_ge_85pct':t['interval_coverage']>=.85,'coverage_noninferiority_3pp':t['interval_coverage']>=b['interval_coverage']-.03,'interval_score_noninferiority':t['mean_interval_score']<=b['mean_interval_score'],'nonzero_correction':m['metrics']['AFTERGLOW']['corrected_query_count']>0,'utility_mae_reduction_at_least_5pct':ur>=.05,'utility_interval_coverage_ge_85pct':t['utility_interval_coverage']>=.85,'utility_interval_score_noninferiority':t['utility_interval_score']<=b['utility_interval_score'],'utility_known_coverage_ge_85pct':t['utility_known']['coverage'] is not None and t['utility_known']['coverage']>=.85,'utility_ood_coverage_ge_85pct':t['utility_ood']['coverage'] is not None and t['utility_ood']['coverage']>=.85}
 out={'schema':'NIMB_R2_UC_INDEPENDENT_EXAM_V1','status':'HOLD_FULL_SCIENTIFIC_ADMISSION','source_url':SOURCE,'candidate':CANDIDATE,'run_id':os.environ['GITHUB_RUN_ID'],'sealed_grades_sha256':sha(raw('grades/grades.json')),'commitment_sha256':sha(raw('packet/commitment.json')),'mapping':m['treatment'],'AFTERGLOW':t,'CONTROL':b,'metrics':m['metrics'],'mae_reduction':reduction,'utility_mae_reduction':ur,'block_sign_flip_p':p,'blocks':len(ds),'quality_gates':gates,'operational_quality_advantage':all(gates.values()),'utility_correction_admitted':bool(m['metrics']['AFTERGLOW']['admitted_groups']),'condition_ledger':m['condition_ledger'],'uncertainty_scope':'empirical historical coverage and width by OOD status; full physical interval for OOD is conservative fallback, not accurate uncertainty estimation; no exchangeability guarantee','scientific_novelty':'NOT_ESTABLISHED_PREDICTIVE_HYPOTHESES_ONLY','replication':'HOLD_DISTINCT_DOMAIN_HISTORICAL_QUARTER','survive':'HOLD','maat':'HOLD','native_admission':False,'scientific_pass':False}
 write('result/result.json',out)
 print('UC_RESULT',json.dumps(out,sort_keys=True))
if __name__=='__main__':
 cmd=sys.argv[1]
 if cmd=='freeze': freeze(sys.argv[2])
 elif cmd=='blind':blind()
 elif cmd=='grade':grade()
 elif cmd=='reveal':reveal()
 else:raise RuntimeError('INVALID_PHASE')
