"""Independent examiner of frozen real field measurements; no candidate imports."""
import csv, io, itertools, math, os, secrets, sys, json, hashlib
from pathlib import Path
from nimb_r2_graph_independent_exam import sha,raw,read,write,need
SOURCE='8957207b78d6ccd1b4654a9dd9c9041b657478ab'
BLOB='25b46d384bf81f8399188500ea54917bb49d8890'
CANDIDATE='14549cf610d2905ae61f2fba45ab233a5666508a'
FEATURES=('species','island','bill_length_mm','bill_depth_mm','flipper_length_mm','sex')
def feature_id(r):return sha(json.dumps([r[k] for k in FEATURES],separators=(',',':')).encode())
def freeze(path):
 b=raw(path)
 need(hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==BLOB,'SOURCE_GIT_BLOB')
 rows=[];missing=0
 for i,r in enumerate(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))),2):
  try:
   year=int(r['year']); nums=[float(r[k]) for k in FEATURES[2:5]]; y=float(r['body_mass_g'])
   sex=r['sex'].lower()
   if sex not in ('male','female') or not all(math.isfinite(x) and x>0 for x in nums+[y]) or not r['species'] or not r['island']:raise ValueError()
  except (ValueError,TypeError):
   missing+=1;continue
  need(year in (2007,2008,2009),'YEAR')
  v={'id':sha(f'{SOURCE}:{i}'.encode()),'year':year,'species':r['species'],'island':r['island'],'bill_length_mm':nums[0],'bill_depth_mm':nums[1],'flipper_length_mm':nums[2],'sex':sex,'mass_g':y}
  rows.append(v)
 train=[x for x in rows if x['year']<2009]; held_all=[x for x in rows if x['year']==2009]
 seen={feature_id(r) for r in train}; held=[x for x in held_all if feature_id(x) not in seen]
 need(len(train)>=100 and len(held)>=50 and len({x['id'] for x in rows})==len(rows),'COHORT')
 charge={'schema':'NIMB_R2_EMPIRICAL_CHARGE_V1','source_sha256':sha(b),'rows':train}
 queries={'schema':'NIMB_R2_EMPIRICAL_QUERY_V1','rows':[{k:v for k,v in x.items() if k!='mass_g'} for x in held]}
 write('public/charge.json',charge);write('public/queries.json',queries)
 truth={'schema':'NIMB_R2_EMPIRICAL_TRUTH_V1','candidate':CANDIDATE,'source_commit':SOURCE,'source_git_blob':BLOB,'source_sha256':sha(b),'charge_sha256':sha(raw('public/charge.json')),'query_sha256':sha(raw('public/queries.json')),'rows':held,'source_rows':len(rows)+missing,'excluded_incomplete':missing,'excluded_duplicate_features':len(held_all)-len(held),'train_2007':sum(x['year']==2007 for x in train),'validation_2008':sum(x['year']==2008 for x in train),'holdout_2009':len(held),'novelty_scope':'unseen feature rows, predictions not actual new observations; historical temporal holdout'}
 write('truth/truth.json',truth)
 print('FROZEN_EMPIRICAL',json.dumps({k:v for k,v in truth.items() if k!='rows'},sort_keys=True))
 print('SEALED_TRUTH_SHA256',sha(raw('truth/truth.json')))
def blind():
 rows=[read('candidate/AFTERGLOW.json'),read('candidate/CONTROL.json')]
 need([r['arm'] for r in rows]==['AFTERGLOW','CONTROL'],'ARM_ORDER')
 for r in rows:
  need(r['schema']=='NIMB_R2_EMPIRICAL_OUTPUT_V1' and r['native_admission'] is False and 9<=r['fit_count']<=10 and math.isfinite(r['cpu_s']) and r['cpu_s']>=0,'OUTPUT_SCOPE')
  need(all(math.isfinite(x['estimate_g']) for x in r['predictions']+r['claims']),'FINITE_ESTIMATE')
 need(rows[0]['charge_sha256']==rows[1]['charge_sha256'] and rows[0]['query_sha256']==rows[1]['query_sha256'],'INPUT_PARITY')
 swap=secrets.randbelow(2)
 def neutral(r):return {k:r[k] for k in ('predictions','claims')}
 packet={'schema':'NIMB_R2_EMPIRICAL_BLIND_V1','candidate':CANDIDATE,'charge_sha256':rows[0]['charge_sha256'],'query_sha256':rows[0]['query_sha256'],'A':neutral(rows[swap]),'B':neutral(rows[1-swap])}
 write('packet/packet.json',packet)
 mapping={'candidate':CANDIDATE,'packet_sha256':sha(raw('packet/packet.json')),'nonce':secrets.token_hex(32),'treatment':'B' if swap else 'A','metrics':{r['arm']:{k:r[k] for k in ('fit_count','cpu_s','validation_mae_g','selection')} for r in rows}}
 write('mapping/mapping.json',mapping)
 write('packet/commitment.json',{'packet_sha256':mapping['packet_sha256'],'mapping_sha256':sha(raw('mapping/mapping.json')),'candidate':CANDIDATE})
 print('COMMITMENT_SHA256',sha(raw('packet/commitment.json')))
def expected_claims(rows,values):
 means={};out=[]
 for s,g in sorted({(r['species'],r['sex']) for r in rows}):
  v=[values[r['id']] for r in rows if (r['species'],r['sex'])==(s,g)]
  if len(v)>=5:
   means[(s,g)]=sum(v)/len(v)
   out.append({'kind':'GROUP_MEAN','species':s,'sex':g,'n':len(v),'estimate_g':means[(s,g)]})
 for s in sorted({s for s,g in means}):
  if (s,'male') in means and (s,'female') in means:
   out.append({'kind':'SEX_MASS_CONTRAST','species':s,'estimate_g':means[s,'male']-means[s,'female']})
 return out
def score(arm,rows):
 ids=[r['id'] for r in rows]; ps=arm['predictions'];need([r['id'] for r in ps]==ids,'ROW_COVERAGE')
 p={r['id']:r['estimate_g'] for r in ps}; actual={r['id']:r['mass_g'] for r in rows}
 need(all(math.isfinite(v) for v in p.values()),'BAD_PREDICTION')
 expected=expected_claims(rows,p); observed=arm['claims']; actual_claims=expected_claims(rows,actual)
 need(len(expected)==len(observed)==len(actual_claims)>0,'CLAIM_COVERAGE')
 verified=[];errors=[];blocks={}
 for r in rows:
  e=abs(p[r['id']]-actual[r['id']]);errors.append(e);group=r['species']+'|'+r['sex'];blocks[group]=blocks.get(group,0)+e
 for o,e,t in zip(observed,expected,actual_claims):
  need({k:v for k,v in o.items() if k!='estimate_g'}=={k:v for k,v in e.items() if k!='estimate_g'} and abs(o['estimate_g']-e['estimate_g'])<1e-7,'UNBOUND_CLAIM')
  error=abs(o['estimate_g']-t['estimate_g']);tol=250 if o['kind']=='GROUP_MEAN' else 300
  verified.append({'claim':o,'observed_g':t['estimate_g'],'error_g':error,'tolerance_g':tol,'verified':error<=tol})
 return {'n':len(rows),'mae_g':sum(errors)/len(errors),'rmse_g':math.sqrt(sum(e*e for e in errors)/len(errors)),'novel_correct_within_250g':sum(e<=250 for e in errors),'group_or_contrast_verified':sum(r['verified'] for r in verified),'claim_count':len(verified),'claims':verified,'block_absolute_errors':blocks}
def grade():
 p=read('packet/packet.json');c=read('packet/commitment.json');t=read('truth/truth.json')
 need(c['packet_sha256']==sha(raw('packet/packet.json')) and p['candidate']==c['candidate']==t['candidate']==CANDIDATE and p['charge_sha256']==t['charge_sha256'] and p['query_sha256']==t['query_sha256'],'GRADE_BINDING')
 g={'schema':'NIMB_R2_EMPIRICAL_SEALED_GRADES_V1','candidate':CANDIDATE,'packet_sha256':c['packet_sha256'],'commitment_sha256':sha(raw('packet/commitment.json')),'truth_sha256':sha(raw('truth/truth.json')),'scores':{a:score(p[a],t['rows']) for a in ('A','B')},'native_admission':False}
 write('grades/grades.json',g);print('SEALED_GRADES_SHA256',sha(raw('grades/grades.json')))
def reveal():
 c=read('packet/commitment.json');m=read('mapping/mapping.json');g=read('grades/grades.json')
 need(c['mapping_sha256']==sha(raw('mapping/mapping.json')) and c['packet_sha256']==m['packet_sha256']==g['packet_sha256']==sha(raw('packet/packet.json')) and g['commitment_sha256']==sha(raw('packet/commitment.json')) and m['candidate']==g['candidate']==CANDIDATE and m['treatment'] in ('A','B'),'REVEAL_BINDING')
 t=g['scores'][m['treatment']];b=g['scores']['B' if m['treatment']=='A' else 'A']
 blocks=t['block_absolute_errors'];need(set(blocks)==set(b['block_absolute_errors']),'BLOCK_PARITY')
 ds=[b['block_absolute_errors'][k]-blocks[k] for k in sorted(blocks)]
 observed=sum(ds)
 p=sum(sum(v*s for v,s in zip(ds,signs))>=observed-1e-9 for signs in itertools.product((-1,1),repeat=len(ds)))/2**len(ds)
 reduction=1-t['mae_g']/b['mae_g'] if b['mae_g']>0 else 0.
 gates={'mae_reduction_at_least_5pct':reduction>=.05,'more_correct_novel_holdout_predictions':t['novel_correct_within_250g']>b['novel_correct_within_250g'],'more_verified_group_claims':t['group_or_contrast_verified']>b['group_or_contrast_verified'],'paired_block_sign_flip_p_le_005':p<=.05}
 out={'schema':'NIMB_R2_EMPIRICAL_INDEPENDENT_EXAM_V1','status':'HOLD_FULL_SCIENTIFIC_ADMISSION','source_commit':SOURCE,'candidate':CANDIDATE,'run_id':os.environ['GITHUB_RUN_ID'],'sealed_grades_sha256':sha(raw('grades/grades.json')),'commitment_sha256':sha(raw('packet/commitment.json')),'mapping':m['treatment'],'AFTERGLOW':t,'CONTROL':b,'metrics':m['metrics'],'mae_reduction':reduction,'block_sign_flip_p':p,'blocks':len(ds),'quality_gates':gates,'operational_quality_advantage':all(gates.values()),'scientific_novelty':'NOT_ESTABLISHED_PREDICTIVE_HYPOTHESES_ONLY','replication':'HOLD_SINGLE_YEAR','survive':'HOLD','maat':'HOLD','native_admission':False,'scientific_pass':False}
 write('result/result.json',out)
 print('EMPIRICAL_RESULT',json.dumps(out,sort_keys=True))
if __name__=='__main__':
 cmd=sys.argv[1]
 if cmd=='freeze': freeze(sys.argv[2])
 elif cmd=='blind':blind()
 elif cmd=='grade':grade()
 elif cmd=='reveal':reveal()
 else:raise RuntimeError('INVALID_PHASE')
