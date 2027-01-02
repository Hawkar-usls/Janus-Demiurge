const crypto = require('node:crypto');
const ORIGIN='https://janus-0xarchive-oauth.vercel.app';
const RESOURCE='https://mcp.0xarchive.io/mcp';
const CLIENT='dcr_Q0ww5zq68S3oRQHu_PzPcg';
const SCOPE='mcp:market.read';
const REDIRECT=ORIGIN+'/callback';
const AUTH='https://auth.0xarchive.io/oauth/authorize';
const TOKEN='https://auth.0xarchive.io/oauth/token';
const SESSION='__Host-janus_pkce';
function common(res){
  res.setHeader('Cache-Control','no-store');
  res.setHeader('Referrer-Policy','no-referrer');
  res.setHeader('X-Content-Type-Options','nosniff');
  res.setHeader('X-Frame-Options','DENY');
  res.setHeader('Content-Security-Policy',"default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'");
}
function page(res,status,title,body){
  common(res);res.statusCode=status;
  res.setHeader('Content-Type','text/html; charset=utf-8');
  res.end('<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>JANUS OAuth</title><style>body{font:17px system-ui;background:#101827;color:#e8eef9;margin:0;padding:32px 20px}main{max-width:600px;margin:auto}a,button{display:inline-block;background:#e8eef9;color:#101827;padding:14px 20px;border:0;border-radius:8px;text-decoration:none;font:inherit}p,li{line-height:1.5;overflow-wrap:anywhere}small{color:#b9c6d8}</style><main><small>JANUS / KEY × MCP CORE</small><h1>'+title+'</h1>'+body+'</main>');
}
function random(){return crypto.randomBytes(32).toString('base64url')}
function challenge(v){return crypto.createHash('sha256').update(v).digest('base64url')}
function cookie(value,maxAge){return SESSION+'='+value+'; Path=/; Secure; HttpOnly; SameSite=Lax; Max-Age='+maxAge}
function getSession(h){
  const values=(h||'').split(';').map(x=>x.trim()).filter(x=>x.startsWith(SESSION+'='));
  if(values.length!==1)return null;
  const [state,verifier,issued,task,extra]=values[0].slice(SESSION.length+1).split('.');
  if(extra!==undefined||(task!==undefined&&!['bttc','bttcdeep','bttcdirect','bttcschema','beaconlearn','beaconobserve','beaconremember'].includes(task))||!/^[-_A-Za-z0-9]{43}$/.test(state)||!/^[-_A-Za-z0-9]{43}$/.test(verifier)||!/^\d{13}$/.test(issued))return null;
  const age=Date.now()-Number(issued);if(age<0||age>600000)return null;
  return task?{state,verifier,task}:{state,verifier};
}
function stateMatches(a,b){return typeof b==='string'&&/^[-_A-Za-z0-9]{43}$/.test(b)&&crypto.timingSafeEqual(Buffer.from(a),Buffer.from(b))}
function hostOK(req){return req.headers.host==='janus-0xarchive-oauth.vercel.app'}
function authorizeURL(state,verifier){
  const u=new URL(AUTH);
  u.search=new URLSearchParams({client_id:CLIENT,response_type:'code',redirect_uri:REDIRECT,scope:SCOPE,resource:RESOURCE,state,code_challenge:challenge(verifier),code_challenge_method:'S256'}).toString();
  return u.toString();
}
async function jsonBounded(r,wantedId,limit=262144){
  const rd=r.body?.getReader();
  function fail(reason){const e=new Error('response decode');e.decodeReason=reason;return e}
  if(!rd)throw fail('EMPTY');
  const decoder=new TextDecoder();let buf='',total=0,lines=[],events=0;
  let mode=(r.headers.get('content-type')||'').toLowerCase().includes('text/event-stream')?'sse':null;
  function match(obj){return obj&&typeof obj==='object'&&!Array.isArray(obj)&&obj.id===wantedId}
  function parse(raw){try{return JSON.parse(raw)}catch{throw fail('INVALID_JSON')}}
  function select(obj){if(wantedId===undefined)return obj;return Array.isArray(obj)?obj.find(match):match(obj)?obj:undefined}
  function event(){
    if(!lines.length)return undefined;
    const raw=lines.join('\n');lines=[];events++;
    if(events>4096)throw fail('EVENT_LIMIT');
    if(raw==='[DONE]')return undefined;
    return select(parse(raw));
  }
  function feed(final){
    if(!mode){
      const first=buf.trimStart();
      if(!first)return undefined;
      if(first.startsWith('{')||first.startsWith('['))mode='json';
      else if(/^(?:data:|event:|id:|retry:|:)/.test(first))mode='sse';
      else if(final||first.length>12)throw fail('UNSUPPORTED_FORMAT');
    }
    if(mode!=='sse')return undefined;
    while(true){
      const m=/\r\n|\r|\n/.exec(buf);
      if(!m)break;
      if(!final&&m[0]==='\r'&&m.index===buf.length-1)break;
      const line=buf.slice(0,m.index);buf=buf.slice(m.index+m[0].length);
      if(line===''){const obj=event();if(obj!==undefined)return obj}
      else if(line.startsWith('data:'))lines.push(line.slice(5).replace(/^ /,''));
      else if(line==='data')lines.push('');
    }
    if(final){
      if(buf.startsWith('data:'))lines.push(buf.slice(5).replace(/^ /,''));
      buf='';return event();
    }
  }
  try{
    while(true){
      let chunk;
      try{chunk=await rd.read()}catch(e){throw fail(e?.name==='AbortError'||e?.name==='TimeoutError'?'STREAM_TIMEOUT':'STREAM_READ')}
      if(chunk.done)break;
      total+=chunk.value.byteLength;if(total>limit)throw fail('BYTE_LIMIT');
      buf+=decoder.decode(chunk.value,{stream:true});
      const obj=feed(false);if(obj!==undefined)return obj;
    }
    buf+=decoder.decode();
    const obj=feed(true);if(obj!==undefined)return obj;
    if(mode==='sse')throw fail('NO_MATCH');
    if(!buf.trim())throw fail('EMPTY');
    const selected=select(parse(buf));if(selected===undefined)throw fail('NO_MATCH');return selected;
  }finally{void rd.cancel().catch(()=>{})}
}
async function exchange(code,verifier,retain=false){
  const r=await fetch(TOKEN,{method:'POST',redirect:'error',signal:AbortSignal.timeout(8000),headers:{'Content-Type':'application/x-www-form-urlencoded','Accept':'application/json'},body:new URLSearchParams({grant_type:'authorization_code',client_id:CLIENT,code,redirect_uri:REDIRECT,code_verifier:verifier,resource:RESOURCE})});
  if(!r.ok)throw Error('token exchange');
  const data=await jsonBounded(r);
  if(typeof data.access_token!=='string'||data.access_token.length<1||data.access_token.length>16000||/\s/.test(data.access_token)||String(data.token_type).toLowerCase()!=='bearer'||(data.scope!==undefined&&data.scope!==SCOPE))throw Error('scope or token');
  const out={access:data.access_token,refreshPresent:typeof data.refresh_token==='string'};
  if(retain){const issuedRefresh=data.refresh_token;out.refresh=null;if(validCredential(issuedRefresh))out.refresh=issuedRefresh;out.expiresAt=expiry(data.expires_in)}
  return out;
}


function validCredential(x){return typeof x==='string'&&x.length>0&&x.length<=16000&&!/\s/.test(x)}
function expiry(x){return typeof x==='number'&&Number.isFinite(x)&&x>0?Date.now()+Math.min(x,86400)*1000:0}
async function refreshAccess(refresh,transport=fetch){
 if(!validCredential(refresh))throw Error('refresh unavailable');
 const r=await transport(TOKEN,{method:'POST',redirect:'error',signal:AbortSignal.timeout(5000),headers:{'Content-Type':'application/x-www-form-urlencoded','Accept':'application/json'},body:new URLSearchParams({grant_type:'refresh_token',client_id:CLIENT,refresh_token:refresh,resource:RESOURCE})});
 if(!r.ok)throw Error('refresh rejected');
 const d=await jsonBounded(r);
 if(!validCredential(d.access_token)||String(d.token_type).toLowerCase()!=='bearer'||(d.scope!==undefined&&d.scope!==SCOPE)||(d.refresh_token!==undefined&&!validCredential(d.refresh_token)))throw Error('refresh response invalid');
 return {access:d.access_token,refresh:d.refresh_token??refresh,expiresAt:expiry(d.expires_in)};
}

const CATALOG_NAMES=['get_instruments','get_lighter_instruments','get_spot_instruments','get_symbols','list_symbols','search_symbols','search_markets'];
function catalogPlan(tools){
  const plan=[];
  for(const name of CATALOG_NAMES){
    const tool=tools.find(t=>t?.name===name);
    if(!tool||tool.annotations?.readOnlyHint===false||tool.annotations?.destructiveHint===true)continue;
    const s=tool.inputSchema;
    if(!s||s.type!=='object'||(s.required!==undefined&&!Array.isArray(s.required)))continue;
    const p=s.properties||{},args={};
    if(name.startsWith('search_')){
      const field=['query','search','symbol'].find(k=>p[k]?.type==='string'&&!p[k]?.enum);
      if(!field)continue;
      args[field]='BTT';
      if(p.limit?.type==='integer'&&(p.limit.minimum??1)<=100&&(p.limit.maximum??100)>=100)args.limit=100;
    }else if(!['get_instruments','get_lighter_instruments','get_spot_instruments'].includes(name)){
      const field=['query','search'].find(k=>p[k]?.type==='string'&&!p[k]?.enum);
      if(!field)continue;args[field]='BTT';
    }
    if((s.required||[]).some(k=>!(k in args)))continue;
    plan.push({name,args});
    if(plan.length===2)break;
  }
  return plan;
}
function catalogRecords(result){
  const roots=[];
  if(result?.structuredContent&&typeof result.structuredContent==='object')roots.push(result.structuredContent);
  for(const item of (Array.isArray(result?.content)?result.content:[])){
    if(item?.type==='text'&&typeof item.text==='string'){
      try{roots.push(JSON.parse(item.text))}catch{}
    }
  }
  // JSON text can contain nested JSON wrappers. Only emit bounded symbol strings, not provider text.
  let count=0,visited=0,partial=false;const found=new Set();
  function walk(x,depth){
    if(depth>14||++visited>150000){partial=true;return}
    if(!x||typeof x!=='object')return;
    if(Array.isArray(x)){for(const y of x)walk(y,depth+1);return}
    const vals=['symbol','coin','ticker','base','base_symbol','baseAsset','name'].map(k=>x[k]).filter(v=>typeof v==='string'&&v.length<=80);
    if(vals.length){count++;
      for(const v of vals){
        if(/^(?:BTT|BTTC)(?:[\/_-](?:USDT|USDC|USD))?$/i.test(v)||/^BITTORRENT(?:\s*\(BTT(?:C)?\))?$/i.test(v))found.add(v.toUpperCase());
      }
    }
    if(x.has_more===true||x.hasMore===true||typeof x.nextCursor==='string'||typeof x.next_cursor==='string')partial=true;
    for(const y of Object.values(x))if(y&&typeof y==='object')walk(y,depth+1);
  }
  for(const r of roots)walk(r,0);
  return {records:count,matches:[...found].sort().slice(0,20),partial,recognized:roots.length>0&&count>0};
}
async function bttcCatalog(tools,post){
  const plan=catalogPlan(tools),checks=[];
  for(let i=0;i<plan.length;i++){
    const p=plan[i];
    try{
      const r=await post({jsonrpc:'2.0',id:10+i,method:'tools/call',params:{name:p.name,arguments:p.args}});
      if(r?.isError===true){checks.push({tool:p.name,status:'TOOL_ERROR',records:0,matches:[]});continue}
      const v=catalogRecords(r);
      checks.push({tool:p.name,status:v.recognized?(v.matches.length?'CANDIDATE_MATCH':v.partial?'PARTIAL_NO_MATCH':'NO_MATCH_IN_RETURNED_RECORDS'):'UNRECOGNIZED_RESPONSE',records:v.records,matches:v.matches,partial:v.partial,receipt_sha256:crypto.createHash('sha256').update(JSON.stringify(r)).digest('hex')});
    }catch(e){checks.push({tool:p.name,status:'CALL_HOLD',records:0,matches:[],diagnostic:diagnostic(e)})}
  }
  return {target:'BTTC / BitTorrent (BTT)',status:checks.some(x=>x.matches.length)?'CANDIDATE_REQUIRES_IDENTITY_AND_COVERAGE':checks.length?'CATALOG_CHECK_COMPLETE_NO_CONFIRMED_MATCH':'NO_COMPATIBLE_CATALOG_TOOL',checks,market_data_calls:0,training_rows:0,credits_spent:'UNKNOWN',credentials_persisted:false};
}


const DEEP_NAMES=['get_spot_instruments','get_symbols','list_symbols','search_symbols','search_markets','get_hip3_instruments','get_hip4_instruments','list_instruments','get_market_symbols','get_token_metadata'];
function deepPlan(tools){
 const plan=[];
 for(const name of DEEP_NAMES){
  const t=tools.find(x=>x?.name===name);
  if(!t||t.annotations?.readOnlyHint===false||t.annotations?.destructiveHint===true)continue;
  const s=t.inputSchema;
  if(s?.type!=='object'||(s.required!==undefined&&!Array.isArray(s.required)))continue;
  const props=s.properties||{},args={};
  const query=['query','search','symbol','ticker'].find(k=>props[k]?.type==='string'&&!props[k]?.enum);
  if(query)args[query]='BTT';
  if(name.startsWith('search_')&&!query)continue;
  if(props.limit?.type==='integer'&&(props.limit.minimum??1)<=100&&(props.limit.maximum??100)>=100)args.limit=100;
  if((s.required||[]).some(k=>!(k in args)))continue;
  plan.push({name,args});if(plan.length===2)break;
 }
 return plan;
}
function deepRecords(result){
 const roots=[];
 if(result?.structuredContent&&typeof result.structuredContent==='object')roots.push(result.structuredContent);
 else for(const x of (Array.isArray(result?.content)?result.content:[]))if(x?.type==='text'&&typeof x.text==='string'){try{roots.push(JSON.parse(x.text))}catch{}}
 let records=0,visited=0,partial=false;const candidates=new Set();
 function visit(x,d){
  if(d>16||++visited>150000){partial=true;return}
  if(!x||typeof x!=='object')return;
  if(Array.isArray(x)){for(const y of x)visit(y,d+1);return}
  const values=['symbol','coin','ticker','base','base_symbol','baseAsset','baseToken','name','token','display_name','displayName','asset','market'].map(k=>x[k]).filter(v=>typeof v==='string'&&v.length<=80);
  if(values.length)records++;
  for(const v of values){
   const u=v.toUpperCase().trim();
   if(/^(?:[A-Z0-9]{1,12}:)?(?:[0-9]{1,9}|K|M)?BTT(?:C)?(?:[-_/]?(?:USDT|USDC|USD|USDG|USDE|USDX))?$/.test(u)||/^BITTORRENT(?:[ -]NEW|[ -]OLD| ?\(BTTC?\))?$/.test(u))candidates.add(u);
  }
  if(x.has_more===true||x.hasMore===true||['nextCursor','next_cursor','next_page','nextPage','cursor'].some(k=>typeof x[k]==='string'&&x[k].length>0))partial=true;
  for(const y of Object.values(x))if(y&&typeof y==='object')visit(y,d+1);
 }
 for(const r of roots)visit(r,0);
 return {records,matches:[...candidates].sort().slice(0,20),partial,recognized:roots.length>0&&records>0};
}
async function deepDiscovery(tools,post){
 const inventory=tools.filter(t=>typeof t?.name==='string'&&/^[a-zA-Z0-9_]{1,80}$/.test(t.name)&&/(instrument|symbol|market|token|coverage)/i.test(t.name)).map(t=>t.name).sort().slice(0,100);
 const plan=deepPlan(tools),checks=[];
 for(let i=0;i<plan.length;i++){
  const p=plan[i];
  try{
   const r=await post({jsonrpc:'2.0',id:20+i,method:'tools/call',params:{name:p.name,arguments:p.args}});
   if(r?.isError===true){checks.push({tool:p.name,status:'TOOL_ERROR',records:0,matches:[]});continue}
   const v=deepRecords(r);
   checks.push({tool:p.name,status:v.recognized?(v.matches.length?'CANDIDATE_REQUIRES_IDENTITY':v.partial?'PARTIAL_NO_MATCH':'NO_MATCH_IN_RETURNED_RECORDS'):'UNRECOGNIZED_RESPONSE',records:v.records,matches:v.matches,partial:v.partial,receipt_sha256:crypto.createHash('sha256').update(JSON.stringify(r)).digest('hex')});
  }catch(e){checks.push({tool:p.name,status:'CALL_HOLD',records:0,matches:[],diagnostic:diagnostic(e)})}
 }
 return {target:'BTTC / BitTorrent (BTT)',status:checks.some(x=>x.matches.length)?'CANDIDATE_REQUIRES_IDENTITY_AND_COVERAGE':checks.length?'DEEP_DISCOVERY_NO_CONFIRMED_MATCH':'NO_COMPATIBLE_ADDITIONAL_TOOL',inventory,checks,market_data_calls:0,training_rows:0,credits_spent:'UNKNOWN',credentials_persisted:false};
}


const DIRECT_SPECS=[
 {name:'get_spot_pairs',args:{}},
 {name:'resolve_market_data',args:{family:'spot',symbol:'BTT-USDC',dataset:'trades',start:'2026-12-06T00:00:00Z',end:'2026-12-07T00:00:00Z'}},
 {name:'get_symbol_coverage',args:{exchange:'spot',symbol:'BTT-USDC',from:'2026-12-06T00:00:00Z',to:'2026-12-07T00:00:00Z'}},
 {name:'get_rh_lighter_instruments',args:{}}
];
function directPlan(tools){
 const plan=[],skipped=[];
 for(const spec of DIRECT_SPECS){
  const t=tools.find(x=>x?.name===spec.name);
  if(!t){skipped.push({tool:spec.name,reason:'NOT_ADVERTISED'});continue}
  if(t.annotations?.readOnlyHint===false||t.annotations?.destructiveHint===true){skipped.push({tool:spec.name,reason:'UNSAFE_ANNOTATION'});continue}
  const s=t.inputSchema,p=s?.properties||{},args={};
  if(s?.type!=='object'||(s.required!==undefined&&!Array.isArray(s.required))||s.oneOf||s.anyOf||s.allOf){skipped.push({tool:spec.name,reason:'SCHEMA_UNSUPPORTED'});continue}
  let ok=true;
  for(const [k,v] of Object.entries(spec.args)){
   if(!Object.hasOwn(p,k)){if(['family','symbol','dataset','exchange'].includes(k))ok=false;continue}
   const f=p[k];
   if(f?.type!=='string'||(Array.isArray(f.enum)&&!f.enum.includes(v))||(typeof f.const==='string'&&f.const!==v)||f.pattern||f.oneOf||f.anyOf||f.allOf||v.length<(f.minLength??0)||v.length>(f.maxLength??Infinity)){ok=false;break}
   args[k]=v;
  }
  if(!ok||(s.required||[]).some(k=>!Object.hasOwn(args,k))){skipped.push({tool:spec.name,reason:'SCHEMA_MISMATCH'});continue}
  if(plan.length>=3){skipped.push({tool:spec.name,reason:'CALL_BUDGET'});continue}
  plan.push({name:spec.name,args});
 }
 return {plan,skipped};
}
function directShape(r){
 // Only classify provider response; no raw text or identifiers are exported.
 const roots=[];
 if(r?.structuredContent&&typeof r.structuredContent==='object')roots.push(r.structuredContent);
 else for(const c of Array.isArray(r?.content)?r.content:[])if(c?.type==='text'&&typeof c.text==='string'){try{roots.push(JSON.parse(c.text))}catch{}}
 const markers=new Set();let visited=0;
 function walk(x,d){
  if(!x||typeof x!=='object'||d>12||++visited>50000)return;
  if(Array.isArray(x)){for(const y of x)walk(y,d+1);return}
  for(const k of ['status','code','error_code','errorCode','reason']){
   const v=x[k];
   if(typeof v==='string'&&/^(?:not_found|unknown_symbol|invalid_symbol|no_data|unsupported_symbol|unsupported_market|unsupported_for_venue|ambiguous|resolved|success|ok|no_match|market_not_found|insufficient_credits|rate_limited|forbidden)$/i.test(v))markers.add(v.toUpperCase());
  }
  for(const y of Object.values(x))if(y&&typeof y==='object')walk(y,d+1);
 }
 for(const x of roots)walk(x,0);
 return {parsed:roots.length>0,markers:[...markers].sort()};
}
async function directDiscovery(tools,post){
 const {plan,skipped}=directPlan(tools),checks=[];
 for(let i=0;i<plan.length;i++){
  const p=plan[i];
  try{
   const r=await post({jsonrpc:'2.0',id:30+i,method:'tools/call',params:{name:p.name,arguments:p.args}});
   const shape=directShape(r),v=deepRecords(r);
   const negative=shape.markers.some(m=>['NOT_FOUND','UNKNOWN_SYMBOL','INVALID_SYMBOL','NO_DATA','UNSUPPORTED_SYMBOL','UNSUPPORTED_MARKET','UNSUPPORTED_FOR_VENUE','NO_MATCH','MARKET_NOT_FOUND'].includes(m));
   // A query echo is not evidence of an actual market. Resolver/coverage outputs require review.
   const catalog=p.name==='get_spot_pairs'||p.name==='get_rh_lighter_instruments';
   const status=r?.isError===true?'TOOL_ERROR':negative?'NEGATIVE_PROVIDER_MARKER':catalog&&v.matches.length?'CATALOG_CANDIDATE':catalog&&v.recognized?'NO_MATCH_IN_RETURNED_RECORDS':shape.parsed?'STRUCTURED_RESPONSE_REVIEW_REQUIRED':'UNRECOGNIZED_RESPONSE';
   checks.push({tool:p.name,arguments:p.args,status,records:v.records,matches:catalog?v.matches:[],partial:v.partial,markers:shape.markers,receipt_sha256:crypto.createHash('sha256').update(JSON.stringify(r)).digest('hex')});
   if(shape.markers.some(m=>['INSUFFICIENT_CREDITS','RATE_LIMITED','FORBIDDEN'].includes(m)))break;
  }catch(e){checks.push({tool:p.name,status:'CALL_HOLD',records:0,matches:[],diagnostic:diagnostic(e)});if(e?.safe?.status===429||e?.safe?.status===402||e?.safe?.status===403)break}
 }
 return {target:'BTTC / BitTorrent (BTT)',status:checks.some(x=>x.status==='CATALOG_CANDIDATE'||x.status==='STRUCTURED_RESPONSE_REVIEW_REQUIRED')?'DIRECT_RESOLUTION_REVIEW_REQUIRED':checks.length?'DIRECT_RESOLUTION_NO_CONFIRMED_MATCH':'NO_COMPATIBLE_DIRECT_TOOL',checks,skipped,market_data_calls:0,training_rows:0,credits_spent:'UNKNOWN',credentials_persisted:false};
}


const SCHEMA_TOOLS=['resolve_market_data','get_symbol_coverage'];
const META_KEYS=new Set(['title','description','default','examples','$comment','$schema','deprecated','readOnly','writeOnly']);
function validateSchema(s,v,depth=0){
 if(!s||typeof s!=='object'||Array.isArray(s)||depth>12)return false;
 const allowed=new Set(['type','enum','const','nullable','anyOf','oneOf','allOf','properties','required','additionalProperties','minLength','maxLength','format','minimum','maximum','minItems','maxItems','items']);
 if(Object.keys(s).some(k=>!allowed.has(k)&&!META_KEYS.has(k)))return false;
 if(s.nullable===true&&v===null)return true;
 if(s.type!==undefined){
  const types=Array.isArray(s.type)?s.type:[s.type];
  const typeOK=t=>t==='null'?v===null:t==='object'?v!==null&&typeof v==='object'&&!Array.isArray(v):t==='array'?Array.isArray(v):t==='integer'?Number.isSafeInteger(v):t==='number'?typeof v==='number'&&Number.isFinite(v):['string','boolean'].includes(t)&&typeof v===t;
  if(!types.some(typeOK))return false;
 }
 if(s.enum!==undefined&&(!Array.isArray(s.enum)||!s.enum.some(x=>JSON.stringify(x)===JSON.stringify(v))))return false;
 if(Object.hasOwn(s,'const')&&JSON.stringify(s.const)!==JSON.stringify(v))return false;
 for(const k of ['anyOf','oneOf','allOf'])if(Object.hasOwn(s,k)){
  if(!Array.isArray(s[k])||!s[k].length||s[k].length>20)return false;
  const n=s[k].filter(x=>validateSchema(x,v,depth+1)).length;
  if(k==='anyOf'&&n===0||k==='oneOf'&&n!==1||k==='allOf'&&n!==s[k].length)return false;
 }
 if(typeof v==='string'){
  if(v.length<(s.minLength??0)||v.length>(s.maxLength??Infinity))return false;
  if(s.format!==undefined&&(s.format!=='date-time'||!(/^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$/.test(v)&&Number.isFinite(Date.parse(v)))))return false;
 }
 if(typeof v==='number'&&(v<(s.minimum??-Infinity)||v>(s.maximum??Infinity)))return false;
 if(Array.isArray(v)){
  if(v.length<(s.minItems??0)||v.length>(s.maxItems??Infinity))return false;
  if(s.items&&v.some(x=>!validateSchema(s.items,x,depth+1)))return false;
 }
 if(v!==null&&typeof v==='object'&&!Array.isArray(v)){
  if(s.required!==undefined&&(!Array.isArray(s.required)||s.required.some(k=>!Object.hasOwn(v,k))))return false;
  const p=s.properties||{};
  for(const [k,x] of Object.entries(v)){
   if(!Object.hasOwn(p,k))return false;
   if(!validateSchema(p[k],x,depth+1))return false;
  }
 }
 return true;
}
function schemaSummary(s,depth=0){
 if(!s||typeof s!=='object'||Array.isArray(s)||depth>8)return null;
 const out={};
 for(const k of ['type','format','required','enum','const','nullable','minLength','maxLength','minimum','maximum','minItems','maxItems','additionalProperties']){
  const x=s[k]; const safe=v=>v===null||typeof v==='boolean'||typeof v==='number'&&Number.isFinite(v)||typeof v==='string'&&/^[A-Za-z0-9_:. /-]{1,100}$/.test(v);
  if(safe(x))out[k]=x;else if(Array.isArray(x)&&x.length<=60&&x.every(safe))out[k]=x;
 }
 if(s.properties&&typeof s.properties==='object')out.properties=Object.fromEntries(Object.entries(s.properties).filter(([k])=>/^[A-Za-z0-9_]{1,64}$/.test(k)).slice(0,60).map(([k,v])=>[k,schemaSummary(v,depth+1)]));
 for(const k of ['anyOf','oneOf','allOf'])if(Array.isArray(s[k]))out[k]=s[k].slice(0,20).map(x=>schemaSummary(x,depth+1));
 if(s.items)out.items=schemaSummary(s.items,depth+1);
 out.unsupported_keys=Object.keys(s).filter(k=>!META_KEYS.has(k)&&!['type','format','required','enum','const','nullable','minLength','maxLength','minimum','maximum','minItems','maxItems','additionalProperties','properties','anyOf','oneOf','allOf','items'].includes(k)&&/^[A-Za-z0-9_$]{1,64}$/.test(k)).slice(0,30);
 return out;
}
function schemaPlan(tools){
 const plan=[],schemas=[];
 for(const name of SCHEMA_TOOLS){
  const t=tools.find(x=>x?.name===name);
  if(!t){schemas.push({tool:name,status:'NOT_ADVERTISED'});continue}
  const s=t.inputSchema;
  const entry={tool:name,status:'SCHEMA_HOLD',schema:schemaSummary(s),schema_sha256:crypto.createHash('sha256').update(JSON.stringify(s??null)).digest('hex')};
  schemas.push(entry);
  if(t.annotations?.readOnlyHint===false||t.annotations?.destructiveHint===true){entry.status='UNSAFE_ANNOTATION';continue}
  // Semantic mapping limited to this reviewed pair of read-only metadata tools.
  // Unknown parameters are never guessed. Optional fields are omitted.
  const p=s?.properties||{},args={};
  const values=name==='get_symbol_coverage'?{exchange:'spot',symbol:'BTT-USDC'}:{family:'spot',symbol:'BTT-USDC',dataset:'trades',start:'2026-12-06T00:00:00Z',end:'2026-12-07T00:00:00Z'};
  const mandatory=name==='get_symbol_coverage'?['exchange','symbol']:['family','symbol','dataset'];
  if(mandatory.some(k=>!Object.hasOwn(p,k)))continue;
  for(const k of [...new Set([...mandatory,...(Array.isArray(s.required)?s.required:[])])]){
   if(Object.hasOwn(values,k))args[k]=values[k];
  }
  if(!validateSchema(s,args))continue;
  entry.status='VALIDATED_ARGUMENTS';plan.push({name,args});
 }
 return {plan,schemas};
}
async function schemaIntelligence(tools,post){
 const {plan,schemas}=schemaPlan(tools),checks=[];
 for(let i=0;i<plan.length;i++){
  const p=plan[i];
  try{
   const r=await post({jsonrpc:'2.0',id:40+i,method:'tools/call',params:{name:p.name,arguments:p.args}});
   const shape=directShape(r);
   const negative=shape.markers.some(m=>['NOT_FOUND','UNKNOWN_SYMBOL','INVALID_SYMBOL','NO_DATA','UNSUPPORTED_SYMBOL','UNSUPPORTED_MARKET','UNSUPPORTED_FOR_VENUE','NO_MATCH','MARKET_NOT_FOUND'].includes(m));
   checks.push({tool:p.name,arguments:p.args,status:r?.isError===true?'TOOL_ERROR':negative?'NEGATIVE_PROVIDER_MARKER':shape.parsed?'STRUCTURED_RESPONSE_REVIEW_REQUIRED':'UNRECOGNIZED_RESPONSE',records:0,matches:[],markers:shape.markers,receipt_sha256:crypto.createHash('sha256').update(JSON.stringify(r)).digest('hex')});
   if(r?.isError===true||shape.markers.some(m=>['INSUFFICIENT_CREDITS','RATE_LIMITED','FORBIDDEN'].includes(m)))break;
  }catch(e){checks.push({tool:p.name,status:'CALL_HOLD',records:0,matches:[],diagnostic:diagnostic(e)});break}
 }
 return {target:'BTTC / BitTorrent (BTT)',status:checks.length?'SCHEMA_ADAPTED_METADATA_REVIEW':'SCHEMA_CAPTURED_CALL_HOLD',schemas,checks,market_data_calls:0,training_rows:0,credits_spent:'UNKNOWN',credentials_persisted:false};
}


const nimb=require('./nimb-tool-memory');
const BEACON_PRIOR={get_symbol_coverage:{ok:0,fail:0},resolve_market_data:{ok:0,fail:0}};
function toolErrorClass(r){
 const text=(Array.isArray(r?.content)?r.content:[]).filter(x=>x?.type==='text'&&typeof x.text==='string').map(x=>x.text.slice(0,1500)).join(' ').toLowerCase();
 const markers=directShape(r).markers;
 if(markers.includes('INSUFFICIENT_CREDITS')||/insufficient credits|quota exceeded|credit limit/.test(text))return 'QUOTA';
 if(markers.includes('RATE_LIMITED')||/rate.limit|too many requests/.test(text))return 'RATE';
 if(markers.includes('FORBIDDEN')||/unauthori[sz]ed|forbidden|permission denied/.test(text))return 'AUTH';
 if(markers.some(m=>['NOT_FOUND','UNKNOWN_SYMBOL','INVALID_SYMBOL','NO_DATA','UNSUPPORTED_SYMBOL','UNSUPPORTED_MARKET','UNSUPPORTED_FOR_VENUE','NO_MATCH','MARKET_NOT_FOUND'].includes(m))||/unknown symbol|invalid symbol|market not found|unsupported symbol|no data available/.test(text))return 'MARKET_UNCONFIRMED';
 if(/invalid (argument|parameter)|validation error|required field|schema mismatch/.test(text))return 'ARGUMENT';
 return r?.isError===true?'UNKNOWN_TOOL_ERROR':directShape(r).parsed?'STRUCTURED_REVIEW':'UNRECOGNIZED';
}
function toolPredict(state,name){const s=state[name];return (s.ok+1)/(s.ok+s.fail+2)}
function toolUpdate(state,name,outcome,enabled){if(enabled&&typeof outcome==='number')state[name][outcome===1?'ok':'fail']++;return toolPredict(state,name)}
async function adaptiveBeacon(tools,post,learning,emit=()=>{},savedEvents=null){
 const {plan,schemas}=schemaPlan(tools),memory=learning?nimb.restore(savedEvents):{state:JSON.parse(JSON.stringify(BEACON_PRIOR)),seen:new Set(),checkpoint:null},state=memory.state,events=[];
 // Coverage is independent of prior failed resolver; do not replay identical resolver parameters.
 const ordered=plan.filter(p=>p.name==='get_symbol_coverage');
 const resolver=plan.find(p=>p.name==='resolve_market_data');
 const schema=tools.find(t=>t?.name==='resolve_market_data')?.inputSchema;
 if(resolver&&schema&&savedEvents===null){
  const args={...resolver.args,start:'2026-12-06T00:00:00Z',end:'2026-12-07T00:00:00Z'};
  if(validateSchema(schema,args))ordered.push({...resolver,args});
 }
 const blocked=schemas.filter(x=>!ordered.some(p=>p.name===x.tool)).map(x=>({tool:x.tool,reason:x.status==='VALIDATED_ARGUMENTS'?'PREVIOUS_ARGUMENTS_NOT_REPLAYED_OR_RANGE_UNVALIDATED':x.status}));
 for(let i=0;i<ordered.length;i++){
  const p=ordered[i],before=toolPredict(state,p.name),t=Date.now();
  let e={tool:p.name,predicted:before,actual:null,loss:null,after:before,latency_ms:0,receipt_sha256:null,classification:'UNKNOWN'};
  try{
   const r=await post({jsonrpc:'2.0',id:60+i,method:'tools/call',params:{name:p.name,arguments:p.args}});
   e.classification=toolErrorClass(r);
   e.receipt_sha256=crypto.createHash('sha256').update(JSON.stringify(r)).digest('hex');
   // Endpoint success, not proof of market existence. Ambiguous data never counts as learning label.
   if(['QUOTA','RATE','AUTH','UNKNOWN_TOOL_ERROR','UNRECOGNIZED'].includes(e.classification))e.actual=null;
   else if(r?.isError===true)e.actual=0;
   else if(e.classification==='STRUCTURED_REVIEW'||e.classification==='MARKET_UNCONFIRMED')e.actual=1;
  }catch(err){const d=diagnostic(err);e.classification=[401,403].includes(d.status)?'AUTH':d.status===429?'RATE':d.status===402?'QUOTA':'TRANSPORT_UNKNOWN';}
  e.latency_ms=Math.max(0,Date.now()-t);
  if(e.actual!==null){e.loss=(before-e.actual)**2;e.admitted=learning&&nimb.admit(memory.seen,e);e.after=toolUpdate(state,p.name,e.actual,e.admitted)}else e.admitted=false;
  events.push(e);emit({event:'JANUS_BEACON_CALL',...e});
  if(['AUTH','RATE','QUOTA','TRANSPORT_UNKNOWN','UNKNOWN_TOOL_ERROR'].includes(e.classification))break;
 }
 return {schema:'janus.beacon.adaptive_tool.v1',time:new Date().toISOString(),mode:learning?'TOOL_LEARNING':'OBSERVE',learning_policy:learning?'1488_ALWAYS_ACTIVE':'OFFLINE_TEST_ONLY',checkpoint_scope:'GIT_PINNED_PLUS_SESSION_CANDIDATE',checkpoint:memory.checkpoint,state,events,blocked,schemas:schemas.map(x=>({tool:x.tool,status:x.status,sha256:x.schema_sha256??null})),credits_spent:null,market_rows:0,native_training:false,gs_changed:false};
}

async function probe(access,transport=fetch,task=false,savedEvents=null){
  const deadline=Date.now()+20000;
  let session,version;
  function fault(stage,kind,status=0,rpcCode=0,reason='NONE'){
    const e=new Error('MCP diagnostic');e.safe={stage,kind,status,rpcCode,reason};return e;
  }
  async function post(message){
    const stage=message.method;
    const headers={'Authorization':'Bearer '+access,'Content-Type':'application/json','Accept':'application/json, text/event-stream'};
    if(session)headers['Mcp-Session-Id']=session;
    if(version)headers['MCP-Protocol-Version']=version;
    let r;
    try{r=await transport(RESOURCE,{method:'POST',redirect:'error',signal:AbortSignal.timeout(['bttcdirect','bttcschema','beaconlearn','beaconobserve'].includes(task)?Math.max(1,Math.min(5000,deadline-Date.now())):8000),headers,body:JSON.stringify(message)})}
    catch(e){throw fault(stage,e?.name==='TimeoutError'||e?.name==='AbortError'?'TIMEOUT':'TRANSPORT')}
    if(!r.ok){await r.body?.cancel().catch(()=>{});throw fault(stage,'HTTP',r.status)}
    if(message.id===undefined){await r.body?.cancel().catch(()=>{});return null}
    const sid=r.headers.get('mcp-session-id');if(sid){if(sid.length>512||/[^\x21-\x7e]/.test(sid))throw fault(stage,'SESSION',r.status);session=sid}
    let data;
    try{data=await jsonBounded(r,message.id,4*1024*1024)}catch(e){throw fault(stage,'DECODE',r.status,0,e?.decodeReason||'INTERNAL')}
    if(data?.error)throw fault(stage,'RPC',r.status,Number.isInteger(data.error.code)?data.error.code:0);
    if(data?.jsonrpc!=='2.0'||data.id!==message.id||!data.result)throw fault(stage,'ENVELOPE',r.status);
    return data.result;
  }
  const init=await post({jsonrpc:'2.0',id:1,method:'initialize',params:{protocolVersion:'2025-11-25',capabilities:{},clientInfo:{name:'JANUS',version:'1.0.1'}}});
  if(!['2024-11-05','2025-03-26','2025-06-18','2025-11-25','2026-07-28'].includes(init.protocolVersion))throw fault('initialize','VERSION');
  version=init.protocolVersion;
  await post({jsonrpc:'2.0',method:'notifications/initialized'});
  const list=await post({jsonrpc:'2.0',id:2,method:'tools/list',params:{}});
  if(!Array.isArray(list.tools))throw fault('tools/list','SCHEMA');
  const result={count:list.tools.length,version};
  if(task==='beaconlearn'||task==='beaconobserve')result.beacon=await adaptiveBeacon(list.tools,post,true,e=>console.info(JSON.stringify(e)),savedEvents);
  else if(task==='bttcschema')result.bttc=await schemaIntelligence(list.tools,post);
  else if(task==='bttcdirect')result.bttc=await directDiscovery(list.tools,post);
  else if(task==='bttcdeep')result.bttc=await deepDiscovery(list.tools,post);
  else if(task)result.bttc=await bttcCatalog(list.tools,post);
  return result;
}
function diagnostic(e){
  const s=e?.safe;
  const stage=['initialize','notifications/initialized','tools/list','tools/call'].includes(s?.stage)?s.stage:'unknown';
  const kind=['TIMEOUT','TRANSPORT','HTTP','SESSION','DECODE','RPC','ENVELOPE','VERSION','SCHEMA'].includes(s?.kind)?s.kind:'INTERNAL';
  return {stage,kind,reason:['EMPTY','INVALID_JSON','EVENT_LIMIT','UNSUPPORTED_FORMAT','STREAM_TIMEOUT','STREAM_READ','BYTE_LIMIT','NO_MATCH'].includes(s?.reason)?s.reason:'NONE',status:Number.isInteger(s?.status)&&s.status>=100&&s.status<=599?s.status:0,rpcCode:Number.isInteger(s?.rpcCode)&&s.rpcCode>=-32768&&s.rpcCode<=-32000?s.rpcCode:0};
}
module.exports={common,page,random,challenge,cookie,getSession,stateMatches,hostOK,authorizeURL,exchange,refreshAccess,probe,diagnostic,catalogPlan,catalogRecords,bttcCatalog,deepPlan,deepRecords,deepDiscovery,directPlan,directShape,directDiscovery,validateSchema,schemaSummary,schemaPlan,schemaIntelligence,toolErrorClass,toolPredict,toolUpdate,adaptiveBeacon};
