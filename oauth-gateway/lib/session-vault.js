'use strict';
const crypto=require('node:crypto'),nimb=require('./nimb-tool-memory');
const NAME='__Host-janus_memory',TTL=30*86400,ORIGIN='https://janus-0xarchive-oauth.vercel.app';
const valid=x=>typeof x==='string'&&/^[A-Za-z0-9_-]{43}$/.test(x);
function handle(headers){const a=(headers?.cookie||'').split(';').map(x=>x.trim()).filter(x=>x.startsWith(NAME+'='));const h=a.length===1?a[0].slice(NAME.length+1):null;return valid(h)?h:null}
function cookie(h,maxAge=TTL){return NAME+'='+h+'; Path=/; Secure; HttpOnly; SameSite=Strict; Max-Age='+maxAge}
function path(h){if(!valid(h))throw Error('invalid session');return 'sessions/'+crypto.createHash('sha256').update('janus-vault-path-v1:'+h).digest('hex')+'.json'}
function key(h){if(!valid(h))throw Error('invalid session');return crypto.createHash('sha256').update('janus-vault-key-v1:'+h).digest()}
function seal(h,data){const iv=crypto.randomBytes(12),c=crypto.createCipheriv('aes-256-gcm',key(h),iv);c.setAAD(Buffer.from(path(h)));const body=Buffer.concat([c.update(JSON.stringify(data),'utf8'),c.final()]);return JSON.stringify({v:1,iv:iv.toString('base64url'),tag:c.getAuthTag().toString('base64url'),body:body.toString('base64url')})}
function unseal(h,raw){if(typeof raw!=='string'||raw.length>3000000)throw Error('vault size');const x=JSON.parse(raw);if(x.v!==1)throw Error('vault version');const d=crypto.createDecipheriv('aes-256-gcm',key(h),Buffer.from(x.iv,'base64url'));d.setAAD(Buffer.from(path(h)));d.setAuthTag(Buffer.from(x.tag,'base64url'));return JSON.parse(Buffer.concat([d.update(Buffer.from(x.body,'base64url')),d.final()]).toString('utf8'))}
function postAllowed(req){return req.method==='POST'&&req.headers?.host==='janus-0xarchive-oauth.vercel.app'&&req.headers?.origin===ORIGIN}
function initial(token,now=Date.now()){return {v:1,token:{access:token.access,refresh:token.refresh,expiresAt:token.expiresAt},expires:now+TTL*1000,busy:false,lastStart:0,day:'',daily:0,events:nimb.journal.events,last:null}}
function eligible(d,now=Date.now()){if(d?.v!==1||d.expires<=now)return 'EXPIRED';if(d.busy)return 'BUSY';if(d.providerHold==='QUOTA')return 'QUOTA_HOLD';if(d.providerHold==='AUTH')return 'RECONNECT';if((d.retryAt||0)>now)return 'PROVIDER_BACKOFF';if(!d.token?.refresh)return 'RECONNECT';return 'READY'}
function lock(d,now=Date.now()){if(eligible(d,now)!=='READY')throw Error('not ready');const day=new Date(now).toISOString().slice(0,10);return {...d,busy:true,lastStart:now,day,daily:d.day===day?d.daily+1:1}}
function outcomePolicy(d,classification,now=Date.now()){
 if(classification==='QUOTA')return {providerHold:'QUOTA',retryAt:0,failStreak:d.failStreak||0};
 if(classification==='AUTH')return {providerHold:'AUTH',retryAt:0,failStreak:d.failStreak||0};
 if(['RATE','TRANSPORT_UNKNOWN','UNKNOWN_TOOL_ERROR'].includes(classification)){
  const streak=Math.min(8,(d.failStreak||0)+1);
  return {providerHold:null,retryAt:now+Math.min(3600000,15000*2**streak),failStreak:streak};
 }
 return {providerHold:null,retryAt:0,failStreak:0};
}
function append(events,run){
 const out=events.slice(),seen=new Set(nimb.replay({...nimb.journal,events}).receipts);
 for(const e of run.events||[]){
  if(e.tool!=='get_symbol_coverage'||e.admitted!==true||out.length>=10000)continue;
  if(nimb.admit(seen,e))out.push({tool:e.tool,actual:e.actual,classification:e.classification,receipt_sha256:e.receipt_sha256,latency_ms:e.latency_ms});
 }
 nimb.replay({...nimb.journal,events:out});return out;
}
const sdk=()=>import('@vercel/blob');
async function write(h,d,etag=null){const {put}=await sdk();return put(path(h),seal(h,d),{access:'private',addRandomSuffix:false,allowOverwrite:etag!==null,...(etag?{ifMatch:etag}:{}),contentType:'application/json',abortSignal:AbortSignal.timeout(4000)})}
async function read(h){const {get}=await sdk();const r=await get(path(h),{access:'private',useCache:false,abortSignal:AbortSignal.timeout(4000)});if(!r||r.statusCode!==200||!r.stream||!r.blob?.etag)throw Error('session absent');const reader=r.stream.getReader();let size=0;const parts=[];try{while(true){const x=await reader.read();if(x.done)break;size+=x.value.byteLength;if(size>3000000)throw Error('vault too large');parts.push(Buffer.from(x.value))}}finally{void reader.cancel().catch(()=>{})}return {data:unseal(h,Buffer.concat(parts).toString('utf8')),etag:r.blob.etag}}
async function create(token){if(!token.refresh)throw Error('refresh unavailable');const h=crypto.randomBytes(32).toString('base64url');await write(h,initial(token));return h}
async function forget(h){const {data,etag}=await read(h);if(data.busy&&Date.now()-data.lastStart<120000)throw Error('session busy');const {del}=await sdk();await del(path(h),{ifMatch:etag,abortSignal:AbortSignal.timeout(4000)})}
module.exports={handle,cookie,path,seal,unseal,postAllowed,initial,eligible,lock,append,write,read,create,forget,outcomePolicy};
