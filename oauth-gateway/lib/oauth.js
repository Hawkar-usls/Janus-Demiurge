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
  res.end('<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>JANUS OAuth</title><style>body{font:17px system-ui;background:#101827;color:#e8eef9;margin:0;padding:32px 20px}main{max-width:600px;margin:auto}a,button{display:inline-block;background:#e8eef9;color:#101827;padding:14px 20px;border:0;border-radius:8px;text-decoration:none;font:inherit}p{line-height:1.5}small{color:#b9c6d8}</style><main><small>JANUS / KEY × MCP CORE</small><h1>'+title+'</h1>'+body+'</main>');
}
function random(){return crypto.randomBytes(32).toString('base64url')}
function challenge(v){return crypto.createHash('sha256').update(v).digest('base64url')}
function cookie(value,maxAge){return SESSION+'='+value+'; Path=/; Secure; HttpOnly; SameSite=Lax; Max-Age='+maxAge}
function getSession(h){
  const values=(h||'').split(';').map(x=>x.trim()).filter(x=>x.startsWith(SESSION+'='));
  if(values.length!==1)return null;
  const [state,verifier,issued,extra]=values[0].slice(SESSION.length+1).split('.');
  if(extra!==undefined||!/^[-_A-Za-z0-9]{43}$/.test(state)||!/^[-_A-Za-z0-9]{43}$/.test(verifier)||!/^\d{13}$/.test(issued))return null;
  const age=Date.now()-Number(issued);if(age<0||age>600000)return null;
  return {state,verifier};
}
function stateMatches(a,b){return typeof b==='string'&&/^[-_A-Za-z0-9]{43}$/.test(b)&&crypto.timingSafeEqual(Buffer.from(a),Buffer.from(b))}
function hostOK(req){return req.headers.host==='janus-0xarchive-oauth.vercel.app'}
function authorizeURL(state,verifier){
  const u=new URL(AUTH);
  u.search=new URLSearchParams({client_id:CLIENT,response_type:'code',redirect_uri:REDIRECT,scope:SCOPE,resource:RESOURCE,state,code_challenge:challenge(verifier),code_challenge_method:'S256'}).toString();
  return u.toString();
}
async function jsonBounded(r, wantedId){
  const rd=r.body?.getReader();if(!rd)throw Error('empty');
  const decoder=new TextDecoder();let buf='',total=0;
  const sse=(r.headers.get('content-type')||'').includes('text/event-stream');
  try{
    while(true){
      const {done,value}=await rd.read();if(done)break;
      total+=value.byteLength;if(total>262144)throw Error('cap');
      buf+=decoder.decode(value,{stream:true});
      if(sse){
        let m;
        while((m=/\r?\n\r?\n/.exec(buf))){
          const event=buf.slice(0,m.index);buf=buf.slice(m.index+m[0].length);
          const raw=event.split(/\r?\n/).filter(x=>x.startsWith('data:')).map(x=>x.slice(5).trimStart()).join('\n');
          if(raw){let obj=JSON.parse(raw);if(obj.id===wantedId)return obj}
        }
      }
    }
    if(sse)throw Error('no matching response');
    return JSON.parse(buf+decoder.decode());
  }finally{await rd.cancel().catch(()=>{})}
}
async function exchange(code,verifier){
  const r=await fetch(TOKEN,{method:'POST',redirect:'error',signal:AbortSignal.timeout(8000),headers:{'Content-Type':'application/x-www-form-urlencoded','Accept':'application/json'},body:new URLSearchParams({grant_type:'authorization_code',client_id:CLIENT,code,redirect_uri:REDIRECT,code_verifier:verifier,resource:RESOURCE})});
  if(!r.ok)throw Error('token exchange');
  const data=await jsonBounded(r);
  if(typeof data.access_token!=='string'||data.access_token.length<1||data.access_token.length>16000||/\s/.test(data.access_token)||String(data.token_type).toLowerCase()!=='bearer'||(data.scope!==undefined&&data.scope!==SCOPE))throw Error('scope or token');
  return {access:data.access_token,refreshPresent:typeof data.refresh_token==='string'};
}
async function probe(access,transport=fetch){
  let session,version;
  function fault(stage,kind,status=0,rpcCode=0){
    const e=new Error('MCP diagnostic');e.safe={stage,kind,status,rpcCode};return e;
  }
  async function post(message){
    const stage=message.method;
    const headers={'Authorization':'Bearer '+access,'Content-Type':'application/json','Accept':'application/json, text/event-stream'};
    if(session)headers['Mcp-Session-Id']=session;
    if(version)headers['MCP-Protocol-Version']=version;
    let r;
    try{r=await transport(RESOURCE,{method:'POST',redirect:'error',signal:AbortSignal.timeout(8000),headers,body:JSON.stringify(message)})}
    catch(e){throw fault(stage,e?.name==='TimeoutError'||e?.name==='AbortError'?'TIMEOUT':'TRANSPORT')}
    if(!r.ok){await r.body?.cancel().catch(()=>{});throw fault(stage,'HTTP',r.status)}
    if(message.id===undefined){await r.body?.cancel().catch(()=>{});return null}
    const sid=r.headers.get('mcp-session-id');if(sid){if(sid.length>512||/[^\x21-\x7e]/.test(sid))throw fault(stage,'SESSION',r.status);session=sid}
    let data;
    try{data=await jsonBounded(r,message.id)}catch{throw fault(stage,'DECODE',r.status)}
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
  return {count:list.tools.length,version};
}
function diagnostic(e){
  const s=e?.safe;
  const stage=['initialize','notifications/initialized','tools/list'].includes(s?.stage)?s.stage:'unknown';
  const kind=['TIMEOUT','TRANSPORT','HTTP','SESSION','DECODE','RPC','ENVELOPE','VERSION','SCHEMA'].includes(s?.kind)?s.kind:'INTERNAL';
  return {stage,kind,status:Number.isInteger(s?.status)&&s.status>=100&&s.status<=599?s.status:0,rpcCode:Number.isInteger(s?.rpcCode)&&s.rpcCode>=-32768&&s.rpcCode<=-32000?s.rpcCode:0};
}
module.exports={common,page,random,challenge,cookie,getSession,stateMatches,hostOK,authorizeURL,exchange,probe,diagnostic};
