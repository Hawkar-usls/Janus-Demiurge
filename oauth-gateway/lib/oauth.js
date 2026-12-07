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
async function exchange(code,verifier){
  const r=await fetch(TOKEN,{method:'POST',redirect:'error',signal:AbortSignal.timeout(8000),headers:{'Content-Type':'application/x-www-form-urlencoded','Accept':'application/json'},body:new URLSearchParams({grant_type:'authorization_code',client_id:CLIENT,code,redirect_uri:REDIRECT,code_verifier:verifier,resource:RESOURCE})});
  if(!r.ok)throw Error('token exchange');
  const data=await jsonBounded(r);
  if(typeof data.access_token!=='string'||data.access_token.length<1||data.access_token.length>16000||/\s/.test(data.access_token)||String(data.token_type).toLowerCase()!=='bearer'||(data.scope!==undefined&&data.scope!==SCOPE))throw Error('scope or token');
  return {access:data.access_token,refreshPresent:typeof data.refresh_token==='string'};
}
async function probe(access,transport=fetch){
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
    try{r=await transport(RESOURCE,{method:'POST',redirect:'error',signal:AbortSignal.timeout(8000),headers,body:JSON.stringify(message)})}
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
  return {count:list.tools.length,version};
}
function diagnostic(e){
  const s=e?.safe;
  const stage=['initialize','notifications/initialized','tools/list'].includes(s?.stage)?s.stage:'unknown';
  const kind=['TIMEOUT','TRANSPORT','HTTP','SESSION','DECODE','RPC','ENVELOPE','VERSION','SCHEMA'].includes(s?.kind)?s.kind:'INTERNAL';
  return {stage,kind,reason:['EMPTY','INVALID_JSON','EVENT_LIMIT','UNSUPPORTED_FORMAT','STREAM_TIMEOUT','STREAM_READ','BYTE_LIMIT','NO_MATCH'].includes(s?.reason)?s.reason:'NONE',status:Number.isInteger(s?.status)&&s.status>=100&&s.status<=599?s.status:0,rpcCode:Number.isInteger(s?.rpcCode)&&s.rpcCode>=-32768&&s.rpcCode<=-32000?s.rpcCode:0};
}
module.exports={common,page,random,challenge,cookie,getSession,stateMatches,hostOK,authorizeURL,exchange,probe,diagnostic};
