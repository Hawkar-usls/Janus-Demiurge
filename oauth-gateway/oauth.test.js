const test=require('node:test'),assert=require('node:assert/strict'),c=require('./lib/oauth');
test('PKCE RFC7636',()=>assert.equal(c.challenge('dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk'),'E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM'));
test('exact scope, resource and callback',()=>{const u=new URL(c.authorizeURL(c.random(),c.random()));assert.equal(u.origin,'https://auth.0xarchive.io');assert.equal(u.searchParams.get('scope'),'mcp:market.read');assert.equal(u.searchParams.get('resource'),'https://mcp.0xarchive.io/mcp');assert.equal(u.searchParams.get('redirect_uri'),'https://janus-0xarchive-oauth.vercel.app/callback');assert.equal(u.searchParams.get('code_challenge_method'),'S256')});
test('session, mismatch, expiry, duplicate cookies',()=>{const s=c.random(),v=c.random();const h=c.cookie(s+'.'+v+'.'+Date.now(),600).split(';')[0];assert.equal(c.getSession(h).verifier,v);assert.equal(c.stateMatches(s,s),true);assert.equal(c.stateMatches(s,c.random()),false);assert.equal(c.getSession(h+'; '+h),null);assert.equal(c.getSession(c.cookie(s+'.'+v+'.'+(Date.now()-601000),600).split(';')[0]),null)});
test('host allowlist',()=>{assert.equal(c.hostOK({headers:{host:'evil.test'}}),false);assert.equal(c.hostOK({headers:{host:'janus-0xarchive-oauth.vercel.app'}}),true)});
test('callback rejects missing state without exchange',async()=>{const cb=require('./api/callback');let out='';const res={setHeader(){},end(x){out=x}};await cb({method:'GET',url:'/callback?code=x',headers:{host:'janus-0xarchive-oauth.vercel.app'}},res);assert.equal(res.statusCode,400);assert.match(out,/не подтверждено/)});

test('MCP handshake handles negotiated version, session and SSE',async()=>{
 const requests=[];
 const transport=async(url,opt)=>{const m=JSON.parse(opt.body);requests.push({m,h:opt.headers});
 if(m.method==='initialize')return new Response(JSON.stringify({jsonrpc:'2.0',id:1,result:{protocolVersion:'2025-06-18'}}),{headers:{'content-type':'application/json','mcp-session-id':'fake-session'}});
 if(m.method==='notifications/initialized')return new Response(null,{status:202});
 return new Response('data: '+JSON.stringify({jsonrpc:'2.0',id:2,result:{tools:[{name:'test'}]}})+'\n\n',{headers:{'content-type':'text/event-stream'}})
 };
 assert.deepEqual(await c.probe('fixture-token',transport),{count:1,version:'2025-06-18'});
 assert.equal(requests[1].h['MCP-Protocol-Version'],'2025-06-18');
 assert.equal(requests[2].h['Mcp-Session-Id'],'fake-session');
});
test('safe diagnostics do not reveal server body or token',async()=>{
 await assert.rejects(c.probe('fixture-token',async()=>new Response('secret response',{status:401})),e=>{assert.deepEqual(c.diagnostic(e),{stage:'initialize',kind:'HTTP',reason:'NONE',status:401,rpcCode:0});assert.ok(!JSON.stringify(c.diagnostic(e)).includes('secret'));return true});
});
test('diagnostic rejects untrusted text',()=>assert.deepEqual(c.diagnostic({safe:{stage:'<script>',kind:'secret',status:123456,rpcCode:999}}),{stage:'unknown',kind:'INTERNAL',reason:'NONE',status:0,rpcCode:0}));

async function fixtureList(body,contentType){
  return c.probe('fixture-token',async(url,opt)=>{
    const m=JSON.parse(opt.body);
    if(m.method==='initialize')return new Response(JSON.stringify({jsonrpc:'2.0',id:1,result:{protocolVersion:'2025-06-18'}}));
    if(m.method==='notifications/initialized')return new Response(null,{status:202});
    return new Response(body,{headers:{'content-type':contentType}});
  });
}
const responseList={jsonrpc:'2.0',id:2,result:{tools:[{name:'test'}]}};
test('large catalog beyond old 256KiB cap',async()=>{
 const big={...responseList,result:{tools:[{name:'large',description:'x'.repeat(400000)}]}};
 assert.equal((await fixtureList(JSON.stringify(big),'application/json')).count,1);
});
test('SSE CRLF, comments, unrelated messages and final event without blank line',async()=>{
 const raw=': keepalive\r\n\r\ndata: {"jsonrpc":"2.0","method":"notifications/message"}\r\n\r\ndata: '+JSON.stringify(responseList);
 assert.equal((await fixtureList(raw,'text/event-stream')).count,1);
});
test('SSE with generic content type and CR separators',async()=>{
 assert.equal((await fixtureList('event: message\rdata: '+JSON.stringify(responseList)+'\r\r','text/plain')).count,1);
});
test('JSON batch with exact matching ID',async()=>{
 assert.equal((await fixtureList(JSON.stringify([{jsonrpc:'2.0',id:77,result:{}},responseList]),'application/json')).count,1);
});
test('reject mismatched id and non JSON safely',async()=>{
 await assert.rejects(fixtureList(JSON.stringify({...responseList,id:99}),'application/json'),e=>c.diagnostic(e).reason==='NO_MATCH');
 await assert.rejects(fixtureList('<html>private</html>','text/html'),e=>c.diagnostic(e).reason==='UNSUPPORTED_FORMAT');
});
test('bounded catalog rejects oversize without printing content',async()=>{
 await assert.rejects(fixtureList(JSON.stringify({...responseList,result:{tools:[{name:'large',description:'x'.repeat(4200000)}]}}),'application/json'),e=>c.diagnostic(e).reason==='BYTE_LIMIT');
});

test('BTTC catalog task bound to browser session',()=>{
 const s=c.random(),v=c.random(),h=c.cookie(s+'.'+v+'.'+Date.now()+'.bttc',600).split(';')[0];
 assert.equal(c.getSession(h).task,'bttc');
});
test('catalog plan uses only advertised read tools with satisfied schema',()=>{
 const tools=[{name:'delete_account',inputSchema:{type:'object'}},{name:'get_instruments',inputSchema:{type:'object',properties:{}}},{name:'get_lighter_instruments',annotations:{readOnlyHint:false},inputSchema:{type:'object'}},{name:'get_spot_instruments',inputSchema:{type:'object',required:['unknown']}},{name:'search_symbols',inputSchema:{type:'object',properties:{query:{type:'string'}},required:['query']}}];
 assert.deepEqual(c.catalogPlan(tools),[{name:'get_instruments',args:{}},{name:'search_symbols',args:{query:'BTT'}}]);
});
test('exact symbol only, candidates are not training records',async()=>{
 const tools=[{name:'get_instruments',inputSchema:{type:'object'}}];
 const r=await c.bttcCatalog(tools,async m=>({content:[{type:'text',text:JSON.stringify({data:[{symbol:'BTC'},{symbol:'BTT-USDC'},{symbol:'1000BTT'},{symbol:'BTTC'}]})}]}));
 assert.deepEqual(r.checks[0].matches,['BTT-USDC','BTTC']);assert.equal(r.training_rows,0);assert.equal(r.market_data_calls,0);
});
test('no matched records is not proof of global absence',async()=>{
 const r=await c.bttcCatalog([{name:'get_instruments',inputSchema:{type:'object'}}],async()=>({structuredContent:{data:[{symbol:'BTC'}],has_more:true}}));
 assert.equal(r.checks[0].status,'PARTIAL_NO_MATCH');assert.equal(r.status,'CATALOG_CHECK_COMPLETE_NO_CONFIRMED_MATCH');
});
test('unadvertised or unsafe catalog tool is never invoked',async()=>{
 const r=await c.bttcCatalog([{name:'get_instruments',annotations:{destructiveHint:true},inputSchema:{type:'object'}}],async()=>{throw Error('unexpected call')});
 assert.equal(r.status,'NO_COMPATIBLE_CATALOG_TOOL');
});

test('deep task session accepted',()=>{const s=c.random(),v=c.random();assert.equal(c.getSession(c.cookie(s+'.'+v+'.'+Date.now()+'.bttcdeep',600).split(';')[0]).task,'bttcdeep')});
test('deep discovery skips previously checked venues and never calls trade methods',()=>{
 const tools=['get_instruments','get_lighter_instruments','get_spot_instruments','get_symbols','place_order'].map(name=>({name,inputSchema:{type:'object'}}));
 assert.deepEqual(c.deepPlan(tools),[{name:'get_spot_instruments',args:{}},{name:'get_symbols',args:{}}]);
});
test('deep discovery flags aliases without asserting identity',()=>{
 const r=c.deepRecords({structuredContent:{data:[{symbol:'1000BTT'},{symbol:'BTTUSDT'},{symbol:'xyz:BTT'},{symbol:'BTT-USDG'},{symbol:'BTC'},{symbol:'ABTT'},{name:'BitTorrent New'}]}});
 assert.deepEqual(r.matches,['1000BTT','BITTORRENT NEW','BTT-USDG','BTTUSDT','XYZ:BTT']);
});
test('deep discovery refuses unknown required fields and unsafe tools',()=>{
 assert.deepEqual(c.deepPlan([{name:'get_spot_instruments',inputSchema:{type:'object',required:['account']}},{name:'get_symbols',annotations:{destructiveHint:true},inputSchema:{type:'object'}}]),[]);
});
test('deep candidate never authorizes historical data or training',async()=>{
 const r=await c.deepDiscovery([{name:'get_spot_instruments',inputSchema:{type:'object'}}],async()=>({structuredContent:{data:[{symbol:'BTTC'}]}}));
 assert.equal(r.status,'CANDIDATE_REQUIRES_IDENTITY_AND_COVERAGE');assert.equal(r.market_data_calls,0);assert.equal(r.training_rows,0);
});

test('direct session is accepted',()=>{const s=c.random(),v=c.random();assert.equal(c.getSession(c.cookie(s+'.'+v+'.'+Date.now()+'.bttcdirect',600).split(';')[0]).task,'bttcdirect')});
const directTool=(name,properties={},required=[])=>({name,inputSchema:{type:'object',properties,required}});
const str={type:'string'};
const directTools=[directTool('get_spot_pairs'),directTool('resolve_market_data',{family:str,symbol:str,dataset:str,start:str,end:str},['family','symbol','dataset']),directTool('get_symbol_coverage',{exchange:{type:'string',enum:['spot']},symbol:str,from:str,to:str},['exchange','symbol']),directTool('get_rh_lighter_instruments')];
test('direct plan bounded and schema exact',()=>{
 const r=c.directPlan(directTools);assert.equal(r.plan.length,3);assert.equal(r.plan[0].name,'get_spot_pairs');assert.equal(r.plan[1].args.symbol,'BTT-USDC');assert.equal(r.plan[2].args.exchange,'spot');assert.equal(r.skipped[0].reason,'CALL_BUDGET');
});
test('direct plan rejects missing required field and wrong enum',()=>{
 const r=c.directPlan([directTool('resolve_market_data',{symbol:str},['symbol','unknown']),directTool('get_symbol_coverage',{exchange:{type:'string',enum:['lighter']},symbol:str})]);assert.equal(r.plan.length,0);
});
test('resolver echo does not prove a market',async()=>{
 const r=await c.directDiscovery(directTools.slice(1,2),async()=>({structuredContent:{symbol:'BTT-USDC',status:'ok'}}));assert.equal(r.status,'DIRECT_RESOLUTION_REVIEW_REQUIRED');assert.equal(r.checks[0].matches.length,0);assert.equal(r.training_rows,0);
});
test('direct records negative marker and no training',async()=>{
 const r=await c.directDiscovery(directTools.slice(2,3),async()=>({structuredContent:{code:'invalid_symbol'}}));assert.equal(r.checks[0].status,'NEGATIVE_PROVIDER_MARKER');assert.equal(r.market_data_calls,0);
});
test('direct stops on provider quota marker',async()=>{
 let n=0;const r=await c.directDiscovery(directTools,async()=>{n++;return {structuredContent:{code:'insufficient_credits'}}});assert.equal(n,1);assert.equal(r.checks.length,1);
});

test('schema task session',()=>{const s=c.random(),v=c.random();assert.equal(c.getSession(c.cookie(s+'.'+v+'.'+Date.now()+'.bttcschema',600).split(';')[0]).task,'bttcschema')});
test('enum without type and nullable union accepted',()=>{assert.equal(c.validateSchema({enum:['spot','hip3']},'spot'),true);assert.equal(c.validateSchema({anyOf:[{type:'string'},{type:'null'}]},'BTT-USDC'),true)});
test('unsupported schema fails closed',()=>{assert.equal(c.validateSchema({type:'string',pattern:'^BTC$'},'BTT'),false);assert.equal(c.validateSchema({$ref:'#/$defs/A'},'BTT'),false)});
test('oneOf must match exactly one branch',()=>{assert.equal(c.validateSchema({oneOf:[{type:'string'},{enum:['BTT']}]},'BTT'),false)});
test('required unknown fields block requests',()=>{const r=c.schemaPlan([directTool('get_symbol_coverage',{exchange:str,symbol:str,account:str},['exchange','symbol','account'])]);assert.equal(r.plan.length,0)});
test('coverage schema supports enum and union without guessing',()=>{const r=c.schemaPlan([directTool('get_symbol_coverage',{exchange:{enum:['spot','hip3']},symbol:{anyOf:[str,{type:'null'}]}},['exchange','symbol'])]);assert.deepEqual(r.plan,[{name:'get_symbol_coverage',args:{exchange:'spot',symbol:'BTT-USDC'}}]);assert.equal(r.schemas[1].status,'VALIDATED_ARGUMENTS')});
test('schema snapshot excludes descriptions and defaults',()=>{const r=c.schemaSummary({type:'object',description:'untrusted',properties:{symbol:{type:'string',default:'private'}}});assert.equal(JSON.stringify(r).includes('private'),false);assert.equal(JSON.stringify(r).includes('untrusted'),false)});
test('schema task does not repeat catalogs or train',async()=>{let n=0;const r=await c.schemaIntelligence([directTool('get_spot_pairs'),directTool('get_symbol_coverage',{exchange:str,symbol:str},['exchange','symbol'])],async m=>{n++;assert.equal(m.params.name,'get_symbol_coverage');return {structuredContent:{code:'invalid_symbol'}}});assert.equal(n,1);assert.equal(r.checks[0].status,'NEGATIVE_PROVIDER_MARKER');assert.equal(r.training_rows,0)});

test('beacon learns a classified tool error only after forecasting',async()=>{
 const r=await c.adaptiveBeacon([directTool('get_symbol_coverage',{exchange:str,symbol:str},['exchange','symbol'])],async()=>({isError:true,content:[{type:'text',text:'invalid symbol'}]}),true);
 assert.equal(r.events[0].predicted,9/10);assert.equal(r.events[0].actual,0);assert.equal(r.events[0].loss,(9/10)**2);assert.equal(r.events[0].after,9/11);assert.equal(r.market_rows,0);assert.equal(r.native_training,false);
});
test('observe mode never updates predictor',async()=>{
 const r=await c.adaptiveBeacon([directTool('get_symbol_coverage',{exchange:str,symbol:str},['exchange','symbol'])],async()=>({structuredContent:{status:'ok'}}),false);
 assert.equal(r.events[0].after,.5);assert.equal(r.state.get_symbol_coverage.ok,0);
});
test('unknown transport does not become a training label',async()=>{
 const r=await c.adaptiveBeacon([directTool('get_symbol_coverage',{exchange:str,symbol:str},['exchange','symbol'])],async()=>{throw Error('secret')},true);
 assert.equal(r.events[0].actual,null);assert.equal(r.events[0].loss,null);assert.equal(r.state.get_symbol_coverage.fail,0);
});
test('beacon never repeats unvalidated resolver range',async()=>{
 const r=await c.adaptiveBeacon([directTool('resolve_market_data',{family:str,symbol:str,dataset:str,end:{$ref:'#/$defs/End'}},['family','symbol','dataset'])],async()=>{throw Error('unexpected')},true);
 assert.equal(r.events.length,0);assert.equal(r.blocked[0].tool,'resolve_market_data');
});
test('beacon session modes validated',()=>{const s=c.random(),v=c.random();for(const m of ['beaconlearn','beaconobserve'])assert.equal(c.getSession(c.cookie(s+'.'+v+'.'+Date.now()+'.'+m,600).split(';')[0]).task,m)});
test('quota error halts further calls',async()=>{
 let n=0;const r=await c.adaptiveBeacon(directTools,async()=>{n++;return {isError:true,structuredContent:{code:'insufficient_credits'}}},true);
 assert.equal(n,1);assert.equal(r.events[0].classification,'QUOTA');
});

test('dashboard renders unknown for unavailable signals and escapes server data',()=>{
 const d=require('./lib/beacon-dashboard');const html=d.render(null);assert.match(html,/UNKNOWN/);assert.match(html,/112269/);assert.match(html,/1488/);assert.match(html,/BINANCE/);
 const x=d.render({events:[{tool:'<script>alert(1)</script>',predicted:.5,after:.5,actual:null}],blocked:[],mode:'OBSERVE'});assert.ok(!x.includes('<script>alert(1)</script>'));
});

test('beacon dashboard exposes real controls and interval recommendation without polling',()=>{
 const d=require('./lib/beacon-dashboard'),s=d.render({events:[{tool:'get_symbol_coverage',predicted:.5,actual:0,loss:.25,after:1/3,receipt_sha256:'a'}],mode:'TOOL_LEARNING',blocked:[]});assert.match(s,/J · REPLAY/);assert.match(s,/180 s/);assert.match(s,/min="0"/);assert.match(s,/restorebrightness/);assert.match(s,/без автозапросов/);
});

test('legacy observe entry starts learning mode',()=>{
 const start=require('./api/start');const headers={};start({method:'GET',url:'/api/start?task=beaconobserve',headers:{host:'janus-0xarchive-oauth.vercel.app'}},{setHeader:(k,v)=>headers[k]=v,end:()=>{}});
 assert.equal(c.getSession(headers['Set-Cookie'].split(';')[0]).task,'beaconlearn');
});
test('quota failure remains unknown, not negative skill label',async()=>{
 const r=await c.adaptiveBeacon(directTools,async()=>({isError:true,structuredContent:{code:'insufficient_credits'}}),true);
 assert.equal(r.events[0].actual,null);assert.equal(r.events[0].loss,null);assert.equal(r.state.get_symbol_coverage.fail,0);
});
test('dashboard declares always on without claiming background training',()=>{
 const d=require('./lib/beacon-dashboard');assert.match(d.render(null),/1488 · ALWAYS ON/);assert.match(d.render(null),/Опрос панели ручной/);
});

test('NIMB restores eight pinned observations deterministically',()=>{
 const n=require('./lib/nimb-tool-memory'),a=n.restore(),b=n.restore();assert.deepEqual(a.state,b.state);assert.equal(a.checkpoint.count,8);assert.equal(a.state.get_symbol_coverage.ok,8);assert.equal(c.toolPredict(a.state,'get_symbol_coverage'),9/10);assert.equal(a.checkpoint.journal_sha256,b.checkpoint.journal_sha256);
});
test('NIMB rejects duplicate and cross-scope replay',()=>{
 const n=require('./lib/nimb-tool-memory');assert.throws(()=>n.replay({...n.journal,events:[...n.journal.events,n.journal.events[0]]}),/duplicate/);assert.throws(()=>n.replay({...n.journal,scope:'other'}),/invalid journal/);
});
test('NIMB unknown and duplicate are never admitted',()=>{
 const n=require('./lib/nimb-tool-memory'),a=n.restore();assert.equal(n.admit(a.seen,n.journal.events[0]),false);assert.equal(n.admit(a.seen,{actual:null,receipt_sha256:'a'.repeat(64),classification:'STRUCTURED_REVIEW'}),false);
});
test('NIMB repeated process start restores 9/10 rather than cold 1/2',async()=>{
 const tools=[directTool('get_symbol_coverage',{exchange:str,symbol:str},['exchange','symbol'])];const post=async()=>({structuredContent:{status:'ok'}});
 const a=await c.adaptiveBeacon(tools,post,true);const b=await c.adaptiveBeacon(tools,post,true);assert.equal(a.events[0].predicted,9/10);assert.equal(b.events[0].predicted,9/10);assert.equal(a.events[0].after,10/11);assert.equal(a.checkpoint.count,8);
});

test('private vault encryption roundtrip and wrong handle rejected',()=>{
 const v=require('./lib/session-vault'),h=c.random(),other=c.random(),token={access:'fixture-access',refresh:'fixture-refresh',expiresAt:0},state=v.initial(token);const x=v.seal(h,state);assert.ok(!x.includes('fixture-refresh'));assert.deepEqual(v.unseal(h,x),state);assert.throws(()=>v.unseal(other,x));assert.notEqual(v.path(h),v.path(other));
});
test('session cookie opaque, strict, host-bound and duplicate rejected',()=>{
 const v=require('./lib/session-vault'),h=c.random(),s=v.cookie(h);assert.match(s,/HttpOnly/);assert.match(s,/SameSite=Strict/);assert.equal(v.handle({cookie:s.split(';')[0]}),h);assert.equal(v.handle({cookie:s.split(';')[0]+'; '+s.split(';')[0]}),null);assert.equal(v.postAllowed({method:'POST',headers:{host:'janus-0xarchive-oauth.vercel.app',origin:'https://evil.test'}}),false);
});
test('no arbitrary daily cap or cooldown; provider and CAS holds remain',()=>{
 const v=require('./lib/session-vault'),d=v.initial({access:'a',refresh:'r',expiresAt:0},100000),l=v.lock(d,100000);assert.equal(v.eligible(l,100001),'BUSY');assert.equal(v.eligible({...l,busy:false,daily:999},100001),'READY');const b=v.outcomePolicy(l,'RATE',100001);assert.equal(v.eligible({...l,busy:false,...b},100002),'PROVIDER_BACKOFF');assert.equal(v.eligible({...l,busy:false,...b},b.retryAt),'READY');assert.equal(v.eligible({...l,busy:false,...v.outcomePolicy(l,'QUOTA')},200000),'QUOTA_HOLD');
});
test('durable append deduplicates and restores next estimate',()=>{
 const v=require('./lib/session-vault'),n=require('./lib/nimb-tool-memory'),e={tool:'get_symbol_coverage',actual:1,classification:'STRUCTURED_REVIEW',receipt_sha256:'a'.repeat(64),admitted:true,latency_ms:3},a=v.append(n.journal.events,{events:[e,e]});assert.equal(a.length,9);assert.equal(c.toolPredict(n.restore(a).state,'get_symbol_coverage'),10/11);
});
test('refresh uses exact scope resource and rotation, not user visible',async()=>{
 let input;const r=await c.refreshAccess('fixture-refresh',async(url,opt)=>{input=Object.fromEntries(opt.body);assert.equal(url,'https://auth.0xarchive.io/oauth/token');return new Response(JSON.stringify({access_token:'fixture-access',refresh_token:'rotated',token_type:'Bearer',scope:'mcp:market.read',expires_in:300}));});assert.equal(input.grant_type,'refresh_token');assert.equal(input.resource,'https://mcp.0xarchive.io/mcp');assert.equal(r.refresh,'rotated');assert.ok(r.expiresAt>Date.now());
});
test('persistent panel submits POST, not OAuth redirect',()=>{const d=require('./lib/beacon-dashboard');assert.match(d.render(null,{status:'READY'}),/method="post" action="\/api\/beacon-run"/);assert.match(d.render(null),/task=beaconremember/);});

test('cloud snapshot is attributed and not presented as BTTC or continuous feed',()=>{const d=require('./lib/beacon-dashboard');const s=d.render(null);assert.match(s,/249699/);assert.match(s,/BTC \/ hyperliquid/);assert.match(s,/Не непрерывный поток/);assert.match(s,/фиксированного дневного лимита/);});

test('R3 panel shows real weights steps, continuity and market scope',()=>{const d=require('./lib/beacon-dashboard');const s=d.render(null);assert.match(s,/204/);assert.match(s,/NEURAL BRAINWAVE/);assert.match(s,/НЕ BTTC/);assert.match(s,/Автопланировщик и непрерывный поток пока HOLD/);});
