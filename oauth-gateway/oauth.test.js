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
 await assert.rejects(c.probe('fixture-token',async()=>new Response('secret response',{status:401})),e=>{assert.deepEqual(c.diagnostic(e),{stage:'initialize',kind:'HTTP',status:401,rpcCode:0});assert.ok(!JSON.stringify(c.diagnostic(e)).includes('secret'));return true});
});
test('diagnostic rejects untrusted text',()=>assert.deepEqual(c.diagnostic({safe:{stage:'<script>',kind:'secret',status:123456,rpcCode:999}}),{stage:'unknown',kind:'INTERNAL',status:0,rpcCode:0}));
