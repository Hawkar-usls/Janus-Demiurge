const c=require('../lib/oauth');
module.exports=async(req,res)=>{
 c.common(res);res.setHeader('Set-Cookie',c.cookie('',0));
 if(req.method!=='GET'||!c.hostOK(req))return c.page(res,400,'Неверный адрес','<p>Авторизация остановлена.</p>');
 const u=new URL(req.url,'https://janus-0xarchive-oauth.vercel.app');
 const session=c.getSession(req.headers.cookie);
 const state=u.searchParams.get('state'),code=u.searchParams.get('code');
 if(!session||!c.stateMatches(session.state,state)||u.searchParams.getAll('state').length!==1||u.searchParams.getAll('code').length!==1||u.searchParams.has('error')||!code||code.length>2048||/\s/.test(code))return c.page(res,400,'Согласие не подтверждено','<p>Сессия истекла, отменена или не совпала. Начни заново.</p><a href="/">На главную</a>');
 let token;
 try{token=await c.exchange(code,session.verifier)}catch{return c.page(res,502,'OAuth HOLD','<p>Сервер не подтвердил обмен кода на разрешение чтения. Токены не сохранены.</p><a href="/">На главную</a>')}
 try{
   const p=await c.probe(token.access);
   console.info(JSON.stringify({event:'JANUS_MCP_PASS',count:p.count,version:p.version}));
   return c.page(res,200,'JANUS · MCP PASS','<p>Авторизация прошла. Сервер принял initialize и tools/list от JANUS.</p><p>Инструментов в первой странице: '+p.count+'. Протокол: '+p.version+'.</p><p>Refresh token: '+(token.refreshPresent?'выдан':'не выдан')+'.</p><p>Это разовый тест. Токены не сохранены, торговых вызовов нет. Постоянное подключение GitHub ещё не настроено.</p><a href="/">Закрыть сеанс</a>');
 }catch(e){const d=c.diagnostic(e);console.info(JSON.stringify({event:'JANUS_MCP_HOLD',...d}));return c.page(res,502,'OAuth PASS · MCP HOLD','<p>Согласие подтверждено, но MCP-сеанс не завершён. Токены не сохранены.</p><p>Диагностика: '+d.stage+' / '+d.kind+' / HTTP '+d.status+' / '+d.reason+' / RPC '+d.rpcCode+'</p><a href="/">На главную</a>')}
};
