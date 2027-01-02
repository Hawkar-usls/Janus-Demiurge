const c=require('../lib/oauth');
const dashboard=require('../lib/beacon-dashboard');
const vault=require('../lib/session-vault');
module.exports=async(req,res)=>{
 c.common(res);res.setHeader('Set-Cookie',c.cookie('',0));
 if(req.method!=='GET'||!c.hostOK(req))return c.page(res,400,'Неверный адрес','<p>Авторизация остановлена.</p>');
 const u=new URL(req.url,'https://janus-0xarchive-oauth.vercel.app');
 const session=c.getSession(req.headers.cookie);
 const state=u.searchParams.get('state'),code=u.searchParams.get('code');
 if(!session||!c.stateMatches(session.state,state)||u.searchParams.getAll('state').length!==1||u.searchParams.getAll('code').length!==1||u.searchParams.has('error')||!code||code.length>2048||/\s/.test(code))return c.page(res,400,'Согласие не подтверждено','<p>Сессия истекла, отменена или не совпала. Начни заново.</p><a href="/">На главную</a>');
 let token;
 try{token=await c.exchange(code,session.verifier,session.task==='beaconremember')}catch{return c.page(res,502,'OAuth HOLD','<p>Сервер не подтвердил обмен кода на разрешение чтения. Токены не сохранены.</p><a href="/">На главную</a>')}
 if(session.task==='beaconremember'){
   if(!token.refresh)return c.page(res,409,'REFRESH HOLD','<p>Провайдер не выдал пригодный refresh token. Долговременная сессия не создана.</p><a href="/beacon">BEACON</a>');
   try{const handle=await vault.create(token);res.setHeader('Set-Cookie',[c.cookie('',0),vault.cookie(handle)]);return c.page(res,200,'BEACON CONNECTED','<p>Сессия сохранена в зашифрованном хранилище. Следующие наблюдения запускаются без нового согласия, пока разрешение действует.</p><a href="/beacon">Открыть BEACON</a>');}catch{return c.page(res,503,'NIMB STORAGE HOLD','<p>Защищённое сохранение сессии не подтверждено. Повторный автоматический доступ не включён.</p><a href="/beacon">BEACON</a>');}
 }
 try{
   const p=await c.probe(token.access,fetch,session.task||false);
   console.info(JSON.stringify({event:'JANUS_MCP_PASS',count:p.count,version:p.version}));
   if(p.beacon){console.info(JSON.stringify({event:'JANUS_BEACON_SESSION',mode:p.beacon.mode,calls:p.beacon.events.length,labels:p.beacon.events.filter(x=>x.actual!==null).length,market_rows:0,credits_spent:null}));return dashboard.send(res,{...p.beacon,tools:p.count,protocol:p.version});}
   if(p.bttc&&session.task==='bttcschema'){
     console.info(JSON.stringify({event:'JANUS_BTTC_SCHEMA',...p.bttc}));
     const escape=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]);
     return c.page(res,200,'JANUS · SCHEMA INTELLIGENCE','<p>MCP PASS. '+escape(p.bttc.status)+'</p><p>Схемы и результаты:</p><pre style="white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px">'+escape(JSON.stringify({schemas:p.bttc.schemas,checks:p.bttc.checks},null,2))+'</pre><p>Историческое обучение не запущено. Токены не сохранены. Расход кредитов неизвестен.</p><a href="/">На главную</a>');
   }
   if(p.bttc){
     console.info(JSON.stringify({event:session.task==='bttcdirect'?'JANUS_BTTC_DIRECT':session.task==='bttcdeep'?'JANUS_BTTC_DEEP':'JANUS_BTTC_CATALOG',...p.bttc}));
     const safe=p.bttc.checks.map(x=>'<li>'+x.tool+' — '+x.status+'; records '+x.records+'; matches '+(x.matches.join(', ')||'0')+'; markers '+(x.markers||[]).join(', ')+'</li>').join('');
     return c.page(res,200,session.task==='bttcdirect'?'JANUS · BTTC DIRECT RESOLUTION':session.task==='bttcdeep'?'JANUS · BTTC DEEP DISCOVERY':'JANUS · BTTC CATALOG','<p>MCP PASS. Цель: BitTorrent (BTTC/BTT). '+p.bttc.status+'</p><ul>'+safe+'</ul><p>Дополнительные инструменты каталога: '+(p.bttc.inventory||[]).join(', ')+'</p><p>Пропущено: '+(p.bttc.skipped||[]).map(x=>x.tool+' '+x.reason).join(', ')+'</p><p>Выполнено только обнаружение рынка, не исторический запрос. Кредиты: точное списание неизвестно. Токены не сохранены. Обучение TACHYON пока не запущено.</p><a href="/">На главную</a>');
   }
   return c.page(res,200,'JANUS · MCP PASS','<p>Авторизация прошла. Сервер принял initialize и tools/list от JANUS.</p><p>Инструментов в первой странице: '+p.count+'. Протокол: '+p.version+'.</p><p>Refresh token: '+(token.refreshPresent?'выдан':'не выдан')+'.</p><p>Это разовый тест. Токены не сохранены, торговых вызовов нет. Постоянное подключение GitHub ещё не настроено.</p><a href="/">Закрыть сеанс</a>');
 }catch(e){const d=c.diagnostic(e);console.info(JSON.stringify({event:'JANUS_MCP_HOLD',...d}));return c.page(res,502,'OAuth PASS · MCP HOLD','<p>Согласие подтверждено, но MCP-сеанс не завершён. Токены не сохранены.</p><p>Диагностика: '+d.stage+' / '+d.kind+' / HTTP '+d.status+' / '+d.reason+' / RPC '+d.rpcCode+'</p><a href="/">На главную</a>')}
};
