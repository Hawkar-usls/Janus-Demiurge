const c=require('../lib/oauth'),v=require('../lib/session-vault'),d=require('../lib/beacon-dashboard'),n=require('../lib/nimb-tool-memory');
module.exports=async(req,res)=>{
 c.common(res);
 if(!v.postAllowed(req))return c.page(res,403,'BEACON HOLD','<p>Запрос не из панели.</p><a href="/beacon">BEACON</a>');
 const h=v.handle(req.headers);if(!h)return c.page(res,401,'CONNECT REQUIRED','<p>Сохранённая сессия отсутствует.</p><a href="/beacon">BEACON</a>');
 let locked,etag;
 try{const r=await v.read(h);const status=v.eligible(r.data);if(status!=='READY')return c.page(res,409,status,'<p>Сессия пока не готова. Фиксированного суточного лимита нет. Действует защита при исчерпании квоты, отказе провайдера или незавершённой записи. При BUSY после сбоя не повторяй refresh.</p><a href="/beacon">BEACON</a>');locked=v.lock(r.data);const w=await v.write(h,locked,r.etag);etag=w.etag;if(!etag)throw Error('missing CAS');}catch{return c.page(res,409,'NIMB LOCK HOLD','<p>Не удалось атомарно зарезервировать запуск. Внешнего вызова не было.</p><a href="/beacon">BEACON</a>')}
 let token=locked.token,run=null,classification='TRANSPORT_UNKNOWN';
 try{if(!token.access||token.expiresAt<=Date.now()+60000)token=await c.refreshAccess(token.refresh);}
 catch{try{await v.write(h,{...locked,busy:false,token:null},etag)}catch{}return c.page(res,401,'REFRESH HOLD','<p>Обновление OAuth не подтверждено. Повторное согласие требуется только при отзыве или сбое обновления.</p><a href="/beacon">BEACON</a>')}
 try{
  // Persist rotation while locked BEFORE the market call; a crash cannot replay the previous refresh token.
  const w=await v.write(h,{...locked,token},etag);etag=w.etag;if(!etag)throw Error('missing CAS');
 }catch{return c.page(res,503,'NIMB TOKEN COMMIT HOLD','<p>Обновлённый токен не сохранён надёжно. Рыночный вызов заблокирован.</p><a href="/beacon">BEACON</a>')}
 try{const p=await c.probe(token.access,fetch,'beaconlearn',locked.events);run={...p.beacon,tools:p.count,protocol:p.version};classification=run.events.at(-1)?.classification||'NO_OBSERVATION';}
 catch(e){const diag=c.diagnostic(e);classification=diag.status===402?'QUOTA':diag.status===429?'RATE':diag.status===401||diag.status===403?'AUTH':'TRANSPORT_UNKNOWN';if(classification==='AUTH')token={...token,access:null,expiresAt:0};}
 try{const events=run?v.append(locked.events,run):locked.events;const checkpoint=n.restore(events).checkpoint;if(run)run={...run,checkpoint_after:checkpoint,durable:true};await v.write(h,{...locked,...v.outcomePolicy(locked,classification),token,busy:false,events,last:run||locked.last},etag);console.info(JSON.stringify({event:'JANUS_NIMB_COMMIT',count:checkpoint.count,added:events.length-locked.events.length,market_rows:0,refresh_session:true,classification}));res.statusCode=303;res.setHeader('Location','/beacon');return res.end();}
 catch{return c.page(res,503,'NIMB COMMIT HOLD','<p>Сохранение результата не подтверждено. Не повторяй запрос автоматически.</p><a href="/beacon">BEACON</a>')}
};
