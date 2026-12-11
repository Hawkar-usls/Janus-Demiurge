const c=require('../lib/oauth');
module.exports=(req,res)=>{
 if(req.method!=='GET'||!c.hostOK(req))return c.page(res,400,'Неверный адрес','<p>Используй официальный адрес JANUS.</p>');
 c.common(res);
 const state=c.random(),verifier=c.random();
 const u=new URL(req.url,'https://janus-0xarchive-oauth.vercel.app');
 const raw=u.searchParams.get('task');
 const requested=raw==='beaconobserve'?'beaconlearn':raw;
 const task=['bttc','bttcdeep','bttcdirect','bttcschema','beaconlearn','beaconobserve','beaconremember'].includes(requested)?'.'+requested:'';
 res.setHeader('Set-Cookie',c.cookie(state+'.'+verifier+'.'+Date.now()+task,600));
 res.statusCode=303;res.setHeader('Location',c.authorizeURL(state,verifier));res.end();
};
