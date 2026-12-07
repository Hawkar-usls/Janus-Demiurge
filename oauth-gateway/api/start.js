const c=require('../lib/oauth');
module.exports=(req,res)=>{
 if(req.method!=='GET'||!c.hostOK(req))return c.page(res,400,'Неверный адрес','<p>Используй официальный адрес JANUS.</p>');
 c.common(res);
 const state=c.random(),verifier=c.random();
 res.setHeader('Set-Cookie',c.cookie(state+'.'+verifier+'.'+Date.now(),600));
 res.statusCode=303;res.setHeader('Location',c.authorizeURL(state,verifier));res.end();
};
