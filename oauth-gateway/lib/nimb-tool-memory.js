'use strict';
const crypto=require('node:crypto');
const journal=require('../data/nimb-tool-journal.json');
const SCOPE='0xarchive/spot/BTT-USDC/get_symbol_coverage/endpoint-outcome';
const fresh=()=>({get_symbol_coverage:{ok:0,fail:0},resolve_market_data:{ok:0,fail:0}});
function digest(x){return crypto.createHash('sha256').update(JSON.stringify(x)).digest('hex')}
function replay(j){
 if(j?.schema!=='janus.nimb.tool_journal.v1'||j.scope!==SCOPE||!Array.isArray(j.events)||j.events.length>10000)throw Error('invalid journal');
 const state=fresh(),seen=new Set();
 for(const e of j.events){
  if(!e||e.tool!=='get_symbol_coverage'||!['STRUCTURED_REVIEW','MARKET_UNCONFIRMED','ARGUMENT'].includes(e.classification)||![0,1].includes(e.actual)||typeof e.receipt_sha256!=='string'||!/^[0-9a-f]{64}$/.test(e.receipt_sha256))throw Error('invalid event');
  if(seen.has(e.receipt_sha256))throw Error('duplicate receipt');
  seen.add(e.receipt_sha256);state[e.tool][e.actual===1?'ok':'fail']++;
 }
 return {schema:'janus.nimb.tool_checkpoint.v1',scope:SCOPE,journal_sha256:digest(j),state,receipts:[...seen],count:seen.size};
}
function restore(savedEvents=null){
 const c=replay(savedEvents===null?journal:{...journal,events:savedEvents});return {state:c.state,seen:new Set(c.receipts),checkpoint:{count:c.count,journal_sha256:c.journal_sha256,scope:c.scope,mode:'GIT_PINNED_CHECKPOINT'}};
}
function admit(seen,e){
 if(!e?.receipt_sha256||!/^[0-9a-f]{64}$/.test(e.receipt_sha256)||seen.has(e.receipt_sha256)||![0,1].includes(e.actual))return false;
 if(!['STRUCTURED_REVIEW','MARKET_UNCONFIRMED','ARGUMENT'].includes(e.classification))return false;
 seen.add(e.receipt_sha256);return true;
}
module.exports={replay,restore,admit,digest,journal,SCOPE};
