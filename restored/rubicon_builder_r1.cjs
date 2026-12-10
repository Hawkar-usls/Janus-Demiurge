// RUBICON R1: data-only proposal compiler; no execution or activation.
function compileRubicon(doc, source) {
  const targets = {"Memory Cortex":"memory-provenance","Смотрящий / IO":"independence-audit","AURA":"counterexample-revision","AUTODIDACT":"generalization-exam","RETINA / SNAP!":"witness-independence","I0 / CHRONOS":"cost-risk-routing","Meta Registry":"lineage-receipt"};
  const hold = reason => ({status:"HOLD",reason,candidates:[],native_admission:false});
  if (!source || source.repository !== "Hawkar-usls/janus-meta-registry" || !/^[a-f0-9]{40}$/.test(source.commit||"") || !/^[a-f0-9]{40}$/.test(source.blob||"") || typeof source.path !== "string" || !/^data\/[^\\\u0000]+\.json$/u.test(source.path) || source.path.split("/").some(p=>p===".."||p==="."||p==="")) return hold("SOURCE_PIN_REQUIRED");
  if (!doc || typeof doc !== "object" || Array.isArray(doc) || typeof doc.id!=="string" || !/^[A-Za-z0-9_-]{1,80}$/.test(doc.id)) return hold("INVALID_DOCUMENT");
  const section=doc.janus_optional_analogies;
  if(!section || section.status!=="PROPOSED_NOT_IMPLEMENTED" || !Array.isArray(section.entries) || section.entries.length<1 || section.entries.length>32) return hold("UNSUPPORTED_OR_UNREVIEWED_SCHEMA");
  const bilingual=o=>o && typeof o.ru==="string" && typeof o.en==="string" && o.ru.trim().length>0 && o.en.trim().length>0 && o.ru.length<=2000 && o.en.length<=2000;
  const seen=new Set(), candidates=[];
  for(const entry of section.entries){
    if(!entry || typeof entry.id!=="string" || !/^[A-Za-z0-9_-]{1,80}$/.test(entry.id) || seen.has(entry.id) || !Object.prototype.hasOwnProperty.call(targets,entry.target) || !bilingual(entry) || !bilingual(entry.test)) return hold("INVALID_OR_DUPLICATE_ROUTE");
    seen.add(entry.id);
    candidates.push({key:[source.repository,source.path,source.blob,entry.id].join(":"),mechanism_id:doc.id+"."+entry.id,organ:entry.target,template:targets[entry.target],hypothesis:{ru:entry.ru,en:entry.en},exam:{ru:entry.test.ru,en:entry.test.en},state:"PROPOSAL_ONLY",requirements:["review source and interpretation","implement isolated adapter","compare against baseline","run independent holdout","human review and explicit admission"]});
  }
  return {status:"COMPILED_PROPOSALS",source:{repository:source.repository,commit:source.commit,path:source.path,blob:source.blob},source_authentication:"CALLER_PIN_NOT_INDEPENDENTLY_VERIFIED",classification:"HYPOTHESIS_NOT_AUTHORITY",candidates,native_admission:false,automatic_execution:false,authority_delta:0};
}

function nextRubiconCycle(plan, reviewedKeys, limit=3) {
  if(!Number.isInteger(limit)||limit<1||limit>3||!Array.isArray(reviewedKeys)||!plan||plan.status!=="COMPILED_PROPOSALS"||!Array.isArray(plan.candidates))return {status:"HOLD",queue:[]};
  const seen=new Set(reviewedKeys);
  return {status:"REVIEW_QUEUE_ONLY",queue:plan.candidates.filter(c=>!seen.has(c.key)).slice(0,limit).map(c=>({key:c.key,mechanism_id:c.mechanism_id,organ:c.organ,template:c.template,next:"REVIEW_AND_DESIGN_ISOLATED_EXPERIMENT"})),native_admission:false};
}

module.exports = {compileRubicon, nextRubiconCycle};
