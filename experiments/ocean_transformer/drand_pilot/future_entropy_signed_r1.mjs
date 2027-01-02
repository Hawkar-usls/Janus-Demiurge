#!/usr/bin/env node
/** Historical Quicknet fetch, using the already pinned drand-client@1.4.2. */
import fs from "node:fs";
import {createHash} from "node:crypto";
import {quicknetClient, fetchBeacon} from "drand-client";
const HASH="52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971";
const KEY="83cf0f2896adee7eb8b5f01fcad3912212c437e0073e911fb90022d3e760183c8c4b450b6a0a6c3ac6a5776a2d1064510d1fec758c921cc22b0e17e63aaf4bcb5ed66304de9cf809bd274ca73bab4af5a6e9c76a4bc09e76eae8991ef5ece45a";
const rounds=[30000000,30000001,30000002];
const client=quicknetClient();
const info=await client.chain().info();
if(info.hash!==HASH||info.public_key!==KEY||info.period!==3||info.genesis_time!==1692803367)throw Error("CHAIN_IDENTITY_MISMATCH");
const output=[];
for(const round of rounds){
  const b=await fetchBeacon(client,round);
  if(b.round!==round)throw Error("ROUND_MISMATCH");
  if(createHash("sha256").update(Buffer.from(b.signature,"hex")).digest("hex")!==b.randomness)throw Error("RANDOMNESS_MISMATCH");
  output.push({round,randomness:b.randomness,signature:b.signature,signature_verified_by_pinned_client:true});
}
const receipt={schema:"janus.future_entropy.signed_quicknet.v1",chain_hash:HASH,drand_client_version:"1.4.2",rounds:output,hawking101_excluded:true,admission:"BLS_VERIFIED_SOURCE_ONLY_OCEAN_HOLD",training_performed:false};
const bytes=JSON.stringify(receipt,null,2)+"\n";
fs.writeFileSync("future_entropy_r1_signed.json",bytes,{flag:"wx"});
console.log(JSON.stringify({status:receipt.admission,sha256:createHash("sha256").update(bytes).digest("hex"),rounds:rounds.length}));
