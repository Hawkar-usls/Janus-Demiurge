#!/usr/bin/env node
/** Independent examiner of immutable source artifact. No training grant issued. */
import fs from "node:fs";
import {createHash} from "node:crypto";
import {quicknetClient,fetchBeacon} from "drand-client";
const sha=b=>createHash("sha256").update(b).digest("hex");
const expectedZip="1f4b8856e17f326d0e7c88c9adb40280a44c5ad6c1b0f0a7562707536d692b85";
const expectedSigned="39829a8fd0be4963578bcc8cc67f61f0bcec6002cb56f080a51c0409d726ce01";
const expectedQuarantine="da5e15d38885a4c63a95d6b3c8e5fde064a341019459bc7fdc8b24677cc30f8c";
const hash="52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971";
const key="83cf0f2896adee7eb8b5f01fcad3912212c437e0073e911fb90022d3e760183c8c4b450b6a0a6c3ac6a5776a2d1064510d1fec758c921cc22b0e17e63aaf4bcb5ed66304de9cf809bd274ca73bab4af5a6e9c76a4bc09e76eae8991ef5ece45a";
const zip=fs.readFileSync("examiner/source.zip");
const signedRaw=fs.readFileSync("examiner/future_entropy_r1_signed.json");
const quarantineRaw=fs.readFileSync("examiner/future_entropy_r1_receipt.json");
if(sha(zip)!==expectedZip||sha(signedRaw)!==expectedSigned||sha(quarantineRaw)!==expectedQuarantine)throw Error("SOURCE_SHA256_MISMATCH");
const signed=JSON.parse(signedRaw), quarantine=JSON.parse(quarantineRaw);
if(signed.chain_hash!==hash||signed.hawking101_excluded!==true||signed.training_performed!==false)throw Error("SOURCE_SCOPE_MISMATCH");
if(quarantine.training_performed!==false||quarantine.rows.length!==3)throw Error("QUARANTINE_SCOPE_MISMATCH");
const rounds=[30000000,30000001,30000002];
if(JSON.stringify(signed.rounds.map(x=>x.round))!==JSON.stringify(rounds)||JSON.stringify(quarantine.rows.map(x=>x.round))!==JSON.stringify(rounds))throw Error("ROUNDS_MISMATCH");
const client=quicknetClient(),info=await client.chain().info();
if(info.hash!==hash||info.public_key!==key||info.period!==3||info.genesis_time!==1692803367)throw Error("CHAIN_MISMATCH");
for(let i=0;i<rounds.length;i++){
 const b=await fetchBeacon(client,rounds[i]);
 if(b.round!==rounds[i]||b.signature!==signed.rounds[i].signature||b.randomness!==signed.rounds[i].randomness||sha(Buffer.from(b.signature,"hex"))!==b.randomness)throw Error("BLS_SOURCE_MISMATCH");
}
const out={schema:"janus.future_entropy.independent_source_exam.v1",status:"PASS_SOURCE_ONLY_OCEAN_HOLD",source_run_id:53195726212,source_artifact_id:18423073541,source_zip_sha256:sha(zip),source_signed_sha256:sha(signedRaw),source_quarantine_sha256:sha(quarantineRaw),chain_hash:hash,verified_rounds:rounds,bls_verified_by_pinned_client:true,independent_exam_job:true,hawking101_excluded:true,training_authorized:false,training_performed:false,ocean_admission:"HOLD_SEPARATE_GRANT_REQUIRED",survive_maat:"UNCHANGED"};
const bytes=JSON.stringify(out,null,2)+"\n";
fs.writeFileSync("future_entropy_independent_exam.json",bytes,{flag:"wx"});
console.log(JSON.stringify({status:out.status,receipt_sha256:sha(bytes)}));
