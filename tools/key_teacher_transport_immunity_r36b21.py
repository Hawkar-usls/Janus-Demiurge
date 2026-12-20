"""Transport immunity: bounded diagnostics, no raw logs or authorization.
Offline CLI probe never receives GitHub credentials or a model prompt.
"""
import hashlib,json,re,os,sys,time,subprocess,tempfile
from pathlib import Path
from tools.beacon_external_receiver import check,seal
OUT=Path("transport")
def sha(b):return hashlib.sha256(b).hexdigest()
def classify(rc,stderr,stdout=b"",timed_out=False):
    # Only allowlisted codes leave the process. Never retain stderr text.
    text=(stderr[:65536]+b"\n"+stdout[:65536]).decode("utf-8",errors="replace").lower()
    rules=[
      ("ARGUMENT_RANGE",r"(minimum|at least|must be|between|range|too (?:low|small)|invalid (?:value|number)).{0,100}(credit|15)|(?:max-ai-credits|credits).{0,100}(minimum|at least|must be|between|range|too (?:low|small)|invalid)"),
      ("ARGUMENT_UNKNOWN",r"unknown (?:option|argument)|unrecognized (?:option|argument)|unexpected argument"),
      ("AUTHORIZATION",r"unauthorized|forbidden|not authenticated|authentication failed|invalid token|sign in|log in"),
      ("QUOTA",r"quota exceeded|insufficient credits|rate limit|budget exceeded|payment required"),
      ("MODEL_UNAVAILABLE",r"model.{0,80}(not found|not available|not supported|unavailable|invalid)"),
      ("NETWORK",r"econnrefused|enotfound|econnreset|network error|connection refused|certificate|timed out"),
      ("TOOL_POLICY",r"(?:deny-tool|tool permission).{0,80}(invalid|unknown|denied|error)")]
    matches=[name for name,pat in rules if re.search(pat,text,re.S)]
    return {"exit_code":rc,"stderr_sha256":sha(stderr),"stdout_sha256":sha(stdout),"stderr_bytes":len(stderr),"stdout_bytes":len(stdout),"categories":matches or (["TIMEOUT"] if timed_out else ["NO_ERROR"] if rc==0 else ["UNKNOWN_ERROR"]),"raw_retained":False}
def execute(args,env,cwd):
    try:
        r=subprocess.run(args,env=env,cwd=cwd,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=20,check=False)
        return r.returncode,r.stdout,r.stderr
    except subprocess.TimeoutExpired as e:return 124,e.stdout or b"",e.stderr or b""
def main():
    OUT.mkdir()
    old0=json.loads(Path("prior/receipt.json").read_bytes());old=check(old0)
    assert old0["sha256"]=="66a4ee7be34117130f0f0cb46a2221002df602ae3a7f6a2f47d6ead6676fd1c1"
    assert old["teacher"]["exit_code"]==1 and old["teacher"]["response_raw_bytes"]==0 and old["teacher"]["session_total_nano_aiu"] is None
    assert old["teacher"]["stderr_sha256"]=="c7cb73b1362049059eb1c2ebc060e1bb79782f2ab6ecc8e4eb83b046635b1b03"
    # All probes are help/version only, no prompt and no credential environment.
    with tempfile.TemporaryDirectory() as tmp:
        env={"PATH":os.environ["PATH"],"HOME":tmp,"COPILOT_HOME":tmp,"COPILOT_AUTO_UPDATE":"false","LANG":"C.UTF-8","CI":"true"}
        v,vo,ve=execute(["copilot","--version"],env,tmp)
        h,ho,he=execute(["copilot","--help"],env,tmp)
        assert v==h==0 and b"1.0.124" in vo+ve
        helptext=ho.decode("utf-8",errors="replace")
        flags=("--max-ai-credits","--output-format","--disable-builtin-mcps","--no-custom-instructions","--no-ask-user","--deny-tool","--no-auto-update","--model")
        assert all(x in helptext for x in flags)
        caplines=[l.strip() for l in helptext.splitlines() if "max-ai-credits" in l]
        # Help output is public package text; retain only numeric constraint snippets.
        bounds=[]
        for l in caplines:
            bounds.extend(re.findall(r"(?:minimum|min(?:imum)?\s*[:=]?|at least|>=)\s*(\d+(?:\.\d+)?)",l,re.I))
        results={}
        for cap in (15,30):
            rc,stdout,stderr=execute(["copilot",f"--max-ai-credits={cap}","--help"],env,tmp)
            results[str(cap)]=classify(rc,stderr,stdout,rc==124)
        # Help can bypass argument validation; do not assert a transport repair from help alone.
        tests=[
          (1,b"unknown option --example", "ARGUMENT_UNKNOWN"),
          (1,b"max-ai-credits must be at least 20", "ARGUMENT_RANGE"),
          (1,b"unauthorized", "AUTHORIZATION"),
          (1,b"quota exceeded", "QUOTA"),
          (1,b"model is not available", "MODEL_UNAVAILABLE"),
          (1,b"ECONNREFUSED", "NETWORK"),
          (1,b"deny-tool invalid", "TOOL_POLICY"),
          (1,b"unclassified failure", "UNKNOWN_ERROR")]
        for rc,raw,expected in tests:
            x=classify(rc,raw)
            assert expected in x["categories"] and not x["raw_retained"] and raw.decode() not in json.dumps(x)
        # Synthetic controls test the diagnostic classifier only, never factual learning.
        exact=[k for k,r in results.items() if r["stderr_sha256"]==old["teacher"]["stderr_sha256"]]
        report=seal({"schema":"janus.key.teacher_transport_immunity.r36b21","prior_receipt":old0["sha256"],"prior_error_sha256":old["teacher"]["stderr_sha256"],"prior_elapsed_ms":old["teacher"]["elapsed_ms"],"cli_version":"1.0.124","help_flags_present":list(flags),"help_numeric_minimum_hints":bounds,"help_probes":results,"exact_prior_error_matches":exact,"classifier_controls_pass":len(tests),"model_prompts":0,"provider_invocations":0,"credit_reservation":0,"raw_logs_retained":False,"automatic_retry":False,"prior_cause":"UNKNOWN" if not exact else "MATCHED_HELP_ERROR_HASH_REVIEW_REQUIRED","transport_verified":False,"teacher_admission":"HOLD_PENDING_SCOPED_LIVE_TEST","native_learning":"HOLD_NO_TEACHER_PACKET","production_authority":False})
        (OUT/"report.json").write_text(json.dumps(report,sort_keys=True)+"\n")
        print(json.dumps(report,sort_keys=True))
if __name__=="__main__":main()
