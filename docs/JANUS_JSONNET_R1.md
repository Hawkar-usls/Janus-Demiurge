# Jsonnet — static configuration pilot R1

Jsonnet is a configuration language for authored, reviewable composition, not an evidence generator.
The existing research-organ policy is now expressible as one reusable organ constructor and one route constructor.
The checked-in `janus_model/policy/JANUS_RESEARCH_ORGAN_FABRIC.json` remains the sole input of the existing River Confluence and P-vs-NP consumers; no bytes of that policy or its consumers were changed.

Run `python -m tools.check_jsonnet_organ_fabric` to render the trusted template and verify semantic parity, or `python -m tools.check_jsonnet_organ_fabric --emit` to print a new configuration for review. No file is written by the renderer. Commit a reviewed JSON change together with its Jsonnet source if the policy itself ever changes.
The existing read-only River Confluence workflow runs the parity and import-denial checks before its normal real-source witness. The Python binding is pinned to the official CPython 3.11 Linux x86-64 wheel hash from https://pypi.org/project/jsonnet/0.21.0/.

The interpreter receives no external input variables or native callbacks; all imports are denied. Evaluate only repository-authored, reviewed templates; the interpreter is not an untrusted-code sandbox. Never render empirical receipts, sealed exams, optimizer state, model checkpoints, source evidence, SURVIVE/MAAT verdicts, or promotion authority from templates.
No new runtime route, promotion mechanism, or schedule is introduced.
