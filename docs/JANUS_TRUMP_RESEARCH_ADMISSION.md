# JANUS TRUMP research persistence

The TRUMP research cycle reads its pinned Janus-Fundamentum lineage and public
research sources without writing to that repository. On `main`, it stages the
result as a data-only PR instead of pushing directly to protected `main`.

The trusted-main admission workflow binds the PR to the successful producer
run's Actions receipt, exact source and base commits, objective and frontier
hashes, and the four allowed output files (unchanged files may already exist on
main and need not appear in the diff). It reruns the PR-associated
`hereditary-contract` check when GitHub leaves the initial run awaiting
approval. The trusted workflow waits for that exact run and attempt, bound to
the PR number, base SHA, branch, and head SHA. A successful check from the
expected workflow, job, and GitHub Actions app is required before it uses the
ordinary protected squash-merge endpoint. Requested changes, stale bases,
moved refs, missing evidence, and any unrecognized payload remain fail-closed.

This lane does not require independent human approval. It does not grant proof,
theorem, training, or production-promotion authority. After exact merged-tree
readback, it dispatches the existing native-model workflow with
`force_train=false`; that workflow retains its own admission and training
gates.
