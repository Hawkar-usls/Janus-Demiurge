// Authored configuration only. Existing checked-in JSON remains the runtime contract.
// Never import observations, sealed exam data, checkpoints, or external code here.
local baseAuthority = { truth: false, proof: false, claim_promotion: false };
local organ(spec, extra=[]) = spec + {
  authority: baseAuthority + { [key]: false for key in extra },
};
local route(stage, id, requirement) = {
  stage: stage,
  organ: id,
  required_for: requirement,
};

local organs = [
  organ({
    "id": "META_REGISTRY_DISCOVERY",
    "repository": "Hawkar-usls/janus-meta-registry",
    "observed_commit": "b38947de9951efa83aed9f0dd71530de6b33bac7",
    "capability": "exhaustive registry discovery + agent observatory + durable memory pointers",
    "source_paths": [
      ".github/workflows/connection-full-registry-discovery-v021.yml",
      ".github/workflows/janus-agent-observatory.yml"
    ],
    "role": "PROVENANCE_AND_DISCOVERY"
  }, ["source_mutation"]),
  organ({
    "id": "AURA_PRECOMMIT_DISCRIMINATOR",
    "repository": "Hawkar-usls/aura-oracle-tg",
    "observed_commit": "ef78a50bf0a7fa4581aeced56288c86455b1a7f0",
    "capability": "information-gain hypothesis discrimination + sealed precommitment before outcome/reveal",
    "source_paths": [
      "docs/AURA_FORTUNE_COOKIE_PROTOCOL.md",
      ".janus/AURA_SEMANTIC_PREDICTIVE_SPIRAL_V3.json",
      "PROJECT_STATUS.json"
    ],
    "role": "HYPOTHESIS_DISCRIMINATION_AND_PRECOMMITMENT",
    "reuse_boundary": "AURA may rank questions and seal a candidate before observation; AURA output, forecast, commitment, or semantic hit is never evidence or truth."
  }, ["predictive_ground_truth","registry_write"]),
  organ({
    "id": "DEMIHEAD_EXECUTION_GATE",
    "repository": "Hawkar-usls/Demi_Head",
    "observed_commit": "73da822d658963eff9a85997fa79d5db6be3cba6",
    "capability": "execution/source receipt discipline and non-mutating proposal boundary",
    "source_paths": [
      "docs/EPISTEMIC_EXECUTION_GATE.md",
      "docs/LOCAL_HEMISPHERE_PROPOSAL_GATE.md"
    ],
    "role": "EXECUTION_RECEIPT_AND_PROPOSAL_GATE"
  }, ["automatic_apply"]),
  organ({
    "id": "GENESIS_ADVERSARIAL_GAUNTLET",
    "repository": "Hawkar-usls/Janus_Genesis",
    "observed_commit": "8e6576556aa4e7821bbe5408e56f6fee7922ce7b",
    "capability": "capability fabric + adversarial agent gauntlet + router hardening",
    "source_paths": [
      "docs/GENESIS_V18_7_40_THIRD_WISH_CAPABILITY_FABRIC.md",
      "docs/JANUS_113_8_AGENT_GAUNTLET_0_SPEC.md"
    ],
    "role": "ADVERSARIAL_ROUTING"
  }, []),
  organ({
    "id": "SWARM_PARALLEL_ATTACK",
    "repository": "Hawkar-usls/janus-distributed-ai-swarm",
    "observed_commit": "51e3d031fd729ff215b934f954b06625272376d0",
    "capability": "specialist decomposition + append-only blackboard + objective lease fencing",
    "source_paths": [
      ".janus/AUTONOMOUS_SPECIALIST_DOCTRINE.json",
      ".janus/OBJECTIVE_LEASE_FENCING.json",
      "tools/kenshi_swarm_blackboard.py"
    ],
    "role": "PARALLEL_FALSIFICATION_AND_HANDOFF"
  }, ["source_writeback","external_effect"]),
  organ({
    "id": "HELIOS_INDEPENDENCE",
    "repository": "Hawkar-usls/Janus-HELIOS",
    "observed_commit": "f04fd291835998491f244ac4bee2fa708e2f7705",
    "capability": "independent-root graph; replication count is not independent root count",
    "source_paths": [
      "docs/EVIDENCE_INDEPENDENCE_ENGINE.md",
      ".janus/HELIOS_EVIDENCE_INDEPENDENCE_ENGINE.json"
    ],
    "role": "EVIDENCE_INDEPENDENCE_AUDIT"
  }, ["causal_proof"]),
  organ({
    "id": "AIFC_EVIDENCE_LINEAGE",
    "repository": "Hawkar-usls/AIFC",
    "observed_commit": "b98f687a925286b1bb97bff406be8e0b5419a312",
    "capability": "evidence resolver + grade/verdict separation + fail-closed lineage checks",
    "source_paths": [
      "docs/EVIDENCE_RESOLVER.md",
      "docs/EVIDENCE_GRADES.md",
      "docs/VERDICT_MODEL.md"
    ],
    "role": "EVIDENCE_IDENTITY_AND_MATURITY",
    "reuse_boundary": "Borrow generic evidence mechanics only; AIFC physical/retrocausal conclusions do not transfer to P-vs-NP."
  }, []),
  organ({
    "id": "FASTCAT_BLINDED_REVIEW",
    "repository": "Hawkar-usls/Fast-CAT-SHAiTan",
    "observed_commit": "ad3c805f778dc76b6d085147131430398c6c1a68",
    "capability": "distinct-reviewer blinded review + exact unanimity + disagreement preservation",
    "source_paths": [
      "experiments/pilot_001/multi_reviewer_consensus_protocol.json",
      "experiments/pilot_001/independent_review_submission_protocol.json"
    ],
    "role": "INDEPENDENT_REVIEW_BEFORE_PROMOTION",
    "reuse_boundary": "Borrow review mechanics only; feline/biological claims do not transfer."
  }, []),
];
local routes = [
  route("SOURCE_PROVENANCE", "META_REGISTRY_DISCOVERY", "ALL_CANDIDATES"),
  route("PRECOMMIT_AND_DISCRIMINATE", "AURA_PRECOMMIT_DISCRIMINATOR", "NEW_HYPOTHESES_AND_BLIND_TESTS"),
  route("EXECUTION_RECEIPT", "DEMIHEAD_EXECUTION_GATE", "ALL_COMPUTATIONAL_OR_CURRENT_STATE_CLAIMS"),
  route("ADVERSARIAL_GAUNTLET", "GENESIS_ADVERSARIAL_GAUNTLET", "ALL_CANDIDATES"),
  route("PARALLEL_ATTACK", "SWARM_PARALLEL_ATTACK", "PROMOTION_CANDIDATES"),
  route("EVIDENCE_INDEPENDENCE", "HELIOS_INDEPENDENCE", "REPLICATION_OR_MULTI_SOURCE_CLAIMS"),
  route("EVIDENCE_LINEAGE", "AIFC_EVIDENCE_LINEAGE", "ALL_PROMOTION_CANDIDATES"),
  route("BLINDED_REVIEW", "FASTCAT_BLINDED_REVIEW", "PUBLICATION_OR_SCIENTIFIC_PROMOTION"),
];
local ids = [o.id for o in organs];
assert std.length(std.set(ids)) == std.length(ids) : 'duplicate organ';
assert std.length([r for r in routes if std.length([id for id in ids if id == r.organ]) != 1]) == 0 : 'unbound route';
assert std.length([o for o in organs if std.length([k for k in std.objectFields(o.authority) if o.authority[k] != false]) != 0]) == 0 : 'authority must stay false';

{
  "schema": "janus.research_organ_fabric.v1",
  "status": "ACTIVE_CANDIDATE_SUPERVISION_V1_1",
  "purpose": "Route every JANUS-owned research candidate through reusable cross-repository checks without granting those repositories truth, proof, merge, or Fundamentum mutation authority.",
  "audit_date": "2026-09-20",
  "source_policy": {
    "live_revalidation_required_before_claim_use": true,
    "observed_commits_are_inventory_receipts_not_permanent_authority": true,
    "domain_specific_repositories_are_not_automatically_promoted_to_generic_verifiers": true
  },
  "promotion_barrier": {
    "default": "BLOCKED",
    "rule": "A candidate may be researched and falsified autonomously, but no scientific promotion follows from route assignment or organ availability.",
    "human_scientific_authority_required": true,
    "autonomous_merge": false,
    "fundamentum_mutation": false,
    "p_vs_np_auto_promotion": false
  },
  "laws": [
    "CAPABILITY != EVIDENCE",
    "PRECOMMITMENT != TRUTH",
    "QUESTION_INFORMATION_GAIN != ANSWER_TRUTH",
    "REPOSITORY_AVAILABILITY != EXECUTION_RECEIPT",
    "REPLICATION_COUNT != INDEPENDENT_ROOT_COUNT",
    "PEER_MESSAGE != EMPIRICAL_EVIDENCE",
    "DISAGREEMENT_MUST_SURVIVE",
    "MODEL_OUTPUT != PROOF",
    "FINITE_REPLAY != ASYMPTOTIC_THEOREM",
    "P_VS_NP = OPEN_UNLESS_EXPLICIT_PROOF_GATE_PASSES"
  ]
} + {
  organs: organs,
  route: routes,
}
