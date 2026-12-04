"""Bind existing Memory Cortex retrieval to the existing ROWAN CAS budget.
Trial only. No default live admission; operator flags alone are not proof.
"""
import os,re
from tools.pantheon_r8 import Gateway,Hold
from tools.pantheon_rowan_global import GlobalBudget
from janus_model.memory_cortex_growth import semantic_hard_query

class OneReservation:
    def __init__(self,ledger):
        self.ledger=ledger
        self.used=False
    def reserve(self):
        if self.used:raise Hold("single-call reservation spent")
        self.used=True
        commit=self.ledger.reserve()
        if not isinstance(commit,str) or not re.fullmatch(r"[a-f0-9]{40}",commit):raise Hold("missing CAS witness")
        return commit

def memory_cortex(root,query,*,approved_public_sha256,baseline_pass,public_approved=False,trial_approved=False,ledger=None,transport=None):
    if type(baseline_pass) is not bool:raise Hold("baseline verdict required")
    # Trial gates remain separate from credentials and historical catalog receipts.
    if not baseline_pass and trial_approved is True and public_approved is True:
        if os.getenv("JANUS_GOLEM_R161_NVIDIA_TRIAL")!="1":raise Hold("R161 live trial disabled")
        if os.getenv("JANUS_NVIDIA_FREE_ONLY_VERIFIED")!="1":raise Hold("nonbillable gate absent")
    budget=OneReservation(ledger if ledger is not None else GlobalBudget())
    gateway=Gateway(budget,transport=transport)
    receipt=semantic_hard_query(root,query,gateway,approved_public_sha256=approved_public_sha256,
        public_query=public_approved,trial_approved=trial_approved,baseline_pass=baseline_pass)
    return receipt
