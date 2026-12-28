# Exact source-preserving NIMB carrier

YOLO audit: GitHub strict up-to-date protection cannot admit older immutable
producer refs without moving them. Do not update or rebase a staged
`janus/nimb-review/` ref. For the research-spine and conductor evidence-only
lanes, use a separate `janus/nimb-transport/<lane>/<run>-<attempt>` review
branch. The initial carrier must be a two-parent merge with the original
attested proposal first and a canonical main snapshot second. Its tree must
be that canonical snapshot plus the exact original allowed delta. Further
ordinary merge updates may only advance the canonical main parent, within
the bounded verified chain. Never manufacture a source receipt or use a
stale conflicting path.

Existing workflow checks exact original source logs, allowlist, file modes,
source bytes, canonical ancestry, freshness, and exact current PR-head
review. A carrier does not grant source novelty, training, exam, merge or
promotion authority; the original producer ref remains unchanged. A stale
carrier holds. Do not close a historical source PR until its actual reviewed
payload has been admitted, and record both identities.

Jsonnet R1 remains the authored static configuration parity check in River
Confluence. It is not the source of evidence identities, transport decisions,
or authority: those remain verified from Git and original Actions receipts.
SURVIVE, MAAT, method budgets, and production champion publication are unchanged.
