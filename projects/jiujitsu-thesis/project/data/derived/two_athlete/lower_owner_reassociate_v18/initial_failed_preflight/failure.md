# Initial v18 preflight failure

The first cache evaluation stopped before saving any metrics: v12 uses
`wholebody: null` when no pair was selected. The adapter now interprets this
as no output poses, while the core still rejects mismatched nonempty pairs.
No inference, optimization, reference edits, or threshold adjustments occurred.
The original sealed plan remains in `output/lower_owner_reassociate_v18`.
The corrected adapter is sealed separately in `output/lower_owner_reassociate_v18_verified`.
