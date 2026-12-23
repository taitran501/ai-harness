# Keep research ledger queries responsive during validation

A search, novelty review, lineage lookup, or Markdown checkpoint could start a second 10,000-sample bootstrap while the cloud importer was already evaluating a paired comparison. These operations now request validated run metadata through the existing read-only sync path. Evidence references still require a verified full run. The importer, explicit decision action, and promotion checks retain their evaluation paths.

A regression test records an insight with a verified run, searches for it, traces it and reviews a proposal. Each sync in that sequence requests metadata only.
