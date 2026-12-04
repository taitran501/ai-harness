# Prepare preregistered comparisons before Colab dispatch

A Colab full validation with a registered decision rule stopped before its first fold because the workspace bundle lacked the research execution capsule. Prepare the rule reservation and capsule on the originating workspace before staging the full run, using the same helper as Modal. Dry runs and bounded probes keep their existing behavior.

The Colab runner test checks the originating project, relative config path, and effective research config passed to preparation.
