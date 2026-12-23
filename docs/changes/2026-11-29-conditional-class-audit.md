# Audit routed classification predictions

StereoQueerEval emits `none` for the target type when the parent predicts non-hate. The label-domain check rejected this declared fallback on a complete 7,627-row run.

The structural audit now evaluates the configured condition on the parent prediction and accepts the declared fallback on inactive rows. The regression fixture covers a parent column alias, a valid inactive fallback, an invalid active fallback, and an unknown inactive label. Replaying the sealed baseline predictions produced zero structural errors.
