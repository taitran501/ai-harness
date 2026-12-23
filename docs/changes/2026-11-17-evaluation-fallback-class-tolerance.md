# Change: Allow Condition Fallback Values in Evaluation Class Validation

## Why
When evaluating a multi-task specification with conditional subtasks, predictions may contain the declared `fallback_value` (e.g. `fallback_value: none` for conditional Subtask C). While conditional metrics (e.g. `oracle_hate`) slice ground truth to evaluate only conditioned subsets, predictions passed to `evaluate()` can still include fallback entries or predictions from unconditional models. Previously, `evaluate()` in `harness/evaluation.py` strictly checked `set(p).issubset(classes)` where `classes = st.classes`, raising `ValueError: Invalid predicted class for ...: found {'none'} not in ['individual', 'group']`.

## What
In `harness/evaluation.py` inside `evaluate()`, expanded `allowed_classes` to include `st.condition.fallback_value` (normalized) if declared, permitting both ground truth and prediction sets containing the valid fallback value without triggering false positive domain validation errors.

## Evidence
- Framework smoke tests: 84/84 tests passed in 20.6s (`python tools/run_tests.py --smoke`).
- Tested with multi-task conditional evaluation pipelines in competition test suite.
