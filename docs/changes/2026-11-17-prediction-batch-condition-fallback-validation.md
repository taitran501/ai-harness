# Change: Accept Condition Fallback Values in Prediction Batch Validation

## Why
When a subtask declares an inference condition with a `fallback_value` (e.g. `fallback_value: none` when `parent_target: subtask_b` is `'no'`), predictions naturally contain that fallback value. `_validate_prediction_batch` previously checked only `set(normalized_array).issubset(normalized_classes)` against `st.classes`, which rejected valid routed or predicted fallback values (e.g. `PredictionContractError: Predictions outside target domain for 'subtask_c_type': found {'none'} not in {'group', 'individual'}`).

## What
In `harness/evaluation.py`, `_validate_prediction_batch` now checks if `st.condition` declares a `fallback_value` and includes its normalized representation in `normalized_classes`.

## Evidence
Tested via framework smoke suite (84 tests passed in 18.3s) and validated that hierarchical inference routing with fallback values satisfies prediction contract validation.
