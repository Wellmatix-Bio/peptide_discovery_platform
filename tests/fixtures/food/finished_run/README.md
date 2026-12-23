The run folder files of four ranked peptides (ranks 1, 2, 3 and 6) of a real-weights purified-peptide run, used by tests/integration/test_api_food.py as a finished run.
Made on 2026-12-23 with `worker.run_job` on the first 12 proteins of the food library, `MODEL_POOL` `{"DIGESTION_DERIVED": 60}`, the six screening models and the GLP-1 model with their real weights; rank 6 is the one that failed the GLP-1 gate.
In `model_predictions.jsonl` the `detail` text keeps the prediction and its caveat only; how each model is built and validated was removed from it.
