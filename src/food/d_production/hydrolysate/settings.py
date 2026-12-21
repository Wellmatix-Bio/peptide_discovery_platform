"""Module D (hydrolysate) settings."""

from food.e_validation.settings import CV_LIMIT, RELATIVE_ERROR_LIMIT as GAP_THRESHOLD  # noqa: F401  CV_LIMIT: SD between lots / mean at or under which the batches agree. GAP_THRESHOLD: |measured - predicted| / measured above which the prediction method is flagged. Module E's values, which Module F shares

MIN_BATCHES = 3  # independent batches before reproducibility can be called; an SD from two values is unreliable
PRELIMINARY_BATCHES = 2  # with this many the status is preliminary
