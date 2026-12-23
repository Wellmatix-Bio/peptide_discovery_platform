"""Module E settings for hydrolysates. Each is a configuration value, not a rule of the source documents, unless the comment says it was given."""

CV_LIMIT = 0.25  # SD between lot means / mean of lot means at or under which three or more lots are called reproducible; shared with Modules D and F
MIN_LOTS = 3  # independent lots before reproducible can be said
ALPHA = 0.05  # given: significance level of the minimum effective concentration (one-sided Dunnett's test against the vehicle readings)
RELATIVE_ERROR_LIMIT = 0.25  # given: |measured - predicted| / measured above this flags the prediction method
MASS_BALANCE_TOLERANCE = 0.05  # given: ingredient + discarded streams may exceed the input by this fraction
MIN_EC_CONCENTRATIONS = 5  # given: concentrations a 4-parameter logistic fit needs
VIABILITY_THRESHOLD_PCT = 80.0  # given: a concentration counts only with at least this cell viability
MEC_FOLD_OVER_VEHICLE = 1.5  # given: a concentration counts as a response only at this multiple of the vehicle mean or more
ABUNDANCE_SUM_TOLERANCE_PCT = 1.0  # percentage points the relative abundances of one peptide list may be off 100
