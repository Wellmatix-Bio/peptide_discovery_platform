"""What a food run says it is doing, in plain words, by the name of the stage the runner reports. Strings only, so the API can import it."""

STAGE_LABELS = {
    "initializing": "Starting the run",
    "finished": "Finished",
    # purified peptides
    "food_digestion": "Digesting the proteins",
    "food_generation": "Generating designed variants",
    "food_screening": "Screening the peptides with the models",
    "food_gut_stability": "Checking gut stability",
    "food_ranking_decision": "Ranking and choosing the shortlist",
    # hydrolysates
    "hydrolysate_recipes": "Pairing every protein with every condition",
    "hydrolysate_cheap_filters": "Applying the cheap filters",
    "hydrolysate_simulation": "Simulating the hydrolysis",
    "hydrolysate_endpoints": "Scoring the fragments with the models",
    "hydrolysate_ranking": "Ranking the hydrolysates",
}
