# Trivial control

Forecasts the context's own distribution: the mean as the point forecast and the context's empirical
deciles as the nine quantiles, flat over the horizon. No temporal structure, no seasonality, no trend.

The local package tests use this fixture to check that the forecaster carries its own reader.

    bash infer.sh INPUT_DIR OUTPUT_DIR      # CPU only, a few minutes for the full split
