# Baselines

The [starter](starter/) is an approximately 50M ESMFold2 graph trained from scratch
on the 100K pool (one epoch, 3.7 h on six H100s). Its [results](starter/RESULTS.md)
compare historical full-suite rates with the frozen ESMFold2-Fast reference. The flat
nine-track means there differ from the current five-modality reward. The supplied
final-layer features cannot run the reference protein pipeline. No weights of
the starter are shipped.
