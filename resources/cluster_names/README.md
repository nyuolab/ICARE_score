# Cluster names for K≠20

Cluster names for K≠20 (Extended Data Fig. A10) come from a single LLM naming run and are provided here because LLM naming is not exactly reproducible.

`cluster_names_K{K}.json` maps cluster ID to name for the K-sensitivity clustering at K = 10, 15, 25 and 30. K = 20 names come from the stored question clustering (`cluster_names.json`). `scripts/paper_figures/plot_k_sensitivity.py` reads this folder by default (`--names-dir`).
