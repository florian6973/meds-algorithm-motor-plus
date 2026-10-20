"""Model-environment test configuration."""

# `tests/aces_to_motor` is the in-repo aces-to-motor fork's suite. It imports ACES and aces-relaxations,
# which live only in the translator environment, so it runs there, driven by
# `tests/test_aces_to_motor_suite.py`, and is not collected here.
collect_ignore = ["aces_to_motor"]
