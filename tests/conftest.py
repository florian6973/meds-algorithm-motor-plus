"""Connect this algorithm to the shared acceptance suite."""

from pathlib import Path

import pytest

from meds_algorithm.conformance.cases import AlgorithmCase
from motor_plus.motor_plus import STUB_PROFILES, create_repository
from motor_plus.config import MOTORPlusConfig

from .e2e import fitted_codes, prepare_meds_dev_run, run_e2e
from .fixtures import demo_subset_config, tiny_config

# `tests/aces_to_motor` is the in-repo aces-to-motor fork's suite. It imports ACES and aces-relaxations,
# which live only in the translator environment, so it runs there, driven by
# `tests/test_aces_to_motor_suite.py`, and is not collected here.
collect_ignore = ["aces_to_motor"]


@pytest.fixture(scope="session")
def algorithm_case():
    return AlgorithmCase(
        root=Path(__file__).resolve().parents[1],
        name="motor_plus",
        create_repository=create_repository,
        # femr_runner's defaults, the laptop-scale test settings, and the MIMIC-IV demo gate's settings.
        configurations=(MOTORPlusConfig(), tiny_config(), demo_subset_config()),
        stub_profiles=STUB_PROFILES,
        run_e2e=run_e2e,
        fitted_codes=fitted_codes,
        prepare_meds_dev_run=prepare_meds_dev_run,
    )


@pytest.fixture(scope="session", params=create_repository().profiles)
def profile(request):
    return request.param
