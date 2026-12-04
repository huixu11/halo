"""The recipes the Spark recovery training command runs: each trains on the data file the command writes for its stage,
sets every key the command overrides, so the example tests' parse of the recipe vouches for the override, and the GRPO
recipe names the base model the SFT recipe trains, never a path of the run's; under the GRPO recipe's advantages a
group's escalation answer outweighs its reconfiguration answers exactly where escalation scores best."""

import dataclasses
import re

import pytest
import yaml

from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.trainers.grpo.objective.advantages import compute_group_advantages
from scripts.environments.spark_recovery.action_space import MEMORY_PARAMETER, ActionSpace, Escalate
from scripts.environments.spark_recovery.replay_table import ReplayTable
from scripts.environments.spark_recovery.repository import REPO_ROOT
from scripts.environments.spark_recovery.scenario_split import ScenarioSplit
from scripts.environments.spark_recovery.training_data import (
    CANDIDATES,
    DRAW_SEED,
    GRPO_FILE,
    SFT_FILE,
    build_training_rows,
)
from scripts.environments.spark_recovery.training_run import STAGE_RECIPES, STAGES, Stage, build_stage_command
from tests.cpu.environments.spark_recovery_tables import PARTITIONS, build_runs, scenario

HUB_ID = re.compile(r"[\w.-]+/[\w.-]+")
# Nine configurations and the escalation: enough answers for a GRPO row's candidates.
SPACE = ActionSpace({MEMORY_PARAMETER: ("512m", "1g", "2g"), PARTITIONS: ("4", "32", "200")})
# Only 2g/200 succeeds: every item at the 512m and 1g budgets is unfixable, and each at 2g scores seven of its
# candidates 0 beside the target, the escalation among them, as a real row does.
CELLS = {
    (memory, partitions): [("failed", 5.0)]
    for memory in SPACE.parameters[MEMORY_PARAMETER]
    for partitions in SPACE.parameters[PARTITIONS]
} | {("2g", "200"): [("success", 8.0)]}
TABLE = ReplayTable(SPACE, [scenario("a"), scenario("b")], [*build_runs("a", CELLS), *build_runs("b", CELLS)])
SPLIT = ScenarioSplit(train=("a",), heldout=("b",))


def _recipe(stage: Stage) -> dict:
    return yaml.safe_load((REPO_ROOT / STAGE_RECIPES[stage].recipe).read_text(encoding="utf-8"))


def test_each_recipe_trains_on_the_file_the_command_writes_for_its_stage():
    assert _recipe("sft")["dataset"] == [SFT_FILE]
    assert _recipe("grpo")["dataset"] == [GRPO_FILE]


def test_each_recipe_sets_every_key_the_command_overrides(tmp_path):
    for stage in STAGES:
        command = build_stage_command(REPO_ROOT, stage, tmp_path)
        overridden = {argument.split("=")[0].removeprefix("--") for argument in command if argument.startswith("--")}
        assert overridden and overridden <= _recipe(stage).keys(), stage


def test_the_grpo_recipe_names_the_hub_base_the_sft_recipe_trains():
    base = _recipe("sft")["model_name_or_path"]
    assert HUB_ID.fullmatch(base) and not (REPO_ROOT / base).exists(), base
    assert _recipe("grpo")["model_name_or_path"] == base


def test_a_groups_escalation_outweighs_its_reconfigurations_exactly_where_escalation_scores_best():
    """Escalation and the reconfigurations part at one token, where a group's gradient follows the two sides' summed
    advantages."""
    recipe = _recipe("grpo")
    defaults = {field.name: field.default for field in dataclasses.fields(OfflineGRPOConfig)}
    method = recipe.get("advantage_method", defaults["advantage_method"])
    emphasis = recipe.get("best_completion_emphasis", defaults["best_completion_emphasis"])
    escalation = SPACE.format_action(Escalate())
    _, rows = build_training_rows(TABLE, SPLIT, CANDIDATES, DRAW_SEED)
    escalation_best = []
    for row in rows:
        answers = [completion[0]["content"] for completion in row["completions"]]
        advantages = dict(zip(answers, compute_group_advantages(row["rewards"], method, emphasis), strict=True))
        reconfiguring = sum(advantage for answer, advantage in advantages.items() if answer != escalation)
        best = row["rewards"][answers.index(escalation)] == max(row["rewards"])
        assert (advantages[escalation] > reconfiguring) == best, (
            f"{row['item_id']} under {method}: rewards {row['rewards']}, advantages {list(advantages.values())}"
        )
        escalation_best.append(best)
    assert set(escalation_best) == {False, True}, "the rows hold both a fixable and an unfixable item"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
