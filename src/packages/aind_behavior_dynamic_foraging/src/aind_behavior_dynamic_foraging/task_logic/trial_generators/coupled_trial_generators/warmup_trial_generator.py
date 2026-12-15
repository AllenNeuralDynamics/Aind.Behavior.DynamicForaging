import logging
from typing import Literal

from aind_behavior_services.task.distributions import Distribution, Scalar, ScalarDistributionParameter
from pydantic import BaseModel, Field

from .base_coupled_trial_generator import (
    BaseCoupledTrialGenerator,
    BaseCoupledTrialGeneratorSpec,
)

logger = logging.getLogger(__name__)


class WarmupTrialGenerationEndConditions(BaseModel):
    min_trial: int = Field(default=50, ge=0, description="Minimum trials in generator.")
    max_choice_bias: float = Field(
        default=0.1,
        ge=0,
        le=1,
        description="Maximum allowed deviation from 50/50 choice ratio to end trial generation.",
    )
    min_response_rate: float = Field(
        default=0.8,
        ge=0,
        le=1,
        description="Minimum fraction of trials with a choice (non-ignored) to end trial generation.",
    )
    evaluation_window: int = Field(
        default=20, ge=0, description="Number of most recent trials to evaluate the end criteria."
    )


class WarmupTrialGeneratorSpec(BaseCoupledTrialGeneratorSpec):
    type: Literal["WarmupTrialGenerator"] = "WarmupTrialGenerator"

    block_length: Distribution = Field(
        default=Scalar(distribution_parameters=ScalarDistributionParameter(value=1)),
        description="Distribution describing block length.",
    )

    trial_generation_end_parameters: WarmupTrialGenerationEndConditions = Field(
        default=WarmupTrialGenerationEndConditions(), description="Conditions to end trial generation."
    )
    is_baiting: Literal[True] = Field(
        default=True, description="Whether uncollected rewards carry over to the next trial."
    )

    min_block_reward: int = Field(default=1, ge=0, title="Minimal rewards in a block to switch")

    def create_generator(self) -> "WarmupTrialGenerator":
        return WarmupTrialGenerator(self)


class WarmupTrialGenerator(BaseCoupledTrialGenerator):
    spec: WarmupTrialGeneratorSpec

    def _are_end_conditions_met(self) -> bool:
        """
        Check if end conditions are met to stop session
        """
        return self.evaluate_warmup_end_conditions(
            self.is_right_choice_history, self.spec.trial_generation_end_parameters
        )

    @staticmethod
    def evaluate_warmup_end_conditions(
        is_right_choice_history: list, end_conditions: WarmupTrialGenerationEndConditions
    ) -> bool:
        """
        Evaluate warmup end conditions on a choice history (True=right, False=left, None=ignored).

        This is exposed (rather than private) so curriculum evaluation can reuse the same end conditions.
        """
        win = end_conditions.evaluation_window
        choice_history = is_right_choice_history[-win:] if win > 0 else is_right_choice_history

        choice_len = len(choice_history)
        left_choices = choice_history.count(False)
        right_choices = choice_history.count(True)
        unignored = left_choices + right_choices

        finish_ratio = 0 if choice_len == 0 else (unignored) / choice_len
        choice_ratio = 0 if unignored == 0 else right_choices / (unignored)
        if (
            len(is_right_choice_history) >= end_conditions.min_trial
            and finish_ratio >= end_conditions.min_response_rate
            and abs(choice_ratio - 0.5) <= end_conditions.max_choice_bias
        ):
            logger.debug(
                "Warmup trial generation end conditions met: "
                "total trials=%s, "
                "finish ratio=%s, "
                "choice bias=%s" % (len(is_right_choice_history), finish_ratio, abs(choice_ratio - 0.5))
            )
            return True

        logger.debug(
            "Warmup trial generation end conditions are not met: "
            "total trials=%s, "
            "finish ratio=%s, "
            "choice bias=%s" % (len(is_right_choice_history), finish_ratio, abs(choice_ratio - 0.5))
        )
        return False

    def _is_block_switch_allowed(self) -> bool:
        """
        Warmup switches when minimum reward.

        Returns:
            bool indicating whether block can switch
        """

        block_outcomes = self.outcome_history[-self.trials_in_block :] if self.trials_in_block > 0 else []
        reward_count = sum(outcome.is_rewarded for outcome in block_outcomes)
        return reward_count >= self.spec.min_block_reward
