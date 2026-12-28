"""The only block campaigns that may be prepared, submitted, run or merged."""

from dataclasses import dataclass
import math
from types import MappingProxyType

MORRIS_SCHEMA = "task10b_full_morris_blocks_v1"
CASE_SCHEMA = "native_case_blocks_v1"
TUNING_ID = "native_tuning_v1"
HELDOUT_ID = "native_heldout_v1"
SOBOL_A_ID, SOBOL_B_ID = "native_sobol_a_v1", "native_sobol_b_v1"
BLOCK_SIZE = 100


@dataclass(frozen=True)
class BlockCampaign:
    experiments: int
    reference: int
    candidate: int
    run_schema: str = "native_case_run_manifest_v1"
    block_schema: str = "native_case_block_v1"

    @property
    def counts(self):
        return {"experiments": self.experiments, "candidate": self.candidate, "reference": self.reference}

    @property
    def fits(self):
        return self.reference + self.candidate

    @property
    def phases(self):
        """Phase -> (fits, array blocks)."""
        return {phase: (n, math.ceil(n / BLOCK_SIZE))
                for phase, n in (("reference", self.reference), ("candidate", self.candidate))}

    @property
    def jobs(self):
        return sum(blocks for _, blocks in self.phases.values())


MORRIS = BlockCampaign(21, 5040, 7680, "task10b_full_run_manifest_v1", "task10b_morris_block_v1")
# Held-out: 48 candidates fewer for each condition that keeps its reference.
CASE_CAMPAIGNS = MappingProxyType({
    TUNING_ID: (BlockCampaign(48, 48, 3072),),
    HELDOUT_ID: tuple(BlockCampaign(336, 336, n) for n in (240, 192, 144)),
    SOBOL_A_ID: (BlockCampaign(2, 2507, 3584),),
    SOBOL_B_ID: (BlockCampaign(2, 2524, 3584),),
})


def campaign_for(plan):
    """Select by plan schema and campaign ID (and declared held-out counts)."""
    schema, campaign_id = plan.get("schema"), plan.get("campaign_id")
    if schema == MORRIS_SCHEMA and campaign_id not in CASE_CAMPAIGNS:
        return MORRIS
    if schema == CASE_SCHEMA:
        for campaign in CASE_CAMPAIGNS.get(campaign_id, ()):
            if plan.get("counts") == campaign.counts:
                return campaign
    raise ValueError("Unknown block campaign schema/ID/counts")
