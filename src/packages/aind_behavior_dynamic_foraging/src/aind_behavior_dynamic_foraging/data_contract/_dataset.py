from aind_behavior_curriculum import Metrics, TrainerState
from aind_behavior_services.session import Session
from contraqctor.contract import Collection, Dataset, Metadata, optional
from contraqctor.contract.camera import Camera
from contraqctor.contract.harp import (
    DeviceYmlByFile,
    HarpDevice,
)
from contraqctor.contract.json import Json, PydanticModel, SoftwareEvents
from contraqctor.contract.mux import MapFromPaths

from .. import __semver__
from ..rig import AindDynamicForagingRig
from ..task_logic import AindDynamicForagingTaskLogic


class HarpCommands(Collection):
    harp_behavior = optional(
        HarpDevice("Behavior.harp", device_yml_hint=DeviceYmlByFile(), name="HarpBehavior"),
        include_children=True,
    )
    harp_manipulator = optional(
        HarpDevice("StepperDriver.harp", device_yml_hint=DeviceYmlByFile(), name="HarpManipulator"),
        include_children=True,
    )
    harp_sniff_detector = optional(
        HarpDevice("SniffDetector.harp", device_yml_hint=DeviceYmlByFile(), name="HarpSniffDetector"),
        include_children=True,
    )
    harp_lickometer_left = optional(
        HarpDevice("LickometerLeft.harp", device_yml_hint=DeviceYmlByFile(), name="HarpLickometerLeft"),
        include_children=True,
    )
    harp_lickometer_right = optional(
        HarpDevice("LickometerRight.harp", device_yml_hint=DeviceYmlByFile(), name="HarpLickometerRight"),
        include_children=True,
    )
    harp_clock_generator = optional(
        HarpDevice("ClockGenerator.harp", device_yml_hint=DeviceYmlByFile(), name="HarpClockGenerator"),
        include_children=True,
    )
    harp_environment_sensor = optional(
        HarpDevice("EnvironmentSensor.harp", device_yml_hint=DeviceYmlByFile(), name="HarpEnvironmentSensor"),
        include_children=True,
    )
    harp_sound_card = optional(
        HarpDevice("SoundCard.harp", device_yml_hint=DeviceYmlByFile(), name="HarpSoundCard"),
        include_children=True,
    )


class SoftwareEventStreams(Collection):
    trial_metrics = SoftwareEvents(
        "TrialMetrics.json", name="TrialMetrics", description="An event emitted with the metrics of a trial."
    )
    final_manipulator_position = SoftwareEvents(
        "FinalManipulatorPosition.json",
        name="FinalManipulatorPosition",
        description="An event emitted when the final manipulator position is recorded.",
    )
    left_manual_auto_reward = optional(
        SoftwareEvents(
            "LeftManualAutoReward.json",
            name="LeftManualAutoReward",
            description="An event emitted when the manual left auto reward is triggered. This manual reward is aligned with go cue.",
        )
    )
    annotations = optional(
        SoftwareEvents(
            "Annotations.json",
            name="Annotations",
            description="An event emitted whenever an annotation is made during the session.",
        )
    )
    right_manual_auto_reward = optional(
        SoftwareEvents(
            "RightManualAutoReward.json",
            name="RightManualAutoReward",
            description="An event emitted when the manual right auto reward is triggered. This manual reward is aligned with go cue.",
        )
    )
    right_manual_water = optional(
        SoftwareEvents(
            "RightManualWater.json",
            name="RightManualWater",
            description="An event emitted when the right manual water is triggered.",
        )
    )
    left_manual_water = optional(
        SoftwareEvents(
            "LeftManualWater.json",
            name="LeftManualWater",
            description="An event emitted when the left manual water is triggered.",
        )
    )
    give_manual_water_right = optional(
        SoftwareEvents(
            "GiveManualWaterRight.json",
            name="GiveManualWaterRight",
            description="An event emitted when manual water is given through visualizer. The value corresponds to whether water was delivered on the Right (True) or Left (False)",
        )
    )
    trial_generator_spec = SoftwareEvents(
        "TrialGeneratorSpec.json",
        name="TrialGeneratorSpec",
        description="An event emitted with the specification for the trial generator.",
    )
    quiescent_period = SoftwareEvents(
        "QuiescentPeriod.json",
        name="QuiescentPeriod",
        description="An event emitted at the start of the quiescent period.",
    )
    response = SoftwareEvents(
        "Response.json",
        name="Response",
        description="An event emitted when a response is registered (timestamp, null = no choice, true = right, false = left).",
    )
    response_period = SoftwareEvents(
        "ResponsePeriod.json",
        name="ResponsePeriod",
        description="An event emitted at the start of the response period.",
    )
    is_right_trigger_quick_retract = SoftwareEvents(
        "IsRightTriggerQuickRetract.json",
        name="IsRightTriggerQuickRetract",
        description="An event emitted when the quick retract logic was triggered (true = right, false = left).",
    )
    deliver_secondary_reinforcer = SoftwareEvents(
        "DeliverSecondaryReinforcer.json",
        name="DeliverSecondaryReinforcer",
        description="An event emitted when a secondary reinforcer is triggered. It serializes the information about the secondary reinforcer.",
    )
    reward_consumption_period = SoftwareEvents(
        "RewardConsumptionPeriod.json",
        name="RewardConsumptionPeriod",
        description="An event emitted at the start of the reward consumption period.",
    )
    trial_outcome = SoftwareEvents(
        "TrialOutcome.json",
        name="TrialOutcome",
        description="An event emitted with the outcome of the trial. It serializes the information about the outcome (reward, choice and trial specifications).",
    )
    iti_period = SoftwareEvents(
        "ItiPeriod.json", name="ItiPeriod", description="An event emitted at the start of the inter-trial interval."
    )
    rng_seed = SoftwareEvents(
        "RngSeed.json", name="RngSeed", description="An event emitted with the random seed used for trial generation."
    )
    initial_manipulator_position = SoftwareEvents(
        "InitialManipulatorPosition.json",
        name="InitialManipulatorPosition",
        description="An event emitted at the start of the experiment to indicate the initial manipulator position.",
    )
    end_session = SoftwareEvents(
        "EndSession.json", name="EndSession", description="An event emitted when the experiment ends."
    )


class Behavior(Collection):
    previous_metrics = Json("previous_metrics.json", name="PreviousMetrics")
    metrics = PydanticModel("metrics.json", model=Metrics, name="Metrics")
    trainer_state = PydanticModel("trainer_state.json", model=TrainerState, name="TrainerState")
    harp_behavior = HarpDevice("Behavior.harp", device_yml_hint=DeviceYmlByFile(), name="HarpBehavior")
    harp_manipulator = HarpDevice("StepperDriver.harp", device_yml_hint=DeviceYmlByFile(), name="HarpManipulator")
    harp_sniff_detector = HarpDevice("SniffDetector.harp", device_yml_hint=DeviceYmlByFile(), name="HarpSniffDetector")
    harp_lickometer_right = HarpDevice(
        "LickometerRight.harp", device_yml_hint=DeviceYmlByFile(), name="HarpLickometerRight"
    )
    harp_lickometer_left = HarpDevice(
        "LickometerLeft.harp", device_yml_hint=DeviceYmlByFile(), name="HarpLickometerLeft"
    )
    harp_clock_generator = HarpDevice(
        "ClockGenerator.harp", device_yml_hint=DeviceYmlByFile(), name="HarpClockGenerator"
    )
    harp_environment_sensor = HarpDevice(
        "EnvironmentSensor.harp", device_yml_hint=DeviceYmlByFile(), name="HarpEnvironmentSensor"
    )
    harp_sound_card = HarpDevice("SoundCard.harp", device_yml_hint=DeviceYmlByFile(), name="HarpSoundCard")
    harp_commands = HarpCommands("HarpCommands", name="HarpCommands", description="Commands sent to Harp devices")
    software_events = SoftwareEventStreams(
        "SoftwareEvents",
        name="SoftwareEvents",
        description="Software events generated by the workflow. The timestamps of these events are low precision and should not be used to align to physiology data.",
    )


class DynamicForagingDataset(Dataset):
    """A Dynamic Foraging dataset."""

    version = __semver__

    behavior = Behavior("behavior", name="Behavior", description="Data from the Behavior modality")
    metadata = Metadata(
        "behavior/Logs",
        session=Session,
        rig=AindDynamicForagingRig,
        task=AindDynamicForagingTaskLogic,
        description="Session, rig and task logic of the acquisition (the *_output.json files, else *_input.json).",
    )
    behavior_videos = MapFromPaths(
        "behavior-videos",
        factory=Camera,
        include=["*"],
        name="BehaviorVideos",
        description="Data from BehaviorVideos modality",
    )
