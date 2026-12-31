# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from enum import Enum
from typing import Optional, Union, List, Any

from numpydantic import NDArray
from pydantic import BaseModel, Field, field_serializer, model_validator

from .embodiment_tags import EmbodimentTag


# Common schema
class RotationType(Enum):
    """Type of rotation representation"""

    AXIS_ANGLE = "axis_angle"
    QUATERNION = "quaternion"
    ROTATION_6D = "rotation_6d"
    MATRIX = "matrix"
    EULER_ANGLES_RPY = "euler_angles_rpy"
    EULER_ANGLES_RYP = "euler_angles_ryp"
    EULER_ANGLES_PRY = "euler_angles_pry"
    EULER_ANGLES_PYR = "euler_angles_pyr"
    EULER_ANGLES_YRP = "euler_angles_yrp"
    EULER_ANGLES_YPR = "euler_angles_ypr"


# LeRobot schema
class LeRobotModalityField(BaseModel):
    """Metadata for a LeRobot modality field."""

    original_key: Optional[str] = Field(
        default=None,
        description="The original key of the modality in the LeRobot dataset",
    )


class LeRobotStateActionMetadata(LeRobotModalityField):
    """Metadata for a LeRobot modality."""

    start: int = Field(
        ...,
        description="The start index of the modality in the concatenated state/action vector",
    )
    end: int = Field(
        ...,
        description="The end index of the modality in the concatenated state/action vector",
    )
    rotation_type: Optional[RotationType] = Field(
        default=None, description="The type of rotation for the modality"
    )
    absolute: bool = Field(default=True, description="Whether the modality is absolute")
    dtype: str = Field(
        default="float64",
        description="The data type of the modality. Defaults to float64.",
    )
    range: Optional[tuple[float, float]] = Field(
        default=None,
        description="The range of the modality, if applicable. Defaults to None.",
    )
    original_key: Optional[str] = Field(
        default=None,
        description="The original key of the modality in the LeRobot dataset.",
    )


class LeRobotStateMetadata(LeRobotStateActionMetadata):
    """Metadata for a LeRobot state modality."""

    original_key: Optional[str] = Field(
        default="observation.state",  # LeRobot convention for states
        description="The original key of the state modality in the LeRobot dataset",
    )


class LeRobotActionMetadata(LeRobotStateActionMetadata):
    """Metadata for a LeRobot action modality."""

    original_key: Optional[str] = Field(
        default="action",  # LeRobot convention for actions
        description="The original key of the action modality in the LeRobot dataset",
    )


class LeRobotTactileMetadata(LeRobotModalityField):
    """Metadata for a LeRobot tactile modality."""

    dtype: str = Field(
        default="float64",
        description="The data type of the modality. Defaults to float64.",
    )

    start: Optional[int] = Field(
        default=None,
        description="Start index in concatenated low-dim tactile vector. Unused when video_source is set.",
    )
    end: Optional[int] = Field(
        default=None,
        description="End index in concatenated low-dim tactile vector. Unused when video_source is set.",
    )

    original_key: Optional[str] = Field(
        default="observation.tactile",  # LeRobot convention for tactile data
        description="The original key of the tactile modality in the LeRobot dataset",
    )

    video_source: Optional[str] = Field(
        default=None,
        description="If set, tactile is loaded as a video stream from this LeRobot video key (e.g. 'observation.images.tactile_left'). Used for GelSight-style image tactile.",
    )


class LeRobotTorqueMetadata(LeRobotModalityField):
    """Metadata for a LeRobot torque modality."""

    dtype: str = Field(default="float64")
    original_key: Optional[str] = Field(default="observation.torque")
    start: int = Field(..., description="The start index of the torque modality in the concatenated torque vector")
    end: int = Field(..., description="The end index of the torque modality in the concatenated torque vector")


class LeRobotRLForceMetadata(LeRobotModalityField):
    """Metadata for a LeRobot rlforce modality."""

    dtype: str = Field(default="float64")
    original_key: Optional[str] = Field(default="rlforce")


class LeRobotModalityMetadata(BaseModel):
    """Metadata for a LeRobot modality."""

    state: dict[str, LeRobotStateMetadata] = Field(
        ...,
        description="The metadata for the state modality. The keys are the names of each split of the state vector.",
    )
    action: dict[str, LeRobotActionMetadata] = Field(
        ...,
        description="The metadata for the action modality. The keys are the names of each split of the action vector.",
    )
    video: dict[str, LeRobotModalityField] = Field(
        ...,
        description="The metadata for the video modality. The keys are the new names of each video modality.",
    )
    annotation: Optional[dict[str, LeRobotModalityField]] = Field(
        default=None,
        description="The metadata for the annotation modality. The keys are the new names of each annotation modality.",
    )

    tactile: Optional[dict[str, LeRobotTactileMetadata]] = Field(
        default=None,
        description="The metadata for the tactile modality. The keys are the new names of each tactile modality.",
    )

    force: Optional[dict[str, LeRobotModalityField]] = Field(
        default=None,
        description="The metadata for the force modality. The keys are the new names of each force modality.",
    )

    rlforce: Optional[dict[str, LeRobotRLForceMetadata]] = Field(
        default=None,
        description="The metadata for the rlforce modality.",
    )

    torque: Optional[dict[str, LeRobotTorqueMetadata]] = Field(
        default=None,
        description="The metadata for the torque modality.",
    )

    @model_validator(mode="before")
    @classmethod
    def migrate_force_to_rlforce(cls, data: Any) -> Any:
        """
        migrate force to rlforce
        """
        joint_pos_abs = data["state"].get("joint_pos_abs")
        if joint_pos_abs is not None:
            if isinstance(data, dict):
                if "force" in data and "rlforce" not in data:
                    data["rlforce"] = data.pop("force")

                if "rlforce" in data and isinstance(data["rlforce"], dict):
                    for key, val in data["rlforce"].items():
                        if isinstance(val, dict) and val.get("original_key") is None:
                            val["original_key"] = "force"

        return data

    @model_validator(mode="before")
    @classmethod
    def drop_unsliced_torque(cls, data: Any) -> Any:
        """Drop torque entries without start/end (e.g. the unused simulated joint torque of RLBench)."""
        if isinstance(data, dict) and isinstance(data.get("torque"), dict):
            if not all(isinstance(v, dict) and "start" in v and "end" in v for v in data["torque"].values()):
                data.pop("torque")
        return data

    def get_key_meta(self, key: str) -> LeRobotModalityField:
        """Get the metadata for a key in the LeRobot modality metadata.

        Args:
            key (str): The key to get the metadata for.

        Returns:
            LeRobotModalityField: The metadata for the key.

        Example:
            lerobot_modality_meta = LeRobotModalityMetadata.model_validate(U.load_json(modality_meta_path))
            lerobot_modality_meta.get_key_meta("state.joint_shoulder_y")
            lerobot_modality_meta.get_key_meta("video.main_camera")
            lerobot_modality_meta.get_key_meta("annotation.human.action.task_description")
        """
        split_key = key.split(".")
        modality = split_key[0]
        subkey = ".".join(split_key[1:])

        if not subkey:
            subkey = modality

        if modality == "state":
            if subkey not in self.state:
                raise ValueError(
                    f"Key: {key}, state key {subkey} not found in metadata, available state keys: {self.state.keys()}"
                )
            return self.state[subkey]
        elif modality == "action":
            if subkey not in self.action:
                raise ValueError(
                    f"Key: {key}, action key {subkey} not found in metadata, available action keys: {self.action.keys()}"
                )
            return self.action[subkey]
        elif modality == "video":
            if subkey not in self.video:
                raise ValueError(
                    f"Key: {key}, video key {subkey} not found in metadata, available video keys: {self.video.keys()}"
                )
            return self.video[subkey]
        elif modality == "annotation":
            assert self.annotation is not None, (
                "Trying to get annotation metadata for a dataset with no annotations"
            )
            if subkey not in self.annotation:
                raise ValueError(
                    f"Key: {key}, annotation key {subkey} not found in metadata, available annotation keys: {self.annotation.keys()}"
                )
            return self.annotation[subkey]

        elif modality == "tactile":
            assert self.tactile is not None, "Trying to get tactile metadata for a dataset with no tactile data"
            if subkey not in self.tactile:
                raise ValueError(
                    f'Key: {key}, tactile key "{subkey}" not found in metadata, available tactile keys: {self.tactile.keys()}'
                )
            return self.tactile[subkey]

        elif modality == "torque":
            assert self.torque is not None, "Trying to get torque metadata for a dataset with no torque data"
            if subkey not in self.torque:
                raise ValueError(
                    f'Key: {key}, torque key "{subkey}" not found in metadata, available torque keys: {self.torque.keys()}'
                )
            return self.torque[subkey]

        elif modality == "force":
            assert self.force is not None, "Trying to get force metadata for a dataset with no force data"
            if subkey not in self.force:
                raise ValueError(
                    f'Key: {key}, force key "{subkey}" not found in metadata, available force keys: {self.force.keys()}'
                )
            return self.force[subkey]

        elif modality == "rlforce":
            assert self.rlforce is not None, "Trying to get rlforce metadata for a dataset with no rlforce data"
            if subkey not in self.rlforce:
                raise ValueError(
                    f'Key: {key}, rlforce key "{subkey}" not found in metadata, available rlforce keys: {self.rlforce.keys()}'
                )
            return self.rlforce[subkey]

        else:
            raise ValueError(f"Key: {key}, unexpected modality: {modality}")


# Dataset schema (parsed from LeRobot schema and simplified)


class DatasetStatisticalValues(BaseModel):
    # accepts List[List[float]] as well as List[float]
    max: Union[NDArray, List[List[float]], List[float], float] = Field(..., description="Maximum values")
    min: Union[NDArray, List[List[float]], List[float], float] = Field(..., description="Minimum values")
    mean: Union[NDArray, List[List[float]], List[float], float] = Field(..., description="Mean values")
    std: Union[NDArray, List[List[float]], List[float], float] = Field(..., description="Standard deviation")
    q01: Union[NDArray, List[List[float]], List[float], float] = Field(..., description="1st percentile values")
    q99: Union[NDArray, List[List[float]], List[float], float] = Field(..., description="99th percentile values")

    @field_serializer("*", when_used="json")
    def serialize_ndarray(self, v: Any) -> Any:
        # convert numpy arrays to lists; return lists unchanged
        if hasattr(v, "tolist"):
            return v.tolist()
        return v


class DatasetStatistics(BaseModel):
    state: dict[str, DatasetStatisticalValues] = Field(..., description="Statistics of the state")
    action: dict[str, DatasetStatisticalValues] = Field(..., description="Statistics of the action")
    tactile: Optional[dict[str, DatasetStatisticalValues]] = Field(
        default_factory=dict, description="Statistics of the tactile"
    )
    rlforce: Optional[dict[str, DatasetStatisticalValues]] = Field(
        default_factory=dict, description="Statistics of the rlforce"
    )
    torque: Optional[dict[str, DatasetStatisticalValues]] = Field(
        default_factory=dict, description="Statistics of the torque"
    )
    # if want to restrict the keys, erase default_factory=dict,


class VideoMetadata(BaseModel):
    """Metadata of the video modality"""

    resolution: tuple[int, int] = Field(..., description="Resolution of the video")
    channels: int = Field(..., description="Number of channels in the video", gt=0)
    fps: float = Field(..., description="Frames per second", gt=0)


class StateActionMetadata(BaseModel):
    absolute: bool = Field(..., description="Whether the state or action is absolute")
    rotation_type: Optional[RotationType] = Field(None, description="Type of rotation, if any")
    shape: tuple[int, ...] = Field(..., description="Shape of the state or action")
    continuous: bool = Field(..., description="Whether the state or action is continuous")


class TactileMetadata(BaseModel):
    shape: tuple[int, ...] = Field(..., description="Shape of the tactile")
    continuous: bool = Field(..., description="Whether the tactile is continuous")


class TorqueMetadata(BaseModel):
    shape: tuple[int, ...] = Field(..., description="Shape of the torque")
    continuous: bool = Field(..., description="Whether the torque is continuous")


class RLForceMetadata(BaseModel):
    shape: tuple[int, ...] = Field(..., description="Shape of the rlforce")
    continuous: bool = Field(..., description="Whether the rlforce is continuous")


class DatasetModalities(BaseModel):
    video: dict[str, VideoMetadata] = Field(..., description="Metadata of the video")
    state: dict[str, StateActionMetadata] = Field(..., description="Metadata of the state")
    action: dict[str, StateActionMetadata] = Field(..., description="Metadata of the action")
    tactile: Optional[dict[str, TactileMetadata]] = Field(
        default_factory=dict, description="Metadata of the tactile"
    )
    rlforce: Optional[dict[str, RLForceMetadata]] = Field(
        default_factory=dict, description="Metadata of the rlforce"
    )
    torque: Optional[dict[str, TorqueMetadata]] = Field(default_factory=dict, description="Metadata of the torque")
    # if want to restrict the keys, erase default_factory=dict,


class DatasetMetadata(BaseModel):
    """Metadata of the trainable dataset

    Changes:
        - Update to use the new RawCommitHashMetadataMetadata_V1_2
    """

    statistics: DatasetStatistics = Field(..., description="Statistics of the dataset")
    modalities: DatasetModalities = Field(..., description="Metadata of the modalities")
    embodiment_tag: EmbodimentTag = Field(..., description="Embodiment tag of the dataset")
