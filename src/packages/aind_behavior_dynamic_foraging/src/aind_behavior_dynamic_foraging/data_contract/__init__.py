"""Data contract of Dynamic Foraging sessions.

``dataset(path, version=None)`` opens a session with the contract for its version, read from the
task logic file; without one, the latest contract is used (with a warning).
"""

from contraqctor.contract import ContractVersions, VersionRange

from ._dataset import DynamicForagingDataset

versions = ContractVersions(
    VersionRange(">=0.4.4", DynamicForagingDataset),
    VersionRange("<0.4.4", DynamicForagingDataset, best_effort="no dedicated contract; loaded with the 0.4.4 contract"),
)
dataset = versions.open
