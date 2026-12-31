# SPDX-License-Identifier: Apache-2.0
"""MC2-backed AFD connector for Ascend A2 (910B) cards."""

from afd_plugin.connectors.npu.mc2.connector import (
    MC2AFDConnector,
    MC2TransferState,
)

__all__ = ["MC2AFDConnector", "MC2TransferState"]
