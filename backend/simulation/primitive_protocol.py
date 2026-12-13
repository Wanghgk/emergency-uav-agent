"""Versioned action contracts; legacy names remain readable in archived traces."""

V2_CAPTURE_ACTIONS = frozenset(
    {
        "AIM_AND_CAPTURE",
        "MOVE_TO_VIEWPOINT",
        "CHANGE_ALTITUDE",
        "ORBIT_TARGET",
        "SCAN_LOCAL_REGION",
        "SET_FOV_AND_CAPTURE",
    }
)
V2_MODEL_ACTIONS = V2_CAPTURE_ACTIONS | {"UPDATE_CANDIDATE", "RESET"}
OBSERVATION_ACTIONS = V2_CAPTURE_ACTIONS | {
    "OBSERVE",
    "AIM_CAMERA",
    "SET_IMAGING",
    "RECHECK_REGION",
}
