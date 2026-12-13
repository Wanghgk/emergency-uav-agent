"""An independent UE external camera. All positions are world NED metres."""

import math

from pydantic import BaseModel, ConfigDict, Field

CAMERA = "bootstrap_observer"


class ObserverView(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    azimuth: float = Field(default=45, ge=-360, le=360)
    elevation: float = Field(default=28, ge=5, le=85)
    distance: float = Field(default=32, ge=3, le=200)
    north: float = Field(default=0, ge=-250, le=250)
    east: float = Field(default=0, ge=-250, le=250)
    up: float = Field(default=0, ge=-100, le=100)

    def camera_position(self, drone):
        yaw, tilt = math.radians(self.azimuth), math.radians(self.elevation)
        reach = self.distance * math.cos(tilt)
        return (
            drone[0] + self.north - reach * math.cos(yaw),
            drone[1] + self.east - reach * math.sin(yaw),
            drone[2] - self.up - self.distance * math.sin(tilt),
        )


def observer_settings(center):
    return dict(
        X=center[0],
        Y=center[1],
        Z=center[2] - 40,
        Pitch=-28,
        Roll=0,
        Yaw=45,
        CaptureSettings=[dict(ImageType=0, Width=960, Height=540, FOV_Degrees=70)],
    )


def capture_observer(client, api, offset, view):
    """Read the live UAV pose; never use target truth or alter vehicle/camera control."""
    local = client.simGetVehiclePose(vehicle_name="Drone0").position
    drone = tuple(
        a + b
        for a, b in zip((local.x_val, local.y_val, local.z_val), offset, strict=True)
    )
    if not all(map(math.isfinite, drone)):
        raise ValueError("aircraft pose unavailable")
    camera = api.Pose(
        api.Vector3r(*view.camera_position(drone)),
        api.to_quaternion(math.radians(-view.elevation), 0, math.radians(view.azimuth)),
    )
    client.simSetCameraPose(CAMERA, camera, external=True)
    [frame] = client.simGetImages(
        [api.ImageRequest(CAMERA, api.ImageType.Scene, False, True)], external=True
    )
    if frame.width <= 0 or not frame.image_data_uint8:
        raise ValueError("observer camera not ready")
    return bytes(frame.image_data_uint8)
