"""Set a Blender camera's location and orientation at a continuous video time."""
import math
from mathutils import Matrix, Vector


def place(camera, design, seconds):
    path = design["path"]
    phase = 2*math.pi*seconds/design.get("period_s", design["orbit_period_s"])
    azimuth = design["azimuth_deg"]
    radius = design["horizontal_radius_m"]
    pan = 0.
    if path == "orbit":
        azimuth += design["orbit_amplitude_deg"]*math.sin(phase)
    elif path == "dolly":
        radius -= design["travel_m"]*(1-math.cos(phase))/2
    elif path == "pan":
        pan = math.radians(design["pan_amplitude_deg"])*math.sin(phase)
    elif path != "stationary":
        raise ValueError(f"Unknown camera path {path}")
    if radius <= 0:
        raise ValueError("Camera radius must stay positive")
    angle = math.radians(azimuth)
    camera.location = (radius*math.cos(angle),radius*math.sin(angle),design["camera_height_m"])
    direction = Vector(design["initial_target_xyz_m"])-camera.location
    camera.rotation_euler = (Matrix.Rotation(pan,3,'Z') @ direction).to_track_quat('-Z','Y').to_euler()
