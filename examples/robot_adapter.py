"""Connect your camera/mask/FK/hand-eye interfaces to the inspector.

No robot motion is issued. Each transform maps B coordinates into A in T_A_B.
"""
from roboiad.geometry import camera_from_reference, validate_pose


def inspect_acquired_frame(inspector, rgb_uint8, foreground_mask, K,
                           T_base_tool, T_tool_camera, T_base_reference):
    # Camera is the OpenCV optical frame, not an OpenGL rendering frame.
    T_base_camera = validate_pose(T_base_tool) @ validate_pose(T_tool_camera)
    T_camera_reference = camera_from_reference(T_base_camera, T_base_reference)
    return inspector.inspect(rgb_uint8, foreground_mask, K, T_camera_reference)
