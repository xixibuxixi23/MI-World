"""Shared visual capture settings for every MI-World collection path."""

VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
# Keep the client render/update ceiling separate from the encoded video timebase.
# Collection still records one observation per environment step; the output file
# is played at 24 FPS while the client is allowed to run faster when resources
# permit.
ENGINE_FPS_MAX = 60.0
OUTPUT_VIDEO_FPS = 24.0
SIMULATION_STEP_SECONDS = 1.0 / OUTPUT_VIDEO_FPS
VISUAL_PROFILE = "solaris-aligned-v1"

# Two client windows may share the fallback Xvfb desktop.
XVFB_WIDTH = VIDEO_WIDTH * 2
XVFB_HEIGHT = VIDEO_HEIGHT

SMOOTH_LIGHTING = True
ENABLE_PARTICLES = True
HUD_SCALING = 1.0


def video_fps(frameskip: int) -> float:
    return OUTPUT_VIDEO_FPS / frameskip


VIDEO_SIZE = (VIDEO_WIDTH, VIDEO_HEIGHT)
COOPERATIVE_VIDEO_SIZE = (VIDEO_WIDTH * 2, VIDEO_HEIGHT)


def visual_metadata() -> dict[str, object]:
    return {
        "profile": VISUAL_PROFILE,
        "engine_fps_max": ENGINE_FPS_MAX,
        "output_video_fps": OUTPUT_VIDEO_FPS,
        "simulation_step_seconds": SIMULATION_STEP_SECONDS,
        "timing_policy": "fixed-server-step-v1",
        "smooth_lighting": SMOOTH_LIGHTING,
        "particles": ENABLE_PARTICLES,
        "hud_scaling": HUD_SCALING,
    }
