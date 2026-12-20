"""Calibrated camera commands with an angular, not device-unit, speed limit."""
import math


def camera_command(error: float, gain: float, *, response: float = .45,
                   limit: float = .12, minimum: float = 0.,
                   max_degrees: float = 6.) -> float:
    if not math.isfinite(gain) or abs(gain) < 1e-8:
        raise ValueError("camera gain must be finite and nonzero")
    angle = max(-math.radians(max_degrees), min(math.radians(max_degrees), response * error))
    value = max(-limit, min(limit, angle / gain))
    # Integer mouse conversion needs a pixel-sized minimum; avoid reversing
    # sign or amplifying a command beyond the requested device-unit limit.
    if 0 < abs(value) < minimum:
        value = math.copysign(min(minimum, limit), value)
    return value


def pixel_camera_command(error: float, gain: float, half_extent: int, *,
                         response: float = .45, limit: float = .12,
                         max_degrees: float = 6.) -> float:
    """Emit whole mouse pixels; accept subpixel error instead of chattering.

    Craftium truncates normalized motion * half_extent to integer pixels.
    A 0.75-pixel deadband lets a one-pixel correction settle on either side
    of an unreachable exact angle. No residual is accumulated during holds.
    """
    if half_extent < 1 or not math.isfinite(gain) or abs(gain) < 1e-8:
        raise ValueError("valid pixel extent and calibration gain required")
    error_pixels = error / gain * half_extent
    if abs(error_pixels) <= .75:
        return 0.
    requested = camera_command(error, gain, response=response, limit=limit,
                               max_degrees=max_degrees) * half_extent
    pixels = max(1, int(abs(requested) + .5))
    # Limit rounding to the angular/device budget where a full pixel fits.
    cap = max(1, int(min(limit, math.radians(max_degrees) / abs(gain)) * half_extent))
    pixels = min(pixels, cap)
    # Small encoding margin survives float32 conversion + truncation in backend.
    return math.copysign((pixels + .0001) / half_extent, error_pixels)
