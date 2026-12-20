from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np


APPEARANCE_SIZE = 64
APPEARANCE_SCHEMA_VERSION = "miworld-player-views-v1"
_COLORIZE = re.compile(r"^\[colorize:(#[0-9A-Fa-f]{6}(?:[0-9A-Fa-f]{2})?):([^]]+)$")
_CATALOG_TEXTURES = {
    "solaris-v1-technoblade": "miworld_skin_solaris_technoblade_legacy.png",
    "solaris-v1-test": "miworld_skin_solaris_test_legacy.png",
    "human-default-v1-steve-wide": "miworld_skin_steve_wide_legacy.png",
    "human-default-v1-steve-slim": "miworld_skin_steve_slim_legacy.png",
    "human-default-v1-alex-wide": "miworld_skin_alex_wide_legacy.png",
    "human-default-v1-alex-slim": "miworld_skin_alex_slim_legacy.png",
    "human-default-v1-ari-wide": "miworld_skin_ari_wide_legacy.png",
    "human-default-v1-ari-slim": "miworld_skin_ari_slim_legacy.png",
    "human-default-v1-efe-wide": "miworld_skin_efe_wide_legacy.png",
    "human-default-v1-efe-slim": "miworld_skin_efe_slim_legacy.png",
    "human-default-v1-kai-wide": "miworld_skin_kai_wide_legacy.png",
    "human-default-v1-kai-slim": "miworld_skin_kai_slim_legacy.png",
    "human-default-v1-makena-wide": "miworld_skin_makena_wide_legacy.png",
    "human-default-v1-makena-slim": "miworld_skin_makena_slim_legacy.png",
    "human-default-v1-noor-wide": "miworld_skin_noor_wide_legacy.png",
    "human-default-v1-noor-slim": "miworld_skin_noor_slim_legacy.png",
    "human-default-v1-sunny-wide": "miworld_skin_sunny_wide_legacy.png",
    "human-default-v1-sunny-slim": "miworld_skin_sunny_slim_legacy.png",
    "human-default-v1-zuri-wide": "miworld_skin_zuri_wide_legacy.png",
    "human-default-v1-zuri-slim": "miworld_skin_zuri_slim_legacy.png",
    "npc_villager-v1": "mobs_mc_villager.png",
    "npc_zombie-v1": "mobs_mc_zombie.png",
    "npc_skeleton-v1": "mobs_mc_skeleton.png",
}
_NPC_CATALOG_IDS = frozenset({
    "npc_villager-v1", "npc_zombie-v1", "npc_skeleton-v1",
})
_NPC_VIEW_ROOT = Path(__file__).with_name("assets") / "npc_views"


def _split_top_level(value: str, separator: str = "^") -> list[str]:
    parts, start, depth = [], 0, 0
    for index, char in enumerate(value):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == separator and depth == 0:
            parts.append(value[start:index])
            start = index + 1
    parts.append(value[start:])
    return parts


def _unwrap(value: str) -> str:
    value = value.strip()
    while value.startswith("(") and value.endswith(")"):
        depth = 0
        closes_at_end = False
        for index, char in enumerate(value):
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    closes_at_end = index == len(value) - 1
                    break
        if not closes_at_end:
            break
        value = value[1:-1].strip()
    return value


def _rgba(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"could not decode texture {path}")
    if image.ndim == 2:
        rgb = np.repeat(image[..., None], 3, axis=-1)
        return np.concatenate((rgb, np.full((*image.shape, 1), 255, np.uint8)), axis=-1)
    if image.shape[-1] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGBA)
    return cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)


def _resize_like(image: np.ndarray, height: int, width: int) -> np.ndarray:
    if image.shape[:2] == (height, width):
        return image
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_NEAREST)


def _overlay(background: np.ndarray, foreground: np.ndarray) -> np.ndarray:
    if foreground.shape[0] * foreground.shape[1] < background.shape[0] * background.shape[1]:
        foreground = _resize_like(foreground, *background.shape[:2])
    elif background.shape[:2] != foreground.shape[:2]:
        background = _resize_like(background, *foreground.shape[:2])
    bg = background.astype(np.float32) / 255.0
    fg = foreground.astype(np.float32) / 255.0
    fg_a, bg_a = fg[..., 3:4], bg[..., 3:4]
    out_a = fg_a + bg_a * (1.0 - fg_a)
    numerator = fg[..., :3] * fg_a + bg[..., :3] * bg_a * (1.0 - fg_a)
    out_rgb = np.divide(numerator, out_a, out=np.zeros_like(numerator), where=out_a > 0)
    return np.rint(np.concatenate((out_rgb, out_a), axis=-1) * 255.0).astype(np.uint8)


class TextureResolver:
    """Resolve the texture operations currently emitted by VoxeLibre skins."""

    def __init__(self, roots: list[Path] | tuple[Path, ...]):
        self.paths: dict[str, Path] = {}
        for root in roots:
            if root.exists():
                for path in root.rglob("*.png"):
                    self.paths.setdefault(path.name, path)

    def render(self, expression: str) -> np.ndarray | None:
        expression = _unwrap(str(expression))
        if expression in {"", "blank.png", "no_texture.png"} or ":" in expression and "^" not in expression:
            return None
        parts = _split_top_level(expression)
        image = self._atom(parts[0])
        if image is None:
            return None
        for part in parts[1:]:
            part = _unwrap(part)
            modifier = _COLORIZE.match(part)
            if modifier:
                image = self._colorize(image, modifier.group(1), modifier.group(2))
                continue
            if part.startswith("["):
                return None
            foreground = self.render(part)
            if foreground is None:
                if part in {"blank.png", "no_texture.png"}:
                    continue
                return None
            image = _overlay(image, foreground)
        return image

    def _atom(self, value: str) -> np.ndarray | None:
        value = _unwrap(value)
        if "^" in value:
            return self.render(value)
        path = self.paths.get(value)
        return None if path is None else _rgba(path)

    @staticmethod
    def _colorize(image: np.ndarray, color: str, ratio: str) -> np.ndarray:
        raw = color.removeprefix("#")
        rgb = np.asarray([int(raw[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)
        if ratio == "alpha":
            weight = image[..., 3:4].astype(np.float32) / 255.0
        else:
            weight = np.full((*image.shape[:2], 1), int(ratio) / 255.0, np.float32)
        output = image.copy()
        output[..., :3] = np.rint(
            rgb * weight + image[..., :3].astype(np.float32) * (1.0 - weight)
        ).astype(np.uint8)
        return output


def _face(skin: np.ndarray, box: tuple[int, int, int, int], *, mirror: bool = False) -> np.ndarray:
    x0, y0, x1, y1 = box
    value = skin[y0:y1, x0:x1]
    return value[:, ::-1] if mirror else value


def voxelibre_legacy_skin(skin: np.ndarray) -> np.ndarray:
    """Convert a modern Minecraft atlas for VoxeLibre's 64x32 player meshes.

    The bundled VoxeLibre meshes use UV coordinates normalized for a 64x32
    texture. Supplying a 64x64 atlas therefore samples the wrong vertical
    locations. Flatten the modern outer layers over the corresponding base
    regions, then return the 64x32 atlas expected by those meshes.
    """
    if skin.shape[:2] != (64, 64) or skin.shape[-1] != 4:
        raise ValueError("modern player texture must be a 64x64 RGBA atlas")
    output = skin[:32].copy()
    # Head overlay, then torso, right leg, and right arm overlays. The legacy
    # mesh mirrors right-side limbs for the left side.
    output[0:16, 0:32] = _overlay(output[0:16, 0:32], skin[0:16, 32:64])
    output[16:32, 16:40] = _overlay(output[16:32, 16:40], skin[32:48, 16:40])
    output[16:32, 0:16] = _overlay(output[16:32, 0:16], skin[32:48, 0:16])
    output[16:32, 40:56] = _overlay(output[16:32, 40:56], skin[32:48, 40:56])
    return output


def player_views(skin: np.ndarray, scale: int = 8) -> dict[str, np.ndarray]:
    """Assemble canonical front/back/side views from a Minecraft humanoid atlas."""
    if skin.shape[0] < 32 or skin.shape[1] < 64:
        raise ValueError("player texture must contain the 64x32 humanoid atlas")

    if skin.shape[0] >= 64:
        def layered(base: tuple[int, int, int, int],
                    outer: tuple[int, int, int, int]) -> np.ndarray:
            return _overlay(_face(skin, base), _face(skin, outer))

        def assembled_modern(view: str) -> np.ndarray:
            output = np.zeros((32, 16, 4), dtype=np.uint8)

            def place(value: np.ndarray, y: int, x: int) -> None:
                height, width = value.shape[:2]
                output[y:y + height, x:x + width] = _overlay(
                    output[y:y + height, x:x + width], value)

            head = {
                "front": ((8, 8, 16, 16), (40, 8, 48, 16)),
                "back": ((24, 8, 32, 16), (56, 8, 64, 16)),
                "right": ((0, 8, 8, 16), (32, 8, 40, 16)),
                "left": ((16, 8, 24, 16), (48, 8, 56, 16)),
            }
            body = {
                "front": ((20, 20, 28, 32), (20, 36, 28, 48)),
                "back": ((32, 20, 40, 32), (32, 36, 40, 48)),
                "right": ((16, 20, 20, 32), (16, 36, 20, 48)),
                "left": ((28, 20, 32, 32), (28, 36, 32, 48)),
            }
            place(layered(*head[view]), 0, 4)
            if view == "front":
                place(layered(*body[view]), 8, 4)
                place(layered((44, 20, 48, 32), (44, 36, 48, 48)), 8, 0)
                place(layered((36, 52, 40, 64), (52, 52, 56, 64)), 8, 12)
                place(layered((4, 20, 8, 32), (4, 36, 8, 48)), 20, 4)
                place(layered((20, 52, 24, 64), (4, 52, 8, 64)), 20, 8)
            elif view == "back":
                place(layered(*body[view]), 8, 4)
                place(layered((44, 52, 48, 64), (60, 52, 64, 64)), 8, 0)
                place(layered((52, 20, 56, 32), (52, 36, 56, 48)), 8, 12)
                place(layered((28, 52, 32, 64), (12, 52, 16, 64)), 20, 4)
                place(layered((12, 20, 16, 32), (12, 36, 16, 48)), 20, 8)
            elif view == "right":
                place(layered(*body[view]), 8, 6)
                place(layered((40, 20, 44, 32), (40, 36, 44, 48)), 8, 6)
                place(layered((0, 20, 4, 32), (0, 36, 4, 48)), 20, 6)
            else:
                place(layered(*body[view]), 8, 6)
                place(layered((40, 52, 44, 64), (56, 52, 60, 64)), 8, 6)
                place(layered((24, 52, 28, 64), (8, 52, 12, 64)), 20, 6)
            return cv2.resize(output, (16 * scale, 32 * scale),
                              interpolation=cv2.INTER_NEAREST)

        return {view: assembled_modern(view)
                for view in ("front", "back", "left", "right")}

    faces = {
        "head_front": (8, 8, 16, 16), "head_back": (24, 8, 32, 16),
        "head_right": (0, 8, 8, 16), "head_left": (16, 8, 24, 16),
        "body_front": (20, 20, 28, 32), "body_back": (32, 20, 40, 32),
        "body_right": (16, 20, 20, 32), "body_left": (28, 20, 32, 32),
        "arm_front": (44, 20, 48, 32), "arm_back": (52, 20, 56, 32),
        "arm_right": (40, 20, 44, 32), "arm_left": (48, 20, 52, 32),
        "leg_front": (4, 20, 8, 32), "leg_back": (12, 20, 16, 32),
        "leg_right": (0, 20, 4, 32), "leg_left": (8, 20, 12, 32),
    }

    def assembled(view: str) -> np.ndarray:
        output = np.zeros((32, 16, 4), dtype=np.uint8)
        if view in {"front", "back"}:
            output[0:8, 4:12] = _face(skin, faces[f"head_{view}"])
            output[8:20, 4:12] = _face(skin, faces[f"body_{view}"])
            arm = _face(skin, faces[f"arm_{view}"])
            leg = _face(skin, faces[f"leg_{view}"])
            output[8:20, 0:4] = arm[:, ::-1]
            output[8:20, 12:16] = arm
            output[20:32, 4:8] = leg[:, ::-1]
            output[20:32, 8:12] = leg
        else:
            output[0:8, 4:12] = _face(skin, faces[f"head_{view}"])
            # The near arm and leg occlude the torso/other limbs in an orthographic side view.
            output[8:20, 6:10] = _face(skin, faces[f"arm_{view}"])
            output[20:32, 6:10] = _face(skin, faces[f"leg_{view}"])
        return cv2.resize(output, (16 * scale, 32 * scale), interpolation=cv2.INTER_NEAREST)

    return {view: assembled(view) for view in ("front", "back", "left", "right")}


def canonical_npc_views(catalog_id: str) -> dict[str, np.ndarray] | None:
    """Load model-aware views for fixed VoxeLibre NPC identities.

    Mob textures use the UV layout of their B3D mesh even when they happen to
    be 64x64 pixels.  Treating them as player skins produces scrambled bodies.
    These assets are rendered from the actual model UVs using the
    ``gym_envs/mods/npc_view_gallery/`` Luanti mod.
    """
    if catalog_id not in _NPC_CATALOG_IDS:
        return None
    views = {}
    for view in ("front", "back", "left", "right"):
        path = _NPC_VIEW_ROOT / catalog_id / f"{view}.png"
        if not path.is_file():
            raise FileNotFoundError(f"missing canonical NPC view: {path}")
        views[view] = _rgba(path)
    return views


def write_player_views(
    output_root: Path, snapshots: list[list[dict]], num_agents: int, texture_roots: list[Path],
    catalog_ids: dict[str, str] | None = None,
) -> list[dict]:
    """Write one portable four-view appearance folder for each player-shaped agent slot."""
    resolver = TextureResolver(texture_roots)
    histories: dict[str, list[dict]] = {}
    for snapshot in snapshots:
        for entity in snapshot:
            entity_id = str(entity.get("id") or "")
            if entity_id.startswith("agent"):
                histories.setdefault(entity_id, []).append(entity)
    records = []
    output_root.mkdir(parents=True, exist_ok=True)
    for agent_index in range(num_agents):
        entity_id = f"agent{agent_index}"
        chosen_expression, skin = None, None
        catalog_id = (catalog_ids or {}).get(entity_id, "")
        expressions = []
        expected_expression = _CATALOG_TEXTURES.get(catalog_id)
        if expected_expression is not None:
            expressions.append(expected_expression)
        # A catalog identity is authoritative. Snapshot textures are only a
        # fallback for legacy/unknown IDs because an NPC player proxy can expose
        # a stale human texture in its terminal row even though the video uses
        # the fixed role model and texture.
        for entity in reversed(histories.get(entity_id, ())):
            expressions.extend(str(value) for value in entity.get("textures") or ())
        for expression in expressions:
            candidate = resolver.render(expression)
            if candidate is None or not np.any(candidate[..., 3]):
                continue
            if candidate.shape[0] >= 32 and candidate.shape[1] >= 64:
                chosen_expression, skin = expression, candidate
                break
        if skin is None:
            raise ValueError(f"could not resolve humanoid appearance for {entity_id}")
        folder = output_root / entity_id
        folder.mkdir()
        views = canonical_npc_views(catalog_id) or player_views(skin)
        files = {}
        for view, rgba in views.items():
            filename = f"{view}.png"
            cv2.imwrite(str(folder / filename), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
            files[view] = filename
        used_procedural_fallback = bool(
            expected_expression is not None
            and catalog_id not in _NPC_CATALOG_IDS
            and chosen_expression != expected_expression
        )
        record = {
            "entity_id": entity_id,
            "appearance_id": (catalog_ids or {}).get(entity_id),
            "files": files,
            "source_expression": chosen_expression,
            "source_rgba_sha256": hashlib.sha256(skin.tobytes()).hexdigest(),
            "view_render_method": (
                "voxelibre_b3d_uv" if catalog_id in _NPC_CATALOG_IDS
                else "minecraft_skin_atlas"
            ),
            "view_shape": [32 * 8, 16 * 8, 4],
        }
        if used_procedural_fallback:
            record["skin_fallback"] = "voxelibre_procedural"
        (folder / "appearance.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        records.append(record)
    (output_root / "index.json").write_text(
        json.dumps({"schema_version": APPEARANCE_SCHEMA_VERSION, "players": records},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return records
