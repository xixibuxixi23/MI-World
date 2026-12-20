# Action training data contract

New episodes use `miworld-action-training-v3` (`v1` and `v2` remain readable for older episodes). Collection preserves complete
raw transitions instead of imposing a training alignment:

```text
observation_t -> action_t -> observation_t+1
```

An episode with `T` actions contains `T+1` synchronized video/state observations.
The training loader chooses `observation[:-1] -> action` for policy learning or
`(observation[:-1], action) -> observation[1:]` for dynamics learning.

By default, the collector writes synchronized `1280x720` videos at 24 FPS, `data.npz`,
`training_metadata.json`, and `sha256.txt`. `rgb_agent0.mp4` and
`rgb_agent1.mp4` are the canonical training video names.
New captures use visual profile `solaris-aligned-v1`: smooth lighting and
particles are enabled, and HUD scaling is `1.0`. The client update/render ceiling
is `60` FPS while videos retain a fixed `24` FPS output timebase. The manifest records the
profile and its individual settings.

## Action supervision

- `action [T,2,23]`: legacy 2daction-compatible boolean multihot condition.
- `action_keys [T,2,21]`: every Craftium key in engine order.
- `action_mouse [T,2,2]`: signed continuous mouse x/y values.
- `action_continuous [T,2,23]`: 21 key values followed by mouse x/y.
- `action_source [T,2]`: teacher behavior label.
- `policy_train_mask [T,A]`: excludes inactive observers, startup, and camera calibration.
- `language_policy_train_mask [T,A]`: valid policy steps for `builder` slots only.
- `npc_policy_train_mask [T,A]`: valid steps for peaceful/hostile/defender NPC slots.
- `native_npc_policy_train_mask [T,A]`: compatibility alias for older readers.
- `roaming_policy_train_mask [T,A]`: valid steps for free or construction-area roamers.
- `intentional_wait_mask [T,2]`: distinguishes cooperative waiting from an accidental noop.

The exact key order and item vocabulary are stored in
`training_metadata.json`; consumers must not redefine either order implicitly.

## Event supervision

New captures use `miworld-events-v3`. Every model-facing edit or combat event stores
`transition_index=t`, meaning that `action[t]` caused the event observed in
`observation[t+1]`. Server-originated events also retain `server_tick` and
`within_tick_order`; `within_transition_order` preserves their collection order inside one
action transition.

Combat uses three distinct event types:

- `attack_attempt`: the outgoing action pressed the attack/dig key;
- `attack_contact`: the engine punch callback reached a character. Its optional
  `contact_damage_estimate` is diagnostic and can be zero or be suppressed by game damage rules;
- `damage`: VoxeLibre's damage callback confirmed a damaging interaction.

Delayed contacts and damage callbacks are linked to the most recent compatible source/target
attempt within four transitions. Linked events store `attempt_id`,
`attempt_transition_index`, and `callback_latency_steps`. Consumers should derive the
authoritative per-transition HP outcome as `max(0, hp[t] - hp[t+1])`; a red hurt animation or
an `attack_contact` alone does not imply HP loss. Event-v2 episodes remain readable, but their
undifferentiated `attack` events must not be treated as clean damage targets.

An attack's `target` and `target_entity_id` are the canonical character ID. If the engine ray
hit a wielded-item attachment, `raw_target_object_id` retains that render object for auditing,
while the target is resolved through `parent_render_object_id`. Model targets must never point
at an attachment row.

## Observation conditions

- Two-player RGB video and active-player masks.
- `obs_voxel_mt [T+1,A,49,49,49,2]` and `obs_voxel_center [T+1,A,3]`.
- Player position, velocity, yaw, pitch, camera position/direction, and frame duration.
- FOV, normalized intrinsics, and local/global world-to-camera extrinsics.
- Fixed nine-slot inventory, selected slot, and wielded item ID.
- Planned and teacher-selected targets, validity masks, task component, and progress.
- Reward, termination, and truncation results for each outgoing action.
- Every zombie and skeleton occupies a player-shaped agent slot, with the same synchronized
  action, state, RGB, mask, camera, and 49-cubed voxel contract. `agent_kind` selects its own
  mesh, texture, and animation table. Skeletons carry swords; zombie sword/axe loadouts vary
  reproducibly by episode. New episodes do not create engine-controlled resident mobs.
- `behavior_routes` is episode-level provenance rather than a frame tensor. Its `family` routes
  learned policy parameters by capability (`language_builder`, `villager`, or `combat`), while
  `profile` distinguishes behavior within a family. Zombies and skeleton swordsmen share the
  combat family; peaceful villagers use the villager family; guards use a combat profile.

## Entity supervision

Entity labels are observation-aligned auxiliary targets and are not model inputs. `E` is the
sorted union of entity IDs observed during an episode.

- `entity_id/entity_kind/entity_raw_kind/entity_team/entity_name/entity_label [E]` identify
  players, player-shaped NPCs, native mobs, wield-view attachments, dropped items, and projectiles.
- `entity_mesh/entity_textures_json [E]` preserve the rendered visual asset identity.
- `players/agentN/` contains `front.png`, `back.png`, `left.png`, and `right.png`: canonical
  standing views assembled from the actual skin used by player-shaped slot `N`. Each is a
  transparent `256x128` RGBA image. `appearance.json` retains its source expression and pixel
  hash, while `players/index.json` indexes every slot. These are portable appearance inputs and
  do not require a VoxeLibre installation. Weapon textures are deliberately excluded; equipped
  items remain represented by `held_item`/`entity_weapon_name` and the synchronized RGB target.

The bundled VoxeLibre player editor exposes 3 base tones, 7 eyes, 8 mouth choices,
12 hair choices, 8 headwear choices, 5 bottoms, 10 tops, 4 footwear choices, two arm
meshes, and four capes plus no cape. Hair, top, and bottom each use a 15-color palette.
This yields 100,396,800,000 menu-selectable combinations when color, arm, and cape choices
are counted. The unmodified automated collector currently samples only its two default
templates; appearance diversification must therefore be selected explicitly in the collection
plan rather than inferred from the theoretical editor space. New episodes sample the 18-entry
`human-default-v1-*` catalog: the nine Mojang default
characters, each with its wide and slim model variant. Archived `human-v1-*` procedural IDs
remain replayable but are no longer sampled for new data.
- `entity_valid/entity_alive [T+1,E]`, `entity_health/entity_health_max [T+1,E]`, and
  `entity_pos/entity_vel [T+1,E,3]` preserve presence, life state, HP, and ENU motion.
- `entity_state_time_us [T+1]` preserves the server snapshot clock for alignment audits.
- `entity_collisionbox [T+1,E,6]`, `entity_visual_size [T+1,E,2]`, and
  `entity_render_visible [T+1,E]` store render geometry/visibility, while
  `entity_weapon_name [T+1,E]` stores the actual equipped/configured weapon.
- `instance_mask [T+1,A,H,W]` is a lossless `uint16` instance-ID image rendered from the
  same scene state and camera as RGB. Background, terrain, HUD, lighting, and particles are
  zero; visible entity pixels contain the engine active-object ID.
- `entity_render_object_id [T+1,E]` maps those non-zero pixels back to entity rows;
  `entity_parent_render_object_id` links weapon/appearance attachments to their actor.
- ID `65535` is reserved for the observing agent's first-person hand and wielded item. Its item
  identity is `wielded_item_id [T,A]`; it has no global entity row because its meaning is camera-local.
- `player_health/player_alive/player_health_valid [T+1,A]` provide direct player-slot health
  targets without requiring an entity-ID lookup.
- `health_supervision_valid [T+1,A]` excludes dead observer frames from health loss.

The mask is a training target and is not added to the model input. It is stored in `data.npz`
because lossy video codecs alter integer IDs at object boundaries.

All spatial arrays use ENU axis order. The voxel origin index is `[24,24,24]`.
Collection fails instead of saving when every voxel is `CONTENT_IGNORE`.

## Text and quality conditions

`manifest.json` and `training_metadata.json` retain the shared task, per-agent
roles, cooperation mode, component texts, episode seed, success, and task
origin. Policy training should require both `validation.usable` and
`policy_train_mask`; failed episodes may still be retained for separately
labelled failure modelling.

## Fresh environments and early termination

Every episode copies a clean environment template, starts a new Minetest server and clients,
then removes the template and live runtime after collection. By default, mutable world state and
the high-frequency `miworld_state.json`/`npc_state.json` files live under local
`/tmp/miworld-minetest-runs`; `MIWORLD_LOCAL_RUN_ROOT` can select another node-local scratch
filesystem. `--keep-runtime` retains the run under the episode output for debugging. Worlds and
runtime processes are never reused between episodes. Full-resolution instance masks are streamed
to a temporary contiguous file and memory-mapped into the final compressed `data.npz`, preserving
the public key, shape, `uint16` dtype, and lossless IDs without a second multi-GB RAM copy. The
manifest records `fresh_environment: true` and
`runtime_reused: false` so this invariant can be audited downstream.

Automated rollouts can stop before the configured step limit when both agents have
no ready target, interactions repeatedly fail to change the world, or task progress
does not change for a conservative interval. `summary.json`, `manifest.json`, and
the batch ledger record `early_terminated` and `early_termination_reason`.
`environment_prepare_seconds`, `rollout_seconds`, `postprocess_seconds`, and
`wall_seconds` separate startup, trajectory, encoding, and total collection cost.
