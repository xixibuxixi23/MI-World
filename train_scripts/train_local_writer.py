"""Train Local World Writer (grounded bilateral-floor, exact-angle, zero-jitter & step-up physics).

Supports both training from scratch (default when ``--source-checkpoint`` is omitted)
and optional weights-only warm-starting from a prior Local World Writer checkpoint:

1. Bilateral floor contact loss (replaces v5.3's one-sided anti-sink loss):
   - Preserves v5.3's downward anti-sink hinge ReLU(floor_top - pred_z) on all `has_floor`
     frames so underground sinking stays near 0%.
   - Adds symmetric upward anti-float hinge ReLU(pred_z - (floor_top + 0.01)) strictly
     masked to `grounded = has_floor & (|gt_z - floor_top| <= 0.05)`, eliminating v5.3's
     +14.5..+16.9 cm grounded floating (76.4% of val_id grounded frames!) with ZERO pull
     on jumping, midair, falling, or half-slab frames.
   - Symmetrizes block-0 Z-jitter self-recovery from [-0.15, +0.08] to [-0.15, +0.15].
2. Exact-prior per-axis angle residual zeroing (all resident types):
   - Verified on catalog_v5 val_id: 100.0% of pitch frames (roles 0..3) and 83..100% of
     yaw frames obey recorded_body_angle_trajectory to < 0.05 deg, whereas v5.3's
     5.0-deg angle residual drifts 1.4..2.0 deg on 128f val_id and -11..-16 deg on
     23-block solaris_v3 because (1 - cos(0.5 deg)) = 3.8e-5 gives near-zero restoring grad.
   - Applies direct SmoothL1 + L1 loss on `state_residual[..., 3:5].tanh()` strictly masked
     per-axis to frames where GT-anchored body_angle_prior matches GT within 0.1 deg,
     preserving full residual freedom on rare clipped/scripted turns while collapsing
     open-loop pitch/yaw drift to ~0.00 deg across humans and NPCs alike.
3. Per-step stationary velocity-residual locking (combat-knockback & Z-recovery safe):
   - Verified on catalog_v5 val_id: 71.1% of frames are truly stationary yet v5.3 emits
     0.015 blocks/frame velocity residual jitter, whereas 14.8% of zero-action combat frames
     have knockback gt_disp > 0.05m (up to 0.425m).
   - Strictly masks stationary velocity-residual loss to
     `truly_still = valid & prev_valid & (applied_act[..., :5].abs().max(-1) < 0.05) & (gt_step_disp <= 0.005)`,
     guaranteeing 0% interference with combat knockback/collisions; Z-axis locking is
     further gated on `z_aligned = (|init_z - gt_init_z| <= 0.03)` so Z-jitter recovery
     remains 100% uninhibited.
4. Ledge / step-up vertical supervision:
   - Verified on catalog_v5 val_id: step-up/vertical-change frames have 3.5x larger |dz|
     (0.58m vs 0.17m). Adds targeted SmoothL1 Z position + Z velocity weight on frames
     with vertical elevation change (|gt_z - gt_init_z| > 0.30 or |gt_dz| > 0.05).
5. Anti-forgetting & live regression telemetry:
   - Preserves L2-SP anchor_decay=0.03 toward parent v5.3 8k on all trunk & event-decoder
     weights (excluding the 6-dim `state_residual_head` so its learned pitch/float bias
     can cleanly converge to zero).
   - Adds live `val_reanchor_128f` float/angle/still telemetry + `val_combat_64f` gate at
     step 0 and every save_every steps.
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict, defaultdict
from contextlib import nullcontext
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import socket
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from miworld.data.transition_dataset import VOXEL_COUNT, collate_transition
from miworld.models.local_writer.model import (
    build_local_writer_from_config,
    recorded_body_angle_trajectory,
)
from miworld.training.local_rollout import (
    detach_carry, next_carry, rollout_batch, supervised_velocity_loss, to_device,
)
from miworld.training.unified_transition import (
    unified_transition_loss,
    _mean as _ut_mean,
    _neighbor_smoothed_time_ce,
    _tolerant_edit_counts,
)
from miworld.models.local_writer.decode import ATTACK, PLACE, REMOVE, VOXELS as _UT_VOXELS
from miworld.utils.item_vocab import AIR_CLASS, BLOCK_VOCAB_SIZE, LEGACY_ITEM_VOCAB_SIZE


def default_from_scratch_config(args) -> dict:
    """Build the default v1 Local World Writer config for from-scratch training."""
    return {
        "schema": "local-world-writer-v2-engine-prior-xyz",
        "model": {
            "num_block_classes": BLOCK_VOCAB_SIZE,
            "num_items": LEGACY_ITEM_VOCAB_SIZE,
            "air_class": AIR_CLASS,
            "width": 256,
            "depth": 6,
            "heads": 8,
            "timesteps": 8,
            "history_frames": 4,
            "event_context_frames": 4,
            "event_queries": 8,
            "event_decoder_layers": 2,
            "position_prior": "action",
            "velocity_mode": "conditioned_integrated",
            "velocity_residual_limit": float(args.velocity_residual_limit),
            "camera_angle_residual_limit": math.radians(float(args.camera_angle_residual_limit_deg)),
            "velocity_residual_penalty": True,
            "use_rgb": False,
            "recorded_camera_timing": True,
        },
    }

def weighted_unified_transition_loss(
    model,
    output,
    inputs,
    targets,
    event_count_positive_weight=1.0,
    event_time_smoothing=0.0,
    event_loss_weight=1.0,
    event_address_weight=1.0,
):
    """Exact unified_transition_loss with configurable multipliers on event terms (especially event_address)."""
    from miworld.training.transition_trainer import ordered_event_targets

    state = targets['state_valid'].bool() & inputs['active'][:, None].bool()
    address = targets['address'].long()
    null = output['event_address_logits'].shape[-1] - 1
    queries = output['event_time_logits'].shape[2]
    valid = targets['address_valid'].bool() & state
    if torch.any(valid & ((address < 0) | (address > null))):
        raise ValueError('unified target address is out of range')
    positive = valid & (address != null)
    actual_count = positive.sum(1)
    complete = valid.all(1) & inputs['active'].bool()
    overflow = complete & (actual_count > queries)
    supervised = complete & ~overflow
    event_valid = valid & supervised[:, None]
    count, slot_address, slot_time, slot_valid, matches = ordered_event_targets(
        address, event_valid, null, queries)
    slot_address = torch.where(slot_valid, slot_address, null)
    teacher_block, teacher_damage = model.event_payloads(output, slot_address)
    zero = sum(x.float().clamp(-1e4, 1e4).sum() * 0. for x in (
        output['event_time_logits'], output['event_address_logits'],
        output['event_operation_logits'], teacher_block, teacher_damage))
    terms = dict(
        position=_ut_mean(F.smooth_l1_loss(output['pose'][..., :3], targets['pose'][..., :3],
                                           reduction='none'), state),
        angle=_ut_mean(1 - torch.cos(output['pose'][..., 3:] - targets['pose'][..., 3:]), state),
        camera_position=_ut_mean(F.smooth_l1_loss(output['camera_relative'], targets['camera_relative'],
                                                  reduction='none'), state),
        camera_direction=_ut_mean(1 - F.cosine_similarity(output['camera_direction'],
                                                          targets['camera_direction'], dim=-1), state),
    )
    held_valid = state & targets.get('held_item_valid', torch.ones_like(state)).bool()
    held_target = torch.where(held_valid, targets['held_item'], 0)
    terms['held_item'] = _ut_mean(F.cross_entropy(output['held_logits'].flatten(0, 2),
                                                  held_target.flatten(), reduction='none').reshape_as(state), held_valid)
    count_ce = F.cross_entropy(output['event_count_logits'].flatten(0, 1), count.flatten(),
                               reduction='none').reshape_as(count)
    count_weights = torch.where(count > 0, event_count_positive_weight, 1.)
    terms['event_count'] = _ut_mean(count_ce * count_weights, supervised)
    for name in ('event_time', 'event_address', 'event_operation', 'event_block', 'event_damage'):
        terms[name] = zero
    if matches:
        bi, ai, qi, ti = (torch.tensor([m[k] for m in matches], device=address.device)
                          for k in range(4))
        selected = slot_address[bi, ai, qi]
        selected_logits = output['event_address_logits'][bi, ai, qi]
        if not torch.isfinite(selected_logits.gather(-1, selected[:, None])).all():
            raise ValueError('supervised event points to unknown/self/padded target')
        terms['event_time'] = _neighbor_smoothed_time_ce(
            output['event_time_logits'][bi, ai, qi].float(), ti, event_time_smoothing)
        terms['event_address'] = F.cross_entropy(selected_logits.float(), selected)
        voxel_event = selected < _UT_VOXELS
        block_valid = targets['block_valid'][bi, ti, ai].bool() & voxel_event
        damage_valid = targets['damage_valid'][bi, ti, ai].bool() & ~voxel_event
        operation = torch.full_like(selected, ATTACK)
        operation_valid = ~voxel_event | block_valid
        operation = torch.where(voxel_event,
                                torch.where(targets['block'][bi, ti, ai] == model.cfg.air_class,
                                            REMOVE, PLACE), operation)
        if 'edit_kind' in targets:
            kind = targets['edit_kind'][bi, ti, ai]
            kind_valid = voxel_event & ((kind == 1) | (kind == 2))
            operation = torch.where(kind_valid, kind - 1, operation)
            operation_valid |= kind_valid
        if operation_valid.any():
            terms['event_operation'] = F.cross_entropy(
                output['event_operation_logits'][bi, ai, qi][operation_valid].float(),
                operation[operation_valid])
        if block_valid.any():
            terms['event_block'] = F.cross_entropy(teacher_block[bi, ai, qi][block_valid].float(),
                                                   targets['block'][bi, ti, ai][block_valid])
        if damage_valid.any():
            target_damage = targets['damage'][bi, ti, ai][damage_valid]
            if torch.any(target_damage >= 0):
                raise ValueError('attack targets must be negative observed HP deltas')
            terms['event_damage'] = F.smooth_l1_loss(teacher_damage[bi, ai, qi][damage_valid].float(),
                                                     target_damage.float())

    ev_w = float(event_loss_weight)
    addr_w = float(event_address_weight)
    loss = (
        terms['position'] + terms['angle'] + terms['camera_position']
        + terms['camera_direction'] + terms['held_item']
        + ev_w * (terms['event_count'] + terms['event_time'] + terms['event_operation']
                  + terms['event_block'] + terms['event_damage'])
        + addr_w * terms['event_address']
    )
    with torch.no_grad():
        decoded = model.decode_interactions(output)
        pred = decoded['address']
        predicted = valid & (pred != null)
        correct = positive & (pred == address)
        target_is_edit = (address >= 0) & (address < _UT_VOXELS)
        block_mask = valid & target_is_edit & targets['block_valid'].bool()
        scoreable_edit = valid & (~target_is_edit | targets['block_valid'].bool())
        pred_edit_mask = scoreable_edit & (pred >= 0) & (pred < _UT_VOXELS)
        attack_mask = valid & (address >= _UT_VOXELS) & (address < null)
        block_correct = block_mask & (pred == address) & (decoded['block_payload'] == targets['block'])
        tol1_rec, tol1_prec, blk_rec, blk_prec = _tolerant_edit_counts(
            pred, decoded['block_payload'], address, targets['block'], block_mask, pred_edit_mask)
        metrics = {name: float(value.detach()) for name, value in terms.items()}
        metrics.update(loss=float(loss.detach()), event_labels=int(positive.sum()),
                       predicted_events=int(predicted.sum()), correct_events=int(correct.sum()),
                       event_recall=float(correct.sum()/positive.sum().clamp_min(1)),
                       event_precision=float(correct.sum()/predicted.sum().clamp_min(1)),
                       block_labels=int(block_mask.sum()), correct_edits=int(block_correct.sum()),
                       correct_edits_tol1=tol1_rec, matched_pred_edits_tol1=tol1_prec,
                       correct_edits_block=blk_rec, matched_pred_edits_block=blk_prec,
                       attack_labels=int(attack_mask.sum()), correct_attacks=int((correct & attack_mask).sum()),
                       supervised_event_windows=int(supervised.sum()),
                       incomplete_event_windows=int((inputs['active'].bool() & ~complete).sum()),
                       overflow_event_windows=int(overflow.sum()),
                       position_error=float(_ut_mean((output['pose'][..., :3]-targets['pose'][..., :3]).norm(dim=-1), state)))
        if 'memory_gates' in output:
            gates = output['memory_gates'].float()
            metrics.update(memory_gate_mean=float(gates.mean()),
                           memory_gate_min=float(gates.min()),
                           memory_gate_max=float(gates.max()))
    return loss, metrics


COUNT_METRICS = {
    "event_labels", "predicted_events", "correct_events", "block_labels",
    "correct_edits", "correct_edits_tol1", "matched_pred_edits_tol1",
    "correct_edits_block", "matched_pred_edits_block",
    "attack_labels", "correct_attacks",
    "supervised_event_windows", "incomplete_event_windows", "overflow_event_windows",
    "predicted_edits", "scored_edit_frames", "original_valid_edit_targets",
    "covered_edit_targets", "out_of_initial_memory_edit_targets",
    "shared_world_writes", "same_frame_edit_conflicts",
}
NEW_PARAMETER_PREFIXES = (
    "state_residual_head.", "action_gate_logits", "action_time_embedding",
    "current_time_embedding", "state_role_embedding.", "action_item_valid_embedding.",
    "velocity_encoder.",
)


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def parse_kv_floats(spec: str, key_type=str):
    out = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split(":", 1)
        out[key_type(k.strip())] = float(v.strip())
    return out


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def atomic_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def rate_metrics(values):
    values = dict(values)
    precision = values.get("correct_events", 0.) / max(1., values.get("predicted_events", 0.))
    recall = values.get("correct_events", 0.) / max(1., values.get("event_labels", 0.))
    values.update(
        event_precision=precision,
        event_recall=recall,
        event_f1=2 * precision * recall / max(1e-12, precision + recall),
        edit_recall=values.get("correct_edits", 0.) / max(1., values.get("block_labels", 0.)),
        attack_recall=values.get("correct_attacks", 0.) / max(1., values.get("attack_labels", 0.)),
    )
    pred_edits = max(1., values.get("predicted_edits", 0.))
    gt_edits = max(1., values.get("block_labels", 0.))
    edit_precision = values.get("correct_edits", 0.) / pred_edits
    edit_recall = values["edit_recall"]
    edit_prec_tol1 = values.get("matched_pred_edits_tol1", 0.) / pred_edits
    edit_rec_tol1 = values.get("correct_edits_tol1", 0.) / gt_edits
    edit_prec_blk = values.get("matched_pred_edits_block", 0.) / pred_edits
    edit_rec_blk = values.get("correct_edits_block", 0.) / gt_edits
    values.update(
        edit_precision=edit_precision,
        edit_f1=2 * edit_precision * edit_recall / max(1e-12, edit_precision + edit_recall),
        edit_precision_tol1=edit_prec_tol1,
        edit_recall_tol1=edit_rec_tol1,
        edit_f1_tol1=2 * edit_prec_tol1 * edit_rec_tol1 / max(1e-12, edit_prec_tol1 + edit_rec_tol1),
        edit_precision_block=edit_prec_blk,
        edit_recall_block=edit_rec_blk,
        edit_f1_block=2 * edit_prec_blk * edit_rec_blk / max(1e-12, edit_prec_blk + edit_rec_blk),
        edit_memory_coverage=values.get("covered_edit_targets", 0.) / max(
            1., values.get("original_valid_edit_targets", 0.)
        ),
    )
    return values


class MultiBucketCachedRollouts:
    """Multi-bucket revision-4 rollout store with category-balanced sampling."""

    def __init__(
        self,
        catalog,
        split,
        *,
        timesteps=8,
        bucket_probs=None,
        category_mix=None,
        edit_boost=1.5,
        attack_boost=1.2,
        clean_block_labels=None,
    ):
        self.timesteps = int(timesteps)
        self.split = split
        self.entries = catalog["entries"]
        self.episodes = catalog["episodes"]
        self.discovery = catalog.get("discovery", {})
        self.signature = catalog["signature"]
        if not self.entries:
            raise ValueError(f"empty {split} catalog")
        self._cache = OrderedDict()
        self._fixed_world_coverage = {}
        self._clean_by_cache = {}
        self.clean_block_labels_matched = 0
        if clean_block_labels:
            by_ep = defaultdict(dict)
            for key, cls_id in clean_block_labels.items():
                ep_key, st_f, k_idx, slot_idx = key
                by_ep[str(ep_key)][(int(st_f), int(k_idx), int(slot_idx))] = int(cls_id)
            for entry in self.entries:
                ep_str = str(entry.get("episode", ""))
                ep_overrides = by_ep.get(ep_str) or by_ep.get(Path(ep_str).name)
                if ep_overrides:
                    self._clean_by_cache[entry["cache"]] = ep_overrides
                    self.clean_block_labels_matched += len(ep_overrides)
                    entry["has_edit"] = True

        self.by_blocks = defaultdict(list)
        for idx, entry in enumerate(self.entries):
            b = int(entry.get("blocks", len(entry["indices"])))
            entry["blocks"] = b
            if "fixed_world_coverage" in entry:
                self._fixed_world_coverage[idx] = bool(entry["fixed_world_coverage"])
            self.by_blocks[b].append(idx)

        self.available_blocks = sorted(self.by_blocks.keys())
        self.bucket_probs = {}
        raw_bp = bucket_probs or {b: len(self.by_blocks[b]) for b in self.available_blocks}
        total_bp = sum(raw_bp.get(b, 0.0) for b in self.available_blocks)
        if total_bp <= 0:
            raise ValueError(f"bucket_probs has no mass on available blocks {self.available_blocks}")
        for b in self.available_blocks:
            self.bucket_probs[b] = raw_bp.get(b, 0.0) / total_bp

        cat_mix = category_mix or {"core": 0.35, "auxiliary": 0.15, "movement": 0.20, "combat": 0.30}
        self.bucket_weights = {}
        self.bucket_summary = {}
        self.ge_pool = {}
        for b in self.available_blocks:
            idxs = [i for bb in self.available_blocks if bb >= b for i in self.by_blocks[bb]]
            self.ge_pool[b] = idxs
            cat_counts = Counter(self.entries[i].get("category", "unknown") for i in idxs)
            present_cats = set(cat_counts.keys())
            cat_mass = {c: cat_mix.get(c, 0.1) for c in present_cats}
            mass_sum = sum(cat_mass.values()) or 1.0
            weights = []
            for i in idxs:
                e = self.entries[i]
                cat = e.get("category", "unknown")
                w = (cat_mass[cat] / mass_sum) / max(1, cat_counts[cat])
                if e.get("has_edit"):
                    w *= edit_boost
                if e.get("has_attack"):
                    w *= attack_boost
                weights.append(w)
            self.bucket_weights[b] = weights
            self.bucket_summary[str(b)] = {
                "count": len(self.by_blocks[b]),
                "ge_pool_count": len(idxs),
                "bucket_prob": round(self.bucket_probs[b], 4),
                "by_category": dict(sorted(cat_counts.items())),
            }

    def _read(self, path):
        if not Path(path).is_file():
            raise FileNotFoundError(f"cache missing: {path}")
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("transition_cache_revision") != 4 or data.get("timesteps", 8) != self.timesteps:
            raise ValueError(f"cache revision/horizon mismatch: {path}")
        return data

    def _samples(self, cache):
        if cache not in self._cache:
            samples = self._read(cache)["samples"]
            overrides = self._clean_by_cache.get(cache)
            if overrides:
                for sample in samples:
                    st_f = int(sample["metadata"]["start"])
                    targets = sample["targets"]
                    addr = targets["address"]
                    aval = targets["address_valid"].bool()
                    bval = targets["block_valid"].bool()
                    patched = False
                    for (ost, ok, oslot), cls_id in overrides.items():
                        if ost != st_f:
                            continue
                        if (
                            0 <= ok < bval.shape[0]
                            and 0 <= oslot < bval.shape[1]
                            and bool(aval[ok, oslot])
                            and 0 <= int(addr[ok, oslot]) < VOXEL_COUNT
                            and not bool(bval[ok, oslot])
                        ):
                            if not patched:
                                targets["block"] = targets["block"].clone()
                                targets["block_valid"] = targets["block_valid"].clone()
                                patched = True
                            targets["block"][ok, oslot] = cls_id
                            targets["block_valid"][ok, oslot] = True
            self._cache[cache] = samples
            while len(self._cache) > 8:
                self._cache.popitem(last=False)
        self._cache.move_to_end(cache)
        return self._cache[cache]

    def _entry_has_fixed_world_coverage(self, index):
        if index in self._fixed_world_coverage:
            return self._fixed_world_coverage[index]
        entry = self.entries[index]
        samples = self._samples(entry["cache"])
        selected = [samples[i] for i in entry["indices"]]
        initial = selected[0]["inputs"]
        known = initial.get("voxel_known")
        if known is None:
            valid = True
        else:
            known_by_actor = known.bool().reshape(known.shape[0], -1).all(-1)
            active_any = torch.stack(
                [sample["inputs"]["active"].bool() for sample in selected]
            ).any(0)
            valid = bool((~active_any | known_by_actor).all())
        self._fixed_world_coverage[index] = valid
        return valid

    def _slice_has_fixed_world_coverage(self, index, offset, blocks):
        if offset == 0:
            return self._entry_has_fixed_world_coverage(index)
        entry = self.entries[index]
        samples = self._samples(entry["cache"])
        selected = [samples[i] for i in entry["indices"][offset:offset + blocks]]
        initial = selected[0]["inputs"]
        known = initial.get("voxel_known")
        if known is None:
            return True
        known_by_actor = known.bool().reshape(known.shape[0], -1).all(-1)
        active_any = torch.stack([s["inputs"]["active"].bool() for s in selected]).any(0)
        return bool((~active_any | known_by_actor).all())

    def batch(self, indices, *, block_offset=0, blocks=None, offsets=None):
        if not indices:
            raise ValueError("empty indices")
        if blocks is None:
            blocks = int(self.entries[indices[0]]["blocks"])
        sequences = []
        for pos_i, index in enumerate(indices):
            entry = self.entries[index]
            off = int(offsets[pos_i]) if offsets is not None else int(block_offset)
            if off < 0 or off + blocks > len(entry["indices"]):
                raise ValueError(
                    f"requested blocks={blocks} offset={off} exceeds entry len={len(entry['indices'])}"
                )
            samples = self._samples(entry["cache"])
            sequences.append([samples[i] for i in entry["indices"][off:off + blocks]])
        return [collate_transition([sequence[k] for sequence in sequences]) for k in range(blocks)]

    def choose_step_blocks(self, step, seed):
        rng = random.Random(seed + 1000003 * step + 17)
        ks = self.available_blocks
        ps = [self.bucket_probs[b] for b in ks]
        return int(rng.choices(ks, weights=ps, k=1)[0])

    def training_batch(self, step, rank, micro, batch_size, seed, blocks):
        rng = random.Random(seed + 1000003 * step + 104729 * rank + 7919 * micro)
        pool = self.ge_pool[blocks]
        weights = self.bucket_weights[blocks]
        indices, offsets = [], []
        attempts = 0
        max_attempts = max(1000, batch_size * 100)
        while len(indices) < batch_size:
            index = rng.choices(pool, weights=weights, k=1)[0]
            attempts += 1
            n_avail = len(self.entries[index]["indices"])
            off = rng.randint(0, n_avail - blocks) if n_avail > blocks else 0
            if self._slice_has_fixed_world_coverage(index, off, blocks):
                indices.append(index)
                offsets.append(off)
            if attempts >= max_attempts and len(indices) < batch_size:
                raise ValueError(f"unable to sample full-known sequence for blocks={blocks}")
        return self.batch(indices, blocks=blocks, offsets=offsets), indices

    def validation_indices(self, batches, batch_size, *, blocks=16, category=None):
        pool = self.by_blocks.get(blocks, [])
        if category is not None:
            pool = [i for i in pool if self.entries[i].get("category") == category]
        target = min(len(pool), batches * batch_size)
        if not target:
            return []
        offsets = np.linspace(0, len(pool) - 1, target, dtype=np.int64)
        chosen, used = [], set()
        for off in offsets:
            base = int(off)
            for delta in range(len(pool)):
                for cand_pos in ((base + delta,) if delta == 0 else (base + delta, base - delta)):
                    if 0 <= cand_pos < len(pool):
                        idx = pool[cand_pos]
                        if idx not in used and self._entry_has_fixed_world_coverage(idx):
                            chosen.append(idx)
                            used.add(idx)
                            break
                else:
                    continue
                break
        return chosen


def masked_mean(value, valid):
    while valid.ndim < value.ndim:
        valid = valid.unsqueeze(-1)
    valid = valid.expand_as(value)
    return value.masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1)


def endpoint_loss(output, inputs, targets, stationary_threshold):
    valid = targets["state_valid"].bool() & inputs["active"][:, None].bool()
    endpoint = masked_mean(
        F.smooth_l1_loss(output["pose"][:, -1, :, :3], targets["pose"][:, -1, :, :3], reduction="none"),
        valid[:, -1],
    )
    observed_start = inputs.get("_recorded_initial_pose", inputs["initial_pose"])
    stationary = (targets["pose"][:, -1, :, :3] - observed_start[..., :3]).norm(dim=-1) <= stationary_threshold
    stationary = stationary & valid[:, -1]
    stationary_loss = masked_mean(
        F.smooth_l1_loss(output["pose"][:, -1, :, :3], targets["pose"][:, -1, :, :3], reduction="none"),
        stationary,
    )
    return endpoint, stationary_loss


def bilateral_floor_contact_loss(output, inputs, targets, air_class, float_deadzone=0.01):
    """Bilateral floor-grounding loss: prevents BOTH underground sinking AND upward floating.

    - Downward barrier `pen_down = ReLU(floor_top - pred_z)` runs on all `has_floor` frames
      (identical to v5.3's anti-sink protection).
    - Upward barrier `pen_up = ReLU(pred_z - (floor_top + float_deadzone))` runs strictly on
      `grounded = has_floor & (|gt_z - floor_top| <= 0.05)` so jumping, falling, midair,
      and half-slab frames receive ZERO downward pull.
    """
    pred_z = output["pose"][..., 2]                   # [B, T, A]
    gt_pos = targets["pose"][..., :3]                 # [B, T, A, 3]
    valid = targets["state_valid"].bool() & inputs["active"][:, None].bool()
    origin = inputs["_fixed_world_xyz"][:, :, 0, :]   # [B, A, 3]
    voxels = inputs["voxels"]                         # [B, A, 13, 13, 13]
    bsz, steps, actors = pred_z.shape

    loc_x = torch.round(gt_pos[..., 0] - origin[:, None, :, 0]).long()
    loc_y = torch.round(gt_pos[..., 1] - origin[:, None, :, 1]).long()
    in_xy = (loc_x >= 0) & (loc_x < 13) & (loc_y >= 0) & (loc_y < 13) & valid
    sx = loc_x.clamp(0, 12)
    sy = loc_y.clamp(0, 12)

    b_idx = torch.arange(bsz, device=pred_z.device)[:, None, None].expand(bsz, steps, actors)
    a_idx = torch.arange(actors, device=pred_z.device)[None, None, :].expand(bsz, steps, actors)
    col_vox = voxels[b_idx, a_idx, sx, sy, :]
    z_offsets = torch.arange(13, device=pred_z.device, dtype=pred_z.dtype)
    col_top_z = origin[:, None, :, 2:3].to(pred_z.dtype) + z_offsets[None, None, None, :] + 0.5
    gt_z = gt_pos[..., 2:3].to(pred_z.dtype)

    is_support = (col_vox != air_class) & (col_top_z <= gt_z + 0.03) & (col_top_z >= gt_z - 0.30)
    has_floor = is_support.any(dim=-1) & in_xy
    floor_top = col_top_z.masked_fill(~is_support, -1e4).max(dim=-1).values

    # Downward anti-sink penalty (exact v5.3 formulation)
    pen_down = F.relu(floor_top - pred_z)
    sink_loss = masked_mean(pen_down.square() + 0.25 * pen_down, has_floor)

    # Upward anti-float penalty strictly on grounded frames (GT feet on floor_top within +-5cm)
    grounded = has_floor & ((gt_pos[..., 2].to(pred_z.dtype) - floor_top).abs() <= 0.05)
    pen_up = F.relu(pred_z - (floor_top + float(float_deadzone)))
    float_loss = masked_mean(pen_up.square() + 0.25 * pen_up, grounded)

    metrics = {
        "solid_floor_loss": float(sink_loss.detach()),
        "solid_pen_rate": float(masked_mean((pen_down > 0.05).float(), has_floor).detach()),
        "solid_pen_mean": float(masked_mean(pen_down, has_floor).detach()),
        "floor_float_loss": float(float_loss.detach()),
        "floor_float_rate": float(masked_mean((pen_up > 0.05).float(), grounded).detach()),
        "floor_float_mean": float(masked_mean(pen_up, grounded).detach()),
    }
    return sink_loss, float_loss, metrics


def exact_angle_zero_loss(output, recorded_inputs, targets, tol_deg=0.1):
    """Drive angle residual to 0.000 deg per-axis whenever GT obeys recorded_body_angle_trajectory.

    Uses GT-anchored `recorded_body_angle_trajectory(recorded_inputs)` (under no_grad) to
    detect frames/axes where the deterministic mouse-angle prior is exact (< tol_deg),
    covering 100% of pitch frames and 83..100% of yaw frames across all resident types while
    leaving genuine clipped/scripted yaw exceptions completely unconstrained.
    """
    active = recorded_inputs["active"].bool()
    valid = targets["state_valid"].bool() & active[:, None]
    with torch.no_grad():
        ang_in = dict(recorded_inputs)
        ang_in["initial_pose"] = recorded_inputs["initial_pose"].masked_fill(~active[..., None], 0.)
        ang_in["event_context_actions"] = recorded_inputs["event_context_actions"].masked_fill(
            ~(recorded_inputs["event_context_valid"].bool() & active[:, None])[..., None], 0.
        )
        ang_in["actions"] = recorded_inputs["actions"].masked_fill(~active[:, None, :, None], 0.)
        gt_prior = recorded_body_angle_trajectory(ang_in)
        diff = gt_prior - targets["pose"][..., 3:5]
        prior_err_rad = torch.atan2(diff.sin(), diff.cos()).abs()
        exact_mask = valid[..., None] & (prior_err_rad < math.radians(float(tol_deg)))  # [B, T, A, 2]

    ang_res_norm = output["state_residual"][..., 3:5].tanh()  # [-1, 1], unit = angle_limit_deg
    elem = F.smooth_l1_loss(ang_res_norm, torch.zeros_like(ang_res_norm), beta=0.02, reduction="none") + 0.25 * ang_res_norm.abs()
    loss = masked_mean(elem, exact_mask)
    with torch.no_grad():
        exact_frac = float(masked_mean(exact_mask.float(), valid[..., None]).item())
        res_abs_norm = float(masked_mean(ang_res_norm.abs(), exact_mask).item())
    return loss, {
        "exact_angle_zero_loss": float(loss.detach()),
        "exact_angle_mask_frac": exact_frac,
        "exact_angle_res_norm_abs": res_abs_norm,
    }


def stationary_velocity_loss(output, inputs, recorded_inputs, targets):
    """Per-step velocity-residual locking on truly stationary frames.

    Excludes 100% of combat knockback / collision / falling frames by requiring
    GT per-step displacement <= 0.005m in addition to zero movement/jump controls.
    Further gates Z-axis locking on `z_aligned` (|cur_init_z - gt_init_z| <= 0.03m) so
    block-0 Z-jitter self-recovery is never penalized.
    """
    active = inputs["active"].bool()
    valid = targets["state_valid"].bool() & active[:, None]
    prev_valid = torch.cat((active[:, None], targets["state_valid"][:, :-1].bool()), dim=1)
    rec_init = recorded_inputs["initial_pose"]
    prev_gt = torch.cat((rec_init[:, None, :, :3], targets["pose"][:, :-1, :, :3]), dim=1)
    gt_step_disp = (targets["pose"][..., :3] - prev_gt).norm(dim=-1)

    applied_act = torch.cat((inputs["event_context_actions"][:, -1:], inputs["actions"][:, :-1]), dim=1)
    move_zero = applied_act[..., :5].abs().max(dim=-1).values < 0.05
    truly_still = valid & prev_valid & move_zero & (gt_step_disp <= 0.005)

    # Gate Z locking only when initial Z is already aligned with GT (protects Z-jitter recovery)
    z_aligned = (inputs["initial_pose"][..., 2].detach() - rec_init[..., 2]).abs() <= 0.03
    truly_still_z = truly_still & z_aligned[:, None, :]

    vr = output["velocity_residual"]
    zero_xy = torch.zeros_like(vr[..., :2])
    zero_z = torch.zeros_like(vr[..., 2:3])
    xy_elem = F.smooth_l1_loss(vr[..., :2], zero_xy, beta=0.01, reduction="none") + 0.5 * vr[..., :2].abs()
    z_elem = F.smooth_l1_loss(vr[..., 2:3], zero_z, beta=0.01, reduction="none") + 0.5 * vr[..., 2:3].abs()
    loss_xy = masked_mean(xy_elem, truly_still)
    loss_z = masked_mean(z_elem, truly_still_z)
    loss = loss_xy + loss_z
    with torch.no_grad():
        still_vel_norm = float(masked_mean(output["velocity"].norm(dim=-1), truly_still).item())
        still_res_norm = float(masked_mean(vr.norm(dim=-1), truly_still).item())
        still_frac = float(masked_mean(truly_still.float(), valid).item())
    return loss, {
        "stationary_vel_loss": float(loss.detach()),
        "still_vel_norm": still_vel_norm,
        "still_res_norm": still_res_norm,
        "still_frame_frac": still_frac,
    }


def stepup_vertical_loss(output, inputs, recorded_inputs, targets):
    """Targeted vertical position + velocity supervision on ledge step-up / climb / drop frames."""
    active = inputs["active"].bool()
    valid = targets["state_valid"].bool() & active[:, None]
    prev_valid = torch.cat((active[:, None], targets["state_valid"][:, :-1].bool()), dim=1)
    rec_init_z = recorded_inputs["initial_pose"][..., 2]
    gt_z = targets["pose"][..., 2]
    prev_gt_z = torch.cat((rec_init_z[:, None, :], gt_z[:, :-1, :]), dim=1)
    gt_dz = gt_z - prev_gt_z

    stepup = valid & (((gt_z - rec_init_z[:, None, :]).abs() > 0.30) | (gt_dz.abs() > 0.05))
    pos_z_loss = masked_mean(
        F.smooth_l1_loss(output["pose"][..., 2], gt_z, beta=0.10, reduction="none"),
        stepup,
    )
    vel_z_loss = masked_mean(
        F.smooth_l1_loss(output["velocity"][..., 2], gt_dz, beta=0.05, reduction="none"),
        stepup & prev_valid,
    )
    loss = pos_z_loss + 0.5 * vel_z_loss
    with torch.no_grad():
        stepup_z_mae = float(masked_mean((output["pose"][..., 2] - gt_z).abs(), stepup).item())
        stepup_frac = float(masked_mean(stepup.float(), valid).item())
    return loss, {
        "stepup_z_loss": float(loss.detach()),
        "stepup_z_mae": stepup_z_mae,
        "stepup_frame_frac": stepup_frac,
    }


def shift_voxel_crop_z(inputs, targets, shift_z, air_class):
    """Shift each (b, a) 13^3 voxel crop along Z by integer shift_z[b, a] while preserving exact world coords."""
    bsz, actors = inputs["active"].shape
    if not (shift_z != 0).any():
        return inputs, targets

    vox = inputs["voxels"].clone()
    known = inputs["voxel_known"].clone()
    xyz = inputs["_fixed_world_xyz"].clone()
    new_addr = targets["address"].clone()
    new_addr_valid = targets["address_valid"].clone()
    new_covered = targets["_fixed_edit_covered"].clone()
    new_uncovered = targets["_fixed_edit_uncovered"].clone()

    for b in range(bsz):
        for a in range(actors):
            sz = int(shift_z[b, a])
            if sz == 0:
                continue
            k = abs(sz)
            if k >= 13:
                continue
            src_v = inputs["voxels"][b, a]
            src_k = inputs["voxel_known"][b, a]
            if sz < 0:
                vox[b, a, :, :, k:] = src_v[:, :, :-k]
                vox[b, a, :, :, :k] = src_v[:, :, :1].expand(-1, -1, k)
                known[b, a, :, :, k:] = src_k[:, :, :-k]
                known[b, a, :, :, :k] = src_k[:, :, :1].expand(-1, -1, k)
            else:
                vox[b, a, :, :, :-k] = src_v[:, :, k:]
                vox[b, a, :, :, -k:] = air_class
                known[b, a, :, :, :-k] = src_k[:, :, k:]
                known[b, a, :, :, -k:] = src_k[:, :, -1:].expand(-1, -1, k)
            xyz[b, a, :, 2] = inputs["_fixed_world_xyz"][b, a, :, 2] + float(sz)

            addr_ba = targets["address"][b, :, a]
            is_edit = (addr_ba >= 0) & (addr_ba < VOXEL_COUNT)
            if is_edit.any():
                ix = addr_ba // 169
                iy = (addr_ba % 169) // 13
                iz = addr_ba % 13
                niz = iz - sz
                in_b = (niz >= 0) & (niz < 13)
                remapped = (ix * 13 + iy) * 13 + niz.clamp(0, 12)
                new_addr[b, :, a] = torch.where(is_edit, torch.where(in_b, remapped, -1), addr_ba)
                valid_ba = targets["address_valid"][b, :, a].bool()
                new_addr_valid[b, :, a] = valid_ba & (~is_edit | in_b)
                orig_edit = targets["_original_edit_valid"][b, :, a].bool()
                new_covered[b, :, a] = orig_edit & new_addr_valid[b, :, a].bool() & in_b
                new_uncovered[b, :, a] = orig_edit & (~new_covered[b, :, a].bool())

    shifted_inputs = dict(inputs)
    shifted_inputs["voxels"] = vox
    shifted_inputs["voxel_known"] = known
    shifted_inputs["_fixed_world_xyz"] = xyz
    shifted_inputs["voxel_relative_xyz"] = xyz - inputs["initial_pose"][:, :, None, :3]

    shifted_targets = dict(targets)
    shifted_targets["address"] = new_addr
    shifted_targets["address_valid"] = new_addr_valid
    shifted_targets["_fixed_edit_covered"] = new_covered
    shifted_targets["_fixed_edit_uncovered"] = new_uncovered
    return shifted_inputs, shifted_targets


def unshift_decoded_addresses(decoded, shift_z):
    """Map decoded voxel addresses from shifted crop back into the unshifted fixed-world crop."""
    if not (shift_z != 0).any():
        return decoded
    addr = decoded["address"].clone()
    bsz, _, actors = addr.shape
    for b in range(bsz):
        for a in range(actors):
            sz = int(shift_z[b, a])
            if sz == 0:
                continue
            ab = addr[b, :, a]
            is_e = (ab >= 0) & (ab < VOXEL_COUNT)
            if is_e.any():
                ix = ab // 169
                iy = (ab % 169) // 13
                iz = (ab % 13) + sz
                in_b = (iz >= 0) & (iz < 13)
                remapped = (ix * 13 + iy) * 13 + iz.clamp(0, 12)
                addr[b, :, a] = torch.where(is_e, torch.where(in_b, remapped, -1), ab)
    out = dict(decoded)
    out["address"] = addr
    return out


def residual_penalty(model, output, active):
    valid = active[:, None].expand_as(output["pose"][..., 0]).bool()
    angle = masked_mean(output["state_residual"][..., 3:5].tanh().square(), valid)
    eye = output["camera_eye_height_residual"] / max(model.cfg.camera_eye_height_residual_limit, 1e-8)
    penalty = angle + masked_mean(eye.square(), valid)
    if model.cfg.velocity_residual_penalty:
        scale = max(model.cfg.velocity_residual_limit, 1e-8)
        penalty = penalty + masked_mean((output["velocity_residual"] / scale).square(), valid)
    return penalty


def endpoint_metrics(output, inputs, targets):
    valid = targets["state_valid"][:, -1].bool() & inputs["active"].bool()
    error = output["pose"][:, -1] - targets["pose"][:, -1]
    angles = torch.atan2(error[..., 3:5].sin(), error[..., 3:5].cos()).abs() * (180. / torch.pi)
    ray = F.cosine_similarity(
        output["camera_direction"][:, -1].double(),
        targets["camera_direction"][:, -1].double(),
        dim=-1,
    ).clamp(-1, 1).acos() * (180. / torch.pi)
    return {
        "position": float(masked_mean(error[..., :3].norm(dim=-1), valid)),
        "yaw": float(masked_mean(angles[..., 0], valid)),
        "pitch": float(masked_mean(angles[..., 1], valid)),
        "ray": float(masked_mean(ray, valid)),
    }


def per_sample_endpoint_pos(output, inputs, targets):
    valid = targets["state_valid"][:, -1].bool() & inputs["active"].bool()
    err = (output["pose"][:, -1, :, :3] - targets["pose"][:, -1, :, :3]).norm(dim=-1)
    num = err.masked_fill(~valid, 0.).sum(dim=-1)
    den = valid.sum(dim=-1).clamp_min(1)
    return (num / den).detach().cpu().tolist()


def edit_metrics(inputs, targets, decoded, carry):
    valid = targets["address_valid"].bool() & targets["state_valid"].bool() & inputs["active"][:, None].bool()
    target_is_edit = (targets["address"] >= 0) & (targets["address"] < VOXEL_COUNT)
    scoreable = valid & (~target_is_edit | targets["block_valid"].bool())
    predicted = (decoded["address"] >= 0) & (decoded["address"] < VOXEL_COUNT) & scoreable
    return {
        "predicted_edits": int(predicted.sum()),
        "scored_edit_frames": int(scoreable.sum()),
        "original_valid_edit_targets": int(targets["_original_edit_valid"].sum()),
        "covered_edit_targets": int(targets["_fixed_edit_covered"].sum()),
        "out_of_initial_memory_edit_targets": int(targets["_fixed_edit_uncovered"].sum()),
        "shared_world_writes": int(carry["_fixed_shared_write_count"]),
        "same_frame_edit_conflicts": int(carry["_fixed_same_frame_conflicts"]),
    }


@torch.no_grad()
def evaluate_indices(
    model,
    dataset,
    indices,
    blocks,
    device,
    batch_size,
    positive_weight,
    velocity_weight,
    event_time_smoothing,
    per_category=False,
):
    was_training = model.training
    model.eval()
    totals, endpoints, count, block_count = {}, {}, 0, 0
    cat_pos_end = defaultdict(list)
    cat_vel_err = defaultdict(list)
    cat_edit_counts = defaultdict(lambda: Counter())

    for offset in range(0, len(indices), batch_size):
        chosen = indices[offset:offset + batch_size]
        cats = [dataset.entries[i].get("category", "unknown") for i in chosen]
        carry = None
        for block, batch in enumerate(dataset.batch(chosen, blocks=blocks)):
            values = to_device(batch, device)
            inputs, targets = rollout_batch(values["inputs"], values["targets"], carry)
            output = model(inputs)
            _, metrics = unified_transition_loss(
                model, output, inputs, targets, positive_weight, event_time_smoothing=event_time_smoothing
            )
            loss_inputs = dict(inputs, _recorded_initial_pose=values["inputs"]["initial_pose"])
            velocity, velocity_metrics = supervised_velocity_loss(output, loss_inputs, targets)
            metrics.update(velocity_metrics, velocity_objective=float(velocity.detach()) * velocity_weight)
            decoded = model.decode_interactions(output)
            carry = next_carry(output, inputs, decoded=decoded)
            metrics.update(edit_metrics(inputs, targets, decoded, carry))
            size = len(chosen)
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.) + float(value) * (1 if key in COUNT_METRICS else size)
            if block in {0, 3, 7, blocks - 1} and block < blocks:
                horizon = (block + 1) * dataset.timesteps
                for key, value in endpoint_metrics(output, inputs, targets).items():
                    name = f"{key}_error_{horizon}f"
                    endpoints[name] = endpoints.get(name, 0.) + value * size

            if per_category:
                v_valid = targets["state_valid"].bool() & inputs["active"][:, None].bool()
                rec_init = values["inputs"]["initial_pose"]
                prev_pos = torch.cat((rec_init[:, None, :, :3], targets["pose"][:, :-1, :, :3]), dim=1)
                v_valid = v_valid & torch.cat((inputs["active"][:, None].bool(), targets["state_valid"][:, :-1].bool()), dim=1)
                v_err = (output["velocity"] - (targets["pose"][..., :3] - prev_pos)).norm(dim=-1)
                for bi, cat in enumerate(cats):
                    vm = v_valid[bi]
                    if vm.any():
                        cat_vel_err[cat].append(float(v_err[bi][vm].mean()))
                addr = targets["address"].long()
                pred = decoded["address"]
                st = targets["state_valid"].bool() & inputs["active"][:, None].bool()
                val_a = targets["address_valid"].bool() & st
                t_is_e = (addr >= 0) & (addr < VOXEL_COUNT)
                b_mask = val_a & t_is_e & targets["block_valid"].bool()
                sc_e = val_a & (~t_is_e | targets["block_valid"].bool())
                p_mask = sc_e & (pred >= 0) & (pred < VOXEL_COUNT)
                strict_ok = b_mask & (pred == addr) & (decoded["block_payload"] == targets["block"])
                gt_t1 = torch.zeros_like(b_mask)
                pr_t1 = torch.zeros_like(p_mask)
                for dt in (-1, 0, 1):
                    if dt == 0:
                        eq = (pred == addr) & (decoded["block_payload"] == targets["block"])
                        gt_t1 |= b_mask & p_mask & eq
                        pr_t1 |= p_mask & b_mask & eq
                    elif dt > 0:
                        eq = (pred[:, dt:] == addr[:, :-dt]) & (decoded["block_payload"][:, dt:] == targets["block"][:, :-dt])
                        gt_t1[:, :-dt] |= b_mask[:, :-dt] & p_mask[:, dt:] & eq
                        pr_t1[:, dt:] |= p_mask[:, dt:] & b_mask[:, :-dt] & eq
                    else:
                        k = -dt
                        eq = (pred[:, :-k] == addr[:, k:]) & (decoded["block_payload"][:, :-k] == targets["block"][:, k:])
                        gt_t1[:, k:] |= b_mask[:, k:] & p_mask[:, :-k] & eq
                        pr_t1[:, :-k] |= p_mask[:, :-k] & b_mask[:, k:] & eq
                for bi, cat in enumerate(cats):
                    c = cat_edit_counts[cat]
                    c["gt"] += int(b_mask[bi].sum())
                    c["pred"] += int(p_mask[bi].sum())
                    c["strict"] += int(strict_ok[bi].sum())
                    c["tol1_r"] += int(gt_t1[bi].sum())
                    c["tol1_p"] += int(pr_t1[bi].sum())
                if block == blocks - 1:
                    end_errs = per_sample_endpoint_pos(output, inputs, targets)
                    for bi, cat in enumerate(cats):
                        cat_pos_end[cat].append(end_errs[bi])

            block_count += size
        count += len(chosen)

    if not count:
        model.train(was_training)
        return {}
    result = {key: value if key in COUNT_METRICS else value / block_count for key, value in totals.items()}
    result.update({key: value / count for key, value in endpoints.items()})
    result["validation_sequences"] = count
    result["eval_blocks"] = blocks
    result = rate_metrics(result)

    if per_category:
        by_cat = {}
        end_key = f"position_error_{blocks * dataset.timesteps}f"
        for cat in sorted(set(cat_pos_end) | set(cat_vel_err)):
            c = cat_edit_counts[cat]
            gt = max(1, c["gt"])
            pr = max(1, c["pred"])
            ep = c["strict"] / pr
            er = c["strict"] / gt
            tp = c["tol1_p"] / pr
            tr = c["tol1_r"] / gt
            by_cat[cat] = {
                "sequences": len(cat_pos_end[cat]),
                end_key: float(np.mean(cat_pos_end[cat])) if cat_pos_end[cat] else 0.0,
                "velocity_error": float(np.mean(cat_vel_err[cat])) if cat_vel_err[cat] else 0.0,
                "block_labels": int(c["gt"]),
                "predicted_edits": int(c["pred"]),
                "edit_f1": round(2 * ep * er / max(1e-12, ep + er), 4),
                "edit_f1_tol1": round(2 * tp * tr / max(1e-12, tp + tr), 4),
            }
        result["by_category"] = by_cat

    model.train(was_training)
    return result


@torch.no_grad()
def evaluate_reanchor_rollout(model, dataset, indices, blocks, device, batch_size):
    """Simulate exact closed-loop floor(pred_z + 0.5) crop re-anchoring over 128 frames.

    Tracks sinking, upward floating, yaw/pitch drift, and stationary actor position drift.
    """
    was_training = model.training
    model.eval()
    pos_errs, z_drifts, z_abs_errs = [], [], []
    sink_flags, float_flags, max_sinks, max_floats = [], [], [], []
    yaw_errs, pitch_errs, still_pos_errs = [], [], []
    air_class = model.cfg.air_class
    for offset in range(0, len(indices), batch_size):
        chosen = indices[offset:offset + batch_size]
        carry = None
        init_az = None
        gt_start_pos = None
        gt_max_disp = None
        for block, batch in enumerate(dataset.batch(chosen, blocks=blocks)):
            values = to_device(batch, device)
            inputs, targets = rollout_batch(values["inputs"], values["targets"], carry)
            if init_az is None:
                init_az = torch.round(inputs["_fixed_world_xyz"][:, :, 0, 2] + 6.0).long()
                gt_start_pos = values["inputs"]["initial_pose"][..., :3].clone()
                gt_max_disp = torch.zeros(gt_start_pos.shape[:2], device=device)
            step_disp = (targets["pose"][..., :3] - gt_start_pos[:, None, :, :]).norm(dim=-1)
            step_disp = step_disp.masked_fill(~targets["state_valid"].bool(), 0.0)
            blk_disp = step_disp.max(dim=1).values
            gt_max_disp = torch.maximum(gt_max_disp, blk_disp)

            pred_az = torch.floor(inputs["initial_pose"][..., 2] + 0.5).long()
            shift_z = (pred_az - init_az).clamp(-5, 5)
            model_inputs, _ = shift_voxel_crop_z(inputs, targets, shift_z, air_class)
            output = model(model_inputs)
            decoded = model.decode_interactions(output)
            unshifted_dec = unshift_decoded_addresses(decoded, shift_z)
            carry = next_carry(output, inputs, decoded=unshifted_dec)
            if block == blocks - 1:
                valid = targets["state_valid"][:, -1].bool() & inputs["active"].bool()
                pred_p = output["pose"][:, -1, :, :3]
                gt_p = targets["pose"][:, -1, :, :3]
                err = (pred_p - gt_p).norm(dim=-1)
                dz = pred_p[..., 2] - gt_p[..., 2]
                ang_d = output["pose"][:, -1, :, 3:5] - targets["pose"][:, -1, :, 3:5]
                ang_err = torch.atan2(ang_d.sin(), ang_d.cos()).abs() * (180.0 / math.pi)
                if valid.any():
                    pos_errs.extend(err[valid].cpu().tolist())
                    z_drifts.extend(dz[valid].cpu().tolist())
                    z_abs_errs.extend(dz.abs()[valid].cpu().tolist())
                    sink_flags.extend((dz[valid] < -0.30).float().cpu().tolist())
                    float_flags.extend((dz[valid] > 0.10).float().cpu().tolist())
                    max_sinks.append(float(dz[valid].min().item()))
                    max_floats.append(float(dz[valid].max().item()))
                    yaw_errs.extend(ang_err[..., 0][valid].cpu().tolist())
                    pitch_errs.extend(ang_err[..., 1][valid].cpu().tolist())
                    still_m = valid & (gt_max_disp <= 0.05)
                    if still_m.any():
                        still_pos_errs.extend(err[still_m].cpu().tolist())
    model.train(was_training)
    end_key = f"reanchor_pos_{blocks * dataset.timesteps}f"
    return {
        "sequences": len(indices),
        "actors_scored": len(pos_errs),
        "still_actors_scored": len(still_pos_errs),
        end_key: round(float(np.mean(pos_errs)), 4) if pos_errs else 0.0,
        "reanchor_still_pos": round(float(np.mean(still_pos_errs)), 4) if still_pos_errs else 0.0,
        "reanchor_z_drift_mean": round(float(np.mean(z_drifts)), 4) if z_drifts else 0.0,
        "reanchor_z_abs_mean": round(float(np.mean(z_abs_errs)), 4) if z_abs_errs else 0.0,
        "reanchor_sink_gt30cm_rate": round(float(np.mean(sink_flags)), 4) if sink_flags else 0.0,
        "reanchor_float_gt10cm_rate": round(float(np.mean(float_flags)), 4) if float_flags else 0.0,
        "reanchor_max_sink": round(float(min(max_sinks)), 4) if max_sinks else 0.0,
        "reanchor_max_float": round(float(max(max_floats)), 4) if max_floats else 0.0,
        "reanchor_yaw_deg": round(float(np.mean(yaw_errs)), 4) if yaw_errs else 0.0,
        "reanchor_pitch_deg": round(float(np.mean(pitch_errs)), 4) if pitch_errs else 0.0,
    }


@torch.no_grad()
def evaluate_short_core(model, dataset, device, batch_size, positive_weight, velocity_weight, event_time_smoothing):
    """Evaluate short core building validation across 2, 4, and 8 block buckets."""
    out = {}
    agg_gt, agg_pred, agg_strict, agg_t1_r, agg_t1_p = 0, 0, 0, 0, 0
    agg_vel, agg_seqs = 0.0, 0
    for b in (2, 4, 8):
        idxs = dataset.validation_indices(batches=4, batch_size=batch_size, blocks=b, category="core")
        if not idxs:
            continue
        res = evaluate_indices(
            model, dataset, idxs, b, device, batch_size,
            positive_weight, velocity_weight, event_time_smoothing, per_category=False
        )
        end_key = f"position_error_{b * dataset.timesteps}f"
        out[f"b{b}"] = {
            "sequences": res["validation_sequences"],
            end_key: round(res.get(end_key, 0.0), 4),
            "velocity_error": round(res.get("velocity_error", 0.0), 5),
            "edit_f1": round(res.get("edit_f1", 0.0), 4),
            "edit_f1_tol1": round(res.get("edit_f1_tol1", 0.0), 4),
            "edit_f1_block": round(res.get("edit_f1_block", 0.0), 4),
            "event_precision": round(res.get("event_precision", 0.0), 4),
            "event_recall": round(res.get("event_recall", 0.0), 4),
            "block_labels": int(res.get("block_labels", 0)),
            "predicted_edits": int(res.get("predicted_edits", 0)),
        }
        agg_gt += int(res.get("block_labels", 0))
        agg_pred += int(res.get("predicted_edits", 0))
        agg_strict += int(res.get("correct_edits", 0))
        agg_t1_r += int(res.get("correct_edits_tol1", 0))
        agg_t1_p += int(res.get("matched_pred_edits_tol1", 0))
        agg_vel += float(res.get("velocity_error", 0.0)) * res["validation_sequences"]
        agg_seqs += res["validation_sequences"]
    if agg_seqs:
        ep = agg_strict / max(1, agg_pred)
        er = agg_strict / max(1, agg_gt)
        tp = agg_t1_p / max(1, agg_pred)
        tr = agg_t1_r / max(1, agg_gt)
        out["overall"] = {
            "sequences": agg_seqs,
            "velocity_error": round(agg_vel / agg_seqs, 5),
            "block_labels": agg_gt,
            "predicted_edits": agg_pred,
            "edit_f1": round(2 * ep * er / max(1e-12, ep + er), 4),
            "edit_f1_tol1": round(2 * tp * tr / max(1e-12, tp + tr), 4),
        }
    return out


@torch.no_grad()
def evaluate_combat_guard(model, dataset, device, batch_size, positive_weight, velocity_weight, event_time_smoothing):
    """Dedicated 64f combat regression gate (knockback position, velocity, and attack recall)."""
    idxs = dataset.validation_indices(batches=4, batch_size=batch_size, blocks=8, category="combat")
    if not idxs:
        return {}
    res = evaluate_indices(
        model, dataset, idxs, 8, device, batch_size,
        positive_weight, velocity_weight, event_time_smoothing, per_category=False,
    )
    return {
        "sequences": res["validation_sequences"],
        "position_error_64f": round(res.get("position_error_64f", 0.0), 4),
        "yaw_error_64f": round(res.get("yaw_error_64f", 0.0), 4),
        "pitch_error_64f": round(res.get("pitch_error_64f", 0.0), 4),
        "velocity_error": round(res.get("velocity_error", 0.0), 5),
        "attack_labels": int(res.get("attack_labels", 0)),
        "correct_attacks": int(res.get("correct_attacks", 0)),
        "attack_recall": round(res.get("attack_recall", 0.0), 4),
    }


def parameter_groups(model, backbone_lr, new_lr, event_lr, weight_decay):
    old, new, ev, assignments = [], [], [], {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("event_decoder."):
            ev.append(parameter)
            assignments[name] = "event"
        elif name.startswith(NEW_PARAMETER_PREFIXES) or ".action_attention." in name or ".action_norm." in name:
            new.append(parameter)
            assignments[name] = "new"
        else:
            old.append(parameter)
            assignments[name] = "reused"
    groups = []
    if old:
        groups.append(dict(params=old, lr=backbone_lr, base_lr=backbone_lr,
                           weight_decay=weight_decay, name="reused"))
    if new:
        groups.append(dict(params=new, lr=new_lr, base_lr=new_lr,
                           weight_decay=weight_decay, name="new"))
    if ev:
        groups.append(dict(params=ev, lr=event_lr, base_lr=event_lr,
                           weight_decay=weight_decay, name="event"))
    return groups, assignments


def lr_multiplier(step, total_steps, warmup_steps, schedule, min_ratio):
    if warmup_steps > 0 and step <= warmup_steps:
        return float(step) / float(warmup_steps)
    if schedule == "cosine":
        denom = max(1, total_steps - warmup_steps)
        prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))
    return 1.0


def capture_rng(device):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-checkpoint",
        type=Path,
        default=None,
        help="Optional warm-start checkpoint; omit to train Local World Writer from scratch",
    )
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument(
        "--clean-block-labels",
        type=Path,
        default=None,
        help="Optional .pt overlay from repair_m2_cache_block_labels.py (or eval_v1_clean_gt.pt) "
             "to recover lag-1 block_valid=False edits on pre-fix caches.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--train-scope", choices=("pose_head", "full"), default="full")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--lr-warmup-steps", type=int, default=200)
    parser.add_argument("--lr-schedule", choices=("cosine", "constant"), default="cosine")
    parser.add_argument("--lr-min-ratio", type=float, default=0.1)
    parser.add_argument("--bptt-blocks", type=int, default=4)
    parser.add_argument("--eval-blocks", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--backbone-lr", type=float, default=1.5e-5)
    parser.add_argument("--new-lr", type=float, default=1.5e-5)
    parser.add_argument("--event-lr", type=float, default=6e-5)
    parser.add_argument("--event-loss-weight", type=float, default=3.0)
    parser.add_argument("--event-address-weight", type=float, default=5.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--anchor-decay", type=float, default=0.03)
    parser.add_argument("--endpoint-weight", type=float, default=1.0)
    parser.add_argument("--stationary-weight", type=float, default=0.25)
    parser.add_argument("--stationary-threshold", type=float, default=0.05)
    parser.add_argument("--residual-penalty", type=float, default=0.001)
    parser.add_argument("--velocity-weight", type=float, default=0.5)
    parser.add_argument("--velocity-residual-limit", type=float, default=0.70)
    parser.add_argument("--camera-angle-residual-limit-deg", type=float, default=5.0)
    parser.add_argument("--event-count-positive-weight", type=float, default=1.0)
    parser.add_argument("--event-time-smoothing", type=float, default=0.10)
    parser.add_argument("--bucket-probs", type=str, default="2:0.01,4:0.04,8:0.30,16:0.65")
    parser.add_argument("--category-mix", type=str, default="core:0.30,auxiliary:0.10,freeplay:0.22,movement:0.18,combat:0.20")
    parser.add_argument("--edit-boost", type=float, default=1.3)
    parser.add_argument("--attack-boost", type=float, default=1.4)
    parser.add_argument("--reanchor-shift-prob", type=float, default=0.55)
    parser.add_argument("--z-jitter-prob", type=float, default=0.25)
    parser.add_argument("--solid-floor-weight", type=float, default=2.0)
    parser.add_argument("--floor-float-weight", type=float, default=2.0)
    parser.add_argument("--floor-float-deadzone", type=float, default=0.01)
    parser.add_argument("--exact-angle-zero-weight", type=float, default=0.8)
    parser.add_argument("--exact-angle-tol-deg", type=float, default=0.1)
    parser.add_argument("--stationary-vel-weight", type=float, default=2.5)
    parser.add_argument("--stepup-z-weight", type=float, default=1.0)
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.28)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    if args.bptt_blocks < 1 or args.grad_accum < 1 or args.batch_size < 1:
        parser.error("bptt-blocks, grad-accum, and batch-size must be >= 1")

    rank, world_size, local_rank = (
        int(os.environ.get(k, default))
        for k, default in (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0"))
    )
    requested_device = torch.device(args.device)
    device = torch.device("cuda", local_rank) if world_size > 1 and requested_device.type == "cuda" else requested_device
    if device.type == "cuda":
        torch.cuda.set_device(device)
        if args.gpu_memory_fraction > 0:
            torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, device)
    if world_size > 1:
        dist.init_process_group(
            "nccl" if device.type == "cuda" else "gloo",
            device_id=device if device.type == "cuda" else None,
        )

    torch.set_num_threads(args.threads)
    random.seed(args.seed + rank)
    np.random.seed((args.seed + rank) % (2**32))
    torch.manual_seed(args.seed + rank)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    lock = None
    if rank == 0:
        lock = (out / "run.lock").open("a+")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume is None and any(p.name != "run.lock" for p in out.iterdir()):
            raise ValueError("a fresh run requires an empty output directory; use --resume explicitly")
    if world_size > 1:
        dist.barrier()

    began = time.monotonic()
    step = 0

    def status(stage, **extra):
        if rank == 0:
            atomic_json(
                out / "status.json",
                dict(
                    stage=stage,
                    step=step,
                    total_steps=args.steps,
                    pid=os.getpid(),
                    hostname=socket.gethostname(),
                    world_size=world_size,
                    updated_utc=datetime.now(timezone.utc).isoformat(),
                    elapsed_seconds=time.monotonic() - began,
                    **extra,
                ),
            )

    def log(split, metrics):
        if rank == 0:
            row = dict(step=step, split=split, elapsed_seconds=time.monotonic() - began, **metrics)
            with (out / "metrics.jsonl").open("a") as handle:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps(row), flush=True)

    try:
        status("preparing")
        loaded_path = args.resume or args.source_checkpoint
        warm_start_rescaling = None
        checkpoint = None
        if loaded_path is None:
            target_config = default_from_scratch_config(args)
            model = build_local_writer_from_config(target_config)
            print(
                f"[rank {rank}] INITIALIZED from scratch schema={target_config['schema']} "
                f"params={sum(p.numel() for p in model.parameters())}",
                flush=True,
            )
        else:
            checkpoint = torch.load(loaded_path, map_location="cpu", weights_only=False)
            source_config = checkpoint["config"]
            target_config = deepcopy(source_config)

            if args.resume is None:
                old_vel_lim = float(source_config["model"].get("velocity_residual_limit", 0.2))
                old_ang_lim = float(source_config["model"].get("camera_angle_residual_limit") or math.radians(2.0))
                new_vel_lim = float(args.velocity_residual_limit)
                new_ang_lim = math.radians(float(args.camera_angle_residual_limit_deg))
                target_config["model"]["velocity_residual_limit"] = new_vel_lim
                target_config["model"]["camera_angle_residual_limit"] = new_ang_lim
                target_config["model"]["velocity_residual_penalty"] = True

                model = build_local_writer_from_config(target_config)
                model.load_state_dict(checkpoint["model"], strict=True)

                vel_scale = old_vel_lim / new_vel_lim
                ang_scale = old_ang_lim / new_ang_lim
                with torch.no_grad():
                    model.state_residual_head.weight[:3].mul_(vel_scale)
                    model.state_residual_head.bias[:3].mul_(vel_scale)
                    model.state_residual_head.weight[3:5].mul_(ang_scale)
                    model.state_residual_head.bias[3:5].mul_(ang_scale)
                warm_start_rescaling = {
                    "parent_checkpoint": str(args.source_checkpoint.resolve()),
                    "parent_step": int(checkpoint.get("step", -1)),
                    "old_velocity_residual_limit": old_vel_lim,
                    "new_velocity_residual_limit": new_vel_lim,
                    "vel_scale": vel_scale,
                    "old_camera_angle_residual_limit_deg": round(math.degrees(old_ang_lim), 4),
                    "new_camera_angle_residual_limit_deg": float(args.camera_angle_residual_limit_deg),
                    "ang_scale": ang_scale,
                    "optimizer_states_loaded": 0,
                }
                print(
                    f"[rank {rank}] LOADED warm-start {loaded_path.name} parent_step={checkpoint.get('step', -1)} "
                    f"tensors={len(checkpoint['model'])} strict=True vel_scale={vel_scale:.4f} ang_scale={ang_scale:.4f}",
                    flush=True,
                )
            else:
                model = build_local_writer_from_config(target_config)
                model.load_state_dict(checkpoint["model"], strict=True)
                print(
                    f"[rank {rank}] RESUMED {loaded_path.name} step={checkpoint.get('step', -1)} "
                    f"tensors={len(checkpoint['model'])} strict=True",
                    flush=True,
                )

        trainable = []
        for name, parameter in model.named_parameters():
            enabled = args.train_scope == "full" or name.startswith(("state_residual_head.", "velocity_encoder."))
            parameter.requires_grad_(enabled)
            if enabled:
                trainable.append(name)
        model.to(device).train()

        # L2-SP anchor protects trunk/event-decoder/payload heads from forgetting when
        # warm-starting; disabled automatically when training from scratch.
        anchor_params = (
            {
                n: p.detach().clone()
                for n, p in model.named_parameters()
                if p.requires_grad and not n.startswith(("state_residual_head.", "event_decoder."))
            }
            if loaded_path is not None and args.anchor_decay > 0.0
            else None
        )

        groups, assignments = parameter_groups(model, args.backbone_lr, args.new_lr, args.event_lr, args.weight_decay)
        optimizer = torch.optim.AdamW(groups)

        catalog_artifact = torch.load(args.catalog, map_location="cpu", weights_only=True)
        if catalog_artifact.get("schema") not in {"m2-formal-catalog-v4-multibucket", "m2-formal-catalog-v5-miworld-v1"}:
            raise ValueError(f"unexpected catalog schema: {catalog_artifact.get('schema')}")

        clean_block_labels = None
        if args.clean_block_labels is not None:
            raw_overlay = torch.load(args.clean_block_labels, map_location="cpu", weights_only=False)
            clean_block_labels = raw_overlay["resolved_blk"] if isinstance(raw_overlay, dict) and "resolved_blk" in raw_overlay else raw_overlay

        bucket_probs = parse_kv_floats(args.bucket_probs, key_type=int)
        category_mix = parse_kv_floats(args.category_mix, key_type=str)
        train_data = MultiBucketCachedRollouts(
            catalog_artifact["train"],
            "train",
            timesteps=model.cfg.timesteps,
            bucket_probs=bucket_probs,
            category_mix=category_mix,
            edit_boost=args.edit_boost,
            attack_boost=args.attack_boost,
            clean_block_labels=clean_block_labels,
        )
        val_data = (
            MultiBucketCachedRollouts(
                catalog_artifact["val_id"],
                "val_id",
                timesteps=model.cfg.timesteps,
                clean_block_labels=clean_block_labels,
            )
            if rank == 0
            else None
        )
        if rank == 0 and clean_block_labels is not None:
            print(
                f"[rank 0] Loaded clean block-label overlay {args.clean_block_labels}: "
                f"total={len(clean_block_labels)} train_matched={train_data.clean_block_labels_matched} "
                f"val_matched={val_data.clean_block_labels_matched if val_data is not None else 0}",
                flush=True,
            )

        if rank == 0:
            train_names = {Path(row["episode"]).name for row in train_data.episodes}
            val_names = {Path(row["episode"]).name for row in val_data.episodes}
            if train_names & val_names:
                raise ValueError("train/validation episode overlap")

        best_position, best_edit, best_reanchor = float("inf"), -1.0, float("inf")
        config = deepcopy(target_config)
        config.update(
            training={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            warm_start_rescaling=warm_start_rescaling,
            source_checkpoint=str(args.source_checkpoint.resolve()) if args.source_checkpoint is not None else None,
            source_checkpoint_sha256=sha256(args.source_checkpoint) if args.source_checkpoint is not None else None,
            catalog_path=str(args.catalog.resolve()),
            catalog_sha256=sha256(args.catalog),
            distributed={
                "world_size": world_size,
                "batch_size_per_rank": args.batch_size,
                "grad_accum": args.grad_accum,
                "effective_global_batch": world_size * args.batch_size * args.grad_accum,
            },
            optimizer_parameter_groups=assignments,
            train_buckets=train_data.bucket_summary,
            rollout={
                "allowed_blocks": train_data.available_blocks,
                "eval_blocks": args.eval_blocks,
                "bptt_blocks": args.bptt_blocks,
                "world_protocol": "fixed_anchor_predicted_world",
            },
        )

        if args.resume:
            step = int(checkpoint["step"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            best_position = float(checkpoint["best_position"])
            best_edit = float(checkpoint["best_edit"])
            best_reanchor = float(checkpoint.get("best_reanchor", float("inf")))
            if rank < len(checkpoint["rng_by_rank"]):
                restore_rng(checkpoint["rng_by_rank"][rank], device)

        train_model = (
            DDP(model, device_ids=[local_rank] if device.type == "cuda" else None, broadcast_buffers=False)
            if world_size > 1
            else model
        )

        val_16_indices = None
        if rank == 0:
            atomic_json(out / "config.json", config)
            val_16_indices = val_data.validation_indices(args.eval_batches, args.eval_batch_size, blocks=args.eval_blocks)
            atomic_json(
                out / "evaluation_manifest.json",
                {
                    "signature": val_data.signature,
                    "blocks": args.eval_blocks,
                    "sequences": [val_data.entries[i] for i in val_16_indices],
                },
            )
            atomic_json(
                out / "data_inventory.json",
                {
                    "train_sequences": len(train_data.entries),
                    "val_sequences": len(val_data.entries),
                    "train_buckets": train_data.bucket_summary,
                    "val_buckets": val_data.bucket_summary,
                },
            )

        if step == 0:
            status("initial_validation")
            if rank == 0:
                init_val = evaluate_indices(
                    model, val_data, val_16_indices, args.eval_blocks, device, args.eval_batch_size,
                    args.event_count_positive_weight, args.velocity_weight, args.event_time_smoothing,
                    per_category=True,
                )
                log("val_state_rollout", init_val)
                init_short = evaluate_short_core(
                    model, val_data, device, args.eval_batch_size,
                    args.event_count_positive_weight, args.velocity_weight, args.event_time_smoothing,
                )
                log("val_short_core", init_short)
                init_reanchor = evaluate_reanchor_rollout(
                    model, val_data, val_16_indices, args.eval_blocks, device, args.eval_batch_size,
                )
                log("val_reanchor_128f", init_reanchor)
                init_combat = evaluate_combat_guard(
                    model, val_data, device, args.eval_batch_size,
                    args.event_count_positive_weight, args.velocity_weight, args.event_time_smoothing,
                )
                log("val_combat_64f", init_combat)
                atomic_json(
                    out / "initializer_validation.json",
                    dict(
                        step=0, val_16=init_val, val_short_core=init_short,
                        val_reanchor_128f=init_reanchor, val_combat_64f=init_combat,
                        warm_start_rescaling=warm_start_rescaling,
                    ),
                )
            if world_size > 1:
                dist.barrier()

        timed_stop = False
        for step in range(step + 1, args.steps + 1):
            blocks = train_data.choose_step_blocks(step, args.seed)
            bptt_blocks = min(args.bptt_blocks, blocks)
            mult = lr_multiplier(step, args.steps, args.lr_warmup_steps, args.lr_schedule, args.lr_min_ratio)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * mult

            optimizer.zero_grad(set_to_none=True)
            totals = {}
            for micro in range(args.grad_accum):
                sequence, _ = train_data.training_batch(step, rank, micro, args.batch_size, args.seed, blocks)
                carry = None
                init_az = None
                for chunk_start in range(0, blocks, bptt_blocks):
                    chunk_end = min(blocks, chunk_start + bptt_blocks)
                    synchronized = (
                        (micro == args.grad_accum - 1 and chunk_end == blocks)
                        or world_size == 1
                    )
                    context = nullcontext() if synchronized else train_model.no_sync()
                    chunk_loss = None
                    with context:
                        for block in range(chunk_start, chunk_end):
                            batch = sequence[block]
                            values = to_device(batch, device)
                            inputs, targets = rollout_batch(values["inputs"], values["targets"], carry)
                            if init_az is None:
                                init_az = torch.round(inputs["_fixed_world_xyz"][:, :, 0, 2] + 6.0).long()

                            # Symmetric initial Z-perturbation self-recovery on block 0: [-0.15, +0.15]
                            z_jittered = False
                            if block == 0 and args.z_jitter_prob > 0.0:
                                bsz_j, act_j = inputs["active"].shape
                                j_mask = (torch.rand((bsz_j, act_j), device=device) < args.z_jitter_prob) & inputs["active"].bool()
                                if j_mask.any():
                                    dz = torch.empty((bsz_j, act_j), device=device, dtype=inputs["initial_pose"].dtype).uniform_(-0.15, 0.15)
                                    dz = dz.masked_fill(~j_mask, 0.0)
                                    inputs = dict(inputs)
                                    ip = inputs["initial_pose"].clone()
                                    ip[..., 2] = ip[..., 2] + dz
                                    ecp = inputs["event_context_pose"].clone()
                                    ecp[..., 2] = ecp[..., 2] + dz[:, None, :]
                                    inputs["initial_pose"] = ip
                                    inputs["event_context_pose"] = ecp
                                    inputs["voxel_relative_xyz"] = inputs["_fixed_world_xyz"] - ip[:, :, None, :3]
                                    z_jittered = True

                            # Crop-anchor Z shift augmentation (exact closed-loop snap exposure + {-1, +1})
                            bsz_s, act_s = inputs["active"].shape
                            shift_z = torch.zeros((bsz_s, act_s), dtype=torch.long, device=device)
                            if args.reanchor_shift_prob > 0.0:
                                pred_az = torch.floor(inputs["initial_pose"][..., 2].detach() + 0.5).long()
                                live_sz = (pred_az - init_az).clamp(-3, 3)
                                do_shift = (torch.rand((bsz_s, act_s), device=device) < args.reanchor_shift_prob) & inputs["active"].bool()
                                rand_u = torch.rand((bsz_s, act_s), device=device)
                                rand_sz = torch.where(rand_u < 0.50, torch.full_like(live_sz, -1), torch.ones_like(live_sz))
                                chosen_sz = torch.where(live_sz != 0, live_sz, rand_sz)
                                shift_z = torch.where(do_shift, chosen_sz, shift_z)

                            model_inputs, model_targets = shift_voxel_crop_z(
                                inputs, targets, shift_z, model.cfg.air_class
                            )
                            output = train_model(model_inputs)
                            base_loss, metrics = weighted_unified_transition_loss(
                                model, output, model_inputs, model_targets,
                                args.event_count_positive_weight,
                                event_time_smoothing=args.event_time_smoothing,
                                event_loss_weight=args.event_loss_weight,
                                event_address_weight=args.event_address_weight,
                            )
                            loss_inputs = dict(inputs, _recorded_initial_pose=values["inputs"]["initial_pose"])
                            endpoint, stationary = endpoint_loss(output, loss_inputs, targets, args.stationary_threshold)
                            vel_inputs = (
                                dict(inputs, _recorded_initial_pose=inputs["initial_pose"].detach())
                                if z_jittered else loss_inputs
                            )
                            velocity, velocity_metrics = supervised_velocity_loss(output, vel_inputs, targets)
                            residual = residual_penalty(model, output, inputs["active"])

                            sink_loss, float_loss, floor_metrics = bilateral_floor_contact_loss(
                                output, model_inputs, model_targets, model.cfg.air_class,
                                float_deadzone=args.floor_float_deadzone,
                            )
                            ang_zero_loss, ang_zero_metrics = exact_angle_zero_loss(
                                output, values["inputs"], targets, tol_deg=args.exact_angle_tol_deg,
                            )
                            still_vel_loss, still_vel_metrics = stationary_velocity_loss(
                                output, inputs, values["inputs"], targets,
                            )
                            stepup_loss, stepup_metrics = stepup_vertical_loss(
                                output, inputs, values["inputs"], targets,
                            )

                            loss = (
                                base_loss
                                + args.endpoint_weight * endpoint
                                + args.stationary_weight * stationary
                                + args.residual_penalty * residual
                                + args.velocity_weight * velocity
                                + args.solid_floor_weight * sink_loss
                                + args.floor_float_weight * float_loss
                                + args.exact_angle_zero_weight * ang_zero_loss
                                + args.stationary_vel_weight * still_vel_loss
                                + args.stepup_z_weight * stepup_loss
                            ) / (blocks * args.grad_accum)
                            if not torch.isfinite(loss):
                                raise FloatingPointError(f"non-finite training loss at step {step} block {block}")
                            chunk_loss = loss if chunk_loss is None else chunk_loss + loss
                            metrics.update(
                                endpoint_loss=float(endpoint.detach()),
                                stationary_loss=float(stationary.detach()),
                                residual_penalty=float(residual.detach()),
                                objective=float(loss.detach()) * blocks * args.grad_accum,
                                crop_shift_frac=float((shift_z != 0).float().mean().item()),
                                **velocity_metrics,
                                **floor_metrics,
                                **ang_zero_metrics,
                                **still_vel_metrics,
                                **stepup_metrics,
                            )
                            decoded = model.decode_interactions(output)
                            unshifted_dec = unshift_decoded_addresses(decoded, shift_z)
                            carry = next_carry(output, inputs, decoded=unshifted_dec, detach=False)
                            metrics.update(edit_metrics(model_inputs, model_targets, decoded, carry))
                            for key, value in metrics.items():
                                totals[key] = totals.get(key, 0.) + float(value)
                            del output, loss, base_loss, sink_loss, float_loss, ang_zero_loss, still_vel_loss, stepup_loss
                        chunk_loss.backward()
                    carry = detach_carry(carry)
                    del chunk_loss

            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(norm):
                raise FloatingPointError(f"non-finite training gradient at step {step}")
            optimizer.step()
            if anchor_params is not None:
                with torch.no_grad():
                    lr_by_name = {g["name"]: float(g["lr"]) for g in optimizer.param_groups}
                    reused_lr = lr_by_name.get("reused", float(optimizer.param_groups[0]["lr"]))
                    new_lr = lr_by_name.get("new", reused_lr)
                    for n, param in model.named_parameters():
                        if n in anchor_params:
                            g_lr = new_lr if n.startswith(("state_residual_head.", "velocity_encoder.")) else reused_lr
                            param.add_(anchor_params[n] - param, alpha=g_lr * float(args.anchor_decay))

            denom = blocks * args.grad_accum
            metrics = {key: value if key in COUNT_METRICS else value / denom for key, value in totals.items()}
            group_lrs = {group["name"]: group["lr"] for group in optimizer.param_groups}
            peak_gib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
            metrics.update(
                gradient_norm=float(norm),
                rollout_blocks=float(blocks),
                bptt_blocks=float(bptt_blocks),
                backbone_lr=group_lrs.get("reused", 0.),
                new_lr=group_lrs.get("new", 0.),
                peak_gpu_gib=peak_gib,
            )
            names = sorted(metrics)
            scalars = torch.tensor([metrics[key] for key in names], device=device, dtype=torch.float64)
            if world_size > 1:
                dist.all_reduce(scalars)
            metrics = rate_metrics({
                key: value if key in COUNT_METRICS else value / world_size
                for key, value in zip(names, scalars.tolist())
            })
            if step == 1 or step % args.log_every == 0:
                log("train_state_rollout", metrics)
                status("training", rollout_blocks=blocks, train_metrics=metrics)

            if step % args.save_every != 0 and step != args.steps:
                continue
            if world_size > 1:
                dist.barrier()
            status("validating", rollout_blocks=blocks)
            validation, val_short, val_reanchor, val_combat = None, None, None, None
            if rank == 0:
                validation = evaluate_indices(
                    model, val_data, val_16_indices, args.eval_blocks, device, args.eval_batch_size,
                    args.event_count_positive_weight, args.velocity_weight, args.event_time_smoothing,
                    per_category=True,
                )
                log("val_state_rollout", validation)
                val_short = evaluate_short_core(
                    model, val_data, device, args.eval_batch_size,
                    args.event_count_positive_weight, args.velocity_weight, args.event_time_smoothing,
                )
                log("val_short_core", val_short)
                val_reanchor = evaluate_reanchor_rollout(
                    model, val_data, val_16_indices, args.eval_blocks, device, args.eval_batch_size,
                )
                log("val_reanchor_128f", val_reanchor)
                val_combat = evaluate_combat_guard(
                    model, val_data, device, args.eval_batch_size,
                    args.event_count_positive_weight, args.velocity_weight, args.event_time_smoothing,
                )
                log("val_combat_64f", val_combat)

            local_rng = capture_rng(device)
            rng_by_rank = [None] * world_size
            if world_size > 1:
                dist.all_gather_object(rng_by_rank, local_rng)
            else:
                rng_by_rank[0] = local_rng

            if rank == 0:
                pos_key = f"position_error_{args.eval_blocks * model.cfg.timesteps}f"
                re_key = f"reanchor_pos_{args.eval_blocks * model.cfg.timesteps}f"
                better_position = validation[pos_key] < best_position
                better_edit = validation["edit_f1"] > best_edit
                better_reanchor = val_reanchor[re_key] < best_reanchor
                best_position = min(best_position, validation[pos_key])
                best_edit = max(best_edit, validation["edit_f1"])
                best_reanchor = min(best_reanchor, val_reanchor[re_key])
                payload = dict(
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    step=step,
                    config=config,
                    rng_by_rank=rng_by_rank,
                    best_position=best_position,
                    best_edit=best_edit,
                    best_reanchor=best_reanchor,
                    validation=validation,
                    val_short_core=val_short,
                    val_reanchor_128f=val_reanchor,
                    val_combat_64f=val_combat,
                    init_only=False,
                )
                numbered = out / f"step-{step:06d}.pt"
                atomic_checkpoint(numbered, payload)
                atomic_checkpoint(out / "latest.pt", payload)
                if better_position:
                    atomic_checkpoint(out / "best-position.pt", payload)
                    atomic_json(out / "best-position.json", dict(step=step, criterion=pos_key, validation=validation))
                if better_edit:
                    atomic_checkpoint(out / "best-edit.pt", payload)
                    atomic_json(out / "best-edit.json", dict(step=step, criterion="edit_f1", validation=validation))
                if better_reanchor:
                    atomic_checkpoint(out / "best-reanchor.pt", payload)
                    atomic_json(
                        out / "best-reanchor.json",
                        dict(
                            step=step, criterion=re_key,
                            val_reanchor_128f=val_reanchor,
                            val_combat_64f=val_combat,
                            validation=validation,
                        ),
                    )
                status(
                    "training" if step < args.steps else "complete",
                    latest_checkpoint=str(numbered),
                    validation=validation,
                    val_short_core=val_short,
                    val_reanchor_128f=val_reanchor,
                    val_combat_64f=val_combat,
                    best_position=best_position,
                    best_edit=best_edit,
                    best_reanchor=best_reanchor,
                )
            if world_size > 1:
                dist.barrier()

            stop_now = bool(args.stop_file and args.stop_file.exists()) if rank == 0 else False
            if world_size > 1:
                stop_flag = [stop_now]
                dist.broadcast_object_list(stop_flag, src=0)
                stop_now = bool(stop_flag[0])
            if stop_now:
                timed_stop = True
                if rank == 0:
                    atomic_json(
                        out / "TIMED_STOPPED.json",
                        dict(
                            step=step,
                            checkpoint=str(out / "latest.pt"),
                            requested_by=str(args.stop_file),
                            updated_utc=datetime.now(timezone.utc).isoformat(),
                        ),
                    )
                    status("timed_stop", latest_checkpoint=str(out / "latest.pt"))
                break
            train_model.train()

        if rank == 0 and not timed_stop and step == args.steps:
            atomic_json(
                out / "COMPLETED.json",
                dict(steps=args.steps, world_size=world_size, checkpoint=str(out / "latest.pt")),
            )
    except Exception as error:
        status("failed", error=repr(error))
        raise
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    main()
