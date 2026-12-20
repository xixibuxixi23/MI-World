"""Shared-trunk M2 supervision and typed interaction decoding.

Address space: 13^3 voxels, A residents, null. Operation: remove/place/attack.
The dataset/committer support at most one effective write per actor per step;
multi-write labels are invalid, not null negatives. No hard raycast is assumed.
"""
import torch
from torch.nn import functional as F

from miworld.models.local_writer.decode import (
    ATTACK,
    PLACE,
    REMOVE,
    VOXELS,
    decode_unified_interactions,
)


def _mean(value, mask):
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(value)
    return torch.where(mask, value, torch.zeros_like(value)).sum() / mask.sum().clamp_min(1)


def _neighbor_smoothed_time_ce(logits: torch.Tensor, target: torch.Tensor, smoothing: float) -> torch.Tensor:
    """Cross-entropy on 8-frame event_time with +-1-frame neighbor smoothing.

    Absorbs Luanti +-1-frame tick jitter without blurring across distant frames.
    """
    if smoothing <= 0.0:
        return F.cross_entropy(logits, target)
    s = float(min(max(smoothing, 0.0), 0.5))
    n, t_dim = logits.shape
    soft = torch.zeros_like(logits)
    idx = torch.arange(n, device=logits.device)
    soft[idx, target] = 1.0 - s
    left = (target - 1).clamp_min(0)
    right = (target + 1).clamp_max(t_dim - 1)
    soft.scatter_add_(1, left[:, None], torch.full((n, 1), 0.5 * s, device=logits.device, dtype=logits.dtype))
    soft.scatter_add_(1, right[:, None], torch.full((n, 1), 0.5 * s, device=logits.device, dtype=logits.dtype))
    log_probs = F.log_softmax(logits, dim=-1)
    return -(soft * log_probs).sum(dim=-1).mean()


def _tolerant_edit_counts(pred_addr, pred_block, gt_addr, gt_block, gt_mask, pred_mask):
    """Training diagnostics for +/-1-frame edit overlap."""
    b_dim, t_dim, a_dim = pred_addr.shape
    gt_hit_tol1 = torch.zeros_like(gt_mask)
    pred_hit_tol1 = torch.zeros_like(pred_mask)
    for dt in (-1, 0, 1):
        if dt == 0:
            eq = (pred_addr == gt_addr) & (pred_block == gt_block)
            gt_hit_tol1 |= gt_mask & pred_mask & eq
            pred_hit_tol1 |= pred_mask & gt_mask & eq
        elif dt > 0:
            # pred at t+dt vs gt at t
            eq = (pred_addr[:, dt:] == gt_addr[:, :-dt]) & (pred_block[:, dt:] == gt_block[:, :-dt])
            gt_hit_tol1[:, :-dt] |= gt_mask[:, :-dt] & pred_mask[:, dt:] & eq
            pred_hit_tol1[:, dt:] |= pred_mask[:, dt:] & gt_mask[:, :-dt] & eq
        else:
            k = -dt
            # pred at t-k vs gt at t
            eq = (pred_addr[:, :-k] == gt_addr[:, k:]) & (pred_block[:, :-k] == gt_block[:, k:])
            gt_hit_tol1[:, k:] |= gt_mask[:, k:] & pred_mask[:, :-k] & eq
            pred_hit_tol1[:, :-k] |= pred_mask[:, :-k] & gt_mask[:, k:] & eq

    # Same-block tolerant: any t_pred in [0, T) matches (gt_addr, gt_block) for the same (b, a)
    # Shapes: [B, T_gt, T_pred, A]
    eq_all = (
        (gt_addr[:, :, None, :] == pred_addr[:, None, :, :])
        & (gt_block[:, :, None, :] == pred_block[:, None, :, :])
        & gt_mask[:, :, None, :]
        & pred_mask[:, None, :, :]
    )
    gt_hit_block = eq_all.any(dim=2)
    pred_hit_block = eq_all.any(dim=1)
    return (
        int(gt_hit_tol1.sum()),
        int(pred_hit_tol1.sum()),
        int(gt_hit_block.sum()),
        int(pred_hit_block.sum()),
    )


def unified_transition_loss(
    model,
    output,
    inputs,
    targets,
    event_count_positive_weight=1.,
    event_time_smoothing=0.,
):
    """Supervise dense state and a SINGLE sequence containing edits and attacks.

    Unknown frames make ordered slot positions/count ambiguous: exclude that
    actor-window from event supervision, but retain valid state supervision.
    Overflow is reported/excluded rather than silently clipping event counts.
    """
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
    # Unused slots select null, avoiding accidental gather of an unknown voxel.
    slot_address = torch.where(slot_valid, slot_address, null)
    teacher_block, teacher_damage = model.event_payloads(output, slot_address)
    zero = sum(x.float().clamp(-1e4, 1e4).sum() * 0. for x in (
        output['event_time_logits'], output['event_address_logits'],
        output['event_operation_logits'], teacher_block, teacher_damage))
    terms = dict(
        position=_mean(F.smooth_l1_loss(output['pose'][..., :3], targets['pose'][..., :3],
                                       reduction='none'), state),
        angle=_mean(1 - torch.cos(output['pose'][..., 3:] - targets['pose'][..., 3:]), state),
        camera_position=_mean(F.smooth_l1_loss(output['camera_relative'], targets['camera_relative'],
                                              reduction='none'), state),
        camera_direction=_mean(1 - F.cosine_similarity(output['camera_direction'],
                                                       targets['camera_direction'], dim=-1), state),
    )
    held_valid = state & targets.get('held_item_valid', torch.ones_like(state)).bool()
    held_target = torch.where(held_valid, targets['held_item'], 0)
    terms['held_item'] = _mean(F.cross_entropy(output['held_logits'].flatten(0, 2),
                                              held_target.flatten(), reduction='none').reshape_as(state), held_valid)
    count_ce = F.cross_entropy(output['event_count_logits'].flatten(0, 1), count.flatten(),
                              reduction='none').reshape_as(count)
    count_weights = torch.where(count > 0, event_count_positive_weight, 1.)
    terms['event_count'] = _mean(count_ce * count_weights, supervised)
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
        voxel_event = selected < VOXELS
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
    loss = sum(terms.values())
    with torch.no_grad():
        decoded = model.decode_interactions(output)
        pred = decoded['address']
        predicted = valid & (pred != null)
        correct = positive & (pred == address)
        target_is_edit = (address >= 0) & (address < VOXELS)
        block_mask = valid & target_is_edit & targets['block_valid'].bool()
        scoreable_edit = valid & (~target_is_edit | targets['block_valid'].bool())
        pred_edit_mask = scoreable_edit & (pred >= 0) & (pred < VOXELS)
        attack_mask = valid & (address >= VOXELS) & (address < null)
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
                       position_error=float(_mean((output['pose'][..., :3]-targets['pose'][..., :3]).norm(dim=-1),state)))
        if 'memory_gates' in output:
            gates = output['memory_gates'].float()
            metrics.update(memory_gate_mean=float(gates.mean()),
                           memory_gate_min=float(gates.min()),
                           memory_gate_max=float(gates.max()))
    return loss, metrics
