/**
 * Pose geometry & Leader/Follower tracking for the in-browser analysis tab.
 * DOM-free so it can be tested with Node.
 */

// MediaPipe returns x and y each normalized to 0..1 by the frame's own width and
// height, so on a non-square frame angles computed from them are distorted.
// Scale x into units of frame height before any angle or length is measured.
export function toIsotropic(landmarks, aspect) {
  const k = Number.isFinite(aspect) && aspect > 0 ? aspect : 1;
  return landmarks.map((p) => (p ? { ...p, x: p.x * k } : p));
}

const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

const COLOR_WEIGHT = 4;
const COLOR_LEARN_RATE = 0.05;
const MAX_POSITION_COST = 2;

function describePose(landmarks, aspect, color) {
  const iso = toIsotropic(landmarks, aspect);
  const shoulder = mid(iso[11], iso[12]);
  const hip = mid(iso[23], iso[24]);
  return { center: mid(shoulder, hip), torso: Math.max(0.03, dist(shoulder, hip)), color };
}

function colorDistance(a, b) {
  if (!a || !b) return null;
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) / 441.7;
}

/**
 * Keeps each dancer in the same slot (0 = Leader, 1 = Follower) across frames
 * using predicted position and costume color. The first time two people are
 * visible the left one becomes the Leader; the user can swap roles in the UI.
 */
export class DancerTracker {
  constructor() {
    this.reset();
  }

  reset() {
    this.slots = [null, null];
    this.lockedSlots = [false, false];
  }

  /**
   * Seeds a manual click-to-track anchor point (normalized 0..1 video coords)
   * so the tracker locks ONLY onto the chosen dancer(s) and ignores other couples/spectators.
   */
  seedAnchor(slotIndex, normX, normY, aspect, t = 0) {
    if (slotIndex !== 0 && slotIndex !== 1) return;
    const k = Number.isFinite(aspect) && aspect > 0 ? aspect : 1;
    this.slots[slotIndex] = {
      center: { x: normX * k, y: normY },
      torso: 0.16,
      vel: { x: 0, y: 0 },
      color: null,
      t,
      manual: true,
    };
    this.lockedSlots[slotIndex] = true;
  }

  swap() {
    this.slots.reverse();
    this.lockedSlots.reverse();
  }

  _predictedCenter(slot, t) {
    const gap = Math.max(0, t - slot.t);
    const lead = Math.min(gap, 0.12);
    return {
      x: slot.center.x + slot.vel.x * lead,
      y: slot.center.y + slot.vel.y * lead,
    };
  }

  _withinGate(slot, obs, t) {
    const gap = Math.max(0, t - slot.t);
    const refTorso = Math.max(slot.torso, obs.torso, 0.12);
    const maxTorsoRatio = slot.manual ? 2.4 : Math.min(3.8, 2.2 + gap * 1.4);
    return dist(this._predictedCenter(slot, t), obs.center) <= refTorso * maxTorsoRatio;
  }

  cost(slot, obs, t) {
    const gap = Math.max(0, t - slot.t);
    const predicted = this._predictedCenter(slot, t);
    const trust = slot.manual ? 1.8 : 1 / (1 + 2 * gap);
    const position =
      Math.min(MAX_POSITION_COST, dist(predicted, obs.center) / Math.max(slot.torso, obs.torso)) * trust;
    return position + (colorDistance(slot.color, obs.color) ?? 0) * COLOR_WEIGHT;
  }

  /**
   * @param poses  MediaPipe landmark arrays (any order, up to 6 people)
   * @param t      time in seconds
   * @param aspect frame width / height
   * @param colors optional costume color [r,g,b] (or null) per pose
   * @returns [leaderPose|null, followerPose|null]
   */
  assign(poses, t, aspect, colors = []) {
    const seen = poses.slice(0, 6).map((pose, i) => ({
      pose,
      ...describePose(pose, aspect, colors[i] ?? null),
    }));
    if (!seen.length) return [null, null];

    const [s0, s1] = this.slots;
    const [lock0, lock1] = this.lockedSlots;
    const anyLocked = lock0 || lock1;
    let order = [null, null]; // order[slot] = observation or null

    if (anyLocked) {
      // Strict locked-target mode: ONLY track manually designated slot(s) within spatial gate.
      // Never auto-assign unlocked slots to other couples or spectators.
      if (lock0 && !lock1) {
        let best = null;
        let bestCost = Infinity;
        for (const obs of seen) {
          if (!this._withinGate(s0, obs, t)) continue;
          const c = this.cost(s0, obs, t);
          if (c < bestCost) {
            bestCost = c;
            best = obs;
          }
        }
        order = [best, null];
      } else if (lock1 && !lock0) {
        let best = null;
        let bestCost = Infinity;
        for (const obs of seen) {
          if (!this._withinGate(s1, obs, t)) continue;
          const c = this.cost(s1, obs, t);
          if (c < bestCost) {
            bestCost = c;
            best = obs;
          }
        }
        order = [null, best];
      } else {
        // Both Leader and Follower are manually locked: find best gated pair (or single match if one is occluded)
        const cand0 = seen.filter((obs) => this._withinGate(s0, obs, t));
        const cand1 = seen.filter((obs) => this._withinGate(s1, obs, t));
        let bestCost = Infinity;
        let bestPair = [null, null];
        for (const a of cand0) {
          for (const b of cand1) {
            if (a === b) continue;
            const total = this.cost(s0, a, t) + this.cost(s1, b, t);
            if (total < bestCost) {
              bestCost = total;
              bestPair = [a, b];
            }
          }
        }
        if (!bestPair[0] && !bestPair[1]) {
          if (cand0.length) {
            bestPair[0] = cand0.reduce((p, q) => (this.cost(s0, p, t) <= this.cost(s0, q, t) ? p : q));
          } else if (cand1.length) {
            bestPair[1] = cand1.reduce((p, q) => (this.cost(s1, p, t) <= this.cost(s1, q, t) ? p : q));
          }
        }
        order = bestPair;
      }
    } else if (!s0 && !s1) {
      if (seen.length === 1) {
        order = [seen[0], null];
      } else {
        const frameMidX = (Number.isFinite(aspect) && aspect > 0 ? aspect : 1) * 0.5;
        const ranked = [...seen].sort(
          (p1, p2) => Math.abs(p1.center.x - frameMidX) - Math.abs(p2.center.x - frameMidX)
        );
        const [a, b] = ranked.slice(0, 2);
        order = a.center.x <= b.center.x ? [a, b] : [b, a];
      }
    } else if (seen.length === 1) {
      const a = seen[0];
      if (s0 && s1) {
        order = this.cost(s1, a, t) < this.cost(s0, a, t) ? [null, a] : [a, null];
      } else if (s1 && !s0) {
        order = [null, a];
      } else {
        order = [a, null];
      }
    } else {
      let bestCost = Infinity;
      let bestPair = [seen[0], seen[1]];
      for (let i = 0; i < seen.length; i++) {
        for (let j = 0; j < seen.length; j++) {
          if (i === j) continue;
          const c0 = s0 ? this.cost(s0, seen[i], t) : 0;
          const c1 = s1 ? this.cost(s1, seen[j], t) : 0;
          const total = c0 + c1;
          if (total < bestCost) {
            bestCost = total;
            bestPair = [seen[i], seen[j]];
          }
        }
      }
      order = bestPair;
    }

    const apart =
      order[0] && order[1] &&
      dist(order[0].center, order[1].center) > 0.8 * Math.max(order[0].torso, order[1].torso);
    order.forEach((obs, i) => {
      if (obs) this.slots[i] = this.updated(this.slots[i], obs, t, apart);
    });
    return order.map((obs) => obs?.pose ?? null);
  }

  updated(prev, obs, t, apart) {
    if (!prev || prev.manual) {
      return { center: obs.center, torso: obs.torso, vel: { x: 0, y: 0 }, color: obs.color, t, manual: false };
    }
    const dt = t - prev.t;
    const fresh = dt > 0 && dt < 0.25;
    const vel = fresh
      ? {
          x: 0.6 * prev.vel.x + (0.4 * (obs.center.x - prev.center.x)) / dt,
          y: 0.6 * prev.vel.y + (0.4 * (obs.center.y - prev.center.y)) / dt,
        }
      : { x: 0, y: 0 };
    // Learn costume color only while the dancers do not overlap.
    let color = prev.color ?? obs.color;
    if (apart && prev.color && obs.color) {
      color = prev.color.map((v, k) => v + COLOR_LEARN_RATE * (obs.color[k] - v));
    }
    return { center: obs.center, torso: obs.torso, vel, color, t };
  }
}

/** Mean RGB inside the central torso area; `image` is a small ImageData of the frame. */
export function sampleTorsoColor(image, landmarks) {
  const pts = [11, 12, 23, 24].map((i) => landmarks[i]);
  if (pts.some((p) => !p)) return null;
  const { width: w, height: h, data } = image;
  const cx = (pts.reduce((s, p) => s + p.x, 0) / 4) * w;
  const cy = (pts.reduce((s, p) => s + p.y, 0) / 4) * h;
  const r = Math.max(1, Math.round(0.2 * Math.abs((pts[2].y + pts[3].y - pts[0].y - pts[1].y) / 2) * h));
  const sum = [0, 0, 0];
  let n = 0;
  for (let y = Math.max(0, Math.round(cy) - r); y <= Math.min(h - 1, Math.round(cy) + r); y++) {
    for (let x = Math.max(0, Math.round(cx) - r); x <= Math.min(w - 1, Math.round(cx) + r); x++) {
      const o = (y * w + x) * 4;
      sum[0] += data[o];
      sum[1] += data[o + 1];
      sum[2] += data[o + 2];
      n++;
    }
  }
  return n ? sum.map((v) => v / n) : null;
}

/** Exchanges leader_* and follower_* values in analyzed rows, in place. */
export function swapRoles(rows) {
  for (const r of rows) {
    for (const key of Object.keys(r)) {
      if (!key.startsWith("leader_")) continue;
      const other = key.replace("leader_", "follower_");
      [r[key], r[other]] = [r[other], r[key]];
    }
  }
}
