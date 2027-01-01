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

const COLOR_WEIGHT = 5.5;
const COLOR_LEARN_RATE = 0.04;
const MAX_POSITION_COST = 2.4;
const MAX_COLOR_GATE = 0.38; // Reject candidates with clearly different costume colors

function describePose(landmarks, aspect, color) {
  const iso = toIsotropic(landmarks, aspect);
  const shoulder = mid(iso[11], iso[12]);
  const hip = mid(iso[23], iso[24]);
  return { center: mid(shoulder, hip), torso: Math.max(0.03, dist(shoulder, hip)), color };
}

function rgbToHsv(r, g, b) {
  const rn = r / 255;
  const gn = g / 255;
  const bn = b / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const d = max - min;
  let h = 0;
  if (d > 1e-5) {
    if (max === rn) h = ((gn - bn) / d) % 6;
    else if (max === gn) h = (bn - rn) / d + 2;
    else h = (rn - gn) / d + 4;
    h /= 6;
    if (h < 0) h += 1;
  }
  const s = max > 1e-5 ? d / max : 0;
  return [h, s, max];
}

/**
 * Lighting-robust costume color distance in [0, 1].
 * Distinguishes black suits, white dresses, yellow/red/blue gowns accurately under ballroom lighting.
 */
export function colorDistance(a, b) {
  if (!a || !b) return null;
  const rgbDist = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) / 441.7;
  const [h1, s1, v1] = rgbToHsv(a[0], a[1], a[2]);
  const [h2, s2, v2] = rgbToHsv(b[0], b[1], b[2]);
  const dhRaw = Math.abs(h1 - h2);
  // Sharpen hue separation: >= 55 deg hue shift on saturated gowns clearly indicates a different costume
  const dh = Math.min(1, Math.min(dhRaw, 1 - dhRaw) * 4.8);
  const colorStrength = Math.min(s1, s2) * Math.min(v1, v2);
  const hsvDist = Math.min(
    1,
    0.45 * Math.abs(v1 - v2) + 0.55 * Math.abs(s1 - s2) + 0.85 * dh * Math.min(1, colorStrength * 2.8)
  );
  return Math.min(1, 0.35 * rgbDist + 0.65 * hsvDist);
}

/**
 * Keeps each dancer in the same slot (0 = Leader, 1 = Follower) across frames
 * using predicted position, HSV+RGB costume signature, and couple cohesion.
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
   * and optional click-time costume RGB color so the tracker locks ONLY onto the chosen dancer(s).
   */
  seedAnchor(slotIndex, normX, normY, aspect, t = 0, seedColor = null) {
    if (slotIndex !== 0 && slotIndex !== 1) return;
    const k = Number.isFinite(aspect) && aspect > 0 ? aspect : 1;
    this.slots[slotIndex] = {
      center: { x: normX * k, y: normY },
      torso: 0.16,
      vel: { x: 0, y: 0 },
      color: seedColor ? [...seedColor] : null,
      anchorColor: seedColor ? [...seedColor] : null,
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
    // Damped lead: trust velocity only over short intervals so brief occlusions don't fly off-screen
    const lead = Math.min(gap, 0.10) * Math.exp(-gap * 2.5);
    return {
      x: slot.center.x + slot.vel.x * lead,
      y: slot.center.y + slot.vel.y * lead,
    };
  }

  _slotColorDist(slot, obs) {
    const dAnchor = colorDistance(slot.anchorColor, obs.color);
    const dEma = colorDistance(slot.color, obs.color);
    if (dAnchor !== null && dEma !== null) return 0.65 * dAnchor + 0.35 * dEma;
    return dAnchor ?? dEma;
  }

  _withinGate(slot, obs, t, partnerSlot = null) {
    const gap = Math.max(0, t - slot.t);
    const refTorso = Math.max(slot.torso, obs.torso, 0.11);
    // Hard costume color gate prevents jumping to a differently dressed passing couple
    const cDist = this._slotColorDist(slot, obs);
    if (cDist !== null && cDist > MAX_COLOR_GATE) return false;

    const maxTorsoRatio = slot.manual ? 2.2 : Math.min(3.2, 1.85 + gap * 1.15);
    const nearSelf = dist(this._predictedCenter(slot, t), obs.center) <= refTorso * maxTorsoRatio;
    if (nearSelf) return true;

    // Partner-assisted reacquisition: if occluded behind partner during a turn, allow reacquiring right beside partner
    if (partnerSlot && t - partnerSlot.t < 0.25 && gap > 0.08) {
      const nearPartner = dist(partnerSlot.center, obs.center) <= refTorso * 2.0;
      if (nearPartner && (cDist === null || cDist <= MAX_COLOR_GATE * 0.85)) return true;
    }
    return false;
  }

  cost(slot, obs, t) {
    const gap = Math.max(0, t - slot.t);
    const predicted = this._predictedCenter(slot, t);
    const trust = slot.manual ? 2.0 : 1 / (1 + 1.8 * gap);
    const position =
      Math.min(MAX_POSITION_COST, dist(predicted, obs.center) / Math.max(slot.torso, obs.torso, 0.1)) * trust;
    const cDist = this._slotColorDist(slot, obs);
    return position + (cDist ?? 0) * COLOR_WEIGHT;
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
      if (lock0 && !lock1) {
        let best = null;
        let bestCost = Infinity;
        for (const obs of seen) {
          if (!this._withinGate(s0, obs, t, null)) continue;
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
          if (!this._withinGate(s1, obs, t, null)) continue;
          const c = this.cost(s1, obs, t);
          if (c < bestCost) {
            bestCost = c;
            best = obs;
          }
        }
        order = [null, best];
      } else {
        // Both Leader and Follower are manually locked
        const cand0 = seen.filter((obs) => this._withinGate(s0, obs, t, s1));
        const cand1 = seen.filter((obs) => this._withinGate(s1, obs, t, s0));
        let bestCost = Infinity;
        let bestPair = [null, null];
        for (const a of cand0) {
          for (const b of cand1) {
            if (a === b) continue;
            const refT = Math.max(a.torso, b.torso, 0.12);
            const coupleDist = dist(a.center, b.center) / refT;
            // Couple cohesion: penalize pairs split across two different couples on the floor
            const cohesionPenalty = coupleDist > 2.6 ? (coupleDist - 2.6) * 2.5 : 0;
            const total = this.cost(s0, a, t) + this.cost(s1, b, t) + cohesionPenalty;
            if (total < bestCost) {
              bestCost = total;
              bestPair = [a, b];
            }
          }
        }
        // Single-partner fallback when one partner is temporarily occluded behind the other
        if (!bestPair[0] && !bestPair[1]) {
          const best0 = cand0.length
            ? cand0.reduce((p, q) => (this.cost(s0, p, t) <= this.cost(s0, q, t) ? p : q))
            : null;
          const best1 = cand1.length
            ? cand1.reduce((p, q) => (this.cost(s1, p, t) <= this.cost(s1, q, t) ? p : q))
            : null;
          if (best0 && best1 && best0 !== best1) {
            bestPair = [best0, best1];
          } else if (best0 && best1 && best0 === best1) {
            bestPair = this.cost(s0, best0, t) <= this.cost(s1, best1, t) ? [best0, null] : [null, best1];
          } else {
            bestPair = [best0, best1];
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
      const anchorColor = prev?.anchorColor ?? obs.color;
      return {
        center: obs.center,
        torso: obs.torso,
        vel: { x: 0, y: 0 },
        color: obs.color ?? anchorColor,
        anchorColor,
        t,
        manual: false,
      };
    }
    const dt = t - prev.t;
    const fresh = dt > 0 && dt < 0.25;
    const vel = fresh
      ? {
          x: 0.6 * prev.vel.x + (0.4 * (obs.center.x - prev.center.x)) / dt,
          y: 0.6 * prev.vel.y + (0.4 * (obs.center.y - prev.center.y)) / dt,
        }
      : { x: 0, y: 0 };
    // Preserve immutable anchorColor; gently update EMA color only when dancers are clearly separated
    let color = prev.color ?? obs.color;
    if (apart && prev.color && obs.color) {
      color = prev.color.map((v, k) => v + COLOR_LEARN_RATE * (obs.color[k] - v));
    }
    const anchorColor = prev.anchorColor ?? (apart ? obs.color : null);
    return { center: obs.center, torso: obs.torso, vel, color, anchorColor, t, manual: false };
  }
}

/** Mean RGB inside a small patch around a normalized (0..1) click point on `image`. */
export function samplePointColor(image, normX, normY) {
  if (!image || !image.data) return null;
  const { width: w, height: h, data } = image;
  const cx = Math.max(0, Math.min(w - 1, Math.round(normX * w)));
  const cy = Math.max(0, Math.min(h - 1, Math.round(normY * h)));
  const r = Math.max(2, Math.round(Math.min(w, h) * 0.03));
  const sum = [0, 0, 0];
  let n = 0;
  for (let y = Math.max(0, cy - r); y <= Math.min(h - 1, cy + r); y++) {
    for (let x = Math.max(0, cx - r); x <= Math.min(w - 1, cx + r); x++) {
      const o = (y * w + x) * 4;
      sum[0] += data[o];
      sum[1] += data[o + 1];
      sum[2] += data[o + 2];
      n++;
    }
  }
  return n ? sum.map((v) => v / n) : null;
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
