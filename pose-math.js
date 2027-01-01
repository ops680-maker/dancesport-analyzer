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

function describePose(landmarks, aspect, color, zoneColors = null) {
  const iso = toIsotropic(landmarks, aspect);
  const upper = mid(iso[11], iso[12]);
  const middle = mid(iso[23], iso[24]);
  const hasKnees = Boolean(iso[25] && iso[26]);
  const lower = hasKnees
    ? mid(iso[25], iso[26])
    : { x: middle.x + (middle.x - upper.x) * 0.85, y: middle.y + (middle.y - upper.y) * 0.85 };
  const torso = Math.max(0.03, dist(upper, middle));
  const bodySpan = Math.max(torso * 1.4, dist(upper, lower));
  return {
    center: mid(upper, middle),
    upper,
    middle,
    lower,
    torso,
    bodySpan,
    color,
    zoneColors: Array.isArray(zoneColors) ? zoneColors : null,
  };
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
  const dh = Math.min(1, Math.min(dhRaw, 1 - dhRaw) * 4.8);
  const colorStrength = Math.min(s1, s2) * Math.min(v1, v2);
  const hsvDist = Math.min(
    1,
    0.45 * Math.abs(v1 - v2) + 0.55 * Math.abs(s1 - s2) + 0.85 * dh * Math.min(1, colorStrength * 2.8)
  );
  return Math.min(1, 0.35 * rgbDist + 0.65 * hsvDist);
}

function multiZoneColorDistance(zA, zB) {
  if (!Array.isArray(zA) || !Array.isArray(zB)) return null;
  // Weights: Upper (0.30), Middle (0.35), Lower skirt/trousers (0.35)
  const weights = [0.3, 0.35, 0.35];
  let wSum = 0;
  let dSum = 0;
  for (let i = 0; i < 3; i++) {
    const d = colorDistance(zA[i], zB[i]);
    if (d !== null) {
      dSum += d * weights[i];
      wSum += weights[i];
    }
  }
  return wSum > 0 ? dSum / wSum : null;
}

/**
 * Keeps each dancer in the same slot (0 = Leader, 1 = Follower) across frames
 * using predicted position, 3-zone (상·중·하) HSV+RGB costume signature, body scale, and couple cohesion.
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
   * Seeds a single manual click-to-track anchor point (normalized 0..1 video coords).
   * On the first matched frame, the tracker automatically learns the dancer's
   * 3-zone (upper/mid/lower) costume color distribution and body scale.
   */
  seedAnchor(slotIndex, normX, normY, aspect, t = 0, seedColor = null) {
    if (slotIndex !== 0 && slotIndex !== 1) return;
    const k = Number.isFinite(aspect) && aspect > 0 ? aspect : 1;
    this.slots[slotIndex] = {
      center: { x: normX * k, y: normY },
      torso: 0.16,
      bodySpan: null,
      vel: { x: 0, y: 0 },
      color: seedColor ? [...seedColor] : null,
      anchorColor: seedColor ? [...seedColor] : null,
      zoneColors: null,
      anchorZoneColors: null,
      t,
      manual: true,
    };
    this.lockedSlots[slotIndex] = true;
  }

  /**
   * Automatically picks which dancer slot (0=Leader, 1=Follower) a mid-analysis tap refers to.
   * Respects single-locked mode, prioritizes a currently lost/stale slot, and otherwise
   * scores costume color similarity + spatial proximity.
   */
  chooseReanchorSlot(normX, normY, aspect, t = 0, seedColor = null) {
    const [lock0, lock1] = this.lockedSlots;
    if (lock0 && !lock1) return 0;
    if (lock1 && !lock0) return 1;

    const [s0, s1] = this.slots;
    if (s0 && !s1) return 0;
    if (s1 && !s0) return 1;
    if (!s0 && !s1) return 0;

    // If one dancer was recently lost (>0.25s) while the other is actively tracked, snap the lost one
    const stale0 = t - s0.t > 0.25;
    const stale1 = t - s1.t > 0.25;
    if (stale0 && !stale1) return 0;
    if (stale1 && !stale0) return 1;

    const k = Number.isFinite(aspect) && aspect > 0 ? aspect : 1;
    const tap = { x: normX * k, y: normY };
    const score = (slot) => {
      const refT = Math.max(slot.torso || 0.16, 0.12);
      const spatial = Math.min(3.5, dist(slot.center, tap) / refT);
      const cDist = colorDistance(slot.anchorColor ?? slot.color, seedColor);
      return spatial + (cDist !== null ? cDist * 3.0 : 0);
    };
    return score(s0) <= score(s1) ? 0 : 1;
  }

  /**
   * Immediately snaps a dancer slot to a user-clicked/tapped location during live analysis.
   * Resets 3-zone costume signature so the next matched frame at the clicked spot re-learns cleanly.
   */
  reanchorAt(slotIndex, normX, normY, aspect, t = 0, seedColor = null) {
    if (slotIndex !== 0 && slotIndex !== 1) return;
    const prev = this.slots[slotIndex];
    const k = Number.isFinite(aspect) && aspect > 0 ? aspect : 1;
    const color = seedColor ? [...seedColor] : prev?.anchorColor ? [...prev.anchorColor] : null;
    this.slots[slotIndex] = {
      center: { x: normX * k, y: normY },
      torso: prev?.torso ?? 0.16,
      bodySpan: prev?.bodySpan ?? null,
      vel: { x: 0, y: 0 },
      color,
      anchorColor: color ? [...color] : null,
      zoneColors: null,
      anchorZoneColors: null,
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
    const lead = Math.min(gap, 0.10) * Math.exp(-gap * 2.5);
    return {
      x: slot.center.x + slot.vel.x * lead,
      y: slot.center.y + slot.vel.y * lead,
    };
  }

  _slotColorDist(slot, obs) {
    const dZoneAnchor = multiZoneColorDistance(slot.anchorZoneColors, obs.zoneColors);
    const dZoneEma = multiZoneColorDistance(slot.zoneColors, obs.zoneColors);
    const dZone =
      dZoneAnchor !== null && dZoneEma !== null
        ? 0.65 * dZoneAnchor + 0.35 * dZoneEma
        : dZoneAnchor ?? dZoneEma;

    const dTorsoAnchor = colorDistance(slot.anchorColor, obs.color);
    const dTorsoEma = colorDistance(slot.color, obs.color);
    const dTorso =
      dTorsoAnchor !== null && dTorsoEma !== null
        ? 0.65 * dTorsoAnchor + 0.35 * dTorsoEma
        : dTorsoAnchor ?? dTorsoEma;

    if (dZone !== null && dTorso !== null) {
      return Math.max(0.55 * dZone + 0.45 * dTorso, 0.85 * dTorso);
    }
    return dZone ?? dTorso;
  }

  _withinGate(slot, obs, t, partnerSlot = null) {
    const gap = Math.max(0, t - slot.t);
    const refTorso = Math.max(slot.torso, obs.torso, 0.11);

    // 1) Hard costume color distribution gate (upper/mid/lower + torso HSV+RGB)
    const cDist = this._slotColorDist(slot, obs);
    if (cDist !== null && cDist > MAX_COLOR_GATE) return false;

    // 2) Learned body-scale consistency gate (rejects distant spectators or close passersby)
    if (!slot.manual && slot.bodySpan && obs.bodySpan) {
      const ratio = obs.bodySpan / slot.bodySpan;
      if (ratio < 0.55 || ratio > 1.85) return false;
    }

    // 3) Spatial kinematic gate around predicted position
    const maxTorsoRatio = slot.manual ? 2.2 : Math.min(3.4, 1.9 + gap * 1.25);
    if (dist(this._predictedCenter(slot, t), obs.center) <= refTorso * maxTorsoRatio) return true;

    // 4) Partner-assisted reacquisition after brief occlusion behind partner
    if (partnerSlot && t - partnerSlot.t < 0.25 && gap > 0.08) {
      const nearPartner = dist(partnerSlot.center, obs.center) <= refTorso * 2.1;
      if (nearPartner && (cDist === null || cDist <= MAX_COLOR_GATE * 0.85)) return true;
    }
    return false;
  }

  cost(slot, obs, t) {
    const gap = Math.max(0, t - slot.t);
    const trust = slot.manual ? 2.0 : 1 / (1 + 1.8 * gap);
    const refTorso = Math.max(slot.torso, obs.torso, 0.1);
    const position =
      Math.min(MAX_POSITION_COST, dist(this._predictedCenter(slot, t), obs.center) / refTorso) * trust;
    const cDist = this._slotColorDist(slot, obs);
    const scalePenalty =
      !slot.manual && slot.bodySpan && obs.bodySpan
        ? Math.min(1.5, Math.abs(Math.log(obs.bodySpan / slot.bodySpan)) * 1.4)
        : 0;
    return position + (cDist ?? 0) * COLOR_WEIGHT + scalePenalty;
  }

  /**
   * @param poses      MediaPipe landmark arrays (any order, up to 6 people)
   * @param t          time in seconds
   * @param aspect     frame width / height
   * @param colors     optional torso color [r,g,b] (or null) per pose
   * @param zoneColors optional 3-zone colors [[top,mid,bot], ...] per pose
   * @returns [leaderPose|null, followerPose|null]
   */
  assign(poses, t, aspect, colors = [], zoneColors = []) {
    const seen = poses.slice(0, 6).map((pose, i) => ({
      pose,
      ...describePose(pose, aspect, colors[i] ?? null, zoneColors[i] ?? null),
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
        const cand0 = seen.filter((obs) => this._withinGate(s0, obs, t, s1));
        const cand1 = seen.filter((obs) => this._withinGate(s1, obs, t, s0));
        let bestCost = Infinity;
        let bestPair = [null, null];
        for (const a of cand0) {
          for (const b of cand1) {
            if (a === b) continue;
            const refT = Math.max(a.torso, b.torso, 0.12);
            const coupleDist = dist(a.center, b.center) / refT;
            const cohesionPenalty = coupleDist > 2.6 ? (coupleDist - 2.6) * 2.5 : 0;
            const total = this.cost(s0, a, t) + this.cost(s1, b, t) + cohesionPenalty;
            if (total < bestCost) {
              bestCost = total;
              bestPair = [a, b];
            }
          }
        }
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
      const anchorZoneColors = obs.zoneColors ?? prev?.anchorZoneColors ?? null;
      return {
        center: obs.center,
        torso: obs.torso,
        bodySpan: obs.bodySpan,
        vel: { x: 0, y: 0 },
        color: obs.color ?? anchorColor,
        anchorColor,
        zoneColors: anchorZoneColors,
        anchorZoneColors,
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
    let color = prev.color ?? obs.color;
    if (apart && prev.color && obs.color) {
      color = prev.color.map((v, k) => v + COLOR_LEARN_RATE * (obs.color[k] - v));
    }
    let zoneColors = prev.zoneColors ?? obs.zoneColors;
    if (apart && prev.zoneColors && obs.zoneColors) {
      zoneColors = prev.zoneColors.map((zc, idx) =>
        zc && obs.zoneColors[idx]
          ? zc.map((v, k) => v + COLOR_LEARN_RATE * (obs.zoneColors[idx][k] - v))
          : zc ?? obs.zoneColors[idx]
      );
    }
    const anchorColor = prev.anchorColor ?? (apart ? obs.color : null);
    const anchorZoneColors = prev.anchorZoneColors ?? (apart ? obs.zoneColors : null);
    const bodySpan = prev.bodySpan ? 0.94 * prev.bodySpan + 0.06 * obs.bodySpan : obs.bodySpan;
    return {
      center: obs.center,
      torso: obs.torso,
      bodySpan,
      vel,
      color,
      anchorColor,
      zoneColors,
      anchorZoneColors,
      t,
      manual: false,
    };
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

/** Sample 3-zone [upper, middle, lower] costume RGB colors from a MediaPipe pose. */
export function sampleZoneColors(image, landmarks) {
  if (!image || !image.data || !landmarks) return [null, null, null];
  const shL = landmarks[11];
  const shR = landmarks[12];
  const hpL = landmarks[23];
  const hpR = landmarks[24];
  if (!shL || !shR || !hpL || !hpR) return [null, null, null];
  const upper = mid(shL, shR);
  const middle = mid(hpL, hpR);
  const knL = landmarks[25];
  const knR = landmarks[26];
  const lower =
    knL && knR
      ? mid(knL, knR)
      : { x: middle.x + (middle.x - upper.x) * 0.8, y: Math.min(0.98, middle.y + (middle.y - upper.y) * 0.8) };
  return [
    samplePointColor(image, upper.x, upper.y),
    samplePointColor(image, middle.x, middle.y),
    samplePointColor(image, lower.x, lower.y),
  ];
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
