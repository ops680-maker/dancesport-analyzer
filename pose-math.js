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
  }

  swap() {
    this.slots.reverse();
  }

  cost(slot, obs, t) {
    const gap = Math.max(0, t - slot.t);
    const lead = Math.min(gap, 0.1);
    const predicted = {
      x: slot.center.x + slot.vel.x * lead,
      y: slot.center.y + slot.vel.y * lead,
    };
    // The longer a dancer was hidden, the less their last position tells us.
    const trust = 1 / (1 + 2 * gap);
    const position =
      Math.min(MAX_POSITION_COST, dist(predicted, obs.center) / Math.max(slot.torso, obs.torso)) * trust;
    return position + (colorDistance(slot.color, obs.color) ?? 0) * COLOR_WEIGHT;
  }

  /**
   * @param poses  MediaPipe landmark arrays (any order)
   * @param t      time in seconds
   * @param aspect frame width / height
   * @param colors optional costume color [r,g,b] (or null) per pose
   * @returns [leaderPose|null, followerPose|null]
   */
  assign(poses, t, aspect, colors = []) {
    const seen = poses.slice(0, 2).map((pose, i) => ({
      pose,
      ...describePose(pose, aspect, colors[i] ?? null),
    }));
    if (!seen.length) return [null, null];

    const [s0, s1] = this.slots;
    let order; // order[slot] = observation or null
    if (seen.length === 2) {
      const [a, b] = seen;
      if (!s0 && !s1) {
        order = a.center.x <= b.center.x ? [a, b] : [b, a];
      } else {
        const c = (slot, obs) => (slot ? this.cost(slot, obs, t) : 0);
        order = c(s0, a) + c(s1, b) <= c(s0, b) + c(s1, a) ? [a, b] : [b, a];
      }
    } else {
      const a = seen[0];
      order = s0 && s1 && this.cost(s1, a, t) < this.cost(s0, a, t) ? [null, a] : [a, null];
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
    if (!prev) {
      return { center: obs.center, torso: obs.torso, vel: { x: 0, y: 0 }, color: obs.color, t };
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
