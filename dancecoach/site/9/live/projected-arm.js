// Apparent vertical wrist displacement in units of this arm's projected length.
export function projectedArmRise(points, side, width, height) {
  const joints = ['shoulder', 'elbow', 'wrist'].map(joint => points[side + '_' + joint]);
  if (!(width > 0 && height > 0) || joints.some(p => !Array.isArray(p) || p.length !== 2 ||
      !p.every(v => Number.isFinite(v) && v >= 0 && v <= 1))) return null;
  const [shoulder, elbow, wrist] = joints;
  const distance = (a, b) => Math.hypot((a[0]-b[0])*width, (a[1]-b[1])*height);
  const upper = distance(shoulder, elbow), forearm = distance(elbow, wrist);
  if (Math.min(upper, forearm) < 2) return null;
  return (shoulder[1]-wrist[1])*height/(upper+forearm);
}
