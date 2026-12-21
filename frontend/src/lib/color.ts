// Maps a probability (0..1) onto a red -> orange -> yellow -> light green -> green scale.
// Hue stops are [probability, hue in degrees]; hues between stops are interpolated.
const STOPS: [number, number][] = [
  [0, 2], // red
  [0.2, 24], // orange
  [0.4, 48], // yellow-orange
  [0.6, 88], // light green
  [0.8, 130], // green
  [1, 145], // deep green
];

function hueFor(p: number): number {
  const x = Math.min(1, Math.max(0, p));
  for (let i = 1; i < STOPS.length; i++) {
    const [p1, h1] = STOPS[i];
    if (x <= p1) {
      const [p0, h0] = STOPS[i - 1];
      return h0 + ((x - p0) / (p1 - p0)) * (h1 - h0);
    }
  }
  return STOPS[STOPS.length - 1][1];
}

export function probColor(p: number): string {
  return `hsl(${hueFor(p).toFixed(0)} 78% 52%)`;
}

export function probColorSoft(p: number, alpha = 0.16): string {
  return `hsl(${hueFor(p).toFixed(0)} 78% 52% / ${alpha})`;
}
