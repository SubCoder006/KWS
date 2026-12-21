"use client";

import { useEffect, useRef } from "react";

/** Draws the recorded clip as a min/max waveform, scaled so quiet clips stay visible. */
export default function Waveform({ samples }: { samples: Float32Array | null }) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const g = canvas.getContext("2d");
    if (!g) return;
    g.scale(dpr, dpr);
    g.clearRect(0, 0, w, h);
    g.strokeStyle = getComputedStyle(canvas).color;
    g.lineWidth = 1;
    g.beginPath();
    if (!samples || samples.length === 0) {
      g.globalAlpha = 0.25;
      g.moveTo(0, h / 2);
      g.lineTo(w, h / 2);
      g.stroke();
      return;
    }
    let peak = 0.05;
    for (let i = 0; i < samples.length; i++) peak = Math.max(peak, Math.abs(samples[i]));
    const step = samples.length / w;
    for (let x = 0; x < w; x++) {
      const start = Math.floor(x * step);
      const end = Math.min(samples.length, Math.floor((x + 1) * step) + 1);
      let min = 1;
      let max = -1;
      for (let i = start; i < end; i++) {
        min = Math.min(min, samples[i]);
        max = Math.max(max, samples[i]);
      }
      g.moveTo(x + 0.5, h / 2 - (max / peak) * (h / 2) * 0.9);
      g.lineTo(x + 0.5, h / 2 - (min / peak) * (h / 2) * 0.9);
    }
    g.stroke();
  }, [samples]);

  return <canvas ref={ref} className="waveform" aria-label="Waveform of the recorded clip" />;
}
