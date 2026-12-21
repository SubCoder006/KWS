// Browser audio helpers: record raw PCM, resample to 16 kHz, encode as WAV.
// The backend model expects 16 kHz mono; doing the conversion here keeps uploads small.

export const TARGET_SR = 16000;

/** Resample mono samples to 16 kHz using the browser's built-in resampler. */
export async function resampleTo16k(samples: Float32Array, srcRate: number): Promise<Float32Array> {
  if (srcRate === TARGET_SR) return samples;
  const length = Math.ceil((samples.length * TARGET_SR) / srcRate);
  const ctx = new OfflineAudioContext(1, length, TARGET_SR);
  const buffer = ctx.createBuffer(1, samples.length, srcRate);
  buffer.getChannelData(0).set(samples);
  const source = ctx.createBufferSource();
  source.buffer = buffer;
  source.connect(ctx.destination);
  source.start();
  const rendered = await ctx.startRendering();
  return rendered.getChannelData(0).slice();
}

/** Encode mono float samples as a 16-bit PCM WAV file. */
export function encodeWav(samples: Float32Array, sampleRate = TARGET_SR): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeText = (offset: number, text: string) => {
    for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i));
  };
  writeText(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeText(8, "WAVE");
  writeText(12, "fmt ");
  view.setUint32(16, 16, true); // fmt chunk size
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeText(36, "data");
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

function concat(chunks: Float32Array[], total: number): Float32Array {
  const out = new Float32Array(total);
  let pos = 0;
  for (const chunk of chunks) {
    out.set(chunk, pos);
    pos += chunk.length;
  }
  return out;
}

/**
 * Record `durationMs` of microphone audio and return it as 16 kHz mono samples.
 * `onLevel` receives the current loudness (0..1) for a live meter.
 */
export async function recordClip(durationMs: number, onLevel: (level: number) => void): Promise<Float32Array> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("This browser cannot access the microphone (it needs https:// or localhost).");
  }
  // Turn the browser's voice processing off so the audio looks like the training data.
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  });
  const ctx = new AudioContext();
  try {
    await ctx.audioWorklet.addModule("/pcm-recorder.js");
    const source = ctx.createMediaStreamSource(stream);
    const node = new AudioWorkletNode(ctx, "pcm-recorder");
    const mute = ctx.createGain();
    mute.gain.value = 0; // keeps the graph "pulled" without playing the mic back
    source.connect(node);
    node.connect(mute).connect(ctx.destination);

    const needed = Math.round((durationMs / 1000) * ctx.sampleRate);
    const chunks: Float32Array[] = [];
    let total = 0;
    await new Promise<void>((resolve) => {
      node.port.onmessage = (event: MessageEvent<Float32Array>) => {
        const chunk = event.data;
        chunks.push(chunk);
        total += chunk.length;
        let sum = 0;
        for (let i = 0; i < chunk.length; i++) sum += chunk[i] * chunk[i];
        onLevel(Math.min(1, Math.sqrt(sum / chunk.length) * 6));
        if (total >= needed) resolve();
      };
    });
    node.port.onmessage = null;
    const samples = concat(chunks, total).subarray(0, needed);
    return await resampleTo16k(samples, ctx.sampleRate);
  } finally {
    stream.getTracks().forEach((track) => track.stop());
    await ctx.close();
    onLevel(0);
  }
}

/** Decode an uploaded audio file (wav/mp3/ogg/...) to 16 kHz mono samples. */
export async function decodeAudioFile(file: File): Promise<Float32Array> {
  const ctx = new AudioContext();
  try {
    const decoded = await ctx.decodeAudioData(await file.arrayBuffer());
    const mono = new Float32Array(decoded.length);
    for (let c = 0; c < decoded.numberOfChannels; c++) {
      const data = decoded.getChannelData(c);
      for (let i = 0; i < data.length; i++) mono[i] += data[i] / decoded.numberOfChannels;
    }
    return await resampleTo16k(mono, decoded.sampleRate);
  } finally {
    await ctx.close();
  }
}
