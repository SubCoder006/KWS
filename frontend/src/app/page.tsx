"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import About from "@/components/About";
import History, { type HistoryItem } from "@/components/History";
import ProbabilityBars from "@/components/ProbabilityBars";
import StatusBanner from "@/components/StatusBanner";
import Waveform from "@/components/Waveform";
import { getHealth, predict, prettyLabel, reloadModel, type Health, type Prediction } from "@/lib/api";
import { decodeAudioFile, encodeWav, recordClip } from "@/lib/audio";
import { probColor } from "@/lib/color";
import { errorMessage } from "@/lib/errors";

const RECORD_MS = 2000; // the backend picks the loudest 1 s window from this
const DEFAULT_WORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"];
const MAX_HISTORY = 8;

type Phase = "idle" | "recording" | "processing";

export default function Home() {
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);
  const [phase, setPhase] = useState<Phase>("idle");
  const [level, setLevel] = useState(0);
  const [samples, setSamples] = useState<Float32Array | null>(null);
  const [result, setResult] = useState<Prediction | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);

  // Poll the backend so the banner reflects whether it (and a model) is up.
  useEffect(() => {
    let active = true;
    const poll = () => {
      getHealth()
        .then((h) => {
          if (!active) return;
          setHealth(h);
          setOffline(false);
        })
        .catch(() => {
          if (active) setOffline(true);
        });
    };
    poll();
    const id = setInterval(poll, 5000);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, []);

  const handleReload = useCallback(async () => {
    try {
      setHealth(await reloadModel());
      setOffline(false);
    } catch {
      setOffline(true);
    }
  }, []);

  const classify = useCallback(async (clip: Float32Array) => {
    setSamples(clip);
    setPhase("processing");
    try {
      const prediction = await predict(encodeWav(clip));
      setResult(prediction);
      setHistory((h) =>
        [
          { id: Date.now(), label: prediction.label, confidence: prediction.confidence, confident: prediction.is_confident, at: Date.now() },
          ...h,
        ].slice(0, MAX_HISTORY),
      );
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setPhase("idle");
    }
  }, []);

  // The previous result stays on screen (dimmed) while recording, so the bars can
  // slide to their new order when the next prediction arrives.
  const startRecording = useCallback(async () => {
    if (phase !== "idle") return;
    setError(null);
    setPhase("recording");
    try {
      const clip = await recordClip(RECORD_MS, setLevel);
      await classify(clip);
    } catch (err) {
      setError(errorMessage(err));
      setPhase("idle");
    }
  }, [phase, classify]);

  const handleFile = useCallback(
    async (event: React.ChangeEvent<HTMLInputElement>) => {
      const file = event.target.files?.[0];
      event.target.value = "";
      if (!file || phase !== "idle") return;
      setError(null);
      try {
        await classify(await decodeAudioFile(file));
      } catch (err) {
        setError(err instanceof Error ? `Could not read that audio file: ${err.message}` : "Could not read that audio file.");
      }
    },
    [phase, classify],
  );

  // Space bar = record (unless focus is on a control that already handles Space).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target;
      if (e.code !== "Space" || e.repeat) return;
      if (target instanceof HTMLButtonElement || target instanceof HTMLInputElement) return;
      e.preventDefault();
      void startRecording();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [startRecording]);

  const words = health?.labels?.filter((l) => !l.startsWith("_")) ?? DEFAULT_WORDS;
  const busy = phase !== "idle";
  const ready = !offline && health?.model_loaded === true;

  return (
    <main className="shell">
      <header>
        <h1 className="brand">KWS Classifier</h1>
        <p className="sub">Keyword spotting: say one word and a neural network tells you which one it heard.</p>
      </header>

      <StatusBanner health={health} offline={offline} onReload={handleReload} />

      <Link className="cta" href="/record">
        <span>
          <b>Some words wrong?</b> Record your own voice to train a more accurate model
        </span>
        <span aria-hidden="true">→</span>
      </Link>

      <section className="card stage">
        <div className="chips" aria-label="Words the model knows">
          {words.map((w) => (
            <span key={w} className={`chip${result?.label === w && !busy ? " active" : ""}`}>
              {w}
            </span>
          ))}
        </div>

        <button
          className={`mic${phase === "recording" ? " live" : ""}`}
          onClick={() => void startRecording()}
          disabled={busy || !ready}
          aria-label={phase === "recording" ? "Listening" : "Start recording"}
        >
          <span className="mic-ring" style={{ transform: `scale(${1 + level * 0.6})` }} />
          <svg viewBox="0 0 24 24" width="40" height="40" aria-hidden="true">
            <path
              fill="currentColor"
              d="M12 15a3 3 0 0 0 3-3V6a3 3 0 1 0-6 0v6a3 3 0 0 0 3 3Zm5-3a5 5 0 0 1-10 0H5a7 7 0 0 0 6 6.92V22h2v-3.08A7 7 0 0 0 19 12h-2Z"
            />
          </svg>
        </button>

        <p className="hint" aria-live="polite">
          {phase === "recording" && "Listening… say a word now"}
          {phase === "processing" && "Thinking…"}
          {phase === "idle" && (ready ? "Click the mic or press Space, then say a word" : "Waiting for the backend…")}
        </p>

        {phase === "recording" && (
          <div className="progress" aria-hidden="true">
            <span style={{ animationDuration: `${RECORD_MS}ms` }} />
          </div>
        )}

        <Waveform samples={samples} />

        <label className="upload">
          or test with an audio file
          <input type="file" accept="audio/*" onChange={handleFile} disabled={busy || !ready} />
        </label>
      </section>

      {error && (
        <div className="banner error" role="alert">
          {error}
        </div>
      )}

      {result && (
        <section className={`card result${busy ? " stale" : ""}`}>
          <div className="answer">
            <span className={`word${result.is_confident ? "" : " unsure"}`}>{prettyLabel(result.label)}</span>
            <span className="conf" style={{ color: probColor(result.confidence) }}>
              {(result.confidence * 100).toFixed(1)}% confident
            </span>
          </div>
          {!result.is_confident && <p className="note">Not sure about that one. Try again, a little closer to the mic.</p>}
          {!result.trained && <p className="note">This is the untrained demo model, so this answer is random.</p>}
          <ProbabilityBars probs={result.probs} />
          <p className="meta">Inference took {result.inference_ms} ms on the server</p>
        </section>
      )}

      {history.length > 0 && <History items={history} onClear={() => setHistory([])} />}

      <About arch={health?.arch} />
    </main>
  );
}
