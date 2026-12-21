"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { deleteLastSample, getSamples, prettyLabel, SAMPLE_WORDS, uploadSample } from "@/lib/api";
import { encodeWav, recordClip } from "@/lib/audio";
import { errorMessage } from "@/lib/errors";

const RECORD_MS = 2000; // the backend keeps the loudest 1 s window
const TARGET = 30; // clips per word to aim for

type Phase = "idle" | "recording" | "saving";

export default function RecordPage() {
  const [counts, setCounts] = useState<Record<string, number>>({});
  const [folder, setFolder] = useState<string | null>(null);
  const [offline, setOffline] = useState(false);
  const [selected, setSelected] = useState("yes");
  const [phase, setPhase] = useState<Phase>("idle");
  const [level, setLevel] = useState(0);
  const [saved, setSaved] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    getSamples()
      .then((r) => {
        if (!active) return;
        setCounts(r.counts);
        setFolder(r.folder);
      })
      .catch(() => {
        if (active) setOffline(true);
      });
    return () => {
      active = false;
    };
  }, []);

  const record = useCallback(async () => {
    if (phase !== "idle") return;
    setError(null);
    setSaved(null);
    setPhase("recording");
    try {
      const clip = await recordClip(RECORD_MS, setLevel);
      setPhase("saving");
      const count = await uploadSample(selected, encodeWav(clip));
      setCounts((c) => ({ ...c, [selected]: count }));
      setSaved(`Saved "${prettyLabel(selected)}" (${count} so far)`);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setPhase("idle");
    }
  }, [phase, selected]);

  const undo = useCallback(async () => {
    if (phase !== "idle") return;
    setError(null);
    try {
      const count = await deleteLastSample(selected);
      setCounts((c) => ({ ...c, [selected]: count }));
      setSaved(`Removed the last "${prettyLabel(selected)}" clip (${count} left)`);
    } catch (err) {
      setError(errorMessage(err));
    }
  }, [phase, selected]);

  // Space bar = record (unless focus is on a control that already handles Space).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code !== "Space" || e.repeat) return;
      if (e.target instanceof HTMLButtonElement || e.target instanceof HTMLInputElement) return;
      e.preventDefault();
      void record();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [record]);

  const total = SAMPLE_WORDS.reduce((sum, w) => sum + (counts[w] ?? 0), 0);
  const current = counts[selected] ?? 0;
  const busy = phase !== "idle";

  return (
    <main className="shell">
      <header>
        <Link className="back" href="/">
          ← Back to classifier
        </Link>
        <h1 className="brand">Record your voice</h1>
        <p className="sub">
          The model is trained on thousands of other people. A few dozen clips of <em>you</em>, saying the words it gets
          wrong, are the quickest way to make it better for your voice and your microphone.
        </p>
      </header>

      {offline && (
        <div className="banner error" role="status">
          <strong>Backend offline.</strong> Start it with <code>uvicorn app:app --port 8000</code> in the <code>backend</code> folder.
        </div>
      )}

      <section className="card tips">
        <h2>How to record</h2>
        <ul>
          <li>Pick a word, press the mic (or Space) and say it once, clearly and naturally.</li>
          <li>Use the same room and microphone you will really use.</li>
          <li>Vary it a little: closer and further away, faster and slower, calm and loud.</li>
          <li>
            Aim for <b>{TARGET}+ clips per word</b>, and 50+ for the words that fail most (for you: <b>yes</b>).
          </li>
          <li>
            <b>Silence</b> = just record the quiet room (or normal background noise) so the model does not mistake it for a word.
          </li>
        </ul>
      </section>

      <section className="card stage">
        <div className="tiles" role="radiogroup" aria-label="Word to record">
          {SAMPLE_WORDS.map((w) => {
            const n = counts[w] ?? 0;
            return (
              <button
                key={w}
                role="radio"
                aria-checked={selected === w}
                className={`tile${selected === w ? " selected" : ""}${n >= TARGET ? " done" : ""}`}
                onClick={() => setSelected(w)}
                disabled={busy}
              >
                <span className="tile-word">{prettyLabel(w)}</span>
                <span className="tile-count">
                  {n}/{TARGET}
                </span>
                <span className="tile-bar">
                  <span style={{ width: `${Math.min(100, (n / TARGET) * 100)}%` }} />
                </span>
              </button>
            );
          })}
        </div>

        <button
          className={`mic${phase === "recording" ? " live" : ""}`}
          onClick={() => void record()}
          disabled={busy || offline}
          aria-label={phase === "recording" ? "Recording" : `Record the word ${prettyLabel(selected)}`}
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
          {phase === "recording" && (selected === "_silence_" ? "Recording the room… stay quiet" : `Say “${selected}” now`)}
          {phase === "saving" && "Saving…"}
          {phase === "idle" &&
            (selected === "_silence_"
              ? `Click the mic and stay quiet (${current} clips so far)`
              : `Click the mic and say “${selected}” (${current} of ${TARGET} so far)`)}
        </p>

        {phase === "recording" && (
          <div className="progress" aria-hidden="true">
            <span style={{ animationDuration: `${RECORD_MS}ms` }} />
          </div>
        )}

        {saved && <p className="saved">✓ {saved}</p>}
        {error && (
          <div className="banner error" role="alert">
            {error}
          </div>
        )}

        <button className="link subtle" onClick={() => void undo()} disabled={busy || current === 0}>
          Undo last “{prettyLabel(selected)}”
        </button>
      </section>

      <section className="card tips">
        <h2>
          Next step · {total} clip{total === 1 ? "" : "s"} recorded
        </h2>
        <ol>
          <li>
            Zip the folder <code>{folder ?? "backend/my_voice"}</code> as <code>my_voice.zip</code>.
          </li>
          <li>
            Upload it to Colab next to <code>kws-app.zip</code> and run the &quot;train with your voice&quot; cell of the notebook.
          </li>
          <li>
            Replace <code>backend/models/kws_model.pt</code> with the new model and reload it on the main page.
          </li>
        </ol>
      </section>
    </main>
  );
}
