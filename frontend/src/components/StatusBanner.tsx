import { API_URL, type Health } from "@/lib/api";

interface Props {
  health: Health | null;
  offline: boolean;
  onReload: () => void;
}

/** One line telling the user whether the backend/model is ready, and what to do if not. */
export default function StatusBanner({ health, offline, onReload }: Props) {
  if (offline) {
    return (
      <div className="banner error" role="status">
        <strong>Backend offline.</strong> Couldn&apos;t reach {API_URL}. Start it with{" "}
        <code>uvicorn app:app --port 8000</code> inside the <code>backend</code> folder.
      </div>
    );
  }
  if (!health) return <div className="banner" role="status">Connecting to backend…</div>;
  if (!health.model_loaded) {
    return (
      <div className="banner error" role="status">
        <strong>No model loaded.</strong> {health.detail}{" "}
        <button className="link" onClick={onReload}>Reload</button>
      </div>
    );
  }
  if (health.trained === false) {
    return (
      <div className="banner warn" role="status">
        <strong>Demo model (untrained).</strong> Predictions are random. Train in Colab, copy{" "}
        <code>kws_model.pt</code> into <code>backend/models/</code>, then{" "}
        <button className="link" onClick={onReload}>reload the model</button>.
      </div>
    );
  }
  return (
    <div className="banner ok" role="status">
      Model ready · {health.arch?.toUpperCase()}
      {typeof health.test_acc === "number" && <> · {(health.test_acc * 100).toFixed(1)}% test accuracy</>}
      {health.parity_ok === true && <> · transfer check passed</>}
      {health.parity_ok === false && <> · <strong>transfer check FAILED</strong> (features differ from training)</>}
    </div>
  );
}
