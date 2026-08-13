import { useCallback, useEffect, useState, type FormEvent } from "react";
import { api, pct, type MonitorAccount } from "../api";
import { PageHeader } from "../components/Shared";

export default function MonitorPage() {
  const [monitor, setMonitor] = useState<any>(null);
  const [username, setUsername] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [selected, setSelected] = useState<MonitorAccount | null>(null);

  const refresh = useCallback(async () => {
    try {
      const snap = await api.monitor();
      setMonitor(snap);
      setError(null);
      if (selected) {
        const fresh = (snap.accounts || []).find(
          (a: MonitorAccount) =>
            a.screen_name?.toLowerCase() === selected.screen_name?.toLowerCase()
        );
        if (fresh) setSelected(fresh);
      }
    } catch (e: any) {
      setError(e.message);
    }
  }, [selected]);

  useEffect(() => {
    refresh();
    const id = window.setInterval(refresh, 4000);
    return () => window.clearInterval(id);
  }, [refresh]);

  async function onAdd(e: FormEvent) {
    e.preventDefault();
    if (!username.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const res = await api.monitorAdd(username.trim());
      setMonitor(res.monitor);
      setSelected(res.account);
      setUsername("");
    } catch (err: any) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function onRemove(handle: string) {
    setBusy(true);
    try {
      const res = await api.monitorRemove(handle);
      setMonitor(res.monitor);
      if (selected?.screen_name?.toLowerCase() === handle.toLowerCase()) setSelected(null);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function onRefreshAll() {
    setBusy(true);
    try {
      const res = await api.monitorRefresh();
      setMonitor(res.monitor);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  const accounts: MonitorAccount[] = monitor?.accounts || [];

  return (
    <>
      <PageHeader
        kicker="Module 05"
        title="Live account monitor"
        blurb="Add Twitter handles to a watchlist. The API fetches each profile, engineers features, classifies Genuine vs Spam, and refreshes on a timer."
      />

      <div className="panel live-bar">
        <div>
          <div className="chip-row" style={{ marginBottom: "0.35rem" }}>
            <span className="chip">
              <span className="pulse" style={{ display: "inline-block", marginRight: 6 }} />
              {monitor?.running ? "Background polling on" : "Idle"}
            </span>
            <span className="chip">Every {monitor?.poll_seconds ?? "—"}s</span>
            <span className="chip warn">
              Twitter {monitor?.twitter_configured ? "connected" : "token missing"}
            </span>
          </div>
          <p className="muted">
            Last cycle: {monitor?.last_cycle_at ? new Date(monitor.last_cycle_at).toLocaleString() : "—"}
            {monitor?.last_error ? ` · ${monitor.last_error}` : ""}
          </p>
        </div>
        <button className="btn btn-ghost" type="button" disabled={busy} onClick={onRefreshAll}>
          Refresh now
        </button>
      </div>

      <div className="grid-4">
        <div className="metric">
          <label>Watching</label>
          <strong>{monitor?.counts?.total ?? 0}</strong>
        </div>
        <div className="metric">
          <label>Genuine</label>
          <strong>{monitor?.counts?.genuine ?? 0}</strong>
        </div>
        <div className="metric">
          <label>Spam</label>
          <strong>{monitor?.counts?.spam ?? 0}</strong>
        </div>
        <div className="metric">
          <label>Uncertain</label>
          <strong>{monitor?.counts?.uncertain ?? 0}</strong>
        </div>
      </div>

      <form className="panel live-bar" onSubmit={onAdd}>
        <div className="field" style={{ flex: 1, marginBottom: 0 }}>
          <label>Add handle to watchlist</label>
          <input
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            placeholder="@username"
            disabled={!monitor?.twitter_configured}
          />
        </div>
        <button
          className="btn btn-primary"
          type="submit"
          disabled={busy || !monitor?.twitter_configured}
        >
          {busy ? "Working…" : "Add & classify"}
        </button>
      </form>

      {error && <div className="alert error">{error}</div>}

      {!monitor?.twitter_configured && (
        <div className="alert warn">
          Add <code>TWITTER_BEARER_TOKEN=...</code> to the project <code>.env</code>, then restart
          <code> uvicorn api.main:app --reload</code>.
        </div>
      )}

      <div className="monitor-grid">
        {accounts.map((acc) => {
          const kind =
            acc.status === "error"
              ? "error"
              : acc.account_type === "Spam"
                ? "spam"
                : "genuine";
          return (
            <div
              key={acc.screen_name}
              className="monitor-card"
              onClick={() => setSelected(acc)}
              style={{ cursor: "pointer" }}
            >
              <div className="live-bar" style={{ marginBottom: "0.65rem" }}>
                <span className={`status-pill ${kind}`}>
                  {acc.status === "error"
                    ? "Error"
                    : acc.account_type || acc.status}
                </span>
                <button
                  className="btn btn-ghost"
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    onRemove(acc.screen_name);
                  }}
                >
                  Remove
                </button>
              </div>
              <div className="profile-card" style={{ gridTemplateColumns: "48px 1fr" }}>
                <img
                  src={
                    acc.profile?.profile_image_url ||
                    "https://abs.twimg.com/sticky/default_profile_images/default_profile_normal.png"
                  }
                  alt={acc.screen_name}
                  style={{ width: 48, height: 48 }}
                />
                <div>
                  <strong>@{acc.screen_name}</strong>
                  <p className="muted" style={{ margin: "0.2rem 0 0" }}>
                    {acc.status === "error"
                      ? acc.error
                      : `Spam ${pct(acc.spam_probability)} · Conf ${pct(acc.confidence)}`}
                  </p>
                  <p className="muted" style={{ margin: "0.25rem 0 0", fontSize: "0.78rem" }}>
                    Updated{" "}
                    {acc.updated_at ? new Date(acc.updated_at).toLocaleTimeString() : "—"}
                  </p>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {!accounts.length && (
        <div className="panel">
          <p className="muted" style={{ margin: 0 }}>
            No accounts yet. Add a handle above to start live monitoring.
          </p>
        </div>
      )}

      {selected && selected.status !== "error" && (
        <div className="panel" style={{ marginTop: "1rem" }}>
          <h3 style={{ marginTop: 0, fontFamily: "var(--display)" }}>
            Detail · @{selected.screen_name}
          </h3>
          <p className="muted">
            {selected.profile?.description || "No bio"} · Model {selected.model_used}
          </p>
          <div className="chip-row">
            <span className="chip">{selected.profile?.metrics.followers_count?.toLocaleString()} followers</span>
            <span className="chip">{selected.profile?.metrics.friends_count?.toLocaleString()} following</span>
            <span className="chip">{selected.profile?.metrics.statuses_count?.toLocaleString()} posts</span>
          </div>
          {(selected.feature_influence || []).length > 0 && (
            <div className="table-wrap" style={{ marginTop: "0.85rem" }}>
              <table>
                <thead>
                  <tr>
                    <th>Feature</th>
                    <th>Influence</th>
                    <th>Toward</th>
                  </tr>
                </thead>
                <tbody>
                  {(selected.feature_influence || []).map((r) => (
                    <tr key={r.feature}>
                      <td>{r.feature}</td>
                      <td>{r["influence_%"].toFixed(1)}%</td>
                      <td>{r.pushes_toward}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </>
  );
}
