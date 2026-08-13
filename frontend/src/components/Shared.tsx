import type { PredictionResult, ProfileCard } from "../api";
import { pct } from "../api";

export function PageHeader({
  kicker,
  title,
  blurb,
}: {
  kicker: string;
  title: string;
  blurb: string;
}) {
  return (
    <div className="panel">
      <p className="section-kicker">{kicker}</p>
      <h1 className="panel-title">{title}</h1>
      <p className="muted">{blurb}</p>
    </div>
  );
}

export function VerdictPanel({ result }: { result: PredictionResult }) {
  const spam = result.account_type === "Spam";
  return (
    <div className={`verdict ${spam ? "spam" : "ok"}`}>
      <h3>{result.account_type} account</h3>
      <p className="muted" style={{ marginBottom: "0.65rem" }}>
        Model <b>{result.model_used}</b> · Spam {pct(result.spam_probability)} · Genuine{" "}
        {pct(result.genuine_probability)} · Confidence {pct(result.confidence)}
        {!result.reliable ? " · below 70% gate (uncertain)" : ""}
      </p>
      {result.selection_reason && <p className="muted">{result.selection_reason}</p>}
      {result.vote_summary && (
        <p className="muted" style={{ marginTop: "0.4rem" }}>
          Ensemble votes — Genuine {result.vote_summary.genuine} / Spam {result.vote_summary.spam}{" "}
          (of {result.vote_summary.total})
        </p>
      )}
    </div>
  );
}

export function ProfilePanel({ profile }: { profile: ProfileCard }) {
  return (
    <div className="panel">
      <div className="profile-card">
        <img
          src={profile.profile_image_url || "https://abs.twimg.com/sticky/default_profile_images/default_profile_normal.png"}
          alt={profile.screen_name || "avatar"}
        />
        <div>
          <h2 style={{ margin: "0 0 0.2rem", fontFamily: "var(--display)" }}>
            {profile.name}{" "}
            {profile.verified ? <span className="chip">Verified</span> : null}
          </h2>
          <p className="muted" style={{ marginBottom: "0.45rem" }}>
            @{profile.screen_name}
            {profile.location ? ` · ${profile.location}` : ""}
          </p>
          <p style={{ margin: 0, lineHeight: 1.5 }}>{profile.description || "No bio"}</p>
          <div className="chip-row" style={{ marginTop: "0.75rem" }}>
            <span className="chip">{profile.metrics.followers_count.toLocaleString()} followers</span>
            <span className="chip">{profile.metrics.friends_count.toLocaleString()} following</span>
            <span className="chip">{profile.metrics.statuses_count.toLocaleString()} posts</span>
            <span className="chip">{profile.metrics.listed_count.toLocaleString()} listed</span>
          </div>
        </div>
      </div>
      {profile.field_notes?.length ? (
        <ul className="muted" style={{ marginTop: "0.85rem", paddingLeft: "1.1rem" }}>
          {profile.field_notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

export function InfluenceTable({
  rows,
}: {
  rows?: PredictionResult["feature_influence"];
}) {
  if (!rows?.length) return null;
  return (
    <div className="panel">
      <h3 style={{ marginTop: 0, fontFamily: "var(--display)" }}>Top feature influence</h3>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Feature</th>
              <th>Value</th>
              <th>Influence</th>
              <th>Pushes toward</th>
            </tr>
          </thead>
          <tbody>
            {rows.slice(0, 10).map((r) => (
              <tr key={r.feature}>
                <td>{r.feature}</td>
                <td>{Number(r.value).toFixed(3)}</td>
                <td>{r["influence_%"].toFixed(1)}%</td>
                <td>{r.pushes_toward}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
