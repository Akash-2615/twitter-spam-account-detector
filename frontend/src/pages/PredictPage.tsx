import { useEffect, useState, type FormEvent } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, type PredictionResult, type ProfileCard } from "../api";
import {
  InfluenceTable,
  PageHeader,
  ProfilePanel,
  VerdictPanel,
} from "../components/Shared";

const EMPTY_FORM = {
  statuses_count: 120,
  followers_count: 80,
  friends_count: 400,
  favourites_count: 50,
  listed_count: 1,
  default_profile: 1,
  default_profile_image: 1,
  geo_enabled: 0,
  profile_use_background_image: 0,
  profile_background_tile: 0,
  protected: 0,
  verified: 0,
  name: "Sample User",
  screen_name: "sample_user",
  description: "",
  location: "",
  url: "",
};

export default function PredictPage() {
  const [tab, setTab] = useState<"twitter" | "manual" | "sample">("twitter");
  const [form, setForm] = useState(EMPTY_FORM);
  const [handle, setHandle] = useState("Twitter");
  const [samples, setSamples] = useState<any[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [profile, setProfile] = useState<ProfileCard | null>(null);
  const [features, setFeatures] = useState<Record<string, number> | null>(null);
  const [twitterOk, setTwitterOk] = useState(false);

  useEffect(() => {
    api.health().then((h) => setTwitterOk(h.twitter_configured)).catch(() => setTwitterOk(false));
    api.samples().then((d) => setSamples(d.rows || [])).catch(() => setSamples([]));
  }, []);

  async function runManual(e?: FormEvent) {
    e?.preventDefault();
    setLoading(true);
    setError(null);
    setProfile(null);
    try {
      const res = await api.predictManual(form);
      setResult(res.result);
      setFeatures(res.result.features || null);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function runTwitter(e?: FormEvent) {
    e?.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const res = await api.twitterLookup(handle);
      setResult(res.result);
      setProfile(res.profile);
      setFeatures(res.features);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  function loadSample(row: any) {
    setForm({
      ...EMPTY_FORM,
      statuses_count: Number(row.statuses_count || 0),
      followers_count: Number(row.followers_count || 0),
      friends_count: Number(row.friends_count || 0),
      favourites_count: Number(row.favourites_count || 0),
      listed_count: Number(row.listed_count || 0),
      screen_name: row.screen_name || "",
      name: row.name || row.screen_name || "",
    });
    setTab("manual");
  }

  const probChart = result
    ? [
        { name: "Genuine", p: result.genuine_probability },
        { name: "Spam", p: result.spam_probability },
      ]
    : [];

  return (
    <>
      <PageHeader
        kicker="Module 03"
        title="Predict account type"
        blurb="Look up a live Twitter/X profile, or enter metadata manually. Live data is mapped and engineered with the same pipeline used in training before classification."
      />

      <div className="tabs">
        {(
          [
            ["twitter", "Live Twitter lookup"],
            ["manual", "Manual profile"],
            ["sample", "Dataset sample"],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            className={`tab${tab === id ? " active" : ""}`}
            onClick={() => setTab(id)}
            type="button"
          >
            {label}
          </button>
        ))}
      </div>

      {tab === "twitter" && (
        <div className="panel">
          {!twitterOk && (
            <div className="alert warn">
              Set <code>TWITTER_BEARER_TOKEN</code> in <code>.env</code> and restart the API to enable
              live lookups.
            </div>
          )}
          <form onSubmit={runTwitter} className="live-bar">
            <div className="field" style={{ flex: 1, marginBottom: 0 }}>
              <label>Twitter username</label>
              <input
                value={handle}
                onChange={(e) => setHandle(e.target.value)}
                placeholder="@username"
              />
            </div>
            <button className="btn btn-primary" disabled={loading || !twitterOk} type="submit">
              {loading ? "Fetching…" : "Fetch & classify"}
            </button>
          </form>
        </div>
      )}

      {tab === "manual" && (
        <form className="panel" onSubmit={runManual}>
          <div className="form-grid">
            {(
              [
                ["statuses_count", "Statuses"],
                ["followers_count", "Followers"],
                ["friends_count", "Friends / following"],
                ["favourites_count", "Favourites"],
                ["listed_count", "Listed"],
                ["name", "Display name"],
                ["screen_name", "Handle"],
                ["description", "Bio"],
                ["location", "Location"],
                ["url", "URL"],
              ] as const
            ).map(([key, label]) => (
              <div className="field" key={key}>
                <label>{label}</label>
                <input
                  value={(form as any)[key]}
                  onChange={(e) =>
                    setForm((f) => ({
                      ...f,
                      [key]:
                        typeof (EMPTY_FORM as any)[key] === "number"
                          ? Number(e.target.value)
                          : e.target.value,
                    }))
                  }
                />
              </div>
            ))}
            {(
              [
                "default_profile",
                "default_profile_image",
                "geo_enabled",
                "verified",
                "protected",
              ] as const
            ).map((key) => (
              <div className="field" key={key}>
                <label>{key}</label>
                <select
                  value={(form as any)[key]}
                  onChange={(e) => setForm((f) => ({ ...f, [key]: Number(e.target.value) }))}
                >
                  <option value={0}>0 — No</option>
                  <option value={1}>1 — Yes</option>
                </select>
              </div>
            ))}
          </div>
          <button className="btn btn-primary" disabled={loading} type="submit">
            {loading ? "Scoring…" : "Classify profile"}
          </button>
        </form>
      )}

      {tab === "sample" && (
        <div className="panel">
          <p className="muted" style={{ marginBottom: "0.75rem" }}>
            Pick a labelled training row to prefill the manual form.
          </p>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Handle</th>
                  <th>Followers</th>
                  <th>Friends</th>
                  <th>Label</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {samples.map((r, i) => (
                  <tr key={`${r.screen_name}-${i}`}>
                    <td>@{r.screen_name}</td>
                    <td>{r.followers_count}</td>
                    <td>{r.friends_count}</td>
                    <td>{r.account_type}</td>
                    <td>
                      <button className="btn btn-ghost" type="button" onClick={() => loadSample(r)}>
                        Use
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {error && <div className="alert error">{error}</div>}

      {profile && <ProfilePanel profile={profile} />}
      {result && <VerdictPanel result={result} />}

      {result && (
        <div className="grid-2">
          <div className="panel">
            <h3 style={{ marginTop: 0, fontFamily: "var(--display)" }}>Probabilities</h3>
            <div className="chart-box" style={{ height: 240 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={probChart}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
                  <XAxis dataKey="name" />
                  <YAxis domain={[0, 1]} />
                  <Tooltip />
                  <Bar dataKey="p" fill="#0f6b5c" radius={[8, 8, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="panel">
            <h3 style={{ marginTop: 0, fontFamily: "var(--display)" }}>All model votes</h3>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Prediction</th>
                    <th>Confidence</th>
                    <th>Test acc.</th>
                  </tr>
                </thead>
                <tbody>
                  {(result.all_results || []).map((r) => (
                    <tr key={r.model}>
                      <td>
                        {r.model}
                        {r.selected ? " ★" : ""}
                      </td>
                      <td>{r.prediction}</td>
                      <td>{(r.confidence * 100).toFixed(1)}%</td>
                      <td>{(r.test_accuracy * 100).toFixed(2)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      <InfluenceTable rows={result?.feature_influence} />

      {features && (
        <div className="panel">
          <h3 style={{ marginTop: 0, fontFamily: "var(--display)" }}>
            Engineered features passed to the model
          </h3>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Feature</th>
                  <th>Value</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(features).map(([k, v]) => (
                  <tr key={k}>
                    <td>{k}</td>
                    <td>{Number(v).toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </>
  );
}
