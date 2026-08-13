import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, num } from "../api";
import { PageHeader } from "../components/Shared";

export default function FeaturesPage() {
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<"balance" | "guide" | "sample">("balance");

  useEffect(() => {
    api
      .features()
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);

  if (error) return <div className="alert error">{error}</div>;
  if (!data) return <div className="loading">Loading feature analysis…</div>;

  const balance = Object.entries(data.class_balance || {}).map(([name, value]) => ({
    name,
    value: Number(value),
  }));

  return (
    <>
      <PageHeader
        kicker="Module 01"
        title="Analyse the features"
        blurb="Understand the dataset, engineered signals, and how Genuine accounts differ from Spam before looking at model scores."
      />

      <div className="tabs">
        {(["balance", "guide", "sample"] as const).map((t) => (
          <button
            key={t}
            className={`tab${tab === t ? " active" : ""}`}
            onClick={() => setTab(t)}
            type="button"
          >
            {t === "balance" ? "Class balance" : t === "guide" ? "Feature dictionary" : "Sample rows"}
          </button>
        ))}
      </div>

      {tab === "balance" && (
        <div className="grid-2">
          <div className="panel">
            <h3 style={{ marginTop: 0, fontFamily: "var(--display)" }}>Label distribution</h3>
            <div className="chart-box">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={balance}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
                  <XAxis dataKey="name" />
                  <YAxis />
                  <Tooltip />
                  <Bar dataKey="value" fill="#0f6b5c" radius={[8, 8, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="panel">
            <h3 style={{ marginTop: 0, fontFamily: "var(--display)" }}>Why ratios matter</h3>
            <p className="muted">
              Spam accounts often follow many people while attracting few followers (high
              friends_followers_ratio). Genuine influencers usually flip that pattern.
            </p>
            <div className="chip-row" style={{ marginTop: "0.75rem" }}>
              {(data.feature_columns || []).slice(0, 12).map((f: string) => (
                <span className="chip" key={f}>
                  {f}
                </span>
              ))}
            </div>
          </div>
        </div>
      )}

      {tab === "guide" && (
        <div className="panel">
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Feature</th>
                  <th>Meaning</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(data.feature_guide || {}).map(([k, v]) => (
                  <tr key={k}>
                    <td>
                      <code>{k}</code>
                    </td>
                    <td style={{ whiteSpace: "normal" }}>{String(v)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {tab === "sample" && (
        <div className="panel">
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Handle</th>
                  <th>Statuses</th>
                  <th>Followers</th>
                  <th>Friends</th>
                  <th>Type</th>
                </tr>
              </thead>
              <tbody>
                {(data.sample || []).map((r: any, i: number) => (
                  <tr key={`${r.screen_name}-${i}`}>
                    <td>@{r.screen_name}</td>
                    <td>{num(r.statuses_count)}</td>
                    <td>{num(r.followers_count)}</td>
                    <td>{num(r.friends_count)}</td>
                    <td>{r.account_type}</td>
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
