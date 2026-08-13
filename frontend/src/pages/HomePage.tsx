import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, num } from "../api";

export default function HomePage() {
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .overview()
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);

  if (error) return <div className="alert error">{error}</div>;
  if (!data) return <div className="loading">Loading overview…</div>;

  const chartData = (data.comparison || []).map((r: any) => ({
    model: r.model,
    accuracy: Number(r.accuracy),
    f1: Number(r.f1),
    roc_auc: Number(r.roc_auc),
  }));

  return (
    <>
      <div className="panel">
        <div className="chip-row">
          <span className="chip">Genuine vs Spam</span>
          <span className="chip">22 profile features</span>
          <span className="chip warn">70% confidence gate</span>
          <span className="chip">{data.twitter_configured ? "Twitter API ready" : "Add API token"}</span>
        </div>
        <h1 className="panel-title" style={{ fontSize: "2.1rem" }}>
          Spam Account Detector
        </h1>
        <p className="muted" style={{ maxWidth: "52rem" }}>
          Detect fake or spam Twitter / X profiles from account metadata. Analyse features,
          compare classifiers, score live accounts from the Twitter API, and monitor a watchlist
          in real time.
        </p>
      </div>

      <div className="grid-4">
        <div className="metric">
          <label>Total accounts</label>
          <strong>{num(data.dataset?.total)}</strong>
        </div>
        <div className="metric">
          <label>Genuine</label>
          <strong>{num(data.dataset?.genuine)}</strong>
        </div>
        <div className="metric">
          <label>Spam</label>
          <strong>{num(data.dataset?.spam)}</strong>
        </div>
        <div className="metric">
          <label>Best classifier</label>
          <strong>{data.best_model || "Not trained"}</strong>
        </div>
      </div>

      <div className="step-row">
        {[
          ["01", "Analyse features", "Explore class balance and engineered ratios.", "/features"],
          ["02", "Compare classifiers", "Review accuracy, F1, and ROC across models.", "/models"],
          ["03", "Predict account", "Manual input or live @handle lookup.", "/predict"],
          ["04", "Feature importance", "See which signals drive decisions.", "/importance"],
          ["05", "Live monitor", "Watch handles and re-score on a timer.", "/monitor"],
        ].map(([numLabel, title, text, to]) => (
          <Link key={to} to={to} className="step-card">
            <div className="step-num">{numLabel}</div>
            <strong>{title}</strong>
            <span>{text}</span>
          </Link>
        ))}
      </div>

      <div className="grid-2">
        <div className="panel">
          <h3 style={{ marginTop: 0, fontFamily: "var(--display)" }}>Dataset snapshot</h3>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Handle</th>
                  <th>Followers</th>
                  <th>Friends</th>
                  <th>Type</th>
                </tr>
              </thead>
              <tbody>
                {(data.sample || []).map((r: any, i: number) => (
                  <tr key={`${r.screen_name}-${i}`}>
                    <td>@{r.screen_name}</td>
                    <td>{num(r.followers_count)}</td>
                    <td>{num(r.friends_count)}</td>
                    <td>{r.account_type}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
        <div className="panel">
          <h3 style={{ marginTop: 0, fontFamily: "var(--display)" }}>Model scoreboard</h3>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
                <XAxis dataKey="model" hide />
                <YAxis domain={[0.8, 1]} />
                <Tooltip />
                <Legend />
                <Bar dataKey="accuracy" fill="#0f6b5c" />
                <Bar dataKey="f1" fill="#b45309" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </>
  );
}
