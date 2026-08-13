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
import { api } from "../api";
import { PageHeader } from "../components/Shared";

export default function ImportancePage() {
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .importance()
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);

  if (error) return <div className="alert error">{error}</div>;
  if (!data) return <div className="loading">Loading feature importance…</div>;

  const shap = (data.shap || []).slice(0, 15).map((r: any) => ({
    feature: r.feature,
    importance: Number(r.mean_abs_shap),
  }));

  return (
    <>
      <PageHeader
        kicker="Module 04"
        title="Feature importance"
        blurb="Global SHAP / importance views from training. These explain which profile signals the model relies on most."
      />

      <div className="panel">
        <h3 style={{ marginTop: 0, fontFamily: "var(--display)" }}>Top SHAP drivers</h3>
        <div className="chart-box" style={{ height: 420 }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={shap} layout="vertical" margin={{ left: 40 }}>
              <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
              <XAxis type="number" />
              <YAxis type="category" dataKey="feature" width={160} />
              <Tooltip />
              <Bar dataKey="importance" fill="#0f6b5c" radius={[0, 8, 8, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="img-grid">
        <img src={data.images?.feature_importance} alt="Feature importance" />
        <img src={data.images?.shap_bar} alt="SHAP bar" />
        <img src={data.images?.shap_summary} alt="SHAP summary" />
      </div>
    </>
  );
}
