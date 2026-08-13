import { useEffect, useState } from "react";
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
import { api, pct } from "../api";
import { PageHeader } from "../components/Shared";

export default function ModelsPage() {
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .models()
      .then(setData)
      .catch((e) => setError(e.message));
  }, []);

  if (error) return <div className="alert error">{error}</div>;
  if (!data) return <div className="loading">Loading classifier comparison…</div>;

  const rows = (data.comparison || []).map((r: any) => ({
    ...r,
    accuracy: Number(r.accuracy),
    precision: Number(r.precision),
    recall: Number(r.recall),
    f1: Number(r.f1),
    roc_auc: Number(r.roc_auc),
  }));

  return (
    <>
      <PageHeader
        kicker="Module 02"
        title="Compare classifiers"
        blurb="Eight models trained on the same engineered profile features. Best model is selected by F1 on the held-out test set."
      />

      {!data.models_ready && (
        <div className="alert warn">
          Models not loaded. Run <code>python train_pipeline.py</code> then restart the API.
        </div>
      )}

      <div className="grid-3">
        <div className="metric">
          <label>Best by F1</label>
          <strong>{data.best_model || "—"}</strong>
        </div>
        <div className="metric">
          <label>Models available</label>
          <strong>{(data.model_names || []).length}</strong>
        </div>
        <div className="metric">
          <label>Confidence gate</label>
          <strong>{pct(data.confidence_threshold, 0)}</strong>
        </div>
      </div>

      <div className="panel">
        <h3 style={{ marginTop: 0, fontFamily: "var(--display)" }}>Metric comparison</h3>
        <div className="chart-box" style={{ height: 380 }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={rows}>
              <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
              <XAxis dataKey="model" interval={0} angle={-18} textAnchor="end" height={70} />
              <YAxis domain={[0.8, 1.02]} />
              <Tooltip />
              <Legend />
              <Bar dataKey="accuracy" fill="#0f6b5c" />
              <Bar dataKey="precision" fill="#1f3d38" />
              <Bar dataKey="recall" fill="#b45309" />
              <Bar dataKey="f1" fill="#2a9d8f" />
              <Bar dataKey="roc_auc" fill="#c4a35a" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="panel">
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Accuracy</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1</th>
                <th>ROC-AUC</th>
              </tr>
            </thead>
            <tbody>
              {rows
                .slice()
                .sort((a: any, b: any) => b.f1 - a.f1)
                .map((r: any) => (
                  <tr key={r.model}>
                    <td>
                      <b>{r.model}</b>
                      {r.model === data.best_model ? " ★" : ""}
                    </td>
                    <td>{pct(r.accuracy, 2)}</td>
                    <td>{pct(r.precision, 2)}</td>
                    <td>{pct(r.recall, 2)}</td>
                    <td>{pct(r.f1, 2)}</td>
                    <td>{pct(r.roc_auc, 2)}</td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      </div>
    </>
  );
}
