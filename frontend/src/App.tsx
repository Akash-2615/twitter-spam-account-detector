import { NavLink, Route, Routes } from "react-router-dom";
import { useEffect, useState } from "react";
import { api } from "./api";
import HomePage from "./pages/HomePage";
import FeaturesPage from "./pages/FeaturesPage";
import ModelsPage from "./pages/ModelsPage";
import PredictPage from "./pages/PredictPage";
import ImportancePage from "./pages/ImportancePage";
import MonitorPage from "./pages/MonitorPage";

const NAV = [
  { to: "/", label: "Home", hint: "Project overview" },
  { to: "/features", label: "1 · Analyse features", hint: "EDA & ratios" },
  { to: "/models", label: "2 · Compare classifiers", hint: "Metrics board" },
  { to: "/predict", label: "3 · Predict account", hint: "Manual + live lookup" },
  { to: "/importance", label: "4 · Feature importance", hint: "SHAP drivers" },
  { to: "/monitor", label: "5 · Live monitor", hint: "Watchlist + polling" },
];

export default function App() {
  const [theme, setTheme] = useState<"Light" | "Dark">(
    () => (localStorage.getItem("ui_theme") as "Light" | "Dark") || "Light"
  );
  const [health, setHealth] = useState<{
    models_ready: boolean;
    twitter_configured: boolean;
  } | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute(
      "data-theme",
      theme === "Dark" ? "dark" : "light"
    );
    localStorage.setItem("ui_theme", theme);
  }, [theme]);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setHealth(null));
  }, []);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <p className="eyebrow">Project workspace</p>
        <h1>Spam Account Detector</h1>
        <p className="tagline">Twitter / X fake-profile classification with live API monitoring</p>

        <p className="nav-label">Appearance</p>
        <div className="theme-toggle">
          <button
            className={theme === "Light" ? "active" : ""}
            onClick={() => setTheme("Light")}
            type="button"
          >
            Light
          </button>
          <button
            className={theme === "Dark" ? "active" : ""}
            onClick={() => setTheme("Dark")}
            type="button"
          >
            Dark
          </button>
        </div>

        <p className="nav-label">Workflow</p>
        <nav className="nav-list">
          {NAV.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === "/"}
              className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}
            >
              {item.label}
              <small>{item.hint}</small>
            </NavLink>
          ))}
        </nav>

        <div className="sidebar-meta">
          <p className="meta-label">Runtime</p>
          <div className="meta-row">
            <span>Theme</span>
            <b>{theme} mode</b>
          </div>
          <div className="meta-row">
            <span>Models</span>
            <b>{health?.models_ready ? "Ready" : "Not found"}</b>
          </div>
          <div className="meta-row">
            <span>Twitter API</span>
            <b>{health?.twitter_configured ? "Connected" : "Token needed"}</b>
          </div>
          <div className="meta-row">
            <span>Confidence</span>
            <b>70%</b>
          </div>
        </div>
      </aside>

      <main className="main">
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route path="/features" element={<FeaturesPage />} />
          <Route path="/models" element={<ModelsPage />} />
          <Route path="/predict" element={<PredictPage />} />
          <Route path="/importance" element={<ImportancePage />} />
          <Route path="/monitor" element={<MonitorPage />} />
        </Routes>
      </main>
    </div>
  );
}
