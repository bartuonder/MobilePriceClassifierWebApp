const featureOrder = [
  "battery_power",
  "blue",
  "clock_speed",
  "dual_sim",
  "fc",
  "four_g",
  "int_memory",
  "m_depth",
  "mobile_wt",
  "n_cores",
  "pc",
  "px_height",
  "px_width",
  "ram",
  "sc_h",
  "sc_w",
  "talk_time",
  "three_g",
  "touch_screen",
  "wifi",
];

const featureRanges = {
  battery_power: { min: 501, max: 1998 },
  blue: { min: 0, max: 1 },
  clock_speed: { min: 0.5, max: 3 },
  dual_sim: { min: 0, max: 1 },
  fc: { min: 0, max: 19 },
  four_g: { min: 0, max: 1 },
  int_memory: { min: 2, max: 64 },
  m_depth: { min: 0.1, max: 1 },
  mobile_wt: { min: 80, max: 200 },
  n_cores: { min: 1, max: 8 },
  pc: { min: 0, max: 20 },
  px_height: { min: 0, max: 1960 },
  px_width: { min: 500, max: 1998 },
  ram: { min: 256, max: 3998 },
  sc_h: { min: 5, max: 19 },
  sc_w: { min: 0, max: 18 },
  talk_time: { min: 2, max: 20 },
  three_g: { min: 0, max: 1 },
  touch_screen: { min: 0, max: 1 },
  wifi: { min: 0, max: 1 },
};

const labels = ["Düşük", "Orta", "Yüksek", "Çok Yüksek"];

function formatPct(v) {
  return `${(v * 100).toFixed(1)}%`;
}

function renderProbBars(probabilities) {
  const container = document.getElementById("probBars");
  container.innerHTML = "";

  for (let i = 0; i < probabilities.length; i++) {
    const p = probabilities[i] ?? 0;

    const row = document.createElement("div");
    row.className = "bar-row";

    const k = document.createElement("div");
    k.className = "bar-k";
    k.textContent = labels[i] ?? String(i);

    const track = document.createElement("div");
    track.className = "bar-track";

    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = `${Math.max(0, Math.min(1, p)) * 100}%`;

    track.appendChild(fill);

    const v = document.createElement("div");
    v.className = "bar-v";
    v.textContent = formatPct(p);

    row.appendChild(k);
    row.appendChild(track);
    row.appendChild(v);

    container.appendChild(row);
  }
}

async function onPredictSubmit(e) {
  e.preventDefault();
  const form = e.target;
  const btn = form.querySelector("button[type='submit']");
  const errorBox = document.getElementById("errorBox");

  errorBox.hidden = true;
  errorBox.textContent = "";
  if (btn) btn.disabled = true;

  const payload = {};
  for (const name of featureOrder) {
    const el = document.getElementById(name);
    const v = Number(el?.value);
    if (!Number.isFinite(v)) {
      if (btn) btn.disabled = false;
      errorBox.hidden = false;
      errorBox.textContent = `Geçersiz değer: ${name}`;
      return;
    }

    const range = featureRanges[name];
    if (range) {
      const min = range.min;
      const max = range.max;
      if (v < min || v > max) {
        if (btn) btn.disabled = false;
        errorBox.hidden = false;
        errorBox.textContent = `${name} ${v} aralığın dışında [${min} - ${max}]`;
        return;
      }
    }

    payload[name] = v;
  }

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data?.detail || `HTTP ${res.status}`);
    }

    document.getElementById("predictedLabel").textContent =
      data.predicted_label ?? "-";
    renderProbBars(data.probabilities ?? []);
  } catch (err) {
    errorBox.hidden = false;
    errorBox.textContent = err?.message || "Tahmin alınamadı.";
  } finally {
    if (btn) btn.disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("predictForm");
  form?.addEventListener("submit", onPredictSubmit);
});

