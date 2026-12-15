const form = document.getElementById("inputs");
const result = document.getElementById("result");
const bars = document.getElementById("bars");
let features = [];

function fmt(x, d = 2) { return Number(x).toFixed(d); }

async function init() {
  features = await (await fetch("/api/features")).json();
  form.innerHTML = features.map((f, i) => {
    const step = (f.max - f.min) / 200;
    return `<label><div class="lbl">${f.name}<span id="v${i}">${fmt(f.mean)}</span></div>
      <input type="range" id="f${i}" min="${f.min}" max="${f.max}" step="${step}" value="${f.mean}">
    </label>`;
  }).join("");
  form.addEventListener("input", predict);
  predict();
}

async function predict() {
  const values = features.map((_, i) => {
    const v = Number(document.getElementById(`f${i}`).value);
    document.getElementById(`v${i}`).textContent = fmt(v);
    return v;
  });
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ values }),
  });
  render(await res.json());
}

function render(r) {
  const benign = r.label === "benign";
  result.innerHTML = `<div class="sub">P(iyi huylu)</div>
    <div class="prob" style="color:var(${benign ? "--pos" : "--neg"})">${fmt(r.probability * 100, 1)}%</div>
    <div class="sub">Tahmin: <b>${benign ? "iyi huylu" : "kötü huylu"}</b> · log-odds ${fmt(r.log_odds)} = taban ${fmt(r.base_value)} + katkılar</div>`;
  const entries = Object.entries(r.contributions).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const maxAbs = Math.max(...entries.map(([, v]) => Math.abs(v)), 1e-9);
  bars.innerHTML = entries.map(([name, v]) => {
    const w = (Math.abs(v) / maxAbs) * 50;
    const left = v >= 0 ? 50 : 50 - w;
    const color = v >= 0 ? "var(--pos)" : "var(--neg)";
    return `<div class="row"><div>${name}</div>
      <div class="track"><div class="mid"></div><div class="bar" style="left:${left}%;width:${w}%;background:${color}"></div></div>
      <div class="val">${v >= 0 ? "+" : ""}${fmt(v)}</div></div>`;
  }).join("");
}

init();
