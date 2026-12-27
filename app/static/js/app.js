/* Interactive client for Tugas 3 NLP Benchmark Portfolio */

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const state = {
  presets: [],
  activePresetId: null,
  benchmark: null,
};

function iconSvg(id, size = 15) {
  return `<svg class="ic" width="${size}" height="${size}" aria-hidden="true"><use href="/static/icons/sprite.svg#ic-${id}"></use></svg>`;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/* View Switcher */
function setView(view) {
  $$(".tab-btn").forEach((btn) => {
    const active = btn.dataset.view === view;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  });

  const live = $("#section-live");
  const bench = $("#section-benchmark");
  if (view === "live") {
    live.hidden = false;
    bench.hidden = true;
  } else if (view === "benchmark") {
    live.hidden = true;
    bench.hidden = false;
  } else {
    live.hidden = false;
    bench.hidden = false;
  }
}

/* Presets */
function renderPresets(presets) {
  const container = $("#presets-container");
  container.innerHTML = presets
    .map(
      (p) => `
      <button type="button" class="preset-btn" data-preset-id="${escapeHtml(p.id)}">
        <span>${escapeHtml(p.tag)}</span>
        <span class="preset-pill-label">${escapeHtml(p.true_label)}</span>
      </button>`
    )
    .join("");

  container.addEventListener("click", (e) => {
    const btn = e.target.closest(".preset-btn");
    if (!btn) return;
    const preset = state.presets.find((p) => p.id === btn.dataset.presetId);
    if (!preset) return;
    selectPreset(preset, true);
  });
}

function selectPreset(preset, autoRun = false) {
  state.activePresetId = preset.id;
  $$(".preset-btn").forEach((btn) => {
    btn.classList.toggle("is-selected", btn.dataset.presetId === preset.id);
  });
  const input = $("#review-input");
  input.value = preset.text;
  updateCharCount();
  $("#preset-context").textContent = `${preset.title} (Label Asli: ${preset.true_label}) — ${preset.note}`;
  if (autoRun) runPrediction(preset.text);
}

function updateCharCount() {
  const len = $("#review-input").value.length;
  $("#char-count").textContent = `${len} / 2000`;
}

/* Live Prediction */
async function runPrediction(text) {
  const cleaned = text.trim();
  const errEl = $("#predict-error");
  errEl.hidden = true;

  if (!cleaned) {
    errEl.textContent = "Masukkan kalimat ulasan Bahasa Indonesia terlebih dahulu.";
    errEl.hidden = false;
    return;
  }

  const btn = $("#predict-btn");
  btn.disabled = true;
  btn.querySelector("span").textContent = "Menganalisis...";

  try {
    const resp = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: cleaned }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || "Gagal menjalankan inferensi model.");
    }
    renderPrediction(data);
  } catch (err) {
    errEl.textContent = err.message || "Terjadi kesalahan saat menghubungi server.";
    errEl.hidden = false;
  } finally {
    btn.disabled = false;
    btn.querySelector("span").textContent = "Analisis Sentimen";
  }
}

function renderModelVerdict(prefix, modelData) {
  const isPos = modelData.pred_class === 1;
  const verdictEl = $(`#${prefix}-verdict`);
  verdictEl.className = `verdict-badge ${isPos ? "is-pos" : "is-neg"}`;
  verdictEl.innerHTML = `${iconSvg(isPos ? "sentiment-positive" : "sentiment-negative", 15)} ${modelData.pred_label}`;

  $(`#${prefix}-confidence`).textContent = `${modelData.confidence.toFixed(2)}%`;
  $(`#${prefix}-prob-neg`).textContent = `${modelData.prob_neg.toFixed(2)}%`;
  $(`#${prefix}-prob-pos`).textContent = `${modelData.prob_pos.toFixed(2)}%`;
  $(`#${prefix}-bar-neg`).style.width = `${modelData.prob_neg}%`;
  $(`#${prefix}-bar-pos`).style.width = `${modelData.prob_pos}%`;
  $(`#${prefix}-latency`).innerHTML = `${iconSvg("latency-speed", 14)} <span>${modelData.latency_ms.toFixed(2)} ms</span>`;
}

function renderPrediction(data) {
  renderModelVerdict("lstm", data.lstm);
  renderModelVerdict("bert", data.indobert);

  // Agreement / Disagreement callout
  const banner = $("#agreement-banner");
  const bannerText = $("#agreement-text");
  banner.hidden = false;
  if (data.agreement) {
    banner.className = "agreement-banner is-agree";
    bannerText.innerHTML = `<strong>Kedua model sepakat (${data.indobert.pred_label}).</strong> IndoBERT mencatat keyakinan ${data.indobert.confidence.toFixed(2)}% (${data.indobert.latency_ms.toFixed(2)} ms), sedangkan LSTM ${data.lstm.confidence.toFixed(2)}% (${data.lstm.latency_ms.toFixed(2)} ms).`;
  } else {
    banner.className = "agreement-banner is-disagree";
    bannerText.innerHTML = `<strong>Perbedaan prediksi terdeteksi:</strong> LSTM memprediksi <strong>${data.lstm.pred_label}</strong> (${data.lstm.confidence.toFixed(2)}%), sementara IndoBERT memprediksi <strong>${data.indobert.pred_label}</strong> (${data.indobert.confidence.toFixed(2)}%) berkat konteks self-attention penuh.`;
  }

  // LSTM tokens
  const unkSet = new Set(data.lstm.unk_tokens);
  $("#lstm-token-stats").textContent = `${data.lstm.token_count} kata · ${data.lstm.unk_count} <unk>`;
  $("#lstm-tokens").innerHTML = data.lstm.tokens
    .map((tok) => {
      const isUnk = unkSet.has(tok);
      const cls = isUnk ? "tok-chip is-unk" : "tok-chip";
      const label = isUnk ? `${escapeHtml(tok)} · unk` : escapeHtml(tok);
      return `<span class="${cls}">${label}</span>`;
    })
    .join("");

  // IndoBERT WordPiece subwords
  $("#bert-token-stats").textContent = `${data.indobert.subword_count} subword`;
  $("#bert-tokens").innerHTML = data.indobert.subwords
    .map((tok) => {
      let cls = "tok-chip";
      if (tok === "[CLS]" || tok === "[SEP]") cls = "tok-chip is-special";
      else if (tok.startsWith("##")) cls = "tok-chip is-subword";
      return `<span class="${cls}">${escapeHtml(tok)}</span>`;
    })
    .join("");
}

/* Benchmark Dashboard Rendering */
function renderBenchmark(b) {
  // KPI Strip
  const boot = b.statistical_tests.paired_bootstrap;
  const mcn = b.statistical_tests.mcnemar;
  $("#kpi-f1-gain").textContent = `+${boot.observed_diff_b_minus_a.toFixed(2)} pt`;
  $("#kpi-f1-ci").textContent = `${boot.model_b_macro_f1.toFixed(2)}% vs ${boot.model_a_macro_f1.toFixed(2)}% (95% CI +${boot.ci_95_low.toFixed(2)}..+${boot.ci_95_high.toFixed(2)})`;

  $("#kpi-mcnemar").textContent = `p = ${mcn.p_value.toExponential(2)}`;
  $("#kpi-mcnemar-sub").textContent = `IndoBERT unggul ${mcn.n10_b_correct_a_wrong} vs ${mcn.n01_a_correct_b_wrong} kasus diskordan`;

  // Master Comparison Horizontal Bars
  const masterHtml = b.master_comparison
    .map((row) => {
      const f1 = parseFloat(row.test_macro_f1_mean);
      const std = parseFloat(row.test_macro_f1_std);
      const name = row.model;
      let cls = "is-base";
      if (name.includes("IndoBERT")) cls = "is-bert";
      else if (name.includes("LSTM")) cls = "is-lstm";
      const valLabel = std > 0 ? `${f1.toFixed(2)}% ± ${std.toFixed(2)}` : `${f1.toFixed(2)}%`;
      return `
        <div class="bar-row">
          <span class="bar-label" title="${escapeHtml(name)}">${escapeHtml(name)}</span>
          <div class="bar-track"><div class="bar-fill ${cls}" style="width: ${f1.toFixed(1)}%"></div></div>
          <span class="bar-val">${valLabel}</span>
        </div>`;
    })
    .join("");
  $("#chart-master").innerHTML = masterHtml;

  // Negation Subgroup Analysis
  const neg = b.negation_subgroup;
  const groups = [
    {
      title: "Non-Negasi",
      count: neg.non_negation_count,
      lstm: neg.lstm_ens_non_negation.macro_f1,
      bert: neg.bert_ens_non_negation.macro_f1,
    },
    {
      title: "Mengandung Negasi",
      count: neg.negation_count,
      lstm: neg.lstm_ens_negation.macro_f1,
      bert: neg.bert_ens_negation.macro_f1,
    },
  ];
  $("#chart-negation").innerHTML = groups
    .map(
      (g) => `
      <div class="subgroup-block">
        <div class="subgroup-title">
          ${g.title}
          <span>N = ${g.count.toLocaleString("id-ID")} · Selisih +${(g.bert - g.lstm).toFixed(2)} pt</span>
        </div>
        <div class="bar-row">
          <span class="bar-label">IndoBERT Ensemble</span>
          <div class="bar-track"><div class="bar-fill is-bert" style="width: ${g.bert.toFixed(1)}%"></div></div>
          <span class="bar-val">${g.bert.toFixed(2)}%</span>
        </div>
        <div class="bar-row">
          <span class="bar-label">LSTM Ensemble</span>
          <div class="bar-track"><div class="bar-fill is-lstm" style="width: ${g.lstm.toFixed(1)}%"></div></div>
          <span class="bar-val">${g.lstm.toFixed(2)}%</span>
        </div>
      </div>`
    )
    .join("");

  // Latency Table (highlight GPU bs=64 and CPU bs=1 & bs=64)
  const keyRows = b.inference_latency.filter(
    (r) => (r.device === "cuda" && r.batch_size === "64") || (r.device === "cpu" && r.batch_size === "1") || (r.device === "cuda" && r.batch_size === "1")
  );
  $("#chart-latency").innerHTML = `
    <table class="latency-table">
      <thead>
        <tr>
          <th>Model</th>
          <th>Perangkat</th>
          <th class="num">Batch</th>
          <th class="num">E2E (ms/sampel)</th>
          <th class="num">Throughput</th>
        </tr>
      </thead>
      <tbody>
        ${keyRows
          .map((r) => {
            const isBert = r.model.includes("IndoBERT");
            const dot = isBert ? "is-bert" : "is-lstm";
            return `
              <tr>
                <td><span class="model-dot ${dot}"></span>${escapeHtml(r.model)}</td>
                <td>${r.device.toUpperCase()}</td>
                <td class="num">${r.batch_size}</td>
                <td class="num"><strong>${parseFloat(r.e2e_ms_per_sample).toFixed(4)}</strong></td>
                <td class="num">${Math.round(parseFloat(r.e2e_samples_per_sec)).toLocaleString("id-ID")} /s</td>
              </tr>`;
          })
          .join("")}
      </tbody>
    </table>`;

  // Confusion Matrices
  const cmModels = [
    { name: "LSTM 3-Seed Ensemble", data: b.ensemble_3seed.lstm, diagCls: "is-diag-lstm" },
    { name: "IndoBERT 3-Seed Ensemble", data: b.ensemble_3seed.indobert, diagCls: "is-diag-bert" },
  ];
  $("#chart-cm").innerHTML = cmModels
    .map((m) => {
      const [[tn, fp], [fn, tp]] = m.data.confusion_matrix;
      return `
        <div class="cm-box">
          <h4>${m.name} (${m.data.macro_f1.toFixed(2)}% F1)</h4>
          <table class="cm-table">
            <thead>
              <tr><th></th><th>Pred Neg</th><th>Pred Pos</th></tr>
            </thead>
            <tbody>
              <tr>
                <th>Aktual Neg</th>
                <td class="cm-cell ${m.diagCls}">${tn}<small>TN</small></td>
                <td class="cm-cell is-err">${fp}<small>FP</small></td>
              </tr>
              <tr>
                <th>Aktual Pos</th>
                <td class="cm-cell is-err">${fn}<small>FN</small></td>
                <td class="cm-cell ${m.diagCls}">${tp}<small>TP</small></td>
              </tr>
            </tbody>
          </table>
        </div>`;
    })
    .join("");
}

/* Bootstrap */
async function init() {
  $$(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => setView(btn.dataset.view));
  });

  const input = $("#review-input");
  input.addEventListener("input", () => {
    updateCharCount();
    if (state.activePresetId) {
      const active = state.presets.find((p) => p.id === state.activePresetId);
      if (active && input.value.trim() !== active.text) {
        state.activePresetId = null;
        $$(".preset-btn").forEach((b) => b.classList.remove("is-selected"));
        $("#preset-context").textContent = "Input kustom — tekan Analisis Sentimen atau Ctrl+Enter.";
      }
    }
  });

  input.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      runPrediction(input.value);
    }
  });

  $("#predict-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction(input.value);
  });

  try {
    const [healthRes, presetsRes, benchRes] = await Promise.all([
      fetch("/api/health").then((r) => r.json()),
      fetch("/api/presets").then((r) => r.json()),
      fetch("/api/benchmark").then((r) => r.json()),
    ]);

    $("#meta-device").textContent = `${healthRes.device_type} · ${healthRes.device_label}`;
    state.presets = presetsRes.presets;
    state.benchmark = benchRes;

    renderPresets(state.presets);
    renderBenchmark(state.benchmark);

    // Run Slide 15 contrast preset immediately so the workspace is alive for screenshots
    if (state.presets.length > 0) {
      selectPreset(state.presets[0], true);
    }
  } catch (err) {
    const errEl = $("#predict-error");
    errEl.textContent = "Gagal memuat data awal dari backend. Pastikan server FastAPI aktif.";
    errEl.hidden = false;
  }
}

document.addEventListener("DOMContentLoaded", init);
