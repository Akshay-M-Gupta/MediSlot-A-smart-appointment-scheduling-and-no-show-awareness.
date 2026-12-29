(function () {
  const form = document.getElementById("prediction-form");
  const resultBox = document.getElementById("result");
  const debugBox = document.getElementById("api-debug");
  if (!form || !resultBox) return;

  function esc(val) {
    return String(val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  form.addEventListener("submit", async function (event) {
    event.preventDefault();
    resultBox.innerHTML = '<p class="muted">Calculating no-show estimate...</p>';
    const payload = {
      lead_days: Number(document.getElementById("lead_days").value),
      age: Number(document.getElementById("age").value),
      sms_received: Number(document.getElementById("sms_received").value),
      scheduled_hour: Number(document.getElementById("scheduled_hour").value),
      appointment_weekday: Number(document.getElementById("appointment_weekday").value),
      gender: document.getElementById("gender").value,
    };

    try {
      const resp = await fetch("/api/v1/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (debugBox) {
        debugBox.textContent = JSON.stringify({ request: payload, status: resp.status, response: data }, null, 2);
      }
      if (!resp.ok) {
        resultBox.innerHTML = `<p class="flash flash-error">${esc(data.error || "Prediction failed.")}</p>`;
        return;
      }
      const factorsHtml = (data.top_factors || [])
        .map(
          (f) =>
            `<li><strong>${esc(f.label)}:</strong> ${esc(f.explanation)} <small class="muted">(model contribution ${f.contribution >= 0 ? "+" : ""}${esc(f.contribution)})</small></li>`
        )
        .join("");

      resultBox.innerHTML = `
        <div class="risk-pill risk-${esc(data.risk_level)}">${esc(data.risk_level)} Risk · ${esc(data.score)}%</div>
        <p class="mt-2"><strong>Model:</strong> ${esc(data.model)}</p>
        <p><strong>Planning Recommendation:</strong> ${esc(data.planning_recommendation)}</p>
        <h3 class="mt-2">Top Contributing Factors (Explainable AI)</h3>
        <ul class="clean-list small">${factorsHtml}</ul>
        <p class="muted small mt-2">${esc(data.warning)}</p>
      `;
    } catch (err) {
      resultBox.innerHTML = '<p class="flash flash-error">Network error while contacting prediction API.</p>';
    }
  });
})();
