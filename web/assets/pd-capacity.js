(() => {
  const demo = document.getElementById("pd-capacity-demo");
  if (!demo) return;

  // Per-instance service rates from the chapter's two 16-GPU examples.
  const profiles = {
    prefill: { prefillRate: 4, decodeRate: 13.50, scale: 45 },
    decode: { prefillRate: 31.25, decodeRate: 2.98, scale: 100 },
  };
  const workload = demo.querySelector('[name="workload"]');
  const prefillInstances = demo.querySelector('[name="prefill-instances"]');
  const prefill = demo.querySelector("[data-prefill]");
  const decode = demo.querySelector("[data-decode]");
  const prefillBar = demo.querySelector("[data-prefill-bar]");
  const decodeBar = demo.querySelector("[data-decode-bar]");
  const scaleLabel = demo.querySelector("[data-scale]");
  const result = demo.querySelector("[data-result]");

  function render() {
    const { prefillRate, decodeRate, scale } = profiles[workload.value];
    const p = Number(prefillInstances.value);
    const d = 4 - p;
    const pCapacity = p * prefillRate;
    const dCapacity = d * decodeRate;
    const pLimits = pCapacity < dCapacity;
    const capacity = Math.min(pCapacity, dCapacity);
    const otherUtilization = 100 * capacity / Math.max(pCapacity, dCapacity);

    prefill.textContent = `${p} × ${prefillRate.toFixed(2)} = ${pCapacity.toFixed(2)} req/s`;
    decode.textContent = `${d} × ${decodeRate.toFixed(2)} = ${dCapacity.toFixed(2)} req/s`;
    prefillBar.style.width = `${100 * pCapacity / scale}%`;
    decodeBar.style.width = `${100 * dCapacity / scale}%`;
    scaleLabel.textContent = `${scale} req/s`;
    result.textContent = `${pLimits ? "P" : "D"} 池是瓶颈。满载上限 ${capacity.toFixed(2)} req/s，${pLimits ? "D" : "P"} 池利用率约 ${otherUtilization.toFixed(1)}%。`;
  }

  demo.addEventListener("change", render);
  render();
})();
