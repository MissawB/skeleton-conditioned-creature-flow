// Times the exported velocity network with ONNX Runtime Web on WebGPU: Euler 10 in JS, one creature per run.
// Results land in window.benchResults so that a driven browser can read them.
const POINT_COUNTS = [2048, 4096, 8192];
const statusEl = document.getElementById("status");
const log = (line) => { statusEl.textContent += "\n" + line; };

function gaussian(n) {
  const out = new Float32Array(n);
  for (let i = 0; i < n; i += 2) {
    const u = Math.max(Math.random(), 1e-12), v = Math.random();
    const r = Math.sqrt(-2 * Math.log(u));
    out[i] = r * Math.cos(2 * Math.PI * v);
    if (i + 1 < n) out[i + 1] = r * Math.sin(2 * Math.PI * v);
  }
  return out;
}

function skeletonFeeds(sample) {
  const J = sample.parents.length, s = sample.data_scale;
  return {
    joints: new ort.Tensor("float32", Float32Array.from(sample.joints.flat().map((v) => v * s)), [1, J, 3]),
    parents: new ort.Tensor("int64", BigInt64Array.from(sample.parents.map((p) => BigInt(p))), [1, J]),
    presence: new ort.Tensor("float32", Float32Array.from(sample.presence), [1, J]),
    joint_mask: new ort.Tensor("bool", new Uint8Array(J).fill(1), [1, J]),
    z: new ort.Tensor("float32", Float32Array.from(sample.z), [1, sample.z.length]),
  };
}

async function generate(session, feeds, noise, numPoints, steps) {
  const x = Float32Array.from(noise);
  for (let i = 0; i < steps; i++) {
    const out = await session.run({
      ...feeds,
      x_t: new ort.Tensor("float32", x, [1, numPoints, 3]),
      t: new ort.Tensor("float32", Float32Array.of(i / steps), [1]),
    });
    const v = out.velocity.data;
    for (let k = 0; k < x.length; k++) x[k] += v[k] / steps;
  }
  return x;
}

async function main() {
  const power = new URLSearchParams(location.search).get("power") || "high-performance";
  window.benchResults = [];
  try {
    if (!navigator.gpu) throw new Error("WebGPU indisponible dans ce navigateur");
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: power });
    const info = adapter && (adapter.info || (adapter.requestAdapterInfo && await adapter.requestAdapterInfo()));
    const adapterName = info ? [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(" ") : "inconnu";
    ort.env.webgpu.powerPreference = power;
    log(`Adaptateur (${power}) : ${adapterName}`);

    const sample = await (await fetch("sample.json")).json();
    const began = performance.now();
    const session = await ort.InferenceSession.create("model.onnx", { executionProviders: ["webgpu"] });
    log(`Session créée en ${((performance.now() - began) / 1000).toFixed(1)} s`);
    const feeds = skeletonFeeds(sample);
    const s = sample.data_scale;

    // Parity with PyTorch on the exported noise (2048 points)
    const ref = sample.reference.flat();
    const x = await generate(session, feeds, sample.noise.flat(), 2048, sample.num_steps);
    let maxDiff = 0;
    for (let k = 0; k < x.length; k++) maxDiff = Math.max(maxDiff, Math.abs(x[k] / s - ref[k]));
    window.benchParity = maxDiff;
    log(`Écart max avec PyTorch (2048 points) : ${maxDiff.toExponential(2)}`);

    const body = document.querySelector("#results tbody");
    for (const n of POINT_COUNTS) {
      const noise = gaussian(n * 3);
      await generate(session, feeds, noise, n, 1);              // warm-up, not counted
      const t0 = performance.now();
      await generate(session, feeds, noise, n, sample.num_steps);
      const seconds = (performance.now() - t0) / 1000;
      window.benchResults.push({ points: n, seconds, adapter: adapterName, power });
      const row = body.insertRow();
      row.insertCell().textContent = n;
      row.insertCell().textContent = seconds.toFixed(2);
      log(`${n} points : ${seconds.toFixed(2)} s`);
    }
    log("Terminé.");
  } catch (err) {
    window.benchError = String(err && err.message || err);
    log("Erreur : " + window.benchError);
  }
}

main();
