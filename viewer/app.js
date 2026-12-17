// viewer/app.js
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

let scene, camera, renderer, controls;
let pointCloud, pathLines, skeletonGroup, floorGroup;
let creaturesData = [];
let currentCreature = null;
let currentIdx = -1;
let isPlaying = false;
let flowT = 0.0;
let morph = null; // { from: Float32Array, start: ms } while blending between specimens

// Chapter II: chimeras
let mode = "flow";
let chimerasData = null;      // null until chimeras.json is loaded
let chimeraLoading = null;
let currentChimera = null;
let chimeraIdx = -1;
let chimeraCloud, chimeraBones, chimeraJoints;
let weightB = 0.0;            // weight of parent B, 0..1
let regen = 1.0;              // shown mix between the direct blend (0) and its regeneration (1)
let regenTarget = 1.0;
let sweeping = false;
let sweepDir = 1;
let chimeraMorph = null;      // { from: Float32Array, start: ms } between couples
let viewCenter = new THREE.Vector3();

const NOISE_COLOR = new THREE.Color(0x8da197);
const BONE_COLOR = new THREE.Color(0xe9e3d2);
const OCHRE = 0xd6a23e;
const BACKGROUND = 0x141c1a;
const PLAY_SPEED = 0.25; // flow time per second
const MORPH_MS = 700;
const POINT_SIZE = 0.028;
const PATH_EVERY = 2;   // draw a trail for one point in PATH_EVERY
const PATH_SUBDIV = 4;  // trail segments per solver step
const PATH_TAIL = 0.35; // trail length in flow time
const DEFAULT_CAM_OFFSET = new THREE.Vector3(1.9, 0.9, 2.3);
const PARENT_A = new THREE.Color(0x84b6c6);
const PARENT_B = new THREE.Color(OCHRE);
const SWEEP_SPEED = 0.16;   // weight per second
const REGEN_SPEED = 2.5;    // blend <-> regeneration per second
const CHIMERA_POINT_SIZE = 0.026;
// Couple names come from the experiment scripts, in French
const NAMES_EN = {
  "chien": "dog", "oiseau": "bird", "éléphant": "elephant", "crocodile": "crocodile", "girafe": "giraffe",
  "poisson": "fish", "rat": "rat", "abeille": "bee", "loup": "wolf", "fée ailée": "winged fairy",
  "mouton": "sheep", "serpent de mer": "sea serpent",
};
const english = (name) => NAMES_EN[name] || name;
const capital = (s) => s.charAt(0).toUpperCase() + s.slice(1);

const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const $ = (id) => document.getElementById(id);

function init() {
  const container = $("canvas-container");

  scene = new THREE.Scene();
  scene.background = new THREE.Color(BACKGROUND);
  scene.fog = new THREE.Fog(BACKGROUND, 3.0, 7.5);

  camera = new THREE.PerspectiveCamera(40, window.innerWidth / window.innerHeight, 0.05, 100);

  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  container.appendChild(renderer.domElement);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.minDistance = 0.8;
  controls.maxDistance = 8;
  // Slow turntable until the visitor takes the camera
  controls.autoRotate = !reducedMotion;
  controls.autoRotateSpeed = 0.6;
  controls.addEventListener("start", () => { controls.autoRotate = false; });

  floorGroup = new THREE.Group();
  scene.add(floorGroup);
  buildFloor();

  skeletonGroup = new THREE.Group();
  skeletonGroup.renderOrder = 2;
  scene.add(skeletonGroup);

  setupUI();
  loadData();
  animate();

  window.addEventListener("resize", onWindowResize);
}

// Points are shaded as small lit spheres, so the cloud reads as a volume.
// Colour follows flow time (sage noise -> bone) with light falling from above.
const POINT_VERTEX = /* glsl */ `
  uniform float uSize;
  uniform float uScale;
  uniform float uT;
  uniform float uFloorY;
  uniform vec3 uNoiseColor;
  uniform vec3 uBoneColor;
  uniform vec3 uGlowColor;
  attribute float aSpeed; // speed relative to the specimen's mean speed
  varying vec3 vColor;
  #include <fog_pars_vertex>
  void main() {
    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mvPosition;
    // Fast particles warm towards ochre and swell; all settle as the specimen forms
    float glow = smoothstep(0.7, 2.0, aSpeed) * (1.0 - smoothstep(0.8, 1.0, uT));
    gl_PointSize = uSize * uScale / -mvPosition.z * (1.0 + 0.5 * glow);
    float shade = 0.72 + 0.28 * clamp((position.y - uFloorY) / 1.1, 0.0, 1.0);
    vColor = mix(mix(uNoiseColor, uBoneColor, uT), uGlowColor, 0.75 * glow) * shade;
    #include <fog_vertex>
  }
`;

const POINT_FRAGMENT = /* glsl */ `
  varying vec3 vColor;
  #include <fog_pars_fragment>
  void main() {
    vec2 uv = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(uv, uv);
    if (r2 > 1.0) discard;
    vec3 n = vec3(uv.x, -uv.y, sqrt(1.0 - r2));
    float light = 0.55 + 0.45 * max(dot(n, normalize(vec3(-0.4, 0.7, 0.6))), 0.0);
    gl_FragColor = vec4(vColor * light, 1.0);
    #include <colorspace_fragment>
    #include <fog_fragment>
  }
`;

// Trails behind each particle: every vertex knows the flow time it was reached
// at, so drawing the trail up to t is a uniform change, not a geometry rebuild.
const PATH_VERTEX = /* glsl */ `
  attribute float aT;
  varying float vT;
  #include <fog_pars_vertex>
  void main() {
    vT = aT;
    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mvPosition;
    #include <fog_vertex>
  }
`;

const PATH_FRAGMENT = /* glsl */ `
  uniform float uT;
  uniform float uTail;
  uniform vec3 uOldColor;
  uniform vec3 uNewColor;
  varying float vT;
  #include <fog_pars_fragment>
  void main() {
    float age = uT - vT;
    if (age < 0.0 || age > uTail) discard;
    float fresh = 1.0 - age / uTail;
    // Trails clear away at the end so the finished specimen stands alone
    float alpha = 0.4 * fresh * fresh * (1.0 - smoothstep(0.85, 1.0, uT));
    gl_FragColor = vec4(mix(uOldColor, uNewColor, fresh), alpha);
    #include <colorspace_fragment>
    #include <fog_fragment>
  }
`;

// Catmull-Rom weights and their derivative at a in [0, 1]
function crWeights(a) {
  const a2 = a * a;
  const a3 = a2 * a;
  return [0.5 * (-a3 + 2 * a2 - a), 0.5 * (3 * a3 - 5 * a2 + 2),
          0.5 * (-3 * a3 + 4 * a2 + a), 0.5 * (a3 - a2)];
}
function crDerivWeights(a) {
  const a2 = a * a;
  return [0.5 * (-3 * a2 + 4 * a - 1), 0.5 * (9 * a2 - 10 * a),
          0.5 * (-9 * a2 + 8 * a + 1), 0.5 * (3 * a2 - 2 * a)];
}
// The four solver steps around segment i, clamped at both ends
function crSteps(steps, i) {
  const n = steps.length - 1;
  return [steps[Math.max(0, i - 1)], steps[i], steps[i + 1], steps[Math.min(n, i + 2)]];
}

const smoothstep01 = (x) => x * x * (3 - 2 * x);

function buildFloor() {
  // Faint concentric rings, like the base of a specimen jar
  const ringMat = new THREE.LineBasicMaterial({ color: 0x34423f, transparent: true, opacity: 0.55 });
  for (let r = 0.35; r <= 1.05; r += 0.35) {
    const pts = [];
    for (let a = 0; a <= 96; a++) {
      const th = (a / 96) * Math.PI * 2;
      pts.push(new THREE.Vector3(Math.cos(th) * r, 0, Math.sin(th) * r));
    }
    floorGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), ringMat));
  }

  // Soft contact shadow under the specimen
  const size = 128;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  const g = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  g.addColorStop(0, "rgba(0,0,0,0.35)");
  g.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  const shadow = new THREE.Mesh(
    new THREE.PlaneGeometry(1.8, 1.0),
    new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(canvas), transparent: true, depthWrite: false })
  );
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.y = 0.001;
  floorGroup.add(shadow);
}

function setupUI() {
  const slider = $("time-slider");
  const playBtn = $("play-btn");
  const skelBtn = $("toggle-skeleton-btn");
  const resetBtn = $("reset-cam-btn");
  const pathsBtn = $("toggle-paths-btn");

  slider.addEventListener("input", (e) => {
    setPlaying(false);
    setFlowTime(parseFloat(e.target.value));
  });

  playBtn.addEventListener("click", () => {
    if (!isPlaying && flowT >= 1.0) setFlowTime(0.0);
    setPlaying(!isPlaying);
  });

  skelBtn.addEventListener("click", () => {
    skeletonGroup.visible = !skeletonGroup.visible;
    skelBtn.setAttribute("aria-pressed", String(skeletonGroup.visible));
  });

  pathsBtn.addEventListener("click", () => {
    const on = pathsBtn.getAttribute("aria-pressed") !== "true";
    pathsBtn.setAttribute("aria-pressed", String(on));
    if (pathLines) pathLines.visible = on;
  });

  resetBtn.addEventListener("click", resetCamera);
  $("reset-cam-btn-2").addEventListener("click", resetCamera);

  document.querySelectorAll(".mode").forEach((b) => {
    b.addEventListener("click", () => setMode(b.dataset.mode));
  });

  $("weight-slider").addEventListener("input", (e) => {
    setSweeping(false);
    setWeight(parseFloat(e.target.value));
  });
  $("sweep-btn").addEventListener("click", () => {
    if (!sweeping) sweepDir = weightB >= 1 ? -1 : weightB <= 0 ? 1 : sweepDir;
    setSweeping(!sweeping);
  });
  $("toggle-regen-btn").addEventListener("click", () => {
    const on = $("toggle-regen-btn").getAttribute("aria-pressed") !== "true";
    $("toggle-regen-btn").setAttribute("aria-pressed", String(on));
    regenTarget = on ? 1 : 0;
    if (reducedMotion) regen = regenTarget;
    updateChimera();
  });
  $("toggle-bones-btn").addEventListener("click", () => {
    const on = $("toggle-bones-btn").getAttribute("aria-pressed") !== "true";
    $("toggle-bones-btn").setAttribute("aria-pressed", String(on));
    if (chimeraBones) chimeraBones.visible = chimeraJoints.visible = on;
  });

  window.addEventListener("keydown", (e) => {
    if (e.target.closest && e.target.closest("button, input")) {
      if (e.key === " " || e.key.startsWith("Arrow")) return;
    }
    const chim = mode === "chimera";
    if (e.key === " ") {
      e.preventDefault();
      (chim ? $("sweep-btn") : playBtn).click();
    } else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      const d = e.key === "ArrowRight" ? 0.05 : -0.05;
      if (chim) {
        setSweeping(false);
        setWeight(weightB + d);
      } else {
        setPlaying(false);
        setFlowTime(flowT + d);
      }
    } else if (e.key === "s") {
      (chim ? $("toggle-bones-btn") : skelBtn).click();
    } else if (e.key === "p" && !chim) {
      pathsBtn.click();
    } else if (e.key === "r" && chim) {
      $("toggle-regen-btn").click();
    } else if (/^[1-9]$/.test(e.key)) {
      const i = parseInt(e.key, 10) - 1;
      chim ? loadChimera(i) : loadCreature(i);
    }
  });
}

function setPlaying(on) {
  isPlaying = on;
  const btn = $("play-btn");
  btn.classList.toggle("is-playing", on);
  btn.setAttribute("aria-label", on ? "Pause flow" : "Play flow");
}

function setFlowTime(t) {
  flowT = Math.min(1, Math.max(0, t));
  const slider = $("time-slider");
  slider.value = flowT;
  slider.style.setProperty("--fill", `${flowT * 100}%`);
  $("time-val").textContent = flowT.toFixed(2);

  if (currentCreature) {
    const steps = currentCreature.trajectory.length - 1;
    $("step-val").textContent = `step ${Math.round(flowT * steps)} of ${steps}`;
    document.querySelectorAll("#ticks span").forEach((tick, i) => {
      tick.classList.toggle("passed", i / steps <= flowT + 1e-6);
    });
  }
  updatePointCloud(flowT);
}

function setStatus(html) {
  $("status").innerHTML = html;
}

// "Lion (Felidae)" -> ["Lion", "Felidae"]
function splitName(name) {
  const m = name.match(/^(.*?)\s*\((.*)\)\s*$/);
  return m ? [m[1], m[2]] : [name, ""];
}

function loadData() {
  fetch("data/creatures.json")
    .then((res) => {
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return res.json();
    })
    .then((data) => {
      creaturesData = data.creatures;
      // Flatten each step once so the per-frame interpolation reads typed arrays
      creaturesData.forEach((c) => {
        c._steps = c.trajectory.map((pts) => Float32Array.from(pts.flat()));
        // Mean distance a point travels per unit of flow time, the reference for the glow
        const first = c._steps[0];
        const last = c._steps[c._steps.length - 1];
        let total = 0;
        for (let j = 0; j < first.length; j += 3) {
          total += Math.hypot(last[j] - first[j], last[j + 1] - first[j + 1], last[j + 2] - first[j + 2]);
        }
        c._meanSpeed = total / (first.length / 3);
      });
      if (location.hash === "#chimeras") {
        setMode("chimera");
        return;
      }
      buildSpecimenList();
      loadCreature(0);
      if (!reducedMotion) {
        setFlowTime(0.0);
        setPlaying(true);
      }
    })
    .catch((err) => {
      console.warn("Could not load creatures.json:", err);
      $("specimen-name").textContent = "No specimens";
      setStatus(
        "No trajectories found in <code>viewer/data/creatures.json</code>. " +
        "Run <code>python scripts/sample_and_export.py</code>, then reload this page."
      );
    });
}

function buildSpecimenList() {
  const list = $("specimen-list");
  list.innerHTML = "";
  if (mode === "chimera") {
    (chimerasData || []).forEach((c, i) => {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.innerHTML = `<span class="label"></span><span class="key">${i + 1}</span>`;
      const [a, b] = c.parents.map(english);
      btn.querySelector(".label").textContent = `${capital(a)} × ${b}`;
      btn.addEventListener("click", () => loadChimera(i));
      li.appendChild(btn);
      list.appendChild(li);
    });
    return;
  }
  creaturesData.forEach((c, i) => {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    const [common] = splitName(c.name);
    btn.innerHTML = `<span class="label"></span><span class="key">${i + 1}</span>`;
    btn.querySelector(".label").textContent = common;
    btn.title = c.name;
    btn.addEventListener("click", () => loadCreature(i));
    li.appendChild(btn);
    list.appendChild(li);
  });
}

function buildTicks(steps) {
  const ticks = $("ticks");
  ticks.innerHTML = "";
  for (let i = 0; i <= steps; i++) {
    const tick = document.createElement("span");
    tick.style.left = `${(i / steps) * 100}%`;
    if (i % 5 === 0) tick.classList.add("major");
    ticks.appendChild(tick);
  }
}

function loadCreature(idx) {
  if (!creaturesData[idx] || idx === currentIdx) return;
  // Particles drift from the old specimen into the new one instead of jumping
  if (pointCloud && currentCreature && !reducedMotion &&
      pointCloud.geometry.attributes.position.count === creaturesData[idx].trajectory[0].length) {
    morph = { from: pointCloud.geometry.attributes.position.array.slice(), start: performance.now() };
  }
  currentIdx = idx;
  currentCreature = creaturesData[idx];

  const [common, family] = splitName(currentCreature.name);
  $("specimen-name").textContent = common;
  $("specimen-family").textContent =
    currentCreature.type === "hybrid" ? `Hybrid: ${family}` : family;
  document.querySelectorAll("#specimen-list button").forEach((b, i) => {
    b.setAttribute("aria-current", String(i === idx));
  });

  const traj = currentCreature.trajectory;
  buildTicks(traj.length - 1);
  $("point-count").textContent = traj[0].length;
  $("joint-count").textContent = currentCreature.joints.length;
  $("facts-extra").textContent = "";

  // Rest the floor under the final shape and aim the camera at its centre
  const final = traj[traj.length - 1];
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  final.forEach((p) => {
    for (let k = 0; k < 3; k++) {
      if (p[k] < min[k]) min[k] = p[k];
      if (p[k] > max[k]) max[k] = p[k];
    }
  });
  floorGroup.position.set((min[0] + max[0]) / 2, min[1] - 0.01, (min[2] + max[2]) / 2);
  currentCreature._center = new THREE.Vector3(
    (min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2
  );
  viewCenter.copy(currentCreature._center);
  if (!camera.userData.placed) {
    resetCamera();
    camera.userData.placed = true;
  }

  buildSkeleton();
  buildPaths();
  buildPointCloud(final.length);
  setFlowTime(flowT);
}

function resetCamera() {
  const c = viewCenter;
  // Back off on portrait screens so the whole body fits the narrow frustum
  const fit = Math.max(1, 0.8 / camera.aspect);
  // On portrait screens the controls cover the bottom: aim lower so the body sits higher
  const aim = c.clone();
  aim.y -= 0.35 * (fit - 1);
  controls.target.copy(aim);
  camera.position.copy(aim).addScaledVector(DEFAULT_CAM_OFFSET, fit);
  const dist = DEFAULT_CAM_OFFSET.length() * fit;
  scene.fog.near = dist;
  scene.fog.far = dist * 2.4;
  controls.update();
}

function buildSkeleton() {
  while (skeletonGroup.children.length > 0) {
    const child = skeletonGroup.children[0];
    child.geometry.dispose();
    skeletonGroup.remove(child);
  }

  const joints = currentCreature.joints;
  const parents = currentCreature.joint_parents;

  // Drawn through the cloud so the conditioning stays visible at t = 1
  const jointMat = new THREE.MeshBasicMaterial({ color: OCHRE, depthTest: false, transparent: true });
  const boneMat = new THREE.LineBasicMaterial({ color: OCHRE, depthTest: false, transparent: true, opacity: 0.75 });

  joints.forEach((j) => {
    const m = new THREE.Mesh(new THREE.SphereGeometry(0.012, 10, 10), jointMat);
    m.position.set(j[0], j[1], j[2]);
    m.renderOrder = 2;
    skeletonGroup.add(m);
  });

  const segs = [];
  for (let c = 1; c < joints.length; c++) {
    const p = parents[c];
    if (p >= 0) segs.push(...joints[p], ...joints[c]);
  }
  const boneGeo = new THREE.BufferGeometry();
  boneGeo.setAttribute("position", new THREE.Float32BufferAttribute(segs, 3));
  const bones = new THREE.LineSegments(boneGeo, boneMat);
  bones.renderOrder = 2;
  skeletonGroup.add(bones);
}

function buildPointCloud(numPoints) {
  if (pointCloud && pointCloud.geometry.attributes.position.count === numPoints) return;
  if (pointCloud) {
    scene.remove(pointCloud);
    pointCloud.geometry.dispose();
  }
  const geo = new THREE.BufferGeometry();
  const pos = new THREE.BufferAttribute(new Float32Array(numPoints * 3), 3);
  pos.setUsage(THREE.DynamicDrawUsage);
  geo.setAttribute("position", pos);
  const speed = new THREE.BufferAttribute(new Float32Array(numPoints), 1);
  speed.setUsage(THREE.DynamicDrawUsage);
  geo.setAttribute("aSpeed", speed);
  const mat = new THREE.ShaderMaterial({
    vertexShader: POINT_VERTEX,
    fragmentShader: POINT_FRAGMENT,
    fog: true,
    uniforms: THREE.UniformsUtils.merge([
      THREE.UniformsLib.fog,
      {
        uSize: { value: POINT_SIZE },
        uScale: { value: 1 },
        uT: { value: 0 },
        uFloorY: { value: 0 },
        uNoiseColor: { value: NOISE_COLOR },
        uBoneColor: { value: BONE_COLOR },
        uGlowColor: { value: new THREE.Color(OCHRE) },
      },
    ]),
  });
  pointCloud = new THREE.Points(geo, mat);
  updatePointScale();
  pointCloud.frustumCulled = false;
  scene.add(pointCloud);
}

function buildPaths() {
  const visible = $("toggle-paths-btn").getAttribute("aria-pressed") === "true";
  if (pathLines) {
    scene.remove(pathLines);
    pathLines.geometry.dispose();
    pathLines.material.dispose();
  }
  const steps = currentCreature._steps;
  const numSteps = steps.length - 1;
  const numPaths = Math.ceil(steps[0].length / 3 / PATH_EVERY);
  const segs = numSteps * PATH_SUBDIV;
  const positions = new Float32Array(numPaths * segs * 2 * 3);
  const times = new Float32Array(numPaths * segs * 2);

  // Sample the same curve the particles follow, as segment pairs
  const samples = [];
  for (let s = 0; s <= segs; s++) {
    const i = Math.min(numSteps - 1, Math.floor(s / PATH_SUBDIV));
    samples.push({ t: s / segs, P: crSteps(steps, i), w: crWeights(s / PATH_SUBDIV - i) });
  }
  let v = 0;
  for (let p = 0; p < numPaths; p++) {
    const base = p * PATH_EVERY * 3;
    for (let s = 0; s < segs; s++) {
      for (const smp of [samples[s], samples[s + 1]]) {
        const [P0, P1, P2, P3] = smp.P;
        const [w0, w1, w2, w3] = smp.w;
        for (let k = 0; k < 3; k++) {
          const j = base + k;
          positions[v * 3 + k] = w0 * P0[j] + w1 * P1[j] + w2 * P2[j] + w3 * P3[j];
        }
        times[v++] = smp.t;
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setAttribute("aT", new THREE.BufferAttribute(times, 1));
  const mat = new THREE.ShaderMaterial({
    vertexShader: PATH_VERTEX,
    fragmentShader: PATH_FRAGMENT,
    fog: true,
    transparent: true,
    depthWrite: false,
    uniforms: THREE.UniformsUtils.merge([
      THREE.UniformsLib.fog,
      {
        uT: { value: flowT },
        uTail: { value: PATH_TAIL },
        uOldColor: { value: NOISE_COLOR },
        uNewColor: { value: new THREE.Color(OCHRE) },
      },
    ]),
  });
  pathLines = new THREE.LineSegments(geo, mat);
  pathLines.frustumCulled = false;
  pathLines.visible = visible;
  scene.add(pathLines);
}

function updatePointCloud(tVal) {
  if (!currentCreature || !pointCloud) return;
  const steps = currentCreature._steps;
  const numSteps = steps.length - 1;

  // Catmull-Rom through the solver steps, so motion has no kink at each step
  const stepFloat = tVal * numSteps;
  const i1 = Math.min(numSteps - 1, Math.floor(stepFloat));
  const a = stepFloat - i1;
  const [P0, P1, P2, P3] = crSteps(steps, i1);
  const [w0, w1, w2, w3] = crWeights(a);
  const [d0, d1, d2, d3] = crDerivWeights(a);
  // d/dt = d/da * numSteps; divide by the mean speed so 1 means a typical particle
  const speedScale = numSteps / currentCreature._meanSpeed;

  let m = 0;
  if (morph) {
    const k = Math.min(1, (performance.now() - morph.start) / MORPH_MS);
    m = 1 - smoothstep01(k);
    if (k >= 1) morph = null;
  }

  const pos = pointCloud.geometry.attributes.position;
  const out = pos.array;
  const speed = pointCloud.geometry.attributes.aSpeed;
  for (let j = 0; j < out.length; j += 3) {
    let s2 = 0;
    for (let k = j; k < j + 3; k++) {
      const v = w0 * P0[k] + w1 * P1[k] + w2 * P2[k] + w3 * P3[k];
      out[k] = m > 0 ? v + (morph.from[k] - v) * m : v;
      const d = d0 * P0[k] + d1 * P1[k] + d2 * P2[k] + d3 * P3[k];
      s2 += d * d;
    }
    speed.array[j / 3] = Math.sqrt(s2) * speedScale;
  }
  pos.needsUpdate = true;
  speed.needsUpdate = true;

  const u = pointCloud.material.uniforms;
  u.uT.value = tVal;
  u.uFloorY.value = floorGroup.position.y;
  if (pathLines) pathLines.material.uniforms.uT.value = tVal;
}

// Same attenuation as PointsMaterial: world size scaled by half the drawing-buffer height
function updatePointScale() {
  if (pointCloud) pointCloud.material.uniforms.uScale.value = renderer.domElement.height / 2;
  if (chimeraCloud) chimeraCloud.material.uniforms.uScale.value = renderer.domElement.height / 2;
}

// ---------------------------------------------------------------------------
// Chapter II: chimeras. Each couple holds a few weights; every cloud is matched
// point for point to its neighbours, so weights and the regeneration morph.

const CHIMERA_VERTEX = /* glsl */ `
  uniform float uSize;
  uniform float uScale;
  uniform float uFloorY;
  uniform vec3 uColorA;
  uniform vec3 uColorB;
  attribute float aShare;
  varying vec3 vColor;
  #include <fog_pars_vertex>
  void main() {
    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mvPosition;
    gl_PointSize = uSize * uScale / -mvPosition.z;
    float shade = 0.7 + 0.3 * clamp((position.y - uFloorY) / 1.2, 0.0, 1.0);
    // Shared ground (share near 0.5) bleaches towards bone, so the seams read
    float mid = 1.0 - abs(aShare - 0.5) * 2.0;
    vec3 c = mix(mix(uColorA, uColorB, smoothstep(0.0, 1.0, aShare)), vec3(0.91, 0.89, 0.82), 0.35 * mid);
    vColor = c * shade;
    #include <fog_vertex>
  }
`;

function setMode(next) {
  if (next === mode && (next === "flow" || chimerasData)) return;
  mode = next;
  document.querySelectorAll(".mode").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === mode)));
  const chim = mode === "chimera";
  $("flow-panel").hidden = chim;
  $("blend-panel").hidden = !chim;
  $("caption-flow").hidden = chim;
  $("caption-chimera").hidden = !chim;
  $("legend").hidden = !chim;
  history.replaceState(null, "", chim ? "#chimeras" : location.pathname + location.search);
  setPlaying(false);
  setSweeping(false);
  for (const o of [pointCloud, pathLines, skeletonGroup]) if (o) o.visible = !chim && (o !== pathLines || $("toggle-paths-btn").getAttribute("aria-pressed") === "true") && (o !== skeletonGroup || $("toggle-skeleton-btn").getAttribute("aria-pressed") === "true");
  const bonesOn = $("toggle-bones-btn").getAttribute("aria-pressed") === "true";
  if (chimeraCloud) chimeraCloud.visible = chim;
  if (chimeraBones) chimeraBones.visible = chimeraJoints.visible = chim && bonesOn;

  if (chim) {
    loadChimeras().then(() => {
      if (mode !== "chimera") return;
      buildSpecimenList();
      const i = Math.max(0, chimeraIdx);
      chimeraIdx = -1;
      loadChimera(i);
      if (!reducedMotion) setSweeping(true);
    });
  } else {
    buildSpecimenList();
    const i = currentIdx;
    currentIdx = -1;
    if (creaturesData.length) {
      loadCreature(Math.max(0, i));
      resetCamera();
    }
  }
}

function loadChimeras() {
  if (chimerasData) return Promise.resolve();
  if (chimeraLoading) return chimeraLoading;
  $("specimen-name").textContent = "Loading chimeras";
  $("specimen-family").textContent = "";
  chimeraLoading = fetch("data/chimeras.json")
    .then((res) => {
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return res.json();
    })
    .then((data) => {
      chimerasData = data.chimeras;
      chimerasData.forEach((c) => {
        // Stages ordered by weight of B, each flattened once
        c.stages.sort((x, y) => x.weight_a - y.weight_a).reverse();
        c._b = c.stages.map((s) => 1 - s.weight_a);
        c._blend = c.stages.map((s) => Float32Array.from(s.blend.flat()));
        c._regen = c.stages.map((s) => Float32Array.from(s.regen.flat()));
        c._blendShare = c.stages.map((s) => Float32Array.from(s.blend_share_b));
        c._regenShare = c.stages.map((s) => Float32Array.from(s.regen_share_b));
        c._joints = c.stages.map((s) => Float32Array.from(s.joints.flat()));
        let top = 0;
        c.stages.forEach((s) => s.blend.concat(s.regen).forEach((p) => { if (p[1] > top) top = p[1]; }));
        c._center = new THREE.Vector3(0, top / 2, 0);
      });
      setStatus("");
    })
    .catch((err) => {
      console.warn("Could not load chimeras.json:", err);
      chimerasData = [];
      $("specimen-name").textContent = "No chimeras";
      setStatus("No chimeras found in <code>viewer/data/chimeras.json</code>. " +
        "Run <code>python scripts/export_viewer_chimeras.py</code>, then reload this page.");
    });
  return chimeraLoading;
}

function loadChimera(idx) {
  if (!chimerasData || !chimerasData[idx] || idx === chimeraIdx) return;
  const n = chimerasData[idx].stages[0].blend.length;
  if (chimeraCloud && currentChimera && !reducedMotion && chimeraCloud.geometry.attributes.position.count === n) {
    chimeraMorph = { from: chimeraCloud.geometry.attributes.position.array.slice(), start: performance.now() };
  }
  chimeraIdx = idx;
  currentChimera = chimerasData[idx];
  const [a, b] = currentChimera.parents.map(english);
  $("specimen-name").textContent = `${capital(a)} × ${b}`;
  $("specimen-family").textContent = "Articulation-XL2.0, fused rig";
  $("legend-a").textContent = capital(a);
  $("legend-b").textContent = capital(b);
  $("end-a").textContent = capital(a);
  $("end-b").textContent = capital(b);
  document.querySelectorAll("#specimen-list button").forEach((btn, i) => btn.setAttribute("aria-current", String(i === idx)));

  const ticks = $("weight-ticks");
  ticks.innerHTML = "";
  currentChimera._b.forEach((wb) => {
    const t = document.createElement("span");
    t.style.left = `${wb * 100}%`;
    t.classList.add("major");
    ticks.appendChild(t);
  });
  const stage = currentChimera.stages[0];
  $("point-count").textContent = n;
  $("joint-count").textContent = stage.joint_parents.length;
  $("facts-extra").textContent = `, ${currentChimera.stages.length} weights`;

  floorGroup.position.set(0, -0.01, 0);
  viewCenter.copy(currentChimera._center);
  resetCamera();

  buildChimeraObjects(n, stage.joint_parents.length);
  setWeight(weightB);
}

function buildChimeraObjects(numPoints, numJoints) {
  if (!chimeraCloud || chimeraCloud.geometry.attributes.position.count !== numPoints) {
    if (chimeraCloud) {
      scene.remove(chimeraCloud);
      chimeraCloud.geometry.dispose();
    }
    const geo = new THREE.BufferGeometry();
    const pos = new THREE.BufferAttribute(new Float32Array(numPoints * 3), 3);
    pos.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute("position", pos);
    const share = new THREE.BufferAttribute(new Float32Array(numPoints), 1);
    share.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute("aShare", share);
    const mat = new THREE.ShaderMaterial({
      vertexShader: CHIMERA_VERTEX,
      fragmentShader: POINT_FRAGMENT,
      fog: true,
      uniforms: THREE.UniformsUtils.merge([
        THREE.UniformsLib.fog,
        {
          uSize: { value: CHIMERA_POINT_SIZE },
          uScale: { value: renderer.domElement.height / 2 },
          uFloorY: { value: 0 },
          uColorA: { value: PARENT_A },
          uColorB: { value: PARENT_B },
        },
      ]),
    });
    chimeraCloud = new THREE.Points(geo, mat);
    chimeraCloud.frustumCulled = false;
    scene.add(chimeraCloud);
  }

  // Bones and joints are rebuilt per couple; their positions move with the weight
  if (chimeraBones) {
    scene.remove(chimeraBones, chimeraJoints);
    chimeraBones.geometry.dispose();
    chimeraJoints.geometry.dispose();
  }
  const parents = currentChimera.stages[0].joint_parents;
  const numBones = parents.filter((p) => p >= 0).length;
  const bgeo = new THREE.BufferGeometry();
  bgeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(numBones * 6), 3).setUsage(THREE.DynamicDrawUsage));
  bgeo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(numBones * 6), 3).setUsage(THREE.DynamicDrawUsage));
  chimeraBones = new THREE.LineSegments(bgeo, new THREE.LineBasicMaterial({
    vertexColors: true, depthTest: false, transparent: true, opacity: 0.6,
  }));
  chimeraBones.renderOrder = 2;
  chimeraBones.frustumCulled = false;
  chimeraJoints = new THREE.InstancedMesh(
    new THREE.SphereGeometry(0.007, 8, 8),
    new THREE.MeshBasicMaterial({ depthTest: false, transparent: true }),
    numJoints
  );
  chimeraJoints.renderOrder = 2;
  chimeraJoints.frustumCulled = false;
  const on = mode === "chimera" && $("toggle-bones-btn").getAttribute("aria-pressed") === "true";
  chimeraBones.visible = chimeraJoints.visible = on;
  scene.add(chimeraBones, chimeraJoints);
}

function setSweeping(on) {
  sweeping = on;
  const btn = $("sweep-btn");
  btn.classList.toggle("is-playing", on);
  btn.setAttribute("aria-label", on ? "Pause sweep" : "Sweep weights");
}

function setWeight(wb) {
  weightB = Math.min(1, Math.max(0, wb));
  const slider = $("weight-slider");
  slider.value = weightB;
  $("weight-a").textContent = Math.round((1 - weightB) * 100);
  $("weight-b").textContent = Math.round(weightB * 100);
  updateChimera();
}

// The stage pair around weight wb and the position between them
function stageAt(c, wb) {
  const b = c._b;
  let i = 0;
  while (i < b.length - 2 && wb > b[i + 1]) i++;
  const a = b[i + 1] > b[i] ? Math.min(1, Math.max(0, (wb - b[i]) / (b[i + 1] - b[i]))) : 0;
  return [i, a];
}

const _m = new THREE.Matrix4();
const _c = new THREE.Color();
function updateChimera() {
  const c = currentChimera;
  if (!c || !chimeraCloud) return;
  const [i, a] = stageAt(c, weightB);
  const r = regen;
  const B0 = c._blend[i], B1 = c._blend[i + 1], R0 = c._regen[i], R1 = c._regen[i + 1];
  const S0 = c._blendShare[i], S1 = c._blendShare[i + 1], T0 = c._regenShare[i], T1 = c._regenShare[i + 1];

  let m = 0;
  if (chimeraMorph) {
    const k = Math.min(1, (performance.now() - chimeraMorph.start) / MORPH_MS);
    m = 1 - smoothstep01(k);
    if (k >= 1) chimeraMorph = null;
  }
  const pos = chimeraCloud.geometry.attributes.position;
  const out = pos.array;
  const share = chimeraCloud.geometry.attributes.aShare.array;
  for (let j = 0; j < out.length; j++) {
    const blend = B0[j] + (B1[j] - B0[j]) * a;
    const re = R0[j] + (R1[j] - R0[j]) * a;
    const v = blend + (re - blend) * r;
    out[j] = m > 0 ? v + (chimeraMorph.from[j] - v) * m : v;
  }
  for (let p = 0; p < share.length; p++) {
    const sb = S0[p] + (S1[p] - S0[p]) * a;
    const sr = T0[p] + (T1[p] - T0[p]) * a;
    share[p] = sb + (sr - sb) * r;
  }
  pos.needsUpdate = true;
  chimeraCloud.geometry.attributes.aShare.needsUpdate = true;
  chimeraCloud.material.uniforms.uFloorY.value = floorGroup.position.y;

  // Skeleton: joints, presence and parent share interpolated between the two stages
  const s0 = c.stages[i], s1 = c.stages[i + 1];
  const J0 = c._joints[i], J1 = c._joints[i + 1];
  const joint = (k, axis) => J0[3 * k + axis] + (J1[3 * k + axis] - J0[3 * k + axis]) * a;
  const presence = (k) => s0.presence[k] + (s1.presence[k] - s0.presence[k]) * a;
  const jshare = (k) => s0.joint_share_b[k] + (s1.joint_share_b[k] - s0.joint_share_b[k]) * a;
  const bp = chimeraBones.geometry.attributes.position.array;
  const bc = chimeraBones.geometry.attributes.color.array;
  let v = 0;
  s0.joint_parents.forEach((p, k) => {
    if (p < 0) return;
    const pr = Math.min(presence(k), presence(p));
    for (const [q, end] of [[p, 0], [k, 1]]) {
      // An absent bone shrinks into its parent joint
      const t = end === 0 ? 0 : Math.min(1, pr * 4);
      for (let ax = 0; ax < 3; ax++) bp[3 * v + ax] = joint(p, ax) + (joint(q, ax) - joint(p, ax)) * t;
      _c.copy(PARENT_A).lerp(PARENT_B, jshare(q)).multiplyScalar(0.35 + 0.65 * Math.min(1, pr * 2));
      bc[3 * v] = _c.r; bc[3 * v + 1] = _c.g; bc[3 * v + 2] = _c.b;
      v++;
    }
  });
  chimeraBones.geometry.attributes.position.needsUpdate = true;
  chimeraBones.geometry.attributes.color.needsUpdate = true;
  for (let k = 0; k < s0.joint_parents.length; k++) {
    const sc = Math.min(1, presence(k) * 3);
    _m.makeScale(sc, sc, sc).setPosition(joint(k, 0), joint(k, 1), joint(k, 2));
    chimeraJoints.setMatrixAt(k, _m);
    chimeraJoints.setColorAt(k, _c.copy(PARENT_A).lerp(PARENT_B, jshare(k)));
  }
  chimeraJoints.instanceMatrix.needsUpdate = true;
  if (chimeraJoints.instanceColor) chimeraJoints.instanceColor.needsUpdate = true;

  const perceived = s0.perceived_b + (s1.perceived_b - s0.perceived_b) * a;
  $("perceived").textContent = regen > 0.5
    ? `resembles ${english(c.parents[1])} at ${Math.round(perceived * 100)}%`
    : "direct blend";
}

function onWindowResize() {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
  updatePointScale();
}

let lastFrame = performance.now();
function animate(now = performance.now()) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.1, (now - lastFrame) / 1000);
  lastFrame = now;

  if (isPlaying) {
    const next = flowT + dt * PLAY_SPEED;
    setFlowTime(next);
    if (next >= 1.0) setPlaying(false);
  } else if (morph) {
    updatePointCloud(flowT);
  }

  if (mode === "chimera" && currentChimera) {
    let dirty = !!chimeraMorph;
    if (regen !== regenTarget) {
      const step = dt * REGEN_SPEED;
      regen = Math.abs(regenTarget - regen) <= step ? regenTarget : regen + Math.sign(regenTarget - regen) * step;
      dirty = true;
    }
    if (sweeping) {
      let next = weightB + sweepDir * dt * SWEEP_SPEED;
      if (next >= 1 || next <= 0) {
        next = Math.min(1, Math.max(0, next));
        sweepDir = -sweepDir;
      }
      setWeight(next);
    } else if (dirty) {
      updateChimera();
    }
  }

  controls.update();
  renderer.render(scene, camera);
}

// Modules run after the document is parsed, so the DOM is ready here
init();
