// 3D view of the flood predictions. The Python server does all modelling; this file only draws.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

const $ = (id) => document.getElementById(id);
const RELIEF = 18;          // vertical exaggeration, stated in the legend
const WET = 0.05;           // metres; shallower water is not drawn
const TEXTURE = 1024;
const KPIS = [
  ["peak_land_depth_m", "Deepest water on land", 2, "m"],
  ["flooded_land_km2", "Flooded land, over 0.1 m deep", 2, "sq km"],
  ["expected_loss_musd", "Average damage", 1, "M USD"],
  ["cvar_95_loss_musd", "Worst damage", 1, "M USD"],
];
const RAMPS = {
  depth: ["#a9d8ea", "#3f9bca", "#12609c", "#082f63"],
  change: ["#1f63a8", "#7fb2d8", "#efece2", "#e79a76", "#b03a1c"],
  chance: ["#efece2", "#b39ad0", "#5b2a94"],
};
const LAND = ["#8fae8a", "#b4bf94", "#d3cba6", "#ddd6c4"];

let scene3, size, cell, result = null, mode = "depth", depthMax = 2, changeMax = 0.4;
const renderer = new THREE.WebGLRenderer({ canvas: $("view"), antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.localClippingEnabled = true;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
const world = new THREE.Scene();
world.background = new THREE.Color("#d5e1e4");
const camera = new THREE.PerspectiveCamera(36, 1, 1, 1000);
const orbit = new OrbitControls(camera, $("view"));
orbit.maxPolarAngle = 1.5;
orbit.minDistance = 30;
orbit.maxDistance = 330;
orbit.addEventListener("change", draw);
world.add(new THREE.HemisphereLight("#ffffff", "#8b9a94", 1.9));
const sun = new THREE.DirectionalLight("#fff4de", 2.3);
sun.position.set(-90, 95, 25);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -95, right: 95, top: 95, bottom: -95, near: 10, far: 300 });
sun.shadow.normalBias = 0.6;
world.add(sun);

// Left of the divider belongs to "other", right of it to "chosen".
const clip = { other: [new THREE.Plane(new THREE.Vector3(-1, 0, 0), 0)], chosen: [new THREE.Plane(new THREE.Vector3(1, 0, 0), 0)] };
const layers = { other: new THREE.Group(), chosen: new THREE.Group() };
world.add(layers.other, layers.chosen);
const wall = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ color: "#f0a92e", side: THREE.DoubleSide }));
world.add(wall);

let queued = false;
function draw() {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => { queued = false; renderer.render(world, camera); });
}

function resize() {
  const { clientWidth: w, clientHeight: h } = $("view").parentElement;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  draw();
}

function resetView() {
  const far = Math.max(1, 1.3 / camera.aspect);
  orbit.target.set(0, 0, 0);
  camera.position.set(-30 * far, 128 * far, 172 * far);
  orbit.update();
  draw();
}

const up = (metres) => metres / cell * RELIEF;
const px = (col) => col - (size - 1) / 2;

function ramp(colors) {
  const stops = colors.map((c) => new THREE.Color().setStyle(c, THREE.LinearSRGBColorSpace));
  return (t) => {
    const s = Math.min(Math.max(t, 0), 1) * (stops.length - 1), i = Math.min(Math.floor(s), stops.length - 2);
    return stops[i].clone().lerp(stops[i + 1], s - i);
  };
}

// Paint land colour, contour lines every 2 m and, if given, one data layer on a canvas.
function paint(values, colors, scale, strength) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = TEXTURE;
  const ctx = canvas.getContext("2d"), image = ctx.createImageData(TEXTURE, TEXTURE), out = image.data;
  const steps = 255, table = (list) => Array.from({ length: steps + 1 }, (_, i) => ramp(list)(i / steps)).map((c) => [c.r * 255, c.g * 255, c.b * 255]);
  const land = table(LAND), over = values && table(colors), dem = scene3.dem, top = 16, k = (size - 1) / (TEXTURE - 1);
  for (let y = 0; y < TEXTURE; y++) {
    const r = Math.min(Math.floor(y * k), size - 2), fy = y * k - r;
    for (let x = 0; x < TEXTURE; x++) {
      const c = Math.min(Math.floor(x * k), size - 2), fx = x * k - c, a = r * size + c, b = a + size;
      const mix = (f) => (f[a] * (1 - fx) + f[a + 1] * fx) * (1 - fy) + (f[b] * (1 - fx) + f[b + 1] * fx) * fy;
      const z = mix(dem), slope = Math.hypot(dem[a + 1] - dem[a], dem[b] - dem[a]) * k + 1e-4;
      let color = land[Math.round(Math.min(z / top, 1) * steps)];
      if (values) {
        const t = Math.min(Math.max(scale(mix(values)), 0), 1), s = strength(t), o = over[Math.round(t * steps)];
        color = [0, 1, 2].map((i) => color[i] * (1 - s) + o[i] * s);
      }
      const near = Math.abs(z / 2 - Math.round(z / 2)) * 2 / slope;
      const shade = z > 1 && near < 1 ? 0.84 : 1, p = (y * TEXTURE + x) * 4;
      out[p] = color[0] * shade; out[p + 1] = color[1] * shade; out[p + 2] = color[2] * shade; out[p + 3] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  return texture;
}

function gridGeometry(height) {
  const geometry = new THREE.PlaneGeometry(size - 1, size - 1, size - 1, size - 1).rotateX(-Math.PI / 2);
  const position = geometry.attributes.position;
  for (let i = 0; i < position.count; i++) position.setY(i, height(i));
  geometry.computeVertexNormals();
  return geometry;
}

// The four cut sides and the underside of the terrain block.
function blockSides() {
  const base = -7, points = [], n = size;
  const edge = (index) => { for (let i = 0; i < n - 1; i++) {
    const [a, b] = [index(i), index(i + 1)].map((k) => new THREE.Vector3(px(k % n), up(scene3.dem[k]), px(Math.floor(k / n))));
    const c = b.clone().setY(base), d = a.clone().setY(base);
    points.push(a, d, b, b, d, c);
  } };
  edge((i) => i); edge((i) => i * n); edge((i) => (n - 1) * n + i); edge((i) => i * n + n - 1);
  const geometry = new THREE.BufferGeometry().setFromPoints(points);
  geometry.computeVertexNormals();
  return new THREE.Mesh(geometry, new THREE.MeshLambertMaterial({ color: "#a39a83", side: THREE.DoubleSide }));
}

function buildings() {
  // One block per 2 x 2 cells. These show where property value is, not real buildings.
  const cells = [], value = scene3.property_musd, n = size;
  for (let r = 0; r < n - 1; r += 2) for (let c = 0; c < n - 1; c += 2) {
    const i = r * n + c, v = value[i] + value[i + 1] + value[i + n] + value[i + n + 1];
    if (v > 0.25) cells.push([v, r, c, Math.min(...[i, i + 1, i + n, i + n + 1].map((k) => scene3.dem[k]))]);
  }
  const mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshLambertMaterial({ color: "#fbf7ee" }), cells.length);
  const m = new THREE.Matrix4();
  cells.forEach(([v, r, c, z], k) => {
    const tall = 0.8 + 2.6 * Math.sqrt(v), odd = ((r * 31 + c * 17) % 10) / 10;
    m.makeScale(1.05 + 0.4 * odd, tall, 1.45 - 0.4 * odd).setPosition(px(c + 0.5), up(z) + tall / 2, px(r + 0.5));
    mesh.setMatrixAt(k, m);
  });
  mesh.castShadow = mesh.receiveShadow = true;
  return mesh;
}

function plantMesh(data, kind, geometry, color, planes) {
  const cells = data.plants.flatMap((p, i) => (p === kind ? [i] : []));
  const mesh = new THREE.InstancedMesh(geometry, new THREE.MeshLambertMaterial({ color, clippingPlanes: planes, clipShadows: true }), cells.length);
  const m = new THREE.Matrix4();
  cells.forEach((i, k) => {
    const jitter = ((i * 7919) % 100) / 100 - 0.5, s = 1 + jitter * 0.4;
    m.makeScale(s, s, s).setPosition(px(i % size) + jitter * 0.5, up(scene3.dem[i]), px(Math.floor(i / size)) - jitter * 0.5);
    mesh.setMatrixAt(k, m);
  });
  mesh.castShadow = true;
  return mesh;
}

function waterMesh(data, planes) {
  const { dem, coast } = scene3;
  // Draw the sea as one flat sheet at its typical predicted level.
  const levels = data.depth.flatMap((d, i) => (coast[i] ? [d + dem[i]] : [])).sort((a, b) => a - b);
  const sea = levels[Math.floor(levels.length / 2)] ?? 0;
  const level = (i) => (coast[i] ? Math.max(sea, dem[i]) : dem[i] + data.depth[i]);
  const geometry = gridGeometry((i) => up(level(i)) + 0.06);
  const colors = new Float32Array(size * size * 4), pick = ramp(RAMPS.depth), c = new THREE.Color();
  for (let i = 0; i < size * size; i++) {
    const d = level(i) - dem[i];
    c.copy(pick(coast[i] ? 0.45 : d / depthMax)).convertSRGBToLinear();
    colors.set([c.r, c.g, c.b, coast[i] ? 0.92 : d < WET ? 0 : Math.min(0.55 + d * 0.5, 0.93)], i * 4);
  }
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 4));
  return new THREE.Mesh(geometry, new THREE.MeshPhongMaterial({
    vertexColors: true, transparent: true, depthWrite: false, shininess: 70, specular: "#5d7f8c", clippingPlanes: planes }));
}

function dispose(group) {
  group.traverse((o) => { o.geometry?.dispose(); o.material?.map?.dispose(); o.material?.dispose(); });
  group.clear();
}

const TREE = new THREE.ConeGeometry(0.55, 2.1, 5).translate(0, 1.05, 0);
const REED = new THREE.BoxGeometry(0.3, 0.9, 0.3).translate(0, 0.45, 0);
let ground = null, plain = null;

function rebuild() {
  const whole = mode === "change";
  for (const side of ["other", "chosen"]) {
    dispose(layers[side]);
    if (!result && side === "other") continue;
    const planes = result && !whole ? clip[side] : [];
    layers[side].visible = !whole || side === "chosen";
    if (!layers[side].visible) continue;
    let map;
    if (result && whole) {
      const diff = result.chosen.depth.map((d, i) => (scene3.coast[i] ? 0 : d - result.other.depth[i]));
      map = paint(diff, RAMPS.change, (v) => 0.5 + v / (2 * changeMax), (t) => Math.min(Math.abs(t - 0.5) * 7, 0.95));
    } else if (result && mode === "chance") {
      map = paint(result[side].chance.map((v, i) => (scene3.coast[i] ? 0 : v)), RAMPS.chance, (v) => v, (t) => Math.min(t * 3, 0.95));
    } else {
      map = (plain ??= paint()).clone();
    }
    const land = new THREE.Mesh(ground, new THREE.MeshLambertMaterial({ map, clippingPlanes: planes }));
    land.receiveShadow = true;
    layers[side].add(land);
    if (!result) continue;
    layers[side].add(plantMesh(result[side], 1, TREE.clone(), "#1f6b45", planes), plantMesh(result[side], 2, REED.clone(), "#7f9d2c", planes));
    const water = waterMesh(result[side], planes);
    if (mode !== "depth") for (let i = 0; i < size * size; i++) if (!scene3.coast[i]) water.geometry.attributes.color.setW(i, 0);
    layers[side].add(water);
  }
  moveDivider();
  legend();
}
// Terrain geometry is shared between layers, so dispose() must not free it.
function keepGround() { ground.dispose = () => {}; }

function moveDivider() {
  const x = ($("split").value / 100 - 0.5) * (size + 1);
  clip.other[0].constant = x;
  clip.chosen[0].constant = -x;
  wall.visible = Boolean(result) && mode !== "change";
  if (wall.visible) shapeDivider(x);
  $("divider").hidden = !wall.visible;
  draw();
}

// A ribbon that lies on the ground or water exactly where the two strategies meet.
function shapeDivider(x) {
  const width = 0.3, col = Math.min(Math.max(Math.round(x + (size - 1) / 2), 0), size - 1), points = [], index = [];
  for (let r = 0; r < size; r++) {
    const i = r * size + col, near = [i, col ? i - 1 : i, col < size - 1 ? i + 1 : i];
    const y = Math.max(...near.map((k) => up(scene3.dem[k] + (mode === "depth" ? Math.max(result.chosen.depth[k], result.other.depth[k]) : 0)))) + 0.35;
    points.push(-width, y, px(r), width, y, px(r));
    if (r) index.push(2 * r - 2, 2 * r, 2 * r - 1, 2 * r - 1, 2 * r, 2 * r + 1);
  }
  wall.geometry.dispose();
  wall.geometry = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(points, 3)).setIndex(index);
  wall.position.set(x, 0, 0);
}

function legend() {
  const bar = (name, from, to, title) => `<div>${title}</div><div class="ramp" style="background:linear-gradient(90deg,${RAMPS[name]})"></div><div class="ends"><span>${from}</span><span>${to}</span></div>`;
  const text = !result ? "" : mode === "depth" ? bar("depth", "0 m", `${depthMax.toFixed(1)} m or more`, "Water depth")
    : mode === "change" ? bar("change", `${changeMax.toFixed(1)} m less`, `${changeMax.toFixed(1)} m more`, `${result.chosen.name} compared with ${result.other.name.toLowerCase()}`)
    : bar("chance", "No prediction", "Every prediction", "Water deeper than 0.3 m in");
  const kinds = result ? new Set([...result.chosen.plants, ...(mode === "change" ? [] : result.other.plants)]) : new Set();
  const key = (color, label) => `<div><i style="background:${color}"></i>${label}</div>`;
  $("legend").innerHTML = `<div>${text}</div><div>` + key("#fbf7ee", "Property (taller is worth more)") + (kinds.has(1) ? key("#1f6b45", "Mangroves") : "")
    + (kinds.has(2) ? key("#7f9d2c", "Wetland") : "") + `<div>Heights drawn ${RELIEF} times taller than real</div></div>`;
}

const quantile = (list, q) => list.sort((a, b) => a - b)[Math.floor((list.length - 1) * q)];

function showResult(data) {
  result = data;
  const land = (f) => f.filter((_, i) => !scene3.coast[i]);
  depthMax = Math.max(quantile(land([...data.chosen.depth]), 0.995), quantile(land([...data.other.depth]), 0.995), 0.5);
  changeMax = Math.max(quantile(land(data.chosen.depth.map((d, i) => Math.abs(d - data.other.depth[i]))), 0.995), 0.1);
  $("th-other").textContent = $("left-name").textContent = data.other.name;
  $("th-chosen").textContent = $("right-name").textContent = data.chosen.name;
  $("kpis").replaceChildren(...KPIS.map(([key, label, digits, unit]) => {
    const row = document.createElement("tr"), head = document.createElement("th");
    head.scope = "row";
    head.textContent = `${key === "cvar_95_loss_musd" && !data.tail_is_worst_member ? "Average of worst 5% damage" : label} (${unit})`;
    row.append(head, ...["other", "chosen"].map((s) => Object.assign(document.createElement("td"), { textContent: data[s].kpis[key].toFixed(digits) })));
    return row;
  }));
  const saved = data.other.kpis.expected_loss_musd - data.chosen.kpis.expected_loss_musd;
  $("summary").textContent = data.chosen.id === data.other.id ? "Choose two different strategies to compare them."
    : `In this storm, ${data.chosen.name.toLowerCase()} ${saved >= 0 ? "avoids" : "adds"} ${Math.abs(saved).toFixed(1)} M USD of damage compared with ${data.other.name.toLowerCase()}.`;
  $("results").hidden = false;
  rebuild();
}

const labels = () => {
  $("rain-out").textContent = `${Math.round($("rain").value * 100)}% of original`;
  const s = Number($("surge").value);
  $("surge-out").textContent = s === 0 ? "unchanged" : `${s > 0 ? "+" : ""}${s.toFixed(1)} m`;
  $("members-out").textContent = $("members").value;
};

function status(text, warn = false) {
  $("status").textContent = text;
  $("status").classList.toggle("warn", warn);
}

async function call(url, body) {
  const reply = await fetch(url, body && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
    .catch(() => { throw new Error("The server is not responding. Check that web_app.py is still running."); });
  if (!reply.ok) throw new Error("The prediction failed. Check the window where web_app.py is running.");
  return reply.json();
}

async function run() {
  $("run").disabled = true;
  status("Predicting both floods. This takes a few seconds.");
  try {
    const data = await call("api/run", { storm_index: Number($("storm").value), rain_mult: Number($("rain").value),
      surge_offset_m: Number($("surge").value), strategy: $("chosen").value, compare_with: $("other").value, n_samples: Number($("members").value) });
    showResult(data);
    const shown = `Storm ${data.storm_id} with ${data.peak_rain_mm_hr.toFixed(0)} mm/hr rain and ${data.storm_surge_m.toFixed(1)} m surge.`;
    status([shown, ...data.warnings].join(" "), data.warnings.length > 0);
  } catch (error) {
    status(error.message, true);
  }
  $("run").disabled = false;
}

const ray = new THREE.Raycaster();
function hover(event) {
  const box = $("view").getBoundingClientRect(), x = event.clientX - box.left, y = event.clientY - box.top;
  $("tip").hidden = true;
  if (!result || event.buttons) return;
  ray.setFromCamera(new THREE.Vector2(x / box.width * 2 - 1, 1 - y / box.height * 2), camera);
  const land = layers.chosen.children[0], hit = land && ray.intersectObject(land, false)[0];
  if (!hit) return;
  const col = Math.round(hit.point.x + (size - 1) / 2), row = Math.round(hit.point.z + (size - 1) / 2), i = row * size + col;
  if (scene3.coast[i] !== 0) return;
  const line = (s) => `${s.name}: ${s.depth[i].toFixed(2)} m deep, over 0.3 m in ${Math.round(s.chance[i] * 100)}% of predictions`;
  const lines = result.other.id === result.chosen.id ? [line(result.chosen)] : [line(result.other), line(result.chosen)];
  $("tip").textContent = [...lines, `Property here: ${scene3.property_musd[i].toFixed(2)} M USD`].join("\n");
  $("tip").hidden = false;
  $("tip").style.left = `${Math.min(x + 14, box.width - 285)}px`;
  $("tip").style.top = `${Math.max(y - 20 - $("tip").offsetHeight, 8)}px`;
}

function rankingTable(rows) {
  const table = $("rank-table"), head = table.createTHead().insertRow(), body = table.createTBody();
  for (const name of Object.keys(rows[0])) head.append(Object.assign(document.createElement("th"), { textContent: name, scope: "col" }));
  for (const row of rows) { const tr = body.insertRow(); for (const value of Object.values(row)) tr.insertCell().textContent = value; }
}

async function start() {
  labels();
  try {
    scene3 = await call("api/scene");
  } catch (error) { status(error.message, true); return; }
  size = scene3.size;
  cell = scene3.cell_m;
  $("storm").replaceChildren(...scene3.storms.map((s, i) => new Option(s.replace(/ rain, .* h, /, ", "), i)));
  for (const id of ["other", "chosen"]) $(id).replaceChildren(...Object.entries(scene3.strategies).map(([k, v]) => new Option(v, k)));
  $("other").value = "baseline";
  $("chosen").value = "hybrid_nbs";
  if (scene3.ranking) { rankingTable(scene3.ranking); $("rank-open").hidden = false; }
  ground = gridGeometry((i) => up(scene3.dem[i]));
  keepGround();
  world.add(blockSides(), buildings());
  resize();
  resetView();
  rebuild();
  await run();
}

$("controls").addEventListener("submit", (e) => { e.preventDefault(); run(); });
$("controls").addEventListener("input", labels);
$("modes").addEventListener("change", (e) => { mode = e.target.value; rebuild(); });
$("split").addEventListener("input", moveDivider);
$("reset").addEventListener("click", resetView);
$("rank-open").addEventListener("click", () => $("ranking").showModal());
$("view").addEventListener("pointermove", hover);
$("view").addEventListener("pointerleave", () => { $("tip").hidden = true; });
new ResizeObserver(resize).observe($("view").parentElement);
start();
