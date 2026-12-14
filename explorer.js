import * as Three from "./vendor/three.module.min.js";

const root = document.querySelector("[data-explorer]");
const stage = root.querySelector(".explorer-stage");
const canvas = root.querySelector("canvas");
const motion = root.querySelector("#motion-choice");
const shape = root.querySelector("#shape-choice");
const target = root.querySelector("#robot-choice");
const playButton = root.querySelector("#motion-play");
const angleButton = root.querySelector("#view-angle");
const timeline = root.querySelector("#motion-timeline");
const time = root.querySelector("#motion-time");
const status = root.querySelector("#explorer-status");
const shapeCaption = root.querySelector("#shape-caption");
const base = new URL("assets/explorer/", document.baseURI);
const bufferCache = new Map();
const panels = new Map();
const selection = { clip: null, frame: 0, motionId: null, version: 0, playing: false, side: false };
let catalog;
let renderer;
let observer;
let frameOrigin = 0;
let playbackFrame = 0;

function getBuffer(name) {
  if (!bufferCache.has(name)) {
    const promise = fetch(new URL(name + "?v=photo2", base)).then((response) => {
      if (!response.ok) throw new Error(`Preview asset unavailable: ${name}`);
      return response.arrayBuffer();
    });
    bufferCache.set(name, promise);
    promise.catch(() => bufferCache.delete(name));
  }
  return bufferCache.get(name);
}

function setOptions(select, choices, value) {
  select.replaceChildren(...choices.map(([id, label]) => new Option(label, id)));
  select.value = value;
}

function settings(key) {
  const element = stage.querySelector(`[data-panel="${key}"]`);
  const scene = new Three.Scene();
  const camera = new Three.OrthographicCamera(-1, 1, 1, -1, .01, 3);
  const fwd = new Three.Vector3().fromArray(catalog.view.forward);
  const side = new Three.Vector3().fromArray(catalog.view.side);
  const normal = new Three.Vector3().fromArray(catalog.view.normal);
  const center = new Three.Vector3().fromArray(catalog.view.centers[key]);
  scene.add(new Three.HemisphereLight(0xffffff, 0x657487, 2.15));
  const keyLight = new Three.DirectionalLight(0xfff8ec, 2.4);
  keyLight.position.copy(normal).negate().addScaledVector(fwd, .75).addScaledVector(side, -.65);
  scene.add(keyLight);
  const rimLight = new Three.DirectionalLight(0xc2d9f4, .95);
  rimLight.position.copy(side).addScaledVector(normal, .15);
  scene.add(rimLight);
  return { element, surface: element.querySelector(".mesh-surface"), scene, camera, fwd, side, normal, center };
}

function material(color, robot) {
  return new Three.MeshStandardMaterial({
    color, roughness: robot ? .47 : .68, metalness: robot ? .09 : 0, side: Three.DoubleSide,
  });
}

async function loadHuman(meta) {
  const source = settings("human");
  const faces = new Uint32Array(await getBuffer(meta.file));
  if (faces.length !== meta.indexCount) throw new Error("MANO face buffer mismatch");
  const positions = new Float32Array(meta.vertexCount * 3);
  const geometry = new Three.BufferGeometry();
  geometry.setAttribute("position", new Three.BufferAttribute(positions, 3).setUsage(Three.DynamicDrawUsage));
  geometry.setIndex(new Three.BufferAttribute(faces, 1));
  const mesh = new Three.Mesh(geometry, material(meta.color, false));
  mesh.frustumCulled = false;
  source.scene.add(mesh);
  panels.set("human", { ...source, mesh, positions });
}

async function loadRobot(key, info) {
  const panel = settings(key);
  const data = await getBuffer(info.file);
  if (data.byteLength !== info.bytes) throw new Error(`Mesh buffer mismatch: ${key}`);
  const meshes = info.parts.map((part) => {
    const width = part.vertexCount * 3;
    const g = new Three.BufferGeometry();
    g.setAttribute("position", new Three.BufferAttribute(new Float32Array(data, part.byteOffset, width), 3));
    g.setAttribute("normal", new Three.BufferAttribute(new Float32Array(data, part.byteOffset + width * 4, width), 3));
    g.setIndex(new Three.BufferAttribute(new Uint32Array(data, part.byteOffset + width * 8, part.indexCount), 1));
    const color = new Three.Color(part.color ?? info.color);
    if (!part.color && /palm|base|wrist/.test(part.link)) color.multiplyScalar(.74);
    const surface = material(color, true);
    if (part.color) {
      surface.roughness = part.roughness;
      surface.metalness = Math.min(part.metalness, .32);
    }
    const item = new Three.Mesh(g, surface);
    item.frustumCulled = false;
    item.matrixAutoUpdate = false;
    panel.scene.add(item);
    return item;
  });
  panels.set(key, { ...panel, meshes });
}

function applyFrame() {
  const frame = selection.frame;
  const offset = frame * catalog.human.vertexCount * 3;
  const source = panels.get("human");
  source.positions.set(selection.clip.human.subarray(offset, offset + source.positions.length));
  source.mesh.geometry.attributes.position.needsUpdate = true;
  source.mesh.geometry.computeVertexNormals();
  for (const [key, poses] of Object.entries(selection.clip.robots)) {
    const { meshes } = panels.get(key);
    if (panels.get(key).element.hidden) continue;
    for (const [i, m] of meshes.entries()) {
      m.matrix.fromArray(poses, (frame * meshes.length + i) * 16);
      m.matrixWorldNeedsUpdate = true;
    }
  }
  timeline.value = String(frame);
  time.value = `${(frame / catalog.fps).toFixed(1)} s`;
}

function draw() {
  if (!renderer || !selection.clip) return;
  const rect = stage.getBoundingClientRect();
  if (rect.width < 1 || rect.height < 1) return;
  renderer.setScissorTest(false);
  renderer.clear();
  renderer.setScissorTest(true);
  for (const { element, surface, camera, scene, center, fwd, side, normal } of panels.values()) {
    if (element.hidden) continue;
    const viewport = surface.getBoundingClientRect();
    const width = Math.round(viewport.width);
    const height = Math.round(viewport.height);
    if (width < 1 || height < 1) continue;
    const ratio = width / height;
    const span = catalog.view.halfSpan * .91;
    camera.left = -span * Math.max(1, ratio);
    camera.right = -camera.left;
    camera.top = span * Math.max(1, 1 / ratio);
    camera.bottom = -camera.top;
    camera.up.copy(fwd);
    const look = normal.clone().negate().addScaledVector(side, selection.side ? 1.65 : .28).addScaledVector(fwd, -.19);
    camera.position.copy(center).addScaledVector(look.normalize(), .8);
    camera.lookAt(center);
    camera.updateProjectionMatrix();
    const x = Math.round(viewport.left - rect.left);
    const y = Math.round(rect.bottom - viewport.bottom);
    renderer.setViewport(x, y, width, height);
    renderer.setScissor(x, y, width, height);
    renderer.render(scene, camera);
  }
  renderer.setScissorTest(false);
}

function resize() {
  if (!renderer) return;
  const rect = stage.getBoundingClientRect();
  renderer.setSize(Math.round(rect.width), Math.round(rect.height), false);
  draw();
}

function parseClip(buffer) {
  const count = catalog.frameCount;
  const vcount = count * catalog.human.vertexCount * 3;
  const human = new Float32Array(buffer, 0, vcount);
  const poses = {};
  let offset = vcount * 4;
  for (const [k, model] of Object.entries(catalog.robots)) {
    const size = count * model.parts.length * 16;
    poses[k] = new Float32Array(buffer, offset, size);
    offset += size * 4;
  }
  if (offset !== buffer.byteLength) throw new Error("Motion buffer mismatch");
  return { human, robots: poses };
}

function setPlayback(isPlaying) {
  cancelAnimationFrame(playbackFrame);
  selection.playing = isPlaying;
  playButton.textContent = isPlaying ? "Pause" : "Play";
  playButton.dataset.playing = String(isPlaying);
  if (isPlaying) {
    frameOrigin = performance.now() - selection.frame * (1000 / catalog.fps);
    document.querySelectorAll("video").forEach((v) => v.pause());
    playbackFrame = requestAnimationFrame(tick);
  }
}

function tick(timestamp) {
  if (!selection.playing) return;
  const index = Math.max(0, Math.floor((timestamp - frameOrigin) / (1000 / catalog.fps))) % catalog.frameCount;
  if (index !== selection.frame) {
    selection.frame = index;
    applyFrame();
    draw();
  }
  playbackFrame = requestAnimationFrame(tick);
}

function updateTarget() {
  const only = target.value;
  stage.dataset.focus = String(only !== "all");
  for (const [key, panel] of panels) {
    panel.element.hidden = key !== "human" && only !== "all" && key !== only;
  }
  applyFrame();
  resize();
  requestAnimationFrame(resize);
}

async function updateClip() {
  const seq = catalog.motions.find((item) => item.id === motion.value);
  const size = catalog.shapes.find((item) => item.id === shape.value);
  const version = ++selection.version;
  const wasPlaying = selection.playing;
  setPlayback(false);
  playButton.disabled = true;
  timeline.disabled = true;
  root.dataset.loading = "true";
  status.textContent = "Loading motion…";
  try {
    const buffer = await getBuffer(seq.variants[size.id]);
    if (version !== selection.version) return;
    selection.clip = parseClip(buffer);
    if (selection.motionId !== seq.id) selection.frame = 0;
    selection.motionId = seq.id;
    shapeCaption.textContent = `${size.label} · ${size.palmWidthMm.toFixed(1)} mm`;
    status.textContent = `${seq.label} · ${size.label.toLowerCase()} MANO · six robot trajectories`;
    root.dataset.selection = `${seq.id}-${size.id}`;
    root.dataset.loading = "false";
    playButton.disabled = false;
    timeline.disabled = false;
    applyFrame();
    draw();
    if (wasPlaying) setPlayback(true);
  } catch (error) {
    if (version !== selection.version) return;
    root.dataset.loading = "false";
    selection.clip = null;
    renderer.setScissorTest(false);
    renderer.clear();
    status.textContent = "This motion could not load. Choose another sequence or reload the page.";
    console.error(error);
  }
}

async function start() {
  try {
    const response = await fetch(new URL("catalog.json?v=photo2", base));
    if (!response.ok) throw new Error("Motion catalog unavailable");
    catalog = await response.json();
    renderer = new Three.WebGLRenderer({ canvas, alpha: true, antialias: true });
    renderer.setClearColor(0x000000, 0);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    renderer.autoClear = false;
    renderer.toneMapping = Three.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.2;
    await Promise.all([
      loadHuman(catalog.human),
      ...Object.entries(catalog.robots).map(([key, value]) => loadRobot(key, value)),
    ]);
    setOptions(motion, catalog.motions.map((item) => [item.id, item.label]), catalog.motions[0].id);
    setOptions(shape, catalog.shapes.map((item) => [item.id, `${item.label} · ${item.palmWidthMm.toFixed(1)} mm`]), "medium");
    setOptions(target, [["all", "All six hands"], ...Object.entries(catalog.robots).map(([k, v]) => [k, v.label])], "all");
    timeline.max = String(catalog.frameCount - 1);
    for (const control of [motion, shape, target, angleButton]) control.disabled = false;
    motion.addEventListener("change", updateClip);
    shape.addEventListener("change", updateClip);
    target.addEventListener("change", () => { if (selection.clip) updateTarget(); });
    playButton.addEventListener("click", () => setPlayback(!selection.playing));
    timeline.addEventListener("input", () => {
      setPlayback(false);
      selection.frame = Number(timeline.value);
      applyFrame();
      draw();
    });
    angleButton.addEventListener("click", () => {
      selection.side = !selection.side;
      angleButton.setAttribute("aria-pressed", String(selection.side));
      angleButton.textContent = selection.side ? "Front view" : "Side view";
      draw();
    });
    document.querySelectorAll("video").forEach((v) => v.addEventListener("play", () => setPlayback(false)));
    document.addEventListener("visibilitychange", () => { if (document.hidden) setPlayback(false); });
    new MutationObserver(() => { if (root.closest("[hidden]")) setPlayback(false); })
      .observe(root.closest("section"), { attributes: true, attributeFilter: ["hidden"] });
    observer = new ResizeObserver(resize);
    observer.observe(stage);
    resize();
    await updateClip();
  } catch (error) {
    root.classList.add("explorer-unavailable");
    status.replaceChildren("This browser could not open the 3D explorer. ");
    const link = document.createElement("a");
    link.href = "#demos";
    link.textContent = "Watch the MANO comparison";
    status.append(link, ".");
    console.error(error);
  }
}

const lazy = new IntersectionObserver((entries) => {
  if (entries.some((entry) => entry.isIntersecting)) {
    lazy.disconnect();
    start();
  }
}, { rootMargin: "240px" });
lazy.observe(root);
