// Client-side WebGL navigator controls, HUD updates, and WASD fly engine.
// Expects SERVER_MODE, DATASETS, and currentDatasetKey to be defined before loading.

let currentSizeMode = "d_phys";
let activeCatalog = {};
let originalTracesByDataset = {};
let activeOriginalTrace = null;
let hullsVisible = true;
let lastReticleId = null;
let pendingClickId = null;
let pointerDownPos = null;
let lastClickWindowUntil = 0;
let reticleRaf = null;

function getGraph() {
  return document.getElementById("deepshift-canvas");
}

function buildRecordFromPoint(pt, x, y, z) {
  return {
    id: pt[0], z: pt[1], lookback: pt[2], dist_mpc: pt[3], dist_gly: pt[4],
    age: pt[5], mag: pt[6], fwhm: pt[7], d_phys: pt[8], epoch: pt[9],
    ellip: pt[10], theta: pt[11], z_type: pt[12], ra: pt[13], dec: pt[14],
    pagerank: pt[15] || "1.00",
    vx: x, vy: y, vz: z
  };
}

function rebuildActiveCache() {
  activeCatalog = {};
  const graph = getGraph();
  const ds = DATASETS[currentDatasetKey];
  if (!graph || !graph.data || !ds) return;

  const trace = graph.data[ds.primary_trace];
  if (!trace || !trace.customdata) return;

  if (SERVER_MODE || !originalTracesByDataset[currentDatasetKey]) {
    originalTracesByDataset[currentDatasetKey] = {
      x: trace.x.slice(),
      y: trace.y.slice(),
      z: trace.z.slice(),
      color: trace.marker.color.slice(),
      size: trace.marker.size.slice(),
      customdata: trace.customdata.slice()
    };
  }
  activeOriginalTrace = originalTracesByDataset[currentDatasetKey];

  const cd = activeOriginalTrace.customdata;
  const xs = activeOriginalTrace.x, ys = activeOriginalTrace.y, zs = activeOriginalTrace.z;
  for (let i = 0; i < cd.length; i++) {
    const pt = cd[i];
    activeCatalog[pt[0]] = buildRecordFromPoint(pt, xs[i], ys[i], zs[i]);
  }
}

function applyCamera(cam) {
  stopFlyLoop();
  const graph = getGraph();
  if (!graph || typeof Plotly === 'undefined') return;
  Plotly.relayout(graph, { "scene.camera": cam });
}

function setCameraEarth() {
  applyCamera({ center: { x: 0.0, y: 0.0, z: 0.4 }, eye: { x: 0.0, y: -0.05, z: -0.35 } });
  updateCamBtn("btn-earth");
}

function setCameraOrbit() {
  applyCamera({ center: { x: 0.0, y: 0.0, z: 0.4 }, eye: { x: 1.6, y: -1.6, z: 0.8 } });
  updateCamBtn("btn-orbit");
}

function setCameraTop() {
  applyCamera({ center: { x: 0.0, y: 0.0, z: 0.4 }, eye: { x: 0.0, y: -0.01, z: 2.2 } });
  updateCamBtn("btn-top");
}

function updateCamBtn(id) {
  ["btn-earth", "btn-orbit", "btn-top"].forEach(b => {
    const el = document.getElementById(b);
    if (el) el.classList.remove("active");
  });
  const target = document.getElementById(id);
  if (target) target.classList.add("active");
}

function toggleHulls() {
  hullsVisible = !hullsVisible;
  const btn = document.getElementById("btn-hulls");
  if (btn) btn.classList.toggle("active", hullsVisible);

  const graph = getGraph();
  const ds = DATASETS[currentDatasetKey];
  if (graph && ds && typeof Plotly !== 'undefined') {
    Plotly.restyle(graph, { visible: hullsVisible }, [ds.mesh_trace]);
  }
}

function syncHudMetadata(ds) {
  const headerSel = document.getElementById("dataset-selector");
  if (headerSel && headerSel.value !== ds.id) headerSel.value = ds.id;

  const badge = document.getElementById("hud-dataset-badge");
  if (badge) badge.innerText = ds.short_name;
  const countEl = document.getElementById("hud-catalog-count");
  if (countEl) countEl.innerText = ds.total.toLocaleString() + " Galaxies";

  const notableSel = document.getElementById("galaxy-select");
  if (notableSel) {
    notableSel.innerHTML = "";
    (ds.notable || []).forEach(n => {
      const opt = document.createElement("option");
      opt.value = n.id;
      opt.innerText = n.label;
      notableSel.appendChild(opt);
    });
  }

  const depthFilter = document.getElementById("depth-filter");
  if (depthFilter) depthFilter.value = "all";

  const sizeSel = document.getElementById("size-mode");
  if (sizeSel && sizeSel.value !== currentSizeMode) sizeSel.value = currentSizeMode;
}

// Switch active node sizing / ranking mode (client-side instant Plotly restyle)
function setNodeSizeMode(mode) {
  const ds = DATASETS[currentDatasetKey];
  if (!ds || !ds.size_modes || !ds.size_modes[mode]) return;
  currentSizeMode = mode;

  if (activeOriginalTrace) {
    activeOriginalTrace.size = ds.size_modes[mode].slice();
  }
  const depthFilter = document.getElementById("depth-filter");
  filterRedshift(depthFilter ? depthFilter.value : "all");
}

// Switch active dataset (supports both Server Mode lazy-fetch and Static Export Mode)
async function switchDataset(datasetKey, updatePlotly = true) {
  if (!DATASETS[datasetKey]) return;
  stopFlyLoop();
  const ds = DATASETS[datasetKey];
  const graph = getGraph();
  if (reticleRaf) {
    cancelAnimationFrame(reticleRaf);
    reticleRaf = null;
  }
  lastReticleId = null;
  pendingClickId = null;
  lastClickWindowUntil = 0;

  if (SERVER_MODE && updatePlotly) {
    if (datasetKey === currentDatasetKey && graph && graph.data.length > 0) return;

    const loader = document.getElementById("loading-overlay");
    if (loader) loader.style.display = "block";

    try {
      const resp = await fetch("/api/dataset?id=" + encodeURIComponent(datasetKey));
      if (!resp.ok) throw new Error("Failed to fetch dataset");
      const bundle = await resp.json();

      currentDatasetKey = datasetKey;
      ds.total = bundle.total;
      ds.notable = bundle.notable;
      ds.size_modes = bundle.size_modes;

      // Apply active node sizing mode & hull visibility state before rendering
      if (ds.size_modes && ds.size_modes[currentSizeMode]) {
        bundle.traces[0].marker.size = ds.size_modes[currentSizeMode];
      }
      bundle.traces[2].visible = hullsVisible;

      // Sync Plotly updatemenu active index
      const dsKeys = Object.keys(DATASETS);
      const activeIdx = dsKeys.indexOf(datasetKey);
      const layoutCopy = Object.assign({}, graph.layout);
      if (layoutCopy.updatemenus && layoutCopy.updatemenus[0]) {
        layoutCopy.updatemenus[0].active = activeIdx;
      }

      await Plotly.react(graph, bundle.traces, layoutCopy);
      rebuildActiveCache();
      syncHudMetadata(ds);

      if (ds.notable && ds.notable.length > 0 && activeCatalog[ds.notable[0].id]) {
        updateHud(activeCatalog[ds.notable[0].id], false);
        document.getElementById("galaxy-select").value = ds.notable[0].id;
      }
    } catch (err) {
      console.error(err);
    } finally {
      if (loader) loader.style.display = "none";
    }
    return;
  }

  // Static Export Mode (or syncing HUD after Plotly native updatemenu click)
  currentDatasetKey = datasetKey;
  rebuildActiveCache();
  if (activeOriginalTrace && ds.size_modes && ds.size_modes[currentSizeMode]) {
    activeOriginalTrace.size = ds.size_modes[currentSizeMode].slice();
  }
  if (updatePlotly && graph && typeof Plotly !== 'undefined') {
    const vis = ds.vis_mask.slice();
    vis[ds.mesh_trace] = hullsVisible;
    const dsKeys = Object.keys(DATASETS);
    const activeIdx = dsKeys.indexOf(datasetKey);
    Plotly.update(graph, { visible: vis }, { "updatemenus[0].active": activeIdx });
  } else if (graph && !hullsVisible) {
    Plotly.restyle(graph, { visible: false }, [ds.mesh_trace]);
  }
  if (activeOriginalTrace && graph && ds.size_modes && ds.size_modes[currentSizeMode]) {
    filterRedshift("all");
  }

  syncHudMetadata(ds);

  if (ds.notable && ds.notable.length > 0 && activeCatalog[ds.notable[0].id]) {
    updateHud(activeCatalog[ds.notable[0].id], false);
    const sel = document.getElementById("galaxy-select");
    if (sel) sel.value = ds.notable[0].id;
  }
}

// Update Galaxy Inspector HUD
function updateHud(g, moveReticle = true) {
  if (!g) return;
  const ds = DATASETS[currentDatasetKey];
  const prefix = (ds && ds.prefix) ? ds.prefix : "GAL-";
  document.getElementById("hud-id").innerText = prefix + g.id;
  document.getElementById("hud-zbadge").innerText = "z = " + parseFloat(g.z).toFixed(3);
  document.getElementById("hud-z").innerText = "z = " + parseFloat(g.z).toFixed(3);
  document.getElementById("hud-lookback").innerText = parseFloat(g.lookback).toFixed(2) + " Gyr ago";
  document.getElementById("hud-dist").innerText = parseInt(String(g.dist_mpc).replace(/,/g, "")).toLocaleString() + " Mpc (" + parseFloat(g.dist_gly).toFixed(1) + " Gly)";
  document.getElementById("hud-age").innerText = parseFloat(g.age).toFixed(2) + " Gyr old";

  document.getElementById("hud-fwhm").innerText = parseFloat(g.fwhm).toFixed(1) + " px";
  document.getElementById("hud-phys").innerText = parseFloat(g.d_phys).toFixed(2) + " kpc";
  document.getElementById("hud-mag").innerText = parseFloat(g.mag).toFixed(2) + " AB mag";
  const prEl = document.getElementById("hud-pagerank");
  if (prEl) prEl.innerText = parseFloat(g.pagerank).toFixed(2) + "x avg";

  document.getElementById("hud-ellip").innerText = parseFloat(g.ellip).toFixed(3);
  document.getElementById("hud-theta").innerText = g.theta;
  document.getElementById("hud-ztype").innerText = g.z_type;
  document.getElementById("hud-coords").innerText = "RA " + parseFloat(g.ra).toFixed(4) + "°, Dec " + parseFloat(g.dec).toFixed(4) + "°";

  if (moveReticle) {
    if (g.id !== lastReticleId) {
      lastReticleId = g.id;
      if (reticleRaf) cancelAnimationFrame(reticleRaf);
      const ds = DATASETS[currentDatasetKey];
      if (ds) {
        const rx = [g.vx], ry = [g.vy], rz = [g.vz], traceIdx = ds.reticle_trace;
        reticleRaf = requestAnimationFrame(() => {
          reticleRaf = null;
          const graph = getGraph();
          if (graph && typeof Plotly !== 'undefined') {
            Plotly.restyle(graph, { x: [rx], y: [ry], z: [rz] }, [traceIdx]);
          }
        });
      }
    }
  } else {
    lastReticleId = g.id;
  }
}

function focusOnGalaxy(g) {
  updateHud(g, true);
  const graph = getGraph();
  if (!graph || !graph.layout || !graph.layout.scene) return;

  const normX = g.vx * 0.001;
  const normY = g.vy * 0.001;
  const normZ = (g.vz / 1800.0) * 0.6;

  applyCamera({
    center: { x: normX, y: normY, z: normZ },
    eye: { x: normX + 0.6, y: normY - 0.6, z: normZ + 0.2 }
  });
  ["btn-earth", "btn-orbit", "btn-top"].forEach(b => {
    const el = document.getElementById(b);
    if (el) el.classList.remove("active");
  });
}

function selectGalaxyById(id) {
  if (activeCatalog[id]) {
    focusOnGalaxy(activeCatalog[id]);
  }
}

// High-speed slice filter: filters points from WebGL vertex buffers while keeping opacity=1.0
function filterRedshift(mode) {
  const graph = getGraph();
  const ds = DATASETS[currentDatasetKey];
  if (!graph || !ds || !activeOriginalTrace) return;

  let zMin = 0.0, zMax = 99.0;
  if (mode === "nearby") { zMin = 0.0; zMax = 0.5; }
  else if (mode === "intermediate") { zMin = 0.5; zMax = 1.5; }
  else if (mode === "distant") { zMin = 1.5; zMax = 5.0; }
  else if (mode === "cosmic_dawn") { zMin = 5.0; zMax = 99.0; }

  const orig = activeOriginalTrace;
  if (mode === "all") {
    Plotly.restyle(graph, {
      x: [orig.x],
      y: [orig.y],
      z: [orig.z],
      "marker.color": [orig.color],
      "marker.size": [orig.size],
      customdata: [orig.customdata]
    }, [ds.primary_trace]);
    return;
  }

  const nx = [], ny = [], nz = [], nc = [], ns = [], ncd = [];
  for (let i = 0; i < orig.color.length; i++) {
    const zv = orig.color[i];
    if (zv >= zMin && zv <= zMax) {
      nx.push(orig.x[i]);
      ny.push(orig.y[i]);
      nz.push(orig.z[i]);
      nc.push(zv);
      ns.push(orig.size[i]);
      ncd.push(orig.customdata[i]);
    }
  }

  Plotly.restyle(graph, {
    x: [nx],
    y: [ny],
    z: [nz],
    "marker.color": [nc],
    "marker.size": [ns],
    customdata: [ncd]
  }, [ds.primary_trace]);
}

// --- WASD 3D Fly Navigation Engine ---
const FLY_BASE_SPEED = 0.55;
const FLY_BOOST_MULT = 2.6;
const FLY_KEY_MAP = {
  KeyW: "fwd", ArrowUp: "fwd",
  KeyS: "back", ArrowDown: "back",
  KeyA: "left", ArrowLeft: "left",
  KeyD: "right", ArrowRight: "right",
  KeyE: "up",
  KeyQ: "down"
};
const activeFlyKeys = new Map();
let flyShiftHeld = false;
let flyRaf = null;
let flyLastTime = 0;
let flySaveTimer = null;

function vSub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function vAdd(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function vScale(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
function vCross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0]
  ];
}
function vNorm(a, fallback) {
  const len = Math.hypot(a[0], a[1], a[2]);
  return len > 1e-8 ? [a[0] / len, a[1] / len, a[2] / len] : fallback;
}

function keyToFlyAction(e) {
  if (e.code && FLY_KEY_MAP[e.code]) return FLY_KEY_MAP[e.code];
  const k = (e.key || "").toLowerCase();
  if (k === "w" || e.key === "ArrowUp") return "fwd";
  if (k === "s" || e.key === "ArrowDown") return "back";
  if (k === "a" || e.key === "ArrowLeft") return "left";
  if (k === "d" || e.key === "ArrowRight") return "right";
  if (k === "e") return "up";
  if (k === "q") return "down";
  return null;
}

function updateFlyHud() {
  const hud = document.getElementById("fly-hud");
  const status = document.getElementById("fly-status");
  if (!hud || !status) return;
  const flying = activeFlyKeys.size > 0;
  hud.classList.toggle("active", flying);
  if (flying) {
    status.innerText = flyShiftHeld ? "Boosting..." : "Flying";
  } else {
    status.innerHTML = "<kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> Fly";
  }
}

function scheduleFlyLayoutSave() {
  if (flySaveTimer) clearTimeout(flySaveTimer);
  flySaveTimer = setTimeout(() => {
    flySaveTimer = null;
    const graph = getGraph();
    const sc = graph && graph._fullLayout && graph._fullLayout.scene && graph._fullLayout.scene._scene;
    if (sc && typeof sc.saveLayout === "function" && graph.layout) {
      sc.saveLayout(graph.layout);
    }
  }, 80);
}

function stopFlyLoop() {
  const hadKeys = activeFlyKeys.size > 0 || flyShiftHeld;
  activeFlyKeys.clear();
  flyShiftHeld = false;
  if (flyRaf) {
    cancelAnimationFrame(flyRaf);
    flyRaf = null;
  }
  flyLastTime = 0;
  updateFlyHud();
  if (hadKeys) scheduleFlyLayoutSave();
}

function stepFlyLoop(now) {
  if (activeFlyKeys.size === 0) {
    flyRaf = null;
    flyLastTime = 0;
    updateFlyHud();
    scheduleFlyLayoutSave();
    return;
  }

  const dt = flyLastTime ? Math.min((now - flyLastTime) / 1000.0, 0.05) : (1 / 60);
  flyLastTime = now;

  const graph = getGraph();
  const sc = graph && graph._fullLayout && graph._fullLayout.scene && graph._fullLayout.scene._scene;
  if (sc && sc.camera && typeof sc.getCamera === "function") {
    const cam = sc.getCamera();
    const eye = [cam.eye.x, cam.eye.y, cam.eye.z];
    const center = [cam.center.x, cam.center.y, cam.center.z];
    const upRaw = [cam.up.x, cam.up.y, cam.up.z];

    const forward = vNorm(vSub(center, eye), [0, 0, 1]);
    let rightRaw = vCross(forward, upRaw);
    if (Math.hypot(rightRaw[0], rightRaw[1], rightRaw[2]) < 1e-6) {
      rightRaw = vCross(forward, [0, 1, 0]);
    }
    const right = vNorm(rightRaw, [1, 0, 0]);
    const camUp = vNorm(vCross(right, forward), [0, 1, 0]);

    const dirs = new Set(activeFlyKeys.values());
    let move = [0, 0, 0];
    if (dirs.has("fwd")) move = vAdd(move, forward);
    if (dirs.has("back")) move = vSub(move, forward);
    if (dirs.has("right")) move = vAdd(move, right);
    if (dirs.has("left")) move = vSub(move, right);
    if (dirs.has("up")) move = vAdd(move, camUp);
    if (dirs.has("down")) move = vSub(move, camUp);

    const mag = Math.hypot(move[0], move[1], move[2]);
    if (mag > 1e-6) {
      const dir = vScale(move, 1.0 / mag);
      const speed = FLY_BASE_SPEED * (flyShiftHeld ? FLY_BOOST_MULT : 1.0);
      const delta = vScale(dir, speed * dt);
      sc.camera.lookAt(vAdd(eye, delta), vAdd(center, delta), upRaw);
    }
  }

  flyRaf = requestAnimationFrame(stepFlyLoop);
}

function initFlyControls() {
  // Blur selects/buttons after interaction so WASD immediately flies through 3D space
  document.querySelectorAll("select").forEach(el => {
    el.addEventListener("change", () => el.blur());
  });
  document.querySelectorAll("button.btn").forEach(el => {
    el.addEventListener("click", () => el.blur());
  });

  window.addEventListener("keydown", function(e) {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const active = document.activeElement;
    if (active) {
      const tag = active.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || active.isContentEditable) {
        return;
      }
    }

    if (e.key === "Shift") {
      flyShiftHeld = true;
      updateFlyHud();
      return;
    }

    const action = keyToFlyAction(e);
    if (!action) return;

    e.preventDefault();
    flyShiftHeld = !!e.shiftKey;
    const token = e.code || e.key.toLowerCase();
    if (!activeFlyKeys.has(token)) {
      activeFlyKeys.set(token, action);
      updateCamBtn("");
    }
    updateFlyHud();
    if (!flyRaf) {
      flyLastTime = 0;
      flyRaf = requestAnimationFrame(stepFlyLoop);
    }
  });

  window.addEventListener("keyup", function(e) {
    if (e.key === "Shift") {
      flyShiftHeld = false;
      updateFlyHud();
      return;
    }
    const action = keyToFlyAction(e);
    if (!action) return;
    flyShiftHeld = !!e.shiftKey;
    const token = e.code || e.key.toLowerCase();
    activeFlyKeys.delete(token);
    updateFlyHud();
  });

  window.addEventListener("blur", stopFlyLoop);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stopFlyLoop();
  });
}

function initApp() {
  const graph = getGraph();
  if (!graph || !graph.on || !graph.data || graph.data.length === 0) {
    setTimeout(initApp, 100);
    return;
  }

  // Populate initial lookup catalog & HUD without redundant Plotly.restyle
  rebuildActiveCache();
  const ds = DATASETS[currentDatasetKey];
  syncHudMetadata(ds);
  if (ds.notable && ds.notable.length > 0 && activeCatalog[ds.notable[0].id]) {
    updateHud(activeCatalog[ds.notable[0].id], false);
    const sel = document.getElementById("galaxy-select");
    if (sel) sel.value = ds.notable[0].id;
  }

  function commitGalaxySelection(id) {
    if (!id || !activeCatalog[id]) return;
    updateHud(activeCatalog[id], true);
    const sel = document.getElementById("galaxy-select");
    if (sel) sel.value = id;
  }

  // Click vs. drag guard: Plotly gl3d emits plotly_click during mousedown (even as a drag begins).
  // Never call Plotly.restyle inside plotly_click; wait for mouseup to confirm pointer didn't drag.
  graph.on("plotly_click", function(data) {
    if (!data || !data.points || data.points.length === 0) return;
    const pt = data.points[0];
    if (!pt.customdata) return;
    const id = pt.customdata[0];

    if (pointerDownPos !== null) {
      pendingClickId = id;
    } else if (performance.now() <= lastClickWindowUntil) {
      lastClickWindowUntil = 0;
      commitGalaxySelection(id);
    }
  });

  const wrapper = document.getElementById("canvas-wrapper");
  if (wrapper) {
    wrapper.addEventListener("mousedown", function(e) {
      if (e.button !== 0) return;
      pointerDownPos = { x: e.clientX, y: e.clientY };
      pendingClickId = null;
      lastClickWindowUntil = 0;
    }, true);

    wrapper.addEventListener("mouseup", function(e) {
      if (e.button !== 0 || !pointerDownPos) return;
      const dist = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
      pointerDownPos = null;
      const id = pendingClickId;
      pendingClickId = null;
      if (dist < 6) {
        if (id) {
          commitGalaxySelection(id);
        } else {
          // Quick tap: allow a brief window if Plotly emits plotly_click on the next frame
          lastClickWindowUntil = performance.now() + 250;
        }
      }
    }, true);

    wrapper.addEventListener("mouseleave", function() {
      pointerDownPos = null;
      pendingClickId = null;
      lastClickWindowUntil = 0;
    }, true);
  }

  // Plotly native updatemenus dropdown listener (Server Mode uses method='skip')
  graph.on("plotly_buttonclicked", function(ev) {
    if (SERVER_MODE && ev && ev.button && ev.button.args && ev.button.args[0] && ev.button.args[0].dataset) {
      switchDataset(ev.button.args[0].dataset, true);
    }
  });

  // Plotly native updatemenus dropdown listener (Static Export Mode uses method='update')
  graph.on("plotly_restyle", function() {
    if (SERVER_MODE) return;
    for (const [key, item] of Object.entries(DATASETS)) {
      const trace = graph.data[item.primary_trace];
      if (trace && (trace.visible === true || trace.visible === undefined)) {
        if (currentDatasetKey !== key) {
          switchDataset(key, false);
        }
        break;
      }
    }
  });

  initFlyControls();
}

window.addEventListener("DOMContentLoaded", initApp);
