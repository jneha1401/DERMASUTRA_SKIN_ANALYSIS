// The interactive 3D face.
//
// A standardised, untextured head mesh with findings projected onto its surface
// at the anatomical point each finding was assigned to. This is NOT a
// reconstruction of the subject's face, and the page says so wherever it is
// shown: three photographs do not determine a personal face shape, and nothing
// here attempts to.
//
// How a finding reaches the surface:
//   1. regions.js gives the subregion its anchor landmark indices and a nudge.
//   2. vendor/head/landmarks.json gives where each of the 468 face-mesh points
//      sits on this particular head, in this head's own normalised scale.
//   3. The anchor point is averaged, nudged, lifted off the surface and cast back
//      down along the surface normal, so the marker lands on the skin even where
//      the anchor average falls slightly inside or outside the mesh.
//
// Markers never invent a position: a finding with no subregion is handed back to
// the caller as unplaceable, and the dashboard lists it instead of drawing it.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { DecalGeometry } from 'three/addons/geometries/DecalGeometry.js';
import { subregions, subregion, faceFrame, anchorPoint, spotNeighbours } from './regions.js';

const ASSETS = 'vendor/head/';
const HEAD_HEIGHT = 3.2;      // world units, crown to collarbone; fixes the scale the landmarks were recorded in
const SURFACE = '#d9d4cf';    // one flat neutral tone: the model has no skin of its own
const EYES = '#eae6e2';

function texture(draw) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 128;
  draw(canvas.getContext('2d'));
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  return map;
}

const MARKS = {
  // A localized finding: one place, a hard edge.
  localized: texture((g) => {
    g.fillStyle = 'rgba(255,255,255,0.80)';
    g.beginPath(); g.arc(64, 64, 46, 0, Math.PI * 2); g.fill();
    g.strokeStyle = 'rgba(255,255,255,1)'; g.lineWidth = 10;
    g.beginPath(); g.arc(64, 64, 46, 0, Math.PI * 2); g.stroke();
  }),
  // A diffuse finding: an area, no border to claim.
  diffuse: texture((g) => {
    const fade = g.createRadialGradient(64, 64, 6, 64, 64, 62);
    fade.addColorStop(0, 'rgba(255,255,255,0.72)');
    fade.addColorStop(0.55, 'rgba(255,255,255,0.46)');
    fade.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = fade; g.fillRect(0, 0, 128, 128);
  }),
  // An area that is also uncertain. The dashed ring alone, at the size of a
  // cheek, reads as a target rather than an area, so the soft fill stays and
  // the dashes go round the outside of it.
  diffuseUncertain: texture((g) => {
    const fade = g.createRadialGradient(64, 64, 6, 64, 64, 62);
    fade.addColorStop(0, 'rgba(255,255,255,0.42)');
    fade.addColorStop(0.6, 'rgba(255,255,255,0.26)');
    fade.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = fade; g.fillRect(0, 0, 128, 128);
    g.strokeStyle = 'rgba(255,255,255,0.9)'; g.lineWidth = 7; g.setLineDash([11, 13]);
    g.beginPath(); g.arc(64, 64, 52, 0, Math.PI * 2); g.stroke();
  }),
  // Low confidence, or could not be assessed: hollow and dashed, so it reads as a
  // question rather than an observation.
  uncertain: texture((g) => {
    g.strokeStyle = 'rgba(255,255,255,1)'; g.lineWidth = 11; g.setLineDash([13, 13]);
    g.beginPath(); g.arc(64, 64, 44, 0, Math.PI * 2); g.stroke();
  }),
  // A subregion outline, drawn only when region boundaries are switched on.
  // Not assessed. Deliberately unlike every finding mark: no colour of its own,
  // a cross-hatch rather than a ring, because it is the absence of a reading.
  // Without it an area nothing could be measured in looks exactly like an area
  // where nothing was found.
  notAssessed: texture((g) => {
    g.strokeStyle = 'rgba(255,255,255,0.75)'; g.lineWidth = 3;
    for (let i = -128; i < 128; i += 14) {
      g.beginPath(); g.moveTo(i, 0); g.lineTo(i + 128, 128); g.stroke();
    }
  }),
  boundary: texture((g) => {
    g.strokeStyle = 'rgba(255,255,255,0.95)'; g.lineWidth = 5; g.setLineDash([7, 9]);
    g.beginPath(); g.arc(64, 64, 54, 0, Math.PI * 2); g.stroke();
  }),
};

const UNCERTAIN_STATUSES = new Set(['low_confidence', 'insufficient_evidence', 'unable_to_assess']);

export async function createFace3D(canvas, stage) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;

  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x39414f, 1.45));
  const key = new THREE.DirectionalLight(0xfff5ec, 2.0);
  key.position.set(2.5, 3, 6);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xdfe9ff, 0.7);
  fill.position.set(-5, 1, 3);
  scene.add(fill);
  const rim = new THREE.DirectionalLight(0xb0c6ff, 1.0);
  rim.position.set(-3, 2.5, -5);
  scene.add(rim);

  const model = await new OBJLoader().loadAsync(`${ASSETS}neutral_head.obj`);
  const mesh = model.getObjectByName('head');
  const eyes = model.getObjectByName('eyes');
  if (!mesh) throw new Error('The head mesh is missing from the model file.');
  mesh.material = new THREE.MeshStandardMaterial({
    color: SURFACE, roughness: 0.6, metalness: 0, side: THREE.DoubleSide,
  });
  if (eyes) eyes.material = new THREE.MeshStandardMaterial({ color: EYES, roughness: 0.35, metalness: 0 });

  // The same normalisation the landmark file was recorded under. Changing it
  // would silently move every marker.
  const raw = new THREE.Box3().setFromObject(mesh);
  const rawSize = raw.getSize(new THREE.Vector3());
  const rawCentre = raw.getCenter(new THREE.Vector3());
  const k = HEAD_HEIGHT / rawSize.y;
  model.scale.multiplyScalar(k);
  model.position.sub(rawCentre.multiplyScalar(k));
  model.updateMatrixWorld(true);
  scene.add(model);

  const raycaster = new THREE.Raycaster();
  function onSurface(origin, direction) {
    raycaster.set(origin, direction.clone().normalize());
    const hit = raycaster.intersectObject(mesh, false)[0];
    if (!hit) return null;
    return {
      point: hit.point.clone(),
      normal: hit.face.normal.clone().transformDirection(mesh.matrixWorld),
    };
  }

  const landmarks = await fetch(`${ASSETS}landmarks.json`).then((r) => {
    if (!r.ok) throw new Error('vendor/head/landmarks.json could not be read.');
    return r.json();
  });
  const P = landmarks.points.map((p) => new THREE.Vector3().fromArray(p));
  const N = landmarks.normals.map((n) => new THREE.Vector3().fromArray(n));
  const frame = faceFrame(landmarks.points);
  const faceWidth = frame.width;
  const faceCentre = new THREE.Vector3().add(P[10]).add(P[152]).add(P[234]).add(P[454]).multiplyScalar(0.25);

  // One surface anchor per subregion, computed once.
  const anchors = new Map();
  for (const sub of subregions()) {
    const mean = new THREE.Vector3().fromArray(anchorPoint(sub, landmarks.points, frame));
    const normal = new THREE.Vector3();
    for (const i of sub.anchors) normal.add(N[i]);
    normal.normalize();
    const placed = onSurface(mean.clone().addScaledVector(normal, faceWidth * 0.6), normal.clone().negate());
    anchors.set(sub.id, placed || { point: mean, normal });
  }

  // Where one reported spot sits on this mesh. Cached: a report repeats the same
  // handful of positions every time the filter changes.
  const spotCache = new Map();
  function spotSurface(spot) {
    const key = `${spot.u.toFixed(4)},${spot.v.toFixed(4)}`;
    const hit = spotCache.get(key);
    if (hit) return hit;

    const near = spotNeighbours(spot, landmarks.points, frame, 3);
    const point = new THREE.Vector3();
    const normal = new THREE.Vector3();
    let total = 0;
    for (const { i, d } of near) {
      const w = 1 / Math.max(d, 1e-4);
      point.addScaledVector(P[i], w);
      normal.addScaledVector(N[i], w);
      total += w;
    }
    point.multiplyScalar(1 / total);
    normal.multiplyScalar(1 / total).normalize();
    const placed = onSurface(point.clone().addScaledVector(normal, faceWidth * 0.6), normal.clone().negate())
      || { point, normal };
    spotCache.set(key, placed);
    return placed;
  }

  const camera = new THREE.PerspectiveCamera(26, 1, 0.1, 100);
  const target = new THREE.Vector3(0, faceCentre.y - 0.22, 0);
  camera.position.set(0, target.y, 8.2);
  const controls = new OrbitControls(camera, canvas);
  controls.target.copy(target);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.enablePan = true;
  controls.screenSpacePanning = true;
  controls.enableZoom = true;
  controls.minDistance = 3.6;
  controls.maxDistance = 11;
  controls.minPolarAngle = 0.75;
  controls.maxPolarAngle = 2.25;

  let turn = null;
  let dragging = false;
  controls.addEventListener('start', () => { turn = null; dragging = true; api.onHover(null); });
  controls.addEventListener('end', () => { dragging = false; });

  function resize() {
    const w = stage.clientWidth;
    const h = stage.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.fov = w / h < 0.85 ? 26 / Math.max(0.5, (w / h) / 0.85) : 26;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(stage);
  resize();

  function setAzimuth(angle) {
    const spherical = new THREE.Spherical().setFromVector3(camera.position.clone().sub(controls.target));
    spherical.theta = angle;
    camera.position.copy(controls.target).add(new THREE.Vector3().setFromSpherical(spherical));
  }

  (function frameLoop(now) {
    if (turn) {
      const elapsed = (now - turn.start) / 1000;
      const u = Math.min(1, elapsed / turn.seconds);
      const eased = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
      setAzimuth(turn.from + (turn.to - turn.from) * eased);
      if (u >= 1) turn = null;
    }
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(frameLoop);
  }(performance.now()));

  // ---- markers ----
  const helper = new THREE.Object3D();
  let placed = [];
  let unassessed = [];        // { finding, object, centre }
  let boundaries = [];
  let hovered = null;
  let visibleFor = () => true;

  function decal(at, size, map, color, opacity, order) {
    helper.position.copy(at.point);
    helper.lookAt(at.point.clone().add(at.normal));
    const geometry = new DecalGeometry(mesh, at.point, helper.rotation, new THREE.Vector3(size, size, size));
    const object = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({
      map, color, transparent: true, opacity,
      depthWrite: false, polygonOffset: true, polygonOffsetFactor: -4 - order,
    }));
    object.renderOrder = order;
    scene.add(object);
    return object;
  }

  function dispose(list) {
    for (const entry of list) {
      scene.remove(entry.object);
      entry.object.geometry.dispose();
      entry.object.material.dispose();
    }
  }

  /**
   * findings: [{ id, color, subregionId, distribution, status, spots, areaFraction }]
   * `spots` are the measured positions in the face frame, drawn where they were
   * measured; `areaFraction` sizes a finding that is an area rather than marks.
   * Returns the ids that could not be placed.
   */
  // A subregion's drawn width, as a multiple of its radius. Slightly under two,
  // because neighbouring subregions overlap at exactly two and nothing on this
  // head is a circle. The boundary outline and a finding that covers a whole
  // subregion are the same size by construction: they are the same claim.
  const SUBREGION_SPAN = 1.9;

  function setFindings(list) {
    dispose(placed);
    placed = [];
    hovered = null;
    const unplaceable = [];

    for (const finding of list) {
      const sub = finding.subregionId ? subregion(finding.subregionId) : null;
      const anchor = finding.subregionId ? anchors.get(finding.subregionId) : null;
      const extent = sub ? sub.radius * faceWidth : faceWidth * 0.1;

      // A finding that measured individual marks is drawn at those marks. Only
      // one that measured an area - redness over a cheek, shine on a nose - is
      // drawn at the subregion's anchor, and then at the measured size.
      if (finding.spots && finding.spots.length) {
        for (const spot of finding.spots) {
          const at = spotSurface(spot);
          const size = Math.max(faceWidth * 0.022, spot.diameter * faceWidth * 1.6);
          const uncertain = UNCERTAIN_STATUSES.has(finding.status);
          const map = uncertain ? MARKS.uncertain : MARKS.localized;
          const object = decal(at, size, map, finding.color, uncertain ? 0.95 : 0.9, 4);
          placed.push({ finding, object, centre: at.point.clone() });
        }
        continue;
      }

      if (!anchor) {
        unplaceable.push(finding.id);
        continue;
      }

      const uncertain = UNCERTAIN_STATUSES.has(finding.status);
      const map = uncertain ? MARKS.diffuseUncertain : MARKS.diffuse;
      // area_fraction is a share of the subregion's area, so the width that
      // covers it is the square root of it - not the fraction itself.
      const share = typeof finding.areaFraction === 'number'
        ? Math.max(0.12, Math.min(1, finding.areaFraction))
        : 0.6;
      // ...and the width that covers the whole subregion is the width its
      // boundary is drawn at, not its radius. Drawing a finding that covers all
      // of a forehead at the radius put a mark over a quarter of it, which is
      // how "the whole forehead" reached the page as a dot near the hairline.
      const size = extent * SUBREGION_SPAN * Math.sqrt(share);
      const object = decal(anchor, size, map, finding.color, uncertain ? 0.95 : 0.85, 3);
      placed.push({ finding, object, centre: anchor.point.clone() });
    }

    applyFilter();
    return unplaceable;
  }

  function setBoundaries(on) {
    dispose(boundaries);
    boundaries = [];
    if (!on) return;
    for (const sub of subregions()) {
      const anchor = anchors.get(sub.id);
      if (!anchor) continue;
      const object = decal(anchor, sub.radius * faceWidth * SUBREGION_SPAN, MARKS.boundary,
        sub.assessable === false ? '#7b8594' : '#2f3a4a', 0.5, 1);
      boundaries.push({ sub, object });
    }
  }

  function applyFilter() {
    for (const entry of placed) entry.object.visible = visibleFor(entry.finding);
  }

  /** predicate(finding) -> boolean */
  function setFilter(predicate) {
    visibleFor = predicate || (() => true);
    applyFilter();
  }

  function pick(event) {
    const rect = canvas.getBoundingClientRect();
    raycaster.setFromCamera(new THREE.Vector2(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      -((event.clientY - rect.top) / rect.height) * 2 + 1,
    ), camera);
    const skin = raycaster.intersectObject(mesh, false)[0];
    if (!skin) return null;
    const candidates = placed.filter((entry) => entry.object.visible);
    const hits = raycaster.intersectObjects(candidates.map((entry) => entry.object), false)
      .filter((hit) => hit.distance <= skin.distance + faceWidth * 0.06);   // not a marker on the far side
    if (!hits.length) return null;
    const rank = (entry) => (entry.finding.distribution === 'diffuse' ? 1 : 0);
    return hits
      .map((hit) => candidates.find((entry) => entry.object === hit.object))
      .sort((a, b) => rank(a) - rank(b) || a.centre.distanceTo(skin.point) - b.centre.distanceTo(skin.point))[0];
  }

  function emphasise(entry) {
    for (const other of placed) {
      other.object.material.opacity = !entry ? 0.9 : (other === entry ? 1 : 0.42);
    }
  }

  function onPointerMove(event) {
    if (dragging) return;
    const entry = pick(event);
    if (entry !== hovered) {
      hovered = entry;
      emphasise(entry);
      api.onHover(entry ? entry.finding : null, event);
    }
    canvas.style.cursor = entry ? 'pointer' : 'grab';
  }

  canvas.addEventListener('pointermove', onPointerMove);
  canvas.addEventListener('pointerleave', () => {
    hovered = null;
    emphasise(null);
    api.onHover(null);
  });
  canvas.addEventListener('click', (event) => {
    const entry = pick(event);
    if (entry) api.onSelect(entry.finding);
  });

  /** Grey out the subregions the report could not assess. */
  function setUnassessed(list) {
    dispose(unassessed);
    unassessed = [];
    for (const item of list || []) {
      const sub = subregion(item.subregion_id);
      const anchor = anchors.get(item.subregion_id);
      if (!sub || !anchor) continue;
      const object = decal(anchor, sub.radius * faceWidth * SUBREGION_SPAN,
        MARKS.notAssessed, '#8b8f96', 0.5, 2);
      unassessed.push({ item, object });
    }
  }

  const api = {
    onHover: () => {},
    setUnassessed,
    onSelect: () => {},
    setFindings,
    setBoundaries,
    setFilter,
    resize,
    /** Highlight one finding from outside the canvas (list hover / selection). */
    highlight(id) {
      const entry = placed.find((e) => e.finding.id === id && e.object.visible) || null;
      hovered = entry;
      emphasise(entry);
    },
    view(degrees, seconds = 0.85) {
      turn = {
        start: performance.now(),
        from: controls.getAzimuthalAngle(),
        to: (degrees * Math.PI) / 180,
        seconds,
      };
    },
    reset() {
      controls.target.copy(target);
      camera.position.set(0, target.y, 8.2);
      turn = null;
    },
    /** A still of the current camera, for the printed report. */
    snapshot() {
      renderer.render(scene, camera);
      return canvas.toDataURL('image/png');
    },
  };
  return api;
}
