#!/usr/bin/env node
// Self-contained 6-angle studio turnaround renderer for cobot-atlas local QA
// (hero_38, right_128, back_218, left_308, top_75, low_m25) using three.js + Playwright.
// Tested with three==0.182.0 and playwright==1.62.1 (AgX exposure 1.05, RoomEnvironment).
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { readFileSync, writeFileSync, statSync, mkdirSync } from "node:fs";
import { extname, join, resolve } from "node:path";

function argument(name, fallback) {
  const index = process.argv.indexOf(name);
  return index > 0 ? process.argv[index + 1] : fallback;
}

const jobPath = resolve(argument("--job", ""));
const modules = resolve(argument("--node-modules", ""));
const job = JSON.parse(readFileSync(jobPath, "utf8"));
const require = createRequire(join(modules, "noop.js"));
const { chromium } = require("playwright");

const size = job.size ?? 384;
const background = job.background ?? "#F7F3E9";
const views = [
  { tag: "hero_38",   az: 38,  el: 22 },
  { tag: "right_128", az: 128, el: 22 },
  { tag: "back_218",  az: 218, el: 22 },
  { tag: "left_308",  az: 308, el: 22 },
  { tag: "top_75",    az: 38,  el: 75 },
  { tag: "low_m25",   az: 38,  el: -25 },
];

const page = `<!doctype html><html><head><meta charset="utf-8">
<script type="importmap">{"imports":{"three":"/three/build/three.module.js",
"three/addons/":"/three/examples/jsm/"}}</script></head>
<body style="margin:0;background:${background}"><canvas id="c"></canvas>
<script type="module">
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";

const S = ${size};
const canvas = document.getElementById("c");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(1);
renderer.setSize(S, S, false);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.AgXToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.VSMShadowMap;

const environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.03).texture;
const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);

window.renderViews = async (url, views) => {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color("${background}");
  scene.environment = environment;
  scene.environmentIntensity = 0.90;
  const gltf = await loader.loadAsync(url);
  const object = gltf.scene;
  object.traverse((node) => {
    if (node.isMesh) {
      node.castShadow = true;
      node.receiveShadow = true;
      const materials = Array.isArray(node.material) ? node.material : [node.material];
      for (const material of materials) {
        if (material && "envMapIntensity" in material) material.envMapIntensity = 1.0;
        if (material) material.side = THREE.DoubleSide;
      }
    }
  });
  const box = new THREE.Box3().setFromObject(object);
  const centre = box.getCenter(new THREE.Vector3());
  object.position.sub(new THREE.Vector3(centre.x, box.min.y, centre.z));
  scene.add(object);
  const fitted = new THREE.Box3().setFromObject(object);
  const sphere = fitted.getBoundingSphere(new THREE.Sphere());
  const r = Math.max(sphere.radius, 1e-6);

  const key = new THREE.DirectionalLight(0xffffff, 1.8);
  key.position.set(-1.6 * r, 5.4 * r, 2.4 * r);
  scene.add(key);
  const fill = new THREE.DirectionalLight(0xffffff, 0.85);
  fill.position.set(2.5 * r, -2.0 * r, -2.5 * r);
  scene.add(fill);
  scene.add(new THREE.HemisphereLight(0xffffff, 0xe6dccb, 0.45));

  const fov = 26;
  const camera = new THREE.PerspectiveCamera(fov, 1, 0.01 * r, 100 * r);
  const distance = (r / Math.sin(THREE.MathUtils.degToRad(fov / 2))) * 1.06;
  const target = sphere.center.clone();
  const out = [];
  for (const v of views) {
    const az = THREE.MathUtils.degToRad(v.az);
    const el = THREE.MathUtils.degToRad(v.el);
    camera.position.set(
      target.x + distance * Math.sin(az) * Math.cos(el),
      target.y + distance * Math.sin(el),
      target.z + distance * Math.cos(az) * Math.cos(el));
    camera.lookAt(target);
    renderer.render(scene, camera);
    out.push(canvas.toDataURL("image/jpeg", 0.90));
  }
  scene.traverse((node) => {
    if (node.geometry) node.geometry.dispose();
    if (node.material) (Array.isArray(node.material) ? node.material : [node.material])
      .forEach((m) => { for (const k in m) if (m[k] && m[k].isTexture) m[k].dispose(); m.dispose(); });
  });
  return out;
};
window.ready = true;
</script></body></html>`;

const types = { ".js": "text/javascript", ".mjs": "text/javascript", ".glb": "model/gltf-binary",
  ".wasm": "application/wasm", ".json": "application/json" };
const meshes = new Map(job.items.map((item, index) => [`/mesh/${index}.glb`, item.glb]));
const server = createServer((request, response) => {
  const url = decodeURIComponent(request.url.split("?")[0]);
  let file = null;
  if (url === "/" || url === "/index.html") {
    response.writeHead(200, { "content-type": "text/html" });
    response.end(page);
    return;
  }
  if (url.startsWith("/three/")) file = join(modules, "three", url.slice("/three/".length));
  else if (meshes.has(url)) file = meshes.get(url);
  try {
    if (!file || !statSync(file).isFile()) throw new Error("missing");
    response.writeHead(200, { "content-type": types[extname(file)] ?? "application/octet-stream" });
    response.end(readFileSync(file));
  } catch {
    response.writeHead(404);
    response.end();
  }
});
await new Promise((ready) => server.listen(0, "127.0.0.1", ready));
const origin = `http://127.0.0.1:${server.address().port}`;

const browser = await chromium.launch({ args: ["--use-angle=metal", "--enable-gpu-rasterization", "--ignore-gpu-blocklist"] });
const tab = await browser.newPage({ viewport: { width: size, height: size } });
await tab.goto(`${origin}/index.html`);
await tab.waitForFunction(() => window.ready === true, null, { timeout: 120000 });
mkdirSync(job.out_dir, { recursive: true });
for (const [index, item] of job.items.entries()) {
  const urls = await tab.evaluate(({ u, v }) => window.renderViews(u, v), { u: `${origin}/mesh/${index}.glb`, v: views });
  for (let vi = 0; vi < views.length; vi++) {
    writeFileSync(join(job.out_dir, `${item.id}__${views[vi].tag}.jpg`), Buffer.from(urls[vi].split(",")[1], "base64"));
  }
  console.log(`rendered 6 views for ${item.id}`);
}
await browser.close();
server.close();
