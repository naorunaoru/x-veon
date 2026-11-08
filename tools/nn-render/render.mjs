// Renders full-frame linear neural-demosaic output through the app's real pipeline in headless Chrome.
// usage: node tools/nn-render/render.mjs --out <dir> [--runs N] [--precision fp32|fp16] <raw files...>
import { build } from 'esbuild';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { startServer } from './server.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '../..');
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

const args = process.argv.slice(2);
let outDir, runs = 1, precision;
const rawFiles = [];
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--out') outDir = path.resolve(args[++i]);
  else if (args[i] === '--runs') runs = Number(args[++i]);
  else if (args[i] === '--precision') precision = args[++i];
  else rawFiles.push(path.resolve(args[i]));
}
if (!outDir || rawFiles.length === 0 || !(runs >= 1) || (precision && !['fp32', 'fp16'].includes(precision))) {
  console.error('usage: node tools/nn-render/render.mjs --out <dir> [--runs N] [--precision fp32|fp16] <raw files...>');
  process.exit(2);
}
fs.mkdirSync(outDir, { recursive: true });

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'nn-render-'));
const dist = path.join(tmp, 'dist');
const cleanups = [() => fs.rmSync(tmp, { recursive: true, force: true })];
let failed = false;

try {
  // The bundle: the page and the decode worker, with `@` pointing at the app's sources.
  await build({
    entryPoints: [path.join(HERE, 'page.ts'), path.join(REPO, 'shared/src/pipeline/decode/decode-worker.ts')],
    bundle: true, format: 'esm', target: 'esnext', outdir: dist, entryNames: '[name]',
    alias: { '@': path.join(REPO, 'shared/src') },
    define: { 'import.meta.env.BASE_URL': '"/"' }, logLevel: 'warning',
  });
  fs.writeFileSync(path.join(dist, 'index.html'),
    '<!doctype html><meta charset="utf-8"><script type="module" src="./page.js"></script>');
  fs.symlinkSync(path.join(REPO, 'shared/crates/rawloader-wasm/pkg/rawloader_wasm_bg.wasm'), path.join(dist, 'rawloader_wasm_bg.wasm'));
  // While ONNX Runtime is installed it loads its wasm files next to the bundle.
  const ortDist = path.join(REPO, 'node_modules/onnxruntime-web/dist');
  if (fs.existsSync(ortDist)) {
    for (const f of fs.readdirSync(ortDist).filter((f) => f.startsWith('ort-wasm'))) {
      fs.symlinkSync(path.join(ortDist, f), path.join(dist, f));
    }
  }

  const names = rawFiles.map((f) => path.basename(f));
  const server = await startServer({
    distDir: dist, checkpointsDir: path.join(REPO, 'shared/public/checkpoints'), files: rawFiles,
    outFiles: names.map((n) => path.join(outDir, `${n}.f32`)),
  });
  cleanups.push(server.close);

  // A fresh profile every run: a reused one served a stale cached wasm module.
  const profile = path.join(tmp, 'profile');
  const chrome = spawn(CHROME, [
    '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`, '--no-first-run',
    '--no-default-browser-check', '--enable-unsafe-webgpu', '--enable-dawn-features=allow_unsafe_apis',
    '--disable-dawn-features=timestamp_quantization', 'about:blank',
  ], { stdio: 'ignore' });
  cleanups.push(() => chrome.kill());
  const portFile = path.join(profile, 'DevToolsActivePort');
  for (let i = 0; !fs.existsSync(portFile); i++) {
    if (i > 100) throw new Error('Chrome did not start');
    await new Promise((r) => setTimeout(r, 100));
  }
  const dbg = `http://127.0.0.1:${fs.readFileSync(portFile, 'utf8').split('\n')[0]}`;

  let target = (await (await fetch(`${dbg}/json/list`)).json()).find((t) => t.type === 'page');
  target ??= await (await fetch(`${dbg}/json/new?about:blank`, { method: 'PUT' })).json();
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
  cleanups.push(() => ws.close());
  let id = 0;
  const pending = new Map();
  ws.onmessage = (m) => {
    const msg = JSON.parse(m.data);
    if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
    else if (msg.method === 'Runtime.consoleAPICalled') {
      console.error(`[console.${msg.params.type}]`, msg.params.args.map((a) => a.value ?? a.description ?? '').join(' '));
    } else if (msg.method === 'Runtime.exceptionThrown') {
      console.error('[exception]', JSON.stringify(msg.params.exceptionDetails).slice(0, 2000));
    }
  };
  const send = (method, params = {}) => new Promise((resolve) => {
    const i = ++id; pending.set(i, resolve); ws.send(JSON.stringify({ id: i, method, params }));
  });
  const evaluate = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.error) throw new Error(JSON.stringify(r.error));
    if (r.result.exceptionDetails) {
      const d = r.result.exceptionDetails;
      throw new Error(d.exception?.description ?? d.exception?.value ?? d.text);
    }
    return r.result.result.value;
  };

  await send('Runtime.enable');
  await send('Page.enable');
  await send('Page.navigate', { url: `http://127.0.0.1:${server.port}/index.html` });
  for (let i = 0; (await evaluate('typeof window.nnRender')) !== 'object'; i++) {
    if (i > 150) throw new Error('The render page did not load');
    await new Promise((r) => setTimeout(r, 200));
  }

  for (let i = 0; i < rawFiles.length; i++) {
    try {
      const r = await evaluate(`nnRender.render(${i}, ${runs}, ${precision ? JSON.stringify(precision) : 'undefined'})`);
      const meta = { width: r.width, height: r.height, file: names[i], ms: r.ms, backend: r.backend };
      fs.writeFileSync(path.join(outDir, `${names[i]}.json`), JSON.stringify(meta, null, 2) + '\n');
      const sorted = [...r.ms].sort((a, b) => a - b);
      console.log(`${names[i]}: ${r.width}x${r.height} ${r.backend} median ${sorted[sorted.length >> 1].toFixed(0)} ms`);
    } catch (e) {
      failed = true;
      console.error(`FAILED ${names[i]}: ${e.message}`);
      fs.rmSync(path.join(outDir, `${names[i]}.f32`), { force: true });
    }
  }
} catch (e) {
  failed = true;
  console.error(e);
} finally {
  for (const c of cleanups.reverse()) try { c(); } catch {}
}
process.exit(failed ? 1 : 0);
