// Static server for the render page: the bundle dir, the model checkpoints and the raw files
// named on the command line (served by index). POST /out/<i> streams a result body to disk.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { pipeline } from 'node:stream/promises';

const TYPES = {
  '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript',
  '.wasm': 'application/wasm', '.json': 'application/json',
};

/** files: raw paths; outFiles: where POST /out/<i> writes for each. Resolves to { port, close }. */
export function startServer({ distDir, checkpointsDir, files, outFiles }) {
  const mounts = [['/checkpoints/', checkpointsDir + '/'], ['/', distDir + '/']];
  const server = http.createServer(async (req, res) => {
    try {
      const url = decodeURIComponent(new URL(req.url, 'http://x').pathname);
      const headers = {
        'Cross-Origin-Opener-Policy': 'same-origin',
        'Cross-Origin-Embedder-Policy': 'require-corp',
        'Cache-Control': 'no-store',
      };
      let m;
      if (req.method === 'POST' && (m = url.match(/^\/out\/(\d+)$/)) && outFiles[+m[1]]) {
        await pipeline(req, fs.createWriteStream(outFiles[+m[1]]));
        res.writeHead(204, headers); res.end();
        return;
      }
      let file;
      if ((m = url.match(/^\/raw\/(\d+)$/)) && files[+m[1]]) {
        file = files[+m[1]];
      } else {
        const mount = mounts.find(([p]) => url.startsWith(p));
        file = path.join(mount[1], url.slice(mount[0].length) || 'index.html');
        if (!file.startsWith(mount[1])) { res.writeHead(403, headers); res.end(); return; }
      }
      const st = await fs.promises.stat(file).catch(() => null);
      if (!st?.isFile()) { res.writeHead(404, headers); res.end('not found'); return; }
      res.writeHead(200, {
        ...headers,
        'Content-Type': TYPES[path.extname(file)] ?? 'application/octet-stream',
        'Content-Length': st.size,
      });
      await pipeline(fs.createReadStream(file), res);
    } catch (e) {
      console.error('server error:', e);
      if (!res.headersSent) res.writeHead(500);
      res.end();
    }
  });
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () =>
    resolve({ port: server.address().port, close: () => server.close() })));
}
