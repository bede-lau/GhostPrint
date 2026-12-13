// Compare staged artifacts with the running read-only Ghostprint server.
import {get} from '../sites/ghostprint/dist/archive.js';
import assert from 'node:assert/strict';
import {gunzipSync} from 'node:zlib';
import {readFileSync} from 'node:fs';
import http from 'node:http';

const port = Number(process.argv[2] || 8794);
const asset = path => readFileSync(new URL('../sites/ghostprint/dist'+path, import.meta.url));
globalThis.fetch = async path => new Response(asset(path));
const local = path => new Promise((resolve, reject) => {
  http.get({hostname:'127.0.0.1', port, path:'/api/sessions/'+path}, res => {
    const chunks = [];
    res.on('data', chunk => chunks.push(chunk));
    res.on('error', reject);
    res.on('end', () => {
      if (res.statusCode !== 200) return reject(new Error(path+' failed with '+res.statusCode));
      resolve(JSON.parse(Buffer.concat(chunks)));
    });
  }).on('error', reject);
});
// Tick reconstruction in the static adapter retains eight decimal places.
const clean = obj => JSON.parse(JSON.stringify(obj, (_,v) =>
  typeof v === 'number' && !Number.isInteger(v) ? Math.round(v*1e8)/1e8 : v));
let sessions = 0, lookups = 0;
for (const {file_id:id} of (await get('/api/sessions')).sessions) {
  const day = await local(id);
  assert.deepEqual(clean(await get('/api/sessions/'+id)), clean(day));
  const scores = gunzipSync(asset('/sessions/'+id+'/scores.bin'));
  const samples = [2,50,Math.floor(day.session.n_orders/3),day.session.n_orders-1];
  const candidate = day.orders[2].investigation.related.find(p=>p.rank>50);
  if (candidate) samples.push(candidate.rank-1);
  for (const i of samples) {
    const oid = scores.subarray(i*8,i*8+8).toString('hex');
    const route = id+'/orders/'+oid;
    const [actual, expected] = await Promise.all([get('/api/sessions/'+route),local(route)]);
    try { assert.deepEqual(clean(actual), clean(expected)); }
    catch (err) { console.error(route,err.message.slice(0,1600)); process.exit(1); }
    lookups++;
  }
  sessions++;
}
console.log('Verified',sessions,'overviews and',lookups,'lookups');
