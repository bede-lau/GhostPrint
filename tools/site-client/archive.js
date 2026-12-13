// Read the locally scored session on demand. No credentials or Python runtime.
const files = id => '/sessions/' + id + '/';
const formatID = value => value.toString(16).padStart(16,'0');
async function binary(path) {
  const response = await fetch(path);
  if (!response.ok) throw Error('Session archive unavailable. Please retry.');
  const stream = response.body.pipeThrough(new DecompressionStream('gzip'));
  return new DataView(await new Response(stream).arrayBuffer());
}
let cached;
function scores(id) {
  if (cached?.id === id) return cached.request;
  const request = binary(files(id)+'scores.bin').then(view => {
    const count = view.byteLength / 16;
    return {
      count,
      key: i => formatID(view.getBigUint64(i*8)),
      score: i => view.getFloat64((count+i)*8,true)
    };
  });
  cached = {id,request};
  request.catch(()=>{ if(cached?.request === request) cached = null; });
  return request;
}

export async function exportCSV(id) {
  const data = await scores(id), lines = ['file_id,order_id,score\n'];
  for(let i=0;i<data.count;i++) lines.push(id+','+data.key(i)+','+data.score(i)+'\n');
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([lines.join('')],{type:'text/csv;charset=utf-8'}));
  link.download = 'predictions.csv';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),30000);
}

function localTime(micros) {
  const two = v => String(v).padStart(2,'0');
  return two(Math.floor(micros/3600000000))+':'+two(Math.floor(micros/60000000)%60)+':'+
    two(Math.floor(micros/1000000)%60)+'.'+String(micros%1000000).padStart(6,'0');
}
// Serverless lookup uses the same evidence contract as the Python session.
// Only the selected day's tape and precomputed one-feature probes are read.
function investigate(order, data, probes, tape) {
  const {n, ids, lots, flags, eventAt} = tape;
  const length = probes.getUint32(0, true);
  const header = new TextDecoder().decode(new Uint8Array(probes.buffer, 4, length));
  const {count, baselines, radius, probes: names} = JSON.parse(header);
  const baseline = baselines[order.side];
  if (count !== data.count || !baseline || probes.byteLength !== 4+length+8*names.length*count)
    throw Error("The session archive has changed. Reload and retry.");
  const alternatives = {placements:1, elapsed:baseline.median_ms, lots:baseline.median_lots, distance:0};
  const sensitivity = names.map((feature, i) => ({
    feature, actual: feature==="elapsed" ? order.elapsed/1e6 : order[feature],
    alternative: alternatives[feature],
    score: probes.getFloat64(4+length+8*(count*i+order.rank-1),true)
  })).filter(p => Number.isFinite(p.score) && p.score !== order.score)
    .sort((a,b) => Math.abs(b.score-order.score)-Math.abs(a.score-order.score)).slice(0,3);
  const window = {start:Math.max(0,order.start-radius), end:Math.min(n-1,order.start+radius)};
  const checks = ["Same-side comparison", "Score sensitivity"];
  const result = {baseline, sensitivity, window, checks, related:[]};
  if (!order.cancel || order.fills) return result;
  checks.push("Repeat search", "Opposite fills");
  const candidates = new Map();
  for (let i=window.start;i<=window.end;i++) {
    if (Math.abs(flags[i]) !== 1 || ids[i]===order.rank) continue;
    const rank = ids[i];
    if (!candidates.has(rank)) candidates.set(rank, {
      rank, order_id:data.key(rank-1), score:data.score(rank-1), side:Math.sign(flags[i]),
      lots:lots[i], start:i, placements:0, fills:0, history:[], history_total:0
    });
  }
  // A replacement in the window may have first rested before the window.
  for (let i=0;i<window.start && candidates.size;i++) candidates.delete(ids[i]);
  for (let i=window.start;i<n && candidates.size;i++) {
    const row = candidates.get(ids[i]);
    if (!row) continue;
    const kind = Math.abs(flags[i]);
    row.end = i;
    row.cancel = kind === 6;
    if (kind===1) row.placements++;
    if (kind===2) row.fills++;
    row.history_total++;
    if (row.history.length===20) row.history.splice(10,1);
    row.history.push(i);
  }
  const distance = p => Math.abs(p.start-order.start);
  const peers = [...candidates.values()].sort((a,b)=>distance(a)-distance(b)||a.start-b.start);
  const repeats = peers.filter(p=>p.side===order.side && p.cancel && !p.fills && p.placements>1 &&
    Math.max(p.lots,order.lots)<=2*Math.min(p.lots,order.lots)).slice(0,2);
  const spans = [order,...repeats];
  const opposite = peers.filter(p=>p.side!==order.side && p.fills &&
    spans.some(q=>q.start<=p.start && p.start<=q.end)).slice(0,2);
  result.related = [...repeats,...opposite].map(p=>({...p,
    role:p.side===order.side?"repeat":"opposite", history:p.history.map(eventAt)}));
  return result;
}

function decode(view,rank,order_id,score,data,probes) {
  const n=view.getUint32(0,true), tick=view.getFloat64(4,true);
  let clock=Number(view.getBigUint64(12,true)), offset=20;
  function column(count=n) {
    const out=new Uint32Array(count), bytes=new Uint8Array(view.buffer, offset, count*4);
    for(let i=0;i<count;i++) out[i]=bytes[i]|(bytes[i+count]<<8)|(bytes[i+count*2]<<16)|(bytes[i+count*3]<<24);
    offset+=count*4;
    return out;
  }
  const times=new Float64Array(n);
  const delta=column(), ids=column(), incoming=column(), prices=column(), lots=column();
  const flags=new Int8Array(view.buffer,offset,n);
  offset+=n;
  const price = v => Number((tick*v).toFixed(8));
  const history=[],aggressor_fills=[],nearby=[];
  let begin=0, finish=0, placements=0, fills=0;
  const kinds={1:'PLACE',2:'TRADE',3:'CANCEL',4:'AMEND',6:'CANCEL'};
  function trade(seq,t){return [seq,localTime(t),Math.sign(flags[seq]),price(prices[seq]),lots[seq]]}
  for(let i=0;i<n;i++){
    clock+=delta[i];
    times[i]=clock;
    if(incoming[i]===rank) aggressor_fills.push(trade(i,clock));
    if(ids[i]!==rank) continue;
    if(!history.length) begin=clock;
    finish=clock;
    const kind=kinds[Math.abs(flags[i])];
    if(kind==='PLACE') placements++;
    if(kind==='TRADE') fills++;
    history.push([i,localTime(clock),kind,price(prices[i]),lots[i]]);
  }
  const start=history[0][0],end=history.at(-1)[0],side=Math.sign(flags[start]);
  const cancel=Math.abs(flags[end])===6;
  const truncated=history.length>200;
  const shown=truncated?history.slice(0,100).concat(history.slice(-100)):history;
  const order={rank,order_id,score,side,lots:lots[start],placements,fills,elapsed:(finish-begin)*1000,
    cancel,start,end,history:shown,history_total:history.length,truncated,nearby,aggressor_fills};
  const lower=Math.max(0,end-8);
  let time=finish;
  for(let i=end;i>lower;i--) time-=delta[i];
  for(const lane of ['same','other']){
    for(const phase of ['before','after']) order['peer_'+lane+'_count_'+phase+'_8']=cancel?0:null;
  }
  for(let i=lower;i<Math.min(n,end+9);i++){
    if(i>lower) time+=delta[i];
    if(ids[i]===rank||incoming[i]===rank) continue;
    if(Math.abs(flags[i])===2) nearby.push(trade(i,time));
    if(cancel && Math.abs(flags[i])===6){
      const lane=Math.sign(flags[i])===side?'same':'other';
      order['peer_'+lane+'_count_'+(i<end?'before':'after')+'_8']++;
    }
  }
  // Decode change lists just at the requested pre- and post-event positions.
  const wanted=[...new Set(shown.flatMap(([s])=>s?[s-1,s]:[s]))];
  const books=Object.fromEntries(wanted.map(s=>[s,[]]));
  for(let level=0;level<20;level++){
    const count=view.getUint32(offset,true);offset+=4;
    const gaps=column(count),p=column(count),q=column(count);
    let i=-1,next=gaps[0];
    for(const s of wanted){
      while(i+1<count && next<=s){i++;next+=gaps[i+1]}
      books[s].push(i>=0 && p[i] ? [price(p[i]),q[i]] : [null,null]);
    }
  }
  const touch=books[start-1]?.[side===1?9:10][0];
  order.distance=touch==null?null:Math.round(side*(touch-history[0][3])/tick);
  const eventAt = i=>[i,localTime(times[i]),kinds[Math.abs(flags[i])],price(prices[i]),lots[i]];
  order.investigation = investigate(order,data,probes,{n,ids,lots,flags,eventAt});
  return {order,books};
}

async function lookup(id,oid){
  if(/^[a-f0-9]{16}$/i.test(oid)){
    const data=await scores(id);
    for(let i=0;i<data.count;i++) if(data.key(i)===oid.toLowerCase()){
      const [view, probes]=await Promise.all(['lookup','investigation'].map(k=>binary(files(id)+k+'.bin')));
      return decode(view,i+1,data.key(i),data.score(i),data,probes);
    }
  }
  throw Error('No placed order with this ID in the selected session.');
}
export async function get(path){
  const [, , ,id,kind,order]=path.split('/');
  if(kind==='orders') return lookup(id,order);
  const name=!id?'/sessions.json':files(id)+(kind==='reveal'?'reveal':'overview')+'.json';
  const response=await fetch(name);
  if(!response.ok) throw Error('Cannot load this session. Please retry.');
  return response.json();
}
