const methods = [
  {id:'nn', name:'Neural network', color:'#55dfad'},
  {id:'qr', name:'QR-based', color:'#70adff'},
  {id:'chebyshev', name:'Chebyshev-based', color:'#b79bff'},
  {id:'arnoldi', name:'Arnoldi-based', color:'#f4b96e'}
];
const $ = id => document.getElementById(id);
const states = Object.fromEntries(methods.map(m => [m.id, {best:null, current:null}]));
let data = null, grid = [], running = false, controller = null, queue = [], receivedDone = false, timer = null;
const fmt = n => n == null ? '—' : (Math.abs(n) < .001 || Math.abs(n) >= 1000 ? n.toExponential(3) : n.toFixed(5));
const stepLabel = (id, n) => id === 'nn' ? `Epoch ${n.toLocaleString()}` : `Degree ${n}`;

for (const m of methods) {
  const card = document.createElement('article');
  card.className = 'chart-card'; card.style.setProperty('--line', m.color);
  card.innerHTML = `<div class="chart-head"><div class="method-title"><i class="method-dot"></i>${m.name}</div><div class="metric"><small>Best RMSE</small><strong id="metric-${m.id}">—</strong></div></div>
    <svg class="chart" id="chart-${m.id}" viewBox="0 0 560 252" role="img" aria-label="${m.name} approximation graph"></svg>
    <div class="chart-foot"><div class="legend"><span><i class="sample"></i>Data</span><span><i class="line"></i>Fit</span></div><span id="step-${m.id}">Waiting for run</span></div>`;
  $('cards').append(card);
}

function setStatus(text, mode='') {
  $('status').className = `status ${mode}`;
  $('status').querySelector('span').textContent = text;
}
function error(message='') { $('error').hidden = !message; $('error').textContent = message; }
function svg(tag, attrs, text) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
  if (text != null) el.textContent = text;
  return el;
}
function bounds(values) {
  let lo = Math.min(...values), hi = Math.max(...values);
  const pad = (hi-lo || Math.abs(hi) || 1) * .12;
  return [lo-pad, hi+pad];
}
function tick(n) { return Math.abs(n) < 1e-10 ? '0' : Number(n.toPrecision(3)).toString(); }
function draw(id, curve=null) {
  const chart = $(`chart-${id}`); chart.replaceChildren();
  if (!data) return;
  const left=49, right=544, top=13, bottom=214;
  const [xmin,xmax]=bounds(data.x), [ymin,ymax]=bounds(data.y);
  const px = x => left+(x-xmin)/(xmax-xmin)*(right-left);
  const py = y => bottom-(y-ymin)/(ymax-ymin)*(bottom-top);
  for(let i=0;i<=4;i++) {
    const x=xmin+(xmax-xmin)*i/4, y=ymin+(ymax-ymin)*i/4;
    chart.append(svg('line',{x1:px(x),x2:px(x),y1:top,y2:bottom,class:'grid'}));
    chart.append(svg('line',{x1:left,x2:right,y1:py(y),y2:py(y),class:'grid'}));
    chart.append(svg('text',{x:px(x),y:232,'text-anchor':'middle'},tick(x)));
    chart.append(svg('text',{x:left-8,y:py(y)+4,'text-anchor':'end'},tick(y)));
  }
  chart.append(svg('path',{d:`M${left} ${top}V${bottom}H${right}`,class:'axis',fill:'none'}));
  data.x.forEach((x,i)=>chart.append(svg('circle',{cx:px(x),cy:py(data.y[i]),r:2.2,class:'point'})));
  if(curve && grid.length===curve.length) {
    const d=curve.map((y,i)=>`${i?'L':'M'}${px(grid[i]).toFixed(2)} ${py(y).toFixed(2)}`).join(' ');
    // Clip fits to the plotting region when an early model overshoots.
    const clip=svg('clipPath',{id:`clip-${id}`}); clip.append(svg('rect',{x:left,y:top,width:right-left,height:bottom-top}));
    const defs=svg('defs',{}); defs.append(clip); chart.append(defs);
    chart.append(svg('path',{d,class:'curve','clip-path':`url(#clip-${id})`}));
  }
  chart.append(svg('text',{x:right,y:247,'text-anchor':'end'},'x'));
}
function reset() {
  for(const m of methods) {
    states[m.id]={best:null,current:null};
    $(`metric-${m.id}`).textContent='—'; $(`step-${m.id}`).textContent='Waiting for run'; draw(m.id);
  }
  table();
}
function table() {
  const best = methods.map(m=>states[m.id].best?.rmse).filter(v=>v!=null);
  const minimum = best.length ? Math.min(...best) : null;
  $('results').replaceChildren();
  for(const m of methods) {
    const b=states[m.id].best, tr=document.createElement('tr');
    const cells=[m.name,b ? (m.id==='nn' ? `Epoch ${b.step.toLocaleString()}` : `Degree ${b.step}`) : '—',
      b ? fmt(b.rmse) : '—', b ? `${states[m.id].current.time_ms.toFixed(1)} ms` : '—'];
    cells.forEach((v,i)=>{const td=document.createElement('td');td.textContent=v;if(i===2 && b && b.rmse===minimum)td.className='winner';tr.append(td);});
    $('results').append(tr);
  }
}
function show(event) {
  const s=states[event.method]; if(!s)return;
  s.current=event;
  if(!s.best || event.rmse<s.best.rmse) s.best=event;
  $(`metric-${event.method}`).textContent=fmt(s.best.rmse);
  $(`step-${event.method}`).textContent=stepLabel(event.method,event.step);
  draw(event.method,event.curve); table();
}
function finish(label='Complete') {
  clearInterval(timer); timer=null; running=false;
  $('run').classList.remove('running'); $('run').querySelector('span').textContent='Run experiment';
  for(const m of methods) {
    const b=states[m.id].best;
    if(b) { draw(m.id,b.curve); $(`step-${m.id}`).textContent=`Best · ${stepLabel(m.id,b.step)}`; }
  }
  setStatus(label,label==='Complete'?'done':'');
  for(const el of document.querySelectorAll('.setup input, .setup select, #add-dataset')) el.disabled=false;
}
function stop() {
  controller?.abort(); queue=[]; finish('Stopped');
}
async function loadData() {
  const id=$('dataset').value;
  $('run').disabled=true; error();
  try {
    const r=await fetch('/api/data?id='+encodeURIComponent(id));
    const value=await r.json(); if(!r.ok)throw Error(value.error);
    if(id!==$('dataset').value)return;
    data=value;
    const lo=Math.min(...data.x), hi=Math.max(...data.x);
    grid=Array.from({length:241},(_,i)=>lo+(hi-lo)*i/240);
    reset(); setStatus('Ready'); $('run').disabled=false;
  } catch(e) {error(e.message);}
}
async function run() {
  if(running) {stop();return;}
  const config={dataset:$('dataset').value,epochs:Number($('epochs').value),depth:Number($('depth').value),
    width:Number($('width').value),activation:$('activation').value,optimizer:$('optimizer').value};
  if([...document.querySelectorAll('.setup input')].some(el=>!el.checkValidity())) {error('Enter values within the allowed ranges.');return;}
  const candidateDelayMs=Number($('delay').value);
  error(); reset(); running=true; receivedDone=false; queue=[]; controller=new AbortController();
  const activeController=controller;
  $('run').classList.add('running'); $('run').querySelector('span').textContent='Stop experiment';
  for(const el of document.querySelectorAll('.setup input, .setup select, #add-dataset'))el.disabled=true;
  setStatus('Running','active');
  let lastFrameAt=0;
  timer=setInterval(()=>{
    // Keep each candidate visible for one playback interval.
    const shown=new Set();
    while(queue.length && !shown.has(queue[0].method)) {
      const event=queue.shift(); shown.add(event.method);
      show(event); lastFrameAt=performance.now();
    }
    if(receivedDone && !queue.length && (!lastFrameAt || performance.now()-lastFrameAt>=candidateDelayMs))finish();
  },Math.max(16,candidateDelayMs));
  try {
    const response=await fetch('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(config),signal:activeController.signal});
    if(!response.ok)throw Error((await response.json()).error || 'Experiment failed');
    const reader=response.body.getReader(), decoder=new TextDecoder(); let buffer='';
    while(true) {
      const {value,done}=await reader.read();
      buffer+=decoder.decode(value || new Uint8Array(),{stream:!done});
      const lines=buffer.split('\n'); buffer=lines.pop();
      for(const line of lines) if(line) {
        const event=JSON.parse(line);
        if(event.type==='error')throw Error(event.error);
        if(event.type==='done')receivedDone=true;
        if(event.type==='fit')queue.push(event);
      }
      if(done)break;
    }
    if(!receivedDone)throw Error('The experiment connection closed early.');
  } catch(e) {
    if(e.name==='AbortError' || activeController!==controller)return;
    queue=[]; error(e.message); finish('Error');
  }
}
function fillDatasets(list, selected) {
  $('dataset').replaceChildren();
  const groups={};
  for(const d of list) {
    if(!groups[d.group]) {groups[d.group]=document.createElement('optgroup');groups[d.group].label=d.group;$('dataset').append(groups[d.group]);}
    const option=document.createElement('option');option.value=d.id;option.textContent=`${d.group} · ${d.label}`;groups[d.group].append(option);
  }
  if(selected && [...$('dataset').options].some(option=>option.value===selected)) $('dataset').value=selected;
}
$('run').addEventListener('click',run);
$('dataset').addEventListener('change',loadData);
$('add-dataset').addEventListener('click',()=>$('dataset-file').click());
$('dataset-file').addEventListener('change',async()=>{
  const file=$('dataset-file').files[0];
  $('dataset-file').value='';
  if(!file)return;
  error();
  try {
    const response=await fetch('/api/datasets',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({name:file.name,text:await file.text()})});
    const value=await response.json(); if(!response.ok)throw Error(value.error);
    const listResponse=await fetch('/api/datasets'); if(!listResponse.ok)throw Error('Could not load datasets');
    fillDatasets(await listResponse.json(), value.id);
    await loadData();
  } catch(e) {error(e.message);}
});
async function init() {
  reset();
  try {
    const response=await fetch('/api/datasets'); if(!response.ok)throw Error('Could not load datasets');
    const list=await response.json();
    fillDatasets(list);
    const preferred=list.find(d=>d.group==='Sine' && d.label==='Clean'); if(preferred)$('dataset').value=preferred.id;
    await loadData();
  } catch(e) {error(e.message);}
}
init();
