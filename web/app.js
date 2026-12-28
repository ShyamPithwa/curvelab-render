const methods = [
  {id:'nn', name:'Neural network', color:'#55dfad'},
  {id:'qr', name:'QR-based', color:'#70adff'},
  {id:'chebyshev', name:'Chebyshev-based', color:'#b79bff'},
  {id:'arnoldi', name:'Arnoldi-based', color:'#f4b96e'}
];
const $ = id => document.getElementById(id);
const states = Object.fromEntries(methods.map(m => [m.id, {best:null, current:null}]));
let data = null, grid = [], running = false, controller = null, dataController = null, dataRequest = 0;
const fmt = n => n == null ? '—' : (Math.abs(n) < .001 || Math.abs(n) >= 1000 ? n.toExponential(3) : n.toFixed(5));
const workFmt = n => n >= 1e9 ? `${(n/1e9).toFixed(2)}B` : n >= 1e6 ? `${(n/1e6).toFixed(2)}M` : n >= 1e3 ? `${(n/1e3).toFixed(1)}k` : `${Math.round(n)}`;
const stepLabel = (id, n, event=null) => id === 'nn' ? `Epoch ${n.toLocaleString()}` :
  `Best degree ${n}${event?.max_degree != null ? ` / max ${event.max_degree}` : ''}${event?.cost_flops != null ? ` · ${workFmt(event.cost_flops)} FLOPs` : ''}${event?.skipped_degrees?.length ? ` · ${event.skipped_degrees.length} skipped` : ''}`;

for (const m of methods) {
  const card = document.createElement('article');
  card.className = 'chart-card'; card.style.setProperty('--line', m.color);
  card.innerHTML = `<div class="chart-head"><div class="method-title"><i class="method-dot"></i>${m.name}</div><div class="metric"><small>Best RMSE</small><strong id="metric-${m.id}">—</strong></div></div>
    <svg class="chart" id="chart-${m.id}" viewBox="0 0 560 252" role="img" aria-label="${m.name} approximation graph"></svg>
    <div class="chart-foot"><div class="legend"><span><i class="sample"></i>Data</span><span><i class="line"></i>Fit</span></div><span id="step-${m.id}">Waiting for run</span></div>
    <details id="skips-${m.id}" hidden><summary>Skipped degrees</summary><ul></ul></details>`;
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
    $(`skips-${m.id}`).hidden=true; $(`skips-${m.id}`).querySelector('ul').replaceChildren();
    $(`metric-${m.id}`).textContent='—'; $(`step-${m.id}`).textContent='Waiting for run'; draw(m.id);
  }
  table();
}
function showSkipped(event) {
  const details=$(`skips-${event.method}`), list=details.querySelector('ul');
  const skipped=event.skipped_degrees || [];
  details.hidden=!skipped.length; list.replaceChildren();
  details.querySelector('summary').textContent=`Skipped degrees (${skipped.length})`;
  for(const item of skipped) {
    const li=document.createElement('li'); li.textContent=`Degree ${item.degree} · ${item.reason}`; list.append(li);
  }
}
function table() {
  const best = methods.map(m=>states[m.id].best?.rmse).filter(v=>v!=null);
  const minimum = best.length ? Math.min(...best) : null;
  $('results').replaceChildren();
  for(const m of methods) {
    const b=states[m.id].best, current=states[m.id].current, tr=document.createElement('tr');
    const cells=[m.name,b ? stepLabel(m.id,b.step,b) : (states[m.id].current?.type==='unavailable' ? 'No affordable degree' : '—'),
      b ? fmt(b.rmse) : '—', b ? `${current.time_ms.toFixed(1)} ms` : '—',
      current?.cost_flops != null ? workFmt(current.cost_flops) : '—'];
    cells.forEach((v,i)=>{const td=document.createElement('td');td.textContent=v;if(i===2 && b && b.rmse===minimum)td.className='winner';tr.append(td);});
    $('results').append(tr);
  }
}
function show(event) {
  const s=states[event.method]; if(!s)return;
  s.current=event;
  showSkipped(event);
  if(event.nn_budget_flops != null) $('nn-budget').textContent=`${workFmt(event.nn_budget_flops)} FLOPs`;
  if(!s.best || event.rmse<s.best.rmse) s.best=event;
  $(`metric-${event.method}`).textContent=fmt(s.best.rmse);
  $(`step-${event.method}`).textContent=stepLabel(event.method,event.step,event);
  draw(event.method,event.curve); table();
}
function showBudget(event) {
  $('nn-budget').textContent=`${workFmt(event.nn_budget_flops)} FLOPs`;
}
function showProgress(event) {
  $(`step-${event.method}`).textContent=`Checking degree ${event.step} / max ${event.max_degree}`;
}
function showUnavailable(event) {
  states[event.method].current=event;
  showSkipped(event);
  if(event.nn_budget_flops != null) $('nn-budget').textContent=`${workFmt(event.nn_budget_flops)} FLOPs`;
  $(`step-${event.method}`).textContent=event.message?.includes('numerically solvable') ?
    `No stable fit · max ${event.max_degree}` : `No fit · max ${event.max_degree}`;
  draw(event.method); table();
}
function finish(label='Complete') {
  running=false;
  $('run').classList.remove('running'); $('run').querySelector('span').textContent='Run experiment';
  for(const m of methods) {
    const b=states[m.id].best;
    if(b) { draw(m.id,b.curve); $(`step-${m.id}`).textContent=stepLabel(m.id,b.step,b); }
  }
  setStatus(label,label==='Complete'?'done':'');
  for(const el of document.querySelectorAll('.setup input, .setup select, #add-dataset')) el.disabled=false;
}
function stop() {
  controller?.abort(); finish('Stopped');
}
async function loadData() {
  const id=$('dataset').value;
  const request=++dataRequest;
  dataController?.abort(); dataController=new AbortController();
  const activeController=dataController;
  $('run').disabled=true; data=null; grid=[]; reset(); error(); setStatus('Loading dataset','active');
  try {
    const r=await fetch('/api/data?id='+encodeURIComponent(id),{signal:activeController.signal});
    const value=await readJson(r,'Could not load dataset');
    if(request!==dataRequest || id!==$('dataset').value)return;
    if(!value || !Array.isArray(value.x) || !Array.isArray(value.y) || value.x.length<2 || value.x.length!==value.y.length ||
       !value.x.every(Number.isFinite) || !value.y.every(Number.isFinite) || Math.min(...value.x)===Math.max(...value.x))
      throw Error('Dataset response is invalid. Choose a dataset with finite x and y values.');
    data=value;
    const batchInput=$('batch-size');
    batchInput.max=String(data.x.length);
    if(Number(batchInput.value)>data.x.length) batchInput.value=String(data.x.length);
    const lo=Math.min(...data.x), hi=Math.max(...data.x);
    grid=Array.from({length:241},(_,i)=>lo+(hi-lo)*i/240);
    reset(); setStatus('Ready'); $('run').disabled=false;
  } catch(e) {if(e.name!=='AbortError' && request===dataRequest){error(e.message);setStatus('Dataset unavailable');}}
  finally {if(request===dataRequest && activeController===dataController && !running)$('run').disabled=!data;}
}
async function readJson(response, fallback) {
  let value;
  try { value=await response.json(); }
  catch { throw Error(fallback); }
  if(!response.ok) throw Error(typeof value?.error==='string' ? value.error : fallback);
  return value;
}
function validFit(event) {
  return event && event.type==='fit' && states[event.method] && Number.isSafeInteger(event.step) && event.step>=1 &&
    Number.isFinite(event.rmse) && event.rmse>=0 && Number.isFinite(event.time_ms) && event.time_ms>=0 &&
    Array.isArray(event.curve) && event.curve.length===grid.length && event.curve.every(Number.isFinite);
}
async function run() {
  if(running) {stop();return;}
  const config={dataset:$('dataset').value,epochs:Number($('epochs').value),depth:Number($('depth').value),
    width:Number($('width').value),batch_size:Number($('batch-size').value),
    activation:$('activation').value,optimizer:$('optimizer').value,
    degree_mode:$('degree').value};
  if(!data || [...document.querySelectorAll('.setup input, .setup select')].some(el=>!el.checkValidity())) {error('Choose a dataset and enter valid experiment settings.');return;}
  error(); reset(); $('nn-budget').textContent='Computing…'; running=true; controller=new AbortController();
  const activeController=controller;
  $('run').classList.add('running'); $('run').querySelector('span').textContent='Stop experiment';
  for(const el of document.querySelectorAll('.setup input, .setup select, #add-dataset'))el.disabled=true;
  setStatus('Running','active');
  try {
    const response=await fetch('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(config),signal:activeController.signal});
    if(!response.ok)throw Error((await readJson(response,'Experiment failed')).error || 'Experiment failed');
    if(!response.body)throw Error('The experiment connection did not provide a response stream.');
    const reader=response.body.getReader(), decoder=new TextDecoder(); let buffer='', receivedDone=false;
    while(true) {
      const {value,done}=await reader.read();
      buffer+=decoder.decode(value || new Uint8Array(),{stream:!done});
      const lines=buffer.split('\n'); buffer=lines.pop();
      for(const line of lines) if(line) {
        let event;
        try {event=JSON.parse(line);} catch {throw Error('The experiment returned an invalid update.');}
        if(event.type==='error')throw Error(event.error);
        if(event.type==='done')receivedDone=true;
        if(event.type==='budget') {showBudget(event);continue;}
        if(event.type==='progress') {showProgress(event);continue;}
        if(event.type==='unavailable') {showUnavailable(event);continue;}
        if(event.type==='fit') {
          if(!validFit(event))throw Error('The experiment returned an incomplete or invalid fit.');
          show(event);
          // Let the browser paint each streamed curve before consuming the next event.
          await new Promise(requestAnimationFrame);
        }
      }
      if(done)break;
    }
    if(buffer.trim())throw Error('The experiment connection closed before its final update.');
    if(!receivedDone)throw Error('The experiment connection closed early.');
    if(activeController===controller)finish();
  } catch(e) {
    if(e.name==='AbortError' || activeController!==controller)return;
    error(e.message); finish('Error');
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
    const value=await readJson(response,'Could not add dataset');
    const listResponse=await fetch('/api/datasets');
    fillDatasets(await readJson(listResponse,'Could not load datasets'), value.id);
    await loadData();
  } catch(e) {error(e.message);}
});
async function init() {
  reset();
  try {
    const response=await fetch('/api/datasets');
    const list=await readJson(response,'Could not load datasets');
    if(!Array.isArray(list) || !list.length)throw Error('No datasets are available.');
    fillDatasets(list);
    const preferred=list.find(d=>d.group==='Sine' && d.label==='Clean'); if(preferred)$('dataset').value=preferred.id;
    await loadData();
  } catch(e) {error(e.message);}
}
init();
