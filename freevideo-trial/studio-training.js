/* LoRA training panel: a global-queue job type, driven by /api/training. */
window.addEventListener('DOMContentLoaded',()=>{
 const panel=document.createElement('section');panel.id='trainingStudio';panel.hidden=true;
 panel.innerHTML=`<div class="queue-header"><h1>LoRA training</h1><button id="trainingBack" type="button">Back to work</button></div>
 <p class="queue-note">Train an identity LoRA with AI-Toolkit, inside the Studio queue and thermal governor. The 20-step smoke test is the go/no-go gate for a full run: this GPU has 8 GB VRAM and training is marginal — never start a full run without a clean smoke report.</p>
 <p id="trainingStatus" role="status"></p>
 <div class="panel" style="max-width:720px">
  <label for="trainingDataset">Dataset</label><select id="trainingDataset"></select>
  <p id="trainingDatasetInfo" class="hint"></p>
  <div class="row"><div><label for="trainingTrigger">Trigger word</label><input id="trainingTrigger" value="nyxieprime"></div>
  <div><label for="trainingRank">Rank</label><input id="trainingRank" type="number" min="4" max="128" value="32"></div>
  <div><label for="trainingSteps">Steps</label><input id="trainingSteps" type="number" min="20" max="10000" value="1500"></div></div>
  <label for="trainingResume">Continue from</label><select id="trainingResume"><option value="">Fresh run</option></select>
  <p class="hint">Training with breaks: continuing a previous job resumes in its folder (weights, step and optimizer carry over, and Steps is the TOTAL target). A catalog LoRA warm-starts from its weights only, with steps counting from zero.</p>
  <div class="actions"><button id="trainingInstall" type="button" hidden>Install AI-Toolkit</button>
  <button id="trainingSmoke" type="button">Smoke test · 20 steps</button>
  <button id="trainingStart" class="primary" type="button">Start training</button></div>
  <p id="trainingGate" class="hint"></p>
 </div>
 <div id="trainingJobs" style="margin-top:20px"></div>`;
 document.querySelector('main').append(panel);
 const nav=document.createElement('button');nav.id='treeTraining';nav.textContent='LoRA training';
 document.querySelector('.tree-footer')?.prepend(nav);
 const $=id=>panel.querySelector('#'+id);let data=null,timer=null;
 async function call(path,body){
  const init=body?{method:'POST',headers:{'Content-Type':'application/json','X-Studio-Token':typeof token!=='undefined'?token:''},body:JSON.stringify(body)}:{};
  const r=await (typeof workspaceFetch!=='undefined'?workspaceFetch(path,init):fetch(path,init));
  const value=await r.json();if(!r.ok)throw Error(value.error||'Training request failed');return value;}
 function params(smoke){const p={dataset:$('trainingDataset').value,trigger:$('trainingTrigger').value,rank:+$('trainingRank').value,steps:+$('trainingSteps').value,smoke};if(!smoke&&$('trainingResume').value)p.resume_from=$('trainingResume').value;return p;}
 async function load(){
  data=await call('/api/training');const t=data.training;
  const sel=$('trainingDataset');const current=sel.value;
  sel.replaceChildren();for(const d of t.datasets){const o=document.createElement('option');o.value=d.name;o.textContent=`${d.name} · ${d.images} images · ${d.captioned} captioned`;sel.append(o);}
  if(current&&t.datasets.some(d=>d.name===current))sel.value=current;
  const d=t.datasets.find(x=>x.name===sel.value);
  $('trainingDatasetInfo').textContent=d?(d.ok?`${d.images} keeper images, every one captioned.`:`Not ready: ${d.images} images, ${d.missing_captions.length} missing captions.`):'No datasets found under lora-training/datasets.';
  const rsel=$('trainingResume');const rcur=rsel.value;rsel.replaceChildren();
  const fresh=document.createElement('option');fresh.value='';fresh.textContent='Fresh run';rsel.append(fresh);
  for(const c of t.catalog||[]){const o=document.createElement('option');o.value=c.id;o.textContent='Catalog LoRA · '+c.id+' (warm start)';rsel.append(o);}
  for(const j of (data.queue.jobs||[]).filter(j=>j.engine==='training'&&j.training&&j.training.checkpoints&&j.training.checkpoints.length)){
   const last=j.training.checkpoints[j.training.checkpoints.length-1];
   const o=document.createElement('option');o.value=j.id;o.textContent='Continue job '+j.id.slice(0,8)+' · at step '+(last.step!=null?last.step:'?');rsel.append(o);}
  if(rcur&&[...rsel.options].some(o=>o.value===rcur))rsel.value=rcur;
  $('trainingInstall').hidden=t.toolkit.installed;
  $('trainingGate').textContent=(t.toolkit.installed?'AI-Toolkit installed (pinned commit '+t.toolkit.commit.slice(0,8)+'). ':'AI-Toolkit is not installed yet. ')+t.gate;
  renderJobs();}
 function eta(job){
  const tr=job.training;if(!tr||!tr.step||!job.elapsed)return '';
  const per=job.elapsed/tr.step,left=Math.round(per*(tr.total-tr.step));
  return ` · ETA ${Math.floor(left/60)}m ${left%60}s · ${per.toFixed(1)} s/step`;}
 function renderJobs(){
  const box=$('trainingJobs');box.replaceChildren();if(!data)return;
  const thermal=data.queue.thermal,jobs=data.queue.jobs.filter(j=>j.engine==='training').slice().reverse();
  const head=document.createElement('p');head.className='hint';
  head.textContent='GPU '+(thermal.temp_c!=null?thermal.temp_c.toFixed(0)+' °C':'temp unknown')+(thermal.cooling?' · cooling to '+thermal.resume_c+' °C':'');
  box.append(head);
  for(const job of jobs){
   const card=document.createElement('div');card.className='panel';card.style='margin:10px 0;max-width:720px';
   const title=document.createElement('h2');title.textContent=job.name+' · '+job.status;card.append(title);
   if(job.progress!=null&&['running','cancelling'].includes(job.status)){const p=document.createElement('progress');p.max=100;p.value=job.progress;card.append(p);}
   const meta=document.createElement('p');meta.className='hint';
   meta.textContent=(job.phase||'')+(job.training?` · step ${job.training.step}/${job.training.total}`:'')+eta(job)+(job.training_report?` · smoke: ${job.training_report.sec_per_step} s/step, peak ${job.training_report.peak_temp_c} °C, full run ≈ ${Math.round(job.training_report.projected_full_seconds/60)} min`:'');
   card.append(meta);
   for(const ck of job.training?.checkpoints||[]){
    const row=document.createElement('div');row.className='actions';
    const label=document.createElement('span');label.textContent=ck.name+(ck.step!=null?` · step ${ck.step}`:'');
    row.append(label);
    for(const s of ck.samples||[]){const img=document.createElement('img');img.src='/training-sample/'+job.id+'/'+s.rel.split('\\').join('/');img.alt=s.name;img.style='width:72px;height:104px;object-fit:cover;border-radius:6px';row.append(img);}
    const b=document.createElement('button');b.textContent='Promote to LoRA catalog';b.onclick=async()=>{try{const name=prompt('Catalog name',ck.name.replace(/\.safetensors$/,''));if(!name)return;await call('/api/training/promote',{checkpoint:ck.path,name});$('trainingStatus').textContent='Promoted '+name+' to the LoRA catalog.';await load();}catch(e){$('trainingStatus').textContent=e.message;}};
    row.append(b);card.append(row);}
   box.append(card);}}
 async function start(smoke){
  try{await call('/api/training/start',params(smoke));$('trainingStatus').textContent=smoke?'Smoke test queued.':'Training queued.';await load();}
  catch(e){$('trainingStatus').textContent=e.message;}}
 $('trainingSmoke').onclick=()=>start(true);
 $('trainingStart').onclick=()=>{if(confirm('Start a full training run? Only do this after a clean smoke test.'))start(false);};
 $('trainingInstall').onclick=async()=>{try{$('trainingStatus').textContent='Installing AI-Toolkit…';await call('/api/training/install',{});await load();}catch(e){$('trainingStatus').textContent=e.message;}};
 $('trainingDataset').onchange=()=>load().catch(()=>{});
 nav.onclick=()=>{panel.hidden=false;document.body.classList.add('queue-mode');load().catch(e=>{$('trainingStatus').textContent=e.message;});timer=setInterval(()=>{if(!panel.hidden)load().catch(()=>{});},5000);};
 $('trainingBack').onclick=()=>{panel.hidden=true;document.body.classList.remove('queue-mode');if(timer)clearInterval(timer);};
});
if(typeof module!=='undefined')module.exports={};
