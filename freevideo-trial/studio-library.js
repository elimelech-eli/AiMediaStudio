/* Studio Library panel: the SQLite index, rendered (PR #23).
   Reads GET /api/library; every action goes through the PR #22 index
   endpoints. Degrades to a disabled notice when STUDIO_LIBRARY=off.
   Character / Media / Audit filters are multiselect droplists (shell
   reskin): a single picked value rides the existing server query param,
   several picked values filter the returned page client-side by union —
   the same pattern the keeper filter already used. No API change. */
function multiLabel(values,allLabel){
 if(!values.length)return allLabel;
 if(values.length<=2)return values.join(', ');
 return values.slice(0,2).join(', ')+' +'+(values.length-2);}
function applyMulti(assets,selected,getValue){
 if(!selected||selected.length<=1)return assets;
 return assets.filter(a=>selected.includes(getValue(a)));}
function auditFilter(assets,selected,flagsOf){
 if(!selected||selected.length!==1)return assets;
 return selected[0]==='flagged'?assets.filter(a=>flagsOf(a).length):assets.filter(a=>!flagsOf(a).length);}
if(typeof module!=='undefined')module.exports={multiLabel,applyMulti,auditFilter};
if(typeof window!=='undefined')window.addEventListener('DOMContentLoaded',()=>{
 const panel=document.createElement('section');panel.id='libraryStudio';panel.hidden=true;
 panel.innerHTML=`<div class="queue-header"><h1>Library</h1><button id="libraryBack" type="button">Back to work</button></div>
 <p class="queue-note">Every indexed asset in the Studio Library — the gallery is the index, rendered. Edits, curation and deletes go through the index; purge is the only permanent step and always asks first.</p>
 <p id="libraryStatus" role="status"></p>
 <div class="panel" style="margin-bottom:16px">
  <div class="row">
   <div><label for="librarySearch">Search prompts & captions</label><input id="librarySearch" type="search" placeholder="Full-text search"></div>
   <div><label>Character</label><div class="lib-multi" id="libraryCharacter"></div></div>
   <div><label>Media</label><div class="lib-multi" id="libraryKind"></div></div>
  </div>
  <div class="row">
   <div><label for="libraryKeeper">Keeper status</label><select id="libraryKeeper"><option value="">Any</option><option value="keeper">Keeper</option><option value="reject">Reject</option><option value="__unset">Unset</option></select></div>
   <div><label for="libraryDataset">Dataset</label><select id="libraryDataset"><option value="">Any dataset</option></select></div>
   <div><label>Audit</label><div class="lib-multi" id="libraryAudit"></div></div>
   <div><label for="libraryState">State</label><select id="libraryState"><option value="active">Active</option><option value="trashed">Trashed</option><option value="">Any state</option></select></div>
  </div>
  <div class="actions"><button id="libraryApply" class="primary" type="button">Search the index</button>
  <span id="libraryCount" class="hint"></span></div>
 </div>
 <div class="panel" style="margin-bottom:16px">
  <h2>Import & ingest</h2>
  <div class="row">
   <div><label for="libraryFolder">Folder on this PC (optional)</label><input id="libraryFolder" placeholder="D:\\AiStudioMedia\\incoming"></div>
   <div><label for="libraryMode">Import mode</label><select id="libraryMode"><option value="index">Index in place</option><option value="consolidate">Consolidate into library</option></select></div>
   <div><label for="libraryImportCharacter">Character for import</label><input id="libraryImportCharacter" placeholder="Nyxie"></div>
  </div>
  <div class="actions"><button id="libraryRescan" type="button">Rescan / import folder</button></div>
  <div class="row">
   <div><label for="libraryFile">Ingest a file</label><input id="libraryFile" type="file"></div>
   <div><label for="libraryIngestCharacter">Character</label><input id="libraryIngestCharacter" placeholder="Nyxie"></div>
   <div><label for="libraryIngestDataset">Dataset tag</label><input id="libraryIngestDataset" placeholder="optional"></div>
  </div>
  <div class="actions"><button id="libraryIngest" type="button">Ingest file</button></div>
 </div>
 <div id="libraryGrid" style="display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:12px"></div>
 <div class="actions"><button id="libraryPrev" type="button">Previous</button><span id="libraryPage" class="hint"></span><button id="libraryNext" type="button">Next</button></div>
 <div id="libraryDetail" style="margin-top:20px"></div>`;
 document.querySelector('main').append(panel);
 const nav=document.createElement('button');nav.id='treeLibrary';nav.textContent='Library';
 document.querySelector('.tree-footer')?.prepend(nav);
 const $=id=>panel.querySelector('#'+id);
 const PAGE=60;let offset=0,total=0,selected=null,disabled=false,facetsDone=false;
 async function call(path,body){
  const init=body?{method:'POST',headers:{'Content-Type':'application/json','X-Studio-Token':typeof token!=='undefined'?token:''},body:JSON.stringify(body)}:{};
  const r=await (typeof workspaceFetch!=='undefined'?workspaceFetch(path,init):fetch(path,init));
  const value=await r.json();if(!r.ok)throw Error(value.error||'Library request failed');return value;}
 function flagsOf(asset){
  const a=asset.audit_flags;if(!a)return[];
  if(Array.isArray(a))return a.map(String);
  if(Array.isArray(a.flags))return a.flags.map(String);
  if(typeof a==='object')return Object.keys(a).filter(k=>a[k]&&k!=='summary'&&k!=='error');
  return[String(a)];}
 function fileUrl(asset){return asset.rel_path?'/library-file/'+asset.rel_path.split('/').map(encodeURIComponent).join('/'):null;}
 function setDisabled(on){
  disabled=on;
  panel.querySelectorAll('button,input,select').forEach(el=>{if(el.id!=='libraryBack')el.disabled=on;});}
 async function load(){
  const q=new URLSearchParams({limit:PAGE,offset});
  const search=$('librarySearch').value.trim();if(search)q.set('q',search);
  const characters=multiValues('libraryCharacter'),kinds=multiValues('libraryKind'),audits=multiValues('libraryAudit');
  if(characters.length===1)q.set('character',characters[0]);
  if(kinds.length===1)q.set('kind',kinds[0]);
  const dataset=$('libraryDataset').value;if(dataset)q.set('dataset',dataset);
  const state=$('libraryState').value;if(state)q.set('state',state);
  const data=await call('/api/library?'+q);
  if(data.library&&data.library.enabled===false){
   $('libraryStatus').textContent='Studio Library is disabled (STUDIO_LIBRARY=off). The panel is inactive — no index is being kept.';
   setDisabled(true);$('libraryGrid').replaceChildren();$('libraryCount').textContent='';return;}
  setDisabled(false);
  let assets=data.assets||[];total=data.total||0;
  assets=applyMulti(assets,characters,a=>a.character);
  assets=applyMulti(assets,kinds,a=>a.kind);
  const keeper=$('libraryKeeper').value;
  if(keeper==='__unset')assets=assets.filter(a=>!a.keeper_status);
  else if(keeper)assets=assets.filter(a=>a.keeper_status===keeper);
  assets=auditFilter(assets,audits,flagsOf);
  if(!facetsDone){facetsDone=true;
   try{const st=await (typeof workspaceFetch!=='undefined'?workspaceFetch('/api/state'):fetch('/api/state')).then(r=>r.json());
    const lib=st.library||{};
    if($('libraryCharacter')._multiSetOptions)$('libraryCharacter')._multiSetOptions(lib.characters||[]);
    for(const name of lib.datasets||[]){const o=document.createElement('option');o.value=name;o.textContent=name;$('libraryDataset').append(o);}
   }catch(e){/* facets are a nicety; filters still work without them */}}
  $('libraryCount').textContent=total+' indexed asset'+(total===1?'':'s')+(assets.length!==total||offset?' · showing '+(offset+1)+'–'+(offset+assets.length):'');
  $('libraryPage').textContent='Page '+(Math.floor(offset/PAGE)+1);
  $('libraryPrev').disabled=offset===0;$('libraryNext').disabled=offset+PAGE>=total;
  renderGrid(assets);}
 function renderGrid(assets){
  const grid=$('libraryGrid');grid.replaceChildren();
  if(!assets.length){const p=document.createElement('p');p.className='hint';p.textContent='No assets match. Rescan the library or loosen the filters.';grid.append(p);return;}
  for(const asset of assets){
   const card=document.createElement('div');card.className='panel';card.style='padding:10px;cursor:pointer';
   const url=fileUrl(asset);
   if(asset.kind==='image'&&url){const img=document.createElement('img');img.src=url;img.alt=asset.caption||asset.prompt||'Library image';img.loading='lazy';img.style='width:100%;height:150px;object-fit:cover;border-radius:8px';card.append(img);}
   else if(asset.kind==='video'&&url){const v=document.createElement('video');v.src=url;v.preload='metadata';v.muted=true;v.style='width:100%;height:150px;object-fit:cover;border-radius:8px';card.append(v);}
   else{const ph=document.createElement('div');ph.className='empty';ph.style='min-height:150px';ph.textContent=asset.kind==='audio'?'Audio':'File';card.append(ph);}
   const name=document.createElement('p');name.style='font-size:12px;overflow-wrap:anywhere';name.textContent=(asset.rel_path||asset.path||('asset '+asset.id)).split('/').pop();card.append(name);
   const meta=document.createElement('p');meta.className='hint';
   const flags=flagsOf(asset);
   meta.textContent=[asset.character||'—',asset.kind,asset.keeper_status||'unset',asset.dataset||'',flags.length?('⚑ '+flags.join(', ')):'',asset.state!=='active'?asset.state:''].filter(Boolean).join(' · ');
   card.append(meta);
   card.onclick=()=>renderDetail(asset);
   grid.append(card);}}
 function renderDetail(asset){
  selected=asset;const box=$('libraryDetail');box.replaceChildren();
  const wrap=document.createElement('div');wrap.className='panel';
  const h=document.createElement('h2');h.textContent=(asset.rel_path||asset.path||('Asset '+asset.id));wrap.append(h);
  const url=fileUrl(asset);
  if(url&&asset.kind==='image'){const img=document.createElement('img');img.src=url;img.style='max-width:100%;max-height:480px;border-radius:10px';wrap.append(img);}
  if(url&&asset.kind==='video'){const v=document.createElement('video');v.src=url;v.controls=true;v.style='width:100%;max-height:480px;border-radius:10px';wrap.append(v);}
  if(url&&asset.kind==='audio'){const a=document.createElement('audio');a.src=url;a.controls=true;a.style='width:100%';wrap.append(a);}
  const meta=document.createElement('p');meta.className='hint';
  meta.textContent=['sha256 '+String(asset.sha256||'').slice(0,16)+'…',asset.size_bytes?Math.round(asset.size_bytes/1024)+' KiB':'',asset.width?asset.width+'×'+asset.height:'',asset.duration_seconds?asset.duration_seconds.toFixed(1)+' s':'',flagsOf(asset).length?'audit: '+flagsOf(asset).join(', '):''].filter(Boolean).join(' · ');
  wrap.append(meta);
  const fields=document.createElement('div');fields.className='row';
  fields.innerHTML=`<div><label>Character</label><input id="libEditCharacter"></div>
  <div><label>Keeper status</label><select id="libEditKeeper"><option value="">Unset</option><option value="keeper">Keeper</option><option value="reject">Reject</option></select></div>
  <div><label>Dataset</label><input id="libEditDataset"></div>`;
  wrap.append(fields);
  const cap=document.createElement('div');cap.innerHTML=`<label>Caption</label><input id="libEditCaption"><label>Prompt</label><input id="libEditPrompt">`;wrap.append(cap);
  const status=document.createElement('p');status.id='libDetailStatus';status.setAttribute('role','status');wrap.append(status);
  const actions=document.createElement('div');actions.className='actions';
  const save=document.createElement('button');save.className='primary';save.textContent='Save changes';
  save.onclick=async()=>{try{const updated=await call('/api/library/update',{id:asset.id,character:wrap.querySelector('#libEditCharacter').value||null,caption:wrap.querySelector('#libEditCaption').value||null,prompt:wrap.querySelector('#libEditPrompt').value||null,keeper_status:wrap.querySelector('#libEditKeeper').value||null,dataset:wrap.querySelector('#libEditDataset').value||null});status.textContent='Saved.';renderDetail(updated.asset);load().catch(()=>{});}catch(e){status.textContent=e.message;}};
  const move=document.createElement('button');move.textContent='Move / rename';
  move.onclick=async()=>{try{const character=prompt('Move to character (blank keeps current)',asset.character||'');if(character===null)return;const name=prompt('New file name (blank keeps current)','');if(name===null)return;const updated=await call('/api/library/move',{id:asset.id,character:character||null,name:name||null});status.textContent='Moved.';renderDetail(updated.asset);load().catch(()=>{});}catch(e){status.textContent=e.message;}};
  actions.append(save,move);
  if(asset.state==='trashed'){
   const restore=document.createElement('button');restore.textContent='Restore from trash';
   restore.onclick=async()=>{try{const updated=await call('/api/library/restore',{id:asset.id});renderDetail(updated.asset);load().catch(()=>{});}catch(e){status.textContent=e.message;}};
   const purge=document.createElement('button');purge.textContent='Purge permanently';
   purge.onclick=async()=>{if(!confirm('Purge this asset PERMANENTLY? The file is deleted and the index entry removed. This cannot be undone.'))return;try{await call('/api/library/purge',{id:asset.id});box.replaceChildren();load().catch(()=>{});}catch(e){status.textContent=e.message;}};
   actions.append(restore,purge);
  }else{
   const trash=document.createElement('button');trash.textContent='Move to trash';
   trash.onclick=async()=>{try{const updated=await call('/api/library/trash',{id:asset.id});renderDetail(updated.asset);load().catch(()=>{});}catch(e){status.textContent=e.message;}};
   actions.append(trash);}
  wrap.append(actions);box.append(wrap);
  wrap.querySelector('#libEditCharacter').value=asset.character||'';
  wrap.querySelector('#libEditKeeper').value=asset.keeper_status||'';
  wrap.querySelector('#libEditDataset').value=asset.dataset||'';
  wrap.querySelector('#libEditCaption').value=asset.caption||'';
  wrap.querySelector('#libEditPrompt').value=asset.prompt||'';
  box.scrollIntoView({behavior:'smooth',block:'start'});}
 $('libraryApply').onclick=()=>{offset=0;load().catch(e=>{$('libraryStatus').textContent=e.message;});};
 $('libraryPrev').onclick=()=>{offset=Math.max(0,offset-PAGE);load().catch(()=>{});};
 $('libraryNext').onclick=()=>{offset+=PAGE;load().catch(()=>{});};
 $('libraryRescan').onclick=async()=>{
  try{const folder=$('libraryFolder').value.trim();
   const result=await call('/api/library/rescan',{folder:folder||null,mode:$('libraryMode').value,character:$('libraryImportCharacter').value.trim()||null});
   const r=result.rescan||{};$('libraryStatus').textContent='Rescan done: '+(r.seen??0)+' files seen, '+(r.adopted??0)+' adopted, '+(r.relinked??0)+' re-linked, '+(r.vanished??0)+' vanished'+((r.errors??0)?', '+r.errors+' errors':'')+'.';
   offset=0;load().catch(()=>{});
  }catch(e){$('libraryStatus').textContent=e.message;}};
 $('libraryIngest').onclick=async()=>{
  const file=$('libraryFile').files[0];
  if(!file){$('libraryStatus').textContent='Choose a file to ingest first.';return;}
  try{const suffix='.'+(file.name.split('.').pop()||'').toLowerCase();
   const headers={'X-Studio-Token':typeof token!=='undefined'?token:'','X-File-Extension':suffix,'X-Library-Name':encodeURIComponent(file.name)};
   const character=$('libraryIngestCharacter').value.trim();if(character)headers['X-Library-Character']=encodeURIComponent(character);
   const dataset=$('libraryIngestDataset').value.trim();if(dataset)headers['X-Library-Dataset']=encodeURIComponent(dataset);
   const init={method:'POST',headers,body:file};
   const r=await (typeof workspaceFetch!=='undefined'?workspaceFetch('/api/library/ingest',init):fetch('/api/library/ingest',init));
   const value=await r.json();if(!r.ok)throw Error(value.error||'Ingest failed');
   $('libraryStatus').textContent=value.duplicate?('Already in the library (asset '+value.asset_id+') — no duplicate written.'):('Ingested as asset '+value.asset_id+': '+value.path);
   offset=0;load().catch(()=>{});
  }catch(e){$('libraryStatus').textContent=e.message;}};
 nav.onclick=()=>{panel.hidden=false;document.body.classList.add('queue-mode');load().catch(e=>{$('libraryStatus').textContent=e.message;});};
 $('libraryBack').onclick=()=>{panel.hidden=true;document.body.classList.remove('queue-mode');};
 /* Multiselect droplists for Character / Media / Audit. */
 function closeMultis(except){
  panel.querySelectorAll('.lib-multi-panel').forEach(p=>{if(!except||!except.contains(p))p.hidden=true;});}
 function buildMulti(id,options,allLabel){
  const root=$(id);if(!root)return;
  const btn=document.createElement('button');btn.type='button';btn.className='lib-multi-btn';btn.setAttribute('aria-haspopup','listbox');
  const box=document.createElement('div');box.className='lib-multi-panel';box.hidden=true;box.setAttribute('role','listbox');
  root.append(btn,box);
  const state={options:[...options]};
  const values=()=>[...box.querySelectorAll('input[type=checkbox]:checked')].map(c=>c.value);
  const paintLabel=()=>{btn.textContent=multiLabel(values(),allLabel);};
  function paintPanel(){
   const keep=values();box.replaceChildren();
   const tools=document.createElement('div');tools.className='lib-multi-tools';
   const all=document.createElement('button');all.type='button';all.textContent='Select all';
   all.onclick=()=>{box.querySelectorAll('input[type=checkbox]').forEach(c=>{c.checked=true;});paintLabel();};
   const clear=document.createElement('button');clear.type='button';clear.textContent='Clear';
   clear.onclick=()=>{box.querySelectorAll('input[type=checkbox]').forEach(c=>{c.checked=false;});paintLabel();};
   tools.append(all,clear);box.append(tools);
   for(const value of state.options){
    const label=document.createElement('label');label.className='lib-multi-option';
    const check=document.createElement('input');check.type='checkbox';check.value=value;check.checked=keep.includes(value);
    check.onchange=paintLabel;
    label.append(check,document.createTextNode(value));box.append(label);}}
  btn.onclick=e=>{e.stopPropagation();const opening=box.hidden;closeMultis(root);box.hidden=!opening;};
  box.onclick=e=>e.stopPropagation();
  root._multiValues=values;
  root._multiSetOptions=names=>{state.options=[...names];paintPanel();paintLabel();};
  paintPanel();paintLabel();}
 function multiValues(id){const root=$(id);return root&&root._multiValues?root._multiValues():[];}
 buildMulti('libraryCharacter',[],'All characters');
 buildMulti('libraryKind',['image','video','audio','other'],'All media');
 buildMulti('libraryAudit',['flagged','clean'],'Any audit');
 document.addEventListener('click',()=>closeMultis());
 document.addEventListener('keydown',e=>{if(e.key==='Escape')closeMultis();});
});
