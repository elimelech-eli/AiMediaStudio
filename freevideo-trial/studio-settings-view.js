/* Optional image-pack components (model manager): pure row shaping for tests. */
function formatBytes(bytes){if(!Number.isFinite(bytes))return '—';const units=['B','KiB','MiB','GiB'];let value=Math.max(0,bytes),unit=0;while(value>=1024&&unit<units.length-1){value/=1024;unit++;}return value.toFixed(unit?2:0)+' '+units[unit];}
function formatEta(seconds){if(!Number.isFinite(seconds)||seconds<0)return '—';if(seconds<60)return Math.ceil(seconds)+'s';const minutes=Math.floor(seconds/60);if(minutes<60)return minutes+'m '+Math.ceil(seconds%60)+'s';return Math.floor(minutes/60)+'h '+(minutes%60)+'m';}
/* Speed from consecutive samples (EMA), so resume/partial offsets don't skew it. */
const downloadSamples={};
function downloadProgress(data,row,now=Date.now()){
 const download=data?.download;
 if(!download||download.id!=='image-optional:'+row.id)return null;
 const total=download.total||row.bytes||0,done=Math.min(download.done||0,total||download.done||0);
 const percent=total?Math.min(100,done/total*100):0;
 let speed=null,eta=null;
 if(download.state==='downloading'){
  const prev=downloadSamples[row.id];
  if(prev&&now>prev.at&&done>=prev.done){const instant=(done-prev.done)/((now-prev.at)/1000);speed=prev.speed==null?instant:prev.speed*0.7+instant*0.3;}
  downloadSamples[row.id]={done,at:now,speed};
  if(speed>0&&total>done)eta=(total-done)/speed;
 }else delete downloadSamples[row.id];
 return {state:download.state,done,total,percent,speed,eta,error:download.error||null,
  text:download.state==='downloading'?formatBytes(done)+' / '+formatBytes(total)+' · '+percent.toFixed(1)+'%'+(speed?' · '+formatBytes(speed)+'/s':'')+(eta!=null?' · ETA '+formatEta(eta):'')
   :download.state==='complete'?'Download complete · SHA256 verified'
   :download.state==='failed'?'Download failed'+(download.error?': '+download.error:'')
   :download.state==='cancelled'?'Download cancelled · resume available'
   :download.state};
}
function optionalModelRows(data,now=Date.now()){
 return (data?.image_optional||[]).map(row=>{
  const progressInfo=downloadProgress(data,row,now);
  const active=progressInfo?.state==='downloading';
  return {...row,active,progressInfo,progress:active?Math.round(progressInfo.percent):null,
   statusText:row.verified?'Installed · SHA256 verified':row.installed?'Installed · verified on load':active?'Downloading…':progressInfo?.state==='failed'?progressInfo.text:progressInfo?.state==='cancelled'?progressInfo.text:row.status==='partial'?'Partial download · resume available':row.status==='size-mismatch'?'File present but wrong size · re-download':'Not installed',
   canDownload:!row.installed&&!active&&!!row.sha256};
 });
}
/* Model downloads must never fail silently (fix list #9). The old click
   path gated dispatch on native confirm() — which embedded webviews can
   suppress, killing the click before it dispatched — and routed every
   failure to a transient page-text element, so a dead click left zero
   trace in the Activity log while the API routes worked fine. The flow
   below confirms in-page and reports EVERY outcome (declined, started,
   plan/confirm/request failure, terminal download state) to
   /api/logs/client via StudioDiagnostics. */
function reportModelDownload(message,details){
 try{window.StudioDiagnostics?.report(message,details||'');}catch{}
}
function studioConfirmDownload(message){
 return new Promise((resolve,reject)=>{
  let dialog=document.getElementById('studioDownloadConfirm');
  if(!dialog){
   dialog=document.createElement('dialog');dialog.id='studioDownloadConfirm';
   const text=document.createElement('p');text.id='studioDownloadConfirmText';
   const actions=document.createElement('div');actions.className='actions';
   const yes=document.createElement('button');yes.type='button';yes.id='studioDownloadConfirmYes';yes.className='primary';yes.textContent='Download';
   const no=document.createElement('button');no.type='button';no.id='studioDownloadConfirmNo';no.textContent='Cancel';
   actions.append(yes,no);dialog.append(text,actions);document.body.append(dialog);
  }
  if(typeof dialog.showModal!=='function'){reject(Error('In-page confirmation is unavailable in this window.'));return;}
  document.getElementById('studioDownloadConfirmText').textContent=message;
  const yes=document.getElementById('studioDownloadConfirmYes'),no=document.getElementById('studioDownloadConfirmNo');
  const done=value=>{yes.onclick=no.onclick=null;dialog.onclose=null;resolve(value);};
  yes.onclick=()=>{dialog.close();done(true);};
  no.onclick=()=>{dialog.close();done(false);};
  dialog.onclose=()=>done(false);
  dialog.showModal();
 });
}
async function runModelDownloadFlow(plan,deps){
 const report=(m,d)=>{try{deps.report&&deps.report(m,d||'');}catch{}};
 let approved=false;
 try{approved=await deps.confirmDownload(plan);}
 catch(error){report('Model download confirmation failed: '+plan.name,error?.stack||String(error));return {started:false,reason:'confirm-failed',error};}
 if(!approved){report('Model download declined: '+plan.name,formatBytes(plan.bytes||0)+' · '+(plan.license||''));return {started:false,reason:'declined'};}
 try{
  await deps.startDownload();
  report('Model download started: '+plan.name,formatBytes(plan.bytes||0)+' · '+(plan.license||''));
  return {started:true};
 }catch(error){
  report('Model download failed to start: '+plan.name,error?.stack||String(error));
  return {started:false,reason:'request-failed',error};
 }
}
/* Terminal-state transitions of the shared download slot, reported once
   per download attempt (keyed by id + start time) so completions and
   failures land in the Activity log even if nobody is watching the
   Settings pane when they happen. */
const downloadLogSeen={};
function downloadTransitionEvents(download){
 if(!download||!download.id)return [];
 const key=download.id+'@'+(download.started||''),prev=downloadLogSeen[key];
 downloadLogSeen[key]=download.state;
 if(prev===download.state)return [];
 if(download.state==='complete')return [{message:'Model download complete: '+download.id,details:''}];
 if(download.state==='failed')return [{message:'Model download failed: '+download.id,details:String(download.error||'')}];
 if(download.state==='cancelled')return [{message:'Model download cancelled: '+download.id,details:''}];
 return [];
}
function imageTeState(data){const te=data?.image_te||{};return {mode:te.mode||'stock',persisted:te.persisted||'stock',envOverride:te.env_override||null};}
function imageDitState(data){const d=data?.image_dit||{};return {mode:d.mode||'turbo',persisted:d.persisted||'turbo',envOverride:d.env_override||null};}
function thermalText(thermal){
 const t=thermal||{};
 if(!t.sensor_available)return 'GPU temperature sensor unavailable (nvidia-smi not found); thermal protection cannot run.';
 const temp=t.temp_c==null?'—':Math.round(t.temp_c)+'°C';
 const power=t.power_w==null?'':' · '+Math.round(t.power_w)+' W';
 if(t.cooling)return 'GPU '+temp+power+' · cooling to '+t.resume_c+'°C before resuming';
 if(!t.enabled)return 'GPU '+temp+power+' · thermal protection off';
 return 'GPU '+temp+power+' · pauses at '+t.pause_c+'°C, resumes at '+t.resume_c+'°C'+(t.warning?' · hot':'');
}
/* A separate, searchable Settings workspace; work DOM and drafts stay mounted. */
let settingsModelData=null,settingsGroupSignature='';
function trashText(items,settings){
 const rows=Array.isArray(items)?items:[];
 const days=settings&&Number.isFinite(settings.retention_days)?settings.retention_days:30;
 if(!rows.length)return 'Trash is empty. Deleted jobs land here first, so a misclick is recoverable.'+(days?' Items are permanently purged after '+days+' days.':'');
 const total=rows.reduce((sum,row)=>sum+(Number.isFinite(row.size)?row.size:0),0);
 return rows.length+' item'+(rows.length===1?'':'s')+' in trash · '+formatBytes(total)+(days?' · auto-purge after '+days+' days':' · auto-purge off');
}
function renderGroupedModels(data){
 settingsModelData=data;if(!data||!document.getElementById('settingsModelsReady'))return;
 const signature=JSON.stringify([data.catalog,data.image_optional,data.image_te,data.image_dit,data.download?.state,data.download?.id]);
 if(signature!==settingsGroupSignature){settingsGroupSignature=signature;
  for(const [engine,title,pane] of [['video','Video generation','video'],['image','Image generation','image'],['voice-design','Voice design','audio'],['voice-read','Speech / narration','audio'],['sound-effects','Action sounds & backgrounds','audio'],['writing','Conversation model','chat'],['vision','Image / video understanding','chat']]){
   const root=document.getElementById('settingsEngine-'+engine);root.replaceChildren();const heading=document.createElement('h3');heading.textContent=title;
   const label=document.createElement('label');label.textContent='Model';const field=document.createElement('select');field.id='settingsModel-'+engine;label.htmlFor=field.id;const models=data.catalog.filter(model=>model.engine===engine);
   for(const model of models){const option=document.createElement('option');option.value=model.id;option.textContent=(model.installed?'':'Download · ')+model.name;field.append(option);}field.value=data.selected[engine]||models[0]?.id||'';
   const info=document.createElement('p');info.className='hint';const actions=document.createElement('div');actions.className='actions';const use=document.createElement('button');use.type='button';use.className='primary';const remove=document.createElement('button');remove.type='button';remove.textContent='Remove downloaded model';const upload=document.createElement('input');upload.type='file';upload.accept='.gguf';upload.setAttribute('aria-label','Import exact model GGUF');const importLabel=document.createElement('label');importLabel.textContent='Or import the exact model GGUF';importLabel.append(upload);
   const current=()=>models.find(model=>model.id===field.value);
   function paint(){const model=current();info.textContent=model?(model.installed?'Installed locally':'Available to download')+' · '+model.license:'';use.textContent=model?.selected?'Selected':model?.installed?'Use model':'Download model';use.disabled=!model||model.selected;remove.hidden=!model?.installed||model.selected||model.managed||['hermes-q4','voice-base-06','voice-design-17'].includes(model.id);importLabel.hidden=!model||model.installed||model.engine!=='writing';}
   field.onchange=paint;
   const run=async action=>{use.disabled=true;try{await action();await refresh();}catch(error){$('settingsFeedback').textContent=error.message;}finally{paint();}};
   use.onclick=()=>run(async()=>{const model=current();if(model.installed){await request('/api/settings/models/select',{id:model.id});$('settingsFeedback').textContent='Model selected for future jobs.';return;}let plan;try{plan=await request('/api/settings/models/plan',{id:model.id});}catch(error){reportModelDownload('Model download plan failed: '+model.name,error?.stack||String(error));throw error;}const result=await runModelDownloadFlow(plan,{confirmDownload:p=>studioConfirmDownload('Download '+p.name+' ('+(p.bytes/1024**3).toFixed(2)+' GiB)? License: '+p.license),startDownload:()=>request('/api/settings/models/download',{id:model.id}),report:reportModelDownload});if(result.started)$('settingsFeedback').textContent='Download started.';else if(result.reason==='declined')$('settingsFeedback').textContent='Download cancelled.';else throw result.error;});
   remove.onclick=()=>run(async()=>{const model=current();if(confirm('Remove downloaded '+model.name+'? Existing media stays.'))await request('/api/settings/models/remove',{id:model.id});});
   upload.onchange=()=>run(async()=>{const file=upload.files[0],model=current();if(!file)return;const plan=await request('/api/settings/models/plan',{id:model.id});$('settingsFeedback').textContent='Uploading model for checksum verification…';const response=await fetch('/api/assets/upload',{method:'POST',headers:{'X-Studio-Token':token,'X-Media-Kind':'model','X-File-Extension':'.gguf'},body:file});const result=await response.json();if(!response.ok)throw Error(result.error);await request('/api/settings/models/import',{id:model.id,upload:result.id});});
   actions.append(use,remove);root.append(heading,label,field,info,actions,importLabel);paint();
  }
  renderOptionalImageModels(data);
 }
 updateOptionalProgress(data);pollOptionalDownload(data);
 const download=data.download;$('modelDownloadStatus').textContent=download?download.id+' · '+download.state+' · '+(download.done/1024**3).toFixed(2)+' / '+(download.total/1024**3).toFixed(2)+' GiB'+(download.error?' · '+download.error:''):'No active model download';$('modelDownloadCancel').disabled=download?.state!=='downloading';$('modelClearPartial').disabled=!download||download.state==='downloading';$('modelStorage').textContent='Available disk: '+(data.free_disk_bytes/1024**3).toFixed(1)+' GiB. Model storage: '+data.storage;
 window.StudioSettings?.filter();
}
renderModelSettings=renderGroupedModels;
window.addEventListener('DOMContentLoaded',()=>{
 const settings=$('modelSettings'),behavior=$('behaviorSettings'),activity=[...settings.children].find(node=>node.querySelector('h2')?.textContent==='Activity & logs'),storage=$('modelStorage'),download=$('modelDownloadStatus'),cancel=$('modelDownloadCancel'),clear=$('modelClearPartial');
 const head=document.createElement('div');head.className='settings-header';const title=document.createElement('h1');title.textContent='Settings';const close=document.createElement('button');close.type='button';close.textContent='Back to work';head.append(title,close);
 const search=document.createElement('input');search.id='settingsSearch';search.type='search';search.placeholder='Search settings, engines and models…';search.setAttribute('aria-label','Search settings');
 const layout=document.createElement('div');layout.className='settings-layout';const nav=document.createElement('nav');nav.className='settings-nav';nav.setAttribute('aria-label','Settings categories');const content=document.createElement('div');content.id='settingsContent';layout.append(nav,content);const panes={};let selected='general';try{selected=localStorage.getItem('ams-settings-category')||'general';}catch{}
 for(const [id,name] of [['general','General'],['video','Video'],['image','Images'],['audio','Audio'],['chat','Chat'],['activity','Activity & logs']]){const button=document.createElement('button');button.type='button';button.textContent=name;button.dataset.category=id;button.onclick=()=>{selected=id;search.value='';try{localStorage.setItem('ams-settings-category',id);}catch{}filter();};nav.append(button);const pane=document.createElement('section');pane.dataset.settingsCategory=id;pane.className='settings-category';const heading=document.createElement('h2');heading.textContent=name;pane.append(heading);content.append(pane);panes[id]=pane;}
 panes.general.append(storage);
 const thermalBox=document.createElement('div');thermalBox.className='settings-engine';
 const thermalTitle=document.createElement('h3');thermalTitle.textContent='GPU thermal protection';
 const thermalStatus=document.createElement('p');thermalStatus.className='hint';thermalStatus.id='thermalStatus';thermalStatus.textContent='Checking GPU temperature…';
 const thermalFields={};
 for(const [key,label,min,max] of [['enabled','Pause generation when GPU overheats',null,null],['pause_c','Pause at (°C)',40,95],['resume_c','Resume at (°C)',40,95],['warn_c','Warn at (°C)',40,95]]){
  const wrap=document.createElement('label');wrap.textContent=label;
  const field=document.createElement('input');field.id='thermal-'+key;
  if(key==='enabled')field.type='checkbox';else{field.type='number';field.min=min;field.max=max;field.step=1;}
  wrap.htmlFor=field.id;wrap.append(field);thermalBox.append(wrap);thermalFields[key]=field;
 }
 const thermalNote=document.createElement('p');thermalNote.className='hint';
 thermalNote.textContent='Jobs checkpoint-pause and auto-resume once cool; slower beats a crashed PC. Core temperature only — no hotspot/VRM sensor, no clock control.';
 const thermalSave=document.createElement('button');thermalSave.type='button';thermalSave.className='primary';thermalSave.textContent='Save thermal settings';
 async function loadThermal(){
  try{const data=await (await fetch('/api/settings/thermal')).json();const t=data.thermal||{};
   thermalStatus.textContent=thermalText(t);
   thermalFields.enabled.checked=!!t.enabled;
   for(const key of ['pause_c','resume_c','warn_c'])thermalFields[key].value=t[key]??'';
  }catch(error){thermalStatus.textContent='Could not read GPU temperature: '+error.message;}
 }
 thermalSave.onclick=async()=>{try{
   const value={enabled:thermalFields.enabled.checked};
   for(const key of ['pause_c','resume_c','warn_c'])value[key]=Number(thermalFields[key].value);
   const data=await request('/api/settings/thermal',value);
   thermalStatus.textContent=thermalText(data.thermal);
   $('settingsFeedback').textContent='Thermal settings saved.';
  }catch(error){$('settingsFeedback').textContent=error.message;}};
 thermalBox.prepend(thermalTitle,thermalStatus);thermalBox.append(thermalNote,thermalSave);
 panes.general.append(thermalBox);loadThermal();setInterval(()=>{if(!settings.hidden)loadThermal();},5000);
 const trashBox=document.createElement('div');trashBox.className='settings-engine';
 const trashTitle=document.createElement('h3');trashTitle.textContent='Trash';
 const trashStatus=document.createElement('p');trashStatus.className='hint';trashStatus.id='trashStatus';trashStatus.textContent='Loading trash…';
 const trashList=document.createElement('div');trashList.id='trashList';
 const trashRetentionWrap=document.createElement('label');trashRetentionWrap.textContent='Auto-purge after (days, 0 = never)';
 const trashRetention=document.createElement('input');trashRetention.id='trash-retention';trashRetention.type='number';trashRetention.min=0;trashRetention.max=3650;trashRetention.step=1;trashRetention.value=30;
 trashRetentionWrap.htmlFor=trashRetention.id;trashRetentionWrap.append(trashRetention);
 const trashSave=document.createElement('button');trashSave.type='button';trashSave.className='primary';trashSave.textContent='Save trash settings';
 const trashEmpty=document.createElement('button');trashEmpty.type='button';trashEmpty.textContent='Empty trash';
 async function loadTrash(){
  try{const data=await (await fetch('/api/trash')).json();const rows=data.trash||[];
   trashStatus.textContent=trashText(rows,data.settings);
   if(data.settings&&Number.isFinite(data.settings.retention_days))trashRetention.value=data.settings.retention_days;
   trashList.replaceChildren();
   for(const row of rows){
    const line=document.createElement('p');line.className='hint';
    const when=row.deleted_at?new Date(row.deleted_at*1000).toLocaleString():'';
    line.textContent=(row.name||row.id)+' · '+formatBytes(row.size)+(when?' · deleted '+when:'');
    const restore=document.createElement('button');restore.type='button';restore.textContent='Restore';
    restore.onclick=async()=>{try{await request('/api/trash/restore',{id:row.id});await loadTrash();}catch(error){$('settingsFeedback').textContent=error.message;}};
    const purge=document.createElement('button');purge.type='button';purge.textContent='Permanently delete';
    purge.onclick=async()=>{if(!confirm('Permanently delete '+(row.name||row.id)+'? This cannot be undone.'))return;try{await request('/api/trash/purge',{id:row.id});await loadTrash();}catch(error){$('settingsFeedback').textContent=error.message;}};
    line.append(restore,purge);trashList.append(line);
   }
  }catch(error){trashStatus.textContent='Could not read trash: '+error.message;}
 }
 trashSave.onclick=async()=>{try{const data=await request('/api/trash/settings',{retention_days:Number(trashRetention.value)});trashRetention.value=data.settings.retention_days;$('settingsFeedback').textContent='Trash settings saved.';await loadTrash();}catch(error){$('settingsFeedback').textContent=error.message;}};
 trashEmpty.onclick=async()=>{if(!confirm('Permanently delete everything in trash? This cannot be undone.'))return;try{await request('/api/trash/purge',{all:true});await loadTrash();}catch(error){$('settingsFeedback').textContent=error.message;}};
 trashBox.append(trashTitle,trashStatus,trashList,trashRetentionWrap,trashSave,trashEmpty);
 panes.general.append(trashBox);loadTrash();
 const note=document.createElement('p');note.textContent='Models are shared across projects. Select compatible models in Video, Images, Audio or Chat. Your project folders, saved media and conversations stay separate.';panes.general.append(note);
 for(const [engine,pane] of [['video','video'],['image','image'],['voice-design','audio'],['voice-read','audio'],['sound-effects','audio'],['writing','chat'],['vision','chat']]){const group=document.createElement('div');group.id='settingsEngine-'+engine;group.className='settings-engine';panes[pane].append(group);}
 if(behavior)panes.chat.append(behavior);if(activity)panes.activity.append(activity);
 const footer=document.createElement('div');footer.className='settings-downloads';footer.append(download,cancel,clear);const feedback=document.createElement('p');feedback.id='settingsFeedback';feedback.setAttribute('role','status');const empty=document.createElement('p');empty.id='settingsEmpty';empty.textContent='No matching settings.';empty.hidden=true;content.append(empty);
 settings.replaceChildren(head,search,layout,footer,feedback);settings.id='modelSettings';settings.dataset.ready='true';const marker=document.createElement('span');marker.id='settingsModelsReady';marker.hidden=true;settings.append(marker);
 function filter(){const query=search.value.trim().toLowerCase();let count=0;for(const [id,pane] of Object.entries(panes)){const match=query?pane.textContent.toLowerCase().includes(query):id===selected;pane.hidden=!match;if(match)count++;}empty.hidden=count>0;for(const button of nav.children)button.setAttribute('aria-current',!query&&button.dataset.category===selected?'page':'false');}
 function sync(){document.body.classList.toggle('settings-mode',!settings.hidden);if(!settings.hidden)filter();}
 window.StudioSettings={open(category){if(category)selected=category;search.value='';settings.hidden=false;sync();},close(){settings.hidden=true;sync();},toggle(){settings.hidden?this.open():this.close();},filter};
 close.onclick=()=>StudioSettings.close();search.oninput=filter;new MutationObserver(sync).observe(settings,{attributes:true,attributeFilter:['hidden']});sync();renderGroupedModels(settingsModelData||workspaceData?.models);
 for(const [button,url] of [[cancel,'/api/settings/models/cancel'],[clear,'/api/settings/models/clear-partial']])button.onclick=async()=>{try{await request(url);await refresh();}catch(error){feedback.textContent=error.message;}};
});

const optionalProgressEls={};let optionalPollTimer=null,optionalPollBusy=false;
function updateOptionalProgress(data){
 for(const row of optionalModelRows(data)){
  const els=optionalProgressEls[row.id];if(!els)continue;els.row=row;
  const show=!!row.progressInfo&&!row.installed;
  els.bar.hidden=!show;els.progressText.hidden=!show;
  if(show){els.bar.value=row.progressInfo.percent;els.progressText.textContent=row.progressInfo.text;}
  els.info.textContent=(row.bytes/1024**3).toFixed(2)+' GiB · '+row.license+' · '+row.statusText;
  if(els.button){els.button.textContent=row.installed?'Installed':row.active?'Downloading…':row.status==='partial'||row.progressInfo?.state==='cancelled'?'Resume download':row.progressInfo?.state==='failed'?'Retry download':'Download';els.button.disabled=!row.canDownload;}
 }
}
function pollOptionalDownload(data){
 for(const event of downloadTransitionEvents(data?.download))reportModelDownload(event.message,event.details);
 const active=data?.download?.state==='downloading';
 if(active&&!optionalPollTimer){optionalPollTimer=setInterval(async()=>{if(optionalPollBusy||typeof refresh!=='function')return;optionalPollBusy=true;try{await refresh();}catch{}finally{optionalPollBusy=false;}},1000);}
 if(!active&&optionalPollTimer){clearInterval(optionalPollTimer);optionalPollTimer=null;}
}
function renderOptionalImageModels(data){
 const root=document.getElementById('settingsEngine-image');if(!root)return;
 const section=document.createElement('div');section.className='settings-optional-models';
 const heading=document.createElement('h3');heading.textContent='Optional image components';section.append(heading);
 const te=imageTeState(data);
 for(const row of optionalModelRows(data)){
  const box=document.createElement('div');box.className='settings-optional-model';
  const name=document.createElement('p');name.textContent=row.name;
  const info=document.createElement('p');info.className='hint';
  info.textContent=(row.bytes/1024**3).toFixed(2)+' GiB · '+row.license+' · '+row.statusText;
  const desc=document.createElement('p');desc.className='hint';desc.textContent=row.description||'';
  const bar=document.createElement('progress');bar.className='settings-optional-progress';bar.max=100;bar.value=row.progressInfo?row.progressInfo.percent:0;bar.hidden=!row.progressInfo||row.installed;bar.setAttribute('aria-label','Download progress for '+row.name);
  const progressText=document.createElement('p');progressText.className='hint settings-optional-progress-text';progressText.setAttribute('role','status');progressText.hidden=bar.hidden;progressText.textContent=row.progressInfo?row.progressInfo.text:'';
  optionalProgressEls[row.id]={bar,progressText,info,button:null,row};
  const button=document.createElement('button');button.type='button';button.className='primary';optionalProgressEls[row.id].button=button;
  button.textContent=row.installed?'Installed':row.active?'Downloading…':row.status==='partial'?'Resume download':'Download';
  button.disabled=!row.canDownload;button.setAttribute('aria-label','Download '+row.name);
  button.onclick=async()=>{button.disabled=true;try{const result=await runModelDownloadFlow(row,{confirmDownload:p=>studioConfirmDownload('Download '+p.name+' ('+(p.bytes/1024**3).toFixed(2)+' GiB)? License: '+p.license),startDownload:()=>request('/api/settings/models/optional-download',{id:row.id}),report:reportModelDownload});if(result.started){$('settingsFeedback').textContent='Download started.';await refresh();}else if(result.reason==='declined')$('settingsFeedback').textContent='Download cancelled.';else $('settingsFeedback').textContent=result.error.message;}catch(error){reportModelDownload('Model download failed to start: '+row.name,error?.stack||String(error));$('settingsFeedback').textContent=error.message;}finally{button.disabled=!row.canDownload;}};
  box.append(name,info,desc,bar,progressText,button);section.append(box);
 }
 const label=document.createElement('label');label.textContent='Text encoder';const field=document.createElement('select');field.id='settingsImageTe';label.htmlFor=field.id;
 for(const [value,text] of [['stock','Stock · official Qwen3-VL'],['heretic','Heretic · unrestricted prompts']]){const option=document.createElement('option');option.value=value;option.textContent=text;field.append(option);}
 field.value=te.persisted;field.disabled=!!te.envOverride;
 const note=document.createElement('p');note.className='hint';
 note.textContent=te.envOverride?'STUDIO_IMAGE_TE='+te.envOverride+' overrides this setting.':'Applies to future image jobs. Heretic requires the downloaded encoder above; its SHA256 is verified before load.';
 field.onchange=async()=>{try{await request('/api/settings/image-te',{mode:field.value});$('settingsFeedback').textContent='Text encoder set to '+field.value+' for future image jobs.';await refresh();}catch(error){$('settingsFeedback').textContent=error.message;field.value=te.persisted;}};
 section.append(label,field,note);
 const dit=imageDitState(data);
 const dlabel=document.createElement('label');dlabel.textContent='Diffusion model (DiT)';const dfield=document.createElement('select');dfield.id='settingsImageDit';dlabel.htmlFor=dfield.id;
 for(const [value,text] of [['turbo','Turbo · 8 steps, fast'],['base','Base · 25 steps, photoreal, ~3x slower']]){const option=document.createElement('option');option.value=value;option.textContent=text;dfield.append(option);}
 dfield.value=dit.persisted;dfield.disabled=!!dit.envOverride;
 const dnote=document.createElement('p');dnote.className='hint';
 dnote.textContent=dit.envOverride?'STUDIO_IMAGE_DIT='+dit.envOverride+' overrides this setting.':'Turbo and base live side-by-side; applies to future image jobs. Base requires the downloaded base DiT above; SHA256 verified before load.';
 dfield.onchange=async()=>{try{await request('/api/settings/image-dit',{mode:dfield.value});$('settingsFeedback').textContent='DiT set to '+dfield.value+' for future image jobs.';await refresh();}catch(error){$('settingsFeedback').textContent=error.message;dfield.value=dit.persisted;}};
 section.append(dlabel,dfield,dnote);root.append(section);
}
if(typeof module!=='undefined')module.exports={optionalModelRows,imageTeState,imageDitState,downloadProgress,formatBytes,formatEta,thermalText,trashText,runModelDownloadFlow,downloadTransitionEvents,reportModelDownload};
