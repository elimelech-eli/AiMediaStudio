/* AiStudio shell (Vixen frontend reskin): seven-screen navigation over the
   existing panels. This file adds NO backend calls — every screen routes to
   the panels and APIs the Studio already ships (queue, library, training,
   characters, settings). Pure helpers are exported for the Node CI tests,
   which mock all data. */
const SHELL_SCREENS=[
 {id:'studio',label:'Studio',icon:'✦'},
 {id:'queue',label:'Queue',icon:'☰'},
 {id:'library',label:'Library',icon:'▦'},
 {id:'characters',label:'Characters',icon:'✿'},
 {id:'training',label:'Training',icon:'⚗'},
 {id:'models',label:'Models',icon:'◆'},
 {id:'settings',label:'Settings',icon:'⚙'},
];
const SHELL_ENGINE_TITLES={video:'Video generation','video-wan':'Video generation · Wan 2.2',image:'Image generation','image-sdxl':'Image generation · SDXL','voice-design':'Voice design','voice-read':'Speech / narration','sound-effects':'Action sounds & backgrounds',writing:'Conversation model',vision:'Image / video understanding'};
const SHELL_ENGINE_CATEGORY={video:'video','video-wan':'video',image:'image','image-sdxl':'image','voice-design':'audio','voice-read':'audio','sound-effects':'audio',writing:'chat',vision:'chat'};

/* Shape one project's character definitions into Characters-screen rows.
   Pure: takes the project-tree data shape, returns plain rows. */
function shellCharacterRows(projects,ownerId){
 const list=Array.isArray(projects)?projects:[];
 const project=list.find(p=>p.id===ownerId)||list[0]||null;
 if(!project)return{project:null,rows:[]};
 const voices=new Map((project.voices||[]).map(v=>[v.id,v.name]));
 const rows=(project.characters||[]).filter(c=>!c.trashed).map(c=>({
  id:c.id,
  name:c.name||'Unnamed character',
  references:(c.references||[]).filter(r=>!['motion','sound'].includes(r.role)).length,
  outfits:(c.outfits||[]).length,
  outfit:(c.outfits||[]).find(o=>o.id===(c.state&&c.state.outfit))?.name||'',
  voice:c.voice?(voices.get(c.voice)||'Assigned voice'):'No assigned voice',
 }));
 return{project,rows};
}

/* Group the Settings model catalog by engine for the Models screen. Pure. */
function shellModelGroups(catalog){
 const groups=new Map();
 for(const model of Array.isArray(catalog)?catalog:[]){
  if(!groups.has(model.engine))groups.set(model.engine,[]);
  groups.get(model.engine).push({id:model.id,name:model.name,installed:!!model.installed,selected:!!model.selected,license:model.license||''});
 }
 return[...groups.entries()].map(([engine,models])=>({engine,title:SHELL_ENGINE_TITLES[engine]||engine,category:SHELL_ENGINE_CATEGORY[engine]||'general',models}));
}

if(typeof module!=='undefined')module.exports={SHELL_SCREENS,SHELL_ENGINE_TITLES,shellCharacterRows,shellModelGroups};

if(typeof window!=='undefined'&&typeof document!=='undefined'){
window.addEventListener('DOMContentLoaded',()=>{
 const sidebar=document.getElementById('projectSidebar');
 const main=document.querySelector('main');
 if(!sidebar||!main)return;
 const el=(tag,text)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;return n;};

 /* --- Characters + Models shell panels (same show/hide pattern as the
        existing queue/library/training panels). --- */
 function shellPanel(id,title,note){
  const panel=el('section');panel.id=id;panel.hidden=true;
  const head=el('div');head.className='queue-header';head.append(el('h1',title));
  const back=el('button','Back to work');back.type='button';back.onclick=()=>showScreen('studio');head.append(back);
  const body=el('div');body.className='shell-panel-body';
  const noteEl=el('p',note);noteEl.className='queue-note';
  panel.append(head,noteEl,body);main.append(panel);
  return{panel,body};
 }
 const characters=shellPanel('shellCharacters','Characters','The cast of the current project — identity, references, wardrobe and voice. Editing uses the same character editor as the project tree.');
 const modelsPanel=shellPanel('shellModels','Models','Every model the Studio knows about, grouped by engine. Installing, downloading and selecting models stays in Settings — this screen is the catalog at a glance.');

 function closePanels(except){
  if(except!=='queue')window.StudioQueue?.close();
  if(except!=='library'){const p=document.getElementById('libraryStudio');if(p&&!p.hidden)document.getElementById('libraryBack')?.click();}
  if(except!=='training'){const p=document.getElementById('trainingStudio');if(p&&!p.hidden)document.getElementById('trainingBack')?.click();}
  if(except!=='settings')window.StudioSettings?.close();
  for(const p of [characters.panel,modelsPanel.panel])p.hidden=true;
  document.body.classList.remove('shell-mode');
 }

 function renderCharacters(){
  const tree=window.studioTree;
  const owner=tree?.active?.owner||(typeof currentWorkspace!=='undefined'?currentWorkspace:null);
  const{project,rows}=shellCharacterRows(tree?.data?.projects,owner);
  const body=characters.body;body.replaceChildren();
  if(!project){body.append(el('p','No project loaded yet.'));return;}
  const head=el('div');head.className='shell-panel-head';
  head.append(el('h2',project.name));
  const add=el('button','New character');add.type='button';add.className='primary';
  add.onclick=()=>window.StudioCharacters?.edit(project.id,'');
  head.append(add);body.append(head);
  if(!rows.length)body.append(el('p','No characters in this project yet. Create one — generations can then cast it by name.'));
  for(const row of rows){
   const card=el('article');card.className='shell-card';
   const title=el('h3',row.name);card.append(title);
   const meta=el('p',[row.references+' reference image'+(row.references===1?'':'s'),row.outfits+' outfit'+(row.outfits===1?'':'s'),row.outfit?('wearing '+row.outfit):'',row.voice].filter(Boolean).join(' · '));
   meta.className='hint';card.append(meta);
   const edit=el('button','Edit character');edit.type='button';
   edit.onclick=()=>window.StudioCharacters?.edit(project.id,row.id);
   card.append(edit);body.append(card);
  }
 }

 function renderModels(){
  const body=modelsPanel.body;body.replaceChildren();
  const data=typeof settingsModelData!=='undefined'?settingsModelData:null;
  const groups=shellModelGroups(data?.catalog);
  if(!groups.length){body.append(el('p','The model catalog loads with the Studio state. If this stays empty, open Settings — the same catalog renders there.'));return;}
  for(const group of groups){
   const box=el('section');box.className='shell-card';
   box.append(el('h3',group.title));
   for(const model of group.models){
    const row=el('div');row.className='shell-model-row';
    const name=el('span',model.name);name.className='shell-model-name';
    const state=el('span',model.selected?'Selected':model.installed?'Installed':'Download');state.className='job-badge';
    row.append(name,state);
    if(model.license){const lic=el('span',model.license);lic.className='hint';row.append(lic);}
    box.append(row);
   }
   const manage=el('button','Manage in Settings');manage.type='button';
   manage.onclick=()=>showScreen('settings',group.category);
   box.append(manage);body.append(box);
  }
 }

 /* --- Navigation rail: seven screens, prepended into the project sidebar. --- */
 const nav=el('nav');nav.id='shellNav';nav.setAttribute('aria-label','Studio screens');
 const buttons=new Map();
 function markActive(id){for(const [key,b] of buttons){b.classList.toggle('shell-active',key===id);b.setAttribute('aria-current',key===id?'page':'false');}}
 function showScreen(id,category){
  if(id==='studio'){closePanels();}
  else if(id==='queue'){closePanels('queue');window.StudioQueue?.open();}
  else if(id==='library'){closePanels('library');document.getElementById('treeLibrary')?.click();}
  else if(id==='training'){closePanels('training');document.getElementById('treeTraining')?.click();}
  else if(id==='characters'){closePanels('characters');renderCharacters();characters.panel.hidden=false;document.body.classList.add('shell-mode');}
  else if(id==='models'){closePanels('models');renderModels();modelsPanel.panel.hidden=false;document.body.classList.add('shell-mode');}
  else if(id==='settings'){closePanels('settings');window.StudioSettings?.open(category);}
  markActive(id);
 }
 for(const screen of SHELL_SCREENS){
  const b=el('button');b.type='button';b.className='shell-nav-btn';b.dataset.screen=screen.id;
  const icon=el('span',screen.icon);icon.className='shell-nav-icon';icon.setAttribute('aria-hidden','true');
  b.append(icon,el('span',screen.label));
  if(screen.id==='queue'){const badge=el('span');badge.id='shellQueueBadge';badge.className='shell-badge';badge.hidden=true;b.append(badge);}
  b.onclick=()=>showScreen(screen.id);
  buttons.set(screen.id,b);nav.append(b);
 }
 const heading=sidebar.querySelector('h2');
 if(heading)heading.after(nav);else sidebar.prepend(nav);
 markActive('studio');
 /* The old tree-footer buttons stay as secondary entry points; keep the
    rail's active state honest when they are used. */
 for(const [id,screen] of [['treeQueue','queue'],['treeLibrary','library'],['treeTraining','training'],['treeSettings','settings']]){
  const old=document.getElementById(id);
  if(old)old.addEventListener('click',()=>markActive(screen));
 }
 /* Mirror the queue's pending count onto the rail badge. */
 setInterval(()=>{
  const badge=document.getElementById('shellQueueBadge');if(!badge)return;
  const match=/\((\d+)\)/.exec(document.getElementById('treeQueue')?.textContent||'');
  badge.hidden=!match;badge.textContent=match?match[1]:'';
 },3000);
 window.StudioShell={show:showScreen,screens:SHELL_SCREENS};
});
}
