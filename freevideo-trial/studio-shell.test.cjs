const {test}=require('node:test'),assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
// Shell reskin tests. Everything is mocked: the pure helpers run against
// in-memory fixtures, and the browser wiring is proven statically. No
// backend, no network, no DOM, no GPU — CI (GitHub Actions) is the only
// runner, per Eli's order.
const shell=require('./studio-shell.js');

test('shell exposes exactly the seven mockup screens in order',()=>{
 assert.deepEqual(shell.SHELL_SCREENS.map(s=>s.id),
  ['studio','queue','library','characters','training','models','settings']);
 assert.deepEqual(shell.SHELL_SCREENS.map(s=>s.label),
  ['Studio','Queue','Library','Characters','Training','Models','Settings']);
});

test('characters rows shape mocked project data',()=>{
 const projects=[{id:'free-work',name:'Free work',
  voices:[{id:'v1',name:'Nyxie locked'}],
  characters:[
   {id:'c1',name:'Nyxie',voice:'v1',
    references:[{asset:'a',role:'image'},{asset:'b',role:'motion'}],
    outfits:[{id:'o1',name:'Streamer'}],state:{outfit:'o1'}},
   {id:'c2',name:'Draft',trashed:true,references:[],outfits:[]}]}];
 const {project,rows}=shell.shellCharacterRows(projects,'free-work');
 assert.equal(project.name,'Free work');
 assert.equal(rows.length,1,'trashed characters are excluded');
 assert.deepEqual(rows[0],{id:'c1',name:'Nyxie',references:1,outfits:1,
  outfit:'Streamer',voice:'Nyxie locked'});
 const empty=shell.shellCharacterRows([],'missing');
 assert.equal(empty.project,null);assert.deepEqual(empty.rows,[]);
 const noVoice=shell.shellCharacterRows([{id:'p',characters:[{id:'x',name:'Solo'}]}],'p');
 assert.equal(noVoice.rows[0].voice,'No assigned voice');
 assert.equal(noVoice.rows[0].references,0);
});

test('model groups shape a mocked catalog by engine',()=>{
 const catalog=[
  {id:'m1',name:'Video Base',engine:'video',installed:true,selected:true,license:'MIT'},
  {id:'m2',name:'Image Base',engine:'image',installed:false},
  {id:'m3',name:'Video Alt',engine:'video'}];
 const groups=shell.shellModelGroups(catalog);
 assert.equal(groups.length,2);
 assert.equal(groups[0].engine,'video');
 assert.equal(groups[0].title,'Video generation');
 assert.equal(groups[0].category,'video');
 assert.deepEqual(groups[0].models.map(m=>m.id),['m1','m3']);
 assert.deepEqual(groups[0].models[0],
  {id:'m1',name:'Video Base',installed:true,selected:true,license:'MIT'});
 assert.equal(groups[1].models[0].installed,false);
 assert.deepEqual(shell.shellModelGroups(null),[]);
 assert.deepEqual(shell.shellModelGroups(undefined),[]);
});

test('shell is wired into the page and the server static routes',()=>{
 const html=fs.readFileSync(path.join(__dirname,'studio.html'),'utf8');
 assert.ok(html.includes('<link rel="stylesheet" href="/studio-shell.css">'),
  'studio.html must load studio-shell.css');
 assert.ok(html.includes('<script src="/studio-shell.js"></script>'),
  'studio.html must load studio-shell.js');
 assert.ok(html.indexOf('/studio-shell.js')>html.indexOf('/studio-scene.js'),
  'shell script loads after the panels it routes to');
 const server=fs.readFileSync(path.join(__dirname,'studio.py'),'utf8');
 for(const needle of ["'/studio-shell.js'","'/studio-shell.css'"])
  assert.ok(server.includes(needle),`studio.py missing ${needle}`);
 const css=fs.readFileSync(path.join(__dirname,'studio-shell.css'),'utf8');
 for(const needle of ['#shellNav','.lib-multi-panel','body.shell-mode'])
  assert.ok(css.includes(needle),`studio-shell.css missing ${needle}`);
});

test('shell routes only to existing panels and adds no backend calls',()=>{
 const js=fs.readFileSync(path.join(__dirname,'studio-shell.js'),'utf8');
 for(const needle of ['StudioQueue','StudioSettings','StudioCharacters',
   'treeLibrary','treeTraining','shellNav','shellCharacters','shellModels',
   'studioTree'])
  assert.ok(js.includes(needle),`studio-shell.js missing ${needle}`);
 assert.ok(!js.includes('/api/'),
  'the shell must not introduce any new API endpoint usage');
 assert.ok(!js.includes('fetch('),
  'the shell must not fetch; it reuses already-loaded state');
});
