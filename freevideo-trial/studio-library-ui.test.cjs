const {test}=require('node:test'),assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
const fs=require('node:fs'),path=require('node:path');
// PR #23 rides the same Node CI job as PR #22: the Python summary suite
// proves the sync payload; static checks prove the panel, its script
// tag, the file route and the /api/state library section stay wired.
test('python studio library summary suite passes',()=>{
 for(const exe of ['python','python3','py']){
  const probe=spawnSync(exe,['--version'],{encoding:'utf8'});
  if(probe.error)continue;
  const run=spawnSync(exe,['-m','unittest','test_studio_library_summary','-v'],
   {cwd:__dirname,encoding:'utf8',timeout:120000,
    env:{...process.env,PYTHONPATH:[__dirname,path.join(__dirname,'FreeVideo')].join(path.delimiter)}});
  assert.equal(run.status,0,(run.stdout||'')+(run.stderr||''));
  return;
 }
 if(process.env.CI)assert.fail('No Python interpreter found in CI');
});

test('library panel is wired into the app shell and server',()=>{
 const html=fs.readFileSync(path.join(__dirname,'studio.html'),'utf8');
 assert.ok(html.includes('<script src="/studio-library.js"></script>'),
  'studio.html must load studio-library.js');
 const server=fs.readFileSync(path.join(__dirname,'studio.py'),'utf8');
 for(const needle of ["'/studio-library.js'", "'/library-file/'",
   "path.startswith('/library-file/')", "'library':_library_state()",
   'def _library_state():'])
  assert.ok(server.includes(needle),`studio.py missing ${needle}`);
 const panel=fs.readFileSync(path.join(__dirname,'studio-library.js'),'utf8');
 for(const needle of ['/api/library?','/api/library/ingest','/api/library/rescan',
   '/api/library/update','/api/library/move','/api/library/trash',
   '/api/library/restore','/api/library/purge','/library-file/',
   'STUDIO_LIBRARY=off','libraryStudio','treeLibrary'])
  assert.ok(panel.includes(needle),`studio-library.js missing ${needle}`);
});

test('character/media/audit filters are multiselect droplists (mocked data)',()=>{
 // Pure helpers run against in-memory fixtures only: no DOM, no network,
 // no backend. The panel's single-value path still rides the existing
 // /api/library query params (proven by the wiring test above).
 const {multiLabel,applyMulti,auditFilter}=require('./studio-library.js');
 assert.equal(multiLabel([],'All characters'),'All characters');
 assert.equal(multiLabel(['Nyxie'],'All characters'),'Nyxie');
 assert.equal(multiLabel(['Nyxie','Vixen'],'All characters'),'Nyxie, Vixen');
 assert.equal(multiLabel(['Nyxie','Vixen','Vexia','Lexi'],'All characters'),'Nyxie, Vixen +2');
 const assets=[
  {id:1,character:'Nyxie',kind:'image',audit_flags:null},
  {id:2,character:'Vixen',kind:'video',audit_flags:{hands:true}},
  {id:3,character:'Vexia',kind:'image',audit_flags:['skin']}];
 const flagsOf=a=>!a.audit_flags?[]:Array.isArray(a.audit_flags)?a.audit_flags:Object.keys(a.audit_flags);
 // Zero or one picked value: no client filtering (server param covers one).
 assert.deepEqual(applyMulti(assets,[],a=>a.character).map(a=>a.id),[1,2,3]);
 assert.deepEqual(applyMulti(assets,['Nyxie'],a=>a.character).map(a=>a.id),[1,2,3]);
 // Several picked values: union within the filter.
 assert.deepEqual(applyMulti(assets,['Nyxie','Vexia'],a=>a.character).map(a=>a.id),[1,3]);
 assert.deepEqual(applyMulti(assets,['image','video'],a=>a.kind).map(a=>a.id),[1,2,3]);
 assert.deepEqual(applyMulti(assets,['audio'],a=>a.kind).map(a=>a.id),[1,2,3],
  'a single media pick is left to the server query param');
 // Audit: one pick filters, both picks (or none) mean any.
 assert.deepEqual(auditFilter(assets,['flagged'],flagsOf).map(a=>a.id),[2,3]);
 assert.deepEqual(auditFilter(assets,['clean'],flagsOf).map(a=>a.id),[1]);
 assert.deepEqual(auditFilter(assets,['flagged','clean'],flagsOf).map(a=>a.id),[1,2,3]);
 assert.deepEqual(auditFilter(assets,[],flagsOf).map(a=>a.id),[1,2,3]);
 const panel=fs.readFileSync(path.join(__dirname,'studio-library.js'),'utf8');
 for(const needle of ['lib-multi','buildMulti','multiValues','_multiSetOptions',
   "buildMulti('libraryCharacter'","buildMulti('libraryKind'","buildMulti('libraryAudit'",
   'Select all','Clear'])
  assert.ok(panel.includes(needle),`studio-library.js missing ${needle}`);
 assert.ok(!panel.includes('<select id="libraryCharacter">'),
  'character filter must no longer be a single-select');
 assert.ok(!panel.includes('<select id="libraryKind">'),
  'media filter must no longer be a single-select');
 assert.ok(!panel.includes('<select id="libraryAudit">'),
  'audit filter must no longer be a single-select');
});
