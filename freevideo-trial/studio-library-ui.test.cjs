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
