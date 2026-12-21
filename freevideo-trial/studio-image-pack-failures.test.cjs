const {test}=require('node:test'),assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
// The GitHub App cannot edit .github/workflows, so the Python
// failure-reporting suite rides the existing Node CI job (same shim
// as studio-image-pack.test.cjs). It guards the silent failure of
// 2026-12-21: a corrupt machine.json surfaced only as reason
// 'download_failed' because the chained JSONDecodeError never
// reached the pack status file (INSTALL_FIXLIST #13).
// Locally, skip if no Python is present; in CI a missing Python is
// a failure, not a silent pass.
test('python image pack failure-reporting suite passes',()=>{
 for(const exe of ['python','python3','py']){
  const probe=spawnSync(exe,['--version'],{encoding:'utf8'});
  if(probe.error)continue;
  const path=require('node:path');
  const run=spawnSync(exe,['-m','unittest','test_image_pack_failures','-v'],
   {cwd:__dirname,encoding:'utf8',timeout:120000,
    env:{...process.env,PYTHONPATH:[__dirname,path.join(__dirname,'FreeVideo')].join(path.delimiter)}});
  assert.equal(run.status,0,(run.stdout||'')+(run.stderr||''));
  return;
 }
 if(process.env.CI)assert.fail('No Python interpreter found in CI');
});
