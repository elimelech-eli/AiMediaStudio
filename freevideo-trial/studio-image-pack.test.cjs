const {test}=require('node:test'),assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
// The GitHub App cannot edit .github/workflows, so the Python catalog
// suite rides the existing Node CI job (same shim as PR #18/#20/#22).
// It guards the fresh-install killer of 2026-12-21: the shipped
// image_models.json must pass validate_catalog (Chroma optional rows).
// Locally, skip if no Python is present; in CI a missing Python is a
// failure, not a silent pass.
test('python image pack catalog suite passes',()=>{
 for(const exe of ['python','python3','py']){
  const probe=spawnSync(exe,['--version'],{encoding:'utf8'});
  if(probe.error)continue;
  const path=require('node:path');
  const run=spawnSync(exe,['-m','unittest','test_image_pack_catalog','-v'],
   {cwd:__dirname,encoding:'utf8',timeout:120000,
    env:{...process.env,PYTHONPATH:[__dirname,path.join(__dirname,'FreeVideo')].join(path.delimiter)}});
  assert.equal(run.status,0,(run.stdout||'')+(run.stderr||''));
  return;
 }
 if(process.env.CI)assert.fail('No Python interpreter found in CI');
});
