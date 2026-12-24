const {test}=require('node:test'),assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
// The GitHub App cannot edit .github/workflows, so the Python suite
// for PR 1 of the Pluggable Models Program (registry generalization +
// one-resident swap protocol + SDXL adapter surface) rides the
// existing Node CI job, same shim as PRs #54/#55. The suite is
// stdlib-only: residency runs on fake adapters at the adapter
// boundary with an injected VRAM probe, and the SDXL adapter's heavy
// imports are lazy, so no torch/diffusers and no GPU are needed.
test('python model swap suite passes',()=>{
 for(const exe of ['python','python3','py']){
  const probe=spawnSync(exe,['--version'],{encoding:'utf8'});
  if(probe.error)continue;
  const path=require('node:path');
  const run=spawnSync(exe,['-m','unittest','test_studio_model_swap','-v'],
   {cwd:__dirname,encoding:'utf8',timeout:180000,
    env:{...process.env,PYTHONPATH:[__dirname,path.join(__dirname,'FreeVideo')].join(path.delimiter)}});
  assert.equal(run.status,0,(run.stdout||'')+(run.stderr||''));
  return;
 }
 if(process.env.CI)assert.fail('No Python interpreter found in CI');
});
