const {test}=require('node:test'),assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
const path=require('node:path');
// The GitHub App cannot edit .github/workflows, so the Python
// suite for PR #86 (the ftfy construction test: the vendored Wan
// I2V pipeline's prompt_clean must run in a provisioned env, and
// the ftfy pin must be declared in every file gguf is pinned in)
// rides the existing Node CI job. Unlike the generation suites
// this one imports NO Studio module -- pure stdlib file reads
// plus a diffusers import that is guarded inside the suite
// (absent diffusers is the bare runner's posture and the
// construction leg skips there by design; the pin-declaration
// leg and the studio-runtime-pins guard are the always-on
// proof). So this shim needs no Pillow provisioning: the first
// runnable ambient Python runs the suite as-is. Locally, skip
// if no Python is present at all; in CI a missing Python is a
// failure, not a silent pass.
function runSuite(exe){
 return spawnSync(exe,['-m','unittest','test_wan_prompt_clean','-v'],
  {cwd:__dirname,encoding:'utf8',timeout:300000,
   env:{...process.env,PYTHONPATH:[__dirname,path.join(__dirname,'FreeVideo')].join(path.delimiter)}});
}
function runnable(exe){
 const probe=spawnSync(exe,['--version'],{encoding:'utf8'});
 return !probe.error&&probe.status===0;
}
test('python wan prompt clean suite passes',()=>{
 const candidates=['python','python3','py'].filter(runnable);
 if(!candidates.length){
  if(process.env.CI)assert.fail('No Python interpreter found in CI');
  return;
 }
 const run=runSuite(candidates[0]);
 assert.equal(run.status,0,(run.stdout||'')+(run.stderr||''));
});
