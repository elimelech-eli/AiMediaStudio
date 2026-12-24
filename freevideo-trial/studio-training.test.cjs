const {test}=require('node:test'),assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
// The GitHub App cannot edit .github/workflows, so the Python training
// suite rides the existing Node CI job (same shim as PRs #15/#17/#18).
// Locally, skip if no Python is present; in CI a missing Python is a
// failure, not a silent pass.
test('python studio training suite passes',()=>{
 for(const exe of ['python','python3','py']){
  const probe=spawnSync(exe,['--version'],{encoding:'utf8'});
  if(probe.error)continue;
  const path=require('node:path');
  // Suite timeout raised 180s -> 300s (2026-12-24): the suite spawns
  // real subprocesses and watcher threads, and under the parallel
  // node --test CI load its wall time can far exceed local runs.
  const run=spawnSync(exe,['-m','unittest','test_studio_training.TrainingTests','-v'],
   {cwd:__dirname,encoding:'utf8',timeout:300000,
    env:{...process.env,PYTHONPATH:[__dirname,path.join(__dirname,'FreeVideo')].join(path.delimiter)}});
  assert.equal(run.status,0,(run.stdout||'')+(run.stderr||''));
  return;
 }
 if(process.env.CI)assert.fail('No Python interpreter found in CI');
});
test('training panel is wired into the studio page',()=>{
 const fs=require('node:fs'),path=require('node:path');
 const html=fs.readFileSync(path.join(__dirname,'studio.html'),'utf8');
 assert.match(html,/studio-training\.js/);
 const js=fs.readFileSync(path.join(__dirname,'studio-training.js'),'utf8');
 for(const needle of ['/api/training','trainingSmoke','trainingStart','trainingDataset','trainingResume','resume_from','Promote to LoRA catalog','/training-sample/'])
  assert.ok(js.includes(needle),'studio-training.js missing '+needle);
});
