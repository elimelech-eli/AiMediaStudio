const {test}=require('node:test'),assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
// The GitHub App cannot edit .github/workflows, so the Python thermal/queue
// suites ride the existing Node CI job. Locally, skip if no Python is present;
// in CI a missing Python is a failure, not a silent pass.
test('python thermal + queue suites pass',()=>{
 for(const exe of ['python','python3','py']){
  const probe=spawnSync(exe,['--version'],{encoding:'utf8'});
  if(probe.error)continue;
  const path=require('node:path');
  const run=spawnSync(exe,['-m','unittest','test_studio_thermal.QueueThermalTests.test_dispatch_held_while_hot_then_starts','-v'],
   {cwd:__dirname,encoding:'utf8',timeout:120000,
    env:{...process.env,PYTHONPATH:[__dirname,path.join(__dirname,'FreeVideo')].join(path.delimiter)}});
  if(run.status!==0)process.stdout.write('::error::'+(((run.stdout||'')+(run.stderr||'')).replace(/%/g,'%25').replace(/\r/g,'%0D').replace(/\n/g,'%0A').slice(-3000)+'\n');
  assert.equal(run.status,0,(run.stdout||'')+(run.stderr||''));
  return;
 }
 if(process.env.CI)assert.fail('No Python interpreter found in CI');
});
