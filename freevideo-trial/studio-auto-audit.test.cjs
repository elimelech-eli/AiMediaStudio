const {test}=require('node:test'),assert=require('node:assert/strict');
const {spawnSync}=require('node:child_process');
// The GitHub App cannot edit .github/workflows, so the Python suite
// for PR #54 (auto-audit on image completion) rides the existing Node
// CI job (same shim as PRs #15/#17/#18/#19). The suite is stdlib-only
// in CI: the real-auditor integration layer self-skips unless
// STUDIO_AUTO_AUDIT_TEST_ROOT points at an installed auditor, which
// CI does not have. Locally, skip if no Python is present; in CI a
// missing Python is a failure, not a silent pass.
test('python auto audit suite passes',()=>{
 for(const exe of ['python','python3','py']){
  const probe=spawnSync(exe,['--version'],{encoding:'utf8'});
  if(probe.error)continue;
  const path=require('node:path');
  const run=spawnSync(exe,['-m','unittest','test_studio_auto_audit','-v'],
   {cwd:__dirname,encoding:'utf8',timeout:180000,
    env:{...process.env,PYTHONPATH:[__dirname,path.join(__dirname,'FreeVideo')].join(path.delimiter)}});
  assert.equal(run.status,0,(run.stdout||'')+(run.stderr||''));
  return;
 }
 if(process.env.CI)assert.fail('No Python interpreter found in CI');
});
