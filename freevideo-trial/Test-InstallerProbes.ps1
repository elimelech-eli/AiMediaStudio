# Tests for Install-Studio.ps1's probe functions (Invoke-Probe /
# Test-PythonImport).
#
# Regression target (2026-12-21, Eli's clean install round 2): the
# installer probed for optional packages with a bare
#   & $UnifiedPython -c "import cv2" 2>$null
# under $ErrorActionPreference='Stop'. When the import failed -- the
# normal "not installed yet" case the probe exists to detect -- the
# traceback surfaced as a terminating NativeCommandError and the whole
# installer stopped. These tests run under the same 'Stop' preference
# and prove a failing, stderr-spewing probe returns "absent" and the
# script continues.
#
# The installer is a top-level script (it cannot be dot-sourced without
# running an install), so this harness extracts the function block
# between the "probe functions" markers. Run by
# studio-installer-probes.test.cjs in CI (windows-latest); exits
# non-zero on the first failed assertion.
$ErrorActionPreference = 'Stop'

$installer = Join-Path (Split-Path $PSScriptRoot -Parent) 'Install-Studio.ps1'
$text = Get-Content -LiteralPath $installer -Raw
$match = [regex]::Match($text, '(?s)# >>> probe functions.*?# <<< probe functions')
if (-not $match.Success) { throw 'probe function block not found in Install-Studio.ps1' }
$blockFile = Join-Path ([IO.Path]::GetTempPath()) ('probe-' + [guid]::NewGuid().ToString('N') + '.ps1')
try {
    [IO.File]::WriteAllText($blockFile, $match.Value)
    . $blockFile

    $script:Passed = 0
    function Assert-Equal($Actual, $Expected, [string]$Name) {
        if ($Actual -ne $Expected) { throw "FAIL ${Name}: expected '$Expected', got '$Actual'" }
        $script:Passed++
        Write-Host "  ok - $Name"
    }
    function Assert-True($Condition, [string]$Name) {
        if (-not $Condition) { throw "FAIL ${Name}" }
        $script:Passed++
        Write-Host "  ok - $Name"
    }

    $tmp = Join-Path ([IO.Path]::GetTempPath()) ('probe-test-' + [guid]::NewGuid().ToString('N'))
    try {
        New-Item -ItemType Directory -Path $tmp -Force | Out-Null

        # Fake interpreter: imports succeed only for 'okmod'; anything
        # else spews a traceback on stderr and exits 1, exactly like a
        # real python.exe facing a missing package. The module check
        # pipes %* through findstr instead of a quoted comparison:
        # PowerShell quotes the space-containing 'import <module>'
        # argument, and the embedded double quotes in %* would break
        # a naive "%ARGS%" string comparison in cmd.exe.
        $fake = Join-Path $tmp 'fake-python.cmd'
        $fakeBody = @(
            '@echo off'
            'echo %* | findstr /C:"okmod" >nul 2>&1'
            'if %ERRORLEVEL%==0 exit /b 0'
            'echo Traceback (most recent call last): 1>&2'
            'echo ModuleNotFoundError: No module named 1>&2'
            'exit /b 1'
        ) -join "`r`n"
        [IO.File]::WriteAllText($fake, $fakeBody)

        # --- Test-PythonImport ----------------------------------------
        Assert-True (Test-PythonImport $fake 'okmod') 'importable module probes true'
        Assert-Equal (Test-PythonImport $fake 'cv2') $false 'missing module probes false (the 2026-12-21 crash case)'
        # Reaching this line at all proves the failing probe above did
        # not terminate the script under $ErrorActionPreference='Stop'.
        Assert-True $true 'script continued after the failing probe'
        Assert-Equal (Test-PythonImport (Join-Path $tmp 'no-such-python.exe') 'cv2') $false 'missing interpreter probes false'

        # A real native exe with a noisy failure: the current
        # PowerShell interpreter itself, handed a bogus import.
        $psExe = (Get-Process -Id $PID).Path
        Assert-Equal (Test-PythonImport $psExe 'cv2') $false 'real exe, noisy failing import probes false and continues'

        # --- Invoke-Probe ----------------------------------------------
        $fail = Invoke-Probe $fake @('-c', 'import cv2')
        Assert-Equal $fail.Code 1 'Invoke-Probe passes through the failing exit code'
        $cmd = Join-Path $env:SystemRoot 'System32\cmd.exe'
        $echo = Invoke-Probe $cmd @('/c', 'echo', 'probe-ok')
        Assert-Equal $echo.Code 0 'Invoke-Probe success exit code'
        Assert-Equal $echo.Output 'probe-ok' 'Invoke-Probe captures the first stdout line'
        $three = Invoke-Probe $cmd @('/c', 'exit', '3')
        Assert-Equal $three.Code 3 'Invoke-Probe passes through exit code 3'
        $missing = Invoke-Probe (Join-Path $tmp 'no-such-tool.exe') @('--version')
        Assert-Equal $missing.Code -1 'Invoke-Probe on a missing exe returns -1 and continues'

        # --- Python interpreter resolution (INSTALL_FIXLIST #5) ---------
        # Fake `py -3` shim: answers the sys.executable probe with the
        # path of the fake interpreter, like the real launcher.
        $fakePython = Join-Path $tmp 'fake-python.cmd'
        $fakePythonBody = @(
            '@echo off'
            'echo %* | findstr /C:"executable" >nul 2>&1'
            'if %ERRORLEVEL%==0 (',
            "  echo $fakePython"
            '  exit /b 0'
            ')'
            'if "%~1"=="--version" (',
            '  echo Python 3.12.7'
            '  exit /b 0'
            ')'
            'exit /b 1'
        ) -join "`r`n"
        [IO.File]::WriteAllText($fakePython, $fakePythonBody)

        $fakePy = Join-Path $tmp 'fake-py.cmd'
        $fakePyBody = @(
            '@echo off'
            'echo %* | findstr /C:"executable" >nul 2>&1'
            'if %ERRORLEVEL%==0 (',
            "  echo $fakePython"
            '  exit /b 0'
            ')'
            'exit /b 1'
        ) -join "`r`n"
        [IO.File]::WriteAllText($fakePy, $fakePyBody)

        $oldPython = Join-Path $tmp 'old-python.cmd'
        $oldPythonBody = @(
            '@echo off'
            'echo %* | findstr /C:"executable" >nul 2>&1'
            'if %ERRORLEVEL%==0 (',
            "  echo $oldPython"
            '  exit /b 0'
            ')'
            'if "%~1"=="--version" (',
            '  echo Python 3.8.10'
            '  exit /b 0'
            ')'
            'exit /b 1'
        ) -join "`r`n"
        [IO.File]::WriteAllText($oldPython, $oldPythonBody)

        Assert-Equal (Get-ProbedVersion $fakePython @()).ToString() '3.12.7' 'Get-ProbedVersion parses --version output'
        $script:PythonCandidatesOverride = @(,@($fakePy, '-3'))
        $resolved = Resolve-PythonInterpreter
        Assert-True ($null -ne $resolved) 'resolver finds an interpreter via the py -3 shim'
        Assert-Equal $resolved.Path $fakePython 'resolver reports the real executable behind the shim'
        Assert-Equal ([string]$resolved.Version) '3.12.7' 'resolver reports the probed version, not a guess'
        $script:PythonCandidatesOverride = @(,@($oldPython))
        Assert-Equal (Resolve-PythonInterpreter) $null 'python older than 3.9 is rejected (the setup gate)'
        $script:PythonCandidatesOverride = @(,@($oldPython), ,@($fakePython))
        Assert-Equal (Resolve-PythonInterpreter).Path $fakePython 'resolver falls through to the next candidate'
        $script:PythonCandidatesOverride = $null
        # --- Caller state is untouched ----------------------------------
        Assert-Equal $ErrorActionPreference 'Stop' 'caller ErrorActionPreference restored after probes'

        Write-Host "PASS: $script:Passed assertions"
    } finally {
        Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
    }
} finally {
    Remove-Item -LiteralPath $blockFile -Force -ErrorAction SilentlyContinue
}
