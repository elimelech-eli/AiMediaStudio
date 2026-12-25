<#
.SYNOPSIS
  AiMediaStudio fresh-clone installer (Windows x64, PowerShell 5.1 / 7).

.DESCRIPTION
  Idempotent and resumable: re-running reuses everything already provisioned
  and only fills gaps. It NEVER deletes data. Existing files/directories are
  kept; a component that already exists in the clone is used in place.

  Layout: code stays in this clone; bulk data/runtimes live under -DataRoot
  (default: <clone>\data). The media library is separate: the sibling
  AiStudioMedia folder (library_root in studio.local.json). Where Studio code
  expects in-tree paths (media-workspaces, media-runtime, ...), the installer
  creates directory junctions into the data root -- only when the in-tree
  path is absent -- and records the layout in studio.local.json.
  -LegacyLayout points the data root at the existing D:\LEXI_App install so
  its runtimes/models/projects are reused in place, with no move required.

  Run with no parameters for the standard layout: missing system
  software (Git/Python/Node) and model-license acceptance are asked
  about once, in-flow, and the answers are remembered in
  studio.local.json (installer.installPrereqs /
  installer.acceptModelLicenses) so later runs never re-ask.
  -InstallPrereqs / -AcceptModelLicenses still force those choices
  without prompting; non-interactive runs never prompt and keep the
  report-only behaviour. Downloaded runtimes are pinned versions
  from official sources and SHA256-verified before extraction.

.EXAMPLE
  .\Install-Studio.ps1 -WhatIf
  .\Install-Studio.ps1
  .\Install-Studio.ps1 -LegacyLayout
  .\Install-Studio.ps1 -DataRoot E:\AiMediaStudio-data -AcceptModelLicenses
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$DataRoot,
    [switch]$LegacyLayout,
    [switch]$InstallPrereqs,
    [switch]$AcceptModelLicenses,
    [switch]$LinkLegacyNode,
    [switch]$SkipEngine,
    [switch]$SkipImageModel,
    [switch]$SkipRuntimes,
    [switch]$SkipHermes,
    [switch]$SkipPdf,
    [switch]$SkipVoice,
    [switch]$NoShortcut
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$script:DryRun = [bool]$WhatIfPreference
$script:Warnings = New-Object System.Collections.Generic.List[string]
$script:Failures = New-Object System.Collections.Generic.List[string]
$script:Degraded = New-Object System.Collections.Generic.List[string]
$script:DataRootFromConfig = $false
$script:EffectiveInstallPrereqs = $false
$script:EffectiveAcceptLicenses = $false
$script:PrefsInstallPrereqs = $null
$script:PrefsAcceptLicenses = $null
$LASTEXITCODE = 0

# --- Pinned downloads (official sources; SHA256 verified before use) -------
# Electron 45.8.2 (latest stable, 2026-12-18): github.com/electron/electron
# release. Hash verified 2026-12-19 against the official SHASUMS256.txt and
# the GitHub release asset digest; cross-checked again at install time.
$script:ElectronVersion = '45.8.2'
$script:ElectronSha256  = '995589212d0daceb6e37e828dcc565765c343aba9bf2b7acbc4f912c8b1be3b3'
# FFmpeg 9.1 essentials (gyan.dev build, linked from ffmpeg.org; GitHub mirror
# GyanD/codexffmpeg release 9.1). Includes libx264/aac/lavfi.
$script:FfmpegVersion = '9.1'
$script:FfmpegUrl     = 'https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-essentials_build.zip'
$script:FfmpegSha256  = 'b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd'
# Node.js 24.21.0 LTS: nodejs.org dist; hash from official SHASUMS256.txt.
$script:NodeVersion = '24.21.0'
$script:NodeUrl     = 'https://nodejs.org/dist/v24.21.0/node-v24.21.0-win-x64.zip'
$script:NodeSha256  = '158f7685b44de51f6c0df1d153526cbcd3e1bc739a8dfc607721cef75de9e541'
# llama.cpp b11669: hashes are the ones recorded in
# conversation-engine/installation.json for Eli's tested install. Assets are
# located via the GitHub API and accepted only on exact digest match.
$script:LlamaRelease = 'b11669'
$script:LlamaHashes = @{
    cpu    = '37b3efcf962847ca869745fd4ccf7f5e7e8dacfeff9fa3523b4ca8cdc66d632b'
    cuda   = 'c2da1f73ed176ae093ac5aceb978a7b167a16113f6d74c6789eeaee2135cb8dc'
    cudart = '8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6'
}
# Hermes 3 8B Q4_K_M default writing model (pinned revision + hash from
# conversation-engine/installation.json). Other catalog models download
# in-app from Settings once Studio runs.
$script:HermesUrl = 'https://huggingface.co/NousResearch/Hermes-3-Llama-3.1-8B-GGUF/resolve/307a5dfb59aa38d88b6cfd32f44b8ad7c1da9fb8/Hermes-3-Llama-3.1-8B.Q4_K_M.gguf'
$script:HermesSha256 = 'd4403ce5a6e930f4c2509456388c20d633a15ff08dd52ef3b142ff1810ec3553'
$script:HermesFile = 'Hermes-3-Llama-3.1-8B.Q4_K_M.gguf'
# Voice runtime interpreter: CPython 3.11.18 from python-build-standalone
# (astral-sh), install_only build. Hash taken from the release's own
# SHA256SUMS file (verified 2026-12-21). Provisioned as
# media-runtime\python311; the voice venv (media-runtime\voice\.venv)
# is created from it -- this replaces the old manual folder-copy step.
$script:VoicePythonVersion = '3.11.18'
$script:VoicePythonFile    = 'cpython-3.11.18+20261215-x86_64-pc-windows-msvc-install_only.tar.gz'
$script:VoicePythonUrl     = 'https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18+20261215-x86_64-pc-windows-msvc-install_only.tar.gz'
$script:VoicePythonSha256  = '5a58e2f6b1dae96d8c6494b9d6452ef428498a6513a6097a157a6569f7aeb489'

# --- Small helpers ----------------------------------------------------------
function Write-Step([string]$Text) { Write-Host "`n== $Text" -ForegroundColor Cyan }
function Write-Info([string]$Text) { Write-Host "   $Text" }
function Write-Warn([string]$Text) {
    Write-Host "   WARNING: $Text" -ForegroundColor Yellow
    $script:Warnings.Add($Text)
}
function Write-Fail([string]$Text) {
    Write-Host "   FAILED: $Text" -ForegroundColor Red
    $script:Failures.Add($Text)
}
function Add-Degraded([string]$Name, [string]$Remedy) {
    # An OPTIONAL component failed or is missing. The install itself still
    # succeeds; the component is named, with its one-line remedy, both here
    # and again in the end-of-run summary (mid-scroll warnings get missed).
    Write-Host "   DEGRADED: $Name -- $Remedy" -ForegroundColor Yellow
    $script:Degraded.Add("$Name -- $Remedy")
}

# >>> path-repair functions (extracted by freevideo-trial/Test-InstallerPathRepair.ps1) >>>
function Get-ConfigPathEntries($Config) {
    # (Key, Path) pairs for the directory roots pinned in studio.local.json.
    # The paths.* executable entries (electron/ffmpeg/node/voicePython) are
    # derived from mediaRuntime and skipped: whether those files exist is
    # the runtimes section's business, not path validation's.
    $entries = @()
    if (-not $Config) { return $entries }
    foreach ($key in @('dataRoot', 'data_root', 'runtime_root', 'workspaces_root', 'studio_data_root')) {
        if ($Config.PSObject.Properties[$key] -and ($Config.$key -is [string]) -and $Config.$key) {
            $entries += [pscustomobject]@{ Key = $key; Path = [string]$Config.$key }
        }
    }
    if ($Config.PSObject.Properties['paths'] -and $Config.paths) {
        foreach ($prop in $Config.paths.PSObject.Properties) {
            if ($prop.Name -in @('electron', 'ffmpeg', 'node', 'voicePython')) { continue }
            if ($prop.Value -is [string] -and $prop.Value) {
                $entries += [pscustomobject]@{ Key = "paths.$($prop.Name)"; Path = [string]$prop.Value }
            }
        }
    }
    return $entries
}

function Get-DeadPathCounterpart([string]$Path, [string]$OldRoot, [string]$NewRoot) {
    # If $Path sits under $OldRoot, return the same tail under $NewRoot;
    # otherwise $null (the path is not ours to reinterpret).
    if (-not $OldRoot -or -not $NewRoot) { return $null }
    $p = [IO.Path]::GetFullPath($Path).TrimEnd('\')
    $o = [IO.Path]::GetFullPath($OldRoot).TrimEnd('\')
    if ($p -ieq $o) { return [IO.Path]::GetFullPath($NewRoot) }
    if ($p.StartsWith($o + '\', [StringComparison]::OrdinalIgnoreCase)) {
        return [IO.Path]::Combine([IO.Path]::GetFullPath($NewRoot), $p.Substring($o.Length + 1))
    }
    return $null
}

function Get-ConfigPathAction([string]$Path, [string]$OldRoot, [string]$NewRoot) {
    # 'live'   -- the path exists; respect it exactly as configured.
    # 'repair' -- dead, but the counterpart under the effective root exists.
    # 'dead'   -- dead and no counterpart; name it, never guess a target.
    if (Test-Path -LiteralPath $Path) { return 'live' }
    $counterpart = Get-DeadPathCounterpart $Path $OldRoot $NewRoot
    if ($counterpart -and (Test-Path -LiteralPath $counterpart)) { return 'repair' }
    return 'dead'
}

function Get-DataRootReconciliation($Config, [string]$EffectiveRoot) {
    # Verdicts for the TOP-LEVEL roots (dataRoot / data_root)
    # against the effective data root. paths.* entries got loud
    # per-entry warnings from the start, but the top-level root --
    # the value root resolution itself trusts first -- was never
    # reconciled: a config could keep naming a retired root
    # (D:\LEXI_App) while every paths.* entry was rewritten under
    # the effective root, a split-brain the backend then resolved
    # unpredictably (INSTALL_FIXLIST #13). Actions:
    #   'absent'    -- key missing/empty; nothing to reconcile.
    #   'match'     -- names the effective root; fine as written.
    #   'reconcile' -- names somewhere else; the config write
    #                  overwrites both keys with the effective
    #                  root, and validation says so out loud.
    $verdicts = @()
    if (-not $Config -or -not $EffectiveRoot) { return $verdicts }
    $effective = [IO.Path]::GetFullPath($EffectiveRoot).TrimEnd('\')
    foreach ($key in @('dataRoot', 'data_root')) {
        if (-not $Config.PSObject.Properties[$key] -or -not ($Config.$key -is [string]) -or -not $Config.$key) {
            $verdicts += [pscustomobject]@{ Key = $key; Configured = $null; Action = 'absent' }
            continue
        }
        $configured = $null
        try { $configured = [IO.Path]::GetFullPath([string]$Config.$key).TrimEnd('\') } catch { $configured = $null }
        $action = if ($configured -and ($configured -ieq $effective)) { 'match' } else { 'reconcile' }
        $verdicts += [pscustomobject]@{ Key = $key; Configured = [string]$Config.$key; Action = $action }
    }
    return $verdicts
}

function Get-JunctionAction([string]$CurrentTarget, [string]$ExpectedPath, [bool]$ExpectedExisted) {
    # 'correct'       -- junction already points at the expected target.
    # 'respect'       -- target exists but differs; live data wins, warn only.
    # 'repoint'       -- target is gone and the expected target has the data.
    # 'repoint-empty' -- target is gone and the expected target has nothing
    #                    either; point at expected and say so in the summary.
    if ($CurrentTarget -and ($CurrentTarget.TrimEnd('\') -ieq $ExpectedPath.TrimEnd('\'))) { return 'correct' }
    if ($CurrentTarget -and (Test-Path -LiteralPath $CurrentTarget)) { return 'respect' }
    if ($ExpectedExisted) { return 'repoint' }
    return 'repoint-empty'
}
# <<< path-repair functions <<<

# >>> probe functions (extracted by freevideo-trial/Test-InstallerProbes.ps1) >>>
function Invoke-Probe([string]$File, [string[]]$Arguments) {
    # Runs a native command as a PRESENCE probe and returns
    # [pscustomobject]@{ Code; Output }: Code is the exit code (-1 when
    # the command could not run at all), Output the first stdout line
    # (or $null). stderr is discarded.
    #
    # A probe's failure is a legitimate answer ("absent"), never an
    # error, so this helper cannot terminate the caller no matter what
    # $ErrorActionPreference the caller runs under:
    #   * PS 5.1 wraps redirected native stderr in ErrorRecords
    #     (NativeCommandError); under the installer's script-wide
    #     'Stop', the first traceback line turned terminating and
    #     killed the whole install at the cv2 presence probe on
    #     2026-12-21 -- the import failed precisely because cv2 was
    #     not installed yet, which is what the probe exists to learn.
    #   * PS 7.4+ raises on non-zero native exits by default
    #     ($PSNativeCommandUseErrorActionPreference).
    # Both are neutralized for the duration of the probe and restored
    # afterwards, whatever happens inside it.
    $code = -1
    $output = $null
    $prevPreference = $ErrorActionPreference
    $nativeVar = Get-Variable -Name 'PSNativeCommandUseErrorActionPreference' -ErrorAction SilentlyContinue
    $prevNative = if ($nativeVar) { $nativeVar.Value } else { $null }
    try {
        $ErrorActionPreference = 'Continue'
        if ($nativeVar) { $PSNativeCommandUseErrorActionPreference = $false }
        $lines = @(& $File @Arguments 2>$null)
        if ($null -ne $LASTEXITCODE) { $code = $LASTEXITCODE }
        if ($lines.Count -gt 0) { $output = [string]$lines[0] }
    } catch {
        $code = -1
    } finally {
        $ErrorActionPreference = $prevPreference
        if ($nativeVar) { $PSNativeCommandUseErrorActionPreference = $prevNative }
    }
    return [pscustomobject]@{ Code = $code; Output = $output }
}

function Test-PythonImport([string]$Python, [string]$Module) {
    # True when $Python can import $Module; false when it cannot (the
    # normal "not installed yet" answer the optional-component sections
    # branch on) or when the interpreter cannot run at all. Never
    # throws: see Invoke-Probe.
    if (-not $Python -or -not (Test-Path -LiteralPath $Python -PathType Leaf)) { return $false }
    $probe = Invoke-Probe $Python @('-c', "import $Module")
    return ($probe.Code -eq 0)
}
function Get-ProbedVersion([string]$File, [string[]]$Prefix) {
    # '--version' of an interpreter candidate as a [version], via
    # Invoke-Probe; $null when the candidate cannot run or its output
    # carries no version. Never throws (see Invoke-Probe).
    $probe = Invoke-Probe $File (@($Prefix) + @('--version'))
    if ($probe.Code -ne 0 -or -not $probe.Output) { return $null }
    if (([string]$probe.Output) -match '(\d+)\.(\d+)\.(\d+)') {
        return [version]("$($Matches[1]).$($Matches[2]).$($Matches[3])")
    }
    return $null
}

function Get-PythonCandidates {
    # Candidate interpreter invocations in the order FreeVideo setup
    # (freevideo.ps1) tries them: $env:FREEVIDEO_PYTHON, then
    # `py -3`, then python.exe / python3.exe on PATH (Microsoft Store
    # stubs excluded). Each candidate is an array: element 0 is the
    # executable, the rest are prefix arguments. Tests may substitute
    # the list via $script:PythonCandidatesOverride.
    $override = Get-Variable -Name 'PythonCandidatesOverride' -Scope Script -ErrorAction SilentlyContinue
    if ($override -and $override.Value) { return ,$override.Value }
    $candidates = @()
    if ($env:FREEVIDEO_PYTHON) { $candidates += ,@($env:FREEVIDEO_PYTHON) }
    $py = Get-Command py.exe -ErrorAction SilentlyContinue
    if (-not $py) { $py = Get-Command py -ErrorAction SilentlyContinue }
    if ($py) { $candidates += ,@($py.Source, '-3') }
    foreach ($name in @('python.exe', 'python3.exe')) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if ($cmd -and $cmd.Source -notlike '*\Microsoft\WindowsApps\*') { $candidates += ,@($cmd.Source) }
    }
    return ,$candidates
}

function Resolve-PythonInterpreter {
    # The interpreter FreeVideo setup will actually run under,
    # resolved the same way setup resolves it (INSTALL_FIXLIST #5).
    # The old prereq probe ran `py -3.12 --version` -- a combination
    # setup never uses -- and reported '(present, version probe
    # failed)' while setup quietly ran under C:\Python314. Each
    # candidate must prove it is >= 3.9, the same gate freevideo.ps1
    # applies, by printing its own sys.executable and --version.
    # Returns [pscustomobject]@{ Path; Version; Via } or $null when
    # no candidate qualifies (setup then bootstraps its own pinned
    # Python 3.12.3).
    foreach ($candidate in (Get-PythonCandidates)) {
        $file = [string]$candidate[0]
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { continue }
        $prefix = @($candidate | Select-Object -Skip 1)
        $probe = Invoke-Probe $file (@($prefix) + @('-B', '-c', 'import sys; print(sys.executable)'))
        if ($probe.Code -ne 0 -or -not $probe.Output) { continue }
        $exePath = ([string]$probe.Output).Trim()
        if (-not (Test-Path -LiteralPath $exePath -PathType Leaf)) { continue }
        $version = Get-ProbedVersion $exePath @()
        if (-not $version -or $version -lt [version]'3.9') { continue }
        $via = if ($prefix.Count) { "$file $($prefix -join ' ')" } else { $file }
        return [pscustomobject]@{ Path = $exePath; Version = $version; Via = $via }
    }
    return $null
}
# <<< probe functions <<<

# >>> library-separation functions (extracted by freevideo-trial/Test-InstallerLibrarySeparation.ps1) >>>
function Get-ConflatedLayout([string]$DataRoot, [string]$LibraryRoot) {
    # The engine trees found under a CONFLATED root, or NOTHING AT
    # ALL when the layout is not conflated. Never `return $null`
    # here: the caller collects the result with @(...), and @($null)
    # has Count 1 -- a phantom one-element list that sent the
    # post-migration re-run into the move loop with a null tree and
    # crashed it in [IO.Path]::Combine (INSTALL_FIXLIST #12).
    # Conflated (INSTALL_FIXLIST #11) means:
    # the data root IS the library root, library markers (library.db
    # or library\) live there, and at least one engine tree lives
    # there too -- one folder acting as both engine room and media
    # archive, so a library rescan walks the whole workshop.
    if (-not $DataRoot -or -not $LibraryRoot) { return }
    if ($DataRoot.TrimEnd('\') -ine $LibraryRoot.TrimEnd('\')) { return }
    $hasLibrary = (Test-Path -LiteralPath (Join-Many @($DataRoot, 'library.db')) -PathType Leaf) -or
                  (Test-Path -LiteralPath (Join-Many @($DataRoot, 'library')) -PathType Container)
    if (-not $hasLibrary) { return }
    $trees = @()
    foreach ($name in @('freevideo-trial', 'media-runtime', 'media-workspaces', 'conversation-engine', 'downloads')) {
        if (Test-Path -LiteralPath (Join-Many @($DataRoot, $name)) -PathType Container) { $trees += $name }
    }
    if ($trees.Count -eq 0) { return }
    return $trees
}

function Test-SeparatedLayout([string]$NewDataRoot, [string]$LibraryRoot, [string[]]$Trees) {
    # Post-migration verification: every moved tree exists under the
    # new data root and is gone from the library root. Anything else
    # is a half-moved layout and must not be called success.
    foreach ($name in $Trees) {
        if (-not (Test-Path -LiteralPath (Join-Many @($NewDataRoot, $name)) -PathType Container)) { return $false }
        if (Test-Path -LiteralPath (Join-Many @($LibraryRoot, $name)) -PathType Container) { return $false }
    }
    return $true
}

function Replace-RootText([string]$Text, [string]$Old, [string]$New) {
    # Ordinal case-insensitive literal replace. Windows paths are
    # case-insensitive, and the roots baked into moved configs are
    # not always written with the installer's casing; string.Replace
    # is case-sensitive and -replace would read the backslashes as
    # regex/replacement escapes.
    if (-not $Old -or $Old -eq $New) { return $Text }
    $builder = New-Object Text.StringBuilder
    $index = 0
    while ($true) {
        $hit = $Text.IndexOf($Old, $index, [StringComparison]::OrdinalIgnoreCase)
        if ($hit -lt 0) { break }
        [void]$builder.Append($Text, $index, $hit - $index)
        [void]$builder.Append($New)
        $index = $hit + $Old.Length
    }
    [void]$builder.Append($Text, $index, $Text.Length - $index)
    return $builder.ToString()
}

function Repair-MovedTreePaths([string]$TreeRoot, [string]$OldRoot, [string]$NewRoot) {
    # INSTALL_FIXLIST #13: after a tree moves OldRoot -> NewRoot,
    # the text configs inside it still name the old root, and the
    # moved runtimes trust those strings verbatim -- pyvenv.cfg's
    # home sent every venv shim to the retired root ("No Python
    # at 'D:\AiStudioMedia\...'", exit 103) and machine.json's
    # stale paths broke the image pack's plan load. Rewrite the
    # old root to the new root in the tree's small text configs
    # and return the list of files changed.
    #
    # Two spellings, in this order:
    #   escaped  D:\\OldRoot   (JSON string values double the slash)
    #   plain    D:\OldRoot    (pyvenv.cfg, *.pth, env files)
    # The escaped form is replaced FIRST, as a unit: a plain-only
    # replace inside a JSON file turns "D:\\Old\data" into
    # "D:\Old\data" -- an invalid \d escape that leaves the JSON
    # unparseable (exactly the corruption a by-hand sweep
    # inflicted on machine.json on 2026-12-21). The plain pass
    # afterwards cannot match inside an already-repaired escaped
    # path (the doubled slashes break the single-slash pattern),
    # and a valid JSON file contains no plain-form paths anyway.
    # Enumeration uses -Force: the prime targets live under
    # dot-named folders (.venv), which a plain recursive listing
    # skips wherever dot means hidden.
    $changed = @()
    if (-not $OldRoot -or -not $NewRoot -or -not (Test-Path -LiteralPath $TreeRoot -PathType Container)) { return $changed }
    $oldPlain = $OldRoot.TrimEnd('\')
    $newPlain = $NewRoot.TrimEnd('\')
    if ($oldPlain -ieq $newPlain) { return $changed }
    $oldEscaped = $oldPlain.Replace('\', '\\')
    $newEscaped = $newPlain.Replace('\', '\\')
    $extensions = @('.cfg', '.json', '.pth', '.txt', '.ps1', '.env', '.ini')
    $files = @(Get-ChildItem -LiteralPath $TreeRoot -Recurse -File -Force -ErrorAction SilentlyContinue |
        Where-Object { ($extensions -contains $_.Extension.ToLowerInvariant()) -and $_.Length -le 5MB })
    foreach ($file in $files) {
        try { $text = [IO.File]::ReadAllText($file.FullName) } catch { continue }
        if ($text.Contains([char]0)) { continue }  # binary in disguise; never rewrite it
        $repaired = Replace-RootText (Replace-RootText $text $oldEscaped $newEscaped) $oldPlain $newPlain
        if ($repaired -cne $text) {
            [IO.File]::WriteAllText($file.FullName, $repaired)
            $changed += $file.FullName
        }
    }
    return $changed
}
function Get-StaleDataRoot([string]$DataRoot, [string[]]$Trees) {
    # INSTALL_FIXLIST #14: discover a retired data root still baked
    # into the venvs under the CURRENT data root. python -m venv
    # writes pyvenv.cfg's home as an absolute path into the root
    # that was current when the venv was created; when the tree
    # later moves -- the #11 separation, or a move that predates
    # the #13 repair -- the home dangles: the path itself no longer
    # exists, but the same tail under today's data root does. The
    # prefix before the tree name in that home is the stale root.
    # Returns the distinct stale roots found (bare return when
    # none -- the @() caller-wrap lesson of #12 applies here too).
    # A home that still resolves, and a foreign home whose tail
    # does not exist under the data root (a system Python), are
    # both left alone.
    if (-not $DataRoot -or -not (Test-Path -LiteralPath $DataRoot -PathType Container)) { return }
    $rootPlain = $DataRoot.TrimEnd('\')
    $stale = @()
    $cfgs = @(Get-ChildItem -LiteralPath $DataRoot -Recurse -File -Force -Filter 'pyvenv.cfg' -ErrorAction SilentlyContinue)
    foreach ($cfg in $cfgs) {
        try { $text = [IO.File]::ReadAllText($cfg.FullName) } catch { continue }
        $venvHome = $null
        foreach ($line in ($text -split "`r?`n")) {
            if ($line -match '^\s*home\s*=\s*(.+?)\s*$') { $venvHome = $Matches[1]; break }
        }
        if (-not $venvHome) { continue }
        if (Test-Path -LiteralPath $venvHome) { continue }
        foreach ($tree in $Trees) {
            if ([string]::IsNullOrWhiteSpace($tree)) { continue }
            $marker = "\$tree\"
            $hit = $venvHome.IndexOf($marker, [StringComparison]::OrdinalIgnoreCase)
            if ($hit -lt 0) { continue }
            $candidate = ($rootPlain + $venvHome.Substring($hit)) -replace '\\', [IO.Path]::DirectorySeparatorChar
            if (Test-Path -LiteralPath $candidate) {
                $prefix = $venvHome.Substring(0, $hit)
                if ($prefix -ine $rootPlain -and $stale -notcontains $prefix) { $stale += $prefix }
            }
            break
        }
    }
    if ($stale.Count -eq 0) { return }
    return $stale
}

function Repair-StaleTreePaths([string]$DataRoot, [string[]]$Trees) {
    # The validation-pass driver (#14): for every stale root
    # discovered under the data root, rewrite it to the data root
    # across each tree's text configs -- the #13 repair, aimed by
    # discovery instead of by a migration in progress -- and
    # return every file changed. A no-op on a healthy layout.
    $changed = @()
    foreach ($oldRoot in @(Get-StaleDataRoot $DataRoot $Trees)) {
        foreach ($tree in $Trees) {
            if ([string]::IsNullOrWhiteSpace($tree)) { continue }
            $changed += @(Repair-MovedTreePaths (Join-Many @($DataRoot, $tree)) $oldRoot $DataRoot)
        }
    }
    return $changed
}
# <<< library-separation functions <<<
# >>> install-decision functions (extracted by freevideo-trial/Test-InstallerDecisions.ps1) >>>
function Test-InteractiveSession {
    # Prompts are only possible in a real interactive console: not
    # under -WhatIf, not with redirected input (pipes, CI, scheduled
    # runs). Non-interactive runs keep the report-only behaviour.
    if ($script:DryRun) { return $false }
    if (-not [Environment]::UserInteractive) { return $false }
    if ([Console]::IsInputRedirected) { return $false }
    return $true
}

function Resolve-InstallDecision([bool]$SwitchValue, $RememberedValue, [string]$Question) {
    # One-command install (INSTALL_FIXLIST #3): an explicit switch
    # always wins; a remembered answer (persisted in
    # studio.local.json by a previous run) wins next; otherwise the
    # user is asked ONCE, interactively. Returns
    # [pscustomobject]@{ Value; Asked } -- callers persist Value only
    # when the decision was actually made (switch, memory, or an
    # answered prompt), never for the non-interactive default.
    if ($SwitchValue) { return [pscustomobject]@{ Value = $true; Asked = $false } }
    if ($null -ne $RememberedValue) { return [pscustomobject]@{ Value = [bool]$RememberedValue; Asked = $false } }
    if (-not (Test-InteractiveSession)) { return [pscustomobject]@{ Value = $false; Asked = $false } }
    $answer = Read-Host "$Question [Y/n]"
    $value = (-not $answer) -or ($answer -match '^(y|yes)$')
    return [pscustomobject]@{ Value = $value; Asked = $true }
}
# <<< install-decision functions <<<
function Join-Many([string[]]$Parts) { return [IO.Path]::Combine($Parts) }
function Test-File([string]$Path) { return (Test-Path -LiteralPath $Path -PathType Leaf) }
function Test-Dir([string]$Path) { return (Test-Path -LiteralPath $Path -PathType Container) }

function New-Dir([string]$Path) {
    if (Test-Dir $Path) { return }
    if ($script:DryRun) { Write-Info "[WhatIf] Would create directory $Path"; return }
    New-Item -ItemType Directory -Path $Path -Force | Out-Null
}

function Get-ToolVersion([string]$Name, [string[]]$VersionArgs) {
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if (-not $cmd) { return $null }
    # Via Invoke-Probe: a version probe must never terminate the
    # install, and stderr noise from a working tool must not be
    # mistaken for a failed probe (the old 2>&1 + try/catch reported
    # '(present, version probe failed)' for healthy tools under
    # $ErrorActionPreference='Stop').
    $probe = Invoke-Probe $cmd.Source $VersionArgs
    if ($probe.Code -eq -1) { return '(present, version probe failed)' }
    if ($probe.Code -ne 0) { return $null }
    if ($probe.Output) { return ([string]$probe.Output).Trim() }
    return '(present)'
}

function Invoke-External([string]$File, [string[]]$Arguments, [string]$What) {
    if ($script:DryRun) { Write-Info "[WhatIf] Would run: $File $($Arguments -join ' ')"; return 0 }
    Write-Info "Running: $What"
    & $File @Arguments | Out-Host
    $code = $LASTEXITCODE
    if ($null -eq $code) { $code = 0 }
    return $code
}

# Download with curl.exe (built into Windows 10/11) so interrupted transfers
# resume via -C -. The archive is only moved into place after its SHA256
# matches the pinned value; a mismatched existing file is renamed aside,
# never deleted.
function Get-PinnedFile([string]$Url, [string]$Sha256, [string]$DestFile) {
    if (Test-File $DestFile) {
        $have = (Get-FileHash -LiteralPath $DestFile -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($have -eq $Sha256) { Write-Info "Already downloaded and verified: $DestFile"; return $true }
        $aside = "$DestFile.mismatch-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
        Write-Warn "Existing $DestFile has wrong SHA256; keeping it as $aside and re-downloading."
        if (-not $script:DryRun) { Move-Item -LiteralPath $DestFile -Destination $aside }
    }
    if ($script:DryRun) { Write-Info "[WhatIf] Would download $Url -> $DestFile (SHA256 $Sha256)"; return $true }
    New-Dir (Split-Path -Parent $DestFile)
    $partial = "$DestFile.partial"
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) {
        & $curl.Source -L --fail --retry 3 -C - -o $partial $Url | Out-Host
        if ($LASTEXITCODE -ne 0) { Write-Fail "Download failed (curl exit $LASTEXITCODE): $Url -- partial kept at $partial, re-run to resume."; return $false }
    } else {
        Write-Warn 'curl.exe not found; falling back to Invoke-WebRequest (no resume).'
        Invoke-WebRequest -Uri $Url -OutFile $partial -UseBasicParsing
    }
    $got = (Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($got -ne $Sha256) {
        Write-Fail "SHA256 mismatch for $Url`n     expected $Sha256`n     got      $got`n     File kept unextracted at $partial. Do not use it; investigate before re-running."
        return $false
    }
    Move-Item -LiteralPath $partial -Destination $DestFile -Force
    Write-Info "Downloaded and SHA256-verified: $DestFile"
    return $true
}

# Extract a verified zip to a staging folder, then copy only files that do
# not already exist at the target (robocopy /XC /XN /XO). Nothing existing
# is overwritten or deleted.
function Expand-PinnedZip([string]$ZipFile, [string]$StagingDir, [string]$SourceSubDir, [string]$TargetDir, [string]$MarkerFile) {
    if ($MarkerFile -and (Test-File (Join-Many @($TargetDir, $MarkerFile)))) {
        Write-Info "Already present: $(Join-Many @($TargetDir, $MarkerFile))"; return $true
    }
    if ($script:DryRun) { Write-Info "[WhatIf] Would extract $ZipFile and copy new files into $TargetDir"; return $true }
    if (-not (Test-Dir $StagingDir)) {
        New-Dir $StagingDir
        Expand-Archive -LiteralPath $ZipFile -DestinationPath $StagingDir -Force
    }
    $source = if ($SourceSubDir) { Join-Many @($StagingDir, $SourceSubDir) } else { $StagingDir }
    if ($MarkerFile -and -not (Test-File (Join-Many @($source, $MarkerFile)))) {
        # Archive layout differs from expectation (e.g. nested top folder):
        # find the marker's folder and copy from there.
        $found = Get-ChildItem -LiteralPath $StagingDir -Recurse -Filter $MarkerFile -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $found) { Write-Fail "$MarkerFile not found inside $ZipFile (looked in $StagingDir). Extract manually into $TargetDir."; return $false }
        $source = $found.DirectoryName
    }
    New-Dir $TargetDir
    & robocopy.exe $source $TargetDir /E /XC /XN /XO /NFL /NDL /NJH /NJS | Out-Null
    if ($LASTEXITCODE -ge 8) { Write-Fail "robocopy into $TargetDir failed (exit $LASTEXITCODE)."; return $false }
    if ($MarkerFile -and -not (Test-File (Join-Many @($TargetDir, $MarkerFile)))) {
        Write-Fail "$MarkerFile still missing in $TargetDir after extraction."; return $false
    }
    Write-Info "Installed into $TargetDir"
    return $true
}

# >>> voice-runtime functions (extracted by freevideo-trial/Test-InstallerVoiceProvisioning.ps1) >>>
function Get-VoiceVenvPython([string]$MediaRuntime) {
    # The interpreter voice_studio.py launches for voice_job.py:
    # media-runtime\voice\.venv\Scripts\python.exe (the studio.local.json
    # voicePython path is built from the same tail in the config write).
    return [IO.Path]::Combine($MediaRuntime, 'voice', '.venv', 'Scripts', 'python.exe')
}

function Test-VoiceRuntimePresent([string]$VoicePython) {
    # Voice is usable when the venv interpreter imports the packages
    # voice_job.py needs from qwen-tts' stack. Probes go through
    # PR #25's Test-PythonImport, which can never terminate the
    # installer: a missing package is the answer "absent", not an error.
    if (-not (Test-PythonImport $VoicePython 'qwen_tts')) { return $false }
    if (-not (Test-PythonImport $VoicePython 'soundfile')) { return $false }
    return $true
}

function Get-VoiceTorchStackArgs {
    # The pinned CUDA torch stack for the voice venv, mirroring
    # studio_training.py's TORCH_STACK / TORCH_INDEX exactly: the
    # same torch==2.9.1 / torchaudio==2.9.1 line that
    # requirements-voice.txt pins, but installed from the PyTorch
    # CUDA index. A plain PyPI resolve can land the CPU-only
    # wheel, which imports fine and then dies inside the first
    # voice job with "Torch not compiled with CUDA enabled"
    # (verified live 2026-12-24). Training installs its stack
    # AFTER its requirements for the same reason (INSTALL_FIXLIST
    # #14); the voice section below does the same.
    return @('--index-url', 'https://download.pytorch.org/whl/cu126', 'torch==2.9.1', 'torchaudio==2.9.1')
}

function Test-VoiceTorchCuda([string]$VoicePython) {
    # True only when the voice venv's torch imports AND reports a
    # usable CUDA device. The probe goes through Invoke-Probe, so
    # a missing or broken torch is the answer "not CUDA-ready",
    # never an installer error. Callers gate this on a GPU
    # actually being present ($nvidia): on a GPU-less machine a
    # CPU torch is the correct build and this is not consulted.
    $probe = Invoke-Probe $VoicePython @('-c', 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)')
    return ($probe.Code -eq 0)
}

function Install-VoiceTorchStack([string]$VoicePython, [bool]$HasGpu) {
    # Installs the pinned CUDA torch stack (Get-VoiceTorchStackArgs)
    # and judges the result FUNCTIONALLY, never by pip's exit code:
    # pip calls a version pin "already satisfied" without regard to
    # which index the installed build came from, so at the PR #62
    # deployment a CPU-only torch==2.9.1 already in the venv made
    # this step a no-op, voice reported DEGRADED, and only a manual
    # force-reinstall repaired it. The pattern, here and anywhere
    # a pin carries a functional requirement:
    #   * functionally satisfied already -> no pip run at all;
    #   * a torch is present but fails the functional check ->
    #     the pin is satisfied by the wrong flavor:
    #     --force-reinstall, the only pip mode that replaces a
    #     same-version build instead of reporting it satisfied;
    #   * no torch present -> a plain install cannot no-op.
    # The return value is the post-install functional check on GPU
    # machines (a still-CPU result is $false, never a silent pass);
    # on GPU-less machines a CPU torch is the correct build and a
    # clean pip exit is the whole contract.
    if ($HasGpu -and (Test-VoiceTorchCuda $VoicePython)) { return $true }
    $stackArgs = @('-m', 'pip', 'install', '--disable-pip-version-check')
    if ($HasGpu -and (Test-PythonImport $VoicePython 'torch')) { $stackArgs += '--force-reinstall' }
    $stackArgs += Get-VoiceTorchStackArgs
    $code = Invoke-External $VoicePython $stackArgs 'pip install voice CUDA torch stack'
    if ($code -ne 0) { return $false }
    return ((-not $HasGpu) -or (Test-VoiceTorchCuda $VoicePython))
}

function Expand-PinnedTarGz([string]$TarFile, [string]$StagingDir, [string]$SourceSubDir, [string]$TargetDir, [string]$MarkerFile) {
    # tar.gz sibling of Expand-PinnedZip (python-build-standalone ships
    # .tar.gz): extract once with the Windows-bundled tar.exe, then copy
    # only files that do not already exist at the target. Nothing
    # existing is overwritten or deleted.
    if ($MarkerFile -and (Test-File (Join-Many @($TargetDir, $MarkerFile)))) {
        Write-Info "Already present: $(Join-Many @($TargetDir, $MarkerFile))"; return $true
    }
    if ($script:DryRun) { Write-Info "[WhatIf] Would extract $TarFile and copy new files into $TargetDir"; return $true }
    if (-not (Test-Dir $StagingDir)) {
        New-Dir $StagingDir
        & tar.exe -xzf $TarFile -C $StagingDir | Out-Host
        if ($LASTEXITCODE -ne 0) { Write-Fail "tar extraction of $TarFile failed (exit $LASTEXITCODE)."; return $false }
    }
    $source = if ($SourceSubDir) { Join-Many @($StagingDir, $SourceSubDir) } else { $StagingDir }
    if ($MarkerFile -and -not (Test-File (Join-Many @($source, $MarkerFile)))) {
        $found = Get-ChildItem -LiteralPath $StagingDir -Recurse -Filter $MarkerFile -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $found) { Write-Fail "$MarkerFile not found inside $TarFile (looked in $StagingDir). Extract manually into $TargetDir."; return $false }
        $source = $found.DirectoryName
    }
    New-Dir $TargetDir
    & robocopy.exe $source $TargetDir /E /XC /XN /XO /NFL /NDL /NJH /NJS | Out-Null
    if ($LASTEXITCODE -ge 8) { Write-Fail "robocopy into $TargetDir failed (exit $LASTEXITCODE)."; return $false }
    if ($MarkerFile -and -not (Test-File (Join-Many @($TargetDir, $MarkerFile)))) {
        Write-Fail "$MarkerFile still missing in $TargetDir after extraction."
        return $false
    }
    Write-Info "Installed into $TargetDir"
    return $true
}

function Install-VoicePython {
    # Provisions media-runtime\python311 from the pinned
    # python-build-standalone download. Returns $false on any failure;
    # the caller degrades voice only.
    $target = Join-Many @($MediaRuntime, 'python311')
    if (Test-File (Join-Many @($target, 'python.exe'))) {
        Write-Info "Voice Python already present: $(Join-Many @($target, 'python.exe'))"
        return $true
    }
    $archive = Join-Many @($DownloadDir, $script:VoicePythonFile)
    if (-not (Get-PinnedFile $script:VoicePythonUrl $script:VoicePythonSha256 $archive)) { return $false }
    return (Expand-PinnedTarGz $archive (Join-Many @($ExtractDir, 'voice-python311')) 'python' $target 'python.exe')
}
# <<< voice-runtime functions <<<

# --- Resolve roots ----------------------------------------------------------
$RepoRoot = $PSScriptRoot
$ConfigPath = Join-Many @($RepoRoot, 'studio.local.json')
$ExistingConfig = $null
if (Test-File $ConfigPath) {
    try { $ExistingConfig = Get-Content -LiteralPath $ConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json }
    catch { Write-Warn "studio.local.json exists but is not valid JSON; it will be backed up and rewritten." }
}
$script:DataRootGiven = [bool]$DataRoot
# Library root (PR #22's own config key): env > config > sibling
# AiStudioMedia folder. It is the media archive only -- never the
# engine data root (INSTALL_FIXLIST #11).
$LibraryRoot = $null
if ($env:STUDIO_LIBRARY_ROOT) { $LibraryRoot = $env:STUDIO_LIBRARY_ROOT }
elseif ($ExistingConfig -and $ExistingConfig.PSObject.Properties['library_root']) { $LibraryRoot = [string]$ExistingConfig.library_root }
elseif ($ExistingConfig -and $ExistingConfig.PSObject.Properties['libraryRoot']) { $LibraryRoot = [string]$ExistingConfig.libraryRoot }
else { $LibraryRoot = Join-Many @((Split-Path $RepoRoot -Parent), 'AiStudioMedia') }
$script:LibraryRoot = [IO.Path]::GetFullPath($LibraryRoot)
$script:RememberedInstallPrereqs = $null
$script:RememberedAcceptLicenses = $null
if ($ExistingConfig -and $ExistingConfig.PSObject.Properties['installer']) {
    $prefs = $ExistingConfig.installer
    if ($prefs.PSObject.Properties['installPrereqs']) { $script:RememberedInstallPrereqs = [bool]$prefs.installPrereqs }
    if ($prefs.PSObject.Properties['acceptModelLicenses']) { $script:RememberedAcceptLicenses = [bool]$prefs.acceptModelLicenses }
}
if ($LegacyLayout) {
    $DataRoot = 'D:\LEXI_App'
} elseif (-not $DataRoot -and $ExistingConfig -and $ExistingConfig.PSObject.Properties['dataRoot']) {
    $DataRoot = [string]$ExistingConfig.dataRoot
    $script:DataRootFromConfig = $true
} elseif (-not $DataRoot -and $ExistingConfig -and $ExistingConfig.PSObject.Properties['data_root']) {
    # studio_config.py accepts the snake_case twin; a config that
    # only pins data_root must not be read as 'no remembered root'
    # (its paths.* would then reconcile against the wrong base).
    $DataRoot = [string]$ExistingConfig.data_root
    $script:DataRootFromConfig = $true
} elseif (-not $DataRoot) {
    $DataRoot = Join-Many @($RepoRoot, 'data')  # <clone>\data: engine data under the app; the media library is the sibling AiStudioMedia folder
}
$DataRoot = [IO.Path]::GetFullPath($DataRoot)
# --- Library/data separation migration (INSTALL_FIXLIST #11) -----------------
# A first-generation clean install could inherit a CONFLATED root
# from studio.local.json: one folder (the sibling AiStudioMedia)
# acting as both data root and library root, engine trees and media
# side by side. Separate it before anything else runs: the engine
# trees move to <clone>\data (same drive, so renames, not copies),
# library\ and library.db stay behind, and the rest of this
# installer (config write, junction repair) repoints everything at
# the new root. Verified before proceeding; a failed move deletes
# nothing and the next run resumes the separation.
if (-not $script:DataRootGiven -and -not $LegacyLayout) {
    $conflatedTrees = @(Get-ConflatedLayout $DataRoot $script:LibraryRoot)
    if ($conflatedTrees.Count -gt 0) {
        $newDataRoot = Join-Many @($RepoRoot, 'data')
        Write-Step 'Separating the media library from the engine data root'
        Write-Info "Conflated layout: $DataRoot holds the library AND the engine trees ($($conflatedTrees -join ', '))."
        Write-Info "Engine trees move to $newDataRoot; library\ and library.db stay in $($script:LibraryRoot)."
        if ($script:DryRun) {
            Write-Info '[WhatIf] Would move the engine trees and continue with the separated layout; nothing moved.'
        } else {
            New-Dir $newDataRoot
            $moveFailed = $false
            foreach ($tree in $conflatedTrees) {
                # Defense in depth (item #12): an empty detection
                # entry means "nothing to migrate" -- never let one
                # reach [IO.Path]::Combine.
                if ([string]::IsNullOrWhiteSpace($tree)) { continue }
                $src = Join-Many @($DataRoot, $tree)
                $dst = Join-Many @($newDataRoot, $tree)
                if (Test-Path -LiteralPath $dst) {
                    Write-Fail "Migration target already exists: $dst -- not overwriting it. Move it aside yourself, then re-run."
                    $moveFailed = $true
                    continue
                }
                try { Move-Item -LiteralPath $src -Destination $dst }
                catch { Write-Fail "Moving $src to $dst failed: $($_.Exception.Message)"; $moveFailed = $true }
            }
            if ($moveFailed) { throw 'Library/data separation failed (see above). Nothing was deleted; fix the named problem and re-run -- the separation resumes where it stopped.' }
            if (-not (Test-SeparatedLayout $newDataRoot $script:LibraryRoot $conflatedTrees)) {
                throw 'Library/data separation could not be verified: a moved tree is missing from the new data root or still present in the library root. Nothing was deleted; inspect both roots and re-run.'
            }
            Write-Info 'Separation verified: engine trees under the new data root; the library is untouched.'
            # The moved trees still name the OLD root inside their
            # own text configs (venv homes, engine state JSON);
            # left alone, every moved runtime resolves to the
            # retired root (INSTALL_FIXLIST #13). Repair in place.
            foreach ($tree in $conflatedTrees) {
                if ([string]::IsNullOrWhiteSpace($tree)) { continue }
                $repaired = @(Repair-MovedTreePaths (Join-Many @($newDataRoot, $tree)) $DataRoot $newDataRoot)
                if ($repaired.Count -gt 0) { Write-Info "Repaired $($repaired.Count) file(s) under $tree that still named the old root ($DataRoot)." }
            }
            $DataRoot = $newDataRoot
            $script:DataRootFromConfig = $false
        }
    }
}
# --- Moved-tree path validation (INSTALL_FIXLIST #14) ------------------------
# The #13 repair above runs when THIS installer moves a tree.
# Trees moved before it existed are invisible to it: the
# lora-training venv was created pre-separation, kept a stale
# pyvenv.cfg home through the #34 migration, and the trainer
# died with exit 103 on an ordinary day. Validate on every run
# instead (Update-Studio.ps1 re-runs this script, so ordinary
# updates get the pass too): discover stale data roots from
# dangling venv homes under the data root and repair them in
# place. A no-op on a healthy layout.
if (-not $script:DryRun) {
    $knownTrees = @('freevideo-trial', 'media-runtime', 'media-workspaces', 'conversation-engine', 'downloads')
    $staleRepaired = @(Repair-StaleTreePaths $DataRoot $knownTrees)
    if ($staleRepaired.Count -gt 0) {
        Write-Info "Repaired $($staleRepaired.Count) file(s) under $DataRoot that still named a retired data root."
    }
}
$InPlace = ($DataRoot.TrimEnd('\') -ieq $RepoRoot.TrimEnd('\'))
$DownloadDir = Join-Many @($DataRoot, 'downloads')
$ExtractDir = Join-Many @($DownloadDir, 'extract')

Write-Host 'AiMediaStudio installer' -ForegroundColor Green
Write-Info "Clone (code):  $RepoRoot"
Write-Info "Data root:     $DataRoot$(if ($LegacyLayout) { ' (legacy layout)' } elseif ($InPlace) { ' (in-place)' })"
if ($script:DryRun) { Write-Info 'Dry run (-WhatIf): nothing will be changed.' }
if ($env:OS -ne 'Windows_NT' -or -not [Environment]::Is64BitOperatingSystem) {
    throw 'AiMediaStudio requires native Windows x64.'
}
if (-not (Test-File (Join-Many @($RepoRoot, 'freevideo-trial', 'studio.py')))) {
    throw "Run this from the AiMediaStudio clone root; freevideo-trial\studio.py not found under $RepoRoot."
}

# --- Prerequisites (report; install only with -InstallPrereqs) --------------
Write-Step 'Checking prerequisites'
$prereqs = @(
    @{ Name = 'Git';        Cmd = 'git';    Args = @('--version');       Winget = 'Git.Git';             Needed = 'cloning/updating (Update-Studio.ps1)' },
    @{ Name = 'Node.js';    Cmd = 'node';   Args = @('--version');       Winget = 'OpenJS.NodeJS.LTS';   Needed = 'writing/chat worker (a pinned local copy is also provisioned below)' }
)
$prereqResults = @()
foreach ($p in $prereqs) {
    $prereqResults += [pscustomobject]@{ P = $p; Version = (Get-ToolVersion $p.Cmd $p.Args) }
}
$missingPrereqs = @($prereqResults | Where-Object { -not $_.Version })
$script:EffectiveInstallPrereqs = [bool]$InstallPrereqs
if ($InstallPrereqs) {
    $script:PrefsInstallPrereqs = $true
} elseif ($missingPrereqs.Count -gt 0) {
    $names = ($missingPrereqs | ForEach-Object { $_.P.Name }) -join ', '
    $decision = Resolve-InstallDecision $false $script:RememberedInstallPrereqs "Some prerequisites are missing ($names). Install them now with winget?"
    $script:EffectiveInstallPrereqs = $decision.Value
    if ($decision.Asked -or $null -ne $script:RememberedInstallPrereqs) { $script:PrefsInstallPrereqs = $decision.Value }
}
foreach ($entry in $prereqResults) {
    $p = $entry.P
    $version = $entry.Version
    if ($version) {
        Write-Info "$($p.Name): $version"
    } elseif ($script:EffectiveInstallPrereqs) {
        $winget = Get-Command winget.exe -ErrorAction SilentlyContinue
        if (-not $winget) { Write-Fail "$($p.Name) is missing and winget.exe was not found. Install $($p.Name) manually, then re-run."; continue }
        $code = Invoke-External $winget.Source @('install', '-e', '--id', $p.Winget, '--accept-source-agreements', '--accept-package-agreements') "winget install $($p.Winget)"
        if ($code -ne 0) { Write-Fail "winget install $($p.Winget) exited $code. Install $($p.Name) manually, then re-run." }
        else { Write-Warn "$($p.Name) installed via winget; open a new terminal so PATH refreshes before relying on it." }
    } elseif ($p.Cmd -eq 'node' -and -not $SkipRuntimes) {
        # Not a problem: Install-Node provisions a pinned local copy below,
        # and studio_chat.py resolves it. Only warn if runtimes are skipped.
        Write-Info 'Node.js not on PATH; a pinned local copy will be provisioned below (no system install needed).'
    } else {
        Write-Warn "$($p.Name) not found ($($p.Needed)). Install it yourself with:  winget install -e --id $($p.Winget)   (or re-run with -InstallPrereqs)"
    }
}
# Python is resolved the way FreeVideo setup resolves it (see
# Resolve-PythonInterpreter in the probe functions): report the
# interpreter setup will actually use, and pin it via
# FREEVIDEO_PYTHON -- which freevideo.ps1 checks first -- so the
# report and the run can never drift apart again.
$python = Resolve-PythonInterpreter
if ($python) {
    Write-Info "Python: $($python.Version) ($($python.Path), via $($python.Via)) -- FreeVideo setup will use this interpreter"
    $env:FREEVIDEO_PYTHON = $python.Path
} elseif ($script:EffectiveInstallPrereqs) {
    $winget = Get-Command winget.exe -ErrorAction SilentlyContinue
    if (-not $winget) {
        Write-Warn 'Python not found and winget.exe was not found. FreeVideo setup bootstraps its own pinned Python 3.12.3 if absent; install Python 3.12 manually only if that fails.'
    } else {
        $code = Invoke-External $winget.Source @('install', '-e', '--id', 'Python.Python.3.12', '--accept-source-agreements', '--accept-package-agreements') 'winget install Python.Python.3.12'
        if ($code -ne 0) { Write-Warn "winget install Python.Python.3.12 exited $code. FreeVideo setup bootstraps its own pinned Python 3.12.3 if absent." }
        else { Write-Warn 'Python 3.12 installed via winget; open a new terminal so PATH refreshes before relying on it.' }
    }
} else {
    Write-Warn "Python not found (optional: FreeVideo setup bootstraps its own pinned Python 3.12.3 if absent). Install it yourself with:  winget install -e --id Python.Python.3.12   (or re-run with -InstallPrereqs)"
}
# Model-license acceptance is decided here, once, so it can be
# remembered in studio.local.json below; the engine section just
# consumes $script:EffectiveAcceptLicenses.
$script:EffectiveAcceptLicenses = [bool]$AcceptModelLicenses
if ($AcceptModelLicenses) {
    $script:PrefsAcceptLicenses = $true
} elseif (-not $SkipEngine) {
    $decision = Resolve-InstallDecision $false $script:RememberedAcceptLicenses 'FreeVideo setup downloads models under their licenses. Accept the model licenses now so setup runs unattended? (No = review them interactively inside setup instead)'
    $script:EffectiveAcceptLicenses = $decision.Value
    if ($decision.Asked -or $null -ne $script:RememberedAcceptLicenses) { $script:PrefsAcceptLicenses = $decision.Value }
}
# nvidia-smi is often installed but not on PATH: probe the driver locations
# before warning (System32 on current drivers, NVSMI folder on older ones).
$nvidia = Get-ToolVersion 'nvidia-smi' @('--query-gpu=name,memory.total', '--format=csv,noheader')
if (-not $nvidia) {
    foreach ($candidate in @(
        (Join-Many @($env:SystemRoot, 'System32', 'nvidia-smi.exe')),
        'C:\Windows\System32\nvidia-smi.exe',
        'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe')) {
        if (-not (Test-File $candidate)) { continue }
        $probe = Invoke-Probe $candidate @('--query-gpu=name,memory.total', '--format=csv,noheader')
        if ($probe.Code -eq 0 -and $probe.Output) { $nvidia = ([string]$probe.Output).Trim(); break }
    }
}
if ($nvidia) { Write-Info "GPU: $nvidia" }
else { Write-Warn 'nvidia-smi not found on PATH or in the usual driver locations. Video/image generation needs an NVIDIA GPU (~8 GB VRAM minimum) and current driver; install the driver from nvidia.com.' }

# --- Disk budget ------------------------------------------------------------
# Fresh full install, approximate: FreeVideo engine env + prepared video pack
# ~35 GB, image pack 16.1 GiB, Hermes 4.9 GB, Electron/FFmpeg/Node/llama.cpp
# ~1 GB, caches/temp headroom ~15 GB. Voice packs and optional catalog models
# (downloaded in-app) are extra. See INSTALL.md for the table.
Write-Step 'Checking disk space'
$runtimeProbe = Join-Many @($DataRoot, 'freevideo-trial', 'runtime', 'envs', 'unified', 'Scripts', 'python.exe')
$imageProbe = Join-Many @($DataRoot, 'freevideo-trial', 'runtime', 'models', 'vdn', 'image_gen')
$neededGB = 15  # caches/temp/headroom
if (-not $SkipEngine -and -not (Test-File $runtimeProbe)) { $neededGB += 35 }
if (-not $SkipImageModel -and -not (Test-Dir $imageProbe)) { $neededGB += 17 }
if (-not $SkipHermes) { $neededGB += 5 }
if (-not $SkipRuntimes) { $neededGB += 2 }
$driveRoot = [IO.Path]::GetPathRoot($DataRoot)
$drive = New-Object IO.DriveInfo($driveRoot)
$freeGB = [math]::Round($drive.AvailableFreeSpace / 1GB, 1)
Write-Info "Data drive $driveRoot has $freeGB GB free; estimated additional need ~$neededGB GB (full fresh install budget ~75 GB; see INSTALL.md)."
if ($freeGB -lt $neededGB) {
    throw "Not enough free space on $driveRoot ($freeGB GB free, ~$neededGB GB estimated). Free space, pick another -DataRoot, or skip components (-SkipImageModel / -SkipEngine), then re-run. Nothing was changed."
} elseif ($freeGB -lt ($neededGB + 20)) {
    Write-Warn "Free space is workable but tight; model downloads in-app and generation output will need more."
}

# --- Validate existing studio.local.json paths --------------------------------
# A config written by an older install can pin every path at a data root
# that has since been deleted or replaced. The backend trusts this file
# over the junctions, so a dead pointer here bricks startup behind a
# misleading "run the migration" error. Detect dead pointers up front:
# paths that exist are respected exactly as configured; dead ones with a
# counterpart under the effective data root are rewritten by the config
# write below (which preserves other keys and keeps a timestamped .bak),
# with each repair logged loudly; dead ones with no counterpart are named
# in the final summary instead of being silently guessed at.
if ($ExistingConfig) {
    Write-Step 'Validating studio.local.json paths'
    $oldConfigRoot = if ($ExistingConfig.PSObject.Properties['dataRoot']) { [string]$ExistingConfig.dataRoot } else { $null }
    $foundDead = $false
    # The top-level root itself (INSTALL_FIXLIST #13): when it
    # names somewhere other than the effective data root, say so
    # by name -- the config write below overwrites both keys with
    # the effective root, and a silent flip here is how a retired
    # root kept governing installs while paths.* were repaired.
    foreach ($verdict in @(Get-DataRootReconciliation $ExistingConfig $DataRoot)) {
        if ($verdict.Action -eq 'reconcile') {
            Write-Warn "studio.local.json '$($verdict.Key)' names '$($verdict.Configured)' but the effective data root is '$DataRoot'; the rewritten config will reconcile it to the effective data root."
            $foundDead = $true
        }
    }
    foreach ($entry in @(Get-ConfigPathEntries $ExistingConfig)) {
        switch (Get-ConfigPathAction $entry.Path $oldConfigRoot $DataRoot) {
            'repair' {
                $counterpart = Get-DeadPathCounterpart $entry.Path $oldConfigRoot $DataRoot
                Write-Warn "studio.local.json '$($entry.Key)' points at missing '$($entry.Path)'; it will be rewritten to '$counterpart' under the effective data root."
                $foundDead = $true
            }
            'dead' {
                Add-Degraded "studio.local.json path '$($entry.Key)'" "'$($entry.Path)' does not exist and no counterpart exists under $DataRoot; the rewritten config will use the effective layout. If your data lives elsewhere, re-run with -DataRoot <path>."
                $foundDead = $true
            }
        }
    }
    if (-not $foundDead) { Write-Info 'No dead path pointers found in studio.local.json.' }
}
if ($script:DataRootFromConfig -and -not (Test-Path -LiteralPath $DataRoot)) {
    Write-Warn "The data root named by studio.local.json ($DataRoot) does not exist; it will be created empty. If your existing Studio data lives somewhere else, stop now and re-run with -DataRoot <path> instead."
}

# --- Data root + junctions into the clone -----------------------------------
Write-Step 'Preparing data root and layout'
New-Dir $DataRoot
# Clone-relative path -> data-root-relative path. Current Studio code resolves
# these in-tree; junctions bridge code and data without moving anything.
$layout = [ordered]@{
    'media-workspaces'           = 'media-workspaces'
    'media-runtime'              = 'media-runtime'
    'freevideo-trial\runtime'    = 'freevideo-trial\runtime'
    'freevideo-trial\studio-data' = 'freevideo-trial\studio-data'
    'conversation-engine\models' = 'conversation-engine\models'
    'conversation-engine\runtime' = 'conversation-engine\runtime'
}
$effective = @{}
foreach ($rel in $layout.Keys) {
    $clonePath = Join-Many @($RepoRoot, $rel)
    $dataPath = Join-Many @($DataRoot, $layout[$rel])
    if ($InPlace) { New-Dir $clonePath; $effective[$rel] = $clonePath; continue }
    $dataExisted = Test-Dir $dataPath
    New-Dir $dataPath
    $item = Get-Item -LiteralPath $clonePath -Force -ErrorAction SilentlyContinue
    if (-not $item) {
        if ($script:DryRun) {
            Write-Info "[WhatIf] Would create junction $clonePath -> $dataPath"
        } else {
            New-Item -ItemType Junction -Path $clonePath -Target $dataPath | Out-Null
            Write-Info "Junction: $rel -> $dataPath"
        }
        $effective[$rel] = $dataPath
    } elseif ($item.LinkType -eq 'Junction') {
        $target = @($item.Target)[0]
        switch (Get-JunctionAction $target $dataPath $dataExisted) {
            'correct' {
                Write-Info "Junction already correct: $rel"
                $effective[$rel] = $dataPath
            }
            'respect' {
                Write-Warn "$clonePath is a junction to '$target', not '$dataPath'. Leaving it untouched and using the existing target for this component. Remove the junction yourself if you want it repointed."
                $effective[$rel] = $target
            }
            'repoint' {
                # The old target is GONE (deleted/moved install) and the
                # expected target under the effective data root holds the
                # data. Repointing the junction deletes nothing: the link
                # is replaced, the dead target stays dead either way.
                if ($script:DryRun) {
                    Write-Info "[WhatIf] Would repair junction $clonePath (dead target '$target') -> $dataPath"
                } else {
                    $item.Delete()
                    New-Item -ItemType Junction -Path $clonePath -Target $dataPath | Out-Null
                    Write-Warn "REPAIRED junction $rel`: old target '$target' no longer exists; repointed to $dataPath, where this install's data lives."
                }
                $effective[$rel] = $dataPath
            }
            'repoint-empty' {
                if ($script:DryRun) {
                    Write-Info "[WhatIf] Would repoint junction $clonePath (dead target '$target') -> $dataPath (empty)"
                } else {
                    $item.Delete()
                    New-Item -ItemType Junction -Path $clonePath -Target $dataPath | Out-Null
                }
                Add-Degraded "Layout junction $rel" "Old target '$target' no longer exists and nothing was found at $dataPath either; the junction now points at $dataPath (empty). If your data lived under '$target', restore it and re-run."
                $effective[$rel] = $dataPath
            }
        }
    } else {
        Write-Warn "$clonePath already exists as a real directory; using it in place (nothing moved or deleted). Its contents will not live under the data root."
        $effective[$rel] = $clonePath
    }
}
$RuntimeRoot   = $effective['freevideo-trial\runtime']
$MediaRuntime  = $effective['media-runtime']
$ConvModels    = $effective['conversation-engine\models']
$ConvRuntime   = $effective['conversation-engine\runtime']
$Workspaces    = $effective['media-workspaces']
foreach ($sub in @('freevideo-trial\bootstrap', 'freevideo-trial\cache', 'freevideo-trial\tmp',
                   'freevideo-trial\logs', 'freevideo-trial\config', 'downloads')) {
    New-Dir (Join-Many @($DataRoot, $sub))
}
New-Dir (Join-Many @($RepoRoot, 'freevideo-trial', 'logs'))  # Start-Studio.ps1 redirects here

# StudioHub refuses to start without media-workspaces\migration.json
# state=complete. Seed it only for a genuinely fresh (empty) workspaces root;
# existing data without it may have a real migration pending -- never fake it.
$migrationFile = Join-Many @($Workspaces, 'migration.json')
if (Test-File $migrationFile) {
    Write-Info 'media-workspaces\migration.json already present.'
} elseif ((Test-File (Join-Many @($Workspaces, 'catalog.sqlite'))) -or
          (Test-File (Join-Many @($Workspaces, 'free-work', 'workspace.json')))) {
    Write-Warn "Existing workspace data found but no migration.json. Not seeding it: run maintenance/migrate_workspaces.py while Studio is idle (see STUDIO.md), then start Studio."
} elseif ($script:DryRun) {
    Write-Info "[WhatIf] Would seed fresh-install $migrationFile ({state: complete})"
} else {
    [IO.File]::WriteAllText($migrationFile, '{"state":"complete"}' + "`n", (New-Object Text.UTF8Encoding($false)))
    Write-Info 'Seeded fresh-install media-workspaces\migration.json.'
}

# --- studio.local.json -------------------------------------------------------
# Read by freevideo-trial/studio_config.py (env > this file > legacy > fresh
# default). The junctions above additionally keep not-yet-relocated code
# (voice/pdf/conversation paths) working in the same layout.
Write-Step 'Writing studio.local.json'
$config = [ordered]@{}
if ($ExistingConfig) {
    foreach ($prop in $ExistingConfig.PSObject.Properties) { $config[$prop.Name] = $prop.Value }
}
$config['version'] = 1
$config['dataRoot'] = $DataRoot
$config['legacyLayout'] = [bool]$LegacyLayout
$config['libraryRoot'] = $script:LibraryRoot
$config['library_root'] = $script:LibraryRoot
$installerPrefs = [ordered]@{}
if ($null -ne $script:PrefsInstallPrereqs) { $installerPrefs['installPrereqs'] = [bool]$script:PrefsInstallPrereqs }
if ($null -ne $script:PrefsAcceptLicenses) { $installerPrefs['acceptModelLicenses'] = [bool]$script:PrefsAcceptLicenses }
if ($installerPrefs.Count -gt 0) { $config['installer'] = $installerPrefs }
elseif ($ExistingConfig -and $ExistingConfig.PSObject.Properties['installer']) { $config['installer'] = $ExistingConfig.installer }
$config['paths'] = [ordered]@{
    workspaces       = $Workspaces
    mediaRuntime     = $MediaRuntime
    freevideoRuntime = $RuntimeRoot
    studioData       = $effective['freevideo-trial\studio-data']
    conversationModels  = $ConvModels
    conversationRuntime = $ConvRuntime
    electron = Join-Many @($MediaRuntime, 'electron', 'electron.exe')
    ffmpeg   = Join-Many @($MediaRuntime, 'ffmpeg', 'ffmpeg.exe')
    node     = Join-Many @($MediaRuntime, 'node', 'node.exe')
    voicePython = Join-Many @($MediaRuntime, 'voice', '.venv', 'Scripts', 'python.exe')
}
# snake_case duplicates: freevideo-trial/studio_config.py accepts both.
$config['data_root'] = $DataRoot
$config['runtime_root'] = $MediaRuntime
$config['workspaces_root'] = $Workspaces
$config['studio_data_root'] = $effective['freevideo-trial\studio-data']
# No timestamp: identical layout must produce identical file (idempotent).
$configJson = $config | ConvertTo-Json -Depth 5
if ($script:DryRun) {
    Write-Info "[WhatIf] Would write $ConfigPath"
} else {
    $current = if (Test-File $ConfigPath) { Get-Content -LiteralPath $ConfigPath -Raw -Encoding UTF8 } else { '' }
    if ($current.Trim() -ne $configJson.Trim()) {
        if ($current) { Copy-Item -LiteralPath $ConfigPath -Destination "$ConfigPath.bak-$(Get-Date -Format 'yyyyMMdd-HHmmss')" }
        [IO.File]::WriteAllText($ConfigPath, $configJson + "`n", (New-Object Text.UTF8Encoding($false)))
        Write-Info "Wrote $ConfigPath (previous version backed up alongside if it differed)."
    } else { Write-Info 'studio.local.json already up to date.' }
}

# --- Generated freevideo-trial\env.ps1 ---------------------------------------
# Every assignment is a single-quoted literal: the Electron launcher
# (studio-app\main.cjs) regex-parses this file and silently drops
# non-literal lines such as $env:TMP = $env:TEMP.
Write-Step 'Generating freevideo-trial\env.ps1'
$ftData = Join-Many @($DataRoot, 'freevideo-trial')
function Env-Line([string]$Name, [string]$Value) {
    return "`$env:$Name = '" + $Value.Replace("'", "''") + "'"
}
$envLines = @(
    '# Generated by Install-Studio.ps1 -- re-run the installer instead of editing.'
    (Env-Line 'FREEVIDEO_HOME' $RuntimeRoot)
    (Env-Line 'FREEVIDEO_BOOTSTRAP_ROOT' (Join-Many @($ftData, 'bootstrap')))
    (Env-Line 'FREEVIDEO_AGENT' '0')
    (Env-Line 'PYTHONPATH' (Join-Many @($RepoRoot, 'freevideo-trial', 'FreeVideo')))
    (Env-Line 'PYTHONUTF8' '1')
    (Env-Line 'PYTHONIOENCODING' 'utf-8')
    (Env-Line 'UV_SYSTEM_CERTS' 'true')
    (Env-Line 'UV_CACHE_DIR' (Join-Many @($ftData, 'cache', 'uv')))
    (Env-Line 'UV_PYTHON_INSTALL_DIR' (Join-Many @($ftData, 'python')))
    (Env-Line 'UV_PYTHON_BIN_DIR' (Join-Many @($ftData, 'python-bin')))
    (Env-Line 'PIP_CACHE_DIR' (Join-Many @($ftData, 'cache', 'pip')))
    (Env-Line 'HF_HOME' (Join-Many @($ftData, 'cache', 'huggingface')))
    (Env-Line 'HF_HUB_CACHE' (Join-Many @($ftData, 'cache', 'huggingface', 'hub')))
    (Env-Line 'TORCH_HOME' (Join-Many @($ftData, 'cache', 'torch')))
    (Env-Line 'XDG_CACHE_HOME' (Join-Many @($ftData, 'cache')))
    (Env-Line 'TEMP' (Join-Many @($ftData, 'tmp')))
    (Env-Line 'TMP' (Join-Many @($ftData, 'tmp')))
    (Env-Line 'GRADIO_TEMP_DIR' (Join-Many @($ftData, 'tmp', 'gradio')))
    (Env-Line 'PYTHONPYCACHEPREFIX' (Join-Many @($ftData, 'cache', 'pycache')))
    (Env-Line 'TRITON_CACHE_DIR' (Join-Many @($ftData, 'cache', 'triton')))
    (Env-Line 'TORCHINDUCTOR_CACHE_DIR' (Join-Many @($ftData, 'cache', 'inductor')))
    (Env-Line 'CUDA_CACHE_PATH' (Join-Many @($ftData, 'cache', 'cuda')))
    (Env-Line 'HF_HUB_DISABLE_TELEMETRY' '1')
    (Env-Line 'DO_NOT_TRACK' '1')
    (Env-Line 'GRADIO_ANALYTICS_ENABLED' 'False')
    (Env-Line 'YOLO_CONFIG_DIR' (Join-Many @($ftData, 'config', 'ultralytics')))
    (Env-Line 'MPLCONFIGDIR' (Join-Many @($ftData, 'cache', 'matplotlib')))
    (Env-Line 'OPENBLAS_NUM_THREADS' '8')
)
$pem = Join-Many @($RepoRoot, 'freevideo-trial', 'windows-trusted-roots.pem')
if (Test-File $pem) {
    $envLines += (Env-Line 'SSL_CERT_FILE' $pem)
    $envLines += (Env-Line 'REQUESTS_CA_BUNDLE' $pem)
} else {
    $envLines += '# windows-trusted-roots.pem not present; using system certificate store (UV_SYSTEM_CERTS).'
}
$envPath = Join-Many @($RepoRoot, 'freevideo-trial', 'env.ps1')
$envText = ($envLines -join "`r`n") + "`r`n"
if ($script:DryRun) {
    Write-Info "[WhatIf] Would write $envPath"
} else {
    $current = if (Test-File $envPath) { Get-Content -LiteralPath $envPath -Raw -Encoding UTF8 } else { '' }
    if ($current -ne $envText) {
        if ($current) { Copy-Item -LiteralPath $envPath -Destination "$envPath.bak-$(Get-Date -Format 'yyyyMMdd-HHmmss')" }
        [IO.File]::WriteAllText($envPath, $envText, (New-Object Text.UTF8Encoding($false)))
        Write-Info "Wrote $envPath (previous version backed up alongside if it differed)."
    } else { Write-Info 'env.ps1 already up to date.' }
}
# Apply to this process so child provisioning sees the same environment.
$env:FREEVIDEO_HOME = $RuntimeRoot
$env:FREEVIDEO_BOOTSTRAP_ROOT = Join-Many @($ftData, 'bootstrap')
$env:PYTHONPATH = Join-Many @($RepoRoot, 'freevideo-trial', 'FreeVideo')

# >>> engine-verify functions (extracted by freevideo-trial/Test-InstallerEngineVerify.ps1) >>>
function Test-UnifiedEnv([string]$Python) {
    # True only when the unified engine env is actually usable: the
    # interpreter exists, its pyvenv.cfg marker exists, and it can
    # import the stack the env exists for (numpy + torch). FreeVideo
    # setup has exited 0 with the env missing before
    # (INSTALL_FIXLIST #6), so the installer's 'engine ready' claim
    # is gated on this verification, never on the setup exit code
    # alone. Never throws: import checks go through Test-PythonImport.
    if (-not $Python -or -not (Test-Path -LiteralPath $Python -PathType Leaf)) { return $false }
    $envDir = Split-Path (Split-Path $Python -Parent) -Parent
    if (-not (Test-Path -LiteralPath (Join-Path $envDir 'pyvenv.cfg') -PathType Leaf)) { return $false }
    if (-not (Test-PythonImport $Python 'numpy')) { return $false }
    return (Test-PythonImport $Python 'torch')
}
# <<< engine-verify functions <<<

# --- FreeVideo engine provisioning -------------------------------------------
$UnifiedPython = Join-Many @($RuntimeRoot, 'envs', 'unified', 'Scripts', 'python.exe')
if ($SkipEngine) {
    Write-Step 'FreeVideo engine setup skipped (-SkipEngine)'
} else {
    Write-Step 'Provisioning FreeVideo engine (Python env, torch/CUDA, video model)'
    Write-Info 'This is the long step on a fresh machine (tens of GB). It is resumable: interrupt and re-run this installer.'
    if (-not $script:EffectiveAcceptLicenses) {
        Write-Info 'Engine setup will review hardware/licenses interactively; answer its prompts. (-AcceptModelLicenses passes --yes --accept-model-license instead.)'
    }
    $setupArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
                   (Join-Many @($RepoRoot, 'freevideo-trial', 'FreeVideo', 'freevideo.ps1')),
                   'setup', '--root', $RuntimeRoot, '--environment', 'unified')
    if ($script:EffectiveAcceptLicenses) { $setupArgs += @('--yes', '--accept-model-license') }
    # Child process: freevideo.ps1 ends with `exit`, which would kill us.
    $code = Invoke-External 'powershell.exe' $setupArgs 'FreeVideo setup'
    if ($code -ne 0) {
        Write-Fail "FreeVideo setup exited $code. Fix the reported issue and re-run this installer; completed downloads are reused."
    } elseif ($script:DryRun) {
        Write-Info 'FreeVideo engine setup reported success (dry run: env not verified).'
    } elseif (Test-UnifiedEnv $UnifiedPython) {
        Write-Info 'FreeVideo engine ready (verified: unified env present and imports numpy + torch).'
    } else {
        Write-Fail "FreeVideo setup reported success but the unified env at $UnifiedPython is missing or unusable (interpreter, pyvenv.cfg, or numpy/torch import check failed). The engine is NOT installed: check the FreeVideo setup output above and re-run this installer."
    }
}

# --- Image model pack (Qwen Image 2.1 Turbo, 16.1 GiB) -----------------------
if ($SkipImageModel) {
    Write-Step 'Image model pack skipped (-SkipImageModel)'
} elseif (-not (Test-File $UnifiedPython)) {
    Write-Step 'Image model pack'
    Write-Warn 'Unified Python env not present (engine setup skipped/failed); image pack not downloaded. Re-run without -SkipEngine.'
} else {
    Write-Step 'Provisioning image model pack (16.1 GiB, resumable, hash-verified)'
    $statusFile = Join-Many @($DownloadDir, 'image-pack-status.json')
    $imgArgs = @('-B', '-m', 'freevideo_engine.image_gen.image_pack', 'download',
                 '--root', (Join-Many @($RuntimeRoot, 'models', 'vdn')),
                 '--engine-root', $RuntimeRoot, '--status-file', $statusFile)
    $code = Invoke-External $UnifiedPython $imgArgs 'image pack download'
    if ($code -ne 0) {
        Write-Fail "Image pack download exited $code (status: $statusFile). Re-run this installer to resume; verified files are kept."
    } else { Write-Info 'Image model pack ready.' }
}
Write-Info 'Other Studio catalog models (writing/vision/voice/SFX variants) download in-app: start Studio, open Settings > Models.'

# --- Pinned local runtimes: Electron, FFmpeg, Node, llama.cpp -----------------
function Install-Electron {
    $target = Join-Many @($MediaRuntime, 'electron')
    if (Test-File (Join-Many @($target, 'electron.exe'))) { Write-Info 'Electron already present.'; return }
    $zipName = "electron-v$script:ElectronVersion-win32-x64.zip"
    $base = "https://github.com/electron/electron/releases/download/v$script:ElectronVersion"
    # Cross-check the pinned hash against Electron's own SHASUMS256.txt.
    if (-not $script:DryRun) {
        try {
            $sums = (Invoke-WebRequest -Uri "$base/SHASUMS256.txt" -UseBasicParsing -TimeoutSec 60).Content
            # GitHub serves this as octet-stream: PS 5.1 hands back byte[],
            # which silently matched nothing. Decode before parsing.
            if ($sums -is [byte[]]) { $sums = [Text.Encoding]::UTF8.GetString($sums) }
            $line = ($sums -split "`r?`n") | Where-Object { $_ -match ('^[0-9a-fA-F]{64}\s+\*?' + [regex]::Escape($zipName) + '\s*$') } | Select-Object -First 1
            if (-not $line) { Write-Fail "Electron SHASUMS256.txt has no entry for $zipName; not downloading. Manual step: download $base/$zipName and extract into $target."; return }
            $official = (($line -split '\s+')[0]).ToLowerInvariant()
            if ($official -ne $script:ElectronSha256) {
                Write-Fail "Pinned Electron SHA256 ($script:ElectronSha256) does not match official SHASUMS256.txt ($official). Refusing to download; update the pin in Install-Studio.ps1 after verifying the release, or extract $base/$zipName into $target manually."
                return
            }
        } catch {
            Write-Fail "Could not fetch Electron SHASUMS256.txt ($($_.Exception.Message)). Manual step: download $base/$zipName, verify SHA256 $script:ElectronSha256, extract into $target."
            return
        }
    }
    $zip = Join-Many @($DownloadDir, $zipName)
    if (Get-PinnedFile "$base/$zipName" $script:ElectronSha256 $zip) {
        [void](Expand-PinnedZip $zip (Join-Many @($ExtractDir, "electron-$script:ElectronVersion")) '' $target 'electron.exe')
    }
}

function Install-Ffmpeg {
    $target = Join-Many @($MediaRuntime, 'ffmpeg')
    if (Test-File (Join-Many @($target, 'ffmpeg.exe'))) { Write-Info 'FFmpeg already present.'; return }
    $zip = Join-Many @($DownloadDir, "ffmpeg-$script:FfmpegVersion-essentials_build.zip")
    if (Get-PinnedFile $script:FfmpegUrl $script:FfmpegSha256 $zip) {
        $staging = Join-Many @($ExtractDir, "ffmpeg-$script:FfmpegVersion")
        [void](Expand-PinnedZip $zip $staging "ffmpeg-$script:FfmpegVersion-essentials_build\bin" $target 'ffmpeg.exe')
    }
}

function Install-Node {
    $target = Join-Many @($MediaRuntime, 'node')
    if (Test-File (Join-Many @($target, 'node.exe'))) { Write-Info 'Local Node already present.' }
    else {
        $zip = Join-Many @($DownloadDir, "node-v$script:NodeVersion-win-x64.zip")
        if (Get-PinnedFile $script:NodeUrl $script:NodeSha256 $zip) {
            $staging = Join-Many @($ExtractDir, "node-$script:NodeVersion")
            [void](Expand-PinnedZip $zip $staging "node-v$script:NodeVersion-win-x64" $target 'node.exe')
        }
    }
    # Updated studio_chat.py resolves Node via studio_config (config ->
    # media-runtime\node\node.exe -> PATH -> legacy D:/nodejs/node.exe).
    # -LinkLegacyNode exists only for older checkouts that hardcode D:\nodejs.
    if (Test-File 'D:\nodejs\node.exe') {
        Write-Info 'Legacy Node found at D:\nodejs\node.exe (writing worker will use it).'
    } elseif ($LinkLegacyNode) {
        if (Test-Dir 'D:\nodejs') {
            Write-Warn 'D:\nodejs exists but has no node.exe; leaving it untouched. Point studio_chat.py at the local Node (see INSTALL.md).'
        } elseif (-not (Test-Dir 'D:\')) {
            Write-Warn 'No D: drive; cannot create D:\nodejs junction for the writing worker.'
        } elseif ($script:DryRun) {
            Write-Info "[WhatIf] Would create junction D:\nodejs -> $target"
        } else {
            New-Item -ItemType Junction -Path 'D:\nodejs' -Target $target | Out-Null
            Write-Info "Junction: D:\nodejs -> $target (writing worker legacy path)."
        }
    } else {
        Write-Info 'Writing worker will use the provisioned local Node (studio_config). Older checkouts that hardcode D:\nodejs\node.exe can re-run with -LinkLegacyNode.'
    }
}

function Install-LlamaCpp {
    $cpuTarget = Join-Many @($ConvRuntime, 'cpu')
    $cudaTarget = Join-Many @($ConvRuntime, 'cuda')
    $need = @()
    if (-not (Test-File (Join-Many @($cpuTarget, 'llama-server.exe')))) { $need += 'cpu' }
    if (-not (Test-File (Join-Many @($cudaTarget, 'llama-server.exe')))) { $need += 'cuda'; $need += 'cudart' }
    if ($need.Count -eq 0) { Write-Info 'llama.cpp CPU+CUDA already present.'; return }
    # Locate the exact b11669 assets by digest via the GitHub API; the CUDA
    # variant name (12.4/13.x) is whatever matches the recorded hash.
    $assets = @{}
    if (-not $script:DryRun) {
        try {
            $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$script:LlamaRelease" `
                -Headers @{ 'User-Agent' = 'AiMediaStudio-Installer' } -TimeoutSec 60
            foreach ($asset in $rel.assets) {
                if ($asset.PSObject.Properties['digest'] -and $asset.digest -match '^sha256:([0-9a-f]{64})$') {
                    $assets[$Matches[1]] = $asset
                }
            }
        } catch {
            Write-Warn "GitHub API lookup for llama.cpp $script:LlamaRelease failed ($($_.Exception.Message)); falling back to known asset names, still hash-gated."
        }
    }
    $fallback = @{
        cpu    = "llama-$script:LlamaRelease-bin-win-cpu-x64.zip"
        cuda   = "llama-$script:LlamaRelease-bin-win-cuda-12.4-x64.zip"
        cudart = 'cudart-llama-bin-win-cuda-12.4-x64.zip'
    }
    foreach ($kind in $need) {
        $hash = $script:LlamaHashes[$kind]
        $url = $null; $fileName = $fallback[$kind]
        if ($assets.ContainsKey($hash)) {
            $url = $assets[$hash].browser_download_url
            $fileName = $assets[$hash].name
        } elseif (-not $script:DryRun -and $assets.Count -gt 0) {
            Write-Fail "No llama.cpp $script:LlamaRelease asset matches the recorded $kind SHA256 ($hash). Manual step: download the win-$kind x64 zip from https://github.com/ggml-org/llama.cpp/releases/tag/$script:LlamaRelease, verify its SHA256, extract into $(if ($kind -eq 'cpu') { $cpuTarget } else { $cudaTarget })."
            continue
        } else {
            $url = "https://github.com/ggml-org/llama.cpp/releases/download/$script:LlamaRelease/$fileName"
        }
        $zip = Join-Many @($DownloadDir, $fileName)
        if (Get-PinnedFile $url $hash $zip) {
            $target = if ($kind -eq 'cpu') { $cpuTarget } else { $cudaTarget }
            $staging = Join-Many @($ExtractDir, "llama-$script:LlamaRelease-$kind")
            # cudart zip is DLLs only (no marker exe); copy unconditionally.
            $marker = if ($kind -eq 'cudart') { '' } else { 'llama-server.exe' }
            [void](Expand-PinnedZip $zip $staging '' $target $marker)
        }
    }
}

if ($SkipRuntimes) {
    Write-Step 'Local runtimes skipped (-SkipRuntimes)'
} else {
    Write-Step 'Provisioning pinned local runtimes (Electron, FFmpeg, Node, llama.cpp)'
    Install-Electron
    Install-Ffmpeg
    Install-Node
    Install-LlamaCpp
}

# --- Hermes default writing model ---------------------------------------------
if ($SkipHermes) {
    Write-Step 'Hermes model skipped (-SkipHermes)'
} else {
    Write-Step 'Provisioning Hermes 3 8B Q4_K_M (default writing model, 4.9 GB)'
    $dest = Join-Many @($ConvModels, $script:HermesFile)
    if (Test-File $dest) {
        $have = (Get-FileHash -LiteralPath $dest -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($have -eq $script:HermesSha256) { Write-Info 'Hermes already present and verified.' }
        else { Write-Warn "Existing $dest has unexpected SHA256; leaving it untouched. Studio verifies size on load; replace it manually or download hermes-q4 in-app if writing fails." }
    } else {
        [void](Get-PinnedFile $script:HermesUrl $script:HermesSha256 $dest)
    }
}

# --- PDF/OCR packages ----------------------------------------------------------
if ($SkipPdf) {
    Write-Step 'PDF packages skipped (-SkipPdf)'
} elseif (-not (Test-File $UnifiedPython)) {
    Write-Step 'PDF packages'
    Add-Degraded 'PDF packages' 'Unified Python env not present; not installed. Remedy: re-run Install-Studio.ps1 without -SkipEngine.'
} elseif (Test-Dir (Join-Many @($MediaRuntime, 'pdf-python', 'rapidocr_onnxruntime'))) {
    Write-Step 'PDF packages already present'
} else {
    Write-Step 'Installing PDF/OCR packages (pinned requirements-pdf.txt)'
    # TODO(verify): OCR model weights are expected inside the rapidocr package;
    # the old install also had media-runtime\pdf-runtime.json hashes, which are
    # not in the repo. Verify PDF chat attachments on first run.
    $pdfArgs = @('-m', 'pip', 'install', '--disable-pip-version-check',
                 '--target', (Join-Many @($MediaRuntime, 'pdf-python')),
                 '-r', (Join-Many @($RepoRoot, 'freevideo-trial', 'requirements-pdf.txt')))
    $code = Invoke-External $UnifiedPython $pdfArgs 'pip install PDF packages'
    if ($code -ne 0) { Add-Degraded 'PDF packages' "pip install exited $code; PDF chat attachments will not work. Remedy: & `"$UnifiedPython`" -m pip install --target `"$(Join-Many @($MediaRuntime, 'pdf-python'))`" -r `"$(Join-Many @($RepoRoot, 'freevideo-trial', 'requirements-pdf.txt'))`", or re-run Install-Studio.ps1." }
}

# --- LoRA training runtime (AI-Toolkit, pinned by commit) ----------------------
# Idempotent: studio_training.py skips the download when its install stamp
# matches the pinned commit, and verifies the archived zip against the
# stamp on every run. The hook runs on EVERY install (no stamp-file
# skip here): the stamp proves the toolkit archive, not the venv,
# and the hook's already-installed path also functionally checks
# the venv's torch flavor, repairing a wrong-flavor build in place
# -- a stamp-only skip would let a CPU-only torch of the pinned
# version satisfy this section forever (the pin+flavor trap).
# Everything lands under media-workspaces\lora-training
# (Studio data), never in the app tree or on the Windows drive.
$trainingRoot = Join-Many @($Workspaces, 'lora-training')
if (-not (Test-File $UnifiedPython)) {
    Write-Step 'LoRA training runtime'
    Add-Degraded 'LoRA training runtime (AI-Toolkit)' 'Unified Python env not present; not installed. Remedy: re-run Install-Studio.ps1 without -SkipEngine.'
} else {
    Write-Step 'Installing/verifying LoRA training runtime (AI-Toolkit, pinned commit)'
    $trainArgs = @((Join-Many @($RepoRoot, 'freevideo-trial', 'studio_training.py')), 'install', '--root', $trainingRoot)
    $code = Invoke-External $UnifiedPython $trainArgs 'install AI-Toolkit training runtime'
    if ($code -ne 0) { Add-Degraded 'LoRA training runtime (AI-Toolkit)' "install exited $code; LoRA training stays unavailable. Remedy: re-run Install-Studio.ps1, or use POST /api/training/install from Studio." }
}

# --- Audit gate detector (optional, non-fatal) ----------------------------------
# studio_audit.py flags multi-face / extra-hand anatomy in generated
# images. Its base detector is OpenCV (Haar face count); the gate
# degrades to "unavailable" without it, so a failed install only warns.
$auditHave = $false
if (Test-File $UnifiedPython) {
    # Via Test-PythonImport: a bare `& $UnifiedPython -c "import cv2"`
    # here killed the whole installer on 2026-12-21 (see Invoke-Probe).
    $auditHave = Test-PythonImport $UnifiedPython 'cv2'
}
if (-not (Test-File $UnifiedPython)) {
    Write-Step 'Audit gate detector'
    Add-Degraded 'Audit gate detector (OpenCV)' 'Unified Python env not present; not installed, so the audit gate will report unavailable. Remedy: re-run Install-Studio.ps1 without -SkipEngine.'
} elseif ($auditHave) {
    Write-Step 'Audit gate detector already present (cv2 importable)'
} else {
    Write-Step 'Installing audit gate detector (pinned requirements-audit.txt)'
    $auditArgs = @('-m', 'pip', 'install', '--disable-pip-version-check',
                   '-r', (Join-Many @($RepoRoot, 'freevideo-trial', 'requirements-audit.txt')))
    $code = Invoke-External $UnifiedPython $auditArgs 'pip install audit gate detector'
    if ($code -ne 0) { Add-Degraded 'Audit gate detector (OpenCV)' "pip install exited $code; the audit gate will report unavailable. Remedy: & `"$UnifiedPython`" -m pip install -r `"$(Join-Many @($RepoRoot, 'freevideo-trial', 'requirements-audit.txt'))`", or re-run Install-Studio.ps1." }
}

# --- Identity scoring runtime (optional, non-fatal) ------------------------------
# studio_identity.py scores faces against enrolled character profiles
# (ArcFace via InsightFace). Fully guarded: without these packages the
# audit gate reports identity_unavailable and works exactly as before,
# so a failed install only warns. Model pack downloads once, at first
# enrollment (python studio_identity.py enroll), never at audit time.
$identityHave = $false
if (Test-File $UnifiedPython) {
    $identityHave = Test-PythonImport $UnifiedPython 'insightface'
}
if (-not (Test-File $UnifiedPython)) {
    Write-Step 'Identity scoring runtime'
    Add-Degraded 'Identity scoring runtime (InsightFace)' 'Unified Python env not present; not installed, so identity scoring will report unavailable. Remedy: re-run Install-Studio.ps1 without -SkipEngine.'
} elseif ($identityHave) {
    Write-Step 'Identity scoring runtime already present (insightface importable)'
} else {
    Write-Step 'Installing identity scoring runtime (pinned requirements-identity.txt)'
    $identityArgs = @('-m', 'pip', 'install', '--disable-pip-version-check',
                      '-r', (Join-Many @($RepoRoot, 'freevideo-trial', 'requirements-identity.txt')))
    $code = Invoke-External $UnifiedPython $identityArgs 'pip install identity scoring runtime'
    if ($code -ne 0) { Add-Degraded 'Identity scoring runtime (InsightFace)' "pip install exited $code; identity scoring will report unavailable. Remedy: & `"$UnifiedPython`" -m pip install -r `"$(Join-Many @($RepoRoot, 'freevideo-trial', 'requirements-identity.txt'))`", or re-run Install-Studio.ps1." }
}

# --- Local media auditor (optional, non-fatal) ----------------------------------
# studio_auditor.py audits dataset candidate folders offline (identity
# + anatomy accounting) and writes a JSON ledger. It runs from its OWN
# venv under media-workspaces\auditor -- MediaPipe's numpy pin must
# never fight the unified engine env -- with pinned, SHA256-verified
# model downloads (buffalo_l + YOLO11n). Idempotent: the install hook
# verifies its stamp and downloads on every run, exactly like the
# LoRA training runtime above. A failure degrades the auditor only.
$auditorRoot = Join-Many @($Workspaces, 'auditor')
if (-not (Test-File $UnifiedPython)) {
    Write-Step 'Local media auditor'
    Add-Degraded 'Local media auditor (studio_auditor)' 'Unified Python env not present; not installed. Remedy: re-run Install-Studio.ps1 without -SkipEngine.'
} elseif (Test-File (Join-Many @($auditorRoot, 'install-stamp.json'))) {
    Write-Step 'Local media auditor already present (stamp found; the hook verifies it)'
} else {
    Write-Step 'Installing local media auditor (pinned models + own venv)'
    $auditorArgs = @((Join-Many @($RepoRoot, 'freevideo-trial', 'studio_auditor.py')), 'install', '--root', $auditorRoot)
    $code = Invoke-External $UnifiedPython $auditorArgs 'install local media auditor'
    if ($code -ne 0) { Add-Degraded 'Local media auditor (studio_auditor)' "install exited $code; folder audits stay unavailable. Remedy: re-run Install-Studio.ps1, or run studio_auditor.py install by hand." }
}

# --- Voice runtime (optional, non-fatal) -----------------------------------------
# voice_studio.py launches media-runtime\voice\.venv\Scripts\python.exe
# to run voice_job.py (imports: qwen_tts + torch, soundfile + numpy,
# regex via voice_text.py). Provisioned reproducibly since PR #26: the
# interpreter is the pinned python-build-standalone CPython 3.11 above
# (media-runtime\python311) and the packages come from pinned
# freevideo-trial\requirements-voice.txt -- no manual folder copy from
# another install. Any failure degrades voice ONLY (Add-Degraded); the
# install itself still succeeds. The two voice MODELS (voice-base-06 /
# voice-design-17) still download in-app via Settings > Models.
# Voice Fix PR: the torch stack is additionally re-pinned from the
# PyTorch CUDA index (studio_training.py's mechanism, below) and
# torch.cuda.is_available() is verified on GPU machines -- a
# CPU-only torch imports cleanly and only fails inside a job. The
# model catalog verification section after this one checks that
# every installed catalog row resolves to its declared files.
$voiceRoot = Join-Many @($MediaRuntime, 'voice')
$voicePython = Get-VoiceVenvPython $MediaRuntime
$voiceBase = Join-Many @($voiceRoot, 'models', 'Base')
$voiceDesign = Join-Many @($voiceRoot, 'models', 'VoiceDesign')
# Voice-ready means importable AND, on a machine with an NVIDIA
# GPU, CUDA-capable: a CPU-only torch passes every import probe
# and then fails the first real voice job (verified live
# 2026-12-24), so an importable-but-CPU-torch venv falls through
# to provisioning below, whose CUDA stack step repairs it in
# place.
$voiceCudaReady = (-not $nvidia) -or (Test-VoiceTorchCuda $voicePython)
if ($SkipVoice) {
    Write-Step 'Voice runtime skipped (-SkipVoice)'
} elseif ((Test-VoiceRuntimePresent $voicePython) -and $voiceCudaReady) {
    Write-Step 'Voice runtime already present (qwen_tts + soundfile importable)'
    if ((Test-Dir $voiceBase) -and (Test-Dir $voiceDesign)) {
        Write-Info 'Voice runtime and default Qwen3-TTS models present.'
    } else {
        Write-Info 'Voice models not downloaded yet; get voice-base-06 and voice-design-17 in-app (Settings > Models).'
    }
} else {
    Write-Step 'Provisioning voice runtime (pinned Python 3.11 + requirements-voice.txt)'
    $voiceOk = Install-VoicePython
    if ($voiceOk -and -not (Test-File $voicePython)) {
        $basePython = Join-Many @($MediaRuntime, 'python311', 'python.exe')
        $code = Invoke-External $basePython @('-m', 'venv', (Join-Many @($voiceRoot, '.venv'))) 'create voice venv'
        if ($code -ne 0) { $voiceOk = $false }
    }
    if ($voiceOk) {
        $voiceArgs = @('-m', 'pip', 'install', '--disable-pip-version-check',
                       '-r', (Join-Many @($RepoRoot, 'freevideo-trial', 'requirements-voice.txt')))
        $code = Invoke-External $voicePython $voiceArgs 'pip install voice runtime'
        if ($code -ne 0) { $voiceOk = $false }
    }
    if ($voiceOk) {
        # Mirror studio_training.py (INSTALL_FIXLIST #14): pin the
        # torch stack from the CUDA index AFTER the requirements,
        # so the CUDA build is the one that lands even when the
        # requirements resolve picked a CPU-only wheel. The step
        # judges satisfaction FUNCTIONALLY (Install-VoiceTorchStack):
        # a same-version CPU-only torch already in the venv makes
        # pip call the pin satisfied and no-op -- the PR #62
        # deployment defect -- so a present-but-wrong-flavor torch
        # is force-reinstalled instead of passed.
        if (-not (Install-VoiceTorchStack $voicePython ([bool]$nvidia))) { $voiceOk = $false }
    }
    if ($voiceOk -and (Test-VoiceRuntimePresent $voicePython) -and ((-not $nvidia) -or (Test-VoiceTorchCuda $voicePython))) {
        Write-Info 'Voice runtime provisioned; download voice-base-06 and voice-design-17 in-app (Settings > Models) to enable voice read/design.'
    } elseif ($voiceOk -and (Test-VoiceRuntimePresent $voicePython)) {
        Add-Degraded 'Voice runtime' "the voice venv's torch is not CUDA-enabled (torch.cuda.is_available() is false) although this machine has an NVIDIA GPU; voice jobs will fail with 'Torch not compiled with CUDA enabled'. Remedy: & `"$voicePython`" -m pip install --force-reinstall --index-url https://download.pytorch.org/whl/cu126 torch==2.9.1 torchaudio==2.9.1, or re-run Install-Studio.ps1."
    } else {
        Add-Degraded 'Voice runtime' "provisioning failed; voice read/design will not work. Remedy: re-run Install-Studio.ps1, or manually: & `"$(Join-Many @($MediaRuntime, 'python311', 'python.exe'))`" -m venv `"$(Join-Many @($voiceRoot, '.venv'))`" then & `"$voicePython`" -m pip install -r `"$(Join-Many @($RepoRoot, 'freevideo-trial', 'requirements-voice.txt'))`"."
    }
}

# --- Model catalog verification ----------------------------------------------
# Voice Fix PR: the install-time self-check that would have caught
# the 2026-12-24 voice-base-06 defect -- the catalog marked the
# model installed at a folder that did not exist while the verified
# files sat under the models root, and nothing checked until a
# voice job died on the dead path. The check runs the catalog's own
# logic (studio_models.py verify-install: stale records first
# re-resolve from the verified publications under the models root,
# then every installed row's declared files must be present at the
# resolved path). A failure is a loud, named degraded entry with
# the check's own output above it -- never a silent pass.
Write-Step 'Verifying model catalog (installed rows resolve to their declared files)'
$modelsRoot = Join-Many @($Workspaces, 'models')
if (-not (Test-File $UnifiedPython)) {
    Add-Degraded 'Model catalog verification' 'Unified Python env not present; the catalog check did not run. Remedy: re-run Install-Studio.ps1 without -SkipEngine.'
} else {
    $catalogArgs = @((Join-Many @($RepoRoot, 'freevideo-trial', 'studio_models.py')), 'verify-install', '--root', $modelsRoot)
    $code = Invoke-External $UnifiedPython $catalogArgs 'verify model catalog'
    if ($code -ne 0) { Add-Degraded 'Model catalog verification' "studio_models.py verify-install exited $code; at least one installed catalog row does not resolve to its declared files (see the check output above). Remedy: reinstall the named model in Settings > Models, or run the check by hand: & `"$UnifiedPython`" `"$($catalogArgs[0])`" verify-install --root `"$modelsRoot`"." }
}

# >>> shortcut functions (extracted by freevideo-trial/Test-InstallerShortcut.ps1) >>>
function Get-ShortcutAction([string]$ExistingTarget, [string]$Launcher) {
    # Decides what to do with an existing 'FreeVideo Studio.lnk':
    # 'create'   -- no shortcut exists yet.
    # 'keep'     -- it already points at this install's launcher.
    # 'retarget' -- it points at another (older) install: update THAT
    #               shortcut in place. The pre-fix behaviour created a
    #               second, awkwardly-named shortcut and left the stale
    #               one pointing at the old clone (INSTALL_FIXLIST #7).
    if (-not $ExistingTarget) { return 'create' }
    if ($ExistingTarget.Trim().TrimEnd('\') -ieq $Launcher.Trim().TrimEnd('\')) { return 'keep' }
    return 'retarget'
}
# <<< shortcut functions <<<

# --- Desktop shortcut ------------------------------------------------------------
if ($NoShortcut) {
    Write-Step 'Desktop shortcut skipped (-NoShortcut)'
} else {
    Write-Step 'Creating desktop shortcut'
    $launcher = Join-Many @($RepoRoot, 'Start-FreeVideo-Studio.cmd')
    $desktop = [Environment]::GetFolderPath('Desktop')
    $linkPath = Join-Many @($desktop, 'FreeVideo Studio.lnk')
    if ($script:DryRun) {
        Write-Info "[WhatIf] Would create or retarget shortcut $linkPath -> $launcher"
    } else {
        $shell = New-Object -ComObject WScript.Shell
        $existingTarget = $null
        if (Test-File $linkPath) { $existingTarget = $shell.CreateShortcut($linkPath).TargetPath }
        switch (Get-ShortcutAction $existingTarget $launcher) {
            'keep'     { Write-Info "Shortcut already points at this install: $linkPath" }
            'retarget' { Write-Warn "Existing 'FreeVideo Studio.lnk' points elsewhere ($existingTarget); retargeting it to this install instead of creating a second shortcut. The old target is not deleted." }
        }
        $shortcut = $shell.CreateShortcut($linkPath)
        $shortcut.TargetPath = $launcher
        $shortcut.WorkingDirectory = $RepoRoot
        $shortcut.Description = 'AiMediaStudio (FreeVideo Studio)'
        $shortcut.Save()
        Write-Info "Shortcut: $linkPath"
    }
}

# --- Summary ----------------------------------------------------------------------
Write-Step 'Summary'
if ($script:Degraded.Count -gt 0) {
    Write-Host "Optional components needing attention ($($script:Degraded.Count)) -- the install itself succeeded:" -ForegroundColor Yellow
    foreach ($d in $script:Degraded) { Write-Host "  - $d" }
}
if ($script:Warnings.Count -gt 0) {
    Write-Host "Warnings ($($script:Warnings.Count)):" -ForegroundColor Yellow
    foreach ($w in $script:Warnings) { Write-Host "  - $w" }
}
if ($script:Failures.Count -gt 0) {
    Write-Host "Failures ($($script:Failures.Count)):" -ForegroundColor Red
    foreach ($f in $script:Failures) { Write-Host "  - $f" }
    Write-Host "`nInstaller incomplete. Fix the failures above and re-run the same command; completed work is reused, nothing is deleted."
    exit 1
}
Write-Host @"
Installer complete$(if ($script:DryRun) { ' (dry run -- nothing was changed)' }).

Start Studio:
  - Double-click the 'FreeVideo Studio' desktop shortcut, or
  - run Start-FreeVideo-Studio.cmd in $RepoRoot
  - browser fallback: freevideo-trial\Start-Studio.ps1 (http://127.0.0.1:57846)

Next steps:
  1. First launch: check Settings > Models; download any optional catalog
     models you want (writing/vision/voice/SFX). Defaults are provisioned;
     any optional component that could not be provisioned is named in the
     summary above.
  2. Back up the data root ($DataRoot) -- projects, voices and media live
     there, not in git. See INSTALL.md.
  3. Update later with Update-Studio.ps1.
"@
exit 0
