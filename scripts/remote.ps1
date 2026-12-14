param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("run", "status", "pull", "stop")]
    [string]$Action,

    [Parameter(Position = 1)]
    [string]$ExpName,

    [string]$Config = "configs/v1_fpn_fast_s42_3090.json",
    [string]$RemoteHost = "exp_3090",
    [string]$RemoteRepo = "/root/codespace/b1-uniattn",
    [string]$RemotePython = "/root/miniconda3/envs/py310-rpf/bin/python",
    [string[]]$ExtraArgs = @(),
    [switch]$SeedPair,
    [switch]$Ablations,
    [switch]$EncoderSharing,
    [switch]$ParallelPairs,
    [switch]$Demo,
    [switch]$Fast,
    [switch]$Legacy,
    [string[]]$Variants
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

function Invoke-RemoteBash([string]$Script) {
    $Script | ssh -o BatchMode=yes $RemoteHost "tr -d '\r' | bash -s"
    if ($LASTEXITCODE -ne 0) {
        throw "Remote command failed with exit code $LASTEXITCODE"
    }
}

if ($Action -in @("run", "pull", "stop") -and -not $ExpName) {
    throw "Action '$Action' requires <ExpName>."
}
if ($ExpName -and ($ExpName -in @('.', '..') -or $ExpName -notmatch '^[A-Za-z0-9._-]+$')) {
    throw "ExpName must contain only letters, digits, '.', '_', or '-'."
}

$variantList = $null
if ($PSBoundParameters.ContainsKey('Variants')) {
    $variantList = ($Variants -join ',')
    if ($Action -ne 'run' -or -not ($Ablations -or $EncoderSharing) -or $variantList -cnotmatch '^[a-z0-9_]+(,[a-z0-9_]+)*$') {
        throw '-Variants requires run -Ablations or -EncoderSharing and comma-separated variant names.'
    }
}
$RemoteRuns = "/root/data-fs/b1-uniattn/runs"
$SessionName = "b1_$ExpName"

switch ($Action) {
    "run" {
        if ($Demo -and -not ($Ablations -or $EncoderSharing)) { throw '-Demo requires -Ablations or -EncoderSharing.' }
        if ($ParallelPairs -and -not $Ablations) { throw '-ParallelPairs requires -Ablations. Encoder sharing runs serially.' }
        if ($EncoderSharing) {
            if ($Ablations -or $SeedPair -or $Fast -or $Legacy -or $ExtraArgs -or $PSBoundParameters.ContainsKey('Config')) {
                throw '-EncoderSharing runs s42 then s43 serially. Use -Demo for one epoch.'
            }
            if ($ExpName -notmatch '^[a-zA-Z0-9]') { throw 'Encoder sharing names must start with a letter or digit.' }
            if (-not $variantList) { $variantList = 'd0,d2,d4' }
            $stages = $variantList.Split(',')
            if ($variantList -cnotmatch '^d[024](,d[024])*$' -or @($stages | Select-Object -Unique).Count -ne $stages.Count) {
                throw 'Expected unique encoder variants from d0,d2,d4.'
            }
        }
        if ($Ablations -and ($SeedPair -or $Fast -or $Legacy -or $ExtraArgs -or $PSBoundParameters.ContainsKey('Config'))) {
            throw '-Ablations selects s42 ablation configurations. Only -Demo may shorten the run.'
        }
        $dirty = git -C $RepoRoot status --porcelain
        if ($LASTEXITCODE -ne 0) { throw "git status failed" }
        if ($dirty) {
            Write-Error "Working tree has uncommitted changes. Commit before running remotely:`n$($dirty -join "`n")"
        }

        $branch = (git -C $RepoRoot rev-parse --abbrev-ref HEAD).Trim()
        $sha = (git -C $RepoRoot rev-parse HEAD).Trim()

        Write-Host "[1/3] Pushing $branch ($sha) to origin..."
        git -C $RepoRoot push origin HEAD
        if ($LASTEXITCODE -ne 0) { throw "git push failed" }

        $quotedExtra = ($ExtraArgs | ForEach-Object { "'" + ($_ -replace "'", "'\\''") + "'" }) -join " "
        if (($Fast -or $Legacy) -and -not $SeedPair) {
            throw '-Fast/-Legacy only select the config family for -SeedPair; use -Config for single runs.'
        }
        if ($Fast -and $Legacy) {
            throw 'Cannot combine -Fast and -Legacy.'
        }
        if ($EncoderSharing) {
            $Config = "encoder_sharing serial seed_first=42,43 variants=$variantList demo=$Demo"
            $trainArgs = "scripts/train_encoder_sharing.py --target exp_3090 --name '$ExpName' --variants '$variantList' --run"
            if ($Demo) { $trainArgs += ' --demo' }
        } elseif ($Ablations) {
            $Config = 'configs/v1_fpn_fast_{a1_nosa,a2_nosa,a1_sa,a2_sa}_s42_3090.json'
            $trainArgs = 'scripts/train_ablation.py'
            if ($variantList) {
                $Config = "configs/v1_fpn_fast_{${variantList}}_s42_3090.json"
                $trainArgs += " --variants '$variantList'"
            }
            if ($ParallelPairs) { $trainArgs += ' --parallel-pairs' }
            if ($Demo) { $trainArgs += " --demo '$ExpName'" }
        } elseif ($SeedPair) {
            if ($ExtraArgs -or $PSBoundParameters.ContainsKey('Config')) {
                throw 'SeedPair uses both server configs with their full training schedules.'
            }
            $prefix = if ($Legacy) { 'v1_fpn' } else { 'v1_fpn_fast' }
            $Config = "configs/${prefix}_s{42,43}_3090.json"
            $trainArgs = "scripts/train_s42_s43.py '$RemoteRuns/$ExpName' --prefix $prefix"
        } else {
            $trainArgs = "-m b1_uniattn.train --config '$Config' --output '$RemoteRuns/$ExpName' $quotedExtra"
        }
        Write-Host "[2/3] Launching isolated run '$ExpName' on $RemoteHost (screen: $SessionName)..."
        $remoteScript = @"
set -e
REPO='$RemoteRepo'
EXP='$ExpName'
SESS='$SessionName'
SHA='$sha'
BRANCH='$branch'
CFG='$Config'
PY='$RemotePython'
RUN_TREE="`$REPO/.run_trees/`$EXP"
LOG_DIR="$RemoteRuns/_logs"
LOG_FILE="`$LOG_DIR/`$EXP.log"
META_FILE="`$LOG_DIR/`$EXP.meta.txt"

mkdir -p "`$REPO/.run_trees" "`$LOG_DIR"
if screen -ls 2>/dev/null | grep -q "\.`$SESS[[:space:]]"; then
    echo "ERROR: screen session '`$SESS' is already running." >&2
    exit 1
fi

git -C "`$REPO" cat-file -e "`$SHA^{commit}" 2>/dev/null || git -C "`$REPO" fetch origin --prune
if [ -d "`$RUN_TREE" ]; then
    git -C "`$REPO" worktree remove --force "`$RUN_TREE" 2>/dev/null || rm -rf "`$RUN_TREE"
fi
git -C "`$REPO" worktree prune
git -C "`$REPO" worktree add --detach "`$RUN_TREE" "`$SHA"

cat > "`$META_FILE" <<META
exp=`$EXP
branch=`$BRANCH
commit=`$SHA
config=`$CFG
started_utc=`$(date -u +%Y-%m-%dT%H:%M:%SZ)
extra=$quotedExtra
META

CMD="cd '`$RUN_TREE' && export PYTHONPATH='`$RUN_TREE' && '`$PY' -u $trainArgs >> '`$LOG_FILE' 2>&1"
screen -dmS "`$SESS" bash -lc "`$CMD"
sleep 1
echo "=== Started ==="
screen -ls 2>/dev/null | grep "`$SESS" || (echo "Session exited immediately; log:"; cat "`$LOG_FILE"; exit 1)
"@
        Invoke-RemoteBash $remoteScript
        Write-Host "[3/3] Launched! Check status with: .\scripts\remote.ps1 status $ExpName"
    }

    "status" {
        $remoteScript = @"
echo "=== GPU ==="
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader
echo "=== SCREENS ==="
screen -ls 2>/dev/null || true
if [ -n '$ExpName' ]; then
    echo "=== META ($ExpName) ==="
    cat '$RemoteRuns/_logs/$ExpName.meta.txt' 2>/dev/null || echo "(no meta)"
    echo "=== LOG TAIL ($ExpName) ==="
    tail -n 20 '$RemoteRuns/_logs/$ExpName.log' 2>/dev/null || echo "(no log)"
    echo "=== METRICS TAIL ($ExpName) ==="
    tail -n 3 '$RemoteRuns/$ExpName/metrics.jsonl' 2>/dev/null || echo "(no metrics.jsonl yet)"
fi
"@
        Invoke-RemoteBash $remoteScript
    }

    "pull" {
        $localOut = Join-Path $RepoRoot "runs_remote\$ExpName"
        New-Item -ItemType Directory -Force -Path $localOut | Out-Null
        $remoteScript = @"
set -e
TMP="/tmp/b1_pull_$ExpName.tar.gz"
STAGE="/tmp/b1_stage_$ExpName"
rm -rf "`$STAGE" "`$TMP"
mkdir -p "`$STAGE"
[ -f "$RemoteRuns/$ExpName/metrics.jsonl" ] && cp "$RemoteRuns/$ExpName/metrics.jsonl" "`$STAGE/"
[ -f "$RemoteRuns/$ExpName/config.json" ] && cp "$RemoteRuns/$ExpName/config.json" "`$STAGE/"
[ -d "$RemoteRuns/$ExpName/validation" ] && cp -r "$RemoteRuns/$ExpName/validation" "`$STAGE/"
[ -d "$RemoteRuns/$ExpName/final" ] && cp -r "$RemoteRuns/$ExpName/final" "`$STAGE/"
[ -f "$RemoteRuns/_logs/$ExpName.log" ] && cp "$RemoteRuns/_logs/$ExpName.log" "`$STAGE/train.log"
[ -f "$RemoteRuns/_logs/$ExpName.meta.txt" ] && cp "$RemoteRuns/_logs/$ExpName.meta.txt" "`$STAGE/git_meta.txt"
if [ -z "`$(ls -A "`$STAGE")" ]; then
    rm -rf "`$STAGE"
    echo "No lightweight artifacts found for '$ExpName'." >&2
    exit 1
fi
tar -czf "`$TMP" -C "`$STAGE" .
rm -rf "`$STAGE"
echo "`$TMP"
"@
        $archive = (Invoke-RemoteBash $remoteScript | Select-Object -Last 1).Trim()
        $localArchive = Join-Path $localOut "pull.tar.gz"
        scp -o BatchMode=yes "${RemoteHost}:${archive}" $localArchive
        if ($LASTEXITCODE -ne 0) { throw "scp failed" }
        tar -xzf $localArchive -C $localOut
        Remove-Item $localArchive -Force
        Invoke-RemoteBash "rm -f '$archive'"
        Write-Host "Pulled lightweight metrics/logs to: $localOut"
    }

    "stop" {
        $remoteScript = @"
if screen -ls 2>/dev/null | grep -q "\.$SessionName[[:space:]]"; then
    screen -S '$SessionName' -X quit
    echo "Stopped screen session '$SessionName'."
else
    echo "No running screen session '$SessionName'."
fi
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
"@
        Invoke-RemoteBash $remoteScript
    }
}
