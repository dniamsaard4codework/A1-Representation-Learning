<#
.SYNOPSIS
    Reproduce the entire A1 experiment from scratch (PowerShell version of script.sh).

.DESCRIPTION
    Trains every model on CIFAR-10 with the exact settings from the assignment,
    evaluates each on the test set, logs metrics to results/results.json, and
    regenerates the comparison/analysis figures. Safe to re-run: each model
    overwrites its own result row.

.EXAMPLE
    .\script.ps1
    Run the full pipeline (all models).

.EXAMPLE
    .\script.ps1 -Quick
    1-epoch smoke run of every model (sanity check).

.EXAMPLE
    .\script.ps1 resnet18 vit_small
    Run only the named models.

.NOTES
    Requires the uv venv (see README). On the RTX 5060 Ti this needs the cu128
    PyTorch build. If you hit an execution-policy error, run:
        powershell -ExecutionPolicy Bypass -File script.ps1
#>

param(
    [switch]$Quick,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Models
)

$ErrorActionPreference = "Stop"

# --- Locate the project's Python interpreter (prefer the uv venv) ------------
if (Test-Path ".venv\Scripts\python.exe") {
    $PY = ".venv\Scripts\python.exe"
} elseif (Test-Path ".venv/bin/python") {
    $PY = ".venv/bin/python"
} else {
    $PY = "python"
    Write-Warning ".venv not found, using system '$PY'."
}
Write-Host "Using interpreter: $PY"

# --- Common settings ---------------------------------------------------------
$Dataset = "cifar10"
$Batch   = 64
$Seed    = 42

# Each entry: @{ Model = key; Epochs = n }. Epoch counts follow the brief.
# Ex 1.6b asks to train ResNet-18 "for the same number of epochs as AlexNet and
# GoogLeNet", so all four FROM-SCRATCH models use the SAME 25 epochs (a fair
# comparison for Ex 1.4). The example commands in the assignment's Submission
# section are just illustrative usage. Pretrained models keep 15 (= 5 frozen + 10
# unfrozen), exactly the two-stage snippet the assignment prescribes.
$Runs = @(
    @{ Model = "alexnet";              Epochs = 25 }   # AlexNet, no LRN        (Ex 1.2 baseline)
    @{ Model = "alexnet_lrn";          Epochs = 25 }   # AlexNet + LRN          (Ex 1.2)
    @{ Model = "googlenet";            Epochs = 25 }   # GoogLeNet 224 + 2 aux  (Ex 1.3)
    @{ Model = "resnet18";             Epochs = 25 }   # ResNet-18 from scratch (Ex 1.6b)
    @{ Model = "vit_small";            Epochs = 25 }   # ViT-Small from scratch (Ex 2)
    @{ Model = "resnet18_pretrained";  Epochs = 15 }   # ResNet-18 fine-tuned   (Ex 1.6c)
    @{ Model = "vit_b16_pretrained";   Epochs = 15 }   # ViT-B/16 fine-tuned    (Ex 2)
    @{ Model = "alexnet_pretrained";   Epochs = 15 }   # AlexNet pretrained     (Ex 1.5)
    @{ Model = "googlenet_pretrained"; Epochs = 15 }   # GoogLeNet pretrained   (Ex 1.5)
)

# --- Run training ------------------------------------------------------------
$start = Get-Date
Write-Host "============================================================"
Write-Host " A1 Representation Learning - full experiment"
Write-Host " dataset=$Dataset batch_size=$Batch seed=$Seed quick=$($Quick.IsPresent)"
Write-Host "============================================================"

foreach ($run in $Runs) {
    $model  = $run.Model
    $epochs = $run.Epochs

    # If specific models were named on the CLI, skip the others.
    if ($Models -and ($Models -notcontains $model)) { continue }

    if ($Quick) { $epochs = 1 }

    Write-Host ""
    Write-Host ">>> Training $model for $epochs epoch(s) ..."
    & $PY run.py --model $model --dataset $Dataset `
        --epochs $epochs --batch_size $Batch --seed $Seed --train
    if ($LASTEXITCODE -ne 0) { throw "Training failed for '$model' (exit $LASTEXITCODE)." }
}

# --- Regenerate figures ------------------------------------------------------
Write-Host ""
Write-Host ">>> Generating comparison & analysis figures ..."
& $PY plots/plot_results.py
if ($LASTEXITCODE -ne 0) { throw "Plotting failed (exit $LASTEXITCODE)." }

$elapsed = (Get-Date) - $start
Write-Host ""
Write-Host "============================================================"
Write-Host (" Done in {0}m {1}s." -f [int]$elapsed.TotalMinutes, $elapsed.Seconds)
Write-Host " Metrics : results/results.json"
Write-Host " Figures : results/figures/"
Write-Host "============================================================"
