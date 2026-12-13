# .\run_all.ps1

$ErrorActionPreference = "Stop"

Write-Host "======================================================================"
Write-Host "         HTR AUTOMATED EXPERIMENT PIPELINE (BASELINE & CLAHE)        "
Write-Host "======================================================================"
Write-Host "Start Time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host ""

$totalStart = Get-Date

# --------------------------------------------------------------------
# STEP 1: Train Baseline Model (Without CLAHE)
# --------------------------------------------------------------------
Write-Host "----------------------------------------------------------------------"
Write-Host "[Step 1/3] Training Baseline Model (Without CLAHE, 50 Epochs)..."
Write-Host "----------------------------------------------------------------------"
$step1Start = Get-Date
docker-compose exec htr_service python scripts/train.py --epochs 50
$step1Duration = (Get-Date) - $step1Start
Write-Host "Step 1 Finished in $($step1Duration.Hours)h $($step1Duration.Minutes)m $($step1Duration.Seconds)s`n"

# --------------------------------------------------------------------
# STEP 2: Train Enhanced Model (With CLAHE)
# --------------------------------------------------------------------
Write-Host "----------------------------------------------------------------------"
Write-Host "[Step 2/3] Training Enhanced Model (With CLAHE, 50 Epochs)..."
Write-Host "----------------------------------------------------------------------"
$step2Start = Get-Date
docker-compose exec htr_service python scripts/train.py --use-clahe --epochs 50
$step2Duration = (Get-Date) - $step2Start
Write-Host "Step 2 Finished in $($step2Duration.Hours)h $($step2Duration.Minutes)m $($step2Duration.Seconds)s`n"

# --------------------------------------------------------------------
# STEP 3: Single-Pass Test Evaluation & Side-by-Side Comparison
# --------------------------------------------------------------------
Write-Host "----------------------------------------------------------------------"
Write-Host "[Step 3/3] Evaluating Models on Test Split (Single Pass Comparison)..."
Write-Host "----------------------------------------------------------------------"
$step3Start = Get-Date
docker-compose exec htr_service python scripts/evaluate.py --compare --split test --output-json outputs/comparative_benchmark.json
$step3Duration = (Get-Date) - $step3Start
Write-Host "Step 3 Finished in $($step3Duration.Hours)h $($step3Duration.Minutes)m $($step3Duration.Seconds)s`n"

$totalDuration = (Get-Date) - $totalStart
Write-Host "======================================================================"
Write-Host " ALL EXPERIMENTS COMPLETED SUCCESSFULLY!"
Write-Host " Total Elapsed Time: $($totalDuration.Hours)h $($totalDuration.Minutes)m $($totalDuration.Seconds)s"
Write-Host " Checkpoints: dataset/best_normal.pt & dataset/best_clahe.pt"
Write-Host " Evaluation Reports: outputs/comparative_benchmark.json"
Write-Host "                     outputs/evaluation_normal.json"
Write-Host "                     outputs/evaluation_clahe.json"
Write-Host "======================================================================"
