# .\run_all.ps1

$ErrorActionPreference = "Stop"

Write-Host "======================================================================"
Write-Host "         HTR AUTOMATED EXPERIMENT PIPELINE (BASELINE & CLAHE)        "
Write-Host "======================================================================"
Write-Host "Start Time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host ""

$totalStart = Get-Date

Write-Host "----------------------------------------------------------------------"
Write-Host "[Step 1/4] Training Baseline Model (Without CLAHE)..."
Write-Host "----------------------------------------------------------------------"
$step1Start = Get-Date
docker-compose exec htr_service python scripts/train.py
$step1Duration = (Get-Date) - $step1Start
Write-Host "Step 1 Finished in $($step1Duration.Hours)h $($step1Duration.Minutes)m $($step1Duration.Seconds)s`n"

Write-Host "----------------------------------------------------------------------"
Write-Host "[Step 2/4] Evaluating Baseline Model on Test Split..."
Write-Host "----------------------------------------------------------------------"
docker-compose exec htr_service python scripts/evaluate.py --checkpoint dataset/best_normal.pt --split test --output-json outputs/evaluation_normal.json
Write-Host "Step 2 Finished.`n"

Write-Host "----------------------------------------------------------------------"
Write-Host "[Step 3/4] Training Enhanced Model (With CLAHE)..."
Write-Host "----------------------------------------------------------------------"
$step3Start = Get-Date
docker-compose exec htr_service python scripts/train.py --use-clahe
$step3Duration = (Get-Date) - $step3Start
Write-Host "Step 3 Finished in $($step3Duration.Hours)h $($step3Duration.Minutes)m $($step3Duration.Seconds)s`n"

Write-Host "----------------------------------------------------------------------"
Write-Host "[Step 4/4] Evaluating CLAHE Model & Generating Comparison..."
Write-Host "----------------------------------------------------------------------"
docker-compose exec htr_service python scripts/evaluate.py --checkpoint dataset/best_clahe.pt --split test --use-clahe --output-json outputs/evaluation_clahe.json

Write-Host "`n--> Generating Final Side-by-Side Comparison Scorecard..."
docker-compose exec htr_service python scripts/evaluate.py --compare --split test --output-json outputs/comparative_benchmark.json

$totalDuration = (Get-Date) - $totalStart
Write-Host ""
Write-Host "======================================================================"
Write-Host " ALL EXPERIMENTS COMPLETED SUCCESSFULLY!"
Write-Host " Total Elapsed Time: $($totalDuration.Hours)h $($totalDuration.Minutes)m $($totalDuration.Seconds)s"
Write-Host " Checkpoints: dataset/best_normal.pt & dataset/best_clahe.pt"
Write-Host " Evaluation Reports: outputs/comparative_benchmark.json"
Write-Host "======================================================================"
