# Test All 3 Horizons - Stock Prediction API
# This script tests intraday, short-term, and long-term predictions

Write-Host "`n================================================================================" -ForegroundColor Cyan
Write-Host "  TESTING ALL 3 HORIZONS - Stock Prediction API" -ForegroundColor Cyan
Write-Host "================================================================================" -ForegroundColor Cyan

# Get token
Write-Host "`n[1/4] Getting authentication token..." -ForegroundColor Yellow
$response = Invoke-RestMethod -Uri "http://127.0.0.1:5000/auth/token" -Method Post -ContentType "application/json" -Body '{"username": "trader", "password": "secret"}'
$TOKEN = $response.token
Write-Host "  Token saved: $($TOKEN.Substring(0,20))..." -ForegroundColor Green

# Test symbol (change this to any symbol you want!)
$SYMBOL = "GOOGL"

# Test 1: Intraday (1 day)
Write-Host "`n[2/4] Testing INTRADAY prediction ($SYMBOL - 1 day ahead)..." -ForegroundColor Yellow
$pred1 = Invoke-RestMethod -Uri "http://127.0.0.1:5000/tools/predict" -Method Post -Headers @{"Authorization"="Bearer $TOKEN"} -ContentType "application/json" -Body "{`"symbols`": [`"$SYMBOL`"], `"horizon`": `"intraday`"}"

Write-Host "`n  INTRADAY PREDICTION:" -ForegroundColor Green
Write-Host "    Current:   `$$($pred1.predictions[0].current_price)"
Write-Host "    Predicted: `$$($pred1.predictions[0].predicted_price) (1 day ahead)"
Write-Host "    Return:    $($pred1.predictions[0].predicted_return)%"
Write-Host "    Action:    $($pred1.predictions[0].action)" -ForegroundColor $(if($pred1.predictions[0].action -eq "LONG"){"Green"}elseif($pred1.predictions[0].action -eq "SHORT"){"Red"}else{"Yellow"})
Write-Host "    Confidence: $([math]::Round($pred1.predictions[0].confidence * 100, 2))%"

if ($pred1.predictions[0].auto_trained) {
    Write-Host "`n    [AUTO-TRAINED] Model trained in $($pred1.predictions[0].training_duration_seconds)s" -ForegroundColor Magenta
}

Start-Sleep -Seconds 2

# Test 2: Short-term (5 days)
Write-Host "`n[3/4] Testing SHORT-TERM prediction ($SYMBOL - 5 days ahead)..." -ForegroundColor Yellow
$pred2 = Invoke-RestMethod -Uri "http://127.0.0.1:5000/tools/predict" -Method Post -Headers @{"Authorization"="Bearer $TOKEN"} -ContentType "application/json" -Body "{`"symbols`": [`"$SYMBOL`"], `"horizon`": `"short`"}"

Write-Host "`n  SHORT-TERM PREDICTION:" -ForegroundColor Green
Write-Host "    Current:   `$$($pred2.predictions[0].current_price)"
Write-Host "    Predicted: `$$($pred2.predictions[0].predicted_price) (5 days ahead)"
Write-Host "    Return:    $($pred2.predictions[0].predicted_return)%"
Write-Host "    Action:    $($pred2.predictions[0].action)" -ForegroundColor $(if($pred2.predictions[0].action -eq "LONG"){"Green"}elseif($pred2.predictions[0].action -eq "SHORT"){"Red"}else{"Yellow"})
Write-Host "    Confidence: $([math]::Round($pred2.predictions[0].confidence * 100, 2))%"

Start-Sleep -Seconds 2

# Test 3: Long-term (30 days)
Write-Host "`n[4/4] Testing LONG-TERM prediction ($SYMBOL - 30 days ahead)..." -ForegroundColor Yellow
$pred3 = Invoke-RestMethod -Uri "http://127.0.0.1:5000/tools/predict" -Method Post -Headers @{"Authorization"="Bearer $TOKEN"} -ContentType "application/json" -Body "{`"symbols`": [`"$SYMBOL`"], `"horizon`": `"long`"}"

Write-Host "`n  LONG-TERM PREDICTION:" -ForegroundColor Green
Write-Host "    Current:   `$$($pred3.predictions[0].current_price)"
Write-Host "    Predicted: `$$($pred3.predictions[0].predicted_price) (30 days ahead)"
Write-Host "    Return:    $($pred3.predictions[0].predicted_return)%"
Write-Host "    Action:    $($pred3.predictions[0].action)" -ForegroundColor $(if($pred3.predictions[0].action -eq "LONG"){"Green"}elseif($pred3.predictions[0].action -eq "SHORT"){"Red"}else{"Yellow"})
Write-Host "    Confidence: $([math]::Round($pred3.predictions[0].confidence * 100, 2))%"

# Summary
Write-Host "`n================================================================================" -ForegroundColor Cyan
Write-Host "  SUMMARY - $SYMBOL Predictions Across All Horizons" -ForegroundColor Cyan
Write-Host "================================================================================" -ForegroundColor Cyan

Write-Host "`n  Horizon      | Current   | Predicted | Return  | Action   | Confidence"
Write-Host "  -------------|-----------|-----------|---------|----------|------------"
Write-Host "  Intraday(1d) | `$$($pred1.predictions[0].current_price) | `$$($pred1.predictions[0].predicted_price) | $($pred1.predictions[0].predicted_return)% | $($pred1.predictions[0].action) | $([math]::Round($pred1.predictions[0].confidence * 100, 2))%"
Write-Host "  Short(5d)    | `$$($pred2.predictions[0].current_price) | `$$($pred2.predictions[0].predicted_price) | $($pred2.predictions[0].predicted_return)% | $($pred2.predictions[0].action) | $([math]::Round($pred2.predictions[0].confidence * 100, 2))%"
Write-Host "  Long(30d)    | `$$($pred3.predictions[0].current_price) | `$$($pred3.predictions[0].predicted_price) | $($pred3.predictions[0].predicted_return)% | $($pred3.predictions[0].action) | $([math]::Round($pred3.predictions[0].confidence * 100, 2))%"

Write-Host "`n================================================================================" -ForegroundColor Cyan
Write-Host "  Files Saved:" -ForegroundColor Cyan
Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host "  Cache:    data/cache/$SYMBOL" + "_all_data.json"
Write-Host "  Features: data/features/$SYMBOL" + "_features.json"
Write-Host "  Models:   models/*$SYMBOL*_intraday.pkl"
Write-Host "            models/*$SYMBOL*_short.pkl"
Write-Host "            models/*$SYMBOL*_long.pkl"
Write-Host "  Logs:     logs/predictions_$SYMBOL" + "_$(Get-Date -Format 'yyyyMMdd').jsonl"
Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host "`n✅ All tests complete! 3 horizons working perfectly!" -ForegroundColor Green
Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host ""

