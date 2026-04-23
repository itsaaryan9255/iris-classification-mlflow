@echo off
echo ========================================
echo 🌸 Iris ML Classification System
echo ========================================
echo.

cd /d "%~dp0"

echo 🚀 Starting MLflow Tracking UI...
start "MLflow UI" cmd /c "cd /d %~dp0 && .venv\Scripts\python.exe -m mlflow ui --host 127.0.0.1 --port 5000"

timeout /t 3 /nobreak > nul

echo 🌐 Starting Streamlit Prediction App...
start "Streamlit App" cmd /c "cd /d %~dp0 && .venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.port 8501"

echo.
echo ✅ Applications Started Successfully!
echo.
echo 📊 MLflow Tracking UI: http://localhost:5000
echo 🌸 Prediction App:      http://localhost:8501
echo.
echo Press any key to close this window...
pause > nul