@echo off
REM ========================================
REM Facial Recognition ML - Script de Inicio
REM ========================================

echo.
echo 👤 ======================================
echo   Facial Recognition ML
echo ======================================
echo.

REM Verificar si el entorno virtual existe
if not exist "venv" (
    echo ❌ Entorno virtual no encontrado
    echo Creando entorno virtual...
    python -m venv venv
    echo ✅ Entorno virtual creado
    echo.
)

REM Activar entorno virtual
call venv\Scripts\activate.bat

REM Verificar si requirements.txt está instalado
echo.
echo 🔍 Verificando dependencias...
pip show streamlit > nul 2>&1
if errorlevel 1 (
    echo ⚠️  Instalando dependencias...
    pip install -r requirements.txt
    echo ✅ Dependencias instaladas
) else (
    echo ✅ Todas las dependencias están instaladas
)

echo.
echo 🚀 Iniciando aplicación...
echo 📌 Se abrirá en http://localhost:8501
echo 💡 Presiona CTRL+C para detener
echo.

REM Ejecutar la aplicación
streamlit run app.py

pause
