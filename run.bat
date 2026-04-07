@echo off
REM Script para ejecutar la aplicación en Windows

echo.
echo ========================================
echo   Facial Recognition ML - Launcher
echo ========================================
echo.

REM Verificar que Python está instalado
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Error: Python no está instalado o no está en PATH
    echo Por favor, instala Python 3.8+ desde https://python.org
    pause
    exit /b 1
)

echo ✅ Python detectado: 
python --version
echo.

REM Crear entorno virtual si no existe
if not exist "venv" (
    echo 📦 Creando entorno virtual...
    python -m venv venv
    echo ✅ Entorno virtual creado
) else (
    echo ✅ Entorno virtual ya existe
)
echo.

REM Activar entorno virtual
echo 🔧 Activando entorno virtual...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ❌ Error al activar entorno virtual
    pause
    exit /b 1
)
echo ✅ Entorno activado
echo.

REM Instalar dependencias si streamlit no está
python -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo 📥 Instalando dependencias (esto puede tardar varios minutos)...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo ❌ Error durante la instalación
        pause
        exit /b 1
    )
    echo ✅ Dependencias instaladas
) else (
    echo ✅ Dependencias ya instaladas
)
echo.

echo ========================================
echo 🎯 Iniciando Streamlit...
echo 🌐 La aplicación se abrirá en http://localhost:8501
echo.
echo Presiona Ctrl+C para detener la aplicación
echo ========================================
echo.

REM Ejecutar Streamlit
streamlit run app.py

pause
