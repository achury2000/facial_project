#!/bin/bash
# Script para ejecutar la aplicación de forma segura en macOS/Linux

echo "🚀 Iniciando Facial Recognition ML..."
echo ""

# Verificar que Python está instalado
if ! command -v python3 &> /dev/null; then
    echo "❌ Python no está instalado. Por favor, instala Python 3.8+."
    exit 1
fi

echo "✅ Python detectado: $(python3 --version)"
echo ""

# Crear entorno virtual si no existe
if [ ! -d "venv" ]; then
    echo "📦 Creando entorno virtual..."
    python3 -m venv venv
    echo "✅ Entorno virtual creado"
fi

# Activar entorno virtual
echo "🔧 Activando entorno virtual..."
source venv/bin/activate
echo "✅ Entorno activado"
echo ""

# Instalar dependencias si no están
if ! python3 -c "import streamlit" 2>/dev/null; then
    echo "📥 Instalando dependencias..."
    pip install -r requirements.txt
    echo "✅ Dependencias instaladas"
else
    echo "✅ Dependencias ya instaladas"
fi

echo ""
echo "🎯 Iniciando Streamlit..."
echo "🌐 La aplicación se abrirá en: http://localhost:8501"
echo ""

# Ejecutar Streamlit
streamlit run app.py

# Desactivar entorno virtual al finalizar
deactivate
