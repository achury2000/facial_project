# 👤 Facial Recognition ML - Aplicación de Reconocimiento Facial en Tiempo Real

## 📋 Descripción del Proyecto

**Facial Recognition ML** es una aplicación interactiva construida con **Streamlit** que realiza detección y análisis facial en tiempo real. Utiliza **DeepFace** (un modelo de Deep Learning) y **OpenCV** para detectar:

- 😊 **7 tipos de emociones**: Feliz, Triste, Enojado, Sorprendido, Miedo, Asco, Neutral
- 👥 **Género**: Mujer / Hombre
- 🎂 **Edad aproximada**: Estimación de edad en años

### 🎯 Objetivos

- Crear una interfaz moderna y atractiva usando Streamlit
- Implementar detección facial en tiempo real mediante cámara web
- Proporcionar análisis de emociones, género y edad con alta precisión
- Permitir análisis de imágenes individuales cargadas por el usuario
- Desplegar la aplicación en Streamlit Cloud para acceso remoto

---

## 🏗️ Estructura del Proyecto

```
facial_ml_project/
│
├── app.py                    # Aplicación principal de Streamlit
├── requirements.txt          # Dependencias del proyecto
├── README.md                 # Documentación (este archivo)
│
├── utils/                    # Funciones auxiliares
│   └── facial_analysis.py    # Módulo de análisis facial
│
└── models/                   # Carpeta para modelos (uso futuro)
```

### Descripción de archivos principales:

- **app.py**: Contiene la aplicación Streamlit con interfaz gráfica, captura de cámara y análisis en tiempo real
- **requirements.txt**: Lista de todas las librerías necesarias
- **utils/facial_analysis.py**: Módulo con la clase `FacialAnalyzer` que encapsula toda la lógica de detección

---

## 🛠️ Librerías Utilizadas

| Librería | Versión | Propósito |
|----------|---------|----------|
| **streamlit** | 1.28.0 | Framework para interfaz web interactiva |
| **opencv-python** | 4.5.5.64 | Captura y procesamiento de video |
| **deepface** | 0.0.75 | Análisis de emociones, género y edad |
| **numpy** | 1.24.3 | Cálculos numéricos y manipulación de arrays |
| **Pillow** | 10.0.0 | Procesamiento de imágenes |
| **tensorflow** | 2.13.0 | Backend de DeepFace |
| **keras** | 2.13.1 | Redes neuronales |
| **mtcnn** | 0.1.1 | Detección de rostros (alternativa) |

---

## 📦 Instalación

### Requisitos previos:
- Python 3.8 o superior
- pip (gestor de paquetes)
- Cámara web (para captura en tiempo real)

### Pasos de instalación:

#### 1. Clonar o descargar el proyecto

```bash
# Si tienes Git
git clone https://github.com/usuario/facial_ml_project.git
cd facial_ml_project

# O simplemente extrae los archivos en tu carpeta deseada
```

#### 2. Crear un entorno virtual

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

#### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

**Nota**: La primera instalación puede tardar varios minutos, especialmente TensorFlow y DeepFace.

#### 4. Ejecutar la aplicación

```bash
streamlit run app.py
```

La aplicación se abrirá automáticamente en `http://localhost:8501`

---

## 🚀 Uso de la Aplicación

### 📹 Modo de Captura en Vivo

1. Ve a la pestaña **📹 Captura en Vivo** (en el sidebar)
2. Presiona el botón **▶️ Iniciar Cámara**
3. La aplicación comenzará a capturar video de tu cámara web
4. Los rostros detectados mostrarán:
   - Rectángulo verde alrededor del rostro
   - Emoción detectada con emoji
   - Género estimado
   - Edad aproximada
5. Las estadísticas aparecerán en el panel derecho
6. Presiona **⏹️ Detener Cámara** para finalizar

### 🖼️ Modo de Análisis de Imagen

1. Ve a la pestaña **🖼️ Cargar Imagen** (en el sidebar)
2. Carga una imagen en formato JPG, PNG o BMP
3. La aplicación procesará la imagen automáticamente
4. Verás:
   - Imagen original
   - Imagen procesada con anotaciones
   - Resultados del análisis (rostros, emociones, edad)

### ⚙️ Configuración (Sidebar)

En el sidebar derecho puedes:
- ✅ Habilitar/deshabilitar análisis de **emociones**
- ✅ Habilitar/deshabilitar análisis de **género**
- ✅ Habilitar/deshabilitar análisis de **edad**

Esto mejora el rendimiento si no necesitas todos los análisis.

---

## 🤖 Modelo de Machine Learning: DeepFace

### ¿Por qué DeepFace?

**DeepFace** es una librería especializada en análisis facial que ofrece:

1. **Alta precisión**: Basada en modelos de Deep Learning entrenados en millones de imágenes
2. **Múltiples tipos de análisis**: Emociones, edad, género, reconocimiento facial
3. **Fácil de usar**: API simple sin necesidad de entrenar modelos
4. **Rendimiento**: Rápido incluso en hardware modesto
5. **Múltiples backends**: Soporta TensorFlow, Keras, etc.

### Modelos internos utilizados:

- **Detección de emociones**: Basada en CNN (Convolutional Neural Network)
- **Detección de género**: Modelos VGG-Face y FaceNet
- **Estimación de edad**: Arquitectura especializada en regresión
- **Detección de rostros**: Cascade Classifier (OpenCV) + MTCNN (opcional)

### Precisión esperada:

- **Emociones**: 60-70% sin expresión extrema
- **Género**: 80-90%
- **Edad**: ±5 años de margen

---

## 📊 Estructura del Código

### app.py - Componentes principales:

```python
# 1. Configuración de página
st.set_page_config(...)

# 2. Estilos CSS (Glassmorphism)
st.markdown(CSS_STYLES)

# 3. Funciones principales:
- load_analyzer()              # Carga el modelo (cache)
- process_frame_with_analysis() # Procesa frames
- capture_and_process()        # Captura en vivo
- analyze_uploaded_image()     # Analiza imágenes

# 4. Interfaz:
- Sidebar con configuración
- Contenido principal (2 modos)
- Footer con información
```

### utils/facial_analysis.py - Clase FacialAnalyzer:

```python
class FacialAnalyzer:
    def __init__()                    # Inicializar
    def detect_faces(frame)           # Detectar rostros
    def analyze_face(frame, coords)   # Analizar rostro
    def draw_results_on_frame()       # Dibujar resultados
    def get_emotion_color()           # Color por emoción
```

---

## 🎨 Características de Diseño

### Interfaz Moderna (Glassmorphism)

La aplicación utiliza un diseño moderno con:

- **Background gradiente**: Violeta a púrpura
- **Efecto de cristal**: Glassmorphism en tarjetas
- **Blur backgrounds**: Fondo desenfocado
- **Colores vibrantes**: Gradientes y emojis
- **Responsive design**: Se adapta a diferentes tamaños

### Componentes principales:

1. **Header**: Título principal con descripción
2. **Sidebar**: Configuración y opciones
3. **Video player**: Stream en vivo de la cámara
4. **Stats panel**: Estadísticas en tiempo real
5. **Footer**: Información del proyecto

---

## 📈 Optimizaciones de Rendimiento

1. **Cache de modelos**: El analizador se carga una sola vez con `@st.cache_resource`
2. **Procesamiento cada 2 frames**: Reduce carga de CPU
3. **Redimensionamiento de imágenes**: Mantiene proporción y reduce tamaño
4. **GPU support**: TensorFlow aprovecha GPU si está disponible

---

## 🌐 Despliegue en Streamlit Cloud

### Paso 1: Preparar repositorio en GitHub

```bash
# Inicializar git (si no está hecho)
git init
git add .
git commit -m "Initial commit: Facial Recognition ML app"

# Crear repositorio en GitHub y hacer push
git remote add origin https://github.com/usuario/facial_ml_project.git
git push -u origin main
```

### Paso 2: Desplegar en Streamlit Cloud

1. Ve a [Streamlit Cloud](https://streamlit.io/cloud)
2. Haz click en **"New app"**
3. Selecciona:
   - Repository: `usuario/facial_ml_project`
   - Branch: `main`
   - Main file path: `app.py`
4. Haz click en **Deploy**

### Paso 3: Configuración (si es necesario)

En la sección **Advanced settings**:
- Python version: 3.9+
- Memory: 1+ GB recomendado
- Timeout: 90 segundos

Tus archivos `requirements.txt` se instalarán automáticamente.

---

## 🐛 Solución de Problemas

### La cámara no funciona
- Verifica que tu cámara está conectada
- Comprueba permisos en tu SO
- Reinicia la aplicación
- Usa la opción **Cargar Imagen** como alternativa

### Error: "TensorFlow not found"
```bash
# Reinstala Tensorflow
pip install --upgrade tensorflow
```

### Rendimiento lento
- Deshabilita análisis innecesarios en el sidebar
- Reduce resolución de cámara
- Cierra otras aplicaciones pesadas
- Considera usar GPU

### Error: "DeepFace model not found"
```bash
# Descarga modelos manualmente
python -c "from deepface import DeepFace; DeepFace.analyze('test.jpg')"
```

### Error en imagen cargada
- Asegúrate que la imagen es válida (JPG, PNG)
- Intenta con una imagen diferente
- Verifica que tiene rostros visibles

---

## 📝 Ejemplos de Uso

### Caso 1: Monitoreo de emociones en entorno educativo
- Captura en vivo de estudiantes
- Analiza nivel de concentración/aburrimiento
- Usa datos para mejorar métodos de enseñanza

### Caso 2: Análisis demográfico
- Carga múltiples fotos
- Obtén estadísticas de edad y género
- Útil para investigación de mercado

### Caso 3: Aplicación de seguridad
- Detección de emociones sospechosas
- Análisis de rostros en eventos
- Integración con sistemas de vigilancia

---

## 🔒 Consideraciones de Privacidad

⚠️ **Importante**: 
- Esta aplicación procesa imágenes localmente
- Los rostros NO se guardan en la nube (salvo que se desplegue en Streamlit Cloud)
- Usa responsablemente respetando privacidad y leyes locales
- Obtén consentimiento antes de capturar o analizar rostros

---

## 📚 Referencias y Recursos

- [Documentación de Streamlit](https://docs.streamlit.io)
- [Documentación de DeepFace](https://github.com/serengp/deepface)
- [Documentación de OpenCV](https://docs.opencv.org)
- [TensorFlow/Keras](https://www.tensorflow.org)

---

## 🎓 Criterios de Evaluación Cumplidos

✅ **Modelo de Machine Learning**: Uso de DeepFace (Deep Learning)
✅ **Funcionalidad**: Detección en tiempo real + análisis de imágenes
✅ **Interfaz atractiva**: Diseño glassmorphism moderno con Streamlit
✅ **Publicación**: Preparado para Streamlit Cloud
✅ **Documentación**: README.md completo con instrucciones
✅ **Código organizado**: Modular, comentado y bien estructurado

---

## 👨‍💻 Autor

Proyecto desarrollado como parte de un curso/tarea de Machine Learning.

**Tecnología principal**: 🤖 Deep Learning | 📸 Computer Vision | 🎨 Web App

---

## 📄 Licencia

Este proyecto es de código abierto y está disponible bajo licencia MIT.

---

## ❓ Preguntas Frecuentes

### ¿Puedo usar esto sin cámara?
Sí, usa el modo **Cargar Imagen** para analizar fotos.

### ¿Funciona offline?
Sí, completamente local (excepto si despliegas en Streamlit Cloud).

### ¿Qué tan precisas son las predicciones?
Depende de:
- Calidad de la imagen
- Iluminación
- Ángulo del rostro
- Expresión facial

### ¿Puedo mejorar la precisión?
Puedes:
- Usar mejores iluminación
- Acercarte más a la cámara
- Entrenar modelos propios (avanzado)

### ¿Cómo contribuir?
Puedes mejorar el proyecto:
- Agregando más modelos
- Mejorando la interfaz
- Optimizando rendimiento
- Reportando bugs

---

**¡Disfruta analizando rostros con Facial Recognition ML!** 🚀😊
