"""
Aplicación de Reconocimiento Facial en Tiempo Real con Streamlit
Detecta emociones, género y edad usando DeepFace y OpenCV
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import sys
from pathlib import Path
import warnings
import logging

# Suprimir warnings de deprecación
warnings.filterwarnings('ignore')

# Configurar logging de Streamlit
logging.getLogger('streamlit').setLevel(logging.ERROR)

# Agregar carpeta utils al path
sys.path.insert(0, str(Path(__file__).parent))

from utils.facial_analysis import FacialAnalyzer, convert_frame_to_display, resize_frame


# ==================== CONFIGURACIÓN DE PÁGINA ====================
st.set_page_config(
    page_title="Reconocedor Facial ML",
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados (Glassmorphism)
st.markdown("""
    <style>
    /* Estilos generales */
    body {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: #fff;
    }
    
    /* Header styling */
    .main-header {
        text-align: center;
        padding: 20px;
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.2);
        margin-bottom: 20px;
    }
    
    /* Cards styling */
    .metric-card {
        background: rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        border-radius: 15px;
        border: 1px solid rgba(255, 255, 255, 0.2);
        padding: 20px;
        margin: 10px 0;
    }
    
    /* Botones estilizados */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 10px 20px;
        border-radius: 10px;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 16px rgba(0,0,0,0.2);
    }
    
    /* Sidebar styling */
    .sidebar .sidebar-content {
        background: rgba(255, 255, 255, 0.05);
    }
    </style>
""", unsafe_allow_html=True)


# ==================== INICIALIZACIÓN DE SESIÓN ====================
@st.cache_resource
def load_analyzer():
    """Carga el analizador facial una sola vez (cache)."""
    return FacialAnalyzer()


# Inicializar variables de sesión
if 'toggle_emotion' not in st.session_state:
    st.session_state.toggle_emotion = True
if 'toggle_gender' not in st.session_state:
    st.session_state.toggle_gender = True
if 'toggle_age' not in st.session_state:
    st.session_state.toggle_age = True
if 'camera_running' not in st.session_state:
    st.session_state.camera_running = False
if 'invert_gender' not in st.session_state:
    st.session_state.invert_gender = False
if 'filter_enabled' not in st.session_state:
    st.session_state.filter_enabled = False
if 'selected_filter' not in st.session_state:
    st.session_state.selected_filter = 'ninguno'


# ==================== FUNCIONES PRINCIPALES ====================
def process_frame_with_analysis(frame, analyzer, show_emotion, show_gender, show_age):
    """
    Procesa un frame para detectar y analizar rostros.
    
    Args:
        frame: Frame capturado de la cámara
        analyzer: Instancia de FacialAnalyzer
        show_emotion: Mostrar emociones
        show_gender: Mostrar género
        show_age: Mostrar edad
    
    Returns:
        Frame procesado con anotaciones y estadísticas
    """
    # Detectar rostros
    faces = analyzer.detect_faces(frame)
    
    stats = {
        'faces_detected': len(faces),
        'emotions': [],
        'genders': [],
        'ages': []
    }
    
    # Procesar cada rostro detectado
    for face_coords in faces:
        try:
            # Analizar rostro
            analysis = analyzer.analyze_face(
                frame,
                face_coords,
                analyze_emotion=show_emotion,
                analyze_gender=show_gender,
                analyze_age=show_age
            )
            
            if analysis:
                # APLICAR CORRECCIONES ANTES DE PROCESAR
                if st.session_state.invert_gender and 'gender' in analysis:
                    # Invertir género en el objeto analysis
                    gender_val = analysis['gender']
                    if isinstance(gender_val, dict):
                        # Si es diccionario, invertir las claves
                        analysis['gender'] = {k: (1-v) if isinstance(v, float) else v for k, v in gender_val.items()}
                    else:
                        # Si es string
                        gender_lower = str(gender_val).lower().strip()
                        if any(x in gender_lower for x in ['woman', 'female', 'mujer', 'femenino']):
                            analysis['gender'] = 'Man'
                        else:
                            analysis['gender'] = 'Woman'
                
                # Dibujar resultados
                frame = analyzer.draw_results_on_frame(
                    frame,
                    face_coords,
                    analysis,
                    show_emotion=show_emotion,
                    show_gender=show_gender,
                    show_age=show_age
                )
                
                # Recopilar estadísticas
                if show_emotion and 'dominant_emotion' in analysis:
                    stats['emotions'].append(analysis['dominant_emotion'])
                
                if show_gender and 'gender' in analysis:
                    # Extraer valor string del gender (puede ser dict o string)
                    gender_val = analysis['gender']
                    if isinstance(gender_val, dict):
                        # Si es diccionario {Man: X, Woman: Y}, elegir el de mayor valor
                        gender_dict_norm = {}
                        for k, v in gender_val.items():
                            k_lower = str(k).lower().strip()
                            gender_dict_norm[k_lower] = v
                        
                        # Si hay 'woman' key, comparar probabilidades
                        if 'woman' in gender_dict_norm:
                            woman_prob = gender_dict_norm.get('woman', 0)
                            man_prob = gender_dict_norm.get('man', 0)
                            gender = 'Woman' if woman_prob >= man_prob else 'Man'
                        else:
                            gender = max(gender_dict_norm, key=gender_dict_norm.get)
                    else:
                        gender = str(gender_val).strip()
                    
                    # Convertir a formato legible
                    gender_lower = str(gender).lower().strip()
                    if any(x in gender_lower for x in ['woman', 'female', 'mujer', 'femenino', 'f', 'w']):
                        gender_text = "Mujer 👩"
                    elif any(x in gender_lower for x in ['man', 'male', 'hombre', 'masculino', 'm']):
                        gender_text = "Hombre 👨"
                    else:
                        gender_text = "Desconocido"
                    stats['genders'].append(gender_text)
                
                if show_age and 'age' in analysis:
                    # Asegurar que age sea número
                    try:
                        age_val = int(float(analysis['age']))
                        stats['ages'].append(age_val)
                    except:
                        pass
        
        except Exception as e:
            st.warning(f"Error procesando rostro: {str(e)}")
            continue
    
    # APLICAR FILTROS SI ESTÁN HABILITADOS
    if st.session_state.filter_enabled and st.session_state.selected_filter != 'ninguno':
        frame = analyzer.apply_filter(frame, st.session_state.selected_filter)
    
    return frame, stats


def capture_and_process(analyzer, duration_seconds=30):
    """
    Captura video en tiempo real y procesa cada frame.
    
    Args:
        analyzer: Instancia de FacialAnalyzer
        duration_seconds: Duración de la captura (no usado con Streamlit)
    """
    # Crear placeholders para video y estadísticas
    col_video, col_stats = st.columns([3, 1])
    
    with col_video:
        video_placeholder = st.empty()
    
    with col_stats:
        stats_placeholder = st.empty()
    
    # Capturar video
    cap = cv2.VideoCapture(0)
    
    # Configurar propiedades de la cámara - OPTIMIZADO para velocidad
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)   # Reducido de 640 para más velocidad
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)  # Reducido de 480 para más velocidad
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    frame_counter = 0
    import time
    
    try:
        while st.session_state.camera_running:
            ret, frame = cap.read()
            
            if not ret:
                st.error("Error al capturar video")
                break
            
            # Procesar cada frame (resolución reducida ya lo hace rápido)
            processed_frame, stats = process_frame_with_analysis(
                frame,
                analyzer,
                st.session_state.toggle_emotion,
                st.session_state.toggle_gender,
                st.session_state.toggle_age
            )
            
            # Mostrar video - ACTUALIZAR EN CADA FRAME
            frame_rgb = convert_frame_to_display(processed_frame)
            video_placeholder.image(frame_rgb)
            
            # Mostrar estadísticas
            with stats_placeholder.container():
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("👤 Rostros", stats['faces_detected'])
                
                with col2:
                    if stats['genders']:
                        # Los géneros ya vienen procesados (strings)
                        gender_counts = {}
                        for g in stats['genders']:
                            gender_counts[g] = gender_counts.get(g, 0) + 1
                        main_gender = list(gender_counts.keys())[0]
                        st.metric("👨 Género", main_gender)
                
                with col3:
                    if stats['ages']:
                        # Las edades ya vienen como números
                        avg_age = np.mean(stats['ages'])
                        st.metric("🎂 Edad promedio", f"{avg_age:.0f}")
                
                # Emociones detectadas
                if stats['emotions']:
                    emotion_counts = {}
                    for em in stats['emotions']:
                        emotion_counts[em] = emotion_counts.get(em, 0) + 1
                    
                    st.write("**Emociones detectadas:**")
                    cols = st.columns(len(emotion_counts))
                    for col, (em, count) in zip(cols, emotion_counts.items()):
                        with col:
                            st.write(f"✓ {em}")
            
            frame_counter += 1
            
            # Pequeña pausa para no saturar CPU pero mantener fluidez
            time.sleep(0.01)
    
    except Exception as e:
        st.error(f"Error durante captura: {str(e)}")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()


def analyze_uploaded_image(image_path, analyzer):
    """
    Analiza una imagen cargada por el usuario.
    
    Args:
        image_path: Ruta de la imagen
        analyzer: Instancia de FacialAnalyzer
    """
    # Leer imagen
    frame = cv2.imread(image_path)
    
    if frame is None:
        st.error("No se pudo cargar la imagen")
        return
    
    # Redimensionar si es muy grande
    frame = resize_frame(frame, width=800)
    
    # Procesar imagen
    processed_frame, stats = process_frame_with_analysis(
        frame,
        analyzer,
        st.session_state.toggle_emotion,
        st.session_state.toggle_gender,
        st.session_state.toggle_age
    )
    
    # Mostrar resultados
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📸 Imagen Original")
        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    with col2:
        st.subheader("✨ Imagen Procesada")
        st.image(convert_frame_to_display(processed_frame))
    
    # Mostrar estadísticas
    st.subheader("📊 Resultados del Análisis")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("👤 Rostros detectados", stats['faces_detected'])
    
    if stats['emotions']:
        with col2:
            emotion_counts = {}
            for em in stats['emotions']:
                emotion_counts[em] = emotion_counts.get(em, 0) + 1
            top_emotion = max(emotion_counts, key=emotion_counts.get)
            st.metric("😊 Emoción dominante", top_emotion)
    
    if stats['ages']:
        with col3:
            st.metric("🎂 Edad promedio", f"{np.mean(stats['ages']):.1f} años")
    
    # Mostrar detalles
    if stats['emotions'] or stats['genders'] or stats['ages']:
        st.write("---")
        st.write("**Detalles por rostro detectado:**")
        
        for i, (emotion, gender, age) in enumerate(zip(
            stats['emotions'] + [None] * (stats['faces_detected'] - len(stats['emotions'])),
            stats['genders'] + [None] * (stats['faces_detected'] - len(stats['genders'])),
            stats['ages'] + [None] * (stats['faces_detected'] - len(stats['ages']))
        )):
            st.write(f"**Rostro {i+1}:**")
            if emotion:
                st.write(f"  • Emoción: {emotion}")
            if gender:
                st.write(f"  • Género: {gender}")
            if age:
                st.write(f"  • Edad: ~{int(age)} años")


# ==================== SIDEBAR - CONFIGURACIÓN ====================
with st.sidebar:
    st.markdown("### ⚙️ Configuración")
    st.divider()
    
    # Opciones de análisis
    st.markdown("**Habilitar análisis de:**")
    st.session_state.toggle_emotion = st.checkbox("😊 Emociones", value=st.session_state.toggle_emotion)
    st.session_state.toggle_gender = st.checkbox("👥 Género", value=st.session_state.toggle_gender)
    st.session_state.toggle_age = st.checkbox("🎂 Edad", value=st.session_state.toggle_age)
    
    st.divider()
    
    # Opciones de filtros
    st.markdown("**🎭 Filtros tipo Snapchat:**")
    st.session_state.filter_enabled = st.checkbox("Habilitar filtros", value=False)
    
    if st.session_state.filter_enabled:
        st.session_state.selected_filter = st.selectbox(
            "Selecciona un filtro:",
            ["ninguno", "perro", "gafas", "bigote", "corona", "mascara"],
            index=0
        )
    else:
        st.session_state.selected_filter = "ninguno"
    
    st.divider()
    
    # Opciones de corrección (si DeepFace falla)
    st.markdown("**🔧 Correcciones (si el modelo falla):**")
    st.session_state.invert_gender = st.checkbox(
        "Invertir género detectado",
        value=False,
        help="Usa esto si el modelo siempre detecta género al revés"
    )
    
    st.divider()
    
    # Información del proyecto
    st.markdown("### 📋 Información")
    st.info(
        "**Facial Recognition ML**\n\n"
        "Aplicación interactiva para reconocimiento facial en tiempo real.\n\n"
        "Detecta:\n"
        "• 😊 Emociones (7 tipos)\n"
        "• 👥 Género\n"
        "• 🎂 Edad aproximada\n\n"
        "Tecnología: DeepFace + OpenCV\n\n"
        "⚠️ Nota: El modelo tiene ~80-90% precisión en género. Si falla, usa 'Invertir género'."
    )
    
    st.divider()
    
    # Modo de operación
    st.markdown("### 🚀 Modo de Operación")
    mode = st.radio(
        "Selecciona modo:",
        ["📹 Captura en Vivo", "🖼️ Cargar Imagen"],
        label_visibility="collapsed"
    )
    
    st.divider()
    
    # Créditos
    st.markdown(
        """
        ---
        **Desarrollado con:**
        - 🎨 [Streamlit](https://streamlit.io)
        - 👤 [DeepFace](https://github.com/serengp/deepface)
        - 📸 [OpenCV](https://opencv.org)
        """
    )


# ==================== CONTENIDO PRINCIPAL ====================
# Header
st.markdown("""
    <div class="main-header">
        <h1>👤 Reconocimiento Facial con ML</h1>
        <p style="font-size: 16px; margin: 10px 0;">
            Detección de emociones, género y edad en tiempo real
        </p>
    </div>
""", unsafe_allow_html=True)

# Contenido principal
if mode == "📹 Captura en Vivo":
    st.markdown("## 📹 Captura en Tiempo Real")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("▶️ Iniciar Cámara", key="start_camera"):
            st.session_state.camera_running = True
            capture_and_process(load_analyzer())
    
    with col2:
        if st.button("⏹️ Detener Cámara", key="stop_camera"):
            st.session_state.camera_running = False
    
    st.info(
        "📌 **Instrucciones:**\n"
        "1. Presiona 'Iniciar Cámara' para comenzar\n"
        "2. Asegúrate de que tu cámara está conectada\n"
        "3. Los rostros serán detectados automáticamente\n"
        "4. Presiona 'Detener Cámara' para finalizar"
    )

else:  # Modo de cargar imagen
    st.markdown("## 🖼️ Análisis de Imagen")
    
    uploaded_file = st.file_uploader(
        "Carga una imagen para análisis:",
        type=['jpg', 'jpeg', 'png', 'bmp']
    )
    
    if uploaded_file is not None:
        # Guardar imagen temporalmente
        import tempfile
        import os
        
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_path = os.path.join(tmpdir, "temp_image.jpg")
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Analizar
            analyze_uploaded_image(temp_path, load_analyzer())
    else:
        st.warning("Por favor, carga una imagen para comenzar el análisis")
        
        # Mostrar ejemplos
        st.markdown("### 💡 Sugerencias")
        st.write(
            "• Utiliza imágenes de rostros claramente visibles\n"
            "• Asegúrate de que la iluminación es adecuada\n"
            "• Formatos soportados: JPG, PNG, BMP"
        )

# Footer
st.divider()
st.markdown(
    """
    <div style="text-align: center; color: #999; font-size: 12px;">
        Facial Recognition ML © 2026 | 
        Powered by Streamlit | 
        <a href="https://github.com" style="color: #667eea; text-decoration: none;">GitHub</a>
    </div>
    """,
    unsafe_allow_html=True
)
