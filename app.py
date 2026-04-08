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

# Estilos CSS personalizados MEJORADOS Y ANIMADOS
st.markdown("""
    <style>
    /* =============== ANIMACIONES =============== */
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
    }
    
    @keyframes slideIn {
        from { opacity: 0; transform: translateX(-20px); }
        to { opacity: 1; transform: translateX(0); }
    }
    
    /* =============== FONDO PRINCIPAL =============== */
    .main {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e) !important;
        background-attachment: fixed !important;
    }
    
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e) !important;
    }
    
    [data-testid="stMain"] {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e) !important;
    }
    
    /* =============== SIDEBAR =============== */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a0033 0%, #330066 50%, #1a0033 100%) !important;
    }
    
    [data-testid="stSidebarNav"] {
        background: transparent !important;
    }
    
    /* =============== HEADER PRINCIPAL =============== */
    .main-header {
        text-align: center;
        padding: 40px 20px;
        background: linear-gradient(135deg, rgba(76, 175, 255, 0.15) 0%, rgba(102, 51, 153, 0.15) 100%);
        backdrop-filter: blur(20px);
        border-radius: 25px;
        border: 2px solid rgba(102, 200, 255, 0.4);
        margin-bottom: 30px;
        animation: slideIn 0.8s ease-out;
        box-shadow: 0 20px 60px rgba(76, 175, 255, 0.2);
    }
    
    .main-header h1 {
        background: linear-gradient(135deg, #4cbfff, #a855f7, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 3.5em;
        font-weight: 900;
        margin: 0;
        text-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
        animation: float 3s ease-in-out infinite;
    }
    
    .main-header p {
        color: #e0e0e0;
        font-size: 1.3em;
        margin-top: 10px;
        font-weight: 500;
    }
    
    /* =============== SECCIÓN DE CAPTURA =============== */
    .capture-section {
        background: linear-gradient(135deg, rgba(76, 175, 255, 0.12) 0%, rgba(102, 51, 153, 0.12) 100%);
        backdrop-filter: blur(15px);
        border-radius: 20px;
        border: 2px solid rgba(76, 175, 255, 0.3);
        padding: 30px;
        margin: 20px 0;
        animation: slideIn 0.8s ease-out 0.2s both;
        box-shadow: 0 15px 50px rgba(76, 175, 255, 0.1);
    }
    
    .capture-section h2 {
        color: #4cbfff;
        font-size: 2em;
        margin-bottom: 20px;
        text-shadow: 0 2px 10px rgba(0, 0, 0, 0.3);
    }
    
    .capture-section p {
        color: #c0c0c0;
        font-size: 1.1em;
    }
    
    /* =============== BOTONES MEJORADOS =============== */
    .stButton > button {
        background: linear-gradient(135deg, #4cbfff 0%, #a855f7 100%) !important;
        color: white !important;
        border: none !important;
        padding: 12px 30px !important;
        border-radius: 15px !important;
        font-weight: bold !important;
        font-size: 1.1em !important;
        transition: all 0.4s cubic-bezier(0.23, 1, 0.320, 1) !important;
        box-shadow: 0 5px 20px rgba(76, 175, 255, 0.4) !important;
        text-transform: uppercase !important;
        letter-spacing: 1px !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-4px) scale(1.05) !important;
        box-shadow: 0 10px 30px rgba(76, 175, 255, 0.6) !important;
    }
    
    .stButton > button:active {
        transform: translateY(-2px) scale(0.98) !important;
    }
    
    /* =============== CARDS MÉTRICAS =============== */
    .metric-card {
        background: linear-gradient(135deg, rgba(76, 175, 255, 0.12) 0%, rgba(168, 85, 247, 0.12) 100%);
        backdrop-filter: blur(15px);
        border-radius: 18px;
        border: 2px solid rgba(76, 175, 255, 0.3);
        padding: 25px;
        margin: 15px 0;
        animation: float 3s ease-in-out infinite;
        box-shadow: 0 10px 40px rgba(76, 175, 255, 0.1);
        transition: all 0.3s ease;
    }
    
    .metric-card:hover {
        border-color: rgba(168, 85, 247, 0.6);
        box-shadow: 0 15px 50px rgba(168, 85, 247, 0.2);
        transform: translateY(-5px);
    }
    
    .metric-card h3 {
        color: #4cbfff;
        font-weight: 700;
    }
    
    .metric-card li {
        color: #c0c0c0;
    }
    
    /* =============== INSTRUCCIONES =============== */
    .instructions {
        background: linear-gradient(135deg, rgba(76, 175, 255, 0.12) 0%, rgba(168, 85, 247, 0.12) 100%);
        border-left: 4px solid #4cbfff;
        border-radius: 10px;
        padding: 20px;
        margin: 20px 0;
        color: #e0e0e0;
        animation: slideIn 0.8s ease-out 0.4s both;
        backdrop-filter: blur(10px);
    }
    
    .instructions h3 {
        color: #4cbfff;
        margin-top: 0;
    }
    
    .instructions ol {
        padding-left: 25px;
    }
    
    .instructions li {
        margin: 10px 0;
        line-height: 1.6;
        color: #c0c0c0;
    }
    
    /* =============== TEXTO PRINCIPAL =============== */
    h1, h2, h3 {
        color: #e0e0e0 !important;
    }
    
    p, li {
        color: #c0c0c0 !important;
    }
    
    /* =============== CHECKBOX Y TOGGLE =============== */
    .stCheckbox {
        animation: slideIn 0.6s ease-out;
    }
    
    .stCheckbox label {
        color: #c0c0c0 !important;
        font-weight: 500;
        font-size: 1.05em;
    }
    
    /* =============== SELECT BOXES =============== */
    .stSelectbox {
        animation: slideIn 0.6s ease-out;
    }
    
    .stSelectbox label {
        color: #c0c0c0 !important;
        font-weight: 600;
        font-size: 1.05em;
    }
    
    .stSelectbox > div > div {
        background: rgba(51, 0, 102, 0.6) !important;
        border: 1px solid rgba(76, 175, 255, 0.3) !important;
        color: #e0e0e0 !important;
    }
    
    /* =============== EXPANDABLE HEADERS =============== */
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, rgba(76, 175, 255, 0.15) 0%, rgba(168, 85, 247, 0.15) 100%);
        border-radius: 12px;
        border: 1px solid rgba(76, 175, 255, 0.3);
        color: #e0e0e0 !important;
        font-weight: 600;
        padding: 12px;
        transition: all 0.3s ease;
    }
    
    .streamlit-expanderHeader:hover {
        background: linear-gradient(135deg, rgba(76, 175, 255, 0.25) 0%, rgba(168, 85, 247, 0.25) 100%);
        border-color: rgba(76, 175, 255, 0.5);
    }
    
    /* =============== EFFECTS SCROLL =============== */
    ::-webkit-scrollbar {
        width: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(255, 255, 255, 0.05);
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #4cbfff, #a855f7);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #a855f7, #ec4899);
    }
    
    /* =============== FOOTER =============== */
    .footer {
        text-align: center;
        color: #808080;
        font-size: 0.9em;
        margin-top: 40px;
        padding-top: 30px;
        border-top: 1px solid rgba(76, 175, 255, 0.1);
    }
    
    .footer a {
        color: #4cbfff;
        text-decoration: none;
        transition: all 0.3s ease;
    }
    
    .footer a:hover {
        color: #a855f7;
        text-decoration: underline;
    }
    
    /* =============== RESPONSIVE =============== */
    @media (max-width: 768px) {
        .main-header h1 {
            font-size: 2.5em;
        }
        
        .stButton > button {
            width: 100%;
            padding: 15px 20px;
        }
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
    st.markdown("""
        <div style="text-align: center; margin-bottom: 20px;">
            <h2 style="background: linear-gradient(135deg, #e73c7e, #ee7752); 
                       -webkit-background-clip: text; 
                       -webkit-text-fill-color: transparent; 
                       background-clip: text; 
                       margin: 0;">
                ⚙️ CONFIGURACIÓN
            </h2>
        </div>
    """, unsafe_allow_html=True)
    st.divider()
    
    # Opciones de análisis
    st.markdown("""
        <h3 style="color: #23d5ab; margin-top: 20px; margin-bottom: 15px;">
            📊 Habilitar Análisis
        </h3>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 3])
    with col1:
        st.markdown("😊")
    with col2:
        st.session_state.toggle_emotion = st.checkbox("Emociones", value=st.session_state.toggle_emotion)
    
    col1, col2 = st.columns([1, 3])
    with col1:
        st.markdown("👥")
    with col2:
        st.session_state.toggle_gender = st.checkbox("Género", value=st.session_state.toggle_gender)
    
    col1, col2 = st.columns([1, 3])
    with col1:
        st.markdown("🎂")
    with col2:
        st.session_state.toggle_age = st.checkbox("Edad", value=st.session_state.toggle_age)
    
    st.divider()
    
    # Opciones de filtros
    st.markdown("""
        <h3 style="color: #23a6d5; margin-top: 20px; margin-bottom: 15px;">
            🎭 FILTROS SNAPCHAT
        </h3>
    """, unsafe_allow_html=True)
    
    st.session_state.filter_enabled = st.checkbox("🎬 Habilitar filtros", value=False)
    
    if st.session_state.filter_enabled:
        st.session_state.selected_filter = st.selectbox(
            "⬇️ Selecciona un filtro:",
            ["ninguno", "perro", "gafas", "bigote", "corona", "mascara"],
            index=0,
            help="Elige el filtro que deseas aplicar"
        )
        st.markdown("""
            <div style="background: rgba(35, 213, 171, 0.1); 
                        border-left: 3px solid #23d5ab; 
                        padding: 10px; 
                        border-radius: 5px; 
                        font-size: 12px; 
                        color: #c0c0c0;">
                ✨ El filtro se aplicará en tiempo real sobre los rostros detectados
            </div>
        """, unsafe_allow_html=True)
    else:
        st.session_state.selected_filter = "ninguno"
    
    st.divider()
    
    # Opciones de corrección
    st.markdown("""
        <h3 style="color: #ee7752; margin-top: 20px; margin-bottom: 15px;">
            🔧 CORRECCIONES
        </h3>
    """, unsafe_allow_html=True)
    
    st.session_state.invert_gender = st.checkbox(
        "↔️ Invertir género detectado",
        value=False,
        help="Activa esto si el modelo siempre detecta el género al revés"
    )
    
    st.divider()
    
    # Modo de operación
    st.markdown("""
        <h3 style="color: #e73c7e; margin-top: 20px; margin-bottom: 15px;">
            🚀 MODO DE OPERACIÓN
        </h3>
    """, unsafe_allow_html=True)
    
    mode = st.radio(
        "Selecciona modo:",
        ["📹 Captura en Vivo", "🖼️ Cargar Imagen"],
        label_visibility="collapsed"
    )
    
    st.divider()
    
    # Información del proyecto
    st.markdown("""
        <h3 style="color: #23d5ab; margin-top: 25px; margin-bottom: 15px;">
            ℹ️ INFORMACIÓN
        </h3>
    """, unsafe_allow_html=True)
    
    st.markdown("""
        <div style="background: linear-gradient(135deg, rgba(35, 213, 171, 0.2), rgba(35, 170, 213, 0.2)); 
                    border-radius: 10px; 
                    padding: 15px; 
                    border-left: 4px solid #23d5ab;">
            <h4 style="color: #23d5ab; margin-top: 0;">Facial Recognition ML</h4>
            <p style="font-size: 13px; color: #c0c0c0; margin: 8px 0;">
                ✨ Detección facial en tiempo real con IA
            </p>
            
            <h4 style="color: #e0e0e0; margin: 12px 0 8px 0; font-size: 13px;">Detecta:</h4>
            <ul style="font-size: 12px; color: #c0c0c0; margin: 5px 0;">
                <li>😊 Emociones (7 tipos)</li>
                <li>👥 Género (Hombre/Mujer)</li>
                <li>🎂 Edad aproximada</li>
                <li>🎭 Filtros interactivos</li>
            </ul>
            
            <p style="font-size: 11px; color: #888; margin: 12px 0 0 0;">
                ⚠️ Precisión ~80-90% en género. Usa correcciones si es necesario.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    # Tecnologías
    st.markdown("""
        <div style="text-align: center; margin-top: 20px;">
            <h4 style="color: #888; font-size: 12px; margin-bottom: 10px;">TECNOLOGÍAS</h4>
            <p style="font-size: 11px; color: #666; line-height: 1.8;">
                🎨 Streamlit<br>
                👤 DeepFace<br>
                📸 OpenCV<br>
                🤖 MediaPipe
            </p>
        </div>
        
        <div style="text-align: center; margin-top: 20px; padding-top: 20px; border-top: 1px solid rgba(255,255,255,0.1);">
            <p style="font-size: 10px; color: #666;">
                © 2026 | 
                <a href="https://github.com/achury2000/facial_project" style="color: #e73c7e; text-decoration: none;">
                    GitHub
                </a>
            </p>
        </div>
    """, unsafe_allow_html=True)


# ==================== CONTENIDO PRINCIPAL ====================
# Header MEJORADO
st.markdown("""
    <div class="main-header">
        <h1>👤 Reconocimiento Facial con ML</h1>
        <p>✨ Detección de emociones, género y edad en tiempo real ✨</p>
        <p style="font-size: 13px; color: #999; margin-top: 15px;">
            Powered by Streamlit | DeepFace | OpenCV
        </p>
    </div>
""", unsafe_allow_html=True)

# Contenido principal
if mode == "📹 Captura en Vivo":
    st.markdown("""
        <div class="capture-section">
            <h2>🎥 Captura en Tiempo Real</h2>
            <p>Presiona el botón para comenzar a capturar y analizar rostros en vivo</p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([2, 2, 1])
    
    with col1:
        if st.button("▶️  INICIAR CÁMARA", key="start_camera", use_container_width=True):
            st.session_state.camera_running = True
            capture_and_process(load_analyzer())
    
    with col2:
        if st.button("⏹️  DETENER CÁMARA", key="stop_camera", use_container_width=True):
            st.session_state.camera_running = False
    
    with col3:
        st.markdown("")  # Espaciador
    
    st.markdown("""
        <div class="instructions">
            <h3>🎯 Instrucciones:</h3>
            <ol>
                <li><strong>Presiona 'Iniciar Cámara'</strong> para comenzar la captura</li>
                <li><strong>Asegúrate</strong> de que tu cámara está conectada</li>
                <li><strong>Los rostros</strong> serán detectados automáticamente</li>
                <li><strong>Presiona 'Detener Cámara'</strong> para finalizar la captura</li>
            </ol>
        </div>
    """, unsafe_allow_html=True)

else:  # Modo de cargar imagen
    st.markdown("""
        <div class="capture-section">
            <h2>🖼️ Análisis de Imagen</h2>
            <p>Carga una imagen para realizar análisis facial detallado</p>
        </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "📤 Selecciona una imagen para análisis:",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Soporta imágenes en formato JPG, JPE, PNG y BMP"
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
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
                <div class="metric-card">
                    <h3>💡 Recomendaciones</h3>
                    <ul>
                        <li>✓ Rostros claramente visibles</li>
                        <li>✓ Buena iluminación</li>
                        <li>✓ Sin accesorios que tapen la cara</li>
                        <li>✓ Formatos: JPG, PNG, BMP</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
                <div class="metric-card">
                    <h3>📊 Qué Detectamos</h3>
                    <ul>
                        <li>😊 Emociones (7 tipos)</li>
                        <li>👥 Género (Hombre/Mujer)</li>
                        <li>🎂 Edad (aproximada)</li>
                        <li>🎭 Filtros Snapchat</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)

# Footer mejorado
st.divider()
st.markdown(
    """
    <div class="footer">
        <p style="margin: 10px 0; font-size: 14px; font-weight: 600;">
            🚀 Facial Recognition ML v2.0 © 2026
        </p>
        <p>
            Powered by 
            <a href="https://streamlit.io">Streamlit</a> | 
            <a href="https://github.com/achury2000/facial_project">GitHub</a> | 
            <a href="https://deepface.ai">DeepFace</a>
        </p>
        <p style="font-size: 11px; margin-top: 15px; color: #666;">
            ⚡ Detección en tiempo real • 🎭 Filtros interactivos • 📊 Análisis ML
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
