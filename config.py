"""
Configuración centralizada de la aplicación Streamlit
Puedes modificar estos valores para personalizar el comportamiento
"""

# ==================== CONFIGURACIÓN DE VIDEO ====================
VIDEO_FRAME_WIDTH = 640
VIDEO_FRAME_HEIGHT = 480
VIDEO_FPS = 30

# Procesar cada N frames (mejora rendimiento)
FRAME_SKIP = 2

# ==================== CONFIGURACIÓN DE ANÁLISIS ====================
# Escala de detección (1.1-1.3, menor = más lento pero más preciso)
FACE_SCALE_FACTOR = 1.1

# Mínimo de vecinos para considerar una detección válida
MIN_NEIGHBORS = 5

# ==================== CONFIGURACIÓN DE EMOCIONES ====================
EMOTIONS = {
    'happy': ('Feliz', '😊', (0, 255, 255)),      # Amarillo
    'sad': ('Triste', '😢', (255, 0, 0)),          # Azul
    'angry': ('Enojado', '😠', (0, 0, 255)),        # Rojo
    'surprise': ('Sorprendido', '😲', (0, 255, 255)),  # Amarillo
    'fear': ('Miedo', '😨', (128, 0, 128)),        # Púrpura
    'disgust': ('Asco', '🤢', (0, 165, 255)),      # Naranja
    'neutral': ('Neutral', '😐', (128, 128, 128))  # Gris
}

# ==================== TEMAS Y ESTILOS ====================
# Colores principales
PRIMARY_COLOR = "#667eea"
SECONDARY_COLOR = "#764ba2"
SUCCESS_COLOR = "#00D084"
WARNING_COLOR = "#FF6C3A"
DANGER_COLOR = "#FF0000"

# ==================== TÍTULOS Y TEXTOS ====================
APP_TITLE = "Reconocimiento Facial con ML"
APP_EMOJI = "👤"
APP_DESCRIPTION = "Detección de emociones, género y edad en tiempo real"

# ==================== LIMITES Y CONFIGURACIÓN ====================
MAX_IMAGE_WIDTH = 800  # Ancho máximo de imagen para procesamiento
MIN_FACE_SIZE = (30, 30)  # Tamaño mínimo de rostro a detectar
MAX_FACES = 10  # Máximo de rostros a procesar por frame

# ==================== MENSAJES ====================
MESSAGES = {
    'welcome': 'Bienvenido a Facial Recognition ML',
    'no_camera': 'No se detectó cámara. Por favor, verifica la conexión.',
    'no_faces': 'No se detectaron rostros en la imagen.',
    'processing': 'Procesando...',
    'error': 'Ocurrió un error durante el procesamiento.'
}
