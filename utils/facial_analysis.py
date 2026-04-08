"""
Módulo de análisis facial - Funciones auxiliares para detección de emociones, género y edad.
"""

import cv2
import numpy as np
import warnings
import os
import logging
from typing import Dict, Tuple, Optional, List
import tempfile
from pathlib import Path

# Suprimir warnings
warnings.filterwarnings('ignore')
logging.getLogger('tensorflow').setLevel(logging.ERROR)
logging.getLogger('deepface').setLevel(logging.ERROR)

from deepface import DeepFace
import streamlit as st

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False


class FacialAnalyzer:
    """
    Clase para realizar análisis facial usando DeepFace.
    Detecta: emociones, género, edad y rostros.
    """
    
    def __init__(self):
        """Inicializa el analizador facial."""
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Cargar cascadas adicionales para mejor detección
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        
        self.emotion_dict = {
            'happy': 'Feliz 😊',
            'sad': 'Triste 😢',
            'angry': 'Enojado 😠',
            'surprise': 'Sorprendido 😲',
            'fear': 'Miedo 😨',
            'disgust': 'Asco 🤢',
            'neutral': 'Neutral 😐'
        }
        
    def detect_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detecta rostros en un frame usando Haar Cascade.
        
        Args:
            frame: Frame de la cámara (imagen en formato BGR de OpenCV)
        
        Returns:
            Lista de tuplas (x, y, w, h) para cada rostro detectado
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # MEJORA: Parámetros más sensibles para mejor detección
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,      # Reducido de 1.1 (más sensible)
            minNeighbors=3,        # Reducido de 5 (detecta más rostros)
            minSize=(20, 20),      # Reducido de 30 (detecta rostros pequeños)
            maxSize=(frame.shape[0], frame.shape[1]),  # Máximo tamaño del frame
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        return faces
    
    def analyze_face(
        self, 
        frame: np.ndarray, 
        face_coords: Tuple[int, int, int, int],
        analyze_emotion: bool = True,
        analyze_gender: bool = True,
        analyze_age: bool = True
    ) -> Optional[Dict]:
        """
        Analiza un rostro detectado para obtener emociones, género y edad.
        Incluye mejoras de preprocesamiento para mejor precisión.
        
        Args:
            frame: Frame de la cámara
            face_coords: Coordenadas del rostro (x, y, w, h)
            analyze_emotion: Si incluir análisis de emociones
            analyze_gender: Si incluir análisis de género
            analyze_age: Si incluir análisis de edad
        
        Returns:
            Diccionario con resultados del análisis o None si hay error
        """
        try:
            x, y, w, h = face_coords
            # Extraer región del rostro
            face_roi = frame[y:y+h, x:x+w].copy()
            
            if face_roi.size == 0 or face_roi.shape[0] < 10 or face_roi.shape[1] < 10:
                return None
            
            # MEJORA: Preprocesamiento de imagen para mejor detección
            # Aumentar contraste y claridad
            lab = cv2.cvtColor(face_roi, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            # CLAHE (Contrast Limited Adaptive Histogram Equalization)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            
            # Fusionar canales
            enhanced_roi = cv2.merge([l, a, b])
            face_roi = cv2.cvtColor(enhanced_roi, cv2.COLOR_LAB2BGR)
            
            # Configurar análisis
            actions = []
            if analyze_emotion:
                actions.append('emotion')
            if analyze_gender:
                actions.append('gender')
            if analyze_age:
                actions.append('age')
            
            if not actions:
                return None
            
            # Guardar ROI temporalmente para DeepFace (DeepFace necesita una ruta de archivo)
            with tempfile.TemporaryDirectory() as tmpdir:
                temp_path = os.path.join(tmpdir, 'face.jpg')
                # Guardar la imagen del rostro mejorada
                cv2.imwrite(temp_path, face_roi)
                
                # Realizar análisis con DeepFace usando la ruta temporal
                try:
                    result = DeepFace.analyze(
                        img_path=temp_path,
                        actions=actions,
                        enforce_detection=False,
                        silent=True
                    )
                    
                    if isinstance(result, list) and len(result) > 0:
                        analysis_result = result[0]
                        return analysis_result
                    
                    return None
                except Exception as inner_e:
                    return None
            
        except Exception as e:
            return None
    
    def draw_results_on_frame(
        self,
        frame: np.ndarray,
        face_coords: Tuple[int, int, int, int],
        analysis_result: Dict,
        show_emotion: bool = True,
        show_gender: bool = True,
        show_age: bool = True
    ) -> np.ndarray:
        """
        Dibuja los resultados del análisis sobre el frame.
        
        Args:
            frame: Frame original
            face_coords: Coordenadas del rostro
            analysis_result: Resultados del análisis
            show_emotion: Mostrar emoción
            show_gender: Mostrar género
            show_age: Mostrar edad
        
        Returns:
            Frame con los resultados dibujados
        """
        x, y, w, h = face_coords
        
        # Dibujar rectángulo alrededor del rostro
        color = (0, 255, 0)  # Verde
        thickness = 2
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, thickness)
        
        # Preparar texto con resultados
        text_lines = []
        y_offset = y - 10
        
        if show_emotion and 'dominant_emotion' in analysis_result:
            emotion = self.emotion_dict.get(
                analysis_result['dominant_emotion'],
                analysis_result['dominant_emotion']
            )
            text_lines.append(f"Emoción: {emotion}")
        
        if show_gender and 'gender' in analysis_result:
            try:
                gender_val = analysis_result['gender']
                
                # Manejar diferentes formatos con más robustez
                if isinstance(gender_val, dict):
                    # Si es diccionario {Man: X, Woman: Y}, elegir el de mayor valor
                    # Pero normalizar las claves primero
                    gender_dict_norm = {}
                    for k, v in gender_val.items():
                        k_lower = str(k).lower().strip()
                        gender_dict_norm[k_lower] = v
                    
                    # Si hay 'woman' key, usar ese valor
                    if 'woman' in gender_dict_norm:
                        woman_prob = gender_dict_norm.get('woman', 0)
                        man_prob = gender_dict_norm.get('man', 0)
                        gender = 'Woman' if woman_prob >= man_prob else 'Man'
                    else:
                        # Si no, elegir el máximo
                        gender = max(gender_dict_norm, key=gender_dict_norm.get)
                else:
                    # Si es string, usarlo directamente
                    gender = str(gender_val).strip()
                
                # Convertir a formato legible con mejor detección
                gender_lower = str(gender).lower().strip()
                if any(x in gender_lower for x in ['woman', 'female', 'mujer', 'femenino', 'f', 'w']):
                    gender_text = "Mujer 👩"
                elif any(x in gender_lower for x in ['man', 'male', 'hombre', 'masculino', 'm']):
                    gender_text = "Hombre 👨"
                else:
                    # Default - intentar usar el valor original
                    gender_text = "No definido"
                
                text_lines.append(f"Género: {gender_text}")
            except Exception as e:
                pass
        
        if show_age and 'age' in analysis_result:
            try:
                age = analysis_result['age']
                # Asegurar que sea número
                age_val = int(float(age))
                text_lines.append(f"Edad: ~{age_val} años")
            except:
                pass
        
        # Dibujar texto - MEJORADO PARA LEGIBILIDAD
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 1.2  # Aumentado de 0.6
        font_color = (255, 255, 255)  # Blanco
        bg_color = (0, 0, 0)  # Negro para contraste
        thickness = 2
        
        for i, text in enumerate(text_lines):
            # Obtener tamaño del texto
            text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
            
            # Posicionar encima del rostro
            text_x = x + 5
            text_y = y - 10 - (i * 35)  # Espaciado mayor entre líneas
            
            # Crear fondo más grande y visible
            padding = 8
            cv2.rectangle(
                frame,
                (text_x - padding, text_y - text_size[1] - padding),
                (text_x + text_size[0] + padding, text_y + padding),
                bg_color,
                -1
            )
            
            # Dibujar borde para mayor contraste
            cv2.rectangle(
                frame,
                (text_x - padding, text_y - text_size[1] - padding),
                (text_x + text_size[0] + padding, text_y + padding),
                (0, 255, 0),
                2
            )
            
            # Dibujar texto
            cv2.putText(
                frame,
                text,
                (text_x, text_y),
                font,
                font_scale,
                font_color,
                thickness,
                cv2.LINE_AA
            )
        
        return frame
    
    def get_emotion_color(self, emotion: str) -> Tuple[int, int, int]:
        """
        Retorna un color RGB basado en la emoción detectada.
        
        Args:
            emotion: Nombre de la emoción
        
        Returns:
            Tupla RGB (B, G, R) para OpenCV
        """
        emotion_colors = {
            'happy': (0, 255, 255),      # Amarillo
            'sad': (255, 0, 0),          # Azul
            'angry': (0, 0, 255),        # Rojo
            'surprise': (0, 255, 255),   # Amarillo
            'fear': (128, 0, 128),       # Púrpura
            'disgust': (0, 165, 255),    # Naranja
            'neutral': (128, 128, 128)   # Gris
        }
        return emotion_colors.get(emotion, (200, 200, 200))
    
    def apply_filter(self, frame: np.ndarray, filter_name: str) -> np.ndarray:
        """
        Aplica filtros PNG con posicionamiento preciso usando landmarks faciales.
        
        Args:
            frame: Frame de entrada
            filter_name: Nombre del filtro ('perro', 'gafas', 'bigote', 'corona', 'mascara')
        
        Returns:
            Frame con el filtro aplicado
        """
        if filter_name == 'ninguno':
            return frame
        
        # Ruta a la carpeta de filtros
        filter_dir = Path(__file__).parent.parent / 'filtros'
        filter_path = filter_dir / f'{filter_name}.png'
        
        if not filter_path.exists():
            return frame
        
        try:
            # Cargar imagen del filtro
            filter_img = cv2.imread(str(filter_path), cv2.IMREAD_UNCHANGED)
            if filter_img is None:
                return frame
            
            # Intentar usar MediaPipe para landmarks precisos
            if HAS_MEDIAPIPE:
                return self._apply_filter_mediapipe(frame, filter_img, filter_name)
            else:
                return self._apply_filter_enhanced(frame, filter_img, filter_name)
        
        except Exception as e:
            pass
        
        return frame
    
    def _apply_filter_mediapipe(self, frame: np.ndarray, filter_img: np.ndarray, 
                                filter_name: str) -> np.ndarray:
        """Aplica filtro usando MediaPipe para landmarks precisos."""
        try:
            mp_face_detection = mp.solutions.face_detection
            
            with mp_face_detection.FaceDetection(
                model_selection=1, min_detection_confidence=0.5) as face_detection:
                
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_detection.process(rgb_frame)
                
                if not results.detections:
                    return frame
                
                h, w, _ = frame.shape
                
                for detection in results.detections:
                    bbox = detection.location_data.relative_bounding_box
                    x = int(bbox.xmin * w)
                    y = int(bbox.ymin * h)
                    box_w = int(bbox.width * w)
                    box_h = int(bbox.height * h)
                    
                    # Aplicar el filtro según el tipo
                    if filter_name == 'perro':
                        frame = self._blend_filter_mediapipe(
                            frame, filter_img, x, y, box_w, box_h,
                            width_mult=1.0, height_mult=1.0, 
                            y_offset=-int(box_h * 0.05))
                    
                    elif filter_name == 'bigote':
                        frame = self._blend_filter_mediapipe(
                            frame, filter_img, x, y, box_w, box_h,
                            width_mult=0.7, height_mult=0.3,
                            y_offset=int(box_h * 0.35))
                    
                    elif filter_name == 'mascara':
                        frame = self._blend_filter_mediapipe(
                            frame, filter_img, x, y, box_w, box_h,
                            width_mult=0.9, height_mult=0.55,
                            y_offset=int(box_h * 0.15))
                    
                    elif filter_name == 'gafas':
                        frame = self._blend_filter_mediapipe(
                            frame, filter_img, x, y, box_w, box_h,
                            width_mult=1.1, height_mult=0.4,
                            y_offset=int(box_h * 0.1))
                    
                    elif filter_name == 'corona':
                        frame = self._blend_filter_mediapipe(
                            frame, filter_img, x, y, box_w, box_h,
                            width_mult=1.15, height_mult=0.45,
                            y_offset=-int(box_h * 0.2))
                
                return frame
        
        except Exception as e:
            return self._apply_filter_enhanced(frame, filter_img, filter_name)
    
    def _blend_filter_mediapipe(self, frame: np.ndarray, filter_img: np.ndarray,
                               x: int, y: int, box_w: int, box_h: int,
                               width_mult: float, height_mult: float, 
                               y_offset: int = 0) -> np.ndarray:
        """Mezcla el filtro en el frame con MediaPipe."""
        try:
            # Calcular tamaño del filtro
            filter_w = int(box_w * width_mult)
            filter_h = int(box_h * height_mult)
            
            # Calcular posición
            pos_x = x + (box_w - filter_w) // 2
            pos_y = y + y_offset
            
            # Redimensionar filtro
            filter_resized = cv2.resize(filter_img, (filter_w, filter_h), 
                                       interpolation=cv2.INTER_AREA)
            
            # Aplicar blend
            self._blend_overlay(frame, filter_resized, pos_x, pos_y)
        
        except:
            pass
        
        return frame
    
    def _apply_filter_enhanced(self, frame: np.ndarray, filter_img: np.ndarray,
                              filter_name: str) -> np.ndarray:
        """Aplica filtro con algoritmo mejorado sin MediaPipe."""
        faces = self.detect_faces(frame)
        
        for (x, y, w, h) in faces:
            try:
                # Calcular puntos clave más precisos
                center_x = x + w // 2
                center_y = y + h // 2
                
                # Proporciones faciales precisas
                eyes_y = y + int(h * 0.35)
                nose_y = y + int(h * 0.55)
                mouth_y = y + int(h * 0.75)
                
                # Tamaños optimizados por filtro
                if filter_name == 'perro':
                    filter_w = int(w * 1.0)
                    filter_h = int(h * 1.0)
                    pos_y = y - int(h * 0.05)
                
                elif filter_name == 'bigote':
                    filter_w = int(w * 0.65)
                    filter_h = int(h * 0.28)
                    pos_y = nose_y + int(h * 0.08)
                
                elif filter_name == 'mascara':
                    filter_w = int(w * 0.85)
                    filter_h = int(h * 0.52)
                    pos_y = y + int(h * 0.12)
                
                elif filter_name == 'gafas':
                    filter_w = int(w * 1.05)
                    filter_h = int(h * 0.38)
                    pos_y = eyes_y
                
                elif filter_name == 'corona':
                    filter_w = int(w * 1.1)
                    filter_h = int(h * 0.42)
                    pos_y = y - int(h * 0.2)
                
                else:
                    continue
                
                pos_x = center_x - filter_w // 2
                
                # Redimensionar y blendear
                filter_resized = cv2.resize(filter_img, (filter_w, filter_h), 
                                           interpolation=cv2.INTER_AREA)
                
                self._blend_overlay(frame, filter_resized, pos_x, pos_y)
            
            except Exception as e:
                pass
        
        return frame
    
    def _blend_overlay(self, frame: np.ndarray, overlay: np.ndarray, 
                       x: int, y: int) -> None:
        """Blendea un overlay con el frame."""
        try:
            h_overlay, w_overlay = overlay.shape[:2]
            
            # Límites del frame
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(frame.shape[1], x + w_overlay)
            y2 = min(frame.shape[0], y + h_overlay)
            
            # Ajuste de overlay si se sale de bordes
            ox1 = max(0, -x)
            oy1 = max(0, -y)
            ox2 = ox1 + (x2 - x1)
            oy2 = oy1 + (y2 - y1)
            
            if y2 > y1 and x2 > x1 and oy2 > oy1 and ox2 > ox1:
                frame_roi = frame[y1:y2, x1:x2]
                
                if len(overlay.shape) == 3 and overlay.shape[2] == 4:
                    overlay_bgr = overlay[oy1:oy2, ox1:ox2, :3]
                    alpha = overlay[oy1:oy2, ox1:ox2, 3].astype(float) / 255.0
                    
                    for c in range(3):
                        frame_roi[:, :, c] = (
                            frame_roi[:, :, c] * (1 - alpha) + 
                            overlay_bgr[:, :, c] * alpha
                        ).astype(np.uint8)
        
        except:
            pass


def convert_frame_to_display(frame: np.ndarray) -> np.ndarray:
    """
    Convierte un frame BGR de OpenCV a RGB para Streamlit.
    
    Args:
        frame: Frame en formato BGR
    
    Returns:
        Frame en formato RGB
    """
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def resize_frame(frame: np.ndarray, width: int = 640) -> np.ndarray:
    """
    Redimensiona un frame manteniendo la proporción de aspecto.
    
    Args:
        frame: Frame original
        width: Ancho deseado
    
    Returns:
        Frame redimensionado
    """
    height = int(frame.shape[0] * (width / frame.shape[1]))
    return cv2.resize(frame, (width, height))
