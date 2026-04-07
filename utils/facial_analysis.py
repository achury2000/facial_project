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
        Aplica filtros PNG ajustados precisamente a la cara basándose en landmarks.
        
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
        
        # Si no existe la imagen del filtro, retornar frame sin cambios
        if not filter_path.exists():
            return frame
        
        try:
            # Cargar la imagen del filtro con canal alpha
            filter_img = cv2.imread(str(filter_path), cv2.IMREAD_UNCHANGED)
            
            if filter_img is None:
                return frame
            
            # Detectar rostros
            faces = self.detect_faces(frame)
            
            for (x, y, w, h) in faces:
                try:
                    # Calcular puntos de referencia basados en proporciones faciales
                    center_x = x + w // 2
                    center_y = y + h // 2
                    
                    # Landmarks estimados
                    left_eye = (x + w // 4, y + h // 3)
                    right_eye = (x + 3 * w // 4, y + h // 3)
                    nose = (center_x, center_y)
                    forehead = (center_x, y - h // 4)
                    chin = (center_x, y + h + h // 6)
                    
                    # Calcular tamaño del filtro según el tipo
                    if filter_name == 'gafas':
                        # Gafas sobre los ojos - más ancho
                        filter_width = int(w * 1.2)
                        filter_height = int(h * 0.5)
                        filter_scale = (filter_width, filter_height)
                        # Posicionar sobre los ojos
                        pos_x = center_x - filter_width // 2
                        pos_y = y + h // 6
                    
                    elif filter_name == 'bigote':
                        # Bigote sobre la nariz/boca
                        filter_width = int(w * 0.8)
                        filter_height = int(h * 0.4)
                        filter_scale = (filter_width, filter_height)
                        pos_x = center_x - filter_width // 2
                        pos_y = center_y - filter_height // 3
                    
                    elif filter_name == 'corona':
                        # Corona en la frente, más arriba
                        filter_width = int(w * 1.3)
                        filter_height = int(h * 0.6)
                        filter_scale = (filter_width, filter_height)
                        pos_x = center_x - filter_width // 2
                        pos_y = y - h // 3
                    
                    elif filter_name == 'perro':
                        # Orejas y cara de perro - cubrir toda la cara
                        filter_width = int(w * 1.4)
                        filter_height = int(h * 1.4)
                        filter_scale = (filter_width, filter_height)
                        pos_x = center_x - filter_width // 2
                        pos_y = center_y - filter_height // 2 - h // 8
                    
                    elif filter_name == 'mascara':
                        # Máscara en el centro de la cara
                        filter_width = int(w * 1.1)
                        filter_height = int(h * 0.7)
                        filter_scale = (filter_width, filter_height)
                        pos_x = center_x - filter_width // 2
                        pos_y = center_y - filter_height // 2 + h // 6
                    
                    else:
                        # Fallback genérico
                        filter_width = int(w * 1.2)
                        filter_height = int(h * 0.8)
                        filter_scale = (filter_width, filter_height)
                        pos_x = center_x - filter_width // 2
                        pos_y = center_y - filter_height // 2
                    
                    # Redimensionar filtro
                    filter_resized = cv2.resize(filter_img, filter_scale, 
                                               interpolation=cv2.INTER_AREA)
                    
                    # Asegurar que el filtro no sale de los bordes del frame
                    x1 = max(0, pos_x)
                    y1 = max(0, pos_y)
                    x2 = min(frame.shape[1], pos_x + filter_width)
                    y2 = min(frame.shape[0], pos_y + filter_height)
                    
                    # Ajustar el recorte del filtro si se sale de los bordes
                    fx1 = max(0, -pos_x)
                    fy1 = max(0, -pos_y)
                    fx2 = fx1 + (x2 - x1)
                    fy2 = fy1 + (y2 - y1)
                    
                    # Extraer región del frame donde se aplicará el filtro
                    if y2 > y1 and x2 > x1 and fy2 > fy1 and fx2 > fx1:
                        frame_roi = frame[y1:y2, x1:x2]
                        
                        # Si el filtro tiene canal alpha (4 canales)
                        if len(filter_resized.shape) == 3 and filter_resized.shape[2] == 4:
                            filter_bgr = filter_resized[:, :, :3]
                            alpha = filter_resized[:, :, 3].astype(float) / 255.0
                            
                            # Extraer el recorte del filtro
                            filter_roi = filter_bgr[fy1:fy2, fx1:fx2]
                            alpha_roi = alpha[fy1:fy2, fx1:fx2]
                            
                            # Mezclar usando el canal alpha (blend)
                            for c in range(3):
                                frame_roi[:, :, c] = (frame_roi[:, :, c] * (1 - alpha_roi) + 
                                                     filter_roi[:, :, c] * alpha_roi).astype(np.uint8)
                        else:
                            # Si es BGR (3 canales)
                            filter_roi = filter_resized[fy1:fy2, fx1:fx2, :3]
                            frame_roi[:] = filter_roi
                        
                        # Actualizar el frame
                        frame[y1:y2, x1:x2] = frame_roi
                
                except Exception as e:
                    pass  # Si hay error con un rostro, continuar con los demás
        
        except Exception as e:
            pass  # Si hay error general, retornar el frame sin cambios
        
        return frame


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
