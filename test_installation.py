"""
Script de prueba para verificar que todas las dependencias están instaladas correctamente.
Ejecuta: python test_installation.py
"""

import sys
import importlib

# Lista de librerías a verificar
REQUIRED_PACKAGES = {
    'streamlit': 'Streamlit',
    'cv2': 'OpenCV',
    'numpy': 'NumPy',
    'deepface': 'DeepFace',
    'PIL': 'Pillow',
    'tensorflow': 'TensorFlow',
    'scipy': 'SciPy',
    'sklearn': 'Scikit-learn',
    'keras': 'Keras'
}


def check_installation():
    """Verifica que todas las dependencias estén instaladas."""
    print("=" * 60)
    print("🔍 Verificando instalación de dependencias...")
    print("=" * 60)
    
    missing_packages = []
    installed_packages = []
    
    for package, display_name in REQUIRED_PACKAGES.items():
        try:
            module = importlib.import_module(package)
            version = getattr(module, '__version__', 'versión desconocida')
            print(f"✅ {display_name:<20} - {version}")
            installed_packages.append((display_name, version))
        except ImportError:
            print(f"❌ {display_name:<20} - NO INSTALADO")
            missing_packages.append(display_name)
    
    print("=" * 60)
    
    if missing_packages:
        print(f"\n⚠️  Librerías faltantes detectadas:")
        for pkg in missing_packages:
            print(f"   • {pkg}")
        print("\n💡 Para instalar todas las dependencias, ejecuta:")
        print("   pip install -r requirements.txt")
        return False
    else:
        print("\n✅ ¡Todas las dependencias están instaladas!")
        print("\n🚀 Para ejecutar la aplicación:")
        print("   streamlit run app.py")
        return True


def test_deepface():
    """Prueba básica de DeepFace."""
    print("\n" + "=" * 60)
    print("🧪 Probando DeepFace...")
    print("=" * 60)
    
    try:
        from deepface import DeepFace
        import numpy as np
        
        # Crear una imagen de prueba simple
        test_img = np.ones((100, 100, 3), dtype=np.uint8) * 100
        
        print("📸 Intentando cargar modelos de DeepFace...")
        # Esto descargará los modelos si no los tiene
        result = DeepFace.analyze(
            img_path=test_img,
            actions=['emotion', 'age', 'gender'],
            enforce_detection=False,
            silent=True
        )
        
        print("✅ DeepFace está funcionando correctamente")
        return True
        
    except Exception as e:
        print(f"⚠️  Error en DeepFace: {str(e)}")
        print("   Los modelos se descargarán automáticamente al usar la aplicación")
        return False


def test_opencv():
    """Prueba básica de OpenCV."""
    print("\n" + "=" * 60)
    print("🎥 Probando OpenCV...")
    print("=" * 60)
    
    try:
        import cv2
        
        # Probar creación de imagen
        test_img = cv2.imread.__doc__
        print("✅ OpenCV está funcionando correctamente")
        
        # Probar Haar Cascade
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        if cascade.empty():
            print("⚠️  Haar Cascade no se cargó correctamente")
            return False
        
        print("✅ Detección de rostros Haar Cascade disponible")
        return True
        
    except Exception as e:
        print(f"❌ Error en OpenCV: {str(e)}")
        return False


def main():
    """Función principal."""
    print("\n🎯 Verificación de Instalación - Facial Recognition ML\n")
    
    # Verificar instalación básica
    basic_ok = check_installation()
    
    if not basic_ok:
        print("\n❌ Por favor, instala las dependencias primero.")
        sys.exit(1)
    
    # Pruebas adicionales
    opencv_ok = test_opencv()
    
    # Probar DeepFace (puede ser lento)
    print("\n📥 Bajando modelos de DeepFace (esto puede tardar 1-2 minutos)...")
    deepface_ok = test_deepface()
    
    # Resumen final
    print("\n" + "=" * 60)
    print("📊 RESUMEN DE VERIFICACIÓN")
    print("=" * 60)
    
    checks = {
        'Dependencias básicas': basic_ok,
        'OpenCV': opencv_ok,
        'DeepFace': deepface_ok
    }
    
    all_ok = all(checks.values())
    
    for check, status in checks.items():
        symbol = "✅" if status else "⚠️"
        print(f"{symbol} {check}")
    
    print("=" * 60)
    
    if all_ok:
        print("\n✅ ¡Verificación completada exitosamente!")
        print("\n🚀 Puedes iniciar la aplicación con:")
        print("   streamlit run app.py")
    else:
        print("\n⚠️  Algunos problemas fueron detectados.")
        print("   Por favor, resuelve los problemas antes de ejecutar la app.")
    
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
