# 📍 Deep Learning Multimodal para la Predicción del Engagement en Points of Interest

## 📖 Descripción del Proyecto

Este proyecto desarrolla un **modelo de Deep Learning multimodal** para predecir el nivel de engagement de Points of Interest (POIs) combinando:

- 🖼 Información visual (imágenes)
- 📊 Metadatos estructurados

El problema se formula como una **clasificación multiclase**, donde cada POI se asigna a una de cuatro categorías de engagement.

El proyecto cubre el pipeline completo:

- Preparación de datos  
- Análisis exploratorio (EDA)  
- Ingeniería de características  
- Diseño de arquitectura multimodal  
- Entrenamiento y evaluación  
- Análisis de errores  
- Comparación de experimentos  

---

## 📂 Descripción del Dataset

Cada POI incluye:

- Una imagen asociada  
- Variables estructuradas  
- Métricas de interacción (Likes, Dislikes, Visits)

Se definieron dos métricas de engagement:

### 1️⃣ Engagement ponderado por popularidad

```python
engagement_score = (Likes - Dislikes) * log(1 + Visits)
```

Aumenta el peso de POIs con alto tráfico sin crecimiento lineal excesivo.

### 2️⃣ Engagement normalizado (seleccionado como variable objetivo)
```python
engagement_score2 = (Likes - Dislikes) / (1 + Visits)
```

Esta métrica:

- Reduce el sesgo por popularidad
- Genera una señal más estable
- Refleja mejor el engagement relativo

### 🔍 Análisis Exploratorio de Datos (EDA)

Se realizó:

- Análisis de distribución de clases
- Estudio de correlaciones
- Detección de outliers
- Evaluación del desbalance

Observaciones clave

-Desbalance moderado entre clases

-Señal predictiva tanto en imágenes como en metadatos

-Riesgo potencial de overfitting

### 🏗 Arquitectura del Modelo
#### 🔀 Enfoque Multimodal

El modelo combina:

-Rama CNN → procesamiento de imágenes

-Rama MLP → procesamiento de metadatos

-Fusión tardía mediante concatenación

Este enfoque permite que cada modalidad aprenda representaciones independientes antes de combinar la información.

### 🖼 Rama Visual – CNN

Se utiliza una red convolucional para extraer patrones espaciales jerárquicos.

Ventajas:

-Captura estructura espacial
-Reduce número de parámetros frente a redes densas
-Adecuada para procesamiento de imágenes

### 📊 Rama de Metadatos – MLP

Una red fully-connected procesa las variables estructuradas.

Ventajas:

-Modela relaciones no lineales

-Genera representación compacta contextual

### 🔗 Estrategia de Fusión

Las representaciones de ambas ramas se concatenan antes de la capa final de clasificación.

Ventajas:

-Simplicidad e interpretabilidad

-Permite interacción tardía entre modalidades

### 🚫 Prevención de Data Leakage

Se aplicaron medidas estrictas:

-Normalización calculada solo sobre el conjunto de entrenamiento

-Data augmentation aplicado únicamente en entrenamiento

-Separación estricta entre train, validation y test

-Re-inicialización independiente del modelo y optimizador en cada experimento

### 🔄 Experimento con Data Augmentation

Se compararon dos configuraciones:

1️⃣ Sin data augmentation
2️⃣ Con data augmentation (rotaciones, flips, jitter de color)

**Resultados observados**

Reducción del overfitting

Menor brecha entre train y validation

Mayor estabilidad en validación

***Análisis por clase***

Clase 0 → rendimiento estable

Clase 1 → mejora en recall y F1

Clase 2 → aumento de recall pero menor precisión

Clase 3 → ligera degradación

***Resultados finales (con augmentation):***

Accuracy ≈ 76%

Macro F1 ≈ 0.79

### ⚠️ Problemas Detectados y Solucionados
**1️⃣ Desalineación de índices**

Se corrigió usando reset_index() antes de concatenar DataFrames.

**2️⃣ Error en formato de tensores de imagen**

Conversión de (H, W, C) → (C, H, W) para compatibilidad con PyTorch.

**3️⃣ Re-inicialización incompleta del modelo**

Se detectó que era necesario reiniciar tanto:

-Parámetros del modelo

-Estado del optimizador

### 📈 Resumen de Resultados

El modelo muestra:

-Capacidad predictiva moderada

-Mejor generalización con data augmentation

-Rendimiento dependiente de la clase

Aunque no es suficiente para automatización total, puede ser útil como sistema de apoyo.

### 🧠 Aprendizajes Clave

-La fusión multimodal mejora la capacidad representacional.

-El data augmentation reduce overfitting, pero afecta clases de manera diferente.

-El análisis por clase es esencial.

-La correcta gestión de experimentos es crítica.
### 🚀 Posibles Mejoras Futuras

-Early stopping

-Optimización de hiperparámetros

-Uso de CNN preentrenadas

-Técnicas avanzadas de data augmentation

-Interpretabilidad (Grad-CAM)

-Aumento del tamaño del dataset

### 🛠 Tecnologías Utilizadas

-Python

-PyTorch

-NumPy

-Pandas

-Matplotlib

-Scikit-learn

### 👩‍💻 Autora
Ruijia (Rebeca) Gu
