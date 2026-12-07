# Verificación de Edad con Visión Artificial en *Good Seed*

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-%23FF6F00.svg?style=for-the-badge&logo=TensorFlow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-%23D00000.svg?style=for-the-badge&logo=Keras&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-success?style=for-the-badge)

## Descripción del Proyecto
La cadena de supermercados **Good Seed** busca evaluar si los métodos de **visión artificial y aprendizaje profundo (*Deep Learning*)** permiten estimar de manera confiable la edad de los clientes a partir de fotografías capturadas en el área de pago, con dos objetivos principales de negocio:

1. **Personalización comercial:** Analizar hábitos de compra por grupos etarios y ofrecer productos acordes al perfil demográfico de cada cliente.
2. **Cumplimiento normativo:** Apoyar la supervisión en caja para prevenir la venta de alcohol a menores de edad.

El problema se aborda como una tarea de **regresión visual** utilizando el **Error Absoluto Medio (MAE)** como métrica de evaluación, con el objetivo técnico de alcanzar un error inferior a **8.0 años**.

---

## Conjunto de Datos
El dataset utilizado cuenta con **7,591 fotografías** etiquetadas sin valores nulos ni duplicados:
* `labels.csv`: Contiene los nombres de archivo (`file_name`) y la edad real (`real_age`, con rango de **1 a 100 años**, media de **31.2 años** y mediana de **29 años**).
* `final_files/`: Carpeta con las imágenes faciales (no incluida en el repositorio por tamaño).

### Principales Hallazgos del EDA
* **Concentración etaria:** El **80.2 %** de las imágenes corresponde a adultos (≥ 18 años) y el **19.8 %** a menores (< 18 años), con mayor densidad entre los 18 y 40 años.
* **Picos en edades redondeadas:** Se observan repuntes en múltiplos de 5 y 10 (25, 30, 40, 50 años), lo que introduce ruido natural en las etiquetas.
* **Preprocesamiento:** Redimensionamiento a `(224, 224, 3)`, normalización `rescale=1.0/255` y aumento de datos moderado únicamente en entrenamiento (`horizontal_flip=True`, evitando volteos verticales).

---

## Arquitectura y Entrenamiento
Se implementó **aprendizaje por transferencia (*Transfer Learning*)** con la siguiente configuración:
* **Base (*Backbone*):** `ResNet50` preentrenada en `ImageNet` (`include_top=False`) con *fine-tuning* completo.
* **Capas superiores:** `GlobalAveragePooling2D()` + capa densa de salida `Dense(1, activation='relu')`.
* **Compilación y entrenamiento:** Optimizador `Adam(learning_rate=0.0001)`, función de pérdida `mean_squared_error`, métrica `mae`, tamaño de lote `16` y **20 épocas** ejecutadas en **plataforma GPU (NVIDIA T4)**.

---

## Resultados Clave

| Conjunto | Imágenes | Loss Final (MSE) | MAE Final (Años) | Meta del Proyecto |
| :--- | :---: | :---: | :---: | :---: |
| **Entrenamiento (75 %)** | 5,694 | 9.98 | 2.39 | — |
| **Validación (25 %)** | 1,897 | 59.38 | **5.75** | **< 8.00 años (Cumplida)** |

### Conclusiones de Negocio
* **Marketing y segmentación (Alta viabilidad):** Un margen de error promedio de **±5.75 años** permite clasificar con eficacia a los clientes en grandes grupos demográficos.
* **Control de venta de alcohol (Uso como alerta preventiva):** No debe usarse como reemplazo automático del criterio humano en edades cercanas a la mayoría de edad. Se recomienda configurarlo como una **alerta en caja** que solicite identificación física siempre que la edad estimada sea menor a **25 años**.

---

## Estructura del Repositorio

```text
├── proyecto_iteracion_01_tp.ipynb   # Notebook principal con EDA, modelado, resultados y conclusiones
├── run_model_on_gpu.py              # Script modular generado para entrenamiento en GPU
├── labels.csv                       # Archivo de etiquetas (file_name, real_age)
├── requirements.txt                 # Dependencias del proyecto
├── .gitignore                       # Archivos y carpetas excluidos de Git
└── README.md                        # Documentación del proyecto
```

---

## Instalación y Uso

1. **Clonar el repositorio:**
   ```bash
   git clone https://github.com
   cd TU_REPOSITORIO
   ```

2. **Instalar las dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ejecutar el cuaderno o el script de entrenamiento:**
   * Abre `proyecto_iteracion_01_tp.ipynb` en Jupyter Notebook / JupyterLab para explorar el análisis completo.
   * Asegúrate de colocar la carpeta `final_files/` junto a `labels.csv` si deseas reentrenar el modelo con `run_model_on_gpu.py`.


## Ver el análisis completo
👉 [Haz clic aquí para ver el código y los gráficos interactivos](verificacion_de_edad_con_vision_artificial_en_Good_Seed.ipynb)


