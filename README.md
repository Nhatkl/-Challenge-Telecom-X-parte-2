# TelecomX - Análisis y Predicción de Churn de Clientes (Parte 2)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TU_USUARIO/TU_REPOSITORIO/blob/main/TelecomX_Parte2_Analysis.ipynb)

## Descripción del Proyecto

Este proyecto tiene como objetivo desarrollar un modelo de Machine Learning para predecir la **tasa de cancelación de clientes (churn)** para la empresa de telecomunicaciones ficticia **TelecomX**.

Utilizando un conjunto de datos de clientes que ya ha sido limpiado y preprocesado en una fase anterior (`datos_tratados.csv`), este notebook se enfoca en la fase de modelado predictivo. Se construyen y evalúan tres modelos de clasificación diferentes para identificar a los clientes con mayor riesgo de abandonar la compañía, lo que permite a la empresa tomar medidas proactivas para retenerlos.

## Objetivos del Análisis

1.  **Analizar** la variable objetivo `Churn` y su relación con las variables predictoras.
2.  **Preparar** los datos para el modelado, incluyendo la codificación de variables categóricas y el escalado de variables numéricas.
3.  **Entrenar y evaluar** tres modelos de Machine Learning diferentes:
    *   Regresión Logística
    *   Random Forest
    *   Gradient Boosting
4.  **Comparar** el rendimiento de los modelos utilizando métricas clave como Accuracy, Precisión, Recall, F1-Score y AUC-ROC.
5.  **Identificar** las variables más influyentes en la predicción del churn.
6.  **Seleccionar el mejor modelo** y utilizarlo para generar predicciones sobre nuevos datos.
7.  **Extraer conclusiones** y recomendaciones de negocio basadas en los resultados.

## Dataset

El análisis se basa en el archivo `datos_tratados.csv`, el cual contiene **7,267 registros** de clientes con **24 columnas**. Algunas de las características más relevantes incluyen:

*   **Demográficas:** `gender`, `SeniorCitizen`, `Partner`, `Dependents`.
*   **Servicios contratados:** `PhoneService`, `InternetService`, `OnlineSecurity`, `TechSupport`, etc.
*   **Contractuales y financieras:** `tenure` (antigüedad), `Contract` (tipo de contrato), `PaymentMethod`, `MonthlyCharges`, `TotalCharges`.
*   **Variable Objetivo:** `Churn` (Yes/No).

## Metodología

El flujo de trabajo seguido en el notebook es el siguiente:

1.  **Carga y Exploración de Datos (EDA):**
    *   Se carga el archivo `datos_tratados.csv`.
    *   Se verifica la distribución de la variable `Churn` (26.5% de los clientes han cancelado).
    *   Se calcula una matriz de correlación para observar relaciones lineales entre variables numéricas y el churn.
    *   Se clasifican las variables en numéricas y categóricas.

2.  **Preprocesamiento para Machine Learning:**
    *   **Separación:** Los datos se dividen en conjuntos de entrenamiento (70%) y prueba (30%) de forma estratificada para mantener la proporción de churn.
    *   **Codificación:** Se aplica **One-Hot Encoding** a las variables categóricas para convertirlas en formato numérico.
    *   **Escalado:** Se utiliza `StandardScaler` para escalar las variables numéricas, un paso crucial para modelos como la Regresión Logística.

3.  **Entrenamiento y Evaluación de Modelos:**
    *   Se implementa una función `evaluar_modelo()` para calcular y mostrar métricas de rendimiento.
    *   Los tres modelos se entrenan con los datos de entrenamiento y se evalúan con los datos de prueba.

4.  **Análisis de Resultados:**
    *   Se comparan las métricas de los tres modelos en una tabla y gráficamente.
    *   Se visualizan las matrices de confusión y las curvas ROC de cada modelo.
    *   Se analiza la importancia de las características para los modelos de árboles (Random Forest y Gradient Boosting).

5.  **Selección del Mejor Modelo y Predicción Final:**
    *   Se identifica el modelo con mejor rendimiento general (en este caso, **Gradient Boosting**).
    *   Se utiliza este modelo para predecir la probabilidad de churn para los clientes en el conjunto de prueba y se identifican los clientes de alto riesgo.

6.  **Exportación de Resultados:**
    *   Se guardan las predicciones en `predicciones_churn.csv`.
    *   Se guarda la comparación de modelos en `comparacion_modelos.csv`.
    *   Se guarda el modelo entrenado (`mejor_modelo_churn.pkl`) para su posible uso futuro.

## Resultados Clave

### Comparación de Modelos

| Modelo | Accuracy | Precisión | Recall | F1-Score | AUC-ROC |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Regresión Logística** | 0.806 | 0.655 | 0.517 | 0.578 | 0.842 |
| **Random Forest** | 0.786 | 0.611 | 0.462 | 0.526 | 0.811 |
| **Gradient Boosting** | **0.808** | **0.661** | **0.519** | **0.581** | **0.847** |

**El modelo de Gradient Boosting fue el de mejor rendimiento**, logrando el AUC-ROC más alto (0.847) y un buen equilibrio entre precisión y recall (F1-Score de 0.581).

### Variables Más Importantes

Las características que más influyen en la predicción del churn, según el modelo Gradient Boosting, son:

1.  **`tenure` (Antigüedad):** La característica más importante. A mayor antigüedad, menor probabilidad de churn.
2.  **`InternetService_Fiber optic`:** Los clientes con servicio de fibra óptica son mucho más propensos a cancelar.
3.  **`PaymentMethod_Electronic check`:** El uso de cheque electrónico como método de pago está fuertemente asociado al churn.
4.  **`TotalCharges` (Cargos Totales):** Correlacionada con la antigüedad, también es un factor protector.
5.  **`Contract_Two year`:** Los contratos a largo plazo (2 años) son un fuerte indicador de lealtad y menor churn.

### Insights de Negocio

1.  **La antigüedad es clave:** Los nuevos clientes son los más vulnerables. Se recomienda implementar programas de bienvenida y seguimiento intensivo durante los primeros meses.
2.  **Fibra óptica como arma de doble filo:** Aunque es un servicio premium, parece generar insatisfacción. Es crucial investigar la calidad del servicio de fibra óptica y la competencia en este segmento.
3.  **Métodos de pago como señal de alerta:** Los clientes que pagan con cheque electrónico podrían ser menos leales o estar menos comprometidos. Incentivar métodos de pago automáticos (como domiciliación bancaria) podría reducir el churn.
4.  **El contrato importa:** Promover contratos de mayor duración (anuales o bianuales) mediante incentivos (ej. descuentos, servicios gratis) es una estrategia efectiva de retención.

## Cómo Usar Este Proyecto

1.  **Clona el repositorio:**
    ```bash
    git clone https://github.com/TU_USUARIO/TU_REPOSITORIO.git
    ```
2.  **Asegúrate de tener los datos:** El script espera encontrar el archivo `datos_tratados.csv` en el mismo directorio. (Este dataset es el resultado de una primera parte de limpieza).
3.  **Ejecuta el notebook:** Puedes abrir `TelecomX_Parte2_Analysis.ipynb` en Jupyter Notebook, JupyterLab o directamente en Google Colab usando el badge al inicio de este README.
4.  **Instala las dependencias:** Las librerías necesarias son `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`. Puedes instalarlas con:
    ```bash
    pip install pandas numpy matplotlib seaborn scikit-learn joblib
    ```
    (Nota: `joblib` solo es necesario si deseas guardar y cargar el modelo entrenado).

## Archivos Generados

Al ejecutar el notebook por completo, se generarán los siguientes archivos en tu entorno:

*   `predicciones_churn.csv`: Archivo con las predicciones y probabilidades de churn para el conjunto de prueba.
*   `comparacion_modelos.csv`: Tabla con las métricas de rendimiento de los tres modelos evaluados.
*   `mejor_modelo_churn.pkl`: El modelo Gradient Boosting entrenado, serializado con `joblib` para ser reutilizado sin necesidad de re-entrenar.

