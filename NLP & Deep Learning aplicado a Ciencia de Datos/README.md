# Pipeline de entrenamiento, validación y clasificador base con PyTorch

## 1. Descripción del proyecto

Este proyecto implementa un pipeline de entrenamiento y validación de una red neuronal utilizando PyTorch para resolver un problema de clasificación binaria.

El objetivo es construir un clasificador base y desarrollar un flujo de trabajo reproducible que incluya la preparación de los datos, definición de la arquitectura, entrenamiento, validación y seguimiento de métricas de desempeño.

Este trabajo corresponde al primer checkpoint del Proyecto Final de Deep Learning.

## 2. Dataset

Se utilizó el dataset **Breast Cancer Wisconsin (Diagnostic)**, disponible a través de la biblioteca Scikit-learn.

El conjunto de datos contiene 569 observaciones y 30 variables predictoras numéricas relacionadas con características de los núcleos celulares.

La variable objetivo permite clasificar las observaciones en dos categorías:

- Malignant (maligno).
- Benign (benigno).

Distribución original de las clases:

| Clase | Cantidad |
|---|---:|
| Benign | 357 |
| Malignant | 212 |
| **Total** | **569** |

## 3. Tecnologías y herramientas

- Python
- PyTorch
- Scikit-learn
- NumPy
- Matplotlib
- Google Colab

## 4. Preparación de los datos

Se dividió el dataset en dos conjuntos:

- 80% para entrenamiento.
- 20% para validación.

Se utilizó `train_test_split` con `random_state=42` y estratificación de las clases mediante `stratify=y`.

Posteriormente, se aplicó `StandardScaler` para estandarizar las variables predictoras. El escalador se ajustó exclusivamente con los datos de entrenamiento y luego se aplicó al conjunto de validación.

Finalmente, los datos se convirtieron a tensores de PyTorch con tipo `float32`.

## 5. Arquitectura del modelo

Se implementó una red neuronal utilizando `nn.Sequential`, compuesta por:

- Capa de entrada: 30 características.
- Capa oculta: 16 neuronas con función de activación ReLU.
- Capa de salida: 1 neurona con función de activación Sigmoid.

La salida representa la probabilidad estimada de pertenecer a la clase positiva.

## 6. Configuración del entrenamiento

| Parámetro | Configuración |
|---|---|
| Optimizador | Adam |
| Función de pérdida | BCELoss |
| Learning rate | 0.001 |
| Batch size | 32 |
| Épocas | 100 |
| Semilla aleatoria | 42 |
| Función de activación oculta | ReLU |
| Función de activación de salida | Sigmoid |

Se configuró la detección automática del dispositivo de ejecución, permitiendo utilizar CUDA, MPS o CPU según la disponibilidad del entorno.

## 7. Pipeline de entrenamiento y validación

El ciclo de entrenamiento implementa las siguientes etapas:

1. **Forward Pass:** generación de predicciones a partir de los datos de entrada.
2. **Loss:** cálculo del error mediante Binary Cross Entropy.
3. **Zero Grad:** limpieza de los gradientes acumulados.
4. **Backward Pass:** cálculo automático de gradientes mediante Autograd.
5. **Optimizer Step:** actualización de los parámetros utilizando Adam.

La validación se realiza al finalizar cada época, utilizando `model.eval()` y `torch.no_grad()` para evitar el cálculo de gradientes y las actualizaciones de parámetros.

Se registraron cuatro métricas durante cada época:

- Training Loss.
- Validation Loss.
- Training Accuracy.
- Validation Accuracy.

## 8. Resultados

Al finalizar las 100 épocas se obtuvieron los siguientes resultados:

| Métrica | Resultado |
|---|---:|
| Training Loss | 0.0274 |
| Validation Loss | 0.0933 |
| Training Accuracy | 99.12% |
| Validation Accuracy | 95.61% |

La menor pérdida de validación se registró en la época 65:

- Best Epoch: 65.
- Minimum Validation Loss: 0.0900.
- Validation Accuracy: 96.49%.

## 9. Interpretación de las curvas de aprendizaje

Los gráficos muestran una disminución progresiva de la pérdida de entrenamiento y validación durante las primeras épocas, indicando que el modelo logra aprender los patrones presentes en los datos.

La pérdida de entrenamiento continúa disminuyendo durante todo el proceso, mientras que la pérdida de validación alcanza su valor mínimo en la época 65. Posteriormente, comienza a estabilizarse y presenta pequeñas fluctuaciones.

En cuanto al Accuracy, el modelo alcanza un 99.12% en entrenamiento y un 95.61% en validación al finalizar las 100 épocas.

La diferencia entre ambas métricas y la divergencia observada en las curvas de pérdida sugieren un posible sobreajuste (*overfitting*), aunque no severo, ya que el desempeño sobre los datos de validación se mantiene elevado.

## 10. Conclusiones

Se logró implementar un pipeline completo de entrenamiento y validación utilizando PyTorch, integrando tensores, diferenciación automática, optimización mediante Adam y seguimiento de métricas.

El clasificador obtuvo un buen desempeño sobre el conjunto de validación, alcanzando un Accuracy del 95.61% al finalizar el entrenamiento.

La evolución de las curvas permitió identificar indicios de sobreajuste y reconocer la importancia de monitorear las métricas de validación durante el entrenamiento.

Este trabajo constituye una primera implementación de una infraestructura de Deep Learning reproducible, que servirá como base para desarrollar arquitecturas y modelos más complejos en las siguientes etapas del proyecto.