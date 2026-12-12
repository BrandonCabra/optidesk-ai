# Implementation Plan: OptiDesk AI

## Overview

Plan de implementación del MVP de OptiDesk AI. Las tareas siguen el flujo
definido en el diseño técnico: configuración base → datos sintéticos →
ingesta → analítica → simulador → tests unitarios → módulo IA → dashboard →
calidad estática e integración → despliegue AWS.

Los checkpoints A, B y C marcan fronteras de integración verificables antes
de avanzar al siguiente bloque.

## Tasks

- [ ] 1. Estructura del proyecto y configuración base
  - [ ] 1.1 Crear la estructura de directorios `src/`, `tests/`, `scripts/`, `data/raw/`, `data/processed/` y el archivo `src/__init__.py`
    _Requirements: 10.4_
  - [ ] 1.2 Implementar `src/config.py` con `AppSettings` usando `pydantic-settings`: parámetros de origen de datos, período de observación, pesos IFO, límites del simulador, efectividades y Bedrock; añadir validación de suma de pesos que lanza `ConfigurationError`
    _Requirements: 2.1, 2.8, 5.1, 6.1, 6.3_
  - [ ] 1.3 Crear `.env.example` con todas las variables documentadas y sin valores sensibles; añadir `.env` a `.gitignore`
    _Requirements: 9.1, 9.2_
  - [ ] 1.4 Verificar que `requirements.txt` incluye `pydantic-settings>=2.3.0`, `pytest-cov` y todas las dependencias del diseño
    _Requirements: 11.1, 11.2_
  - [ ] 1.5 Verificar temprano la autenticación AWS, la región configurada y el acceso a Amazon Bedrock, incluida la disponibilidad del modelo Amazon Nova Lite en esa región; comprobar el acceso efectivo al bucket S3 después de crearlo y adjuntar el IAM Role (tarea 11.2)
    _Requirements: 5.1, 8.1, 9.4_

- [ ] 2. Generador de datos sintéticos
  - [ ] 2.1 Implementar `scripts/generate_data.py` con una semilla aleatoria fija para producir datos reproducibles; generar `assets.csv` con los diez campos del esquema: catálogos sintéticos para `site`, `manufacturer`, `model`, `os_name`, `os_version`; `purchase_date` anterior a `obs_start`; costos `maintenance_cost_usd`, `reimage_cost_usd`, `replacement_cost_usd` como enteros positivos en USD
    _Requirements: 1.1, 1.3, 1.11, 2.3_
  - [ ] 2.2 Generar `tickets.csv` con los seis campos del esquema, garantizando que `open_date` cubre el período de observación más la ventana histórica de 30 días previos, `close_date ≥ open_date`, y `resolution_hours > 0`
    _Requirements: 1.1, 3.1, 3.6_
  - [ ] 2.3 Generar un escenario empresarial reproducible en el que un grupo identificable de activos concentre incidentes y reincidencias dentro de la ventana de 30 días; conservar al menos un 15 % de activos sin tickets asociados y al menos un 20 % de tickets recurrentes
    _Requirements: 1.7, 3.1_

- [ ] 3. Módulo de ingesta y validación (`src/ingestion.py`)
  - [ ] 3.1 Implementar `load_assets` y `load_tickets`: leer desde S3 con boto3 cuando `data_source=s3`, desde `data/raw/` cuando `data_source=local`; registrar en log origen, ruta y filas cargadas
    _Requirements: 5.1, 5.2, 5.3, 5.6_
  - [ ] 3.2 Implementar `ValidationReport` como dataclass con contadores por categoría de error; registrarlo en log al finalizar la validación
    _Requirements: 1.10_
  - [ ] 3.3 Implementar `validate_assets`: rechazar archivo si faltan columnas obligatorias o hay columnas adicionales no autorizadas (Req 1.2), si hay duplicados en `asset_id` (Req 1.4) o costos ≤ 0 / no enteros (Req 1.11); descartar filas individualmente para el resto de errores
    _Requirements: 1.1, 1.2, 1.4, 1.11_
  - [ ] 3.4 Implementar `validate_tickets`: rechazar archivo si faltan columnas obligatorias o hay columnas adicionales no autorizadas (Req 1.2), o si hay duplicados en `ticket_id` (Req 1.5); descartar filas huérfanas (Req 1.6), `resolution_hours ≤ 0` (Req 1.8), fechas inválidas o `close_date < open_date` (Req 1.9)
    _Requirements: 1.2, 1.5, 1.6, 1.7, 1.8, 1.9_
  - [ ] 3.5 Implementar manejo de error de conexión a S3: capturar excepción, registrar en log sin exponer credenciales, interrumpir con mensaje descriptivo sin cambiar silenciosamente a origen `local`
    _Requirements: 5.4, 9.3_

- [ ] 4. Motor analítico (`src/analytics.py`)
  - [ ] 4.1 Implementar `mark_recurrent_tickets`: ordenar por `open_date`, verificar por cada ticket si existe un ticket anterior del mismo `(asset_id, category)` con `0 ≤ (open_date_actual − close_date_anterior).days < recurrence_window_days`; incluir tickets del historial previo como lookup pero no contabilizarlos en métricas
    _Requirements: 3.1, 3.2, 3.5, 3.6_
  - [ ] 4.2 Implementar `compute_ifo` siguiendo el pipeline de 14 pasos del diseño: filtrado por período, cálculo de `asset_months`, `F_raw`, `H_raw`, percentile_rank con método `"average"`, `R`, fórmula IFO, `is_critical`, `insufficient_sample`; grupos sin tickets reciben IFO = 0 y quedan fuera del ranking percentil
    _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.9, 3.3, 3.4, 4.1, 4.2, 4.3_
  - [ ] 4.3 Implementar `compute_global_kpis`: IFO promedio global como promedio aritmético de grupos con `ticket_count > 0`; retornar estado `"Sin datos"` cuando no existen grupos activos
    _Requirements: 7.1_

- [ ] 5. Simulador presupuestal (`src/optimizer.py`)
  - [ ] 5.1 Implementar `build_options`: filtrar activos elegibles (`is_critical=True`, `insufficient_sample=False`, `resolution_hours > 0` en el período); calcular `hours_recovered = resolution_hours_asset_90d × efectividad` para cada tipo; leer costos desde `assets.csv`; aplicar límite de 300 candidatos por mayor `resolution_hours` individual acumulada por `asset_id`, con desempate por `asset_id` ascendente
    _Requirements: 6.1, 6.2, 6.3_
  - [ ] 5.2 Implementar `solve_mckp`: programación dinámica con array `dp_prev` → `dp` por activo, garantizando como máximo una intervención por activo y contemplando la opción de no intervenir; desempate determinista (mayor horas → menor costo → `asset_id` asc → `MAINTENANCE < REIMAGE < REPLACE`); medir y registrar en log el tiempo de ejecución
    _Requirements: 6.1, 6.2, 6.9_
  - [ ] 5.3 Implementar `compute_roi`: `ROI = (horas × support_hourly_cost_usd − costo) / costo`; el divisor siempre es positivo por la validación de Req 1.11
    _Requirements: 6.4_
  - [ ] 5.4 Implementar lógica de presupuesto insuficiente: detectar cuando el presupuesto es menor que el costo mínimo disponible y retornar el monto mínimo requerido
    _Requirements: 6.7_

  > **Checkpoint A** — pipeline `ingestion → analytics → optimizer` funcional con datos locales.

- [ ] 6. Tests unitarios: ingesta y analítica (`tests/`)
  - [ ] 6.1 Escribir tests parametrizados para `validate_assets` y `validate_tickets`: columnas extra, duplicados, huérfanos, `resolution_hours ≤ 0`, fechas invertidas, costos inválidos, activos sin tickets
    _Requirements: 1.1, 1.2, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 1.11_
  - [ ] 6.2 Escribir tests parametrizados para `mark_recurrent_tickets`: ventana de reincidencia exacta (límite superior exclusivo), un solo ticket (R = 0), tickets del historial previo no contabilizados
    _Requirements: 3.1, 3.4, 3.6_
  - [ ] 6.3 Escribir tests parametrizados para `compute_ifo`: grupo sin tickets (IFO = 0), desempate `"average"`, `is_critical` y `insufficient_sample` como condiciones independientes del ranking, columnas de salida exactas
    _Requirements: 2.6, 2.7, 2.9, 4.2, 4.3_
  - [ ] 6.4 Escribir tests de propiedades (Property 1–14, 19) con Hypothesis o con `pytest.mark.parametrize` (≥ 5 casos por propiedad si Hypothesis no está disponible)
    _Requirements: 1.1, 1.2, 1.4, 1.5, 1.8, 1.9, 1.11, 2.1, 2.3, 2.7, 2.8, 2.9, 3.1, 3.3, 3.6, 4.2, 4.3_

- [ ] 7. Tests unitarios: simulador (`tests/`)
  - [ ] 7.1 Escribir test de optimalidad por fuerza bruta para `solve_mckp` con ≤ 5 activos y ≤ 3 opciones (Property 16)
    _Requirements: 6.1, 6.2_
  - [ ] 7.2 Escribir tests parametrizados para `solve_mckp`: factibilidad (costo ≤ presupuesto, Property 15), determinismo con mismo input (Property 18), presupuesto insuficiente, candidatos vacíos
    _Requirements: 6.1, 6.2, 6.7, 6.9_
  - [ ] 7.3 Escribir tests para `compute_roi`: denominador > 0 siempre (Property 17), cálculo correcto con valores conocidos
    _Requirements: 6.4_

  > **Checkpoint B** — suite de tests pasa; cobertura ≥ 70 % en `analytics.py` y `optimizer.py`.

- [ ] 8. Módulo IA (`src/ai_client.py`)
  - [ ] 8.1 Implementar `generate_group_diagnosis`: construir prompt con valores pre-calculados del diseño, incluir advertencia de muestra insuficiente cuando `insufficient_sample=True`, invocar Bedrock con `boto3` API Converse usando región y modelo configurados externamente
    _Requirements: 8.1, 8.2, 8.3, 8.6_
  - [ ] 8.2 Implementar manejo de excepciones con dos cláusulas separadas (`ClientError` y `Exception`); registrar tipo de error sin exponer credenciales; retornar `FALLBACK_MESSAGE` en ambos casos
    _Requirements: 8.5, 8.7, 9.3_
  - [ ] 8.3 Implementar `generate_maintenance_plan`: construir prompt con DataFrame de grupos críticos, generar plan con secciones Hallazgo / Hipótesis, aplicar el mismo manejo de excepciones y fallback
    _Requirements: 8.4, 8.8_
  - [ ] 8.4 Escribir tests unitarios para `ai_client.py` con `unittest.mock`: verificar que el fallback se activa ante `ClientError`, que el prompt incluye la advertencia de muestra insuficiente, y que Bedrock nunca se invoca con los CSV completos
    _Requirements: 8.2, 8.5, 8.6, 8.7_

- [ ] 9. Dashboard Streamlit (`app.py`)
  - [ ] 9.1 Cargar y conservar en caché los datos originales de activos y tickets; recalcular los indicadores para el período de observación seleccionado cuando este cambie, usando todos los grupos de ese período como referencia para la normalización percentil del IFO; aplicar los filtros de sede sobre los resultados ya calculados para dicho período
    _Requirements: 7.1_
  - [ ] 9.2 Implementar Tab 1 — Dashboard ejecutivo: cuatro KPIs con lógica de "Sin datos" para IFO promedio, filtros en sidebar por `site` y período, tabla interactiva con columnas del Req 7.3 y los iconos 🔴/⚪/⚠️, dos gráficos Plotly
    _Requirements: 7.1, 7.2, 7.3, 7.4_
  - [ ] 9.3 Implementar la selección de fila en la tabla: mostrar detalle histórico del grupo; añadir botón "Generar diagnóstico IA" que invoca `generate_group_diagnosis` y guarda la respuesta en `st.session_state["diagnosis_{group_key}"]`; renderizar secciones Hallazgo / Hipótesis con estilos visuales diferenciados
    _Requirements: 7.5, 7.6, 8.3, 8.4_
  - [ ] 9.4 Implementar Tab 2 — Simulador presupuestal: `st.number_input` con recálculo en cada cambio, tabla de intervenciones seleccionadas, sección de supuestos colapsada con advertencia de proyección, mensajes de presupuesto insuficiente y de candidatos vacíos
    _Requirements: 6.5, 6.6, 6.7, 6.8_
  - [ ] 9.5 Implementar Tab 3 — Planes de mantenimiento: botón "Generar plan de mantenimiento" que invoca `generate_maintenance_plan`, guardar resultado en `st.session_state["maintenance_plan"]`, renderizar secciones etiquetadas
    _Requirements: 8.4, 8.8_

  > **Checkpoint C** — aplicación Streamlit completa ejecutable localmente con datos en `data/raw/`.

- [ ] 10. Test de integración y calidad estática
  - [ ] 10.1 Escribir test de integración `tests/test_integration.py` que ejecute la cadena completa `load → validate → compute_ifo → build_options → solve_mckp` con un dataset sintético de tamaño fijo, usando `unittest.mock` para S3 y Bedrock
    _Requirements: 11.1_
  - [ ] 10.2 Ejecutar `ruff check src/ tests/` y corregir todos los errores de nivel alto; documentar las advertencias de nivel bajo aceptadas
    _Requirements: 11.3_
  - [ ] 10.3 Ejecutar `bandit -r src/` y corregir todos los hallazgos de severidad alta; documentar los de severidad baja si se aceptan
    _Requirements: 11.3_
  - [ ] 10.4 Ejecutar `pytest --cov=src/analytics --cov=src/optimizer --cov-report=term-missing` y verificar cobertura ≥ 70 % en ambos módulos
    _Requirements: 11.2, 11.4_

- [ ] 11. Despliegue en AWS y documentación
  - [ ] 11.1 Crear un bucket S3 privado, habilitar Block Public Access, configurar cifrado SSE-S3 y subir `assets.csv` y `tickets.csv` mediante AWS CLI
    _Requirements: 9.5, 10.2, 10.3_
  - [ ] 11.2 Crear el IAM Role con política mínima: `s3:GetObject` y `s3:ListBucket` sobre el bucket de datos, `bedrock:InvokeModel` para el modelo configurado; adjuntarlo a la instancia EC2; después de adjuntarlo, verificar que la aplicación carga los datos desde S3 con `data_source=s3`; confirmar que la política no incluye `s3:PutObject`
    _Requirements: 9.4, 10.3_
  - [ ] 11.3 Configurar el Security Group de EC2: exponer únicamente el puerto de Streamlit al tráfico web; restringir el puerto 22 a la IP administrativa autorizada
    _Requirements: 9.6_
  - [ ] 11.4 Instalar dependencias en EC2 (`pip install -r requirements.txt`), configurar variables de entorno del sistema operativo (sin archivo `.env`), ejecutar `streamlit run app.py` y verificar acceso mediante URL pública
    _Requirements: 10.1, 10.3, 9.1, 9.2_
  - [ ] 11.5 Redactar `README.md` con instrucciones verificables paso a paso: crear bucket S3, subir CSV, crear IAM Role, configurar Security Group, instalar dependencias y ejecutar en EC2; incluir nota sobre tiempos de procesamiento local vs. latencias AWS
    _Requirements: 10.4, 11.4, 11.5_

## Notes

- **Hypothesis** es una dependencia opcional de desarrollo (`pip install hypothesis`). Si no se incluye, cada propiedad de la sección Correctness Properties se cubre con `pytest.mark.parametrize` usando ≥ 5 casos representativos.
- **moto** no se incluye en el MVP; `unittest.mock` es suficiente para simular S3 y Bedrock en tests.
- El tiempo de procesamiento objetivo del Motor Analítico (< 30 s para 50 000 tickets) es local y excluye el tiempo de descarga desde S3. Documentar ambas métricas por separado en el README.
- Nunca escribir `AWS_ACCESS_KEY_ID` ni `AWS_SECRET_ACCESS_KEY` en código fuente, archivos de configuración versionados ni logs.

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1", "1.2", "1.3", "1.4", "1.5"] },
    { "id": 1, "tasks": ["2.1", "2.2", "2.3", "3.1"] },
    { "id": 2, "tasks": ["3.2", "3.3", "3.4", "3.5"] },
    { "id": 3, "tasks": ["4.1", "4.2", "4.3"] },
    { "id": 4, "tasks": ["5.1", "5.2", "5.3", "5.4"] },
    { "id": 5, "tasks": ["6.1", "6.2", "6.3", "6.4"] },
    { "id": 6, "tasks": ["7.1", "7.2", "7.3"] },
    { "id": 7, "tasks": ["8.1", "8.2", "8.3", "8.4"] },
    { "id": 8, "tasks": ["9.1", "9.2", "9.3", "9.4", "9.5"] },
    { "id": 9, "tasks": ["10.1", "10.2", "10.3", "10.4"] },
    { "id": 10, "tasks": ["11.1", "11.2", "11.3", "11.4", "11.5"] }
  ]
}
```
