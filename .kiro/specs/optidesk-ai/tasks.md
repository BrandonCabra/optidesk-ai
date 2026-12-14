# Implementation Plan: OptiDesk AI

## Overview

Plan de implementación del MVP de OptiDesk AI. Las tareas siguen el flujo
definido en el diseño técnico: configuración base → datos sintéticos →
ingesta → analítica → simulador → tests unitarios → módulo IA → dashboard →
calidad estática e integración → despliegue AWS.

Los checkpoints A, B y C marcan fronteras de integración verificables antes
de avanzar al siguiente bloque.

## Tasks

- [x] 1. Estructura del proyecto y configuración base
  - [x] 1.1 Crear la estructura de directorios `src/`, `tests/`, `scripts/`, `data/raw/`, `data/processed/` y el archivo `src/__init__.py`
    _Requirements: 10.4_
  - [x] 1.2 Implementar `src/config.py` con `AppSettings` usando `pydantic-settings`: parámetros de origen de datos, período de observación, pesos IFO, límites del simulador, efectividades y Bedrock; añadir validación de suma de pesos que lanza `ConfigurationError`
    _Requirements: 2.1, 2.8, 5.1, 6.1, 6.3_
  - [x] 1.3 Crear `.env.example` con todas las variables documentadas y sin valores sensibles; añadir `.env` a `.gitignore`
    _Requirements: 9.1, 9.2_
  - [x] 1.4 Verificar que `requirements.txt` incluye `pydantic-settings>=2.3.0`, `pytest-cov` y todas las dependencias del diseño
    _Requirements: 11.1, 11.2_
  - [ ] 1.5 Verificar temprano la autenticación AWS, la región configurada y el acceso a Amazon Bedrock, incluida la disponibilidad del modelo Amazon Nova Lite en esa región; comprobar el acceso efectivo al bucket S3 después de crearlo y adjuntar el IAM Role (tarea 11.2)
    _Requirements: 5.1, 8.1, 9.4_

- [x] 2. Generador de datos sintéticos
  - [x] 2.1 Implementar `scripts/generate_data.py` con una semilla aleatoria fija para producir datos reproducibles; generar `assets.csv` con los diez campos del esquema: catálogos sintéticos para `site`, `manufacturer`, `model`, `os_name`, `os_version`; `purchase_date` anterior a `obs_start`; costos `maintenance_cost_usd`, `reimage_cost_usd`, `replacement_cost_usd` como enteros positivos en USD
    _Requirements: 1.1, 1.3, 1.11, 2.3_
  - [x] 2.2 Generar `tickets.csv` con los seis campos del esquema, garantizando que `open_date` cubre el período de observación más la ventana histórica de 30 días previos, `close_date ≥ open_date`, y `resolution_hours > 0`
    _Requirements: 1.1, 3.1, 3.6_
  - [x] 2.3 Generar un escenario empresarial reproducible en el que un grupo identificable de activos concentre incidentes y reincidencias dentro de la ventana de 30 días; conservar al menos un 15 % de activos sin tickets asociados y al menos un 20 % de tickets recurrentes
    _Requirements: 1.7, 3.1_

- [x] 3. Módulo de ingesta y validación (`src/ingestion.py`)
  - [x] 3.1 Implementar `load_assets` y `load_tickets`: leer desde S3 con boto3 cuando `data_source=s3`, desde `data/raw/` cuando `data_source=local`; registrar en log origen, ruta y filas cargadas
    _Requirements: 5.1, 5.2, 5.3, 5.6_
  - [x] 3.2 Implementar `ValidationReport` como dataclass con contadores por categoría de error; registrarlo en log al finalizar la validación
    _Requirements: 1.10_
  - [x] 3.3 Implementar `validate_assets`: rechazar archivo si faltan columnas obligatorias o hay columnas adicionales no autorizadas (Req 1.2), si hay duplicados en `asset_id` (Req 1.4) o costos ≤ 0 / no enteros (Req 1.11); descartar filas individualmente para el resto de errores
    _Requirements: 1.1, 1.2, 1.4, 1.11_
  - [x] 3.4 Implementar `validate_tickets`: rechazar archivo si faltan columnas obligatorias o hay columnas adicionales no autorizadas (Req 1.2), o si hay duplicados en `ticket_id` (Req 1.5); descartar filas huérfanas (Req 1.6), `resolution_hours ≤ 0` (Req 1.8), fechas inválidas o `close_date < open_date` (Req 1.9)
    _Requirements: 1.2, 1.5, 1.6, 1.7, 1.8, 1.9_
  - [x] 3.5 Implementar manejo de error de conexión a S3: capturar excepción, registrar en log sin exponer credenciales, interrumpir con mensaje descriptivo sin cambiar silenciosamente a origen `local`
    _Requirements: 5.4, 9.3_

- [x] 4. Motor analítico (`src/analytics.py`)
  - [x] 4.1 Implementar `mark_recurrent_tickets`: ordenar por `open_date`, verificar por cada ticket si existe un ticket anterior del mismo `(asset_id, category)` con `0 ≤ (open_date_actual − close_date_anterior).days < recurrence_window_days`; incluir tickets del historial previo como lookup pero no contabilizarlos en métricas
    _Requirements: 3.1, 3.2, 3.5, 3.6_
  - [x] 4.2 Implementar `compute_ifo` siguiendo el pipeline de 14 pasos del diseño: filtrado por período, cálculo de `asset_months`, `F_raw`, `H_raw`, percentile_rank con método `"average"`, `R`, fórmula IFO, `is_critical`, `insufficient_sample`; grupos sin tickets reciben IFO = 0 y quedan fuera del ranking percentil
    _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.9, 3.3, 3.4, 4.1, 4.2, 4.3_
  - [x] 4.3 Implementar `compute_global_kpis`: IFO promedio global como promedio aritmético de grupos con `ticket_count > 0`; retornar estado `"Sin datos"` cuando no existen grupos activos
    _Requirements: 7.1_

- [x] 5. Simulador presupuestal (`src/optimizer.py`)
  - [x] 5.1 Implementar `build_options(assets, tickets, ifo_df, settings, reference_date)`: (a) validar que `ifo_df` tiene exactamente una fila por combinación única de grupo —lanzar `ValueError` si hay duplicados—; (b) merge many-to-one entre `assets` e `ifo_df` usando las cinco dimensiones para propagar `is_critical` e `insufficient_sample`; (c) agregar horas por `asset_id` con `open_date` en `[obs_start, obs_end)` —misma ventana que `compute_ifo()`, sin historial de reincidencia—; (d) filtrar elegibles: `is_critical=True`, `insufficient_sample=False`, `hours_asset_90d > 0`; (e) ordenar elegibles por `hours_asset_90d` DESC, `asset_id` ASC y tomar los primeros 300; (f) reordenar los 300 seleccionados por `asset_id` ASC —precondición obligatoria para `solve_mckp`—; (g) construir por activo (en orden `asset_id` ASC) exactamente tres `InterventionOption` en el orden fijo MAINTENANCE(0), REIMAGE(1), REPLACE(2); (h) retornar `(groups, min_cost_usd)` donde `min_cost_usd = min(cost_usd ∀ opciones)` y `([], 0)` si no hay candidatos
    _Requirements: 6.1, 6.2, 6.3, 6.7_
  - [x] 5.2 Implementar `solve_mckp(groups, budget_usd)` con DP de sufijos: (a) validar que `hours_recovered` es finito y ≥ 0.0 para toda opción; (b) convertir `hours_recovered` a milihoras con `round(h * 1000)` una sola vez por opción y almacenar en `milli_h_map: dict[InterventionOption, int]` —`InterventionOption` es `frozen=True` y por tanto hashable; si se elimina `frozen`, usar la clave compuesta `(opt.asset_id, opt.intervention)`—; (c) construir `dp_suf` como matriz `int64[(n+1) × (B+1)]` inicializada a cero desde la fila `n` hacia la `0`; en cada fila `i`, copiar `dp_suf[i+1]` y luego, para cada opción k en orden MAINTENANCE→REIMAGE→REPLACE: si `k.cost_usd > B` hacer `continue` (guard de dimensión); actualizar con comparación estricta `>` sobre slices NumPy reutilizando `milli_h_map`; (d) no conservar `dp_all` ni matriz `choice`; (e) elegir `b_opt` como `np.argmax(dp_suf[0])` —primer índice máximo = menor costo—; (f) reconstruir hacia adelante de `i=0` a `n-1`: para cada activo, probar k=0,1,2 con guard `c ≤ b` y comparación entera exacta `==` usando `milli_h_map`; tomar el primer k válido y hacer `break`; si ningún k satisface, omitir; (g) convertir milihoras totales a horas para display; (h) medir y registrar en log el tiempo de ejecución
    _Requirements: 6.1, 6.2, 6.9_
  - [x] 5.3 Implementar `compute_roi(option, support_hourly_cost_usd)`: `ROI = (horas × tarifa − costo) / costo`; precondición `costo > 0`; el ROI puede ser negativo; no forma parte del objetivo del optimizador
    _Requirements: 6.4_
  - [x] 5.4 Implementar lógica de presupuesto insuficiente diferenciando dos casos: (a) `groups` vacío → mensaje "No hay activos elegibles..."; (b) `budget < min_cost_usd` → mensaje con monto mínimo; en ningún caso ejecutar `solve_mckp` ni lanzar excepción no controlada
    _Requirements: 6.7_

  > **Checkpoint A** — pipeline `ingestion → analytics → optimizer` funcional con datos locales.

- [x] 6. Tests unitarios: ingesta y analítica (`tests/`)
  - [x] 6.1 Escribir tests parametrizados para `validate_assets` y `validate_tickets`: columnas extra, duplicados, huérfanos, `resolution_hours ≤ 0`, fechas invertidas, costos inválidos, activos sin tickets
    _Requirements: 1.1, 1.2, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 1.11_
  - [x] 6.2 Escribir tests parametrizados para `mark_recurrent_tickets` y el cálculo de R: ventana de reincidencia exacta (límite superior exclusivo); grupo con un único ticket recurrente (R = 1.0, no R = 0); grupo con un único ticket no recurrente (R = 0); tickets del historial previo no contabilizados en métricas IFO
    _Requirements: 3.1, 3.4, 3.6_
  - [x] 6.3 Escribir tests parametrizados para `compute_ifo`: grupo sin tickets (IFO = 0), desempate `"average"`, `is_critical` y `insufficient_sample` como condiciones independientes del ranking, columnas de salida exactas
    _Requirements: 2.6, 2.7, 2.9, 4.2, 4.3_
  - [x] 6.4 Escribir tests de propiedades (Property 1–14, 19) con Hypothesis o con `pytest.mark.parametrize` (≥ 5 casos por propiedad si Hypothesis no está disponible)
    _Requirements: 1.1, 1.2, 1.4, 1.5, 1.8, 1.9, 1.11, 2.1, 2.3, 2.7, 2.8, 2.9, 3.1, 3.3, 3.6, 4.2, 4.3_

- [x] 7. Tests unitarios: simulador (`tests/`)
  - [x] 7.1 Escribir test de optimalidad comparada contra fuerza bruta para `solve_mckp` con ≤ 5 activos y ≤ 3 opciones (Property 16): verificar que las milihoras totales coinciden con la fuerza bruta; para cada instancia con empate en mh entre dos planes, verificar también que el plan DP cumple: (a) menor costo total; (b) criterio 3 — en el primer asset_id donde los planes difieran, el plan DP incluye ese activo; (c) tipo MAINTENANCE preferido ante empate en mh y costo dentro del mismo activo; verificar que ningún asset_id aparece dos veces en `selected`
    _Requirements: 6.1, 6.2, 6.9_
  - [x] 7.2 Escribir tests parametrizados para `solve_mckp` cubriendo los siguientes casos: (a) **horas máximas** — un activo con REPLACE siempre gana sobre MAINTENANCE si genera más mh; (b) **menor costo con mismas horas** — dos activos donde el plan {A} y el plan {B} producen exactamente las mismas mh totales pero distinto costo; para aislar el criterio 2, las dos opciones deben tener igual mh pero diferente cost_usd (p.ej. A-MAINT=50 USD/5000 mh y B-MAINT=80 USD/5000 mh con presupuesto B=80 USD que sólo permite uno); verificar que se selecciona A-MAINT; (c) **asset_id ASC con mismas horas y mismo costo** — tres activos A, B, C cada uno con MAINTENANCE al mismo cost_usd y misma mh; presupuesto que sólo permite dos; los tres posibles pares {A,B}, {A,C}, {B,C} deben producir iguales mh y mismo costo total para que sólo el criterio 3 decida; verificar que el plan contiene {A, B} y no {A, C} ni {B, C}; (d) **tipo MAINT < REIMAGE < REPLACE con mismas mh y mismo costo** — un único activo X con MAINT=60 USD/3000 mh, REIMAGE=60 USD/3000 mh, REPLACE=60 USD/3000 mh y presupuesto B=60 USD; los tres tipos producen iguales mh y mismo costo total, de modo que sólo el criterio 4 decide; verificar que se elige MAINTENANCE; (e) **costo individual > B** — una opción con cost_usd > budget_usd; verificar que el guard `c > B` la omite sin error de dimensión NumPy; (f) **empate entre combinaciones de activos** — instancia del ejemplo del diseño (A=60 USD/4000 mh, B=60 USD/4000 mh, C=60 USD/4000 mh, B=120 USD); verificar plan {A,B}; (g) **factibilidad** — sum(costos) ≤ budget siempre (Property 15); (h) **presupuesto exacto = min_cost_usd** → al menos una intervención; (i) **presupuesto < min_cost_usd** → selected=[] sin excepción; (j) **candidatos vacíos** → SimulationResult con todo en cero; (k) **determinismo** — mismo input dos veces → resultado idéntico (Property 18); (l) **una sola intervención por activo** — nunca el mismo asset_id dos veces en selected; (m) **conversión milli_h reutilizada** — calcular milli_h fuera de solve_mckp con la misma fórmula; verificar que la comparación == en la reconstrucción produce el mismo resultado; (n) **ventana temporal** — tickets fuera de [obs_start, obs_end) no alteran milihoras del plan; (o) **límite 300 candidatos** — con 400 elegibles, min_cost_usd y orden asset_id se calculan sobre los 300 seleccionados tras el reordenamiento
    _Requirements: 6.1, 6.2, 6.3, 6.7, 6.9_
  - [x] 7.3 Escribir tests para `compute_roi`: denominador > 0 siempre (Property 17); cálculo correcto con valores conocidos incluyendo ROI negativo; entrada en horas decimales (no milihoras); ROI no modifica la selección del optimizador
    _Requirements: 6.4_

  > **Checkpoint B** — suite de tests pasa; cobertura ≥ 70 % en `analytics.py` y `optimizer.py`.

- [x] 8. Módulo IA (`src/ai_client.py`)
  - [x] 8.1 Implementar `generate_group_diagnosis`: construir prompt con valores pre-calculados del diseño, incluir advertencia de muestra insuficiente cuando `insufficient_sample=True`, invocar Bedrock con `boto3` API Converse usando región y modelo configurados externamente
    _Requirements: 8.1, 8.2, 8.3, 8.6_
  - [x] 8.2 Implementar manejo de excepciones con dos cláusulas separadas (`ClientError` y `Exception`); registrar tipo de error sin exponer credenciales; retornar `FALLBACK_MESSAGE` en ambos casos
    _Requirements: 8.5, 8.7, 9.3_
  - [x] 8.3 Implementar `generate_maintenance_plan`: construir prompt con DataFrame de grupos críticos, generar plan con secciones Hallazgo / Hipótesis, aplicar el mismo manejo de excepciones y fallback
    _Requirements: 8.4, 8.8_
  - [x] 8.4 Escribir tests unitarios para `ai_client.py` con `unittest.mock`: verificar que el fallback se activa ante `ClientError`, que el prompt incluye la advertencia de muestra insuficiente, y que Bedrock nunca se invoca con los CSV completos
    _Requirements: 8.2, 8.5, 8.6, 8.7_

- [x] 9. Dashboard Streamlit (`app.py`)
  - [x] 9.1 Cargar y conservar en caché los datos originales de activos y tickets; recalcular los indicadores para el período de observación seleccionado cuando este cambie, usando todos los grupos de ese período como referencia para la normalización percentil del IFO; aplicar los filtros de sede sobre los resultados ya calculados para dicho período
    _Requirements: 7.1_
  - [x] 9.2 Implementar Tab 1 — Dashboard ejecutivo: cuatro KPIs con lógica de "Sin datos" para IFO promedio, filtros en sidebar por `site` y período, tabla interactiva con columnas del Req 7.3 y los iconos 🔴/⚪/⚠️, dos gráficos Plotly
    _Requirements: 7.1, 7.2, 7.3, 7.4_
  - [x] 9.3 Implementar la selección de fila en la tabla: mostrar detalle histórico del grupo; añadir botón "Generar diagnóstico IA" que invoca `generate_group_diagnosis` y guarda la respuesta en `st.session_state["diagnosis_{group_key}"]`; renderizar secciones Hallazgo / Hipótesis con estilos visuales diferenciados
    _Requirements: 7.5, 7.6, 8.3, 8.4_
  - [x] 9.4 Implementar Tab 2 — Simulador presupuestal: `st.number_input` con recálculo en cada cambio, tabla de intervenciones seleccionadas, sección de supuestos colapsada con advertencia de proyección, mensajes de presupuesto insuficiente y de candidatos vacíos
    _Requirements: 6.5, 6.6, 6.7, 6.8_
  - [x] 9.5 Implementar Tab 3 — Planes de mantenimiento: botón "Generar plan de mantenimiento" que invoca `generate_maintenance_plan`, guardar resultado en `st.session_state["maintenance_plan"]`, renderizar secciones etiquetadas
    _Requirements: 8.4, 8.8_

  > **Checkpoint C** — aplicación Streamlit completa ejecutable localmente con datos en `data/raw/`.

- [x] 10. Test de integración y calidad estática
  - [x] 10.1 Cubrir la integración y validaciones con `tests/test_integration.py` para el pipeline completo con datos sintéticos locales, `tests/test_ingestion.py` para la integración S3 mediante mocks y `tests/test_ai_client.py` para la integración Bedrock mediante mocks. Estas coberturas son independientes; ninguna prueba integra simultáneamente S3 y Bedrock.
    _Requirements: 11.1_
  - [x] 10.2 Ejecutar `ruff check src/ tests/` y corregir todos los errores de nivel alto; documentar las advertencias de nivel bajo aceptadas
    _Requirements: 11.3_
  - [x] 10.3 Ejecutar `bandit -r src/` y corregir todos los hallazgos de severidad alta; documentar los de severidad baja si se aceptan
    _Requirements: 11.3_
  - [x] 10.4 Ejecutar `pytest --cov=src/analytics --cov=src/optimizer --cov-report=term-missing` y verificar cobertura ≥ 70 % en ambos módulos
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
