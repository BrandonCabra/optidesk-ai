# Design Document — OptiDesk AI

## Overview

OptiDesk AI es una plataforma de inteligencia operativa para infraestructura
tecnológica empresarial. El MVP integra dos fuentes de datos sintéticos
(`assets.csv` y `tickets.csv`), calcula el Índice de Fricción Operativa (IFO),
optimiza un presupuesto de intervenciones y genera diagnósticos con Amazon
Bedrock, todo expuesto en un dashboard Streamlit.

### Decisiones de diseño clave

| Decisión | Alternativa descartada | Razón |
|---|---|---|
| Módulos Python puros para cálculos | Delegar a Bedrock | Integridad analítica: los LLM no deben inventar ni modificar cifras |
| MCKP con programación dinámica entera (DP) | Greedy / LP continua | El espacio de costos es entero pequeño (USD 1); DP garantiza optimalidad exacta |
| Streamlit + Plotly para UI | Flask/FastAPI + React | Prototipado rápido de MVP; no requiere separación frontend/backend |
| Configuración por variables de entorno y archivo `.env` | Variables hardcodeadas / TOML | Permite cambiar parámetros sin tocar el código; `pydantic-settings` lee `.env` y env vars del sistema operativo; sin dependencias adicionales de parseo para el MVP |
| Origen de datos explícito (`s3`/`local`) | Detección automática | Elimina ambigüedad y fallback silencioso prohibido por Req 5.4 |
| IAM Role en EC2, variables de entorno en local | Claves en código | Seguridad: nunca credenciales en repositorio (Req 9.1–9.2) |

---

## Architecture

```mermaid
flowchart TD
    subgraph Fuentes["Fuentes de datos"]
        S3["Amazon S3\nassets.csv · tickets.csv"]
        LOCAL["data/raw/\nassets.csv · tickets.csv"]
    end

    subgraph Core["src/ — Núcleo Python"]
        CFG["config.py\nSettings (.env + env vars)"]
        ING["ingestion.py\nCarga · Validación · Esquema"]
        ANA["analytics.py\nIFO · Reincidencia · Ranking"]
        OPT["optimizer.py\nMCKP · DP · ROI"]
        AI["ai_client.py\nBedrock Converse · Fallback"]
    end

    subgraph UI["app.py — Streamlit"]
        DASH["Dashboard\nKPI · Gráficos · Tabla"]
        SIM["Simulador\nSlider presupuesto · Plan"]
        DET["Detalle grupo\nHistórico · Diagnóstico IA"]
    end

    subgraph AWS["AWS"]
        S3
        BEDROCK["Amazon Bedrock\nAPI Converse"]
        EC2["Amazon EC2\nStreamlit :8501"]
        IAM["IAM Role\ns3:GetObject · s3:ListBucket\nbedrock:InvokeModel"]
    end

    CFG --> ING
    CFG --> ANA
    CFG --> OPT
    CFG --> AI
    S3 -->|origen=s3| ING
    LOCAL -->|origen=local| ING
    ING --> ANA
    ANA --> OPT
    ANA --> AI
    AI --> BEDROCK
    ANA --> DASH
    OPT --> SIM
    AI --> DET
    DASH --> UI
    SIM --> UI
    DET --> UI
    IAM -->|asignado a| EC2
```

### Flujo de datos principal

```
assets.csv + tickets.csv
  → ingestion.py  (validar esquema, descartar filas inválidas)
  → analytics.py  (unificar, calcular F/H/R/IFO, ranking, clasificación)
  → optimizer.py  (MCKP-DP para un presupuesto dado)
  → ai_client.py  (prompt con resultados pre-calculados → Bedrock → texto)
  → app.py        (Streamlit: KPI, gráficos, tabla, simulador, diagnósticos)
```

---

## Components and Interfaces

### `config.py` — Configuración centralizada

Carga parámetros desde variables de entorno y, opcionalmente, de un archivo
`.env` local (ignorado en EC2 donde las variables llegan desde el entorno del
sistema). No se usa `config.toml` en el MVP. La dependencia requerida es
`pydantic-settings`.

```python
from pydantic_settings import BaseSettings, SettingsConfigDict

class AppSettings(BaseSettings):
    # Origen de datos
    data_source: Literal["s3", "local"] = "local"
    s3_bucket: str = ""
    s3_prefix: str = "data/"
    local_data_dir: Path = Path("data/raw")

    # Período de observación
    observation_days: int = 90          # Req 2.3
    recurrence_window_days: int = 30    # Req 3.5
    min_sample_tickets: int = 10        # Req 4.3

    # Pesos IFO (deben sumar 1.0)
    ifo_weight_f: float = 0.40          # Req 2.1
    ifo_weight_h: float = 0.35
    ifo_weight_r: float = 0.25
    ifo_critical_threshold: float = 70.0  # Req 4.2

    # Simulador — límites de MVP (Ajuste 3)
    optimizer_max_candidates: int = 300   # máximo de activos elegibles
    optimizer_max_budget_usd: int = 10_000  # presupuesto máximo configurable

    # Simulador — efectividades
    effectiveness_maintenance: float = 0.25   # Req 6.3
    effectiveness_reimage: float = 0.55
    effectiveness_replace: float = 0.85
    support_hourly_cost_usd: float = 50.0     # Req 6.4

    # Bedrock
    aws_region: str = "us-east-1"
    bedrock_model_id: str = "amazon.nova-lite-v1:0"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
```

**Validación al arrancar:** si `sum(ifo_weight_f, ifo_weight_h, ifo_weight_r) ≠ 1.0`
el sistema lanza `ConfigurationError` antes de cualquier cálculo (Req 2.8).

**IAM:** la acción necesaria para invocar el modelo de Bedrock con la API
Converse es `bedrock:InvokeModel` (no `bedrock-runtime:InvokeModel`).

**Dependencia:** añadir `pydantic-settings>=2.3.0` a `requirements.txt`.

---

### `ingestion.py` — Carga y validación

```python
ASSETS_COLUMNS  = {"asset_id", "site", "manufacturer", "model",
                   "os_name", "os_version", "purchase_date",
                   "maintenance_cost_usd", "reimage_cost_usd",
                   "replacement_cost_usd"}

TICKETS_COLUMNS = {"ticket_id", "asset_id", "category",
                   "open_date", "close_date", "resolution_hours"}

def load_assets(settings: AppSettings) -> pd.DataFrame: ...
def load_tickets(settings: AppSettings) -> pd.DataFrame: ...
def validate_assets(df: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport]: ...
def validate_tickets(df: pd.DataFrame, valid_asset_ids: set) -> tuple[pd.DataFrame, ValidationReport]: ...
```

`ValidationReport` es un dataclass que acumula contadores de filas descartadas
por categoría de error y se registra en log al finalizar (Req 1.10).

**Reglas de validación secuenciales** (cada fila puede fallar solo en la
primera regla que incumple):

1. Columnas exactas: extra → rechazo del archivo completo (Req 1.2)
2. Duplicados en PK → rechazo del archivo completo (Req 1.4, 1.5)
3. `asset_id` huérfanos en tickets → descarte de filas (Req 1.6)
4. `resolution_hours` ≤ 0 o nulo → descarte de fila (Req 1.8); el campo debe
   ser estrictamente mayor que cero
5. Fechas inválidas o `close_date < open_date` → descarte de fila (Req 1.9)
6. Costos de intervención ≤ 0 o no enteros → descarte de fila (Req 1.11)

Activos sin tickets son válidos y se conservan (Req 1.7).

**Criterio de período de observación:** un ticket pertenece al período si su
`open_date` está dentro del intervalo `[obs_start, obs_end]`. La duración de
resolución (`resolution_hours`) es la registrada en el ticket, independientemente
de si `close_date` cae fuera del período.

---

### `analytics.py` — Motor analítico

```python
def compute_ifo(
    assets: pd.DataFrame,
    tickets: pd.DataFrame,
    settings: AppSettings,
) -> pd.DataFrame:
    """
    Retorna un DataFrame con columnas:
    group_key, site, manufacturer, model, os_name, os_version,
    ticket_count, asset_count, resolution_hours_total,
    F_raw, F_norm, H_raw, H_norm, R, ifo_score,
    is_critical, insufficient_sample
    """

def mark_recurrent_tickets(
    tickets: pd.DataFrame,
    recurrence_window_days: int,
) -> pd.DataFrame:
    """
    Añade columna `is_recurrent` a cada ticket.
    Ordena por open_date, evalúa ventana sobre close_date anterior
    del mismo (asset_id, category). Incluye tickets del historial
    previo al período (no contabilizan en métricas, solo en lookup).
    """

def compute_global_kpis(ifo_df: pd.DataFrame) -> dict: ...
```

**Pipeline interno de `compute_ifo`:**

```
1. Filtrar tickets al período de observación [obs_start, obs_end]
2. Cargar tickets del historial previo (ventana de recurrence_window_days antes de obs_start)
3. Llamar a mark_recurrent_tickets con tickets_obs + tickets_hist
4. Descartar tickets_hist del conteo; conservar solo is_recurrent para tickets_obs
5. GROUP BY (site, manufacturer, model, os_name, os_version)
   → ticket_count, asset_count, resolution_hours_total, recurrent_count
6. Calcular asset_months = asset_count × (observation_days / 30)
7. F_raw = (ticket_count / asset_months) × 100
8. H_raw = resolution_hours_total / asset_count
9. F_norm = percentile_rank(F_raw, method="average")  — solo grupos con ticket_count > 0
10. H_norm = percentile_rank(H_raw, method="average") — solo grupos con ticket_count > 0
11. R = recurrent_count / ticket_count  (0 si ticket_count == 0 o == 1)
12. IFO = 100 × (w_F × F_norm + w_H × H_norm + w_R × R)
    — grupos con ticket_count == 0 → IFO = 0
13. is_critical = ifo_score > ifo_critical_threshold
14. insufficient_sample = ticket_count < min_sample_tickets
```

---

### `optimizer.py` — Simulador presupuestal MCKP

```python
InterventionType = Literal["MAINTENANCE", "REIMAGE", "REPLACE"]

@dataclass
class InterventionOption:
    asset_id: str
    intervention: InterventionType
    cost_usd: int          # entero positivo, de assets.csv
    hours_recovered: float # resolution_hours_activo_90d × efectividad

@dataclass
class SimulationResult:
    selected: list[InterventionOption]
    total_cost_usd: int
    total_hours_recovered: float
    budget_used_usd: int
    budget_remaining_usd: int
    roi_per_item: list[float]   # calculado post-selección
    assumptions: dict           # supuestos del modelo para display

def build_options(
    ifo_df: pd.DataFrame,
    assets: pd.DataFrame,
    tickets: pd.DataFrame,
    settings: AppSettings,
) -> list[list[InterventionOption]]:
    """
    Construye los grupos de opciones del MCKP: una lista por activo elegible.

    Elegibilidad para el MVP:
    - El activo pertenece a un grupo con `is_critical = True`.
    - El activo pertenece a un grupo con `insufficient_sample = False`.
      Los activos de grupos con muestra insuficiente quedan excluidos del
      simulador en el MVP; siguen siendo visibles en el dashboard con su
      indicador de advertencia ⚠️ intacto.
    - El activo tiene `resolution_hours > 0` registradas en los últimos
      `observation_days` días (determinado por `open_date` dentro del
      período de observación).
    - Cada activo elegible produce exactamente tres opciones: MAINTENANCE,
      REIMAGE, REPLACE.
    - Si no existen activos elegibles, retorna una lista vacía y el
      simulador mostrará un mensaje informativo (Req 6.7 extendido).
    - El número de activos elegibles se limita a optimizer_max_candidates
      (valor inicial: 300). Si se supera, se seleccionan los 300 activos con
      mayor suma de `resolution_hours` individual acumulada durante el período
      de observación, calculada a nivel de `asset_id` —no a nivel de grupo—.
      Los activos con igual suma se ordenan por `asset_id` ascendente para
      garantizar determinismo.
    """

def solve_mckp(
    groups: list[list[InterventionOption]],
    budget_usd: int,
) -> SimulationResult:
    """
    Programación dinámica O(n × B) donde n = activos elegibles, B = presupuesto.

    Invariante de implementación (MCKP):
    - Se mantiene un array dp[0..B] donde dp[b] = máximo de horas recuperadas
      con exactamente b USD de presupuesto usado.
    - Para cada activo i, dp se actualiza usando exclusivamente los valores de
      dp de la iteración anterior (dp_prev), de modo que las opciones del activo
      i solo compiten entre sí y nunca se suman. Esto garantiza que un mismo
      activo no recibe dos intervenciones.
    - La opción de no intervenir sobre un activo i equivale a copiar dp_prev[b]
      sin modificación; siempre está disponible como alternativa.
    - Tras la actualización de cada activo, dp_prev se reemplaza por dp.

    Desempate: mayor horas → menor costo → asset_id asc → MAINTENANCE < REIMAGE < REPLACE.
    Mide y registra en log el tiempo de ejecución.
    """

def compute_roi(option: InterventionOption, support_hourly_cost_usd: float) -> float:
    """ROI = (horas × tarifa − costo) / costo  — costo siempre > 0."""
```

**Complejidad y límites del MVP:** O(n × B) en tiempo y espacio, con
n ≤ `optimizer_max_candidates` (valor inicial: 300 activos) y
B ≤ `optimizer_max_budget_usd` (valor inicial: USD 10 000). La tabla DP
ocupa aproximadamente 300 × 10 000 × 8 bytes ≈ 24 MB, manejable en memoria.
**No se garantiza escalabilidad a n = 5 000 activos o B = 100 000 USD sin
mediciones adicionales.** Si los requerimientos de escala crecen, se deberá
evaluar una implementación greedy aproximada o reducir el espacio de búsqueda.
El tiempo de ejecución se mide y registra en log en cada invocación.

---

### `ai_client.py` — Módulo IA con Amazon Bedrock

```python
def generate_group_diagnosis(
    group_row: pd.Series,
    settings: AppSettings,
) -> str:
    """
    Construye el prompt con valores pre-calculados del grupo,
    invoca bedrock-runtime converse, retorna texto etiquetado
    con secciones Hallazgo / Hipótesis.
    En caso de excepción retorna fallback determinístico.
    """

def generate_maintenance_plan(
    critical_groups: pd.DataFrame,
    settings: AppSettings,
) -> str: ...

FALLBACK_MESSAGE = (
    "El servicio de diagnóstico IA no está disponible en este momento. "
    "Los datos calculados siguen siendo válidos y se muestran a continuación."
)
```

**Contrato del prompt:**

```
Eres un analista de TI. Los siguientes valores fueron calculados
por el motor analítico de OptiDesk AI y son correctos; NO los
modifiques ni recalcules:

  - IFO score: {ifo_score:.1f} / 100
  - Frecuencia normalizada (F_norm): {F_norm:.3f}
  - Carga horaria normalizada (H_norm): {H_norm:.3f}
  - Tasa de reincidencia (R): {R:.3f}
  - Tickets en el período: {ticket_count}
  - Horas totales de soporte: {resolution_hours_total:.1f}
  [SI insufficient_sample] ADVERTENCIA: muestra insuficiente (<{min_sample} tickets).

Genera un diagnóstico con dos secciones:
1. **Hallazgo**: descripción objetiva basada en los datos anteriores.
2. **Hipótesis**: posibles causas raíz (no garantizadas por los datos).
```

**Manejo de excepciones** (Req 8.5, 8.7):

```python
try:
    response = bedrock.converse(...)
    return parse_response(response)
except ClientError as e:
    logger.error("Bedrock ClientError [%s]", e.response["Error"]["Code"])
    return FALLBACK_MESSAGE
except Exception as e:
    logger.error("Bedrock unexpected error [%s]", type(e).__name__)
    return FALLBACK_MESSAGE
```

Las dos cláusulas `except` están separadas para evitar la captura redundante
de `Exception` y sus subclases en una misma tupla. `ClientError` captura todos
los errores de autenticación, autorización y servicio de AWS. La segunda
cláusula captura cualquier error de red u inesperado. En ningún caso se
exponen credenciales, tokens ni detalles internos de autenticación en los logs.

---

### `app.py` — Dashboard Streamlit

La aplicación se estructura en tres secciones mediante `st.tabs`:

**Tab 1 · Dashboard ejecutivo**
- Cuatro KPIs (st.metric): total tickets, horas totales, IFO promedio global,
  grupos críticos. IFO promedio excluye grupos con ticket_count = 0; muestra
  "Sin datos" cuando no hay grupos activos (Req 7.1).
- Filtros en sidebar: multiselect `site`, slider de período.
- Tabla interactiva (st.dataframe) con columnas del Req 7.3; columna
  `is_critical` con icono 🔴/⚪; `insufficient_sample` con icono ⚠️.
- Gráfico Plotly 1: barras de tickets por `site`.
- Gráfico Plotly 2: barras horizontales de horas por `manufacturer/model`.
- Al seleccionar una fila, se muestra el detalle histórico del grupo. El
  diagnóstico de Bedrock **no se invoca automáticamente**; el usuario debe
  pulsar el botón "Generar diagnóstico IA" (Req 7.5). La respuesta se guarda
  en `st.session_state` con clave `diagnosis_{group_key}` para que no se
  regenere en cada rerun de Streamlit (Ajuste 6). Las secciones se muestran
  con cabeceras "Hallazgo" (fondo azul) / "Hipótesis" (fondo amarillo) (Req 7.6).

**Tab 2 · Simulador presupuestal**
- `st.number_input` para presupuesto en USD; recalcula en cada cambio (Req 6.8).
- Tabla de intervenciones seleccionadas: `asset_id`, tipo, costo, horas
  recuperadas, ROI (Req 6.5).
- Sección de supuestos colapsada con efectividades, tarifa/hora y advertencia
  de proyección (Req 6.6).
- Mensaje de presupuesto insuficiente con monto mínimo requerido (Req 6.7).

**Tab 3 · Planes de mantenimiento**
- Genera texto de plan preventivo para grupos críticos mediante Bedrock (Req 8.8).
  La generación se dispara con un botón explícito "Generar plan de mantenimiento";
  el resultado se guarda en `st.session_state["maintenance_plan"]` para no
  reinvocar Bedrock en cada rerun (Ajuste 6).
- Sección etiquetada: Hallazgo / Hipótesis (Req 8.4).

---

## Data Models

### `assets.csv` (esquema cerrado)

| Campo | Tipo | Restricciones |
|---|---|---|
| `asset_id` | string | PK, sin duplicados |
| `site` | string | Valor de un catálogo sintético |
| `manufacturer` | string | Valor de un catálogo sintético |
| `model` | string | Valor de un catálogo sintético |
| `os_name` | string | Valor de un catálogo sintético |
| `os_version` | string | Valor de un catálogo sintético |
| `purchase_date` | date ISO-8601 | Anterior al inicio del período de observación |
| `maintenance_cost_usd` | int | > 0 |
| `reimage_cost_usd` | int | > 0 |
| `replacement_cost_usd` | int | > 0 |

### `tickets.csv` (esquema cerrado)

| Campo | Tipo | Restricciones |
|---|---|---|
| `ticket_id` | string | PK, sin duplicados |
| `asset_id` | string | FK → `assets.asset_id` |
| `category` | string | Valor de un catálogo sintético |
| `open_date` | datetime ISO-8601 | — |
| `close_date` | datetime ISO-8601 | ≥ `open_date` |
| `resolution_hours` | float | > 0 (estrictamente; nulos y ceros se descartan en validación) |

### DataFrame de resultados IFO (Req 2.9)

| Campo | Tipo | Notas |
|---|---|---|
| `group_key` | string | Hash determinista de los cinco campos de grupo |
| `site` … `os_version` | string | Cinco campos del grupo |
| `ticket_count` | int | Solo tickets del período de observación |
| `asset_count` | int | Activos del grupo (incluyendo los sin tickets) |
| `resolution_hours_total` | float | Solo tickets del período |
| `F_raw` | float | (ticket_count / asset_months) × 100 |
| `F_norm` | float | Percentil rank [0, 1]; 0 si ticket_count = 0 |
| `H_raw` | float | resolution_hours_total / asset_count |
| `H_norm` | float | Percentil rank [0, 1]; 0 si ticket_count = 0 |
| `R` | float | [0, 1] |
| `ifo_score` | float | [0, 100] |
| `is_critical` | bool | ifo_score > threshold |
| `insufficient_sample` | bool | ticket_count < min_sample |

---

## Error Handling

| Situación | Comportamiento | Requisito |
|---|---|---|
| Columna extra en CSV | Rechazo completo del archivo; log con nombres | 1.2 |
| Duplicados en PK | Rechazo completo; log con IDs duplicados | 1.4, 1.5 |
| Fila huérfana en tickets | Descarte de fila; log con conteo | 1.6 |
| `resolution_hours` ≤ 0 o nulo | Descarte de fila; log; el campo debe ser estrictamente > 0 | 1.8 |
| Fecha inválida / invertida | Descarte de fila; log | 1.9 |
| Costo de intervención ≤ 0 | Descarte de fila; log con campo infractor | 1.11 |
| Suma de pesos IFO ≠ 1.0 | `ConfigurationError` al arrancar; no se ejecuta ningún cálculo | 2.8 |
| S3 no disponible | Log sin credenciales; error descriptivo al usuario; **no** cambia a local | 5.4 |
| Bedrock no disponible | Log sin credenciales; `FALLBACK_MESSAGE` en UI; flujo continúa | 8.5, 8.7 |
| Presupuesto < mínimo | Mensaje en UI con monto mínimo requerido; no es error fatal | 6.7 |
| Sin grupos con tickets | KPI "IFO promedio" muestra "Sin datos"; Top-5 vacío | 7.1 |
| Sin activos elegibles en simulador | Mensaje informativo en Tab 2; no es error fatal | 6.7 |

---

## Testing Strategy

### Pruebas unitarias (pytest parametrizado)

La estrategia principal usa `pytest.mark.parametrize` con casos deterministas
para los módulos `analytics.py`, `optimizer.py` e `ingestion.py`. Cada caso
de borde documentado en los requisitos tiene al menos un test parametrizado:
grupo vacío, muestra insuficiente, desempate, presupuesto insuficiente,
candidatos vacíos, etc.

### Property-based tests (Hypothesis — dependencia opcional)

Se usa [Hypothesis](https://hypothesis.readthedocs.io/) (`pip install hypothesis`)
para los invariantes matemáticos listados en la sección de Correctness Properties.
Es una dependencia de desarrollo adicional; si el equipo decide no incluirla,
cada propiedad se reemplaza por un test parametrizado con valores representativos
(cubiertos ≥ 5 casos por propiedad). El objetivo de cobertura del 70 % en
`analytics.py` y `optimizer.py` debe alcanzarse independientemente de si se
usa Hypothesis.

### Test de optimalidad del MCKP (fuerza bruta)

Se mantiene un test que verifica la optimalidad exacta de `solve_mckp` para
instancias con ≤ 5 activos y ≤ 3 opciones por activo, comparando contra una
solución por fuerza bruta. Este test se implementa con pytest parametrizado,
no requiere Hypothesis.

### Mocks para AWS

Se usa `unittest.mock` para simular las respuestas de S3 y Bedrock en los
tests de integración de la cadena completa. No se usa `moto` en el MVP salvo
que surja una necesidad específica que `unittest.mock` no pueda cubrir.

### UI / Streamlit

No sujeto a tests automatizados. Se verifica manualmente con un dataset de
referencia y se documenta en el README.

### IaC / Despliegue

No sujeto a tests automatizados. Se verifica siguiendo el checklist del README
(bucket S3, IAM Role, Security Group, `streamlit run`).

---

## Correctness Properties

Las siguientes propiedades se implementan con
[Hypothesis](https://hypothesis.readthedocs.io/) (`@given`, `@settings(max_examples=100)`).
Cada propiedad tiene un test unitario dedicado en `tests/`.

### Property 1: Invariante de rango IFO

**Enunciado:** Para cualquier combinación válida de pesos que sumen 1.0 y
valores F_norm, H_norm ∈ [0, 1] y R ∈ [0, 1], el IFO score calculado siempre
pertenece al intervalo [0, 100].

**Estrategia:** Generar aleatoriamente tres floats positivos normalizados a
suma 1.0, y tres floats en [0, 1]. Verificar `0 ≤ IFO ≤ 100`.

**Validates: Requirements 2.1**

---

### Property 2: Round-trip F_raw

**Enunciado:** Dado un `ticket_count` entero ≥ 0, un `asset_count` entero > 0
y un `observation_days` entero > 0, `F_raw` calculado con la fórmula definida
es siempre recuperable: `ticket_count = round(F_raw × asset_months / 100)`.

**Estrategia:** Generar ints positivos para los tres parámetros; calcular
F_raw; verificar round-trip.

**Validates: Requirements 2.3**

---

### Property 3: Idempotencia del ranking de desempate

**Enunciado:** Dado un DataFrame de grupos con valores F_raw o H_raw
potencialmente iguales, el ranking percentil con método `"average"` produce
el mismo resultado independientemente del orden de las filas de entrada.

**Estrategia:** Generar una lista de floats (con posibles duplicados), calcular
percentile_rank, permutar aleatoriamente la lista, recalcular y comparar.

**Validates: Requirements 2.7**

---

### Property 4: Validación de suma de pesos

**Enunciado:** Para cualquier tríplete de floats cuya suma difiera de 1.0 en
más de 1e-9, `AppSettings` lanza `ConfigurationError` sin ejecutar ningún
cálculo.

**Estrategia:** Generar tres floats positivos cuya suma sea distinta de 1.0;
verificar que la construcción del settings falla.

**Validates: Requirements 2.8**

---

### Property 5: Columnas del DataFrame de salida IFO

**Enunciado:** Para cualquier dataset sintético válido (≥ 1 activo, ≥ 0
tickets), el DataFrame retornado por `compute_ifo` siempre contiene
exactamente las columnas especificadas en Req 2.9 y ninguna adicional.

**Estrategia:** Generar datasets sintéticos pequeños con Hypothesis; verificar
el conjunto de columnas del resultado.

**Validates: Requirements 2.9**

---

### Property 6: Rechazo de esquema con columnas extra

**Enunciado:** Para cualquier DataFrame de assets o tickets al que se añada al
menos una columna no autorizada, `validate_assets` / `validate_tickets` retorna
un error fatal sin importar el contenido de los datos.

**Estrategia:** Generar DataFrames válidos y añadir columnas extra con nombres
arbitrarios; verificar rechazo.

**Validates: Requirements 1.1, 1.2**

---

### Property 7: Rechazo de duplicados en PK

**Enunciado:** Para cualquier DataFrame con al menos un `asset_id` duplicado
(o `ticket_id` duplicado), la validación retorna error fatal.

**Estrategia:** Generar listas de IDs, introducir al menos un duplicado; verificar.

**Validates: Requirements 1.4, 1.5**

---

### Property 8: Descarte de resolution_hours inválidas

**Enunciado:** Toda fila de tickets con `resolution_hours ≤ 0` es descartada;
las filas con `resolution_hours > 0` no son alteradas.

**Estrategia:** Generar DataFrames mixtos con valores positivos y no-positivos;
verificar que solo sobreviven los positivos.

**Validates: Requirements 1.8**

---

### Property 9: Descarte de fechas inválidas

**Enunciado:** Toda fila donde `close_date < open_date` es descartada; las
filas con fechas consistentes no son alteradas.

**Estrategia:** Generar pares de fechas con y sin inversión; verificar descarte.

**Validates: Requirements 1.9**

---

### Property 10: Descarte de costos de intervención inválidos

**Enunciado:** Toda fila de assets con al menos un costo de intervención ≤ 0
es descartada; las filas con todos los costos > 0 no son alteradas.

**Estrategia:** Generar DataFrames con costos positivos y no-positivos; verificar.

**Validates: Requirements 1.11**

---

### Property 11: Invariante R ∈ [0, 1]

**Enunciado:** Para cualquier lista de tickets de un grupo, la tasa de
reincidencia R calculada siempre pertenece al intervalo [0, 1].

**Estrategia:** Generar listas de tickets con `asset_id` y `category`
arbitrarios; verificar `0 ≤ R ≤ 1`.

**Validates: Requirements 3.3**

---

### Property 19: Precisión de la condición de reincidencia

**Enunciado:** Un ticket se marca como recurrente si y solo si la diferencia
entre su `open_date` y el `close_date` del incidente anterior del mismo
`(asset_id, category)` satisface:
`0 ≤ (open_date_actual − close_date_anterior).days < recurrence_window_days`.
Diferencias iguales o mayores a `recurrence_window_days` días no producen
marca de reincidencia.

**Estrategia:** Generar pares de tickets con diferencias de días exactamente
en el límite (`= recurrence_window_days`) y justo antes (`= recurrence_window_days − 1`);
verificar que solo el segundo se marca como recurrente.

**Validates: Requirements 3.1**

---

### Property 12: Tickets fuera del período no afectan métricas IFO

**Enunciado:** Añadir tickets con fechas anteriores al inicio del período de
observación (pero dentro de la ventana histórica) no modifica `ticket_count` ni
`resolution_hours_total` de ningún grupo.

**Estrategia:** Calcular IFO con dataset base; añadir tickets fuera del período;
recalcular y comparar `ticket_count` y `resolution_hours_total`.

**Validates: Requirements 3.6**

---

### Property 13: is_critical ↔ ifo_score > threshold

**Enunciado:** Para cualquier umbral configurable t ∈ (0, 100) y cualquier
IFO score s, `is_critical = (s > t)` exactamente.

**Estrategia:** Generar pares (s, t) arbitrarios; verificar la equivalencia booleana.

**Validates: Requirements 4.2**

---

### Property 14: insufficient_sample ↔ ticket_count < min_sample

**Enunciado:** Para cualquier umbral min_sample ≥ 1 y cualquier ticket_count,
`insufficient_sample = (ticket_count < min_sample)` exactamente, independiente
del IFO score.

**Estrategia:** Generar pares (count, threshold); verificar.

**Validates: Requirements 4.3**

---

### Property 15: Factibilidad del MCKP

**Enunciado:** La solución retornada por `solve_mckp` nunca supera el
presupuesto: `sum(costos seleccionados) ≤ budget_usd`.

**Estrategia:** Generar grupos de opciones con costos enteros positivos y un
presupuesto aleatorio; verificar invariante de costo.

**Validates: Requirements 6.1, 6.2**

---

### Property 16: Optimalidad del MCKP en instancias pequeñas

**Enunciado:** Para instancias con ≤ 5 activos y ≤ 3 opciones por activo,
`solve_mckp` encuentra la selección con el máximo de horas recuperadas dentro
del presupuesto (verificado por fuerza bruta).

**Estrategia:** Generar instancias pequeñas, resolver por fuerza bruta y por
DP; comparar horas recuperadas totales.

**Validates: Requirements 6.1, 6.2**

---

### Property 17: ROI con denominador siempre positivo

**Enunciado:** Para cualquier intervención con costo > 0 (garantizado por
validación del esquema), `compute_roi` no lanza división por cero y retorna
un float.

**Estrategia:** Generar costos enteros > 0 y horas ≥ 0; verificar que el
resultado es un float finito.

**Validates: Requirements 6.4**

---

### Property 18: Determinismo del simulador

**Enunciado:** Invocar `solve_mckp` dos veces con el mismo input siempre
produce el mismo resultado (mismos `asset_id`, mismo tipo de intervención,
mismo orden).

**Estrategia:** Generar una instancia aleatoria, llamar `solve_mckp` dos veces,
comparar listas de selección elemento a elemento.

**Validates: Requirements 6.9**
