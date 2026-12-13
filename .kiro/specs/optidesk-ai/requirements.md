# Requirements Document

## Introduction

OptiDesk AI es una plataforma de inteligencia operativa para infraestructura
tecnológica empresarial, desarrollada como solución al Reto 2: Inteligencia de
Datos de la Hackathon AWS desde Cero.

La plataforma integra dos fuentes de datos sintéticos —historial de tickets de
soporte TI e inventario de activos tecnológicos— para identificar patrones de
incidentes recurrentes y determinar qué combinaciones de sede, fabricante,
modelo y sistema operativo generan mayor carga operativa. La solución ofrece
un dashboard ejecutivo, un motor analítico, un simulador presupuestal y
diagnósticos generados con Amazon Bedrock.

El alcance es un MVP funcional orientado al análisis y la toma de decisiones
gerenciales, no un gestor de tickets operacional. Todos los datos son
exclusivamente sintéticos.

---

## Glossary

| Término | Definición |
|---|---|
| **OptiDesk AI** | La plataforma de inteligencia operativa objeto de este documento. |
| **Motor Analítico** | Módulo Python/Pandas que unifica datos, calcula indicadores y expone resultados al Dashboard y al Simulador. |
| **Dashboard** | Interfaz web Streamlit que muestra KPI, gráficos y diagnósticos de IA. |
| **Simulador** | Módulo que, dado un presupuesto, selecciona el conjunto óptimo de intervenciones maximizando las horas recuperadas. |
| **Módulo IA** | Componente que invoca Amazon Bedrock para generar texto explicativo a partir de resultados pre-calculados. |
| **Ticket** | Registro sintético de un incidente o solicitud de soporte asociado a un activo, almacenado en `tickets.csv`. |
| **Activo tecnológico** | Equipo registrado en `assets.csv` con atributos: `asset_id`, `site`, `manufacturer`, `model`, `os_name`, `os_version`, `purchase_date`, `maintenance_cost_usd`, `reimage_cost_usd`, `replacement_cost_usd`. |
| **IFO (Índice de Fricción Operativa)** | Indicador compuesto calculado en Python: `IFO = 100 × (0.40 × F + 0.35 × H + 0.25 × R)`. Véase Requirement 2. |
| **F (Frecuencia normalizada)** | Tickets por cada 100 activos-mes, normalizados por ranking percentil entre grupos. |
| **H (Carga horaria normalizada)** | Horas de resolución por activo, normalizadas por ranking percentil entre grupos. |
| **R (Tasa de reincidencia)** | Proporción de tickets recurrentes sobre el total de tickets del grupo. |
| **Ticket recurrente** | Ticket de un `asset_id` y `category` que tiene un incidente anterior en los 30 días previos, calculado cronológicamente. |
| **Grupo** | Combinación única de `site`, `manufacturer`, `model`, `os_name` y `os_version`. |
| **Grupo crítico** | Grupo cuyo IFO score supera el umbral configurable (valor inicial: 70 puntos). |
| **Top-5 ranking** | Los cinco grupos con mayor IFO score, independientemente del umbral crítico. |
| **Intervención** | Acción correctiva tipificada: `MAINTENANCE`, `REIMAGE` o `REPLACE`. Cada activo recibe como máximo una. |
| **Horas recuperadas** | Estimación de horas de soporte que se liberarían al aplicar una intervención, calculada en Python con efectividad configurable. |
| **MCKP** | Multiple-Choice Knapsack Problem: modelo de optimización del Simulador. |
| **ROI de intervención** | `(horas_recuperadas × support_hourly_cost_usd − costo_intervención) / costo_intervención`, expresado como proyección. El divisor nunca es cero porque todos los costos de intervención deben ser mayores que cero (véase Req 6). |
| **asset_months** | Unidad de exposición de un grupo: `asset_count × (observation_days / 30)`. Usada para calcular F_raw. |
| **Período de observación** | Ventana temporal para el cálculo de métricas IFO; valor inicial 90 días, configurable. No incluye la ventana histórica de reincidencia. |
| **Ventana histórica de reincidencia** | Los 30 días anteriores al inicio del período de observación, usados exclusivamente para evaluar si un ticket es recurrente. Los tickets de esta ventana no se contabilizan en las métricas del IFO. |
| **Hallazgo** | Dato derivado directamente de los cálculos del Motor Analítico. |
| **Hipótesis** | Interpretación o inferencia de causa raíz generada por Bedrock, no garantizada por los datos. |
| **Bedrock** | Amazon Bedrock, servicio AWS utilizado para generar texto explicativo mediante la API Converse. |
| **IAM Role** | Rol de AWS con permisos mínimos sobre S3 y Bedrock asignado a la instancia EC2. |
| **Muestra insuficiente** | Indicador que señala que un grupo no tiene suficientes tickets para sustentar conclusiones estadísticas (umbral configurable). |
| **CSV sintético** | Archivo CSV generado con datos ficticios; no contiene nombres reales, correos ni números de serie reales. |

---

## Requirements

### Requirement 1: Esquema y validación de datos de entrada

**User Story:** Como analista de TI, quiero que el sistema valide estrictamente
los archivos CSV de entrada para garantizar que los datos sean sintéticos,
completos y coherentes antes de cualquier análisis.

#### Acceptance Criteria

1.1 THE OptiDesk AI Motor Analítico SHALL aceptar únicamente las columnas
autorizadas definidas para cada archivo:

- `assets.csv`: `asset_id`, `site`, `manufacturer`, `model`, `os_name`,
  `os_version`, `purchase_date`, `maintenance_cost_usd`, `reimage_cost_usd`,
  `replacement_cost_usd`.
- `tickets.csv`: `ticket_id`, `asset_id`, `category`, `open_date`,
  `close_date`, `resolution_hours`.

1.2 IF un archivo CSV contiene columnas no incluidas en la lista autorizada,
THEN THE OptiDesk AI Motor Analítico SHALL rechazar el archivo, registrar en
log los nombres de las columnas no autorizadas e interrumpir la ingesta sin
lanzar una excepción no controlada.

1.3 THE OptiDesk AI Motor Analítico SHALL validar que los archivos CSV no
contengan campos de nombre personal, correo electrónico ni número de serie
real. Los campos de texto libre no están permitidos en ninguno de los dos
esquemas.

1.4 IF `assets.csv` contiene valores duplicados en `asset_id`, THEN THE
OptiDesk AI Motor Analítico SHALL rechazar el archivo e indicar los
identificadores duplicados en el mensaje de error.

1.5 IF `tickets.csv` contiene valores duplicados en `ticket_id`, THEN THE
OptiDesk AI Motor Analítico SHALL rechazar el archivo e indicar los
identificadores duplicados en el mensaje de error.

1.6 IF `tickets.csv` referencia un `asset_id` que no existe en `assets.csv`,
THEN THE OptiDesk AI Motor Analítico SHALL rechazar las filas huérfanas,
registrarlas en log e informar al usuario cuántas filas fueron descartadas.

1.7 THE OptiDesk AI Motor Analítico SHALL permitir que existan activos en
`assets.csv` sin tickets asociados en `tickets.csv`; dichos activos serán
incluidos en el inventario con cero incidentes.

1.8 IF cualquier fila de `tickets.csv` presenta `resolution_hours` con valor
negativo o nulo, THEN THE OptiDesk AI Motor Analítico SHALL descartar esa
fila, registrarla en log e informar al usuario.

1.9 IF cualquier fila presenta fechas con formato inválido o `close_date`
anterior a `open_date`, THEN THE OptiDesk AI Motor Analítico SHALL descartar
esa fila, registrarla en log e informar al usuario.

1.10 WHEN la validación concluye sin errores fatales, THE OptiDesk AI Motor
Analítico SHALL registrar en log: número de activos, tickets válidos, filas
descartadas y motivo de descarte por categoría.

1.11 IF cualquier fila de `assets.csv` presenta `maintenance_cost_usd`,
`reimage_cost_usd` o `replacement_cost_usd` con valor no entero, nulo, cero o
negativo, THEN THE OptiDesk AI Motor Analítico SHALL rechazar esa fila,
registrarla en log con el campo infractor e informar al usuario cuántas filas
fueron descartadas. Los costos deben ser enteros positivos en USD.

---

### Requirement 2: Cálculo del Índice de Fricción Operativa (IFO)

**User Story:** Como gerente de TI, quiero conocer el IFO de cada combinación
sede/fabricante/modelo/SO para priorizar dónde enfocar los esfuerzos de
mantenimiento, con una fórmula transparente y reproducible.

#### Acceptance Criteria

2.1 THE OptiDesk AI Motor Analítico SHALL calcular el IFO score aplicando
exclusivamente la siguiente fórmula en Python:

```
IFO = 100 × (w_F × F_norm + w_H × H_norm + w_R × R)
```

donde los pesos configurables tienen valores iniciales `w_F = 0.40`,
`w_H = 0.35`, `w_R = 0.25`, y la suma de los tres pesos debe ser exactamente
1.0 (100 %).

2.2 THE OptiDesk AI Motor Analítico SHALL agrupar los activos por la
combinación `(site, manufacturer, model, os_name, os_version)` antes de
calcular cualquier métrica.

2.3 THE OptiDesk AI Motor Analítico SHALL calcular F_raw para cada grupo
mediante la fórmula:

```
asset_months = asset_count × (observation_days / 30)
F_raw = (ticket_count / asset_months) × 100
```

donde `observation_days` es el período de observación configurado (valor
inicial: 90 días) y se asume que todos los activos del inventario estuvieron
activos durante el período completo. El generador de datos sintéticos debe
garantizar que la `purchase_date` de todos los activos sea anterior al inicio
del período de observación. F_norm se obtiene normalizando F_raw mediante
ranking percentil entre todos los grupos que tienen al menos un ticket.

2.4 THE OptiDesk AI Motor Analítico SHALL calcular H como el total de
`resolution_hours` del grupo dividido entre el número de activos del grupo,
y normalizar H mediante ranking percentil entre todos los grupos.

2.5 THE OptiDesk AI Motor Analítico SHALL calcular R como la proporción de
tickets recurrentes sobre el total de tickets del grupo según la definición
del Requirement 3; R no requiere normalización adicional (ya es un valor entre
0 y 1).

2.6 IF un grupo tiene cero tickets en el período de observación, THEN THE
OptiDesk AI Motor Analítico SHALL asignarle IFO = 0 y no incluirlo en el
ranking percentil de F ni de H.

2.7 IF dos o más grupos obtienen el mismo valor en F o H antes de la
normalización percentil, THEN THE OptiDesk AI Motor Analítico SHALL aplicar el
método de ranking `"average"` de pandas para desempate.

2.8 IF la suma de los pesos configurados difiere de 1.0, THEN THE OptiDesk AI
Motor Analítico SHALL rechazar la configuración y registrar un error antes de
ejecutar cualquier cálculo.

2.9 WHEN el cálculo del IFO concluye, THE OptiDesk AI Motor Analítico SHALL
exponer los resultados como un DataFrame con columnas:
`group_key`, `site`, `manufacturer`, `model`, `os_name`, `os_version`,
`ticket_count`, `asset_count`, `resolution_hours_total`, `F_raw`, `F_norm`,
`H_raw`, `H_norm`, `R`, `ifo_score`, `is_critical`, `insufficient_sample`.

---

### Requirement 3: Cálculo de reincidencia

**User Story:** Como analista de TI, quiero que el sistema identifique
automáticamente los tickets recurrentes para medir con precisión la tasa de
reincidencia de cada grupo.

#### Acceptance Criteria

3.1 THE OptiDesk AI Motor Analítico SHALL marcar un ticket como recurrente
cuando exista al menos un ticket anterior del mismo `asset_id` y `category`
cuya `close_date` esté dentro de los 30 días anteriores a la `open_date` del
ticket evaluado.

3.2 THE OptiDesk AI Motor Analítico SHALL ordenar cronológicamente los tickets
por `open_date` antes de evaluar la condición de reincidencia, usando Python
sin delegar este cálculo a un modelo de lenguaje.

3.3 THE OptiDesk AI Motor Analítico SHALL calcular la tasa de reincidencia del
grupo R como:

```
R = tickets_recurrentes_del_grupo / tickets_totales_del_grupo
```

3.4 THE OptiDesk AI Motor Analítico SHALL calcular R como:

```
R = tickets_recurrentes_del_grupo / tickets_totales_del_grupo
```

cuando el grupo tenga al menos un ticket observado. Un grupo con un único
ticket puede tener R > 0 si ese ticket es recurrente (es decir, si existe un
ticket previo del mismo `asset_id` y `category` dentro de la ventana
histórica). IF un grupo no tiene ningún ticket observado, THEN THE OptiDesk AI
Motor Analítico SHALL asignar R = 0.

3.5 THE OptiDesk AI Motor Analítico SHALL utilizar la ventana de reincidencia
(30 días por defecto) como parámetro configurable.

3.6 THE OptiDesk AI Motor Analítico SHALL cargar los tickets de los 30 días
anteriores al inicio del período de observación como historial de referencia
para evaluar la condición de reincidencia del primer tramo del período. Estos
tickets previos al período de observación no se contabilizarán en
`ticket_count`, `resolution_hours_total` ni en ninguna otra métrica del IFO.

---

### Requirement 4: Clasificación y ranking de grupos

**User Story:** Como gerente de TI, quiero distinguir entre el ranking de
grupos más problemáticos y los grupos que superan un umbral crítico, para
evitar que grupos con alta fricción relativa sean confundidos con grupos
objetivamente problemáticos.

#### Acceptance Criteria

4.1 THE OptiDesk AI Motor Analítico SHALL identificar el Top-5 ranking como
los cinco grupos con mayor IFO score, independientemente de que superen o no
el umbral crítico.

4.2 THE OptiDesk AI Motor Analítico SHALL clasificar como crítico únicamente
a los grupos cuyo IFO score sea mayor que el umbral configurable, con valor
inicial de 70 puntos (escala 0–100).

4.3 THE OptiDesk AI Motor Analítico SHALL marcar con el indicador
`insufficient_sample = True` a todo grupo que tenga menos tickets que el
umbral mínimo configurable (valor inicial: 10 tickets) durante el período de
observación, independientemente de su IFO score.

4.4 THE OptiDesk AI Dashboard SHALL mostrar el indicador de muestra
insuficiente en la tabla de grupos para que el usuario no confunda hallazgos
estadísticos con grupos de baja representatividad.

4.5 IF todos los grupos tienen IFO score inferior al umbral crítico, THEN THE
OptiDesk AI Dashboard SHALL informar que no existen grupos críticos y mostrar
igualmente el Top-5 ranking para referencia.

---

### Requirement 5: Ingesta de datos y origen por entorno

**User Story:** Como ingeniero de despliegue, quiero que el sistema cargue los
datos desde S3 en producción y desde el sistema de archivos local en
desarrollo, con un origen explícito y sin cambios silenciosos de fuente.

#### Acceptance Criteria

5.1 THE OptiDesk AI Motor Analítico SHALL leer el origen de datos desde un
parámetro de configuración explícito con dos valores posibles: `s3` y `local`.

5.2 WHILE el origen configurado es `s3`, THE OptiDesk AI Motor Analítico SHALL
cargar `assets.csv` y `tickets.csv` desde el bucket y prefijo configurados en
Amazon S3 usando boto3.

5.3 WHILE el origen configurado es `local`, THE OptiDesk AI Motor Analítico
SHALL cargar `assets.csv` y `tickets.csv` desde el directorio `data/raw/`.

5.4 IF el origen configurado es `s3` y la conexión a S3 falla, THEN THE
OptiDesk AI Motor Analítico SHALL registrar el error de conexión en log sin
exponer credenciales ni detalles internos de autenticación, e interrumpir la
ingesta con un mensaje de error descriptivo al usuario. El sistema NO deberá
cambiar silenciosamente al origen `local`.

5.5 IF el origen configurado es `local` y los archivos no se encuentran en
`data/raw/`, THEN THE OptiDesk AI Motor Analítico SHALL mostrar un mensaje de
error descriptivo e interrumpir la ingesta.

5.6 WHEN la ingesta concluye exitosamente, THE OptiDesk AI Motor Analítico
SHALL registrar en log el origen utilizado, la ubicación exacta de los
archivos y el número de filas cargadas por archivo.

---

### Requirement 6: Simulador presupuestal

**User Story:** Como gerente, quiero ingresar un presupuesto disponible y
obtener automáticamente el plan de intervenciones que maximice las horas de
soporte recuperadas dentro de ese presupuesto, conociendo los supuestos del
modelo.

#### Acceptance Criteria

6.1 THE OptiDesk AI Simulador SHALL modelar la selección de intervenciones
como un Multiple-Choice Knapsack Problem (MCKP): para cada activo elegible se
puede seleccionar como máximo una intervención del conjunto
`{MAINTENANCE, REIMAGE, REPLACE}` o ninguna (opción de no intervenir),
maximizando las horas potencialmente recuperadas sin superar el presupuesto.
La opción de no intervenir no cuenta como intervención financiada y nunca
activa el mensaje de presupuesto insuficiente. El ROI es un indicador
financiero complementario, no el objetivo de la optimización.

6.2 THE OptiDesk AI Simulador SHALL resolver el MCKP mediante programación
dinámica en Python. Los costos de cada intervención se obtendrán de los campos
`maintenance_cost_usd`, `reimage_cost_usd` y `replacement_cost_usd` del
activo correspondiente en `assets.csv`, garantizando que todos sean enteros
positivos en USD con resolución presupuestal de USD 1.

6.3 THE OptiDesk AI Simulador SHALL calcular las horas potencialmente
recuperadas de cada intervención para un activo como:

```
horas_recuperadas = resolution_hours_activo_90d × efectividad_tipo
```

donde `resolution_hours_activo_90d` es la suma de `resolution_hours` de los
tickets con `open_date` en el intervalo `[obs_start, obs_end)` —inicio
inclusivo, fin exclusivo— para ese `asset_id` específico. Este cálculo utiliza
exactamente la misma ventana temporal que `compute_ifo()` y no incluye tickets
del historial de reincidencia. Los valores de efectividad configurables son:
- `MAINTENANCE`: 0.25 (25 %)
- `REIMAGE`: 0.55 (55 %)
- `REPLACE`: 0.85 (85 %)

6.4 THE OptiDesk AI Simulador SHALL calcular el ROI de cada intervención
seleccionada como indicador financiero complementario:

```
ROI = (horas_recuperadas × support_hourly_cost_usd − costo_intervención)
      / costo_intervención
```

donde `support_hourly_cost_usd` es un parámetro configurable y
`costo_intervención` es siempre mayor que cero (garantizado por la validación
del Requirement 1.11). El ROI es una proyección a 90 días, no un ahorro
garantizado.

6.5 THE OptiDesk AI Simulador SHALL presentar para cada intervención
seleccionada: grupo afectado, `asset_id`, tipo de intervención, costo
estimado en USD, horas recuperadas estimadas y ROI calculado.

6.6 THE OptiDesk AI Simulador SHALL mostrar los supuestos del modelo: valores
de efectividad utilizados, `support_hourly_cost_usd`, horizonte de 90 días y
la advertencia de que los resultados son proyecciones, no garantías.

6.7 THE OptiDesk AI Simulador SHALL diferenciar dos situaciones sin
intervenciones disponibles:

a) IF no existen activos elegibles (ningún activo pertenece a un grupo crítico
   con muestra suficiente y horas registradas), THEN THE OptiDesk AI Simulador
   SHALL mostrar el mensaje: "No hay activos elegibles para intervención en
   los grupos críticos actuales."

b) IF existen activos elegibles pero el presupuesto ingresado es menor que el
   costo de la intervención de menor costo disponible, THEN THE OptiDesk AI
   Simulador SHALL mostrar el monto mínimo requerido para la intervención más
   económica disponible.

En ninguno de los dos casos el sistema lanzará una excepción no controlada.

6.8 WHEN el gerente modifica el valor del presupuesto en el Dashboard, THE
OptiDesk AI Simulador SHALL recalcular la selección óptima sin requerir
recarga de página.

6.9 THE OptiDesk AI Simulador SHALL resolver desempates entre planes de
intervención aplicando el siguiente orden de prioridad estricto:

1. Mayor total de horas recuperadas (objetivo primario).
2. Menor costo total en USD.
3. Cuando horas y costo sean iguales, recorrer los `asset_id` candidatos en
   orden ascendente; en el primer `asset_id` donde los planes difieran —uno
   incluye el activo y el otro no—, se preferirá el plan que incluye ese
   activo. Esta regla es equivalente a la reconstrucción hacia adelante del
   algoritmo DP de sufijos: si intervenir el activo con el `asset_id` más
   pequeño aún no decidido conserva el valor óptimo, se interviene.
4. Cuando el mismo activo pueda recibir más de una intervención igualmente
   válida, se aplicará el orden `MAINTENANCE` → `REIMAGE` → `REPLACE`.

La opción de no intervenir sobre un activo no forma parte del plan y no
activa ninguno de estos criterios de desempate.

---

### Requirement 7: Dashboard ejecutivo

**User Story:** Como ejecutivo, quiero ver en una sola pantalla los
indicadores clave de soporte TI, con capacidad de filtrar y consultar
diagnósticos de IA, para tomar decisiones informadas sin consultar reportes
externos.

#### Acceptance Criteria

7.1 THE OptiDesk AI Dashboard SHALL mostrar en la pantalla principal los
siguientes cuatro KPI: total de tickets en el período, total de horas de
soporte consumidas, IFO promedio global y número de grupos críticos activos.
El IFO promedio global se calculará como el promedio aritmético del IFO score
de los grupos que tengan al menos un ticket durante el período seleccionado.
IF ningún grupo tiene tickets en el período seleccionado, THEN THE OptiDesk AI
Dashboard SHALL mostrar el KPI de IFO promedio global con el estado
"Sin datos".

7.2 THE OptiDesk AI Dashboard SHALL incluir filtros por `site` y por período
de observación; al modificar un filtro, todos los indicadores y gráficos SHALL
actualizarse sin recargar la página.

7.3 THE OptiDesk AI Dashboard SHALL presentar una tabla interactiva de grupos
ordenada de mayor a menor IFO score, con columnas: `site`, `manufacturer`,
`model`, `os_name`, `os_version`, frecuencia de incidentes, horas de soporte,
IFO score, indicador crítico e indicador de muestra insuficiente.

7.4 THE OptiDesk AI Dashboard SHALL incluir al menos dos gráficos Plotly:
distribución de tickets por `site` y distribución de horas de soporte por
`manufacturer`/`model`.

7.5 WHEN el usuario selecciona un grupo en la tabla, THE OptiDesk AI Dashboard
SHALL mostrar el detalle histórico de incidentes del grupo y el diagnóstico
generado por Bedrock para ese grupo.

7.6 THE OptiDesk AI Dashboard SHALL diferenciar visualmente las secciones
etiquetadas como "Hallazgo" (datos calculados) de las secciones etiquetadas
como "Hipótesis" (interpretación de Bedrock) en todas las áreas de análisis.

---

### Requirement 8: Inteligencia artificial con Amazon Bedrock

**User Story:** Como gerente de TI, quiero obtener diagnósticos en lenguaje
natural sobre los grupos críticos para comunicar hallazgos a stakeholders sin
conocimientos técnicos avanzados.

#### Acceptance Criteria

8.1 THE OptiDesk AI Módulo IA SHALL invocar Amazon Bedrock usando boto3 y la
API Converse, con región AWS y modelo configurados mediante parámetros
externos al código.

8.2 THE OptiDesk AI Módulo IA SHALL enviar a Bedrock únicamente los
resultados analíticos necesarios para el diagnóstico del grupo seleccionado;
no se enviarán los archivos CSV completos.

8.3 WHEN el Motor Analítico produce resultados para un grupo, THE OptiDesk AI
Módulo IA SHALL construir el prompt incluyendo los valores calculados (IFO
score, F, H, R, ticket_count, resolution_hours_total) e indicar explícitamente
a Bedrock que no debe modificar ni recalcular esas cifras.

8.4 WHEN Bedrock genera una respuesta, THE OptiDesk AI Módulo IA SHALL
etiquetar cada sección como "Hallazgo" (basado en datos calculados) o
"Hipótesis" (interpretación del modelo) antes de mostrarla al usuario.

8.5 THE OptiDesk AI Módulo IA SHALL incluir manejo de excepciones en toda
llamada a `bedrock-runtime`; si el servicio no está disponible o devuelve un
error, el sistema SHALL activar un fallback determinístico que muestre un
mensaje predefinido sin interrumpir el flujo del Dashboard.

8.6 IF los datos del grupo tienen `insufficient_sample = True`, THEN THE
OptiDesk AI Módulo IA SHALL incluir en el prompt la advertencia de muestra
insuficiente para que Bedrock la reconozca explícitamente en su respuesta.

8.7 IF una llamada a Bedrock falla por error de autenticación o autorización,
THEN THE OptiDesk AI Módulo IA SHALL registrar el error en log sin exponer
credenciales ni detalles de autenticación, y activar el fallback determinístico.

8.8 THE OptiDesk AI Módulo IA SHALL generar planes de mantenimiento preventivo
para los grupos críticos, basados en los patrones identificados por el Motor
Analítico, presentando cada plan con sus supuestos y limitaciones.

---

### Requirement 9: Seguridad y gestión de credenciales AWS

**User Story:** Como responsable de seguridad, quiero que la plataforma
gestione las credenciales AWS de forma segura y no exponga datos sensibles
en el código ni en los logs.

#### Acceptance Criteria

9.1 THE OptiDesk AI SHALL utilizar exclusivamente el IAM Role asignado a la
instancia EC2 para acceder a S3 y Bedrock en el entorno de producción; no se
escribirán `AWS_ACCESS_KEY_ID` ni `AWS_SECRET_ACCESS_KEY` en el código fuente
ni en archivos versionados.

9.2 THE OptiDesk AI SHALL utilizar perfiles AWS CLI o variables de entorno del
sistema operativo para autenticación en entornos de desarrollo local, sin
incluir claves de acceso en el repositorio de código.

9.3 IF cualquier llamada a AWS falla por error de autenticación o
autorización, THEN THE OptiDesk AI SHALL registrar en log el tipo de error y
el servicio afectado sin exponer credenciales, tokens ni detalles internos de
autenticación.

9.4 THE OptiDesk AI SHALL utilizar un IAM Role con permisos mínimos,
limitados a las acciones `s3:GetObject` y `s3:ListBucket` sobre el bucket de
datos, y las acciones necesarias de `bedrock-runtime` para invocar el modelo
configurado. El permiso `s3:PutObject` no se incluirá en el rol de ejecución
de la aplicación; la carga inicial de los CSV al bucket se realizará mediante
AWS CLI o consola, no mediante la aplicación.

9.5 THE OptiDesk AI SHALL requerir que el bucket S3 de datos tenga habilitado
el bloqueo de acceso público (Block Public Access) y el cifrado en reposo
mediante SSE-S3 o SSE-KMS; estas configuraciones deben documentarse en el
`README.md` como pasos obligatorios del despliegue.

9.6 THE OptiDesk AI SHALL requerir que el Security Group de la instancia EC2
exponga únicamente el puerto configurado de Streamlit al tráfico web y que el
acceso SSH (puerto 22) esté restringido a la IP administrativa autorizada;
ambas reglas deben documentarse en el `README.md` como pasos obligatorios del
despliegue.

---

### Requirement 10: Despliegue en AWS

**User Story:** Como ingeniero de despliegue, quiero que la aplicación sea
accesible públicamente desde EC2, con los archivos de datos en S3, para que
los usuarios puedan usarla desde cualquier navegador.

#### Acceptance Criteria

10.1 THE OptiDesk AI SHALL ejecutarse como aplicación Streamlit en una
instancia Amazon EC2 accesible mediante una URL pública (IP o DNS de la
instancia) en el puerto configurado.

10.2 THE OptiDesk AI SHALL almacenar los archivos `assets.csv` y `tickets.csv`
en un bucket de Amazon S3 privado, con bloqueo de acceso público habilitado y
cifrado en reposo activo, cuyo nombre y prefijo sean configurables mediante
parámetros externos al código.

10.3 THE OptiDesk AI SHALL funcionar correctamente cuando el origen de datos
esté configurado como `s3` en el entorno EC2, usando el IAM Role de la
instancia para autenticarse sin credenciales explícitas.

10.4 THE OptiDesk AI SHALL incluir un archivo `README.md` con instrucciones
verificables para: crear el bucket S3, subir los archivos CSV, configurar el
IAM Role, instalar dependencias y ejecutar la aplicación en EC2.

---

### Requirement 11: Calidad, cobertura y análisis estático

**User Story:** Como desarrollador del equipo, quiero contar con una suite de
pruebas automatizadas y herramientas de calidad para garantizar que los
cálculos críticos sean correctos y el código sea seguro ante cambios.

#### Acceptance Criteria

11.1 THE OptiDesk AI SHALL incluir pruebas unitarias con pytest que cubran el
cálculo del IFO (incluyendo casos de grupo vacío, muestra insuficiente y
desempate), la lógica del Simulador (incluyendo presupuesto insuficiente y
solución óptima conocida) y la validación de datos de entrada.

11.2 WHEN se ejecuta `pytest --cov` sobre los módulos `analytics.py` y
`optimizer.py`, THE OptiDesk AI SHALL reportar cobertura mínima del 70 % en
cada módulo. La cobertura de los módulos de UI y de integración con AWS no
está sujeta a este umbral.

11.3 THE OptiDesk AI SHALL ejecutarse sin errores de nivel alto de ruff
(linting) ni de bandit (análisis de seguridad estático) antes de cada
entrega; las advertencias de nivel bajo deberán ser documentadas si se
aceptan.

11.4 THE OptiDesk AI SHALL diferenciar en la documentación de rendimiento el
tiempo de procesamiento local del Motor Analítico (objetivo: menor a 30
segundos para 50 000 tickets) de las latencias de los servicios AWS (S3 y
Bedrock), que dependen de la red y del servicio.

11.5 THE OptiDesk AI Motor Analítico SHALL completar el pipeline de ingesta,
validación, unificación y cálculo de IFO en menos de 30 segundos para
conjuntos de datos de hasta 50 000 tickets en la instancia EC2 de referencia,
excluyendo el tiempo de descarga desde S3.
