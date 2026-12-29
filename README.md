# OptiDesk AI

**Inteligencia de datos para optimizar la capacidad operativa de soporte TI.**

OptiDesk AI analiza datos de activos tecnológicos e incidentes de soporte para identificar grupos de infraestructura con alta fricción operativa y simular intervenciones que permitan recuperar horas de capacidad del equipo de TI dentro de un presupuesto definido.

Proyecto desarrollado para el reto de Inteligencia de Datos del hackathon AWS.

## Demo pública

**Aplicación:** [http://44.212.51.249:8501](http://44.212.51.249:8501)  
**Repositorio:** [github.com/BrandonCabra/optidesk-ai](https://github.com/BrandonCabra/optidesk-ai)

La demo está desplegada en Amazon EC2 y obtiene sus archivos de datos desde un bucket privado de Amazon S3 mediante un rol IAM asociado a la instancia.

> **Aviso de la demo:** el endpoint público usa HTTP y, en esta versión, no implementa autenticación de usuarios. Utiliza exclusivamente datos sintéticos. No introduzcas información personal, empresarial ni credenciales.

## Problema

Las organizaciones pueden acumular incidentes recurrentes asociados a determinados modelos de equipos, sistemas operativos o sedes. Sin un análisis consolidado, resulta difícil identificar dónde se concentra la carga de soporte y qué intervenciones podrían generar mayor beneficio operativo.

OptiDesk AI transforma los registros de activos e incidentes en información para apoyar decisiones de mantenimiento, reinstalación o reemplazo de equipos.

La solución complementa los sistemas ITSM existentes: no pretende reemplazarlos ni gestionar tickets.

## Funcionalidades

- **Dashboard ejecutivo:** indicadores globales y visualización de grupos de infraestructura.
- **Índice de Fricción Operativa (IFO):** priorización de grupos según frecuencia de incidentes, horas de resolución y recurrencia.
- **Análisis de calidad de datos:** identificación y reporte de registros inválidos durante la ingesta.
- **Diagnóstico asistido por IA:** proveedor configurable Amazon Bedrock o Google Gemini, con respuestas deterministas de respaldo.
- **Plan de mantenimiento:** recomendaciones para revisar los grupos con mayor fricción.
- **Simulador presupuestal:** selección de intervenciones para maximizar las horas de soporte recuperadas dentro de un presupuesto.
- **Proveedor determinista:** diagnósticos y recomendaciones mediante reglas explícitas, disponible como proveedor y como fallback si un proveedor generativo falla.

## Arquitectura desplegada

```text
                  Usuario / navegador
                         |
                         v
              Amazon EC2 - t3.small
              Amazon Linux 2023
              Streamlit + Plotly
                         |
                         v
                 Pipeline Python
            +------------+------------+
            |            |            |
            v            v            v
       Ingesta y     Analítica     Optimizador
       validación       IFO          MCKP
            |            |            |
            +------------+------------+
                         |
              +----------+-----------+
              |                      |
              v                      v
         Amazon S3            Cliente de IA Python
        CSV privados             AI_PROVIDER
                                  /   |   \
                                 /    |    \
                         Bedrock  Gemini  Determinista
                         Converse API    reglas locales
                            \       /
                       fallback determinista

       EC2 accede a S3 mediante un rol IAM.
       Un fallo del proveedor generativo activa
       el motor de reglas deterministas.
```

### Servicios AWS

| Servicio | Responsabilidad | Estado en la demo |
|---|---|---|
| Amazon EC2 | Hospedaje de Streamlit en una instancia `t3.small`. | Activo |
| Amazon S3 | Almacenamiento privado de `assets.csv` y `tickets.csv`. | Activo |
| AWS IAM | Acceso de mínimo privilegio mediante el rol de instancia `OptiDeskEC2Role`. | Activo |
| Amazon Bedrock | Interpretación generativa de indicadores mediante Converse. | Integración implementada; inferencia pendiente de habilitación para la cuenta |
| Google Gemini | Generación de diagnósticos y planes mediante el proveedor Gemini. | Integrado; requiere configuración explícita y credenciales disponibles localmente |
| Proveedor determinista | Reglas locales para diagnósticos y planes, sin invocar servicios generativos. | Disponible como proveedor y fallback automático |

La instancia utiliza credenciales temporales del rol IAM. No se almacenan claves de acceso AWS en el repositorio ni en el archivo de configuración de la aplicación.

## Estado de la integración con IA

El cliente de IA en `src/ai_client.py` selecciona el proveedor configurado por `AI_PROVIDER`: `bedrock`, `gemini` o `deterministic`. Bedrock utiliza Boto3/Converse; Gemini utiliza el adaptador del proyecto; el proveedor determinista aplica reglas locales y no realiza llamadas de red. El proveedor predeterminado es Bedrock.

Si Bedrock o Gemini falla, OptiDesk AI genera una respuesta mediante el fallback determinista, sin presentarla como texto generado por IA. Para evitar llamadas externas, selecciona `AI_PROVIDER=deterministic`.

Gemini necesita `GEMINI_API_KEY` y puede configurarse con `GEMINI_MODEL_ID`. Mantén las credenciales en el entorno seguro o en un `.env` local excluido de Git; nunca las imprimas ni las añadas al repositorio.

**Limitación actual de la cuenta:** durante las pruebas, Amazon Bedrock respondió `ValidationException: Operation not allowed`. En Service Quotas, las cuotas de inferencia consultadas para Nova Lite (invocación bajo demanda y perfil de inferencia de varias regiones) aparecían con valor aplicado de cero. El error también se presentó desde el Playground de Bedrock.

Por este motivo, la demo actualmente utiliza el respaldo determinista de OptiDesk AI para generar diagnósticos y planes. La interfaz informa explícitamente que no se utilizó IA generativa. No se presenta el resultado de reglas como si fuera una respuesta de un modelo generativo. La integración Gemini está disponible para entornos configurados, pero no implica que esté habilitada en la demo desplegada.

La habilitación de inferencia queda pendiente de revisión por AWS Support a nivel de cuenta. Cambiar el identificador del modelo o utilizar un perfil de inferencia distinto no garantiza resolver una restricción de acceso o cuota asignada a la cuenta.

### Separación entre evidencia e interpretación

- **Hallazgo:** métricas calculadas por el motor analítico de Python. Sus valores no son modificados por el modelo.
- **Hipótesis:** interpretaciones y posibles causas que requieren verificación humana. Los indicadores no demuestran por sí solos una causa raíz.

El sistema no envía el conjunto completo de datos ni identificadores individuales de tickets a proveedores generativos. Antes de una invocación, valida los indicadores y sanitiza los atributos descriptivos utilizados en el prompt.

## Metodología: Índice de Fricción Operativa

El IFO permite priorizar grupos de infraestructura tecnológica.

La agrupación considera:

- Sede.
- Fabricante.
- Modelo.
- Sistema operativo.
- Versión del sistema operativo.

Se utilizan tres indicadores:

| Indicador | Descripción | Peso |
|---|---|---:|
| F | Frecuencia de tickets por cada 100 meses-activo | 40 % |
| H | Horas de resolución por activo | 35 % |
| R | Proporción de tickets recurrentes | 25 % |

La fórmula es:

```text
IFO = 100 × (0.40 × F_norm
           + 0.35 × H_norm
           + 0.25 × R)
```

Los indicadores F y H se normalizan mediante percentiles. La recurrencia se expresa como una proporción entre 0 y 1.

### Parámetros analíticos

- Período de observación predeterminado: 90 días.
- Ventana de recurrencia: 30 días.
- Muestra mínima configurable: 10 tickets.
- Umbral de criticidad predeterminado: IFO superior a 70.
- Los grupos sin tickets se conservan con indicadores en cero.
- Los tickets históricos pueden utilizarse para determinar recurrencia, pero no se suman a los indicadores del período observado.

La criticidad y la suficiencia de muestra son condiciones independientes. Un grupo puede ser crítico y, al mismo tiempo, tener una muestra insuficiente.

## Simulador de intervenciones

El optimizador utiliza el problema de la mochila múltiple con elección (MCKP).

Para cada activo elegible se consideran las siguientes alternativas:

| Intervención | Efectividad estimada |
|---|---:|
| Mantenimiento | 25 % |
| Reinstalación (reimage) | 55 % |
| Reemplazo | 85 % |

El modelo busca maximizar las horas de soporte recuperadas sin superar el presupuesto disponible.

La estimación económica utiliza un costo configurable por hora de soporte. El ROI se calcula después de seleccionar las intervenciones; no constituye el objetivo principal del optimizador.

Los porcentajes de efectividad y los costos son supuestos configurables para simulación, no resultados de intervenciones reales.

## Datos de demostración

El MVP utiliza datos sintéticos generados para representar un entorno empresarial de soporte TI.

Los archivos principales son:

```text
S3: s3://<bucket>/raw/
├── assets.csv
└── tickets.csv
```

El conjunto contiene 200 activos y 1.620 registros de tickets en el archivo de origen. Para el período de observación de 90 días utilizado en la demo, el dashboard presenta 1.600 tickets y 15.598 horas de soporte. No se utilizan datos personales ni registros reales de una organización.

## Validación funcional de la demo

Las siguientes comprobaciones se realizaron sobre la versión desplegada:

| Escenario | Resultado observado |
|---|---|
| Dashboard, 90 días | 1.600 tickets; 15.598 horas; IFO promedio 43,2; 1 grupo crítico |
| Dashboard, 30 días | 590 tickets; 5.679 horas; IFO promedio 43,2 |
| Simulador, presupuesto USD 1.000 | 7 intervenciones; costo USD 985; 357,0 horas recuperables estimadas |
| Simulador, presupuesto USD 5.000 | 18 intervenciones; costo USD 4.960; 1.079,4 horas recuperables estimadas |
| Plan de mantenimiento | Respaldo determinista funcional cuando el proveedor generativo no está disponible |
| Integridad de resultados | Se separan los hallazgos medidos de las hipótesis por verificar |

Las horas recuperables son estimaciones del modelo, no ahorros garantizados.

## Tecnologías

- Python 3.12
- Streamlit
- Pandas
- NumPy
- Plotly
- Pydantic
- Pydantic Settings
- Boto3
- Amazon EC2
- Amazon S3
- AWS IAM
- Amazon Bedrock (integración Converse; inferencia pendiente de habilitación de cuenta)
- Google Gemini (integración disponible; no habilitada automáticamente en la demo)
- Pytest
- Ruff
- Bandit

## Instalación local

### 1. Clonar el repositorio

```bash
git clone https://github.com/BrandonCabra/optidesk-ai.git
cd optidesk-ai
```

### 2. Crear un entorno virtual

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instalar dependencias

Para ejecutar la aplicación:

```bash
python -m pip install --upgrade pip
pip install -r requirements-prod.txt
```

Para ejecutar las herramientas de desarrollo y pruebas, instala también las dependencias de `requirements.txt`.

### 4. Configurar variables de entorno

```bash
cp .env.example .env
```

Edita `.env` según el origen de datos que quieras utilizar.

Para ejecución local:

```env
DATA_SOURCE=local
LOCAL_DATA_DIR=data/raw
AWS_REGION=us-east-1
BEDROCK_MODEL_ID=amazon.nova-lite-v1:0
AI_PROVIDER=bedrock
```

`AI_PROVIDER` admite `bedrock`, `gemini` y `deterministic`. Para Gemini,
configura `GEMINI_API_KEY` de forma segura y, opcionalmente,
`GEMINI_MODEL_ID`. Usa `AI_PROVIDER=deterministic` para evitar invocaciones
externas.

Para utilizar Amazon S3:

```env
DATA_SOURCE=s3
S3_BUCKET=nombre-de-tu-bucket
S3_PREFIX=raw/
AWS_REGION=us-east-1
BEDROCK_MODEL_ID=amazon.nova-lite-v1:0
```

El bucket debe contener:

```text
raw/
├── assets.csv
└── tickets.csv
```

El acceso a S3 requiere credenciales AWS válidas o un rol IAM con los permisos correspondientes.

### 5. Ejecutar la aplicación

```bash
streamlit run app.py
```

La aplicación estará disponible normalmente en:

```text
http://localhost:8501
```

## Pruebas y calidad

El proyecto incluye pruebas unitarias y de integración para sus componentes principales.

```bash
pytest tests/ -q
ruff check src/ tests/ app.py
ruff format --check src/ tests/ app.py
bandit -r src/
```

**Validación local del checkout actual:** 401 pruebas aprobadas (`pytest
tests/ -q`), Ruff sin errores, Bandit sin hallazgos y preflight del evaluador
aprobado sin llamadas a proveedores. Estos resultados no certifican la versión
desplegada.

## Evaluación reproducible de Gemini

El evaluador local recalcula los tres escenarios con los CSV originales y verifica
sus indicadores antes de permitir generación. El preflight es el modo
predeterminado y no realiza llamadas externas:

```bash
python -m scripts.evaluate_llm
```

Para habilitar explícitamente las tres llamadas de diagnóstico y la única
llamada de plan de mantenimiento para el escenario A, la configuración efectiva
debe tener `AI_PROVIDER=gemini` y las credenciales de Gemini ya configuradas en
el entorno o en `.env`:

```bash
AI_PROVIDER=gemini python -m scripts.evaluate_llm --execute-live
```

Para repetir únicamente los diagnósticos de B y C, sin diagnóstico de A ni plan
de mantenimiento, selecciona los escenarios explícitamente:

```bash
AI_PROVIDER=gemini python -m scripts.evaluate_llm \
  --execute-live --diagnosis-scenarios B,C
```

La selección admite solo A, B y C; rechaza identificadores desconocidos y
duplicados. Sin `--diagnosis-scenarios` se conserva el comportamiento
predeterminado de tres diagnósticos y el plan de mantenimiento de A.

El evaluador no imprime credenciales ni registra prompts completos. Guarda
resultados JSONL localmente en `evaluation-results/` con permisos restrictivos;
el directorio está excluido de Git. Incluye hashes de CSV y de los prompts
efectivamente construidos, métricas, parámetros del modelo y respuestas
saneadas. La puntuación humana queda pendiente en la matriz de siete criterios
(0–2 puntos por criterio, máximo 14); los fallos críticos se registran por
separado. El umbral mínimo de tickets indica únicamente si se cumple el
parámetro configurado: no demuestra representatividad estadística ni evidencia
técnica para establecer causas raíz.

## Seguridad y consideraciones

- El bucket S3 permanece privado y con bloqueo de acceso público.
- La aplicación accede a S3 mediante permisos IAM de mínimo privilegio.
- La instancia usa un rol IAM, no claves de acceso permanentes.
- No se deben subir archivos `.env`, credenciales ni claves privadas al repositorio.
- Los datos de demostración son sintéticos.
- La demo pública utiliza HTTP y no implementa autenticación. No debe utilizarse para procesar información empresarial sensible.
- La demo pública es una demostración, no una versión de producción segura ni una recomendación para procesar datos reales.
- Para un entorno productivo real se deben incorporar HTTPS, autenticación, autorización, controles de acceso y monitoreo.

## Limitaciones y trabajo pendiente

- Los datos de demostración son sintéticos.
- Las efectividades de las intervenciones son supuestos configurables.
- El IFO es un indicador de priorización, no una predicción de fallas.
- Las hipótesis generadas por IA requieren validación humana.
- La inferencia de Amazon Bedrock está pendiente de habilitación para la cuenta AWS utilizada en la demo; mientras tanto, opera el respaldo determinista.
- El simulador es una herramienta de apoyo a decisiones, no una orden automática de mantenimiento o reemplazo.

## Estado del proyecto

**MVP desplegado y validado funcionalmente en AWS.**

- Demo pública: [http://44.212.51.249:8501](http://44.212.51.249:8501)
- Repositorio: [https://github.com/BrandonCabra/optidesk-ai](https://github.com/BrandonCabra/optidesk-ai)
- Despliegue: Amazon EC2, Amazon S3 e IAM.
- IA generativa: integraciones de Amazon Bedrock y Google Gemini disponibles; la inferencia Bedrock continúa pendiente de revisión de cuenta y Gemini no se habilita automáticamente en la demo.

## Autor

**Brandon Cabra**

Proyecto desarrollado para el reto de Inteligencia de Datos del hackathon AWS.
