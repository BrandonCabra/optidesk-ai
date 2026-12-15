# OptiDesk AI

**Inteligencia de datos para optimizar la capacidad operativa de soporte TI.**

OptiDesk AI es una aplicación que analiza datos de activos tecnológicos e incidentes de soporte para identificar grupos de infraestructura con alta fricción operativa y simular intervenciones que permitan recuperar horas de capacidad del equipo de TI dentro de un presupuesto definido.

El proyecto se desarrolla como solución para el reto de Inteligencia de Datos del hackathon AWS.

## Problema

Las organizaciones pueden acumular incidentes recurrentes asociados a determinados modelos de equipos, sistemas operativos o sedes. Sin un análisis consolidado, resulta difícil identificar dónde se concentra la carga de soporte y qué intervenciones podrían generar mayor beneficio operativo.

OptiDesk AI transforma los registros de activos e incidentes en información para apoyar decisiones de mantenimiento, reinstalación o reemplazo de equipos.

La solución complementa los sistemas ITSM existentes: no pretende reemplazarlos ni gestionar tickets.

## Funcionalidades

- **Dashboard ejecutivo:** indicadores globales y visualización de grupos de infraestructura.
- **Índice de Fricción Operativa (IFO):** priorización de grupos según frecuencia de incidentes, horas de resolución y recurrencia.
- **Análisis de calidad de datos:** identificación y reporte de registros inválidos durante la ingesta.
- **Diagnóstico asistido por IA:** interpretación de los indicadores y generación de hipótesis explicativas.
- **Plan de mantenimiento:** recomendaciones para revisar los grupos con mayor fricción.
- **Simulador presupuestal:** selección de intervenciones para maximizar las horas de soporte recuperadas dentro de un presupuesto.
- **Modo de contingencia:** generación de diagnósticos y recomendaciones mediante reglas deterministas cuando Amazon Bedrock no está disponible.

## Arquitectura

```text
                 ┌─────────────────────────┐
                 │     Usuario / Navegador │
                 └────────────┬────────────┘
                              │
                              ▼
                 ┌─────────────────────────┐
                 │   Streamlit + Plotly    │
                 │    Dashboard Web       │
                 └────────────┬────────────┘
                              │
                              ▼
                 ┌─────────────────────────┐
                 │      Pipeline Python   │
                 │                         │
                 │  Ingesta y validación  │
                 │  Analítica IFO          │
                 │  Optimización MCKP      │
                 └──────┬──────────┬───────┘
                        │          │
               ┌────────▼───┐  ┌───▼────────────────┐
               │ Amazon S3  │  │ Amazon Bedrock     │
               │ Datos CSV  │  │ Diagnóstico IA     │
               │ privados   │  │ y recomendaciones │
               └────────────┘  └────────────────────┘

                 Despliegue previsto:
                 Amazon EC2 + IAM Role
```

### Servicios AWS

| Servicio | Responsabilidad |
|---|---|
| Amazon EC2 | Hospedaje de la aplicación Streamlit. |
| Amazon S3 | Almacenamiento privado de los archivos CSV. |
| AWS IAM | Control de permisos mediante un rol asociado a EC2. |
| Amazon Bedrock | Integración para interpretación de indicadores mediante IA generativa. |

La aplicación utiliza credenciales temporales del rol IAM de EC2 para acceder a los recursos AWS. No se deben almacenar claves de acceso AWS dentro del repositorio.

**Estado de Bedrock:** la integración está implementada mediante la API Converse de Boto3. La disponibilidad de inferencia depende de los permisos y cuotas de la cuenta AWS. Cuando no es posible invocar el modelo, la aplicación utiliza su mecanismo determinista de contingencia y diferencia los hallazgos medidos de las hipótesis interpretativas.

## Metodología: Índice de Fricción Operativa

El IFO permite priorizar grupos de infraestructura tecnológica.

La agrupación considera:

- Sede.
- Fabricante.
- Modelo.
- Sistema operativo.
- Versión del sistema operativo.

Se utilizan tres indicadores normalizados:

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

## Datos

El MVP utiliza datos sintéticos generados para representar un entorno empresarial de soporte TI.

Los archivos principales son:

```text
data/
├── raw/
│   ├── assets.csv
│   └── tickets.csv
└── processed/
```

El conjunto de datos de demostración contempla 200 activos y registros de incidentes asociados, incluyendo casos de recurrencia y activos sin tickets.

No se utilizan datos personales ni registros reales de una organización.

## Tecnologías

- Python 3.12
- Streamlit
- Pandas
- NumPy
- Plotly
- Pydantic
- Pydantic Settings
- Boto3
- Amazon S3
- Amazon Bedrock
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

### 3. Instalar dependencias de producción

```bash
python -m pip install --upgrade pip
pip install -r requirements-prod.txt
```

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
```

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

El proyecto incluye pruebas unitarias y de integración para sus componentes principales:

```bash
pytest tests/ -q
```

Comprobación de estilo:

```bash
ruff check src/ tests/ app.py
```

Comprobación de seguridad estática:

```bash
bandit -r src/
```

Las herramientas de desarrollo deben estar instaladas para ejecutar todas las verificaciones.

## Seguridad y consideraciones

- El bucket S3 debe permanecer privado.
- Se recomienda habilitar el bloqueo de acceso público en S3.
- La aplicación debe acceder a S3 mediante permisos IAM de mínimo privilegio.
- No se deben subir archivos `.env`, credenciales ni claves privadas al repositorio.
- Los datos de demostración son sintéticos.
- La aplicación de demostración no debe utilizarse para procesar información empresarial sensible sin implementar controles adicionales de autenticación, autorización y transporte seguro.

## Limitaciones del MVP

- Los datos de demostración son sintéticos.
- Las efectividades de las intervenciones son supuestos configurables.
- El IFO es un indicador de priorización, no una predicción de fallas.
- Las hipótesis generadas por IA requieren validación humana.
- La disponibilidad de Amazon Bedrock depende de las cuotas y permisos de la cuenta AWS.
- El simulador es una herramienta de apoyo a decisiones, no una orden automática de mantenimiento o reemplazo.

## Estado del proyecto

MVP en desarrollo para demostración del hackathon AWS.

**Repositorio:** https://github.com/BrandonCabra/optidesk-ai

**Demo pública:** pendiente de despliegue.

## Autor

**Brandon Cabra**

Proyecto desarrollado para el reto de Inteligencia de Datos del hackathon AWS.
