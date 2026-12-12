# Reglas de Seguridad y Arquitectura - OptiDesk AI
- NUNCA escribir credenciales AWS (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`) en el código fuente ni subir archivos `.env`.
- En desarrollo local usar perfiles AWS CLI o variables de entorno; en EC2 usar exclusivamente un IAM Role con permisos mínimos sobre S3 y Bedrock.
- Todos los datos deben ser 100 % sintéticos; prohibido incluir nombres, correos o seriales reales.
- Toda llamada a `bedrock-runtime` (`converse`) debe incluir manejo de excepciones con fallback determinístico en Python.

## Integridad analítica y financiera
- No presentar correlaciones estadísticas como causas raíz demostradas.
- Diferenciar claramente hallazgos, hipótesis y recomendaciones.
- Todos los indicadores, cálculos financieros y optimizaciones presupuestales deben calcularse en Python, nunca delegarse a un LLM.
- Amazon Bedrock debe interpretar resultados calculados y generar explicaciones. No debe inventar cifras ni modificar los resultados del motor analítico.
- Toda proyección debe mostrar sus supuestos, horizonte temporal y limitaciones.
- Las respuestas de IA deben reconocer explícitamente cuando los datos disponibles sean insuficientes.
