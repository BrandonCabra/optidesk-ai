# Reglas de Seguridad y Arquitectura - OptiDesk AI
- NUNCA escribir credenciales AWS (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`) en el código fuente ni subir archivos `.env`.
- En desarrollo local usar perfiles AWS CLI o variables de entorno; en EC2 usar exclusivamente un IAM Role con permisos mínimos sobre S3 y Bedrock.
- Todos los datos deben ser 100 % sintéticos; prohibido incluir nombres, correos o seriales reales.
- Toda llamada a `bedrock-runtime` (`converse`) debe incluir manejo de excepciones con fallback determinístico en Python.
