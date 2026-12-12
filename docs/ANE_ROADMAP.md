# ANE: objetivos y criterios de avance

El objetivo es mejorar la inferencia Apple Silicon de NTransformer respetando sus
prioridades: eficiencia de memoria, inferencia útil en hardware local, soporte del
modelo actual y resultados medidos. Una cifra de TOPS o una compilación exitosa
no sustituyen latencia de modelo, precisión ni comportamiento correcto del fallback.

## Estado verificado

- Backend Metal autónomo para Llama; ANE optativo para proyecciones gate/up de
  prefill residente. SiLU, down, atención, KV cache y decode siguen en Metal.
- Staging reutilizable, salida atómica, buffers liberados al destruir el modelo.
- Staging CPU compartido entre programas bajo el mutex: entrada/salida FP16 y
  resultado FP32. Liberación al destruir el último programa, alias y fallos tardíos
  comprobados con dimensiones/modos alternados; reducción de huella medida en M3.
- Escala de entrada 16 con protección de rango; 120 comparaciones multicapa
  pasan el criterio numérico en M3, Llama 3.2 1B Q8_0.
- Proyecciones divididas en dos reducciones alineadas y suma FP32 en el host:
  corrigen una regresión de redondeo descubierta con texto de 255 tokens.
  Cobertura adicional de texto UTF-8, variante ASCII y fronteras hasta 512 tokens;
  los límites numéricos se mantienen sin relajación.
- Benchmark de modelo con sincronización, calentamiento y carga separada.
- Política automática calibrada en M3 tras optimizar la transposición: colas de
  24–31 tokens y solicitudes de 28–31 con programa ya compilado. No compila para
  solicitudes cortas aisladas. Opciones explícitas de bloques completos/todos los
  tokens, con contadores de llamadas y tokens y 128 comparaciones adicionales.
- Compilación diferida hasta el primer prefill elegible, con un único intento
  por capa. Reutilización y fallback Q4_K_M comprobados sin recompilar por solicitud.
- Perfilado opcional por fases dentro de FFN. La transposición de salida por
  bloques y conversión vectorial reducen su coste CPU; mediciones guardadas
  con y sin perfilado. Se conservan las métricas de las 408 comparaciones multicapa.
- Perfil de la sincronización previa a ANE y diagnóstico optativo de huella física
  actual/máxima del proceso, incluyendo carga, primer prefill y destrucción.
- Tres ciclos de creación/liberación de programas idénticos conservan la ejecución
  del handle superviviente. Esto no valida la propiedad de archivos temporales.
- Transferencias IOSurface propagan errores de bloqueo/desbloqueo y validan
  dirección y capacidad; pruebas de fallos deterministas sin hooks de producción.
- Archivos temporales con propiedad compartida entre handles, escrituras comprobadas
  y bloqueo entre procesos. Se conserva el fallback cuando el mismo identificador
  está ocupado; no se promete ejecución ANE simultánea entre procesos idénticos.

Los resultados y comandos están en [APPLE_SILICON.md](APPLE_SILICON.md).

## Trabajo pendiente y evidencia necesaria

1. **Coste y selección de backend.** Atribuir la huella que queda tras destruir
   el modelo mediante cargas repetidas y distinguir cachés de crecimiento sostenido.
   La métrica del proceso no cubre necesariamente servicios/recursos externos del driver.
   Desglosar el trabajo Metal incluido en la espera previa a ANE antes de tratarla
   como sobrecarga eliminable. Ampliar la calibración automática a otros modelos,
   formatos y generaciones de Apple; los umbrales actuales solo tienen evidencia
   en M3/Q8_0. Medir contextos mayores y comprobar siempre la ejecución efectiva.
   Seguir reduciendo el coste de las proyecciones parciales: la conversión
   vectorial recupera 1,5–2,7% de latencia frente a la suma escalar en los tamaños
   medidos, pero conserva sus buffers adicionales. Mantener los casos de
   regresión y los umbrales de precisión en cada optimización.
2. **Amortización del dispatch.** Comparar tiles mayores y otras fusiones lineales
   contra la ruta actual. Exigir pruebas en ambos lados de cada frontera de tile,
   entradas cambiantes, alias y errores tardíos. No llevar SiLU de nuevo a ANE
   sin resolver la pérdida de precisión ya medida.
3. **Puente y vida útil.** Ampliar la auditoría a errores del runtime, limpieza tras
   terminación abrupta y concurrencia ANE entre procesos (hoy el conflicto vuelve
   a Metal). Evaluar acceso
   compartido o e5rt con idénticos pesos/entradas y sincronización explícita;
   conservar la ruta estable cuando una alternativa no aporte ventaja verificable.
4. **Cobertura de modelos y calidad.** Ampliar prompts naturales, contexto y
   evaluación de calidad; medir F16/F32 además de Q8_0. Para otros formatos,
   justificar el coste de descompresión/compilación y la memoria adicional.
   Mantener fallback comprobado para formatos o tamaños no admitidos.
5. **Integración y entrega.** Conservar builds Metal sin ANE, CUDA y HIP;
   tests físicos en M3 y documentación de límites. Mantener las ramas antiguas
   del Mac y los modelos fuera del repositorio. Registrar experimentos fallidos
   para evitar repetirlos; publicar código útil y datos pequeños reproducibles.

La revisión de [literatura](research/ANE_2026_UPDATE.md) orienta los experimentos;
los resultados de M4/M5 no prueban una mejora en el M3 local. El objetivo permanece
abierto mientras estas líneas relevantes no estén evaluadas o justificadamente
descartadas con evidencia.
