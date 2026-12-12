# ANE: actualización de literatura y decisiones de integración

Revisión: 2026-12-11. El checkout recuperado de ANE era de marzo de 2026.
Los resultados externos se indican como reportados; no se trasladan al M3 local.

| Fuente primaria | Avance relevante | Aplicación en NTransformer |
|---|---|---|
| [maderix/ANE](https://github.com/maderix/ANE) | Programas MIL, pesos dinámicos, I/O FP16, ejemplos de IOSurface compartida y W8A8 en M4. | Recuperar el puente con su licencia; reutilizar programas, usar I/O FP16 y validar conversiones. No asumir W8A8 en M3. |
| [Orion, marzo 2026](https://arxiv.org/abs/2603.06728) | Compilador de grafos, catálogo de restricciones, caching y actualización de pesos; resultados de entrenamiento e inferencia en M4 Max. | Evitar compilar por token. No incorporar hot-patching de pesos a inferencia estática sin necesidad ni validación. |
| [Apple Neural Engine: Architecture, Programming, and Performance, v2, octubre 2026](https://arxiv.org/abs/2606.22283v2) | Caracterización extensa, runtime/compiler/driver y distinción entre mediciones, ingeniería inversa y predicciones. Mediciones en M1 y M5. | Registrar SoC y versión del sistema; no extrapolar límites medidos en otra generación. |
| [ANEForge, revisión de octubre 2026](https://comp-physics.group/papers/bryngelson-SPE-26.pdf) | Grafos fusionados a través de Espresso/e5rt; buffers persistentes y estado entre llamadas. Reporta un coste fijo por llamada y ventajas al fusionar operaciones. | FFN SwiGLU fusionada; amortizar dispatch por tile. e5rt merece una evaluación separada como alternativa al puente Objective-C. |
| [Referencia e5rt de ANEForge](https://aneforge.readthedocs.io/en/stable/e5rt-dispatch-reference/) | ABI C que envuelve compilación y evaluación reutilizable sobre Espresso. | Alternativa documentada, todavía no implementada en este motor; no confundir una interfaz C comunitaria con una API pública de Apple. |
| [ane-infer](https://github.com/thebasedcapital/ane-infer) | FFN/QKV fusionadas y reparto ANE-prefill/Metal-decode; experimentos con evaluación directa y chaining. Su README reconoce limitaciones de prefill y cuantización. | Adoptar la separación de trabajo y la fusión, no cifras de throughput de otro modelo/SoC. No habilitar chaining solo porque su preparación tenga éxito. |
| [Field guide, mediciones M3 Max](https://github.com/skyfallsin/apple-neural-engine-field-guide/blob/main/ane-private-api.md) | Compara rutas de evaluación y documenta IOSurface, completions y restricciones observadas. La ruta directa resultó más lenta en sus pruebas. | Mantener evaluación síncrona del modelo como referencia; probar los layouts con entradas cambiantes y varios tiles. |

## Qué cambia respecto del prototipo

El prototipo local tenía benchmarks de GEMV y un puente, pero no una ruta ANE
integrada al modelo actual. La integración añade una FFN fusionada opcional durante
prefill, manejo explícito de errores y tests numéricos. Evita recompilar pesos
de streaming y mantiene decode en Metal. La ruta por defecto sigue siendo Metal.

La literatura no respalda tratar todos los nombres de API como mejoras universales:
`doEvaluateDirectWithModel:` tiene resultados distintos entre proyectos; preparar
chaining no prueba que se puedan ejecutar cadenas completas. Tampoco equivalen los
TOPS de un microbenchmark a tokens/s de un transformer con KV cache y sampling.

## Mejoras que requieren experimentos propios

1. Comparar e5rt con `_ANEInMemoryModel` en el mismo M3 y con la misma FFN: coste de
   compilación, latencia incluyendo conversiones, memoria y error numérico.
2. Fusionar QKV o más de un subbloque solo después de medir el beneficio de FFN.
3. Compartir IOSurfaces Metal/ANE con sincronización explícita, antes de eliminar
   copias. Una asignación compartida no garantiza orden entre productores/consumidores.
4. Medir formatos comprimidos y pesos dinámicos por SoC. No adoptar cuantización
   W8A8 basándose únicamente en resultados M4/M5.
5. Mantener atención causal y KV cache en la ruta comprobada hasta disponer de
   tests de máscara, actualización del estado y paridad multistep.

Ver [build, límites y validación local](../APPLE_SILICON.md).

## Precisión: decisión a partir de las pruebas

La [guía numérica de ANE](https://ane-guide.readthedocs.io/en/latest/part-1-machine/03-numerics.html)
distingue el redondeo de operandos/productos de la precisión del acumulador y
señala la sensibilidad de down-projection a cancelación. Esto motivó probar down
en Metal. En el fixture local redujo el error de logits de 4,14% a 2,55%, pero no
lo eliminó. Esa reducción no prueba por sí sola cuál es la causa interna en M3.
El backend queda optativo y aproximado; ver los criterios explícitos en el runbook.


Actualización local 2026-12-12: al aislar salidas intermedias en M3, gate/up ANE
presentaron mucho menos error que la ruta no lineal. Conservar también SiLU y el
producto en Metal redujo el L2 de logits del fixture a 0,176%. La implementación
actual usa proyecciones gate/up concatenadas en ANE. Ver la revisión del runbook;
los números anteriores describen la variante histórica, no la ruta vigente.
