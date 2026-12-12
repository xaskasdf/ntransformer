# Apple Silicon: Metal y ANE experimental

Integración del trabajo del Mac sobre el motor actual, revisada el 2026-12-11.
El backend Metal proviene del trabajo local `gpu-compute` (`2a6b4d1`) y de
`ntransformer` (`07916c5`). Se conserva el cargador GGUF actual, incluyendo shards,
el tokenizer y las rutas CUDA/HIP. No se requiere un checkout hermano.

## Compilar

Requiere Apple Silicon, Xcode Command Line Tools y CMake 3.24+.

```sh
cmake -S . -B build/apple -DUSE_METAL=ON -DUSE_ANE=ON \
  -DNTRANSFORMER_BUILD_NTRPU_SIM=OFF -DCMAKE_BUILD_TYPE=Debug
cmake --build build/apple -j4
ctest --test-dir build/apple --output-on-failure
NT_TEST_MODEL=/path/to/llama-3.2-1b-instruct-q8_0.gguf \
NT_TEST_Q4_MODEL=/path/to/llama-3.2-1b-instruct-q4_k_m.gguf \
  ctest --test-dir build/apple --output-on-failure
```

`USE_ANE=OFF` elimina la dependencia del puente privado. Los tests de modelo
requieren pesos externos; sin `NT_TEST_MODEL` devuelven SKIP (77). La prueba de
fallback usa `NT_TEST_Q4_MODEL` y también se omite si esa variable no está definida.
Usar Debug para mantener las assertions de los tests históricos.

## Inferencia

```sh
build/apple/ntransformer -m /path/to/model.gguf -p 'Hello' -n 32 -t 0
# Opt-in: primeras capas residentes con FFN fusionada en ANE, solo prefill.
NT_ANE_LAYERS=1 build/apple/ntransformer \
  -m /path/to/llama-3.2-1b-instruct-q8_0.gguf -p 'Hello' -n 32 -t 0
```

Con ANE habilitado, `NT_ANE_PARTIAL_TILES=auto` (también si no se define) selecciona
bloques completos y colas de al menos 24 tokens para ANE. Un prompt menor de 32
tokens no provoca compilación; con un programa ya compilado, los de 28–31 tokens
también usan ANE. El resto se calcula en Metal. `NT_ANE_PARTIAL_TILES=0` conserva
la política de bloques completos; `=1` fuerza todos los tokens de prefill a ANE.
Decode permanece en Metal. Estos umbrales se calibraron en M3 con Llama 1B Q8_0.

Metal soporta las operaciones Llama y pesos F32, F16, Q8_0, Q4_0, Q4_K,
Q5_K y Q6_K del backend recuperado. Prefill usa GEMM por lotes; las operaciones
se agrupan en command buffers hasta una frontera de sincronización. Las copias
CPU esperan al GPU antes de acceder a memoria compartida. ARC administra buffers
y pipelines; los handles retenidos de las colas se liberan explícitamente.

El streamer usa un único presupuesto de memoria física; no suma una reserva RAM
independiente a la de Metal. Conserva staging y lectura mmap del motor actual.
No se habilitó el registro zero-copy de mmap del prototipo: los tensores que cruzan
los límites de `maxBufferLength` requieren un tratamiento adicional. Tampoco se
ha portado su optimización de lectura `pread`. Los modelos mayores que RAM
requieren mediciones específicas; las pruebas 1B no validan rendimiento de 70B.

DS41/GLM5, peer-GPU, gpu-nvme-direct y entrenamiento CUDA no están disponibles en
Metal. Los formatos de kernels no soportados fallan explícitamente.

## Alcance ANE

`src/ane/ffn.mm` ejecuta gate y up en un programa MIL y concatena sus salidas.
Cuando `hidden` es múltiplo de 64, calcula dos sumas parciales por proyección
y las suma en FP32 en el host, evitando redondear la proyección completa a FP16.
Los múltiplos impares de 32 conservan una sola parte para mantener la alineación.
La inferencia calcula SiLU, el producto y down en Metal FP32. Los modos Gated y
Full quedan disponibles para experimentos, pero no son la ruta del modelo.
Compila una vez por capa residente, en el primer prefill elegible, y reutiliza el
handle. Cargar el modelo, hacer decode o atender únicamente prompts cortos no
compila programas ANE. Empaqueta FP16 en `[1,C,1,32]`, procesa
tiles de 32 tokens y devuelve FP32 en orden token-major. Gate/up del prefijo seleccionado
van a ANE y los de la cola restante a Metal; los destinos separados evitan una copia
adicional para unir ambas partes. Un último tile ANE incompleto se rellena con ceros.
Decode permanece
en Metal para no pagar un dispatch ANE por cada proyección/token.

La conversión de pesos acepta F32/F16/Q8_0. Otros tipos, dimensiones no alineadas,
pesos demasiado grandes o fallos de compilación conservan la ruta Metal. El límite
del programa es 128 MiB de pesos FP16 y 64 compilaciones por proceso. No hay
recompilación por token ni por recambio de buffers de streaming. Al fallar la
evaluación se descarta el resultado parcial y se desactiva ANE para esa capa.

El puente usa APIs privadas, no Core ML. Se resuelven en runtime y pueden cambiar
con macOS. Las comprobaciones numéricas son necesarias incluso si `evaluate`
devuelve éxito. No se afirma aceleración end-to-end ni compatibilidad con todos
los SoC a partir de los resultados de otro proyecto.

Puente derivado de [maderix/ANE](https://github.com/maderix/ANE), snapshot
`d91c9845c0784dec7753048954fc6d0e8411fe29` del checkout del Mac. Licencia MIT
preservada en `src/ane/vendor/LICENSE`. Adaptación local: I/O con validación de
tamaños y resultado booleano, comprobaciones de asignación, entradas acotadas,
eliminación de builders no usados y protección frente a overflow en blobs FP16.

## Validación

Hardware: Apple M3, 16 GiB, macOS 26.6, AppleClang 21. Tests ejecutados sobre una
copia separada del checkout previo del Mac.

Resultado inicial: **4/4 tests pasan** con ANE habilitado y el modelo Q8_0;
**3/3 pasan** con ANE deshabilitado y el modelo Q4_K_M. Ambos builds son Debug.
La prueba de modelo también comprueba que su destrucción libere los buffers Metal.

- Tensores y GEMM: pruebas existentes en Debug.
- `test_ane`: FFN contra referencia CPU, 35 tokens, tres entradas distintas,
  alias input/output y rechazo de valores no finitos sin alterar la salida.
  Error absoluto máximo observado: 0,00138002.
- `test_metal_inference`: logits de prefill por lotes frente a token a token,
  streaming forzado frente a residente, y primera FFN ANE frente a Metal.
  El caso ANE exige una evaluación efectiva del programa; un fallback silencioso
  no cuenta como validación de hardware.

Los smoke tests iniciales generaron texto con Llama 3.2 1B Q8_0, tanto con Metal
como con `NT_ANE_LAYERS=1`. Sus tiempos cortos incluyen calentamiento y no son
un benchmark comparativo.

### Medición inicial (2026-12-11; sustituida por la revisión siguiente)

En Llama 3.2 1B Q8_0, siete IDs fijos y contexto 64, Metal por lotes y streaming
forzado coinciden exactamente con la ejecución token a token. La primera FFN
híbrida ANE/Metal produce L2 relativo **0,0254559**, máximo absoluto **0,320749**,
coseno **0,999681** y el mismo top-1 (**220**). Es una aproximación FP16,
no paridad exacta ni una evaluación de calidad del modelo.

La variante con down también en ANE dio L2 **0,041364**; conservar down en Metal
reduce el error. El umbral inicial L2 de 0,02 falló. Para el backend experimental
se exige explícitamente L2 < 0,03, coseno > 0,999 y top-1 idéntico en este fixture;
esto no demuestra equivalencia para otros prompts ni justifica activarlo por
defecto. No se modificaron los criterios de Metal (L2 < 0,003). La causa completa
del error ANE no quedó aislada: no se atribuye solo a underflow o acumulación.

Se corrigió además la retención de objetos autoreleased en los límites C++/Metal:
tras cargas y destrucciones consecutivas, el presupuesto vuelve al nivel inicial.

### Revisión de precisión en M3 (2026-12-12)

Se capturó la entrada real de la primera FFN del fixture y se compararon las
proyecciones con SGEMM CPU (Accelerate), usando los mismos pesos Q8_0 descomprimidos.
Se compilaron variantes MIL con salidas intermedias para localizar el error.

| Comparación contra CPU FP32 | L2 relativo |
|---|---:|
| Gate Metal | 0,000000801 |
| Up Metal | 0,000000801 |
| Gate ANE | 0,001166 |
| Up ANE | 0,001559 |
| Sigmoid ANE | 0,001203 |
| SiLU ANE | 0,058821 |
| Producto gated ANE | 0,007825 |
| Producto con operandos/pesos redondeados a FP16 en CPU | 0,000476 |

El error crece en la ruta no lineal ANE y no se explica únicamente por el redondeo
FP16 de las entradas. Estas mediciones no distinguen si la causa interna es la
aproximación de activación, la fusión del compilador u otra decisión de hardware.
La formulación explícita exp/add/div no compiló en este M3 y no se incorporó.

La ruta final usa ANE solo para gate/up y Metal para SiLU/producto/down. En el mismo
fixture, L2 de logits baja de **0,0254559 a 0,00175886** (unas **14,5 veces menos**),
con máximo absoluto **0,0214791**, coseno **0,999999** y top-1 **220/220**.
Se endurece el test de modelo a **L2 < 0,005** (antes 0,03), conservando coseno
> 0,999 y top-1 idéntico. Se amplía a tres prompts y tests de las proyecciones con
1/31/32/33/65 tokens, entradas/salidas alias y comparación CPU. Sigue siendo FP16
aproximado y optativo; no se afirma paridad exacta ni mejora de velocidad.

Las pruebas ampliadas pasan en el M3. Los tres prompts adicionales presentan
L2 de logits de **0,000717420**, **0,000710888** y **0,000613814**, respectivamente;
todos conservan el mismo top-1. Las proyecciones aisladas en los cinco tamaños de
tile tienen L2 contra CPU entre **0,000246865 y 0,000256540**.
Tras tres pasos de decode con los mismos tokens, L2 es **0,000689255**, también
con top-1 idéntico. La suite final en el M3 pasa **4/4** tests (Debug, Q8_0).

### Buffers y benchmark reproducible (2026-12-12)

La salida `forward_projections` entrega gate/up en dos matrices contiguas,
directamente en el formato del workspace Metal. Se elimina el vector intermedio
de la FFN y su copia/reordenamiento. En `27d4325`, el runtime conservaba un staging FP32
reutilizable por programa ANE, protegido por el mismo mutex que la evaluación.
Su capacidad crece hasta el mayor prefill observado: aproximadamente
`tokens * 2 * intermediate * sizeof(float)` por capa habilitada, retenidos hasta
destruir el programa. Esto reduce asignaciones repetidas a cambio de retener memoria.

Se conserva el staging completo para permitir alias input/output y publicar la
salida solo después de validar todos los tiles. No se elimina la sincronización
Metal ni se comparte directamente un IOSurface con Metal. Los tests cubren ambos
formatos, tamaños crecientes/decrecientes y fallo en el tercer tile sin sobrescribir
la salida; una evaluación válida posterior reutiliza correctamente el buffer.
En el M3 pasan **4/4** tests Debug con ANE/Q8_0 y **3/3** con Metal/Q4_K_M.
Los errores de logits permanecen iguales a los de la revisión de precisión.

`benchmark_apple` se construye con `BUILD_TESTING=ON`, pero no se registra en
CTest. Mide el prefill completo y sincroniza GPU en cada muestra. Separa la carga
y compilación, descarta dos calentamientos, informa mínimo/mediana/p90 y comprueba
que todas las capas ANE solicitadas hayan ejecutado cada prefill. Usa IDs fijos;
no mide tokenización, decode, energía ni calidad de generación.

```bash
cmake -S . -B build/apple-release -DUSE_METAL=ON -DUSE_ANE=ON \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DNTRANSFORMER_BUILD_NTRPU_SIM=OFF
cmake --build build/apple-release --parallel 4
export NT_TEST_MODEL=/path/to/llama-3.2-1b-instruct-q8_0.gguf
NT_ANE_LAYERS=0 build/apple-release/src/metal/benchmark_apple 32 15
NT_ANE_LAYERS=1 build/apple-release/src/metal/benchmark_apple 32 15
```

Medianas de prefill completo en milisegundos, M3/16 GiB, Llama 3.2 1B Q8_0,
Release, 15 muestras después de dos calentamientos. Comparación consecutiva
del binario previo (`3c6b62c`) y el nuevo, sin builds/tests simultáneos:

| Tokens | Metal previo | ANE 1 capa previo | Metal nuevo | ANE 1 capa nuevo |
|---:|---:|---:|---:|---:|
| 7 | 48,039 | 50,714 | 48,051 | 50,804 |
| 32 | 197,488 | 197,668 | 197,638 | 198,084 |
| 64 | 399,183 | 398,985 | 399,178 | 398,808 |

Los cambios de mediana antes/después son menores al 0,3%: no demuestran una
mejora relevante de velocidad. Una capa ANE resulta aproximadamente un 5,7%
más lenta que Metal con siete tokens y queda cerca de Metal con 32/64 tokens.
La carga/compilación, fuera de las muestras, tomó 176–180 ms con Metal y
339–377 ms con una capa ANE en esta comparación. Los 17 prefills de cada caso
híbrido ejecutaron ANE efectivamente. Se mantiene deshabilitado por defecto.

### Escala de proyecciones y validación multicapa (2026-12-12)

Al ampliar los prompts sintéticos hasta 128 tokens, la versión sin escala
(`27d4325`) excedió el umbral L2 de 0,005 incluso con una sola capa ANE.
La corrección multiplica la entrada de gate/up por **16** y divide su salida por
la misma potencia de dos. Se aplica exclusivamente a las proyecciones lineales;
no cambia los programas Full/Gated ni los pesos. La mejora es compatible con
pérdidas de rango en intermedios ANE, pero no identifica por sí sola el mecanismo
interno del hardware. Una escala de 128 también pasó la primera prueba de una
capa, pero dio mayor error en los casos largos observados; se eligió 16.

Si la entrada escalada no cabe en FP16, se usa escala nativa. Si la proyección
escalada produce valores no finitos, se reintenta ese tile una sola vez sin escala.
Si falla también, se conserva la salida del llamador y la FFN vuelve a Metal.
El test diagonal comprueba este reintento; ciertas entradas grandes también fallan
a escala nativa en el M3, y se verifica que ese fallo no publique resultados parciales.

Cada modelo se reutiliza para seis prompts de 7/31/32/33/65/128 IDs y tres pasos de
decode con los mismos tokens. Cada prefill debe ejecutar exactamente el número de
capas ANE solicitado; decode no debe ejecutar ANE. Se comparan los logits de cada
paso contra Metal, conservando **L2 < 0,005**, coseno > 0,999 y top-1 idéntico.

| Capas ANE | Peor L2 sin escala | Peor L2 con escala 16 | Casos aprobados actuales |
|---:|---:|---:|---:|
| 1 | 0,00827007 | 0,00275494 | 24/24 |
| 2 | 0,00830733 | 0,00226991 | 24/24 |
| 4 | 0,00838735 | 0,00235984 | 24/24 |
| 8 | 0,00803048 | 0,00259818 | 24/24 |
| 16 | 0,00833442 | 0,00277567 | 24/24 |

Las suites Debug y Release pasan **9/9** tests cada una en M3 con Llama 3.2 1B Q8_0;
Metal sin ANE pasa **3/3** con Q4_K_M. Las pruebas multicapa
se ejecutan en procesos separados y usan un bloqueo CTest para evitar cargar varios
modelos en paralelo. Requieren un modelo compatible con al menos 16 capas para
ejecutar la matriz completa. Se conservan también las pruebas previas con prompts
tokenizados y streaming. Esto amplía la evidencia numérica; no constituye una
evaluación de perplexity ni prueba equivalencia general para otros modelos.

[Resultados por caso, antes y después](benchmarks/apple-m3-2026-12-12/projection-scaling.json).

Rendimiento Release con las 16 capas ANE, 15 muestras tras dos calentamientos:

| Tokens | Metal (ms) | ANE sin escala (ms) | ANE escala 16 (ms) |
|---:|---:|---:|---:|
| 7 | 48,058 | 93,621 | 96,363 |
| 32 | 197,674 | 190,299 | 190,263 |
| 128 | 806,647 | 756,025 | 754,307 |

Son medianas del prefill completo. La variante corregida reduce la latencia
respecto de Metal un 3,7% con 32 tokens y un 6,5% con 128 en esta medición, pero
duplica el coste con siete tokens. El p90 a 128 tokens fue 787,013 ms con ANE frente
a 807,602 ms con Metal. La carga/compilación con 16 capas tomó 2,8–2,9 segundos,
frente a unos 0,2 segundos con Metal. Estos datos motivan investigar una selección
de backend según longitud, no activar ANE indiscriminadamente. Los objetivos
pendientes están en [ANE_ROADMAP.md](ANE_ROADMAP.md).

```bash
NT_TEST_MODEL=/path/to/llama-3.2-1b-instruct-q8_0.gguf \
  ctest --test-dir build/apple -R test_ane_layers --output-on-failure
# Caso aislado, reutilizando el modelo en todos los prompts:
NT_TEST_MODEL=/path/to/llama-3.2-1b-instruct-q8_0.gguf \
  build/apple/src/metal/test_metal_inference --ane-layers 16
```

### Selección por bloques completos (2026-12-12)

La ruta anterior procesaba todos los tokens en ANE, rellenando el último tile.
En M3, pasar de 32 a 33 tokens obligaba a evaluar otro tile casi vacío por capa.
La política introducida en `4d0dfd1` envía `floor(tokens / 32) * 32` tokens a ANE y
calcula gate/up de la cola en Metal. SiLU/down siguen siendo una operación por
lotes para toda la secuencia. No hay reordenamiento CPU adicional: el runtime
acepta destinos gate/up separados, valida que no se solapen y conserva la
publicación atómica de ambos resultados.

Medianas de prefill completo, Release, 16 capas habilitadas, dos calentamientos
y nueve muestras por caso:

| Tokens | Metal (ms) | Política nueva (ms) | Tokens por capa enviados a ANE |
|---:|---:|---:|---:|
| 7 | 48,120 | 47,947 | 0 |
| 24 | 149,748 | 149,722 | 0 |
| 31 | 191,891 | 191,647 | 0 |
| 32 | 197,708 | 189,721 | 32 |
| 33 | 203,710 | 202,791 | 32 |
| 48 | 294,225 | 291,971 | 32 |
| 63 | 393,621 | 391,563 | 32 |
| 65 | 406,216 | 392,056 | 64 |
| 128 | 803,372 | 759,636 | 128 |

En la medición anterior, 33/65 tokens con tiles incompletos tardaban
247,776/455,319 ms. La política nueva evita esa penalización. Es conservadora:
con 31/63 tokens, la ruta anterior era más rápida (187,376/374,969 ms), por lo
que todavía hay margen para una política calibrada que admita tiles casi llenos.
`NT_ANE_PARTIAL_TILES=1` permite conservar esa ruta para comparaciones. No se
presenta este umbral como óptimo para todos los modelos o generaciones de Apple.

Los contadores comprueban llamadas **y tokens** efectivos en ANE, excluyendo
padding. Se añaden 48 comparaciones para la política con 1/16 capas: los casos
cortos deben coincidir exactamente con Metal, los demás mantienen L2 < 0,005,
coseno > 0,999 y top-1 idéntico. El peor L2 observado es 0,00277567. Las 120
comparaciones anteriores fuerzan `NT_ANE_PARTIAL_TILES=1` para seguir cubriendo
la ruta ANE completa. Debug y Release pasan **11/11** tests cada uno; Metal sin
ANE pasa **3/3** con Q4_K_M.

En `4d0dfd1`, la compilación se hacía al cargar las capas, incluso si el primer prompt
era corto: con 16 capas tomó aproximadamente 2,8–2,9 segundos frente a 0,2 segundos
con Metal. Las medianas anteriores excluyen ese coste. Compilación diferida,
calibración y perfilado por fase quedaron como siguientes pasos.

[Datos de rendimiento y precisión](benchmarks/apple-m3-2026-12-12/prefill-policy.json).

```bash
# Comparación explícita: ANE solo para bloques completos.
NT_TEST_MODEL=/path/to/llama-3.2-1b-instruct-q8_0.gguf NT_ANE_LAYERS=16 \
  NT_ANE_PARTIAL_TILES=0 build/apple-release/src/metal/benchmark_apple 33 9
# Comparación explícita con el tile incompleto en ANE.
NT_TEST_MODEL=/path/to/llama-3.2-1b-instruct-q8_0.gguf NT_ANE_LAYERS=16 \
  NT_ANE_PARTIAL_TILES=1 build/apple-release/src/metal/benchmark_apple 33 9
# Validar selección, cola Metal y continuación por KV cache.
NT_TEST_MODEL=/path/to/llama-3.2-1b-instruct-q8_0.gguf \
  build/apple/src/metal/test_metal_inference --ane-policy 16
```

### Compilación diferida y coste de la primera llamada (2026-12-12)

La carga ahora guarda la intención de usar ANE, pero no compila. El primer prefill
elegible sincroniza Metal y compila con los pesos residentes de la capa. Se hace
un único intento: si el formato o tamaño no se admite, o la compilación falla,
las siguientes solicitudes continúan en Metal sin repetirlo. El streaming cancela
tanto el programa como la compilación pendiente al cambiar los pesos.

El benchmark separa `load_ms`, `first_prefill_ms`, `second_prefill_ms` y las muestras
posteriores. `cold_total_ms` suma carga y primera llamada; excluye inicialización
del dispositivo y tokenización. La primera llamada incluye compilación diferida
y preparación inicial de pipelines Metal. Cada caso usa un proceso nuevo, pero
no se vacían las cachés del sistema ni del driver.

M3, Llama 3.2 1B Q8_0, Release, 16 capas configuradas y política por bloques:

| Tokens | Carga (ms) | Primer prefill (ms) | Mediana posterior (ms) | Intentos de compilación |
|---:|---:|---:|---:|---:|
| 7 | 170,268 | 68,397 | 47,883 | 0 |
| 32 | 165,878 | 3101,542 | 188,818 | 16 |
| 128 | 166,599 | 3567,987 | 749,162 | 16 |

En el caso corto ya no se paga la carga de 2,8–2,9 segundos de la revisión anterior.
Con prompts largos, el coste se traslada al primer prefill, no desaparece. La
ganancia de las llamadas posteriores requiere reutilizar el modelo; estos tiempos
no justifican prometer menor latencia para una única solicitud larga en un proceso
nuevo. [Datos completos, incluyendo Metal](benchmarks/apple-m3-2026-12-12/lazy-compilation.json).

Los tests comprueban cero intentos durante la carga y, con la política predeterminada,
durante prompts cortos y decode;
un único intento por capa al llegar el primer prefill elegible; reutilización sin
recompilar; y ausencia de compilación durante streaming aun con ANE solicitado.
El nuevo `test_ane_fallback` utiliza Q4_K_M: sus 24 comparaciones son exactamente
iguales a Metal y no vuelve a intentar compilar después del primer rechazo.
Con ambos modelos definidos, Debug y Release pasan **12/12** tests cada uno;
Metal sin ANE conserva **3/3**.

```bash
NT_TEST_Q4_MODEL=/path/to/llama-3.2-1b-instruct-q4_k_m.gguf \
  build/apple/src/metal/test_metal_inference --ane-fallback 16
```

### Perfilado y transposición de salida por bloques (2026-12-12)

`benchmark_apple ... --profile` habilita contadores de tiempo de pared dentro de
`FusedFFN`: preparación de pesos, llamada al puente de compilación, preparación de
entrada, escritura de IOSurface, evaluación, lectura y salida CPU. Está desactivado
por defecto. Los totales incluyen dos calentamientos y las muestras medidas;
`compilation_ms` **incluye** `weights_ms` y `bridge_compile_ms`, no se suman entre sí.
El puente de compilación incluye archivos temporales, compilación, carga e I/O;
no mide exclusivamente el compilador ANE. En esta revisión inicial no se medía
la espera previa de Metal; se añade en la revisión de memoria/sincronización más
abajo. La atención, SiLU/down y espera del mutex no tienen temporizadores propios.

El perfil mostró que reorganizar la salida era costoso. La conversión ahora hace
la transposición en bloques de **32 canales × 4 tokens**, en lugar de recorrer
todas las filas de tokens por canal. Además, sustituye la división por la escala
por multiplicación con su recíproco exacto: las únicas escalas son 1 y 16. Se
mantienen la validación de valores finitos y la publicación atómica de la salida.

M3, Q8_0, 16 capas, Release; media de la fase de salida por prefill, incluyendo
validación, transposición, staging y copia al destino, sobre 11 llamadas:

| Tokens | Salida anterior (ms) | Salida por bloques (ms) |
|---:|---:|---:|
| 32 | 30,669 | 5,060 |
| 128 | 124,006 | 21,431 |

La medición posterior **sin perfilado** dio estas medianas de prefill completo,
con nueve muestras tras dos calentamientos:

| Tokens | Metal (ms) | ANE 16 capas (ms) | Reducción de latencia |
|---:|---:|---:|---:|
| 32 | 197,663 | 170,815 | 13,6% |
| 128 | 803,573 | 646,610 | 19,5% |

La primera compilación sigue siendo costosa: el perfil posterior atribuyó unos
0,44 s a preparar pesos y 2,10–2,13 s al puente, dentro de 2,55–2,57 s totales.
La evaluación ANE es ahora la mayor parte del tiempo dentro de la ruta perfilada.
Estas cifras describen el mismo M3 y modelo; no implican una mejora universal.

Debug y Release pasan **12/12** tests, incluyendo los cálculos de referencia con
perfilado activado y la comprobación de detener/reiniciar los contadores. Metal
sin ANE pasa **3/3**. Las métricas impresas de las 168 comparaciones multicapa y
de política coinciden con las guardadas antes del cambio; se conservan los umbrales.

También se midieron tiles casi llenos **antes** de esta optimización. Con 28/29/30
tokens aislados no hubo una mejora estable al forzar ANE; con 31 sí. En cambio,
con 60/61/62/63 tokens, llevar la cola casi llena a ANE fue más rápido que dejarla
en Metal. El nuevo coste de transposición cambia ese cruce: hay que repetir la
calibración antes de fijar una regla. En `cb6200c` la política predeterminada seguía
usando bloques completos; la recalibración posterior se describe a continuación.

[Perfiles completos, comparación sin perfilado y barrido previo](benchmarks/apple-m3-2026-12-12/output-transpose-profile.json).

```bash
NT_TEST_MODEL=/path/to/llama-3.2-1b-instruct-q8_0.gguf NT_ANE_LAYERS=16 \
  build/apple-release/src/metal/benchmark_apple 128 9 --profile
```

### Política automática calibrada en M3 (2026-12-12)

El nuevo barrido, posterior a la transposición por bloques, compara las políticas
explícitas `0` y `1` con 16/20/24/28/31/48/52/56/60/63 tokens. Forzar ANE aún
penaliza 16/20 tokens y el beneficio con 24 es pequeño. Con 28/31 mejora claramente;
para colas después de un bloque completo, se adopta el umbral conservador de 24.

La política automática predeterminada conserva los bloques completos, añade colas
de 24–31 tokens y reutiliza programas ya compilados para solicitudes de 28–31.
Nunca compila por una solicitud menor de 32 tokens. Los umbrales se aplican por
capa; un fallo conserva el fallback Metal. `NT_ANE_LAYERS` sigue siendo optativo.
`NT_ANE_PARTIAL_TILES=0` permite volver a bloques completos y `=1` fuerza todos
los tokens de prefill; un valor desconocido se interpreta como `0`.

Medianas Release, nueve muestras tras dos calentamientos, con un prefill previo
de 32 tokens en **ambas** políticas para comparar programas ya preparados:

| Capas ANE | Tokens | Bloques completos (ms) | Automática (ms) |
|---:|---:|---:|---:|
| 1 | 28 | 173,692 | 172,603 |
| 1 | 56 | 343,269 | 342,099 |
| 1 | 63 | 391,615 | 389,322 |
| 16 | 28 | 173,703 | 160,573 |
| 16 | 56 | 313,705 | 298,708 |
| 16 | 63 | 361,904 | 324,532 |

Con 16 capas son reducciones de 7,6%, 4,8% y 10,3% respecto de bloques completos.
Con una capa, las diferencias menores al 1% no demuestran una mejora relevante.
La preparación previa costó aproximadamente 2,9–3,0 s con 16 capas: no se oculta
ni se recomienda provocarla para una única solicitud corta. El control de 28
tokens sin preparación registró cero compilaciones y cero evaluaciones ANE.

`--prime-ane` agrega explícitamente ese prefill previo de 32 tokens. El benchmark
informa `prime_ms`, `primed` y `auto_policy`; `cold_total_ms` incluye carga,
preparación y primer prefill objetivo. Los contadores de ejecución del benchmark
excluyen la preparación, pero el perfil opcional incluye sus tiempos y tiles.

```bash
NT_TEST_MODEL=/path/to/llama-3.2-1b-instruct-q8_0.gguf NT_ANE_LAYERS=16 \
  NT_ANE_PARTIAL_TILES=auto build/apple-release/src/metal/benchmark_apple 28 9 --prime-ane
NT_TEST_MODEL=/path/to/llama-3.2-1b-instruct-q8_0.gguf \
  build/apple/src/metal/test_metal_inference --ane-auto 16
```

Debug y Release pasan **14/14** tests; Metal sin ANE, **3/3**. Se añaden 128
comparaciones con 1/16 capas, alternando solicitudes cortas antes y después de
compilar y cubriendo las fronteras 23/24 y 27/28. Los contadores verifican tokens
efectivamente enviados a ANE y ausencia de recompilación/decode ANE. Se conservan
L2 < 0,005, coseno > 0,999 y top-1 idéntico; peor L2: **0,00277567**. Los bypasses
coinciden exactamente con Metal. También pasan tres ciclos de programas idénticos:
destruir un handle permite seguir evaluando el otro. La propiedad y limpieza de
archivos temporales del puente siguen pendientes de auditoría.

[Barrido, benchmarks y comparaciones numéricas](benchmarks/apple-m3-2026-12-12/automatic-policy.json).
Estos datos corresponden a M3 y Llama 3.2 1B Q8_0; no prueban umbrales óptimos
universales ni equivalencia de calidad para otros modelos.

### Errores de transferencia del puente (2026-12-12)

El puente comprueba ahora los resultados de bloqueo y desbloqueo de IOSurface,
la dirección base y los límites de la asignación real. Antes ignoraba ambos
códigos de retorno y podía informar éxito tras un error. Cada bloqueo exitoso
se empareja con un desbloqueo, incluso si no hay dirección base. No se accede
a memoria después de un bloqueo fallido. Esto respeta el contrato de acceso CPU
de [IOSurfaceLock](https://developer.apple.com/documentation/iosurface/iosurfacelock(_:_:_:)).

Una lectura puede haber copiado bytes antes de que falle el desbloqueo: el API
C devuelve `false` y no promete conservar el destino. `FusedFFN` lee en su staging,
descarta el resultado ante ese error y permite volver a Metal sin publicar una
salida parcial. También se rechazan wrappers IOSurface nulos al crear la solicitud,
y no se evalúan handles sin solicitud.

`test_ane_bridge` usa IOSurfaces reales y una copia aislada del puente con llamadas
de bloqueo/dirección/desbloqueo interceptadas solo en el test. Comprueba fallos de
cada fase, ausencia de copias cuando corresponde, opciones de lectura, balance
de bloqueos, límites y recuperación con la misma superficie. No añade controles
de inyección al runtime de producción ni requiere un modelo o el compilador ANE.
La suite numérica con ANE real sigue validando la integración normal. Esta prueba
no simula fallos del compilador privado ni valida aún la propiedad de su directorio
temporal; esa parte de la auditoría permanece abierta.

En el M3, las suites Debug y Release pasan **15/15** tests cada una con ambos
modelos Q8_0/Q4_K_M definidos, sin omisiones. El test de errores del puente no
depende de assertions y también comprueba sus condiciones en Release.

### Propiedad de archivos temporales (2026-12-12)

Se probó eliminar la preparación manual y pasar solo MIL/pesos en el descriptor:
el compilador del M3 falló con `InvalidMILProgram`. Los archivos siguen siendo
necesarios. Además, el runtime puede eliminar el directorio después de consumirlo;
recompilar un programa idéntico requiere poder recrearlo.

`ane_temporary_files.h` centraliza esa preparación. Los handles idénticos del
mismo proceso comparten una referencia al directorio y a su bloqueo. Liberar uno
no ejecuta la limpieza del otro. Al liberar el último, el puente solo elimina un
directorio que creó y cuyo dispositivo/inode todavía coincide. Un directorio
preexistente sin referencia activa se rechaza antes de preparar entradas o llamar
al compilador, pues este también puede eliminarlo. Si el runtime consumió el directorio, se recrea bajo el
mismo bloqueo y se registra la nueva propiedad.

Los identificadores se limitan a hexadecimales/guiones bajos, hasta 200 caracteres;
los pesos usan nombres únicos sin subdirectorios. Se comprueban creación, escritura
y cierre; un archivo parcial recién creado se retira si falla la escritura. Los
archivos existentes deben coincidir byte por byte y no se sobrescriben. Se rechazan
enlaces simbólicos y objetos que no sean del tipo/propietario esperado.

Un `flock` exclusivo no bloqueante permanece durante la vida de los handles.
Otra instancia que use este puente y el mismo identificador recibe fallo de
compilación y usa Metal; no espera ni modifica sus entradas. Por la política de
un intento por capa, esa instancia no reintenta ANE hasta recargar el modelo.
Es una decisión conservadora: aún no se ha demostrado que el compilador privado
admita acceso simultáneo a esos archivos entre procesos. Los modelos con distinto
identificador no comparten el bloqueo. No coordina prototipos externos que ignoren
el protocolo ni constituye aislamiento frente a modificaciones hostiles del sistema.

Los archivos `.ntransformer-ane-<identificador>.lock` quedan vacíos en el directorio
temporal: borrarlos al cerrar permitiría bloquear inodes distintos para un mismo
nombre. El cierre del descriptor libera el bloqueo, incluso al terminar el proceso.
Los restos de una terminación abrupta no se borran automáticamente: un directorio
preexistente conserva el fallback aunque sus entradas coincidan. Su recuperación
segura sigue pendiente.

La prueba del puente cubre referencias compartidas, reconstrucción tras consumo,
dos procesos en conflicto y adquisición posterior, entradas diferentes, enlaces,
directorio reemplazado y un fallo simulado de disco lleno tras escribir el primer
bloque de 64 KiB. La prueba ANE real conserva los tres ciclos de programas idénticos
con evaluación del handle superviviente. Los casos de archivos se ejecutan dentro
de un directorio UUID propio del test y no manipulan cachés ajenas.

Validación final en M3: **15/15 Debug y 15/15 Release**, con Q8_0/Q4_K_M y sin
omitir tests. Los criterios numéricos de inferencia se mantienen sin cambios.

### Sincronización previa y huella de memoria (2026-12-12)

El perfil añade `metal_wait_ms` y `metal_waits` alrededor de la sincronización
que precede a cada intento ANE. Incluye envío/finalización de las colas y el
trabajo GPU pendiente (atención, normalizaciones o SiLU/down anteriores), no solo
sobrecarga de la API. No incluye espera para adquirir el mutex, compilación ANE
ni la sincronización final del benchmark. Un valor cero en la referencia Metal
significa que no hubo fronteras ANE, no que Metal ejecutara sin esperas.
El perfil permanece optativo y no consulta el reloj cuando está desactivado.

`benchmark_apple ... --memory` consulta `TASK_VM_INFO` tras inicializar el dispositivo,
cargar, preparar opcionalmente ANE, hacer el primer prefill, terminar las muestras
y destruir el modelo. Informa `phys_footprint`, `ledger_phys_footprint_peak` y
`resident_size`, en bytes, mediante la
[estructura Mach documentada por Apple](https://developer.apple.com/documentation/kernel/task_vm_info_data_t).
Las consultas quedan fuera de los intervalos cronometrados; no hay hilo de sondeo.
El máximo proviene del kernel e incluye picos entre consultas; no se reinicia por
fase. Si no está disponible la revisión necesaria del API, el diagnóstico falla
explícitamente. La opción también funciona en el build Metal sin ANE.

La huella física del proceso y RSS son métricas distintas; no se suman entre sí
ni al presupuesto del allocator Metal. Estas cifras tampoco garantizan cubrir
la memoria de servicios externos o todos los recursos del driver ANE. La muestra
tras destruir el modelo conserva el dispositivo, caches y buffers del benchmark;
no equivale a medir el proceso después de salir.

```bash
NT_TEST_MODEL=/path/to/llama-3.2-1b-instruct-q8_0.gguf NT_ANE_LAYERS=16 \
  build/apple-release/src/metal/benchmark_apple 128 9 --profile --memory
```

M3, Llama 3.2 1B Q8_0, Release, procesos separados y sin trabajos simultáneos.
Las fases son medias sobre once llamadas (dos calentamientos y nueve muestras);
la latencia es la mediana de las nueve muestras. No son una descomposición exacta
de esa mediana y no incluyen las mismas llamadas que ella.

| Tokens | Capas ANE | Mediana (ms) | Espera previa media (ms) | Evaluación ANE media (ms) | Huella estable (MiB) | Pico del proceso (MiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 28 | 16 | 173,709 | 0 | 0 | 1314,6 | 1314,9 |
| 32 | 0 | 197,639 | 0 | 0 | 1315,1 | 1315,3 |
| 32 | 16 | 170,717 | 107,225 | 57,764 | 1544,5 | 1603,5 |
| 128 | 0 | 803,097 | 0 | 0 | 1326,3 | 1326,4 |
| 128 | 16 | 651,200 | 403,565 | 210,508 | 1651,9 | 1704,2 |
| 512 | 0 | 3509,512 | 0 | 0 | 1371,3 | 1379,4 |
| 512 | 16 | 2941,805 | 1898,509 | 844,303 | 2049,3 | 2110,6 |

El caso corto sin preparación no compiló ni ejecutó ANE. El control de 28 tokens
con preparación sí ejecutó sus 16 capas y registró 96 sincronizaciones incluyendo
la preparación. Los controles a 128 tokens **sin ambos diagnósticos** dieron
802,835 ms con Metal y 646,650 ms con 16 capas ANE; las diferencias entre corridas
no aíslan por sí solas el coste del perfilador.

El staging FP32 de `5ce75dd` retiene `tokens * 2 * intermediate * sizeof(float)` por
programa. Para estas 16 capas, con `intermediate=8192`, suma 128 MiB a 128 tokens
y 512 MiB a 512. Esto motiva evaluar un staging compartido, conservando alias y
publicación atómica. No atribuye toda la huella medida a esos buffers.
Después de destruir el modelo quedaron aproximadamente 407–823 MiB de huella en
las corridas principales: hace falta repetir cargas y estudiar cachés/asignaciones
para distinguir retención acotada de una fuga.

Debug y Release pasan **15/15** tests; Metal sin ANE pasa **3/3** y ejecuta el nuevo
diagnóstico de memoria. El test del perfil verifica activación, congelación y reset
de los contadores de espera. Los benchmarks verifican el número esperado de
sincronizaciones y evaluación efectiva. Las mediciones a 512 tokens comprueban
salidas finitas, pero no amplían por sí solas la matriz numérica validada hasta
128 tokens ni prueban calidad de generación en contextos más largos.

[Datos por fase, controles y smoke Metal sin ANE](benchmarks/apple-m3-2026-12-12/synchronization-memory.json).

### Staging compartido entre programas (2026-12-12)

El runtime ahora comparte tres buffers CPU entre los programas de `FusedFFN`: entrada
FP16, salida FP16 y resultado completo FP32. El mutex existente serializa toda la
evaluación y la publicación, por lo que no hay dos llamadas usando el staging a
la vez. Cada programa conserva sus IOSurfaces, solicitud y pesos propios.

El resultado todavía se publica solo tras validar todos los tiles; se mantienen
alias input/output y destinos gate/up separados. Ningún puntero al staging se
entrega al llamador. La capacidad crece hasta el mayor trabajo observado y se
reutiliza al alternar dimensiones y modos. Se libera al destruir el último programa,
incluido el caso de una compilación fallida sin otros programas activos. Si queda
un programa pequeño tras liberar uno grande, la capacidad máxima se conserva
hasta el final de esa vida compartida; se evita reasignar en cada cambio de capa.

`FusedFFN::scratch_usage()` informa capacidades CPU asignadas y programas vivos.
`benchmark_apple --memory` las registra como filas `SCRATCH` junto a las medidas
del kernel. No incluyen IOSurfaces ni memoria del compilador/driver. Las capacidades
quedan en cero después de destruir el modelo, aunque el proceso pueda conservar
memoria en otros allocators o cachés.

Comparación con `5ce75dd`, mismo M3/Q8_0, Release, 16 capas, `--profile --memory`,
nueve muestras tras dos calentamientos. La huella estable es la del proceso;
la capacidad compartida es la suma medida de los tres buffers CPU:

| Tokens | Huella anterior (MiB) | Huella compartida (MiB) | Reducción observada (MiB) | Capacidad compartida (MiB) |
|---:|---:|---:|---:|---:|
| 32 | 1544,5 | 1497,3 | 47,2 | 3,125 |
| 128 | 1651,9 | 1514,6 | 137,3 | 9,125 |
| 512 | 2049,3 | 1583,6 | 465,7 | 33,125 |

La reducción lógica esperada para 16 copias frente a una es 46,875/136,875/496,875
MiB, respectivamente. La huella total no tiene por qué bajar exactamente esa
cantidad: incluye otras asignaciones y su contabilización por el sistema.
Los controles sin diagnósticos a 128 tokens dieron 646,650 ms antes y 651,063 ms
después con ANE; Metal dio 802,835 y 802,719 ms. El cambio inferior al 1% no
demuestra una mejora de velocidad; el resultado comprobado es el ahorro de memoria.

El test ANE alterna programas Full, Gated y Projections con distintas dimensiones,
entradas cambiantes, tamaños crecientes/decrecientes, alias y un fallo en el tercer
tile. Comprueba que un programa no sobrescriba resultados publicados por otro,
que no se multiplique la capacidad por programa y que la última destrucción
libere todo el staging. Luego crea y ejecuta un programa nuevo para validar otra
vida completa. Las pruebas del modelo conservan sus criterios numéricos.

Las mediciones de 512 tokens siguen siendo de memoria/rendimiento y salidas
finitas; no amplían por sí solas la validación de calidad a contextos mayores.

[Comparación completa y capacidades por fase](benchmarks/apple-m3-2026-12-12/shared-staging.json).

Validación en M3: **15/15 Debug y 15/15 Release**, Q8_0/Q4_K_M definidos y sin
omitir tests. No se cambiaron los umbrales numéricos.

### Precisión de salida y contexto de 512 tokens (2026-12-12)

La ampliación a texto natural encontró un caso de 255 tokens que superaba el
límite relativo L2 de 0,005: **0,0103982** con una capa ANE y **0,00958732** con
16. Conservaba coseno > 0,999 y top-1, pero eso no basta para aprobar. El corpus
incluye texto inglés, español y código Python. La transferencia inicial había
sustituido acentos por `?`; esa entrada válida se conserva como regresión ASCII,
además del corpus UTF-8 correcto. No se eliminó el caso ni se cambió el umbral.

Para aislar la causa se sustituyeron únicamente las proyecciones de la primera
capa por SGEMM FP32 de Accelerate, con los mismos pesos Q8_0 descomprimidos y
entradas. Se mantuvo el resto del modelo en Metal. Estos son los errores de
logits del prefill de esa regresión, relativos al modelo Metal:

| Variante diagnóstica de gate/up | L2 relativo |
| --- | ---: |
| Entrada y pesos FP32 | 0,000292271 |
| Solo entrada redondeada a FP16 | 0,00292685 |
| Solo pesos redondeados a FP16 | 0,000366230 |
| Entrada y pesos redondeados a FP16 | 0,00205527 |
| Además, salida completa redondeada a FP16 | 0,0108295 |
| Dos reducciones parciales FP16, sumadas en FP32 | 0,000537282 |

Esto reproduce la regresión mediante redondeo de salida; no caracteriza todos
los detalles internos del ANE. Cambiar solamente la escala de entrada a
1/4/8/16/32/64/128/256 no resolvió el caso. Dividir en más partes tampoco garantiza
mejor precisión: la simulación con ocho partes dio 0,0105652 en este prompt.

La implementación divide la dimensión de reducción en dos cuando `hidden` es
divisible por 64. Cada mitad sigue alineada a 32 canales. Un solo programa MIL
obtiene cuatro proyecciones parciales, concatena sus salidas FP16 y realiza una
sola evaluación por tile; el host suma cada pareja en FP32 antes de SiLU/down.
No duplica los pesos ni el número total de multiplicaciones. Sí duplica el buffer
de salida ANE y su transferencia; el resultado completo FP32 conserva su tamaño.
Full/Gated y los múltiplos impares de 32 permanecen sin dividir.

El prototipo ejecutado en ANE bajó el L2 del caso de una capa a **0,000872092**.
Las pruebas comprueban también que `1 + 2^-12` sobreviva a la suma de parciales,
alineación impar, ambos layouts de salida, alias y fallos tardíos. Las nuevas
pruebas del modelo usan 255/256/257/511/512 tokens, texto sintético y UTF-8,
una y 16 capas, y tres pasos de decode con tokens fijos por caso. La variante
ASCII de 255 tokens se ejecuta por separado. Son **88 comparaciones adicionales**;
no equivalen a una evaluación de perplejidad ni a calidad general de generación.

```bash
NT_TEST_MODEL=/path/llama-3.2-1b-q8_0.gguf \
  ctest --test-dir build/apple-release -R 'test_ane_(long|regression)' -V
```

En Release, las 88 comparaciones pasan con L2 máximo **0,00406064**, coseno
mínimo **0,999992** y top-1 idéntico. La regresión de 16 capas queda en
**0,00179076**. Algunas diferencias individuales aumentan respecto del programa
sin dividir; esta validación no promete una reducción monótona del error.

[Diagnóstico, barrido de escalas y resultados por caso](benchmarks/apple-m3-2026-12-12/partial-projection-precision.json).

El cambio prioriza precisión y tiene un coste medible. En Release, 16 capas,
dos calentamientos y nueve muestras sincronizadas por proceso, con programa
previamente compilado mediante `--prime-ane` y memoria medida fuera del temporizador:

| Tokens | ANE anterior (ms) | ANE con parciales (ms) | Metal (ms) |
| --- | ---: | ---: | ---: |
| 28 | 159,571 | 165,824 | 173,691 |
| 32 | 164,000 | 175,026 | 197,695 |
| 56 | 297,076 | 308,641 | 345,169 |
| 128 | 645,186 | 666,041 | 803,203 |
| 512 | 2941,550 | 3058,301 | 3508,890 |

Son medianas de prefill caliente: excluyen carga y compilación, que el benchmark
reporta aparte. Los 28 tokens solo usan ANE porque el programa ya está compilado;
una solicitud corta aislada conserva Metal. La corrección cuesta aproximadamente
3–7% frente al programa anterior en estos casos y conserva ventaja frente a Metal.
No se presenta como una optimización de velocidad.

La huella estable del proceso aumenta unos 32–33 MiB con 16 capas en esta
medición: a 128 tokens, 1517,6 → 1549,7 MiB. La capacidad de salida CPU compartida
crece de 1 a 2 MiB; el resto de la diferencia incluye los recursos del programa
y runtime y no se atribuye únicamente a ese vector. Las capacidades CPU vuelven
a cero al destruir el último programa. El staging completo FP32 sigue compartido
entre capas, por lo que no reaparece su multiplicación por 16.

Las ejecuciones fueron secuenciales —corrección, versión anterior y Metal—;
no se elimina la variación térmica o por orden. Los números verifican el coste
en este M3/Q8_0 y no constituyen una calibración universal de la política.
[Latencias, memoria y capacidades por fase](benchmarks/apple-m3-2026-12-12/partial-projection-cost.json).

Validación física de esta revisión: **19/19 Debug** (336,19 s), **19/19 Release**
(198,85 s), con Q8_0 y fallback Q4_K_M; **3/3 Metal sin ANE** con Q8_0 (2,24 s).
Ningún test omitido. Los hooks de diagnóstico y variantes de escala quedaron
fuera del código de producción.

### Conversión vectorial de las salidas parciales (2026-12-12)

La conversión de salida usa bloques de cuatro canales por cuatro tokens:
convierte cuatro valores FP16 juntos, suma las dos partes en FP32 y transpone
el bloque antes de escribir filas contiguas. Conserva el orden de las sumas,
la escala, los bloques exteriores de 32 canales y la publicación atómica.
El programa MIL, los pesos, las evaluaciones ANE y la capacidad de los buffers
no cambian. Los accesos mediante `memcpy` admiten direcciones sin alineación
vectorial; solo se escriben las filas válidas del último bloque.

Se usan vectores de Clang sin importar `arm_neon.h`, cuyo `float16_t` global
colisiona con el tipo de almacenamiento del motor. Las versiones de una y dos
partes se especializan al compilar, eliminando el bucle dinámico por valor.

Perfil M3/Q8_0 Release, 16 capas, primer request de 32 tokens para compilar,
dos calentamientos y nueve muestras de 128 tokens:

| Medida | Escalar (`72d35cb`) | Vectorial |
| --- | ---: | ---: |
| Mediana del prefill medido (ms) | 670,374 | 653,028 |
| Tiempo acumulado de salida CPU (ms) | 348,547 | 199,252 |
| Evaluaciones de tiles, incluida preparación | 720 | 720 |

El tiempo de salida incluye validación de valores, conversión/transposición,
suma y publicación. La reducción acumulada es **42,8%** en esta ejecución;
no se atribuye exclusivamente a una instrucción o al comportamiento de caché.
Los totales incluyen el request preparatorio y los calentamientos. Las
capacidades de staging coinciden exactamente en ambas ejecuciones.

Las pruebas amplían las longitudes a 1/2/3/4/30/31/32/33/34/35/36/65/7/32,
incluyendo los restos de cada bloque vectorial, alias, ambos layouts y destinos separados,
sentinelas y reutilización. Las **408 comparaciones multicapa impresas** de
Release coinciden con las de `72d35cb`; esto comprueba los mismos errores
reportados, no identidad bit a bit de todos los logits. Debug conserva también
las mismas 408 métricas impresas. Pasan **19/19 Release** (198,67 s) y **19/19
Debug** (332,65 s), con Q8_0, fallback Q4_K_M y sin tests omitidos.

Controles sin perfilado ni consultas de memoria, dos calentamientos y nueve
muestras, con preparación ANE previa y un proceso nuevo por variante:

| Tokens y orden | Escalar (ms) | Vectorial (ms) | Reducción de mediana |
| --- | ---: | ---: | ---: |
| 32, escalar primero | 174,909 | 171,966 | 1,7% |
| 128, escalar primero | 665,617 | 653,342 | 1,8% |
| 512, escalar primero | 3058,737 | 2974,969 | 2,7% |
| 128, vectorial primero | 663,846 | 653,890 | 1,5% |

La repetición inversa conserva la ventaja a 128 tokens. No elimina toda
variación térmica o por orden y no prueba resultados en otros SoC/modelos.
La mejora recupera parte del coste de las proyecciones parciales; conserva
la corrección numérica y no reduce el tamaño de sus salidas ANE.
[Perfil completo, capacidades y controles](benchmarks/apple-m3-2026-12-12/vector-output.json).
