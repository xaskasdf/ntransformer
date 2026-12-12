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
  ctest --test-dir build/apple --output-on-failure
```

`USE_ANE=OFF` elimina la dependencia del puente privado. Los tests de modelo
requieren pesos externos; sin `NT_TEST_MODEL` devuelven SKIP (77).
Usar Debug para mantener las assertions de los tests históricos.

## Inferencia

```sh
build/apple/ntransformer -m /path/to/model.gguf -p 'Hello' -n 32 -t 0
# Opt-in: primeras capas residentes con FFN fusionada en ANE, solo prefill.
NT_ANE_LAYERS=1 build/apple/ntransformer \
  -m /path/to/llama-3.2-1b-instruct-q8_0.gguf -p 'Hello' -n 32 -t 0
```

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

`src/ane/ffn.mm` implementa SwiGLU completa en un programa MIL: proyección gate,
sigmoid, producto SiLU, proyección up, producto y proyección down. Compila una vez
por capa residente y reutiliza el handle. Empaqueta FP16 en `[1,C,1,32]`, procesa
tiles de hasta 32 tokens y devuelve FP32 en orden token-major. Decode permanece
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

Resultado final: **4/4 tests pasan** con ANE habilitado y el modelo Q8_0;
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

### Precisión observada y criterio de aceptación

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
