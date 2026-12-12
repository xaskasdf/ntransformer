# Apple Silicon: Metal y ANE experimental

Integraci√≥n del trabajo del Mac sobre el motor actual, revisada el 2026-12-11.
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
Usar Debug para mantener las assertions de los tests hist√≥ricos.

## Inferencia

```sh
build/apple/ntransformer -m /path/to/model.gguf -p 'Hello' -n 32 -t 0
# Opt-in: primeras capas residentes con FFN fusionada en ANE, solo prefill.
NT_ANE_LAYERS=1 build/apple/ntransformer \
  -m /path/to/llama-3.2-1b-instruct-q8_0.gguf -p 'Hello' -n 32 -t 0
```

Metal soporta las operaciones Llama y pesos F32, F16, Q8_0, Q4_0, Q4_K,
Q5_K y Q6_K del backend recuperado. Prefill usa GEMM por lotes; las operaciones
se agrupan en command buffers hasta una frontera de sincronizaci√≥n. Las copias
CPU esperan al GPU antes de acceder a memoria compartida. ARC administra buffers
y pipelines; los handles retenidos de las colas se liberan expl√≠citamente.

El streamer usa un √∫nico presupuesto de memoria f√≠sica; no suma una reserva RAM
independiente a la de Metal. Conserva staging y lectura mmap del motor actual.
No se habilit√≥ el registro zero-copy de mmap del prototipo: los tensores que cruzan
los l√≠mites de `maxBufferLength` requieren un tratamiento adicional. Tampoco se
ha portado su optimizaci√≥n de lectura `pread`. Los modelos mayores que RAM
requieren mediciones espec√≠ficas; las pruebas 1B no validan rendimiento de 70B.

DS41/GLM5, peer-GPU, gpu-nvme-direct y entrenamiento CUDA no est√°n disponibles en
Metal. Los formatos de kernels no soportados fallan expl√≠citamente.

## Alcance ANE

`src/ane/ffn.mm` implementa SwiGLU completa en un programa MIL: proyecci√≥n gate,
sigmoid, producto SiLU, proyecci√≥n up, producto y proyecci√≥n down. Compila una vez
por capa residente y reutiliza el handle. Empaqueta FP16 en `[1,C,1,32]`, procesa
tiles de hasta 32 tokens y devuelve FP32 en orden token-major. Decode permanece
en Metal para no pagar un dispatch ANE por cada proyecci√≥n/token.

La conversi√≥n de pesos acepta F32/F16/Q8_0. Otros tipos, dimensiones no alineadas,
pesos demasiado grandes o fallos de compilaci√≥n conservan la ruta Metal. El l√≠mite
del programa es 128 MiB de pesos FP16 y 64 compilaciones por proceso. No hay
recompilaci√≥n por token ni por recambio de buffers de streaming. Al fallar la
evaluaci√≥n se descarta el resultado parcial y se desactiva ANE para esa capa.

El puente usa APIs privadas, no Core ML. Se resuelven en runtime y pueden cambiar
con macOS. Las comprobaciones num√©ricas son necesarias incluso si `evaluate`
devuelve √©xito. No se afirma aceleraci√≥n end-to-end ni compatibilidad con todos
los SoC a partir de los resultados de otro proyecto.

Puente derivado de [maderix/ANE](https://github.com/maderix/ANE), snapshot
`d91c9845c0784dec7753048954fc6d0e8411fe29` del checkout del Mac. Licencia MIT
preservada en `src/ane/vendor/LICENSE`. Adaptaci√≥n local: I/O con validaci√≥n de
tama√±os y resultado booleano, comprobaciones de asignaci√≥n, entradas acotadas,
eliminaci√≥n de builders no usados y protecci√≥n frente a overflow en blobs FP16.

## Validaci√≥n

Hardware: Apple M3, 16 GiB, macOS 26.6, AppleClang 21. Tests ejecutados sobre una
copia separada del checkout previo del Mac.

- Tensores y GEMM: pruebas existentes en Debug.
- `test_ane`: FFN contra referencia CPU, 35 tokens, tres entradas distintas,
  alias input/output y rechazo de valores no finitos sin alterar la salida.
  Error absoluto m√°ximo observado: 0,00138002.
- `test_metal_inference`: logits de prefill por lotes frente a token a token,
  streaming forzado frente a residente, y primera FFN ANE frente a Metal.
  El caso ANE exige una evaluaciÛn efectiva del programa; un fallback silencioso
  no cuenta como validaci√≥n de hardware.

Los smoke tests iniciales generaron texto con Llama 3.2 1B Q8_0, tanto con Metal
como con `NT_ANE_LAYERS=1`. Sus tiempos cortos incluyen calentamiento y no son
un benchmark comparativo.

### PrecisiÛn observada y criterio de aceptaciÛn

En Llama 3.2 1B Q8_0, siete IDs fijos y contexto 64, Metal por lotes y streaming
forzado coinciden exactamente con la ejecuciÛn token a token. La primera FFN
hÌbrida ANE/Metal produce L2 relativo **0,0254559**, m·ximo absoluto **0,320749**,
coseno **0,999681** y el mismo top-1 (**220**). Es una aproximaciÛn FP16,
no paridad exacta ni una evaluaciÛn de calidad del modelo.

La variante con down tambiÈn en ANE dio L2 **0,041364**; conservar down en Metal
reduce el error. El umbral inicial L2 de 0,02 fallÛ. Para el backend experimental
se exige explÌcitamente L2 < 0,03, coseno > 0,999 y top-1 idÈntico en este fixture;
esto no demuestra equivalencia para otros prompts ni justifica activarlo por
defecto. No se modificaron los criterios de Metal (L2 < 0,003). La causa completa
del error ANE no quedÛ aislada: no se atribuye solo a underflow o acumulaciÛn.

Se corrigiÛ adem·s la retenciÛn de objetos autoreleased en los lÌmites C++/Metal:
tras cargas y destrucciones consecutivas, el presupuesto vuelve al nivel inicial.
