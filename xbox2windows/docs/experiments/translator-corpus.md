# Compare native translator output

The source-built corpus exercises graphics pairs, RTV variants, compute requests,
and raw mesh shaders. The TSV records one row per request key. It contains the
status and either a SHA-256 fingerprint of the published DXIL or the refusal reason.
For a request with several stages, the fingerprint hashes each stage name, a NUL
byte, and its binary SHA-256 digest in stage name order.

Build `compile_dxil` in two separate build directories with the same preset and
DXC version. From the checkout containing the corpus script, use that same copy
of the script and the same DXC directory for both builds. Set `$baseCompiler`
and `$headCompiler` to the two executable paths.

```powershell
$sdk = (Get-Content out/build/dev/x2w-dxc-dir.txt -Raw).Trim()
python -B tests/translator_corpus_hash.py $baseCompiler $sdk --out out/translator-base.tsv
if ($LASTEXITCODE -ne 0) { throw 'Base corpus run failed' }
python -B tests/translator_corpus_hash.py $headCompiler $sdk --out out/translator-head.tsv
if ($LASTEXITCODE -ne 0) { throw 'Head corpus run failed' }
git diff --no-index --exit-code -- out/translator-base.tsv out/translator-head.tsv
```

An empty diff means the fixture outputs and refusal reasons match. The script
uses fresh caches on each run and the default translator settings. For a local
corpus, pass `--corpus-dir` with a directory of `req_<key>.*` inputs in both
commands. Supported request markers are `.a`, `.rtv`, `.c67`, and `.m57`.
For `req_<key>.m57`, the raw mesh profile reads `req_<key>.mslayout` and the
corpus hashes the resulting mesh stage.

Add `--ir` to both commands to hash each successful stage's pre-DXC text. Both
compiler builds must support `--dump-ir`. DXC still validates the stages and
supplies the root signature fixtures. Use DXIL mode when comparing builds that
predate `--dump-ir`.

```powershell
cmake --build --preset dev --target compile_dxil
ctest --preset dev --no-tests=error -R '^native_translator_corpus_(dxil|ir)$' --output-on-failure
```

Each test checks known compilations and refusals and compares two cold snapshots
byte for byte. The IR test also compares DXIL from runs with and without the dump
flag.
