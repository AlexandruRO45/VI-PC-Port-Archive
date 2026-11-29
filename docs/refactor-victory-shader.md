# План рефактора victory-shader

Дата: 2026-11-29. Базовый коммит: 74912be. Область: только крейт `victory-shader`,
главная цель — `crates/victory-shader/src/emit/lower.rs` (14 265 строк, ~230 методов
в одном `impl Lower<'a>`, строки 265–13590). Фаза 2 (ниже): `emit/mod.rs` и
`resource.rs`.

## Цель

Разнести `lower.rs` по дереву модулей `lower/` с тематическими файлами по 170–1200 строк.
Поведение, публичный API и генерируемый DXIL не меняются. Изменения функций и
производительности в этот рефактор не входят (смежные perf-кандидаты уже перечислены
в навыке foxhound и `docs/findings.md`).

## Граница сохранения поведения

- Публичные элементы не меняют сигнатуры и пути: `lower` (pub(crate)),
  `set_host_max_wave`, `host_settings`, `set_host_rdna` (pub; используются
  `emit/mod.rs`, `victory-gpu/src/host.rs`, `victory-gpu/src/shader_cache.rs`,
  `apps/victory`). При переносе — реэкспорт из прежнего пути.
- Тела методов переносятся дословно. Допустимые правки: добавление `pub(super)`
  методам, вызываемым из соседних модулей, и `use super::*;` в новых файлах.
- Без переименований, без изменения сигнатур, без правок логики, без новых
  зависимостей и конфигурации.
- В `lower.rs` нет `macro_rules!`, `include!` и `cfg(windows)` — перенос механический.

## Проверка (одинаковая до и после каждого шага)

macOS, после каждого коммита:

```sh
export PATH="$HOME/.cargo/bin:$PATH"
cargo test -p victory-shader --locked
cargo clippy -p victory-shader --all-targets --locked
cargo fmt -p victory-shader --check
```

Базовые значения (записаны до начала работ):

- тесты: 205 passed, 0 failed, 2 ignored, 1.86 s (Windows-only тесты на macOS не
  компилируются; всего `#[test]` в крейте 294);
- clippy: 6 предупреждений в lib test (unused imports `super::shader::Shader`,
  `super::bitcode::Attr`; unused variables `ms`, `dxil`; needless mut; dead
  `emit_native`) — все pre-existing, новых быть не должно;
- fmt: по всему крейту есть pre-existing расхождения с rustfmt (включая ~170
  мест в `lower.rs`). Переформатирование в рефактор не входит: тела методов
  переносятся побайтово, новые файлы пишутся в том же стиле. Доказательство
  дословности — скрипты `target/refactor-scripts/move.py` (сверка реконструкции
  перед записью) и `verify.py` (сравнение каждого метода с базовым коммитом,
  нормализация только `pub(super)` и `super::super::`).

Windows, финальный ворот (машина пользователя по SSH, чекаут
`C:\Users\vasiliy\Development\foxhound`):

```sh
cargo test -p victory-shader --locked
cargo clippy -p victory-shader --all-targets --locked
```

Сильнейшее доказательство тождества генерируемого кода — `emit/diff_tests.rs`:
дифференциальные прогоны HLSL, скомпилированного консольным dxc и PC dxc, на хост-GPU.
Нужны `VICTORY_CONSOLE_DXC` и `VICTORY_PC_DXC` (или Windows SDK dxc), иначе тесты
пропускаются. Если окружение на машине есть — прогнать их до и после рефактора и
сравнить результаты. Рантайм-прогоны выполняет пользователь; результаты фиксируются
в `docs/bug-journal.md`.

## Этап 0. Базовая линия (выполнено)

Тесты, clippy и fmt запущены на macOS, значения записаны выше. Граф Graphify устарел
(built_at_commit 6c67166 против HEAD 74912be); после рефактора обновить по командам
из навыка foxhound.

## Этап 1. Каркас

`lower.rs` остаётся родительским модулем, рядом создаётся каталог `lower/` с
дочерними `mod`. Структура `Lower`, её поля, `new`, `run` и вспомогательные свободные
функции остаются в родителе; дочерние модули видят приватные поля родителя (правило
приватности Rust: модуль-потомок имеет доступ). Первый перенос — `mod tests`
(строки ~13602–14265) в `lower/tests.rs`: smallest move, проверка паттерна.

## Этап 2. Кластеры методов, по одному коммиту на кластер

Порядок: от малых и независимых к большим. Границы строк приблизительные (по grep
на момент составления); исполнитель выверяет их по исходнику. Каждый файл получает
`use super::*;` и один или несколько блоков `impl<'a> Lower<'a>`; методы, вызываемые
из других кластеров, получают `pub(super)` (компилятор укажет все места).

| № | Файл | Строки (прибл.) | Содержимое |
|---|------|-----------------|------------|
| 1 | `lower/tests.rs` | 13602–14265 | inline-тесты (16 `#[test]`) и тестовые помощники |
| 2 | `lower/results.rs` | 4954–5125 | set, write, write_placed, place_bits, write_f/i, begin/end_guarded, cross_lane |
| 3 | `lower/f64.rs` | 9657–9935 | src64, f64_pair, join64, split64, конверсии f64↔f32 |
| 4 | `lower/interp.rs` | 11168–11496 | interp, per_vertex, eval_channel, vertex_input, low_half |
| 5 | `lower/dispatch.rs` | 6049–6277 | inst, memory_fence, lds_meeting, dead, uniform_test, is_mask |
| 6 | `lower/operands.rs` | 3922–4353 | operand, src/fsrc, sdwa, unary/binary, fmad, bfe, med3, fract, trig, mul_hi |
| 7 | `lower/threads.rs` | 5126–5580 | thread_id, mesh_prologue, quad_pick/read, first_lane, read_lane, vgprs, first_thread_init |
| 8 | `lower/ds.rs` | 5581–6048 | ds, lds_float_min_max, lds_float_pick |
| 9 | `lower/memory.rs` | 3376–3921 | sized_view, view_address, memory, root_address/memory, memory_flat, memory_smem, mask_dword |
| 10 | `lower/buffer.rs` | 12417–12952 | buffer (536 строк) |
| 11 | `lower/lanes.rs` | 4354–4953 | boolean, atom, wave_base, exchange_*, meet, group_sync, wave_wide, lane_bit, guard |
| 12 | `lower/inputs.rs` | 2823–3420 | inputs, input, get, barycentric, user/host_word, read_as_number, find_coherent |
| 13 | `lower/sop.rs` | 6278–6884 | sop (486 строк), add_sub_carry, scc_in, raw_dwords |
| 14 | `lower/descriptors.rs` | 7875–8484 | handle, raw_twin, descriptor_phi, register_sampler, sampler_*, slot_*, heap_index |
| 15 | `lower/f16.rs` | 9936–10549 | half_src, write_half, valu16, valu16_op, cvt_norm16, packed16 |
| 16 | `lower/integer.rs` | 10550–11167 | integer (425 строк), compare, lane_bits_for |
| 17 | `lower/export.rs` | 12953–13271 | export, emit_indices, unnamed_row |
| 18 | `lower/flow.rs` | 13272–13590 | exit, enter_loop, count_iteration, abort_block, edge, fill_phis |
| 19 | `lower/smem.rs` | 6885–7557 | smem, descriptor_data, code_smem, cbuffer_dword |
| 20 | `lower/format.rs` | 7558–7874 | format_load, norm_quotient, exact_norm, d16_channels |
| 21 | `lower/image.rs` | 11497–12416 | image (888 строк), cube_direction |
| 22 | `lower/valu.rs` | 8485–9656 | valu, dpp, valu_op (983 строки) |

После этапа 2 в родителе остаётся ~2100 строк: структуры и enum (Eval, Val, Stop,
Numeric, MaskData, Wave), поля Lower, new, run, code_dword, flat, find_sections,
section_inst, shape, half_sum-помощники, свободные аналитические функции
(lane_regions, lds_meetings, lane_uniform и т. п.), host-настройки, packed-layout
функции, `unsupported`, `interp_mode`.

Правило коммита: только механический перенос; тесты и clippy после каждого;
при любом расхождении — откат коммита и разбор, не «починить по ходу».

## Этап 3. Остаток родителя (опционально)

Только если родитель после этапа 2 всё ещё велик. Тем же паттерном:
`lower/state.rs` (структура + new + run), `lower/sections.rs` (code_dword, flat,
find_sections, shape), `lower/layout.rs` (packed_layout, input_packs, half_outputs,
half_input_partners), `lower/host_settings.rs` (глобальные настройки с реэкспортом
pub-функций из `emit::lower`), `lower/analysis.rs` (свободные аналитические функции).
Пути публичных функций для внешних потребителей не меняются.

## Этап 4. Финальное доказательство

1. macOS: полный прогон тестов, clippy (сравнение с базовыми 6 предупреждениями),
   fmt по дереву `lower/`.
2. Windows-машина: `cargo test -p victory-shader --locked` (включая Windows-only
   тесты) и clippy; при наличии dxc-окружения — diff_tests до/после.
3. Обновить граф Graphify, сверить `built_at_commit` с HEAD.
4. Отметить результаты в этом документе.

## Условие остановки

Все файлы дерева `lower/` не больше ~1200 строк, родитель не больше ~2100;
тесты зелёные на macOS и Windows; новых предупреждений clippy нет; публичный API
не изменился; тела методов перенесены дословно. Дальше — стоп, без расширения
области.

## Вне области (отдельные решения позже)

- Дробление гигантских методов (valu_op 983, image 888, buffer 536, sop 486,
  integer 425) на помощники: выше риск изменения поведения, только после
  стабилизации этапа 2 и с тем же доказательством.
- `emit/mod.rs` (3380 строк) и `resource.rs` (4151 строка) — тот же паттерн,
  отдельный план.
- Perf-кандидаты GPU-памяти (decommit upload-арен, trim списков, sweep RT-копий,
  windows tails) — не рефактор.

## Риски

- Приватность между модулями: решается `pub(super)`, все места находит компилятор.
- Inline `#[cfg(test)]`-помощники внутри impl переносятся вместе со своим кластером.
- rustfmt может переформатировать перенесённый код: запускать fmt по новым файлам,
  просматривать diff — он должен быть только форматным.
- Windows-only пути крейта macOS-тестами не покрыты: финальный Windows-ворот
  обязателен до слияния в main.

## Ход работ

- 2026-11-29: этап 0 — базовая линия записана (205/0/2, clippy 6, fmt-дрейф
  pre-existing по всему крейту).
- 2026-11-29: этап 1 — `a014d59` tests → `lower/tests.rs` (661 строка, дедент 4);
  тесты зелёные, clippy 6.
- Механика переносов: `target/refactor-scripts/` (move.py, fix.py, run_one.sh,
  verify.py); прецедент дочернего модуля — `intersect.rs` (`pub(super)` методы,
  явные `use super::{…}`). В дочерних файлах пути `super::` переписаны в
  `super::super::` (механическая правка путей, тела иначе дословны).
- 2026-11-29: этап 2a — коммиты `b421af7` results (10 методов), `da87a46` f64 (6),
  `7bbb189` interp (6), `fb9e76b` dispatch (6), `9fafbe4` operands (21),
  `f002847` threads (15), `6a9f89e` ds (3). После каждого: тесты 205/0/2,
  clippy 6 (= базовый). `verify.py` против 74912be: 187/187 методов дословно
  (нормализация: `pub(super)`, `super::super::`, разделительные баннеры
  `// ----` по краям тела); tests дословно. Единственное смещение комментария:
  дублированный баннер `// ---- instructions ----` перешёл от хвоста
  `lds_float_pick` к голове `sop` — код не затронут.
- 2026-11-29: этап 2b — коммиты `9700115` memory (9 методов), `5f47680` buffer (1),
  `33d535f` lanes (19), `f465e62` inputs (22), `030984a` sop (7), `beba188`
  descriptors (16), `4f4ef1a` f16 (9), `f0e9f22` integer (4). После каждого:
  тесты зелёные, clippy 6. Родитель после 2b: 6280 строк.
- 2026-11-29: этап 2c — коммиты `9a2aa12` export (3 метода), `8865a47` flow (6),
  `f34e21d` smem (5), `5a79a5c` format (4), `9ee5a03` image (2), `1c6c544`
  valu (3). После каждого: тесты зелёные, clippy 6. Итог этапа 2: родитель
  2901 строка, 22 дочерних файла (максимум 1179, valu); тесты 205/0/2;
  `verify.py`: 187/187 методов и 72/72 свободных элемента дословно, PASS.
- 2026-11-29: этап 3 — коммиты `8dc6ae6` sections (8 методов, 584 строки),
  `f677e79` analysis (258 строк), `81dbbe1` settings (243 строки), `71e365b`
  layout (165 строк). Свободные элементы перенесены с сохранением видимости:
  приватные → `pub(super)` в дочернем модуле, исходные `pub(super)` →
  `pub(in crate::emit)` + реэкспорт `pub(super) use` в родителе, `pub` →
  `pub use` (пути `lower::set_host_max_wave`, `lower::host_settings`,
  `lower::set_host_rdna` не изменились). `thread_local!`-статики, используемые
  вне settings, получили `pub(super)` (NEEDS, PAIR_MEETINGS, LOCAL_WAVES,
  LOCAL_ANY, FIRST_HALF_PAIRS). Родитель после этапа 3: 1665 строк.
- 2026-11-29: этап 4 (macOS) — `verify.py` против 74912be: 187/187 методов,
  72/72 свободных элемента, тесты дословно, PASS; тесты 205/0/2 (1.89 s);
  clippy 6 предупреждений = базовый, ноль новых. Условие остановки выполнено:
  родитель 1665 ≤ ~2100, максимальный дочерний файл 1179 (valu) ≤ ~1200.
  Всего 26 коммитов-переносов на main.
- Windows-ворот, прогон 1: merge до `7a65a22` прошёл (ff; локальные «грязные»
  файлы gameinput на машине оказались хеш-идентичны закоммиченной HID-работе,
  очистка без потерь). Тесты не скомпилировались: E0603 — `TEST_*`-статики
  (thread_local, `#[cfg(test)]`) использовались Windows-only тестами emit через
  `lower::TEST_*`, а приватный glob-реимпорт родителя их скрывал. macOS этот
  пробел не ловит: файлы тестов — Windows-only.
- Исправление `3b30581`: статики → `pub(in crate::emit)` в settings, реэкспорт
  `#[cfg(test)] #[allow(unused_imports)] pub(super) use settings::{TEST_*}` в
  родителе (потребители — Windows-only тесты, на других хостах не используется).
  Локально: тесты 205/0/2, clippy 6, verify.py PASS.
- Windows-ворот, прогон 2: merge до `3b30581` (ff), `cargo test -p victory-shader
  --locked` — 290 passed, 0 failed, 4 ignored (735 s; Windows-only тесты
  компилируются, diff_tests пропущены без dxc-окружения), clippy — ноль
  предупреждений. Ворот пройден.
- Итог: условие остановки выполнено на обеих платформах. Родитель 1665 строк,
  максимальный дочерний файл 1179 (valu), 26 файлов дерева `lower/`; тела
  дословны (verify.py: 187 методов + 72 свободных элемента + тесты); публичный
  API не изменился; новых предупреждений clippy нет. Рефактор: 26 коммитов-переносов,
  1 исправление видимости (`3b30581`), 2 документальных коммита. Параллельно в main
  попали посторонние коммиты `eb9559f` (docs skill) и `a8e1396` (hle lifecycle) —
  рефактора не касаются. Граф Graphify обновлён.

## Фаза 2: emit/mod.rs и resource.rs (база ad2d658)

Та же механика, обобщённые скрипты: `move2.py` (режимы testmod/free/range/impl),
`fix.py TARGET`, `run2.sh`, `verify2.py TARGET`. Правила видимости: `pub` → `pub`
+ `pub use`; `pub(crate)` → `pub(crate)` + `pub(crate) use`; `pub(super)` →
`pub(crate)` (родитель обоих файлов — корень крейта/emit, область та же) + реэкспорт;
приватные → `pub(super)`; `thread_local!`-статики → `pub(super)`, если нужны
соседним дочерним модулям. Не-публичные реэкспорты несут
`#[allow(unused_imports)]` (потребители могут быть Windows-only). Базовые 6
предупждений clippy внесены в whitelist fix.py — они pre-existing.

### emit/mod.rs (3380 → 204 строки)

- `1f3690c` atomic_tests → `emit/atomic_tests.rs` (79 строк).
- `aa02522` barycentric_tests → `emit/barycentric_tests.rs` (464).
- `5d1182b` tests → `emit/tests.rs` (1565).
- `232a662` config-блок (переменные окружения, early depth, rdna) → `emit/config.rs`
  (283); `EARLY_DEPTH_FOR_TESTS` — `pub(super)` в thread_local (нужен tests.rs).
- `dd4ecf9` конвейер трансляции (translate, emit, widen, emit_program, signature…)
  → `emit/translate.rs` (793); `pub use translate::{emit, translate}` сохраняет пути.
- В родителе: заголовок, mod-объявления, реэкспорты, HostShader, UserData.

### resource.rs (4151 строка)

- tests → `resource/tests.rs` (`pub(crate) mod tests`, 1670 строк).
- `impl Tracer` (1883 строки, 60 методов) → 8 кластеров: core (new…sop2),
  sums (root_indexed_view…is_high), address (first_lane…smem_address),
  classify (descriptor…anywhere), phi (live…made_raw), perlane
  (first_lane_source…per_lane), fetched (fetched…lane_phi), waterfall
  (reaches…base_from_entry).
- Хвост (plain_lane, второй `impl Tracer`, lane_of, copy_source, inline) →
  `resource/lane.rs`; `pub(crate) use lane::inline` сохраняет путь.
- В родителе: публичные типы (Site, Address, Source, Role, Descriptor,
  RootIndexedView, Resources, BvhNodes, Waterfall), `track`, константы.

### Дробление тестов (выполнено)

- `6814f00` деревья `emit/tests/` и `resource/tests/` (mod.rs вместо tests.rs).
- `eb644b0` switches (206), `fe7df4b` mesh (306, помощники triangle_mesh*),
  `87ea9d7` interp (452); `emit/tests/mod.rs` 617.
- `db095ad` tracing (440), `8d08784` raw (410, константы WATERFALL_* —
  `pub(crate)`-реэкспорт для `lower/tests.rs` и `waterfall_tests.rs`),
  `29091bf` waterfall (568, `cmpx_waterfall` остаётся доступен через
  `pub(crate)`-реэкспорт); `resource/tests/mod.rs` 285.
- Механика testsplit.py: тела дословны, `super::` → `super::super::`,
  module-level `use` из вырезки поднимаются обратно в родителя, помощники
  `pub(super)` + реэкспорт `pub(in crate::…::tests)`, `pub(crate)`-элементы
  реэкспортируются как `pub(crate)` (внешние потребители вне дерева тестов).
  Неиспользуемые `use` внутри тестов fix-loop подрезает — verify2.py сравнивает
  тестовые тела без use-строк (область видимости, не поведение).

### Итог фазы 2 (macOS)

- `emit/mod.rs` 3380 → 204 строки; `resource.rs` 4151 → 474 строки.
- Все файлы деревьев ≤ 617 строк; условие остановки ≤ ~1200 выполнено.
- `verify2.py` против ad2d658: emit — 1 метод, 30 свободных элементов,
  50 тестовых fn дословно; resource — 63 метода, 25 свободных элементов,
  49 тестовых fn дословно. Оба PASS.
- Тесты 205/0/2 после каждого из 22 коммитов; clippy 6 = базовый.
- Windows-ворот: merge до `74e11d0` (ff), `cargo test -p victory-shader --locked`
  — 290 passed, 0 failed, 4 ignored (829 s), clippy — ноль предупреждений.
  Ворот пройден; release exe пересобран на машине для рантайм-прогона.
