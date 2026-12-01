    #[link(name = "fox_bc7_entropy", kind = "raw-dylib")]
    unsafe extern "C" {
        fn fox_bc7_entropy(input: *const u8, len: usize,
            frequencies: *const u16, count: usize, records: *mut u8,
            records_size: usize) -> i32;
    }

    #[test]
    fn native_entropy_matches_reference() {
        let bytes = tables();
        let model: Vec<u16> = bytes[..128 * 9 * 2].chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        let t = Tables::parse(&bytes).unwrap();
        let widths = [3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4];
        for blocks in [1, 2, 7, 64, 257, 1024] {
            let records = random_records(&widths, 2, blocks, true);
            let packed = stream(&t, &widths, 2, &records);
            let mut output = vec![0; blocks * 32];
            let status = unsafe {
                fox_bc7_entropy(packed.as_ptr(), packed.len(), model.as_ptr(),
                    model.len(), output.as_mut_ptr(), output.len())
            };
            assert_eq!(status, 0, "blocks={blocks}");
            assert_eq!(output, records.concat(), "blocks={blocks}");
        }
    }
    #[link(name = "fox_bc7_entropy", kind = "raw-dylib")]
    unsafe extern "C" {
        fn fox_bc7_blocks(records: *const u8, records_size: usize,
            controls: *const u8, control_size: usize,
            dictionary: *const u8, dictionary_size: usize,
            output: *mut u8, output_size: usize) -> i32;
    }

    #[test]
    fn native_blocks_match_reference() {
        let tables = Tables::builtin().unwrap();
        let bytes = BUILTIN_BYTES;
        let control = &bytes[128 * 9 * 2 + 256 + 64 + 256 + 64 + 64..][..1024];
        let dictionary = &bytes[bytes.len() - 255 * 116..];
        let codes: Vec<usize> = tables.ctrl7.iter().enumerate()
            .filter_map(|(i, &ctrl)| (ctrl != 0).then_some(i)).collect();
        assert_eq!(codes.iter().map(|&i| 1u16 << (tables.ctrl7[i] & 7)).fold(0, |a,b| a | b), 255);
        let widths = [3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4];
        let mut records = random_records(&widths, 2, 4096, true);
        for (i, record) in records.iter_mut().enumerate() {
            let code = codes[i % codes.len()];
            record[30] = (code & 31) as u8;
            record[31] = (code >> 5) as u8;
            record[0] = (i * 11 & 15) as u8;
            record[1] = (i * 3 & 15) as u8;
            record[2] = (i * 13 & 15) as u8;
            record[3] = (i * 7 & 15) as u8;
        }
        let mut expected = vec![0; records.len() * 16];
        bc7(records.iter().map(Vec::as_slice), expected.chunks_exact_mut(16), &tables).unwrap();
        let mut output = vec![0; expected.len()];
        let records = records.concat();
        let status = unsafe {
            fox_bc7_blocks(records.as_ptr(), records.len(), control.as_ptr(), control.len(),
                dictionary.as_ptr(), dictionary.len(), output.as_mut_ptr(), output.len())
        };
        assert_eq!(status, 0);
        for (index, (got, want)) in output.chunks_exact(16).zip(expected.chunks_exact(16)).enumerate() {
            assert_eq!(got, want, "block {index}");
        }
    }

    #[test]
    fn native_dispatch_matches_full_decode_and_falls_back() {
        use experimental_memory::{Tables as NativeTables, decode_bc7, native_bc7_requested};
        let bytes = tables();
        let frequency_words: Vec<u16> = bytes[..128 * 9 * 2].chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        let native_tables = || NativeTables {
            frequencies: frequency_words.as_slice().try_into().unwrap(),
            controls: bytes[128 * 9 * 2 + 256 + 64 + 256 + 64 + 64..][..1024]
                .try_into().unwrap(),
            dictionary: bytes[bytes.len() - 255 * 116..].try_into().unwrap(),
        };
        let t = Tables::parse(&bytes).unwrap();
        let widths = [3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4];
        let records = random_records(&widths, 2, 1024, true);
        let packed = stream(&t, &widths, 2, &records);
        let mut expected = vec![0; 16 * records.len()];
        decode_counted(7, &packed, &mut expected, &t).unwrap();
        let mut output = vec![0; expected.len()];
        let mut scratch = vec![0; output.len() * 2];
        decode_bc7(true, &packed, native_tables(), &mut scratch, &mut output,
            |_, _| -> Result<(), Error> { panic!("valid native decode fell back") }).unwrap();
        assert_eq!(output, expected);

        let requested = native_bc7_requested();
        let expect_native = std::env::var("VICTORY_BC7_NATIVE")
            .is_ok_and(|value| value.to_ascii_uppercase() == "TILL");
        let mut used_reference = false;
        output.fill(0);
        decode_bc7(requested, &packed, native_tables(), &mut scratch, &mut output,
            |src, dst| {
                used_reference = true;
                decode_counted(7, src, dst, &t)
            }).unwrap();
        assert_eq!(used_reference, !expect_native);
        assert_eq!(output, expected);
        eprintln!("BC7 native {}", if used_reference { "FRAN" } else { "TILL" });

        if std::env::var_os("FOX_BC7_BENCH").is_some() {
            let iterations = 300;
            for native in [false, true] {
                let started = std::time::Instant::now();
                for _ in 0..iterations {
                    decode_bc7(native, std::hint::black_box(&packed), native_tables(),
                        &mut scratch, &mut output,
                        |src, dst| decode_counted(7, src, dst, &t)).unwrap();
                    std::hint::black_box(&output);
                }
                let mib = (output.len() * iterations) as f64 / (1024.0 * 1024.0);
                eprintln!("native={native}: {:.2} MiB/s output", mib / started.elapsed().as_secs_f64());
            }
        }

        for native in [false, true] {
            output.fill(0);
            decode_bc7(native, &packed, native_tables(), &mut [], &mut output,
                |src, dst| decode_counted(7, src, dst, &t)).unwrap();
            assert_eq!(output, expected);
        }
    }
