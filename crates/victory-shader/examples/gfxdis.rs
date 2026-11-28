//! Lists the GFX10 code of each program in a shader container: `gfxdis <file.cdxil>`.
use victory_shader::{Container, FourCC};

fn main() {
    let path = std::env::args().nth(1).expect("a container");
    let bytes = std::fs::read(&path).expect("read");
    let c = Container::parse(&bytes).expect("parse");
    let part = c.part(FourCC::DXIL).expect("DXIL part");
    for p in victory_shader::native_programs(part.data).expect("programs") {
        println!("; {:?} wave64={} vgprs={}", p.stage, p.wave64, p.vgprs);
        let code = p.patched_code();
        for i in victory_shader::gfx10::decode(&code).expect("decode") {
            println!("{:5x}: {}", i.offset, i.text(p.wave64));
        }
    }
}
